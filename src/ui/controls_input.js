// Unified zero-dependency flight input controller for Mac Chrome preview & headless tests.
// Supports Keyboard (WASD/Arrows/Shift/Space/1-3/C/Tab/R/M/Enter/F9),
// Mac Trackpad / Mouse Pointer drag or optional glide with deadzone + exponential curve,
// and standard Gamepad API dual-stick + analog triggers.
//
// sample(dt) returns { pitch, roll, tuck, flare, active, timeScale }
// matching FlightSim.step(dt, input) exactly.

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);

export const BULLET_TIME_SCALE = 0.28;

export function applyResponseCurve(raw, deadzone = 0.08, exponent = 1.65) {
  if (!Number.isFinite(raw)) return 0;
  const x = clamp(raw, -1, 1);
  const ax = Math.abs(x);
  const dz = clamp(deadzone, 0, 0.9);
  if (ax <= dz) return 0;
  const norm = (ax - dz) / (1 - dz);
  const curved = Math.pow(norm, Math.max(0.5, exponent));
  return clamp(Math.sign(x) * curved, -1, 1);
}

function isInteractiveElement(target) {
  if (!target || typeof target !== 'object') return false;
  const tag = typeof target.tagName === 'string' ? target.tagName.toUpperCase() : '';
  if (tag === 'BUTTON' || tag === 'A' || tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'LABEL') {
    return true;
  }
  if (typeof target.closest === 'function') {
    return Boolean(target.closest('button, a, input, select, textarea, label, [role="button"], [data-ui]'));
  }
  return false;
}

function axisFromGamepad(gp, index, deadzone, exponent) {
  if (!gp || !gp.axes || index >= gp.axes.length) return 0;
  return applyResponseCurve(gp.axes[index] ?? 0, deadzone, exponent);
}

function triggerFromGamepad(gp, index, deadzone = 0.06) {
  const b = gp?.buttons?.[index];
  if (!b) return 0;
  const v = typeof b === 'number' ? b : (typeof b.value === 'number' ? b.value : (b.pressed ? 1 : 0));
  if (!Number.isFinite(v) || v <= deadzone) return 0;
  return clamp((v - deadzone) / (1 - deadzone), 0, 1);
}

function buttonPressed(gp, index) {
  const b = gp?.buttons?.[index];
  if (!b) return false;
  return typeof b === 'object' ? Boolean(b.pressed || b.value > 0.5) : Boolean(b > 0.5);
}

export class FlightControls {
  constructor(options = {}) {
    this.pointerDeadzone = options.pointerDeadzone ?? 0.06;
    this.pointerExponent = options.pointerExponent ?? 1.6;
    this.pointerRangePx = options.pointerRangePx ?? 140;
    this.gamepadDeadzone = options.gamepadDeadzone ?? 0.12;
    this.gamepadExponent = options.gamepadExponent ?? 1.75;
    this.bulletTimeScale = options.bulletTimeScale ?? BULLET_TIME_SCALE;
    this.bulletTimeMode = options.bulletTimeMode ?? 'toggle'; // 'toggle' | 'hold'
    this.pointerGlide = Boolean(options.pointerGlide ?? false);
    this.pointerSteer = options.pointerSteer !== undefined ? Boolean(options.pointerSteer) : true;
    this.camMode = clamp((options.initialCamMode ?? 0) | 0, 0, 2);

    this._callbacks = {
      camera: options.onCamera ?? null,
      record: options.onRecord ?? null,
      mute: options.onMute ?? null,
      restart: options.onRestart ?? null,
      freeze: options.onFreeze ?? null,
      bulletTime: options.onBulletTime ?? null,
      pause: options.onPause ?? null,
      thermal: options.onThermal ?? null,
      recover: options.onRecover ?? null,
      help: options.onHelp ?? null,
      recenterLook: options.onRecenterLook ?? null,
      hoverLook: options.onHoverLook ?? null,
      gameMode: options.onGameMode ?? null,
      lighting: options.onLighting ?? null,
      action: options.onAction ?? null,
    };

    this._gamepadProvider =
      options.getGamepads ??
      (() => {
        if (typeof navigator !== 'undefined' && typeof navigator.getGamepads === 'function') {
          return navigator.getGamepads();
        }
        return [];
      });

    this._keys = new Set();
    this._pendingActions = [];
    this._bulletTime = false;
    this._bulletTimeTabHeld = false;

    this._dragging = false;
    this._dragPointerId = null;
    this._dragOriginX = 0;
    this._dragOriginY = 0;
    this._pointerRawX = 0;
    this._pointerRawY = 0;
    this._pointerPitch = 0;
    this._pointerRoll = 0;

    this._prevGpButtons = new Map();
    this._target = null;
    this._win = null;
    this._listeners = null;

    this.boost = 0;
    this.last = { pitch: 0, roll: 0, tuck: 0, flare: 0, active: false, timeScale: 1.0 };

    if (options.target) {
      this.attach(options.target, options.window ?? (typeof window !== 'undefined' ? window : null));
    }
  }

  get bulletTime() {
    return this._bulletTime;
  }

  setBulletTime(enabled) {
    const next = Boolean(enabled);
    if (next !== this._bulletTime) {
      this._bulletTime = next;
      this._callbacks.bulletTime?.(next, next ? this.bulletTimeScale : 1.0);
      this._emitAction('bulletTime', { enabled: next, timeScale: next ? this.bulletTimeScale : 1.0 });
    }
    return this._bulletTime;
  }

  toggleBulletTime() {
    return this.setBulletTime(!this._bulletTime);
  }

  setPointerSteer(enabled) {
    this.pointerSteer = Boolean(enabled);
    if (!this.pointerSteer) {
      this._dragging = false;
      this._dragPointerId = null;
      this._pointerRawX = 0;
      this._pointerRawY = 0;
      this._pointerPitch = 0;
      this._pointerRoll = 0;
    }
    return this.pointerSteer;
  }

  setPointerGlide(enabled) {
    this.pointerGlide = Boolean(enabled);
    if (!this.pointerGlide && !this._dragging) {
      this._pointerRawX = 0;
      this._pointerRawY = 0;
      this._pointerPitch = 0;
      this._pointerRoll = 0;
    }
    return this.pointerGlide;
  }

  togglePointerGlide() {
    return this.setPointerGlide(!this.pointerGlide);
  }

  setCamMode(mode, notify = true) {
    const next = clamp(mode | 0, 0, 2);
    this.camMode = next;
    if (notify) {
      this._callbacks.camera?.(next);
      this._emitAction('camera', next);
    }
    return next;
  }

  cycleCamMode() {
    return this.setCamMode((this.camMode + 1) % 3, true);
  }

  consumeActions() {
    if (!this._pendingActions.length) return [];
    const out = this._pendingActions.slice();
    this._pendingActions.length = 0;
    return out;
  }

  reset() {
    this._keys.clear();
    this._pendingActions.length = 0;
    this._bulletTime = false;
    this._bulletTimeTabHeld = false;
    this._dragging = false;
    this._dragPointerId = null;
    this._pointerRawX = 0;
    this._pointerRawY = 0;
    this._pointerPitch = 0;
    this._pointerRoll = 0;
    this._prevGpButtons.clear();
    this.boost = 0;
    this.last = { pitch: 0, roll: 0, tuck: 0, flare: 0, active: false, timeScale: 1.0 };
  }

  clearHeld() {
    this._keys.clear();
    this._dragging = false;
    this._dragPointerId = null;
    this._pointerRawX = 0;
    this._pointerRawY = 0;
    this._pointerPitch = 0;
    this._pointerRoll = 0;
    this.boost = 0;
  }

  _emitAction(type, value = true) {
    this._pendingActions.push({ type, value });
    this._callbacks.action?.(type, value);
  }

  _handleKeyDown(e) {
    const code = e?.code || e?.key || '';
    if (isInteractiveElement(e?.target) && code !== 'Tab' && code !== 'F9' && code !== 'Escape') {
      return;
    }

    const preventList = new Set([
      'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
      'Space', 'Tab', 'F9',
    ]);
    if (preventList.has(code)) {
      e?.preventDefault?.();
    }

    const repeat = Boolean(e?.repeat);
    this._keys.add(code);

    if (repeat) return;

    if (code === 'Digit1' || code === '1') {
      this.setCamMode(0);
    } else if (code === 'Digit2' || code === '2') {
      this.setCamMode(1);
    } else if (code === 'Digit3' || code === '3') {
      this.setCamMode(2);
    } else if (code === 'KeyC' || code === 'c' || code === 'C') {
      this.cycleCamMode();
    } else if (code === 'Tab') {
      this._bulletTimeTabHeld = true;
      if (this.bulletTimeMode === 'hold') {
        this.setBulletTime(true);
      } else {
        this.toggleBulletTime();
      }
    } else if (code === 'KeyR' || code === 'r' || code === 'R') {
      this._callbacks.record?.();
      this._emitAction('record');
    } else if (code === 'KeyM' || code === 'm' || code === 'M') {
      this._callbacks.mute?.();
      this._emitAction('mute');
    } else if (code === 'Enter') {
      this._callbacks.restart?.();
      this._emitAction('restart');
    } else if (code === 'F9') {
      this._callbacks.freeze?.();
      this._emitAction('freeze');
    } else if (code === 'Escape' || code === 'KeyP' || code === 'p' || code === 'P') {
      this._callbacks.pause?.();
      this._emitAction('pause');
    } else if (code === 'KeyT' || code === 't' || code === 'T') {
      this._callbacks.thermal?.();
      this._emitAction('thermal');
    } else if (code === 'KeyB' || code === 'b' || code === 'B') {
      this._callbacks.recover?.();
      this._emitAction('recover');
    } else if (code === 'KeyH' || code === 'h' || code === 'H' || (code === 'Slash' && e?.shiftKey) || code === '?') {
      this._callbacks.help?.();
      this._emitAction('help');
    } else if (code === 'KeyQ' || code === 'q' || code === 'Q') {
      this._callbacks.recenterLook?.();
      this._emitAction('recenterLook');
    } else if (code === 'KeyX' || code === 'x' || code === 'X') {
      this._callbacks.hoverLook?.();
      this._emitAction('hoverLook');
    } else if (code === 'KeyF' || code === 'f' || code === 'F') {
      this._callbacks.gameMode?.();
      this._emitAction('gameMode');
    } else if (code === 'KeyL' || code === 'l' || code === 'L') {
      this._callbacks.lighting?.();
      this._emitAction('lighting');
    }
  }

  _handleKeyUp(e) {
    const code = e?.code || e?.key || '';
    this._keys.delete(code);
    if (code === 'Tab') {
      this._bulletTimeTabHeld = false;
      if (this.bulletTimeMode === 'hold') {
        this.setBulletTime(false);
      }
    }
  }

  _handlePointerDown(e) {
    if (!this.pointerSteer || e?.altKey) return;
    if (isInteractiveElement(e?.target)) return;
    if (typeof e?.button === 'number' && e.button !== 0) return;
    this._dragging = true;
    this._dragPointerId = e?.pointerId ?? null;
    this._dragOriginX = Number.isFinite(e?.clientX) ? e.clientX : 0;
    this._dragOriginY = Number.isFinite(e?.clientY) ? e.clientY : 0;
    this._pointerRawX = 0;
    this._pointerRawY = 0;
    e?.target?.setPointerCapture?.(e.pointerId);
  }

  _handlePointerMove(e) {
    const cx = Number.isFinite(e?.clientX) ? e.clientX : 0;
    const cy = Number.isFinite(e?.clientY) ? e.clientY : 0;

    if (this._dragging) {
      if (this._dragPointerId !== null && e?.pointerId != null && e.pointerId !== this._dragPointerId) return;
      const dx = cx - this._dragOriginX;
      const dy = cy - this._dragOriginY;
      this._pointerRawX = clamp(dx / this.pointerRangePx, -1, 1);
      this._pointerRawY = clamp(dy / this.pointerRangePx, -1, 1);
    } else if (this.pointerGlide) {
      const rect = this._target?.getBoundingClientRect?.();
      const w = rect?.width || (this._win?.innerWidth ?? 1280);
      const h = rect?.height || (this._win?.innerHeight ?? 720);
      const left = rect?.left ?? 0;
      const top = rect?.top ?? 0;
      this._pointerRawX = clamp(((cx - left) / Math.max(1, w)) * 2 - 1, -1, 1);
      this._pointerRawY = clamp(((cy - top) / Math.max(1, h)) * 2 - 1, -1, 1);
    }
  }

  _handlePointerUp(e) {
    if (!this._dragging) return;
    if (this._dragPointerId !== null && e?.pointerId != null && e.pointerId !== this._dragPointerId) return;
    this._dragging = false;
    this._dragPointerId = null;
    if (!this.pointerGlide) {
      this._pointerRawX = 0;
      this._pointerRawY = 0;
    }
  }

  _handleBlur() {
    this._keys.clear();
    this._dragging = false;
    this._dragPointerId = null;
    this._pointerRawX = 0;
    this._pointerRawY = 0;
    this.boost = 0;
    if (this.bulletTimeMode === 'hold') {
      this._bulletTimeTabHeld = false;
      this.setBulletTime(false);
    }
  }

  attach(target, win = null) {
    this.detach();
    this._target = target ?? null;
    this._win = win ?? (typeof window !== 'undefined' ? window : null);

    const onKeyDown = (e) => this._handleKeyDown(e);
    const onKeyUp = (e) => this._handleKeyUp(e);
    const onPointerDown = (e) => this._handlePointerDown(e);
    const onPointerMove = (e) => this._handlePointerMove(e);
    const onPointerUp = (e) => this._handlePointerUp(e);
    const onBlur = () => this._handleBlur();

    this._listeners = { onKeyDown, onKeyUp, onPointerDown, onPointerMove, onPointerUp, onBlur };

    if (this._win?.addEventListener) {
      this._win.addEventListener('keydown', onKeyDown, { passive: false });
      this._win.addEventListener('keyup', onKeyUp);
      this._win.addEventListener('blur', onBlur);
      this._win.addEventListener('pointerup', onPointerUp);
      this._win.addEventListener('pointercancel', onPointerUp);
    }
    if (this._target?.addEventListener) {
      this._target.addEventListener('pointerdown', onPointerDown);
      this._target.addEventListener('pointermove', onPointerMove);
      this._target.addEventListener('pointerup', onPointerUp);
      this._target.addEventListener('pointercancel', onPointerUp);
    }
  }

  detach() {
    if (!this._listeners) return;
    const { onKeyDown, onKeyUp, onPointerDown, onPointerMove, onPointerUp, onBlur } = this._listeners;
    if (this._win?.removeEventListener) {
      this._win.removeEventListener('keydown', onKeyDown);
      this._win.removeEventListener('keyup', onKeyUp);
      this._win.removeEventListener('blur', onBlur);
      this._win.removeEventListener('pointerup', onPointerUp);
      this._win.removeEventListener('pointercancel', onPointerUp);
    }
    if (this._target?.removeEventListener) {
      this._target.removeEventListener('pointerdown', onPointerDown);
      this._target.removeEventListener('pointermove', onPointerMove);
      this._target.removeEventListener('pointerup', onPointerUp);
      this._target.removeEventListener('pointercancel', onPointerUp);
    }
    this._listeners = null;
    this._target = null;
    this._win = null;
  }

  dispose() {
    this.detach();
    this.reset();
  }

  _hasKey(...names) {
    for (let i = 0; i < names.length; i++) {
      if (this._keys.has(names[i])) return true;
    }
    return false;
  }

  _pollGamepads() {
    let pitch = 0;
    let roll = 0;
    let tuck = 0;
    let flare = 0;
    let pads;
    try {
      pads = this._gamepadProvider?.() ?? [];
    } catch {
      return { pitch: 0, roll: 0, tuck: 0, flare: 0 };
    }
    for (let i = 0; i < pads.length; i++) {
      const gp = pads[i];
      if (!gp || gp.connected === false) continue;

      const gx = axisFromGamepad(gp, 0, this.gamepadDeadzone, this.gamepadExponent);
      const gy = axisFromGamepad(gp, 1, this.gamepadDeadzone, this.gamepadExponent);
      if (Math.abs(gx) > Math.abs(roll)) roll = gx;
      if (Math.abs(gy) > Math.abs(pitch)) pitch = gy;

      const rt = triggerFromGamepad(gp, 7);
      const lt = triggerFromGamepad(gp, 6);
      const btnA = buttonPressed(gp, 0) ? 1 : 0;
      tuck = Math.max(tuck, rt);
      flare = Math.max(flare, lt, btnA);

      // Edge-triggered utility buttons (LB bullet-time, RB camera cycle, Start restart)
      const prev = this._prevGpButtons.get(i) || { lb: false, rb: false, start: false };
      const lb = buttonPressed(gp, 4);
      const rb = buttonPressed(gp, 5);
      const start = buttonPressed(gp, 9);
      if (lb && !prev.lb) this.toggleBulletTime();
      if (rb && !prev.rb) this.cycleCamMode();
      if (start && !prev.start) {
        this._callbacks.restart?.();
        this._emitAction('restart');
      }
      this._prevGpButtons.set(i, { lb, rb, start });
    }
    return { pitch, roll, tuck, flare };
  }

  sample(dt = 1 / 60) {
    const safeDt = Number.isFinite(dt) && dt > 0 ? Math.min(dt, 0.1) : 0;

    // 1. Keyboard (matches FlightSim controls: S/Down=+1 pitch, W/Up=-1 pitch, D/Right=+1 roll, A/Left=-1 roll)
    const kbPitch =
      Number(this._hasKey('KeyS', 's', 'S', 'ArrowDown')) -
      Number(this._hasKey('KeyW', 'w', 'W', 'ArrowUp'));
    const kbRoll =
      Number(this._hasKey('KeyD', 'd', 'D', 'ArrowRight')) -
      Number(this._hasKey('KeyA', 'a', 'A', 'ArrowLeft'));
    const kbTuck = Number(this._hasKey('ShiftLeft', 'ShiftRight', 'Shift'));
    const kbFlare = Number(this._hasKey('Space', ' '));
    const kbBoost = Number(this._hasKey('KeyE', 'e', 'E'));

    // 2. Pointer / Trackpad drag or explicit glide with deadzone + exponential curve + light smoothing
    const pActive = this.pointerSteer && (this._dragging || this.pointerGlide);
    const pRollTarget = pActive ? applyResponseCurve(this._pointerRawX, this.pointerDeadzone, this.pointerExponent) : 0;
    const pPitchTarget = pActive ? applyResponseCurve(this._pointerRawY, this.pointerDeadzone, this.pointerExponent) : 0;
    if (safeDt > 0) {
      const alpha = 1 - Math.exp(-safeDt * 18.0);
      this._pointerRoll += (pRollTarget - this._pointerRoll) * alpha;
      this._pointerPitch += (pPitchTarget - this._pointerPitch) * alpha;
      if (!pActive && Math.abs(this._pointerRoll) < 1e-4) this._pointerRoll = 0;
      if (!pActive && Math.abs(this._pointerPitch) < 1e-4) this._pointerPitch = 0;
    } else {
      this._pointerRoll = pRollTarget;
      this._pointerPitch = pPitchTarget;
    }

    // 3. Gamepad API
    const gp = this._pollGamepads();

    // Combine inputs (clamp strictly to FlightSim contract bounds)
    const pitch = clamp(kbPitch + this._pointerPitch + gp.pitch, -1, 1);
    const roll = clamp(kbRoll + this._pointerRoll + gp.roll, -1, 1);
    const tuck = clamp(Math.max(kbTuck, gp.tuck), 0, 1);
    const flare = clamp(Math.max(kbFlare, gp.flare), 0, 1);
    this.boost = clamp(kbBoost, 0, 1);

    const active = Boolean(
      Math.abs(pitch) > 1e-4 ||
      Math.abs(roll) > 1e-4 ||
      tuck > 1e-4 ||
      flare > 1e-4 ||
      this.boost > 1e-4
    );

    const timeScale = this._bulletTime ? this.bulletTimeScale : 1.0;

    this.last = { pitch, roll, tuck, flare, active, timeScale };
    return { pitch, roll, tuck, flare, active, timeScale };
  }
}
