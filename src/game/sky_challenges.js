// Wing Canyon (风峡翼装) — src/game/sky_challenges.js
// 1) FreeLookController: 360° spherical orbit (Chase) & 360° head-turn (Helmet POV) + wheel zoom + SDF rock guard
// 2) SkyChallengeSystem: 4 playable modes (3D Aerial Slalom Rings, Rival Race, Thermal Free-Explore & Pure Zen)
//    with true 3D perspective projection onto the transparent AR overlay canvas.

import { clamp, mix, smoothstep, spineX, idealFlightZ, canyonHalfWidth } from '../track_path.js';

export const GAME_MODES = Object.freeze([
  { id: 'rings', label: '🎯 穿环挑战', short: '穿环挑战', thermal: false, desc: '瞄准 18 道 3D 空中光环中心穿过，冲击完美连击与天生桥王牌门' },
  { id: 'race', label: '🏁 峡湾竞速', short: '峡湾竞速', thermal: false, desc: '追踪并击败 AI 对手 Soren，解锁暴风裂谷与最佳幽灵残影' },
  { id: 'explore', label: '🔥 自由探索', short: '自由探索', thermal: true, desc: '无限热气流 + 10 座螺旋上升气流柱，收集 12 枚山巅与外海高空星环' },
  { id: 'zen', label: '📷 纯享观景', short: '纯享观景', thermal: true, desc: '隐藏所有 3D 标记，开启无限热气流与 360° 自由视角沉浸漫游' },
]);

export const LIGHTING_PRESETS = Object.freeze({
  day: { id: 'day', label: '☀️ 晴朗日光', dayMix: 0.74, giLift: 0.94, gain: 0.96 },
  golden: { id: 'golden', label: '🌅 暖金夕照', dayMix: 0.36, giLift: 0.80, gain: 0.86 },
  cinema: { id: 'cinema', label: '🎬 电影高反差', dayMix: 0.08, giLift: 0.58, gain: 0.72 },
});

const TAU = Math.PI * 2;
const vCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vNorm = (v, fb = [0, 1, 0]) => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-6 ? [v[0] / l, v[1] / l, v[2] / l] : fb.slice();
};

function isUiTarget(target) {
  if (!target || typeof target !== 'object') return false;
  const tag = typeof target.tagName === 'string' ? target.tagName.toUpperCase() : '';
  if (['BUTTON', 'A', 'INPUT', 'SELECT', 'TEXTAREA', 'LABEL'].includes(tag)) return true;
  if (typeof target.closest === 'function') {
    return Boolean(target.closest('button, a, input, select, textarea, label, [role="button"], [data-ui]'));
  }
  return false;
}

// ============================================================================
// 1. 360° Mouse Free-Look & Orbit Zoom Controller
// ============================================================================
export class FreeLookController {
  constructor(options = {}) {
    this.mouseMode = options.mouseMode || 'look'; // 'look' (left+right drag looks) | 'steer' (right-drag / Alt looks)
    this.autoReturn = Boolean(options.autoReturn ?? false);
    this.sensitivity = options.sensitivity ?? 0.0052;
    this.enabled = true;
    this.hoverLook = false;

    this.targetYaw = 0;
    this.targetPitch = 0;
    this.targetZoom = 1.0;
    this.yaw = 0;
    this.pitch = 0;
    this.zoom = 1.0;

    this._dragging = false;
    this._pointerId = null;
    this._lastX = 0;
    this._lastY = 0;
    this._hoverInit = false;
    this._idleSec = 0;
    this._canvas = null;
    this._win = null;
    this._handlers = null;
    this.onStateChange = options.onStateChange ?? null;
  }

  get isLooking() {
    return this._dragging || this.hoverLook || Math.abs(this.yaw) > 0.015 || Math.abs(this.pitch) > 0.015 || Math.abs(this.zoom - 1) > 0.04;
  }

  setMouseMode(mode) {
    this.mouseMode = mode === 'steer' ? 'steer' : 'look';
    if (this.mouseMode === 'steer' && this._dragging) this._dragging = false;
    this.onStateChange?.();
    return this.mouseMode;
  }

  setHoverLook(on) {
    const next = Boolean(on);
    this.hoverLook = next;
    this._hoverInit = false;
    if (this._canvas) {
      if (next && typeof this._canvas.requestPointerLock === 'function') {
        try { this._canvas.requestPointerLock(); } catch (_) {}
      } else if (!next && typeof document !== 'undefined' && document.pointerLockElement === this._canvas) {
        try { document.exitPointerLock?.(); } catch (_) {}
      }
    }
    this.onStateChange?.();
    return this.hoverLook;
  }

  toggleHoverLook() {
    return this.setHoverLook(!this.hoverLook);
  }

  recenter(instant = false) {
    this.targetYaw = 0;
    this.targetPitch = 0;
    this.targetZoom = 1.0;
    if (instant) {
      this.yaw = 0;
      this.pitch = 0;
      this.zoom = 1.0;
    }
    this.onStateChange?.();
  }

  nudge(dYaw = 0, dPitch = 0, zoomFactor = 1) {
    this.targetYaw += dYaw;
    this.targetPitch = clamp(this.targetPitch + dPitch, -1.32, 1.38);
    this.targetZoom = clamp(this.targetZoom * zoomFactor, 0.56, 5.8);
    this._idleSec = 0;
  }

  attach(canvas, win = typeof window !== 'undefined' ? window : null) {
    this.detach();
    this._canvas = canvas;
    this._win = win;
    if (!canvas?.addEventListener) return;

    const onContextMenu = (e) => { e.preventDefault?.(); };
    const onDblClick = (e) => {
      if (!this.enabled || isUiTarget(e?.target)) return;
      this.recenter(false);
    };
    const onPointerDown = (e) => {
      if (!this.enabled || isUiTarget(e?.target)) return;
      const btn = typeof e.button === 'number' ? e.button : 0;
      const allowLeft = this.mouseMode === 'look' || Boolean(e.altKey);
      if (btn === 2 || btn === 1 || (btn === 0 && allowLeft)) {
        this._dragging = true;
        this._pointerId = e.pointerId ?? null;
        this._lastX = e.clientX ?? 0;
        this._lastY = e.clientY ?? 0;
        this._idleSec = 0;
        try { canvas.setPointerCapture?.(e.pointerId); } catch (_) {}
      }
    };
    const onPointerMove = (e) => {
      if (!this.enabled) return;
      const locked = typeof document !== 'undefined' && document.pointerLockElement === canvas;
      if (locked || (this.hoverLook && !isUiTarget(e?.target))) {
        let dx = 0, dy = 0;
        if (locked || typeof e.movementX === 'number') {
          dx = e.movementX || 0;
          dy = e.movementY || 0;
        } else if (this._hoverInit) {
          dx = (e.clientX ?? 0) - this._lastX;
          dy = (e.clientY ?? 0) - this._lastY;
        }
        this._lastX = e.clientX ?? 0;
        this._lastY = e.clientY ?? 0;
        this._hoverInit = true;
        if (dx || dy) this.nudge(dx * this.sensitivity * 0.85, -dy * this.sensitivity * 0.78, 1);
        return;
      }
      if (this._dragging) {
        if (this._pointerId !== null && e.pointerId != null && e.pointerId !== this._pointerId) return;
        const cx = e.clientX ?? 0, cy = e.clientY ?? 0;
        const dx = cx - this._lastX, dy = cy - this._lastY;
        this._lastX = cx;
        this._lastY = cy;
        this.nudge(dx * this.sensitivity, -dy * this.sensitivity * 0.88, 1);
      } else if (e?.altKey && !isUiTarget(e?.target)) {
        if (this._hoverInit) {
          this.nudge(((e.clientX ?? 0) - this._lastX) * this.sensitivity, -((e.clientY ?? 0) - this._lastY) * this.sensitivity * 0.85, 1);
        }
        this._lastX = e.clientX ?? 0;
        this._lastY = e.clientY ?? 0;
        this._hoverInit = true;
      } else {
        this._hoverInit = false;
      }
    };
    const onPointerUp = (e) => {
      if (!this._dragging) return;
      if (this._pointerId !== null && e?.pointerId != null && e.pointerId !== this._pointerId) return;
      this._dragging = false;
      this._pointerId = null;
    };
    const onWheel = (e) => {
      if (!this.enabled || isUiTarget(e?.target)) return;
      e.preventDefault?.();
      // Horizontal trackpad 2-finger swipe rotates yaw; vertical scroll / pinch zooms distance!
      if (Math.abs(e.deltaX) > Math.abs(e.deltaY) * 1.15 && !e.ctrlKey) {
        this.nudge(e.deltaX * 0.0038, 0, 1);
      } else {
        this.nudge(0, 0, Math.exp(clamp(e.deltaY, -160, 160) * 0.0014));
      }
    };
    const onLockChange = () => {
      if (typeof document !== 'undefined' && document.pointerLockElement !== canvas && this.hoverLook) {
        // Keep non-locked hoverLook active unless Esc turned it off via main
      }
    };

    this._handlers = { onContextMenu, onDblClick, onPointerDown, onPointerMove, onPointerUp, onWheel, onLockChange };
    canvas.addEventListener('contextmenu', onContextMenu);
    canvas.addEventListener('dblclick', onDblClick);
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    win?.addEventListener?.('pointerup', onPointerUp);
    if (typeof document !== 'undefined') document.addEventListener('pointerlockchange', onLockChange);
  }

  detach() {
    if (!this._handlers || !this._canvas) return;
    const h = this._handlers, c = this._canvas;
    c.removeEventListener('contextmenu', h.onContextMenu);
    c.removeEventListener('dblclick', h.onDblClick);
    c.removeEventListener('pointerdown', h.onPointerDown);
    c.removeEventListener('pointermove', h.onPointerMove);
    c.removeEventListener('pointerup', h.onPointerUp);
    c.removeEventListener('pointercancel', h.onPointerUp);
    c.removeEventListener('wheel', h.onWheel);
    this._win?.removeEventListener?.('pointerup', h.onPointerUp);
    if (typeof document !== 'undefined') document.removeEventListener('pointerlockchange', h.onLockChange);
    this._handlers = null;
    this._canvas = null;
  }

  apply(cam, pilotPos, track = null, dt = 1 / 60) {
    if (!cam) return cam;
    const safeDt = Number.isFinite(dt) ? clamp(dt, 0, 0.1) : 0;
    if (!this._dragging && !this.hoverLook) {
      this._idleSec += safeDt;
      if (this.autoReturn && this._idleSec > 1.35) {
        const kRet = 1 - Math.exp(-safeDt * 2.8);
        this.targetYaw += (0 - this.targetYaw) * kRet;
        this.targetPitch += (0 - this.targetPitch) * kRet;
      }
    }
    const k = safeDt > 0 ? 1 - Math.exp(-safeDt * 18.0) : 1;
    this.yaw += (this.targetYaw - this.yaw) * k;
    this.pitch += (this.targetPitch - this.pitch) * k;
    this.zoom += (this.targetZoom - this.zoom) * k;

    const activeAngle = Math.abs(this.yaw) > 1e-4 || Math.abs(this.pitch) > 1e-4;
    const activeZoom = Math.abs(this.zoom - 1.0) > 1e-3;
    if (!activeAngle && !activeZoom) return cam;

    const mode = cam.mode ?? 0;
    const f0 = vNorm(cam.fwd || [0, 1, 0]);
    const baseAz = Math.atan2(f0[0], f0[1]);
    const baseEl = Math.asin(clamp(f0[2], -0.985, 0.985));

    if (mode === 1) {
      // First-Person Helmet Visor 360° Head-Turn Look
      const yawClamped = clamp(this.yaw, -2.85, 2.85);
      const az = baseAz + yawClamped;
      const el = clamp(baseEl + this.pitch, -1.36, 1.36);
      const ce = Math.cos(el);
      const fwd = vNorm([Math.sin(az) * ce, Math.cos(az) * ce, Math.sin(el)], f0);
      const right = vNorm(vCross(fwd, [0, 0, 1]), [Math.cos(az), -Math.sin(az), 0]);
      const up = vNorm(vCross(right, fwd), [0, 0, 1]);
      const fovYRad = clamp((cam.fovYRad ?? 1.45) * clamp(this.zoom, 0.72, 1.22), 0.55, 1.85);
      return { ...cam, fwd, right, up, fovYRad };
    }

    if (mode === 2) {
      // Telephoto Cinema pan & zoom offset
      const az = baseAz + this.yaw * 0.45;
      const el = clamp(baseEl + this.pitch * 0.45, -1.32, 1.32);
      const ce = Math.cos(el);
      const fwd = vNorm([Math.sin(az) * ce, Math.cos(az) * ce, Math.sin(el)], f0);
      const right = vNorm(vCross(fwd, [0, 0, 1]), [Math.cos(az), -Math.sin(az), 0]);
      const up = vNorm(vCross(right, fwd), [0, 0, 1]);
      const fovYRad = clamp((cam.fovYRad ?? 0.65) * clamp(this.zoom, 0.55, 1.65), 0.28, 1.45);
      return { ...cam, fwd, right, up, fovYRad };
    }

    // Mode 0 (Action Chase): 360° Spherical Drone Orbit around Pilot + Wheel Zoom + Rock Clearance
    const p = pilotPos || cam.pos;
    const baseRel = [cam.pos[0] - p[0], cam.pos[1] - p[1], cam.pos[2] - p[2]];
    const baseDist = Math.hypot(baseRel[0], baseRel[1], baseRel[2]) || 3.35;
    const dist = clamp(baseDist * this.zoom, 1.85, 24.0);

    const az = baseAz + this.yaw;
    const el = clamp(baseEl + this.pitch, -1.34, 1.36);
    const ce = Math.cos(el);
    const lookDir = vNorm([Math.sin(az) * ce, Math.cos(az) * ce, Math.sin(el)], f0);

    // Smoothly blend between exact framed shoulder offset at (yaw=0,pitch=0) and spherical orbit target
    const orbitW = clamp(Math.hypot(this.yaw, this.pitch) / 0.28, 0, 1);
    const center = [p[0], p[1], p[2] + 0.22];
    const spherePos = [center[0] - lookDir[0] * dist, center[1] - lookDir[1] * dist, center[2] - lookDir[2] * dist];
    const zoomedBasePos = [p[0] + (baseRel[0] / baseDist) * dist, p[1] + (baseRel[1] / baseDist) * dist, p[2] + (baseRel[2] / baseDist) * dist];
    let pos = [
      mix(zoomedBasePos[0], spherePos[0], orbitW),
      mix(zoomedBasePos[1], spherePos[1], orbitW),
      mix(zoomedBasePos[2], spherePos[2], orbitW),
    ];

    if (track?.rockSignedDistance) {
      const sd = track.rockSignedDistance(pos[0], pos[1], pos[2]);
      if (sd && sd.dist < 1.55) {
        const push = 1.55 - sd.dist;
        pos = [pos[0] + sd.nx * push, pos[1] + sd.ny * push, pos[2] + sd.nz * push];
      }
    }

    const aimPoint = [
      mix(cam.pos[0] + f0[0] * (baseDist + 6.0), center[0] + lookDir[0] * 1.4, orbitW),
      mix(cam.pos[1] + f0[1] * (baseDist + 6.0), center[1] + lookDir[1] * 1.4, orbitW),
      mix(cam.pos[2] + f0[2] * (baseDist + 6.0), center[2] + lookDir[2] * 1.4, orbitW),
    ];
    const fwd = vNorm(orbitW > 0.85 ? lookDir : [aimPoint[0] - pos[0], aimPoint[1] - pos[1], aimPoint[2] - pos[2]], lookDir);
    const right = vNorm(vCross(fwd, [0, 0, 1]), [Math.cos(az), -Math.sin(az), 0]);
    const up = vNorm(vCross(right, fwd), [0, 0, 1]);
    return { ...cam, pos, fwd, right, up };
  }
}

// ============================================================================
// 2. Deterministic Flight-Line Helper & Rock-Safe Course Generator
// ============================================================================
function baseFlightLine(y) {
  const inset = mix(11, 15, smoothstep(960, 1260, y));
  const wall =
    (0.89 * canyonHalfWidth(y) - inset) * smoothstep(0, 390, y) * (1 - smoothstep(1500, 1850, y)) +
    4 * smoothstep(20, 200, y);
  const offset = wall + 40 * smoothstep(2020, 2400, y) * (1 - smoothstep(2600, 3150, y));
  const x = spineX(y) + offset;
  const dive = idealFlightZ(y) - 30 * Math.exp(-(((y - 1920) / 245) ** 2));
  const z = mix(dive, 698 - 0.212 * (y - 1920) - 0.121 * Math.max(0, y - 2310), smoothstep(1880, 2000, y));
  return [x, y, z];
}

function liftClearOfRock(track, pos, minClear = 13.5) {
  let [x, y, z] = pos;
  for (let iter = 0; iter < 12; iter++) {
    const sd = track.rockSignedDistance(x, y, z);
    if (sd.dist >= minClear) break;
    const push = minClear - sd.dist + 1.0;
    x += sd.nx * push;
    y += sd.ny * push;
    z += Math.max(0.35, sd.nz) * push;
  }
  return [x, y, z];
}

function buildSlalomRings(track) {
  // 18 thrilling 3D rings down the 4.15km fjord canyon: opening line, wall carves, waterfall mist, Kjerag Arch megagate, thermal boost, bay finale
  const specs = [
    { y: 175, dx: 0, dz: 0, r: 10.5, kind: 'gold', pts: 300, name: '起跳加速门' },
    { y: 360, dx: 0, dz: -1, r: 10.5, kind: 'gold', pts: 300, name: '东壁切入环' },
    { y: 565, dx: -10, dz: 2, r: 10.5, kind: 'gold', pts: 350, name: '花岗岩掠壁环' },
    { y: 785, dx: -18, dz: 4, r: 11.0, kind: 'cyan', pts: 550, name: '峡谷回旋特技环' },
    { y: 985, dx: -26, dz: 5, r: 11.0, kind: 'gold', pts: 400, name: '窄峡俯冲环' },
    { y: 1125, dx: -34, dz: 6, r: 12.5, kind: 'cyan', pts: 650, name: '一号瀑布水雾环' },
    { y: 1330, dx: -12, dz: 2, r: 10.5, kind: 'gold', pts: 350, name: '松林掠冠环' },
    { y: 1545, dx: 2, dz: 0, r: 10.5, kind: 'gold', pts: 400, name: '天生桥进近环' },
    { y: 1740, dx: 0, dz: -1, r: 10.5, kind: 'gold', pts: 450, name: '拱桥瞄准门' },
    { y: 1920, arch: true, r: 13.5, kind: 'arch', pts: 1500, name: '谢拉格天生桥王牌门' },
    { y: 2130, dx: 4, dz: 2, r: 11.0, kind: 'boost', pts: 500, name: '出洞热气流加速环' },
    { y: 2355, dx: 12, dz: 4, r: 11.0, kind: 'gold', pts: 400, name: '河谷激流环' },
    { y: 2580, dx: 18, dz: 2, r: 12.5, kind: 'cyan', pts: 650, name: '二号海湾瀑布环' },
    { y: 2840, dx: -6, dz: 4, r: 11.5, kind: 'gold', pts: 400, name: '海岸花岗岩门' },
    { y: 3110, dx: -18, dz: 6, r: 11.5, kind: 'boost', pts: 550, name: '峡湾口热气流冲刺环' },
    { y: 3390, dx: 10, dz: 5, r: 12.0, kind: 'cyan', pts: 600, name: '海蚀柱回旋环' },
    { y: 3680, dx: 0, dz: 8, r: 12.5, kind: 'gold', pts: 500, name: '金辉掠海门' },
    { y: 3960, dx: 0, dz: 14, r: 14.5, kind: 'finale', pts: 1000, name: '峡湾终点凯旋门' },
  ];

  return specs.map((sp, idx) => {
    let pos, fwd;
    if (sp.arch) {
      const a = track.spineAt(track.arch.s);
      const zClear = a.zFloor + track.arch.zOffsetAboveFloor - 21;
      pos = liftClearOfRock(track, [a.x, a.y, zClear], 11.5);
      fwd = vNorm([a.tx, a.ty, -0.18]);
    } else {
      const p0 = baseFlightLine(sp.y);
      const p1 = baseFlightLine(sp.y + 16);
      pos = liftClearOfRock(track, [p0[0] + (sp.dx || 0), p0[1], p0[2] + (sp.dz || 0)], 13.0);
      fwd = vNorm([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]);
    }
    const right = vNorm(vCross(fwd, [0, 0, 1]), [1, 0, 0]);
    const up = vNorm(vCross(right, fwd), [0, 0, 1]);
    return {
      index: idx,
      id: `ring-${idx + 1}`,
      name: sp.name,
      kind: sp.kind,
      points: sp.pts,
      pos,
      fwd,
      right,
      up,
      radius: sp.r,
      s: track.projectSU(...pos).s,
      passed: false,
      missed: false,
      perfect: false,
      burstAge: -1,
    };
  });
}

function buildExploreCourse(track) {
  // 10 visible 3D Spiraling Thermal Updraft Pillars + 12 High-Altitude Summit, Arch-Crown & Sea-Stack Exploration Sky Rings
  const pillarS = [320, 760, 1180, 1620, 2040, 2480, 2920, 3360, 3760, 4120];
  const pillars = pillarS.map((s, idx) => {
    const sp = track.spineAt(s);
    const uOff = (idx % 2 === 0 ? 1 : -1) * Math.min(sp.halfWidth * 0.36, 48);
    const baseZ = Math.max(sp.zFloor + 18, 12);
    const base = liftClearOfRock(track, [sp.x + sp.rx * uOff, sp.y + sp.ry * uOff, baseZ + 22], 16.0);
    return {
      id: `thermal-${idx + 1}`,
      pos: [base[0], base[1], Math.max(4, base[2] - 18)],
      topZ: Math.max(base[2] + 460, sp.zIdeal + 340),
      radius: 30,
      liftBoost: 1.0,
    };
  });

  const gemSpecs = [
    { s: 220, u: -22, zOff: 95, name: '谢拉格云端峰顶星环' },
    { s: 640, u: 28, zOff: 135, name: '东壁雪线高空星环' },
    { s: 1120, u: -26, zOff: 110, name: '飞瀑源头悬崖星环' },
    { s: 1560, u: 22, zOff: 145, name: '双峰鞍部热气流星环' },
    { s: 1920, u: 0, zOff: 78, archTop: true, name: '天生桥拱顶凌空星环' },
    { s: 1920, u: 0, zOff: -21, archUnder: true, name: '天生桥桥洞穿针星环' },
    { s: 2340, u: -34, zOff: 120, name: '松林峡谷高空星环' },
    { s: 2580, u: 44, zOff: 95, name: '海湾飞瀑水雾星环' },
    { s: 3060, u: -75, zOff: 130, name: '西海岸岬角星环' },
    { s: 3340, u: -135, zAbs: 64, name: '一号外海孤岛掠海星环' },
    { s: 3600, u: 145, zAbs: 68, name: '二号海蚀石柱星环' },
    { s: 3940, u: -30, zAbs: 185, name: '黄金落日海湾高空星环' },
  ];

  const rings = gemSpecs.map((g, idx) => {
    const sp = track.spineAt(g.s);
    let z = g.zAbs !== undefined ? g.zAbs : sp.zIdeal + g.zOff;
    if (g.archTop) z = sp.zFloor + track.arch.zOffsetAboveFloor + 34;
    if (g.archUnder) z = sp.zFloor + track.arch.zOffsetAboveFloor - 21;
    const rawPos = [sp.x + sp.rx * g.u, sp.y + sp.ry * g.u, z];
    const pos = liftClearOfRock(track, rawPos, 13.0);
    const fwd = vNorm([sp.tx, sp.ty, 0]);
    const right = vNorm(vCross(fwd, [0, 0, 1]), [1, 0, 0]);
    const up = vNorm(vCross(right, fwd), [0, 0, 1]);
    return {
      index: idx,
      id: `gem-${idx + 1}`,
      name: g.name,
      kind: g.archUnder ? 'arch' : idx % 3 === 0 ? 'cyan' : 'gold',
      points: 800,
      pos,
      fwd,
      right,
      up,
      radius: 14.0,
      s: g.s,
      passed: false,
      missed: false,
      perfect: false,
      burstAge: -1,
    };
  });

  return { rings, pillars };
}

// ============================================================================
// 3. SkyChallengeSystem — Gameplay Logic + 3D Perspective Canvas2D AR Renderer
// ============================================================================
function project3D(vp, x, y, z, wPx, hPx) {
  const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
  const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
  const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
  if (cw <= 0.15) return null;
  return [(cx / cw * 0.5 + 0.5) * wPx, (0.5 - cy / cw * 0.5) * hPx, cw];
}

const RING_PALETTE = {
  gold: { stroke: '#ffd17a', glow: 'rgba(255, 166, 62, 0.72)', core: '#fff3d1', badge: '🎯 航线光环' },
  cyan: { stroke: '#7ceeff', glow: 'rgba(56, 210, 255, 0.74)', core: '#e6fcff', badge: '💧 特技高分环' },
  arch: { stroke: '#ff9d5c', glow: 'rgba(255, 102, 36, 0.85)', core: '#fff0d6', badge: '🏔 天生桥王牌门 +1500' },
  boost: { stroke: '#7dffb3', glow: 'rgba(46, 238, 138, 0.78)', core: '#e8fff2', badge: '⚡ 热气流加速环' },
  finale: { stroke: '#ffe380', glow: 'rgba(255, 200, 55, 0.86)', core: '#ffffff', badge: '🏁 峡湾终点门 +1000' },
};

export class SkyChallengeSystem {
  constructor(track, mode = 'rings', callbacks = {}) {
    this.callbacks = callbacks;
    this.mode = GAME_MODES.some((m) => m.id === mode) ? mode : 'rings';
    this.setTrack(track);
  }

  setTrack(track) {
    this.track = track;
    this.reset();
  }

  setMode(mode) {
    if (!GAME_MODES.some((m) => m.id === mode)) return this.mode;
    this.mode = mode;
    this.reset();
    return this.mode;
  }

  cycleMode() {
    const idx = GAME_MODES.findIndex((m) => m.id === this.mode);
    return this.setMode(GAME_MODES[(idx + 1) % GAME_MODES.length].id);
  }

  reset() {
    this.bonusScore = 0;
    this.ringCombo = 0;
    this.bestCombo = 0;
    this.clearedCount = 0;
    this.perfectCount = 0;
    this.activeThermalBoost = 0;
    this._inThermalPillar = false;
    this._prevPos = null;
    this._popups = [];
    if (!this.track) {
      this.rings = [];
      this.pillars = [];
      return;
    }
    if (this.mode === 'rings') {
      this.rings = buildSlalomRings(this.track);
      this.pillars = [];
    } else if (this.mode === 'explore') {
      const c = buildExploreCourse(this.track);
      this.rings = c.rings;
      this.pillars = c.pillars;
    } else {
      this.rings = [];
      this.pillars = [];
    }
  }

  nextActiveRing(pilotPos = null) {
    if (!this.rings.length) return null;
    if (this.mode === 'explore' && pilotPos) {
      let best = null, bestD = Infinity;
      for (const r of this.rings) {
        if (r.passed) continue;
        const d = Math.hypot(r.pos[0] - pilotPos[0], r.pos[1] - pilotPos[1], r.pos[2] - pilotPos[2]);
        if (d < bestD) { bestD = d; best = r; }
      }
      return best;
    }
    return this.rings.find((r) => !r.passed && !r.missed) || null;
  }

  summary(pilotPos = null) {
    const total = this.rings.length;
    const nxt = this.nextActiveRing(pilotPos);
    const nextDist = nxt && pilotPos ? Math.hypot(nxt.pos[0] - pilotPos[0], nxt.pos[1] - pilotPos[1], nxt.pos[2] - pilotPos[2]) : null;
    return {
      mode: this.mode,
      cleared: this.clearedCount,
      total,
      combo: this.ringCombo,
      perfects: this.perfectCount,
      bonusScore: this.bonusScore,
      inThermal: this._inThermalPillar,
      nextName: nxt?.name || null,
      nextDist,
    };
  }

  update(view, dt) {
    if (!view || dt <= 0 || view.crashed) {
      this.activeThermalBoost = 0;
      this._inThermalPillar = false;
      return this.summary(view?.pos);
    }
    const p = view.pos;
    const prev = this._prevPos || p;

    // Advance burst & floating popup timers
    for (const r of this.rings) {
      if (r.burstAge >= 0) r.burstAge += dt;
    }
    for (let i = this._popups.length - 1; i >= 0; i--) {
      this._popups[i].age += dt;
      if (this._popups[i].age > 1.45) this._popups.splice(i, 1);
    }

    // 1. Check 3D Spiraling Thermal Updraft Pillars (in explore mode)
    let pillarBoost = 0;
    let insideAnyPillar = false;
    for (const pil of this.pillars) {
      const dH = Math.hypot(p[0] - pil.pos[0], p[1] - pil.pos[1]);
      if (dH <= pil.radius && p[2] >= pil.pos[2] - 10 && p[2] <= pil.topZ + 40) {
        insideAnyPillar = true;
        pillarBoost = Math.max(pillarBoost, 0.95 * (1 - 0.35 * (dH / pil.radius)));
      }
    }
    if (insideAnyPillar && !this._inThermalPillar) {
      this.callbacks.onThermalCatch?.();
    }
    this._inThermalPillar = insideAnyPillar;
    this.activeThermalBoost = Math.max(pillarBoost, Math.max(0, this.activeThermalBoost - dt * 0.75));

    // 2. Check 3D Ring Plane Crossings & Proximity Capture
    for (const r of this.rings) {
      if (r.passed || r.missed) continue;
      const d0x = prev[0] - r.pos[0], d0y = prev[1] - r.pos[1], d0z = prev[2] - r.pos[2];
      const d1x = p[0] - r.pos[0], d1y = p[1] - r.pos[1], d1z = p[2] - r.pos[2];
      const n0 = d0x * r.fwd[0] + d0y * r.fwd[1] + d0z * r.fwd[2];
      const n1 = d1x * r.fwd[0] + d1y * r.fwd[1] + d1z * r.fwd[2];
      const distNow = Math.hypot(d1x, d1y, d1z);

      let hit = false;
      let radial = distNow;
      if ((n0 <= 0 && n1 >= 0) || (this.mode === 'explore' && n0 >= 0 && n1 <= 0)) {
        const denom = Math.abs(n1 - n0);
        const f = denom > 1e-5 ? clamp(-n0 / (n1 - n0), 0, 1) : 0.5;
        const ix = mix(d0x, d1x, f), iy = mix(d0y, d1y, f), iz = mix(d0z, d1z, f);
        const along = ix * r.fwd[0] + iy * r.fwd[1] + iz * r.fwd[2];
        radial = Math.sqrt(Math.max(0, ix * ix + iy * iy + iz * iz - along * along));
        if (radial <= r.radius * 1.18) hit = true;
      } else if (distNow <= r.radius * 0.88) {
        radial = distNow;
        hit = true;
      }

      if (hit) {
        r.passed = true;
        r.burstAge = 0;
        r.perfect = radial <= r.radius * 0.44;
        this.clearedCount++;
        this.ringCombo++;
        this.bestCombo = Math.max(this.bestCombo, this.ringCombo);
        if (r.perfect) this.perfectCount++;
        const mult = 1 + Math.min(2.0, (this.ringCombo - 1) * 0.25);
        const pts = Math.round(r.points * (r.perfect ? 1.5 : 1.0) * mult);
        this.bonusScore += pts;
        if (r.kind === 'boost') this.activeThermalBoost = 1.0;

        this._popups.push({
          pos: r.pos.slice(),
          title: r.perfect ? `PERFECT 完美穿环! +${pts}` : `${r.name} +${pts}`,
          sub: this.ringCombo >= 2 ? `🔥 ${this.ringCombo} 连击达成!` : (r.kind === 'boost' ? '⚡ 获得热气流加速!' : ''),
          perfect: r.perfect,
          age: 0,
        });
        this.callbacks.onRingPass?.({ ring: r, points: pts, combo: this.ringCombo, perfect: r.perfect, cleared: this.clearedCount, total: this.rings.length });
      } else if (this.mode === 'rings' && n1 > 34 && (view.s - r.s) > 45) {
        r.missed = true;
        this.ringCombo = 0;
      }
    }

    this._prevPos = p.slice();
    return this.summary(p);
  }

  // --------------------------------------------------------------------------
  // True 3D Perspective Overlay Renderer (Canvas 2D over WebGPU canvas)
  // --------------------------------------------------------------------------
  renderAR(ctx, wPx, hPx, vp, camPos, view, timeSec = 0) {
    if (!ctx) return;
    ctx.clearRect(0, 0, wPx, hPx);
    if (this.mode === 'zen' || !vp || !camPos || !view) return;

    const dpr = clamp(wPx / 1440, 0.75, 1.8);
    const pPos = view.pos;

    // 1. Render 3D Spiraling Thermal Updraft Pillars (in Explore mode)
    if (this.pillars.length) {
      for (const pil of this.pillars) {
        const dist = Math.hypot(pil.pos[0] - camPos[0], pil.pos[1] - camPos[1]);
        if (dist > 2600) continue;
        const alpha = clamp(1 - (dist - 1400) / 1200, 0.14, 0.68);
        ctx.save();
        for (let strand = 0; strand < 2; strand++) {
          ctx.beginPath();
          let started = false;
          for (let k = 0; k <= 26; k++) {
            const frac = k / 26;
            const z = mix(pil.pos[2], Math.min(pil.topZ, pil.pos[2] + 420), frac);
            const ang = frac * TAU * 2.5 - timeSec * 1.8 + strand * Math.PI;
            const rad = pil.radius * (0.55 + 0.35 * Math.sin(frac * Math.PI));
            const pr = project3D(vp, pil.pos[0] + Math.cos(ang) * rad, pil.pos[1] + Math.sin(ang) * rad, z, wPx, hPx);
            if (!pr) { started = false; continue; }
            if (!started) { ctx.moveTo(pr[0], pr[1]); started = true; }
            else ctx.lineTo(pr[0], pr[1]);
          }
          ctx.strokeStyle = strand === 0 ? `rgba(130, 245, 195, ${alpha * 0.55})` : `rgba(255, 214, 130, ${alpha * 0.42})`;
          ctx.lineWidth = 2.2 * dpr;
          ctx.stroke();
        }
        const labelP = project3D(vp, pil.pos[0], pil.pos[1], clamp(pPos[2], pil.pos[2] + 35, pil.topZ - 30), wPx, hPx);
        if (labelP && dist < 1150 && labelP[0] > 40 && labelP[0] < wPx - 40 && labelP[1] > 40 && labelP[1] < hPx - 40) {
          ctx.font = `600 ${Math.round(11 * dpr)}px "Inter","PingFang SC",sans-serif`;
          ctx.textAlign = 'center';
          ctx.fillStyle = `rgba(165, 255, 212, ${clamp(alpha + 0.2, 0.3, 0.9)})`;
          ctx.fillText(`🌀 热气流柱 · ${Math.round(dist)}m`, labelP[0], labelP[1]);
        }
        ctx.restore();
      }
    }

    // 2. Flight-path lead dots from pilot toward the next active 3D ring
    const nextRing = this.nextActiveRing(pPos);
    if (nextRing && this.mode === 'rings') {
      const distToNext = Math.hypot(nextRing.pos[0] - pPos[0], nextRing.pos[1] - pPos[1], nextRing.pos[2] - pPos[2]);
      if (distToNext > 24 && distToNext < 650) {
        ctx.save();
        for (let i = 1; i <= 5; i++) {
          const f = ((i + (timeSec * 2.2) % 1) / 6.2);
          if (f >= 0.96) continue;
          const gx = mix(pPos[0], nextRing.pos[0], f);
          const gy = mix(pPos[1], nextRing.pos[1], f);
          const gz = mix(pPos[2], nextRing.pos[2], f) + Math.sin(f * Math.PI) * 2.5;
          const pr = project3D(vp, gx, gy, gz, wPx, hPx);
          if (!pr) continue;
          const rPx = clamp((240 / pr[2]) * dpr, 1.8, 5.5);
          ctx.beginPath();
          ctx.arc(pr[0], pr[1], rPx, 0, TAU);
          ctx.fillStyle = `rgba(255, 218, 138, ${(1 - f) * 0.55})`;
          ctx.fill();
        }
        ctx.restore();
      }
    }

    // 3. Render 3D Perspective Aerial Rings (sorted far-to-near)
    if (this.rings.length) {
      const drawList = [];
      for (const r of this.rings) {
        if (r.missed) continue;
        if (r.passed && (r.burstAge < 0 || r.burstAge > 0.72)) continue;
        const d = Math.hypot(r.pos[0] - camPos[0], r.pos[1] - camPos[1], r.pos[2] - camPos[2]);
        if (d > (this.mode === 'explore' ? 2800 : 1450)) continue;
        drawList.push({ r, d });
      }
      drawList.sort((a, b) => b.d - a.d);

      for (const { r, d } of drawList) {
        const isNext = nextRing && r.id === nextRing.id;
        const pal = RING_PALETTE[r.kind] || RING_PALETTE.gold;
        const burst = r.passed ? clamp(r.burstAge / 0.72, 0, 1) : 0;
        const radScale = r.passed ? 1 + burst * 0.85 : isNext ? 1 + 0.035 * Math.sin(timeSec * 4.5) : 1;
        const rad = r.radius * radScale;
        const fade = r.passed
          ? (1 - burst) * (1 - burst)
          : clamp(1 - (d - 650) / (this.mode === 'explore' ? 2150 : 800), 0.18, 1.0) * (isNext ? 1.0 : 0.68);

        const segs = d < 350 ? 44 : 28;
        const pts = [];
        let ok = true;
        for (let k = 0; k <= segs; k++) {
          const a = (k / segs) * TAU;
          const ca = Math.cos(a) * rad, sa = Math.sin(a) * rad;
          const wx = r.pos[0] + r.right[0] * ca + r.up[0] * sa;
          const wy = r.pos[1] + r.right[1] * ca + r.up[1] * sa;
          const wz = r.pos[2] + r.right[2] * ca + r.up[2] * sa;
          const pr = project3D(vp, wx, wy, wz, wPx, hPx);
          if (!pr) { ok = false; break; }
          pts.push(pr);
        }
        if (!ok || pts.length < 4) continue;

        ctx.save();
        ctx.globalAlpha = fade;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';

        // Outer soft HDR glow halo
        ctx.beginPath();
        pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
        ctx.strokeStyle = pal.glow;
        ctx.lineWidth = clamp((isNext ? 2100 : 1350) / d, 3.2, 18.0) * dpr;
        ctx.stroke();

        // Crisp bright metallic/neon core torus
        ctx.beginPath();
        pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
        ctx.strokeStyle = r.passed && r.perfect ? '#9effc8' : pal.core;
        ctx.lineWidth = clamp((isNext ? 680 : 440) / d, 1.4, 5.2) * dpr;
        ctx.stroke();

        // Rotating inner bullseye ticks on the active target ring
        if (isNext && !r.passed && d < 780) {
          const innerR = rad * 0.42;
          for (let q = 0; q < 4; q++) {
            const a0 = timeSec * 1.3 + q * (Math.PI * 0.5);
            const pA = project3D(
              vp,
              r.pos[0] + (r.right[0] * Math.cos(a0) + r.up[0] * Math.sin(a0)) * innerR,
              r.pos[1] + (r.right[1] * Math.cos(a0) + r.up[1] * Math.sin(a0)) * innerR,
              r.pos[2] + (r.right[2] * Math.cos(a0) + r.up[2] * Math.sin(a0)) * innerR,
              wPx, hPx,
            );
            const pB = project3D(
              vp,
              r.pos[0] + (r.right[0] * Math.cos(a0 + 0.35) + r.up[0] * Math.sin(a0 + 0.35)) * innerR,
              r.pos[1] + (r.right[1] * Math.cos(a0 + 0.35) + r.up[1] * Math.sin(a0 + 0.35)) * innerR,
              r.pos[2] + (r.right[2] * Math.cos(a0 + 0.35) + r.up[2] * Math.sin(a0 + 0.35)) * innerR,
              wPx, hPx,
            );
            if (pA && pB) {
              ctx.beginPath();
              ctx.moveTo(pA[0], pA[1]);
              ctx.lineTo(pB[0], pB[1]);
              ctx.strokeStyle = pal.stroke;
              ctx.lineWidth = 2.0 * dpr;
              ctx.stroke();
            }
          }

          // Top label over active ring
          const topP = project3D(vp, r.pos[0], r.pos[1], r.pos[2] + rad + 4.5, wPx, hPx);
          if (topP) {
            const pDist = Math.round(Math.hypot(r.pos[0] - pPos[0], r.pos[1] - pPos[1], r.pos[2] - pPos[2]));
            ctx.font = `700 ${Math.round(12 * dpr)}px "Inter","PingFang SC",sans-serif`;
            ctx.textAlign = 'center';
            ctx.shadowColor = 'rgba(0,0,0,0.75)';
            ctx.shadowBlur = 6;
            ctx.fillStyle = pal.core;
            ctx.fillText(`${pal.badge} · ${pDist}m`, topP[0], topP[1]);
          }
        } else if (this.mode === 'explore' && !r.passed) {
          const cP = project3D(vp, r.pos[0], r.pos[1], r.pos[2] + rad + 5, wPx, hPx);
          if (cP && d < 1600) {
            ctx.font = `600 ${Math.round(11 * dpr)}px "Inter","PingFang SC",sans-serif`;
            ctx.textAlign = 'center';
            ctx.fillStyle = pal.core;
            ctx.fillText(`✦ ${Math.round(d)}m`, cP[0], cP[1]);
          }
        }
        ctx.restore();
      }
    }

    // 4. Rival Soren 3D Tactical Diamond Marker (in Race & Rings modes)
    if ((this.mode === 'race' || this.mode === 'rings') && view.rival && view.rival.visible !== false) {
      const rp = view.rival.pos;
      const pr = project3D(vp, rp[0], rp[1], rp[2] + 1.9, wPx, hPx);
      if (pr && pr[0] > 20 && pr[0] < wPx - 20 && pr[1] > 20 && pr[1] < hPx - 20) {
        const dist = Math.round(Math.hypot(rp[0] - pPos[0], rp[1] - pPos[1], rp[2] - pPos[2]));
        if (dist < 950) {
          ctx.save();
          const sz = 6.5 * dpr;
          ctx.translate(pr[0], pr[1]);
          ctx.beginPath();
          ctx.moveTo(0, -sz); ctx.lineTo(sz, 0); ctx.lineTo(0, sz); ctx.lineTo(-sz, 0); ctx.closePath();
          ctx.fillStyle = 'rgba(255, 94, 58, 0.88)';
          ctx.strokeStyle = '#ffe5d4';
          ctx.lineWidth = 1.6 * dpr;
          ctx.fill();
          ctx.stroke();
          ctx.font = `700 ${Math.round(11 * dpr)}px "Inter","PingFang SC",sans-serif`;
          ctx.textAlign = 'center';
          ctx.shadowColor = 'rgba(0,0,0,0.8)';
          ctx.shadowBlur = 5;
          ctx.fillStyle = '#ffd5c2';
          ctx.fillText(`SOREN · ${dist}m`, 0, -sz - 6 * dpr);
          ctx.restore();
        }
      }
    }

    // 5. Landmark 3D Pins in Race mode (Arch +1500, Waterfalls +500, Bay Touchdown Bullseye +1000)
    if (this.mode === 'race' && this.track) {
      const pins = [];
      const spA = this.track.spineAt(this.track.arch.s);
      pins.push({ pos: [spA.x, spA.y, spA.zFloor + this.track.arch.zOffsetAboveFloor - 18], label: '🏔 天生桥穿洞 +1,500' });
      this.track.waterfalls.forEach((wf, idx) => {
        const spW = this.track.spineAt(wf.s);
        pins.push({ pos: [spW.x + wf.uOffset * spW.rx, spW.y + wf.uOffset * spW.ry, 0.5 * (wf.zTop + wf.zBot)], label: `💧 ${idx + 1}号瀑布水雾 +500` });
      });
      const spF = this.track.spineAt(this.track.finishS);
      pins.push({ pos: [spF.x, spF.y, 12], label: '🎯 海湾开伞着陆靶心 +1,000' });

      for (const pin of pins) {
        const dist = Math.hypot(pin.pos[0] - pPos[0], pin.pos[1] - pPos[1], pin.pos[2] - pPos[2]);
        if (dist < 45 || dist > 1150) continue;
        const pr = project3D(vp, pin.pos[0], pin.pos[1], pin.pos[2], wPx, hPx);
        if (!pr || pr[0] < 40 || pr[0] > wPx - 40 || pr[1] < 40 || pr[1] > hPx - 40) continue;
        ctx.save();
        ctx.font = `600 ${Math.round(11.5 * dpr)}px "Inter","PingFang SC",sans-serif`;
        ctx.textAlign = 'center';
        ctx.shadowColor = 'rgba(0,0,0,0.82)';
        ctx.shadowBlur = 6;
        ctx.fillStyle = '#ffe5b4';
        ctx.fillText(`${pin.label} · ${Math.round(dist)}m`, pr[0], pr[1]);
        ctx.restore();
      }
    }

    // 6. Floating 3D Score / Perfect Popups
    for (const pop of this._popups) {
      const pr = project3D(vp, pop.pos[0], pop.pos[1], pop.pos[2] + 6 + pop.age * 12, wPx, hPx);
      const x = pr ? clamp(pr[0], wPx * 0.22, wPx * 0.78) : wPx * 0.5;
      const y = pr ? clamp(pr[1], hPx * 0.18, hPx * 0.72) : hPx * 0.30 - pop.age * 36;
      const alpha = 1 - smoothstep(0.75, 1.45, pop.age);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.textAlign = 'center';
      ctx.shadowColor = 'rgba(0,0,0,0.85)';
      ctx.shadowBlur = 8;
      ctx.font = `700 ${Math.round((pop.perfect ? 20 : 17) * dpr)}px "Inter","PingFang SC",sans-serif`;
      ctx.fillStyle = pop.perfect ? '#9effc6' : '#ffe09c';
      ctx.fillText(pop.title, x, y);
      if (pop.sub) {
        ctx.font = `600 ${Math.round(12.5 * dpr)}px "Inter","PingFang SC",sans-serif`;
        ctx.fillStyle = '#ffd08a';
        ctx.fillText(pop.sub, x, y + 20 * dpr);
      }
      ctx.restore();
    }
  }
}
