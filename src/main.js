// Wing Canyon (风峡翼装) — src/main.js   [owner: feat/v2-optics-loader-main]
// Orchestrator: byte-accurate chunked v1/v2 asset streaming (AssetLoader, GitHub Pages subpath safe),
// WingRenderer + PostPipeline + FxEmitter + FlightSim + CinemaDirector + FlightControls + WingSound +
// ProximityScorer / GhostRecorder / RunProgress + HudTelemetry + ClipRecorder + L4 offscreen QA hooks.
import { createTrack, RUN_CONFIGS } from './track_path.js';
import { FlightSim } from './sim/flight_world.js';
import { WingRenderer } from './gpu/renderer.js';
import { PostPipeline } from './gpu/post_pipeline.js';
import { FxEmitter } from './sim/fx_emitter.js';
import { WingSound } from './audio/sound.js';
import { ProximityScorer, GhostRecorder, RunProgress } from './game/proximity_ghost.js';
import { CinemaDirector } from './game/camera_director.js';
import { FreeLookController, SkyChallengeSystem, GAME_MODES, LIGHTING_PRESETS } from './game/sky_challenges.js';
import { FlightControls } from './ui/controls_input.js';
import { HudTelemetry } from './ui/hud_telemetry.js';
import { ClipRecorder } from './ui/clip_recorder.js';
import { AssetLoader } from './loader/asset_loader.js';
import { V2_LAYOUT_VERSION } from './contracts.js';

const LAYOUT_V1 = 'wingrenderer-v1';
const BASE = new URL('./', document.baseURI);
const url = (rel) => new URL(String(rel).replace(/^\.?\/+/, ''), BASE).href;
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const params = new URLSearchParams(location.search);
const EMPTY_FX = Object.freeze({ particleData: new Float32Array(0), count: 0, lensDrops: new Float32Array(32), lensWetness: 0 });
const DEG = Math.PI / 180;

// ------------------------------------------------------------------ progress-tracked AssetLoader
function createProgressFetch(tracker, onUpdate) {
  return async (input, init) => {
    const res = await fetch(input, init);
    if (!res.ok || !res.body || typeof res.body.getReader !== 'function') return res;
    const reader = res.body.getReader();
    const stream = new ReadableStream({
      async pull(controller) {
        const { done, value } = await reader.read();
        if (done) { controller.close(); return; }
        tracker.loaded += value.byteLength;
        onUpdate?.(tracker);
        controller.enqueue(value);
      },
      cancel(reason) { return reader.cancel(reason); },
    });
    return new Response(stream, { status: res.status, statusText: res.statusText, headers: res.headers });
  };
}

const sizeOf = (man, rel) => man?.files?.[rel]?.bytes ?? 0;
const v1RunFiles = (man, id) => [man.worlds[id].json, man.worlds[id].bin, man.worlds[id].probes, man.textures.sky[id]];
const hasV2 = (man) => Boolean(man && (man.layoutVersion === V2_LAYOUT_VERSION || (man.v2 && typeof man.v2 === 'object')));

function v2FilesForRun(man, id, includeShared = true) {
  const v2 = man?.v2;
  if (!v2) return [];
  const files = [];
  if (includeShared) {
    const p = v2.prototypes || {};
    if (p.json) files.push(p.json);
    if (Array.isArray(p.chunks)) files.push(...p.chunks);
    else if (p.bin) files.push(p.bin);
    const t = v2.textures || {};
    for (const k of ['cliffAlbArr', 'cliffNrmArr', 'propAlbArr', 'propNrmArr', 'foliageAlbArr', 'foliageNrmArr']) {
      if (Array.isArray(t[k])) files.push(...t[k]);
    }
  }
  const inst = v2.instances?.[id] || {};
  if (inst.json) files.push(inst.json);
  if (Array.isArray(inst.chunks)) files.push(...inst.chunks);
  else if (inst.bin) files.push(inst.bin);
  const env = v2.textures?.envPrefiltered?.[id];
  if (env) files.push(env);
  return files;
}

async function loadV1Run(assetLoader, man, id) {
  const wInfo = man.worlds[id];
  const [world, probes, sky] = await Promise.all([
    assetLoader.loadWorld(id, { worldJson: wInfo.json, worldBin: wInfo.bin }),
    assetLoader.loadProbes(id, { probesJson: wInfo.probes }),
    assetLoader.loadImageBitmap(man.textures.sky[id], { phaseLabel: `sky:${id}` }),
  ]);
  return {
    runId: id,
    world: { bin: world.bin, json: world.json },
    probes,
    sky,
    skyRGBMRange: man.textures.skyRGBMRange ?? 16,
  };
}

async function loadV1Textures(assetLoader, man) {
  const tx = man.textures;
  const [groundAlbArr, groundNrmArr, blueNoise] = await Promise.all([
    assetLoader.loadImageBitmapArray(tx.groundAlbArr, { phaseLabel: 'tex:groundAlb' }),
    assetLoader.loadImageBitmapArray(tx.groundNrmArr, { phaseLabel: 'tex:groundNrm' }),
    assetLoader.loadImageBitmap(tx.blueNoise, { phaseLabel: 'tex:blueNoise' }),
  ]);
  return { groundAlbArr, groundNrmArr, blueNoise };
}

// ------------------------------------------------------------------ camera framing helpers
function vNorm3(v, fb = [0, 1, 0]) {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-6 ? [v[0] / l, v[1] / l, v[2] / l] : [fb[0], fb[1], fb[2]];
}
function vCross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/**
 * Tighten Action Chase framing (mode === 0) to real follow-cam proportions:
 * ~3.1-3.45m behind, ~0.85m above, slight right-shoulder offset, ~53.5-55.5 deg vertical FOV.
 */
function tightenChaseCamera(baseCam, view) {
  if (!baseCam || (baseCam.mode ?? view?.camera?.mode ?? 0) !== 0) return baseCam;
  const p = view?.pos;
  const v = view?.vel;
  if (!p || !v) return baseCam;
  const airspeed = view?.airspeed ?? Math.hypot(v[0], v[1], v[2]);
  const dir = airspeed > 3 ? vNorm3(v, baseCam.fwd) : vNorm3(baseCam.fwd, [0, 1, 0]);
  const sky = [0, 0, 1];
  const rightRaw = vCross3(dir, sky);
  const rightH = vNorm3(rightRaw, [1, 0, 0]);
  const dist = 3.35 + 0.32 * clamp((airspeed - 40) / 45, 0, 1); // 3.35..3.67m behind
  const climbT = clamp(dir[2] / 0.40, 0, 1);
  const height = 0.24 + 0.72 * climbT;
  const shoulder = 0.26;
  const pos = [
    p[0] - dir[0] * dist + rightH[0] * shoulder,
    p[1] - dir[1] * dist + rightH[1] * shoulder,
    p[2] - dir[2] * dist + height,
  ];
  // Horizon-revealing low-sun action-cam look target; tempers vertical pitch during steep thermal climbs so canyon & sun stay framed
  const lookLift = 1.82 - 2.65 * climbT;
  const look = [p[0] + dir[0] * 9.6, p[1] + dir[1] * 9.6, p[2] + dir[2] * 9.6 + lookLift];
  const fwd = vNorm3([look[0] - pos[0], look[1] - pos[1], look[2] - pos[2]], dir);
  const pm = view?.pilotMat;
  const upHint = pm && pm.length >= 11 ? vNorm3([sky[0] + pm[8] * 0.16, sky[1] + pm[9] * 0.16, sky[2] + pm[10] * 0.16], sky) : sky;
  const right = vNorm3(vCross3(fwd, upHint), rightH);
  const up = vNorm3(vCross3(right, fwd), sky);
  // 57.5 deg .. 60.0 deg wide action-cam vertical FOV
  const fovYRad = (57.5 + 2.5 * clamp((airspeed - 38) / 46, 0, 1)) * DEG;
  return {
    ...baseCam,
    pos,
    prevPos: baseCam.prevPos ?? pos,
    fwd,
    right,
    up,
    fovYRad,
  };
}

// ------------------------------------------------------------------ offscreen WebGPU swapchain (?off=1)
function installOffscreenSwapchain(canvas) {
  const realGetContext = canvas.getContext.bind(canvas);
  const state = {
    enabled: true,
    device: null,
    format: null,
    tex: null,
    w: 0,
    h: 0,
    ensureTex() {
      const w = Math.max(1, canvas.width | 0);
      const h = Math.max(1, canvas.height | 0);
      if (this.tex && this.w === w && this.h === h) return this.tex;
      this.tex?.destroy?.();
      this.w = w;
      this.h = h;
      const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING;
      this.tex = this.device.createTexture({ label: 'wc.offscreenSwap', size: [w, h], format: this.format, usage });
      return this.tex;
    },
    destroy() {
      this.tex?.destroy?.();
      this.tex = null;
    },
  };

  canvas.getContext = (type, attrs) => {
    if (type !== 'webgpu') return realGetContext(type, attrs);
    let realCtx = null;
    try { realCtx = realGetContext('webgpu', attrs); } catch (_) { realCtx = null; }
    return {
      canvas,
      configure(cfg) {
        state.device = cfg.device;
        state.format = cfg.format || navigator.gpu.getPreferredCanvasFormat();
        state.ensureTex();
        try { realCtx?.configure?.(cfg); } catch (_) { /* headless without window surface */ }
      },
      unconfigure() {
        state.destroy();
        try { realCtx?.unconfigure?.(); } catch (_) {}
      },
      getCurrentTexture() {
        return state.ensureTex();
      },
    };
  };
  return state;
}

async function captureOffscreenDataUrl(offState, mime = 'image/jpeg', quality = 0.92) {
  const dev = offState?.device;
  const tex = offState?.tex;
  if (!dev || !tex) throw new Error('Offscreen swapchain texture not initialized');
  const w = offState.w;
  const h = offState.h;
  const unpaddedRow = w * 4;
  const bytesPerRow = Math.ceil(unpaddedRow / 256) * 256;
  const readBuf = dev.createBuffer({
    label: 'wc.readback',
    size: bytesPerRow * h,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const enc = dev.createCommandEncoder({ label: 'wc.copySwap' });
    enc.copyTextureToBuffer({ texture: tex }, { buffer: readBuf, bytesPerRow, rowsPerImage: h }, { width: w, height: h, depthOrArrayLayers: 1 });
    dev.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readBuf.getMappedRange());
    const rgba = new Uint8ClampedArray(w * h * 4);
    const swapRB = String(offState.format || '').startsWith('bgra');
    for (let y = 0; y < h; y++) {
      const srcOff = y * bytesPerRow;
      const dstOff = y * unpaddedRow;
      if (!swapRB) {
        rgba.set(mapped.subarray(srcOff, srcOff + unpaddedRow), dstOff);
        for (let x = 3; x < unpaddedRow; x += 4) rgba[dstOff + x] = 255;
      } else {
        for (let x = 0; x < unpaddedRow; x += 4) {
          rgba[dstOff + x] = mapped[srcOff + x + 2];
          rgba[dstOff + x + 1] = mapped[srcOff + x + 1];
          rgba[dstOff + x + 2] = mapped[srcOff + x];
          rgba[dstOff + x + 3] = 255;
        }
      }
    }
    readBuf.unmap();
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const ctx2d = out.getContext('2d');
    ctx2d.putImageData(new ImageData(rgba, w, h), 0, 0);
    return out.toDataURL(mime, quality);
  } finally {
    readBuf.destroy();
  }
}

// ------------------------------------------------------------------ F9 free-orbit camera
class OrbitCam {
  constructor(canvas) {
    this.active = false; this.yaw = 0; this.pitch = 0.25; this.dist = 9; this.fovY = 0.9; this.drag = null;
    canvas.addEventListener('pointerdown', (e) => { if (!this.active) return; this.drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture?.(e.pointerId); });
    canvas.addEventListener('pointermove', (e) => {
      if (!this.active || !this.drag) return;
      this.yaw += (e.clientX - this.drag.x) * 0.0062; this.pitch = clamp(this.pitch + (e.clientY - this.drag.y) * 0.0052, -1.35, 1.45);
      this.drag = { x: e.clientX, y: e.clientY };
    });
    canvas.addEventListener('pointerup', () => { this.drag = null; });
    canvas.addEventListener('wheel', (e) => { if (!this.active) return; e.preventDefault(); this.dist = clamp(this.dist * Math.exp(e.deltaY * 0.0012), 1.2, 220); }, { passive: false });
  }
  enter(cam, target) {
    const d = [cam.pos[0] - target[0], cam.pos[1] - target[1], cam.pos[2] - target[2]];
    this.dist = clamp(Math.hypot(...d), 2, 60);
    this.yaw = Math.atan2(d[0], d[1]);
    this.pitch = clamp(Math.asin(clamp(d[2] / (this.dist || 1), -1, 1)), -1.2, 1.3);
    this.fovY = cam.fovYRad ?? 0.95;
    this.active = true;
  }
  camera(target) {
    const cp = Math.cos(this.pitch);
    const pos = [target[0] + this.dist * cp * Math.sin(this.yaw), target[1] + this.dist * cp * Math.cos(this.yaw), target[2] + this.dist * Math.sin(this.pitch)];
    const f = [target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]];
    const l = Math.hypot(...f) || 1;
    return { mode: -1, pos, prevPos: pos, vel: [0, 0, 0], fwd: f.map((v) => v / l), up: [0, 0, 1], fovYRad: this.fovY };
  }
  state() { return { yaw: this.yaw, pitch: this.pitch, dist: this.dist, fovY: this.fovY }; }
}

// ------------------------------------------------------------------ boot
const ui = { load: $('wc-load'), bar: document.querySelector('#wc-bar i'), phase: $('wc-phase'), bytes: $('wc-bytes'), start: $('wc-start'), err: $('wc-err') };
function showProgress(t) {
  const frac = t.total > 0 ? clamp(t.loaded / t.total, 0, 1) : 0;
  ui.bar.style.width = `${(frac * 100).toFixed(2)}%`;
  ui.phase.textContent = t.phase ? `Loading ${t.phase}` : 'Preparing';
  ui.bytes.textContent = `${(t.loaded / 1048576).toFixed(1)} / ${(t.total / 1048576).toFixed(1)} MB`;
}
function showError(msg, err) {
  console.error('[WingCanyon]', msg, err || '');
  ui.err.style.display = 'block';
  ui.err.textContent = msg + (err?.message ? ` — ${err.message}` : '');
  ui.phase.textContent = 'Stopped';
}
function resizeCanvas(canvas, arCanvas = null) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let w = Math.max(1, Math.round((canvas.clientWidth || window.innerWidth) * dpr));
  let h = Math.max(1, Math.round((canvas.clientHeight || window.innerHeight) * dpr));
  const maxPx = 2560 * 1440;
  if (w * h > maxPx) { const k = Math.sqrt(maxPx / (w * h)); w = Math.round(w * k); h = Math.round(h * k); }
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  if (arCanvas && (arCanvas.width !== w || arCanvas.height !== h)) { arCanvas.width = w; arCanvas.height = h; }
}
async function boot() {
  const canvas = $('wc-canvas');
  const arCanvas = $('wc-ar');
  const arCtx = arCanvas ? arCanvas.getContext('2d') : null;
  resizeCanvas(canvas, arCanvas);
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    showError('WebGPU is required. Use a recent Chrome, Edge or Safari Technology Preview with WebGPU enabled.');
    return;
  }

  const offscreenMode = params.get('off') === '1';
  const offState = offscreenMode ? installOffscreenSwapchain(canvas) : null;
  const pausedParam = params.get('paused') === '1';
  const thermalParam = params.get('thermal');
  const menuParam = params.get('menu');
  const modeParam = params.get('mode');
  const lightParam = params.get('light');
  const yawParam = params.get('yaw');
  const pitchParam = params.get('pitch');
  const autoStart = params.has('autostart') && params.get('autostart') !== '0';
  const targetSRaw = params.get('s');
  const targetS = targetSRaw !== null && targetSRaw !== '' ? Number(targetSRaw) : NaN;
  const camParam = params.get('cam');
  const initialCamMode = camParam !== null && camParam !== '' ? clamp(Number(camParam) | 0, 0, 2) : 0;

  let man;
  try {
    const r = await fetch(url('assets/manifest.json'));
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    man = await r.json();
  } catch (e) { showError('Could not load assets/manifest.json', e); return; }

  const isV2 = hasV2(man);
  if (!isV2 && man.layoutVersion !== LAYOUT_V1) {
    console.warn(`[WingCanyon] manifest layout ${man.layoutVersion} != ${LAYOUT_V1}`);
  }

  const progress = new RunProgress();
  const reqRun = params.get('run');
  let runId = reqRun && RUN_CONFIGS[reqRun]
    ? reqRun
    : (progress.selectedRun && progress.isUnlocked(progress.selectedRun) ? progress.selectedRun : 'fjord');
  const seed = Number(params.get('seed')) || 1337;

  const tracker = { total: 0, loaded: 0, phase: 'manifest' };
  const tx = man.textures;
  const expected = [
    man.pilot.json, man.pilot.bin,
    ...tx.groundAlbArr, ...tx.groundNrmArr, tx.blueNoise,
    ...v1RunFiles(man, runId),
    ...(isV2 ? v2FilesForRun(man, runId, true) : []),
  ];
  for (const rel of expected) tracker.total += sizeOf(man, rel);
  showProgress(tracker);

  const assetLoader = new AssetLoader({
    baseUri: BASE.href,
    fetchImpl: createProgressFetch(tracker, showProgress),
    onProgress: (_l, _t, label) => { if (label) tracker.phase = label; },
  });

  let pilot, textures, firstRun, firstV2;
  try {
    [pilot, textures, firstRun, firstV2] = await Promise.all([
      assetLoader.loadPilot({ pilotJson: man.pilot.json, pilotBin: man.pilot.bin }),
      loadV1Textures(assetLoader, man),
      loadV1Run(assetLoader, man, runId),
      isV2 ? assetLoader.loadV2WorldPack(man, runId) : Promise.resolve(null),
    ]);
  } catch (e) { showError('Asset download failed', e); return; }

  const runCache = { [runId]: firstV2 ? { ...firstRun, v2: firstV2 } : firstRun };
  ui.phase.textContent = 'Compiling WebGPU pipelines';

  const rendererAssets = {
    textures: { ...textures, sky: firstRun.sky },
    skyRGBMRange: firstRun.skyRGBMRange,
    pilot: pilot.mesh,
    run: runCache[runId],
    ...(firstV2 ? { v2: firstV2 } : {}),
  };

  let renderer = new WingRenderer();
  let post = new PostPipeline();
  try {
    await renderer.init(canvas, rendererAssets, post);
  } catch (e) {
    console.warn('[WingCanyon] PostPipeline init failed, presenting with the built-in ACES blit', e);
    try {
      renderer = new WingRenderer();
      post = null;
      await renderer.init(canvas, rendererAssets, null);
    } catch (e2) { showError('WebGPU renderer failed to start', e2); return; }
  }

  // ---------------------------------------------------------------- game state
  const fx = new FxEmitter(1400);
  const cinema = new CinemaDirector();
  let track, sim, scorer, ghostRec, ghost, view, finishedHandled = false, crashShown = false, seenBonus = 0;
  const sound = new WingSound({ baseUrl: url('assets/audio/') });
  const clip = new ClipRecorder(canvas, { audioStream: () => sound.stream(), fps: 60 });
  const orbit = new OrbitCam(canvas);
  const SETTINGS_KEY = 'wing_canyon_settings_v2';
  const loadSavedSettings = () => {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch (_) {
      return {};
    }
  };
  const saved = loadSavedSettings();
  const initialMode = GAME_MODES.some((m) => m.id === modeParam)
    ? modeParam
    : thermalParam === '1'
      ? 'explore'
      : GAME_MODES.some((m) => m.id === saved.gameMode)
        ? saved.gameMode
        : 'rings';
  const settings = {
    gameMode: initialMode,
    thermal: thermalParam !== null
      ? thermalParam === '1'
      : (initialMode === 'explore' || initialMode === 'zen')
        ? true
        : Boolean(saved.thermal ?? false),
    lightingPreset: LIGHTING_PRESETS[lightParam] ? lightParam : (LIGHTING_PRESETS[saved.lightingPreset] ? saved.lightingPreset : 'day'),
    brightness: Number.isFinite(saved.brightness) ? clamp(saved.brightness, 0.65, 1.75) : 1.00,
    mouseMode: saved.mouseMode === 'steer' ? 'steer' : 'look',
    autoReturn: Boolean(saved.autoReturn ?? false),
    autoLoop: Boolean(saved.autoLoop ?? false),
    pointerGlide: Boolean(saved.pointerGlide ?? false),
    showGhost: saved.showGhost !== undefined ? Boolean(saved.showGhost) : true,
    drsMode: ['auto', 'native', 'perf'].includes(saved.drsMode) ? saved.drsMode : 'auto',
    muted: Boolean(saved.muted ?? false),
    volume: Number.isFinite(saved.volume) ? clamp(saved.volume, 0, 1) : 0.88,
  };
  const saveSettings = () => {
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (_) {}
  };

  sound.volume = settings.volume;
  sound.muted = settings.muted;

  let director = false, debugMode = 0, exposureLock = 1, slowMo = false, drs = settings.drsMode === 'perf' ? 0.75 : 1, switching = false;
  let showGhost = settings.showGhost;
  let frozenPaused = pausedParam;
  let menuPaused = menuParam === 'settings' || menuParam === 'guide';
  let menuTab = menuParam === 'guide' ? 'guide' : 'settings';
  let autoLoopTimer = 0;
  let renderedFrames = 0;
  let lastCam = null;
  let controls = null;

  const freeLook = new FreeLookController({
    mouseMode: settings.mouseMode,
    autoReturn: settings.autoReturn,
    onStateChange: () => syncHudSettings(),
  });
  freeLook.attach(canvas, window);
  if (yawParam !== null && yawParam !== '') { freeLook.targetYaw = freeLook.yaw = Number(yawParam) || 0; }
  if (pitchParam !== null && pitchParam !== '') { freeLook.targetPitch = freeLook.pitch = Number(pitchParam) || 0; }

  let challenges = new SkyChallengeSystem(null, settings.gameMode, {
    onRingPass: ({ perfect, combo, cleared, total }) => {
      sound.playRingChime?.(combo, perfect);
      if (cleared === total && total > 0) {
        hud.toast('🏆 全部光环挑战达成!', `共完成 ${total} 环 · 最高连击 ×${challenges.bestCombo}`, 3600);
      }
    },
    onThermalCatch: () => {
      sound.playThermalCatch?.();
      hud.toast('🌀 捕获峡谷上升热气流柱!', '自动强力托举升空 · S 拉起直冲山巅', 2000);
    },
  });

  // Unlock both fjord and storm directly so players can explore either canyon anytime
  const runsForHud = () => ['fjord', 'storm'].map((id) => ({
    id,
    title: RUN_CONFIGS[id].title,
    subtitle: RUN_CONFIGS[id].subtitle,
    unlocked: true,
  }));

  function syncHudSettings() {
    freeLook.enabled = !director && !menuPaused;
    hud.syncSettings({
      gameMode: settings.gameMode,
      lightingPreset: settings.lightingPreset,
      brightness: settings.brightness,
      mouseMode: settings.mouseMode,
      autoReturn: settings.autoReturn,
      hoverLook: freeLook.hoverLook,
      thermal: settings.thermal,
      autoLoop: settings.autoLoop,
      autopilot: sim ? sim.autopilot : true,
      showGhost,
      muted: sound.muted,
      volume: sound.volume,
      camMode: sim ? sim.mode : initialCamMode,
      drsMode: settings.drsMode,
      altitude: view?.pos?.[2] ?? 0,
      airspeed: view?.airspeed ?? 0,
      crashed: view?.crashed ?? false,
    });
  }

  function setMenuPaused(next, tab = null) {
    menuPaused = Boolean(next);
    if (tab) menuTab = tab;
    if (menuPaused && freeLook.hoverLook) freeLook.setHoverLook(false);
    freeLook.enabled = !director && !menuPaused;
    controls?.clearHeld?.();
    sound.setPaused?.(menuPaused);
    hud.setMenu(menuPaused, {
      tab: menuTab,
      gameMode: settings.gameMode,
      lightingPreset: settings.lightingPreset,
      brightness: settings.brightness,
      mouseMode: settings.mouseMode,
      autoReturn: settings.autoReturn,
      hoverLook: freeLook.hoverLook,
      thermal: settings.thermal,
      autoLoop: settings.autoLoop,
      autopilot: sim ? sim.autopilot : true,
      showGhost,
      muted: sound.muted,
      volume: sound.volume,
      camMode: sim ? sim.mode : initialCamMode,
      drsMode: settings.drsMode,
      altitude: view?.pos?.[2] ?? 0,
      airspeed: view?.airspeed ?? 0,
      crashed: view?.crashed ?? false,
    });
    if (!menuPaused) canvas.focus?.();
    return menuPaused;
  }

  function setThermal(next, announce = true) {
    settings.thermal = Boolean(next);
    saveSettings();
    if (sim) {
      view = sim.setThermal(settings.thermal);
      if (settings.thermal) {
        finishedHandled = false;
        crashShown = false;
        autoLoopTimer = 0;
      }
    }
    hud.setRuns(runsForHud(), runId);
    syncHudSettings();
    if (announce) {
      hud.toast(
        settings.thermal ? '🔥 上升热气流 · 无限巡航已开启' : '🏁 已切回无动力滑翔竞速',
        settings.thermal ? '按 S/↓ 拉起机头 · 按住 E 强力爬升重返高空' : '贴壁刻滑攒倍率 · 终点低空开伞',
        2400,
      );
    }
    return settings.thermal;
  }

  function setGameMode(modeId, announce = true) {
    const gm = GAME_MODES.find((m) => m.id === modeId);
    if (!gm) return settings.gameMode;
    settings.gameMode = gm.id;
    challenges.setMode(gm.id);
    if (gm.thermal && !settings.thermal) setThermal(true, false);
    else if (!gm.thermal && settings.thermal && (gm.id === 'race')) setThermal(false, false);
    saveSettings();
    syncHudSettings();
    if (announce) hud.toast(gm.label, gm.desc, 2600);
    return settings.gameMode;
  }

  function setLightingPreset(id, announce = true) {
    if (!LIGHTING_PRESETS[id]) return;
    settings.lightingPreset = id;
    saveSettings();
    syncHudSettings();
    if (announce) hud.toast(LIGHTING_PRESETS[id].label, '可在 Esc 设置页无级微调画面亮度滑块', 1800);
  }

  function cycleLighting() {
    const ids = Object.keys(LIGHTING_PRESETS);
    const next = ids[(ids.indexOf(settings.lightingPreset) + 1) % ids.length];
    setLightingPreset(next, true);
  }

  function recoverMidAir(closeMenu = false) {
    if (!sim) return;
    view = sim.recoverMidAir();
    crashShown = false;
    finishedHandled = false;
    autoLoopTimer = 0;
    fx.reset();
    cinema.reset();
    lastCam = freeLook.apply(cinema.enhanceCamera(tightenChaseCamera(view.camera, view), view, track, 0), view.pos, track, 0);
    renderer.prev = null;
    if (closeMenu && menuPaused) setMenuPaused(false);
    syncHudSettings();
    hud.toast('🚀 已恢复高空飞行姿态', '鼠标拖拽可 360° 看四周 · WASD 控制航向', 2000);
  }

  const hud = new HudTelemetry($('wc-hud-root') || document.body, {
    onRunSelect: (id) => switchRun(id),
    onCamera: (m) => { if (!director) { controls?.setCamMode?.(m, false); sim.setCamMode(m); cinema.reset(); renderer.post?.cut?.(); syncHudSettings(); } },
    onDebugMode: (m) => setDebugMode(m),
    onCopyCapsule: () => copyCapsule(),
    onDirector: () => toggleDirector(),
    onTogglePause: () => setMenuPaused(!menuPaused),
    onOpenMenu: (tab) => setMenuPaused(true, tab || 'guide'),
    onResume: () => setMenuPaused(false),
    onRestart: () => { restart(); if (menuPaused) setMenuPaused(false); },
    onRecover: (closeMenu) => recoverMidAir(Boolean(closeMenu)),
    onToggleThermal: () => setThermal(!settings.thermal, true),
    onGameMode: (id) => setGameMode(id, true),
    onLightingPreset: (id) => setLightingPreset(id, true),
    onCycleLighting: () => cycleLighting(),
    onBrightness: (val) => {
      settings.brightness = clamp(val, 0.65, 1.75);
      saveSettings();
      syncHudSettings();
    },
    onMouseMode: (m) => {
      settings.mouseMode = freeLook.setMouseMode(m);
      controls?.setPointerSteer?.(settings.mouseMode === 'steer');
      saveSettings();
      syncHudSettings();
      hud.toast(
        settings.mouseMode === 'look' ? '👁 鼠标拖拽 360° 自由环视已启用' : '🕹 鼠标左键拖拽控飞已启用',
        settings.mouseMode === 'look' ? 'WASD 控制翼装飞行 · 滚轮缩放远近' : '右键拖拽仍可 360° 观察四周',
        2000,
      );
    },
    onToggleAutoReturn: () => {
      settings.autoReturn = !settings.autoReturn;
      freeLook.autoReturn = settings.autoReturn;
      saveSettings();
      syncHudSettings();
    },
    onToggleHoverLook: () => {
      const on = freeLook.toggleHoverLook();
      syncHudSettings();
      hud.toast(on ? '👁 免按鼠标随动 360° 视角已开启' : '随动视角已关闭 (仍可拖拽环视)', on ? '直接移动鼠标看四周 · 按 Q 回正 · X 关闭' : '', 2200);
    },
    onRecenterLook: () => {
      freeLook.recenter(false);
      hud.toast('👁 视角已回正', '', 1000);
    },
    onToggleAutoLoop: () => {
      settings.autoLoop = !settings.autoLoop;
      saveSettings();
      syncHudSettings();
    },
    onToggleAutopilot: () => {
      if (!sim) return;
      sim.autopilot = !sim.autopilot;
      if (sim.autopilot && (view.crashed || view.finished)) restart(true);
      else view = sim.view();
      syncHudSettings();
      hud.toast(sim.autopilot ? '🤖 AI 自动领航已开启' : '手动操控已激活', sim.autopilot ? '可自由转动鼠标 360° 欣赏峡湾' : 'WASD 控制航向', 1600);
    },
    onToggleGhost: () => {
      showGhost = !showGhost;
      settings.showGhost = showGhost;
      saveSettings();
      syncHudSettings();
    },
    onToggleMute: () => {
      settings.muted = sound.toggleMute();
      saveSettings();
      syncHudSettings();
    },
    onVolume: (v) => {
      settings.volume = clamp(v, 0, 1);
      sound.setVolume(settings.volume);
      if (settings.volume > 0 && sound.muted) {
        sound.setMuted(false);
        settings.muted = false;
      }
      saveSettings();
      syncHudSettings();
    },
    onDrsMode: (mode) => {
      if (!['auto', 'native', 'perf'].includes(mode)) return;
      settings.drsMode = mode;
      drs = mode === 'perf' ? 0.75 : 1;
      saveSettings();
      syncHudSettings();
    },
  });

  const skipOpenCam = params.get('noopen') === '1';
  if (skipOpenCam) cinema.openEndS = -999;
  if (params.get('hud') === 'clean') hud.setCleanCinema(true);
  else if (params.get('hud') === 'idle') {
    hud._cinemaIdle = true;
    hud.root.classList.add('wc-cinema-idle');
  }

  function fastForwardToS(sGoal) {
    if (!Number.isFinite(sGoal)) return;
    const maxTicks = 30000;
    const stepDt = 1 / 240;
    let ticks = 0;
    while (ticks < maxTicks && view.s < sGoal && !view.finished && !view.crashed) {
      view = sim.step(stepDt, {});
      ticks++;
    }
    fx.reset();
    for (let i = 0; i < 16; i++) fx.step(0.025, view, track);
    cinema.reset();
    let baseCam = tightenChaseCamera(view.camera, view);
    lastCam = cinema.enhanceCamera(baseCam, view, track, 0);
    for (let i = 0; i < 6; i++) lastCam = cinema.enhanceCamera(baseCam, view, track, 1 / 60);
    lastCam = { ...lastCam, prevPos: lastCam.pos.slice() };
    renderer.prev = null;
  }

  function setupRun(id, camMode = initialCamMode, sJump = NaN) {
    runId = id;
    track = createTrack(id);
    sim = new FlightSim(track, pilot.meta, seed);
    sim.setCamMode(camMode);
    if (settings.thermal) sim.setThermal(true);
    scorer = new ProximityScorer(track);
    challenges.setTrack(track);
    challenges.setMode(settings.gameMode);
    ghostRec = new GhostRecorder();
    ghost = progress.ghost(track);
    fx.reset();
    cinema.reset();
    renderer.post?.cut?.();
    sound.setTrack?.(track);
    finishedHandled = false; crashShown = false; seenBonus = 0; autoLoopTimer = 0;
    view = sim.view();
    if (Number.isFinite(sJump)) {
      fastForwardToS(sJump);
      for (const r of challenges.rings) { if (r.s < view.s - 25 && settings.gameMode === 'rings') r.passed = true; }
      challenges.clearedCount = challenges.rings.filter((r) => r.passed).length;
    } else {
      lastCam = freeLook.apply(cinema.enhanceCamera(tightenChaseCamera(view.camera, view), view, track, 0), view.pos, track, 0);
    }
    hud.setRuns(runsForHud(), id);
    syncHudSettings();
  }
  setupRun(runId, initialCamMode, targetS);

  controls = new FlightControls({
    target: canvas,
    window,
    initialCamMode,
    pointerGlide: settings.pointerGlide,
    pointerSteer: settings.mouseMode === 'steer',
  });
  if (menuPaused) setMenuPaused(true, menuTab);

  async function switchRun(id) {
    if (id === runId || switching || !RUN_CONFIGS[id]) return;
    switching = true;
    hud.toast(RUN_CONFIGS[id].title, 'Loading run');
    try {
      if (!runCache[id]) {
        const swTracker = { total: 0, loaded: 0, phase: id };
        for (const rel of [...v1RunFiles(man, id), ...(isV2 ? v2FilesForRun(man, id, false) : [])]) swTracker.total += sizeOf(man, rel);
        const swLoader = new AssetLoader({
          baseUri: BASE.href,
          fetchImpl: createProgressFetch(swTracker, null),
        });
        // Reuse cached v2 prototypes & shared texture arrays via assetLoader caches
        const [v1Data, v2Data] = await Promise.all([
          loadV1Run(swLoader, man, id),
          isV2
            ? swLoader.loadV2WorldPack(man, id, {
                prototypesCache: assetLoader._v2ProtoCache,
                texturesCache: assetLoader._v2TexCache,
              })
            : Promise.resolve(null),
        ]);
        runCache[id] = v2Data ? { ...v1Data, v2: v2Data } : v1Data;
      }
      renderer.setRunAssets(runCache[id]);
      setupRun(id, sim.mode, NaN);
      const u = new URL(location.href); u.searchParams.set('run', id); history.replaceState(null, '', u);
      hud.toast(RUN_CONFIGS[id].title, RUN_CONFIGS[id].subtitle || '');
    } catch (e) { console.error(e); hud.toast('Run failed to load', e.message); }
    switching = false;
  }

  function restart(forceAutopilot = null) {
    frozenPaused = false;
    autoLoopTimer = 0;
    const useAuto = typeof forceAutopilot === 'boolean' ? forceAutopilot : true;
    view = sim.reset({ camMode: sim.mode, autopilot: useAuto, thermal: settings.thermal });
    scorer.reset(); challenges.reset(); ghostRec.reset(); fx.reset(); cinema.reset();
    renderer.post?.cut?.();
    freeLook.recenter(true);
    ghost = progress.ghost(track);
    finishedHandled = false; crashShown = false; seenBonus = 0;
    lastCam = cinema.enhanceCamera(tightenChaseCamera(view.camera, view), view, track, 0);
    renderer.prev = null;
    syncHudSettings();
  }

  function setDebugMode(m) {
    debugMode = clamp(m | 0, 0, 6);
    if (debugMode === 2 || debugMode === 3) exposureLock = Number.isFinite(renderer.exposure) && renderer.exposure > 0 ? renderer.exposure : 1;
  }

  function toggleDirector() {
    director = !director;
    if (director) orbit.enter(lastCam || view.camera, view.pos);
    else { orbit.active = false; if (debugMode !== 0) setDebugMode(0); }
    hud.setDirector(director, { timings: renderer.getPassTimings?.() ?? {}, debugMode, drs });
    hud.toast(director ? 'Director Telemetry' : 'Flight resumed', director ? 'physics frozen · F9 to resume' : '', 1400);
  }

  function buildCapsule() {
    const v = view;
    return {
      kind: 'wing-canyon-repro-capsule', version: isV2 ? 2 : 1, createdAt: new Date().toISOString(),
      url: location.href, userAgent: navigator.userAgent,
      gpu: renderer.device?.adapterInfo ? { vendor: renderer.device.adapterInfo.vendor, architecture: renderer.device.adapterInfo.architecture, description: renderer.device.adapterInfo.description } : null,
      assets: { layoutVersion: man.layoutVersion, totalBytes: man.totalBytes, pilotSha256: man.files?.[man.pilot.bin]?.sha256, worldSha256: man.files?.[man.worlds[runId].bin]?.sha256 },
      run: runId, seed, camMode: sim.mode, debugMode, slowMo, renderScale: drs, canvas: [canvas.width, canvas.height],
      orbit: orbit.state(),
      telemetry: { t: v.t, s: v.s, u: v.u, pos: v.pos, vel: v.vel, airspeed: v.airspeed, aoa: v.aoa, gLoad: v.gLoad, wallProx: v.wallProx, glideRatio: v.glideRatio, canopyDeploy: v.canopyDeploy, crashed: v.crashed, score: scorer.score },
      gpuPassMs: renderer.getPassTimings?.() ?? {},
      snapshot: sim.exportSnapshot(),
    };
  }
  async function copyCapsule() {
    const text = JSON.stringify(buildCapsule(), null, 2);
    try { await navigator.clipboard.writeText(text); return true; } catch (_) {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0'; document.body.appendChild(ta); ta.select();
      let okCopy = false; try { okCopy = document.execCommand('copy'); } catch (_) { okCopy = false; }
      ta.remove();
      if (!okCopy) console.log('[WingCanyon] repro capsule', text);
      return okCopy;
    }
  }
  async function loadCapsule(c) {
    const cap = typeof c === 'string' ? JSON.parse(c) : c;
    if (cap.run && cap.run !== runId) await switchRun(cap.run);
    view = sim.loadSnapshot(cap.snapshot);
    if (Number.isFinite(cap.debugMode)) setDebugMode(cap.debugMode);
    if (!director) toggleDirector();
    if (cap.orbit) Object.assign(orbit, cap.orbit);
    return view;
  }

  window.addEventListener('keydown', (e) => {
    if (director && /^Digit[0-6]$/.test(e.code)) { setDebugMode(Number(e.code.slice(5))); return; }
    if (e.repeat) return;
    if (e.code === 'KeyV') {
      const on = clip.toggle(runId);
      hud.toast(on ? 'Recording clip' : 'Clip saved', on ? 'V/R to stop' : clip.extension.toUpperCase(), 1400);
    } else if (e.code === 'KeyG') {
      showGhost = !showGhost;
      settings.showGhost = showGhost;
      saveSettings();
      syncHudSettings();
      hud.toast(showGhost ? 'Ghost visible' : 'Ghost hidden', 'G to toggle', 900);
    } else if (e.code === 'KeyU') {
      const clean = hud.setCleanCinema(!hud.cleanCinema);
      hud.toast(clean ? '🎬 纯净电影画面已开启' : '仪表界面已恢复', '按 U 随时切换', 1400);
    }
  });
  window.addEventListener('resize', () => resizeCanvas(canvas, arCanvas));
  document.addEventListener('visibilitychange', () => { lastT = performance.now(); });

  // ---------------------------------------------------------------- frame loop
  let lastT = performance.now(), frameMs = 16.7, drsClock = 0, hudClock = 0, renderErr = 0;
  let postSize = [renderer.renderW, renderer.renderH, renderer.canvasW, renderer.canvasH].join('x');

  function gameplay(simDt) {
    if (simDt <= 0) return;
    scorer.update(view, simDt);
    try { ghostRec.record({ t: view.t, pos: view.pos, pilotMat: view.pilotMat, canopyDeploy: view.canopyDeploy }); } catch (_) { /* skip invalid frame */ }
    if (scorer.bonuses.length > seenBonus) {
      const b = scorer.bonuses[scorer.bonuses.length - 1];
      seenBonus = scorer.bonuses.length;
      hud.toast(b.name, `+${b.points.toLocaleString('en-US')}`);
    }
    if (view.crashed && !crashShown) {
      crashShown = true;
      hud.toast('撞击岩壁 · Impact', '按 B 原地高空复飞 · Enter 山顶重开', 3400);
    }
    if (view.finished && !finishedHandled) {
      finishedHandled = true;
      const totalScore = scorer.score + challenges.bonusScore;
      const pb = progress.record(view, totalScore, ghostRec);
      const beat = Number.isFinite(view.rivalFinishTime) ? view.finishTime < view.rivalFinishTime : null;
      hud.toast(
        `${view.finishTime.toFixed(2)} s${pb ? ' · 新纪录 PB!' : ''}`,
        `总分 ${totalScore.toLocaleString('en-US')}${beat ? ' · 成功击败 Soren!' : ''}`,
        4200,
      );
      hud.setRuns(runsForHud(), runId);
    }
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const realDt = clamp((now - lastT) / 1000, 0, 0.1);
    lastT = now;
    const cpu0 = performance.now();
    resizeCanvas(canvas, arCanvas);

    const input = controls.sample(realDt);
    for (const a of controls.consumeActions()) {
      if (a.type === 'camera') { if (director) controls.setCamMode?.(sim.mode, false); else { sim.setCamMode(a.value); cinema.reset(); renderer.post?.cut?.(); syncHudSettings(); } }
      else if (a.type === 'record') { const on = clip.toggle(runId); hud.toast(on ? 'Recording clip' : 'Clip saved', on ? 'V/R to stop' : clip.extension.toUpperCase(), 1400); }
      else if (a.type === 'mute') { settings.muted = sound.toggleMute?.() ?? false; saveSettings(); syncHudSettings(); }
      else if (a.type === 'restart') { restart(); if (menuPaused) setMenuPaused(false); }
      else if (a.type === 'freeze') toggleDirector();
      else if (a.type === 'bulletTime') hud.toast(a.value?.enabled ? 'Slow-mo 0.28×' : 'Real time', '', 900);
      else if (a.type === 'pause') {
        if (freeLook.hoverLook && !menuPaused) { freeLook.setHoverLook(false); syncHudSettings(); hud.toast('已退出随动环视', '再按 Esc 打开设置', 1200); }
        else if (director) toggleDirector();
        else setMenuPaused(!menuPaused);
      }
      else if (a.type === 'help') { if (menuPaused && menuTab === 'guide') setMenuPaused(false); else setMenuPaused(true, 'guide'); }
      else if (a.type === 'thermal') setThermal(!settings.thermal, true);
      else if (a.type === 'recover') recoverMidAir(true);
      else if (a.type === 'recenterLook') { freeLook.recenter(false); hud.toast('👁 视角已回正', '', 900); }
      else if (a.type === 'hoverLook') {
        const on = freeLook.toggleHoverLook();
        syncHudSettings();
        hud.toast(on ? '👁 免按鼠标随动 360° 视角已开启' : '随动视角已关闭', on ? '移动鼠标看四周 · Q 回正' : '', 1800);
      }
      else if (a.type === 'gameMode') {
        const nextId = challenges.cycleMode();
        setGameMode(nextId, true);
      }
      else if (a.type === 'lighting') cycleLighting();
    }
    const timeScale = Number.isFinite(input.timeScale) ? input.timeScale : 1;
    slowMo = timeScale < 0.999;
    const isPaused = director || frozenPaused || menuPaused;
    const simDt = isPaused || document.hidden ? 0 : realDt * timeScale;
    if (simDt > 0) {
      const totalBoost = Math.max(controls.boost || 0, challenges.activeThermalBoost || 0);
      const stepInput = totalBoost > 0 ? { ...input, boost: totalBoost } : input;
      view = sim.step(simDt, stepInput);
      challenges.update(view, simDt);
    }
    gameplay(simDt);

    if (!isPaused && settings.autoLoop && !settings.thermal && (view.crashed || view.finished)) {
      autoLoopTimer += realDt;
      if (autoLoopTimer >= 2.5) restart();
    } else {
      autoLoopTimer = 0;
    }

    let cam = view.camera;
    if (director) {
      cam = orbit.camera(view.pos);
    } else if ((frozenPaused || menuPaused) && lastCam) {
      cam = lastCam;
    } else {
      const baseCam = tightenChaseCamera(cam, view);
      const cineCam = cinema.enhanceCamera(baseCam, view, track, isPaused ? 0 : (simDt || realDt));
      cam = freeLook.apply(cineCam, view.pos, track, realDt);
      lastCam = cam;
    }

    if (simDt > 0) fx.step(simDt, view, track);
    const shutter = isPaused || debugMode === 5 ? 0 : slowMo ? 0.3 : 0.5;
    const fxPack = debugMode === 6 ? EMPTY_FX : fx.pack(cam.pos, isPaused ? [0, 0, 0] : cam.vel, shutter);
    const R = view.rival;
    const simState = {
      time: view.t, dt: isPaused ? 0 : Math.max(simDt, 1e-4),
      camera: { pos: cam.pos, fwd: cam.fwd, up: cam.up, fovY: cam.fovYRad ?? cam.fovY ?? 0.95 },
      pilot: {
        pos: view.pos, mat: view.pilotMat, vel: view.vel, airspeed: view.airspeed, aoa: view.aoa, gLoad: view.gLoad,
        inflation: view.membraneInflation, canopyDeploy: view.canopyDeploy, soil: view.soilAmount,
        bonesDQ: view.boneDQ, cageOffsets: view.cageOffsets, flare: input.flare || 0,
      },
      rival: R ? { visible: R.visible !== false, pos: R.pos, mat: R.mat, vel: R.vel, airspeed: R.airspeed, bonesDQ: R.boneDQ } : { visible: false },
      crashSoil: view.soilAmount, wallProx: view.wallProx, debugMode,
      exposure: debugMode === 2 ? exposureLock * 4 : debugMode === 3 ? exposureLock * 0.25 : undefined,
      exposureGain: (LIGHTING_PRESETS[settings.lightingPreset]?.gain ?? 1.14) * settings.brightness,
      lighting: LIGHTING_PRESETS[settings.lightingPreset] || LIGHTING_PRESETS.day,
      shutterScale: shutter, lensWetness: fxPack.lensWetness ?? 0,
      camMode: director ? 0 : sim.mode,
      drs: debugMode === 4 ? 0.5 : (offscreenMode ? 1 : drs),
      gates: director ? null : challenges.packGpuGates(view, cam.pos, view.t),
    };
    try {
      const keepPost = renderer.post;
      if (debugMode === 1) renderer.post = null;
      renderer.renderFrame(simState, fxPack);
      renderer.post = keepPost;
      renderedFrames++;
      const sz = [renderer.renderW, renderer.renderH, renderer.canvasW, renderer.canvasH].join('x');
      if (sz !== postSize) { postSize = sz; if (debugMode === 1) renderer.post?.resize?.(renderer.renderW, renderer.renderH, renderer.canvasW, renderer.canvasH); }
    } catch (e) { if (renderErr++ < 3) console.error('[WingCanyon] renderFrame', e); }

    if (arCtx && renderer.vpNoJitter && !director) {
      challenges.renderAR(arCtx, arCanvas.width, arCanvas.height, renderer.vpNoJitter, cam.pos, view, view.t);
    } else if (arCtx) {
      arCtx.clearRect(0, 0, arCanvas.width, arCanvas.height);
    }

    sound.update?.(view, simDt > 0 ? simDt : realDt);

    frameMs += (realDt * 1000 - frameMs) * 0.08;
    drsClock += realDt;
    if (settings.drsMode === 'native') {
      drs = 1;
    } else if (settings.drsMode === 'perf') {
      drs = 0.75;
    } else if (drsClock > 0.5 && !director && !menuPaused && !offscreenMode && renderer.post?.recommendRenderScale) {
      drsClock = 0;
      drs = clamp(renderer.post.recommendRenderScale(frameMs, drs) || drs, 0.5, 1);
    }
    const chalSum = challenges.summary(view.pos);
    hud.update({
      airspeed: view.airspeed, altitude: view.pos[2], verticalSpeed: view.verticalSpeed, glide: view.glideRatio, wallProx: view.wallProx,
      combo: Math.max(scorer.multiplier, 1 + Math.min(3, chalSum.combo * 0.25)),
      intensity: scorer.intensity,
      score: scorer.score + chalSum.bonusScore,
      challenge: chalSum,
      isLooking: freeLook.isLooking,
      hoverLook: freeLook.hoverLook,
      rivalGap: R?.gapSeconds, ghostDelta: showGhost && ghost ? ghost.splitDelta(view.t, view.s) : null, hasGhost: showGhost && !!ghost,
      camMode: sim.mode, slowMo, recording: clip.recording, recSeconds: clip.elapsed, muted: !!sound.muted, autopilot: view.autopilot,
      thermal: view.thermal, thermalBoost: Math.max(view.thermalBoost || 0, challenges.activeThermalBoost || 0),
      crashed: view.crashed, finished: view.finished,
    });
    hudClock += realDt;
    if (director && hudClock > 0.2) {
      hudClock = 0;
      hud.setDirector(true, { timings: renderer.getPassTimings?.() ?? {}, debugMode, frameMs: performance.now() - cpu0, drs });
    }
  }

  window.wingCanyon = {
    renderer, hud, clip, sound, cinema, controls, freeLook, challenges, manifest: man, settings,
    loadCapsule, buildCapsule, switchRun, setDebugMode, toggleDirector,
    setThermal, setGameMode, setLightingPreset, setMenuPaused, recoverMidAir, restart,
    captureFrameDataUrl: (mime = 'image/jpeg', quality = 0.92) => (
      offState ? captureOffscreenDataUrl(offState, mime, quality) : Promise.resolve(canvas.toDataURL(mime, quality))
    ),
    get ready() { return true; },
    get frameCount() { return renderedFrames; },
    get sim() { return sim; },
    get view() { return view; },
    get runId() { return runId; },
  };

  ui.bar.style.width = '100%';
  ui.phase.textContent = 'Ready';
  const start = async () => {
    ui.load.classList.add('wc-gone');
    canvas.focus?.();
    try { await sound.unlock(); sound.preload(); } catch (e) { console.warn('[WingCanyon] audio unavailable', e); }
  };
  ui.start.classList.add('wc-ready');
  ui.start.addEventListener('click', start, { once: true });
  if (autoStart) start();
  requestAnimationFrame((t) => { lastT = t; frame(t); });
}

boot().catch((e) => showError('Wing Canyon failed to start', e));
