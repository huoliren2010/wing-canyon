// Wing Canyon (风峡翼装) — src/main.js   [owner: feat/baker-audio-ui]
// Orchestrator: byte-accurate asset streaming (relative to document.baseURI, GitHub Pages subpath safe),
// WingRenderer + PostPipeline + FxEmitter + FlightSim + WingSound + ProximityScorer / GhostRecorder /
// RunProgress + HudTelemetry + ClipRecorder, optional CinemaDirector / FlightControls, F9 Director mode.
//
// Asset contract: assets/*.json carry layoutVersion "wingrenderer-v1" (pipeline/bake_all_gpu.py
// align_assets_for_renderer) and are handed to WingRenderer exactly as renderer.js consumes them:
//   world  -> { bin: ArrayBuffer, json }            (normalizeWorld, 14-float WIn vertices)
//   pilot  -> { rest, skinMap, cageMap, psd, indices, adjOff, adj, bindJoints, cageCount, cageNodes, anchor }
//   probes -> { probes: [{ p, c[18] }] }           (ProbeField list mode)
//   sky    -> RGBM ImageBitmap + skyRGBMRange 16    (wcSkyDecode)
import { createTrack, RUN_CONFIGS } from './track_path.js';
import { FlightSim } from './sim/flight_world.js';
import { WingRenderer } from './gpu/renderer.js';
import { PostPipeline } from './gpu/post_pipeline.js';
import { FxEmitter } from './sim/fx_emitter.js';
import { WingSound } from './audio/sound.js';
import { ProximityScorer, GhostRecorder, RunProgress } from './game/proximity_ghost.js';
import { HudTelemetry } from './ui/hud_telemetry.js';
import { ClipRecorder } from './ui/clip_recorder.js';

const LAYOUT = 'wingrenderer-v1';
const BASE = new URL('./', document.baseURI);
const url = (rel) => new URL(String(rel).replace(/^\.?\/+/, ''), BASE).href;
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const params = new URLSearchParams(location.search);
const TYPED = { float32: Float32Array, uint32: Uint32Array, uint16: Uint16Array, uint8: Uint8Array, int16: Int16Array };
const EMPTY_FX = Object.freeze({ particleData: new Float32Array(0), count: 0, lensDrops: new Float32Array(32), lensWetness: 0 });

// ------------------------------------------------------------------ loading
class ByteLoader {
  constructor(onProgress = null) { this.total = 0; this.loaded = 0; this.on = onProgress; this.phase = ''; }
  expect(bytes) { this.total += bytes || 0; this.on?.(this); }
  async fetch(rel, phase = rel) {
    const res = await fetch(url(rel));
    if (!res.ok) throw new Error(`${rel}: HTTP ${res.status}`);
    this.phase = phase;
    if (!res.body || typeof res.body.getReader !== 'function') {
      const buf = await res.arrayBuffer();
      this.loaded += buf.byteLength; this.on?.(this);
      return buf;
    }
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.byteLength; this.loaded += value.byteLength;
      this.on?.(this);
    }
    const out = new Uint8Array(got);
    let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.byteLength; }
    return out.buffer;
  }
}
const decodeJson = (buf) => JSON.parse(new TextDecoder().decode(buf));
const bitmapOf = (buf, rel) => createImageBitmap(new Blob([buf], { type: rel.endsWith('.png') ? 'image/png' : 'image/jpeg' }),
  { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
const sizeOf = (man, rel) => man.files?.[rel]?.bytes ?? 0;
const runFiles = (man, id) => [man.worlds[id].json, man.worlds[id].bin, man.worlds[id].probes, man.textures.sky[id]];

function checkLayout(name, json, extra = true) {
  if (json?.layoutVersion !== LAYOUT || !extra) {
    console.warn(`[WingCanyon] ${name} is not ${LAYOUT}; re-run pipeline/bake_all_gpu.py --align-only`);
    return false;
  }
  return true;
}

async function loadRun(loader, man, id) {
  const [rel] = [runFiles(man, id)];
  const [wj, wb, pj, sky] = await Promise.all(rel.map((r) => loader.fetch(r, `${RUN_CONFIGS[id]?.title ?? id}`)));
  const worldJson = decodeJson(wj);
  const probes = decodeJson(pj);
  checkLayout(`world_${id}.json`, worldJson, worldJson.vertexStrideFloats === 14 && worldJson.vertexLayout?.[6] === 'matId');
  checkLayout(`probes_${id}.json`, probes, Array.isArray(probes.probes));
  return { runId: id, world: { bin: wb, json: worldJson }, probes, sky: await bitmapOf(sky, rel[3]), skyRGBMRange: man.textures.skyRGBMRange ?? 16 };
}

async function loadPilot(loader, man) {
  const [mj, mb] = await Promise.all([loader.fetch(man.pilot.json, 'Pilot'), loader.fetch(man.pilot.bin, 'Pilot')]);
  const meta = decodeJson(mj);
  const sec = (name) => {
    const d = meta.buffers[name];
    const T = TYPED[d.dtype];
    return new T(mb, d.byteOffset, d.byteLength / T.BYTES_PER_ELEMENT);
  };
  const N = meta.vertexCount;
  const mesh = {
    rest: sec('rest'), skinMap: sec('skinMap'), cageMap: sec('cageMap'), psd: sec('psd'),
    indices: sec('indices'), adjOff: sec('adjOff'), adj: sec('adj'),
    bindJoints: meta.bindJoints, cageCount: meta.cageCount, cageNodes: meta.cageNodes, anchor: meta.anchor,
  };
  checkLayout('pilot.json', meta, mesh.rest.length === N * 4 && mesh.skinMap.length === N * 8 && mesh.cageMap.length === N * 8 && mesh.psd.length === N * 16);
  return { meta, mesh };
}

async function loadTextures(loader, man) {
  const tx = man.textures;
  const one = async (rel) => bitmapOf(await loader.fetch(rel, 'Textures'), rel);
  const [alb, nrm, bn] = await Promise.all([Promise.all(tx.groundAlbArr.map(one)), Promise.all(tx.groundNrmArr.map(one)), one(tx.blueNoise)]);
  return { groundAlbArr: alb, groundNrmArr: nrm, blueNoise: bn };
}

async function optionalExport(path, name) {
  try { const m = await import(path); return m[name] ?? m.default ?? null; } catch (_) { return null; }
}

// ------------------------------------------------------------------ built-in input (when FlightControls is absent)
class BuiltinControls {
  constructor(target, win = window) {
    this.keys = new Set(); this.actions = []; this.bullet = false; this.camMode = 0;
    this.drag = null; this.px = 0; this.py = 0; this.prevPad = [];
    win.addEventListener('keydown', (e) => {
      const c = e.code;
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'Tab', 'F9'].includes(c)) e.preventDefault();
      this.keys.add(c);
      if (e.repeat) return;
      if (c === 'Digit1' || c === 'Digit2' || c === 'Digit3') this.setCamMode(Number(c.slice(5)) - 1);
      else if (c === 'KeyC') this.setCamMode((this.camMode + 1) % 3);
      else if (c === 'Tab') { this.bullet = !this.bullet; this.actions.push({ type: 'bulletTime', value: this.bullet }); }
      else if (c === 'KeyR') this.actions.push({ type: 'record', value: true });
      else if (c === 'KeyM') this.actions.push({ type: 'mute', value: true });
      else if (c === 'Enter') this.actions.push({ type: 'restart', value: true });
      else if (c === 'F9') this.actions.push({ type: 'freeze', value: true });
    });
    win.addEventListener('keyup', (e) => this.keys.delete(e.code));
    win.addEventListener('blur', () => this.keys.clear());
    target.addEventListener('pointerdown', (e) => { this.drag = { x: e.clientX, y: e.clientY, id: e.pointerId }; });
    win.addEventListener('pointermove', (e) => { if (this.drag && e.pointerId === this.drag.id) { this.px = clamp((e.clientX - this.drag.x) / 140, -1, 1); this.py = clamp((e.clientY - this.drag.y) / 140, -1, 1); } });
    win.addEventListener('pointerup', () => { this.drag = null; this.px = this.py = 0; });
  }
  setCamMode(m, notify = true) { this.camMode = clamp(m | 0, 0, 2); if (notify) this.actions.push({ type: 'camera', value: this.camMode }); return this.camMode; }
  consumeActions() { const a = this.actions; this.actions = []; return a; }
  sample() {
    const k = (...c) => (c.some((x) => this.keys.has(x)) ? 1 : 0);
    let pitch = k('KeyS', 'ArrowDown') - k('KeyW', 'ArrowUp') + this.py;
    let roll = k('KeyD', 'ArrowRight') - k('KeyA', 'ArrowLeft') + this.px;
    let tuck = k('ShiftLeft', 'ShiftRight'), flare = k('Space');
    const pads = typeof navigator.getGamepads === 'function' ? navigator.getGamepads() : [];
    for (const gp of pads || []) {
      if (!gp) continue;
      const dz = (v) => (Math.abs(v) < 0.12 ? 0 : v);
      roll += dz(gp.axes[0] || 0); pitch += dz(gp.axes[1] || 0);
      tuck = Math.max(tuck, gp.buttons[6]?.value || 0); flare = Math.max(flare, gp.buttons[7]?.value || 0);
      const pressed = gp.buttons.map((b) => b.pressed);
      const edge = (i) => pressed[i] && !this.prevPad[i];
      if (edge(3)) this.setCamMode((this.camMode + 1) % 3);
      if (edge(2)) { this.bullet = !this.bullet; this.actions.push({ type: 'bulletTime', value: this.bullet }); }
      if (edge(9)) this.actions.push({ type: 'restart', value: true });
      this.prevPad = pressed;
      break;
    }
    pitch = clamp(pitch, -1, 1); roll = clamp(roll, -1, 1);
    const active = Math.abs(pitch) > 1e-4 || Math.abs(roll) > 1e-4 || tuck > 0 || flare > 0;
    return { pitch, roll, tuck: clamp(tuck, 0, 1), flare: clamp(flare, 0, 1), active, timeScale: this.bullet ? 0.28 : 1 };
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
function showProgress(l) {
  const frac = l.total > 0 ? clamp(l.loaded / l.total, 0, 1) : 0;
  ui.bar.style.width = `${(frac * 100).toFixed(2)}%`;
  ui.phase.textContent = l.phase ? `Loading ${l.phase}` : 'Preparing';
  ui.bytes.textContent = `${(l.loaded / 1048576).toFixed(1)} / ${(l.total / 1048576).toFixed(1)} MB`;
}
function showError(msg, err) {
  console.error('[WingCanyon]', msg, err || '');
  ui.err.style.display = 'block';
  ui.err.textContent = msg + (err?.message ? ` — ${err.message}` : '');
  ui.phase.textContent = 'Stopped';
}
function resizeCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  const maxPx = 2560 * 1440;
  if (w * h > maxPx) { const k = Math.sqrt(maxPx / (w * h)); w = Math.round(w * k); h = Math.round(h * k); }
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

async function boot() {
  const canvas = $('wc-canvas');
  resizeCanvas(canvas);
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    showError('WebGPU is required. Use a recent Chrome, Edge or Safari Technology Preview with WebGPU enabled.');
    return;
  }
  let man;
  try {
    const r = await fetch(url('assets/manifest.json'));
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    man = await r.json();
  } catch (e) { showError('Could not load assets/manifest.json', e); return; }
  if (man.layoutVersion !== LAYOUT) console.warn(`[WingCanyon] manifest layout ${man.layoutVersion} != ${LAYOUT}`);

  const progress = new RunProgress();
  let runId = progress.selectedRun && progress.isUnlocked(progress.selectedRun) ? progress.selectedRun : 'fjord';
  const seed = Number(params.get('seed')) || 1337;
  const loader = new ByteLoader(showProgress);
  const tx = man.textures;
  [man.pilot.json, man.pilot.bin, ...tx.groundAlbArr, ...tx.groundNrmArr, tx.blueNoise, ...runFiles(man, runId)].forEach((f) => loader.expect(sizeOf(man, f)));

  const [FlightControls, CinemaDirector] = await Promise.all([
    optionalExport('./ui/controls_input.js', 'FlightControls'),
    optionalExport('./game/camera_director.js', 'CinemaDirector'),
  ]);

  let pilot, textures, firstRun;
  try {
    [pilot, textures, firstRun] = await Promise.all([loadPilot(loader, man), loadTextures(loader, man), loadRun(loader, man, runId)]);
  } catch (e) { showError('Asset download failed', e); return; }
  const runCache = { [runId]: firstRun };
  ui.phase.textContent = 'Compiling WebGPU pipelines';

  const rendererAssets = {
    textures: { ...textures, sky: firstRun.sky },
    skyRGBMRange: firstRun.skyRGBMRange,
    pilot: pilot.mesh,
    run: { runId, world: firstRun.world, probes: firstRun.probes },
  };
  let renderer = new WingRenderer();
  let post = new PostPipeline();
  try {
    await renderer.init(canvas, rendererAssets, post);
  } catch (e) {
    console.warn('[WingCanyon] PostPipeline init failed, presenting with the built-in ACES blit', e);
    try { renderer = new WingRenderer(); post = null; await renderer.init(canvas, rendererAssets, null); } catch (e2) { showError('WebGPU renderer failed to start', e2); return; }
  }

  // ---------------------------------------------------------------- game state
  const fx = new FxEmitter(1400);
  const cinema = CinemaDirector ? new CinemaDirector() : null;
  let track, sim, scorer, ghostRec, ghost, view, finishedHandled = false, crashShown = false, seenBonus = 0;
  const sound = new WingSound({ baseUrl: url('assets/audio/') });
  const clip = new ClipRecorder(canvas, { audioStream: () => sound.stream(), fps: 60 });
  const orbit = new OrbitCam(canvas);
  let director = false, debugMode = 0, exposureLock = 1, slowMo = false, drs = 1, switching = false;

  const runsForHud = () => ['fjord', 'storm'].map((id) => ({ id, title: RUN_CONFIGS[id].title, subtitle: RUN_CONFIGS[id].subtitle, unlocked: progress.isUnlocked(id) }));
  const hud = new HudTelemetry($('wc-hud-root') || document.body, {
    onRunSelect: (id) => switchRun(id),
    onCamera: (m) => { if (!director) { controls.setCamMode?.(m, false); sim.setCamMode(m); } },
    onDebugMode: (m) => setDebugMode(m),
    onCopyCapsule: () => copyCapsule(),
    onDirector: () => toggleDirector(),
  });

  function setupRun(id) {
    runId = id;
    track = createTrack(id);
    sim = new FlightSim(track, pilot.meta, seed);
    scorer = new ProximityScorer(track);
    ghostRec = new GhostRecorder();
    ghost = progress.ghost(track);
    fx.reset();
    cinema?.reset();
    sound.setTrack?.(track);
    finishedHandled = false; crashShown = false; seenBonus = 0;
    view = sim.view();
    hud.setRuns(runsForHud(), id);
  }
  setupRun(runId);

  const controls = FlightControls ? new FlightControls({ target: canvas, window }) : new BuiltinControls(canvas, window);

  async function switchRun(id) {
    if (id === runId || switching || !RUN_CONFIGS[id]) return;
    if (!progress.isUnlocked(id)) { hud.toast(`${RUN_CONFIGS[id].title} is locked`, 'Beat Soren on Low-Sun Fjord'); return; }
    switching = true;
    hud.toast(RUN_CONFIGS[id].title, 'Loading run');
    try {
      runCache[id] ??= await loadRun(new ByteLoader(), man, id);
      renderer.setRunAssets(runCache[id]);
      setupRun(id);
      const u = new URL(location.href); u.searchParams.set('run', id); history.replaceState(null, '', u);
      hud.toast(RUN_CONFIGS[id].title, RUN_CONFIGS[id].subtitle || '');
    } catch (e) { console.error(e); hud.toast('Run failed to load', e.message); }
    switching = false;
  }

  function restart() {
    view = sim.reset({ camMode: sim.mode });
    scorer.reset(); ghostRec.reset(); fx.reset(); cinema?.reset();
    ghost = progress.ghost(track);
    finishedHandled = false; crashShown = false; seenBonus = 0;
  }

  function setDebugMode(m) {
    debugMode = clamp(m | 0, 0, 6);
    if (debugMode === 2 || debugMode === 3) exposureLock = Number.isFinite(renderer.exposure) && renderer.exposure > 0 ? renderer.exposure : 1;
  }

  function toggleDirector() {
    director = !director;
    if (director) orbit.enter(view.camera, view.pos);
    else { orbit.active = false; if (debugMode !== 0) setDebugMode(0); }
    hud.setDirector(director, { timings: renderer.getPassTimings?.() ?? {}, debugMode, drs });
    hud.toast(director ? 'Director Telemetry' : 'Flight resumed', director ? 'physics frozen · F9 to resume' : '', 1400);
  }

  function buildCapsule() {
    const v = view;
    return {
      kind: 'wing-canyon-repro-capsule', version: 1, createdAt: new Date().toISOString(),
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
    if (director && /^Digit[0-6]$/.test(e.code)) setDebugMode(Number(e.code.slice(5)));
  });
  window.addEventListener('resize', () => resizeCanvas(canvas));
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
    if (view.crashed && !crashShown) { crashShown = true; hud.toast('Impact', 'Enter to restart', 3200); }
    if (view.finished && !finishedHandled) {
      finishedHandled = true;
      const pb = progress.record(view, scorer.score, ghostRec);
      const beat = Number.isFinite(view.rivalFinishTime) ? view.finishTime < view.rivalFinishTime : null;
      hud.toast(`${view.finishTime.toFixed(2)} s${pb ? ' · new PB' : ''}`, beat === null ? `score ${scorer.score}` : beat ? 'Soren beaten' : 'Soren was faster', 4200);
      hud.setRuns(runsForHud(), runId);
    }
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const realDt = clamp((now - lastT) / 1000, 0, 0.1);
    lastT = now;
    const cpu0 = performance.now();
    resizeCanvas(canvas);

    const input = controls.sample(realDt);
    for (const a of controls.consumeActions()) {
      if (a.type === 'camera') { if (director) controls.setCamMode?.(sim.mode, false); else sim.setCamMode(a.value); }
      else if (a.type === 'record') { const on = clip.toggle(runId); hud.toast(on ? 'Recording clip' : 'Clip saved', on ? 'R to stop' : clip.extension.toUpperCase(), 1400); }
      else if (a.type === 'mute') sound.toggleMute?.();
      else if (a.type === 'restart') restart();
      else if (a.type === 'freeze') toggleDirector();
      else if (a.type === 'bulletTime') hud.toast(a.value ? 'Slow-mo' : 'Real time', '', 900);
    }
    const timeScale = Number.isFinite(input.timeScale) ? input.timeScale : 1;
    slowMo = timeScale < 0.999;
    const simDt = director || document.hidden ? 0 : realDt * timeScale;
    if (simDt > 0) view = sim.step(simDt, input);
    gameplay(simDt);

    let cam = view.camera;
    if (director) cam = orbit.camera(view.pos);
    else if (cinema) { try { cam = cinema.enhanceCamera(cam, view, track, simDt || realDt); } catch (e) { console.warn('[WingCanyon] CinemaDirector disabled', e); } }

    if (simDt > 0) fx.step(simDt, view, track);
    const shutter = debugMode === 5 ? 0 : slowMo ? 0.3 : 0.5;
    const fxPack = debugMode === 6 ? EMPTY_FX : fx.pack(cam.pos, cam.vel, shutter);
    const R = view.rival;
    const simState = {
      time: view.t, dt: Math.max(simDt, 1e-4),
      camera: { pos: cam.pos, fwd: cam.fwd, up: cam.up, fovY: cam.fovYRad ?? cam.fovY ?? 1.05 },
      pilot: {
        pos: view.pos, mat: view.pilotMat, vel: view.vel, airspeed: view.airspeed, aoa: view.aoa, gLoad: view.gLoad,
        inflation: view.membraneInflation, canopyDeploy: view.canopyDeploy, soil: view.soilAmount,
        bonesDQ: view.boneDQ, cageOffsets: view.cageOffsets, flare: input.flare || 0,
      },
      rival: R ? { visible: R.visible !== false, pos: R.pos, mat: R.mat, vel: R.vel, airspeed: R.airspeed, bonesDQ: R.boneDQ } : { visible: false },
      crashSoil: view.soilAmount, wallProx: view.wallProx, debugMode,
      exposure: debugMode === 2 ? exposureLock * 4 : debugMode === 3 ? exposureLock * 0.25 : undefined,
      shutterScale: shutter, lensWetness: fxPack.lensWetness ?? 0,
      drs: debugMode === 4 ? 0.5 : drs,
    };
    try {
      const keepPost = renderer.post;
      if (debugMode === 1) renderer.post = null;
      renderer.renderFrame(simState, fxPack);
      renderer.post = keepPost;
      const sz = [renderer.renderW, renderer.renderH, renderer.canvasW, renderer.canvasH].join('x');
      if (sz !== postSize) { postSize = sz; if (debugMode === 1) renderer.post?.resize?.(renderer.renderW, renderer.renderH, renderer.canvasW, renderer.canvasH); }
    } catch (e) { if (renderErr++ < 3) console.error('[WingCanyon] renderFrame', e); }

    sound.update?.(view, simDt > 0 ? simDt : realDt);

    frameMs += (realDt * 1000 - frameMs) * 0.08;
    drsClock += realDt;
    if (drsClock > 0.5 && !director && renderer.post?.recommendRenderScale) {
      drsClock = 0;
      drs = clamp(renderer.post.recommendRenderScale(frameMs, drs) || drs, 0.5, 1);
    }
    hud.update({
      airspeed: view.airspeed, altitude: view.pos[2], glide: view.glideRatio, wallProx: view.wallProx,
      combo: scorer.multiplier, intensity: scorer.intensity, score: scorer.score,
      rivalGap: R?.gapSeconds, ghostDelta: ghost ? ghost.splitDelta(view.t, view.s) : null, hasGhost: !!ghost,
      camMode: sim.mode, slowMo, recording: clip.recording, recSeconds: clip.elapsed, muted: !!sound.muted, autopilot: view.autopilot,
    });
    hudClock += realDt;
    if (director && hudClock > 0.2) {
      hudClock = 0;
      hud.setDirector(true, { timings: renderer.getPassTimings?.() ?? {}, debugMode, frameMs: performance.now() - cpu0, drs });
    }
  }

  window.wingCanyon = {
    renderer, hud, clip, sound, manifest: man, loadCapsule, buildCapsule, switchRun, setDebugMode, toggleDirector,
    get sim() { return sim; }, get view() { return view; }, get runId() { return runId; },
  };

  ui.bar.style.width = '100%';
  ui.phase.textContent = 'Ready';
  const start = async () => {
    ui.load.classList.add('wc-gone');
    canvas.focus();
    try { await sound.unlock(); sound.preload(); } catch (e) { console.warn('[WingCanyon] audio unavailable', e); }
  };
  ui.start.classList.add('wc-ready');
  ui.start.addEventListener('click', start, { once: true });
  if (params.has('autostart')) start();
  requestAnimationFrame((t) => { lastT = t; frame(t); });
}

boot().catch((e) => showError('Wing Canyon failed to start', e));
