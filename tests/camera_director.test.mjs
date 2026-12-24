import test from 'node:test';
import assert from 'node:assert/strict';
import { createTrack, idealFlightZ, canyonHalfWidth } from '../src/track_path.js';
import { CinemaDirector } from '../src/game/camera_director.js';
import { FlightControls, applyResponseCurve, BULLET_TIME_SCALE } from '../src/ui/controls_input.js';

const DEG = Math.PI / 180;
const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vLen = (a) => Math.hypot(a[0], a[1], a[2]);
const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vCross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

function assertOrthonormalRightHanded(cam, label = '') {
  for (const key of ['pos', 'prevPos', 'vel', 'right', 'up', 'fwd']) {
    assert.ok(Array.isArray(cam[key]) && cam[key].length === 3, `${label} ${key} vec3`);
    assert.ok(cam[key].every(Number.isFinite), `${label} ${key} finite`);
  }
  assert.ok(Number.isFinite(cam.fovYRad) && cam.fovYRad > 0.3 && cam.fovYRad < 2.1, `${label} fovYRad=${cam.fovYRad}`);
  assert.ok(Math.abs(vLen(cam.right) - 1) < 1e-5, `${label} |right|=1`);
  assert.ok(Math.abs(vLen(cam.up) - 1) < 1e-5, `${label} |up|=1`);
  assert.ok(Math.abs(vLen(cam.fwd) - 1) < 1e-5, `${label} |fwd|=1`);
  assert.ok(Math.abs(vDot(cam.right, cam.up)) < 1e-5, `${label} right.up=0`);
  assert.ok(Math.abs(vDot(cam.right, cam.fwd)) < 1e-5, `${label} right.fwd=0`);
  assert.ok(Math.abs(vDot(cam.up, cam.fwd)) < 1e-5, `${label} up.fwd=0`);
  const rxF = vCross(cam.right, cam.fwd);
  assert.ok(vLen(vSub(rxF, cam.up)) < 1e-5, `${label} right x fwd === up`);
}

function makeSimState(track, s, t, overrides = {}) {
  const sp = track.spineAt(s);
  const archDrop = 28 * Math.exp(-(((s - track.arch.s) / 220) ** 2));
  const z = idealFlightZ(s) - archDrop;
  const u = overrides.u ?? 4 * Math.sin(s * 0.002);
  const pos = [sp.x + sp.rx * u, sp.y + sp.ry * u, z];
  const spNext = track.spineAt(s + 2);
  const zNext = idealFlightZ(s + 2) - 28 * Math.exp(-(((s + 2 - track.arch.s) / 220) ** 2));
  const rawVel = [spNext.x - sp.x, spNext.y - sp.y, zNext - z];
  const vl = vLen(rawVel) || 1;
  const airspeed = overrides.airspeed ?? 58;
  const vel = rawVel.map((v) => (v / vl) * airspeed);
  const dir = vel.map((v) => v / airspeed);
  const dist = track.rockSignedDistance(pos[0], pos[1], pos[2]).dist;

  const basePos = [pos[0] - dir[0] * 3.6, pos[1] - dir[1] * 3.6, pos[2] - dir[2] * 3.6 + 1.05];
  const baseFwdRaw = [pos[0] + dir[0] * 3 - basePos[0], pos[1] + dir[1] * 3 - basePos[1], pos[2] + dir[2] * 3 - basePos[2]];
  const fl = vLen(baseFwdRaw) || 1;
  const baseFwd = baseFwdRaw.map((v) => v / fl);
  const baseRightRaw = vCross(baseFwd, [0, 0, 1]);
  const rl = vLen(baseRightRaw) || 1;
  const baseRight = baseRightRaw.map((v) => v / rl);
  const baseUp = vCross(baseRight, baseFwd);

  const baseCamera = {
    mode: overrides.mode ?? 0,
    pos: basePos,
    prevPos: basePos.slice(),
    vel: vel.slice(),
    right: baseRight,
    up: baseUp,
    fwd: baseFwd,
    fovYRad: overrides.fovYRad ?? (1.04 + 0.002 * airspeed),
  };

  const simState = {
    t,
    s,
    u,
    pos,
    vel,
    airspeed,
    gLoad: overrides.gLoad ?? 1.05,
    wallProx: overrides.wallProx ?? Math.max(8, dist),
    rival: overrides.rival ?? {
      visible: true,
      s: s + 12,
      pos: [pos[0] - sp.rx * 14, pos[1] - sp.ry * 14 + 12, pos[2] + 2],
    },
  };
  return { baseCamera, simState };
}

class FakeTarget {
  constructor() {
    this.handlers = new Map();
    this.width = 1280;
    this.height = 720;
  }
  addEventListener(type, fn) {
    if (!this.handlers.has(type)) this.handlers.set(type, new Set());
    this.handlers.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this.handlers.get(type)?.delete(fn);
  }
  emit(type, evt = {}) {
    for (const fn of this.handlers.get(type) ?? []) fn(evt);
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, width: this.width, height: this.height };
  }
}

test('CinemaDirector: orthonormal right-handed basis across all modes and tracks', () => {
  for (const runId of ['fjord', 'storm']) {
    const track = createTrack(runId);
    for (const mode of [0, 1, 2]) {
      const director = new CinemaDirector();
      const dt = 1 / 60;
      let s = track.startS;
      let t = 0;
      for (let i = 0; i < 60; i++) {
        const { baseCamera, simState } = makeSimState(track, s, t, { mode });
        const cam = director.enhanceCamera(baseCamera, simState, track, dt);
        assertOrthonormalRightHanded(cam, `${runId}/mode=${mode}/s=${s.toFixed(1)}`);
        s += 68;
        t += dt;
      }
      // Edge cases: zero dt, NaN dt, vertical look
      const edge = makeSimState(track, 900, t, { mode });
      edge.baseCamera.fwd = [0, 0, -1];
      edge.baseCamera.up = [0, 0, 1];
      assertOrthonormalRightHanded(director.enhanceCamera(edge.baseCamera, edge.simState, track, 0), 'zero-dt');
      assertOrthonormalRightHanded(director.enhanceCamera(edge.baseCamera, edge.simState, track, Number.NaN), 'nan-dt');
    }
  }
});

test('CinemaDirector: Opening Jump Reveal silhouettes against low sun and blends cut-free into Chase', () => {
  const track = createTrack('fjord');
  const director = new CinemaDirector();
  const dt = 1 / 60;

  const launch = makeSimState(track, track.startS, 0, { mode: 0, wallProx: 25, gLoad: 1.0 });
  const c0 = director.enhanceCamera(launch.baseCamera, launch.simState, track, dt);
  assertOrthonormalRightHanded(c0, 'launch');
  assert.ok(director.openingWeight > 0.99, `expected openingWeight≈1 at startS, got ${director.openingWeight}`);
  assert.ok(c0.fovYRad >= 60.5 * DEG, `opening starts wide (>= ~61°), got ${(c0.fovYRad / DEG).toFixed(2)}°`);
  assert.ok(vDot(c0.fwd, track.sunDir) > 0.35, `expected pilot backlit against low sun, dot=${vDot(c0.fwd, track.sunDir)}`);
  assert.ok(track.rockSignedDistance(...c0.pos).dist > 0.5, 'opening camera stays clear of cliff rock');

  let prev = c0;
  let maxStep = 0;
  let maxDotDrop = 1;
  for (let i = 1; i <= 140; i++) {
    const s = track.startS + i * 0.95;
    const { baseCamera, simState } = makeSimState(track, s, i * dt, { mode: 0, wallProx: 25, gLoad: 1.0 });
    const cam = director.enhanceCamera(baseCamera, simState, track, dt);
    assertOrthonormalRightHanded(cam, `open/s=${s.toFixed(1)}`);
    maxStep = Math.max(maxStep, vLen(vSub(cam.pos, prev.pos)));
    maxDotDrop = Math.min(maxDotDrop, vDot(cam.fwd, prev.fwd));
    prev = cam;
    if (s >= 110) {
      assert.equal(director.openingWeight, 0);
      // seamless handoff into the intimate action-cam chase: 2.75 - 3.15 m behind the pilot, 55° - 61° FOV
      const dChase = vLen(vSub(cam.pos, simState.pos));
      assert.ok(dChase > 2.5 && dChase < 3.4, `expected intimate chase distance at s=${s}, got ${dChase.toFixed(3)}m`);
      assert.ok(cam.fovYRad >= 55 * DEG - 1e-4 && cam.fovYRad <= 61 * DEG + 1e-4, `chase FOV ${(cam.fovYRad / DEG).toFixed(2)}°`);
    }
  }
  assert.ok(maxStep < 2.2, `unexpected opening camera jump: ${maxStep.toFixed(2)}m`);
  assert.ok(maxDotDrop > 0.992, `unexpected opening angle snap: min dot=${maxDotDrop.toFixed(4)}`);
});

test('CinemaDirector: smooth cut-free transitions across s=0..4100m in Chase, Helmet, and Telephoto', () => {
  const track = createTrack('fjord');
  const dt = 1 / 60;
  const speed = 58;

  for (const mode of [0, 1, 2]) {
    const director = new CinemaDirector();
    let prev = null;
    let maxPosStep = 0;
    let minFwdDot = 1;
    let minFov = Infinity;
    let maxFov = -Infinity;

    for (let i = 0; i * speed * dt <= 4100; i++) {
      const s = i * speed * dt;
      const { baseCamera, simState } = makeSimState(track, s, i * dt, { mode, wallProx: 18, gLoad: 1.1 });
      const cam = director.enhanceCamera(baseCamera, simState, track, dt);
      assertOrthonormalRightHanded(cam, `mode=${mode}/s=${s.toFixed(0)}`);
      minFov = Math.min(minFov, cam.fovYRad);
      maxFov = Math.max(maxFov, cam.fovYRad);

      if (mode === 2) {
        const rockD = track.rockSignedDistance(...cam.pos).dist;
        assert.ok(rockD > 0.4, `telephoto camera clipped rock at s=${s.toFixed(1)}, dist=${rockD.toFixed(2)}`);
      }
      if (prev) {
        const step = vLen(vSub(cam.pos, prev.pos));
        const dFwd = vDot(cam.fwd, prev.fwd);
        maxPosStep = Math.max(maxPosStep, step);
        minFwdDot = Math.min(minFwdDot, dFwd);
      }
      prev = cam;
    }

    if (mode === 2) {
      assert.ok(minFov >= 26 * DEG - 1e-4, `telephoto min FOV violated: ${(minFov / DEG).toFixed(2)}°`);
      assert.ok(maxFov <= 62 * DEG + 1e-4, `telephoto max FOV violated: ${(maxFov / DEG).toFixed(2)}°`);
      assert.ok(maxPosStep < 14, `telephoto dolly jump too big: ${maxPosStep.toFixed(2)}m`);
      assert.ok(minFwdDot > 0.988, `telephoto whip-pan discontinuity: min dot=${minFwdDot.toFixed(4)}`);
    } else {
      assert.ok(maxPosStep < 2.6, `mode ${mode} jump too big: ${maxPosStep.toFixed(2)}m`);
      assert.ok(minFwdDot > 0.99, `mode ${mode} angle snap: min dot=${minFwdDot.toFixed(4)}`);
    }
  }
});

test('CinemaDirector: stations cover waterfalls & Kjerag arch, arch whip-pan & air-wake spike', () => {
  const track = createTrack('fjord');
  const director = new CinemaDirector();
  const stations = director.getStations(track);
  const byId = Object.fromEntries(stations.map((st) => [st.id, st]));

  assert.ok(byId['waterfall-1'], 'waterfall-1 station missing');
  assert.ok(byId['waterfall-2'], 'waterfall-2 station missing');
  assert.ok(byId['kjerag-arch'], 'kjerag-arch station missing');
  assert.ok(Math.abs(byId['waterfall-1'].s - 1120) < 1, 'wf1 station near s=1120');
  assert.ok(Math.abs(byId['waterfall-2'].s - 2580) < 1, 'wf2 station near s=2580');
  assert.ok(Math.abs(byId['kjerag-arch'].s - 1920) < 1, 'arch station near s=1920');

  // Verify Kjerag arch operator sits strictly UNDER the granite arch ceiling and outside rock
  const archSt = byId['kjerag-arch'];
  const sp = track.spineAt(track.arch.s);
  const archCeiling = sp.zFloor + track.arch.zOffsetAboveFloor - 0.018 * archSt.u * archSt.u - track.arch.crownZThickness * 0.75;
  assert.ok(archSt.pos[2] < archCeiling - 4, `arch cam (${archSt.pos[2].toFixed(1)}) must be under ceiling (${archCeiling.toFixed(1)})`);
  assert.ok(archSt.pos[2] > sp.zFloor + 4, 'arch cam above floor');
  assert.ok(track.rockSignedDistance(...archSt.pos).dist > 1.0, 'arch cam outside solid rock');

  // Telephoto zoom: tight FOV far away (waterfall-2, ~173m) vs wide FOV close arch flyby (~4m)
  const far = makeSimState(track, 2720, 1.0, { mode: 2, rival: { visible: false } });
  for (let i = 0; i < 60; i++) director.enhanceCamera(far.baseCamera, far.simState, track, 1 / 60);
  const camFar = director.enhanceCamera(far.baseCamera, far.simState, track, 1 / 60);
  assert.ok(camFar.fovYRad < 32 * DEG, `expected tight telephoto far FOV, got ${(camFar.fovYRad / DEG).toFixed(1)}°`);

  // Place pilot directly beside the arch lens (< 5 m) to trigger wake shake spike + wide FOV
  const nearDir = new CinemaDirector();
  const nearState = makeSimState(track, 1920, 2.0, { mode: 2, airspeed: 62 });
  nearState.simState.pos = [archSt.pos[0] + 4.0, archSt.pos[1], archSt.pos[2]];
  nearState.simState.rival = { visible: false };
  const camNear = nearDir.enhanceCamera(nearState.baseCamera, nearState.simState, track, 1 / 60);
  assert.ok(nearDir.wakeEnergy > 0.25, `expected air-wake spike <10m, got ${nearDir.wakeEnergy}`);
  // Step a few more ticks to confirm FOV opens wide toward 62°
  let camCloseSettled = camNear;
  for (let i = 0; i < 40; i++) {
    nearState.simState.t += 1 / 60;
    camCloseSettled = nearDir.enhanceCamera(nearState.baseCamera, nearState.simState, track, 1 / 60);
  }
  assert.ok(camCloseSettled.fovYRad > camFar.fovYRad + 0.2, 'FOV widens sharply on close flyby vs far approach');
  assert.ok(camCloseSettled.fovYRad <= 62 * DEG + 1e-4 && camFar.fovYRad >= 26 * DEG - 1e-4);
  assert.equal(nearDir.activeStation, 'kjerag-arch');

  // Rival Soren framing bias pulls camera aim slightly toward nearby rival
  const dSolo = new CinemaDirector();
  const dDuo = new CinemaDirector();
  const soloState = makeSimState(track, 1120, 5.0, { mode: 2, rival: { visible: false } });
  const duoState = makeSimState(track, 1120, 5.0, { mode: 2 });
  duoState.simState.rival = { visible: true, s: 1135, pos: [soloState.simState.pos[0] + 45, soloState.simState.pos[1] + 20, soloState.simState.pos[2] + 5] };
  const cSolo = dSolo.enhanceCamera(soloState.baseCamera, soloState.simState, track, 1 / 60);
  const cDuo = dDuo.enhanceCamera(duoState.baseCamera, duoState.simState, track, 1 / 60);
  assert.ok(vLen(vSub(cDuo.fwd, cSolo.fwd)) > 0.02, 'rival Soren biases telephoto aim slightly');
});

test('CinemaDirector: proximity shake & G-breathing engage without fighting calm cruise', () => {
  const track = createTrack('fjord');
  const dCalm = new CinemaDirector();
  const dIntense = new CinemaDirector();
  const dHelmet = new CinemaDirector();

  const calm = makeSimState(track, 1000, 12.3, { mode: 0, wallProx: 28, gLoad: 1.0 });
  const intense = makeSimState(track, 1000, 12.3, { mode: 0, wallProx: 1.2, gLoad: 3.3, airspeed: 66 });
  const helmet = makeSimState(track, 1000, 12.3, { mode: 1, wallProx: 1.2, gLoad: 3.3, airspeed: 66 });

  const cCalm = dCalm.enhanceCamera(calm.baseCamera, calm.simState, track, 1 / 60);
  const cIntense = dIntense.enhanceCamera(intense.baseCamera, intense.simState, track, 1 / 60);
  const cHelmet = dHelmet.enhanceCamera(helmet.baseCamera, helmet.simState, track, 1 / 60);

  // calm Helmet POV is left exactly as the sim supplied it; calm Chase is only re-framed (no shake) to the action-cam distance
  const calmHelmet = makeSimState(track, 1000, 12.3, { mode: 1, wallProx: 28, gLoad: 1.0 });
  const cCalmHelmet = new CinemaDirector().enhanceCamera(calmHelmet.baseCamera, calmHelmet.simState, track, 1 / 60);
  assert.equal(vLen(vSub(cCalmHelmet.pos, calmHelmet.baseCamera.pos)), 0, 'calm helmet cruise leaves baseCamera untouched');
  const calmDist = vLen(vSub(cCalm.pos, calm.simState.pos));
  assert.ok(calmDist >= 2.74 && calmDist <= 3.16, `calm chase distance ${calmDist.toFixed(3)}m must sit in 2.75-3.15m`);
  assert.ok(vLen(vSub(cIntense.pos, intense.baseCamera.pos)) > 0.03, 'chase camera shakes under 1.2m prox & 3.3G');
  assert.ok(vLen(vSub(cHelmet.pos, helmet.baseCamera.pos)) < 0.06, 'helmet POV stays visor-safe');
  assert.ok(cIntense.fovYRad > cCalm.fovYRad, 'G-breathing widens FOV slightly');
  assertOrthonormalRightHanded(cIntense, 'intense-chase');
  assertOrthonormalRightHanded(cHelmet, 'intense-helmet');
});

test('CinemaDirector: intimate low-sun action-cam chase framing (2.75-3.15 m, 55°-61° FOV, bank-coupled shoulder)', () => {
  const track = createTrack('fjord');
  const dt = 1 / 60;
  const director = new CinemaDirector();
  let minD = Infinity;
  let maxD = -Infinity;
  let minFov = Infinity;
  let maxFov = -Infinity;
  let prev = null;
  let maxStep = 0;
  for (let i = 0; i < 700; i++) {
    const s = 200 + i * 1.5;
    const { baseCamera, simState } = makeSimState(track, s, i * dt, { mode: 0, wallProx: 30, gLoad: 1.0, airspeed: 40 + 40 * Math.min(1, i / 400) });
    const cam = director.enhanceCamera(baseCamera, simState, track, dt);
    assertOrthonormalRightHanded(cam, `frame/s=${s.toFixed(0)}`);
    const d = vLen(vSub(cam.pos, simState.pos));
    minD = Math.min(minD, d);
    maxD = Math.max(maxD, d);
    minFov = Math.min(minFov, cam.fovYRad);
    maxFov = Math.max(maxFov, cam.fovYRad);
    if (prev) maxStep = Math.max(maxStep, vLen(vSub(cam.pos, prev.pos)));
    prev = cam;
  }
  assert.ok(minD > 2.6 && maxD < 3.3, `chase distance range ${minD.toFixed(3)}..${maxD.toFixed(3)} m`);
  assert.ok(minFov >= 55 * DEG - 1e-4 && maxFov <= 61 * DEG + 1e-4, `chase FOV ${(minFov / DEG).toFixed(2)}..${(maxFov / DEG).toFixed(2)}°`);
  assert.ok(maxStep < 2.6, `framing is spring-smoothed, max step ${maxStep.toFixed(2)} m`);

  // a hard right bank shoulders the lens toward the carve and lowers it; the mirrored bank mirrors the offset
  const mk = (bank) => {
    const d = new CinemaDirector();
    const st = makeSimState(track, 1500, 30, { mode: 0, wallProx: 3, gLoad: 1.0, airspeed: 70 });
    st.simState.bank = bank;
    let cam;
    for (let i = 0; i < 90; i++) {
      st.simState.t += dt;
      cam = d.enhanceCamera(st.baseCamera, st.simState, track, dt);
    }
    return { cam, st, d };
  };
  const R = mk(55 * DEG);
  const L = mk(-55 * DEG);
  const flat = mk(0);
  const lateral = (o) => vDot(vSub(o.cam.pos, o.st.simState.pos), o.st.baseCamera.right); // world-lateral (the lens re-aims at the pilot)
  assert.ok(lateral(R) > lateral(flat) + 0.15, 'right bank shifts the lens right');
  assert.ok(lateral(L) < lateral(flat) - 0.15, 'left bank shifts the lens left');
  assert.ok(vDot(vSub(R.cam.pos, flat.cam.pos), [0, 0, 1]) < 0.01, 'carve lowers / never raises the lens');
  assert.ok(R.d.chaseDistance >= 2.75 && R.d.chaseDistance <= 3.15, 'carve distance stays inside the action-cam band');
});

test('FlightControls: keyboard, bullet-time 0.28x, actions, pointer curve & gamepad bounds', () => {
  const win = new FakeTarget();
  const canvas = new FakeTarget();
  const actions = [];
  let gamepads = [];

  const ctrl = new FlightControls({
    target: canvas,
    window: win,
    getGamepads: () => gamepads,
    onAction: (t, v) => actions.push({ t, v }),
  });

  // Idle matches FlightSim shape and leaves autopilot active=false
  const idle = ctrl.sample(1 / 60);
  assert.deepEqual(Object.keys(idle).sort(), ['active', 'flare', 'pitch', 'roll', 'timeScale', 'tuck']);
  assert.equal(idle.active, false);
  assert.equal(idle.timeScale, 1.0);

  // Response curve sanity
  assert.equal(applyResponseCurve(0.02, 0.08, 1.6), 0);
  assert.equal(applyResponseCurve(-0.05, 0.08, 1.6), 0);
  assert.equal(applyResponseCurve(1.0, 0.08, 1.6), 1);
  assert.equal(applyResponseCurve(-1.0, 0.08, 1.6), -1);
  assert.ok(applyResponseCurve(0.5, 0.08, 1.8) < 0.5 && applyResponseCurve(0.5, 0.08, 1.8) > 0);

  // Keyboard flight + Shift tuck + Space flare
  win.emit('keydown', { code: 'KeyW', preventDefault() {} });
  win.emit('keydown', { code: 'ArrowRight', preventDefault() {} });
  win.emit('keydown', { code: 'ShiftLeft' });
  win.emit('keydown', { code: 'Space', preventDefault() {} });
  const kb = ctrl.sample(1 / 60);
  assert.equal(kb.pitch, -1);
  assert.equal(kb.roll, 1);
  assert.equal(kb.tuck, 1);
  assert.equal(kb.flare, 1);
  assert.equal(kb.active, true);
  win.emit('keyup', { code: 'KeyW' });
  win.emit('keyup', { code: 'ArrowRight' });
  win.emit('keyup', { code: 'ShiftLeft' });
  win.emit('keyup', { code: 'Space' });

  // Bullet-time toggle via Tab (0.28x)
  let prevented = false;
  win.emit('keydown', { code: 'Tab', preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(ctrl.sample(1 / 60).timeScale, BULLET_TIME_SCALE);
  assert.equal(BULLET_TIME_SCALE, 0.28);
  win.emit('keydown', { code: 'Tab', repeat: true, preventDefault() {} }); // repeat ignored
  assert.equal(ctrl.sample(1 / 60).timeScale, 0.28);
  win.emit('keydown', { code: 'Tab', preventDefault() {} });
  assert.equal(ctrl.sample(1 / 60).timeScale, 1.0);

  // Camera keys & utility actions do not hijack autopilot
  win.emit('keydown', { code: 'Digit3' });
  assert.equal(ctrl.camMode, 2);
  win.emit('keydown', { code: 'KeyC' });
  assert.equal(ctrl.camMode, 0);
  win.emit('keydown', { code: 'KeyR' });
  win.emit('keydown', { code: 'KeyM' });
  win.emit('keydown', { code: 'Enter' });
  win.emit('keydown', { code: 'F9' });
  assert.equal(ctrl.sample(1 / 60).active, false);
  const fired = actions.map((a) => a.t);
  for (const needed of ['camera', 'record', 'mute', 'restart', 'freeze', 'bulletTime']) {
    assert.ok(fired.includes(needed), `missing action ${needed}`);
  }

  // UI button click must NOT activate pointer drag steering
  canvas.emit('pointerdown', { button: 0, pointerId: 1, clientX: 400, clientY: 300, target: { tagName: 'BUTTON' } });
  canvas.emit('pointermove', { pointerId: 1, clientX: 600, clientY: 450 });
  assert.equal(ctrl.sample(1 / 60).active, false);

  // Canvas drag activates pointer steering with curve and releases cleanly
  canvas.emit('pointerdown', { button: 0, pointerId: 2, clientX: 400, clientY: 300, target: { tagName: 'CANVAS' } });
  canvas.emit('pointermove', { pointerId: 2, clientX: 540, clientY: 300 });
  for (let i = 0; i < 20; i++) ctrl.sample(1 / 60);
  const dragged = ctrl.sample(1 / 60);
  assert.ok(dragged.roll > 0.8 && dragged.roll <= 1.0, `expected strong right roll, got ${dragged.roll}`);
  assert.equal(dragged.pitch, 0);
  win.emit('pointerup', { pointerId: 2 });
  for (let i = 0; i < 40; i++) ctrl.sample(1 / 60);
  assert.ok(Math.abs(ctrl.sample(1 / 60).roll) < 0.01, 'drag releases smoothly to neutral');

  // Gamepad dual-stick + analog trigger bounds & edge buttons
  gamepads = [{
    connected: true,
    axes: [-0.85, 0.72, 0, 0],
    buttons: [
      { pressed: false, value: 0 }, // 0 A
      { pressed: false, value: 0 },
      { pressed: false, value: 0 },
      { pressed: false, value: 0 },
      { pressed: true, value: 1 },  // 4 LB bullet-time
      { pressed: true, value: 1 },  // 5 RB camera cycle
      { pressed: false, value: 0.6 }, // 6 LT flare
      { pressed: false, value: 0.9 }, // 7 RT tuck
      { pressed: false, value: 0 },
      { pressed: true, value: 1 },  // 9 Start restart
    ],
  }];
  const gpSample = ctrl.sample(1 / 60);
  assert.ok(gpSample.roll < -0.4 && gpSample.roll >= -1);
  assert.ok(gpSample.pitch > 0.3 && gpSample.pitch <= 1);
  assert.ok(gpSample.tuck > 0.8 && gpSample.tuck <= 1);
  assert.ok(gpSample.flare > 0.5 && gpSample.flare <= 1);
  assert.equal(gpSample.active, true);
  assert.equal(gpSample.timeScale, 0.28);
  assert.equal(ctrl.camMode, 1);

  ctrl.dispose();
});


test('FlightControls & CinemaDirector: Thermal & Pause actions, KeyE boost, and 360 return skip-opening', () => {
  const win = new FakeTarget();
  const canvas = new FakeTarget();
  const fired = [];
  const ctrl = new FlightControls({
    target: canvas,
    window: win,
    getGamepads: () => [],
    onAction: (t) => fired.push(t),
  });

  // KeyE activates boost while preserving exact sample() key contract
  win.emit('keydown', { code: 'KeyE' });
  const sBoost = ctrl.sample(1 / 60);
  assert.deepEqual(Object.keys(sBoost).sort(), ['active', 'flare', 'pitch', 'roll', 'timeScale', 'tuck']);
  assert.equal(ctrl.boost, 1);
  assert.equal(sBoost.active, true);
  ctrl.clearHeld();
  assert.equal(ctrl.boost, 0);
  assert.equal(ctrl.sample(1 / 60).active, false);

  // Escape works even when a modal BUTTON has focus
  win.emit('keydown', { code: 'Escape', target: { tagName: 'BUTTON' } });
  win.emit('keydown', { code: 'KeyT' });
  win.emit('keydown', { code: 'KeyB' });
  win.emit('keydown', { code: 'KeyH' });
  for (const act of ['pause', 'thermal', 'recover', 'help']) {
    assert.ok(fired.includes(act), `expected action ${act}`);
  }
  ctrl.dispose();

  // CinemaDirector skips front-facing launch reveal when thermal=true at s < 110m
  const track = createTrack('fjord');
  const dir = new CinemaDirector();
  const st = makeSimState(track, 45, 25.0, { mode: 0 });
  st.simState.thermal = true;
  const cam = dir.enhanceCamera(st.baseCamera, st.simState, track, 1 / 60);
  assert.equal(dir.openingWeight, 0);
  assertOrthonormalRightHanded(cam, 'thermal-near-launch');
});
