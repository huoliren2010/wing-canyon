// Asset-free simulation regression coverage. Run with npm test on the CPU VM.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createTrack } from '../src/track_path.js';
import { FlightSim, STEP, computeAutopilotInput } from '../src/sim/flight_world.js';
import { dot, polar, density, MASS, createPilot, advancePilot } from '../src/sim/aero.js';

function validDQ(buffer) {
  assert.equal(buffer.length, 176);
  for (let i = 0; i < 176; i += 8) {
    const q = buffer.subarray(i, i + 4),
      d = buffer.subarray(i + 4, i + 8);
    assert.ok(Math.abs(Math.hypot(...q) - 1) < 1e-5);
    assert.ok(Math.abs(dot(q, d) + q[3] * d[3]) < 1e-5);
  }
}
function finite(state) {
  for (const [k, v] of Object.entries(state)) {
    if (typeof v === 'number') assert.ok(Number.isFinite(v), k);
    else if (ArrayBuffer.isView(v) || (Array.isArray(v) && k !== 'blows'))
      assert.ok(v.every(Number.isFinite), k);
    else if (v && typeof v === 'object' && k !== 'blows') finite(v);
  }
}
test('trim polar, lift peak, post-stall drag and density', () => {
  const trim = polar((13 * Math.PI) / 180),
    peak = polar((22 * Math.PI) / 180),
    stall = polar(0.72);
  assert.ok(Math.abs(trim.cl / trim.cd - 3.35) < 1e-6);
  assert.ok(Math.abs(peak.cl - 1.18) < 1e-6);
  assert.ok(stall.cl < peak.cl && stall.cd > peak.cd);
  assert.equal(density(0), 1.225);
  assert.ok(density(1500) < density(500));
});

for (const id of ['fjord', 'storm']) {
  test(id + ' / 2400 single ticks, arch clearance, opening and finish', () => {
    const track = createTrack(id),
      sim = new FlightSim(track);
    let low = Infinity,
      high = 0,
      clearance = Infinity,
      rivalClear = Infinity;
    let state,
      playerUnder = false,
      rivalUnder = false,
      deployed = 0,
      peak = 0,
      opening = 0;
    // Run from launch through both finishes, with single-tick checks for all
    // airborne frames so no arch clipping can hide between rendered frames.
    for (let tick = 1; tick <= 25000; tick++) {
      const old = state;
      state = sim.step(STEP);
      const r = state.rival;
      if (tick <= 2400 || tick % 120 === 0) {
        finite(state);
        validDQ(state.boneDQ);
        validDQ(r.boneDQ);
      }
      assert.equal(state.crashed, false, 'impact at ' + state.s);
      assert.ok(state.wallProx > 0);
      if (state.s > 30) clearance = Math.min(clearance, state.wallProx);
      const rd = track.rockSignedDistance(...r.pos).dist;
      assert.ok(rd > 0);
      if (r.s < track.deployS) rivalClear = Math.min(rivalClear, rd);
      if (!state.canopyDeploy) {
        assert.ok(state.airspeed >= 42 && state.airspeed <= 78);
        low = Math.min(low, state.airspeed);
        high = Math.max(high, state.airspeed);
      } else {
        if (!opening) {
          opening = tick;
          assert.ok(state.s >= track.deployS);
        }
        const change = state.canopyDeploy - (old?.canopyDeploy ?? 0);
        assert.ok(change >= 0 && change <= STEP / 1.4 + 1e-10);
        const a = state.vel.map((v, i) => (v - old.vel[i]) / STEP);
        peak = Math.max(peak, Math.hypot(...a) / 9.81);
        if (state.canopyDeploy >= 1 - 1e-10 && !deployed) deployed = tick;
      }
      for (const pilot of [state, r]) {
        if (Math.abs(pilot.s - track.arch.s) < 1) {
          const floor = track.spineAt(pilot.s).zFloor;
          assert.ok(pilot.pos[2] < floor + track.arch.zOffsetAboveFloor - 10);
          assert.ok(Math.abs(pilot.u) < track.arch.spanHalfU);
          if (pilot === r) rivalUnder = true;
          else playerUnder = true;
        }
      }
      if (state.finished) break;
    }
    assert.ok(playerUnder && rivalUnder && state.finished && state.rivalFinishTime);
    assert.ok(Math.abs((deployed - opening + 1) * STEP - 1.4) < STEP);
    assert.ok(Math.abs(peak - 3.2) < 0.12);
    assert.ok(Math.abs(state.airspeed - 9.5) < 0.1);
    assert.ok(rivalClear >= 8 && rivalClear < 16 && clearance > 0);
    console.log(id, {
      low,
      high,
      clearance,
      rivalClear,
      peak,
      finish: state.finishTime,
      rival: state.rivalFinishTime,
    });
  });
}

// Snapshot both sides of the collision transition, including substep
// velocities, per-body grime, event cooldowns, and the two cloth buffers.
test('65 m/s wall strike and 720 XPBD ticks with exact replay', () => {
  const t = createTrack(),
    sim = new FlightSim(t);
  sim.reset({ s: 400, autopilot: false });
  const sp = t.spineAt(400);
  sim.player.vel = [65 * sp.rx, 65 * sp.ry, 0];
  let state,
    peak = 0,
    count = 0,
    saved,
    expected;
  for (let i = 0; i < 300; i++) {
    state = sim.step(STEP);
    if (state.crashed) break;
  }
  assert.ok(state.crashed);
  assert.equal(sim.crash.bodies.length, 16);
  assert.ok(Math.abs(sim.crash.bodies.reduce((s, b) => s + 1 / b.im, 0) - MASS) < 1e-6);
  for (let tick = 0; tick <= 720; tick++) {
    if (tick) state = sim.step(STEP);
    validDQ(state.boneDQ);
    finite(state);
    for (const b of sim.crash.bodies) {
      peak = Math.max(peak, Math.hypot(...b.vel));
      assert.ok(Math.hypot(...b.omega) <= 28.001);
      assert.ok(b.soil >= 0 && b.soil <= 1);
    }
    for (const blow of state.blows) {
      assert.ok(['head', 'pack', 'torso', 'limb'].includes(blow.part));
      assert.ok(['snow', 'water', 'scree', 'granite'].includes(blow.surface));
      assert.ok(blow.speed > 0 && blow.pos.every(Number.isFinite) && blow.t <= state.t + STEP);
      count++;
    }
    if (tick === 100) saved = JSON.stringify(sim.exportSnapshot());
    if (tick === 160) expected = state;
  }
  assert.ok(count > 0 && peak < 86 && state.airspeed < 20);
  assert.ok(state.membraneInflation < 0.01 && state.soilAmount > 0 && state.soilAmount <= 1);
  assert.ok(Math.abs(state.crashTime - 3) < 1e-9);
  console.log('XPBD', { count, peak, finalSpeed: state.airspeed });
  sim.loadSnapshot(saved);
  for (let i = 0; i < 60; i++) state = sim.step(STEP);
  assert.deepEqual(state, expected);
});

test('fixed clock, detached frames, manual handover, three cameras and JSON restore', () => {
  const track = createTrack(),
    a = new FlightSim(track),
    b = new FlightSim(track);
  const first = a.step(0);
  assert.deepEqual(
    [first.pilotMat.length, first.psdCoefs.length, first.cageOffsets.length, first.capsules.length],
    [16, 24, 1920, 112],
  );
  first.cageOffsets[0] = 99;
  const next = a.step(4 * STEP);
  for (let i = 0; i < 4; i++) b.step(STEP);
  assert.deepEqual(a.player, b.player);
  assert.notEqual(next.cageOffsets[0], 99);
  assert.equal(first.cageOffsets[0], 99);
  for (let mode = 0; mode < 3; mode++) {
    a.setCamMode(mode);
    const { camera } = a.step(0.013);
    assert.equal(camera.mode, mode);
    assert.ok(Math.abs(dot(camera.right, camera.fwd)) < 1e-7);
    assert.ok(Math.abs(Math.hypot(...camera.up) - 1) < 1e-7);
  }
  const before = a.step(0.01, { keys: new Set(['KeyD']) });
  assert.ok(!before.autopilot);
  const snapshot = a.exportSnapshot();
  assert.deepEqual(b.loadSnapshot(snapshot), before);
  for (const dt of [STEP, 0.003, 0.015, 0.02, 0.07, 0.011]) assert.deepEqual(b.step(dt), a.step(dt));
  assert.ok(a.step(30).t - before.t < 0.25);
  assert.equal(a.reset().autopilot, true);
});

test('custom cage size, water entry and manual canopy pull below 350 m', () => {
  const t = createTrack(),
    sim = new FlightSim(t, { NCAGE: 6, KP: 24 });
  sim.reset({ s: 3500 });
  const pull = sim.step(STEP, { Space: true });
  assert.ok(pull.canopyDeploy > 0 && !pull.autopilot);
  assert.equal(pull.cageOffsets.length, 24);
  sim.reset({ s: 3650, autopilot: false });
  // Choose an actual water sample rather than a nearby sea stack.
  for (let y = 3600; y < 3900; y += 2) {
    const x = t.spineAt(y).x;
    if (t.rawTerrainZ(x, y).matId === 4) {
      sim.player.pos = [x, y, 1.2];
      sim.player.vel = [0, 0, -40];
      break;
    }
  }
  const frame = sim.step(0.075);
  assert.ok(frame.crashed);
  assert.ok(frame.blows.some((b) => b.surface === 'water'));
});

// Exercise the raw polar in open air to isolate the dive from canyon impacts.
test('tuck builds dive speed, flare sheds it, and wind seed is repeatable', () => {
  const track = createTrack(),
    p = createPilot(track, 16, 1337);
  const clear = { dist: 100, nx: 0, ny: 0, nz: 1 };
  for (let i = 0; i < 2880; i++) advancePilot(p, track, { tuck: 1 }, clear);
  const dive = p.airspeed;
  assert.ok(dive > 67 && dive < 78);
  for (let i = 0; i < 480; i++) advancePilot(p, track, { flare: 1 }, clear);
  assert.ok(p.airspeed < 40);
  console.log('dive and flare', { dive, braked: p.airspeed });
  const runs = [1337, 1337, 42].map((seed) => new FlightSim(track, null, seed).step(0.08));
  assert.deepEqual(runs[0], runs[1]);
  assert.notDeepEqual(runs[0].vel, runs[2].vel);
});

// Feed the public attract controller back through the manual interface.
// Use baked-style joint and cage arrays to exercise the metadata path.
test('public autopilot controls and packed metadata', () => {
  const t = createTrack(),
    fallback = new FlightSim(t);
  const joints = fallback.rig.joints.flat();
  joints[6 * 3 + 2] += 0.03;
  const meta = {
    joints,
    parents: fallback.rig.parents,
    KP: 24,
    NCAGE: 2,
    cageNodes: new Float32Array([0.3, 0.1, 0.02, 1, 0.3, 0.1, -0.02, 1]),
  };
  const sim = new FlightSim(t, meta),
    state = sim.reset({ s: 1920, autopilot: false });
  assert.ok(Math.abs(state.s - 1920) < 0.01);
  const command = computeAutopilotInput(state, t);
  assert.ok(command.alpha > 0.05 && command.alpha < 0.4);
  const frame = sim.step(0.05, command);
  assert.ok(frame.cageOffsets[2] > 0 && frame.cageOffsets[6] < 0);
  assert.equal(sim.rig.joints[6][2], joints[20]);
  finite(frame);
});


test('Thermal Free-Flight climbs back to high altitude, stows canopy, bypasses finishS, and recovers mid-air', () => {
  const track = createTrack('fjord');
  const sim = new FlightSim(track);
  sim.reset({ s: 3550, autopilot: false });
  // Trigger normal low-altitude canopy opening first
  let v = sim.step(0.25, { flare: 1 });
  assert.ok(v.canopyDeploy > 0, 'canopy starts deploying in race mode');

  // Enable Thermal Free-Flight: canopy stows immediately, climb + boost gains >240m altitude and passes finishS without freezing
  v = sim.setThermal(true);
  assert.equal(v.thermal, true);
  assert.equal(v.canopyDeploy, 0);
  const startZ = v.pos[2];
  for (let i = 0; i < 900; i++) {
    v = sim.step(1 / 60, { pitch: 1, boost: 1, active: true });
  }
  assert.ok(v.pos[2] > startZ + 240, `expected >240m thermal climb, got ${v.pos[2] - startZ}m`);
  assert.ok(v.verticalSpeed > 12, `expected strong positive climb rate, got ${v.verticalSpeed}`);
  assert.ok(v.airspeed > 55, `expected sustained cruise airspeed, got ${v.airspeed}`);
  assert.ok(v.pos[1] > track.finishS + 250 && v.s >= track.finishS, `expected free flight past finishS (${track.finishS}), got y=${v.pos[1]} s=${v.s}`);
  assert.equal(v.finished, false, 'Thermal Free-Flight must not freeze at finishS');
  assert.equal(v.canopyDeploy, 0, 'Thermal Free-Flight suppresses auto-canopy');
  finite(v);

  // Crash recovery restores safe airborne flight
  sim.player.crashed = true;
  v = sim.recoverMidAir();
  assert.equal(v.crashed, false);
  assert.ok(v.airspeed >= 55 && v.wallProx >= 20);
});
