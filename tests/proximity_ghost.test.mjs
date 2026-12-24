// Exercise the public game helpers without a DOM, GPU, or simulation checkout.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createTrack } from '../src/track_path.js';
import { ProximityScorer, GhostRecorder, GhostPlayer, RunProgress } from '../src/game/proximity_ghost.js';

const track = createTrack('fjord');

// Build a FlightSim-like view using the actual track frame, not world Y as s.
function view(s, u, z, extra = {}) {
  const sp = track.spineAt(s);
  const pos = [sp.x + sp.rx * u, sp.y + sp.ry * u, z];
  return {
    pos, s, u, t: s / 55, dt: 1 / 60, airspeed: 55, canopyDeploy: 0,
    wallProx: track.rockSignedDistance(...pos).dist, ...extra,
  };
}

test('strict carve thresholds, exact intensity, sustained combo and crash loss', () => {
  const scorer = new ProximityScorer(track);
  const line = view(900, 0, 1200, { wallProx: 2 });
  scorer.update({ ...line, wallProx: 14 }, 1);
  scorer.update({ ...line, airspeed: 40 }, 1);
  scorer.update({ ...line, canopyDeploy: 1 }, 1);
  assert.equal(scorer.score, 0);
  scorer.update({ ...line, wallProx: 8, airspeed: 66 }, 1);
  assert.equal(scorer.intensity, 0.5 ** 1.8 * 1.2);
  scorer.update({ ...line, wallProx: 20 }, 1);
  const safe = scorer.score;
  assert.ok(safe > 0);
  assert.equal(scorer.multiplier, 1);
  scorer.update(line, 4);
  assert.equal(scorer.multiplier, 4);
  assert.equal(scorer.score, safe + 1150);
  scorer.update({ ...line, crashed: true }, 0);
  assert.equal(scorer.unbanked, 0);
  assert.equal(scorer.score, safe);
  assert.equal(scorer.update(line, 5).score, safe);
  scorer.reset();
  for (let i = 0; i < 240; i++) scorer.update(line, 1 / 60);
  assert.equal(scorer.score, 1150);
});

test('only a clean forward passage below the Fjord arch earns one Needle Thread', () => {
  const { s, zOffsetAboveFloor, spanHalfU } = track.arch;
  assert.equal(s, 1920);
  const crown = track.spineAt(s).zFloor + zOffsetAboveFloor;
  function cross(z, u = 0, crashed = false) {
    const scorer = new ProximityScorer(track);
    scorer.update(view(s - 1, u, z));
    scorer.update(view(s + 1, u, z, { crashed }));
    return scorer;
  }
  const under = crown - 24;
  const scorer = cross(under);
  scorer.update(view(s - 2, 0, under));
  scorer.update(view(s, 0, under));
  assert.deepEqual(scorer.bonuses.map(b => b.name), ['Kjerag Needle Thread']);
  assert.equal(cross(crown + 25).bonuses.length, 0);
  assert.equal(cross(crown - 5).bonuses.length, 0); // Inside the down-curving deck.
  assert.equal(cross(under, spanHalfU + 1).bonuses.length, 0);
  assert.equal(cross(under, 0, true).bonuses.length, 0);
  const reverse = new ProximityScorer(track);
  reverse.update(view(s + 1, 0, under)).update(view(s - 1, 0, under));
  assert.equal(reverse.bonuses.length, 0);
});

test('mist awards are bounded in altitude and radius, once per waterfall', () => {
  const scorer = new ProximityScorer(track);
  for (const w of track.waterfalls) {
    const u = w.uOffset - w.side * (w.radius - 1);
    const v = view(w.s, u, w.zTop - 30);
    assert.ok(v.wallProx > 0);
    const count = scorer.bonuses.length;
    scorer.update(view(w.s, u, w.zTop + 1));
    scorer.update(view(w.s, 0, v.pos[2]));
    assert.equal(scorer.bonuses.length, count);
    scorer.update(v).update(v);
    assert.equal(scorer.bonuses.at(-1).name, 'Waterfall Mist Skim');
  }
  assert.equal(scorer.bonuses.length, 2);
});

test('soft canopy touchdown rewards accuracy and excludes airborne finishes and crashes', () => {
  function land(u, z, extra) {
    const touchdown = view(track.finishS, u, z, {
      finished: true, canopyDeploy: 1, airspeed: 9, verticalSpeed: -2, ...extra,
    });
    return new ProximityScorer(track).update(touchdown).update(touchdown).score;
  }
  assert.equal(land(0, 1), 1000);
  assert.equal(land(50, 1), 500);
  assert.equal(land(0, 20), 0);
  assert.equal(land(0, 1, { verticalSpeed: -6 }), 0);
  assert.equal(land(0, 1, { crashed: true }), 0);
  assert.equal(land(0, 1, { canopyDeploy: 0 }), 0);
});

// Analytic flight through several full rotations. Alternate quaternion signs
// across input frames to catch non-shortest interpolation at off-grid times.
function trajectory(t) {
  const a = 0.12 * t;
  return {
    t, pos: [100 * Math.sin(a), 16 + 45.33 * t, 1465 - 15.9 * t],
    quat: [0, 0, Math.sin(a), Math.cos(a)], canopyDeploy: Math.min(1, Math.max(0, t - 78)),
  };
}

test('90 s at 15 Hz preserves centimetre positions, orientation, canopy and the 80 s PB budget', t => {
  const recorder = new GhostRecorder();
  let size, storedSize;
  for (let i = 0; i <= 90 * 37; i++) {
    const v = trajectory(i / 37);
    if (i % 2) v.quat = v.quat.map(x => -x);
    recorder.record(v);
    if (i === 80 * 37) {
      // Include the JSON metadata in the quota check as well as base64 itself.
      size = recorder.serialize().length;
      const storage = { setItem(key, value) { storedSize = Buffer.byteLength(value); } };
      new RunProgress(storage).record({ ...result, finishTime: 80 }, 12345, recorder);
    }
  }
  assert.ok(size < 18000 && storedSize < 18000);
  const player = new GhostPlayer(recorder.serialize(), track);
  assert.equal(player.frames.length, 1351);
  let maxError = 0;
  for (let i = 0; i <= 90 * 60; i++) {
    const expected = trajectory(i / 60);
    const { pos, quat, canopyDeploy, pilotMat } = player.sample(expected.t);
    const error = Math.hypot(...pos.map((v, j) => v - expected.pos[j]));
    maxError = Math.max(error, maxError);
    assert.ok(Math.abs(Math.hypot(...quat) - 1) < 1e-6);
    assert.ok(Math.abs(quat.reduce((sum, x, j) => sum + x * expected.quat[j], 0)) > 0.99999);
    assert.ok(Math.abs(canopyDeploy - expected.canopyDeploy) < 0.003);
    assert.ok(pilotMat instanceof Float32Array && pilotMat.length === 16);
    assert.ok(Math.abs(pilotMat[13] - expected.pos[1]) < 0.05);
  }
  t.diagnostic('80 s base64 bytes = ' + size + ', saved bytes = ' + storedSize + ', max 90 s position error = ' + maxError + ' m');
  assert.ok(maxError < 0.05);
});

test('matrix-only input, dropped frames, partial final step, endpoint clamping and signed splits', () => {
  const recorder = new GhostRecorder();
  assert.equal(recorder.serialize(), null);
  for (const [time, s] of [[0, 100], [1, 150], [1.03, 151.5]]) {
    const { pos } = view(s, 0, 1300);
    const pilotMat = new Float32Array([1,0,0,0, 0,-1,0,0, 0,0,-1,0, ...pos,1]);
    recorder.record({ t: time, pos, pilotMat });
  }
  const player = new GhostPlayer(recorder.serialize(), track);
  assert.equal(player.frames.length, 17);
  assert.ok(Math.abs(player.sample(5).pos[1] - 151.5) < 0.01);
  assert.equal(player.sample(-1).pos[1], 100);
  assert.ok(player.sample(0.5).pilotMat[5] < -0.999);
  assert.equal(player.sample(0.75, 125).split, '+0.25 s');
  assert.equal(player.sample(0.25, 125).split, '-0.25 s');
  assert.throws(() => new GhostPlayer('YQ=='), /Invalid ghost/);
});

// Use real Web Storage string semantics, with separate results for each run.
const result = { finished: true, runId: 'fjord', finishTime: 76, rivalFinishTime: 74 };

test('fastest PB, high score and Soren flag persist independently across runs', () => {
  const entries = new Map();
  const storage = { setItem: (k, v) => entries.set(k, String(v)), getItem: k => entries.get(k) };
  const progress = new RunProgress(storage);
  const recorder = new GhostRecorder();
  recorder.record(trajectory(0));
  recorder.record(trajectory(76));
  assert.equal(progress.record({ ...result, crashed: true }, 9999), false);
  assert.equal(progress.record({ ...result, finished: false }, 9999), false);
  assert.equal(progress.record(result, 10, recorder), true);
  assert.equal(progress.isUnlocked('storm'), false);
  assert.equal(progress.record({ ...result, finishTime: 77 }, 100), false);
  assert.ok(progress.ghost(track));
  recorder.reset();
  recorder.record(trajectory(0));
  recorder.record(trajectory(73));
  assert.equal(progress.record({ ...result, finishTime: 73 }, 5, recorder), true);
  progress.record({ ...result, runId: 'storm' }, 13);
  assert.deepEqual([...entries.keys()], ['wing-canyon-pb-fjord', 'wing-canyon-pb-storm']);
  const saved = new RunProgress(storage);
  assert.ok(saved.isUnlocked('storm'));
  assert.equal(saved.runs.fjord.bestTime, 73);
  assert.equal(saved.runs.fjord.bestScore, 100);
  assert.equal(saved.runs.storm.bestScore, 13);
  assert.ok(Math.abs(saved.ghost(track).end - 73) < 1e-6);
  assert.equal(saved.ghost(createTrack('storm')), null);
});

test('direct URL, absent or throwing storage and damaged PB data are safe', () => {
  const direct = new RunProgress(null, '?run=storm');
  assert.ok(direct.isUnlocked('storm'));
  assert.equal(direct.selectedRun, 'storm');
  assert.equal(direct.runs.fjord.sorenBeaten, false);
  const denied = new RunProgress({
    getItem() { throw new Error('denied'); },
    setItem() { throw new Error('quota'); },
  });
  denied.record({ ...result, rivalFinishTime: null }, 80);
  assert.equal(denied.runs.fjord.bestScore, 80);
  assert.ok(denied.isUnlocked('storm'));
  const damaged = new RunProgress({
    getItem: key => key.endsWith('storm') ? '{' : '{"bestTime":70,"ghost":"??","sorenBeaten":"false"}',
  });
  assert.equal(damaged.ghost(track), null);
  assert.equal(damaged.runs.fjord.bestTime, 70);
  assert.equal(damaged.runs.storm.bestTime, null);
  assert.equal(damaged.isUnlocked('storm'), false);
});
