import test from 'node:test';
import assert from 'node:assert/strict';
import { createTrack } from '../src/track_path.js';
import { FreeLookController, SkyChallengeSystem, GAME_MODES, LIGHTING_PRESETS } from '../src/game/sky_challenges.js';

const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vLen = (a) => Math.hypot(a[0], a[1], a[2]);

test('SkyChallengeSystem: all 18 slalom rings and 12 explore rings + 10 thermal pillars stay clear of rock SDF', () => {
  for (const runId of ['fjord', 'storm']) {
    const track = createTrack(runId);
    const sys = new SkyChallengeSystem(track, 'rings');
    assert.equal(sys.rings.length, 18);
    for (const r of sys.rings) {
      const sd = track.rockSignedDistance(...r.pos);
      assert.ok(sd.dist >= 10.5, `${runId} ${r.id} too close to rock: ${sd.dist.toFixed(2)}m`);
    }

    sys.setMode('explore');
    assert.equal(sys.rings.length, 12);
    assert.equal(sys.pillars.length, 10);
    for (const r of sys.rings) {
      const sd = track.rockSignedDistance(...r.pos);
      assert.ok(sd.dist >= 11.0, `${runId} explore ${r.id} too close to rock: ${sd.dist.toFixed(2)}m`);
    }
  }
  assert.equal(GAME_MODES.length, 4);
  assert.ok(LIGHTING_PRESETS.day.dayMix > LIGHTING_PRESETS.cinema.dayMix);
});

test('SkyChallengeSystem: threading ring center awards PERFECT bonus, increments combo, and thermal pillars boost lift', () => {
  const track = createTrack('fjord');
  let passedEv = null;
  let caughtThermal = false;
  const sys = new SkyChallengeSystem(track, 'rings', {
    onRingPass: (ev) => { passedEv = ev; },
    onThermalCatch: () => { caughtThermal = true; },
  });

  const r0 = sys.rings[0];
  const before = [r0.pos[0] - r0.fwd[0] * 12, r0.pos[1] - r0.fwd[1] * 12, r0.pos[2] - r0.fwd[2] * 12];
  const after = [r0.pos[0] + r0.fwd[0] * 12, r0.pos[1] + r0.fwd[1] * 12, r0.pos[2] + r0.fwd[2] * 12];
  sys.update({ pos: before, s: r0.s - 12, crashed: false }, 1 / 60);
  const sum = sys.update({ pos: after, s: r0.s + 12, crashed: false }, 1 / 60);

  assert.ok(passedEv && passedEv.perfect === true, 'center crossing triggers PERFECT');
  assert.equal(sum.cleared, 1);
  assert.equal(sum.combo, 1);
  assert.ok(sum.bonusScore >= 450);

  // Explore thermal pillar boost
  sys.setMode('explore');
  const pil = sys.pillars[0];
  sys.update({ pos: [pil.pos[0] + 4, pil.pos[1], pil.pos[2] + 30], s: 320, crashed: false }, 1 / 60);
  assert.equal(caughtThermal, true);
  assert.ok(sys.activeThermalBoost > 0.8);
});

test('FreeLookController: 360-degree spherical Chase orbit & Helmet head-turn preserve right-handed orthonormal basis and rock clearance', () => {
  const track = createTrack('fjord');
  const fl = new FreeLookController({ mouseMode: 'look' });
  const sp = track.spineAt(1000);
  const pilotPos = [sp.x, sp.y, sp.zIdeal];
  const baseCam = {
    mode: 0,
    pos: [pilotPos[0], pilotPos[1] - 3.4, pilotPos[2] + 0.3],
    prevPos: [pilotPos[0], pilotPos[1] - 3.4, pilotPos[2] + 0.3],
    vel: [0, 58, -12],
    right: [1, 0, 0],
    up: [0, 0, 1],
    fwd: [0, 1, 0],
    fovYRad: 1.0,
  };

  for (const yaw of [-Math.PI, -1.4, -0.5, 0, 0.8, 2.1, Math.PI]) {
    for (const pitch of [-1.1, 0, 1.1]) {
      fl.targetYaw = fl.yaw = yaw;
      fl.targetPitch = fl.pitch = pitch;
      fl.targetZoom = fl.zoom = 1.6;
      for (const mode of [0, 1, 2]) {
        const out = fl.apply({ ...baseCam, mode }, pilotPos, track, 0);
        assert.ok(Math.abs(vLen(out.fwd) - 1) < 1e-5);
        assert.ok(Math.abs(vLen(out.right) - 1) < 1e-5);
        assert.ok(Math.abs(vLen(out.up) - 1) < 1e-5);
        assert.ok(Math.abs(vDot(out.right, out.fwd)) < 1e-5);
        const rxF = vCross(out.right, out.fwd);
        assert.ok(Math.hypot(rxF[0] - out.up[0], rxF[1] - out.up[1], rxF[2] - out.up[2]) < 1e-5);
        if (mode === 0) {
          assert.ok(track.rockSignedDistance(...out.pos).dist >= 1.5);
        }
      }
    }
  }

  fl.recenter(true);
  assert.equal(fl.isLooking, false);
});

test('SkyChallengeSystem.packGpuGates: packs finite 64-byte WebGPU 3D depth-occluded gate & thermal instances', () => {
  const track = createTrack('fjord');
  const sys = new SkyChallengeSystem(track, 'rings');
  const sp = track.spineAt(180);
  const view = { pos: [sp.x, sp.y, sp.zIdeal], rival: { visible: true, pos: [sp.x + 4, sp.y + 35, sp.zIdeal - 4] } };
  const camPos = [sp.x, sp.y - 3.4, sp.zIdeal + 0.4];
  const packedRings = sys.packGpuGates(view, camPos, 1.2);
  assert.ok(packedRings.opaqueCount >= 6, 'packs visible upcoming 3D rings + rival beacon');
  assert.equal(packedRings.transCount, 0);
  assert.equal(packedRings.total, packedRings.opaqueCount);
  for (let i = 0; i < packedRings.total * 16; i++) {
    assert.ok(Number.isFinite(packedRings.data[i]), `finite float at ${i}`);
  }

  sys.setMode('explore');
  const packedExp = sys.packGpuGates(view, camPos, 2.5);
  assert.ok(packedExp.opaqueCount >= 4 && packedExp.transCount >= 4);
  assert.equal(packedExp.total, packedExp.opaqueCount + packedExp.transCount);

  sys.setMode('zen');
  assert.equal(sys.packGpuGates(view, camPos, 0).total, 0);
});
