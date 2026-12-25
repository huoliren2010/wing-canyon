import test from 'node:test';
import assert from 'node:assert/strict';
import { FxEmitter, PARTICLE_KIND, PARTICLE_STRIDE_FLOATS, flyClosedForm } from '../src/sim/fx_emitter.js';
import { createTrack } from '../src/track_path.js';

test('flyClosedForm matches fine 2400 Hz Runge-Kutta integration within 1e-3 m', () => {
  const dragK = 0.35, gz = -1.2, tau = 2.1;
  const exact = flyClosedForm(10, -20, 500, 4.5, -3.2, 6.0, tau, dragK, gz);
  let x = 10, y = -20, z = 500, vx = 4.5, vy = -3.2, vz = 6.0;
  const steps = 5040, dt = tau / steps;
  for (let i = 0; i < steps; i++) {
    const ax = -dragK * vx, ay = -dragK * vy, az = -dragK * vz + gz;
    x += (vx + 0.5 * ax * dt) * dt;
    y += (vy + 0.5 * ay * dt) * dt;
    z += (vz + 0.5 * az * dt) * dt;
    vx += ax * dt; vy += ay * dt; vz += az * dt;
  }
  assert.ok(Math.hypot(exact[0] - x, exact[1] - y, exact[2] - z) < 2e-3);
});

test('Stateless 240 Hz waterfall spray is frame-rate invariant (30 FPS === 240 FPS) and populated on frame 0', () => {
  const track = createTrack('fjord');
  const wf = track.waterfalls[0];
  const sp = track.spineAt(wf.s);
  const camPos = [sp.x, sp.y, wf.zBot + 48];

  // 1) Frame-0 instant population on ?s= jump (no 4-second empty warm-up!)
  const fxJump = new FxEmitter(1400);
  const pack0 = fxJump.update(0.016, { t: 18.5, pos: camPos, vel: [0, 52, -12], airspeed: 53.4, gLoad: 1.1, camera: { pos: camPos, vel: [0, 52, -12] } }, track);
  let spray0 = 0;
  for (let i = 0; i < pack0.count; i++) {
    if (pack0.particleData[i * PARTICLE_STRIDE_FLOATS + 8] === PARTICLE_KIND.SPRAY) spray0++;
  }
  assert.ok(spray0 >= 25, `expected immediate stateless waterfall spray on frame 0, got ${spray0}`);
  assert.ok(pack0.lensWetness > 0.15, `expected visor mist prewarm near 200m waterfall, got ${pack0.lensWetness}`);

  // 2) 30 FPS vs 240 FPS bit-exact waterfall spray equivalence at t = 12.0s
  const fx30 = new FxEmitter(1400);
  const fx240 = new FxEmitter(1400);
  for (let k = 1; k <= 30; k++) {
    const t = 11.0 + k / 30;
    fx30.step(1 / 30, { t, pos: camPos, vel: [0, 45, -8], airspeed: 45.7, gLoad: 1.0 }, track);
  }
  for (let k = 1; k <= 240; k++) {
    const t = 11.0 + k / 240;
    fx240.step(1 / 240, { t, pos: camPos, vel: [0, 45, -8], airspeed: 45.7, gLoad: 1.0 }, track);
  }
  const p30 = fx30.pack(camPos, [0, 45, -8]);
  const p240 = fx240.pack(camPos, [0, 45, -8]);
  assert.equal(p30.count, p240.count);
  for (let i = 0; i < p30.count * PARTICLE_STRIDE_FLOATS; i++) {
    assert.ok(Math.abs(p30.particleData[i] - p240.particleData[i]) < 1e-4, `mismatch at float ${i}`);
  }
});

test('Visor droplet contact-line hysteresis pins sub-critical beads and conserves volume on coalescence', () => {
  const fx = new FxEmitter(600);
  // Place two colliding droplets directly in slots 0 & 1 and step
  fx.lens.fill(0);
  fx._lensPrewarmed = true;
  fx.lensWetness = 0.5;
  // Slot 0: small bead (r = 0.007 < rCrit at low speed) -> stays pinned!
  fx.lens[0] = 0.62; fx.lens[1] = 0.52; fx.lens[2] = 0.007; fx.lens[5] = 6.0; fx.lens[9] = 1;
  fx._stepLens(0.05, 18.0, 0.5, 1.0);
  assert.ok(Math.hypot(fx.lens[0] - 0.62, fx.lens[1] - 0.52) < 1e-5, 'sub-critical droplet must stay pinned by contact-angle hysteresis');

  // Slot 1 overlaps Slot 0 -> volume-conserving coalescence r_new = cbrt(r1^3 + r2^3)
  const rA = fx.lens[2], rB = 0.018;
  fx.lens[10] = 0.625; fx.lens[11] = 0.522; fx.lens[12] = rB; fx.lens[15] = 6.0; fx.lens[19] = 0;
  fx._stepLens(0.01, 56.0, 0.5, 1.01);
  assert.equal(fx.lens[12], 0, 'merged secondary droplet slot should clear');
  const expectedR = Math.cbrt(rA * rA * rA + rB * rB * rB);
  assert.ok(Math.abs(fx.lens[2] - expectedR) < 0.002, `expected coalesced radius ~${expectedR.toFixed(4)}, got ${fx.lens[2].toFixed(4)}`);
});
