// Fixed-step flight dynamics. World Z is up, local Y points through the visor.
import { clamp, mix, smoothstep as smooth, spineX, idealFlightZ, canyonHalfWidth } from '../track_path.js';

export const STEP = 1 / 240,
  MASS = 82,
  AREA = 1.85,
  SPAN = 1.68;
const G = 9.81,
  RAD = Math.PI / 180;
const { sin, cos, hypot, atan2, exp, abs, max, min } = Math;
export const density = (z) => 1.225 * exp(-z / 8500);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
export const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
export const unit = (a) => mul(a, 1 / (hypot(...a) || 1));
export const cross = ([x, y, z], [u, v, w]) => [y * w - z * v, z * u - x * w, x * v - y * u];
const wrap = (x) => atan2(sin(x), cos(x));

// Low-camber trim CL=.24 balances ~82 kg at altitude. The cubic joins the
// high-camber peak with zero slope, then separated flow raises base drag.
export function polar(alpha, tuck = 0, brake = 0) {
  const a = alpha / RAD,
    x = clamp((a - 13) / 9, 0, 1),
    stall = smooth(22, 46, a);
  const cl =
    a < 13
      ? max(-0.36, (0.24 * a) / 13)
      : 0.24 + 0.94 * x * x * (3 - 2 * x) + ((0.24 * 9) / 13) * x * (1 - x) ** 2 - 0.83 * stall;
  const cd = 0.24 / 6.7 + (cl * cl) / (0.24 * 6.7) + 0.9 * stall + 0.099 * tuck + 0.35 * brake;
  return { cl, cd };
}

// Columns of the body-to-world matrix. Positive bank lowers the right wing.
export function axes({ yaw, pitch, bank }) {
  const f = [sin(yaw) * cos(pitch), cos(yaw) * cos(pitch), sin(pitch)];
  const r0 = [cos(yaw), -sin(yaw), 0],
    n0 = cross(r0, f);
  const r = add(mul(r0, cos(bank)), n0, -sin(bank));
  return [r, f, cross(r, f)];
}

export function windAt(p, track, hit) {
  const [x, y, z] = p.pos,
    t = p.t + p.seed * 0.013,
    g = track.gustStrength;
  const near = 1 - smooth(0, 12, hit.dist);
  const sun = max(0, dot([hit.nx, hit.ny, hit.nz], track.sunDir));
  const rotor = near * (1 - abs(hit.nz));
  // Broad valley lift plus deterministic smaller-scale eddies and spray.
  let lateral = 0.85 * sin(y * 0.024 + t * 0.93) + 0.43 * sin(z * 0.052 - t * 2.1) + rotor * 2 * cos(4 * t);
  let vertical = 0.5 * cos(0.016 * x + 0.031 * y + t) + rotor * (4 * sun + 1.4 * sin(t * 5));
  for (const w of track.waterfalls) {
    const spray =
      (1 - smooth(w.radius * 0.45, w.radius * 2, hypot(p.s - w.s, p.u - w.uOffset))) *
      smooth(w.zBot - 15, w.zBot, z) *
      (1 - smooth(w.zTop, w.zTop + 20, z));
    lateral += 4 * spray * sin(8 * t);
    vertical -= 5 * spray;
  }
  return [
    g * lateral,
    3 + g * sin(t * 0.84 + y * 0.01),
    2.6 +
      1.65 * smooth(1780, 2200, y) +
      2.4 * smooth(1850, 2100, y) * (1 - smooth(2300, 2550, y)) +
      g * vertical,
  ];
}

// Smooth wall line, retreating to centre before the arch. Use world Y as
// independent variable so the controller also works off the centre spline.
function line(y, rival) {
  const side = rival ? -1 : 1;
  const inset = rival ? mix(4, 12, smooth(960, 1260, y)) : mix(11, 15, smooth(960, 1260, y));
  const wall =
    (0.89 * canyonHalfWidth(y) - inset) * smooth(0, 390, y) * (1 - smooth(1500, 1850, y)) +
    4 * smooth(20, 200, y);
  const offset = wall + 40 * smooth(2020, 2400, y) * (1 - smooth(2600, 3150, y));
  const x = spineX(y) + side * offset;
  const dive = idealFlightZ(y) - 30 * exp(-(((y - 1920) / 245) ** 2));
  const z = mix(dive, 698 - 0.212 * (y - 1920) - 0.121 * Math.max(0, y - 2310), smooth(1880, 2000, y));
  return [x, z];
}

export function createPilot(track, s, seed, rival = false) {
  const sp = track.spineAt(s);
  // The wall offset changes the projected station on a bend. Invert it
  // before spawning, so reset checkpoints use the same s as race timing.
  let y = s;
  for (let j = 0; j < 7; j++) y += s - track.projectSU(line(y, rival)[0], y).s;
  const [x, z] = line(y, rival),
    [x1, z1] = line(y + 1, rival);
  const pos = [x, y, z],
    vel = mul(unit([x1 - x, 1, z1 - z]), 57);
  const su = track.projectSU(...pos);
  return {
    pos,
    vel,
    seed,
    rival,
    s: su.s,
    u: su.u,
    t: 0,
    airspeed: 56,
    q: 1550,
    yaw: sp.heading,
    bank: 0,
    pitch: atan2(vel[2] - 2.6, hypot(...vel.slice(0, 2))) + 13 * RAD,
    yawRate: 0,
    rollRate: 0,
    pitchRate: 0,
    aoa: 13 * RAD,
    sideslip: 0,
    gLoad: 1,
    wallProx: track.rockSignedDistance(...pos).dist,
    canopyDeploy: 0,
    opening: false,
    finished: false,
    finishTime: null,
    proximityScore: 0,
  };
}

// Feed forward curvature, then close cross-track and altitude errors using
// velocity feedback. This commands bank and camber only, never position.
export function computeAutopilotInput(p, track, playerS = p.s) {
  const [x, y, z] = p.pos,
    [vx, vy, vz] = p.vel;
  // Public frame views carry a nested rival, internal pilots a role flag.
  const rival = p.rival === true,
    pressure = p.q ?? 0.5 * density(z) * p.airspeed ** 2;
  const [cx, cz] = line(y, rival),
    [lx, lz] = line(y - 24, rival),
    [rx, rz] = line(y + 24, rival);
  const demand = (a, b, c, d, v) =>
    clamp((a + c - 2 * b) * (vy / 24) ** 2 + 1.55 * (((c - a) * vy) / 48 - v) + 0.86 * (b - d), -14, 14);
  const X = demand(lx, cx, rx, x, vx),
    Z = demand(lz, cz, rz, z, vz);
  const h = hypot(vx, vy) || 1,
    speed = hypot(h, vz);
  const lateral = (X * vy) / h,
    up = max(2, ((G + Z) * h) / speed - (X * vx * vz) / (h * speed));
  const wanted = (hypot(lateral, up) * MASS) / (max(300, pressure) * AREA);
  let lo = 0,
    hi = 22 * RAD;
  for (let j = 0; j < 14; j++) {
    const mid = (lo + hi) / 2;
    if (polar(mid).cl < wanted) lo = mid;
    else hi = mid;
  }
  // Soren trades drag for a head start without teleporting when overtaken.
  const pace = rival
    ? clamp(
        (playerS + 14 - p.s) * 0.055 + ((track.deployS * p.t) / track.rival.targetTime - p.s) * 0.023,
        -5,
        6,
      )
    : 0;
  return { bank: atan2(lateral, up), alpha: hi, brake: clamp((p.airspeed - 56 - pace) * 0.016, 0, 0.36) };
}

// Progressively reefed slider. Limit acceleration, then converge to a
// steerable 9.5 m/s glide with a rounded flare just above the bay.
function canopy(p, track, input) {
  const zone = track.spineAt(track.finishS),
    [x, y, z] = p.pos;
  const heading = atan2(zone.x - x, max(12, zone.y - y));
  const steer = input.roll ?? 0;
  const yaw = p.yaw + clamp(wrap(heading - p.yaw), -0.65, 0.65) * STEP + steer * STEP;
  const sink = mix(1.2, 3.6, smooth(1, 10, z)) * (1 - 0.45 * (input.flare || 0));
  const glide = Math.sqrt(9.5 ** 2 - sink ** 2);
  const dv = add([sin(yaw) * glide, cos(yaw) * glide, -sink], p.vel, -1);
  const opening = smooth(0, 0.46, p.canopyDeploy);
  const a = mul(dv, min(2.3, (3.2 * G * opening) / (hypot(...dv) || 1)));
  p.yaw = yaw;
  p.pitch = mix(p.pitch, 1.24, STEP * opening * 2);
  p.bank = mix(p.bank, steer * 0.4, STEP * 4);
  return a;
}

export function advancePilot(p, track, input, hit) {
  const wind = windAt(p, track, hit),
    v = add(p.vel, wind, -1);
  const speed = max(0.1, hypot(...v)),
    dir = unit(v),
    [right, fwd, up] = axes(p);
  const body = [dot(v, right), dot(v, fwd), dot(v, up)];
  p.aoa = atan2(-body[2], body[1]);
  p.sideslip = Math.asin(clamp(body[0] / speed, -1, 1));
  p.q = 0.5 * density(p.pos[2]) * speed ** 2;
  const tuck = +input.tuck || 0,
    flare = +input.flare || 0,
    thermal = Boolean(input.thermal) && !p.rival,
    boost = thermal ? clamp(+input.boost || 0, 0, 1) : 0;
  const { cl, cd } = polar(p.aoa, tuck, input.brake ?? flare);
  const lift = unit(cross(right, dir));
  // Compressible cells spill air above trim, increasing profile drag in a dive.
  const spill = 0.08 * (1 - tuck) * smooth(65, 80, speed);
  const force = add(add(mul(lift, cl), dir, -cd - spill), right, -0.25 * p.sideslip);
  let a = mul(force, (p.q * AREA) / MASS);
  a[2] -= G;
  if (thermal && !input.deploy) {
    p.opening = false;
    if (p.canopyDeploy > 0) p.canopyDeploy = max(0, p.canopyDeploy - STEP * 2.2);
  } else if (p.s >= track.deployS || input.deploy || (flare && p.pos[2] < 350)) {
    p.opening = true;
  }
  if (p.opening) {
    p.canopyDeploy = min(1, p.canopyDeploy + STEP / 1.4);
    const blend = smooth(0, 0.25, p.canopyDeploy);
    a = add(mul(a, 1 - blend), canopy(p, track, input), blend);
  } else {
    if (thermal) {
      const pitchCmd = clamp(+(input.pitch || 0), -1, 1);
      const pullUp = max(0, pitchCmd);
      const pushDown = max(0, -pitchCmd);
      const ceilFade = 1 - smooth(2150, 2550, p.pos[2]);
      const climbCmd = clamp(pullUp * 0.95 + boost * 1.05, 0, 1.45) * (1 - 0.65 * tuck) * (1 - 0.75 * flare) * ceilFade;
      const diveCmd = clamp(pushDown + 0.85 * tuck, 0, 1.4);
      const targetHSpd = tuck > 0.08
        ? mix(58, 76, tuck)
        : flare > 0.08
          ? mix(55, 39, flare)
          : 57 + 9 * boost + 2 * pullUp;
      const hSpeed = hypot(p.vel[0], p.vel[1]);
      const hFwd = [sin(p.yaw), cos(p.yaw), 0];
      const hThrust = clamp((targetHSpd - hSpeed) * 2.2 + 4.6 + 7.5 * boost, -4, 26);
      a = add(a, hFwd, hThrust);
      // Ground/water thermal cushion keeps low wave-skimming & ridge soaring smooth
      const cushion = 8.5 * (1 - smooth(3, 24, hit.dist)) * (1 - 0.7 * tuck);
      if (diveCmd > 0.06 && climbCmd < 0.06) {
        a[2] += cushion * 0.4;
      } else {
        const sunLift = max(0, dot([hit.nx, hit.ny, hit.nz], track.sunDir)) * (1 - smooth(8, 65, hit.dist));
        const rawVz = (1.1 + 2.4 * sunLift + 18.0 * climbCmd) * ceilFade;
        const targetVz = min(rawVz, 0.44 * max(46, hSpeed));
        const vzGain = climbCmd > 0.05 ? 2.6 : 1.45;
        a[2] += clamp((targetVz - p.vel[2]) * vzGain, -6.5, 23.0) + cushion;
      }
      // Soft 13.6 km arena boundary wind gently guides pilot back toward fjord vista
      const dxFar = p.pos[0],
        dyFar = p.pos[1] - 2100,
        rFar = hypot(dxFar, dyFar);
      if (rFar > 6800) {
        const pullBack = min(18, (rFar - 6800) * 0.015);
        a[0] -= (dxFar / rFar) * pullBack;
        a[1] -= (dyFar / rFar) * pullBack;
      }
    }
    // Damped roll, pitch and coordinated yaw servos. Resolve the desired
    // attack about the banked lateral axis instead of pitching in world Z.
    const bank = input.bank ?? (input.roll || 0) * 1.12;
    const alpha = input.alpha ?? (13 + 7 * (input.pitch || 0) - 13 * tuck + 22 * flare) * RAD;
    const rawPitch = atan2(v[2], hypot(v[0], v[1])) + alpha * cos(p.bank);
    const pitch = thermal ? clamp(rawPitch, -0.92, 0.58) : rawPitch;
    const yaw = atan2(v[0], v[1]) + (alpha * sin(p.bank)) / max(0.55, cos(p.pitch));
    const rollGain = clamp((p.q * AREA * SPAN) / 42, 30, 160);
    p.rollRate += STEP * (rollGain * (bank - p.bank) - 1.85 * Math.sqrt(rollGain) * p.rollRate);
    p.pitchRate += STEP * (160 * wrap(pitch - p.pitch) - 23 * p.pitchRate);
    p.yawRate += STEP * (130 * wrap(yaw - p.yaw) - 21 * p.yawRate);
    p.bank += STEP * p.rollRate;
    p.pitch += STEP * p.pitchRate;
    p.yaw += STEP * p.yawRate;
  }
  p.gLoad = hypot(a[0], a[1], a[2] + G) / G;
  p.vel = add(p.vel, a, STEP);
  p.pos = add(p.pos, p.vel, STEP);
  p.t += STEP;
  p.aoa = mix(p.aoa, 0.12, p.canopyDeploy);
  p.airspeed = mix(speed, hypot(...p.vel), p.canopyDeploy);
  const su = track.projectSU(...p.pos);
  p.s = su.s;
  p.u = su.u;
  p.wallProx = hit.dist;
  p.proximityScore += STEP * speed * (1 - smooth(0, 18, hit.dist));
  if (!thermal && p.s >= track.finishS && !p.finished) {
    p.finished = true;
    p.finishTime = p.t;
  }
}

// Independent physical state so a crash or a replay cannot reset the rival.
export class RivalPilot {
  constructor(track, s, seed) {
    this.p = createPilot(track, s + track.rival.headStartS, seed + 1, true);
  }
  step(track, playerS) {
    const p = this.p;
    if (!p.finished)
      advancePilot(p, track, computeAutopilotInput(p, track, playerS), track.rockSignedDistance(...p.pos));
  }
}
