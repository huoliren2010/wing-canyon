// Sixteen rigid segments, four XPBD substeps per physics tick. Segment
// fractions and transverse radii follow de Leva (1996), male data, with
// the trunk split across pelvis and thorax. Gear adds a helmet and pack.
import { STEP, MASS, add, mul, unit, dot, cross } from './aero.js';
import { clamp } from '../track_path.js';
import { orientation, conjugate, rotate, rotation, product, normalizeQ, worldJoints } from './skeleton.js';

const h = STEP / 4,
  zero = () => [0, 0, 0];
const friction = { granite: 0.62, scree: 0.88, snow: 0.32 };
const material = ['granite', 'scree', 'granite', 'snow', 'water'];
const anatomy = [
  // proximal bone, distal bone, parent body, mass fraction, gyration, radius, angular limit
  [1, 3, -1, 0.153, 0.328, 0.145, 0],
  [3, 5, 0, 0.2816, 0.328, 0.167, 0.58],
  [5, 6, 1, 0.0694, 0.315, 0.15, 0.98],
  [21, 21, 1, 0, 0.34, 0.128, 0.12],
  [8, 9, 1, 0.0271, 0.269, 0.081, 2.3],
  [9, 10, 4, 0.0162, 0.265, 0.068, 2.45],
  [10, 10, 5, 0.0061, 0.513, 0.061, 0.87],
  [12, 13, 1, 0.0271, 0.269, 0.081, 2.3],
  [13, 14, 7, 0.0162, 0.265, 0.068, 2.45],
  [14, 14, 8, 0.0061, 0.513, 0.061, 0.87],
  [15, 16, 0, 0.1416, 0.329, 0.102, 1.62],
  [16, 17, 10, 0.0433, 0.246, 0.078, 2.35],
  [17, 17, 11, 0.0137, 0.245, 0.069, 0.76],
  [18, 19, 0, 0.1416, 0.329, 0.102, 1.62],
  [19, 20, 13, 0.0433, 0.246, 0.078, 2.35],
  [20, 20, 14, 0.0137, 0.245, 0.069, 0.76],
];
const bodyOf = [0, 0, 0, 1, 1, 2, 2, 1, 4, 5, 6, 1, 7, 8, 9, 10, 11, 12, 13, 14, 15, 3];
const limit = (v, max) => mul(v, Math.min(1, max / (Math.hypot(...v) || 1)));
const local = (b, x) => rotate(conjugate(b.q), add(x, b.pos, -1));
function logRotation(q) {
  const v = q.slice(0, 3),
    r = Math.hypot(...v);
  return mul(v, ((q[3] < 0 ? -2 : 2) * Math.atan2(r, Math.abs(q[3]))) / (r || 1));
}
function turn(b, dr) {
  b.q = normalizeQ(product(rotation(dr), b.q));
}

// Broad-phase the full capsule set, then sample both caps and the shaft.
// The launch platform has a discontinuous edge with a misleading tiny nz.
export function contact(track, caps, centre) {
  if (centre.dist > 3.5) return null;
  let worst = null;
  for (let j = 0; j < 112; j += 8) {
    for (const f of [0, 0.5, 1]) {
      const x = [0, 1, 2].map((k) => caps[j + k] + f * (caps[j + 4 + k] - caps[j + k]));
      const hit = track.rockSignedDistance(...x);
      const d = hit.dist - caps[j + 3];
      if (hit.s < 18 && hit.nz < 0.1 && x[2] - hit.floorZ > caps[j + 3]) continue;
      if (d <= 0 && (!worst || d < worst.d))
        worst = { hit, d, x, body: [1, 1, 2, 3, 4, 5, 7, 8, 10, 11, 13, 14, 6, 9][j / 8] };
    }
  }
  return worst;
}

// XPBD ball joint with rotational Jacobians at the two anchors. Lambdas
// persist between constraint iterations and reset each substep.
function joint(a, b, brace) {
  const ra = rotate(a.q, b.anchorA),
    rb = rotate(b.q, b.anchorB);
  const delta = add(add(b.pos, rb), add(a.pos, ra), -1);
  const dist = Math.hypot(...delta);
  if (dist > 1e-9) {
    const n = mul(delta, 1 / dist),
      ja = cross(ra, n),
      jb = cross(rb, n);
    const w = a.im + b.im + a.ii * dot(ja, ja) + b.ii * dot(jb, jb),
      alpha = 2e-8 / (h * h);
    const dl = (dist - alpha * b.lambda) / (w + alpha);
    b.lambda += dl;
    a.pos = add(a.pos, n, a.im * dl);
    b.pos = add(b.pos, n, -b.im * dl);
    turn(a, mul(ja, a.ii * dl));
    turn(b, mul(jb, -b.ii * dl));
  }
  // Restrict neck, hip and shoulder swing, with narrower off-axis limits
  // at knees and elbows. A decaying reflex pulls the chin and arms in.
  const r = logRotation(product(conjugate(a.q), b.q));
  const target = limit(r, b.angle);
  if (b.knee || b.elbow) {
    const hinge = b.knee ? 0 : 2;
    for (let i = 0; i < 3; i++) if (i !== hinge) target[i] = clamp(target[i], -0.29, 0.29);
    if (b.knee) target[0] = Math.min(0.09, target[0]);
    else target[2] += (b.side * 0.9 - target[2]) * 0.008 * brace;
  }
  if (b.part === 'head') target[0] += (-0.6 - target[0]) * 0.012 * brace;
  const correction = rotate(a.q, add(r, target, -1));
  const scale = 0.65 / (a.ii + b.ii);
  turn(a, mul(correction, a.ii * scale));
  turn(b, mul(correction, -b.ii * scale));
}

export class CrashXPBD {
  constructor(p, rig, pose, impact, blows) {
    const points = worldJoints(rig, pose, p),
      root = orientation(p);
    this.time = this.soilAmount = 0;
    this.bodies = [];
    const total = anatomy.reduce((m, a) => m + a[3], 0);
    anatomy.forEach(([i, j, parent, f, k, radius, angle], id) => {
      const mass = ((MASS - 5) * f) / total + (id === 3 ? 4 : id === 2 ? 1 : 0);
      const q = product(root, pose[i].q);
      const pos = add(points[i], add(points[j], points[i], -1), id === 2 ? 0.8 : 0.5);
      const length = Math.max(radius * 2, Math.hypot(...add(points[i], points[j], -1)));
      const b = {
        parent,
        pos,
        q,
        vel: p.vel.slice(),
        omega: zero(),
        im: 1 / mass,
        ii: 1 / (mass * (length * k) ** 2),
        part: ['torso', 'torso', 'head', 'pack'][id] ?? 'limb',
        radius,
        angle,
        knee: id === 11 || id === 14,
        elbow: id === 5 || id === 8,
        side: id === 5 ? 1 : -1,
        soil: 0,
        last: -1,
      };
      // Store body centres in rest coordinates for bind-relative skinning.
      b.bind = add(rig.joints[i], local(b, points[i]), -1);
      if (parent >= 0) {
        b.anchorA = local(this.bodies[parent], points[i]);
        b.anchorB = local(b, points[i]);
      }
      this.bodies.push(b);
    });
    this.origin = local(this.bodies[0], p.pos);
    this.impact(this.bodies[impact.body], impact.hit, impact.x, blows, p.t);
  }
  impact(b, hit, pos, blows, t) {
    const surface = material[hit.matId] ?? 'granite',
      n = [hit.nx, hit.ny, hit.nz];
    const speed = Math.max(0, -dot(n, b.vel));
    if (speed > 1.4 && this.time - b.last > 0.09) {
      blows.push({ part: b.part, surface, speed, pos: pos.slice(), t });
      b.last = this.time;
      if (surface !== 'water') {
        b.soil = clamp(b.soil + 0.02 * speed, 0, 1);
        this.soilAmount = clamp(this.soilAmount + 0.004 * speed, 0, 1);
      }
    }
    if (surface === 'water') {
      // Quadratic drag arrests the entry, then shallow buoyancy restores Z.
      b.vel = mul(b.vel, 1 / (1 + h * (4 + Math.hypot(...b.vel))));
      b.vel[2] += h * Math.min(42, 100 * (b.radius - hit.dist));
    } else {
      const tangent = add(b.vel, n, speed);
      const slip = Math.max(0, 1 - (friction[surface] * speed) / (Math.hypot(...tangent) || 1));
      b.vel = add(mul(tangent, slip), n, 0.105 * speed);
      b.pos = add(b.pos, n, clamp(b.radius - hit.dist, 0, 0.08));
    }
  }
  step(p, track, blows) {
    const bodies = this.bodies;
    for (let sub = 0; sub < 4; sub++) {
      this.time += h;
      for (const b of bodies) {
        b.lambda = 0;
        b.vel[2] -= 9.81 * h;
        b.pos = add(b.pos, b.vel, h);
        turn(b, mul(b.omega, h));
        const hit = track.rockSignedDistance(...b.pos);
        if (hit.dist <= b.radius) this.impact(b, hit, b.pos, blows, p.t + sub * h);
        // Reconstruct velocity from joint displacements only. Terrain
        // depenetration must never become launch energy on the next tick.
        b.free = b.pos;
        b.rotated = b.q;
      }
      const brace = Math.exp(-this.time * 3) * Math.min(1, Math.hypot(...bodies[0].vel) / 18);
      for (let pass = 0; pass < 5; pass++)
        for (let i = 1; i < 16; i++) {
          const b = bodies[i];
          joint(bodies[b.parent], b, brace);
        }
      for (const b of bodies) {
        b.vel = limit(mul(add(b.vel, add(b.pos, b.free, -1), 1 / h), 0.9989), 85);
        const dq = product(b.q, conjugate(b.rotated));
        b.omega = limit(mul(add(b.omega, logRotation(dq), 1 / h), 0.991), 28);
      }
    }
    p.t += STEP;
    p.crashTime = this.time;
    p.pos = add(bodies[0].pos, rotate(bodies[0].q, this.origin));
    p.vel = bodies[0].vel.slice();
    p.airspeed = Math.hypot(...p.vel);
    p.q = 0;
    p.gLoad = 0;
    const su = track.projectSU(...p.pos);
    p.s = su.s;
    p.u = su.u;
  }
  pose(p) {
    const inv = conjugate(orientation(p));
    return bodyOf.map((id) => {
      const b = this.bodies[id],
        q = product(inv, b.q);
      return { q, d: add(rotate(inv, add(b.pos, p.pos, -1)), rotate(q, b.bind), -1) };
    });
  }
}
