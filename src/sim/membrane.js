// Two skins per chamber. Each 10 x 8 grid has a pinned leading edge and
// rib seams. Metadata may instead supply packed xyz[w] or nested rest nodes.
import { STEP, dot } from './aero.js';
import { clamp } from '../track_path.js';
import { rotate, orientation, conjugate } from './skeleton.js';

function grid(i, rows) {
  const u = (i % 10) / 9,
    v = (Math.floor(i / 10) % rows) / Math.max(1, rows - 1);
  const cell = Math.floor(i / (20 * rows)) % 3,
    sign = Math.floor(i / (10 * rows)) % 2 ? -1 : 1;
  const x = cell === 2 ? (2 * u - 1) * (0.12 + 0.15 * v) : (cell ? 1 : -1) * (0.14 + u * (0.64 - 0.48 * v));
  return [x, cell === 2 ? -0.14 - 0.77 * v : 0.4 - 0.31 * u - 0.56 * v, 0.013 * sign];
}

export class Membrane {
  constructor(meta) {
    const raw = meta?.cageNodes ?? meta?.cageRest ?? meta?.cage?.nodes ?? meta?.cage;
    const nested = raw?.[0]?.length > 0;
    const count = meta?.NCAGE ?? meta?.nCage ?? meta?.cageCount;
    const stride = raw?.length === count * 4 ? 4 : 3;
    const n = (this.n = count || (nested ? raw.length : Math.floor((raw?.length || 0) / stride)) || 480);
    const rest = (this.rest = new Float64Array(n * 3));
    this.weight = new Float64Array(n);
    this.normal = new Float64Array(n);
    this.inflation = 0.9;
    this.offset = new Float64Array(n * 3);
    this.prev = new Float64Array(n * 3);
    this.cageOffsets = new Float32Array(n * 4);
    const edges = [],
      rows = Math.ceil(n / 60);
    for (let i = 0; i < n; i++) {
      const point = nested ? raw[i] : raw?.slice?.(i * stride, i * stride + 3);
      const xyz = point?.length >= 3 ? point : grid(i, rows);
      rest.set([xyz[0], xyz[1], xyz[2]], 3 * i);
      this.normal[i] = Math.sign(xyz[2]) || 1;
      this.weight[i] = point
        ? clamp((Math.abs(xyz[0]) - 0.07) * 9, 0.05, 1)
        : ((i % 10) % 3 === 0 ? 0.08 : 1) * Math.min(1, (i % (rows * 10)) / 15);
    }
    // Connect only same-skin neighbours. Infer topology once when the
    // baker emits unordered points instead of explicit edge indices.
    for (let i = 0; i < n; i++) {
      const near = [];
      for (let j = 0; j < n; j++) {
        if (i === j || this.normal[i] !== this.normal[j]) continue;
        const dx = rest[3 * i] - rest[3 * j],
          dy = rest[3 * i + 1] - rest[3 * j + 1],
          dz = rest[3 * i + 2] - rest[3 * j + 2];
        const d = Math.hypot(dx, dy, dz);
        if (d > 0.0001 && d < 0.185) near.push([j, d]);
      }
      near.sort((a, b) => a[1] - b[1]);
      for (const [j, d] of near.slice(0, 5)) if (i < j) edges.push(3 * i, 3 * j, d);
    }
    this.edges = new Float64Array(edges);
    this.lambda = new Float64Array(edges.length / 3);
  }
  step(p, hit) {
    const pressure = p.crashed ? 0 : p.q * (0.55 + 0.45 * Math.cos(p.aoa)) * (1 - p.canopyDeploy);
    this.inflation += (clamp(pressure / 1550, 0, 1) - this.inflation) * (p.crashed ? 0.055 : 0.025);
    const x = this.offset,
      old = this.prev,
      rest = this.rest,
      h2 = STEP * STEP;
    const inv = conjugate(orientation(p));
    const g = p.crashed ? rotate(inv, [0, 0, -9.81]) : [0, 0, 0];
    const n = rotate(inv, [hit.nx, hit.ny, hit.nz]);
    const k = 75 + this.inflation * 2850;
    // Forced Verlet step with elastic tethers and local aerodynamic damping.
    for (let i = 0; i < this.n; i++) {
      const at = i * 3,
        w = this.weight[i],
        trail = clamp(0.4 - rest[at + 1], 0, 1);
      const wave = 0.012 * trail * Math.sin(46 * p.t - 19 * rest[at + 1] + 5 * rest[at]);
      const bulge = this.inflation * (this.normal[i] * 0.044 + wave);
      for (let a = 0; a < 3; a++) {
        const j = at + a,
          now = x[j];
        x[j] +=
          (now - old[j]) * (p.crashed ? 0.965 : 0.88) +
          h2 * (w * (g[a] + (a === 2 ? bulge * k : 0)) - (k + 4000 * (1 - w)) * now);
        old[j] = now;
      }
    }
    // XPBD stretch constraints with substep-local multipliers.
    const alpha = 0.000024 / h2;
    this.lambda.fill(0);
    for (let pass = 0; pass < 2; pass++)
      for (let e = 0; e < this.edges.length; e += 3) {
        const i = this.edges[e],
          j = this.edges[e + 1],
          a = this.weight[i / 3],
          b = this.weight[j / 3];
        const dx = rest[i] - rest[j] + x[i] - x[j],
          dy = rest[i + 1] - rest[j + 1] + x[i + 1] - x[j + 1],
          dz = rest[i + 2] - rest[j + 2] + x[i + 2] - x[j + 2];
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9;
        const dl = (this.edges[e + 2] - d - alpha * this.lambda[e / 3]) / (a + b + alpha);
        this.lambda[e / 3] += dl;
        const u = (a * dl) / d,
          v = (b * dl) / d;
        x[i] += u * dx;
        x[i + 1] += u * dy;
        x[i + 2] += u * dz;
        x[j] -= v * dx;
        x[j + 1] -= v * dy;
        x[j + 2] -= v * dz;
      }
    for (let i = 0; i < this.n; i++) {
      const at = 3 * i;
      // Approximate the rock by the local contact plane over the garment.
      if (p.crashed && hit.matId !== 4) {
        const penetration =
          -hit.dist - dot(n, [rest[at] + x[at], rest[at + 1] + x[at + 1], rest[at + 2] + x[at + 2]]);
        if (penetration > 0)
          for (let a = 0; a < 3; a++) {
            x[at + a] += n[a] * Math.min(0.035, penetration);
            old[at + a] = 0.8 * x[at + a] + 0.2 * old[at + a];
          }
      }
      for (let a = 0; a < 3; a++) this.cageOffsets[4 * i + a] = x[at + a];
      this.cageOffsets[4 * i + 3] = this.weight[i] * (1 - this.inflation);
    }
  }
}
