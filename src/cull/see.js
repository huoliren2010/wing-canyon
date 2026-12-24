// Wing Canyon — src/cull/see.js   [owner: feat/render-shaders]
// See   : fast frustum culler (4 side planes + near, optional far) extracted from a
//         column-major WebGPU view-projection (clip z in [0, w]; reverse-Z aware).
// Heap  : Morton-sorted triangle cluster table (bounding spheres + index ranges).
// Sheet : 8 x 12 grid-block batcher over the world XY footprint; each block owns a
//         contiguous run of Morton-ordered clusters. `visible()` culls blocks, then
//         clusters, and merges contiguous survivors into a few drawIndexed ranges.
// Used for the main camera and the near / wide sun-shadow cascades.

const add4 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
const sub4 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];

export class See {
  constructor() {
    this.planes = new Float32Array(24);
    this.count = 0;
  }

  // m: Float32Array(16) column-major; element (row r, col c) = m[c * 4 + r]
  fromMatrix(m, { reverseZ = false, near = true, far = false } = {}) {
    const row = (r) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
    const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    const list = [add4(r3, r0), sub4(r3, r0), add4(r3, r1), sub4(r3, r1)];
    if (near) list.push(reverseZ ? sub4(r3, r2) : r2);
    if (far) list.push(reverseZ ? r2 : sub4(r3, r2));
    this.count = list.length;
    for (let i = 0; i < list.length; i++) {
      const p = list[i];
      const l = Math.hypot(p[0], p[1], p[2]) || 1;
      this.planes[i * 4] = p[0] / l;
      this.planes[i * 4 + 1] = p[1] / l;
      this.planes[i * 4 + 2] = p[2] / l;
      this.planes[i * 4 + 3] = p[3] / l;
    }
    return this;
  }

  sphere(x, y, z, r) {
    const p = this.planes;
    for (let i = 0, o = 0; i < this.count; i++, o += 4) {
      if (p[o] * x + p[o + 1] * y + p[o + 2] * z + p[o + 3] < -r) return false;
    }
    return true;
  }

  // 0 = outside, 1 = intersecting, 2 = fully inside
  classify(x, y, z, r) {
    const p = this.planes;
    let inside = 2;
    for (let i = 0, o = 0; i < this.count; i++, o += 4) {
      const d = p[o] * x + p[o + 1] * y + p[o + 2] * z + p[o + 3];
      if (d < -r) return 0;
      if (d < r) inside = 1;
    }
    return inside;
  }
}

// ---------------------------------------------------------------- Morton / sort
function part1by2(n) {
  n &= 0x3ff;
  n = (n | (n << 16)) & 0x030000ff;
  n = (n | (n << 8)) & 0x0300f00f;
  n = (n | (n << 4)) & 0x030c30c3;
  n = (n | (n << 2)) & 0x09249249;
  return n >>> 0;
}
export function morton3(x, y, z) {
  return (part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2)) >>> 0;
}

// LSD radix sort of (key, value) Uint32 pairs; returns sorted copies.
export function radixSortPairs(keys, vals) {
  const n = keys.length;
  let k0 = Uint32Array.from(keys), v0 = Uint32Array.from(vals);
  let k1 = new Uint32Array(n), v1 = new Uint32Array(n);
  const cnt = new Uint32Array(256);
  for (let shift = 0; shift < 32; shift += 8) {
    cnt.fill(0);
    for (let i = 0; i < n; i++) cnt[(k0[i] >>> shift) & 255]++;
    let sum = 0;
    for (let b = 0; b < 256; b++) { const c = cnt[b]; cnt[b] = sum; sum += c; }
    for (let i = 0; i < n; i++) {
      const b = (k0[i] >>> shift) & 255;
      const dst = cnt[b]++;
      k1[dst] = k0[i];
      v1[dst] = v0[i];
    }
    let t = k0; k0 = k1; k1 = t;
    t = v0; v0 = v1; v1 = t;
  }
  return { keys: k0, vals: v0 };
}

// ------------------------------------------------------------------------ Heap
export class Heap {
  constructor() {
    this.spheres = new Float32Array(0); // [cx, cy, cz, r] per cluster
    this.ranges = new Uint32Array(0);   // [firstIndex, indexCount] per cluster
    this.count = 0;
  }

  // pos: Float32Array vertex data (xyz at offset 0 of each `stride` floats)
  // idx: reordered Uint32 index buffer; bounds: [[firstTri, triCount], ...]
  build(pos, stride, idx, bounds) {
    const n = bounds.length;
    this.count = n;
    this.spheres = new Float32Array(n * 4);
    this.ranges = new Uint32Array(n * 2);
    for (let c = 0; c < n; c++) {
      const [t0, tc] = bounds[c];
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
      for (let k = t0 * 3, e = (t0 + tc) * 3; k < e; k++) {
        const o = idx[k] * stride;
        const x = pos[o], y = pos[o + 1], z = pos[o + 2];
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
        if (z < z0) z0 = z; if (z > z1) z1 = z;
      }
      this.spheres[c * 4] = (x0 + x1) * 0.5;
      this.spheres[c * 4 + 1] = (y0 + y1) * 0.5;
      this.spheres[c * 4 + 2] = (z0 + z1) * 0.5;
      this.spheres[c * 4 + 3] = 0.5 * Math.hypot(x1 - x0, y1 - y0, z1 - z0);
      this.ranges[c * 2] = t0 * 3;
      this.ranges[c * 2 + 1] = tc * 3;
    }
    return this;
  }
}

// ----------------------------------------------------------------------- Sheet
export class Sheet {
  constructor(nx = 8, ny = 12) {
    this.nx = nx;
    this.ny = ny;
    this.heap = new Heap();
    this.blocks = [];          // { c0, c1, sphere: [x, y, z, r] }
    this.out = new Uint32Array(1024);
    this.triCount = 0;
  }

  // Reorders `indices` by (block, Morton(centroid)) and builds clusters.
  // Returns { indices: Uint32Array } (upload this as the index buffer).
  build(vertices, stride, indices, { clusterTris = 384 } = {}) {
    const triCount = (indices.length / 3) | 0;
    this.triCount = triCount;
    const nv = (vertices.length / stride) | 0;
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let v = 0; v < nv; v++) {
      const o = v * stride;
      const x = vertices[o], y = vertices[o + 1], z = vertices[o + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    if (!(maxX > minX)) maxX = minX + 1;
    if (!(maxY > minY)) maxY = minY + 1;
    if (!(maxZ > minZ)) maxZ = minZ + 1;
    const nx = this.nx, ny = this.ny;
    const bw = (maxX - minX) / nx, bh = (maxY - minY) / ny, dz = maxZ - minZ;
    const keys = new Uint32Array(triCount), ids = new Uint32Array(triCount);
    const cl = (v, hi) => (v < 0 ? 0 : v > hi ? hi : v);
    for (let t = 0; t < triCount; t++) {
      const a = indices[t * 3] * stride, b = indices[t * 3 + 1] * stride, c = indices[t * 3 + 2] * stride;
      const cx = (vertices[a] + vertices[b] + vertices[c]) / 3;
      const cy = (vertices[a + 1] + vertices[b + 1] + vertices[c + 1]) / 3;
      const cz = (vertices[a + 2] + vertices[b + 2] + vertices[c + 2]) / 3;
      const bx = cl(Math.floor((cx - minX) / bw), nx - 1);
      const by = cl(Math.floor((cy - minY) / bh), ny - 1);
      const block = by * nx + bx;
      const mx = cl(Math.floor(((cx - minX - bx * bw) / bw) * 255), 255);
      const my = cl(Math.floor(((cy - minY - by * bh) / bh) * 255), 255);
      const mz = cl(Math.floor(((cz - minZ) / dz) * 255), 255);
      keys[t] = ((block << 24) | morton3(mx, my, mz)) >>> 0;
      ids[t] = t;
    }
    const sorted = radixSortPairs(keys, ids);
    const out = new Uint32Array(triCount * 3);
    for (let i = 0; i < triCount; i++) {
      const t = sorted.vals[i];
      out[i * 3] = indices[t * 3];
      out[i * 3 + 1] = indices[t * 3 + 1];
      out[i * 3 + 2] = indices[t * 3 + 2];
    }
    // clusters: break at block boundaries or every `clusterTris` triangles
    const bounds = [];
    const blockOf = [];
    let start = 0;
    for (let i = 1; i <= triCount; i++) {
      const brk = i === triCount || (sorted.keys[i] >>> 24) !== (sorted.keys[start] >>> 24) || i - start >= clusterTris;
      if (brk) {
        bounds.push([start, i - start]);
        blockOf.push(sorted.keys[start] >>> 24);
        start = i;
      }
    }
    this.heap.build(vertices, stride, out, bounds);
    // blocks: contiguous cluster runs + enclosing sphere
    this.blocks = [];
    const S = this.heap.spheres;
    for (let c = 0; c < bounds.length;) {
      const b = blockOf[c];
      let e = c;
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
      while (e < bounds.length && blockOf[e] === b) {
        const r = S[e * 4 + 3];
        x0 = Math.min(x0, S[e * 4] - r); x1 = Math.max(x1, S[e * 4] + r);
        y0 = Math.min(y0, S[e * 4 + 1] - r); y1 = Math.max(y1, S[e * 4 + 1] + r);
        z0 = Math.min(z0, S[e * 4 + 2] - r); z1 = Math.max(z1, S[e * 4 + 2] + r);
        e++;
      }
      this.blocks.push({ c0: c, c1: e, sphere: [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, 0.5 * Math.hypot(x1 - x0, y1 - y0, z1 - z0)] });
      c = e;
    }
    return { indices: out };
  }

  _push(n, first, count) {
    // merge with the previous range when contiguous
    if (n > 0 && this.out[(n - 1) * 2] + this.out[(n - 1) * 2 + 1] === first) {
      this.out[(n - 1) * 2 + 1] += count;
      return n;
    }
    if ((n + 1) * 2 > this.out.length) {
      const g = new Uint32Array(this.out.length * 2);
      g.set(this.out);
      this.out = g;
    }
    this.out[n * 2] = first;
    this.out[n * 2 + 1] = count;
    return n + 1;
  }

  // Returns { data: Uint32Array [firstIndex, indexCount]*, count } (data reused per call).
  visible(see, { maxDist = Infinity, eye = null } = {}) {
    const S = this.heap.spheres, R = this.heap.ranges;
    let n = 0;
    const far2 = maxDist * maxDist;
    const tooFar = (x, y, z, r) => {
      if (!eye || maxDist === Infinity) return false;
      const dx = x - eye[0], dy = y - eye[1], dz = z - eye[2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
      return d > 0 && d * d > far2;
    };
    for (const b of this.blocks) {
      const [bx, by, bz, br] = b.sphere;
      const cls = see ? see.classify(bx, by, bz, br) : 2;
      if (cls === 0 || tooFar(bx, by, bz, br)) continue;
      for (let c = b.c0; c < b.c1; c++) {
        if (cls === 1) {
          const o = c * 4;
          if (!see.sphere(S[o], S[o + 1], S[o + 2], S[o + 3])) continue;
          if (tooFar(S[o], S[o + 1], S[o + 2], S[o + 3])) continue;
        }
        n = this._push(n, R[c * 2], R[c * 2 + 1]);
      }
    }
    return { data: this.out, count: n };
  }

  // everything, as one range (fallback)
  all() {
    this.out[0] = 0;
    this.out[1] = this.triCount * 3;
    return { data: this.out, count: this.triCount > 0 ? 1 : 0 };
  }
}

// Static range bounds for the baker's s-sorted instances. Each successive row
// encloses twice as many bins. Two overlapping power-of-two boxes then bound
// ANY slice in constant time, with no per-frame walk over bins or instances.
export class InstanceBins {
  constructor(bins, data, first, radius, origin, step) {
    this.bins = bins && bins.length >= 2 ? bins : [0, 0];
    this.first = first | 0;
    this.origin = Number.isFinite(origin) ? origin : 0;
    this.step = step > 0 ? step : 20;
    const n = Math.max(0, this.bins.length - 1);
    const base = new Float32Array(6 * n);
    const maxInst = data ? Math.floor(data.length / 12) : 0;
    for (let b = 0; b < n; ++b) {
      const o = 6 * b;
      base[o] = base[o + 1] = base[o + 2] = Infinity;
      base[o + 3] = base[o + 4] = base[o + 5] = -Infinity;
      const i0 = Math.max(0, this.first + this.bins[b]);
      const i1 = Math.min(maxInst, this.first + this.bins[b + 1]);
      for (let i = i0; i < i1; ++i) {
        const k = i * 12;
        // Allow wind displacement outside the static rotated mesh sphere.
        const r = radius * Math.abs(data[k + 3]) + 2.5;
        for (let j = 0; j < 3; ++j) {
          base[o + j] = Math.min(base[o + j], data[k + j] - r);
          base[o + j + 3] = Math.max(base[o + j + 3], data[k + j] + r);
        }
      }
    }
    this.rows = [base];
    for (let span = 2; span <= n; span *= 2) {
      const prev = this.rows[this.rows.length - 1];
      const row = new Float32Array(6 * (n - span + 1));
      for (let i = 0; i < row.length; i += 6) {
        const end = i + 3 * span;
        for (let j = 0; j < 3; ++j) {
          row[i + j] = Math.min(prev[i + j], prev[end + j]);
          row[i + j + 3] = Math.max(prev[i + j + 3], prev[end + j + 3]);
        }
      }
      this.rows.push(row);
    }
  }

  // Half-open bin boundaries, rounded outwards to prevent holes at LOD changes.
  boundary(s, upper = false) {
    const f = (s - this.origin) / this.step;
    return Math.max(0, Math.min(this.bins.length - 1, upper ? Math.ceil(f) : Math.floor(f)));
  }

  visible(see, lo, hi) {
    const maxB = this.bins.length - 1;
    const a = lo < 0 ? 0 : lo;
    const b = hi > maxB ? maxB : hi;
    if (b <= a || this.bins[b] <= this.bins[a]) return false;
    if (!see) return true;
    const level = 31 - Math.clz32(b - a);
    const row = this.rows[level];
    if (!row || row.length === 0) return false;
    const i = a * 6, j = (b - (1 << level)) * 6;
    const x = Math.min(row[i], row[j]), y = Math.min(row[i + 1], row[j + 1]), z = Math.min(row[i + 2], row[j + 2]);
    const mx = Math.max(row[i + 3], row[j + 3]), my = Math.max(row[i + 4], row[j + 4]), mz = Math.max(row[i + 5], row[j + 5]);
    if (!Number.isFinite(x) || !Number.isFinite(mx)) return false;
    const dx = (mx - x) * 0.5, dy = (my - y) * 0.5, dz = (mz - z) * 0.5;
    return see.sphere(x + dx, y + dy, z + dz, Math.hypot(dx, dy, dz));
  }

  // Emit up to 3 contiguous [lod, firstInstance, instanceCount] slices in O(1)
  // with zero per-frame allocations (writes into `out` Int32Array of length >= 9).
  slices(see, camS, backDist, cullDist, lodDist, hasLod1, out) {
    const b0 = this.boundary(camS - backDist, false);
    const b1 = this.boundary(camS + cullDist, true);
    if (b1 <= b0 || this.bins[b1] <= this.bins[b0]) return 0;
    let n = 0;
    const push = (lod, lo, hi) => {
      if (hi <= lo) return;
      if (see) {
        if (!this.visible(see, lo, hi)) return;
        while (lo < hi && (this.bins[lo + 1] <= this.bins[lo] || !this.visible(see, lo, lo + 1))) lo++;
        while (hi > lo && (this.bins[hi] <= this.bins[hi - 1] || !this.visible(see, hi - 1, hi))) hi--;
        if (hi <= lo) return;
      }
      const c = this.bins[hi] - this.bins[lo];
      if (c <= 0) return;
      out[n * 3] = lod;
      out[n * 3 + 1] = this.first + this.bins[lo];
      out[n * 3 + 2] = c;
      n++;
    };
    if (hasLod1 && lodDist > 0 && lodDist < cullDist) {
      const n0 = Math.max(b0, Math.min(b1, this.boundary(camS - Math.min(backDist, lodDist), false)));
      const n1 = Math.max(n0, Math.min(b1, this.boundary(camS + lodDist, true)));
      push(1, b0, n0);
      push(0, n0, n1);
      push(1, n1, b1);
    } else {
      push(0, b0, b1);
    }
    return n;
  }
}
