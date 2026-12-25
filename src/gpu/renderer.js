// Wing Canyon (风峡翼装) — src/gpu/renderer.js   [owner: feat/render-shaders]
// Pure-WebGPU rendering core: frame uniform, compute skinning, PCSS / cascade
// shadows, HDR scene + velocity, PostPipeline hand-off, GPU pass timings.
//
// Integration contract (see also src/shaders/common.wgsl header):
//  * Main camera REVERSE-Z (depth32float, clear 0, compare 'greater');
//    F.reserved[0] = (zNear, zFar, 1, skyRGBMRange). Shadow maps are standard-Z.
//  * HDR target rgba16float = linear un-exposed radiance (exposure in F.camPos.w).
//  * Velocity rgba16float: xy = currUV - prevUV, z = VEL_TAG, w = ambient share.
//  * PostPipeline (feat/optics-postfx) is called with its exact API:
//      await post.init(device, canvasFormat)
//      post.resize(renderW, renderH, canvasW, canvasH)
//      post.uploadParticles(fxPack)                      (when fxData given)
//      post.recordVolAndAO(enc, frameBuffer, shWideView, shadowCompSampler, depthView, velView, hdrView)
//      post.recordPost(enc, frameBuffer, hdrView, velView, depthView, swapchainView, frameIndex)
//    With postPipeline == null a built-in ACES blit presents the HDR target.
//  * simState (all optional; a demo fly-through runs when no pilot pose is given):
//      { time, dt, camera: { pos, fwd | target, up, fovY },
//        pilot: { pos, quat[x,y,z,w] | mat(16), vel, airspeed, aoa, gLoad, inflation,
//                 canopyDeploy, soil, bonesDQ(22x8) | boneMats(22x16), cageOffsets, flare },
//        rival: { visible, pos, quat | mat, vel, airspeed, canopyDeploy, soil, bonesDQ },
//        crashSoil, wallProx, debugMode, exposure, sunVisible, rush{...}, drs }
//  * assets: { shaders?{common,skin,pilot,world}, pilot?{rest,indices,skinMap,cageMap,psd,
//              adjOff,adj,bindJoints,cageCount}, sky?, groundAlb?, groundNrm?, blueNoise?,
//              world?{bin,json}|{vertices,indices}, probes?, runId? }
//    Everything missing falls back to deterministic procedural content.

import { FRAME_FLOATS, F_OFF, VEL_TAG, PILOT_BONES, G1_WORLD_V2_BINDINGS, G2_PILOT_V3_BINDINGS, V2_PROTO_KIND, V2_STRIDES } from '../contracts.js';
import { createTrack, RUN_CONFIGS, idealFlightZ } from '../track_path.js';
import { See, Sheet, InstanceBins } from '../cull/see.js';

const HDR_FORMAT = 'rgba16float';
const VEL_FORMAT = 'rgba16float';
const DEPTH_FORMAT = 'depth32float';
const SHADOW_FORMAT = 'depth32float';
const Z_NEAR = 0.08;
const Z_FAR = 16000;
const SH_NEAR = 2048;
const SH_WIDE = 2048;
const SH_PILOT_W = 2048;
const SH_PILOT_H = 1024;
const WORLD_STRIDE = 14;
const N_BONES = PILOT_BONES.length; // 22
const KP = 4;
const SKIN_U_FLOATS = 20 + N_BONES * 8; // 196
const BIRD_COUNT = 18;
const BIRD_VERTS = 39;
const WF_VERTS = 8 * 40 * 6;
const GATE_VERTS = 48 * 8 * 6;
const GATE_STRIDE_FLOATS = 16;
const GATE_MAX_INST = 48;
const TS_MAX = 8;

// ------------------------------------------------------------------ math
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smooth = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0 || 1e-6), 0, 1); return t * t * (3 - 2 * t); };
const V3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a, fb = [0, 0, 1]) => { const l = Math.hypot(a[0], a[1], a[2]); return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : fb.slice(); },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
};
const luma = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

function mat4Ident() { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; }
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}
function mat4FromQuatPos(q, p) {
  const [x, y, z, w] = q;
  const m = new Float32Array(16);
  m[0] = 1 - 2 * (y * y + z * z); m[1] = 2 * (x * y + w * z); m[2] = 2 * (x * z - w * y);
  m[4] = 2 * (x * y - w * z); m[5] = 1 - 2 * (x * x + z * z); m[6] = 2 * (y * z + w * x);
  m[8] = 2 * (x * z + w * y); m[9] = 2 * (y * z - w * x); m[10] = 1 - 2 * (x * x + y * y);
  m[12] = p[0]; m[13] = p[1]; m[14] = p[2]; m[15] = 1;
  return m;
}
function xformPoint(m, p) {
  return [m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]];
}
function viewMatrix(pos, r, u, f) {
  const m = new Float32Array(16);
  m[0] = r[0]; m[4] = r[1]; m[8] = r[2]; m[12] = -V3.dot(r, pos);
  m[1] = u[0]; m[5] = u[1]; m[9] = u[2]; m[13] = -V3.dot(u, pos);
  m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2]; m[14] = V3.dot(f, pos);
  m[15] = 1;
  return m;
}
// reverse-Z perspective (WebGPU clip z in [0, w]; near -> 1, far -> 0)
function perspRevZ(fovY, aspect, n, far) {
  const f = 1 / Math.tan(fovY / 2);
  const m = new Float32Array(16);
  m[0] = f / aspect; m[5] = f; m[10] = n / (far - n); m[11] = -1; m[14] = (far * n) / (far - n);
  return m;
}
// texel-snapped sun ortho: depth 0 = toward the sun (standard Z, compare 'less')
function lightOrtho(center, L, halfW, halfH, halfD, texW, texH) {
  const Ln = V3.norm(L);
  const hint = Math.abs(Ln[2]) < 0.99 ? [0, 0, 1] : [0, 1, 0];
  const R = V3.norm(V3.cross(hint, Ln));
  const U = V3.cross(Ln, R);
  const tW = (2 * halfW) / texW, tH = (2 * halfH) / texH;
  const cr = Math.round(V3.dot(center, R) / tW) * tW;
  const cu = Math.round(V3.dot(center, U) / tH) * tH;
  const cl = V3.dot(center, Ln);
  const sx = 1 / halfW, sy = 1 / halfH, sz = 1 / (2 * halfD);
  const m = new Float32Array(16);
  m[0] = R[0] * sx; m[4] = R[1] * sx; m[8] = R[2] * sx; m[12] = -cr * sx;
  m[1] = U[0] * sy; m[5] = U[1] * sy; m[9] = U[2] * sy; m[13] = -cu * sy;
  m[2] = -Ln[0] * sz; m[6] = -Ln[1] * sz; m[10] = -Ln[2] * sz; m[14] = (halfD + cl) * sz;
  m[15] = 1;
  return m;
}
function halton(i, b) { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; }
function quatAxisAngle(ax, a) { const s = Math.sin(a / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(a / 2)]; }
function quatFromMat(m) {
  const m00 = m[0], m11 = m[5], m22 = m[10], tr = m00 + m11 + m22;
  let x, y, z, w;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; w = 0.25 * s; x = (m[6] - m[9]) / s; y = (m[8] - m[2]) / s; z = (m[1] - m[4]) / s; }
  else if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; w = (m[6] - m[9]) / s; x = 0.25 * s; y = (m[4] + m[1]) / s; z = (m[8] + m[2]) / s; }
  else if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; w = (m[8] - m[2]) / s; x = (m[4] + m[1]) / s; y = 0.25 * s; z = (m[9] + m[6]) / s; }
  else { const s = Math.sqrt(1 + m22 - m00 - m11) * 2; w = (m[1] - m[4]) / s; x = (m[8] + m[2]) / s; y = (m[9] + m[6]) / s; z = 0.25 * s; }
  const l = Math.hypot(x, y, z, w) || 1;
  return [x / l, y / l, z / l, w / l];
}
// dual quaternion [qx,qy,qz,qw, dx,dy,dz,dw] with d = 0.5 (t,0) * q
function dqFromQT(q, t) {
  return [q[0], q[1], q[2], q[3],
    0.5 * (t[0] * q[3] + t[1] * q[2] - t[2] * q[1]),
    0.5 * (-t[0] * q[2] + t[1] * q[3] + t[2] * q[0]),
    0.5 * (t[0] * q[1] - t[1] * q[0] + t[2] * q[3]),
    -0.5 * (t[0] * q[0] + t[1] * q[1] + t[2] * q[2])];
}
function dqXform(dq, o, p) {
  const r = [dq[o], dq[o + 1], dq[o + 2]], rw = dq[o + 3], d = [dq[o + 4], dq[o + 5], dq[o + 6]], dw = dq[o + 7];
  const c1 = V3.add(V3.cross(r, p), V3.scale(p, rw));
  const rot = V3.add(p, V3.scale(V3.cross(r, c1), 2));
  const tr = V3.scale(V3.add(V3.sub(V3.scale(d, rw), V3.scale(r, dw)), V3.cross(r, d)), 2);
  return V3.add(rot, tr);
}

// ------------------------------------------------------------------ fp16
const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
function toHalf(v) {
  _f32[0] = v;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 112;
  const mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = (mant | 0x800000) >> (1 - exp);
    return sign | ((m + 0x1000) >> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | ((exp << 10) + ((mant + 0x1000) >> 13));
}

// ------------------------------------------------ procedural texture noise
function hash2i(x, y, seed) {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 982451653)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
function tnoise(x, y, period, seed) {
  const ix = Math.floor(x), iy = Math.floor(y);
  let fx = x - ix, fy = y - iy;
  fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
  const w = (v) => ((v % period) + period) % period;
  const x0 = w(ix), x1 = w(ix + 1), y0 = w(iy), y1 = w(iy + 1);
  const a = hash2i(x0, y0, seed), b = hash2i(x1, y0, seed), c = hash2i(x0, y1, seed), d = hash2i(x1, y1, seed);
  return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}
function tfbm(x, y, period, oct, seed) {
  let s = 0, a = 0.5, f = 1, n = 0;
  for (let o = 0; o < oct; o++) { s += a * tnoise(x * f, y * f, period * f, seed + o * 13); n += a; a *= 0.5; f *= 2; }
  return s / n;
}
function cell2(x, y, period, seed) { // tileable cellular F1 + cell id
  const ix = Math.floor(x), iy = Math.floor(y);
  let best = 9, id = 0;
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      const cx = ix + i, cy = iy + j;
      const wx = ((cx % period) + period) % period, wy = ((cy % period) + period) % period;
      const px = cx + hash2i(wx, wy, seed), py = cy + hash2i(wx, wy, seed + 7);
      const d = Math.hypot(px - x, py - y);
      if (d < best) { best = d; id = hash2i(wx, wy, seed + 19); }
    }
  }
  return [best, id];
}
const srgbByte = (v) => { v = clamp(v, 0, 1); return Math.round((v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055) * 255); };

const _layerCache = new Map();
// one procedural ground layer: kind 'alb' (sRGB bytes, a = height) or 'nrm'
function proceduralLayer(kind, layer, size = 256) {
  const key = `${layer}:${size}`;
  if (_layerCache.has(key)) return _layerCache.get(key)[kind];
  const N = size, H = new Float32Array(N * N), A = new Float32Array(N * N * 3);
  let strength = 1.5;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const u = x / N, v = y / N, i = y * N + x;
      let h = 0, c = [0.5, 0.5, 0.5];
      if (layer === 0) { // granite
        h = tfbm(u * 8, v * 8, 8, 5, 11);
        const sp = hash2i(x, y, 3);
        const k = sp < 0.12 ? 0.45 : sp > 0.93 ? 1.35 : 1;
        c = [0.36 * k, 0.35 * k, 0.33 * k].map((q) => q * (0.75 + 0.5 * h));
        strength = 2.2;
      } else if (layer === 1) { // cracked rock
        const n = tfbm(u * 6, v * 6, 6, 4, 23);
        const r = 1 - Math.abs(2 * tfbm(u * 5, v * 5, 5, 3, 29) - 1);
        const crack = smooth(0.86, 0.97, r);
        h = n * 0.6 - crack * 0.5 + 0.4;
        c = [0.40, 0.38, 0.35].map((q) => q * (0.8 + 0.4 * n) * (1 - 0.6 * crack));
        strength = 3.0;
      } else if (layer === 2) { // scree
        const [d, id] = cell2(u * 7, v * 7, 7, 31);
        h = clamp(1 - d * 1.6, 0, 1) * 0.8 + tfbm(u * 24, v * 24, 24, 2, 33) * 0.2;
        const t = 0.26 + 0.18 * id;
        c = [t, t * 0.97, t * 0.92].map((q) => q * (d > 0.62 ? 0.35 : 1));
        strength = 4.0;
      } else if (layer === 3) { // tundra / heather
        h = tfbm(u * 16, v * 16, 16, 4, 37);
        const n2 = tfbm(u * 4, v * 4, 4, 3, 39);
        c = V3.lerp([0.20, 0.16, 0.10], [0.30, 0.28, 0.14], n2).map((q) => q * (0.75 + 0.5 * h));
        strength = 2.0;
      } else if (layer === 4) { // snow
        h = tfbm(u * 4, v * 4, 4, 4, 41) * 0.5 + 0.25;
        c = [0.86, 0.88, 0.92].map((q) => q * (0.95 + 0.05 * h));
        strength = 0.8;
      } else if (layer === 5) { // suit ripstop
        const g = (q) => (Math.abs(((q * 32) % 1) - 0.5) > 0.44 ? 1 : 0);
        h = 0.5 + 0.3 * Math.max(g(u), g(v));
        c = [0.5, 0.5, 0.5];
        strength = 1.0;
      } else { // 6 ocean waves: tileable directional sines + noise
        const T = Math.PI * 2;
        h = 0.5 + 0.18 * Math.sin(T * (3 * u + 1 * v)) + 0.12 * Math.sin(T * (-2 * u + 5 * v) + 1.3)
          + 0.08 * Math.sin(T * (7 * u + 4 * v) + 2.1) + 0.12 * (tfbm(u * 8, v * 8, 8, 4, 43) - 0.5);
      }
      H[i] = h;
      A[i * 3] = c[0]; A[i * 3 + 1] = c[1]; A[i * 3 + 2] = c[2];
    }
  }
  const alb = new Uint8Array(N * N * 4), nrm = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      const hx = H[y * N + ((x + 1) % N)] - H[y * N + ((x - 1 + N) % N)];
      const hy = H[((y + 1) % N) * N + x] - H[((y - 1 + N) % N) * N + x];
      alb[i * 4] = srgbByte(A[i * 3]); alb[i * 4 + 1] = srgbByte(A[i * 3 + 1]); alb[i * 4 + 2] = srgbByte(A[i * 3 + 2]);
      alb[i * 4 + 3] = Math.round(clamp(H[i], 0, 1) * 255);
      if (layer === 6) {
        const s = N / 40;
        nrm[i * 4] = Math.round(clamp(0.5 + 0.5 * hx * s, 0, 1) * 255);
        nrm[i * 4 + 1] = Math.round(clamp(0.5 + 0.5 * hy * s, 0, 1) * 255);
        nrm[i * 4 + 2] = Math.round(clamp(H[i], 0, 1) * 255);
      } else {
        const k = strength * N / 256;
        const n = V3.norm([-hx * k * 4, -hy * k * 4, 1]);
        nrm[i * 4] = Math.round((n[0] * 0.5 + 0.5) * 255); nrm[i * 4 + 1] = Math.round((n[1] * 0.5 + 0.5) * 255); nrm[i * 4 + 2] = Math.round((n[2] * 0.5 + 0.5) * 255);
      }
      nrm[i * 4 + 3] = 255;
    }
  }
  _layerCache.set(key, { alb, nrm });
  return kind === 'alb' ? alb : nrm;
}

const _suitArtCache = new Map();
// High-detail 5-layer procedural fallback for @group(2) suitArtAlbArr / suitArtNrmArr:
// 0 ripstop_wing, 1 cordura_rig, 2 carbon_twill, 3 leather_glove_boot, 4 chest_wing_emblem
function proceduralSuitArtLayer(kind, layer, size = 128) {
  const key = `${layer}:${size}`;
  if (_suitArtCache.has(key)) return _suitArtCache.get(key)[kind];
  const N = size;
  const H = new Float32Array(N * N);
  const A = new Float32Array(N * N * 4);
  const R = new Float32Array(N * N);
  const C = new Float32Array(N * N);
  let strength = 1.6;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const u = x / N, v = y / N, i = y * N + x;
      let h = 0.5, r = 0.5, g = 0.5, b = 0.5, al = 1.0, rough = 0.62, cav = 1.0;
      if (layer === 0) { // ripstop wing nylon weave (orthogonal + 45-deg reinforcement threads)
        const gx = Math.abs(((u * 16) % 1) - 0.5) * 2;
        const gy = Math.abs(((v * 16) % 1) - 0.5) * 2;
        const rx = smooth(0.80, 0.96, gx), ry = smooth(0.80, 0.96, gy);
        const d1 = smooth(0.84, 0.97, Math.abs((((u + v) * 8) % 1) - 0.5) * 2);
        const d2 = smooth(0.84, 0.97, Math.abs((((u - v + 4) * 8) % 1) - 0.5) * 2);
        const thread = Math.max(rx, ry, 0.65 * Math.max(d1, d2));
        const weave = 0.5 + 0.5 * Math.sin(u * Math.PI * 64) * Math.sin(v * Math.PI * 64);
        const slub = tfbm(u * 16, v * 16, 16, 3, 101);
        h = 0.35 + 0.35 * thread + 0.18 * weave + 0.12 * slub;
        const lum = 0.22 * (0.86 + 0.16 * slub) * (1 - 0.12 * thread);
        r = g = b = lum;
        rough = 0.52 + 0.14 * thread;
        cav = 1.0 - 0.18 * (1 - weave) - 0.14 * thread;
        strength = 1.8;
      } else if (layer === 1) { // heavy 1000D Cordura basketweave
        const bx = Math.floor(u * 32), by = Math.floor(v * 32);
        const fx = (u * 32) % 1, fy = (v * 32) % 1;
        const par = ((bx + by) & 1) === 0;
        const crown = par ? Math.sin(fx * Math.PI) * (0.65 + 0.35 * Math.sin(fy * Math.PI))
                          : Math.sin(fy * Math.PI) * (0.65 + 0.35 * Math.sin(fx * Math.PI));
        const n = tfbm(u * 16, v * 16, 16, 3, 113);
        h = 0.15 + 0.72 * crown + 0.13 * n;
        const lum = 0.21 * (0.72 + 0.42 * crown) * (0.9 + 0.2 * n);
        r = g = b = lum;
        rough = 0.78 - 0.10 * crown;
        cav = 0.58 + 0.42 * crown;
        strength = 2.6;
      } else if (layer === 2) { // 3K 2x2 twill carbon fiber
        const tx = Math.floor(u * 24), ty = Math.floor(v * 24);
        const fx = (u * 24) % 1, fy = (v * 24) % 1;
        const diag = ((tx + ty) & 3) < 2;
        const tow = diag ? Math.sin(fx * Math.PI) : Math.sin(fy * Math.PI);
        h = 0.25 + 0.65 * tow;
        const lum = diag ? (0.16 + 0.14 * tow) : (0.10 + 0.10 * tow);
        r = lum * 0.96; g = lum; b = lum * 1.05;
        rough = diag ? 0.24 : 0.34;
        cav = 0.68 + 0.32 * tow;
        strength = 1.9;
      } else if (layer === 3) { // grained goatskin leather & suede
        const [d1, id] = cell2(u * 14, v * 14, 14, 131);
        const n = tfbm(u * 24, v * 24, 24, 3, 137);
        const pebble = clamp(1.0 - d1 * 1.55, 0, 1);
        h = 0.25 + 0.55 * pebble + 0.20 * n;
        const lum = 0.22 * (0.76 + 0.36 * pebble + 0.14 * (id - 0.5));
        r = lum * 1.06; g = lum * 0.98; b = lum * 0.90;
        rough = 0.50 + 0.24 * (1 - pebble);
        cav = 0.62 + 0.38 * pebble;
        strength = 2.2;
      } else { // 4: crisp Squirrel/Red-Bull expedition wing-chevron & alpine peak print (with alpha)
        const px = (u - 0.5) * 2.0, py = (v - 0.5) * 2.0;
        const ax = Math.abs(px);
        // Swept delta wing chevron + alpine peak silhouette + accent bars
        const wing1 = smooth(0.06, 0.0, Math.abs((py + 0.18) - ax * 0.62) - 0.11) * smooth(0.82, 0.72, ax);
        const wing2 = smooth(0.05, 0.0, Math.abs((py - 0.16) - ax * 0.52) - 0.075) * smooth(0.68, 0.58, ax);
        const peak = smooth(0.04, 0.0, (py + 0.36) + ax * 0.95 - 0.26) * smooth(-0.46, -0.40, py);
        const bar = smooth(0.04, 0.0, Math.abs(py - 0.48) - 0.045) * smooth(0.42, 0.36, ax);
        const mask = clamp(Math.max(wing1, wing2, peak, bar), 0, 1);
        const isWarm = wing2 > 0.3 || bar > 0.3;
        r = isWarm ? 0.88 : 0.92;
        g = isWarm ? 0.26 : 0.90;
        b = isWarm ? 0.04 : 0.84;
        al = mask;
        h = 0.5 + 0.25 * mask;
        rough = 0.46;
        cav = 1.0;
        strength = 0.9;
      }
      H[i] = h; R[i] = rough; C[i] = cav;
      A[i * 4] = r; A[i * 4 + 1] = g; A[i * 4 + 2] = b; A[i * 4 + 3] = al;
    }
  }
  const alb = new Uint8Array(N * N * 4), nrm = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      const hx = H[y * N + ((x + 1) % N)] - H[y * N + ((x - 1 + N) % N)];
      const hy = H[((y + 1) % N) * N + x] - H[((y - 1 + N) % N) * N + x];
      alb[i * 4] = srgbByte(A[i * 4]);
      alb[i * 4 + 1] = srgbByte(A[i * 4 + 1]);
      alb[i * 4 + 2] = srgbByte(A[i * 4 + 2]);
      alb[i * 4 + 3] = Math.round(clamp(A[i * 4 + 3], 0, 1) * 255);
      const k = strength * N / 128;
      const n = V3.norm([-hx * k * 3.5, -hy * k * 3.5, 1]);
      nrm[i * 4] = Math.round((n[0] * 0.5 + 0.5) * 255);
      nrm[i * 4 + 1] = Math.round((n[1] * 0.5 + 0.5) * 255);
      nrm[i * 4 + 2] = Math.round(clamp(R[i], 0, 1) * 255);
      nrm[i * 4 + 3] = Math.round(clamp(C[i], 0, 1) * 255);
    }
  }
  _suitArtCache.set(key, { alb, nrm });
  return kind === 'alb' ? alb : nrm;
}

// procedural low-sun equirect sky (linear HDR, fp16 RGBA)
function proceduralSky(cfg, W = 256, Hh = 128) {
  const az0 = (cfg.sunAzDeg * Math.PI) / 180, el0 = (cfg.sunElDeg * Math.PI) / 180;
  const sun = [Math.sin(az0) * Math.cos(el0), Math.cos(az0) * Math.cos(el0), Math.sin(el0)];
  const sunH = V3.norm([sun[0], sun[1], 0]);
  const k = luma(cfg.sunE) / 10.5;
  const cloud = cfg.cloudDeck ? cfg.cloudDeck.density : 0.1;
  const out = new Uint16Array(W * Hh * 4);
  for (let y = 0; y < Hh; y++) {
    for (let x = 0; x < W; x++) {
      const u = (x + 0.5) / W, v = (y + 0.5) / Hh;
      const az = u * Math.PI * 2, el = (0.5 - v) * Math.PI;
      const d = [Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)];
      const mu = V3.dot(d, sun);
      const muH = V3.dot(V3.norm([d[0], d[1], 0]), sunH);
      const hor = V3.lerp([0.72, 0.68, 0.66], [1.9, 1.05, 0.52], Math.pow(Math.max(muH, 0), 3));
      const zen = [0.16, 0.28, 0.60];
      let c = V3.lerp(hor, zen, Math.pow(clamp(el / (Math.PI / 2), 0, 1), 0.45));
      c = V3.add(c, V3.scale([2.4, 1.4, 0.6], Math.pow(Math.max(mu, 0), 12)));
      c = V3.add(c, V3.scale([6, 3.8, 1.8], Math.pow(Math.max(mu, 0), 300)));
      if (el < 0) c = V3.lerp(c, [0.08, 0.07, 0.06], smooth(0, 0.18, -el));
      const l = luma(c);
      c = V3.lerp(c, [l * 0.9, l * 0.92, l * 0.96], cloud * 0.7);
      const i = (y * W + x) * 4;
      out[i] = toHalf(c[0] * k); out[i + 1] = toHalf(c[1] * k); out[i + 2] = toHalf(c[2] * k); out[i + 3] = toHalf(1);
    }
  }
  return { width: W, height: Hh, data: out };
}

// ------------------------------------------------------- procedural pilot
const BIND_JOINTS = [
  [0, 0, 0], [0, -0.05, 0], [0, 0.10, 0.01], [0, 0.25, 0.02], [0, 0.40, 0.02], [0, 0.57, 0.03], [0, 0.70, 0.05],
  [-0.06, 0.50, 0.03], [-0.20, 0.50, 0.01], [-0.48, 0.43, 0], [-0.74, 0.34, 0],
  [0.06, 0.50, 0.03], [0.20, 0.50, 0.01], [0.48, 0.43, 0], [0.74, 0.34, 0],
  [-0.10, -0.10, 0], [-0.20, -0.52, 0], [-0.27, -0.92, 0],
  [0.10, -0.10, 0], [0.20, -0.52, 0], [0.27, -0.92, 0],
  [0, 0.45, 0.16],
];
const BONE_TIP = [1, 2, 3, 4, 5, 6, -1, 8, 9, 10, -1, 12, 13, 14, -1, 16, 17, -1, 19, 20, -1, -1];
// 14 capsules (bone a, bone b, radius) -> F.capsules
const CAPSULES = [[1, 3, 0.16], [3, 4, 0.17], [4, 5, 0.08], [5, 6, 0.11], [8, 9, 0.06], [9, 10, 0.05], [12, 13, 0.06],
  [13, 14, 0.05], [15, 16, 0.085], [16, 17, 0.06], [18, 19, 0.085], [19, 20, 0.06], [7, 11, 0.07], [15, 18, 0.1]];

function boneSegments() {
  return BIND_JOINTS.map((a, j) => {
    let b;
    if (BONE_TIP[j] >= 0) b = BIND_JOINTS[BONE_TIP[j]];
    else if (j === 6) b = V3.add(a, [0, 0.12, 0.02]);
    else if (j === 17 || j === 20) b = V3.add(a, [0, -0.1, 0]);
    else if (j === 10 || j === 14) b = V3.add(a, V3.scale(V3.norm(V3.sub(a, BIND_JOINTS[j - 1])), 0.08));
    else b = a;
    return [a, b];
  });
}
function distSeg(p, a, b) {
  const ab = V3.sub(b, a), l2 = V3.dot(ab, ab);
  const t = l2 > 1e-12 ? clamp(V3.dot(V3.sub(p, a), ab) / l2, 0, 1) : 0;
  return V3.len(V3.sub(p, V3.add(a, V3.scale(ab, t))));
}

export function buildProceduralPilot() {
  const P = [], part = [], te = [], spanA = [], psd = [[], [], [], []], forced = [], cage = [], idx = [];
  const add = (v) => {
    P.push(v.p[0], v.p[1], v.p[2]); part.push(v.part); te.push(v.te || 0); spanA.push(v.span || 0);
    for (let k = 0; k < 4; k++) { const d = (v.d && v.d[k]) || [0, 0, 0]; psd[k].push(d[0], d[1], d[2]); }
    forced.push(v.bone ?? -1); cage.push(v.cage || null);
  };
  const pt = (i) => [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]];
  const grid = (nu, nv, f, wrapU, outward) => {
    const cols = wrapU ? nu : nu + 1, base = part.length;
    for (let j = 0; j <= nv; j++) for (let i = 0; i < cols; i++) add(f(i / nu, j / nv));
    const id = (i, j) => base + j * cols + (wrapU ? i % nu : i);
    const i0 = nu >> 1, j0 = nv >> 1;
    const pa = pt(id(i0, j0)), pb = pt(id(i0 + 1, j0)), pe = pt(id(i0 + 1, j0 + 1));
    const n = V3.cross(V3.sub(pb, pa), V3.sub(pe, pa));
    const want = typeof outward === 'function' ? outward(pa) : outward;
    const flip = V3.dot(n, want) < 0;
    for (let j = 0; j < nv; j++) {
      for (let i = 0; i < nu; i++) {
        const a = id(i, j), b = id(i + 1, j), e = id(i + 1, j + 1), d = id(i, j + 1);
        if (flip) idx.push(a, e, b, a, d, e); else idx.push(a, b, e, a, e, d);
      }
    }
  };
  const J = BIND_JOINTS;
  // torso
  grid(16, 14, (u, v) => {
    const y = -0.16 + 0.78 * v, a = u * Math.PI * 2, q = (y - 0.25) / 0.4;
    const rx = 0.17 - 0.03 * q * q, rz = 0.11;
    return { p: [rx * Math.cos(a), y, rz * Math.sin(a)], part: 0 };
  }, true, (p) => [p[0], 0, p[2]]);
  // limb tubes
  const tube = (ids, radii, part0, rings) => {
    const pts = ids.map((i) => J[i]);
    const seg = []; let total = 0;
    for (let k = 0; k < pts.length - 1; k++) { const l = V3.len(V3.sub(pts[k + 1], pts[k])); seg.push(l); total += l; }
    const at = (v) => {
      let s = v * total;
      for (let k = 0; k < seg.length; k++) {
        if (s <= seg[k] || k === seg.length - 1) {
          const t = clamp(s / seg[k], 0, 1);
          return { c: V3.lerp(pts[k], pts[k + 1], t), r: radii[k] + (radii[k + 1] - radii[k]) * t, d: V3.norm(V3.sub(pts[k + 1], pts[k])) };
        }
        s -= seg[k];
      }
      return null;
    };
    grid(10, rings, (u, v) => {
      const { c, r, d } = at(v);
      const n1 = V3.norm(Math.abs(d[2]) < 0.9 ? V3.cross(d, [0, 0, 1]) : V3.cross(d, [1, 0, 0]));
      const n2 = V3.cross(d, n1), a = u * Math.PI * 2;
      return { p: V3.add(c, V3.add(V3.scale(n1, r * Math.cos(a)), V3.scale(n2, r * Math.sin(a)))), part: part0 };
    }, true, (p) => { const { c } = at(0.5); return V3.sub(p, c); });
  };
  for (const s of [[7, 8, 9, 10], [11, 12, 13, 14]]) tube(s, [0.06, 0.055, 0.045, 0.04], 0, 9);
  for (const s of [[15, 16, 17], [18, 19, 20]]) tube(s, [0.09, 0.07, 0.055], 0, 9);
  // arm wings + leg wing with 4x3 cage nodes each
  const cageNodes = [];
  const cageRef = (w, s, c) => {
    const gs = s * 3, gc = c * 2, i0 = Math.min(Math.floor(gs), 2), j0 = Math.min(Math.floor(gc), 1);
    const fs = gs - i0, fc = gc - j0, b = w * 12;
    return { idx: [b + j0 * 4 + i0, b + j0 * 4 + i0 + 1, b + (j0 + 1) * 4 + i0, b + (j0 + 1) * 4 + i0 + 1], w: [(1 - fs) * (1 - fc), fs * (1 - fc), (1 - fs) * fc, fs * fc] };
  };
  const armWing = (sgn, w) => {
    const A = [sgn * 0.17, 0.50, 0.02], B = [sgn * 0.74, 0.34, 0], C = [sgn * 0.66, 0.22, 0], D = [sgn * 0.16, -0.12, 0];
    const base = (s, c) => { const p = V3.lerp(V3.lerp(A, B, s), V3.lerp(D, C, s), c); p[1] += 0.06 * Math.sin(Math.PI * s) * c * c; return p; };
    for (let j = 0; j < 3; j++) for (let i = 0; i < 4; i++) cageNodes.push(base(i / 3, j / 2));
    for (const top of [true, false]) {
      grid(16, 10, (s, c) => {
        const p = base(s, c);
        const h = 0.035 * Math.sin(Math.PI * Math.pow(c, 0.7)) * (1 - 0.5 * s);
        p[2] += top ? h : -0.3 * h;
        const cf = (Math.abs(p[0]) / 0.105) % 1;
        const bulge = Math.abs(Math.sin(Math.PI * cf)) * Math.sin(Math.PI * c) * 0.012;
        return {
          p, part: 1, te: smooth(0.6, 1, c), span: s, cage: cageRef(w, s, c),
          d: [[0, 0, top ? bulge : -0.5 * bulge], [0, 0, 0.12 * c * (1 - c) * Math.sin(Math.PI * s)], [-0.02 * s * sgn, 0, top ? -0.5 * bulge : 0], [0, 0, -0.03 * c * c]],
        };
      }, false, [0, 0, top ? 1 : -1]);
    }
  };
  armWing(-1, 0); armWing(1, 1);
  {
    const Lft = (c) => V3.lerp([-0.11, -0.12, 0], [-0.29, -0.97, 0], c), Rgt = (c) => V3.lerp([0.11, -0.12, 0], [0.29, -0.97, 0], c);
    const base = (s, c) => { const p = V3.lerp(Lft(c), Rgt(c), s); p[1] += 0.09 * Math.sin(Math.PI * s) * c; return p; };
    for (let j = 0; j < 3; j++) for (let i = 0; i < 4; i++) cageNodes.push(base(i / 3, j / 2));
    for (const top of [true, false]) {
      grid(14, 12, (s, c) => {
        const p = base(s, c);
        const h = 0.03 * Math.sin(Math.PI * Math.pow(c, 0.6));
        p[2] += top ? h : -0.3 * h;
        const cf = (Math.abs(p[0]) / 0.09) % 1;
        const bulge = Math.abs(Math.sin(Math.PI * cf)) * Math.sin(Math.PI * c) * 0.011;
        return {
          p, part: 2, te: smooth(0.65, 1, c), span: s, cage: cageRef(2, s, c),
          d: [[0, 0, top ? bulge : -0.5 * bulge], [0, 0, 0.1 * c * (1 - c) * Math.sin(Math.PI * s)], [0, 0, top ? -0.5 * bulge : 0], [0, 0, -0.06 * c * c]],
        };
      }, false, [0, 0, top ? 1 : -1]);
    }
  }
  // helmet shell + visor
  const Hc = [0, 0.76, 0.07], Hr = [0.125, 0.14, 0.125];
  const sph = (c, r, lon, lat) => [c[0] + r[0] * Math.cos(lat) * Math.sin(lon), c[1] + r[1] * Math.cos(lat) * Math.cos(lon), c[2] + r[2] * Math.sin(lat)];
  grid(20, 12, (u, v) => ({ p: sph(Hc, Hr, u * Math.PI * 2, -Math.PI / 2 + 0.35 + v * (Math.PI - 0.36)), part: 3, bone: 6 }), true, (p) => V3.sub(p, Hc));
  grid(10, 8, (u, v) => ({ p: sph(Hc, V3.scale(Hr, 1.04), -1.0 + 2.0 * u, -0.5 + 0.92 * v), part: 4, bone: 6 }), false, (p) => V3.sub(p, Hc));
  // gloves / boots
  for (const [j, off, r] of [[10, [0, 0, 0], [0.05, 0.06, 0.035]], [14, [0, 0, 0], [0.05, 0.06, 0.035]], [17, [0, -0.05, 0], [0.05, 0.12, 0.06]], [20, [0, -0.05, 0], [0.05, 0.12, 0.06]]]) {
    const c = V3.add(J[j], off);
    grid(10, 8, (u, v) => ({ p: sph(c, r, u * Math.PI * 2, -Math.PI / 2 + v * Math.PI), part: 5, bone: j }), true, (p) => V3.sub(p, c));
  }
  // container (superellipsoid)
  {
    const c = [0, 0.22, 0.15], r = [0.16, 0.21, 0.06], e = 0.4;
    const sp = (x) => Math.sign(x) * Math.pow(Math.abs(x), e);
    grid(16, 10, (u, v) => {
      const lon = u * Math.PI * 2, lat = -Math.PI / 2 + v * Math.PI;
      return { p: [c[0] + r[0] * sp(Math.cos(lat)) * sp(Math.sin(lon)), c[1] + r[1] * sp(Math.cos(lat)) * sp(Math.cos(lon)), c[2] + r[2] * sp(Math.sin(lat))], part: 6 };
    }, true, (p) => V3.sub(p, c));
  }
  // canopy (ram-air cells), bone canopy_riser
  for (const top of [true, false]) {
    grid(36, 8, (u, c) => {
      const x = -3.6 + 7.2 * u, y = 1.3 - 2.6 * c;
      const th = 0.25 * Math.sin(Math.PI * Math.pow(c, 0.6)) * (1 - 0.3 * Math.abs(x) / 3.6);
      const z = 6.4 - 0.045 * x * x + (top ? th : 0);
      const cf = ((x + 8) / 0.48) % 1;
      const bulge = Math.abs(Math.sin(Math.PI * cf)) * Math.sin(Math.PI * c) * 0.06;
      return { p: [x, y, z], part: 7, bone: 21, te: smooth(0.75, 1, c), span: u, d: [[0, 0, top ? bulge : -0.4 * bulge], [0, 0, 0], [0, 0, 0], [0, 0, 0]] };
    }, false, [0, 0, top ? 1 : -1]);
  }
  // skin weights: 4 nearest bone segments, w ~ 1/(d + 1.5 cm)^4
  const N = part.length, segs = boneSegments();
  const rest = new Float32Array(N * 4), skinMap = new Float32Array(N * 8), cageMap = new Float32Array(N * 8), psdA = new Float32Array(KP * N * 4);
  for (let i = 0; i < N; i++) {
    const p = pt(i);
    rest.set([p[0], p[1], p[2], part[i]], i * 4);
    if (forced[i] >= 0) {
      skinMap.set([1, 0, 0, 0, forced[i], 0, 0, 0], i * 8);
    } else {
      const ds = [];
      for (let j = 1; j < 21; j++) ds.push([distSeg(p, segs[j][0], segs[j][1]), j]);
      ds.sort((a, b) => a[0] - b[0]);
      const ws = ds.slice(0, 4).map(([d]) => 1 / Math.pow(d + 0.015, 4));
      const sum = ws.reduce((a, b) => a + b, 0);
      skinMap.set([ws[0] / sum, ws[1] / sum, ws[2] / sum, ws[3] / sum, ds[0][1], ds[1][1], ds[2][1], ds[3][1]], i * 8);
    }
    if (cage[i]) cageMap.set([...cage[i].idx, ...cage[i].w], i * 8);
    for (let k = 0; k < KP; k++) {
      const o = (k * N + i) * 4;
      psdA[o] = psd[k][i * 3]; psdA[o + 1] = psd[k][i * 3 + 1]; psdA[o + 2] = psd[k][i * 3 + 2];
    }
    psdA[i * 4 + 3] = te[i];
    psdA[(N + i) * 4 + 3] = spanA[i];
  }
  const indices = Uint32Array.from(idx);
  const { adjOff, adj } = buildAdjacency(N, indices);
  const { prtBasis, wrinkleFrame } = synthesizePilotPrtAndWrinkle(rest, indices, N);
  return {
    vertexCount: N, rest, skinMap, cageMap, psd: psdA, indices, prtBasis, wrinkleFrame, adjOff, adj,
    cageCount: cageNodes.length, cageNodes: Float32Array.from(cageNodes.flat()),
    bindJoints: Float32Array.from(BIND_JOINTS.flat()), anchor: BIND_JOINTS[21].slice(),
  };
}

export function buildAdjacency(N, indices) {
  const cnt = new Uint32Array(N + 1);
  for (let t = 0; t < indices.length; t += 3) { cnt[indices[t]] += 2; cnt[indices[t + 1]] += 2; cnt[indices[t + 2]] += 2; }
  const adjOff = new Uint32Array(N + 1);
  for (let i = 0; i < N; i++) adjOff[i + 1] = adjOff[i] + cnt[i];
  const fill = adjOff.slice(0, N), adj = new Uint32Array(adjOff[N]);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t], b = indices[t + 1], c = indices[t + 2];
    adj[fill[a]++] = b; adj[fill[a]++] = c;
    adj[fill[b]++] = c; adj[fill[b]++] = a;
    adj[fill[c]++] = a; adj[fill[c]++] = b;
  }
  return { adjOff, adj };
}

function synthesizePilotPrtAndWrinkle(rest, indices, N) {
  const nrm = new Float32Array(N * 3);
  for (let t = 0; t + 2 < indices.length; t += 3) {
    const a = indices[t], b = indices[t + 1], c = indices[t + 2];
    if (a >= N || b >= N || c >= N) continue;
    const ax = rest[a * 4], ay = rest[a * 4 + 1], az = rest[a * 4 + 2];
    const ux = rest[b * 4] - ax, uy = rest[b * 4 + 1] - ay, uz = rest[b * 4 + 2] - az;
    const vx = rest[c * 4] - ax, vy = rest[c * 4 + 1] - ay, vz = rest[c * 4 + 2] - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    nrm[a * 3] += nx; nrm[a * 3 + 1] += ny; nrm[a * 3 + 2] += nz;
    nrm[b * 3] += nx; nrm[b * 3 + 1] += ny; nrm[b * 3 + 2] += nz;
    nrm[c * 3] += nx; nrm[c * 3 + 1] += ny; nrm[c * 3 + 2] += nz;
  }
  const prtBasis = new Float32Array(N * 4);
  const wrinkleFrame = new Float32Array(N * 4);
  for (let i = 0; i < N; i++) {
    const x = rest[i * 4], y = rest[i * 4 + 1], z = rest[i * 4 + 2], part = Math.round(rest[i * 4 + 3]);
    let nx = nrm[i * 3], ny = nrm[i * 3 + 1], nz = nrm[i * 3 + 2];
    const nl = Math.hypot(nx, ny, nz);
    if (nl > 1e-6) { nx /= nl; ny /= nl; nz /= nl; } else { nx = 0; ny = 0; nz = 1; }
    // Bent normal slightly biased away from torso cavities + smooth anatomical baked AO
    const ax = Math.abs(x);
    const armpit = Math.exp(-((ax - 0.18) ** 2 / 0.012 + (y - 0.36) ** 2 / 0.020));
    const crotch = Math.exp(-(ax ** 2 / 0.012 + (y + 0.14) ** 2 / 0.018));
    const neckCav = Math.exp(-(ax ** 2 / 0.010 + (y - 0.58) ** 2 / 0.008));
    let ao = 0.94 - 0.32 * armpit - 0.28 * crotch - 0.22 * neckCav;
    if (part === 1 || part === 2) ao = clamp(0.84 + 0.12 * smooth(0.16, 0.55, ax) - 0.22 * armpit, 0.52, 0.98);
    else if (part === 3 || part === 4) ao = clamp(0.92 + 0.06 * Math.max(nz, 0), 0.78, 1.0);
    else if (part === 6) ao = clamp(0.82 + 0.12 * Math.max(nz, 0), 0.60, 0.96);
    const bn = V3.norm([nx + Math.sign(x || 1) * 0.12 * armpit, ny, nz + 0.10]);
    prtBasis[i * 4] = bn[0]; prtBasis[i * 4 + 1] = bn[1]; prtBasis[i * 4 + 2] = bn[2]; prtBasis[i * 4 + 3] = clamp(ao, 0.25, 1.0);

    // Clean garment-space UV + anatomical wrinkle squeeze angle & weight
    let u = x * 1.4 + 0.5, v = y * 1.4 + 0.5, ang = 0.0, wW = 0.0;
    if (part === 0) { // SUIT_BODY
      if (ax > 0.20 && y > 0.14) { // sleeves
        u = Math.atan2(z, y - 0.42) / (Math.PI * 2) + 0.5;
        v = (ax - 0.18) / 0.60;
        ang = 0.35 * Math.sign(x);
        wW = 0.42 + 0.36 * Math.exp(-((ax - 0.46) ** 2) / 0.015);
      } else if (y < -0.14) { // legs
        u = Math.atan2(z, ax - 0.18) / (Math.PI * 2) + 0.5;
        v = (-y - 0.12) / 0.85;
        ang = 1.45;
        wW = 0.36 + 0.40 * Math.exp(-((y + 0.50) ** 2) / 0.018);
      } else { // torso
        u = Math.atan2(x, z + 0.01) / (Math.PI * 2) + 0.5;
        v = (y + 0.18) / 0.80;
        ang = 1.25 + 0.3 * Math.sin(x * 8.0);
        wW = 0.34 + 0.32 * Math.exp(-((y - 0.04) ** 2) / 0.025);
      }
    } else if (part === 1) { // ARM_WING
      u = (ax - 0.15) / 0.62;
      v = (0.52 - y) / 0.65;
      ang = 0.45 * Math.sign(x);
      wW = 0.28 + 0.42 * smooth(0.45, 0.95, v);
    } else if (part === 2) { // LEG_WING
      u = x / 0.60 + 0.5;
      v = (-0.10 - y) / 0.88;
      ang = 1.55;
      wW = 0.26 + 0.38 * smooth(0.50, 0.95, v);
    } else if (part === 3 || part === 4) { // HELMET
      u = Math.atan2(x, y - 0.76) / (Math.PI * 2) + 0.5;
      v = (z + 0.06) / 0.28;
      wW = 0.0;
    } else if (part === 5) { // GLOVES_BOOTS
      u = x * 4.0 + 0.5; v = y * 4.0 + 0.5; wW = 0.0;
    } else if (part === 6) { // HARNESS_PACK
      u = (x + 0.18) / 0.36; v = (y + 0.02) / 0.46; wW = 0.0;
    } else { // CANOPY_SAIL
      u = (x + 3.6) / 7.2; v = (1.3 - y) / 2.6; ang = 0.0; wW = 0.30;
    }
    wrinkleFrame[i * 4] = u;
    wrinkleFrame[i * 4 + 1] = v;
    wrinkleFrame[i * 4 + 2] = ang;
    wrinkleFrame[i * 4 + 3] = wW;
  }
  return { prtBasis, wrinkleFrame };
}

function normalizePilot(src) {
  if (!src || !src.rest || !src.indices) return null;
  const rest = Float32Array.from(src.rest);
  const N = (rest.length / 4) | 0;
  const indices = Uint32Array.from(src.indices);
  let skinMap = src.skinMap ? Float32Array.from(src.skinMap) : null;
  if (!skinMap || skinMap.length < N * 8) { skinMap = new Float32Array(N * 8); for (let i = 0; i < N; i++) skinMap[i * 8] = 1; }
  const cageMap = src.cageMap && src.cageMap.length >= N * 8 ? Float32Array.from(src.cageMap) : new Float32Array(N * 8);
  const psd = src.psd && src.psd.length >= KP * N * 4 ? Float32Array.from(src.psd) : new Float32Array(KP * N * 4);
  const adjacency = src.adjOff && src.adj ? { adjOff: Uint32Array.from(src.adjOff), adj: Uint32Array.from(src.adj) } : buildAdjacency(N, indices);
  const rawPrt = src.prtBasis ?? src.sections?.prtBasis ?? null;
  const rawWrinkle = src.wrinkleFrame ?? src.sections?.wrinkleFrame ?? null;
  let prtBasis = rawPrt && rawPrt.length >= N * 4 ? Float32Array.from(rawPrt.subarray ? rawPrt.subarray(0, N * 4) : rawPrt.slice(0, N * 4)) : null;
  let wrinkleFrame = rawWrinkle && rawWrinkle.length >= N * 4 ? Float32Array.from(rawWrinkle.subarray ? rawWrinkle.subarray(0, N * 4) : rawWrinkle.slice(0, N * 4)) : null;
  if (!prtBasis || !wrinkleFrame) {
    const synth = synthesizePilotPrtAndWrinkle(rest, indices, N);
    if (!prtBasis) prtBasis = synth.prtBasis;
    if (!wrinkleFrame) wrinkleFrame = synth.wrinkleFrame;
  }
  return {
    vertexCount: N, rest, skinMap, cageMap, psd, indices, prtBasis, wrinkleFrame, ...adjacency,
    cageCount: src.cageCount | 0, cageNodes: src.cageNodes ? Float32Array.from(src.cageNodes) : new Float32Array(0),
    bindJoints: src.bindJoints ? Float32Array.from(src.bindJoints) : Float32Array.from(BIND_JOINTS.flat()),
    anchor: src.anchor ? Array.from(src.anchor) : BIND_JOINTS[21].slice(),
  };
}

// ------------------------------------------------------------------ world
function normalizeWorld(w) {
  if (!w) return null;
  try {
    if (w.vertices && w.indices) {
      return { vertices: w.vertices instanceof Float32Array ? w.vertices : Float32Array.from(w.vertices), indices: w.indices instanceof Uint32Array ? w.indices : Uint32Array.from(w.indices) };
    }
    const bin = w.bin || w.buffer || w.arrayBuffer;
    const j = w.json || w.meta || {};
    if (!bin) return null;
    const buf = bin instanceof ArrayBuffer ? bin : bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
    const vs = j.vertexStrideFloats ?? j.strideFloats ?? j.floatsPerVertex ?? (j.vertexStride ? (j.vertexStride > 14 ? j.vertexStride / 4 : j.vertexStride) : WORLD_STRIDE);
    const vc = j.vertexCount ?? j.numVertices ?? (typeof j.vertices === 'number' ? j.vertices : j.vertices?.count);
    if (vc == null) return null;
    const vOff = j.vertexByteOffset ?? j.vertices?.byteOffset ?? 0;
    const iOff = j.indexByteOffset ?? j.indices?.byteOffset ?? vOff + vc * vs * 4;
    const i16 = (j.indexType || j.indices?.type) === 'uint16';
    const ic = j.indexCount ?? j.numIndices ?? (typeof j.indices === 'number' ? j.indices : j.indices?.count) ?? ((buf.byteLength - iOff) / (i16 ? 2 : 4));
    const raw = new Float32Array(buf.slice(vOff, vOff + vc * vs * 4));
    let vertices = raw;
    if (vs !== WORLD_STRIDE) {
      vertices = new Float32Array(vc * WORLD_STRIDE);
      for (let i = 0; i < vc; i++) for (let k = 0; k < Math.min(vs, WORLD_STRIDE); k++) vertices[i * WORLD_STRIDE + k] = raw[i * vs + k];
    }
    const ib = buf.slice(iOff, iOff + ic * (i16 ? 2 : 4));
    const indices = i16 ? Uint32Array.from(new Uint16Array(ib)) : new Uint32Array(ib);
    return { vertices, indices };
  } catch (e) {
    console.warn('[WingRenderer] world asset unreadable, using procedural canyon', e);
    return null;
  }
}

let _procWorld = null;
export function buildProceduralWorld(track) {
  if (_procWorld) return _procWorld;
  const S0 = -60, S1 = 4560, DS = 8, COLS = 81;
  const rows = Math.ceil((S1 - S0) / DS) + 1;
  const L = V3.norm(track.sunDir);
  const verts = [], idx = [];
  const pos = new Float32Array(rows * COLS * 3);
  const meta = [];
  for (let r = 0; r < rows; r++) {
    const s = S0 + r * DS, sp = track.spineAt(s), span = sp.halfWidth * 3.4 + 60;
    for (let c = 0; c < COLS; c++) {
      const t = (c / (COLS - 1)) * 2 - 1, u = Math.sign(t) * Math.pow(Math.abs(t), 1.35) * span;
      const x = sp.x + u * sp.rx, y = sp.y + u * sp.ry;
      const rz = track.rawTerrainZ(x, y);
      const z = rz.z;
      // baked far sun visibility: short march toward the sun
      let vis = 1;
      for (const d of [40, 140, 420]) {
        const tz = track.rawTerrainZ(x + L[0] * d, y + L[1] * d).z;
        vis = Math.min(vis, clamp(1 - (tz - (z + 1 + L[2] * d)) / 10, 0, 1));
      }
      // sky visibility from lateral horizon angles
      let horizon = 0;
      for (const sg of [-1, 1]) {
        const d = 120;
        const tz = track.rawTerrainZ(x + sp.rx * d * sg, y + sp.ry * d * sg).z;
        horizon += Math.max(0, Math.atan2(tz - z, d));
      }
      const skyVis = clamp(1 - horizon / Math.PI, 0.15, 1);
      pos.set([x, y, z], (r * COLS + c) * 3);
      meta.push([rz.matId, rz.wetness, vis, skyVis, rz.wallFactor]);
    }
  }
  const P = (r, c) => { const o = (clamp(r, 0, rows - 1) * COLS + clamp(c, 0, COLS - 1)) * 3; return [pos[o], pos[o + 1], pos[o + 2]]; };
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < COLS; c++) {
      const n = V3.norm(V3.cross(V3.sub(P(r, c + 1), P(r, c - 1)), V3.sub(P(r + 1, c), P(r - 1, c))));
      const p = P(r, c), m = meta[r * COLS + c];
      verts.push(p[0], p[1], p[2], n[0], n[1], n[2], m[0], c / (COLS - 1), r * DS / 64, m[1], m[2], m[3], 1, m[4]);
    }
  }
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < COLS - 1; c++) {
      const a = r * COLS + c, b = a + 1, d = a + COLS, e = d + 1;
      idx.push(a, b, e, a, e, d);
    }
  }
  // natural granite arch across the Needle slot
  const arch = track.arch, spA = track.spineAt(arch.s), spanU = spA.halfWidth + 25, base = verts.length / WORLD_STRIDE;
  const NU = 24, NR = 16;
  for (let iu = 0; iu <= NU; iu++) {
    const u = -spanU + (2 * spanU * iu) / NU;
    for (let k = 0; k < NR; k++) {
      const ph = (k / NR) * Math.PI * 2, s = arch.s + arch.alongHalfS * Math.cos(ph), sp = track.spineAt(s);
      const zc = sp.zFloor + arch.zOffsetAboveFloor - 0.018 * u * u;
      const tz = arch.crownZThickness * (0.75 + 0.35 * Math.min((u / spanU) ** 2, 1.5));
      const n = V3.norm([Math.cos(ph) * sp.tx, Math.cos(ph) * sp.ty, Math.sin(ph) * 1.2]);
      verts.push(sp.x + u * sp.rx, sp.y + u * sp.ry, zc + tz * Math.sin(ph), n[0], n[1], n[2], 0, iu / NU, k / NR, 0, 1, 0.7, 1, 1);
    }
  }
  for (let iu = 0; iu < NU; iu++) {
    for (let k = 0; k < NR; k++) {
      const a = base + iu * NR + k, b = base + iu * NR + ((k + 1) % NR), d = a + NR, e = b + NR;
      idx.push(a, d, e, a, e, b);
    }
  }
  _procWorld = { vertices: Float32Array.from(verts), indices: Uint32Array.from(idx) };
  return _procWorld;
}

// -------------------------------------------------------------- probes
// Accepts { origin, spacing, dims, data } (6 dirs x rgb or rgba per probe, x fastest)
// or { probes: [{ p, c: [[r,g,b] x 6] }] }. Order: +X,-X,+Y,-Y,+Z,-Z.
class ProbeField {
  constructor(json, cfg, track) {
    this.cfg = cfg; this.track = track; this.grid = null; this.list = null;
    this.out = new Float32Array(18);
    try {
      if (json && typeof json === 'object') {
        const dims = json.dims || json.size || json.count;
        const origin = json.origin || json.min || json.bboxMin;
        const spacing = json.spacing || json.step || json.cell;
        const data = json.data || json.irradiance || json.values;
        if (dims && origin && spacing && data) {
          const flat = Float32Array.from(Array.isArray(data) ? data.flat(3) : data);
          const n = dims[0] * dims[1] * dims[2];
          this.grid = { dims, origin, spacing: typeof spacing === 'number' ? [spacing, spacing, spacing] : spacing, data: flat, per: Math.round(flat.length / n) };
        } else if (Array.isArray(json.probes)) {
          this.list = json.probes.map((p) => ({ p: Array.from(p.p ?? p.pos ?? p.position), c: Float32Array.from((p.c ?? p.dirs ?? p.d ?? p.irr).flat()) }));
        } else if (Array.isArray(json.pos) && data) {
          const flat = data instanceof Float32Array ? data : Float32Array.from(Array.isArray(data) ? data.flat(3) : data);
          const per = Math.max(18, Math.floor(flat.length / Math.max(1, json.pos.length)));
          this.list = json.pos.map((p, idx) => ({ p: Array.from(p), c: flat.slice(idx * per, idx * per + 18) }));
        }
      }
    } catch (e) { console.warn('[WingRenderer] probes unreadable, analytic fallback', e); }
    this.analytic = this._analytic();
  }
  _analytic() {
    const k = luma(this.cfg.sunE) / 12;
    const dens = this.cfg.cloudDeck ? this.cfg.cloudDeck.density : 0.1;
    const az = (this.cfg.sunAzDeg * Math.PI) / 180;
    const sunH = [Math.sin(az), Math.cos(az), 0];
    const sky = V3.lerp([0.32, 0.45, 0.70], [0.55, 0.57, 0.60], dens).map((v) => v * k * 0.6);
    const ground = [0.16, 0.12, 0.08].map((v) => v * k * 0.6);
    const warm = [0.9, 0.6, 0.38].map((v) => v * k * 0.3 * (1 - 0.7 * dens));
    const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    const out = new Float32Array(18);
    dirs.forEach((d, i) => {
      let c;
      if (d[2] > 0) c = sky; else if (d[2] < 0) c = ground;
      else c = V3.add(V3.scale(V3.add(sky, ground), 0.5), V3.scale(warm, Math.max(0, V3.dot(d, sunH))));
      out.set(c, i * 3);
    });
    return out;
  }
  sample(x, y, z) {
    const o = this.out;
    if (this.grid) {
      const g = this.grid, [nx, ny, nz] = g.dims;
      const fx = clamp((x - g.origin[0]) / g.spacing[0], 0, nx - 1), fy = clamp((y - g.origin[1]) / g.spacing[1], 0, ny - 1), fz = clamp((z - g.origin[2]) / g.spacing[2], 0, nz - 1);
      const x0 = Math.min(Math.floor(fx), nx - 2 < 0 ? 0 : nx - 2), y0 = Math.min(Math.floor(fy), ny - 2 < 0 ? 0 : ny - 2), z0 = Math.min(Math.floor(fz), nz - 2 < 0 ? 0 : nz - 2);
      const tx = nx > 1 ? fx - x0 : 0, ty = ny > 1 ? fy - y0 : 0, tz = nz > 1 ? fz - z0 : 0;
      o.fill(0);
      const per = g.per, stepC = per >= 24 ? 4 : 3;
      for (let c = 0; c < 8; c++) {
        const ix = Math.min(x0 + (c & 1), nx - 1), iy = Math.min(y0 + ((c >> 1) & 1), ny - 1), iz = Math.min(z0 + ((c >> 2) & 1), nz - 1);
        const w = ((c & 1) ? tx : 1 - tx) * (((c >> 1) & 1) ? ty : 1 - ty) * (((c >> 2) & 1) ? tz : 1 - tz);
        if (w <= 0) continue;
        const b = ((iz * ny + iy) * nx + ix) * per;
        for (let d = 0; d < 6; d++) for (let ch = 0; ch < 3; ch++) o[d * 3 + ch] += g.data[b + d * stepC + ch] * w;
      }
      return o;
    }
    if (this.list && this.list.length) {
      o.fill(0);
      let wsum = 0;
      const best = this.list.map((p) => [Math.hypot(p.p[0] - x, p.p[1] - y, p.p[2] - z), p]).sort((a, b) => a[0] - b[0]).slice(0, 8);
      for (const [d, p] of best) { const w = 1 / (d * d + 1); wsum += w; for (let i = 0; i < 18; i++) o[i] += (p.c[i] || 0) * w; }
      for (let i = 0; i < 18; i++) o[i] /= wsum;
      return o;
    }
    o.set(this.analytic);
    return o;
  }
}

// ------------------------------------------------------------ sim input
const num = (v, d) => (typeof v === 'number' && Number.isFinite(v) ? v : d);
function vec3Of(v, d = null) {
  if (!v) return d;
  if (Array.isArray(v) || ArrayBuffer.isView(v)) return [num(v[0], 0), num(v[1], 0), num(v[2], 0)];
  if (typeof v === 'object' && 'x' in v) return [num(v.x, 0), num(v.y, 0), num(v.z, 0)];
  return d;
}
function quatOf(q) {
  if (!q) return null;
  if (Array.isArray(q) || ArrayBuffer.isView(q)) return [q[0], q[1], q[2], q[3]];
  if (typeof q === 'object' && 'w' in q) return [q.x, q.y, q.z, q.w];
  return null;
}
const mat16 = (m) => (m && m.length === 16 ? Float32Array.from(m) : null);

function demoPose(track, t, ahead = 0, lateral = 0) {
  const s = 16 + ((t * 52 + ahead) % 4080);
  const sp = track.spineAt(s), sp2 = track.spineAt(s + 2);
  const z = idealFlightZ(s) + 6, z2 = idealFlightZ(s + 2) + 6;
  const pos = [sp.x + lateral * sp.rx, sp.y + lateral * sp.ry, z];
  const fwd = V3.norm([sp2.x - sp.x, sp2.y - sp.y, z2 - z]);
  const bank = 0.25 * Math.sin(t * 0.7 + ahead);
  const qh = quatAxisAngle([0, 0, 1], -sp.heading);
  const qb = quatAxisAngle([0, 1, 0], bank);
  const q = [qh[3] * qb[0] + qh[0] * qb[3] + qh[1] * qb[2] - qh[2] * qb[1], qh[3] * qb[1] - qh[0] * qb[2] + qh[1] * qb[3] + qh[2] * qb[0], qh[3] * qb[2] + qh[0] * qb[1] - qh[1] * qb[0] + qh[2] * qb[3], qh[3] * qb[3] - qh[0] * qb[0] - qh[1] * qb[1] - qh[2] * qb[2]];
  return { pos, quat: q, vel: V3.scale(fwd, 52), canopy: smooth(3860, 3910, s), s };
}

function dqInto(src, out) {
  for (let j = 0; j < N_BONES; j++) out.set([0, 0, 0, 1, 0, 0, 0, 0], j * 8);
  if (!src) return out;
  if (ArrayBuffer.isView(src) || (Array.isArray(src) && typeof src[0] === 'number')) {
    if (src.length >= N_BONES * 16) {
      for (let j = 0; j < N_BONES; j++) {
        const m = Array.prototype.slice.call(src, j * 16, j * 16 + 16);
        out.set(dqFromQT(quatFromMat(m), [m[12], m[13], m[14]]), j * 8);
      }
    } else {
      out.set(Array.prototype.slice.call(src, 0, Math.min(src.length, N_BONES * 8)));
    }
    return out;
  }
  if (Array.isArray(src)) {
    src.slice(0, N_BONES).forEach((b, j) => {
      const q = quatOf(b.q ?? b.quat ?? b.rotation) || [0, 0, 0, 1];
      const t = vec3Of(b.t ?? b.pos ?? b.translation, [0, 0, 0]);
      out.set(dqFromQT(q, t), j * 8);
    });
  }
  return out;
}

// ------------------------------------------------------------ inline WGSL
const MIP_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f { return textureSampleLevel(src, smp, i.uv, 0.0); }
`;
const BLIT_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> E: vec4f;
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  return o;
}
fn aces(x: vec3f) -> vec3f {
  let a = x * (x * 2.51 + 0.03);
  let b = x * (x * 2.43 + 0.59) + 0.14;
  return clamp(a / b, vec3f(0.0), vec3f(1.0));
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let dim = vec2f(textureDimensions(src));
  let uv = i.pos.xy / max(E.zw, vec2f(1.0));
  let ip = clamp(vec2i(uv * dim), vec2i(0), vec2i(dim) - vec2i(1));
  let c = aces(textureLoad(src, ip, 0).rgb * E.x);
  return vec4f(pow(c, vec3f(1.0 / 2.2)), 1.0);
}
`;

async function loadText(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`[WingRenderer] failed to load ${url}: ${r.status}`);
  return r.text();
}
function bufferWithData(device, data, usage, label) {
  const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
  const b = device.createBuffer({ label, size, usage, mappedAtCreation: true });
  new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  b.unmap();
  return b;
}


// ---------------------------------------------------------- v2 6-layer helpers
function toUint8Bytes(bin) {
  if (!bin) return null;
  if (bin instanceof Uint8Array) return bin;
  if (bin instanceof ArrayBuffer) return new Uint8Array(bin);
  if (ArrayBuffer.isView(bin)) return new Uint8Array(bin.buffer, bin.byteOffset, bin.byteLength);
  if (Array.isArray(bin)) {
    const parts = bin.map(toUint8Bytes).filter(Boolean);
    const total = parts.reduce((s, p) => s + p.byteLength, 0);
    const out = new Uint8Array(total);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.byteLength; }
    return out;
  }
  return null;
}

function sliceFloat32(bytes, byteOffset, floatCount) {
  if (!bytes || floatCount <= 0) return new Float32Array(0);
  const end = Math.min(bytes.byteLength, byteOffset + floatCount * 4);
  if (end <= byteOffset) return new Float32Array(0);
  const ab = bytes.buffer.slice(bytes.byteOffset + byteOffset, bytes.byteOffset + end);
  return new Float32Array(ab);
}

function sliceIndicesU32(bytes, byteOffset, count, indexType = 'uint32') {
  if (!bytes || count <= 0) return new Uint32Array(0);
  const is16 = indexType === 'uint16' || indexType === 'u16';
  const bpe = is16 ? 2 : 4;
  const end = Math.min(bytes.byteLength, byteOffset + count * bpe);
  if (end <= byteOffset) return new Uint32Array(0);
  const ab = bytes.buffer.slice(bytes.byteOffset + byteOffset, bytes.byteOffset + end);
  return is16 ? Uint32Array.from(new Uint16Array(ab)) : new Uint32Array(ab);
}

function classifyProtoCategory(name, desc, verts) {
  let hasFoliage = false;
  let hasBark = false;
  let firstKind = null;
  const stride = V2_STRIDES.PROTO_VERT_FLOATS;
  const nv = (verts.length / stride) | 0;
  for (let i = 0; i < nv; i++) {
    const k = verts[i * stride + 8];
    if (firstKind === null) firstKind = k;
    if (k >= 9.5 && k < 19.5) hasFoliage = true;
    else if (k >= 19.5) hasBark = true;
  }
  const rawKind = desc?.kindCode ?? desc?.kind;
  if (typeof rawKind === 'string') {
    const s = rawKind.toLowerCase();
    if (/tree|foliage|shrub|pine|fir|bush/.test(s)) return { category: 'tree', hasFoliage: true };
    if (/grass|leaf|tuft/.test(s)) return { category: 'leaf', hasFoliage: false };
    if (/bark|trunk/.test(s)) return { category: 'bark', hasFoliage: false };
    if (/cliff|overhang|crag/.test(s)) return { category: 'cliff', hasFoliage: false };
    if (/boulder|rock|stone|talus/.test(s)) return { category: 'rock', hasFoliage: false };
    if (/misc|prop|wood|steel|paint|windsock|sign|boat|platform|pier|marker/.test(s)) return { category: 'misc', hasFoliage: false };
  }
  const k = typeof rawKind === 'number' ? rawKind : (firstKind ?? 0);
  if (hasFoliage || (k >= 9.5 && k < 19.5)) return { category: 'tree', hasFoliage: true };
  if (Math.abs(k - V2_PROTO_KIND.GRASS) < 0.25) return { category: 'leaf', hasFoliage: false };
  if (hasBark || k >= 19.5) return { category: 'bark', hasFoliage: false };
  if (Math.abs(k - V2_PROTO_KIND.CLIFF) < 0.25) return { category: 'cliff', hasFoliage: false };
  if (Math.abs(k - V2_PROTO_KIND.BOULDER) < 0.25) return { category: 'rock', hasFoliage: false };
  if (/cliff|crag/i.test(name)) return { category: 'cliff', hasFoliage: false };
  if (/boulder|rock|stone/i.test(name)) return { category: 'rock', hasFoliage: false };
  if (/pine|fir|tree|shrub/i.test(name)) return { category: 'tree', hasFoliage: true };
  if (/grass|tuft/i.test(name)) return { category: 'leaf', hasFoliage: false };
  return { category: 'misc', hasFoliage: false };
}

function defaultGroupParams(cat) {
  switch (cat) {
    case 'cliff': return { cullDist: 2600, backDist: 120, lodDist: 220, castShadow: true };
    case 'rock':  return { cullDist: 950,  backDist: 80,  lodDist: 130, castShadow: true };
    case 'misc':  return { cullDist: 1600, backDist: 90,  lodDist: 180, castShadow: true };
    case 'tree':  return { cullDist: 1400, backDist: 80,  lodDist: 160, castShadow: true };
    case 'bark':  return { cullDist: 1200, backDist: 80,  lodDist: 150, castShadow: true };
    case 'leaf':  return { cullDist: 260,  backDist: 40,  lodDist: 85,  castShadow: false };
    default:      return { cullDist: 1200, backDist: 80,  lodDist: 150, castShadow: true };
  }
}

// =================================================================== renderer
export class WingRenderer {
  constructor() {
    this.ready = false;
    this.device = null;
    this.frame = new Float32Array(FRAME_FLOATS);
    this.frameIndex = 0;
    this.timings = {};
    this.see = new See();
    this.exposure = 1;
    this.prev = null;
    this._wideVP = null;
    this._wideDirty = true;
    this._ts = { names: [], free: [], busy: false };
    this._t0 = typeof performance !== 'undefined' ? performance.now() : 0;
    this._v2Slices = new Int32Array(9);
    this.v2 = {
      tex: {},
      protos: new Map(),
      protoVB: null,
      protoIB: null,
      instVB: null,
      groups: [],
      byCategory: { cliff: [], rock: [], misc: [], bark: [], tree: [], leaf: [] },
      wireVB: null,
      wireIB: null,
      wireIndexCount: 0,
      _protoSrc: null,
      _instSrc: null,
      _wireSrc: null,
    };
  }

  async init(canvas, assets = {}, postPipeline = null) {
    if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('[WingRenderer] WebGPU is not available');
    this.canvas = canvas;
    this.assets = assets || {};
    this.post = postPipeline || null;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('[WingRenderer] no WebGPU adapter');
    const features = ['rg11b10ufloat-renderable', 'timestamp-query', 'float32-filterable'].filter((f) => adapter.features.has(f));
    const lim = adapter.limits;
    this.device = await adapter.requestDevice({
      requiredFeatures: features,
      requiredLimits: {
        maxBufferSize: Math.min(lim.maxBufferSize, 1024 * 1024 * 1024),
        maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
      },
    });
    this.features = new Set(features);
    this.device.lost?.then((info) => console.warn('[WingRenderer] device lost:', info?.message));
    this.context = canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });

    await this._loadShaders(this.assets);
    this._createStatic();
    this._createTextures(this.assets);
    this._createLayouts();
    this._createPipelines();
    this._setupPilots(this.assets);
    this._createTimestamps();
    if (this.assets.v2) this._setV2Assets(this.assets.v2, this.assets.textures || {});
    this.setRunAssets(this.assets.run || this.assets.runAssets || this.assets);
    if (this.post) await this.post.init(this.device, this.format);
    this._resize(true);
    this.ready = true;
    return this;
  }

  // ------------------------------------------------------------ setup
  async _loadShaders(assets) {
    const src = assets.shaders || {};
    const get = (n) => (src[n] != null ? Promise.resolve(src[n]) : loadText(new URL(`../shaders/${n}.wgsl`, import.meta.url)));
    const [common, skin, pilot, world] = await Promise.all(['common', 'skin', 'pilot', 'world'].map(get));
    this.wgsl = { common, skin, pilot: `${common}\n${pilot}`, world: `${common}\n${world}` };
    this.modules = {};
    for (const k of ['skin', 'pilot', 'world']) {
      const m = this.device.createShaderModule({ label: `wc-${k}`, code: this.wgsl[k] });
      this.modules[k] = m;
      m.getCompilationInfo?.().then((info) => {
        for (const msg of info.messages) if (msg.type === 'error') console.error(`[WGSL ${k}] ${msg.lineNum}:${msg.linePos} ${msg.message}`);
      });
    }
    this._mipModule = this.device.createShaderModule({ label: 'wc-mip', code: MIP_WGSL });
    this._blitModule = this.device.createShaderModule({ label: 'wc-blit', code: BLIT_WGSL });
  }

  _createStatic() {
    const d = this.device;
    this.frameBuffer = d.createBuffer({ label: 'F: Frame', size: FRAME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.samplers = {
      linear: d.createSampler({ label: 'sL', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' }),
      repeat: d.createSampler({ label: 'sW', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 }),
      shadow: d.createSampler({ label: 'sC', compare: 'less', magFilter: 'linear', minFilter: 'linear' }),
    };
    const depthTex = (w, h, label) => d.createTexture({ label, size: [w, h], format: SHADOW_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.shPilot = depthTex(SH_PILOT_W, SH_PILOT_H, 'shPilot');
    this.shNear = depthTex(SH_NEAR, SH_NEAR, 'shNear');
    this.shWide = depthTex(SH_WIDE, SH_WIDE, 'shWide');
    this.shDummy = depthTex(1, 1, 'shDummy');
    this.views = { shPilot: this.shPilot.createView(), shNear: this.shNear.createView(), shWide: this.shWide.createView(), shDummy: this.shDummy.createView() };
    this._mipPipes = new Map();
    this.blitUniform = d.createBuffer({ label: 'blitE', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.gateVB = d.createBuffer({
      label: 'v4.gateVB',
      size: GATE_MAX_INST * GATE_STRIDE_FLOATS * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this._gateOpaqueCount = 0;
    this._gateTransFirst = 0;
    this._gateTransCount = 0;
  }

  _genMips(tex, format, layers, levels) {
    if (levels <= 1) return;
    const d = this.device;
    let pipe = this._mipPipes.get(format);
    if (!pipe) {
      pipe = d.createRenderPipeline({ label: `mip-${format}`, layout: 'auto', vertex: { module: this._mipModule, entryPoint: 'vs' }, fragment: { module: this._mipModule, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
      this._mipPipes.set(format, pipe);
    }
    const enc = d.createCommandEncoder({ label: 'mips' });
    for (let l = 0; l < layers; l++) {
      for (let m = 1; m < levels; m++) {
        const src = tex.createView({ dimension: '2d', baseMipLevel: m - 1, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 });
        const dst = tex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 });
        const bg = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: src }, { binding: 1, resource: this.samplers.linear }] });
        const pass = enc.beginRenderPass({ colorAttachments: [{ view: dst, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.draw(3);
        pass.end();
      }
    }
    d.queue.submit([enc.finish()]);
  }

  _texArray(src, format, layers, kind) {
    const d = this.device;
    const isImg = (o) => o && o.width && !o.data;
    let w = 256, h = 256;
    let provided = [];
    if (Array.isArray(src) && src.length) { provided = src; w = src[0].width; h = src[0].height; }
    else if (src && src.data && src.width) {
      w = src.width; h = src.height;
      const per = w * h * 4, L = Math.min(src.layers || layers, layers);
      for (let l = 0; l < L; l++) provided.push({ width: w, height: h, data: src.data.subarray(l * per, (l + 1) * per) });
    }
    const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const tex = d.createTexture({ label: `ground-${kind}`, size: [w, h, layers], format, mipLevelCount: levels, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    for (let l = 0; l < layers; l++) {
      const s = provided[l];
      if (s && isImg(s)) d.queue.copyExternalImageToTexture({ source: s }, { texture: tex, origin: [0, 0, l] }, [w, h]);
      else {
        const data = s && s.data ? s.data : proceduralLayer(kind, l, w === h ? Math.min(w, 512) : 256);
        if (!(s && s.data) && w !== h) continue;
        d.queue.writeTexture({ texture: tex, origin: [0, 0, l] }, data, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
      }
    }
    this._genMips(tex, format, layers, levels);
    return tex;
  }

  _createTextures(assets) {
    const d = this.device;
    const tx = assets.textures || assets;
    this._setSky(tx.sky ?? assets.sky, assets);
    // NOTE: procedural layers are only generated for missing data (sizes up to 512)
    this.groundAlb = this._texArray(tx.groundAlb ?? tx.groundAlbArr, 'rgba8unorm-srgb', 6, 'alb');
    this.groundNrm = this._texArray(tx.groundNrm ?? tx.groundNrmArr, 'rgba8unorm', 7, 'nrm');
    const bn = tx.blueNoise ?? assets.blueNoise;
    const bw = bn?.width || 64, bh = bn?.height || 64;
    this.blueNoise = d.createTexture({ label: 'blueNoise', size: [bw, bh], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    if (bn && !bn.data) d.queue.copyExternalImageToTexture({ source: bn }, { texture: this.blueNoise }, [bw, bh]);
    else {
      let data = bn?.data;
      if (!data) {
        data = new Uint8Array(64 * 64 * 4);
        for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) {
          const v = (0.5 + x * 0.7548776662 + y * 0.569840291) % 1;
          data.fill(Math.round(v * 255), (y * 64 + x) * 4, (y * 64 + x) * 4 + 4);
        }
      }
      d.queue.writeTexture({ texture: this.blueNoise }, data, { bytesPerRow: bw * 4, rowsPerImage: bh }, [bw, bh, 1]);
    }
    this._setV2Textures(assets.v2 || {}, tx, true);
  }

  _uploadV2Tex2D(src, format, label, defaultRGBA) {
    const d = this.device;
    if (src && typeof src.createView === 'function') return { tex: src, owned: false };
    const isImg = (o) => o && o.width && o.height && !o.data;
    const T = GPUTextureUsage;
    if (isImg(src)) {
      const tex = d.createTexture({ label, size: [src.width, src.height], format, mipLevelCount: 1, usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT });
      d.queue.copyExternalImageToTexture({ source: src }, { texture: tex }, [src.width, src.height]);
      return { tex, owned: true };
    }
    if (src && src.data && src.width && src.height) {
      const data = src.data instanceof Float32Array ? Uint16Array.from(src.data, toHalf) : src.data;
      const fmt = data instanceof Uint16Array ? 'rgba16float' : format;
      const bpp = fmt === 'rgba16float' ? 8 : 4;
      const tex = d.createTexture({ label, size: [src.width, src.height], format: fmt, mipLevelCount: 1, usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT });
      d.queue.writeTexture({ texture: tex }, data, { bytesPerRow: src.width * bpp, rowsPerImage: src.height }, [src.width, src.height, 1]);
      return { tex, owned: true };
    }
    const tex = d.createTexture({ label: `${label}-dummy`, size: [1, 1], format, mipLevelCount: 1, usage: T.TEXTURE_BINDING | T.COPY_DST });
    d.queue.writeTexture({ texture: tex }, new Uint8Array(defaultRGBA), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    return { tex, owned: true };
  }

  _uploadV2TexArray(src, format, defaultLayers, label, defaultRGBA) {
    const d = this.device;
    if (src && typeof src.createView === 'function') return { tex: src, owned: false };
    const isImg = (o) => o && o.width && o.height && !o.data;
    let items = [];
    let w = 4, h = 4, layers = defaultLayers;
    if (Array.isArray(src) && src.length) {
      items = src;
      layers = src.length;
      w = src[0].width || 4;
      h = src[0].height || 4;
    } else if (src && src.data && src.width && src.height) {
      w = src.width; h = src.height;
      layers = Math.max(1, src.layers || defaultLayers);
      const per = w * h * 4;
      for (let l = 0; l < layers; l++) items.push({ width: w, height: h, data: src.data.subarray(l * per, (l + 1) * per) });
    } else if (isImg(src)) {
      items = [src]; layers = 1; w = src.width; h = src.height;
    }
    const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const T = GPUTextureUsage;
    const tex = d.createTexture({ label, size: [w, h, layers], format, mipLevelCount: levels, usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT });
    let fallbackBytes = null;
    for (let l = 0; l < layers; l++) {
      const s = items[l];
      if (s && isImg(s)) {
        d.queue.copyExternalImageToTexture({ source: s }, { texture: tex, origin: [0, 0, l] }, [Math.min(w, s.width), Math.min(h, s.height)]);
      } else if (s && s.data) {
        d.queue.writeTexture({ texture: tex, origin: [0, 0, l] }, s.data, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
      } else {
        if (!fallbackBytes) {
          fallbackBytes = new Uint8Array(w * h * 4);
          for (let p = 0; p < fallbackBytes.length; p += 4) fallbackBytes.set(defaultRGBA, p);
        }
        d.queue.writeTexture({ texture: tex, origin: [0, 0, l] }, fallbackBytes, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
      }
    }
    this._genMips(tex, format, layers, levels);
    return { tex, owned: true };
  }

  _uploadSuitArtTexArray(src, format, kind, label) {
    const d = this.device;
    if (src && typeof src.createView === 'function') return { tex: src, owned: false };
    const isImg = (o) => o && o.width && o.height && !o.data;
    const defaultLayers = 5;
    let items = [];
    let w = 128, h = 128, layers = defaultLayers;
    if (Array.isArray(src) && src.length) {
      items = src;
      layers = Math.max(defaultLayers, src.length);
      w = src[0].width || 128;
      h = src[0].height || 128;
    } else if (src && src.data && src.width && src.height) {
      w = src.width; h = src.height;
      layers = Math.max(defaultLayers, src.layers || defaultLayers);
      const per = w * h * 4;
      const providedLayers = Math.min(layers, Math.floor(src.data.byteLength / per));
      for (let l = 0; l < providedLayers; l++) items.push({ width: w, height: h, data: src.data.subarray(l * per, (l + 1) * per) });
    } else if (isImg(src)) {
      items = [src]; layers = defaultLayers; w = src.width; h = src.height;
    }
    const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const T = GPUTextureUsage;
    const tex = d.createTexture({ label, size: [w, h, layers], format, mipLevelCount: levels, usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT });
    for (let l = 0; l < layers; l++) {
      const s = items[l];
      if (s && isImg(s)) {
        d.queue.copyExternalImageToTexture({ source: s }, { texture: tex, origin: [0, 0, l] }, [Math.min(w, s.width), Math.min(h, s.height)]);
      } else if (s && s.data) {
        d.queue.writeTexture({ texture: tex, origin: [0, 0, l] }, s.data, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
      } else {
        const procSize = w === h ? Math.min(w, 256) : 128;
        const data = proceduralSuitArtLayer(kind, l % 5, procSize);
        if (procSize === w && procSize === h) {
          d.queue.writeTexture({ texture: tex, origin: [0, 0, l] }, data, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
        } else {
          const scaled = new Uint8Array(w * h * 4);
          for (let py = 0; py < h; py++) {
            const sy = Math.floor((py * procSize) / h);
            for (let px = 0; px < w; px++) {
              const sx = Math.floor((px * procSize) / w);
              const so = (sy * procSize + sx) * 4, doff = (py * w + px) * 4;
              scaled[doff] = data[so]; scaled[doff + 1] = data[so + 1]; scaled[doff + 2] = data[so + 2]; scaled[doff + 3] = data[so + 3];
            }
          }
          d.queue.writeTexture({ texture: tex, origin: [0, 0, l] }, scaled, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
        }
      }
    }
    this._genMips(tex, format, layers, levels);
    return { tex, owned: true };
  }

  _setV2Textures(v2 = {}, fallback = {}, createMissing = false) {
    v2 = v2 || {};
    const tx = v2.textures || v2;
    const fb = fallback || {};
    const specs = [
      ['envPrefiltered', tx.envTex ?? tx.envPrefilteredTex ?? tx.envPrefilteredT ?? v2.envTex ?? fb.envTex ?? fb.envPrefilteredTex, '2d', 'rgba8unorm', 1, [0, 0, 0, 0]],
      ['cliffAlb', tx.cliffAlb ?? tx.cliffAlbArr ?? fb.cliffAlb ?? fb.cliffAlbArr, 'arr', 'rgba8unorm-srgb', 5, [118, 115, 110, 255]],
      ['cliffNrm', tx.cliffNrm ?? tx.cliffNrmArr ?? fb.cliffNrm ?? fb.cliffNrmArr, 'arr', 'rgba8unorm', 5, [128, 128, 255, 255]],
      ['propAlb', tx.propAlb ?? tx.propAlbArr ?? fb.propAlb ?? fb.propAlbArr, 'arr', 'rgba8unorm-srgb', 6, [112, 108, 102, 255]],
      ['propNrm', tx.propNrm ?? tx.propNrmArr ?? fb.propNrm ?? fb.propNrmArr, 'arr', 'rgba8unorm', 6, [128, 128, 255, 255]],
      ['foliageAlb', tx.foliageAlb ?? tx.foliageAlbArr ?? fb.foliageAlb ?? fb.foliageAlbArr, 'arr', 'rgba8unorm-srgb', 5, [52, 74, 44, 255]],
      ['foliageNrm', tx.foliageNrm ?? tx.foliageNrmArr ?? fb.foliageNrm ?? fb.foliageNrmArr, 'arr', 'rgba8unorm', 5, [128, 128, 255, 255]],
      ['suitArtAlb', tx.suitArtAlbBitmaps ?? v2.suitArtAlbBitmaps ?? tx.suitArtAlb ?? tx.suitArtAlbArr ?? fb.suitArtAlbBitmaps ?? fb.suitArtAlb ?? fb.suitArtAlbArr, 'suitAlb', 'rgba8unorm-srgb', 5, null],
      ['suitArtNrm', tx.suitArtNrmBitmaps ?? v2.suitArtNrmBitmaps ?? tx.suitArtNrm ?? tx.suitArtNrmArr ?? fb.suitArtNrmBitmaps ?? fb.suitArtNrm ?? fb.suitArtNrmArr, 'suitNrm', 'rgba8unorm', 5, null],
    ];
    let dirtyWorld = false;
    let dirtyPilot = false;
    for (const [key, src, kind, fmt, layers, defRGBA] of specs) {
      if (src == null && (!createMissing || this.v2.tex[key])) continue;
      if (src != null && this.v2.tex[key]?.src === src) continue;
      const prev = this.v2.tex[key];
      if (prev?.owned) prev.tex?.destroy?.();
      let up;
      if (kind === '2d') up = this._uploadV2Tex2D(src, fmt, `v2-${key}`, defRGBA);
      else if (kind === 'suitAlb') up = this._uploadSuitArtTexArray(src, fmt, 'alb', `v3-${key}`);
      else if (kind === 'suitNrm') up = this._uploadSuitArtTexArray(src, fmt, 'nrm', `v3-${key}`);
      else up = this._uploadV2TexArray(src, fmt, layers, `v2-${key}`, defRGBA);
      this.v2.tex[key] = { ...up, src };
      if (key === 'envPrefiltered') { dirtyWorld = true; dirtyPilot = true; }
      else if (key === 'suitArtAlb' || key === 'suitArtNrm') dirtyPilot = true;
      else dirtyWorld = true;
    }
    if (dirtyWorld && this.g1WorldLayout) this._createWorldV2BindGroup();
    if (dirtyPilot && this.g2PilotLayout) this._createPilotV3BindGroup();
  }

  _setSky(sky, assets = {}) {
    const d = this.device;
    this.skyTex?.destroy?.();
    let w, h, format = 'rgba16float', upload;
    this.skyRGBM = 0;
    if (sky && sky.width && !sky.data) { // RGBM image
      w = sky.width; h = sky.height; format = 'rgba8unorm'; this.skyRGBM = assets.skyRGBMRange ?? sky.rgbmRange ?? 6;
      upload = (t) => d.queue.copyExternalImageToTexture({ source: sky }, { texture: t }, [w, h]);
    } else {
      const s = sky && sky.data ? sky : proceduralSky(this.runCfg || RUN_CONFIGS.fjord);
      w = s.width; h = s.height;
      let data = s.data;
      if (data instanceof Float32Array) { const o = new Uint16Array(data.length); for (let i = 0; i < data.length; i++) o[i] = toHalf(data[i]); data = o; }
      if (data instanceof Uint8Array) { format = 'rgba8unorm'; this.skyRGBM = s.rgbmRange ?? assets.skyRGBMRange ?? 6; }
      const bpp = format === 'rgba8unorm' ? 4 : 8;
      upload = (t) => d.queue.writeTexture({ texture: t }, data, { bytesPerRow: w * bpp, rowsPerImage: h }, [w, h, 1]);
    }
    const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    this.skyTex = d.createTexture({ label: 'skyT', size: [w, h], format, mipLevelCount: levels, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    upload(this.skyTex);
    this._genMips(this.skyTex, format, 1, levels);
    this._skyFromAsset = !!sky;
    if (this.g0Layout) this._createBindGroups();
  }

  _createLayouts() {
    const d = this.device, S = GPUShaderStage;
    const all = S.VERTEX | S.FRAGMENT | S.COMPUTE;
    this.g0Layout = d.createBindGroupLayout({
      label: 'G0', entries: [
        { binding: 0, visibility: all, buffer: { type: 'uniform', minBindingSize: FRAME_FLOATS * 4 } },
        { binding: 1, visibility: all, sampler: { type: 'filtering' } },
        { binding: 2, visibility: all, sampler: { type: 'filtering' } },
        { binding: 3, visibility: all, sampler: { type: 'comparison' } },
        { binding: 4, visibility: all, texture: { sampleType: 'float' } },
        { binding: 5, visibility: all, texture: { sampleType: 'depth' } },
        { binding: 6, visibility: all, texture: { sampleType: 'depth' } },
        { binding: 7, visibility: all, texture: { sampleType: 'depth' } },
        { binding: 8, visibility: all, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 9, visibility: all, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 10, visibility: all, texture: { sampleType: 'float' } },
      ],
    });
    this.pdLayout = d.createBindGroupLayout({ label: 'PilotDraw', entries: [{ binding: 0, visibility: S.VERTEX | S.FRAGMENT, buffer: { type: 'uniform' } }] });
    const B = G1_WORLD_V2_BINDINGS;
    this.g1WorldLayout = d.createBindGroupLayout({
      label: 'G1WorldV2', entries: [
        { binding: B.envPrefilteredTex, visibility: S.VERTEX | S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: B.cliffAlbArr, visibility: S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: B.cliffNrmArr, visibility: S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: B.propAlbArr, visibility: S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: B.propNrmArr, visibility: S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: B.foliageAlbArr, visibility: S.VERTEX | S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: B.foliageNrmArr, visibility: S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      ],
    });
    const B2 = G2_PILOT_V3_BINDINGS;
    this.g2PilotLayout = d.createBindGroupLayout({
      label: 'G2PilotV3', entries: [
        { binding: B2.envPrefilteredTex, visibility: S.VERTEX | S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: B2.suitArtAlbArr, visibility: S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: B2.suitArtNrmArr, visibility: S.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      ],
    });
    const ro = { type: 'read-only-storage' }, rw = { type: 'storage' };
    this.skinLayoutA = d.createBindGroupLayout({
      label: 'skinA', entries: [
        { binding: 0, visibility: S.COMPUTE, buffer: { type: 'uniform' } },
        ...[1, 2, 3, 4, 5].map((b) => ({ binding: b, visibility: S.COMPUTE, buffer: ro })),
        { binding: 6, visibility: S.COMPUTE, buffer: rw },
        { binding: 7, visibility: S.COMPUTE, buffer: rw },
      ],
    });
    this.skinLayoutB = d.createBindGroupLayout({
      label: 'skinB', entries: [
        { binding: 0, visibility: S.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 9, visibility: S.COMPUTE, buffer: ro },
        { binding: 10, visibility: S.COMPUTE, buffer: rw },
        { binding: 11, visibility: S.COMPUTE, buffer: ro },
        { binding: 12, visibility: S.COMPUTE, buffer: ro },
      ],
    });
    this.blitLayout = d.createBindGroupLayout({
      label: 'blit', entries: [
        { binding: 0, visibility: S.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: S.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    this._createBindGroups();
  }

  _createBindGroups() {
    const d = this.device;
    const g0 = (shadowViews) => d.createBindGroup({
      layout: this.g0Layout, entries: [
        { binding: 0, resource: { buffer: this.frameBuffer } },
        { binding: 1, resource: this.samplers.linear },
        { binding: 2, resource: this.samplers.repeat },
        { binding: 3, resource: this.samplers.shadow },
        { binding: 4, resource: this.skyTex.createView() },
        { binding: 5, resource: shadowViews[0] },
        { binding: 6, resource: shadowViews[1] },
        { binding: 7, resource: shadowViews[2] },
        { binding: 8, resource: this.groundAlb.createView({ dimension: '2d-array' }) },
        { binding: 9, resource: this.groundNrm.createView({ dimension: '2d-array' }) },
        { binding: 10, resource: this.blueNoise.createView() },
      ],
    });
    const v = this.views;
    this.g0Scene = g0([v.shPilot, v.shNear, v.shWide]);
    // shadow passes must not sample the depth targets they render into
    this.g0Shadow = g0([v.shDummy, v.shDummy, v.shDummy]);
    if (this.g1WorldLayout) this._createWorldV2BindGroup();
    if (this.g2PilotLayout) this._createPilotV3BindGroup();
  }

  _createWorldV2BindGroup() {
    const d = this.device, B = G1_WORLD_V2_BINDINGS, T = this.v2.tex;
    this.g1WorldBG = d.createBindGroup({
      label: 'g1WorldV2',
      layout: this.g1WorldLayout,
      entries: [
        { binding: B.envPrefilteredTex, resource: T.envPrefiltered.tex.createView() },
        { binding: B.cliffAlbArr, resource: T.cliffAlb.tex.createView({ dimension: '2d-array' }) },
        { binding: B.cliffNrmArr, resource: T.cliffNrm.tex.createView({ dimension: '2d-array' }) },
        { binding: B.propAlbArr, resource: T.propAlb.tex.createView({ dimension: '2d-array' }) },
        { binding: B.propNrmArr, resource: T.propNrm.tex.createView({ dimension: '2d-array' }) },
        { binding: B.foliageAlbArr, resource: T.foliageAlb.tex.createView({ dimension: '2d-array' }) },
        { binding: B.foliageNrmArr, resource: T.foliageNrm.tex.createView({ dimension: '2d-array' }) },
      ],
    });
  }

  _createPilotV3BindGroup() {
    const d = this.device, B2 = G2_PILOT_V3_BINDINGS, T = this.v2.tex;
    this.g2PilotBG = d.createBindGroup({
      label: 'g2PilotV3',
      layout: this.g2PilotLayout,
      entries: [
        { binding: B2.envPrefilteredTex, resource: T.envPrefiltered.tex.createView() },
        { binding: B2.suitArtAlbArr, resource: T.suitArtAlb.tex.createView({ dimension: '2d-array' }) },
        { binding: B2.suitArtNrmArr, resource: T.suitArtNrm.tex.createView({ dimension: '2d-array' }) },
      ],
    });
  }

  _createPipelines() {
    const d = this.device, M = this.modules;
    const pl = (layouts) => d.createPipelineLayout({ bindGroupLayouts: layouts });
    const worldPl = pl([this.g0Layout, this.g1WorldLayout]), pilotPl = pl([this.g0Layout, this.pdLayout, this.g2PilotLayout]);
    this.pipes = {};
    this.pipes.csSkin = d.createComputePipeline({ label: 'csSkin', layout: pl([this.skinLayoutA]), compute: { module: M.skin, entryPoint: 'csSkin' } });
    this.pipes.csNorm = d.createComputePipeline({ label: 'csNorm', layout: pl([this.skinLayoutB]), compute: { module: M.skin, entryPoint: 'csNorm' } });
    const worldVB = [{
      arrayStride: WORLD_STRIDE * 4, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x4' },
        { shaderLocation: 3, offset: 40, format: 'float32x4' },
      ],
    }];
    const protoVB = {
      arrayStride: V2_STRIDES.PROTO_VERT_FLOATS * 4, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x4' },
      ],
    };
    const instBuf = {
      arrayStride: V2_STRIDES.INST_FLOATS * 4, stepMode: 'instance', attributes: [
        { shaderLocation: 3, offset: 0, format: 'float32x4' },
        { shaderLocation: 4, offset: 16, format: 'float32x4' },
        { shaderLocation: 5, offset: 32, format: 'float32x4' },
      ],
    };
    const instVB = [protoVB, instBuf];
    const wireVB = [{
      arrayStride: V2_STRIDES.WIRE_VERT_FLOATS * 4, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x4' },
      ],
    }];
    const pilotVB = [0, 1, 2, 3, 4, 5].map((loc) => ({ arrayStride: 16, attributes: [{ shaderLocation: loc, offset: 0, format: 'float32x4' }] }));
    const sceneTargets = [{ format: HDR_FORMAT }, { format: VEL_FORMAT }];
    const noColorTargets = [{ format: HDR_FORMAT, writeMask: 0 }, { format: VEL_FORMAT, writeMask: 0 }];
    const depthScene = { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'greater' };
    const depthEq = { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'equal' };
    const shadowDS = { format: SHADOW_FORMAT, depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5, depthBiasClamp: 0.002 };
    const rp = (label, layout, module, vs, fs, o = {}) => d.createRenderPipeline({
      label, layout,
      vertex: { module, entryPoint: vs, buffers: o.buffers || [] },
      fragment: fs ? { module, entryPoint: fs, targets: o.targets !== undefined ? o.targets : sceneTargets } : undefined,
      primitive: { topology: 'triangle-list', cullMode: o.cull || 'none' },
      depthStencil: o.depth || depthScene,
    });
    // Shadow pipelines
    this.pipes.worldNear = rp('worldNear', worldPl, M.world, 'vsWorldNear', null, { buffers: worldVB, depth: shadowDS });
    this.pipes.worldWide = rp('worldWide', worldPl, M.world, 'vsWorldWide', null, { buffers: worldVB, depth: shadowDS });
    this.pipes.instNear = rp('instNear', worldPl, M.world, 'vsInstNear', null, { buffers: instVB, depth: shadowDS });
    this.pipes.instWide = rp('instWide', worldPl, M.world, 'vsInstWide', null, { buffers: instVB, depth: shadowDS });
    this.pipes.treeShadowNear = rp('treeShadowNear', worldPl, M.world, 'vsTreeShadowNear', 'fsTreeShadow', { buffers: instVB, depth: shadowDS, targets: [] });
    this.pipes.treeShadowWide = rp('treeShadowWide', worldPl, M.world, 'vsTreeShadowWide', 'fsTreeShadow', { buffers: instVB, depth: shadowDS, targets: [] });
    // Layer 1..5 scene pipelines
    this.pipes.terrain = rp('terrain', worldPl, M.world, 'vsWorld', 'fsTerrain', { buffers: worldVB });
    this.pipes.cliff = rp('cliff', worldPl, M.world, 'vsInst', 'fsCliff', { buffers: instVB });
    this.pipes.rock = rp('rock', worldPl, M.world, 'vsInst', 'fsRock', { buffers: instVB });
    this.pipes.misc = rp('misc', worldPl, M.world, 'vsInst', 'fsMisc', { buffers: instVB });
    this.pipes.bark = rp('bark', worldPl, M.world, 'vsInst', 'fsTree', { buffers: instVB });
    this.pipes.treeZ = rp('treeZ', worldPl, M.world, 'vsInst', 'fsTreeZ', { buffers: instVB, targets: noColorTargets, depth: depthScene });
    this.pipes.tree = rp('tree', worldPl, M.world, 'vsInst', 'fsTree', { buffers: instVB, depth: depthEq });
    this.pipes.leaf = rp('leaf', worldPl, M.world, 'vsInst', 'fsLeaf', { buffers: instVB });
    this.pipes.sea = rp('sea', worldPl, M.world, 'vsSea', 'fsSea');
    this.pipes.bird = rp('bird', worldPl, M.world, 'vsBird', 'fsBird');
    this.pipes.sky = rp('sky', worldPl, M.world, 'vsSky', 'fsSky', { depth: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater-equal' } });
    // Transparent + Layer 6 cables
    const premul = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
    this.pipes.waterfall = rp('waterfall', worldPl, M.world, 'vsWaterfall', 'fsWaterfall', {
      targets: [{ format: HDR_FORMAT, blend: premul }, { format: VEL_FORMAT, writeMask: 0 }],
      depth: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    this.pipes.wire = rp('wire', worldPl, M.world, 'vsWire', 'fsWire', {
      buffers: wireVB,
      targets: [{ format: HDR_FORMAT, blend: premul }, { format: VEL_FORMAT, writeMask: 0 }],
      depth: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    const gateVBLayout = [{
      arrayStride: GATE_STRIDE_FLOATS * 4,
      stepMode: 'instance',
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x4' },
        { shaderLocation: 2, offset: 32, format: 'float32x4' },
        { shaderLocation: 3, offset: 48, format: 'float32x4' },
      ],
    }];
    this.pipes.gateOpaque = rp('gateOpaque', worldPl, M.world, 'vsGate', 'fsGate', { buffers: gateVBLayout });
    this.pipes.gateTrans = rp('gateTrans', worldPl, M.world, 'vsGate', 'fsGate', {
      buffers: gateVBLayout,
      targets: [{ format: HDR_FORMAT, blend: premul }, { format: VEL_FORMAT, writeMask: 0 }],
      depth: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    this.pipes.pilotShadow = rp('pilotShadow', pilotPl, M.pilot, 'vsPilotShadow', null, { buffers: pilotVB, depth: shadowDS });
    this.pipes.pilot = rp('pilot', pilotPl, M.pilot, 'vsPilot', 'fsPilot', { buffers: pilotVB });
    this.pipes.blit = d.createRenderPipeline({
      label: 'blit', layout: pl([this.blitLayout]),
      vertex: { module: this._blitModule, entryPoint: 'vs' },
      fragment: { module: this._blitModule, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });
  }

  _setupPilots(assets) {
    const d = this.device;
    const mesh = normalizePilot(assets.pilot || assets.pilotMesh) || buildProceduralPilot();
    this.pilotMesh = mesh;
    const U = GPUBufferUsage;
    this.pilotRest = bufferWithData(d, mesh.rest, U.VERTEX | U.STORAGE, 'pilot.rest');
    this.pilotPrtBasis = bufferWithData(d, mesh.prtBasis, U.VERTEX, 'pilot.prtBasis');
    this.pilotWrinkleFrame = bufferWithData(d, mesh.wrinkleFrame, U.VERTEX, 'pilot.wrinkleFrame');
    this.pilotSkinMap = bufferWithData(d, mesh.skinMap, U.STORAGE, 'pilot.skinMap');
    this.pilotCageMap = bufferWithData(d, mesh.cageMap, U.STORAGE, 'pilot.cageMap');
    this.pilotPsd = bufferWithData(d, mesh.psd, U.STORAGE, 'pilot.psd');
    this.pilotAdjOff = bufferWithData(d, mesh.adjOff, U.STORAGE, 'pilot.adjOff');
    this.pilotAdj = bufferWithData(d, mesh.adj.length ? mesh.adj : new Uint32Array(4), U.STORAGE, 'pilot.adj');
    this.pilotIB = bufferWithData(d, mesh.indices, U.INDEX, 'pilot.indices');
    this.pilotIndexCount = mesh.indices.length;
    this.pilots = [this._makePilotInstance(0), this._makePilotInstance(1)];
  }

  _makePilotInstance(isRival) {
    const d = this.device, U = GPUBufferUsage, m = this.pilotMesh, N = m.vertexCount;
    const nrmInit = new Float32Array(N * 4);
    for (let i = 0; i < N; i++) nrmInit[i * 4 + 2] = 1;
    const inst = {
      isRival,
      pos: bufferWithData(d, m.rest, U.VERTEX | U.STORAGE, `pilot${isRival}.pos`),
      prt: bufferWithData(d, m.rest, U.VERTEX | U.STORAGE, `pilot${isRival}.prt`),
      nrm: bufferWithData(d, nrmInit, U.VERTEX | U.STORAGE, `pilot${isRival}.nrm`),
      cage: d.createBuffer({ label: `pilot${isRival}.cage`, size: Math.max(1, m.cageCount) * 16, usage: U.STORAGE | U.COPY_DST }),
      skinU: d.createBuffer({ label: `pilot${isRival}.skinU`, size: SKIN_U_FLOATS * 4, usage: U.UNIFORM | U.COPY_DST }),
      pdU: d.createBuffer({ label: `pilot${isRival}.PD`, size: 32, usage: U.UNIFORM | U.COPY_DST }),
      skinData: new Float32Array(SKIN_U_FLOATS),
      pdData: new Float32Array(8),
      cageData: new Float32Array(Math.max(1, m.cageCount) * 4),
      dq: new Float32Array(N_BONES * 8),
      prevValid: false,
      seed: isRival ? 7.3 : 0,
      visible: !isRival,
    };
    inst.bgA = d.createBindGroup({
      layout: this.skinLayoutA, entries: [
        { binding: 0, resource: { buffer: inst.skinU } },
        { binding: 1, resource: { buffer: this.pilotRest } },
        { binding: 2, resource: { buffer: this.pilotSkinMap } },
        { binding: 3, resource: { buffer: this.pilotCageMap } },
        { binding: 4, resource: { buffer: this.pilotPsd } },
        { binding: 5, resource: { buffer: inst.cage } },
        { binding: 6, resource: { buffer: inst.pos } },
        { binding: 7, resource: { buffer: inst.prt } },
      ],
    });
    inst.bgB = d.createBindGroup({
      layout: this.skinLayoutB, entries: [
        { binding: 0, resource: { buffer: inst.skinU } },
        { binding: 9, resource: { buffer: inst.pos } },
        { binding: 10, resource: { buffer: inst.nrm } },
        { binding: 11, resource: { buffer: this.pilotAdjOff } },
        { binding: 12, resource: { buffer: this.pilotAdj } },
      ],
    });
    inst.pdBG = d.createBindGroup({ layout: this.pdLayout, entries: [{ binding: 0, resource: { buffer: inst.pdU } }] });
    return inst;
  }

  _createTimestamps() {
    if (!this.features.has('timestamp-query')) return;
    const d = this.device;
    this.querySet = d.createQuerySet({ type: 'timestamp', count: TS_MAX * 2 });
    this.tsResolve = d.createBuffer({ label: 'ts.resolve', size: TS_MAX * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this._ts.free = [0, 1, 2].map((i) => d.createBuffer({ label: `ts.read${i}`, size: TS_MAX * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  }

  // ------------------------------------------------------------ run assets
  setRunAssets(run = {}) {
    if (!this.device) { this._pendingRun = run; return; }
    run = run || {};
    let runId = run.runId || run.id || run.config?.id;
    if (!runId && typeof location !== 'undefined') runId = new URLSearchParams(location.search).get('run');
    runId = RUN_CONFIGS[runId] ? runId : 'fjord';
    const changed = !this.runCfg || this.runCfg.id !== runId;
    this.runCfg = { ...RUN_CONFIGS[runId], ...(run.config || {}) };
    this.track = createTrack(runId);
    const world = normalizeWorld(run.world || run.worldData || (run.worldBin ? { bin: run.worldBin, json: run.worldJson } : null)) || buildProceduralWorld(this.track);
    if (world !== this._worldSrc) this._uploadWorld(world);
    this.probes = new ProbeField(run.probes || run.probesJson || null, this.runCfg, this.track);
    const sky = run.sky ?? run.textures?.sky;
    if (sky) this._setSky(sky, run);
    else if (changed && !this._skyFromAsset && this.skyTex) this._setSky(null, run);
    const v2 = run.v2 || (this.assets?.v2 && run === this.assets ? this.assets.v2 : null);
    if (v2 || run.envTex || run.prototypes || run.instances || run.wires) {
      this._setV2Assets(v2 || run, run.textures || {});
    }
    this._wideDirty = true;
    this.prev = null;
    for (const p of this.pilots || []) p.prevValid = false;
  }

  _setV2Assets(v2 = {}, fallbackTex = {}) {
    if (!v2 || typeof v2 !== 'object') return;
    this._setV2Textures(v2, fallbackTex, false);
    if (v2.prototypes && v2.prototypes !== this.v2._protoSrc) {
      this._uploadV2Prototypes(v2.prototypes);
    }
    if (v2.instances && v2.instances !== this.v2._instSrc) {
      this._uploadV2Instances(v2.instances);
    }
    if (v2.wires && v2.wires !== this.v2._wireSrc) {
      this._uploadV2Wires(v2.wires, null);
    }
  }

  _uploadV2Prototypes(protoAsset) {
    try {
      const json = protoAsset.json || protoAsset.meta || protoAsset;
      const bytes = toUint8Bytes(protoAsset.bin || protoAsset.chunks || protoAsset.buffer || protoAsset.arrayBuffer);
      const stride = V2_STRIDES.PROTO_VERT_FLOATS;
      const vSecOff = json.buffers?.vertices?.byteOffset ?? json.vertexByteOffset ?? 0;
      const iSecOff = json.buffers?.indices?.byteOffset ?? json.indexByteOffset ?? null;
      const topIdxType = json.buffers?.indices?.dtype ?? json.indexType ?? 'uint32';

      const entries = [];
      const rawProtos = json.prototypes ?? json.meshes;
      if (Array.isArray(rawProtos)) {
        for (const p of rawProtos) if (p) entries.push([p.name ?? p.id ?? `proto_${entries.length}`, p]);
      } else if (rawProtos && typeof rawProtos === 'object') {
        for (const [k, v] of Object.entries(rawProtos)) if (v && typeof v === 'object') entries.push([k, v]);
      }

      const vChunks = [];
      const iChunks = [];
      let totalV = 0;
      let totalI = 0;
      const protos = new Map();

      const extractLod = (ld, parentDesc = null, sharedVertInfo = null) => {
        if (!ld || typeof ld !== 'object') return null;
        let verts = sharedVertInfo ? sharedVertInfo.verts : null;
        let inds = null;
        const hasOwnVerts = ld.vertices != null || ld.vertexCount != null || ld.nv != null || ld.vertexOffsetBytes != null || ld.vertexByteOffset != null;
        if (!verts || hasOwnVerts) {
          const srcV = hasOwnVerts ? ld : (parentDesc || ld);
          if (srcV.vertices) {
            verts = srcV.vertices instanceof Float32Array ? srcV.vertices : Float32Array.from(srcV.vertices);
          } else if (bytes) {
            const vc = srcV.vertexCount ?? srcV.nv ?? srcV.n ?? 0;
            const vOff = srcV.vertexByteOffset ?? srcV.vertexOffsetBytes ?? srcV.vByteOffset ?? srcV.vOff ?? srcV.off
              ?? (srcV.firstVertex != null ? vSecOff + srcV.firstVertex * stride * 4
                : srcV.baseVertex != null ? vSecOff + srcV.baseVertex * stride * 4
                  : srcV.vertexOffset != null ? vSecOff + srcV.vertexOffset * stride * 4 : 0);
            verts = sliceFloat32(bytes, vOff, vc * stride);
          }
        }
        const iType = ld.indexType ?? parentDesc?.indexType ?? topIdxType;
        const iBpe = (iType === 'uint16' || iType === 'u16') ? 2 : 4;
        if (ld.indices) {
          inds = ld.indices instanceof Uint32Array ? ld.indices : Uint32Array.from(ld.indices);
        } else if (bytes) {
          const ic = ld.indexCount ?? ld.ni ?? 0;
          const iOff = ld.indexByteOffset ?? ld.indexOffsetBytes ?? ld.iByteOffset ?? ld.iOff ?? ld.ioff
            ?? (iSecOff != null && ld.firstIndex != null ? iSecOff + ld.firstIndex * iBpe
              : iSecOff != null && ld.indexOffset != null ? iSecOff + ld.indexOffset * iBpe : 0);
          inds = sliceIndicesU32(bytes, iOff, ic, iType);
        }
        if (!verts || !verts.length || !inds || !inds.length) return null;
        let baseVertex;
        if (sharedVertInfo && !hasOwnVerts) {
          baseVertex = sharedVertInfo.baseVertex;
        } else {
          baseVertex = totalV;
          const nv = (verts.length / stride) | 0;
          vChunks.push(verts);
          totalV += nv;
        }
        const firstIndex = totalI;
        iChunks.push(inds);
        totalI += inds.length;
        return { baseVertex, firstIndex, indexCount: inds.length, verts };
      };

      for (const [name, desc] of entries) {
        const ld0 = Array.isArray(desc.lods) ? desc.lods[0] : (desc.lod0 ?? desc);
        const ld1 = Array.isArray(desc.lods) ? desc.lods[1] : (desc.lod1 ?? null);
        const lod0 = extractLod(ld0, desc, null);
        if (!lod0) continue;
        const lod1 = ld1 ? extractLod(ld1, desc, lod0) : null;
        let radius = desc.radius ?? desc.boundRadius ?? 0;
        if (!(radius > 0)) {
          const v = lod0.verts;
          for (let i = 0; i < v.length; i += stride) {
            const r = Math.hypot(v[i], v[i + 1], v[i + 2]);
            if (r > radius) radius = r;
          }
          radius = Math.max(radius, 0.5);
        }
        const { category, hasFoliage } = classifyProtoCategory(name, desc, lod0.verts);
        protos.set(name, {
          name,
          category,
          hasFoliage,
          radius,
          lod0: { baseVertex: lod0.baseVertex, firstIndex: lod0.firstIndex, indexCount: lod0.indexCount },
          lod1: lod1 ? { baseVertex: lod1.baseVertex, firstIndex: lod1.firstIndex, indexCount: lod1.indexCount } : null,
        });
      }

      // Link sibling *_lod1 / *1 prototypes automatically if not already attached
      for (const [name, p] of protos) {
        if (!p.lod1) {
          const sib = protos.get(`${name}_lod1`) || protos.get(`${name}1`);
          if (sib) p.lod1 = sib.lod0;
        }
      }

      this.v2.protoVB?.destroy?.();
      this.v2.protoIB?.destroy?.();
      if (totalV > 0 && totalI > 0) {
        const allV = new Float32Array(totalV * stride);
        let vo = 0;
        for (const vc of vChunks) { allV.set(vc, vo); vo += vc.length; }
        const allI = new Uint32Array(totalI);
        let io = 0;
        for (const ic of iChunks) { allI.set(ic, io); io += ic.length; }
        this.v2.protoVB = bufferWithData(this.device, allV, GPUBufferUsage.VERTEX, 'v2.protoVB');
        this.v2.protoIB = bufferWithData(this.device, allI, GPUBufferUsage.INDEX, 'v2.protoIB');
      } else {
        this.v2.protoVB = null;
        this.v2.protoIB = null;
      }
      this.v2.protos = protos;
      this.v2._protoSrc = protoAsset;
      if (json.wires && !this.v2._wireSrc) this._uploadV2Wires(json.wires, bytes);
    } catch (e) {
      console.warn('[WingRenderer] v2 prototypes unreadable, skipping v2 prototypes', e);
    }
  }

  _uploadV2Instances(instAsset) {
    try {
      const json = instAsset.json || instAsset.meta || instAsset;
      const bytes = toUint8Bytes(instAsset.bin || instAsset.chunks || instAsset.data || instAsset.buffer || instAsset.arrayBuffer);
      this.v2.instVB?.destroy?.();
      this.v2.instVB = null;
      this.v2.groups = [];
      this.v2.byCategory = { cliff: [], rock: [], misc: [], bark: [], tree: [], leaf: [] };
      if (!bytes || bytes.byteLength < V2_STRIDES.INST_FLOATS * 4) {
        this.v2._instSrc = instAsset;
        return;
      }

      const instBytes = json.instanceBytes ?? json.buffers?.instances?.byteLength ?? bytes.byteLength;
      const instByteOff = json.instanceByteOffset ?? json.buffers?.instances?.byteOffset ?? 0;
      const totalInst = Math.floor(Math.min(instBytes, bytes.byteLength - instByteOff) / (V2_STRIDES.INST_FLOATS * 4));
      const rawF32 = sliceFloat32(bytes, instByteOff, totalInst * V2_STRIDES.INST_FLOATS);
      this.v2.instVB = bufferWithData(this.device, rawF32, GPUBufferUsage.VERTEX, 'v2.instVB');

      const defOrigin = json.binOriginS ?? json.sBinMin ?? json.sOrigin ?? json.originS ?? -200;
      const defStep = json.binStepS ?? json.sBinSize ?? json.binSizeM ?? json.binWidth ?? json.stepS ?? 20;
      const rawGroups = json.groups ?? json.instances ?? json.layers;
      const list = [];
      if (Array.isArray(rawGroups)) {
        for (const g of rawGroups) if (g) list.push([g.proto ?? g.prototype ?? g.mesh ?? g.name ?? g.id, g]);
      } else if (rawGroups && typeof rawGroups === 'object') {
        for (const [k, g] of Object.entries(rawGroups)) if (g && typeof g === 'object') list.push([g.proto ?? g.prototype ?? k, g]);
      }

      for (const [protoName, g] of list) {
        const proto = this.v2.protos.get(protoName);
        if (!proto) continue;
        const gByteOff = g.byteOffset ?? g.offsetBytes;
        const first = g.firstInstance ?? g.first
          ?? (gByteOff != null ? (gByteOff / 48) | 0
            : g.offset != null ? (g.offset > totalInst ? (g.offset / 48) | 0 : g.offset) : 0);
        const count = g.count ?? g.instanceCount ?? g.n ?? 0;
        if (count <= 0 || first < 0 || first >= totalInst) continue;
        const clampedCount = Math.min(count, totalInst - first);
        let bins = Array.isArray(g.bins) && g.bins.length >= 2 ? g.bins : null;
        let origin = g.binOriginS ?? g.sBinMin ?? g.sOrigin ?? g.originS ?? defOrigin;
        let step = g.binStepS ?? g.sBinSize ?? g.binSizeM ?? g.stepS ?? defStep;
        if (bins) {
          if (bins[0] === first && first > 0 && bins[bins.length - 1] === first + clampedCount) {
            bins = bins.map((v) => v - first);
          }
          if (bins[bins.length - 1] < clampedCount) bins = [...bins, clampedCount];
        } else {
          bins = [0, clampedCount];
          origin = -1e6;
          step = 2e6;
        }
        const defs = defaultGroupParams(proto.category);
        const group = {
          name: protoName,
          proto,
          first,
          count: clampedCount,
          bins: new InstanceBins(bins, rawF32, first, proto.radius, origin, step),
          cullDist: g.cullDist ?? g.maxDist ?? defs.cullDist,
          backDist: g.backDist ?? defs.backDist,
          lodDist: g.lodDist ?? defs.lodDist,
          castShadow: g.castShadow ?? defs.castShadow,
        };
        this.v2.groups.push(group);
        (this.v2.byCategory[proto.category] || this.v2.byCategory.misc).push(group);
      }
      this.v2._instSrc = instAsset;
      if (json.wires) this._uploadV2Wires(json.wires, bytes);
    } catch (e) {
      console.warn('[WingRenderer] v2 instances unreadable, skipping v2 instances', e);
    }
  }

  _uploadV2Wires(wireAsset, fallbackBytes) {
    try {
      this.v2.wireVB?.destroy?.();
      this.v2.wireIB?.destroy?.();
      this.v2.wireVB = null;
      this.v2.wireIB = null;
      this.v2.wireIndexCount = 0;
      if (!wireAsset) return;
      const json = wireAsset.json || wireAsset.meta || wireAsset;
      const bytes = toUint8Bytes(wireAsset.bin || wireAsset.buffer || wireAsset.arrayBuffer) || fallbackBytes;
      const stride = V2_STRIDES.WIRE_VERT_FLOATS;
      let verts = null, inds = null;
      if (json.vertices) {
        verts = json.vertices instanceof Float32Array ? json.vertices : Float32Array.from(json.vertices);
      } else if (bytes) {
        const vc = json.vertexCount ?? json.nv ?? json.n ?? 0;
        const vOff = json.vertexByteOffset ?? json.vertexOffsetBytes ?? json.vByteOffset ?? json.vOff ?? json.off ?? 0;
        verts = sliceFloat32(bytes, vOff, vc * stride);
      }
      if (json.indices) {
        inds = json.indices instanceof Uint32Array ? json.indices : Uint32Array.from(json.indices);
      } else if (bytes) {
        const ic = json.indexCount ?? json.ni ?? 0;
        const iOff = json.indexByteOffset ?? json.indexOffsetBytes ?? json.iByteOffset ?? json.iOff ?? json.ioff
          ?? ((json.vertexByteOffset ?? json.vertexOffsetBytes ?? 0) + (verts ? verts.byteLength : 0));
        inds = sliceIndicesU32(bytes, iOff, ic, json.indexType || 'uint32');
      }
      if (verts && verts.length && inds && inds.length) {
        this.v2.wireVB = bufferWithData(this.device, verts, GPUBufferUsage.VERTEX, 'v2.wireVB');
        this.v2.wireIB = bufferWithData(this.device, inds, GPUBufferUsage.INDEX, 'v2.wireIB');
        this.v2.wireIndexCount = inds.length;
      }
      this.v2._wireSrc = wireAsset;
    } catch (e) {
      console.warn('[WingRenderer] v2 wires unreadable, skipping cables', e);
    }
  }

  _uploadWorld(w) {
    const d = this.device;
    this.worldVB?.destroy?.();
    this.worldIB?.destroy?.();
    this.worldSheet = new Sheet(8, 12);
    const built = this.worldSheet.build(w.vertices, WORLD_STRIDE, w.indices, { clusterTris: 512 });
    this.worldVB = bufferWithData(d, w.vertices, GPUBufferUsage.VERTEX, 'world.vb');
    this.worldIB = bufferWithData(d, built.indices, GPUBufferUsage.INDEX, 'world.ib');
    this._worldSrc = w;
  }

  // ------------------------------------------------------------ targets
  _resize(force = false) {
    const c = this.canvas;
    const cw = Math.max(1, c.width | 0), ch = Math.max(1, c.height | 0);
    const drs = clamp(this._drs ?? 1, 0.4, 1);
    const rw = Math.max(1, Math.round(cw * drs)), rh = Math.max(1, Math.round(ch * drs));
    if (!force && rw === this.renderW && rh === this.renderH && cw === this.canvasW && ch === this.canvasH) return;
    this.renderW = rw; this.renderH = rh; this.canvasW = cw; this.canvasH = ch;
    const d = this.device, T = GPUTextureUsage;
    for (const t of [this.hdrTex, this.velTex, this.depthTex]) t?.destroy?.();
    const usage = T.RENDER_ATTACHMENT | T.TEXTURE_BINDING | T.COPY_SRC;
    this.hdrTex = d.createTexture({ label: 'hdr', size: [rw, rh], format: HDR_FORMAT, usage: usage | T.STORAGE_BINDING });
    this.velTex = d.createTexture({ label: 'vel', size: [rw, rh], format: VEL_FORMAT, usage });
    this.depthTex = d.createTexture({ label: 'depth', size: [rw, rh], format: DEPTH_FORMAT, usage: T.RENDER_ATTACHMENT | T.TEXTURE_BINDING });
    this.hdrView = this.hdrTex.createView();
    this.velView = this.velTex.createView();
    this.depthView = this.depthTex.createView();
    this.blitBG = d.createBindGroup({ layout: this.blitLayout, entries: [{ binding: 0, resource: this.hdrView }, { binding: 1, resource: { buffer: this.blitUniform } }] });
    this.post?.resize?.(rw, rh, cw, ch);
    this.prev = null;
  }

  resize() { if (this.ready) this._resize(); }

  // ------------------------------------------------------------ sim input
  _readSim(sim) {
    sim = sim || {};
    const now = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - this._t0;
    const t = num(sim.time ?? sim.t ?? sim.elapsed, now / 1000);
    const dt = clamp(num(sim.dt, this._lastT != null ? t - this._lastT : 1 / 60), 1e-4, 0.1);
    this._lastT = t;
    const P = sim.pilot || sim.player || {};
    const demo = !(P.pos || P.position || P.mat || P.matrix || sim.pos);
    const dp = demo ? demoPose(this.track, t) : null;
    let pos = demo ? dp.pos : vec3Of(P.pos ?? P.position ?? sim.pos, [0, 0, 1465]);
    const quat = demo ? dp.quat : quatOf(P.quat ?? P.q ?? P.orientation ?? P.rotation) || [0, 0, 0, 1];
    const pm = mat16(P.mat ?? P.matrix ?? P.modelMatrix) || mat4FromQuatPos(quat, pos);
    pos = [pm[12], pm[13], pm[14]];
    const vel = demo ? dp.vel : vec3Of(P.vel ?? P.velocity ?? sim.vel, [0, 50, -15]);
    const pilot = {
      pos, mat: pm, vel,
      airspeed: num(P.airspeed ?? sim.airspeed, V3.len(vel)),
      aoa: num(P.aoa ?? sim.aoa, 0.18),
      gLoad: num(P.gLoad ?? P.g ?? sim.gLoad, 1),
      inflation: clamp(num(P.inflation ?? P.membraneInflation ?? sim.inflation, 1), 0, 1),
      canopy: clamp(num(P.canopyDeploy ?? sim.canopyDeploy ?? sim.canopy, demo ? dp.canopy : 0), 0, 1),
      soil: clamp(num(sim.crashSoil ?? P.soil, 0), 0, 1),
      flare: clamp(num(P.flare ?? sim.flare, 0), 0, 1),
      bones: P.bonesDQ ?? P.boneDQ ?? P.dq ?? P.boneMats ?? P.skinMats ?? P.bones ?? null,
      cage: P.cageOffsets ?? sim.cageOffsets ?? null,
    };
    const Rv = sim.rival || sim.soren || null;
    let rival = null;
    if (Rv ? Rv.visible !== false : demo) {
      const rd = Rv && (Rv.pos || Rv.position || Rv.mat) ? null : demoPose(this.track, t, 14, 6);
      const rq = rd ? rd.quat : quatOf(Rv.quat ?? Rv.q ?? Rv.orientation) || [0, 0, 0, 1];
      const rm = mat16(Rv?.mat ?? Rv?.matrix) || mat4FromQuatPos(rq, rd ? rd.pos : vec3Of(Rv.pos ?? Rv.position, pos));
      const rvel = rd ? rd.vel : vec3Of(Rv.vel ?? Rv.velocity, vel);
      rival = {
        pos: [rm[12], rm[13], rm[14]], mat: rm, vel: rvel,
        airspeed: num(Rv?.airspeed, V3.len(rvel)), aoa: num(Rv?.aoa, 0.2), gLoad: num(Rv?.gLoad, 1),
        inflation: clamp(num(Rv?.inflation, 1), 0, 1), canopy: clamp(num(Rv?.canopyDeploy, rd ? rd.canopy : 0), 0, 1),
        soil: clamp(num(Rv?.soil, 0), 0, 1), flare: 0, bones: Rv?.bonesDQ ?? Rv?.boneMats ?? Rv?.bones ?? null, cage: null,
      };
      if (V3.len(V3.sub(rival.pos, pos)) > 2500) rival = null;
    }
    // camera
    const C = sim.camera || sim.cam || {};
    let camPos = vec3Of(C.pos ?? C.position ?? C.eye, null);
    let fwd = vec3Of(C.fwd ?? C.forward ?? C.dir ?? C.direction, null);
    if (!fwd && C.target && camPos) fwd = V3.sub(vec3Of(C.target), camPos);
    if (!camPos || !fwd) {
      const h = V3.norm([vel[0], vel[1], 0], [0, 1, 0]);
      camPos = V3.add(V3.sub(pos, V3.scale(h, 7)), [0, 0, 2.2]);
      fwd = V3.sub(V3.add(pos, V3.scale(h, 20)), camPos);
    }
    fwd = V3.norm(fwd, [0, 1, 0]);
    const upHint = vec3Of(C.up, [0, 0, 1]);
    let fovY = num(C.fovY, num(C.fov, 1.05));
    if (C.fovDeg) fovY = (C.fovDeg * Math.PI) / 180;
    else if (fovY > 3.2) fovY = (fovY * Math.PI) / 180;
    this._drs = num(sim.drs, 1);
    return {
      t, dt, pilot, rival, cam: { pos: camPos, fwd, up: upHint, fovY },
      wallProx: num(sim.wallProx ?? P.wallProx, 99), debugMode: num(sim.debugMode, 0),
      exposure: sim.exposure, exposureGain: sim.exposureGain, lighting: sim.lighting || null,
      sunVisible: clamp(num(sim.sunVisible, 1), 0, 1), rush: sim.rush || null, shutter: num(sim.shutterScale, 0.5),
      toneMapWhite: num(sim.toneMapWhite, 11.2), bloomMix: num(sim.bloomMix, 0.04), lensWetness: num(sim.lensWetness, 0),
      camMode: num(sim.camMode, 0), exposureCut: num(sim.exposureCut, 0),
      gates: sim.gates || null,
    };
  }

  // ------------------------------------------------------------ frame uniform
  _updateFrame(s, fx) {
    const f = this.frame, O = F_OFF;
    f.fill(0);
    const W = this.renderW, H = this.renderH;
    const fwd = s.cam.fwd;
    let right = V3.cross(fwd, s.cam.up);
    right = V3.len(right) < 1e-4 ? [1, 0, 0] : V3.norm(right);
    const up = V3.cross(right, fwd);
    const view = viewMatrix(s.cam.pos, right, up, fwd);
    const proj = perspRevZ(s.cam.fovY, W / H, Z_NEAR, Z_FAR);
    const vpNJ = mat4Mul(proj, view);
    const hi = (this.frameIndex % 16) + 1;
    const jx = halton(hi, 2) - 0.5, jy = halton(hi, 3) - 0.5;
    const J = mat4Ident();
    J[12] = (2 * jx) / W; J[13] = (-2 * jy) / H;
    const vp = mat4Mul(J, vpNJ);
    const prev = this.prev;
    this.vpNoJitter = vpNJ;
    f.set(vp, O.vp);
    f.set(vpNJ, O.vpNoJitter);
    f.set(prev ? prev.vp : vpNJ, O.vpPrev);

    // sun + cascades
    const L = V3.norm(this.track.sunDir);
    const pp = s.pilot.pos;
    this.nearVP = lightOrtho(V3.add(pp, V3.scale(fwd, 26)), L, 55, 55, 650, SH_NEAR, SH_NEAR);
    this._renderWide = this._wideDirty || !this._wideVP || this.frameIndex % 2 === 0;
    if (this._renderWide) this._wideVP = lightOrtho(V3.add(pp, V3.scale(fwd, 300)), L, 620, 620, 2600, SH_WIDE, SH_WIDE);
    const canopyBig = s.pilot.canopy > 0.001;
    const pHalf = canopyBig ? 8 : 3.8;
    const pCenter = canopyBig ? xformPoint(s.pilot.mat, [0, 0, 3.2]) : pp;
    this.pilotVP = lightOrtho(pCenter, L, pHalf, pHalf / 2, 160, SH_PILOT_W, SH_PILOT_H);
    f.set(this.nearVP, O.sunNearVP);
    f.set(this._wideVP, O.sunWideVP);
    f.set(this.pilotVP, O.sunPilotVP);
    f.set(s.pilot.mat, O.pilotMat);
    f.set(prev ? prev.pilotMat : s.pilot.mat, O.pilotMatPrev);
    f.set(s.rival ? s.rival.mat : s.pilot.mat, O.rivalMat);

    // camera / exposure
    const tanH = Math.tan(s.cam.fovY / 2);
    const sunE = this.runCfg.sunE;
    const pl = this.probes.sample(pp[0], pp[1], pp[2]);
    let meanL = 0;
    for (let d = 0; d < 6; d++) meanL += luma([pl[d * 3], pl[d * 3 + 1], pl[d * 3 + 2]]) / 6;
    const userGain = num(s.exposureGain, 1);
    const target = (0.28 * userGain) / Math.max(0.6 * meanL + 0.4 * (luma(sunE) * 0.25) / Math.PI, 1e-3);
    if (typeof s.exposure === 'number') this.exposure = s.exposure;
    else this.exposure += (target - this.exposure) * (1 - Math.exp(-s.dt * 1.5));
    // PostPipeline runs its own 35-zone GPU auto-exposure and reads F.camPos.w as user exposureGain (1.0 = neutral).
    // Passing this.exposure (~0.34) when this.post != null previously caused a -1.55 EV double-exposure darkening bug!
    const postGain = typeof s.exposure === 'number'
      ? clamp(s.exposure / Math.max(target / Math.max(userGain, 0.05), 1e-3), 0.1, 16)
      : userGain;
    f.set([...s.cam.pos, this.post ? postGain : this.exposure], O.camPos);
    f.set([...(prev ? prev.camPos : s.cam.pos), s.dt], O.camPosPrev);
    f.set([...right, (2 * tanH) / H], O.camRight);
    f.set([...up, this._drs ?? 1], O.camUp);
    f.set([...fwd, tanH], O.camFwd);
    f.set([...L, s.sunVisible], O.sunDir);
    f.set([sunE[0], sunE[1], sunE[2], s.pilot.soil], O.sunE);
    f.set([W, H, 1 / W, 1 / H], O.res);
    f.set([s.t, s.dt, s.shutter, this.frameIndex], O.time);
    f.set([s.toneMapWhite, s.bloomMix, jx, jy], O.jitterEx);
    const spN = clamp((s.pilot.airspeed - 28) / 38, 0, 1.15);
    const proxRush = 1 - smooth(5.0, 24.0, s.wallProx);
    const rush = s.rush || fx?.rush || {};
    f.set([
      num(rush.edgeBlurBoost, spN * (0.92 + 0.52 * proxRush)),
      num(rush.innerRad, 0.28 - 0.05 * proxRush),
      num(rush.outerRad, 0.92),
      num(rush.globalSpeedBlur, spN * (0.56 + 0.26 * proxRush)),
    ], O.rush);
    const cd = this.runCfg.cloudDeck || { zBase: 1950, zTop: 2150, density: 0.08 };
    f.set([cd.zBase, cd.zTop, cd.density, num(fx?.lensWetness, s.lensWetness)], O.weather);
    f.set([s.pilot.airspeed, s.pilot.aoa, s.pilot.gLoad, s.pilot.inflation], O.flight);
    f.set([s.debugMode, 0, s.pilot.canopy, s.wallProx], O.whoDebug);
    f.set([0.018, 0.22, 0, 0.35], O.shadowP);

    // dual-height 6-dir probes (trilinear grid samples at z -/+ 2.5 m)
    const probeBlock = (p, off) => {
      const lo = Float32Array.from(this.probes.sample(p[0], p[1], p[2] - 2.5));
      const hiP = Float32Array.from(this.probes.sample(p[0], p[1], p[2] + 2.5));
      let ml = 0;
      for (let d = 0; d < 6; d++) {
        f.set([lo[d * 3], lo[d * 3 + 1], lo[d * 3 + 2]], off + d * 4);
        f.set([hiP[d * 3], hiP[d * 3 + 1], hiP[d * 3 + 2]], off + 24 + d * 4);
        ml += luma([lo[d * 3] + hiP[d * 3], lo[d * 3 + 1] + hiP[d * 3 + 1], lo[d * 3 + 2] + hiP[d * 3 + 2]]) / 12;
      }
      f[off + 3] = p[2] - 2.5;
      f[off + 7] = 1 / 5;
      f[off + 15] = ml;
      // dominant soft-light direction
      const axes = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
      let v = [0, 0, 0], sum = 0;
      for (let d = 0; d < 6; d++) { const l = luma([lo[d * 3], lo[d * 3 + 1], lo[d * 3 + 2]]); v = V3.add(v, V3.scale(axes[d], l)); sum += l; }
      const vl = V3.len(v);
      return [...V3.norm(v, [0, 0, 1]), sum > 0 ? vl / sum : 0];
    };
    f.set(probeBlock(pp, O.probesPilot), O.keyLight);
    f.set(probeBlock(s.rival ? s.rival.pos : pp, O.probesRival), O.keyLight + 4);

    // 14 capsules from the skinned joints (world space)
    const inst = this.pilots[0];
    dqInto(s.pilot.bones, inst.dq);
    const bj = this.pilotMesh.bindJoints;
    const jw = [];
    for (let j = 0; j < N_BONES; j++) jw.push(xformPoint(s.pilot.mat, dqXform(inst.dq, j * 8, [bj[j * 3], bj[j * 3 + 1], bj[j * 3 + 2]])));
    CAPSULES.forEach(([a, b, r], i) => {
      const A = jw[a], B = jw[b], ab = V3.sub(B, A);
      f.set([A[0], A[1], A[2], r], O.capsules + i * 8);
      f.set([B[0], B[1], B[2], V3.dot(ab, ab)], O.capsules + i * 8 + 4);
    });

    // lens drops
    const ld = fx?.lensDrops;
    if (ld && ld.length) f.set(Array.prototype.slice.call(ld, 0, 32), O.lensDrops);

    // waterfalls, arch, rival velocity
    this.track.waterfalls.slice(0, 2).forEach((wf, i) => {
      const sp = this.track.spineAt(wf.s);
      const x = sp.x + wf.uOffset * sp.rx, y = sp.y + wf.uOffset * sp.ry;
      f.set([x, y, wf.zTop, wf.radius], O.waterfalls + i * 8);
      f.set([x, y, wf.zBot, 1.0], O.waterfalls + i * 8 + 4);
    });
    const ar = this.track.arch, spA = this.track.spineAt(ar.s);
    f.set([spA.x, spA.y, spA.zFloor + ar.zOffsetAboveFloor, ar.spanHalfU], O.archInfo);
    if (s.rival) {
      const pr = prev && prev.rivalPos ? prev.rivalPos : s.rival.pos;
      f.set([...V3.sub(s.rival.pos, pr), s.rival.airspeed], O.rivalVel);
    }
    f.set([Z_NEAR, Z_FAR, 1, this.skyRGBM || 0], O.reserved);
    f.set([1, 1, num(fx?.seaGust, 0), BIRD_COUNT], O.reserved + 4);
    const lgt = s.lighting;
    f.set(lgt ? [num(lgt.dayMix, 0.88), num(lgt.giLift, 1.12), num(s.exposureGain, 1), 1] : [0.88, 1.12, 1, 1], O.reserved + 8);
    const cutFlag = (s.exposureCut > 0.5 || !prev || (this.post?.consumeCutFlag?.() ?? 0) > 0) ? 1 : 0;
    const isHelmet = Math.round(num(s.camMode, 0)) === 1 ? 1 : 0;
    f.set([cutFlag, isHelmet, clamp(s.pilot.airspeed / 65, 0, 1.5), Math.atan2(right[2], up[2])], O.reserved + 12);
  }

  _updateSkin(inst, pose, t) {
    const u = inst.skinData, m = this.pilotMesh;
    u[0] = m.vertexCount; u[1] = t; u[2] = pose.airspeed; u[3] = pose.aoa;
    u[4] = pose.inflation; u[5] = pose.canopy; u[6] = pose.soil; u[7] = pose.gLoad;
    u[8] = pose.inflation; u[9] = clamp(Math.abs(pose.aoa) / 0.5, 0, 1.5); u[10] = clamp((pose.gLoad - 1) / 3, 0, 1.5); u[11] = pose.flare;
    let cageN = 0;
    if (pose.cage && m.cageCount > 0) {
      const src = pose.cage, stride = src.length >= m.cageCount * 4 ? 4 : 3;
      cageN = Math.min(m.cageCount, Math.floor(src.length / stride));
      for (let i = 0; i < cageN; i++) inst.cageData.set([src[i * stride], src[i * stride + 1], src[i * stride + 2], 0], i * 4);
      this.device.queue.writeBuffer(inst.cage, 0, inst.cageData);
    }
    u[12] = cageN; u[13] = 1; u[14] = inst.prevValid ? 1 : 0; u[15] = inst.seed;
    u[16] = m.anchor[0]; u[17] = m.anchor[1]; u[18] = m.anchor[2]; u[19] = 0;
    if (inst.isRival) dqInto(pose.bones, inst.dq);
    u.set(inst.dq, 20);
    this.device.queue.writeBuffer(inst.skinU, 0, u);
    inst.pdData.set([inst.isRival, pose.canopy, pose.soil, 1, inst.isRival ? pose.inflation : -1, 0, 0, 0]);
    this.device.queue.writeBuffer(inst.pdU, 0, inst.pdData);
  }

  // ------------------------------------------------------------ timestamps
  _tsWrites(name) {
    if (!this.querySet) return {};
    const i = this._ts.names.length;
    if (i >= TS_MAX) return {};
    this._ts.names.push(name);
    return { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } };
  }
  _tsResolve(enc) {
    if (!this.querySet || !this._ts.names.length) return null;
    const n = this._ts.names.length;
    enc.resolveQuerySet(this.querySet, 0, 2 * n, this.tsResolve, 0);
    const rb = this._ts.free.pop();
    if (!rb) return null;
    enc.copyBufferToBuffer(this.tsResolve, 0, rb, 0, n * 16);
    return { rb, names: this._ts.names.slice() };
  }
  _tsRead(job) {
    if (!job) return;
    job.rb.mapAsync(GPUMapMode.READ).then(() => {
      const q = new BigInt64Array(job.rb.getMappedRange().slice(0));
      job.rb.unmap();
      const out = {};
      let total = 0;
      job.names.forEach((nm, i) => { const ms = Number(q[2 * i + 1] - q[2 * i]) / 1e6; if (ms >= 0 && ms < 1000) { out[nm] = ms; total += ms; } });
      out.total = total;
      this.timings = out;
      this._ts.free.push(job.rb);
    }).catch(() => this._ts.free.push(job.rb));
  }
  getPassTimings() { return { ...this.timings }; }

  // ------------------------------------------------------------ draw helpers
  _drawPilot(pass, inst) {
    pass.setBindGroup(1, inst.pdBG);
    pass.setBindGroup(2, this.g2PilotBG);
    pass.setVertexBuffer(0, inst.pos);
    pass.setVertexBuffer(1, inst.nrm);
    pass.setVertexBuffer(2, inst.prt);
    pass.setVertexBuffer(3, this.pilotRest);
    pass.setVertexBuffer(4, this.pilotPrtBasis);
    pass.setVertexBuffer(5, this.pilotWrinkleFrame);
    pass.setIndexBuffer(this.pilotIB, 'uint32');
    pass.drawIndexed(this.pilotIndexCount);
  }
  _drawWorld(pass, see, opts) {
    const r = see ? this.worldSheet.visible(see, opts) : this.worldSheet.all();
    for (let k = 0; k < r.count; k++) pass.drawIndexed(r.data[2 * k + 1], 1, r.data[2 * k]);
    return r.count;
  }
  _drawV2Category(pass, groups, see, camS, { shadow = false, shadowDist = 950, forceLod1 = false } = {}) {
    if (!groups || !groups.length || !this.v2.protoVB || !this.v2.instVB) return 0;
    pass.setVertexBuffer(0, this.v2.protoVB);
    pass.setVertexBuffer(1, this.v2.instVB);
    pass.setIndexBuffer(this.v2.protoIB, 'uint32');
    const slices = this._v2Slices;
    let draws = 0;
    for (let i = 0; i < groups.length; i++) {
      const g = groups[i];
      if (shadow && !g.castShadow) continue;
      const back = shadow ? Math.min(Math.max(g.backDist, shadowDist * 0.55), shadowDist) : g.backDist;
      const far = shadow ? Math.min(g.cullDist, shadowDist) : g.cullDist;
      const hasLod1 = !!g.proto.lod1;
      const n = g.bins.slices(see, camS, back, far, forceLod1 ? 0 : g.lodDist, hasLod1, slices);
      for (let k = 0; k < n; k++) {
        const lod = (slices[k * 3] === 1 && hasLod1) ? g.proto.lod1 : g.proto.lod0;
        pass.drawIndexed(lod.indexCount, slices[k * 3 + 2], lod.firstIndex, lod.baseVertex, slices[k * 3 + 1]);
        draws++;
      }
    }
    return draws;
  }
  _shadowPass(enc, view, name) {
    return enc.beginRenderPass({ label: name, colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' }, ...this._tsWrites(name) });
  }

  // ------------------------------------------------------------ frame
  renderFrame(simState = {}, fxData = null) {
    if (!this.ready) return;
    const d = this.device;
    if (this._pendingRun) { const r = this._pendingRun; this._pendingRun = null; this.setRunAssets(r); }
    const s = this._readSim(simState);
    this._resize();
    this._updateFrame(s, fxData);
    d.queue.writeBuffer(this.frameBuffer, 0, this.frame);
    const pl = this.pilots[0], rv = this.pilots[1];
    this._updateSkin(pl, s.pilot, s.t);
    rv.visible = !!s.rival;
    if (rv.visible) this._updateSkin(rv, s.rival, s.t);
    else rv.prevValid = false;
    if (fxData && this.post?.uploadParticles) this.post.uploadParticles(fxData);
    this._gateOpaqueCount = 0;
    this._gateTransFirst = 0;
    this._gateTransCount = 0;
    if (s.gates && s.gates.data && s.gates.total > 0 && this.gateVB) {
      const tot = Math.min(s.gates.total | 0, GATE_MAX_INST);
      const opq = Math.min(s.gates.opaqueCount | 0, tot);
      const trn = Math.max(0, Math.min(s.gates.transCount | 0, tot - opq));
      d.queue.writeBuffer(this.gateVB, 0, s.gates.data.subarray(0, tot * GATE_STRIDE_FLOATS));
      this._gateOpaqueCount = opq;
      this._gateTransFirst = opq;
      this._gateTransCount = trn;
    }

    this._ts.names = [];
    const enc = d.createCommandEncoder({ label: 'wc-frame' });
    // 1) compute skinning + normals
    {
      const pass = enc.beginComputePass({ label: 'skin', ...this._tsWrites('skin') });
      const groups = Math.ceil(this.pilotMesh.vertexCount / 64);
      for (const inst of [pl, rv]) {
        if (!inst.visible) continue;
        pass.setPipeline(this.pipes.csSkin); pass.setBindGroup(0, inst.bgA); pass.dispatchWorkgroups(groups);
        pass.setPipeline(this.pipes.csNorm); pass.setBindGroup(0, inst.bgB); pass.dispatchWorkgroups(groups);
      }
      pass.end();
    }
    const camS = this.track.projectSU(s.cam.pos[0], s.cam.pos[1]).s;
    const pilotS = this.track.projectSU(s.pilot.pos[0], s.pilot.pos[1]).s;
    const v2Cat = this.v2.byCategory;
    const hasV2 = !!(this.v2.protoVB && this.v2.instVB && this.v2.groups.length);

    // 2) shadows
    {
      let pass = this._shadowPass(enc, this.views.shPilot, 'shPilot');
      pass.setPipeline(this.pipes.pilotShadow);
      pass.setBindGroup(0, this.g0Shadow);
      this._drawPilot(pass, pl);
      pass.end();

      const nearSee = this.see.fromMatrix(this.nearVP, { reverseZ: false, near: true, far: true });
      pass = this._shadowPass(enc, this.views.shNear, 'shNear');
      pass.setBindGroup(0, this.g0Shadow);
      pass.setBindGroup(1, this.g1WorldBG);
      pass.setPipeline(this.pipes.worldNear);
      pass.setVertexBuffer(0, this.worldVB);
      pass.setIndexBuffer(this.worldIB, 'uint32');
      this._drawWorld(pass, nearSee);
      if (hasV2) {
        pass.setPipeline(this.pipes.instNear);
        this._drawV2Category(pass, v2Cat.cliff, nearSee, pilotS, { shadow: true, shadowDist: 260 });
        this._drawV2Category(pass, v2Cat.rock, nearSee, pilotS, { shadow: true, shadowDist: 180 });
        this._drawV2Category(pass, v2Cat.misc, nearSee, pilotS, { shadow: true, shadowDist: 180 });
        this._drawV2Category(pass, v2Cat.bark, nearSee, pilotS, { shadow: true, shadowDist: 180 });
        if (v2Cat.tree.length) {
          pass.setPipeline(this.pipes.treeShadowNear);
          this._drawV2Category(pass, v2Cat.tree, nearSee, pilotS, { shadow: true, shadowDist: 180 });
        }
      }
      pass.end();

      if (this._renderWide) {
        const wideSee = this.see.fromMatrix(this._wideVP, { reverseZ: false, near: true, far: true });
        pass = this._shadowPass(enc, this.views.shWide, 'shWide');
        pass.setBindGroup(0, this.g0Shadow);
        pass.setBindGroup(1, this.g1WorldBG);
        pass.setPipeline(this.pipes.worldWide);
        pass.setVertexBuffer(0, this.worldVB);
        pass.setIndexBuffer(this.worldIB, 'uint32');
        this._drawWorld(pass, wideSee);
        if (hasV2) {
          pass.setPipeline(this.pipes.instWide);
          this._drawV2Category(pass, v2Cat.cliff, wideSee, pilotS, { shadow: true, shadowDist: 1100, forceLod1: true });
          this._drawV2Category(pass, v2Cat.rock, wideSee, pilotS, { shadow: true, shadowDist: 750, forceLod1: true });
          this._drawV2Category(pass, v2Cat.misc, wideSee, pilotS, { shadow: true, shadowDist: 750, forceLod1: true });
          this._drawV2Category(pass, v2Cat.bark, wideSee, pilotS, { shadow: true, shadowDist: 700, forceLod1: true });
          if (v2Cat.tree.length) {
            pass.setPipeline(this.pipes.treeShadowWide);
            this._drawV2Category(pass, v2Cat.tree, wideSee, pilotS, { shadow: true, shadowDist: 700, forceLod1: true });
          }
        }
        pass.end();
        this._wideDirty = false;
      }
    }
    // 3) HDR scene + velocity + depth (reverse-Z)
    {
      const mainSee = this.see.fromMatrix(this.vpNoJitter, { reverseZ: true, near: true });
      const pass = enc.beginRenderPass({
        label: 'scene',
        colorAttachments: [
          { view: this.hdrView, clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' },
          { view: this.velView, clearValue: [0, 0, VEL_TAG.WORLD, 0], loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: { view: this.depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        ...this._tsWrites('scene'),
      });
      pass.setBindGroup(0, this.g0Scene);
      pass.setPipeline(this.pipes.pilot);
      this._drawPilot(pass, pl);
      if (rv.visible) this._drawPilot(pass, rv);

      // Bind @group(1) once for all 6 world layers
      pass.setBindGroup(1, this.g1WorldBG);
      // Layer 1: Base corridor terrain
      pass.setPipeline(this.pipes.terrain);
      pass.setVertexBuffer(0, this.worldVB);
      pass.setIndexBuffer(this.worldIB, 'uint32');
      this._drawWorld(pass, mainSee);

      if (hasV2) {
        // Layer 2: Instanced 3D photogrammetry cliff overhangs
        if (v2Cat.cliff.length) {
          pass.setPipeline(this.pipes.cliff);
          this._drawV2Category(pass, v2Cat.cliff, mainSee, camS);
        }
        // Layer 3: Instanced 3D scanned boulders & human-scale props / windsock
        if (v2Cat.rock.length) {
          pass.setPipeline(this.pipes.rock);
          this._drawV2Category(pass, v2Cat.rock, mainSee, camS);
        }
        if (v2Cat.misc.length) {
          pass.setPipeline(this.pipes.misc);
          this._drawV2Category(pass, v2Cat.misc, mainSee, camS);
        }
        // Layer 4: Opaque bark-only + two-pass foliage cutout prepass (treeZ) -> color (tree)
        if (v2Cat.bark.length) {
          pass.setPipeline(this.pipes.bark);
          this._drawV2Category(pass, v2Cat.bark, mainSee, camS);
        }
        if (v2Cat.tree.length) {
          pass.setPipeline(this.pipes.treeZ);
          this._drawV2Category(pass, v2Cat.tree, mainSee, camS);
          pass.setPipeline(this.pipes.tree);
          this._drawV2Category(pass, v2Cat.tree, mainSee, camS);
        }
        // Layer 5: 42,000+ instanced 3D wind-bent alpine grass tufts
        if (v2Cat.leaf.length) {
          pass.setPipeline(this.pipes.leaf);
          this._drawV2Category(pass, v2Cat.leaf, mainSee, camS);
        }
      }

      if (this._gateOpaqueCount > 0 && this.pipes.gateOpaque) {
        pass.setPipeline(this.pipes.gateOpaque);
        pass.setVertexBuffer(0, this.gateVB);
        pass.draw(GATE_VERTS, this._gateOpaqueCount, 0, 0);
      }
      pass.setPipeline(this.pipes.bird);
      pass.draw(BIRD_VERTS, BIRD_COUNT);
      pass.setPipeline(this.pipes.sea);
      pass.draw(6);
      pass.setPipeline(this.pipes.sky);
      pass.draw(3);
      pass.end();
    }
    // 4) volumetrics + AO (post)
    this.post?.recordVolAndAO?.(enc, this.frameBuffer, this.views.shWide, this.samplers.shadow, this.depthView, this.velView, this.hdrView);
    // 5) transparent: waterfalls + Layer 6 cross-canyon warning steel cables
    {
      const pass = enc.beginRenderPass({
        label: 'transparent',
        colorAttachments: [
          { view: this.hdrView, loadOp: 'load', storeOp: 'store' },
          { view: this.velView, loadOp: 'load', storeOp: 'store' },
        ],
        depthStencilAttachment: { view: this.depthView, depthLoadOp: 'load', depthStoreOp: 'store' },
        ...this._tsWrites('transparent'),
      });
      pass.setBindGroup(0, this.g0Scene);
      pass.setBindGroup(1, this.g1WorldBG);
      pass.setPipeline(this.pipes.waterfall);
      pass.draw(WF_VERTS, 6);
      if (this._gateTransCount > 0 && this.pipes.gateTrans) {
        pass.setPipeline(this.pipes.gateTrans);
        pass.setVertexBuffer(0, this.gateVB);
        pass.draw(GATE_VERTS, this._gateTransCount, 0, this._gateTransFirst);
      }
      if (this.v2.wireVB && this.v2.wireIB && this.v2.wireIndexCount > 0) {
        pass.setPipeline(this.pipes.wire);
        pass.setVertexBuffer(0, this.v2.wireVB);
        pass.setIndexBuffer(this.v2.wireIB, 'uint32');
        pass.drawIndexed(this.v2.wireIndexCount);
      }
      pass.end();
    }
    // 6) post / present
    const swapView = this.context.getCurrentTexture().createView();
    if (this.post?.recordPost) {
      this.post.recordPost(enc, this.frameBuffer, this.hdrView, this.velView, this.depthView, swapView, this.frameIndex);
    } else {
      d.queue.writeBuffer(this.blitUniform, 0, new Float32Array([this.exposure, s.toneMapWhite, this.canvasW, this.canvasH]));
      const pass = enc.beginRenderPass({ label: 'blit', colorAttachments: [{ view: swapView, clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' }], ...this._tsWrites('blit') });
      pass.setPipeline(this.pipes.blit);
      pass.setBindGroup(0, this.blitBG);
      pass.draw(3);
      pass.end();
    }
    const job = this._tsResolve(enc);
    d.queue.submit([enc.finish()]);
    this._tsRead(job);

    pl.prevValid = true;
    if (rv.visible) rv.prevValid = true;
    this.prev = { vp: this.vpNoJitter, camPos: s.cam.pos, pilotMat: s.pilot.mat, rivalPos: s.rival ? s.rival.pos : null };
    this.frameIndex++;
  }

  destroy() {
    this.ready = false;
    const all = [this.frameBuffer, this.gateVB, this.shPilot, this.shNear, this.shWide, this.shDummy, this.skyTex, this.groundAlb, this.groundNrm, this.blueNoise,
      this.hdrTex, this.velTex, this.depthTex, this.worldVB, this.worldIB, this.pilotRest, this.pilotPrtBasis, this.pilotWrinkleFrame, this.pilotSkinMap, this.pilotCageMap, this.pilotPsd,
      this.pilotAdjOff, this.pilotAdj, this.pilotIB, this.blitUniform, this.tsResolve, ...(this._ts.free || [])];
    for (const p of this.pilots || []) all.push(p.pos, p.prt, p.nrm, p.cage, p.skinU, p.pdU);
    if (this.v2) {
      all.push(this.v2.protoVB, this.v2.protoIB, this.v2.instVB, this.v2.wireVB, this.v2.wireIB);
      for (const entry of Object.values(this.v2.tex || {})) if (entry?.owned) all.push(entry.tex);
    }
    for (const r of all) r?.destroy?.();
    this.querySet?.destroy?.();
  }
}

export default WingRenderer;
