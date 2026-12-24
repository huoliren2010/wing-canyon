// =============================================================================
// Wing Canyon — skin.wgsl   [owner: feat/v3-world-pilot-shaders]
// Stand-alone compute module (NOT prefixed with common.wgsl).
//
//  csSkin : rest pose (+partId) + KP=4 aerodynamic PSD shapes + 4-node cage
//           membrane offsets -> dual-quaternion skinning (22 bones, antipodal
//           fix + orthogonalized dual part) -> 240 Hz / 31 Hz trailing-edge
//           ripstop flutter.
//           posOut[i] = (pilot-local position, soil), prtOut[i] = (previous
//           frame local position, partId) for per-vertex motion vectors.
//  csNorm : area-weighted smooth normals + scale-invariant fold-valley
//           concavity (.w > 0 = concave valley) from CSR adjacency
//           (adjOff[i]..adjOff[i+1] holds (a, b) index PAIRS of the triangles
//           (i, a, b) around vertex i).
//
// Two pipeline layouts (each <= 8 storage buffers):
//   csSkin : bindings 0..7       csNorm : bindings 0, 9..12
// Buffer formats (N = vertex count, KP = 4):
//   rest[N]        xyz bind-pose (pilot local, +Y head, +X right, +Z back), w partId
//   skinMap[2N]    [2i] = 4 weights, [2i+1] = 4 bone indices (as float)
//   cageMap[2N]    [2i] = 4 cage-node indices (as float), [2i+1] = 4 weights
//   psd[KP*N]      [k*N+i].xyz = delta of shape k; [i].w = trailing-edge
//                  weight, [N+i].w = span coordinate (flutter phase)
//   PSD shapes: 0 inflation, 1 high-AoA billow, 2 g-load flattening, 3 flare
// =============================================================================

struct SkinU {
  info: vec4f,     // x vertCount, y time (s), z airspeed (m/s), w aoa (rad)
  info2: vec4f,    // x membraneInflation, y canopyDeploy, z crashSoil, w gLoad
  psdW: vec4f,     // weights of the 4 PSD shapes
  cfg: vec4f,      // x cageNodeCount, y flutterGain, z prevValid (0/1), w seed
  anchor: vec4f,   // xyz canopy deploy anchor (bind space)
  dq: array<vec4f, 44>,  // 22 bones x (real quat xyzw, dual quat xyzw)
};

@group(0) @binding(0) var<uniform> U: SkinU;
@group(0) @binding(1) var<storage, read> rest: array<vec4f>;
@group(0) @binding(2) var<storage, read> skinMap: array<vec4f>;
@group(0) @binding(3) var<storage, read> cageMap: array<vec4f>;
@group(0) @binding(4) var<storage, read> psd: array<vec4f>;
@group(0) @binding(5) var<storage, read> cageOffsets: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> prtOut: array<vec4f>;
@group(0) @binding(9) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> nrmOut: array<vec4f>;
@group(0) @binding(11) var<storage, read> adjOff: array<u32>;
@group(0) @binding(12) var<storage, read> adj: array<u32>;

fn qrot(q: vec4f, v: vec3f) -> vec3f {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn hash11(x: f32) -> f32 {
  return fract(sin(x * 12.9898 + 4.1414) * 43758.5453);
}
fn boneIdx(f: f32) -> u32 {
  return min(u32(max(f, 0.0) + 0.5), 21u);
}
fn wcClamp01(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }

@compute @workgroup_size(64)
fn csSkin(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let n = u32(U.info.x);
  if (i >= n) { return; }
  let r = rest[i];
  let part = r.w;
  var p = r.xyz;

  // --- pose-space deformation (KP = 4 aerodynamic shapes)
  for (var k = 0u; k < 4u; k++) {
    let w = U.psdW[k];
    if (abs(w) > 1e-4) {
      p += psd[k * n + i].xyz * w;
    }
  }
  let te = psd[i].w;          // trailing-edge weight
  let spanC = psd[n + i].w;   // span coordinate

  // --- cage membrane offsets (4 nearest cage nodes)
  let cc = u32(U.cfg.x);
  if (cc > 0u) {
    let ci = cageMap[2u * i];
    let cw = cageMap[2u * i + 1u];
    for (var k = 0u; k < 4u; k++) {
      let idx = u32(max(ci[k], 0.0) + 0.5);
      if (cw[k] > 0.0 && idx < cc) {
        p += cageOffsets[idx].xyz * cw[k];
      }
    }
  }

  // --- canopy deployment: inflate out of the container toward full planform
  if (part > 6.5) {
    let d = wcClamp01(U.info2.y);
    let s1 = smoothstep(0.0, 0.55, d);
    let s2 = smoothstep(0.25, 1.0, d);
    let a = U.anchor.xyz;
    var q = p - a;
    q = vec3f(q.x * mix(0.06, 1.0, s2), q.y * mix(0.12, 1.0, s1), q.z * mix(0.04, 1.0, s1));
    q.z += sin(U.info.y * 3.1 + q.x * 0.9) * 0.06 * s1 * (1.0 - s2);
    p = a + q;
  }

  // --- dual-quaternion skinning with antipodal hemisphere fix + dual orthogonalization
  let sw = skinMap[2u * i];
  let sj = skinMap[2u * i + 1u];
  let r0 = U.dq[2u * boneIdx(sj.x)];
  var bR = vec4f(0.0);
  var bD = vec4f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let w = sw[k];
    if (w <= 0.0) { continue; }
    let j = boneIdx(sj[k]);
    let qr = U.dq[2u * j];
    let qd = U.dq[2u * j + 1u];
    let ws = select(w, -w, dot(qr, r0) < 0.0);
    bR += qr * ws;
    bD += qd * ws;
  }
  let ln = length(bR);
  if (ln < 1e-6) {
    bR = vec4f(0.0, 0.0, 0.0, 1.0);
    bD = vec4f(0.0);
  } else {
    let inv = 1.0 / ln;
    bR *= inv;
    bD *= inv;
    bD -= bR * dot(bR, bD);
  }
  let tr = 2.0 * (bR.w * bD.xyz - bD.w * bR.xyz + cross(bR.xyz, bD.xyz));
  var sp = qrot(bR, p) + tr;

  // --- trailing-edge ripstop flutter (wing cells + canopy)
  let isWing = part > 0.5 && part < 2.5;
  let isCanopy = part > 6.5;
  if (te > 0.001 && (isWing || isCanopy)) {
    let air = U.info.z;
    let q = clamp(air / 60.0, 0.0, 1.6);
    var amp = te * U.cfg.y * 0.0032 * q * q * (0.6 + 2.2 * abs(U.info.w)) * mix(1.0, 0.35, U.info2.x * 0.5);
    if (isCanopy) { amp = te * U.cfg.y * 0.012 * smoothstep(0.6, 1.0, U.info2.y) * clamp(air / 25.0, 0.0, 1.2); }
    let t = U.info.y;
    let ph = spanC * 37.0 + U.cfg.w;
    let w240 = sin(t * 1507.9645 - ph * 2.0);                 // 240 Hz travelling ripple
    let w31 = sin(t * 194.779 - ph * 0.6 + 1.3);              // 31 Hz panel mode
    let jit = hash11(f32(i) + floor(t * 240.0)) - 0.5;        // ripstop micro-buzz
    let up = qrot(bR, vec3f(0.0, 0.0, 1.0));
    sp += up * amp * (0.55 * w240 + 0.4 * w31 + 0.15 * jit);
  }

  // --- crash soil mask (belly / front-facing parts collect more)
  let nz = hash11(dot(floor(r.xyz * 23.0), vec3f(1.0, 57.0, 113.0)));
  let soil = wcClamp01(U.info2.z * smoothstep(0.3, 0.85, nz * 0.65 + select(0.0, 0.35, r.z < 0.0)));

  let old = posOut[i];
  prtOut[i] = vec4f(select(sp, old.xyz, U.cfg.z > 0.5), part);
  posOut[i] = vec4f(sp, soil);
}

@compute @workgroup_size(64)
fn csNorm(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let n = u32(U.info.x);
  if (i >= n) { return; }
  let pi = posIn[i].xyz;
  let a0 = adjOff[i];
  let a1 = adjOff[i + 1u];
  var nn = vec3f(0.0);
  var cs = vec3f(0.0);
  var es = 0.0;
  var cnt = 0.0;
  for (var k = a0; k + 1u < a1; k += 2u) {
    let pa = posIn[adj[k]].xyz - pi;
    let pb = posIn[adj[k + 1u]].xyz - pi;
    nn += cross(pa, pb);            // |cross| = 2 x triangle area -> area weighting
    cs += pa + pb;
    es += dot(pa, pa) + dot(pb, pb);
    cnt += 2.0;
  }
  let nl = length(nn);
  let N = select(vec3f(0.0, 0.0, 1.0), nn / max(nl, 1e-20), nl > 1e-14);
  // Scale-invariant concavity: positive in concave fold valleys, negative on convex ridges
  let curv = dot(cs, N) / max(sqrt(es * max(cnt, 1.0)), 1e-7);
  nrmOut[i] = vec4f(N, clamp(curv, -1.0, 1.0));
}
