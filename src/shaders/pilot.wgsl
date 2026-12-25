// =============================================================================
// Wing Canyon (风峡翼装) — pilot.wgsl   [owner: feat/v3-world-pilot-shaders]
// Low-Sun-grade woven garment, anisotropic Gabor/cosine cloth wrinkle tensor,
// PRT bent-normal IBL, 14-capsule limb-on-wing soft occlusion, 12-tap PCSS
// pilot self-shadowing, and sub-millimeter tailoring & equipment shading.
//
// Bind groups:
//   @group(0) 0..10  Frozen global scene bindings (common.wgsl)
//   @group(1) 0      PD: PilotDraw uniform
//   @group(2) 0..2   G2_PILOT_V3_BINDINGS:
//                      0 envPrefilteredT (512x768 6-band RGBM16 HDRI GGX atlas)
//                      1 suitArtAlbArr   (5-layer mipmapped sRGB garment/gear albedo)
//                      2 suitArtNrmArr   (5-layer mipmapped normal.xy + rough.z + cavity.w)
//
// Strict Chrome Dawn / Tint Uniformity:
//   ALL dpdx/dpdy calls are hoisted to the top of fsPilot BEFORE any branch;
//   ZERO discard / early return in fsPilot; textureSampleGrad/Level everywhere.
// =============================================================================

struct PilotDraw {
  info: vec4f,   // x isRival (0/1), y canopyDeployFrac (rival), z soil (rival), w farSunVis
  tint: vec4f,   // x membrane inflation override (<0 = use F.flight.w), yzw reserved
};
@group(1) @binding(0) var<uniform> PD: PilotDraw;

@group(2) @binding(0) var envPrefilteredT: texture_2d<f32>;
@group(2) @binding(1) var suitArtAlbArr: texture_2d_array<f32>;
@group(2) @binding(2) var suitArtNrmArr: texture_2d_array<f32>;

struct PIn {
  @location(0) pos: vec4f,      // skinned local pos.xyz, soil
  @location(1) nrm: vec4f,      // skinned local nrm.xyz, fold concavity
  @location(2) prv: vec4f,      // prev local pos.xyz, partId
  @location(3) rest: vec4f,     // rest local pos.xyz, partId
  @location(4) prt: vec4f,      // bentNormalLocal.xyz, bakedAO
  @location(5) wrinkle: vec4f,  // u, v, squeezeAngle, wrinkleWeight
};

struct POut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) N: vec3f,
  @location(2) T: vec3f,
  @location(3) rest: vec3f,
  @location(4) cur: vec4f,
  @location(5) prv: vec4f,
  @location(6) misc: vec3f,                      // soil, concavity, local normal z
  @location(7) @interpolate(flat) part: f32,
  @location(8) prt: vec4f,                       // bentNormalWorld.xyz, bakedAO
  @location(9) wrinkle: vec4f,                   // u, v, squeezeAngle, wrinkleWeight
  @location(10) oc: vec2f,                       // 14-capsule (skyOcc, keyOcc)
};

struct FO {
  @location(0) color: vec4f,
  @location(1) vel: vec4f,
};

const PILOT_VEL_TAG: f32 = 0.985;

fn wcIsRival() -> bool { return PD.info.x > 0.5; }
fn wcPModel() -> mat4x4f {
  if (PD.info.x > 0.5) { return F.rivalMat; }
  return F.pilotMat;
}
fn wcPModelPrev() -> mat4x4f {
  if (PD.info.x > 0.5) {
    var m = F.rivalMat;
    m[3] = vec4f(m[3].xyz - F.rivalVel.xyz, 1.0);
    return m;
  }
  return F.pilotMatPrev;
}
fn wcCanopyFrac() -> f32 { return select(F.whoDebug.z, PD.info.y, PD.info.x > 0.5); }
fn wcHiddenPart(part: f32) -> bool { return part > 6.5 && wcCanopyFrac() <= 0.001; }

// Which of the 14 pilot capsules belong to this vertex's own limb (so limbs don't self-shadow)
fn wcOwnCapsules(part: u32, r: vec3f) -> u32 {
  let rightSide = r.x >= 0.0;
  switch (part) {
    case 0u: {
      if (abs(r.x) > 0.19 && r.y > 0.14) { return select(0x1030u, 0x10c0u, rightSide); }
      if (r.y < -0.14) { return select(0x2300u, 0x2c00u, rightSide); }
      return 0x3007u;
    }
    case 1u: { return 0u; }      // arm wing receives soft AO from torso + arms
    case 2u: { return 0u; }      // leg wing receives soft AO from thighs + shins
    case 3u, 4u: { return 0x000cu; }
    case 5u: {
      if (r.y < -0.55) { return select(0x0200u, 0x0800u, rightSide); }
      return select(0x0020u, 0x0080u, rightSide);
    }
    case 6u: { return 0x1003u; }
    default: { return 0x3fffu; }
  }
}

@vertex
fn vsPilotShadow(v: PIn) -> @builtin(position) vec4f {
  if (wcHiddenPart(v.rest.w)) { return vec4f(0.0, 0.0, -2.0, 1.0); }
  // Slight inward bias (1.5mm) prevents thin wing self-acne in PCSS
  let p = v.pos.xyz - v.nrm.xyz * 0.0015;
  return F.sunPilotVP * (wcPModel() * vec4f(p, 1.0));
}

@vertex
fn vsPilot(v: PIn) -> POut {
  let M = wcPModel();
  let Mp = wcPModelPrev();
  let wp = M * vec4f(v.pos.xyz, 1.0);
  let pp = Mp * vec4f(v.prv.xyz, 1.0);
  let m3 = mat3x3f(M[0].xyz, M[1].xyz, M[2].xyz);
  let N = normalize(m3 * v.nrm.xyz + vec3f(0.0, 0.0, 1e-6));
  var bn = v.prt.xyz;
  if (dot(bn, bn) < 1e-4) { bn = v.nrm.xyz; }
  let bnW = normalize(m3 * bn + vec3f(0.0, 0.0, 1e-6));
  let partU = u32(v.rest.w + 0.5);

  var o: POut;
  o.pos = F.vp * wp;
  if (wcHiddenPart(v.rest.w) || (!wcIsRival() && F.reserved[3].y > 0.5 && (partU == 3u || partU == 4u))) { o.pos = vec4f(0.0, 0.0, -2.0, 1.0); }
  o.P = wp.xyz;
  o.N = N;
  o.T = normalize(m3 * vec3f(1.0, 0.0, 0.0));
  o.rest = v.rest.xyz;
  o.cur = F.vpNoJitter * wp;
  o.prv = F.vpPrev * pp;
  o.misc = vec3f(v.pos.w, v.nrm.w, v.nrm.z);
  o.part = v.rest.w;
  o.prt = vec4f(bnW, clamp(select(0.86, v.prt.w, v.prt.w > 0.001), 0.12, 1.0));
  o.wrinkle = v.wrinkle;

  // Per-vertex 14-capsule soft occlusion (exact low-sun RIDER vs pattern)
  if (wcIsRival()) {
    o.oc = vec2f(1.0, 1.0);
  } else {
    let viewD = normalize(F.camPos.xyz - wp.xyz);
    if (dot(N, viewD) < -0.35 && partU != 1u && partU != 2u) {
      o.oc = vec2f(0.55, 0.40);
    } else {
      o.oc = wcAmong(wp.xyz, N, wcOwnCapsules(partU, v.rest.xyz));
    }
  }
  return o;
}

// ------------------------------------------------ G2 prefiltered HDRI & mirror helpers
fn wcEnvBandP(d: vec3f, band: f32) -> vec3f {
  if (textureDimensions(envPrefilteredT).y < 6u) {
    let r = select(clamp((band - 1.0) * 0.22, 0.0, 1.0), 0.95, band < 0.5);
    return envR(d, r);
  }
  let u = fract(atan2(d.x, d.y) / WC_TAU);
  let v = (band + clamp(0.5 - asin(clamp(d.z, -1.0, 1.0)) / WC_PI, 0.02, 0.98)) / 6.0;
  let t = textureSampleLevel(envPrefilteredT, sW, vec2f(u, v), 0.0);
  let range = F.reserved[0].w;
  let raw = t.rgb * t.a * select(16.0, range, range > 0.0);
  return raw * (1.0 + 0.25 * wcDayMix()) + wcSkyBoost(d, band);
}
fn wcEnvIrradP(N: vec3f) -> vec3f { return wcEnvBandP(N, 0.0); }
fn wcEnvSpecP(R: vec3f, rough: f32) -> vec3f {
  let k = clamp(1.0 + (rough - 0.10) * 5.0, 1.0, 5.0);
  return mix(wcEnvBandP(R, floor(k)), wcEnvBandP(R, ceil(k)), fract(k));
}

// Sharp HDRI sky+cloud+canyon visor mirror (low-sun mirror() parity)
fn wcMirror(R: vec3f, P: vec3f, rough: f32) -> vec3f {
  let canyonE = wcCanyonEnv(R, rough, P);
  let e1 = wcEnvBandP(R, 1.0);
  if (R.z < 0.004) { return mix(canyonE, e1, 0.35); }
  let s = sky(R);
  let skyShare = smoothstep(0.35, 0.80, wcLuma(e1) / max(wcLuma(s), 1e-4));
  let sharpSky = mix(canyonE, s, skyShare * smoothstep(0.004, 0.06, R.z));
  return mix(sharpSky, wcEnvSpecP(R, rough), smoothstep(0.02, 0.18, rough));
}

// ------------------------------------------------ SDF & tailoring helpers
fn wcRbox(p: vec2f, b: vec2f, r: f32) -> f32 {
  let q = abs(p) - b + vec2f(r);
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}
fn wcCap(p: vec2f, a: vec2f, b: vec2f) -> f32 {
  let q = p - a;
  let e = b - a;
  return length(q - e * clamp(dot(q, e) / max(dot(e, e), 1e-8), 0.0, 1.0));
}
fn wcLine(x: f32, w: f32, px: f32) -> f32 {
  return 1.0 - smoothstep(max(w - px, 0.0), w + px, abs(x));
}

// ------------------------------------------------ PCG3 anisotropic cloth wrinkle waves (low-sun waves/squeeze)
fn wcPcg3(v0: vec3u) -> vec3u {
  var v = v0 * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}

// Scattered anisotropic Gabor/cosine cloth fold waves over rest garment space.
// Returns vec4f(height in [-1,1], grad.xyz in rest space).
fn wcWaves(r: vec3f, d: vec3f, lam: f32) -> vec4f {
  let s = lam * 2.25;
  let ra = 1.0 / (0.52 * s);
  let rt = 1.0 / (0.75 * s);
  let b = floor(r / s - 0.5);
  var n = vec4f(0.0);
  var w = vec4f(0.10, 0.0, 0.0, 0.0);
  for (var i = 0; i < 8; i++) {
    let c = b + vec3f(f32(i & 1), f32((i >> 1) & 1), f32(i >> 2));
    var u = wcPcg3(vec3u(vec3i(c) + vec3i(4096)));
    for (var k = 0; k < 2; k++) {
      let x = r - (c + 0.75 + vec3f(u >> vec3u(16u)) / 131072.0 - vec3f(0.25)) * s;
      let q = vec3f(u & vec3u(65535u)) / 65536.0;
      u = wcPcg3(u);
      let a = dot(x, d);
      let t = x - d * a;
      let m = 1.0 - a * a * ra * ra - dot(t, t) * rt * rt;
      if (m <= 0.0) { continue; }
      let g = m * m * (0.5 + q.z);
      let dg = -4.0 * m * (0.5 + q.z) * (d * a * ra * ra + t * rt * rt);
      let kk = WC_TAU / (lam * (0.72 + 0.62 * q.x));
      let sg = select(-1.0, 1.0, q.y > 0.5);
      let cs = cos(kk * a) * sg;
      n += vec4f(g * cs, dg * cs - g * sin(kk * a) * sg * kk * d);
      w += vec4f(g, dg);
    }
  }
  let h = n.x / w.x;
  return vec4f(h, (n.yzw - h * w.yzw) / w.x);
}

// Build tangent-plane garment squeeze direction from rest-space normal + squeezeAngle
fn wcSqueeze(restN: vec3f, squeezeAngle: f32, weight: f32) -> vec4f {
  let n = normalize(restN + vec3f(0.0, 0.0, 1e-6));
  let refV = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.9);
  let a = normalize(cross(n, refV));
  let b = cross(n, a);
  let d = a * cos(squeezeAngle) + b * sin(squeezeAngle);
  return vec4f(d, wcSat(weight));
}

// ------------------------------------------------------------ micro material & texture array helper
struct PMat {
  alb: vec3f,
  rough: f32,
  f0: vec3f,
  coat: f32,
  N: vec3f,
  aniso: f32,
  sheen: vec3f,
  fuzz: f32,
  tr: vec3f,
  occ: f32,
  T: vec3f,
  hgt: f32,
};

struct SuitSample {
  alb: vec4f,
  nrm: vec2f,   // tangent xy in [-1,1]
  rough: f32,
  cav: f32,
};

fn wcSampleSuit(uv: vec2f, gx: vec2f, gy: vec2f, layer: i32) -> SuitSample {
  let maxA = max(i32(textureNumLayers(suitArtAlbArr)) - 1, 0);
  let maxN = max(i32(textureNumLayers(suitArtNrmArr)) - 1, 0);
  let la = clamp(layer, 0, maxA);
  let ln = clamp(layer, 0, maxN);
  let a = textureSampleGrad(suitArtAlbArr, sW, uv, la, gx, gy);
  let n = textureSampleGrad(suitArtNrmArr, sW, uv, ln, gx, gy);
  var s: SuitSample;
  s.alb = a;
  s.nrm = n.xy * 2.0 - 1.0;
  s.rough = clamp(n.z, 0.04, 0.98);
  s.cav = clamp(n.w, 0.15, 1.0);
  return s;
}

// Wing cells: x bulge slope, y 0.8mm double-stitch seam mask, z cell index, w rib valley
fn wcCells(span: f32, pitch: f32, chord: f32, px: f32) -> vec4f {
  let c = span / pitch;
  let fc = fract(c);
  let slope = cos(fc * WC_PI);
  let d = min(fc, 1.0 - fc) * pitch;
  let st1 = wcLine(d - 0.0032, 0.0008, px);
  let st2 = wcLine(d - 0.0068, 0.0008, px);
  let dash = step(fract(chord * 250.0), 0.64);
  let seamFade = 1.0 - smoothstep(0.0014, 0.0048, px);
  let valley = 1.0 - smoothstep(0.0, 0.0135, d);
  return vec4f(slope, max(st1, st2) * dash * seamFade, floor(c), valley);
}

fn wcCharlie(rough: f32, nh: f32) -> f32 {
  let a = max(rough * rough, 0.02);
  let inv = 1.0 / a;
  let s2 = max(1.0 - nh * nh, 1e-4);
  return (2.0 + inv) * pow(s2, inv * 0.5) / WC_TAU;
}
fn wcAshikhmin(nl: f32, nv: f32) -> f32 {
  return wcSat(1.0 / (4.0 * (nl + nv - nl * nv) + 1e-4));
}
fn wcAnisoSpec(N: vec3f, T: vec3f, V: vec3f, L: vec3f, f0: vec3f, rough: f32, an: f32) -> vec3f {
  let nl = wcSat(dot(N, L));
  if (nl <= 0.0) { return vec3f(0.0); }
  let B = normalize(cross(N, T));
  let Tt = cross(B, N);
  let H = normalize(V + L);
  let at = max(rough * rough * (1.0 + an), 0.003);
  let ab = max(rough * rough * (1.0 - 0.8 * an), 0.002);
  let th = dot(Tt, H);
  let bh = dot(B, H);
  let nh = dot(N, H);
  let d = th * th / (at * at) + bh * bh / (ab * ab) + nh * nh;
  let D = min(1.0 / (WC_PI * at * ab * d * d), 4000.0);
  let nv = max(dot(N, V), 1e-4);
  return D * V_ggx(nv, nl, sqrt(at * ab)) * fres(f0, wcSat(dot(V, H))) * nl;
}

@fragment
fn fsPilot(i: POut) -> FO {
  wcFragPx = i.pos.xy;

  // ---- STRICT TINT UNIFORMITY: hoist ALL derivatives to the very top before ANY branch!
  let dR_dx = dpdx(i.rest);
  let dR_dy = dpdy(i.rest);
  let dW_dx = dpdx(i.P);
  let dW_dy = dpdy(i.P);
  let dUV_dx = dpdx(i.wrinkle.xy);
  let dUV_dy = dpdy(i.wrinkle.xy);
  let P = i.P;
  let dist = length(F.camPos.xyz - P);
  let V = (F.camPos.xyz - P) / max(dist, 1e-4);
  let NgRaw = normalize(i.N + vec3f(0.0, 0.0, 1e-6));
  let gvRaw = dot(NgRaw, V);
  let gg = vec2f(dpdx(gvRaw), dpdy(gvRaw));

  let q = i.rest;
  let ax = abs(q.x);
  let foot = max(max(length(dR_dx), length(dR_dy)), 1e-5);
  let px = max(dist * F.camRight.w * F.camUp.w, 0.00025);
  let rival = wcIsRival();
  let part = u32(i.part + 0.5);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  var Ng = NgRaw;
  let membrane = part == 1u || part == 2u || part == 7u;
  let flipped = membrane && dot(Ng, V) < 0.0;
  if (flipped) { Ng = -Ng; }
  let gv = select(gvRaw, -gvRaw, flipped);
  let Tg = normalize(i.T - Ng * dot(i.T, Ng) + vec3f(1e-5, 0.0, 0.0));
  let Bg = cross(Ng, Tg);
  let topSide = i.misc.z >= 0.0;
  let infl = select(F.flight.w, PD.tint.x, PD.tint.x >= 0.0 && rival);

  // Clean garment UV & explicit gradients (falls back smoothly to rest-space XY if UV is degenerate)
  let uvRate = max(length(dUV_dx), length(dUV_dy));
  let hasBakedUV = uvRate > 1e-6 && uvRate < 12.0;
  let gUV = select(q.xy * 1.45 + vec2f(0.5, 0.5), i.wrinkle.xy, hasBakedUV);
  let gUVx = select(dR_dx.xy * 1.45, dUV_dx, hasBakedUV) * F.camUp.w;
  let gUVy = select(dR_dy.xy * 1.45, dUV_dy, hasBakedUV) * F.camUp.w;

  // High-visibility expedition Squirrel / Red-Bull wingsuit palettes:
  // Player: matte charcoal-slate ripstop + expedition saffron-orange leading cells + crimson accent
  // Rival Soren: obsidian-graphite ripstop + Arctic crimson leading edge + titanium piping
  // v4 High-contrast real ripstop & ballistic Cordura tones (deep charcoal-obsidian vs saturated saffron/crimson)
  let cSlate = select(vec3f(0.030, 0.034, 0.041), vec3f(0.024, 0.027, 0.033), rival);
  let cGraphite = select(vec3f(0.050, 0.056, 0.066), vec3f(0.038, 0.043, 0.051), rival);
  let cSaffron = select(vec3f(0.640, 0.142, 0.019), vec3f(0.520, 0.044, 0.024), rival);
  let cCrimson = select(vec3f(0.430, 0.034, 0.019), vec3f(0.140, 0.320, 0.440), rival);
  let cPiping = select(vec3f(0.22, 0.23, 0.25), vec3f(0.24, 0.26, 0.29), rival);

  var m: PMat;
  m.alb = cSlate;
  m.rough = 0.66;
  m.f0 = vec3f(0.035);
  m.coat = 0.0;
  m.N = Ng;
  m.aniso = 0.0;
  m.sheen = vec3f(0.0);
  m.fuzz = 0.0;
  m.tr = vec3f(0.0);
  m.occ = 1.0;
  m.T = Tg;
  m.hgt = 0.0;
  var inkMask = 0.0;

  if (part == 1u || part == 2u) {
    // ---- ARM_WING (1) & LEG_WING (2): pressurized ram-air cells, 0.8mm double seams,
    //      Mylar/carbon leading-edge inlet lip, ripstop layer 0 + wing graphic layer 4
    let pitch = select(0.11, 0.095, part == 2u);
    let cell = wcCells(ax, pitch, q.y, px);
    let sgn = select(-1.0, 1.0, q.x >= 0.0);
    let ripS = wcSampleSuit(gUV * 8.5, gUVx * 8.5, gUVy * 8.5, 0);
    let ribN = normalize(Ng + Tg * (cell.x * 0.12 * infl * sgn) + (Tg * ripS.nrm.x + Bg * ripS.nrm.y) * 0.36);

    // Aerodynamic leading-edge lip + color blocking (saffron leading cells, crimson tip accent, slate trailing)
    let leLine = select(q.y - (0.28 - 0.16 * ax), q.y + 0.24, part == 2u);
    let isLeading = smoothstep(-0.012, 0.012, leLine);
    let isInletLip = smoothstep(0.075, 0.115, leLine) * select(1.0, 0.5, part == 2u);
    let tipAccent = smoothstep(0.46, 0.53, ax) * (1.0 - isLeading * 0.65) * select(1.0, 0.0, part == 2u);
    let pipeMask = wcLine(leLine, 0.0045, px);
    let weaveMod = clamp(wcLuma(ripS.alb.rgb) / 0.22, 0.72, 1.28);

    var base = mix(cGraphite, cSaffron, isLeading);
    base = mix(base, cCrimson, tipAccent * 0.88);
    if (!topSide) { base = mix(base, cSlate, 0.58); }
    base *= weaveMod * (0.93 + 0.14 * wcFb2(q.xy * 11.0));

    // Leading-edge Mylar/carbon reinforcement strip along ram-air mouth
    let carbS = wcSampleSuit(gUV * 12.0, gUVx * 12.0, gUVy * 12.0, 2);
    base = mix(base, vec3f(0.022, 0.024, 0.028) * (0.8 + 0.4 * wcLuma(carbS.alb.rgb)), isInletLip * 0.85);
    base = mix(base, cPiping, pipeMask * 0.85);

    // Layer 4 understated 13cm pro wingtip insignia (replaces oversized white dorsal wing patch)
    if (part == 1u && topSide && !rival) {
      let eUV = vec2f((ax - 0.50) / 0.14, (0.34 - q.y) / 0.14);
      if (all(eUV > vec2f(0.04)) && all(eUV < vec2f(0.96))) {
        let em = wcSampleSuit(eUV, dR_dx.xy * vec2f(sgn / 0.14, -1.0 / 0.14) * F.camUp.w,
                              dR_dy.xy * vec2f(sgn / 0.14, -1.0 / 0.14) * F.camUp.w, 4);
        let wear = smoothstep(0.22, 0.46, wcFb2(q.xy * 110.0) + 0.18);
        let ink = em.alb.a * mix(0.55, 0.90, wear);
        base = mix(base, em.alb.rgb * vec3f(0.76, 0.74, 0.70) * (0.85 + 0.20 * weaveMod), ink * 0.58);
        inkMask = ink * 0.58;
      }
    }

    base *= (1.0 - 0.15 * cell.w * infl);
    let ribThread = mix(base * 0.74, vec3f(0.095, 0.100, 0.112), 0.42);
    m.alb = mix(base, ribThread, cell.y * 0.55);
    m.rough = mix(mix(0.58, 0.46, isLeading), 0.28, isInletLip * 0.75);
    m.rough = mix(m.rough, ripS.rough, 0.35);
    m.f0 = mix(vec3f(0.032), vec3f(0.048), isInletLip);
    m.sheen = mix(vec3f(0.010, 0.011, 0.013), vec3f(0.095, 0.035, 0.012), isLeading) * (1.0 - 0.7 * inkMask);
    m.aniso = 0.55;
    // Backlit ripstop nylon subsurface translucency through pressurized leading/single-skin cells
    let ribBlock = 1.0 - 0.76 * cell.w;
    m.tr = mix(vec3f(0.008, 0.009, 0.011), vec3f(0.52, 0.18, 0.028), isLeading) * ribBlock * (1.0 - 0.75 * inkMask) * (1.0 - 0.85 * isInletLip);
    m.fuzz = 1.0;
    m.occ = ripS.cav * (1.0 - 0.46 * cell.w * infl) * (1.0 - 0.38 * smoothstep(0.18, 0.65, i.misc.y));
    m.hgt = -0.00075 * cell.w - 0.00045 * cell.y + 0.00040 * pipeMask + 0.00030 * isInletLip;
    m.N = ribN;
  } else if (part == 0u) {
    // ---- SUIT_BODY (0): articulated torso/knee Cordura+ripstop panels, waterproof YKK zipper,
    //      double-stitched seams, chest/back graphic print (layer 4)
    let isReinforced = smoothstep(0.06, 0.14, abs(q.y + 0.46) * -1.0 + 0.18) + smoothstep(0.32, 0.40, q.y) * smoothstep(0.62, 0.54, q.y) * smoothstep(0.08, 0.13, ax);
    let ripS = wcSampleSuit(gUV * 10.0, gUVx * 10.0, gUVy * 10.0, 0);
    let cordS = wcSampleSuit(gUV * 9.0, gUVx * 9.0, gUVy * 9.0, 1);
    let reinfW = wcSat(isReinforced);
    let texN = mix(ripS.nrm, cordS.nrm, reinfW);
    let texCav = mix(ripS.cav, cordS.cav, reinfW);
    let texMod = clamp(wcLuma(mix(ripS.alb.rgb, cordS.alb.rgb, reinfW)) / 0.22, 0.74, 1.26);

    let shoulderGusset = smoothstep(0.32, 0.38, q.y) * smoothstep(0.62, 0.56, q.y) * smoothstep(0.09, 0.13, ax);
    let kneePanel = smoothstep(0.14, 0.07, abs(q.y + 0.49)) * smoothstep(0.06, 0.11, ax);
    let seamD = abs(ax - 0.115);
    let seam = wcLine(seamD, 0.0032, px);
    let stDash = step(fract(q.y * 240.0), 0.62) * (1.0 - smoothstep(0.0014, 0.0048, px));
    let stLine = max(wcLine(seamD - 0.0030, 0.00075, px), wcLine(seamD - 0.0064, 0.00075, px)) * stDash;
    let trim = wcLine(ax - 0.145, 0.0040, px) * step(-0.05, q.y) * step(q.y, 0.54);

    // Waterproof YKK center front/spine zipper track & interlocking teeth
    let zipZone = step(-0.14, q.y) * step(q.y, 0.56);
    let zipTrack = wcLine(ax, 0.0072, px) * zipZone;
    let zipSplit = wcLine(ax, 0.0014, px) * zipZone;
    let teeth = step(0.45, fract(q.y * 340.0 + select(0.0, 0.5, q.x > 0.0))) * wcLine(ax - 0.0022, 0.0013, px) * zipZone * (1.0 - smoothstep(0.0010, 0.0032, px));

    var base = mix(cSlate, cSaffron * 0.92, shoulderGusset);
    base = mix(base, cGraphite * 0.78, kneePanel * 0.85);
    base *= texMod * (0.93 + 0.14 * wcFb2(q.xy * 9.0 + vec2f(q.z * 7.0)));

    // Layer 4 ventral chest graphic emblem (keeps dorsal back around BASE rig clean)
    if (q.z < -0.02 && q.y > 0.16 && q.y < 0.46 && ax < 0.12) {
      let eUV = vec2f(0.5 - q.x / 0.30, (0.50 - q.y) / 0.42);
      let em = wcSampleSuit(eUV, vec2f(-dR_dx.x / 0.30, -dR_dx.y / 0.42) * F.camUp.w,
                            vec2f(-dR_dy.x / 0.30, -dR_dy.y / 0.42) * F.camUp.w, 4);
      let wear = smoothstep(0.20, 0.45, wcFb2(q.xy * 125.0) + 0.15);
      let ink = em.alb.a * mix(0.55, 1.0, wear) * (1.0 - zipTrack);
      base = mix(base, em.alb.rgb * (0.85 + 0.22 * texMod), ink * 0.92);
      inkMask = ink;
    }

    base = mix(base, cPiping, trim * 0.80) * (1.0 - 0.32 * seam);
    base = mix(base, vec3f(0.015, 0.016, 0.018), zipTrack * 0.90);
    base = mix(base, vec3f(0.20, 0.21, 0.23), teeth * 0.75);
    base *= 1.0 - 0.65 * zipSplit;
    m.alb = mix(base, vec3f(0.13, 0.135, 0.148), stLine * 0.55);
    m.rough = mix(mix(0.72, 0.38, trim), 0.32, zipTrack);
    m.f0 = mix(vec3f(0.032), vec3f(0.32), teeth);
    m.sheen = mix(vec3f(0.009, 0.010, 0.011), vec3f(0.085, 0.028, 0.010), shoulderGusset) * (1.0 - 0.7 * max(inkMask, zipTrack));
    m.fuzz = 0.85 * (1.0 - zipTrack);
    m.occ = texCav * (1.0 - 0.28 * seam - 0.40 * zipSplit);
    m.hgt = -0.0008 * seam + 0.0003 * trim + 0.0006 * zipTrack - 0.0009 * zipSplit + 0.00025 * teeth;
    m.N = normalize(Ng + (Tg * texN.x + Bg * texN.y) * 0.42 - Tg * seam * 0.22 * sign(q.x));
  } else if (part == 3u) {
    // ---- HELMET_SHELL (3): 3K twill carbon fiber (layer 2) under automotive clearcoat,
    //      recessed dark mesh crown/rear aero vents, EPDM rubber rim, anodized visor pivot screws
    let carbS = wcSampleSuit(gUV * 14.0, gUVx * 14.0, gUVy * 14.0, 2);
    let hp = q * 340.0;
    let tw = fract((floor(hp.x + hp.z) + floor(hp.y)) * 0.25);
    let dirA = tw < 0.5;
    let fadeTw = 1.0 - smoothstep(0.0015, 0.006, foot);

    // Center stripe + expedition pin-stripe
    let stripe = wcLine(ax, 0.018, px) * step(0.03, q.z);
    let pin = wcLine(ax - 0.027, 0.0024, px) * step(0.02, q.z);
    let carbonBase = vec3f(0.014, 0.015, 0.018) * (0.78 + 0.45 * wcLuma(carbS.alb.rgb)) * (1.0 + 0.34 * select(0.0, 1.0, dirA) * fadeTw);
    var base = mix(carbonBase, select(vec3f(0.42, 0.40, 0.36), vec3f(0.04, 0.11, 0.13), rival), stripe * 0.85);
    base = mix(base, cSaffron, pin * 0.92);

    // Crown & rear aero intake/exhaust vents (recessed dark mesh, occ = 0.15)
    let vCrown = wcCap(vec2f(ax - 0.046, q.y - 0.77), vec2f(0.0, -0.035), vec2f(0.008, 0.028)) + step(q.z, 0.11) * 0.05;
    let vRear  = wcCap(vec2f(ax - 0.038, q.z - 0.09), vec2f(0.0, -0.024), vec2f(0.005, 0.024)) + step(0.74, q.y) * 0.05;
    let ventD = min(vCrown, vRear) - 0.0065;
    let isVent = ventD < 0.0;

    // Matte EPDM rubber bottom collar rim & visor perimeter seal
    let rim = (q.y - 0.645) + 0.18 * (q.z - 0.05);
    let isRubber = rim < 0.012;

    // Anodized aluminum visor pivot screws on left/right temples
    let screwD = length(vec2f(q.y - 0.755, q.z - 0.055));
    let isScrew = screwD < 0.0125 && ax > 0.095;

    // Subtle speed micro-scratches on clearcoat
    let microScr = smoothstep(0.96, 0.995, wcVn2(vec2f(q.y * 850.0 + q.z * 260.0, q.x * 90.0))) * (1.0 - smoothstep(0.0015, 0.006, px));

    m.alb = base + vec3f(0.045) * microScr;
    m.rough = mix(0.24, carbS.rough * 0.55, 0.45) + 0.08 * microScr;
    m.aniso = 0.76 * fadeTw;
    m.T = select(Tg, Bg, dirA);
    m.coat = 1.0;
    m.f0 = vec3f(0.048);
    m.fuzz = 0.12;
    m.occ = carbS.cav;
    m.hgt = -0.0030 * smoothstep(0.0035, -0.0035, ventD) + 0.0014 * smoothstep(-0.001, 0.003, 0.012 - rim);
    m.N = normalize(Ng + (Tg * carbS.nrm.x + Bg * carbS.nrm.y) * 0.22);

    if (isVent) {
      let mesh = 0.5 + 0.5 * sin(q.x * 2200.0) * sin(q.y * 2200.0);
      m.alb = vec3f(0.003 + 0.004 * mesh);
      m.coat = 0.0;
      m.rough = 0.88;
      m.occ = 0.15;
    }
    if (isRubber) {
      m.alb = vec3f(0.012, 0.012, 0.013);
      m.coat = 0.0;
      m.rough = 0.74;
      m.f0 = vec3f(0.030);
    }
    if (isScrew) {
      let slot = wcLine(q.y - 0.755, 0.0014, px) * step(screwD, 0.0075);
      m.alb = mix(vec3f(0.045, 0.047, 0.052), vec3f(0.010), slot);
      m.coat = 0.0;
      m.f0 = vec3f(0.52, 0.51, 0.49);
      m.rough = 0.30;
      m.hgt += 0.0016 * smoothstep(0.0125, 0.0105, screwD) - 0.0012 * slot;
    }
  } else if (part == 4u) {
    // ---- HELMET_VISOR (4): smoked iridium/gold polycarbonate + matte EPDM gasket + sharp wcMirror HDRI
    let scr = smoothstep(0.86, 0.985, wcVn2(vec2f(q.x * 2400.0 + q.z * 900.0, q.y * 42.0))) * (1.0 - smoothstep(0.002, 0.010, foot));
    let gasket = smoothstep(0.24, 0.58, i.misc.y);
    let nvVis = wcSat(dot(Ng, V));
    // Smoked gold-bronze iridium at normal incidence -> sapphire-amber iridium at grazing
    let iridF0 = mix(vec3f(0.26, 0.17, 0.075), vec3f(0.11, 0.21, 0.30), pow(1.0 - nvVis, 1.7));
    m.alb = mix(vec3f(0.003, 0.0035, 0.0045), vec3f(0.012, 0.012, 0.013), gasket);
    m.f0 = mix(iridF0, vec3f(0.032), gasket);
    m.rough = mix(0.022 + 0.095 * scr, 0.74, gasket);
    m.coat = 1.0 - gasket;
    m.hgt = 0.0012 * gasket;
  } else if (part == 5u) {
    // ---- GLOVES_BOOTS (5): split into hands (goatskin palm + ribbed cuff + Velcro wrist strap + knuckle guard)
    //      vs mountain approach boots (suede + leather saddle + climbing rubber rand + eyelets + Vibram lug sole)
    let leathS = wcSampleSuit(gUV * 11.0, gUVx * 11.0, gUVy * 11.0, 3);
    let isHand = ax > 0.42 || q.y > 0.35;
    if (isHand) {
      let g = wcFb2(vec2f(q.x * 65.0 + q.y * 30.0, q.z * 65.0));
      let palmMask = smoothstep(-0.005, 0.012, -q.z + 0.004 * (g - 0.5));
      let cuff = smoothstep(0.68, 0.60, ax);
      let strap = smoothstep(0.012, 0.004, abs(ax - 0.64));
      let knuck = smoothstep(0.016, 0.006, abs(ax - 0.73)) * (1.0 - palmMask);
      let knRib = sin(ax * 1900.0) * (1.0 - smoothstep(0.0012, 0.0040, px));
      let cuffRib = sin(atan2(q.z, q.y - 0.34) * 90.0) * (1.0 - smoothstep(0.0012, 0.0038, px));
      let stLine = wcLine(q.z, 0.0012, px) * step(0.42, fract((ax + q.y) * 230.0)) * (1.0 - cuff);

      let backCol = vec3f(0.028, 0.030, 0.034) * (0.76 + 0.42 * wcLuma(leathS.alb.rgb));
      let palmCol = select(vec3f(0.165, 0.100, 0.052), vec3f(0.050, 0.044, 0.038), rival) * (0.68 + 0.52 * wcLuma(leathS.alb.rgb));
      var base = mix(backCol, palmCol, palmMask);
      base = mix(base, vec3f(0.024, 0.025, 0.028) * (1.0 + 0.18 * cuffRib), cuff);
      base = mix(base, vec3f(0.085, 0.082, 0.078), strap * 0.85);
      base = mix(base, vec3f(0.095, 0.092, 0.090) * (1.0 + 0.25 * knRib), knuck * 0.85);
      base = mix(base, vec3f(0.46, 0.42, 0.34), stLine * 0.80);
      m.alb = base;
      m.rough = mix(0.72, 0.50 + 0.18 * g, palmMask);
      m.sheen = vec3f(0.018) * (1.0 - palmMask);
      m.fuzz = 0.32;
      m.occ = leathS.cav;
      m.hgt = 0.0009 * palmMask + 0.0012 * knuck + 0.0008 * strap + 0.00025 * cuffRib * cuff;
      m.N = normalize(Ng + (Tg * leathS.nrm.x + Bg * leathS.nrm.y) * 0.45);
    } else {
      // Streamlined plantar-flexed wingsuit flight shoe: ballistic charcoal suede + rubber rand + crimson heel tab
      let su = wcFb2(vec2f(q.x * 75.0 + q.y * 55.0, q.z * 70.0));
      let footX = ax - 0.274;
      let relY = q.y + 0.92;
      let relZ = q.z;
      let alongFoot = -0.88 * relY - 0.47 * relZ;   // 0 at ankle -> 0.23m at tapered toe
      let plantD = -0.47 * relY + 0.88 * relZ;      // +dorsal instep, -plantar sole
      let isRand = smoothstep(-0.004, -0.022, plantD) + smoothstep(0.175, 0.205, alongFoot) * 0.75;
      let isSaddle = smoothstep(0.03, 0.06, alongFoot) * smoothstep(0.16, 0.12, alongFoot) * smoothstep(0.012, 0.025, abs(footX));
      let heelTab = smoothstep(-0.01, 0.02, alongFoot) * smoothstep(0.055, 0.03, alongFoot) * step(abs(footX), 0.012) * step(0.015, plantD);
      let eyeletD = length(vec2f(abs(footX) - 0.016, (fract(alongFoot / 0.020) - 0.5) * 0.020));
      let isEyelet = step(0.05, alongFoot) * step(alongFoot, 0.14) * step(plantD, -0.014) * (1.0 - smoothstep(0.0014, 0.0024 + px, eyeletD));
      let isSole = smoothstep(-0.012, -0.028, plantD);
      let bootY = -alongFoot;

      // Deep Vibram diamond lug sole tread on bottom faces
      let lugUV = vec2f(footX + bootY, footX - bootY) / 0.015;
      let lugD = abs(fract(lugUV) - vec2f(0.5));
      let lugGroove = smoothstep(0.32, 0.40, max(lugD.x, lugD.y)) * isSole;

      var base = vec3f(0.052, 0.055, 0.062) * (0.76 + 0.44 * wcLuma(leathS.alb.rgb)) * (0.86 + 0.28 * su);
      base = mix(base, vec3f(0.095, 0.098, 0.106) * (0.80 + 0.38 * su), isSaddle * 0.75);
      base = mix(base, vec3f(0.025, 0.026, 0.029) * (1.0 - 0.50 * lugGroove), wcSat(isRand) * 0.90);
      base = mix(base, cSaffron * 0.90, heelTab * 0.88);
      base = mix(base, vec3f(0.28, 0.29, 0.30), isEyelet * 0.80);

      m.alb = base;
      m.rough = mix(mix(0.84, 0.56, isSaddle), 0.52, isRand);
      m.f0 = mix(vec3f(0.034), vec3f(0.42), isEyelet);
      m.sheen = vec3f(0.014) * (1.0 - isRand);
      m.fuzz = 0.25 * (1.0 - isRand);
      m.occ = leathS.cav * (1.0 - 0.48 * lugGroove);
      m.hgt = 0.0012 * isSaddle + 0.0014 * isRand - 0.0022 * lugGroove * (1.0 - smoothstep(0.0025, 0.008, px));
      m.N = normalize(Ng + (Tg * leathS.nrm.x + Bg * leathS.nrm.y) * 0.42);
    }
  } else if (part == 6u) {
    // ---- HARNESS_PACK (6): 1000D Cordura (layer 1), 4-flap BASE container seams,
    //      bridle channel, lower-right BOC pouch + orange hackey, 45mm nylon webbing, brushed steel buckles
    let cordS = wcSampleSuit(gUV * 11.0, gUVx * 11.0, gUVy * 11.0, 1);
    let cMod = clamp(wcLuma(cordS.alb.rgb) / 0.22, 0.72, 1.28);

    // 4-flap BASE container seam lines
    let flapH = wcLine(q.y - 0.22, 0.0038, px) * step(ax, 0.135);
    let flapV = wcLine(ax, 0.0038, px) * step(0.04, q.y) * step(q.y, 0.39);
    let flapEdge = max(flapH, flapV);

    // Bridle protection channel along right/center spine
    let bridle = wcLine(q.x - 0.055, 0.014, px) * step(0.03, q.y) * step(q.y, 0.22);

    // Lower-right BOC (Bottom-Of-Container) Spandex pilot-chute pouch + orange hackey handle
    let bocD = wcRbox(vec2f(q.x - 0.065, q.y - 0.065), vec2f(0.068, 0.042), 0.014);
    let isBoc = 1.0 - smoothstep(-px, px, bocD);
    let hackey = 1.0 - smoothstep(0.018 - px, 0.018 + px, length(vec2f(q.x - 0.125, q.y - 0.055)));

    // 45mm woven nylon shoulder/leg webbing straps with grosgrain rib weave
    let strap = (1.0 - smoothstep(0.020, 0.024, abs(ax - 0.125))) * step(-0.02, q.y) * step(q.y, 0.44);
    let gros = (0.5 + 0.5 * sin(q.y * 2400.0)) * (1.0 - smoothstep(0.0008, 0.0032, px));

    // Brushed stainless-steel 3-ring / Cobra hardware buckles on upper chest/shoulders & lower hip
    let bklTop = wcRbox(vec2f(ax - 0.125, q.y - 0.355), vec2f(0.025, 0.018), 0.004);
    let bklBot = wcRbox(vec2f(ax - 0.125, q.y - 0.085), vec2f(0.025, 0.016), 0.004);
    let isBuckle = 1.0 - smoothstep(-px, px, min(bklTop, bklBot));

    var base = vec3f(0.028, 0.030, 0.034) * cMod;
    base = mix(base, vec3f(0.020, 0.021, 0.024), isBoc * 0.85);
    base = mix(base, select(vec3f(0.044, 0.046, 0.050), vec3f(0.090, 0.026, 0.016), rival) * (0.88 + 0.24 * gros), strap);
    base = mix(base, vec3f(0.018, 0.019, 0.021), bridle * 0.45);
    base *= 1.0 - 0.62 * flapEdge;
    base = mix(base, cSaffron * 1.15, hackey * 0.95);
    base = mix(base, vec3f(0.18, 0.185, 0.195), isBuckle * 0.92);

    m.alb = base;
    m.rough = mix(mix(mix(0.78, 0.54 + 0.10 * gros, strap), 0.48, hackey), 0.28, isBuckle);
    m.f0 = mix(vec3f(0.035), vec3f(0.58, 0.57, 0.55), isBuckle);
    m.sheen = vec3f(0.028) * (1.0 - isBuckle);
    m.fuzz = 0.42 * (1.0 - isBuckle);
    m.occ = cordS.cav * (1.0 - 0.45 * flapEdge);
    m.hgt = -0.0014 * flapEdge + 0.0010 * strap + 0.0016 * isBuckle + 0.0020 * hackey + 0.0005 * bridle;
    m.N = normalize(Ng + (Tg * cordS.nrm.x + Bg * cordS.nrm.y) * 0.48 * (1.0 - isBuckle));
  } else {
    // ---- CANOPY_SAIL (7): deployed ram-air zero-p ripstop cells
    let cell = wcCells(q.x + 8.0, 0.48, q.y, px);
    let idx = u32(abs(cell.z));
    let ripS = wcSampleSuit(gUV * 6.0, gUVx * 6.0, gUVy * 6.0, 0);
    let ca = select(vec3f(0.76, 0.20, 0.025), vec3f(0.56, 0.045, 0.028), rival);
    let cb = select(vec3f(0.68, 0.69, 0.67), vec3f(0.045, 0.048, 0.054), rival);
    let base = select(cb, ca, idx % 2u == 0u) * clamp(wcLuma(ripS.alb.rgb) / 0.22, 0.80, 1.20);
    let dep = smoothstep(0.3, 1.0, wcCanopyFrac());
    m.N = normalize(Ng + Tg * (cell.x * 0.35 * dep) + (Tg * ripS.nrm.x + Bg * ripS.nrm.y) * 0.32);
    m.alb = mix(base, vec3f(0.50), cell.y * 0.6);
    m.rough = 0.48;
    m.sheen = base * 0.28;
    m.tr = pow(max(base, vec3f(0.0)), vec3f(0.55)) * 0.88 * (1.0 - 0.65 * cell.w);
    m.fuzz = 0.55;
    m.occ = ripS.cav * (1.0 - 0.32 * cell.w);
  }

  // ---- Crash dirt / alpine snow scuff streaks
  let soilAmt = select(F.sunE.w, PD.info.z, rival);
  if (soilAmt > 0.01) {
    let streak = smoothstep(0.45, 0.80, wcVn2(vec2f(q.x * 9.0, q.y * 2.2)) * 0.7 + wcVn2(q.xy * 41.0) * 0.4);
    let amt = wcSat(i.misc.x * 1.5 + soilAmt * 0.25) * streak * soilAmt;
    let snowy = smoothstep(1050.0, 1200.0, P.z);
    let dirt = mix(vec3f(0.15, 0.12, 0.09), vec3f(0.74, 0.76, 0.80), snowy);
    m.alb = mix(m.alb, dirt, amt);
    m.rough = mix(m.rough, 0.92, amt);
    m.sheen *= 1.0 - amt;
    m.coat *= 1.0 - 0.8 * amt;
    m.tr *= 1.0 - amt;
  }

  // ---- Directional PCG3 cloth wrinkle waves (wcWaves + wcSqueeze), flattened at grazing sun/view!
  var N = m.N;
  var dp = 0.0;
  let isCloth = part <= 2u || part == 7u;
  if (isCloth) {
    let restN = normalize(cross(dR_dx, dR_dy) + vec3f(0.0, 0.0, 1e-12));
    // Modulate squeeze amplitude: crisp body folds (0.042m), taut subtle tension waves on pressurized wings
    let rawW = select(max(i.wrinkle.w, 0.22), i.wrinkle.w * mix(0.65, 0.24, infl), part == 1u || part == 2u);
    let sq_ = wcSqueeze(restN, i.wrinkle.z, rawW);
    if (sq_.w > 0.03) {
      let lam = select(0.042, select(0.068, 0.095, part == 7u), part >= 1u);
      let w = wcWaves(q, sq_.xyz, lam);
      // Flatten wrinkles at grazing sun & view angles so they never alias into harsh stripes!
      let sunFlat = mix(0.38, 1.0, smoothstep(0.05, 0.50, abs(dot(Ng, L))));
      let viewFlat = mix(0.25, 1.0, smoothstep(0.08, 0.50, abs(dot(Ng, V))));
      let patchVar = mix(0.45, 1.28, smoothstep(0.30, 0.65, wcFb2(vec2f(q.x * 11.0 + q.z * 8.0, q.y * 10.0) + vec2f(3.0))));
      let am = min(sq_.w * 0.72, 0.19) * sunFlat * viewFlat * patchVar * (lam / WC_TAU);
      let g = w.yzw * am;
      let r1 = cross(dW_dy, N);
      let r2 = cross(N, dW_dx);
      let dt = dot(dW_dx, r1);
      N = normalize(abs(dt) * N - sign(dt) * (dot(g, dR_dx) * r1 + dot(g, dR_dy) * r2) + N * 1e-12);
      dp = wcSat(-w.x * 0.9 + 0.1) * min(sq_.w * 1.6, 1.0);
    }
  }
  m.occ *= 1.0 - 0.44 * dp;

  // ---- Screen-space micro-seam / tailoring height bump (uniform control flow — zero discard/return above!)
  let dh_dx = dpdx(m.hgt);
  let dh_dy = dpdy(m.hgt);
  {
    let r1 = cross(dW_dy, N);
    let r2 = cross(N, dW_dx);
    let dt = dot(dW_dx, r1);
    N = normalize(abs(dt) * N - sign(dt) * (dh_dx * r1 + dh_dy * r2) + N * 1e-12);
  }
  if (dot(N, V) < 0.02) { N = normalize(N + V * (0.02 - dot(N, V))); }

  // ---- Shadows: 12-tap wide+near world cascade + 12-tap PCSS pilot shadow (returns vis + blocker dist)
  let sw = wcShadowWorld(P, Ng, noiseT(vec2f(9.0, 5.0)), 12, PD.info.w);
  wcPilotSoftMin = select(0.0021, 0.0065, isCloth);
  var sr = vec2f(1.0, 0.0);
  if (!rival) { sr = wcShadowPilot(P, Ng, i.pos.xy); }
  let vis = sw * sr.x;
  let nl = dot(N, L);
  let nlSat = wcSat(nl);
  let nv = max(dot(N, V), 0.02);
  let H = normalize(V + L);
  let nh = wcSat(dot(N, H));

  // Cloth micro-wrap diffuse + soft self-shadow forgiveness on wrinkles (low-sun line 402)
  let hollow = select(0.0, sign(i.misc.y) * clamp((abs(i.misc.y) * 4.5 - 0.24) * 1.2, 0.0, 1.0), isCloth);
  var dif = nlSat * smoothstep(0.0, 0.16, nl) * vis * (1.0 - 0.14 * max(hollow, 0.0));
  if (isCloth) {
    let wWrap = 0.09;
    let x = wcSat((nl + wWrap) / (1.0 + wWrap));
    let own = 1.0 - smoothstep(0.010, 0.055, sr.y);
    let vk = sw * max(sr.x, own * (1.0 - smoothstep(0.05, 0.42, nl)) * 0.85);
    dif = pow(x, 1.38) * (1.0 + wWrap) * 0.94 * vk * (1.0 - 0.14 * max(hollow, 0.0));
  }

  // Specular: suppress grazing dielectric blow-out on matte cloth while keeping full mirror specular on carbon/visor/buckles
  var specS = sunSpec(N, V, L, m.f0, m.rough);
  if (m.aniso > 0.0) {
    specS = mix(specS, wcAnisoSpec(N, m.T, V, L, m.f0, m.rough, 0.7), m.aniso * 0.6);
  }
  let clothGrazSuppress = 1.0 - 0.85 * wcSat(dot(-V, L) * 1.3);
  let clothSpec = min(specS * 0.065 * clothGrazSuppress, vec3f(0.016));
  specS = mix(clothSpec, specS, max(m.coat, smoothstep(0.15, 0.45, m.f0.x)));

  let sheenS = min(m.sheen * wcCharlie(m.rough, nh) * wcAshikhmin(nlSat, nv) * nlSat, m.sheen * 0.85);
  var direct = E * (m.alb * WC_INV_PI * dif + (specS + sheenS) * vis);

  // Backlit ripstop nylon subsurface translucency when sun shines through thin single/double membrane (nl < 0.15)
  if (wcLuma(m.tr) > 0.001 && sw > 0.0 && nl < 0.15) {
    let th = select(sr.y, 0.0, sr.x > 0.99);
    let back = wcSat(-nl * 0.90 + 0.12);
    let glow = pow(wcSat(dot(-V, L)), 5.0);
    direct += E * sw * m.tr * WC_INV_PI * (0.45 * back + 1.85 * glow) * exp(-th * 55.0);
  }

  // Screen-space 3mm silhouette fuzz fire gated by curvature (gl > 0.045, using hoisted gg!)
  let bk = pow(wcSat(0.5 - 0.5 * dot(V, L)), 2.0);
  if (m.fuzz > 0.01 && bk * sw > 0.002) {
    let gl = max(length(gg), 1e-4);
    let ol = 0.5 * abs(gv) / gl;
    let along = smoothstep(0.045, 0.135, gl);
    let lw = clamp(0.0030 / max(dist * F.camRight.w, 1e-5), 1.1, 2.4);
    let ln = ol / lw;
    let lint = 0.65 + 0.70 * (wcVn2(vec2f((q.x + q.z) * 420.0, (q.y - q.z) * 380.0)) - 0.5) * (1.0 - smoothstep(0.0015, 0.0045, px));
    let outlineFire = exp(-ln * ln * 1.45) * along * lint;
    let fireTint = mix(vec3f(0.95, 0.78, 0.56), vec3f(1.50, 0.52, 0.18), smoothstep(0.08, 0.35, m.alb.r - m.alb.b));
    let ownFuzz = max(sr.x, 1.0 - smoothstep(0.012, 0.055, sr.y));
    direct += fireTint * E * (outlineFire * 0.16) * smoothstep(-0.48, 0.14, nl) * bk * bk * sw * ownFuzz * m.fuzz;
  }

  // Dual-layer automotive clearcoat (carbon helmet & iridium visor)
  let coatF = fres(select(vec3f(0.048), m.f0, part == 4u), max(dot(Ng, V), 1e-4)) * m.coat;
  direct = direct * (vec3f(1.0) - coatF)
         + E * vis * sunSpec(Ng, V, L, select(vec3f(0.048), m.f0, part == 4u), select(0.045, 0.022, part == 4u)) * m.coat;

  // ---- Soft light: PRT bent-normal envPrefilteredTex irradiance + probe field + 14-capsule occlusion + deep-gorge bounce
  let bd = normalize(mix(N, normalize(i.prt.xyz + vec3f(0.0, 0.0, 1e-6)), 0.24));
  let open = wcSat(i.prt.w) * m.occ;
  let dpGorge = wcDeep(rival) * (1.0 - sw);
  let key = F.keyLight[select(0u, 1u, rival)];
  let keyDir = normalize(select(vec3f(0.0, 0.0, 1.0), key.xyz, dot(key.xyz, key.xyz) > 1e-6));
  let kd = dot(mix(Ng, N, 0.55), keyDir);
  var keyMod = mix(mix(0.28, 0.52, sw), mix(1.55, 1.38, sw), wcSat(kd * 0.62 + 0.38) * mix(0.32, 1.0, i.oc.y));
  keyMod = mix(keyMod, max(keyMod, 1.15), 0.60 * dpGorge);
  let a0 = max(i.prt.w, 0.14);
  let amScalar = mix(a0 * i.oc.x, min(a0, i.oc.x), 0.70) * m.occ * (1.0 - 0.30 * max(hollow, 0.0)) * keyMod;

  // v4 Crisp Directional Hemisphere Fill: cool cobalt sky above (+bd.z) vs warm sunlit-granite bounce below (-bd.z),
  // preserving deep seam & 14-capsule crease AO without chalky blue-grey washout!
  let probeE = wcLit(rival, P, bd) * (1.0 + 0.30 * wcDayMix());
  let hdriE = wcEnvIrradP(bd);
  let upHem = wcSat(0.5 + 0.5 * bd.z);
  let dirBounce = mix(vec3f(0.15, 0.11, 0.075), vec3f(0.085, 0.145, 0.26), upHem) * wcGiLift() * 0.72;
  let e0 = mix(probeE, hdriE, 0.44) + dirBounce;
  let mb = multiBounceAO(wcSat(max(amScalar, 0.11)), max(m.alb, vec3f(0.025)));
  var amb = e0 * mb * (0.98 + dpGorge * select(0.38, 1.05, isCloth || part == 6u));

  // Relief contrast in shade (low-sun line 435)
  let relBoost = clamp(pow(wcLuma(softLight(rival, P, N)) / max(wcLuma(softLight(rival, P, Ng)), 1e-5), select(0.75, mix(1.45, 0.85, sw), isCloth)), 0.42, 1.85);
  amb *= relBoost;

  // Backlit camera-side cool sky fill + warm ground/canyon glare wrap so dark charcoal cloth NEVER crushes to black!
  let ag = pow(wcSat(dot(-V, L) * 1.15), 2.0);
  if (part <= 2u || part == 5u || part == 6u) {
    let upS = softLight(rival, P, vec3f(0.0, 0.0, 1.0));
    let uL = max(wcLuma(upS), 1e-4);
    let xRatio = wcLuma(amb) / uL;
    amb *= 1.0 + ag * select(1.45, 2.65, isCloth) / (1.0 + 5.0 * xRatio * xRatio);
    let shDot = dot(normalize(L.xy + vec2f(1e-4, 0.0)), N.xy);
    amb = mix(amb, vec3f(wcLuma(amb)) * vec3f(0.90, 1.0, 1.20), ag * 0.62 * wcSat(-shDot * 1.35 + 0.1));
    let glWrap = wcSat(shDot * 0.62 + 0.55);
    amb += upS * vec3f(1.35, 0.98, 0.62) * 0.95 * ag * glWrap * glWrap * (0.75 - 0.25 * N.z) * mix(0.30, 1.0, sw) * mix(0.35, 1.0, wcSat(amScalar));
  }

  var ambD = m.alb * amb + m.tr * softLight(rival, P, -N) * 0.38 * open;

  // ---- Environment reflections (PRT bent-normal specular occlusion + sharp wcMirror visor)
  let R = reflect(-V, N);
  let specOcc = wcSat(open * 1.15 + 0.05) * smoothstep(-0.35, 0.45, dot(R, normalize(i.prt.xyz + vec3f(0.0, 0.0, 1e-6))) - (1.0 - open) * 0.5);
  let envP = softLight(rival, P, R);
  let gloss = 1.0 - smoothstep(0.15, 0.58, m.rough);
  let clothEnvBRDF = min(envBRDF(m.f0, m.rough, nv), vec3f(0.042));
  let surfBRDF = mix(clothEnvBRDF, envBRDF(m.f0, m.rough, nv), max(m.coat, smoothstep(0.15, 0.45, m.f0.x)));
  var envC = mix(envP, wcEnvSpecP(R, m.rough), gloss) * surfBRDF * specOcc * mix(0.35, 1.0, max(m.coat, smoothstep(0.15, 0.45, m.f0.x)))
           + m.sheen * e0 * (0.20 + 0.30 * pow(1.0 - nv, 3.0)) * open;

  if (m.coat > 0.0) {
    let Rc = reflect(-V, Ng);
    let visRough = select(0.045, 0.015, part == 4u);
    let coatEnv = wcMirror(Rc, P, visRough);
    envC = envC * (vec3f(1.0) - coatF) + coatEnv * coatF * specOcc;
    ambD *= vec3f(1.0) - coatF;
  }

  let c = direct + ambD + envC;
  let ambShare = wcSat(wcLuma(ambD + envC) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(wcFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), PILOT_VEL_TAG, ambShare);
  return o;
}
