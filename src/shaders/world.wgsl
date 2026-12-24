// =============================================================================
// Wing Canyon (风峡翼装) — world.wgsl   [owner: feat/v2-six-layer-renderer]
// Prepended with common.wgsl (@group(0) 0..10 frozen).
//
// 6-Layer Photogrammetry World Entry Points:
//   Layer 1 (Corridor Terrain)  : vsWorldNear, vsWorldWide, vsWorld + fsTerrain
//   Layer 2 (3D Scanned Cliffs) : vsInst + fsCliff, vsInstNear, vsInstWide
//   Layer 3 (Boulders & Props)  : vsInst + fsRock / fsMisc (incl. animated windsock)
//   Layer 4 (Nordic Trees/Shrub): vsInst + fsTreeZ (cutout depth prepass) + fsTree (color + bark)
//                                 vsTreeShadowNear, vsTreeShadowWide + fsTreeShadow
//   Layer 5 (Alpine Grass Tufts): vsInst + fsLeaf (pixel-min width, wind gusts, wingsuit wake)
//   Layer 6 (Warning Cables)    : vsWire + fsWire (shutter-integrated sub-pixel AA ribbon)
//   Fjord Sea / Waterfalls / Birds / Sky: vsSea+fsSea, vsWaterfall+fsWaterfall, vsBird+fsBird, vsSky+fsSky
// =============================================================================

@group(1) @binding(0) var envPrefilteredT: texture_2d<f32>;     // 512x768 RGBM16 (6 vertical bands of 512x128)
@group(1) @binding(1) var tCliffAlb: texture_2d_array<f32>;     // 2048x2048 rgba8unorm-srgb scanned cliffs (5 layers)
@group(1) @binding(2) var tCliffNrm: texture_2d_array<f32>;     // 2048x2048 rgba8unorm scanned cliff normals
@group(1) @binding(3) var tPropAlb: texture_2d_array<f32>;      // 1024x1024 rgba8unorm-srgb boulders(0..2), wood(3), steel(4), bark(5)
@group(1) @binding(4) var tPropNrm: texture_2d_array<f32>;      // 1024x1024 rgba8unorm prop normals
@group(1) @binding(5) var tFoliageAlb: texture_2d_array<f32>;   // 1024x1024 rgba8unorm-srgb pine(0), fir(1), shrub0(2), shrub1(3), grass(4) + alpha
@group(1) @binding(6) var tFoliageNrm: texture_2d_array<f32>;   // 1024x1024 rgba8unorm R=nx, G=ny, B=ao

const VEL_SPRAY_TAG: f32 = 0.970;

// ------------------------------------------------ prefiltered IBL helpers (G1)
fn wcEnvBand(d: vec3f, band: f32) -> vec3f {
  if (textureDimensions(envPrefilteredT).y < 6u) {
    let r = select(clamp((band - 1.0) * 0.22, 0.0, 1.0), 0.95, band < 0.5);
    return envR(d, r);
  }
  let u = fract(atan2(d.x, d.y) / WC_TAU);
  let v = (band + clamp(0.5 - asin(clamp(d.z, -1.0, 1.0)) / WC_PI, 0.02, 0.98)) / 6.0;
  let t = textureSampleLevel(envPrefilteredT, sW, vec2f(u, v), 0.0);
  let range = F.reserved[0].w;
  return t.rgb * t.a * select(16.0, range, range > 0.0);
}
fn wcEnvIrrad(N: vec3f) -> vec3f { return wcEnvBand(N, 0.0); }
fn wcEnvSpec(R: vec3f, rough: f32) -> vec3f {
  let k = clamp(1.0 + (rough - 0.15) * 5.0, 1.0, 5.0);
  return mix(wcEnvBand(R, floor(k)), wcEnvBand(R, ceil(k)), fract(k));
}
fn wcUpLuma() -> f32 { return max(wcLuma(wcEnvIrrad(vec3f(0.0, 0.0, 1.0))), 0.14); }

// ------------------------------------------------ natural cool-sky / warm-sun calibration
fn calm(E: vec3f) -> vec3f {
  // Preserve authentic cool Nordic sky blue in shadows so sunlit golden rock pops photographically!
  return mix(E, vec3f(0.98, 1.0, 1.03) * wcLuma(E), 0.22);
}
fn facing(z: f32) -> vec3f {
  return mix(vec3f(1.06, 1.00, 0.94), vec3f(0.96, 1.0, 1.05), wcSat(0.5 + 0.5 * z));
}
fn wcClose(P: vec3f) -> f32 {
  return smoothstep(26.0, 6.0, distance(F.camPos.xyz, P));
}
fn lift(E: vec3f, P: vec3f, N: vec3f, sh: f32) -> vec3f {
  let d = distance(P, F.camPos.xyz);
  let upL = wcUpLuma();
  let sunScale = clamp(wcLuma(F.sunE.rgb) / 11.5, 0.25, 1.35) * (0.40 + 0.60 * F.sunDir.w);
  let Lh = normalize(vec3f(F.sunDir.xy, 0.0) + vec3f(1e-4, 0.0, 0.0));
  let oppWall = wcSat(0.5 - 0.5 * dot(N, Lh)) * (1.0 - smoothstep(160.0, 380.0, d));
  let floorBounce = wcSat(0.45 - 0.55 * N.z);
  let bounce = vec3f(0.115, 0.092, 0.072) * upL * sunScale * (0.65 * oppWall + 0.45 * floorBounce);
  return (calm(E) + bounce) * facing(N.z);
}

// Photographic Norwegian Lysefjord / Kjerag dark charcoal-slate gneiss & granite calibration:
// Real wet/weathered Nordic granite has dark neutral-cool linear reflectance (0.07..0.21),
// horizontal metamorphic gneiss banding, dark rainwater seepage streaks, and zero mustard-yellow tint!
fn gneiss(tx: vec3f, P: vec3f, N: vec3f) -> vec3f {
  let q = dot(P.xy, vec2f(0.77, 0.64));
  let fold = wcFb2(vec2f(q * 0.018, P.z * 0.024));
  // Horizontal geological gneiss strata bands (wide horizontally, fine vertically — NO vertical stretching!)
  let strata = wcFb2(vec2f(q * 0.0085 + fold * 1.4, P.z * 0.115 + fold * 2.2));
  let microBand = wcVn2(vec2f(q * 0.035, P.z * 0.42 + fold * 4.0));
  // Preserve high-contrast photogrammetry fracture shadows (dark crevices 0.02, crisp sunlit granite facets 0.26)
  let rawL = clamp(wcLuma(tx), 0.010, 0.88);
  let normL = clamp(pow(rawL / 0.28, 1.28) * 0.145, 0.015, 0.32);
  let coolSlate = vec3f(0.89, 0.93, 1.00);
  let warmFeldspar = vec3f(1.07, 1.01, 0.94);
  let bandTint = mix(coolSlate, warmFeldspar, smoothstep(0.28, 0.76, strata * 0.72 + microBand * 0.28));
  var stone = mix(vec3f(normL) * bandTint, tx * 0.36, 0.16);
  // Subtle quartz veins & dark wet vertical drainage gullies in steep rock recesses
  let quartz = smoothstep(0.80, 0.93, microBand * 0.6 + strata * 0.4);
  stone = mix(stone, stone * vec3f(1.42, 1.40, 1.38), quartz * 0.38);
  let seepGully = smoothstep(0.66, 0.88, wcFb2(vec2f(q * 0.075, P.z * 0.014))) * (1.0 - abs(N.z));
  stone *= 1.0 - 0.46 * seepGully;
  // Subtle muted alpine grey-green crustose lichen ONLY on flat upward benches
  let lichen = smoothstep(0.68, 0.88, wcFb2(P.xy * 0.28 + P.z * 0.09)) * smoothstep(0.55, 0.90, N.z);
  stone = mix(stone, stone * vec3f(0.86, 0.96, 0.78), lichen * 0.35);
  return clamp(stone, vec3f(0.022), vec3f(0.34));
}

fn wcFrameOf(P: vec3f, N: vec3f, uv: vec2f) -> mat3x3f {
  let a = dpdx(P);
  let b = dpdy(P);
  let u = dpdx(uv);
  let v = dpdy(uv);
  let p = cross(b, N);
  let q = cross(N, a);
  let T = p * u.x + q * v.x;
  let B = p * u.y + q * v.y;
  let k = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
  return mat3x3f(T * k, B * k, N);
}

fn wcIgn(px: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
}

// Intrinsic Z-Y-X Euler rotation: Rz(yaw) * Ry(pitch) * Rx(roll)
fn wcEulerZYX(yaw: f32, pitch: f32, roll: f32) -> mat3x3f {
  let cz = cos(yaw); let sz = sin(yaw);
  let cy = cos(pitch); let sy = sin(pitch);
  let cx = cos(roll); let sx = sin(roll);
  return mat3x3f(
    vec3f(cz * cy, sz * cy, -sy),
    vec3f(cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx),
    vec3f(cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx)
  );
}

// Close-up triplanar rock_face_03 micro-relief overlay (tGround/tGroundN layer 1)
fn wcTriRockDetail(P: vec3f, N0: vec3f, nearW: f32, qScale: f32, gx: vec3f, gy: vec3f) -> vec4f {
  if (nearW <= 0.01) { return vec4f(N0, 1.0); }
  let q = P * qScale;
  var w = pow(abs(N0), vec3f(6.0));
  w /= max(w.x + w.y + w.z, 1e-5);
  var h = vec3f(0.0);
  var t = vec3f(0.0);
  if (w.x > 0.08) {
    t += w.x * textureSampleGrad(tGround, sW, q.yz, 1, gx.yz, gy.yz).rgb;
    let k = textureSampleGrad(tGroundN, sW, q.yz, 1, gx.yz, gy.yz).rgb * 2.0 - 1.0;
    h += w.x * vec3f(0.0, k.x, k.y);
  }
  if (w.y > 0.08) {
    t += w.y * textureSampleGrad(tGround, sW, q.xz, 1, gx.xz, gy.xz).rgb;
    let k = textureSampleGrad(tGroundN, sW, q.xz, 1, gx.xz, gy.xz).rgb * 2.0 - 1.0;
    h += w.y * vec3f(k.x, 0.0, k.y);
  }
  if (w.z > 0.08) {
    t += w.z * textureSampleGrad(tGround, sW, q.xy, 1, gx.xy, gy.xy).rgb;
    let k = textureSampleGrad(tGroundN, sW, q.xy, 1, gx.xy, gy.xy).rgb * 2.0 - 1.0;
    h += w.z * vec3f(k.x, k.y, 0.0);
  }
  let nOut = normalize(N0 + (h - N0 * dot(h, N0)) * 0.68 * nearW);
  let dl = mix(1.0, clamp(wcLuma(t) / 0.165, 0.42, 1.65), 0.70 * nearW);
  return vec4f(nOut, dl);
}

// =============================================================================
// LAYER 1: BASE CORRIDOR TERRAIN (56 B / 14 floats)
// =============================================================================
struct WIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) matUV: vec4f,
  @location(3) lightVis: vec4f,
};
struct WOut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) N: vec3f,
  @location(2) matUV: vec4f,
  @location(3) lv: vec4f,
  @location(4) cur: vec4f,
  @location(5) prv: vec4f,
};
struct FO {
  @location(0) color: vec4f,
  @location(1) vel: vec4f,
};

@vertex
fn vsWorldNear(v: WIn) -> @builtin(position) vec4f {
  return F.sunNearVP * vec4f(v.p, 1.0);
}
@vertex
fn vsWorldWide(v: WIn) -> @builtin(position) vec4f {
  return F.sunWideVP * vec4f(v.p, 1.0);
}

@vertex
fn vsWorld(v: WIn) -> WOut {
  var o: WOut;
  let wp = vec4f(v.p, 1.0);
  o.pos = F.vp * wp;
  o.P = v.p;
  o.N = v.n;
  o.matUV = v.matUV;
  o.lv = v.lightVis;
  o.cur = F.vpNoJitter * wp;
  o.prv = F.vpPrev * wp;
  return o;
}

struct WcLayer {
  alb: vec4f,
  nrm: vec3f,
};

fn wcTri(layer: i32, P: vec3f, Ng: vec3f, b: vec3f, sc: f32, dPx: vec3f, dPy: vec3f) -> WcLayer {
  var alb = vec4f(0.0);
  var n = vec3f(0.0);
  if (b.x > 0.0) {
    let uv = P.zy * sc;
    alb += textureSampleGrad(tGround, sW, uv, layer, dPx.zy * sc, dPy.zy * sc) * b.x;
    let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.zy * sc, dPy.zy * sc).xyz * 2.0 - 1.0;
    n += vec3f(t.xy * 1.95 + Ng.zy, max(abs(t.z), 0.25) * Ng.x).zyx * b.x;
  }
  if (b.y > 0.0) {
    let uv = P.xz * sc;
    alb += textureSampleGrad(tGround, sW, uv, layer, dPx.xz * sc, dPy.xz * sc) * b.y;
    let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.xz * sc, dPy.xz * sc).xyz * 2.0 - 1.0;
    n += vec3f(t.xy * 1.95 + Ng.xz, max(abs(t.z), 0.25) * Ng.y).xzy * b.y;
  }
  if (b.z > 0.0) {
    let uv = P.xy * sc;
    alb += textureSampleGrad(tGround, sW, uv, layer, dPx.xy * sc, dPy.xy * sc) * b.z;
    let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.xy * sc, dPy.xy * sc).xyz * 2.0 - 1.0;
    n += vec3f(t.xy * 1.95 + Ng.xy, max(abs(t.z), 0.25) * Ng.z) * b.z;
  }
  var o: WcLayer;
  o.alb = alb;
  o.nrm = normalize(n + Ng * 1e-4);
  return o;
}

fn wcTop(layer: i32, P: vec3f, Ng: vec3f, sc: f32, dPx: vec3f, dPy: vec3f) -> WcLayer {
  let uv = P.xy * sc;
  var o: WcLayer;
  o.alb = textureSampleGrad(tGround, sW, uv, layer, dPx.xy * sc, dPy.xy * sc);
  let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.xy * sc, dPy.xy * sc).xyz * 2.0 - 1.0;
  o.nrm = normalize(vec3f(t.xy + Ng.xy, abs(t.z) * Ng.z) + Ng * 1e-4);
  return o;
}

fn grit(P: vec3f, N: vec3f, dist: f32, foot: f32) -> vec4f {
  let fade = 1.0 - smoothstep(40.0, 75.0, dist);
  if (fade <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let q = P - floor(P / 256.0) * 256.0;
  let h = wcHash33(floor(q * 95.0));
  let grainVis = fade * (1.0 - smoothstep(0.006, 0.03, foot));
  var a = 1.0;
  if (h.x < 0.2) { a = 0.48; }
  else if (h.x > 0.84) { a = 1.40; }
  else if (h.x > 0.66) { a = 1.12; }
  let s1 = 9.0;
  let s2 = 37.0;
  let e = 0.004;
  let f0 = wcVn3(q * s1) + 0.45 * wcVn3(q * s2);
  let fx = wcVn3((q + vec3f(e, 0.0, 0.0)) * s1) + 0.45 * wcVn3((q + vec3f(e, 0.0, 0.0)) * s2);
  let fy = wcVn3((q + vec3f(0.0, e, 0.0)) * s1) + 0.45 * wcVn3((q + vec3f(0.0, e, 0.0)) * s2);
  let fz = wcVn3((q + vec3f(0.0, 0.0, e)) * s1) + 0.45 * wcVn3((q + vec3f(0.0, 0.0, e)) * s2);
  var g = (vec3f(fx, fy, fz) - vec3f(f0)) / e;
  g = g - N * dot(g, N);
  let reliefVis = fade * (1.0 - smoothstep(0.02, 0.12, foot));
  return vec4f(-g * 0.012 * reliefVis, mix(1.0, a, grainVis * 0.4));
}

@fragment
fn fsTerrain(i: WOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let dPx = dpdx(P);
  let dPy = dpdy(P);
  let matId = i.matUV.x;
  if (matId > 3.5) { discard; }

  let Ng = normalize(i.N);
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let foot = max(F.camRight.w * dist, 1e-4);
  let wet = wcSat(i.matUV.w);
  let slope = 1.0 - wcSat(Ng.z);
  let nMacro = wcFb2(P.xy * 0.021 + vec2f(P.z * 0.013, 0.0));
  let nMeso = wcVn2(P.xy * 0.19 + vec2f(P.z * 0.07));

  var w = vec4f(wcSat(1.0 - abs(matId)), wcSat(1.0 - abs(matId - 1.0)), wcSat(1.0 - abs(matId - 2.0)), wcSat(1.0 - abs(matId - 3.0)));
  let cliff = smoothstep(0.46, 0.66, slope + (nMacro - 0.5) * 0.3);
  w.x = max(w.x, cliff);
  w.y = w.y * (1.0 - cliff * 0.7);
  w.z = w.z * (1.0 - cliff);
  let snowLine = smoothstep(1385.0, 1435.0, P.z - nMacro * 28.0);
  let ledge = 1.0 - smoothstep(0.32, 0.58, slope);
  w.x += w.w * (1.0 - snowLine * ledge);
  w.w = snowLine * ledge * max(w.w, smoothstep(0.3, 0.6, nMeso + 0.25));
  w = w / max(w.x + w.y + w.z + w.w, 1e-4);

  var b = pow(abs(Ng), vec3f(4.0));
  b = b / max(b.x + b.y + b.z, 1e-5);
  b = select(b, vec3f(0.0), b < vec3f(0.03));
  b = b / max(b.x + b.y + b.z, 1e-5);

  var alb = vec3f(0.0);
  var Nm = vec3f(0.0);
  var rough = 0.0;
  if (w.x > 0.01) {
    // Blend 2K scanned photogrammetry cliff strata (tCliffAlb/Nrm layers 0 & 4) + 3-scale rock_face_03 on canyon walls
    // so terrain bedrock and 3D instanced cliff overhangs share the EXACT SAME granite texture, relief, and reflectance!
    let scC = 1.0 / 24.0;
    let cAlb = textureSampleGrad(tCliffAlb, sW, P.zy * scC, 0, dPx.zy * scC, dPy.zy * scC).rgb * b.x
             + textureSampleGrad(tCliffAlb, sW, P.xz * scC, 0, dPx.xz * scC, dPy.xz * scC).rgb * b.y
             + textureSampleGrad(tCliffAlb, sW, P.xy * scC, 0, dPx.xy * scC, dPy.xy * scC).rgb * b.z;
    let cN0  = (textureSampleGrad(tCliffNrm, sW, P.zy * scC, 0, dPx.zy * scC, dPy.zy * scC).rgb * 2.0 - 1.0);
    let cN1  = (textureSampleGrad(tCliffNrm, sW, P.xz * scC, 0, dPx.xz * scC, dPy.xz * scC).rgb * 2.0 - 1.0);
    let cN2  = (textureSampleGrad(tCliffNrm, sW, P.xy * scC, 0, dPx.xy * scC, dPy.xy * scC).rgb * 2.0 - 1.0);
    let cNrm = normalize(
        vec3f(cN0.xy * 2.1 + Ng.zy, max(abs(cN0.z), 0.25) * Ng.x).zyx * b.x +
        vec3f(cN1.xy * 2.1 + Ng.xz, max(abs(cN1.z), 0.25) * Ng.y).xzy * b.y +
        vec3f(cN2.xy * 2.1 + Ng.xy, max(abs(cN2.z), 0.25) * Ng.z) * b.z + Ng * 1e-4
    );
    let gMeso  = wcTri(1, P + vec3f(5.7, -8.3, 3.1) * nMacro, Ng, b, 1.0 / 11.8, dPx, dPy);
    let gMicro = wcTri(1, P, Ng, b, 1.0 / 2.35, dPx, dPy);
    let crack = smoothstep(0.28, 0.72, nMeso);
    let mixTex = mix(mix(cAlb, gMeso.alb.rgb, 0.46), gMicro.alb.rgb, 0.34 + 0.26 * crack);
    let ga = gneiss(mixTex, P, Ng) * 0.88;
    let gn = normalize(cNrm * 1.05 + gMeso.nrm * 0.90 + gMicro.nrm * 0.80);
    alb += ga * w.x;
    Nm += gn * w.x;
    rough += mix(0.80, 0.60, crack) * w.x;
  }
  if (w.y > 0.01) {
    let sMacro = wcTri(2, P + vec3f(13.1, 7.7, 5.3), Ng, b, 1.0 / 16.5, dPx, dPy);
    let s0 = wcTri(2, P, Ng, b, 1.0 / 2.9, dPx, dPy);
    let hb = wcVn3(P * 0.55);
    alb += gneiss(mix(sMacro.alb.rgb, s0.alb.rgb, 0.55), P, Ng) * mix(0.76, 1.14, hb) * w.y;
    Nm += normalize(sMacro.nrm * 0.6 + s0.nrm) * w.y;
    rough += 0.80 * w.y;
  }
  if (w.z > 0.01) {
    // Rich dark Nordic alpine heather, emerald moss & granite gravel (NOT bright mustard yellow!)
    let m0 = wcTop(3, P, Ng, 1.0 / 2.6, dPx, dPy);
    let m1 = wcTop(3, P + vec3f(11.3, 7.1, 0.0), Ng, 1.0 / 17.5, dPx, dPy);
    let heather = wcFb2(P.xy * 0.085 + vec2f(3.7, 9.1));
    let tint = mix(vec3f(0.42, 0.56, 0.34), vec3f(0.58, 0.52, 0.34), smoothstep(0.35, 0.75, heather));
    let tuft = wcVn2(P.xy * 3.7);
    let baseMoss = mix(m0.alb.rgb, m1.alb.rgb, 0.36) * 0.62;
    alb += baseMoss * tint * mix(0.78, 1.14, tuft) * w.z;
    Nm += normalize(m0.nrm + vec3f((tuft - 0.5) * 0.28, (wcVn2(P.yx * 3.1) - 0.5) * 0.28, 0.0)) * w.z;
    rough += 0.88 * w.z;
  }
  if (w.w > 0.01) {
    let sn = wcTop(4, P, Ng, 1.0 / 4.0, dPx, dPy);
    let wd = normalize(vec2f(0.32, 0.95));
    let rip = sin(dot(P.xy, wd) * 3.1 + wcVn2(P.xy * 0.6) * 4.0);
    alb += sn.alb.rgb * vec3f(0.97, 0.98, 1.0) * w.w;
    Nm += normalize(sn.nrm + vec3f(wd * rip * 0.1, 0.0)) * w.w;
    rough += 0.55 * w.w;
  }
  Nm = normalize(Nm + Ng * 1e-3);
  alb *= mix(0.85, 1.12, wcFb2(P.xy * 0.0042));

  let rockW = w.x + w.y;
  if (dist < 75.0 && rockW > 0.05) {
    let g = grit(P, Ng, dist, foot);
    Nm = normalize(Nm + g.xyz * rockW);
    alb *= mix(1.0, g.w, rockW);
  }

  if (wet > 0.001) {
    // Turbulent rocky mountain stream over dark slate cobbles (broken riffle normals, NEVER a glowing white mirror!)
    let rip1 = wcVn2(P.xy * vec2f(3.4, 1.9) + vec2f(0.0, -F.time.x * 2.6)) - 0.5;
    let rip2 = wcVn2(P.xy * vec2f(7.8, 5.1) + vec2f(1.7, -F.time.x * 3.9)) - 0.5;
    let foam = smoothstep(0.76, 0.95, wcVn2(P.xy * 2.3 + vec2f(0.0, -F.time.x * 1.9))) * smoothstep(0.55, 0.85, wet);
    let riverBed = vec3f(0.022, 0.027, 0.032) * (0.70 + 0.55 * wcVn2(P.xy * 3.5));
    alb = mix(alb, mix(alb * 0.42, riverBed, smoothstep(0.35, 0.80, wet)), wet);
    alb = mix(alb, vec3f(0.20, 0.23, 0.25), foam * 0.45);
    rough = mix(rough, 0.46, wet);
    Nm = normalize(Nm + vec3f(rip1 * 0.55, rip2 * 0.55, 0.0) * wet);
  }

  let L = F.sunDir.xyz;
  // Micro-horizon rock fracture self-shadowing so bare canyon cliffs have crisp chiseled crag shadows!
  let microSh = mix(1.0, smoothstep(-0.04, 0.22, dot(Nm, L)), rockW * 0.78);
  let sh = shadowWorld(P, Ng, i.lv.x) * wcPilotCast(P) * microSh;
  var occ = vec2f(1.0);
  if (distance(P, F.pilotMat[3].xyz) < 9.0) { occ = capsuleOcc(P, Nm, 0u); }
  let nv = max(dot(Nm, V), 1e-4);
  let nl = wcSat(dot(Nm, L));
  let f0 = mix(vec3f(0.035), vec3f(0.02), wet);
  let sunC = F.sunE.rgb * sh;
  let flatK = 1.0 + 0.18 * (1.0 - wet) * wcSat(dot(V, L)) * (1.0 - nl);
  var terrSpec = sunSpec(Nm, V, L, f0, rough);
  if (wet > 0.01) { terrSpec = min(terrSpec * 0.22, vec3f(0.025)); }
  else { terrSpec = min(terrSpec, vec3f(0.045)); }
  let direct = sunC * (alb * WC_INV_PI * nl * flatK + terrSpec);
  let skyVis = wcSat(i.lv.y);
  let cav = mix(1.0, wcSat(i.lv.z), 0.7) * occ.x;
  let amb = lift(wcEnvIrrad(Nm) * skyVis, P, Nm, sh);
  let ambD = alb * amb * multiBounceAO(cav, alb);
  let R = reflect(-V, Nm);
  let ao = skyVis * cav;
  let specOcc = wcSat(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao);
  let env = wcEnvSpec(R, rough) * envBRDF(f0, rough, nv) * specOcc;
  var c = direct + ambD + env;

  if (w.w > 0.05 && dist < 140.0) {
    let hs = wcHash33(floor((P - floor(P / 256.0) * 256.0) * 160.0));
    let gn = normalize(Nm + (hs - vec3f(0.5)) * 1.2);
    let gl = pow(wcSat(dot(reflect(-V, gn), L)), 900.0) * step(0.86, hs.z);
    c += sunC * gl * 2.5 * w.w * (1.0 - smoothstep(60.0, 140.0, dist));
  }

  let ambShare = wcSat(wcLuma(ambD + env) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(fjordFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare);
  return o;
}

// =============================================================================
// INSTANCED 3D PHOTOGRAMMETRY LAYERS 2, 3, 4, 5
// Buffer 0 (40 B): p.xyz, n.xyz, a(u, v, kindCode, layerOrHalfWidth)
// Buffer 1 (48 B, instance): iPosScale(xyz, scale), iRotSeed(yaw, pitch, roll, seed), iLight(rgb, farSunVis)
// =============================================================================
struct ProtoVIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) a: vec4f,
};
struct InstIn {
  @location(3) iPosScale: vec4f,
  @location(4) iRotSeed: vec4f,
  @location(5) iLight: vec4f,
};
struct IOut {
  @invariant @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) N: vec3f,
  @location(2) a: vec4f,
  @location(3) cur: vec4f,
  @location(4) prv: vec4f,
  @location(5) sd: vec4f,      // seed01, scale, gust, baseZ
  @location(6) light: vec4f,   // irradR, irradG, irradB, farSunVis
};
struct TreeShOut {
  @builtin(position) pos: vec4f,
  @location(0) a: vec4f,
};

fn wcGrassGust(xy: vec2f, t: f32) -> f32 {
  let wDir = vec2f(0.68, 0.73);
  return smoothstep(0.42, 0.82, wcVn2((xy - wDir * t * 7.5) * vec2f(0.085, 0.12)) * 0.72
                              + wcVn2((xy - wDir * t * 9.2) * 0.29 + vec2f(5.1, 2.3)) * 0.28);
}

fn wcGrassWake(baseP: vec3f, h: f32, t: f32) -> vec3f {
  let pPos = F.pilotMat[3].xyz;
  let rel = baseP - pPos;
  let d2 = dot(rel, rel);
  if (d2 >= 121.0 || h <= 1e-4) { return vec3f(0.0); }
  let d = sqrt(d2);
  let pFwd = normalize(vec3f(F.pilotMat[1].xy, 0.0) + vec3f(0.0, 1e-4, 0.0));
  let rad = normalize(vec3f(rel.xy, 0.0) + vec3f(1e-4, 0.0, 0.0));
  let speedK = clamp(F.flight.x / 42.0, 0.35, 1.35);
  let k = (1.0 - smoothstep(1.2, 11.0, d)) * speedK;
  let flutter = 0.78 + 0.22 * sin(t * 28.0 + baseP.x * 4.5 + baseP.y * 3.2);
  let push = normalize(rad * 0.65 + pFwd * 0.75) * h * 0.82 * k * flutter;
  return vec3f(push.xy, -h * 0.72 * k);
}

fn wcInstBasePos(v: ProtoVIn, i: InstIn, t: f32) -> vec3f {
  let R = wcEulerZYX(i.iRotSeed.x, i.iRotSeed.y, i.iRotSeed.z);
  var q = v.p * i.iPosScale.w;
  if (abs(v.a.z - 6.0) < 0.2) {
    let sd = i.iRotSeed.w;
    let patchH = 0.72 + 0.56 * fract(sd * 7.31);
    let waveH = 0.78 + 0.44 * (0.5 + 0.5 * sin(i.iPosScale.x * 0.41 + 1.7 * sin(i.iPosScale.y * 0.33)));
    q.z *= min(1.42, patchH * waveH);
    q = vec3f(q.xy * (0.82 + 0.42 * fract(sd * 13.7)), q.z);
  }
  var P = i.iPosScale.xyz + R * q;
  if (v.a.z >= 9.5) {
    let h = max(P.z - i.iPosScale.z, 0.0);
    let amp = select(0.0046, 0.0022, v.a.z >= 19.5);
    P += vec3f(
      sin(t * 1.3 + i.iPosScale.x * 0.7) + 0.42 * sin(t * 4.1 + P.x * 1.7 + P.z * 2.1),
      cos(t * 1.1 + i.iPosScale.y * 0.6) + 0.42 * cos(t * 3.7 + P.y * 1.9 + P.z * 1.6),
      0.0
    ) * amp * h;
  }
  return P;
}

@vertex
fn vsInst(v: ProtoVIn, i: InstIn) -> IOut {
  let t = F.time.x;
  let tPrev = t - max(F.time.y, 1e-4);
  let R = wcEulerZYX(i.iRotSeed.x, i.iRotSeed.y, i.iRotSeed.z);
  let scale = i.iPosScale.w;
  var P = wcInstBasePos(v, i, t);
  var Pprev = wcInstBasePos(v, i, tPrev);
  var N = normalize(R * v.n + vec3f(0.0, 0.0, 1e-5));
  var gVal = 0.0;

  // Layer 5: 3D wind-bent alpine grass tufts — pixel-min AA blade width + wind gusts + wingsuit wake
  if (abs(v.a.z - 6.0) < 0.2) {
    let localT = vec3f(-v.n.y, v.n.x, 0.0) / max(length(v.n.xy), 1e-4);
    let T = normalize(R * localT);
    let W0 = v.a.w * scale;
    let sgnW = select(-1.0, 1.0, W0 >= 0.0);
    P -= T * W0;
    Pprev -= T * W0;
    let toCam = F.camPos.xyz - P;
    let d = max(length(toCam), 0.1);
    let W = abs(W0) * mix(0.68, 1.0, smoothstep(2.0, 9.0, d));
    let F_ = normalize(cross(toCam / d, vec3f(0.0, 0.0, 1.0)) + vec3f(1e-4, 0.0, 0.0));
    let tt = normalize(T + F_ * select(-0.78, 0.78, dot(T, F_) >= 0.0));
    let minW = d * F.camRight.w * 0.62 * (1.0 - 0.72 * v.a.x + 0.34 * v.a.x * smoothstep(4.0, 10.0, d) * smoothstep(65.0, 35.0, d));
    let wFinal = max(W, minW);
    let h = max(P.z - i.iPosScale.z, 0.0);
    let windFlut = vec3f(
      sin(t * 2.4 + i.iPosScale.x * 0.7 + i.iPosScale.y * 0.4) + 0.45 * sin(t * 5.2 + i.iPosScale.y * 1.7),
      cos(t * 1.9 + i.iPosScale.y * 0.6) + 0.40 * sin(t * 6.1 + i.iPosScale.x * 2.1),
      0.0
    ) * h * h * 0.09;
    gVal = wcGrassGust(i.iPosScale.xy, t);
    let gustFade = 1.0 - smoothstep(55.0, 110.0, d);
    let gustPush = vec2f(0.68, 0.73) * gVal * (0.28 + 0.08 * sin(t * 8.5 + i.iPosScale.x * 1.3 + i.iPosScale.y * 0.9)) * gustFade;
    let gustOff = vec3f(gustPush * h, -0.38 * dot(gustPush, gustPush) * h);
    let wakeOff = wcGrassWake(i.iPosScale.xyz, h, t);
    let totOff = tt * sgnW * wFinal + windFlut + gustOff + wakeOff;
    P += totOff;
    Pprev += tt * sgnW * wFinal + windFlut * 0.92 + gustOff * 0.92 + wakeOff * 0.85;
  }

  // Layer 3: Animated backlit windsock wave flutter (kind == 9.3, a.x in 0..1 along sock)
  if (abs(v.a.z - 9.3) < 0.08) {
    let tW = t * 7.4 + i.iPosScale.x * 1.7;
    let ph = v.a.x * 5.0 - tW;
    let k = v.a.x * (0.30 + 0.70 * v.a.x);
    let dY = k * (0.12 * sin(ph + v.a.y * 1.6) + 0.045 * sin(ph * 2.0 + v.a.y * 6.5 + 1.0));
    let dZ = k * (0.045 * cos(ph * 1.35 + v.a.y * 2.2));
    let dd = (k * (0.60 * cos(ph + v.a.y * 1.6) + 0.45 * cos(ph * 2.0 + v.a.y * 6.5 + 1.0)) + 0.14 * sin(ph + v.a.y * 1.6));
    P += R * vec3f(0.0, dY, dZ) * scale;
    let tWp = tPrev * 7.4 + i.iPosScale.x * 1.7;
    let php = v.a.x * 5.0 - tWp;
    let dYp = k * (0.12 * sin(php + v.a.y * 1.6) + 0.045 * sin(php * 2.0 + v.a.y * 6.5 + 1.0));
    let dZp = k * (0.045 * cos(php * 1.35 + v.a.y * 2.2));
    Pprev += R * vec3f(0.0, dYp, dZp) * scale;
    N = normalize(N + R * vec3f(dd * 0.45, 0.0, 0.24 * k * cos(ph * 1.35)));
  }

  var o: IOut;
  let wp = vec4f(P, 1.0);
  o.pos = F.vp * wp;
  o.P = P;
  o.N = N;
  o.a = v.a;
  o.cur = F.vpNoJitter * wp;
  o.prv = F.vpPrev * vec4f(Pprev, 1.0);
  o.sd = vec4f(i.iRotSeed.w, scale, gVal, i.iPosScale.z);
  o.light = i.iLight;
  return o;
}

@vertex
fn vsInstNear(v: ProtoVIn, i: InstIn) -> @builtin(position) vec4f {
  return F.sunNearVP * vec4f(wcInstBasePos(v, i, F.time.x), 1.0);
}
@vertex
fn vsInstWide(v: ProtoVIn, i: InstIn) -> @builtin(position) vec4f {
  return F.sunWideVP * vec4f(wcInstBasePos(v, i, F.time.x), 1.0);
}
@vertex
fn vsTreeShadowNear(v: ProtoVIn, i: InstIn) -> TreeShOut {
  var o: TreeShOut;
  o.pos = F.sunNearVP * vec4f(wcInstBasePos(v, i, F.time.x), 1.0);
  o.a = v.a;
  return o;
}
@vertex
fn vsTreeShadowWide(v: ProtoVIn, i: InstIn) -> TreeShOut {
  var o: TreeShOut;
  o.pos = F.sunWideVP * vec4f(wcInstBasePos(v, i, F.time.x), 1.0);
  o.a = v.a;
  return o;
}
@fragment
fn fsTreeShadow(i: TreeShOut) {
  if (i.a.z >= 9.5 && i.a.z < 19.5) {
    let maxL = max(i32(textureNumLayers(tFoliageAlb)) - 1, 0);
    let ly = clamp(i32(round(i.a.w)), 0, maxL);
    let a = textureSampleLevel(tFoliageAlb, sW, i.a.xy, ly, 0.0).a;
    if (a < 0.08 + 0.84 * wcIgn(i.pos.xy)) { discard; }
  }
}

// =============================================================================
// LAYER 2: INSTANCED 3D PHOTOGRAMMETRY CLIFF OVERHANGS (fsCliff)
// =============================================================================
@fragment
fn fsCliff(i: IOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let G = normalize(i.N);
  let uv = i.a.xy;
  let maxL = max(i32(textureNumLayers(tCliffAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, maxL);
  let M3 = wcFrameOf(P, G, uv);

  let duvX_c = dpdx(uv);
  let duvY_c = dpdy(uv);
  let dPX_c = dpdx(P);
  let dPY_c = dpdy(P);
  let uvRateX = length(duvX_c) / max(length(dPX_c), 1e-4);
  let uvRateY = length(duvY_c) / max(length(dPY_c), 1e-4);
  let stretchW = 1.0 - smoothstep(0.004, 0.018, min(uvRateX, uvRateY));
  var tx = textureSample(tCliffAlb, sW, uv, ly).rgb;
  var tn = textureSample(tCliffNrm, sW, uv, ly).rgb * 2.0 - 1.0;
  if (stretchW > 0.01) {
    let scT = 1.0 / 11.5;
    let bT = pow(abs(G), vec3f(4.0));
    let bS = bT / max(bT.x + bT.y + bT.z, 1e-5);
    let triAlb = textureSampleGrad(tCliffAlb, sW, P.zy * scT, ly, dPX_c.zy * scT, dPY_c.zy * scT).rgb * bS.x
               + textureSampleGrad(tCliffAlb, sW, P.xz * scT, ly, dPX_c.xz * scT, dPY_c.xz * scT).rgb * bS.y
               + textureSampleGrad(tCliffAlb, sW, P.xy * scT, ly, dPX_c.xy * scT, dPY_c.xy * scT).rgb * bS.z;
    let triNrm = (textureSampleGrad(tCliffNrm, sW, P.zy * scT, ly, dPX_c.zy * scT, dPY_c.zy * scT).rgb * bS.x
               +  textureSampleGrad(tCliffNrm, sW, P.xz * scT, ly, dPX_c.xz * scT, dPY_c.xz * scT).rgb * bS.y
               +  textureSampleGrad(tCliffNrm, sW, P.xy * scT, ly, dPX_c.xy * scT, dPY_c.xy * scT).rgb * bS.z) * 2.0 - 1.0;
    tx = mix(tx, triAlb, stretchW);
    tn = mix(tn, triNrm, stretchW);
  }
  var N = normalize(M3 * vec3f(tn.xy * 1.45, max(tn.z, 0.15)));
  let cav = 0.42 + 0.58 * wcSat(tn.z);

  // Close-up < 75 m triplanar rock_face_03 micro-relief overlay
  let qScale = 1.0 / 2.4;
  let gx = dpdx(P) * qScale * F.camUp.w;
  let gy = dpdy(P) * qScale * F.camUp.w;
  let nearW = 1.0 - smoothstep(22.0, 75.0, dist);
  let det = wcTriRockDetail(P + vec3f(i.sd.x * 7.0), N, nearW, qScale, gx, gy);
  N = det.xyz;
  let dl = det.w;

  // Unified Nordic gneiss/granite stone calibration matching fsTerrain 1:1 in hue & brightness!
  let lu = wcLuma(tx);
  let deepCrev = smoothstep(0.36, 0.06, lu / 0.22);
  var alb = min(gneiss(tx, P, N) * (0.94 + 0.16 * i.sd.x) * dl, vec3f(0.36));
  alb *= 1.0 - 0.16 * deepCrev;

  // Alpine olive heather / moss / high-summit snow settling on upward ledges (matching fsTerrain tundra!)
  let topLedge = smoothstep(0.68, 0.94, N.z);
  let nTop = wcVn2(P.xy * 0.45);
  let snowBand = smoothstep(1385.0, 1435.0, P.z - nTop * 24.0);
  let ledgeCol = mix(
    mix(vec3f(0.09, 0.11, 0.065), vec3f(0.14, 0.13, 0.085), nTop),
    vec3f(0.76, 0.79, 0.84),
    snowBand
  );
  alb = mix(alb, ledgeCol, topLedge * mix(0.45, 0.80, snowBand));

  let nl = wcSat(dot(N, L));
  let microSh = smoothstep(-0.05, 0.18, dot(N, L));
  let sh = shadowWorld(P, G, i.light.w) * wcPilotCast(P) * microSh;
  let nv = max(dot(N, V), 0.03);
  // Match fsTerrain's exact wcEnvIrrad(N) * skyVis + multiBounceAO lighting model so cliff scans fuse seamlessly into walls!
  let skyVis = clamp(0.52 + 0.36 * N.z + 0.14 * wcLuma(i.light.rgb), 0.32, 0.95);
  let li = lift(wcEnvIrrad(N) * skyVis, P, N, sh);
  let cavAO = mix(0.68, 1.0, wcSat(tn.z));
  let am = alb * li * multiBounceAO(cavAO, alb);
  let rough = mix(0.78, 0.56, topLedge * snowBand);
  let f0 = vec3f(0.035);
  let cliffSpec = min(sunSpec(N, V, L, f0, rough), vec3f(0.045));
  let direct = (alb * WC_INV_PI * nl + cliffSpec) * E * sh;
  let ao = skyVis * cavAO;
  let specOcc = wcSat(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao);
  let env = wcEnvSpec(reflect(-V, N), rough) * envBRDF(f0, rough, nv) * specOcc;
  let c = direct + am + env;

  let ambShare = wcSat(wcLuma(am + env) / max(wcLuma(c), 1e-5));
  let cl = wcClose(P);
  // Keep close-wall motion blur halved while avoiding VEL_TAG.PILOT (0.985) / SPRAY (0.970)
  let velTag = select(1.0, min(1.0 - 0.58 * cl, 0.94), cl > 0.015);
  var o: FO;
  o.color = vec4f(fjordFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), velTag, ambShare);
  return o;
}

// =============================================================================
// LAYER 3: INSTANCED 3D SCANNED BOULDERS (fsRock) & HUMAN-SCALE PROPS (fsMisc)
// =============================================================================
@fragment
fn fsRock(i: IOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let G = normalize(i.N);
  let uv = i.a.xy;
  let maxL = max(i32(textureNumLayers(tPropAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, min(maxL, 2));
  let M3 = wcFrameOf(P, G, uv);

  let tx = textureSample(tPropAlb, sW, uv, ly).rgb;
  let tn = textureSample(tPropNrm, sW, uv, ly).rgb * 2.0 - 1.0;
  var N = normalize(M3 * vec3f(tn.xy * 1.25, max(tn.z, 0.15)));
  let cav = 0.50 + 0.50 * wcSat(tn.z);

  // < 60 m triplanar rock_face_03 micro-detail
  let qScale = 1.0 / 2.1;
  let gx = dpdx(P) * qScale * F.camUp.w;
  let gy = dpdy(P) * qScale * F.camUp.w;
  let nearW = 1.0 - smoothstep(18.0, 60.0, dist);
  let det = wcTriRockDetail(P + vec3f(i.sd.x * 5.0), N, nearW, qScale, gx, gy);
  N = det.xyz;

  var alb = gneiss(tx, P, N) * (0.78 + 0.34 * fract(i.sd.x * 7.3)) * det.w;
  // Ledge dust / alpine moss / snow on top, dark ground-contact cavity at foot
  let topW = smoothstep(0.42, 0.92, N.z);
  let snowBand = smoothstep(1385.0, 1435.0, P.z);
  let topCol = mix(vec3f(0.26, 0.23, 0.15), vec3f(0.76, 0.79, 0.84), snowBand);
  alb = mix(alb, topCol, topW * 0.42);
  let footCav = 1.0 - 0.52 * smoothstep(0.22, -0.48, G.z);
  alb *= footCav;

  let nl = wcSat(dot(N, L));
  let sh = shadowWorld(P, G, i.light.w) * wcPilotCast(P);
  let nv = max(dot(N, V), 0.03);
  let envN = wcEnvIrrad(N);
  let baseAmb = select(envN, i.light.rgb, wcLuma(i.light.rgb) > 0.005);
  let am = alb * lift(baseAmb, P, N, sh) * cav * (0.45 + 0.55 * footCav);
  let f0 = vec3f(0.035);
  let rough = 0.80;
  let direct = (alb * WC_INV_PI * nl + sunSpec(N, V, L, f0, rough)) * E * sh;
  let env = wcEnvSpec(reflect(-V, N), rough) * envBRDF(f0, rough, nv) * cav * 0.75;
  let c = direct + am + env;

  let ambShare = wcSat(wcLuma(am + env) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(fjordFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare);
  return o;
}

// Procedural SDF yellow/black Nordic chevron warning sign
fn wcChevronPlate(uv: vec2f, px: f32) -> vec3f {
  let p = uv * 2.0 - vec2f(1.0);
  let x = p.x + abs(p.y) * 0.66;
  let arrow = smoothstep(-0.12 - px, -0.12 + px, x) * (1.0 - smoothstep(0.34 - px, 0.34 + px, x));
  let rim = max(smoothstep(0.84 - px, 0.84 + px, abs(p.x)), smoothstep(0.86 - px, 0.86 + px, abs(p.y)));
  let dirt = wcFb2(p * vec2f(6.5, 3.5) + vec2f(3.0, 7.0));
  let yellow = vec3f(0.68, 0.39, 0.018) * (0.80 + 0.34 * dirt);
  return mix(yellow, vec3f(0.016, 0.016, 0.018), max(arrow, rim) * 0.95);
}

@fragment
fn fsMisc(i: IOut, @builtin(front_facing) ff: bool) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  var G = normalize(i.N);
  if (!ff) { G = -G; }
  var N = G;
  let uv = i.a.xy;
  let kind = i.a.z;
  let maxL = max(i32(textureNumLayers(tPropAlb)) - 1, 0);
  let M3 = wcFrameOf(P, G, uv);

  var alb = vec3f(0.22, 0.19, 0.16);
  var rough = 0.72;
  var f0 = vec3f(0.04);
  var trans = vec3f(0.0);
  var glow = 1.0;
  let duvX = dpdx(uv) * F.camUp.w;
  let duvY = dpdy(uv) * F.camUp.w;

  if (abs(kind - 9.3) < 0.08) {
    // Animated backlit windsock: vibrant orange & white nylon bands
    let bandIdx = i32(floor(clamp(uv.x, 0.0, 0.999) * 5.0));
    let isOrange = (bandIdx % 2) == 0;
    let seam = 1.0 - smoothstep(0.015, 0.045, abs(fract(uv.x * 5.0) - 0.5) * 2.0);
    let weave = 0.94 + 0.12 * wcVn2(uv * vec2f(95.0, 48.0));
    let weather = 0.84 + 0.24 * wcFb2(uv * vec2f(6.0, 4.0) + vec2f(i.sd.x * 13.0));
    alb = select(vec3f(0.84, 0.81, 0.74), vec3f(0.84, 0.20, 0.022), isOrange) * weave * weather;
    alb *= 1.0 - 0.32 * seam;
    rough = 0.68;
    f0 = vec3f(0.035);
    trans = alb * select(vec3f(0.75, 0.72, 0.66), vec3f(1.25, 0.65, 0.25), isOrange) * 0.85;
  } else if (abs(kind - 2.0) < 0.25) {
    // Weathered timber planks (launch platform, pier, guard posts)
    let ly = clamp(select(3, i32(round(i.a.w)), i.a.w > 0.5), 0, maxL);
    let tx = textureSampleGrad(tPropAlb, sW, uv, ly, duvX, duvY).rgb;
    let tn = textureSampleGrad(tPropNrm, sW, uv, ly, duvX, duvY).rgb * 2.0 - 1.0;
    N = normalize(M3 * vec3f(tn.xy * 1.15, max(tn.z, 0.2)));
    let silver = smoothstep(0.35, 0.78, wcFb2(P.xy * 1.8 + vec2f(P.z * 0.6)));
    alb = mix(tx, vec3f(wcLuma(tx)) * vec3f(0.95, 0.93, 0.90), silver * 0.45) * (0.82 + 0.30 * i.sd.x);
    rough = 0.84;
  } else if (abs(kind - 2.5) < 0.25) {
    // Rusty / galvanized steel beams & guardrails
    let ly = clamp(select(4, i32(round(i.a.w)), i.a.w > 0.5), 0, maxL);
    let tx = textureSampleGrad(tPropAlb, sW, uv, ly, duvX, duvY).rgb;
    let tn = textureSampleGrad(tPropNrm, sW, uv, ly, duvX, duvY).rgb * 2.0 - 1.0;
    N = normalize(M3 * vec3f(tn.xy * 1.1, max(tn.z, 0.2)));
    let rust = smoothstep(0.48, 0.76, wcFb2(P.xy * 1.4 + vec2f(P.z * 1.2)) + (tx.r - tx.b) * 0.7);
    alb = mix(tx * 0.35, vec3f(0.18, 0.075, 0.032) * (0.7 + 0.6 * wcLuma(tx)), rust);
    f0 = mix(vec3f(0.46, 0.47, 0.48), vec3f(0.05), rust * 0.85);
    rough = mix(0.36, 0.78, rust);
  } else {
    // Painted human-scale props (kind == 3.0): 1=yellow chevron, 2=Nordic red boathouse, 3=orange marker sphere
    let sub = i32(round(i.a.w));
    if (sub == 1) {
      let px = max(dist * F.camRight.w * 2.0, 0.008);
      alb = wcChevronPlate(uv, px);
      rough = 0.40;
      glow = 1.65;
    } else if (sub == 2) {
      let woodLy = clamp(3, 0, maxL);
      let wTx = textureSampleGrad(tPropAlb, sW, uv * vec2f(2.0, 2.0), woodLy, duvX * 2.0, duvY * 2.0).rgb;
      let wTn = textureSampleGrad(tPropNrm, sW, uv * vec2f(2.0, 2.0), woodLy, duvX * 2.0, duvY * 2.0).rgb * 2.0 - 1.0;
      N = normalize(M3 * vec3f(wTn.xy * 0.9, max(wTn.z, 0.25)));
      let trim = step(0.455, abs(uv.x - 0.5));
      let plank = 0.86 + 0.24 * smoothstep(0.06, 0.18, fract(uv.x * 10.0));
      let faluRed = vec3f(0.36, 0.052, 0.030) * (0.65 + 0.85 * wcLuma(wTx)) * plank;
      alb = mix(faluRed, vec3f(0.76, 0.75, 0.71) * (0.85 + 0.25 * wcLuma(wTx)), trim);
      rough = mix(0.76, 0.58, trim);
    } else if (sub == 3) {
      let eqSeam = 1.0 - smoothstep(0.015, 0.04, abs(uv.y - 0.5));
      alb = vec3f(0.88, 0.21, 0.022) * (1.0 - 0.30 * eqSeam);
      rough = 0.28;
      f0 = vec3f(0.05);
      glow = 1.25;
    } else {
      alb = vec3f(0.28, 0.30, 0.33) * (0.82 + 0.32 * i.sd.x);
      rough = 0.52;
    }
  }

  let nl = dot(N, L);
  let sh = shadowWorld(P, G, i.light.w) * wcPilotCast(P);
  let nv = max(dot(N, V), 0.03);
  let baseAmb = select(wcEnvIrrad(N), i.light.rgb, wcLuma(i.light.rgb) > 0.005);
  let am = alb * lift(baseAmb, P, N, sh) * glow;
  var direct = (alb * WC_INV_PI * wcSat(nl) + sunSpec(N, V, L, f0, rough)) * E * sh;
  if (wcLuma(trans) > 0.001) {
    let backGlow = pow(wcSat(dot(-V, L)), 4.0);
    direct += trans * WC_INV_PI * (0.45 * wcSat(-nl) + 1.35 * backGlow) * E * sh;
  }
  let env = wcEnvSpec(reflect(-V, N), rough) * envBRDF(f0, rough, nv) * 0.82;
  let c = direct + am + env;

  let ambShare = wcSat(wcLuma(am + env) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(fjordFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare);
  return o;
}

// =============================================================================
// LAYER 4: INSTANCED 3D SCANNED NORDIC PINES, FIRS & SHRUBS (fsTreeZ + fsTree)
// =============================================================================
fn wcNordicNeedleColor(tx: vec3f, uv: vec2f, seed: f32) -> vec3f {
  let varN = wcVn2(uv * 28.0 + vec2f(seed * 53.0));
  var a = tx * mix(vec3f(0.84, 0.94, 0.96), vec3f(1.12, 1.02, 0.86), seed * seed) * (0.82 + 0.34 * fract(seed * 13.7));
  let lu = wcLuma(a);
  a = mix(vec3f(lu) * vec3f(0.76, 1.04, 0.72), a, 0.62);
  return a * mix(vec3f(0.84, 0.90, 0.94), vec3f(1.18, 1.10, 0.92), varN);
}

// Pass A — Depth Cutout Prepass (colorWriteMask = 0, depthWrite = true, depthCompare = 'greater')
@fragment
fn fsTreeZ(i: IOut) {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let V = normalize(F.camPos.xyz - P);
  let uv = i.a.xy;
  let gx = dpdx(uv) * F.camUp.w;
  let gy = dpdy(uv) * F.camUp.w;
  let G = normalize(cross(dpdx(P), dpdy(P)) + vec3f(0.0, 0.0, 1e-5));
  if (i.a.z >= 19.5) { return; } // opaque trunk/bark writes depth directly
  let maxL = max(i32(textureNumLayers(tFoliageAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, maxL);
  let mo = smoothstep(1.5, 9.0, length(wcVel(i.cur, i.prv) * F.res.xy) * 0.5);
  let gk = mix(0.40, 0.82, mo);
  let t = textureSampleGrad(tFoliageAlb, sW, uv, ly, gx * gk, gy * gk);
  let dim = vec2f(textureDimensions(tFoliageAlb));
  let mip = max(0.0, 0.5 * log2(max(max(dot(gx, gx), dot(gy, gy)) * dim.x * dim.y, 1e-6)));
  let graze = smoothstep(0.10, 0.34, abs(dot(G, V)));
  var cov = min(t.a * (1.0 + 0.24 * mip), 1.0) * graze;
  // Close-up needle/leaf edge breakup when close to camera
  if (mip < 0.8) {
    let brk = wcVn2(uv * 220.0 + vec2f(i.sd.x * 31.0));
    cov *= mix(0.82 + 0.36 * brk, 1.0, smoothstep(0.1, 0.8, mip));
  }
  let thr = mix(0.46, mix(0.32 + 0.38 * noiseT(i.pos.xy), 0.40 + 0.12 * noiseT(i.pos.xy), mo), wcSat(mip * 0.65 + 0.15));
  if (cov < thr) { discard; }
}

// Pass B — Foliage Color Pass (depthCompare = 'equal', depthWrite = false) + Bark Path
@fragment
fn fsTree(i: IOut, @builtin(front_facing) ff: bool) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let uv = i.a.xy;
  let gx = dpdx(uv) * F.camUp.w;
  let gy = dpdy(uv) * F.camUp.w;
  var G = normalize(cross(dpdx(P), dpdy(P)) + vec3f(0.0, 0.0, 1e-5));
  if (dot(G, V) < 0.0) { G = -G; }
  let M = wcFrameOf(P, G, uv);
  let seed = i.sd.x;

  // Opaque bark (kind >= 19.5)
  if (i.a.z >= 19.5) {
    let maxP = max(i32(textureNumLayers(tPropAlb)) - 1, 0);
    let ly = clamp(select(5, i32(round(i.a.w)), i.a.w >= 0.0), 0, maxP);
    let G2 = normalize(i.N);
    let M2 = mat3x3f(M[0], M[1], G2);
    let t = textureSampleGrad(tPropAlb, sW, uv, ly, gx, gy).rgb;
    let n = textureSampleGrad(tPropNrm, sW, uv, ly, gx, gy).rgb * 2.0 - 1.0;
    let N = normalize(M2 * vec3f(n.xy * 1.2, max(n.z, 0.2)));
    let alb = t * (0.78 + 0.36 * seed);
    let sh = shadowWorld(P, G2, i.light.w) * wcPilotCast(P);
    let ao = 0.55 + 0.45 * wcSat(n.z);
    let baseAmb = select(wcEnvIrrad(N), i.light.rgb, wcLuma(i.light.rgb) > 0.005);
    let am = alb * lift(baseAmb, P, N, sh) * ao;
    let c = (alb * WC_INV_PI * wcSat(dot(N, L)) + sunSpec(N, V, L, vec3f(0.035), 0.82)) * E * sh + am;
    var fo: FO;
    fo.color = vec4f(fjordFog(c, P), 1.0);
    fo.vel = vec4f(wcVel(i.cur, i.prv), 1.0, wcSat(wcLuma(am) / max(wcLuma(c), 1e-5)));
    return fo;
  }

  // Scanned foliage cards (kind 10..19)
  let maxL = max(i32(textureNumLayers(tFoliageAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, maxL);
  let mo = smoothstep(1.5, 9.0, length(wcVel(i.cur, i.prv) * F.res.xy) * 0.5);
  let gk = mix(0.40, 0.82, mo);
  let t = textureSampleGrad(tFoliageAlb, sW, uv, ly, gx * gk, gy * gk);
  let dim = vec2f(textureDimensions(tFoliageAlb));
  let mip = max(0.0, 0.5 * log2(max(max(dot(gx, gx), dot(gy, gy)) * dim.x * dim.y, 1e-6)));
  let q = textureSampleGrad(tFoliageNrm, sW, uv, ly, gx * 0.45, gy * 0.45);
  let xy = q.xy * 2.0 - 1.0;
  let U = M[0];
  let W = -M[1];
  var N = normalize(U * xy.x + W * xy.y + normalize(cross(U, W) + vec3f(0.0, 0.0, 1e-5)) * sqrt(max(1.0 - dot(xy, xy), 0.04)));
  if (dot(N, V) < 0.0) { N = -N; }

  // Spherical crown normal blend at distance + crown self-shadowing
  let wh = smoothstep(55.0, 130.0, dist);
  let crownN = normalize(normalize(i.N) + V * 0.40 * wh);
  let S = normalize(N * 0.62 + crownN * 0.55);
  let selfSh = mix(1.0, 0.32 + 0.68 * smoothstep(-0.65, 0.42, dot(crownN, L)), wh);

  let alb = clamp(wcNordicNeedleColor(t.rgb, uv, seed) * vec3f(0.76, 0.86, 0.68), vec3f(0.012), vec3f(0.16));
  let tr = alb * vec3f(1.25, 1.35, 0.48);
  let ao = clamp(q.z * 1.25, 0.22, 1.0) * (0.55 + 0.45 * wcSat((P.z - i.sd.w) / max(8.0 * i.sd.y, 2.0)));
  let thin = smoothstep(0.22, 0.88, 1.0 - abs(dot(normalize(i.N), V)));
  let sh = shadowWorld(P, vec3f(0.0, 0.0, 1.0), i.light.w) * wcPilotCast(P);
  let nl = dot(N, L);

  let skyFill = wcEnvIrrad(normalize(S + vec3f(0.0, 0.0, 0.65)));
  let baseAmb = mix(skyFill, select(skyFill, i.light.rgb, wcLuma(i.light.rgb) > 0.005), 0.55);
  let am = alb * lift(baseAmb, P, S, sh) * mix(ao, max(ao, 0.62), 0.55);
  let Es = E * sh * selfSh;
  var c = (alb * wcSat(dot(S, L) * 0.85 + 0.15) * smoothstep(-0.35, 0.25, nl) * 1.30
         + tr * wcSat(-nl * 0.8 + 0.25) * mix(0.55, 1.05, thin)
         + tr * mix(0.20, 1.30, thin) * pow(wcSat(dot(-V, L)), 5.0)) * WC_INV_PI * Es * (0.24 + 0.76 * ao) + am;

  // Mip-attenuated waxy needle sun glint + sky grazing rim
  let gl = wcSat(mip * 0.55);
  c += (min(sunSpec(N, V, L, vec3f(0.04), mix(0.44, 0.62, gl)), vec3f(mix(0.095, 0.015, gl))) * Es
     + baseAmb * (0.014 + 0.09 * pow(1.0 - abs(dot(N, V)), 4.0))) * ao;

  let ambShare = wcSat(wcLuma(am) / max(wcLuma(c), 1e-5)) * 0.6;
  var fo: FO;
  fo.color = vec4f(fjordFog(c, P), 1.0);
  fo.vel = vec4f(wcVel(i.cur, i.prv), VEL_SPRAY_TAG, ambShare);
  return fo;
}

// =============================================================================
// LAYER 5: 42,000+ INSTANCED 3D ALPINE GRASS TUFTS (fsLeaf)
// =============================================================================
@fragment
fn fsLeaf(i: IOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let seed = i.sd.x;
  let hFrac = wcSat(i.a.x);
  let r = i.a.y;

  // Nordic alpine straw, olive-heath, bleached seed tips in natural drifts
  let dr = wcVn2(P.xy * 0.14 + vec2f(3.0));
  let mo = wcVn2(P.xy * 0.45 + vec2f(20.0));
  let gp = wcVn2(P.xy * 0.068 + vec2f(41.0, 7.0));
  var alb = mix(vec3f(0.42, 0.39, 0.31), vec3f(0.28, 0.27, 0.20), seed);
  alb = mix(alb, vec3f(0.32, 0.30, 0.23), smoothstep(0.38, 0.72, dr) * 0.82);
  alb = mix(alb, vec3f(0.18, 0.22, 0.11), smoothstep(0.48, 0.80, gp) * (0.45 + 0.35 * seed));
  let nf = smoothstep(4.0, 22.0, dist);
  alb = mix(alb, vec3f(0.54, 0.50, 0.42), step(0.80, r) * mix(0.82, 0.35, nf) * smoothstep(0.45, 0.95, hFrac));
  alb = mix(alb, vec3f(0.24, 0.16, 0.09), step(r, 0.12) * 0.62);
  alb = mix(alb, vec3f(0.16, 0.19, 0.09), smoothstep(0.60, 0.85, mo) * (1.0 - 0.72 * hFrac) * 0.75);

  let tuft = wcVn2(P.xy * 2.2 + vec2f(7.0)) * 0.62 + wcVn2(P.xy * 5.7 + vec2f(3.0)) * 0.38;
  alb *= mix(0.74 + 0.50 * fract(r * 17.3), 0.96, nf * 0.72)
       * mix(1.0, mix(0.38, 1.42, smoothstep(0.28, 0.70, tuft)), smoothstep(2.0, 10.0, dist) * mix(0.92, 0.58, hFrac))
       * mix(vec3f(0.52, 0.52, 0.45), vec3f(1.05), smoothstep(0.0, 0.55, hFrac));

  // Gust sheen brightness shift as bent blades show pale underside
  alb *= 1.0 + (i.sd.z - 0.30) * 0.42 * smoothstep(0.15, 0.75, hFrac);

  let ff = smoothstep(10.0, 48.0, dist);
  let ao = mix(0.25 + 0.75 * smoothstep(0.0, 0.75, hFrac), 0.72, ff * 0.70);
  let N = normalize(mix(normalize(i.N), vec3f(0.0, 0.0, 1.0), max(ff * 0.6, nf * 0.45)));
  let nl = dot(N, L);
  let sh = shadowWorld(P, vec3f(0.0, 0.0, 1.0), i.light.w) * wcPilotCast(P);

  let baseAmb = select(wcEnvIrrad(normalize(N + vec3f(0.0, 0.0, 0.7))), i.light.rgb, wcLuma(i.light.rgb) > 0.005);
  let am = alb * lift(baseAmb, P, N, sh) * ao;
  let tr = alb * vec3f(1.05, 0.99, 0.86);
  var c = (alb * wcSat(nl * 0.8 + 0.2) + tr * wcSat(-nl * 0.8 + 0.2) * 1.05 + tr * 0.45 * pow(wcSat(dot(-V, L)), 6.0))
        * WC_INV_PI * E * sh * mix(0.35, 1.0, ao) + am;
  c += vec3f(0.04) * pow(1.0 - abs(dot(N, V)), 4.0) * E * 0.10 * sh * (1.0 - ff);

  let ambShare = wcSat(wcLuma(am) / max(wcLuma(c), 1e-5)) * 0.6;
  var fo: FO;
  fo.color = vec4f(fjordFog(c, P), 1.0);
  fo.vel = vec4f(wcVel(i.cur, i.prv), 0.72 * (1.0 - 0.35 * wcClose(P)), ambShare);
  return fo;
}

// =============================================================================
// LAYER 6: SHUTTER-INTEGRATED CROSS-CANYON WARNING STEEL CABLES (vsWire/fsWire)
// Vertex (40 B): p.xyz, tangent.xyz, a(uAlong, sagFrac, kind, signedRadiusM)
// =============================================================================
struct WireVIn {
  @location(0) p: vec3f,
  @location(1) tangent: vec3f,
  @location(2) a: vec4f,
};
struct WireOut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) T: vec3f,
  @location(2) s: f32,
  @location(3) k: vec3f, // x = half-width px, y = coverage energy, z = uAlong
};

@vertex
fn vsWire(v: WireVIn) -> WireOut {
  let e = F.camPos.xyz - v.p;
  let dist = length(e);
  let A = F.vpNoJitter * vec4f(v.p, 1.0);
  let B = F.vpPrev * vec4f(v.p, 1.0);
  let T = normalize(v.tangent + vec3f(1e-5, 0.0, 0.0));
  let C = F.vpNoJitter * vec4f(v.p + T * 0.5, 1.0);
  let u = max(A.w, 0.08) * F.camRight.w;
  var motionPx = 0.0;
  if (A.w > 0.3 && B.w > 0.3 && C.w > 0.3) {
    let d = (A.xy / A.w - B.xy / B.w) * F.res.xy * 0.5 * F.time.z;
    let tg = (C.xy / C.w - A.xy / A.w) * F.res.xy;
    motionPx = min(abs(d.x * tg.y - d.y * tg.x) / max(length(tg), 1e-4), 60.0);
  }
  let truePxHalfW = abs(v.a.w) / max(u, 1e-6);
  let H = max(max(truePxHalfW, motionPx * 0.5), 0.45);
  let W = H + 1.5;
  let sgn = select(-1.0, 1.0, v.a.w >= 0.0);
  let side = normalize(cross(T, e) + vec3f(0.0, 0.0, 1e-5));
  let wp = v.p + side * sgn * W * u;

  var o: WireOut;
  o.pos = F.vpNoJitter * vec4f(wp, 1.0);
  o.P = v.p;
  o.T = T;
  o.s = sgn * W;
  o.k = vec3f(H, min(truePxHalfW / H, 1.0) * exp(-dist * 0.0014), v.a.x);
  return o;
}

@fragment
fn fsWire(i: WireOut) -> FO {
  wcFragPx = i.pos.xy;
  let s = abs(i.s);
  let cov = smoothstep(-1.5, 1.5, i.k.x - s) - smoothstep(-1.5, 1.5, -i.k.x - s);
  let rawAlpha = wcSat(cov * i.k.y * min(1.4 / max(2.0 * i.k.x, 0.45), 1.6));
  // Perceptual gamma-weighted coverage so thin cables never crawl into beads
  let alpha = wcSat(1.0 - pow(1.0 - 0.82 * rawAlpha, 1.65));
  if (alpha < 0.004) { discard; }

  let V = normalize(F.camPos.xyz - i.P);
  let L = F.sunDir.xyz;
  let T = normalize(i.T);
  // Cylindrical wire normal facing camera/sun
  let N = normalize(V - T * dot(V, T) + vec3f(0.0, 0.0, 1e-4));
  let H = normalize(V + L);
  let th = dot(T, H);
  let spec = pow(sqrt(max(1.0 - th * th, 0.0)), 28.0) * 0.55;
  let sh = shadowWorld(i.P, N, 1.0);
  let steel = vec3f(0.045, 0.048, 0.054);
  let col = (steel * WC_INV_PI * (0.35 + 0.65 * wcSat(dot(N, L))) + vec3f(0.45, 0.46, 0.48) * spec) * F.sunE.rgb * sh
          + steel * wcEnvIrrad(N) * 0.9;
  let fogged = fjordFog(col, i.P);

  var o: FO;
  o.color = vec4f(fogged * alpha, alpha);
  o.vel = vec4f(0.0, 0.0, 1.0, 0.0);
  return o;
}

// =============================================================================
// FJORD SEA (Z = 0)
// =============================================================================
struct SOut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) cur: vec4f,
  @location(2) prv: vec4f,
};

@vertex
fn vsSea(@builtin(vertex_index) vi: u32) -> SOut {
  var c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                          vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let q = c[vi % 6u];
  let ctr = floor(F.camPos.xy / 64.0) * 64.0;
  let wp = vec4f(ctr + q * 9000.0, 0.0, 1.0);
  var o: SOut;
  o.pos = F.vp * wp;
  o.P = wp.xyz;
  o.cur = F.vpNoJitter * wp;
  o.prv = F.vpPrev * wp;
  return o;
}

fn wcSeaStack(k: u32) -> vec4f {
  var s = 3320.0; var o = -74.0; var r = 28.0; var h = 92.0;
  if (k == 1u) { s = 3580.0; o = 92.0; r = 35.0; h = 118.0; }
  else if (k == 2u) { s = 3860.0; o = -115.0; r = 44.0; h = 134.0; }
  else if (k == 3u) { s = 4060.0; o = 68.0; r = 22.0; h = 64.0; }
  return vec4f(wcSpineX(s) + o, s, r, h);
}
fn wcRayStack(P: vec3f, D: vec3f, st: vec4f) -> f32 {
  let rad = st.z * 0.85;
  let oc = P.xy - st.xy;
  let a = dot(D.xy, D.xy);
  if (a < 1e-6) { return 0.0; }
  let bq = dot(oc, D.xy);
  let cq = dot(oc, oc) - rad * rad;
  let disc = bq * bq - a * cq;
  if (disc < 0.0) { return 0.0; }
  let tt = (-bq - sqrt(disc)) / a;
  if (tt < 0.0) { return 0.0; }
  let z = P.z + D.z * tt;
  return 1.0 - smoothstep(st.w * 0.6, st.w * 0.95, z);
}

@fragment
fn fsSea(i: SOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let dXx = dpdx(P.xy);
  let dXy = dpdy(P.xy);
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-3);
  let t = F.time.x;
  let foot = max(max(length(dXx), length(dXy)), 1e-4);
  let storm = F.weather.z;
  let wind = normalize(vec2f(0.32, 0.95));
  let gustN = wcFb2(P.xy * 0.0035 + wind * t * 0.045);
  let gust = wcSat(wcSat((gustN - 0.42) * 2.2) * (0.35 + 0.65 * storm) + F.reserved[1].z);

  let s0 = 1.0 / 42.0;
  let s1 = 1.0 / 13.0;
  let s2 = 1.0 / 3.7;
  let r1 = mat2x2f(0.8, 0.6, -0.6, 0.8);
  let uv0 = P.xy * s0 + wind * t * 0.021;
  let uv1 = r1 * P.xy * s1 + wind * t * 0.057;
  let uv2 = P.xy * s2 - vec2f(wind.y, -wind.x) * t * 0.034 + wind * t * 0.11;
  let w0 = textureSampleGrad(tGroundN, sW, uv0, 6, dXx * s0, dXy * s0);
  let w1 = textureSampleGrad(tGroundN, sW, uv1, 6, r1 * dXx * s1, r1 * dXy * s1);
  let w2 = textureSampleGrad(tGroundN, sW, uv2, 6, dXx * s2, dXy * s2);
  let f0 = 1.0 - smoothstep(42.0 * 0.06, 42.0 * 0.5, foot);
  let f1 = 1.0 - smoothstep(13.0 * 0.06, 13.0 * 0.5, foot);
  let f2 = 1.0 - smoothstep(3.7 * 0.06, 3.7 * 0.5, foot);
  let calmS = mix(0.55, 1.25, gust);
  let a0 = 0.28 * calmS;
  let a1 = 0.20 * calmS;
  let a2 = 0.12 * calmS;
  let sl0 = (w0.xy * 2.0 - 1.0) * a0;
  let sl1 = transpose(r1) * ((w1.xy * 2.0 - 1.0) * a1);
  let sl2 = (w2.xy * 2.0 - 1.0) * a2;
  let d1 = normalize(vec2f(-0.18, -1.0));
  let d2 = normalize(vec2f(0.55, -0.83));
  let k1 = WC_TAU / 96.0;
  let k2 = WC_TAU / 51.0;
  let ph1 = dot(P.xy, d1) * k1 - t * sqrt(9.81 * k1);
  let ph2 = dot(P.xy, d2) * k2 - t * sqrt(9.81 * k2) + 1.7;
  let A1 = 0.55 * (0.6 + storm);
  let A2 = 0.25 * (0.6 + storm);
  let swell = d1 * (A1 * k1 * cos(ph1)) + d2 * (A2 * k2 * cos(ph2));
  let slope = swell + sl0 * f0 + sl1 * f1 + sl2 * f2;
  let height = A1 * sin(ph1) + A2 * sin(ph2) + (w0.z - 0.5) * 0.9 * calmS + (w1.z - 0.5) * 0.5 * calmS;
  let lostVar = ((1.0 - f0) * a0 * a0 + (1.0 - f1) * a1 * a1 + (1.0 - f2) * a2 * a2) * 0.33;
  let rough = clamp(sqrt(0.045 * 0.045 + 2.0 * lostVar), 0.04, 0.5);
  let N = normalize(vec3f(-slope, 1.0));

  let crest = smoothstep(0.55, 1.05, height / max(0.9 * calmS + A1, 0.1) + 0.35 * (w2.z - 0.5));
  var foam = crest * smoothstep(0.25, 0.85, gust) * (0.55 + 0.45 * wcVn2(P.xy * 0.9 + vec2f(t * 0.3)));
  let su = wcTrackSU(P);
  let dShore = wcHalfWidth(su.x) * 0.88 - abs(su.y);
  var surf = exp(-max(dShore, 0.0) / 7.0) * (0.55 + 0.45 * sin(dShore * 0.75 - t * 1.7)) * (1.0 - smoothstep(3920.0, 4280.0, P.y));
  var R = reflect(-V, N);
  R = normalize(vec3f(R.xy, max(R.z, 0.015)));
  let L = F.sunDir.xyz;
  var stackHit = 0.0;
  var stackSun = 1.0;
  for (var k = 0u; k < 4u; k++) {
    let st = wcSeaStack(k);
    let dc = distance(P.xy, st.xy);
    surf = max(surf, exp(-max(dc - st.z * 1.25, 0.0) / 4.0) * (0.6 + 0.4 * sin(dc * 1.1 - t * 2.0)));
    stackHit = max(stackHit, wcRayStack(P, R, st));
    stackSun = min(stackSun, 1.0 - wcRayStack(P, L, st));
  }
  surf = wcSat(surf) * smoothstep(0.25, 0.75, wcVn2(P.xy * 0.35 + vec2f(t * 0.2, 0.0)) + 0.3);
  foam = wcSat(max(foam, surf));

  let nv = max(dot(N, V), 1e-3);
  let Fr = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
  let skyA = wcEnvIrrad(vec3f(0.0, 0.0, 1.0));
  var env = wcCanyonEnv(R, rough, P);
  env = mix(env, vec3f(0.09, 0.08, 0.07) * (F.sunE.rgb * 0.08 + skyA * 0.3), stackHit);
  let sh = shadowWorld(P, vec3f(0.0, 0.0, 1.0), 1.0) * stackSun * wcPilotCast(P);
  let spec = sunSpec(N, V, L, vec3f(0.02), rough) * F.sunE.rgb * sh;
  let back = pow(wcSat(dot(-V, L) * 0.5 + 0.5), 3.0);
  let sss = F.sunE.rgb * sh * vec3f(0.004, 0.022, 0.018) * (0.25 + crest * 1.4) * (0.4 + back);
  let body = skyA * vec3f(0.006, 0.020, 0.024) + sss;
  var c = body * (1.0 - Fr) + env * Fr + spec;
  let foamC = (F.sunE.rgb * sh * wcSat(L.z + 0.25) * WC_INV_PI + skyA) * 0.78;
  c = mix(c, foamC, foam * 0.92);
  let ambShare = wcSat(wcLuma(body * (1.0 - Fr) + env * Fr) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(fjordFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare);
  return o;
}

// =============================================================================
// WATERFALLS
// =============================================================================
struct WfOut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) uv: vec2f,
  @location(2) @interpolate(flat) flow: f32,
};

const WC_WF_COLS: u32 = 8u;
const WC_WF_ROWS: u32 = 40u;

@vertex
fn vsWaterfall(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> WfOut {
  var corner = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0),
                               vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let quad = vi / 6u;
  let cq = corner[vi % 6u];
  let col = quad % WC_WF_COLS;
  let row = quad / WC_WF_COLS;
  let uv = vec2f((f32(col) + cq.x) / f32(WC_WF_COLS), (f32(row) + cq.y) / f32(WC_WF_ROWS));
  let wi = min(ii, 1u);
  let top = F.waterfalls[2u * wi];
  let bot = F.waterfalls[2u * wi + 1u];
  var o: WfOut;
  if (top.w <= 0.0) {
    o.pos = vec4f(0.0, 0.0, -2.0, 1.0);
    o.P = vec3f(0.0);
    o.uv = uv;
    o.flow = 0.0;
    return o;
  }
  let suTop = wcTrackSU(top.xyz);
  let dxS = wcSpineDx(suTop.x);
  let ilS = inverseSqrt(dxS * dxS + 1.0);
  let rightS = vec2f(ilS, -dxS * ilS);
  let outward = rightS * select(1.0, -1.0, suTop.y > 0.0);
  let across = vec2f(-outward.y, outward.x);
  let v = uv.y;
  let width = top.w * (0.65 + 1.05 * v);
  let ctr = mix(top.xyz, bot.xyz, v) + vec3f(outward * top.w * 0.72 * sqrt(v), 0.0);
  let P = ctr + vec3f(across * (uv.x - 0.5) * 2.0 * width, 0.0);
  o.pos = F.vp * vec4f(P, 1.0);
  o.P = P;
  o.uv = uv;
  o.flow = max(bot.w, 0.05);
  return o;
}

fn wcSpectrum(x: f32) -> vec3f {
  let r = wcSat(1.5 - abs(x - 1.0) * 3.0);
  let g = wcSat(1.5 - abs(x - 0.55) * 3.0);
  let b = wcSat(1.5 - abs(x - 0.1) * 3.0);
  return vec3f(r, g, b);
}

@fragment
fn fsWaterfall(i: WfOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let t = F.time.x;
  let x = i.uv.x;
  let v = i.uv.y;
  let warp = (wcFb2(vec2f(x * 4.5, v * 3.5 - t * 0.45)) - 0.5) * (0.08 + 0.18 * v);
  let xw = x + warp;
  let fall = pow(v, 0.62) * 8.5 - t * 1.55 * i.flow;
  let plume = wcFb2(vec2f(xw * 14.0, fall * 2.4));
  let fine = wcVn2(vec2f(xw * 48.0 + 7.0, fall * 9.5));
  let edge = smoothstep(0.04, 0.28, xw) * (1.0 - smoothstep(0.72, 0.96, xw));
  let breakUp = mix(1.0, 0.45 + 0.55 * plume, smoothstep(0.15, 0.85, v));
  let curtain = wcSat((plume * 0.68 + fine * 0.38 - 0.34) * 1.75) * edge * breakUp * (1.0 - 0.68 * smoothstep(0.78, 1.0, v));
  let mistN = wcFb2(vec2f(x * 3.8 + t * 0.22, v * 4.2 - t * 0.55));
  let mist = smoothstep(0.48, 0.95, v) * (1.0 - 0.45 * smoothstep(0.92, 1.0, v)) * (0.28 + 0.52 * mistN) * smoothstep(0.0, 0.38, x) * (1.0 - smoothstep(0.62, 1.0, x));
  let alpha = wcSat(curtain * 0.72 + mist * 0.48) * smoothstep(0.0, 0.07, v);
  let V = normalize(F.camPos.xyz - P);
  let L = F.sunDir.xyz;
  let mu = dot(-V, L);
  let sh = shadowWorld(P, V, 1.0);
  var col = (F.sunE.rgb * sh * (0.12 + 1.6 * wcHG(mu, 0.6)) + wcEnvIrrad(vec3f(0.0, 0.0, 1.0)) * 0.9) * vec3f(0.92, 0.95, 1.0) * 0.8;
  let ang = acos(clamp(dot(-V, -L), -1.0, 1.0));
  let bow = exp(-pow((ang - 0.7330) / 0.016, 2.0));
  col += F.sunE.rgb * sh * mist * bow * wcSpectrum(wcSat((ang - 0.7068) / 0.0524)) * 0.08;
  var o: FO;
  o.color = vec4f(fjordFog(col, P) * alpha, alpha);
  o.vel = vec4f(0.0, 0.0, VEL_SPRAY_TAG, 0.0);
  return o;
}

// =============================================================================
// BIRDS
// =============================================================================
struct BOut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) cur: vec4f,
  @location(2) prv: vec4f,
  @location(3) @interpolate(flat) kind: f32,
};
struct WcBird {
  pos: vec3f,
  fwd: vec3f,
  rgt: vec3f,
  up: vec3f,
  flap: f32,
  span: f32,
};

var<private> WC_BIRD_IDX: array<u32, 39> = array<u32, 39>(
  0u, 2u, 1u, 0u, 1u, 3u,
  1u, 2u, 5u, 1u, 5u, 3u,
  2u, 4u, 5u, 3u, 5u, 4u,
  5u, 6u, 7u,
  2u, 8u, 12u, 2u, 12u, 5u, 8u, 10u, 12u,
  3u, 13u, 9u, 3u, 5u, 13u, 9u, 13u, 11u);

fn wcBirdPose(ii: u32, t: f32) -> WcBird {
  let fi = f32(ii);
  let s0 = 220.0 + fi * 163.0 + 40.0 * sin(fi * 1.7);
  let hw = wcHalfWidth(s0);
  let cx = wcSpineX(s0) + sin(fi * 2.3) * hw * 0.45;
  let cz = wcIdealZ(s0) + 18.0 + 55.0 * fract(fi * 0.37);
  let r = 16.0 + 22.0 * fract(fi * 0.61);
  let dirS = select(-1.0, 1.0, fract(fi * 0.5) < 0.25);
  let ang = t * dirS * 10.5 / r + fi * 1.3;
  var b: WcBird;
  b.pos = vec3f(cx + r * cos(ang), s0 + r * sin(ang), cz + 3.0 * sin(t * 0.4 + fi));
  b.fwd = normalize(vec3f(-sin(ang), cos(ang), 0.0) * dirS);
  let bank = 0.38 * dirS;
  let side = normalize(cross(b.fwd, vec3f(0.0, 0.0, 1.0)));
  b.up = normalize(vec3f(0.0, 0.0, 1.0) * cos(bank) + side * sin(bank));
  b.rgt = normalize(cross(b.fwd, b.up));
  let eagle = (ii % 3u) == 0u;
  let flapOn = step(fract(t * 0.11 + fi * 0.37), 0.22);
  let beat = select(9.0, 5.5, eagle);
  b.flap = flapOn * sin(t * beat + fi) + (1.0 - flapOn) * 0.06 * sin(t * 1.3 + fi);
  b.span = select(0.68, 1.1, eagle);
  return b;
}
fn wcBirdPt(k: u32, flap: f32) -> vec3f {
  let ez = 0.18 * flap + 0.03;
  let tz = 0.55 * flap + 0.07;
  let trz = 0.15 * flap + 0.02;
  var pts = array<vec3f, 14>(
    vec3f(0.0, 0.42, 0.0), vec3f(0.0, 0.30, 0.04), vec3f(-0.07, 0.15, 0.0), vec3f(0.07, 0.15, 0.0),
    vec3f(0.0, 0.05, -0.06), vec3f(0.0, -0.25, 0.01), vec3f(-0.12, -0.48, 0.0), vec3f(0.12, -0.48, 0.0),
    vec3f(-0.45, 0.12, ez), vec3f(0.45, 0.12, ez), vec3f(-1.0, -0.05, tz), vec3f(1.0, -0.05, tz),
    vec3f(-0.40, -0.12, trz), vec3f(0.40, -0.12, trz));
  return pts[min(k, 13u)];
}
fn wcBirdWorld(ii: u32, k: u32, t: f32) -> vec3f {
  let b = wcBirdPose(ii, t);
  let lp = wcBirdPt(k, b.flap) * b.span;
  return b.pos + b.rgt * lp.x + b.fwd * lp.y + b.up * lp.z;
}

@vertex
fn vsBird(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BOut {
  let k = WC_BIRD_IDX[min(vi, 38u)];
  let t = F.time.x;
  let P = wcBirdWorld(ii, k, t);
  let Pp = wcBirdWorld(ii, k, t - max(F.time.y, 1e-4));
  var o: BOut;
  o.pos = F.vp * vec4f(P, 1.0);
  o.P = P;
  o.cur = F.vpNoJitter * vec4f(P, 1.0);
  o.prv = F.vpPrev * vec4f(Pp, 1.0);
  o.kind = select(0.0, 1.0, (ii % 3u) == 0u);
  return o;
}

@fragment
fn fsBird(i: BOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  var N = normalize(cross(dpdx(P), dpdy(P)) + vec3f(0.0, 0.0, 1e-5));
  let V = normalize(F.camPos.xyz - P);
  if (dot(N, V) < 0.0) { N = -N; }
  let L = F.sunDir.xyz;
  let eagle = i.kind > 0.5;
  let under = N.z < 0.0;
  var alb = select(vec3f(0.40, 0.42, 0.45), vec3f(0.78, 0.79, 0.80), under);
  if (eagle) { alb = select(vec3f(0.075, 0.052, 0.034), vec3f(0.10, 0.075, 0.05), under); }
  let sh = shadowWorld(P, N, 1.0);
  let nl = wcSat(dot(N, L));
  let trans = wcSat(dot(-N, L)) * pow(wcSat(dot(-V, L)), 3.0) * 0.35;
  var c = F.sunE.rgb * sh * alb * WC_INV_PI * (nl + trans) + alb * wcEnvIrrad(N) * 0.85;
  c = fjordFog(c, P);
  var o: FO;
  o.color = vec4f(c, 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, 0.4);
  return o;
}

// =============================================================================
// SKY (reverse-Z far plane)
// =============================================================================
struct SkOut {
  @builtin(position) pos: vec4f,
  @location(0) ndc: vec2f,
};

@vertex
fn vsSky(@builtin(vertex_index) vi: u32) -> SkOut {
  let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vi & 2u) * 2.0 - 1.0;
  var o: SkOut;
  o.pos = vec4f(x, y, 0.0, 1.0);
  o.ndc = vec2f(x, y);
  return o;
}

@fragment
fn fsSky(i: SkOut) -> FO {
  wcFragPx = i.pos.xy;
  let asp = F.res.x * F.res.w;
  let th = F.camFwd.w;
  let d = normalize(F.camFwd.xyz + F.camRight.xyz * (i.ndc.x * th * asp) + F.camUp.xyz * (i.ndc.y * th));
  var c = sky(d);
  let mu = dot(d, F.sunDir.xyz);
  let rad = 0.00465;
  let cr = cos(rad);
  if (mu > cr) {
    let r = wcSat(acos(clamp(mu, -1.0, 1.0)) / rad);
    let ld = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - r * r, 0.0)));
    let disc = F.sunE.rgb / (WC_PI * rad * rad) * ld * F.sunDir.w;
    c += min(disc, vec3f(30000.0)) * smoothstep(1.0, 0.9, r);
  }
  let far = F.camPos.xyz + d * 6000.0;
  c = fjordFog(c, far);
  var o: FO;
  o.color = vec4f(c, 1.0);
  o.vel = vec4f(wcVel(F.vpNoJitter * vec4f(d, 0.0), F.vpPrev * vec4f(d, 0.0)), 1.0, 0.0);
  return o;
}
