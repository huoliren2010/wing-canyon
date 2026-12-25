// =============================================================================
// Wing Canyon (风峡翼装) — world.wgsl   [owner: feat/v3-world-pilot-shaders]
// Prepended with common.wgsl (@group(0) 0..10 frozen).
//
// Low-Sun-Parity 6-Layer Photogrammetry World Entry Points:
//   Layer 1 (Corridor Terrain)  : vsWorldNear, vsWorldWide, vsWorld + fsTerrain
//                                 (side-papering, 3-scale outcrop relief, Voronoi rock blocks,
//                                  distant volumetric wcScrub crowns+shadows, rock-hugging waterfalls)
//   Layer 2 (3D Scanned Cliffs) : vsInst + fsCliff, vsInstNear, vsInstWide
//                                 (2K cliffs + <75m triplanar grain, bedding strata, env() shadow relief)
//   Layer 3 (Boulders & Props)  : vsInst + fsRock / fsMisc (incl. animated windsock)
//   Layer 4 (Nordic Trees/Shrub): vsInst + fsTreeZ + fsTree, vsTreeShadowNear/Wide + fsTreeShadow
//                                 (wcAir bough carving, wcLeaf1 close-up needles, crown self-shadow/SSS)
//   Layer 5 (Alpine Grass Tufts): vsInst + fsLeaf (tuft clumping, gust sheen, gorge bounce, wake)
//   Layer 6 (Warning Cables)    : vsWire + fsWire (shutter-integrated sub-pixel AA ribbon)
//   Fjord Sea / Waterfalls / Birds / Sky: vsSea+fsSea, vsWaterfall+fsWaterfall, vsBird+fsBird, vsSky+fsSky
//
// Strict Chrome Dawn / Tint Uniformity:
//   ALL dpdx/dpdy/fwidth calls are hoisted to the VERY TOP of every fragment entry point
//   BEFORE any if/return/discard, and ONLY textureSampleGrad/Level are used in branches!
// =============================================================================

@group(1) @binding(0) var envPrefilteredT: texture_2d<f32>;     // 512x768 RGBM16 (6 vertical bands of 512x128)
@group(1) @binding(1) var tCliffAlb: texture_2d_array<f32>;     // 2048x2048 rgba8unorm-srgb scanned cliffs (5 layers)
@group(1) @binding(2) var tCliffNrm: texture_2d_array<f32>;     // 2048x2048 rgba8unorm scanned cliff normals
@group(1) @binding(3) var tPropAlb: texture_2d_array<f32>;      // 1024x1024 rgba8unorm-srgb boulders(0..2), wood(3), steel(4), bark(5)
@group(1) @binding(4) var tPropNrm: texture_2d_array<f32>;      // 1024x1024 rgba8unorm prop normals
@group(1) @binding(5) var tFoliageAlb: texture_2d_array<f32>;   // 1024x1024 rgba8unorm-srgb pine(0), fir(1), shrub0(2), shrub1(3), grass(4) + alpha
@group(1) @binding(6) var tFoliageNrm: texture_2d_array<f32>;   // 1024x1024 rgba8unorm R=nx, G=ny, B=ao

const VEL_SPRAY_TAG: f32 = 0.970;
const SW1: vec2f = vec2f(0.8988, -0.4384);
const SW2: vec2f = vec2f(0.5150, -0.8572);
const SW3: vec2f = vec2f(0.7431, -0.6691);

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
  let raw = t.rgb * t.a * select(16.0, range, range > 0.0);
  return raw * (1.0 + 0.25 * wcDayMix()) + wcSkyBoost(d, band);
}
fn wcEnvIrrad(N: vec3f) -> vec3f { return wcEnvBand(N, 0.0); }
fn wcEnvSpec(R: vec3f, rough: f32) -> vec3f {
  let k = clamp(1.0 + (rough - 0.15) * 5.0, 1.0, 5.0);
  return mix(wcEnvBand(R, floor(k)), wcEnvBand(R, ceil(k)), fract(k));
}
fn wcUpLuma() -> f32 { return max(wcLuma(wcEnvIrrad(vec3f(0.0, 0.0, 1.0))), 0.14); }
fn wcDim(l: vec3f) -> f32 { return smoothstep(0.95, 0.35, wcLuma(l) / wcUpLuma()); }

// ------------------------------------------------ natural cool-sky / warm-sun calibration
fn calm(E: vec3f) -> vec3f {
  return mix(E, vec3f(1.04, 1.0, 0.94) * wcLuma(E), 0.26);
}
fn facing(z: f32) -> vec3f {
  return mix(vec3f(1.16, 1.0, 0.84), vec3f(0.94, 1.0, 1.08), wcSat(0.5 + 0.5 * z));
}
fn wcClose(P: vec3f) -> f32 {
  return smoothstep(26.0, 7.0, distance(F.camPos.xyz, P));
}
fn lift(E: vec3f, P: vec3f, N: vec3f, sh: f32) -> vec3f {
  let d = distance(P, F.camPos.xyz);
  let upL = wcUpLuma();
  let dm = wcDim(E);
  let gi = wcGiLift();
  let sunScale = clamp(wcLuma(F.sunE.rgb) / 11.5, 0.35, 1.45) * (0.55 + 0.45 * F.sunDir.w);
  let Lh = normalize(vec3f(F.sunDir.xy, 0.0) + vec3f(1e-4, 0.0, 0.0));
  let oppWall = wcSat(0.55 - 0.45 * dot(N, Lh)) * (1.0 - 0.45 * smoothstep(240.0, 1200.0, d));
  let floorBounce = wcSat(0.55 - 0.55 * N.z);
  let skyFill = wcSat(0.50 + 0.50 * N.z);
  let nearBounce = smoothstep(120.0, 20.0, d) * dm;
  let warmBoost = mix(vec3f(1.0), vec3f(1.55, 1.32, 1.08), nearBounce * (1.0 - 0.5 * sh));
  // Physical sunlit canyon wall + valley floor + sky scatter multi-bounce GI (eliminates pitch-black arch & cliff shadows!)
  let sunBounce = F.sunE.rgb * WC_INV_PI * vec3f(0.088, 0.074, 0.060) * (0.34 + 0.66 * oppWall + 0.45 * floorBounce) * gi;
  let skyBounce = vec3f(0.095, 0.135, 0.20) * upL * sunScale * (0.45 + 0.55 * skyFill) * gi;
  return (calm(E) * warmBoost + sunBounce + skyBounce) * facing(N.z);
}

// Norwegian Lysefjord / Kjerag dark charcoal-slate gneiss & granite calibration
fn gneiss(tx: vec3f, P: vec3f, N: vec3f) -> vec3f {
  let q = dot(P.xy, vec2f(0.77, 0.64));
  let fold = wcFb2(vec2f(q * 0.018, P.z * 0.024));
  let strata = wcFb2(vec2f(q * 0.0085 + fold * 1.4, P.z * 0.115 + fold * 2.2));
  let microBand = wcVn2(vec2f(q * 0.035, P.z * 0.42 + fold * 4.0));
  let rawL = clamp(wcLuma(tx), 0.020, 0.90);
  let normL = clamp(pow(rawL / 0.26, 1.05) * 0.215, 0.045, 0.42);
  let coolSlate = vec3f(0.90, 0.94, 1.02);
  let warmFeldspar = vec3f(1.14, 1.02, 0.89);
  let bandTint = mix(coolSlate, warmFeldspar, smoothstep(0.26, 0.74, strata * 0.72 + microBand * 0.28));
  var stone = mix(vec3f(normL) * bandTint, tx * 0.56, 0.24);
  let quartz = smoothstep(0.76, 0.92, microBand * 0.6 + strata * 0.4);
  stone = mix(stone, stone * vec3f(1.38, 1.35, 1.31), quartz * 0.38);
  let beddingDark = smoothstep(0.56, 0.84, wcVn2(vec2f(q * 0.045, P.z * 0.16 + fold * 1.8))) * (1.0 - 0.5 * abs(N.z));
  stone *= 1.0 - 0.20 * beddingDark;
  let seepGully = smoothstep(0.68, 0.90, wcFb2(vec2f(q * 0.075, P.z * 0.014))) * (1.0 - abs(N.z));
  stone *= 1.0 - 0.26 * seepGully;
  let lichen = smoothstep(0.68, 0.88, wcFb2(P.xy * 0.28 + P.z * 0.09)) * smoothstep(0.62, 0.92, N.z);
  stone = mix(stone, stone * vec3f(0.90, 0.98, 0.82), lichen * 0.30);
  return clamp(stone, vec3f(0.055), vec3f(0.48));
}

// Derivative-free tangent frame constructor (takes pre-hoisted dPx, dPy, dUVx, dUVy!)
fn wcFrameOfGrad(dPx: vec3f, dPy: vec3f, dUVx: vec2f, dUVy: vec2f, N: vec3f) -> mat3x3f {
  let p = cross(dPy, N);
  let q = cross(N, dPx);
  let T = p * dUVx.x + q * dUVy.x;
  let B = p * dUVx.y + q * dUVy.y;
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
  let dl = mix(1.0, clamp(wcLuma(t) / 0.165, 0.38, 1.68), 0.72 * nearW);
  return vec4f(nOut, dl);
}

// Distant volumetric 3D shrub/pine crowns with cast ground shadows (low-sun scrub() parity)
// Returns vec4f(crownCov, shadowCov, domeU, domeV)
fn wcScrub(p: vec2f, dens: f32, to: vec2f, ey: vec2f, st: f32, w: f32) -> vec4f {
  let b = floor(p - vec2f(0.5));
  let rag = (wcVn2(p * 11.0) - 0.5) * 0.75;
  var o = vec4f(0.0);
  for (var i = 0; i < 4; i++) {
    let c = b + vec2f(f32(i & 1), f32(i >> 1));
    let h = wcH21(c + vec2f(3.7, 7.1));
    if (h > dens) { continue; }
    let g = wcH21(c * 1.7 + vec2f(19.3, 11.9));
    let r = 0.095 + 0.21 * g * g + 0.08 * (1.0 - h / max(dens, 0.01));
    let q = p - c - vec2f(0.5) - (vec2f(fract(h * 57.3 + g), fract(g * 91.7)) - vec2f(0.5)) * 0.62;
    let u = vec2f(dot(q, vec2f(ey.y, -ey.x)), dot(q, ey) / st - r * 0.55) / r;
    let ln_ = length(u) + rag;
    let k = 1.0 - smoothstep(1.0 - w / r, 1.0 + w / r, ln_);
    if (k > o.x) { o = vec4f(k, o.y, u.x, u.y); }
    let t = (q - to * r) / r;
    o.y = max(o.y, 1.0 - smoothstep(0.55, 1.15 + w / r, length(vec2f(dot(t, to) * 0.52, dot(t, vec2f(-to.y, to.x))))));
  }
  return o;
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
  if (v.matUV.x > 3.5 || v.p.z < -0.35) { return vec4f(0.0, 0.0, -2.0, 1.0); }
  return F.sunNearVP * vec4f(v.p, 1.0);
}
@vertex
fn vsWorldWide(v: WIn) -> @builtin(position) vec4f {
  if (v.matUV.x > 3.5 || v.p.z < -0.35) { return vec4f(0.0, 0.0, -2.0, 1.0); }
  var o = F.sunWideVP * vec4f(v.p, 1.0);
  o.z = max(o.z, 0.0);
  return o;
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

@fragment
fn fsTerrain(i: WOut) -> FO {
  wcFragPx = i.pos.xy;
  // ---- STRICT TINT UNIFORMITY: hoist ALL derivatives BEFORE discard!
  let P = i.P;
  let dPx = dpdx(P);
  let dPy = dpdy(P);
  let sAlong = i.matUV.z;
  let dSx = dpdx(sAlong);
  let dSy = dpdy(sAlong);
  let matId = i.matUV.x;
  if (matId > 3.5 || P.z < -0.18) { discard; }

  let Ng = normalize(i.N);
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let foot = max(F.camRight.w * dist * F.camUp.w, 1e-4);
  let wet0 = wcSat(i.matUV.w);
  let slope = 1.0 - wcSat(Ng.z);
  let nMacro = wcFb2(P.xy * 0.021 + vec2f(P.z * 0.013, 0.0));
  let nMeso = wcVn2(P.xy * 0.19 + vec2f(P.z * 0.07));

  // Steep-wall side-papering UV (low-sun fsTerr line 641: G.z < 0.66 -> vec2f(sAlong, P.z * 1.1))
  let steepPaper = smoothstep(0.66, 0.48, Ng.z);
  let sideUV = vec2f(sAlong, P.z * 1.1);
  let sideGx = vec2f(dSx, dPx.z * 1.1) * F.camUp.w;
  let sideGy = vec2f(dSy, dPy.z * 1.1) * F.camUp.w;

  var w = vec4f(wcSat(1.0 - abs(matId)), wcSat(1.0 - abs(matId - 1.0)), wcSat(1.0 - abs(matId - 2.0)), wcSat(1.0 - abs(matId - 3.0)));
  // v4 fix: 2K photogrammetry cliff rock takes over promptly on slopes > 0.22 (eliminating mid-wall pale scree band!)
  let cliff = smoothstep(0.22, 0.45, slope + (nMacro - 0.5) * 0.22);
  w.x = max(w.x, cliff);
  w.y = w.y * (1.0 - cliff * 0.88);
  w.z = w.z * (1.0 - cliff);
  let snowLine = smoothstep(1474.0, 1515.0, P.z - nMacro * 16.0);
  let ledge = 1.0 - smoothstep(0.14, 0.28, slope);
  w.x += w.w * (1.0 - snowLine * ledge);
  w.w = snowLine * ledge * w.w;
  w = w / max(w.x + w.y + w.z + w.w, 1e-4);

  var b = pow(abs(Ng), vec3f(4.0));
  b = b / max(b.x + b.y + b.z, 1e-5);
  b = select(b, vec3f(0.0), b < vec3f(0.03));
  b = b / max(b.x + b.y + b.z, 1e-5);

  var alb = vec3f(0.0);
  var Nm = vec3f(0.0);
  var rough = 0.0;

  if (w.x > 0.01) {
    // 3-scale rock outcrop triplanar relief + steep-wall side-papering (ZERO stretched walls!)
    // Scale 1: 11.5m macro outcrop cracks (2K cliff scan + cracked rock)
    let scMacro = 1.0 / 11.5;
    let cAlbTri = textureSampleGrad(tCliffAlb, sW, P.zy * (1.0 / 26.0), 0, dPx.zy / 26.0, dPy.zy / 26.0).rgb * b.x
                + textureSampleGrad(tCliffAlb, sW, P.xz * (1.0 / 26.0), 0, dPx.xz / 26.0, dPy.xz / 26.0).rgb * b.y
                + textureSampleGrad(tCliffAlb, sW, P.xy * (1.0 / 26.0), 0, dPx.xy / 26.0, dPy.xy / 26.0).rgb * b.z;
    let cAlbSide = textureSampleGrad(tCliffAlb, sW, sideUV / 24.0, 0, sideGx / 24.0, sideGy / 24.0).rgb;
    let cAlbDetail = textureSampleGrad(tCliffAlb, sW, sideUV / 7.5 + vec2f(0.37, 0.19), 1, sideGx / 7.5, sideGy / 7.5).rgb;
    let cAlb = mix(mix(cAlbTri, cAlbSide, steepPaper * 0.68), cAlbDetail, steepPaper * 0.34);

    // 2K Poly Haven photogrammetry cliff normals (macro 24m + meso 7.5m scanned rock crevices!)
    let cNrmTri = (textureSampleGrad(tCliffNrm, sW, P.zy * (1.0 / 26.0), 0, dPx.zy / 26.0, dPy.zy / 26.0).rgb * b.x
                +  textureSampleGrad(tCliffNrm, sW, P.xz * (1.0 / 26.0), 0, dPx.xz / 26.0, dPy.xz / 26.0).rgb * b.y
                +  textureSampleGrad(tCliffNrm, sW, P.xy * (1.0 / 26.0), 0, dPx.xy / 26.0, dPy.xy / 26.0).rgb * b.z) * 2.0 - 1.0;
    let cNrmSide0 = textureSampleGrad(tCliffNrm, sW, sideUV / 24.0, 0, sideGx / 24.0, sideGy / 24.0).rgb * 2.0 - 1.0;
    let cNrmSide1 = textureSampleGrad(tCliffNrm, sW, sideUV / 7.5 + vec2f(0.37, 0.19), 1, sideGx / 7.5, sideGy / 7.5).rgb * 2.0 - 1.0;
    let cNrm2D = mix(cNrmTri.xy, cNrmSide0.xy * 1.15 + cNrmSide1.xy * 0.85, steepPaper * 0.82);
    let cCav = clamp(0.52 + 0.48 * mix(cNrmTri.z * 0.5 + 0.5, min(cNrmSide0.z, cNrmSide1.z) * 0.5 + 0.5, steepPaper), 0.34, 1.0);
    let tSide0 = normalize(vec3f(-Ng.y, Ng.x, 0.0) + vec3f(1e-4, 0.0, 0.0));
    let bSide0 = cross(Ng, tSide0);

    let gOutcrop = wcTri(1, P + vec3f(4.3, -6.1, 2.7) * nMacro, Ng, b, scMacro, dPx, dPy);
    let gMed = wcTri(1, P, Ng, b, 1.0 / 3.8, dPx, dPy);
    let crack = smoothstep(0.28, 0.72, nMeso);
    let outCr = clamp(pow(max(wcLuma(cAlb), 0.015) / 0.22, 1.18), 0.42, 1.36);
    let mixTex = mix(cAlb, mix(gOutcrop.alb.rgb, gMed.alb.rgb, 0.45 + 0.20 * crack), 0.34);
    let stCoord = P.z * 0.24 + dot(P.xy, vec2f(0.62, 0.78)) * 0.032 + nMacro * 3.8;
    let stLedge = sin(stCoord) + 0.42 * sin(stCoord * 2.3 + 0.7);
    let stDark = smoothstep(0.28, 0.90, stLedge) * smoothstep(0.16, 0.52, slope);
    var ga = gneiss(mixTex, P, Ng) * mix(0.82, outCr * 0.88, 0.72) * cCav * (1.0 - 0.28 * stDark);
    var gn = normalize(gOutcrop.nrm * 0.95 + gMed.nrm * 0.85 + (tSide0 * cNrm2D.x + bSide0 * cNrm2D.y) * 1.55 + vec3f(0.0, 0.0, stLedge * 0.34 * smoothstep(0.16, 0.52, slope)));

    // v4.1 Organic Domain-Warped Norwegian Gneiss Strata Folds & Dihedral Fractures
    // (100% eliminates BOTH circular Voronoi polka-dots AND regular brick-wall grid lines!)
    let stp = smoothstep(0.22, 0.50, slope);
    let slabFade = smoothstep(185.0, 28.0, dist) * stp;
    if (slabFade > 0.01) {
      let warp1 = wcFb2(sideUV * vec2f(0.028, 0.042) + vec2f(3.7, 9.1)) - 0.5;
      let warp2 = wcFb2(sideUV * vec2f(0.085, 0.115) + vec2f(warp1 * 3.2, 5.4)) - 0.5;
      let strataCoord = sideUV.y * 0.18 + sideUV.x * 0.048 + warp1 * 3.9 + warp2 * 1.45;
      let foldA = 1.0 - abs(2.0 * wcVn2(vec2f(sideUV.x * 0.044 + warp1 * 2.4, strataCoord)) - 1.0);
      let foldB = 1.0 - abs(2.0 * wcVn2(vec2f(sideUV.x * 0.125 - warp2 * 1.9, strataCoord * 2.35 + 4.1)) - 1.0);
      let seam = pow(foldA, 4.2) * 0.62 + pow(foldB, 5.2) * 0.44;
      let diagJoint = pow(1.0 - abs(2.0 * wcVn2(sideUV * vec2f(0.092, 0.054) + vec2f(warp1 * 2.6, warp2 * 2.1)) - 1.0), 6.0);
      let crevice = clamp(seam + diagJoint * 0.52, 0.0, 1.0) * slabFade;
      ga *= 1.0 - 0.34 * crevice;
      ga = mix(ga, ga * mix(0.87, 1.15, wcFb2(vec2f(sideUV.x * 0.036, strataCoord * 0.85))), slabFade * 0.55);
      let dFold = (foldA - 0.5) * 0.42 + (foldB - 0.5) * 0.24;
      let dJoint = (diagJoint - 0.3) * 0.26;
      let tSide = normalize(vec3f(-Ng.y, Ng.x, 0.0) + vec3f(1e-4));
      let bSide = cross(Ng, tSide);
      gn = normalize(gn + (tSide * dJoint + bSide * dFold) * slabFade);
    }

    alb += ga * w.x;
    Nm += gn * w.x;
    rough += mix(0.82, 0.62, crack) * w.x;
  }
  if (w.y > 0.01) {
    let sMacro = wcTri(2, P + vec3f(13.1, 7.7, 5.3), Ng, b, 1.0 / 11.5, dPx, dPy);
    let s0 = wcTri(2, P, Ng, b, 1.0 / 3.8, dPx, dPy);
    let hb = wcVn3(P * 0.55);
    alb += gneiss(mix(sMacro.alb.rgb, s0.alb.rgb, 0.55), P, Ng) * mix(0.68, 0.98, hb) * w.y;
    Nm += normalize(sMacro.nrm * 0.75 + s0.nrm * 1.05) * w.y;
    rough += 0.82 * w.y;
  }
  if (w.z > 0.01) {
    let m0 = wcTop(3, P, Ng, 1.0 / 2.6, dPx, dPy);
    let m1 = wcTop(3, P + vec3f(11.3, 7.1, 0.0), Ng, 1.0 / 17.5, dPx, dPy);
    let heather = wcFb2(P.xy * 0.085 + vec2f(3.7, 9.1));
    let tint = mix(vec3f(0.40, 0.54, 0.32), vec3f(0.56, 0.50, 0.32), smoothstep(0.35, 0.75, heather));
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

  // Scale 3: 0.65m 4x close-up micro-crumb rock/soil grain when < 28m (low-sun line 660)
  let rockW = w.x + w.y;
  let fineW = smoothstep(28.0, 5.0, dist) * (1.0 - w.w);
  if (fineW > 0.01) {
    let scMicro = 1.0 / 0.65;
    let micro = wcTri(1, P, Ng, b, scMicro, dPx, dPy);
    let mLum = clamp(wcLuma(micro.alb.rgb) / 0.165, 0.42, 1.85);
    alb *= mix(1.0, mLum, fineW * (0.55 + 0.30 * rockW));
    Nm = normalize(Nm + (micro.nrm - Ng) * 0.72 * fineW);
  }

  // Distant volumetric wcScrub() 3D shrub/pine crowns with cast ground shadows (80m..2800m)
  var scrubShadow = 0.0;
  let scrubMask = smoothstep(290.0, 540.0, dist) * (1.0 - smoothstep(2300.0, 3000.0, dist))
                * smoothstep(0.77, 0.91, Ng.z) * (1.0 - smoothstep(1180.0, 1320.0, P.z)) * (1.0 - w.w);
  if (scrubMask > 0.01) {
    let toL = -normalize(L.xy + vec2f(1e-4, 0.0));
    let eyV = -normalize(V.xy + vec2f(1e-4, 0.0));
    let st = clamp(1.0 / max(dot(Ng, V), 0.08), 1.0, 2.5);
    let wb = P.xy + vec2f(nMeso - 0.5) * 2.2;
    let th = smoothstep(0.24, 0.72, wcFb2(P.xy * 0.012 + vec2f(19.0, 5.0)) * 0.6 + nMacro * 0.4);
    let dens = (0.14 + 0.68 * th) * scrubMask * (1.0 - 0.55 * cliff);
    let f1 = smoothstep(3.2, 1.0, foot);
    let f2 = smoothstep(11.0, 3.8, foot) * smoothstep(220.0, 480.0, dist);
    var cr = vec4f(0.0);
    if (f1 > 0.01) { cr = wcScrub(wb / 7.5, dens, toL, eyV, st, foot / 8.5) * f1; }
    let c2 = wcScrub(wb / 19.0 + vec2f(5.3, 2.1), dens * 0.90, toL, eyV, st, foot / 21.0) * f2;
    if (c2.x > cr.x) { cr = vec4f(c2.x, max(cr.y, c2.y), c2.z, c2.w); }
    else { cr.y = max(cr.y, c2.y); }
    let pineCol = mix(vec3f(0.036, 0.056, 0.028), vec3f(0.088, 0.095, 0.048), wcVn2(P.xy * 0.14 + vec2f(3.0)))
                * (0.55 + 0.75 * wcVn2(P.xy * 1.4 + vec2f(P.z * 0.3)));
    alb = mix(alb, pineCol, cr.x * 0.92);
    scrubShadow = cr.y * (1.0 - cr.x);
    Nm = normalize(Nm + (vec3f(-V.y, V.x, 0.0) * cr.z + vec3f(0.0, 0.0, cr.w)) * 0.95 * cr.x);
    rough = mix(rough, 0.88, cr.x);
  }

  // Multi-tier rock-hugging waterfall cascade around F.waterfalls[0..3]
  var wet = wet0;
  var wfFoam = 0.0;
  for (var wi = 0u; wi < 2u; wi++) {
    let wfTop = F.waterfalls[2u * wi];
    let wfBot = F.waterfalls[2u * wi + 1u];
    if (wfTop.w <= 0.0) { continue; }
    let zFrac = (wfTop.z - P.z) / max(wfTop.z - wfBot.z, 1.0);
    if (zFrac > -0.04 && zFrac < 1.06) {
      let dH = length(P.xy - mix(wfTop.xy, wfBot.xy, wcSat(zFrac)));
      let wfRad = wfTop.w * (0.75 + 0.55 * wcSat(zFrac));
      // Wet glistening granite apron surrounding the cascade
      let wetHalo = (1.0 - smoothstep(wfRad * 0.65, wfRad * 2.15, dH)) * smoothstep(-0.04, 0.04, zFrac) * (1.0 - smoothstep(0.98, 1.06, zFrac));
      if (wetHalo > 0.005) {
        alb *= mix(1.0, 0.38, wetHalo * 0.88);
        rough = mix(rough, 0.22, wetHalo * 0.88);
        wet = max(wet, wetHalo * 0.65);
        // Multi-strand turbulent falling water veins broken by rock ledges (NEVER a flat uniform ribbon!)
        let inShaft = 1.0 - smoothstep(wfRad * 0.22, wfRad * 0.95, dH);
        let tFall = F.time.x * 14.5 * max(wfBot.w, 0.4);
        let sCoord = dot(P.xy - wfTop.xy, normalize(vec2f(-L.y, L.x) + vec2f(1e-4)));
        let veins = wcFb2(vec2f(sCoord * 0.42 + wcVn2(vec2f(P.z * 0.09, sCoord * 0.2)) * 2.1, (P.z + tFall) * 0.095));
        let microSpray = wcVn2(vec2f(sCoord * 1.6, (P.z + tFall * 1.35) * 0.34));
        let ledgeSplash = smoothstep(0.32, 0.72, Ng.z) * 0.45;
        let strand = smoothstep(0.42, 0.78, veins * 0.72 + microSpray * 0.32 + ledgeSplash) * inShaft;
        wfFoam = max(wfFoam, strand * smoothstep(0.0, 0.06, zFrac));
      }
    }
  }

  if (wet0 > 0.001) {
    // Turbulent rocky mountain stream over dark slate cobbles
    let rip1 = wcVn2(P.xy * vec2f(3.4, 1.9) + vec2f(0.0, -F.time.x * 2.6)) - 0.5;
    let rip2 = wcVn2(P.xy * vec2f(7.8, 5.1) + vec2f(1.7, -F.time.x * 3.9)) - 0.5;
    let foam = smoothstep(0.76, 0.95, wcVn2(P.xy * 2.3 + vec2f(0.0, -F.time.x * 1.9))) * smoothstep(0.55, 0.85, wet0);
    let riverBed = vec3f(0.022, 0.027, 0.032) * (0.70 + 0.55 * wcVn2(P.xy * 3.5));
    alb = mix(alb, mix(alb * 0.42, riverBed, smoothstep(0.35, 0.80, wet0)), wet0);
    alb = mix(alb, vec3f(0.24, 0.27, 0.30), foam * 0.48);
    rough = mix(rough, 0.36, wet0);
    Nm = normalize(Nm + vec3f(rip1 * 0.55, rip2 * 0.55, 0.0) * wet0);
  }

  if (wfFoam > 0.01) {
    alb = mix(alb, vec3f(0.74, 0.78, 0.82), wfFoam * 0.85);
    rough = mix(rough, 0.34, wfFoam);
  }

  // ---- Variance-preserving mip prefiltering & Cycles grazing normal guard (P0-2a)
  let subPxSlopeVar = clamp(foot * foot * 0.095, 0.0, 0.16) * mix(0.60, 1.45, max(wet, wet0));
  rough = wcWiderRough(rough, subPxSlopeVar);
  Nm = wcAboveGeo(Nm, Ng, V);

  // ---- Lighting: 3-cascade PCSS world shadows + pilot cast + 14-capsule ground occlusion (wcUnder)
  let microSh = mix(1.0, smoothstep(-0.04, 0.22, dot(Nm, L)), rockW * 0.78);
  let sh = shadowWorld(P, Ng, i.lv.x) * wcPilotCast(P) * microSh * (1.0 - 0.78 * scrubShadow);
  let un = wcUnder(P, Ng);
  let nv = max(dot(Nm, V), 1e-4);
  let nl = wcSat(dot(Nm, L));
  let f0 = mix(vec3f(0.035), vec3f(0.022), wet);
  let sunC = E * sh;
  let flatK = 1.0 + 0.18 * (1.0 - wet) * wcSat(dot(V, L)) * (1.0 - nl);
  var terrSpec = sunSpec(Nm, V, L, f0, rough);
  if (wet > 0.01) { terrSpec = min(terrSpec * 0.35, vec3f(0.12)); }
  else { terrSpec = min(terrSpec, vec3f(0.048)); }
  let direct = sunC * (alb * WC_INV_PI * nl * flatK + terrSpec);
  let skyVis = mix(0.38, 1.0, wcSat(i.lv.y));
  let cav = mix(1.0, max(wcSat(i.lv.z), 0.36), 0.62) * mix(un, 1.0, 0.65 * sh) * (1.0 - 0.34 * scrubShadow);
  let amb = lift(wcEnvIrrad(Nm) * skyVis, P, Nm, sh);
  let ambD = alb * amb * multiBounceAO(cav, alb);
  let R = reflect(-V, Nm);
  let ao = skyVis * cav;
  let specOcc = wcSat(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao) * mix(1.0, 0.32, wet0);
  let env = wcEnvSpec(R, rough) * envBRDF(f0, rough, nv) * specOcc;
  var c = direct + ambD + env;

  if (w.w > 0.05 && dist < 140.0) {
    let hs = wcHash33(floor((P - floor(P / 256.0) * 256.0) * 160.0));
    let gn = normalize(Nm + (hs - vec3f(0.5)) * 1.2);
    let gl = pow(wcSat(dot(reflect(-V, gn), L)), 900.0) * step(0.86, hs.z);
    c += sunC * gl * 2.5 * w.w * (1.0 - smoothstep(60.0, 140.0, dist));
  }

  let ambShare = wcSat(wcLuma(ambD + env) / max(wcLuma(c), 1e-5));
  let cl = wcClose(P);
  let motionTag = select(1.0, min(1.0 - 0.50 * cl, 0.94), cl > 0.015);
  var o: FO;
  o.color = vec4f(wcFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), motionTag, ambShare);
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
  @location(1) P: vec3f,
};

// Deterministic 3D sinusoidal bough-gap carving (low-sun air() parity: airy natural boughs!)
fn wcAir(P: vec3f) -> bool {
  return sin(P.x * 2.1 + 1.6 * sin(P.y * 1.7 + P.z * 0.6)) * sin(P.z * 2.3 + 1.4 * sin(P.x * 1.3 + P.y * 1.1)) > 0.42;
}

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
  var o = F.sunWideVP * vec4f(wcInstBasePos(v, i, F.time.x), 1.0);
  o.z = max(o.z, 0.0); // clamp casters nearer to the sun than ortho near plane so wide shadows never clip!
  return o;
}
@vertex
fn vsTreeShadowNear(v: ProtoVIn, i: InstIn) -> TreeShOut {
  let wp = wcInstBasePos(v, i, F.time.x);
  var o: TreeShOut;
  o.pos = F.sunNearVP * vec4f(wp, 1.0);
  o.a = v.a;
  o.P = wp;
  return o;
}
@vertex
fn vsTreeShadowWide(v: ProtoVIn, i: InstIn) -> TreeShOut {
  let wp = wcInstBasePos(v, i, F.time.x);
  var o: TreeShOut;
  o.pos = F.sunWideVP * vec4f(wp, 1.0);
  o.pos.z = max(o.pos.z, 0.0);
  o.a = v.a;
  o.P = wp;
  return o;
}
@fragment
fn fsTreeShadow(i: TreeShOut) {
  if (i.a.z >= 9.5 && i.a.z < 19.5) {
    let maxL = max(i32(textureNumLayers(tFoliageAlb)) - 1, 0);
    let ly = clamp(i32(round(i.a.w)), 0, maxL);
    let a = textureSampleLevel(tFoliageAlb, sW, i.a.xy, ly, 0.0).a;
    if (a < 0.08 + 0.84 * wcIgn(i.pos.xy) || wcAir(i.P)) { discard; }
  }
}

// =============================================================================
// LAYER 2: INSTANCED 3D PHOTOGRAMMETRY CLIFF OVERHANGS (fsCliff)
// =============================================================================
@fragment
fn fsCliff(i: IOut) -> FO {
  wcFragPx = i.pos.xy;
  // ---- Hoist ALL derivatives at top
  let P = i.P;
  let uv = i.a.xy;
  let dPX_c = dpdx(P);
  let dPY_c = dpdy(P);
  let duvX_c = dpdx(uv);
  let duvY_c = dpdy(uv);

  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let G = normalize(i.N);
  let maxL = max(i32(textureNumLayers(tCliffAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, maxL);
  let M3 = wcFrameOfGrad(dPX_c, dPY_c, duvX_c, duvY_c, G);

  let uvRateX = length(duvX_c) / max(length(dPX_c), 1e-4);
  let uvRateY = length(duvY_c) / max(length(dPY_c), 1e-4);
  let stretchW = 1.0 - smoothstep(0.004, 0.018, min(uvRateX, uvRateY));
  var tx = textureSampleGrad(tCliffAlb, sW, uv, ly, duvX_c * F.camUp.w, duvY_c * F.camUp.w).rgb;
  var tn = textureSampleGrad(tCliffNrm, sW, uv, ly, duvX_c * F.camUp.w, duvY_c * F.camUp.w).rgb * 2.0 - 1.0;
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

  // < 75m triplanar ground micro-rock grain (q = P / 2.4)
  let qScale = 1.0 / 2.4;
  let gx = dPX_c * qScale * F.camUp.w;
  let gy = dPY_c * qScale * F.camUp.w;
  let nearW = 1.0 - smoothstep(22.0, 75.0, dist);
  let det = wcTriRockDetail(P + vec3f(i.sd.x * 7.0), N, nearW, qScale, gx, gy);
  N = det.xyz;
  let dl = det.w;

  // Tilted geological bedding strata (str_) + dark crevice deepening (deep_)
  let sd_ = dot(P.xy, vec2f(0.83, 0.56));
  let str_ = wcVn2(vec2f(sd_ * 0.95 + 0.5 * wcVn2(vec2f(sd_ * 0.4, P.z * 0.5)), P.z * 0.13 + 3.0));
  let pat = wcFb2(vec2f(sd_ * 0.55, P.z * 0.62) + vec2f(9.0));
  let lu = wcLuma(tx);
  let deep_ = smoothstep(0.58, 0.16, lu / 0.24);
  var alb = min(gneiss(tx, P, N) * (1.24 + 0.18 * i.sd.x) * mix(1.0, dl, 0.65), vec3f(0.45));
  alb *= mix(vec3f(1.0), vec3f(0.74, 0.70, 0.66), smoothstep(0.54, 0.82, str_) * 0.34);
  alb *= mix(vec3f(1.0), vec3f(1.12, 1.00, 0.88), smoothstep(0.46, 0.68, pat) * 0.48);
  alb *= 1.0 - 0.18 * deep_;

  // Upward-facing ledge dust / alpine moss / high-summit snow (requires macro G.z > 0.76!)
  let topLedge = smoothstep(0.76, 0.93, G.z) * smoothstep(0.68, 0.92, N.z);
  let nTop = wcVn2(P.xy * 0.45);
  let snowBand = smoothstep(1452.0, 1495.0, P.z - nTop * 18.0);
  let ledgeCol = mix(
    mix(vec3f(0.09, 0.11, 0.065), vec3f(0.16, 0.145, 0.092), nTop),
    vec3f(0.76, 0.79, 0.84),
    snowBand
  );
  alb = mix(alb, ledgeCol, topLedge * mix(0.50, 0.82, snowBand));

  let nl = wcSat(dot(N, L));
  let microSh = smoothstep(-0.05, 0.18, dot(N, L));
  let sh = shadowWorld(P, G, i.light.w) * wcPilotCast(P) * microSh * step(-0.05, dot(G, L));
  let nv = max(dot(N, V), 0.03);

  // Directional HDRI env() ratio relief in shadow (low-sun fsCliff line 570!)
  let dirRelief = clamp(wcLuma(wcEnvIrrad(N)) / max(wcLuma(wcEnvIrrad(G)), 1e-5), 0.45, 1.9);
  let skyVis = clamp(0.52 + 0.36 * N.z + 0.14 * wcLuma(i.light.rgb), 0.32, 0.95);
  let li = lift(wcEnvIrrad(N) * skyVis, P, N, sh);
  let cavAO = 0.45 + 0.55 * wcSat(tn.z);
  let am = alb * li * dirRelief * multiBounceAO(cavAO, alb) * (1.0 + 0.45 * (1.0 - sh));
  let rough = mix(0.80, 0.56, topLedge * snowBand);
  let f0 = vec3f(0.035);
  let cliffSpec = min(sunSpec(N, V, L, f0, rough), vec3f(0.048));
  let direct = (alb * WC_INV_PI * nl + cliffSpec) * E * sh;
  let ao = skyVis * cavAO;
  let specOcc = wcSat(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao);
  let env = wcEnvSpec(reflect(-V, N), rough) * envBRDF(f0, rough, nv) * specOcc;
  let c = direct + am + env;

  let ambShare = wcSat(wcLuma(am + env) / max(wcLuma(c), 1e-5)) * 0.85;
  let cl = wcClose(P);
  // Reduced close-wall motion blur (1 - 0.62*close) while staying strictly separated from PILOT/SPRAY tags
  let motionTag = select(1.0, min(1.0 - 0.62 * cl, 0.94), cl > 0.015);
  var o: FO;
  o.color = vec4f(wcFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), motionTag, ambShare);
  return o;
}

// =============================================================================
// LAYER 3: INSTANCED 3D SCANNED BOULDERS (fsRock) & HUMAN-SCALE PROPS (fsMisc)
// =============================================================================
@fragment
fn fsRock(i: IOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let uv = i.a.xy;
  let dPx = dpdx(P);
  let dPy = dpdy(P);
  let dUVx = dpdx(uv);
  let dUVy = dpdy(uv);

  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let G = normalize(i.N);
  let maxL = max(i32(textureNumLayers(tPropAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, min(maxL, 2));
  let M3 = wcFrameOfGrad(dPx, dPy, dUVx, dUVy, G);

  let tx = textureSampleGrad(tPropAlb, sW, uv, ly, dUVx * F.camUp.w, dUVy * F.camUp.w).rgb;
  let tn = textureSampleGrad(tPropNrm, sW, uv, ly, dUVx * F.camUp.w, dUVy * F.camUp.w).rgb * 2.0 - 1.0;
  var N = normalize(M3 * vec3f(tn.xy * 1.25, max(tn.z, 0.15)));
  let cav = 0.50 + 0.50 * wcSat(tn.z);

  let qScale = 1.0 / 2.1;
  let gx = dPx * qScale * F.camUp.w;
  let gy = dPy * qScale * F.camUp.w;
  let nearW = 1.0 - smoothstep(18.0, 60.0, dist);
  let det = wcTriRockDetail(P + vec3f(i.sd.x * 5.0), N, nearW, qScale, gx, gy);
  N = det.xyz;

  var alb = gneiss(tx, P, N) * (0.78 + 0.34 * fract(i.sd.x * 7.3)) * det.w;
  let topW = smoothstep(0.42, 0.92, N.z);
  let snowBand = smoothstep(1385.0, 1435.0, P.z);
  let topCol = mix(vec3f(0.26, 0.23, 0.15), vec3f(0.76, 0.79, 0.84), snowBand);
  alb = mix(alb, topCol, topW * 0.42);
  let footCav = 1.0 - 0.52 * smoothstep(0.22, -0.48, G.z);
  alb *= footCav;

  let nl = wcSat(dot(N, L));
  let sh = shadowWorld(P, G, i.light.w) * wcPilotCast(P);
  let un = wcUnder(P, G);
  let nv = max(dot(N, V), 0.03);
  let envN = wcEnvIrrad(N);
  let baseAmb = select(envN, i.light.rgb, wcLuma(i.light.rgb) > 0.005);
  let am = alb * lift(baseAmb, P, N, sh) * cav * (0.45 + 0.55 * footCav) * mix(un, 1.0, 0.65 * sh);
  let f0 = vec3f(0.035);
  let rough = 0.80;
  let direct = (alb * WC_INV_PI * nl + sunSpec(N, V, L, f0, rough)) * E * sh;
  let env = wcEnvSpec(reflect(-V, N), rough) * envBRDF(f0, rough, nv) * cav * 0.75;
  let c = direct + am + env;

  let ambShare = wcSat(wcLuma(am + env) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(wcFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare);
  return o;
}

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
  let uv = i.a.xy;
  let dPx = dpdx(P);
  let dPy = dpdy(P);
  let duvX = dpdx(uv) * F.camUp.w;
  let duvY = dpdy(uv) * F.camUp.w;

  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  var G = normalize(i.N);
  if (!ff) { G = -G; }
  var N = G;
  let kind = i.a.z;
  let maxL = max(i32(textureNumLayers(tPropAlb)) - 1, 0);
  let M3 = wcFrameOfGrad(dPx, dPy, duvX, duvY, G);

  var alb = vec3f(0.22, 0.19, 0.16);
  var rough = 0.72;
  var f0 = vec3f(0.04);
  var trans = vec3f(0.0);
  var glow = 1.0;

  if (abs(kind - 9.3) < 0.08) {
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
    let ly = clamp(select(3, i32(round(i.a.w)), i.a.w > 0.5), 0, maxL);
    let tx = textureSampleGrad(tPropAlb, sW, uv, ly, duvX, duvY).rgb;
    let tn = textureSampleGrad(tPropNrm, sW, uv, ly, duvX, duvY).rgb * 2.0 - 1.0;
    N = normalize(M3 * vec3f(tn.xy * 1.15, max(tn.z, 0.2)));
    let silver = smoothstep(0.35, 0.78, wcFb2(P.xy * 1.8 + vec2f(P.z * 0.6)));
    alb = mix(tx, vec3f(wcLuma(tx)) * vec3f(0.95, 0.93, 0.90), silver * 0.45) * (0.82 + 0.30 * i.sd.x);
    rough = 0.84;
  } else if (abs(kind - 2.5) < 0.25) {
    let ly = clamp(select(4, i32(round(i.a.w)), i.a.w > 0.5), 0, maxL);
    let tx = textureSampleGrad(tPropAlb, sW, uv, ly, duvX, duvY).rgb;
    let tn = textureSampleGrad(tPropNrm, sW, uv, ly, duvX, duvY).rgb * 2.0 - 1.0;
    N = normalize(M3 * vec3f(tn.xy * 1.1, max(tn.z, 0.2)));
    let rust = smoothstep(0.48, 0.76, wcFb2(P.xy * 1.4 + vec2f(P.z * 1.2)) + (tx.r - tx.b) * 0.7);
    alb = mix(tx * 0.35, vec3f(0.18, 0.075, 0.032) * (0.7 + 0.6 * wcLuma(tx)), rust);
    f0 = mix(vec3f(0.46, 0.47, 0.48), vec3f(0.05), rust * 0.85);
    rough = mix(0.36, 0.78, rust);
  } else {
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
  let un = wcUnder(P, G);
  let nv = max(dot(N, V), 0.03);
  let baseAmb = select(wcEnvIrrad(N), i.light.rgb, wcLuma(i.light.rgb) > 0.005);
  let am = alb * lift(baseAmb, P, N, sh) * glow * mix(un, 1.0, 0.65 * sh);
  var direct = (alb * WC_INV_PI * wcSat(nl) + sunSpec(N, V, L, f0, rough)) * E * sh;
  if (wcLuma(trans) > 0.001) {
    let backGlow = pow(wcSat(dot(-V, L)), 4.0);
    direct += trans * WC_INV_PI * (0.45 * wcSat(-nl) + 1.35 * backGlow) * E * sh;
  }
  let env = wcEnvSpec(reflect(-V, N), rough) * envBRDF(f0, rough, nv) * 0.82;
  let c = direct + am + env;

  let ambShare = wcSat(wcLuma(am + env) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(wcFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare);
  return o;
}

// =============================================================================
// LAYER 4: INSTANCED 3D SCANNED NORDIC PINES, FIRS & SHRUBS (fsTreeZ + fsTree)
// =============================================================================
fn wcNordicNeedleColor(tx: vec3f, uv: vec2f, seed: f32, lf: f32) -> vec3f {
  let varN = wcVn2(uv * 32.0 + vec2f(seed * 57.0));
  var a = tx * mix(vec3f(0.84, 0.94, 0.98), vec3f(1.14, 1.02, 0.88), seed * seed) * (0.80 + 0.34 * fract(seed * 13.7));
  let lu = wcLuma(a);
  a = mix(vec3f(lu) * mix(vec3f(1.0), vec3f(0.78, 1.04, 0.74), lf), a, mix(0.72, 0.55, lf));
  let kd = fract(seed * 7.9);
  a *= mix(vec3f(1.0), select(select(vec3f(0.94, 0.92, 0.90), vec3f(0.82, 0.94, 0.96), kd < 0.70), vec3f(0.62, 0.74, 0.60), kd < 0.36), lf);
  return a * mix(vec3f(1.0), mix(vec3f(0.82, 0.88, 0.96), vec3f(1.22, 1.12, 0.92), varN), lf);
}

// Close-up procedural single-needle / sprig leaf SDF sharpening (low-sun leaf1() parity)
// Returns vec4f(sdf, normalTiltX, normalTiltY, leafId)
fn wcLeaf1(uv: vec2f) -> vec4f {
  let p = uv * vec2f(310.0);
  let b = floor(p - vec2f(0.5));
  var o = vec4f(9.0, 0.0, 0.0, 0.0);
  for (var i = 0; i < 4; i++) {
    let c = b + vec2f(f32(i & 1), f32(i >> 1));
    for (var k = 0; k < 2; k++) {
      let h = wcH21(c * 1.31 + vec2f(f32(k) * 17.0 + 3.0, 5.0));
      let g = wcH21(c * 2.17 + vec2f(f32(k) * 31.0 + 9.0, 11.0));
      let a = h * WC_TAU;
      let e = p - c - vec2f(0.5) - vec2f(cos(g * 40.0), sin(g * 40.0)) * 0.34;
      let ca = cos(a);
      let sa = sin(a);
      let q = vec2f(e.x * ca + e.y * sa, e.y * ca - e.x * sa);
      let l = 0.74 + 0.34 * g;
      let qx = q.x / l;
      let d = abs(q.y) - 0.24 * l * (1.0 - qx * qx) * (1.0 + 0.35 * qx);
      if (d < o.x && abs(q.x) < l) {
        let f = clamp(q.y * 9.0, -1.0, 1.0) * 0.44;
        o = vec4f(d, -sa * f + cos(g * 70.0) * 0.36, ca * f + sin(g * 70.0) * 0.36, g);
      }
    }
  }
  return o;
}

fn wcNear1(gx: vec2f, gy: vec2f, dim: vec2f, mo: f32, j: f32, dist: f32) -> bool {
  if (dist > 15.0) { return false; }
  let texels2 = max(max(dot(gx, gx), dot(gy, gy)) * dim.x * dim.y, 1e-9);
  return -0.5 * log2(texels2) - mo * 3.0 > 0.45 + j * 0.55;
}

// Pass A — Depth Cutout Prepass (colorWriteMask = 0, depthWrite = true, depthCompare = 'greater')
@fragment
fn fsTreeZ(i: IOut) {
  wcFragPx = i.pos.xy;
  // ---- STRICT TINT UNIFORMITY: hoist ALL derivatives BEFORE return/discard!
  let P = i.P;
  let uv = i.a.xy;
  let gx = dpdx(uv) * F.camUp.w;
  let gy = dpdy(uv) * F.camUp.w;
  let dPx = dpdx(P);
  let dPy = dpdy(P);
  if (i.a.z >= 19.5) { return; } // opaque trunk/bark writes depth directly

  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let G = normalize(cross(dPx, dPy) + vec3f(0.0, 0.0, 1e-5));
  let maxL = max(i32(textureNumLayers(tFoliageAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, maxL);
  let mo = smoothstep(1.5, 9.0, length(wcVel(i.cur, i.prv) * F.res.xy) * 0.5);
  let gk = mix(0.35, 0.80, mo);
  let t = textureSampleGrad(tFoliageAlb, sW, uv, ly, gx * gk, gy * gk);
  let dim = vec2f(textureDimensions(tFoliageAlb));
  let mip = max(0.0, 0.5 * log2(max(max(dot(gx, gx), dot(gy, gy)) * dim.x * dim.y, 1e-6)));
  let graze = smoothstep(0.14, 0.42, abs(dot(G, V)));
  let boughGap = wcAir(P);

  // Close-up < 14m single-needle/leaf SDF cutout sharpening
  if (wcNear1(gx, gy, dim, mo, noiseT(i.pos.xy + vec2f(11.0)), dist) && t.g > t.r * 0.88) {
    if (t.a * graze < 0.16 || boughGap || wcLeaf1(uv).x > 0.0) { discard; }
    return;
  }
  let cov = min(t.a * (1.0 + 0.22 * mip), 1.0) * graze;
  let thr = mix(0.42, mix(0.22 + 0.46 * noiseT(i.pos.xy), 0.34 + 0.14 * noiseT(i.pos.xy), mo), wcSat(mip * 0.70 + 0.15));
  if (cov < thr || boughGap) { discard; }
}

// Pass B — Foliage Color Pass (depthCompare = 'equal', depthWrite = false) + Bark Path
@fragment
fn fsTree(i: IOut, @builtin(front_facing) ff: bool) -> FO {
  wcFragPx = i.pos.xy;
  // ---- STRICT TINT UNIFORMITY: hoist ALL derivatives BEFORE any branch or early return!
  let P = i.P;
  let uv = i.a.xy;
  let gx = dpdx(uv) * F.camUp.w;
  let gy = dpdy(uv) * F.camUp.w;
  let dPx = dpdx(P);
  let dPy = dpdy(P);

  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  var G = normalize(cross(dPx, dPy) + vec3f(0.0, 0.0, 1e-5));
  if (dot(G, V) < 0.0) { G = -G; }
  let M = wcFrameOfGrad(dPx, dPy, gx, gy, G);
  let seed = i.sd.x;

  // v4 Opaque weathered dark Nordic pine bark + deep fissure AO + mossy root-collar contact AO (kind >= 19.5)
  if (i.a.z >= 19.5) {
    let maxP = max(i32(textureNumLayers(tPropAlb)) - 1, 0);
    let ly = clamp(select(5, i32(round(i.a.w)), i.a.w >= 0.0), 0, maxP);
    let G2 = normalize(i.N);
    let M2 = mat3x3f(M[0], M[1], G2);
    let t = textureSampleGrad(tPropAlb, sW, uv, ly, gx, gy).rgb;
    let n = textureSampleGrad(tPropNrm, sW, uv, ly, gx, gy).rgb * 2.0 - 1.0;
    let N = normalize(M2 * vec3f(n.xy * 1.45, max(n.z, 0.18)));
    let hAbove = wcSat((P.z - i.sd.w) / max(11.0 * i.sd.y, 2.5));
    // Weathered dark charcoal-umber base bark -> subtle russet-grey upper limbs (ZERO bright orange traffic poles!)
    let tGrey = vec3f(wcLuma(t));
    let darkBark = mix(tGrey * vec3f(0.24, 0.22, 0.20), t * vec3f(0.34, 0.28, 0.24), 0.42);
    let upperBark = mix(tGrey * vec3f(0.36, 0.31, 0.27), t * vec3f(0.48, 0.36, 0.28), 0.55);
    let rootCollarAO = mix(0.34, 1.0, smoothstep(0.0, 2.3 * i.sd.y, P.z - i.sd.w));
    let fissureAO = pow(wcSat(0.36 + 0.64 * n.z), 1.65);
    let alb = clamp(mix(darkBark, upperBark, smoothstep(0.42, 0.90, hAbove)) * (0.76 + 0.30 * seed), vec3f(0.014), vec3f(0.22));
    let sh = shadowWorld(P, G2, i.light.w) * wcPilotCast(P);
    let ao = fissureAO * rootCollarAO * mix(0.68, 1.0, hAbove);
    let baseAmb = select(wcEnvIrrad(N), i.light.rgb, wcLuma(i.light.rgb) > 0.005);
    let am = alb * lift(baseAmb, P, N, sh) * ao;
    let c = (alb * WC_INV_PI * wcSat(dot(N, L))
          + sunSpec(N, V, L, vec3f(0.028), 0.86)) * E * sh * rootCollarAO + am;
    var fo: FO;
    fo.color = vec4f(wcFog(c, P), 1.0);
    fo.vel = vec4f(wcVel(i.cur, i.prv), 1.0, wcSat(wcLuma(am) / max(wcLuma(c), 1e-5)) * 0.85);
    return fo;
  }

  // Scanned foliage cards (kind 10..19)
  let maxL = max(i32(textureNumLayers(tFoliageAlb)) - 1, 0);
  let ly = clamp(i32(round(i.a.w)), 0, maxL);
  let mo = smoothstep(1.5, 9.0, length(wcVel(i.cur, i.prv) * F.res.xy) * 0.5);
  let gk = mix(0.35, 0.80, mo);
  let t = textureSampleGrad(tFoliageAlb, sW, uv, ly, gx * gk, gy * gk);
  let dim = vec2f(textureDimensions(tFoliageAlb));
  let mip = max(0.0, 0.5 * log2(max(max(dot(gx, gx), dot(gy, gy)) * dim.x * dim.y, 1e-6)));
  let q = textureSampleGrad(tFoliageNrm, sW, uv, ly, gx * 0.45, gy * 0.45);
  let xy = q.xy * 2.0 - 1.0;
  let U = M[0];
  let W = -M[1];
  // P0-1 Fix (rallybench vegetation.md + Cycles truth): NEVER flip two-sided leaf normals toward V!
  // Flipping N -> -N makes backlit pine silhouettes reflect 2.6x fake front-surface mirror glare.
  let rawN = vec3f(xy, sqrt(max(1.0 - dot(xy, xy), 0.04)));
  var N = normalize(U * rawN.x + W * rawN.y + normalize(cross(U, W) + vec3f(0.0, 0.0, 1e-5)) * rawN.z);

  // Close-up < 14m single-needle normal folding & per-needle tonal variation (low-sun leaf1)
  var own = 1.0;
  if (wcNear1(gx, gy, dim, mo, 0.35, dist) && t.g > t.r * 0.88) {
    let lf1 = wcLeaf1(uv);
    if (lf1.x < 9.0) {
      N = normalize(N + (U * lf1.y + W * lf1.z) * 1.1);
      own = (0.72 + 0.56 * lf1.w) * (1.0 + 0.32 * smoothstep(0.02, 0.0, abs(lf1.x + 0.24)));
    }
  }

  // Smooth front/back view-normal weight wSide = clamp(0.5 + 2.5 * dot(N, V), 0, 1)
  let wSide = wcSat(0.5 + 2.5 * dot(N, V));
  let faceN = normalize(mix(-N, N, wSide) + V * 0.08);

  // Spherical crown normal blend + crown self-shadowing (self_)
  let wh = smoothstep(55.0, 125.0, dist);
  let crownN = normalize(normalize(i.N) + V * 0.40 * wh);
  let S = normalize(faceN * 0.64 + crownN * 0.52);
  let self_ = mix(1.0, 0.28 + 0.72 * smoothstep(-0.68, 0.42, dot(crownN, L)), wh);

  let lf = smoothstep(0.84, 0.94, t.g / max(t.r, 1e-4));
  let alb = clamp(wcNordicNeedleColor(t.rgb, uv, seed, lf) * vec3f(0.68, 0.82, 0.62) * own, vec3f(0.010), vec3f(0.165));
  // Cycles-calibrated golden-amber backlit needle subsurface transmittance (R:G:B = 1.55 : 1.00 : 0.41)
  let tr = alb * vec3f(1.56, 1.46, 0.58) * (0.32 + 0.68 * lf);
  let hCrown = wcSat((P.z - i.sd.w) / max(8.5 * i.sd.y, 2.0));
  let ao = clamp(q.z * 1.28, 0.14, 1.0) * (0.38 + 0.62 * hCrown);
  let thin = smoothstep(0.22, 0.88, 1.0 - abs(dot(normalize(i.N), V)));
  let sh = shadowWorld(P, vec3f(0.0, 0.0, 1.0), i.light.w) * wcPilotCast(P);
  let nlTrue = dot(N, L);
  let nlFace = dot(faceN, L);

  // Two-sided hemisphere ambient: front receives sky+probe E(+S), back blends warm transmitted E(-S)
  let skyFront = wcEnvIrrad(normalize(S + vec3f(0.0, 0.0, 0.45)));
  let skyBack = wcEnvIrrad(normalize(-S + vec3f(0.0, 0.0, 0.22))) * vec3f(0.86, 0.92, 0.58);
  let skyTwoSided = mix(skyBack, skyFront, 0.35 + 0.65 * wSide);
  let baseAmb = mix(skyTwoSided, select(skyTwoSided, i.light.rgb, wcLuma(i.light.rgb) > 0.005), 0.55);
  let dk = max(wcDim(baseAmb), (1.0 - sh) * 0.6) * smoothstep(85.0, 20.0, dist);
  let am = alb * mix(vec3f(1.0), vec3f(1.82, 1.68, 1.30), dk * 0.55) * lift(baseAmb, P, S, sh) * mix(ao, max(ao, 0.42), dk * 0.7);
  let Es = E * sh * self_;
  var c = (alb * wcSat(dot(S, L) * 0.82 + 0.18) * smoothstep(-0.28, 0.30, nlFace) * 1.36
         + tr * wcSat(-nlFace * 0.84 + 0.26) * mix(0.68, 1.28, thin)
         + tr * mix(0.35, 1.82, thin) * pow(wcSat(dot(-V, L)), 3.6)) * WC_INV_PI * Es * (0.20 + 0.80 * ao) + am;

  // Variance-preserving mip-widened waxy needle specular ONLY on true front-facing hemisphere (wSide)
  let mipNormLen = clamp(length(q.xy * 2.0 - 1.0), 0.0, 1.0);
  let needleSlopeVar = clamp((1.0 - mipNormLen) * 0.22 + 0.038 * mip, 0.0, 0.28);
  let needleRough = wcWiderRough(0.42, needleSlopeVar);
  let gl = wcSat(mip * 0.55);
  let frontSpecGate = wSide * smoothstep(-0.05, 0.22, nlTrue);
  c += (min(sunSpec(N, V, L, vec3f(0.038), needleRough), vec3f(mix(0.085, 0.014, gl))) * Es * frontSpecGate
     + baseAmb * (0.011 + 0.085 * pow(1.0 - abs(dot(faceN, V)), 4.0))) * ao * (0.25 + 0.75 * lf);

  let ambShare = wcSat(wcLuma(am) / max(wcLuma(c), 1e-5)) * 0.6;
  var fo: FO;
  fo.color = vec4f(wcFog(c, P), 1.0);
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

  // Nordic alpine straw, olive-moss, heather drifts (low-sun fsLeaf parity)
  let dr = wcVn2(P.xy * 0.15 + vec2f(3.0));
  let mo = wcVn2(P.xy * 0.46 + vec2f(20.0));
  let gp = wcVn2(P.xy * 0.070 + vec2f(41.0, 7.0));
  var alb = mix(vec3f(0.45, 0.42, 0.35), vec3f(0.32, 0.30, 0.23), seed);
  alb = mix(alb, vec3f(0.35, 0.33, 0.26), smoothstep(0.40, 0.72, dr) * 0.84);
  alb = mix(alb, vec3f(0.19, 0.225, 0.12), smoothstep(0.50, 0.80, gp) * (0.42 + 0.35 * seed));
  let nf = smoothstep(4.0, 20.0, dist);
  alb = mix(alb, vec3f(0.55, 0.52, 0.45), step(0.80, r) * mix(0.82, 0.35, nf) * smoothstep(0.42, 0.94, hFrac));
  alb = mix(alb, vec3f(0.24, 0.16, 0.09), step(r, 0.12) * 0.65);
  alb = mix(alb, vec3f(0.16, 0.19, 0.095), max(step(0.86, fract(seed * 7.3)), smoothstep(0.60, 0.85, mo)) * (1.0 - 0.74 * hFrac) * 0.78);

  // Macro tuft clumping: bright tuft crowns, dark root troughs
  let tuft = wcVn2(P.xy * 2.3 + vec2f(7.0)) * 0.62 + wcVn2(P.xy * 5.8 + vec2f(3.0)) * 0.38;
  alb *= mix(0.70 + 0.54 * fract(r * 17.3), 0.96, nf * 0.72)
       * mix(1.0, mix(0.34, 1.46, smoothstep(0.28, 0.70, tuft)), smoothstep(2.0, 10.0, dist) * mix(0.94, 0.58, smoothstep(0.1, 0.9, hFrac)))
       * mix(vec3f(0.50, 0.50, 0.44), vec3f(1.05), smoothstep(0.0, 0.55, hFrac));

  // Traveling wind-gust sheen as bent blades show pale underside
  alb *= 1.0 + (i.sd.z - 0.30) * 0.42 * smoothstep(0.15, 0.72, hFrac);

  let baseAmb = select(wcEnvIrrad(normalize(normalize(i.N) + vec3f(0.0, 0.0, 0.7))), i.light.rgb, wcLuma(i.light.rgb) > 0.005);
  let ff = mix(smoothstep(10.0, 46.0, dist), smoothstep(5.0, 17.0, dist), wcDim(baseAmb));
  let ao = mix(0.24 + 0.76 * smoothstep(0.0, 0.75, hFrac), 0.70, ff * 0.72);
  let N = normalize(mix(normalize(i.N), vec3f(0.0, 0.0, 1.0), max(ff * 0.6, nf * 0.45)));
  let nl = dot(N, L);
  let sh = shadowWorld(P, vec3f(0.0, 0.0, 1.0), i.light.w) * wcPilotCast(P);

  // Warm gorge bounce in shade so Nordic straw/heather stays warm instead of flat grey-teal
  let shadeW = max(wcDim(baseAmb), 1.0 - sh) * smoothstep(105.0, 35.0, dist);
  alb = mix(alb, mix(vec3f(wcLuma(alb)), alb, 0.42) * vec3f(1.20, 1.0, 0.70), 0.72 * shadeW);
  let am = alb * lift(baseAmb, P, N, sh) * ao * mix(vec3f(1.0), vec3f(1.36, 1.10, 0.78), shadeW);
  let tr = alb * vec3f(1.04, 0.99, 0.88);
  var c = (alb * wcSat(nl * 0.8 + 0.2) + tr * wcSat(-nl * 0.8 + 0.2) * 1.10 + tr * 0.42 * pow(wcSat(dot(-V, L)), 6.0))
        * WC_INV_PI * E * sh * mix(0.35, 1.0, ao) + am;
  c += vec3f(0.04) * pow(1.0 - abs(dot(N, V)), 4.0) * E * 0.10 * sh * (1.0 - ff);

  let ambShare = wcSat(wcLuma(am) / max(wcLuma(c), 1e-5)) * 0.6;
  var fo: FO;
  fo.color = vec4f(wcFog(c, P), 1.0);
  fo.vel = vec4f(wcVel(i.cur, i.prv), 0.72 * (1.0 - 0.4 * wcClose(P)), ambShare);
  return fo;
}

// =============================================================================
// LAYER 6: SHUTTER-INTEGRATED CROSS-CANYON WARNING STEEL CABLES (vsWire/fsWire)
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
  @location(3) k: vec3f,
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
  let alpha = wcSat(1.0 - pow(1.0 - 0.82 * rawAlpha, 1.65));
  if (alpha < 0.004) { discard; }

  let V = normalize(F.camPos.xyz - i.P);
  let L = F.sunDir.xyz;
  let T = normalize(i.T);
  let N = normalize(V - T * dot(V, T) + vec3f(0.0, 0.0, 1e-4));
  let H = normalize(V + L);
  let th = dot(T, H);
  let spec = pow(sqrt(max(1.0 - th * th, 0.0)), 28.0) * 0.55;
  let sh = shadowWorld(i.P, N, 1.0);
  let steel = vec3f(0.045, 0.048, 0.054);
  let col = (steel * WC_INV_PI * (0.35 + 0.65 * wcSat(dot(N, L))) + vec3f(0.45, 0.46, 0.48) * spec) * F.sunE.rgb * sh
          + steel * wcEnvIrrad(N) * 0.9;
  let fogged = wcFog(col, i.P);

  var o: FO;
  o.color = vec4f(fogged * alpha, alpha);
  o.vel = vec4f(0.0, 0.0, 1.0, 0.0);
  return o;
}

// =============================================================================
// FJORD SEA (Z = 0) — low-sun 3-octave spectrum + 3 crossing swells + wcCaps whitecaps
// =============================================================================
struct SOut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) cur: vec4f,
  @location(2) prv: vec4f,
};

// Shared analytic distant ocean (8 km .. 240 km) evaluated identically by fsSea near Z_FAR and fsSky beyond Z_FAR!
fn wcDistantOcean(rayDir: vec3f) -> vec3f {
  let dz = min(rayDir.z, -1e-4);
  let tSea = min(-max(F.camPos.z, 1.0) / dz, 240000.0);
  let Vsea = -rayDir;
  let nvSea = max(Vsea.z, 0.002);
  let Rsea = normalize(vec3f(rayDir.xy, abs(rayDir.z) + 0.020));
  let skyA = wcEnvIrrad(vec3f(0.0, 0.0, 1.0));
  let bodySea = vec3f(0.0135, 0.0380, 0.0480) * (skyA * 1.75 + F.sunE.rgb * wcSat(F.sunDir.z) * 0.95);
  let envRaw = envR(Rsea, 0.16);
  let envSea = mix(envRaw, vec3f(wcLuma(envRaw)), 0.24) * vec3f(0.80, 0.89, 0.90);
  let FrSea = 0.082 + 0.918 * pow(1.0 - max(nvSea, 0.035), 3.55);
  // Wide, soft, HDR-clamped distant sun shimmer that fades smoothly by 16 km (ZERO D_ggx=400 hollow orange ellipse!)
  let rawGlit = sunSpec(vec3f(0.0, 0.0, 1.0), Vsea, F.sunDir.xyz, vec3f(0.02), 0.38) * F.sunE.rgb * 0.22;
  let glitter = min(rawGlit, vec3f(0.55, 0.48, 0.40)) * (1.0 - smoothstep(8500.0, 16500.0, tSea));
  var seaCol = mix(bodySea, envSea, FrSea) + glitter;
  let fogP = F.camPos.xyz + rayDir * min(tSea, 16000.0);
  seaCol = mix(seaCol, wcFog(seaCol, fogP), 0.84);
  let horSky = sky(normalize(vec3f(rayDir.xy, 0.0025)));
  let ext = 1.0 - exp(-max(tSea - 9500.0, 0.0) * 0.000038);
  return mix(seaCol, horSky, clamp(ext, 0.0, 0.98));
}

@vertex
fn vsSea(@builtin(vertex_index) vi: u32) -> SOut {
  var c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                          vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let q = c[vi % 6u];
  let ctr = floor(F.camPos.xy / 64.0) * 64.0;
  let wp = vec4f(ctr + q * 15400.0, 0.0, 1.0);
  var o: SOut;
  o.pos = F.vp * wp;
  o.P = wp.xyz;
  o.cur = F.vpNoJitter * wp;
  o.prv = F.vpPrev * wp;
  return o;
}

// Off-axis sea-stack shoals matching src/track_path.js (1e53ca0)
fn wcSeaStack(k: u32) -> vec4f {
  var s0 = 3320.0; var u0 = -138.0; var r0 = 24.0; var h0 = 14.0;
  if (k == 1u) { s0 = 3580.0; u0 = 148.0; r0 = 28.0; h0 = 16.0; }
  else if (k == 2u) { s0 = 3840.0; u0 = -162.0; r0 = 32.0; h0 = 18.0; }
  else if (k == 3u) { s0 = 4040.0; u0 = 132.0; r0 = 22.0; h0 = 12.0; }
  let dx0 = wcSpineDx(s0);
  let inv0 = inverseSqrt(dx0 * dx0 + 1.0);
  return vec4f(wcSpineX(s0) + u0 * inv0, s0 - u0 * dx0 * inv0, r0, h0);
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
  return 1.0 - smoothstep(st.w * 0.55, st.w * 0.95, z);
}

// Breaking gust whitecaps (low-sun caps() parity)
fn wcCaps(P: vec2f, cell: vec2f, sz: vec2f, g: f32, t: f32, f: vec2f, lace: f32, seed: f32) -> f32 {
  let q = vec2f(dot(P, SW1), dot(P, vec2f(-SW1.y, SW1.x))) / cell;
  let far = max(smoothstep(0.22, 0.50, f.x / cell.x), smoothstep(0.22, 0.50, f.y / cell.y));
  let pr = clamp((g - 0.54) * 0.62, 0.008, 0.60);
  var c = 0.0;
  if (far < 1.0) {
    let i = floor(q - vec2f(0.5));
    for (var a = 0; a < 2; a++) {
      for (var b = 0; b < 2; b++) {
        let j = i + vec2f(f32(a), f32(b));
        let r0 = wcH21(j + vec2f(seed));
        let life = t / (6.0 + 4.0 * r0) + r0 * 7.0;
        let k = floor(life);
        let u = life - k;
        let r1 = wcH21(j * 1.7 + vec2f(k * 3.1 + seed + 5.0));
        if (r1 > pr) { continue; }
        let r2 = wcH21(j + vec2f(k * 7.3 + seed + 11.0));
        let r3 = wcH21(j * 2.3 + vec2f(k * 1.9 + seed + 23.0));
        let at = j + vec2f(0.5) + (vec2f(r2, r3) - vec2f(0.5)) * vec2f(0.44, 0.40);
        var d = (q - at) * cell;
        d.x -= 1.7 * sz.x * (1.0 - exp(-u * 5.0)) + (r1 - 0.3) * d.y * 0.3 - d.y * d.y * 0.018 / sz.x;
        let z = sz * (0.55 + 0.9 * r3) * vec2f(1.0 + 1.6 * u, 1.0);
        let w = sqrt(z * z + f * f * 0.36);
        let env_ = smoothstep(0.0, 0.07, u) * pow(1.0 - smoothstep(0.12, 0.95, u), 1.5);
        let e = min(exp(-dot(d / w, d / w) * 1.3) * 1.7 * z.x * z.y / max(w.x * w.y, 1e-4), 1.0);
        let near = 1.0 - smoothstep(0.25, 1.2, max(f.x / z.x, f.y / z.y));
        c += env_ * mix(e, smoothstep(0.18 + 0.42 * u, 0.62 + 0.2 * u, e * (0.35 + 1.15 * lace)), near);
      }
    }
  }
  return mix(c, pr * 0.36 * sz.x * sz.y * 3.0 / (cell.x * cell.y), far);
}

@fragment
fn fsSea(i: SOut) -> FO {
  wcFragPx = i.pos.xy;
  // ---- STRICT TINT UNIFORMITY: hoist ALL derivatives BEFORE any branch!
  let P3 = i.P;
  let P = P3.xy;
  let t = F.time.x;
  let r2a = wcRot2(0.7);
  let r2b = wcRot2(-1.1);
  let u1 = (P + vec2f(5.5, -3.1) * t) / 410.0;
  let u2 = (r2a * P + vec2f(-1.9, 3.4) * t) / 97.0;
  let u3 = (r2b * P + vec2f(1.3, 1.6) * t) / 23.0;
  let du1x = dpdx(u1) * F.camUp.w; let du1y = dpdy(u1) * F.camUp.w;
  let du2x = dpdx(u2) * F.camUp.w; let du2y = dpdy(u2) * F.camUp.w;
  let du3x = dpdx(u3) * F.camUp.w; let du3y = dpdy(u3) * F.camUp.w;
  let g1 = length(fwidth(u1)) * 1024.0 * F.camUp.w;
  let g2 = length(fwidth(u2)) * 1024.0 * F.camUp.w;
  let g3 = length(fwidth(u3)) * 1024.0 * F.camUp.w;
  let f0 = fwidth(P);
  let q1 = wcVn2(P * 0.0034 + vec2f(t * 0.006, 0.0));
  let q2 = wcVn2(P * 0.0105 + vec2f(3.0, t * 0.012));
  let sw0 = 3.4 * q1 + 2.1 * q2;
  let sa = dot(P, SW1) * 0.0698 + sw0;
  let sb = dot(P, SW2) * 0.1083 - sw0 * 1.4;
  let sc = dot(P, SW3) * 0.235 + sw0 * 2.1 + 1.6 * wcVn2(P * 0.031);
  let fwSa = fwidth(sa) * F.camUp.w;
  let fwSb = fwidth(sb) * F.camUp.w;
  let fwSc = fwidth(sc) * F.camUp.w;

  let toCam = F.camPos.xyz - P3;
  let d = length(toCam);
  let V = toCam / max(d, 1e-3);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let storm = wcSat(F.weather.z);

  // 3-octave scrolling wave normal spectrum
  let a = textureSampleGrad(tGroundN, sW, u1, 6, du1x, du1y).rgb * 2.0 - 1.0;
  let b = textureSampleGrad(tGroundN, sW, u2, 6, du2x, du2y).rgb * 2.0 - 1.0;
  let e = textureSampleGrad(tGroundN, sW, u3, 6, du3x, du3y).rgb * 2.0 - 1.0;
  let lost = vec3f(smoothstep(1.0, 90.0, g1), smoothstep(1.0, 60.0, g2), smoothstep(1.0, 40.0, g3));
  let gust = (0.44 + 0.92 * smoothstep(0.22, 0.80, wcFb2(P * 0.0011 + vec2f(t * 0.004, 0.0)))
           + 0.16 * (wcVn2(P * vec2f(0.011, 0.006) + vec2f(t * 0.03, 0.0)) - 0.5)) * (1.0 + 0.45 * storm + F.reserved[1].z);
  let sl = (a.xy * 0.30 + (transpose(r2a) * b.xy) * 0.26 + (transpose(r2b) * e.xy) * 0.22) * gust;

  // 3 crossing long-swell trains (SW1, SW2, SW3)
  let set1 = smoothstep(0.25, 0.80, q1 * 0.55 + q2 * 0.45);
  let set2 = smoothstep(0.30, 0.80, (1.0 - q1) * 0.5 + q2 * 0.5);
  let set3 = smoothstep(0.25, 0.75, wcVn2(P * 0.0062 + vec2f(-t * 0.02, 9.0)));
  let ka = 1.0 - smoothstep(0.5, 2.4, fwSa);
  let kb = 1.0 - smoothstep(0.5, 2.4, fwSb);
  let kc = 1.0 - smoothstep(0.5, 2.4, fwSc);
  let ct = cos(sc - t * 1.52);
  let swl = SW1 * cos(sa - t * 0.83) * (0.010 + 0.064 * set1) * ka
          + SW2 * cos(sb - t * 1.03) * (0.006 + 0.044 * set2) * kb
          + SW3 * ct * (0.012 + 0.050 * set3) * (0.72 + 0.28 * ct) * kc;
  let N = normalize(vec3f(-sl - swl, 1.0));

  // Roughness-tilted grazing reflection vector (low-sun line 694!)
  let ms = (0.0040 + 0.010 * lost.x + 0.012 * lost.y + 0.012 * lost.z) * gust * gust;
  let nv = max(dot(N, V), 0.03);
  let R0 = reflect(-V, N);
  let rf = clamp(sqrt(sqrt(ms * 2.0)), 0.035, 0.48);
  let R = normalize(vec3f(R0.xy, abs(R0.z) + 1.25 * sqrt(ms) + 0.03));
  let Fr = 0.082 + 0.918 * pow(1.0 - max(nv, sqrt(ms) * 0.55), 3.55);

  // Shoreline & off-axis sea-stack shoals (matching organic fjord coastline meander!)
  let su = wcTrackSU(P3);
  let sgnU = select(-1.0, 1.0, su.y >= 0.0);
  let coastMeander = smoothstep(2550.0, 3200.0, su.x)
                   * ((wcFb2(vec2f(su.x * 0.0019 + 1.7, sgnU * 2.3)) - 0.46) * 210.0
                    + (wcVn2(vec2f(su.x * 0.0062, sgnU * 5.1)) - 0.5) * 78.0);
  let dShore = max((wcHalfWidth(su.x) + coastMeander) * 0.88 - abs(su.y), 0.0);
  var dp = select(200.0, dShore, P.y < 4350.0);
  var stackHit = 0.0;
  var stackSun = 1.0;
  for (var k = 0u; k < 4u; k++) {
    let st = wcSeaStack(k);
    let dc = max(distance(P, st.xy) - st.z * 1.15, 0.0);
    dp = min(dp, dc);
    stackHit = max(stackHit, wcRayStack(P3, R, st));
    stackSun = min(stackSun, 1.0 - wcRayStack(P3, L, st));
  }

  // Deep emerald-slate fjord water body scattering
  let skyA = wcEnvIrrad(vec3f(0.0, 0.0, 1.0));
  let deepCol = mix(vec3f(0.030, 0.080, 0.078), vec3f(0.0135, 0.0380, 0.0480), smoothstep(0.0, 36.0, dp));
  let body = deepCol * (skyA * 1.75 + E * wcSat(L.z) * 0.95)
           + vec3f(0.004, 0.022, 0.018) * E * wcSat(a.z * 0.5 + 0.15) * pow(wcSat(dot(-V, L) * 0.5 + 0.5), 4.0) * 0.40;

  var envRef = wcCanyonEnv(R, rf, P3);
  envRef = mix(envRef, vec3f(0.055, 0.054, 0.052) * (E * 0.06 + skyA * 0.35), stackHit * 0.86);
  envRef = mix(envRef, vec3f(wcLuma(envRef)), 0.24) * vec3f(0.80, 0.89, 0.90);

  let sh = shadowWorld(P3, vec3f(0.0, 0.0, 1.0), 1.0) * stackSun * wcPilotCast(P3);
  let spec = sunSpec(N, V, L, vec3f(0.02), rf) * E * sh * 0.92;
  var c = mix(body, envRef, Fr) + spec;

  // Breaking gust whitecaps (wcCaps) + shoreline / shoal surf lace
  let fq = vec2f(abs(SW1.x) * f0.x + abs(SW1.y) * f0.y, abs(SW1.y) * f0.x + abs(SW1.x) * f0.y) * F.camUp.w;
  var lc = wcFb2(P * 0.42 + e.xy * 0.6);
  if (d < 900.0) {
    let l2 = wcFb2(P * 1.7 + e.xy * 1.5 + b.xy);
    lc = mix(lc, wcSat((lc * 0.45 + l2 * 0.75 - 0.60) * 2.1 + 0.42), smoothstep(900.0, 350.0, d));
  }
  let Pc = P + e.xy * 2.2 + b.xy * 3.0;
  let cap = min(wcCaps(Pc, vec2f(38.0, 46.0), vec2f(2.4, 9.0), gust, t, fq, lc, 0.0)
              + wcCaps(Pc, vec2f(17.0, 21.0), vec2f(1.0, 3.1), gust, t, fq, lc, 40.0), 1.0);
  let farF = wcSat(d / 2600.0);
  var ln = 0.0;
  if (dp < 34.0) {
    let wsh = dp * mix(0.42, 0.27, farF) - t * 0.55 + 3.4 * wcVn2(P * 0.012) + 1.3 * wcVn2(P * 0.041 + vec2f(7.0));
    ln = pow(wcSat(sin(wsh) * 0.5 + 0.5), mix(5.0, 2.6, farF)) * smoothstep(9.0 + 21.0 * farF, 1.0, dp)
       * (0.55 + 0.75 * smoothstep(0.30, 0.62, wcVn2(P * 0.0085 + vec2f(t * 0.01, 0.0))))
       + smoothstep(2.6 + 15.0 * farF * (0.25 + 1.3 * wcVn2(P * 0.013)), 0.2, dp);
  }
  var foam = 0.0;
  if (ln + cap > 0.004) {
    let lace = wcFb2(P * 0.09 + a.xy * 2.0);
    foam = wcSat(cap + wcSat(ln * 1.5) * smoothstep(0.30 - 0.22 * farF, 0.62 - 0.18 * farF, lace + 0.22 * ln));
  }
  let fa = vec3f(0.76, 0.79, 0.80);
  let foamCol = fa * WC_INV_PI * mix(E, vec3f(wcLuma(E)), 0.50) * (wcSat(L.z) * 0.9 + 0.17 + 0.30 * pow(wcSat(dot(-V, L)), 4.0)) * sh
              + fa * skyA * 0.90;
  c = mix(c, foamCol, foam * 0.92);

  let ambShare = wcSat(wcLuma(mix(body, envRef, Fr)) / max(wcLuma(c), 1e-5));
  // v4.1 Seamless Infinite Ocean: blend near waves smoothly into wcDistantOcean before Z_FAR so fsSea == fsSky at 14..16 km!
  let nearSea = mix(c, wcFog(c, P3), mix(0.45, 0.84, smoothstep(4200.0, 11500.0, d)));
  let farSea = wcDistantOcean(normalize(P3 - F.camPos.xyz));
  let farBlend = smoothstep(8200.0, 13800.0, d);
  var o: FO;
  o.color = vec4f(mix(nearSea, farSea, farBlend), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare * (1.0 - 0.5 * farBlend));
  return o;
}

// =============================================================================
// WATERFALLS — multi-strand rock-hugging turbulent cascades + mist spray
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
  // v4 True 3D Multi-Sheet Cascade: 3 staggered parabolic free-fall curtains + billowing spray veil per waterfall!
  let wi = min(ii / 3u, 1u);
  let layer = f32(ii % 3u);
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
  let uMid = 1.0 - abs(uv.x * 2.0 - 1.0);
  let width = top.w * (0.72 + 1.38 * v) * (0.85 + 0.22 * layer);
  let stepOut = 0.16 * sin(v * 19.0 + layer * 1.4) * sin(v * 6.5);
  // Parabolic 3D jet arch + cylindrical cross-camber so waterfall has real 3D volume from every angle!
  let jetThrow = (0.38 + 0.28 * layer) * sqrt(v) + 0.22 * layer * v * (1.0 - 0.35 * v) + 0.16 * uMid;
  let latShift = (layer - 1.0) * top.w * 0.22 * sin(v * 4.5 + layer);
  let ctr = mix(top.xyz, bot.xyz, v) + vec3f(outward * top.w * (jetThrow + stepOut) + across * latShift, 0.0);
  let P = ctr + vec3f(across * (uv.x - 0.5) * 2.0 * width, 0.0);
  o.pos = F.vp * vec4f(P, 1.0);
  o.P = P;
  o.uv = vec2f(uv.x + layer * 0.37, uv.y);
  o.flow = max(bot.w, 0.05) * (1.0 - 0.15 * layer);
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
  let warp = (wcFb2(vec2f(x * 5.2, v * 4.0 - t * 0.55)) - 0.5) * (0.09 + 0.20 * v);
  let xw = x + warp;
  let fall = pow(v, 0.62) * 9.5 - t * 1.75 * i.flow;
  // Multi-strand separate falling water veins broken by horizontal rock ledges
  let strands = smoothstep(0.28, 0.72, 0.5 + 0.5 * sin(xw * 21.0 + wcVn2(vec2f(xw * 7.0, v * 5.0)) * 3.5));
  let ledgeBreak = 0.58 + 0.42 * smoothstep(0.25, 0.85, wcVn2(vec2f(xw * 4.0, v * 11.0)));
  let plume = wcFb2(vec2f(xw * 16.0, fall * 2.6));
  let fine = wcVn2(vec2f(xw * 54.0 + 7.0, fall * 10.5));
  let edge = smoothstep(0.06, 0.30, xw) * (1.0 - smoothstep(0.70, 0.94, xw));
  let curtain = wcSat((plume * 0.65 + fine * 0.40 - 0.38) * 1.85) * edge * (0.35 + 0.65 * strands) * ledgeBreak * (1.0 - 0.65 * smoothstep(0.78, 1.0, v));
  let mistN = wcFb2(vec2f(x * 3.8 + t * 0.22, v * 4.2 - t * 0.55));
  let mist = smoothstep(0.48, 0.95, v) * (1.0 - 0.45 * smoothstep(0.92, 1.0, v)) * (0.26 + 0.50 * mistN) * smoothstep(0.0, 0.38, x) * (1.0 - smoothstep(0.62, 1.0, x));
  let alpha = wcSat(curtain * 0.88 + mist * 0.58) * smoothstep(0.0, 0.05, v);
  let V = normalize(F.camPos.xyz - P);
  let L = F.sunDir.xyz;
  let mu = dot(-V, L);
  let sh = max(shadowWorld(P, V, 1.0), 0.32);
  var col = (F.sunE.rgb * sh * (0.24 + 1.75 * wcHG(mu, 0.58)) + wcEnvIrrad(vec3f(0.0, 0.0, 1.0)) * 1.05) * vec3f(0.94, 0.97, 1.0) * 0.96;
  let ang = acos(clamp(dot(-V, -L), -1.0, 1.0));
  let bow = exp(-pow((ang - 0.7330) / 0.016, 2.0));
  col += F.sunE.rgb * sh * mist * bow * wcSpectrum(wcSat((ang - 0.7068) / 0.0524)) * 0.08;
  var o: FO;
  o.color = vec4f(wcFog(col, P) * alpha, alpha);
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
  let dPx = dpdx(P);
  let dPy = dpdy(P);
  var N = normalize(cross(dPx, dPy) + vec3f(0.0, 0.0, 1e-5));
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
  c = wcFog(c, P);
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
  // Horizon-only atmospheric tie-in (d.z < 0.09) so upper sky stays deep saturated cobalt while horizon haze is buttery smooth;
  // below d.z < 0, render infinite analytic ocean matching fsSea seamlessly across Z_FAR!
  let horFogW = 1.0 - smoothstep(0.005, 0.095, d.z);
  if (horFogW > 0.001 && d.z > -0.003) {
    c = mix(c, wcFog(c, F.camPos.xyz + d * 6000.0), horFogW);
  }
  if (F.camPos.z > 1.0 && d.z < 0.0) {
    let seaInf = wcDistantOcean(vec3f(d.xy, min(d.z, -1e-4)));
    c = mix(c, seaInf, smoothstep(0.0, -0.0018, d.z));
  }
  var o: FO;
  o.color = vec4f(c, 1.0);
  o.vel = vec4f(wcVel(F.vpNoJitter * vec4f(d, 0.0), F.vpPrev * vec4f(d, 0.0)), 1.0, 0.0);
  return o;
}


// =============================================================================
// v4 TRUE 3D WEBGPU DEPTH-OCCLUDED AERIAL GATES, THERMAL RIBBONS & RIVAL BEACON
// Tested against main reverse-Z depth32float so pilot wings, pine trees & cliffs
// naturally occlude distant gates & thermals in 3D, with sun shading & motion blur!
// =============================================================================
struct GateIn {
  @builtin(vertex_index) vi: u32,
  @location(0) g0: vec4f,   // center.xyz, radius
  @location(1) g1: vec4f,   // right.xyz, tubeR (or topZ for thermal ribbon)
  @location(2) g2: vec4f,   // up.xyz, kind (0=gate, 1=active target gate, 2=thermal ribbon, 3=rival beacon)
  @location(3) g3: vec4f,   // color.rgb, state
};
struct GateOut {
  @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) N: vec3f,
  @location(2) uv: vec2f,
  @location(3) col: vec4f,  // rgb, alphaOrGlow
  @location(4) cur: vec4f,
  @location(5) prv: vec4f,
  @location(6) @interpolate(flat) kind: f32,
};

const WC_GATE_RING_SEGS: u32 = 48u;
const WC_GATE_TUBE_SIDES: u32 = 8u;

@vertex
fn vsGate(in: GateIn) -> GateOut {
  var cQuad = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0),
                              vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let q = cQuad[in.vi % 6u];
  let quad = in.vi / 6u;
  let kind = in.g2.w;
  let t = F.time.x;
  let tPrev = t - max(F.time.y, 1e-4);
  var o: GateOut;

  if (abs(kind - 2.0) < 0.25) {
    // Kind 2: 3D Spiraling Sunlit Thermal Updraft Air-Current Ribbons (3 strands x 128 vertical quads = 2304 verts)
    let strand = quad % 3u;
    let seg = quad / 3u;
    if (seg >= 128u) {
      o.pos = vec4f(0.0, 0.0, -2.0, 1.0);
      o.P = vec3f(0.0); o.N = vec3f(0.0, 0.0, 1.0); o.uv = vec2f(0.0);
      o.col = vec4f(0.0); o.cur = vec4f(0.0); o.prv = vec4f(0.0); o.kind = kind;
      return o;
    }
    let vFrac = (f32(seg) + q.y) / 128.0;
    let baseZ = in.g0.z;
    let topZ = max(in.g1.w, baseZ + 80.0);
    let z = mix(baseZ, min(topZ, baseZ + 420.0), vFrac);
    let rad = in.g0.w * (0.50 + 0.36 * sin(vFrac * WC_PI));
    let ang = vFrac * WC_TAU * 2.6 - t * 1.85 + f32(strand) * (WC_TAU / 3.0) + in.g3.w;
    let angP = vFrac * WC_TAU * 2.6 - tPrev * 1.85 + f32(strand) * (WC_TAU / 3.0) + in.g3.w;
    let halfW = mix(1.55, 0.65, vFrac);
    let rOff = (q.x - 0.5) * 2.0 * halfW;
    let dirR = vec3f(cos(ang), sin(ang), 0.0);
    let dirRP = vec3f(cos(angP), sin(angP), 0.0);
    let P = vec3f(in.g0.x, in.g0.y, z) + dirR * (rad + rOff * 0.45) + vec3f(0.0, 0.0, rOff * 0.85);
    let Pp = vec3f(in.g0.x, in.g0.y, z) + dirRP * (rad + rOff * 0.45) + vec3f(0.0, 0.0, rOff * 0.85);
    let fadeV = smoothstep(0.0, 0.12, vFrac) * (1.0 - smoothstep(0.76, 1.0, vFrac));
    let wp = vec4f(P, 1.0);
    o.pos = F.vp * wp;
    o.P = P;
    o.N = normalize(dirR + vec3f(0.0, 0.0, 0.35));
    o.uv = vec2f(q.x, vFrac);
    o.col = vec4f(in.g3.rgb, fadeV);
    o.cur = F.vpNoJitter * wp;
    o.prv = F.vpPrev * vec4f(Pp, 1.0);
    o.kind = kind;
    return o;
  }

  // Kind 0, 1 & 3: True 3D Sculpted Aerofoil Torus Gate (48 ring segs x 8 tube sides) with 4 Red-Bull/Nordic Pylon Pods!
  let iRing = quad / WC_GATE_TUBE_SIDES;
  let iSide = quad % WC_GATE_TUBE_SIDES;
  if (iRing >= WC_GATE_RING_SEGS) {
    o.pos = vec4f(0.0, 0.0, -2.0, 1.0);
    o.P = vec3f(0.0); o.N = vec3f(0.0, 0.0, 1.0); o.uv = vec2f(0.0);
    o.col = vec4f(0.0); o.cur = vec4f(0.0); o.prv = vec4f(0.0); o.kind = kind;
    return o;
  }
  let u = (f32(iRing) + q.x) / f32(WC_GATE_RING_SEGS);
  let v = (f32(iSide) + q.y) / f32(WC_GATE_TUBE_SIDES);
  let ctr = in.g0.xyz;
  let R_ax = normalize(in.g1.xyz + vec3f(1e-5, 0.0, 0.0));
  let U_ax = normalize(in.g2.xyz + vec3f(0.0, 0.0, 1e-5));
  let F_ax = normalize(cross(U_ax, R_ax));

  let isRival = abs(kind - 3.0) < 0.25;
  let spin = select(0.0, t * 2.2, isRival);
  let th = u * WC_TAU + spin;
  let ph = v * WC_TAU;
  let cTh = cos(th);
  let sTh = sin(th);
  let radOut = R_ax * cTh + U_ax * sTh;
  let majR = in.g0.w;

  // 4 sleek aerospace carbon-anodized collar brackets at 45/135/225/315 deg + slim aerofoil profile
  let pod4 = smoothstep(0.88, 0.985, abs(cos(th * 2.0)));
  let baseTube = max(in.g1.w, 0.11) * (1.0 + select(0.42, 0.20, isRival) * pod4);
  let nLocal = radOut * cos(ph) + F_ax * (sin(ph) * 1.45);
  let P = ctr + radOut * majR + (radOut * cos(ph) * baseTube + F_ax * (sin(ph) * baseTube * 1.52));
  let wp = vec4f(P, 1.0);
  o.pos = F.vp * wp;
  o.P = P;
  o.N = normalize(nLocal);
  o.uv = vec2f(u, v);
  o.col = in.g3;
  o.cur = F.vpNoJitter * wp;
  o.prv = F.vpPrev * wp;
  o.kind = kind;
  return o;
}

@fragment
fn fsGate(i: GateOut) -> FO {
  wcFragPx = i.pos.xy;
  let P = i.P;
  let toCam = F.camPos.xyz - P;
  let dist = length(toCam);
  let V = toCam / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  let E = F.sunE.rgb;
  let N = normalize(i.N);
  let kind = i.kind;
  var o: FO;

  // Transparent 3D Spiraling Thermal Updraft Ribbon (kind == 2)
  if (abs(kind - 2.0) < 0.25) {
    let edge = sin(clamp(i.uv.x, 0.0, 1.0) * WC_PI);
    let flow = 0.55 + 0.45 * sin(i.uv.y * 26.0 - F.time.x * 5.2);
    let distFade = 1.0 - smoothstep(1400.0, 2600.0, dist);
    let alpha = clamp(edge * edge * flow * i.col.a * distFade * 0.34, 0.0, 0.38);
    if (alpha < 0.004) { discard; }
    let sunLit = 0.45 + 0.55 * wcSat(dot(N, L) * 0.5 + 0.5);
    let col = i.col.rgb * (E * 0.14 * sunLit + wcEnvIrrad(vec3f(0.0, 0.0, 1.0)) * 0.85 + vec3f(0.42));
    let fogged = wcFog(col, P);
    o.color = vec4f(fogged * alpha, alpha);
    o.vel = vec4f(0.0, 0.0, VEL_SPRAY_TAG, 0.0);
    return o;
  }

  // Opaque True 3D Aerospace Carbon-Titanium Aerofoil Gate / Star-Ring / Rival Beacon (hardware reverse-Z depth occluded!)
  let th = i.uv.x * WC_TAU;
  let ph = i.uv.y * WC_TAU;
  let pod4 = smoothstep(0.90, 0.975, abs(cos(th * 2.0)));
  // Razor-thin recessed optical light-guide filament along the inner bevel (zero candy stripes!)
  let innerBand = pow(wcSat(-cos(ph)), 4.5) * (1.0 - 0.72 * pod4);
  let podAccent = smoothstep(0.955, 0.992, abs(cos(th * 2.0)));
  let isActive = select(0.0, 1.0, abs(kind - 1.0) < 0.25 || abs(kind - 3.0) < 0.25);
  let pulse = 0.88 + 0.18 * sin(F.time.x * 4.6 + i.col.a);

  // Matte brushed carbon-titanium aerofoil frame + 4 compact anodized crimson/saffron collar brackets
  let carbonAlb = vec3f(0.022, 0.025, 0.031);
  let podAlb = mix(vec3f(0.055, 0.060, 0.070), i.col.rgb * 0.46, podAccent);
  let alb = mix(carbonAlb, podAlb, pod4);
  let rough = mix(0.26, 0.34, pod4);
  let f0 = mix(vec3f(0.056), vec3f(0.14), pod4 * 0.4);

  let sh = max(shadowWorld(P, N, 1.0), 0.26);
  let nl = wcSat(dot(N, L));
  let nv = max(dot(N, V), 0.03);
  let direct = (alb * WC_INV_PI * nl + sunSpec(N, V, L, f0, rough)) * E * sh;
  let amb = alb * lift(wcEnvIrrad(N), P, N, sh);
  let env = wcEnvSpec(reflect(-V, N), rough) * envBRDF(f0, rough, nv) * 0.95;

  // Clean recessed optical LED guide filament (crisp aerospace realism without inflatable neon cartoon wash)
  let lumSun = clamp(wcLuma(E) / 12.0, 0.5, 1.35);
  let emitStrength = mix(1.25, 2.65, isActive) * pulse * lumSun;
  let emit = i.col.rgb * (innerBand * emitStrength + 0.14 * isActive * podAccent);
  let c = direct + amb + env + emit;

  let ambShare = wcSat(wcLuma(amb + env) / max(wcLuma(c), 1e-5));
  o.color = vec4f(wcFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, ambShare);
  return o;
}
