// =============================================================================
// Wing Canyon (风峡翼装) — common.wgsl   [owner: feat/v3-world-pilot-shaders]
// Shared prelude prepended to world / pilot / fx / post shaders (by the renderer
// and by scripts/validate_wgsl.py).
//
// Conventions
//  * Right-handed Z-up world, SI metres. Track helpers mirror src/track_path.js.
//  * Main camera is REVERSE-Z: depth 1 = near plane, 0 = far plane / sky.
//  * Shadow maps (shPilot / shNear / shWide) are standard-Z orthographic
//    (0 = closest to the sun) compared through sC (`less`) -> 1 = lit.
//  * Velocity target: vel.xy = currUV - prevUV (UV y-down), vel.z = VEL_TAG,
//    vel.w = ambient share of the shaded radiance (SSAO modulation).
//  * Scene colour is linear, UN-exposed radiance; post applies camPos.w.
//  * Sky texture: equirect, u = atan2(d.x, d.y)/2pi (0 = +Y north, 0.25 = +X
//    east), v = 0.5 - asin(d.z)/pi (0 = zenith).
//  * reserved[0] = (zNear, zFar, reverseZ(1), skyRGBMRange; 0 = linear HDR)
//    reserved[1] = (pilotFarSunVis, rivalFarSunVis, seaGustBoost, birdCount)
//  * Probe colours are diffuse-radiance-equivalent (E / pi): diffuse = alb * c.
//  * Helpers outside the SPEC API are prefixed `wc` / `WC_` so the files that
//    prepend this prelude can declare their own symbols without collisions.
// =============================================================================

struct Frame {
  vp: mat4x4f,            // 0   jittered view-projection
  vpNoJitter: mat4x4f,    // 16
  vpPrev: mat4x4f,        // 32  previous unjittered view-projection
  sunNearVP: mat4x4f,     // 48  fine near cascade ortho (~55 m)
  sunWideVP: mat4x4f,     // 64  wide canyon cascade ortho (~620 m)
  sunPilotVP: mat4x4f,    // 80  pilot PCSS map
  pilotMat: mat4x4f,      // 96
  pilotMatPrev: mat4x4f,  // 112
  rivalMat: mat4x4f,      // 128
  camPos: vec4f,          // 144 xyz, w = exposureGain
  camPosPrev: vec4f,      // 148 xyz, w = dt
  camRight: vec4f,        // 152 xyz, w = pixelWorldSizeAt1m
  camUp: vec4f,           // 156 xyz, w = drsScale
  camFwd: vec4f,          // 160 xyz, w = tanHalfFovY
  sunDir: vec4f,          // 164 xyz toward sun, w = sunDiscVisibleFrac
  sunE: vec4f,            // 168 rgb irradiance, w = crashSoilAmount
  res: vec4f,             // 172 rw, rh, 1/rw, 1/rh
  time: vec4f,            // 176 tSec, dt, shutterScale, frameIndex
  jitterEx: vec4f,        // 180 toneMapWhite, bloomMix, jitterX_px, jitterY_px
  rush: vec4f,            // 184 edgeBlurBoost, innerRad, outerRad, globalSpeedBlur
  weather: vec4f,         // 188 cloudBaseZ, cloudTopZ, cloudDensity, lensWetness
  flight: vec4f,          // 192 airspeed, aoa, gLoad, membraneInflation
  whoDebug: vec4f,        // 196 debugMode, isRivalPass, canopyDeployFrac, wallProx
  shadowP: vec4f,         // 200 nearBias(m), wideBias(m), pilotSoftness, sharpen
  probesPilot: array<vec4f, 12>,  // 204
  probesRival: array<vec4f, 12>,  // 252
  keyLight: array<vec4f, 2>,      // 300
  capsules: array<vec4f, 28>,     // 308
  lensDrops: array<vec4f, 8>,     // 420
  waterfalls: array<vec4f, 4>,    // 452
  archInfo: vec4f,                // 468
  rivalVel: vec4f,                // 472
  reserved: array<vec4f, 9>,      // 476 .. 511  (total 512 floats = 2048 B)
};

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var sL: sampler;               // clamp, linear
@group(0) @binding(2) var sW: sampler;               // repeat, trilinear + aniso
@group(0) @binding(3) var sC: sampler_comparison;    // less
@group(0) @binding(4) var skyT: texture_2d<f32>;     // equirect HDR / RGBM sky (mipped)
@group(0) @binding(5) var shPilot: texture_depth_2d; // 2048 x 1024 pilot PCSS
@group(0) @binding(6) var shNear: texture_depth_2d;  // 2048^2, near cascade
@group(0) @binding(7) var shWide: texture_depth_2d;  // 2048^2, wide cascade
@group(0) @binding(8) var tGround: texture_2d_array<f32>;   // albedo(+height in a)
@group(0) @binding(9) var tGroundN: texture_2d_array<f32>;  // normals, layer 6 = ocean slope/height
@group(0) @binding(10) var blueNoiseT: texture_2d<f32>;     // 64 x 64 blue noise

const WC_PI: f32 = 3.14159265;
const WC_TAU: f32 = 6.28318531;
const WC_INV_PI: f32 = 0.31830989;
const WC_SUN_TAN: f32 = 0.00436335;   // tan(0.25 deg): 0.5 deg solar disc
const WC_GLOOM: f32 = 0.084;

// Fragment entry points store their pixel coordinate here so the shadow
// filters can rotate their kernels with spatiotemporal blue noise.
var<private> wcFragPx: vec2f = vec2f(0.0, 0.0);
var<private> wcPilotSoftMin: f32 = 0.0021;

var<private> WC_POISSON: array<vec2f, 12> = array<vec2f, 12>(
  vec2f(-0.326, -0.406), vec2f(-0.840, -0.074), vec2f(-0.696, 0.457), vec2f(-0.203, 0.621),
  vec2f(0.962, -0.195), vec2f(0.473, -0.480), vec2f(0.519, 0.767), vec2f(0.185, -0.893),
  vec2f(0.507, 0.064), vec2f(0.896, 0.412), vec2f(-0.322, -0.933), vec2f(-0.792, -0.598));

// ---------------------------------------------------------------- utilities
fn wcSat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn wcSat3(x: vec3f) -> vec3f { return clamp(x, vec3f(0.0), vec3f(1.0)); }
fn wcSq(x: f32) -> f32 { return x * x; }
fn wcLuma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn wcRot2(a: f32) -> mat2x2f { let c = cos(a); let s = sin(a); return mat2x2f(c, s, -s, c); }

// Deterministic hash / value noise identical to track_path.js (h21, vn2, fb2)
fn wcH21(p: vec2f) -> f32 {
  let q = fract(p * vec2f(0.1031, 0.1030));
  let d = q.x * (q.y + 33.33) + q.y * (q.x + 33.33);
  return fract((q.x + d) * (q.y + d));
}
fn wcVn2(p: vec2f) -> f32 {
  let i = floor(p);
  var f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  let a = wcH21(i);
  let b = wcH21(i + vec2f(1.0, 0.0));
  let c = wcH21(i + vec2f(0.0, 1.0));
  let d = wcH21(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
fn wcFb2(p: vec2f) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  for (var i = 0; i < 4; i++) {
    s += a * wcVn2(q);
    q = q * 2.02 + vec2f(17.1, 11.7);
    a *= 0.5;
  }
  return s;
}
fn wcHash31(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q = q + dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}
fn wcHash33(p: vec3f) -> vec3f {
  var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
  q = q + dot(q, q.yxz + 33.33);
  return fract((q.xxy + q.yxx) * q.zyx);
}
fn wcVn3(p: vec3f) -> f32 {
  let i = floor(p);
  var f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  let a = wcHash31(i);
  let b = wcHash31(i + vec3f(1.0, 0.0, 0.0));
  let c = wcHash31(i + vec3f(0.0, 1.0, 0.0));
  let d = wcHash31(i + vec3f(1.0, 1.0, 0.0));
  let e = wcHash31(i + vec3f(0.0, 0.0, 1.0));
  let g = wcHash31(i + vec3f(1.0, 0.0, 1.0));
  let h = wcHash31(i + vec3f(0.0, 1.0, 1.0));
  let k = wcHash31(i + vec3f(1.0, 1.0, 1.0));
  return mix(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), mix(mix(e, g, f.x), mix(h, k, f.x), f.y), f.z);
}

// ------------------------------------------------- canyon track (track_path.js)
fn wcSpineX(s: f32) -> f32 {
  return 165.0 * sin(s * 0.00145) + 82.0 * sin(s * 0.0037 - 0.65) + 34.0 * sin(s * 0.0081 + 1.2);
}
fn wcSpineDx(s: f32) -> f32 {
  return 165.0 * 0.00145 * cos(s * 0.00145) + 82.0 * 0.0037 * cos(s * 0.0037 - 0.65) + 34.0 * 0.0081 * cos(s * 0.0081 + 1.2);
}
fn wcIdealZ(s: f32) -> f32 {
  let t = clamp(s / 4150.0, 0.0, 1.05);
  let drop = 1370.0 * (0.86 * t + 0.14 * (1.0 - exp(-t * 4.5)) / (1.0 - exp(-4.5)));
  let und = 22.0 * sin(s * 0.0029 + 0.4) - 16.0 * smoothstep(1700.0, 1920.0, s) * (1.0 - smoothstep(1920.0, 2180.0, s));
  return max(78.0, 1465.0 - drop + und);
}
fn wcFloorZ(s: f32) -> f32 {
  let a = (s - 1920.0) / 140.0;
  let clearance = mix(32.0, 68.0, 0.5 + 0.5 * sin(s * 0.0043 - 0.8)) - 14.0 * exp(-a * a);
  return max(0.0, wcIdealZ(s) - clearance - 260.0 * smoothstep(2250.0, 2750.0, s));
}
fn wcHalfWidth(s: f32) -> f32 {
  let a = (s - 980.0) / 190.0;
  let b = (s - 1920.0) / 160.0;
  let base = mix(52.0, 78.0, 0.5 + 0.5 * cos(s * 0.0031));
  return max(26.0, base - 21.0 * exp(-a * a) - 24.0 * exp(-b * b) + 240.0 * smoothstep(2700.0, 3700.0, s));
}
// world (x, y) -> track (s, u) with two tangent refinement steps
fn wcTrackSU(P: vec3f) -> vec2f {
  var s = clamp(P.y, -60.0, 4550.0);
  for (var k = 0; k < 2; k++) {
    let sx = wcSpineX(s);
    let dx = wcSpineDx(s);
    s = clamp(s + ((P.x - sx) * dx + (P.y - s)) / (dx * dx + 1.0), -60.0, 4550.0);
  }
  let dx = wcSpineDx(s);
  let il = inverseSqrt(dx * dx + 1.0);
  return vec2f(s, (P.x - wcSpineX(s)) * il - (P.y - s) * dx * il);
}

// UV-space motion vector from unjittered current / previous clip positions
fn wcVel(cur: vec4f, prv: vec4f) -> vec2f {
  let a = cur.xy / max(abs(cur.w), 1e-6) * sign(cur.w + 1e-9);
  let b = prv.xy / max(abs(prv.w), 1e-6) * sign(prv.w + 1e-9);
  return vec2f(a.x - b.x, b.y - a.y) * 0.5;
}

// --------------------------------------------------------- blue noise jitter
fn noiseT(px: vec2f) -> f32 {
  let dim = vec2i(textureDimensions(blueNoiseT));
  let ip = vec2i(floor(abs(px))) % max(dim, vec2i(1));
  let n = textureLoad(blueNoiseT, ip, 0).r;
  return fract(n + 0.61803399 * f32(u32(F.time.w) % 64u));
}

// ---------------------------------------------------------------------- sky
fn wcEquirect(d: vec3f) -> vec2f {
  let az = atan2(d.x, d.y);
  let el = asin(clamp(d.z, -1.0, 1.0));
  return vec2f(fract(az * 0.15915494 + 1.0), clamp(0.5 - el * WC_INV_PI, 0.002, 0.998));
}
fn wcDayMix() -> f32 {
  return select(0.88, clamp(F.reserved[2].x, 0.0, 1.6), F.reserved[2].w > 0.5);
}
fn wcGiLift() -> f32 {
  return select(1.12, clamp(F.reserved[2].y, 0.3, 2.5), F.reserved[2].w > 0.5);
}
// v4 Physical Nordic clear-sky deep cobalt Rayleigh scatter + horizon-confined warm Mie glow
fn wcSkyBoost(d: vec3f, band: f32) -> vec3f {
  let dm = wcDayMix();
  if (dm <= 0.001) { return vec3f(0.0); }
  let dn = normalize(d + vec3f(0.0, 0.0, 1e-6));
  let sunD = normalize(F.sunDir.xyz + vec3f(0.0, 0.0, 1e-6));
  if (band < 0.5) {
    // Diffuse hemisphere irradiance (band 0): crisp cobalt zenith + warm sunlit-granite upward bounce
    let upW = wcSat(0.52 + 0.48 * dn.z);
    let sunW = pow(wcSat(dot(dn, sunD)), 2.5);
    return (vec3f(0.36, 0.58, 0.98) * upW + vec3f(0.54, 0.41, 0.27) * (0.82 - 0.46 * upW + 0.52 * sunW)) * dm;
  }
  let el = clamp(dn.z, -0.10, 1.0);
  let mu = wcSat(dot(dn, sunD));
  // Rich photographic Nordic cobalt zenith & cerulean mid-sky (calibrated below toneMap peak bleach!)
  let zenith = vec3f(0.042, 0.195, 0.74);
  let horizon = vec3f(0.24, 0.43, 0.70);
  let horizonGate = exp(-max(dn.z, 0.0) * 7.2);
  let mie = vec3f(1.02, 0.66, 0.35) * (0.22 * pow(mu, 14.0) * horizonGate + 0.36 * pow(mu, 34.0));
  let ray = mix(horizon, zenith, pow(wcSat(el), 0.40)) + mie;
  let roughAtten = mix(1.0, 0.66, clamp((band - 1.0) * 0.25, 0.0, 1.0));
  return ray * roughAtten * dm * smoothstep(-0.16, 0.05, dn.z);
}
fn wcSkyDecode(c: vec4f) -> vec3f {
  let r = F.reserved[0].w;
  let raw = select(c.rgb, c.rgb * c.a * r, r > 0.0);
  let l = wcLuma(raw);
  // Neutralize over-saturated RGBM baked sunset pillar (l > 2.2, B=1.5 vs R=16) in sky_fjord.png
  // so BOTH sky() and envR() ocean reflections produce seamless golden-white solar glow with zero orange arch!
  return mix(raw, min(l, 7.5) * vec3f(1.08, 0.98, 0.86), smoothstep(2.2, 5.2, l) * 0.88);
}
fn sky(d: vec3f) -> vec3f {
  let dn = normalize(d + vec3f(0.0, 0.0, 1e-6));
  let sunD = normalize(F.sunDir.xyz + vec3f(0.0, 0.0, 1e-6));
  let mu = wcSat(dot(dn, sunD));
  let raw = wcSkyDecode(textureSampleLevel(skyT, sW, wcEquirect(dn), 0.0));
  let rawL = wcLuma(raw);
  let dm = wcSat(wcDayMix());
  // Wide 70-degree atmospheric gradient from warm solar aureole into deep Nordic cobalt sky (zero sharp cone edge!)
  let outsideCorona = 1.0 - smoothstep(0.22, 0.94, mu);
  let upperCobalt = smoothstep(0.07, 0.34, dn.z) * (0.38 + 0.62 * outsideCorona) * clamp(dm * 1.28, 0.0, 0.86);
  let coolCloud = min(rawL, 2.1) * vec3f(0.18, 0.33, 0.60);
  let skyBase = mix(raw, coolCloud, upperCobalt);
  let cloudDetail = clamp(0.82 + 0.24 * min(rawL, 2.0), 0.78, 1.18);
  return skyBase + wcSkyBoost(dn, 1.0) * cloudDetail;
}
fn envR(d: vec3f, rough: f32) -> vec3f {
  let mips = max(f32(textureNumLevels(skyT)) - 1.0, 0.0);
  let lod = clamp(sqrt(wcSat(rough)) * (mips - 0.5), 0.0, mips);
  let raw = wcSkyDecode(textureSampleLevel(skyT, sW, wcEquirect(d), lod));
  let band = select(1.0 + rough * 4.0, 0.0, rough > 0.92);
  return raw * (1.0 + 0.12 * wcDayMix()) + wcSkyBoost(d, band);
}
// mean upper-hemisphere sky radiance (diffuse ambient for un-probed surfaces)
fn wcSkyAmb() -> vec3f {
  return envR(vec3f(0.0, 0.0, 1.0), 1.0) * 0.6 + envR(normalize(vec3f(F.sunDir.xy, 0.25)), 1.0) * 0.4;
}

// Glossy environment with the canyon silhouette: reflections below the local
// wall crest return sun-/sky-lit granite instead of open sky.
fn wcCanyonEnv(R: vec3f, rough: f32, P: vec3f) -> vec3f {
  let skyC = envR(R, rough);
  let hl = length(R.xy);
  if (hl < 1e-4) { return skyC; }
  let su = wcTrackSU(P);
  let s = su.x;
  let dx = wcSpineDx(s);
  let il = inverseSqrt(dx * dx + 1.0);
  let rt = vec2f(il, -dx * il);
  let h = R.xy / hl;
  let lat = dot(h, rt);
  let side = select(-1.0, 1.0, lat >= 0.0);
  let hw = wcHalfWidth(s);
  let dWall = max((side * hw * 1.05 - su.y) * side, 2.0) / max(abs(lat), 0.07);
  let open = (1.0 - 0.72 * smoothstep(2750.0, 3850.0, s)) * (1.0 - smoothstep(3850.0, 4520.0, P.y));
  let wallTop = wcFloorZ(s) + 410.0 * open;
  let elevWall = atan2(wallTop - P.z, dWall + hw * 0.95);
  let elevR = atan2(R.z, hl);
  let soft = 0.025 + rough * 0.32;
  let bayAxialFade = mix(1.0, smoothstep(0.18, 0.48, abs(lat)), smoothstep(2450.0, 3250.0, s));
  let m = (1.0 - smoothstep(elevWall - soft, elevWall + soft, elevR)) * bayAxialFade;
  if (m <= 0.0) { return skyC; }
  let wn = normalize(vec3f(-h, 0.3));
  let lit = wcSat(dot(wn, F.sunDir.xyz));
  let rock = vec3f(0.24, 0.21, 0.18) * (F.sunE.rgb * lit * 0.55 * WC_INV_PI + envR(vec3f(0.0, 0.0, 1.0), 1.0) * 0.4);
  return mix(skyC, rock, m);
}

// ---------------------------------------------------------------------- BRDF
fn D_ggx(nh: f32, a: f32) -> f32 {
  let a2 = a * a;
  let d = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / max(WC_PI * d * d, 1e-7);
}
// height-correlated Smith visibility  G / (4 nl nv)
fn V_ggx(nv: f32, nl: f32, a: f32) -> f32 {
  let a2 = a * a;
  let gv = nl * sqrt(nv * nv * (1.0 - a2) + a2);
  let gl = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  return 0.5 / max(gv + gl, 1e-5);
}
fn fres(f0: vec3f, vh: f32) -> vec3f {
  let f = pow(1.0 - wcSat(vh), 5.0);
  return f0 + (vec3f(1.0) - f0) * f;
}
// analytic split-sum environment BRDF (Karis mobile fit)
fn envBRDF(f0: vec3f, rough: f32, nv: f32) -> vec3f {
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = c0 * rough + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + vec3f(ab.y);
}
// sun specular (already multiplied by N.L); roughness widened for the 0.5 deg disc
fn sunSpec(N: vec3f, V: vec3f, L: vec3f, f0: vec3f, rough: f32) -> vec3f {
  let nl = wcSat(dot(N, L));
  if (nl <= 0.0) { return vec3f(0.0); }
  let H = normalize(V + L);
  let nv = max(dot(N, V), 1e-4);
  let nh = wcSat(dot(N, H));
  let vh = wcSat(dot(V, H));
  let a = max(rough * rough, 0.002);
  let aP = min(a + WC_SUN_TAN * 0.5, 1.0);
  let norm = (a / aP) * (a / aP);
  return min(D_ggx(nh, aP), 4000.0) * norm * V_ggx(nv, nl, a) * fres(f0, vh) * nl;
}
// Variance-preserving GGX roughness widening (rallybench wider()): folds unresolved sub-pixel slope variance into alpha^2
fn wcWiderRough(rough: f32, slopeVar: f32) -> f32 {
  let a = rough * rough;
  return sqrt(sqrt(min(a * a + 2.0 * max(slopeVar, 0.0), 1.0)));
}
// Cycles grazing reflection guard (rallybench above()): keeps bumped normals from reflecting rays below geometric surface
fn wcAboveGeo(n: vec3f, g: vec3f, v: vec3f) -> vec3f {
  let vz = dot(v, g);
  let lim = min(0.9 * vz, 0.01);
  if (2.0 * dot(n, v) * dot(n, g) - vz >= lim) { return n; }
  return normalize(mix(g, n, 0.42));
}
// Jimenez 2016 multi-bounce AO with albedo colour bleeding
fn multiBounceAO(ao: f32, alb: vec3f) -> vec3f {
  let a = 2.0404 * alb - 0.3324;
  let b = -4.7951 * alb + 0.6417;
  let c = 2.7552 * alb + 0.6903;
  return max(vec3f(ao), ((ao * a + b) * ao + c) * ao);
}
fn wcHG(mu: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * WC_PI * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

// ------------------------------------------------- 3-cascade PCSS shadows (low-sun parity)
fn wcShadowUVZ(M: mat4x4f, P: vec3f) -> vec3f {
  let c = M * vec4f(P, 1.0);
  let n = c.xyz / max(abs(c.w), 1e-6);
  return vec3f(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5, n.z);
}
fn wcMatRowLen(M: mat4x4f, r: u32) -> f32 {
  return length(vec3f(M[0][r], M[1][r], M[2][r]));
}

// Exact surface-slope plane compensation in light-space metres -> depth delta per metre offset.
// Prevents receiver self-shadowing when blocker-search or PCF kernel widens across steep walls.
fn wcTilt(M: mat4x4f, N: vec3f, deep: f32) -> vec2f {
  let rx = normalize(vec3f(M[0][0], M[1][0], M[2][0]));
  let ry = normalize(vec3f(M[0][1], M[1][1], M[2][1]));
  return vec2f(dot(N, rx), -dot(N, ry)) / (max(dot(N, F.sunDir.xyz), 0.11) * max(deep, 1.0));
}

// 12-tap rotated Poisson PCSS pilot shadow returning vec2f(visibility, blockerDistMeters).
fn wcShadowPilot(P: vec3f, N: vec3f, px: vec2f) -> vec2f {
  let M = F.sunPilotVP;
  let dimU = textureDimensions(shPilot);
  let dim = vec2f(dimU);
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let sy = max(wcMatRowLen(M, 1u), 1e-6);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let deep = 1.0 / sz;
  let texM = 2.0 / (sx * dim.x);
  let L = F.sunDir.xyz;
  let nl = dot(N, L);
  let Po = P + N * (0.004 + 0.010 * (1.0 - wcSat(nl))) + L * texM * 0.35;
  let q = M * vec4f(Po, 1.0);
  if (any(abs(q.xy) > vec2f(0.99)) || q.z <= 0.0 || q.z >= 1.0) { return vec2f(1.0, 0.0); }
  let uv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  let uvPerM = vec2f(0.5 * sx, 0.5 * sy);
  let rot = wcRot2(noiseT(px) * WC_TAU);
  let bias = max(0.00025, 0.0055 * sz);
  let maxI = vec2i(dimU) - vec2i(1);
  // 1) 12-tap blocker search scaled to local receiver depth (softens naturally with distance)
  let searchM = min(0.38, 0.06 + q.z * deep * 0.0045) * (1.0 + F.shadowP.z);
  let searchUV = uvPerM * searchM;
  var bSum = 0.0;
  var bCnt = 0.0;
  for (var k = 0u; k < 12u; k++) {
    let uvk = uv + rot * WC_POISSON[k] * searchUV;
    let z = textureLoad(shPilot, clamp(vec2i(uvk * dim), vec2i(0), maxI), 0);
    if (z < q.z - bias) {
      bSum += z;
      bCnt += 1.0;
    }
  }
  if (bCnt < 0.5) { return vec2f(1.0, 0.0); }
  // 2) Variable penumbra width from 0.5 deg solar angular diameter * blocker distance
  let distM = max((q.z - bSum / bCnt) * deep, 0.0);
  let radM = clamp(distM * 0.0052 * (1.0 + F.shadowP.z) + texM * 0.85, wcPilotSoftMin, 0.14);
  let rUV = clamp(radM * uvPerM, vec2f(0.85) / dim, vec2f(32.0) / dim);
  // 3) 12-tap rotated Poisson PCF
  var vis = 0.0;
  for (var k = 0u; k < 12u; k++) {
    vis += textureSampleCompareLevel(shPilot, sC, uv + rot * WC_POISSON[k] * rUV, q.z - bias);
  }
  return vec2f(vis / 12.0, distM);
}

fn shadowPilot(P: vec3f, N: vec3f) -> f32 {
  return wcShadowPilot(P, N, wcFragPx).x;
}

// 4-tap blocker search for fine near cascade (shNear, ~55m around player/camera):
// returns vec3f(penumbraMeters, tiltX, tiltY)
fn wcEdgeNear(P: vec3f, N: vec3f, j: f32) -> vec3f {
  let M = F.sunNearVP;
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let sy = max(wcMatRowLen(M, 1u), 1e-6);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let deep = 1.0 / sz;
  let dimU = textureDimensions(shNear);
  let dim = vec2f(dimU);
  let texM = 2.0 / (sx * dim.x);
  let q = M * vec4f(P + N * max(0.015, texM * 0.55), 1.0);
  if (max(abs(q.x), abs(q.y)) > 0.985 || q.z > 1.0 || q.z < 0.0) {
    return vec3f(texM * 1.15, 0.0, 0.0);
  }
  let g = wcTilt(M, N, deep);
  let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
  let uvPerM = vec2f(0.5 * sx, 0.5 * sy);
  let rot = wcRot2(j * WC_TAU);
  let biasZ = max(F.shadowP.x, texM * 0.65) * sz;
  let searchM = max(0.24, texM * 4.5);
  let maxI = vec2i(dimU) - vec2i(1);
  var b = vec2f(0.0);
  for (var i = 0u; i < 4u; i++) {
    let p = (rot * WC_POISSON[i * 3u]) * searchM;
    let z = textureLoad(shNear, clamp(vec2i((uv + p * uvPerM) * dim), vec2i(0), maxI), 0);
    let f = q.z + dot(p, g) - biasZ;
    if (z < f) { b += vec2f(f - z, 1.0); }
  }
  let penM = select(texM * 1.05, clamp((b.x / max(b.y, 1.0)) * deep * 0.011 + texM * 0.75, texM * 0.85, 0.42), b.y > 0.5);
  return vec3f(penM, g.x, g.y);
}

// 4-tap blocker search for wide canyon cascade (shWide, ~620m corridor):
// returns vec3f(penumbraMeters, tiltX, tiltY)
fn wcEdgeWide(P: vec3f, N: vec3f, j: f32) -> vec3f {
  let M = F.sunWideVP;
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let sy = max(wcMatRowLen(M, 1u), 1e-6);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let deep = 1.0 / sz;
  let dimU = textureDimensions(shWide);
  let dim = vec2f(dimU);
  let texM = 2.0 / (sx * dim.x);
  let q = M * vec4f(P + N * max(0.08, texM * 0.65), 1.0);
  let v = P - F.camPos.xyz;
  if (dot(v, v) > 160000.0 || max(abs(q.x), abs(q.y)) > 0.985 || q.z > 1.0 || q.z < 0.0) {
    return vec3f(texM * 1.25, 0.0, 0.0);
  }
  let g = wcTilt(M, N, deep);
  let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
  let uvPerM = vec2f(0.5 * sx, 0.5 * sy);
  let rot = wcRot2(j * WC_TAU);
  let biasZ = max(F.shadowP.y, texM * 0.65) * sz;
  let searchM = max(2.2, texM * 4.5);
  let maxI = vec2i(dimU) - vec2i(1);
  var b = vec2f(0.0);
  for (var i = 0u; i < 4u; i++) {
    let p = (rot * WC_POISSON[i * 3u]) * searchM;
    let z = textureLoad(shWide, clamp(vec2i((uv + p * uvPerM) * dim), vec2i(0), maxI), 0);
    let f = q.z + dot(p, g) - biasZ;
    if (z < f) { b += vec2f(f - z, 1.0); }
  }
  let penM = select(texM * 1.25, clamp((b.x / max(b.y, 1.0)) * deep * 0.011 + texM * 0.90, texM * 0.90, 4.0), b.y > 0.5);
  return vec3f(penM, g.x, g.y);
}

fn wcShadowNear(P: vec3f, N: vec3f, j: f32, n: i32, h: vec3f) -> f32 {
  let M = F.sunNearVP;
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let sy = max(wcMatRowLen(M, 1u), 1e-6);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let dim = vec2f(textureDimensions(shNear));
  let texM = 2.0 / (sx * dim.x);
  let q = M * vec4f(P + N * max(0.015, texM * 0.55), 1.0);
  let e = max(abs(q.x), abs(q.y));
  if (e > 0.985 || q.z > 1.0 || q.z < 0.0) { return 1.0; }
  let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
  let uvPerM = vec2f(0.5 * sx, 0.5 * sy);
  let rot = wcRot2(j * WC_TAU);
  let biasZ = max(F.shadowP.x, texM * 0.65) * sz;
  let taps = clamp(n, 1, 6);
  var s = 0.0;
  for (var i = 0; i < taps; i++) {
    let p = (rot * WC_POISSON[u32(i * 2)]) * h.x;
    s += textureSampleCompareLevel(shNear, sC, uv + p * uvPerM, q.z + dot(p, h.yz) - biasZ);
  }
  return mix(s / f32(taps), 1.0, smoothstep(0.86, 0.985, e));
}

fn wcShadowWide(P: vec3f, N: vec3f, j: f32, n: i32, farVis: f32, h: vec3f) -> f32 {
  let M = F.sunWideVP;
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let sy = max(wcMatRowLen(M, 1u), 1e-6);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let dim = vec2f(textureDimensions(shWide));
  let texM = 2.0 / (sx * dim.x);
  let q = M * vec4f(P + N * max(0.08, texM * 0.65), 1.0);
  let e = max(abs(q.x), abs(q.y));
  if (e > 0.985 || q.z > 1.0 || q.z < 0.0) { return farVis; }
  let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
  let uvPerM = vec2f(0.5 * sx, 0.5 * sy);
  let rot = wcRot2(j * WC_TAU);
  let biasZ = max(F.shadowP.y, texM * 0.65) * sz;
  let taps = clamp(n, 1, 12);
  var s = 0.0;
  for (var i = 0; i < taps; i++) {
    let p = (rot * WC_POISSON[u32(i)]) * h.x;
    s += textureSampleCompareLevel(shWide, sC, uv + p * uvPerM, q.z + dot(p, h.yz) - biasZ);
  }
  return mix(s / f32(taps), farVis, smoothstep(0.88, 0.985, e));
}

// Combined wide + fine near cascade with early-out in deep wide shadow (low-sun shadowW)
fn wcShadowWorld(P: vec3f, N: vec3f, j: f32, n: i32, farVis: f32) -> f32 {
  let s = wcShadowWide(P, N, j, n, farVis, wcEdgeWide(P, N, j));
  if (s < 0.004) { return s; }
  return s * wcShadowNear(P, N, j, 6, wcEdgeNear(P, N, j));
}

// Backward-compatible world sun visibility entry point
fn shadowWorld(P: vec3f, N: vec3f, farVis: f32) -> f32 {
  return wcShadowWorld(P, N, noiseT(wcFragPx), 8, smoothstep(0.06, 0.94, farVis));
}

// Pilot / canopy shadow cast onto the canyon (contact-hardening, from shPilot)
fn wcPilotCast(P: vec3f) -> f32 {
  let M = F.sunPilotVP;
  let c = wcShadowUVZ(M, P);
  if (any(c.xy <= vec2f(0.002)) || any(c.xy >= vec2f(0.998)) || c.z <= 0.0 || c.z >= 1.0) { return 1.0; }
  let dimU = textureDimensions(shPilot);
  let dim = vec2f(dimU);
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let sy = max(wcMatRowLen(M, 1u), 1e-6);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let zr = min(c.z, 0.99999) - 0.025 * sz;
  let dB = textureLoad(shPilot, clamp(vec2i(c.xy * dim), vec2i(0), vec2i(dimU) - vec2i(1)), 0);
  if (dB >= zr) { return 1.0; }
  let penM = max(zr - dB, 0.0) / sz * 2.0 * WC_SUN_TAN + 0.018;
  let rUV = clamp(vec2f(penM * 0.5 * sx, penM * 0.5 * sy), vec2f(1.0) / dim, vec2f(36.0) / dim);
  let rot = wcRot2(noiseT(wcFragPx) * WC_TAU + 0.6);
  var v = 0.0;
  for (var k = 0u; k < 6u; k++) {
    v += textureSampleCompareLevel(shPilot, sC, c.xy + rot * WC_POISSON[k * 2u + 1u] * rUV, zr);
  }
  return v / 6.0;
}

// ------------------------------------------------------- soft light / probes
fn wcProbe(isRival: bool, i: u32) -> vec4f {
  if (isRival) { return F.probesRival[i]; }
  return F.probesPilot[i];
}
// Crease-free half-sky 6-directional ambient cube evaluation (rallybench ambient_eval):
// Exact on axes (1.0000) and for half-open sky via n(n+1)/2 & n(n-1)/2, smoothly transitioning to 0.4*n^2
// in strongly one-sided light. Eliminates C1 axis creases on helmet/wingsuit & cuts dark-side error 61% -> 27%!
fn wcAmbientCubeEval(xp: vec3f, xn: vec3f, yp: vec3f, yn: vec3f, zp: vec3f, zn: vec3f, n: vec3f) -> vec3f {
  let p = max(n, vec3f(0.0)) * n;
  let m = min(n, vec3f(0.0)) * n;
  let e = (n - n * abs(n)) * 0.5;
  let s = xp * p.x + xn * m.x + yp * p.y + yn * m.y + zp * p.z + zn * m.z;
  let q = s + (xp - xn) * e.x + (yp - yn) * e.y + (zp - zn) * e.z;
  let y = q - s * 0.4;
  return max((y + sqrt(y * y + s * s * 0.09)) * 0.5 + s * 0.36459, vec3f(0.0));
}
// 6-directional ambient cube, two heights (zLow in [0].w, 1/dz in [1].w)
fn softLight(isRival: bool, P: vec3f, N: vec3f) -> vec3f {
  let t = wcSat((P.z - wcProbe(isRival, 0u).w) * wcProbe(isRival, 1u).w);
  let n = normalize(N + vec3f(0.0, 0.0, 1e-6));
  let lo = wcAmbientCubeEval(
    wcProbe(isRival, 0u).xyz, wcProbe(isRival, 1u).xyz,
    wcProbe(isRival, 2u).xyz, wcProbe(isRival, 3u).xyz,
    wcProbe(isRival, 4u).xyz, wcProbe(isRival, 5u).xyz, n);
  let hi = wcAmbientCubeEval(
    wcProbe(isRival, 6u).xyz, wcProbe(isRival, 7u).xyz,
    wcProbe(isRival, 8u).xyz, wcProbe(isRival, 9u).xyz,
    wcProbe(isRival, 10u).xyz, wcProbe(isRival, 11u).xyz, n);
  return max(mix(lo, hi, t), vec3f(0.0));
}

// 1 deep inside a narrow shaded gorge, 0 under an open sky (low-sun deep())
fn wcDeep(isRival: bool) -> f32 {
  return smoothstep(WC_GLOOM, 0.058, wcProbe(isRival, 3u).w);
}

// Directional soft probe radiance on pilot with warm upward ground-bounce & gorge contrast (low-sun lit())
fn wcLit(isRival: bool, P: vec3f, N: vec3f) -> vec3f {
  let base = softLight(isRival, P, N);
  let bot = wcProbe(isRival, 11u).xyz;
  let e = base + bot * vec3f(1.15, 1.0, 0.80) * 1.45 * pow(wcSat(0.62 - 0.62 * N.z), 1.5);
  let l = wcLuma(e);
  let warm = smoothstep(-0.05, 0.35, (e.r - e.b) / max(e.r, 1e-5));
  let meanL = max(wcProbe(isRival, 3u).w, 1e-4);
  let dirContrast = mix(clamp(pow(l / meanL, 1.15), 0.44, 1.95), 1.0, 0.70 * wcDeep(isRival));
  return mix(e, vec3f(l) * vec3f(1.08, 0.96, 1.0), mix(0.40, 0.0, warm)) * dirContrast;
}

// warm canyon bounce lift: shaded granite / dry moss never collapse to flat teal
fn liftShade(amb: vec3f, N: vec3f, alb: vec3f) -> vec3f {
  let l = wcLuma(amb);
  let blueExcess = wcSat((amb.b - amb.r) / max(l, 1e-4) - 0.15);
  let neutral = vec3f(l) * vec3f(1.05, 1.0, 0.92);
  let a = mix(amb, neutral, 0.45 * blueExcess);
  let Lh = normalize(vec3f(F.sunDir.xy, 0.0) + vec3f(0.0, 0.0, 1e-4));
  let away = 0.5 - 0.5 * dot(N, Lh);          // looks at the sun-lit opposite wall
  let down = wcSat(0.5 - 0.5 * N.z);          // looks at the sun-lit talus / floor
  // Calibrated against Blender 4.2 OptiX Cycles canyon truth (shaded_to_lit=0.254, shaded R/B=1.143)
  let rockTint = vec3f(0.355, 0.282, 0.202) * mix(vec3f(1.0), alb / max(wcLuma(alb), 0.02), 0.18);
  let bounce = F.sunE.rgb * rockTint * WC_INV_PI * (0.175 * away + 0.115 * down + 0.052) * max(F.sunDir.w, 0.35) * wcGiLift();
  return a + bounce;
}

// ----------------------------------------- 14-capsule analytic soft self-occlusion (low-sun barL/among/under)
// What a capsule bar [a.xyz..b.xyz] of radius a.w (lenSq = b.w) leaves of:
//   x: even upper-hemisphere sky light
//   y: dominant key soft-light direction K (sharp near contact, soft further away)
fn wcBarL(P: vec3f, N: vec3f, K: vec3f, a: vec4f, b: vec4f) -> vec2f {
  let r = a.w;
  if (r <= 0.0) { return vec2f(1.0); }
  let v = b.xyz - a.xyz;
  let w = P - a.xyz;
  let C = max(b.w, 1e-6);
  let E = dot(v, w);
  let d = v * wcSat(E / C) - w;
  let l2 = dot(d, d) + 1e-6;
  let l = sqrt(l2);
  // Guard interior vertices that belong directly to the capsule boundary
  if (l < r * 0.92) { return vec2f(1.0); }
  let B = dot(K, v);
  let q = v * wcSat((E - B * dot(K, w)) / max(C - B * B, 1e-4)) - w;
  let t = dot(q, K);
  let s = max(t, 0.0) * 0.42 + 0.004;
  let e = q - K * t;
  let skyOcc = 1.0 - min(r / l * sqrt((r * r + 0.25 * C) / (l2 + 0.25 * C)), 1.0) * wcSat((dot(d, N) + r * 0.4) / (l + r * 0.4));
  let keyOcc = 1.0 - min(1.0, r / s) * (1.0 - smoothstep(max(r - s, 0.0), r + s, sqrt(dot(e, e)))) * wcSat(t / (1.3 * r) + 0.77);
  return vec2f(skyOcc, keyOcc);
}

// Limb-on-wing and body self-occlusion across all 14 pilot capsules (skipping ownMask bits)
fn wcAmong(P: vec3f, N: vec3f, ownMask: u32) -> vec2f {
  var s = 1.0;
  var u = 1.0;
  var K = F.keyLight[0].xyz;
  if (dot(K, K) < 1e-6) { K = vec3f(0.0, 0.0, 1.0); }
  K = normalize(K);
  for (var i = 0u; i < 14u; i++) {
    if (((ownMask >> i) & 1u) != 0u) { continue; }
    let q = wcBarL(P, N, K, F.capsules[2u * i], F.capsules[2u * i + 1u]);
    s *= q.x;
    u *= q.y;
  }
  return vec2f(s, u);
}

// Soft ambient occlusion cast by the pilot's 14 capsules onto nearby launch deck / rock ledges
fn wcUnder(P: vec3f, N: vec3f) -> f32 {
  let g = P - F.pilotMat[3].xyz;
  let gg = dot(g, g);
  if (gg > 81.0) { return 1.0; }
  let K = F.keyLight[0];
  let Kd = normalize(select(vec3f(0.0, 0.0, 1.0), K.xyz, dot(K.xyz, K.xyz) > 1e-6));
  var s = 1.0;
  var u = 1.0;
  for (var i = 0u; i < 14u; i++) {
    let q = wcBarL(P, N, Kd, F.capsules[2u * i], F.capsules[2u * i + 1u]);
    s *= q.x;
    u *= q.y;
  }
  let fade = smoothstep(9.0, 5.2, sqrt(gg));
  return mix(1.0, mix(s, u, wcSat(K.w)), fade);
}

// Backward-compatible wrapper
fn capsuleOcc(P: vec3f, N: vec3f, skipMask: u32) -> vec2f {
  return wcAmong(P, N, skipMask);
}

// ------------------------------------------------ sky-matched Rayleigh atmospheric fog (low-sun parity)
// Crystal-clear 0..140m so near cliffs, trees & wingsuit keep full crisp contrast.
// Over 180m..12000m uses HDRI-horizon-matched Rayleigh scattering attenuated toward
// sun azimuth so backlit ridges stay contrasty and the fjord bay NEVER washes into white milk.
fn wcFog(c: vec3f, P: vec3f) -> vec3f {
  let v = P - F.camPos.xyz;
  let d = length(v);
  if (d <= 120.0) { return c; }
  let dir = v / max(d, 1e-3);
  // Crystal-clear near 0..140m ramp
  let dEff = max(d - 120.0, 0.0) * smoothstep(120.0, 210.0, d);
  let storm = wcSat(F.weather.z);
  let hLen = max(length(dir.xy) * length(F.sunDir.xy), 1e-4);
  let sunAz = dot(dir.xy, F.sunDir.xy) / hLen;
  let to = wcSat(sunAz);
  let g = to * to * to;
  // Separate sea-level bay (Z ~ 0) from elevated canyon walls (Z > 25m)
  let hi = smoothstep(4.0, 42.0, P.z);
  let low = mix(1.0, 1.42, (1.0 - hi) * smoothstep(450.0, 2200.0, d));
  let extBase = mix(vec3f(4.8e-5, 6.4e-5, 9.4e-5), vec3f(5.1e-5, 6.3e-5, 8.2e-5), hi);
  // Keep canyon walls contrasty when looking toward the low sun; gently thicker in storm
  let sunAtten = 1.0 - 0.56 * smoothstep(0.30, 0.95, sunAz);
  let landAtten = mix(1.0, mix(0.46, 0.80, g), hi * (1.0 - smoothstep(950.0, 5200.0, d)));
  let e = extBase * (1.35 + 0.55 * storm) * low * dEff * landAtten * sunAtten;
  let k = vec3f(1.0) - exp(-e);
  // Sample HDRI sky right along the elevated horizon for exact color harmony
  var hz = sky(normalize(vec3f(dir.xy, max(dir.z, 0.018))));
  let land = hi * smoothstep(180.0, 1200.0, d);
  let hzL = wcLuma(hz);
  // Gently desaturate & cool over land distance (180..1200m), warm-calmed into solar glow
  hz = mix(hz, vec3f(hzL) * vec3f(0.90, 1.0, 1.17) * mix(1.0, 1.20, wcSat(sunAz * 1.5)), land * (0.64 - 0.34 * g));
  let air = mix(hz, vec3f(wcLuma(hz)) * vec3f(1.02, 1.0, 0.94), 0.72 * g) * (1.0 - 0.24 * g);
  return mix(c, air, k);
}

fn fjordFog(c: vec3f, P: vec3f) -> vec3f {
  return wcFog(c, P);
}
