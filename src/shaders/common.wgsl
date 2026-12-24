// =============================================================================
// Wing Canyon (风峡翼装) — common.wgsl   [owner: feat/render-shaders]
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
  sunNearVP: mat4x4f,     // 48  90 m cascade
  sunWideVP: mat4x4f,     // 64  950 m cascade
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
@group(0) @binding(6) var shNear: texture_depth_2d;  // 2048^2, 90 m
@group(0) @binding(7) var shWide: texture_depth_2d;  // 2048^2, 950 m
@group(0) @binding(8) var tGround: texture_2d_array<f32>;   // albedo(+height in a)
@group(0) @binding(9) var tGroundN: texture_2d_array<f32>;  // normals, layer 6 = ocean slope/height
@group(0) @binding(10) var blueNoiseT: texture_2d<f32>;     // 64 x 64 blue noise

const WC_PI: f32 = 3.14159265;
const WC_TAU: f32 = 6.28318531;
const WC_INV_PI: f32 = 0.31830989;
const WC_SUN_TAN: f32 = 0.00436335;   // tan(0.25 deg): 0.5 deg solar disc

// Fragment entry points store their pixel coordinate here so the shadow
// filters can rotate their kernels with spatiotemporal blue noise.
var<private> wcFragPx: vec2f = vec2f(0.0, 0.0);

var<private> WC_POISSON: array<vec2f, 12> = array<vec2f, 12>(
  vec2f(-0.326, -0.406), vec2f(-0.840, -0.074), vec2f(-0.696, 0.457), vec2f(-0.203, 0.621),
  vec2f(0.962, -0.195), vec2f(0.473, -0.480), vec2f(0.519, 0.767), vec2f(0.185, -0.893),
  vec2f(0.507, 0.064), vec2f(0.896, 0.412), vec2f(-0.322, -0.933), vec2f(-0.792, -0.598));

// ---------------------------------------------------------------- utilities
fn wcSat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn wcSat3(x: vec3f) -> vec3f { return clamp(x, vec3f(0.0), vec3f(1.0)); }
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
fn wcSkyDecode(c: vec4f) -> vec3f {
  let r = F.reserved[0].w;
  if (r > 0.0) { return c.rgb * c.a * r; }
  return c.rgb;
}
fn sky(d: vec3f) -> vec3f {
  return wcSkyDecode(textureSampleLevel(skyT, sW, wcEquirect(d), 0.0));
}
fn envR(d: vec3f, rough: f32) -> vec3f {
  let mips = max(f32(textureNumLevels(skyT)) - 1.0, 0.0);
  let lod = clamp(sqrt(wcSat(rough)) * (mips - 0.5), 0.0, mips);
  return wcSkyDecode(textureSampleLevel(skyT, sW, wcEquirect(d), lod));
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
  let open = 1.0 - 0.55 * smoothstep(3400.0, 4400.0, s);
  let wallTop = wcFloorZ(s) + 430.0 * open;
  let elevWall = atan2(wallTop - P.z, dWall + hw * 0.9);
  let elevR = atan2(R.z, hl);
  let soft = 0.02 + rough * 0.3;
  let m = 1.0 - smoothstep(elevWall - soft, elevWall + soft, elevR);
  if (m <= 0.0) { return skyC; }
  let wn = normalize(vec3f(-h, 0.3));
  let lit = wcSat(dot(wn, F.sunDir.xyz));
  let rock = vec3f(0.30, 0.25, 0.20) * (F.sunE.rgb * lit * 0.55 * WC_INV_PI + envR(vec3f(0.0, 0.0, 1.0), 1.0) * 0.4);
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
  return D_ggx(nh, aP) * norm * V_ggx(nv, nl, a) * fres(f0, vh) * nl;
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

// ------------------------------------------------------------------ shadows
fn wcShadowUVZ(M: mat4x4f, P: vec3f) -> vec3f {
  let c = M * vec4f(P, 1.0);
  let n = c.xyz / c.w;
  return vec3f(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5, n.z);
}
fn wcMatRowLen(M: mat4x4f, r: u32) -> f32 {
  return length(vec3f(M[0][r], M[1][r], M[2][r]));
}

// PCSS pilot self-shadow: 0.5 deg solar disc blocker search + 12-tap rotated Poisson PCF
fn shadowPilot(P: vec3f, N: vec3f) -> f32 {
  let M = F.sunPilotVP;
  let dimU = textureDimensions(shPilot);
  let dim = vec2f(dimU);
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let texM = 2.0 / (sx * dim.x);
  let L = F.sunDir.xyz;
  let nl = dot(N, L);
  let Po = P + N * texM * (1.2 + 2.5 * (1.0 - abs(nl))) + L * texM * 0.5;
  let c = wcShadowUVZ(M, Po);
  if (any(c.xy <= vec2f(0.002)) || any(c.xy >= vec2f(0.998)) || c.z <= 0.0 || c.z >= 1.0) { return 1.0; }
  let uvPerM = vec2f(0.5 * sx, 0.5 * wcMatRowLen(M, 1u));
  let rot = wcRot2(noiseT(wcFragPx) * WC_TAU);
  let bias = 0.006 * sz;
  let maxI = vec2i(dimU) - vec2i(1);
  // 1) blocker search over the largest plausible penumbra (~0.4 m)
  let searchUV = uvPerM * 0.4 * (1.0 + F.shadowP.z);
  var bSum = 0.0;
  var bCnt = 0.0;
  for (var k = 0u; k < 12u; k++) {
    let uv = c.xy + rot * WC_POISSON[k] * searchUV;
    let d = textureLoad(shPilot, clamp(vec2i(uv * dim), vec2i(0), maxI), 0);
    if (d < c.z - bias) {
      bSum += d;
      bCnt += 1.0;
    }
  }
  if (bCnt < 0.5) { return 1.0; }
  // 2) penumbra width = receiver-blocker distance x solar angular diameter
  let distM = (c.z - bSum / bCnt) / sz;
  let penM = distM * 2.0 * WC_SUN_TAN * (1.0 + F.shadowP.z) + texM * 1.5;
  let rUV = clamp(penM * uvPerM, vec2f(1.0) / dim, vec2f(28.0) / dim);
  // 3) filtered visibility
  var vis = 0.0;
  for (var k = 0u; k < 12u; k++) {
    vis += textureSampleCompareLevel(shPilot, sC, c.xy + rot * WC_POISSON[k] * rUV, c.z - bias);
  }
  return vis / 12.0;
}

// one cascade: returns (visibility, coverage weight)
fn wcCascade(tex: texture_depth_2d, M: mat4x4f, P: vec3f, N: vec3f, biasM: f32, rad: f32) -> vec2f {
  let dim = vec2f(textureDimensions(tex));
  let sx = max(wcMatRowLen(M, 0u), 1e-9);
  let sz = max(wcMatRowLen(M, 2u), 1e-12);
  let texM = 2.0 / (sx * dim.x);
  let nl = dot(N, F.sunDir.xyz);
  let c = wcShadowUVZ(M, P + N * texM * (1.0 + 2.0 * (1.0 - abs(nl))));
  let edge = min(min(c.x, 1.0 - c.x), min(c.y, 1.0 - c.y));
  let w = smoothstep(0.0, 0.06, edge) * step(0.0, c.z) * step(c.z, 1.0);
  if (w <= 0.0) { return vec2f(1.0, 0.0); }
  let rot = wcRot2(noiseT(wcFragPx) * WC_TAU + 1.7);
  let r = vec2f(rad) / dim;
  let zr = c.z - max(biasM, texM * 0.6) * sz;
  var v = textureSampleCompareLevel(tex, sC, c.xy, zr) * 2.0;
  for (var k = 0u; k < 6u; k++) {
    v += textureSampleCompareLevel(tex, sC, c.xy + rot * WC_POISSON[k * 2u] * r, zr);
  }
  return vec2f(v / 8.0, w);
}

// world sun visibility: 90 m shNear + 950 m shWide, baked far visibility beyond
fn shadowWorld(P: vec3f, N: vec3f, farVis: f32) -> f32 {
  var vis = smoothstep(0.08, 0.92, farVis);
  let wide = wcCascade(shWide, F.sunWideVP, P, N, F.shadowP.y, 1.4);
  vis = mix(vis, wide.x, wide.y);
  let near = wcCascade(shNear, F.sunNearVP, P, N, F.shadowP.x, 1.6);
  return mix(vis, near.x, near.y);
}

// pilot / canopy shadow cast onto the canyon (contact-hardening, from shPilot)
fn wcPilotCast(P: vec3f) -> f32 {
  let M = F.sunPilotVP;
  let c = wcShadowUVZ(M, P);
  if (any(c.xy <= vec2f(0.0)) || any(c.xy >= vec2f(1.0)) || c.z <= 0.0) { return 1.0; }
  let dimU = textureDimensions(shPilot);
  let dim = vec2f(dimU);
  let sz = max(wcMatRowLen(M, 2u), 1e-9);
  let zr = min(c.z, 0.99999) - 0.03 * sz;
  let dB = textureLoad(shPilot, clamp(vec2i(c.xy * dim), vec2i(0), vec2i(dimU) - vec2i(1)), 0);
  let sx = max(wcMatRowLen(M, 0u), 1e-6);
  let penM = max(zr - dB, 0.0) / sz * 2.0 * WC_SUN_TAN + 0.02;
  let rUV = clamp(vec2f(penM * 0.5 * sx), vec2f(1.0) / dim, vec2f(40.0) / dim);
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
// 6-directional ambient cube, two heights (zLow in [0].w, 1/dz in [1].w)
fn softLight(isRival: bool, P: vec3f, N: vec3f) -> vec3f {
  let t = wcSat((P.z - wcProbe(isRival, 0u).w) * wcProbe(isRival, 1u).w);
  let n2 = N * N;
  let ix = select(1u, 0u, N.x >= 0.0);
  let iy = select(3u, 2u, N.y >= 0.0);
  let iz = select(5u, 4u, N.z >= 0.0);
  let lo = n2.x * wcProbe(isRival, ix).xyz + n2.y * wcProbe(isRival, iy).xyz + n2.z * wcProbe(isRival, iz).xyz;
  let hi = n2.x * wcProbe(isRival, ix + 6u).xyz + n2.y * wcProbe(isRival, iy + 6u).xyz + n2.z * wcProbe(isRival, iz + 6u).xyz;
  return max(mix(lo, hi, t), vec3f(0.0));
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
  let rockTint = vec3f(0.30, 0.24, 0.17) * mix(vec3f(1.0), alb / max(wcLuma(alb), 0.02), 0.12);
  let bounce = F.sunE.rgb * rockTint * WC_INV_PI * (0.10 * away + 0.06 * down) * F.sunDir.w;
  return a + bounce;
}

// 14 rounded capsules: x = ambient occlusion, y = dominant soft-light visibility
fn capsuleOcc(P: vec3f, N: vec3f, skipMask: u32) -> vec2f {
  var ao = 1.0;
  var key = 1.0;
  var kd = F.keyLight[0].xyz;
  if (dot(kd, kd) < 1e-6) { kd = F.sunDir.xyz; }
  kd = normalize(kd);
  for (var i = 0u; i < 14u; i++) {
    if (((skipMask >> i) & 1u) != 0u) { continue; }
    let A = F.capsules[2u * i];
    let B = F.capsules[2u * i + 1u];
    let r = A.w;
    if (r <= 0.0) { continue; }
    let ab = B.xyz - A.xyz;
    let t = wcSat(dot(P - A.xyz, ab) / max(B.w, 1e-6));
    let d = A.xyz + ab * t - P;
    let dl = length(d);
    if (dl < r * 1.08) { continue; }       // this surface belongs to that capsule
    let dn = d / dl;
    let s = r / dl;
    // cosine-weighted sphere occlusion with horizon clipping
    let occ = wcSat((dot(N, dn) * 0.85 + 0.15) * s * s);
    ao *= 1.0 - occ;
    // cone (~35 deg) vs sphere angular overlap for the key soft light
    let ang = acos(clamp(dot(dn, kd), -1.0, 1.0));
    let sa = asin(wcSat(s));
    let overlap = (1.0 - smoothstep(abs(sa - 0.6), sa + 0.6, ang)) * min(1.0, (sa / 0.6) * (sa / 0.6));
    key *= 1.0 - overlap;
  }
  return vec2f(ao, key);
}

// ---------------------------------------------------------- fjord atmosphere
fn wcOD(z0: f32, z1: f32, d: f32, H: f32) -> f32 {
  let dz = z1 - z0;
  if (abs(dz) < 1e-3 * H) { return d * exp(-0.5 * (z0 + z1) / H); }
  return d * H * (exp(-z0 / H) - exp(-z1 / H)) / dz;
}
// Keep the first 0..140 m crystal clear (<1.5% extinction at 100 m) so nearby
// cliff walls, trees, and pilot keep deep photographic contrast. Over 250..9000 m
// blend directional anisotropic Mie sunset glow toward the low sun with crisp
// Nordic Rayleigh blue-slate away from it, anchored to the baked HDR sky horizon,
// plus a gentle low sea mist right above Z = 0..45 m across the distant bay.
fn fjordFog(c: vec3f, P: vec3f) -> vec3f {
  let ray = P - F.camPos.xyz;
  let d = length(ray);
  if (d <= 125.0) { return c; }
  let dir = ray / d;
  let rangeM = max(d - 125.0, 0.0) * smoothstep(125.0, 270.0, d);
  let storm = wcSat(F.weather.z);
  let a = max(F.camPos.z + dir.z * 125.0, 0.0);
  let b = max(P.z, 0.0);
  let rayleigh = 0.000135 * wcOD(a, b, rangeM, 8200.0);
  let mie = (0.000110 + 0.000185 * storm) * wcOD(a, b, rangeM, 1850.0);
  let sea = smoothstep(450.0, 1450.0, d) * (1.0 - smoothstep(0.0, 45.0, b))
          * min(0.42, wcOD(a, b, rangeM, 32.0) * 0.00024);
  let mu = clamp(dot(dir, F.sunDir.xyz), -1.0, 1.0);
  let forward = wcHG(mu, 0.76);
  let hzSky = sky(normalize(vec3f(dir.xy, max(dir.z, 0.018))));
  let hzLum = wcLuma(hzSky);
  let slate = mix(vec3f(0.34, 0.49, 0.72), hzLum * vec3f(0.84, 0.98, 1.22), 0.55) * (0.82 + 0.18 * mu * mu);
  let sunGlow = F.sunE.rgb * F.sunDir.w * (0.36 * forward / (1.0 + forward) + 0.052 * pow(max(mu, 0.0), 6.0));
  let sunset = mix(vec3f(0.56, 0.54, 0.54), hzSky, 0.50) + sunGlow;
  let mistCol = mix(vec3f(0.66, 0.74, 0.80), hzSky * vec3f(0.96, 1.0, 1.04), 0.50);
  let tau = rayleigh + mie + sea;
  let air = (slate * rayleigh + sunset * mie + mistCol * sea) / max(tau, 1e-8);
  return mix(c, air, 1.0 - exp(-tau));
}
