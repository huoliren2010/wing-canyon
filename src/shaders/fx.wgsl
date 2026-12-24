// ============================================================================
// fx.wgsl — Wing Canyon volumetrics, SSAO and velocity-stretched particles
// Owner: feat/optics-postfx. Self-contained (own Frame struct + bindings) so
// `python3 scripts/validate_wgsl.py src/shaders/fx.wgsl` compiles it alone.
//
// Passes / entry points
//   fsVol      quarter-res jittered 14-step t^2 sun-shaft raymarch through the shadow map (low-sun parity,
//              crystal-clear near air, no analytic columns) + gentle storm cloud-deck  -> rgba16f (rgb = in-scatter, a = transmittance)
//   fsVolUp    depth-aware bilateral upsample, blended onto HDR: dst*T + inscatter
//   fsAO       half-res 14-tap golden-angle horizon SSAO                      -> r16f
//   fsAOApply  bilateral upsample, multiplicative, modulated by vel.w (ambient share)
//   vsParticle / fsParticle  instanced velocity-stretched billboards (4 kinds)
//
// Bind layout (explicit layouts created by PostPipeline):
//   @group(0) 0 Frame uniform | 3 shadow comparison sampler | 7 shWide depth tex
//   @group(1) 0 depth32float (REVERSE-Z: 0 = sky, 1 = near) | 1 velocity rgba16f | 2 volQuarter rgba16f | 3 aoHalf r16f
// ============================================================================

struct Frame {
  vp: mat4x4f, vpNoJitter: mat4x4f, vpPrev: mat4x4f,
  sunNearVP: mat4x4f, sunWideVP: mat4x4f, sunPilotVP: mat4x4f,
  pilotMat: mat4x4f, pilotMatPrev: mat4x4f, rivalMat: mat4x4f,
  camPos: vec4f, camPosPrev: vec4f, camRight: vec4f, camUp: vec4f, camFwd: vec4f,
  sunDir: vec4f, sunE: vec4f, res: vec4f, time: vec4f, jitterEx: vec4f,
  rush: vec4f, weather: vec4f, flight: vec4f, whoDebug: vec4f, shadowP: vec4f,
  probesPilot: array<vec4f, 12>, probesRival: array<vec4f, 12>,
  keyLight: array<vec4f, 2>, capsules: array<vec4f, 28>,
  lensDrops: array<vec4f, 8>, waterfalls: array<vec4f, 4>,
  archInfo: vec4f, rivalVel: vec4f, reserved: array<vec4f, 9>,
};

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(3) var shSamp: sampler_comparison;
@group(0) @binding(7) var shWide: texture_depth_2d;

@group(1) @binding(0) var tDepth: texture_depth_2d;
@group(1) @binding(1) var tVel: texture_2d<f32>;
@group(1) @binding(2) var tVol: texture_2d<f32>;
@group(1) @binding(3) var tAO: texture_2d<f32>;

const PI: f32 = 3.14159265359;
const SKY_D: f32 = 2500.0;

// ---------------------------------------------------------------- utilities
fn luma3(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn ign(p: vec2f, f: f32) -> f32 {
  let q = p + 5.588238 * (f % 64.0);
  return fract(52.9829189 * fract(0.06711056 * q.x + 0.00583715 * q.y));
}
fn hash11(p: f32) -> f32 {
  var x = fract(p * 0.1031);
  x = x * (x + 33.33);
  x = x * (x + x);
  return fract(x);
}
fn hash13(p3: vec3f) -> f32 {
  var q = fract(p3 * 0.1031);
  q = q + dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}
fn vnoise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash13(i);
  let b = hash13(i + vec3f(1.0, 0.0, 0.0));
  let c = hash13(i + vec3f(0.0, 1.0, 0.0));
  let d = hash13(i + vec3f(1.0, 1.0, 0.0));
  let e = hash13(i + vec3f(0.0, 0.0, 1.0));
  let g = hash13(i + vec3f(1.0, 0.0, 1.0));
  let h = hash13(i + vec3f(0.0, 1.0, 1.0));
  let k = hash13(i + vec3f(1.0, 1.0, 1.0));
  return mix(mix(mix(a, b, u.x), mix(c, d, u.x), u.y), mix(mix(e, g, u.x), mix(h, k, u.x), u.y), u.z);
}
fn h21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(0.1031, 0.1030));
  q = q + dot(q, q.yx + 33.33);
  return fract((q.x + q.y) * q.x);
}
fn vn2(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(h21(i), h21(i + vec2f(1.0, 0.0)), u.x),
    mix(h21(i + vec2f(0.0, 1.0)), h21(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}
fn rot2(a: f32) -> mat2x2f {
  let c = cos(a); let s = sin(a);
  return mat2x2f(vec2f(c, s), vec2f(-s, c));
}
fn fb2(p0: vec2f) -> f32 {
  var s = 0.0; var a = 0.5; var p = p0;
  for (var i = 0; i < 4; i = i + 1) {
    s = s + a * vn2(p);
    p = p * 2.02 + vec2f(17.1, 11.7);
    a = a * 0.5;
  }
  return s;
}
fn hg(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// Depth: reverse-Z contract from F.reserved[0]; fallback = ndcZ = A + B / viewDepth recovered from the matrix.
fn projAB() -> vec2f {
  let c0 = F.vpNoJitter * vec4f(F.camPos.xyz, 1.0);
  let c1 = F.vpNoJitter * vec4f(F.camPos.xyz + F.camFwd.xyz, 1.0);
  let w1 = max(abs(c1.w), 1e-6);
  return vec2f((c1.z - c0.z) / w1, c0.z / w1);
}
// REVERSE-Z contract (render-shaders): depth32float clears to 0 (sky / beyond zFar), 1 = near plane, and
// F.reserved[0] = (zNear, zFar, reverseZ = 1, skyRGBMRange).  For the finite reverse-Z projection
//     d = zN * (zF - zv) / (zv * (zF - zN))   <=>   zv = zN * zF / (zN + d * (zF - zN))      (metres along camFwd)
// d == 1 -> zNear (0.08 m), d == 0 -> zFar.  Sky (d <= SKY_DEPTH_EPS) is reported as 1e6 m so every
// "nearest" / "foreground" comparison keeps working in metres.  Without the contract flag the A/B pair is
// recovered from the matrix, so the shaders still work with any other depth convention.
const SKY_DEPTH_EPS: f32 = 1.0e-6;
fn revZ() -> bool {
  let r = F.reserved[0];
  return r.z > 0.5 && r.x > 0.0 && r.y > r.x;
}
fn linD(z: f32, ab: vec2f) -> f32 {
  if (revZ()) {
    let r = F.reserved[0];
    if (z <= SKY_DEPTH_EPS) { return 1.0e6; }
    return min(r.x * r.y / (r.x + z * (r.y - r.x)), 1.0e6);
  }
  let d = ab.y / (z - ab.x);
  return select(1.0e6, min(d, 1.0e6), d > 0.0);
}
// true open sky (nothing rendered at all)
fn isSkyZ(z: f32, ab: vec2f) -> bool {
  if (revZ()) { return z <= SKY_DEPTH_EPS; }
  return linD(z, ab) > SKY_D;
}
fn depthAt(px: vec2i, dims: vec2i) -> f32 {
  return textureLoad(tDepth, clamp(px, vec2i(0), dims - vec2i(1)), 0);
}
fn worldAt(uv: vec2f, d: f32) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let t = F.camFwd.w;
  let asp = F.res.x * F.res.w;
  return F.camPos.xyz + F.camFwd.xyz * d + F.camRight.xyz * (ndc.x * t * asp * d) + F.camUp.xyz * (ndc.y * t * d);
}
fn rayDirAt(uv: vec2f) -> vec3f {
  return normalize(worldAt(uv, 1.0) - F.camPos.xyz);
}

fn shadowWide(p: vec3f) -> f32 {
  let c = F.sunWideVP * vec4f(p, 1.0);
  let n = c.xyz / c.w;
  let uv = vec2f(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || n.z > 1.0 || n.z < 0.0) { return 1.0; }
  let bias = clamp(F.shadowP.y, 0.0003, 0.01);
  return textureSampleCompareLevel(shWide, shSamp, uv, n.z - bias);
}

fn cloudProfile(z: f32) -> f32 {
  let b = F.weather.x;
  let t = F.weather.y;
  let th = max(t - b, 1.0);
  return smoothstep(b - 0.04 * th, b + 0.22 * th, z) * (1.0 - smoothstep(t - 0.30 * th, t + 0.02 * th, z));
}

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = vec2f(p[vi].x * 0.5 + 0.5, 0.5 - p[vi].y * 0.5);
  return o;
}

// ------------------------------------------------- quarter-res volumetrics
// Representative full-res pixel of quarter-res texel q (shared by fsVol and fsVolUp).
fn volTap(q: vec2i, dims: vec2i) -> vec2i { return min(q * 4 + vec2i(2), dims - vec2i(1)); }

@fragment fn fsVol(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tDepth));
  let q = vec2i(in.pos.xy);
  let fp = volTap(q, dims);
  let uv = (vec2f(fp) + 0.5) / vec2f(dims);
  let ab = projAB();
  let vd = linD(depthAt(fp, dims), ab);
  let dir = rayDirAt(uv);
  let cosV = max(dot(dir, F.camFwd.xyz), 0.2);
  let rayLen = 1.0 / cosV;                                   // view-depth -> ray-length
  let cloudDens = F.weather.z;
  let storm = smoothstep(0.25, 0.45, cloudDens);             // storm run only (F.weather.z > 0.25)
  let maxDist = mix(130.0, 220.0, storm);
  let tm = min(vd * rayLen, maxDist);                        // sky (1e6) simply saturates at maxDist

  let o = F.camPos.xyz;
  let sunL = F.sunDir.xyz;
  let mu = dot(dir, sunL);
  let sunE = F.sunE.rgb;
  let lumS = luma3(sunE);
  let tmSec = F.time.x;
  let cloudBase = F.weather.x;
  let cloudTop = F.weather.y;

  // low-sun crystal-clear gate: outside the tight forward solar aureole the near ~130 m canyon air
  // stays razor-clear and deep-contrasted (no milky veil, no columns); cliff / arch / tree shadows
  // in the shadow map carve real crepuscular shafts out of the aureole.
  let gl = mix(0.28, 1.0, smoothstep(0.92, 0.996, mu));
  let phH = hg(mu, 0.74) + 0.015;
  let phC = mix(hg(mu, 0.80), hg(mu, -0.28), 0.22);
  let shaftCol = mix(sunE, vec3f(lumS) * vec3f(1.06, 1.0, 0.88), 0.22);
  let stormAmb = vec3f(0.54, 0.62, 0.76) * lumS * 0.16;
  let sigS = 0.00027;                                        // clear-air scatter coefficient (1/m)

  let jit = ign(in.pos.xy, F.time.w);
  var T = 1.0;
  var shaft = 0.0;
  var cloudAcc = vec3f(0.0);
  const N: i32 = 14;
  for (var i = 0; i < N; i = i + 1) {
    let t = (f32(i) + jit) / f32(N);
    let d = tm * t * t;
    let dStep = tm * 2.0 * t / f32(N);                       // exact t^2 Jacobian
    let P = o + dir * d;

    // ---- shadow-map visibility (hardware PCF, level-0: legal in any control flow)
    let sq = F.sunWideVP * vec4f(P, 1.0);
    let sn = sq.xyz / select(sq.w, 1.0, abs(sq.w) < 1e-6);
    let inside = abs(sn.x) <= 0.985 && abs(sn.y) <= 0.985 && sn.z > 0.0 && sn.z < 1.0;
    let suv = clamp(sn.xy * vec2f(0.5, -0.5) + vec2f(0.5), vec2f(0.001), vec2f(0.999));
    let sv = textureSampleCompareLevel(shWide, shSamp, suv, sn.z - 0.0012);
    let v = select(1.0, sv, inside);

    // low-sun step weight: t^2 Jacobian, distance falloff and altitude falloff above the camera
    let wgt = v * 2.0 * t * exp(-d * 0.0045 - max(P.z - o.z - 6.0, 0.0) * 0.028);
    shaft = shaft + wgt;
    T = T * exp(-0.00018 * dStep * exp(-max(P.z - o.z - 6.0, 0.0) * 0.028));

    // ---- optional storm cloud deck: strictly a smooth 3D altitude band (no analytic columns)
    if (storm > 0.01) {
      let nz = vnoise3(P * vec3f(0.011, 0.011, 0.019) + vec3f(tmSec * 0.7, tmSec * 0.35, 0.0));
      let prof = cloudProfile(P.z);
      let inDeck = smoothstep(cloudBase, cloudBase + 20.0, P.z) * (1.0 - smoothstep(cloudTop - 20.0, cloudTop, P.z));
      let sigC = 0.032 * cloudDens * storm * prof * inDeck * (0.70 + 0.60 * nz) + 1e-6;
      let stepT = exp(-sigC * dStep);
      let up = clamp(cloudTop - P.z, 0.0, 180.0) / max(sunL.z, 0.14);
      let tauSun = 0.032 * cloudDens * prof * min(up, 180.0) * 0.45;
      let visC = v * exp(-tauSun) + 0.09 * inDeck;
      let Lc = sunE * (visC * phC * 0.95) + stormAmb * (0.85 / (4.0 * PI)) * inDeck;
      cloudAcc = cloudAcc + T * Lc * (1.0 - stepT);
      T = T * stepT;
    }
  }
  let acc = shaftCol * (shaft * (tm / f32(N)) * sigS * phH * gl * 1.15) + cloudAcc;
  return vec4f(acc, clamp(mix(1.0, T, max(storm, 0.35)), 0.0, 1.0));
}

@fragment fn fsVolUp(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tDepth));
  let lowDims = vec2i(textureDimensions(tVol));
  let px = vec2i(in.pos.xy);
  let ab = projAB();
  let d0 = min(linD(depthAt(px, dims), ab), SKY_D + 500.0);
  let lp = (vec2f(px) + 0.5) * 0.25 - vec2f(0.5);
  let b = vec2i(floor(lp));
  let f = lp - floor(lp);
  var sum = vec4f(0.0);
  var wsum = 0.0;
  var nearest = vec4f(0.0);
  var nearestE = 1.0e9;
  for (var j = 0; j < 2; j = j + 1) {
    for (var i = 0; i < 2; i = i + 1) {
      let tq = clamp(b + vec2i(i, j), vec2i(0), lowDims - vec2i(1));
      let di = min(linD(depthAt(volTap(tq, dims), dims), ab), SKY_D + 500.0);
      let bil = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
      let e = abs(di - d0) / (0.4 + d0);
      let w = bil * exp(-e * 14.0) + 1e-5;
      let v = textureLoad(tVol, tq, 0);
      sum = sum + v * w;
      wsum = wsum + w;
      if (e < nearestE) { nearestE = e; nearest = v; }
    }
  }
  var r = sum / wsum;
  if (nearestE > 0.35) { r = nearest; }
  return vec4f(r.rgb, clamp(r.a, 0.0, 1.0));
}

// ------------------------------------------------------ half-res SSAO
fn posAtPx(px: vec2i, dims: vec2i, ab: vec2f) -> vec3f {
  let c = clamp(px, vec2i(0), dims - vec2i(1));
  let d = min(linD(textureLoad(tDepth, c, 0), ab), 4000.0);
  return worldAt((vec2f(c) + 0.5) / vec2f(dims), d);
}

@fragment fn fsAO(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tDepth));
  let h = vec2i(in.pos.xy);
  let fp = min(h * 2 + vec2i(1), dims - vec2i(1));
  let ab = projAB();
  let d = linD(depthAt(fp, dims), ab);
  if (d > SKY_D) { return vec4f(1.0, 0.0, 0.0, 1.0); }
  let uv = (vec2f(fp) + 0.5) / vec2f(dims);
  let P = worldAt(uv, d);
  let Pr = posAtPx(fp + vec2i(1, 0), dims, ab);
  let Pl = posAtPx(fp - vec2i(1, 0), dims, ab);
  let Pd = posAtPx(fp + vec2i(0, 1), dims, ab);
  let Pu = posAtPx(fp - vec2i(0, 1), dims, ab);
  // pick the neighbour on the side with the smaller depth step (avoids silhouette normals)
  let eR = abs(length(Pr - F.camPos.xyz) - length(P - F.camPos.xyz));
  let eL = abs(length(Pl - F.camPos.xyz) - length(P - F.camPos.xyz));
  let eD = abs(length(Pd - F.camPos.xyz) - length(P - F.camPos.xyz));
  let eU = abs(length(Pu - F.camPos.xyz) - length(P - F.camPos.xyz));
  let dx = select(P - Pl, Pr - P, eR < eL);
  let dy = select(P - Pu, Pd - P, eD < eU);
  var N = normalize(cross(dx, dy));
  if (dot(N, F.camPos.xyz - P) < 0.0) { N = -N; }

  let Rw = 2.4;
  let pxPerM = f32(dims.y) / (2.0 * F.camFwd.w * d);
  let Rpx = clamp(Rw * pxPerM, 4.0, 70.0);
  let nA = ign(in.pos.xy, F.time.w) * 6.2831853;
  let nR = ign(in.pos.yx + vec2f(17.0, 3.0), F.time.w);
  var occ = 0.0;
  for (var i = 0; i < 14; i = i + 1) {
    let a = f32(i) * 2.39996323 + nA;
    let r = sqrt((f32(i) + 0.5 + nR * 0.5) / 14.0) * Rpx;
    let o = vec2i(round(vec2f(cos(a), sin(a)) * r));
    let sp = clamp(fp + o, vec2i(0), dims - vec2i(1));
    let Ps = posAtPx(sp, dims, ab);
    let v = Ps - P;
    let len = max(length(v), 1e-3);
    let skyS = linD(depthAt(sp, dims), ab) > SKY_D;
    let horizon = clamp(dot(N, v) / len - 0.10, 0.0, 1.0);
    let range = 1.0 - clamp(len / (Rw * 1.6), 0.0, 1.0);
    occ = occ + select(horizon * range * range, 0.0, skyS);
  }
  var ao = clamp(1.0 - occ * (2.0 / 14.0), 0.0, 1.0);
  ao = pow(ao, 1.25);
  ao = mix(ao, 1.0, smoothstep(90.0, 220.0, d));
  return vec4f(ao, 0.0, 0.0, 1.0);
}

@fragment fn fsAOApply(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tDepth));
  let lowDims = vec2i(textureDimensions(tAO));
  let px = vec2i(in.pos.xy);
  let ab = projAB();
  let d0 = linD(depthAt(px, dims), ab);
  if (d0 > SKY_D) { return vec4f(1.0); }
  let amb = clamp(textureLoad(tVel, px, 0).w, 0.0, 1.0);
  let lp = (vec2f(px) + 0.5) * 0.5 - vec2f(0.5);
  let b = vec2i(floor(lp));
  let f = lp - floor(lp);
  var sum = 0.0;
  var wsum = 0.0;
  for (var j = 0; j < 2; j = j + 1) {
    for (var i = 0; i < 2; i = i + 1) {
      let tq = clamp(b + vec2i(i, j), vec2i(0), lowDims - vec2i(1));
      let di = min(linD(depthAt(min(tq * 2 + vec2i(1), dims - vec2i(1)), dims), ab), 4000.0);
      let bil = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
      let w = bil * exp(-abs(di - d0) / (0.25 + 0.04 * d0) * 3.0) + 1e-5;
      sum = sum + textureLoad(tAO, tq, 0).r * w;
      wsum = wsum + w;
    }
  }
  let ao = sum / wsum;
  let fac = 1.0 - (1.0 - ao) * amb;       // only the ambient share of the light is occluded
  return vec4f(vec3f(fac), 1.0);
}

// ---------------------------------------------------------------- particles
// Instance: a0 = pos.xyz,size(radius m) | a1 = vel.xyz,age01 | a2 = kind,seed,density,shutterScale
// kind 0 wingtip/tail vortex condensation, 1 waterfall spray + cloud wisps,
//      2 proximity dust / snow crystals,   3 crash debris
struct PIn {
  @builtin(vertex_index) vi: u32,
  @location(0) a0: vec4f,
  @location(1) a1: vec4f,
  @location(2) a2: vec4f,
};
struct POut {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,
  @location(1) @interpolate(flat) d: vec4f,    // kind, seed, density*fade, age
  @location(2) @interpolate(flat) wp: vec4f,   // world centre, radius
  @location(3) @interpolate(flat) e: vec4f,    // viewDepth, stretch(halfLen/r), sunAxisX, sunAxisY
};

@vertex fn vsParticle(in: PIn) -> POut {
  var o: POut;
  let pos = in.a0.xyz;
  let size = in.a0.w;
  let pv = in.a1.xyz;
  let kind = i32(in.a2.x + 0.5);
  let camDt = max(F.camPosPrev.w, 1.0 / 240.0);
  let camV = (F.camPos.xyz - F.camPosPrev.xyz) / camDt;
  let rel = pv - camV;
  let T = max(F.time.y, 0.0) * in.a2.w * 0.5;
  let cc = F.vp * vec4f(pos, 1.0);
  let ca = F.vp * vec4f(pos + rel * T, 1.0);
  let cb = F.vp * vec4f(pos - rel * T, 1.0);
  let minCamDist = select(0.75, 1.80, kind <= 1);
  if (cc.w < minCamDist || ca.w < 0.1 || cb.w < 0.1) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    o.q = vec2f(0.0); o.d = vec4f(0.0); o.wp = vec4f(0.0); o.e = vec4f(0.0);
    return o;
  }
  let asp = F.res.x * F.res.w;
  let sc = vec2f(asp, 1.0);
  let nc = cc.xy / cc.w * sc;
  let na = ca.xy / ca.w * sc;
  let nb = cb.xy / cb.w * sc;
  let axis = na - nb;
  let len = length(axis);
  let dir = select(vec2f(1.0, 0.0), axis / max(len, 1e-6), len > 1e-5);
  let rN = size / (cc.w * F.camFwd.w);
  let minR = 0.70 * 2.0 * F.res.w;
  let maxR = select(0.055, 0.16, kind <= 1);
  let r = min(max(rN, minR), maxR);
  let halfLen = min(len * 0.5, select(0.18, 0.28, kind == 0));
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let cr = corners[in.vi];
  let off = dir * (cr.x * (halfLen + r)) + vec2f(-dir.y, dir.x) * (cr.y * r);
  let ndc = (nc + off) / sc;
  o.pos = vec4f(ndc, clamp(cc.z / cc.w, 0.0, 1.0), 1.0);
  o.q = cr;

  // Fade completely within < 1.8m of the camera lens so no giant disc ever fills the lens
  let nearFade = select(smoothstep(0.75, 2.0, cc.w), smoothstep(1.8, 4.6, cc.w), kind <= 1);
  let areaFade = min(1.0, (rN * rN) / max(r * r, 1e-8));
  let sunScreenDir = vec2f(dot(F.sunDir.xyz, F.camRight.xyz), dot(F.sunDir.xyz, F.camUp.xyz));
  let sDir = vec2f(dot(sunScreenDir, dir), dot(sunScreenDir, vec2f(-dir.y, dir.x)));
  o.d = vec4f(in.a2.x, in.a2.y, in.a2.z * areaFade * nearFade, in.a1.w);
  o.wp = vec4f(pos, size);
  o.e = vec4f(cc.w, halfLen / max(r, 1e-5), sDir.x, sDir.y);
  return o;
}

fn skyAmbient(z: f32) -> vec3f {
  let lumS = max(luma3(F.sunE.rgb), 1.0);
  let cm = cloudProfile(z) * clamp(F.weather.z * 1.4, 0.0, 1.0);
  return mix(vec3f(0.46, 0.56, 0.78), vec3f(0.68, 0.70, 0.74), cm) * lumS * 0.24;
}

// Plunge-pool / rocky-step mist helper: x = density boost near a waterfall base, y = lower fade (melt into the pool).
// F.waterfalls[2i] = (x, y, zTop, radius), F.waterfalls[2i+1] = (x, y, zBot, 1)
fn wfBase(wp: vec3f) -> vec2f {
  var boost = 0.0;
  var fade = 1.0;
  for (var i = 0; i < 2; i = i + 1) {
    let top = F.waterfalls[i * 2];
    let bot = F.waterfalls[i * 2 + 1];
    let rad = top.w;
    let near = select(0.0, smoothstep(rad * 2.6, rad * 0.6, length(wp.xy - top.xy)), rad > 0.5);
    let hb = exp(-max(wp.z - bot.z, 0.0) / 9.0);
    boost = max(boost, near * hb);
    fade = min(fade, mix(1.0, smoothstep(bot.z - 5.0, bot.z + 1.5, wp.z), near));
  }
  return vec2f(boost, fade);
}

@fragment fn fsParticle(in: POut) -> @location(0) vec4f {
  // Tint / Dawn uniformity: every screen-space derivative is taken HERE, before the first discard
  // or data-dependent branch.  Everything below only uses explicit-LOD / level-0 fetches.
  let fw_ = length(fwidth(in.q)) * 0.7;

  let kind = i32(in.d.x + 0.5);
  let seed = in.d.y;
  let dens = in.d.z;
  let age = in.d.w;
  if (dens <= 0.002) { discard; }
  let st = in.e.y;
  let size = in.wp.w;
  // capsule footprint: round caps, stretched along the screen-space motion axis
  let a = in.q.x * (st + 1.0);
  let ex = max(abs(a) - st, 0.0);
  let rr = length(vec2f(ex, in.q.y));
  if (rr >= 1.0) { discard; }
  // pixel-footprint edge softening (tiny motes / ribbons do not crawl or alias)
  let edgeA = smoothstep(0.0, 1.0, (1.0 - rr) / max(fw_, 0.06));

  // soft-particle occlusion against scene depth (mist melts into rock / pool instead of cutting a hard seam)
  let dims = vec2i(textureDimensions(tDepth));
  let ab = projAB();
  let sceneD = min(linD(depthAt(vec2i(in.pos.xy), dims), ab), 8000.0);
  let vd = in.e.x;
  let meltW = select(1.4, 2.6, kind <= 1);
  let soft = smoothstep(0.0, 1.0, (sceneD - vd) / max(size * meltW + 0.22, 0.25));
  if (soft <= 0.002) { discard; }

  let wp = in.wp.xyz;
  let vdir = normalize(wp - F.camPos.xyz);
  let L = F.sunDir.xyz;
  let c = dot(L, vdir);
  let sunE = F.sunE.rgb;
  let vis = shadowWide(wp);
  let skyAmb = skyAmbient(wp.z);
  let sunAxis = in.e.zw;
  let R_ = rot2(seed * 47.0 + age * (seed - 0.5) * 1.6);

  var rgb = vec3f(0.0);
  var alpha = 0.0;
  if (kind == 0) {
    // Wingtip / tail vortex vapor ribbon: delicate warped-FBM torn filament, forward-lit with sun self-shadow
    let uv = vec2f(in.q.x * (st * 0.45 + 1.0), in.q.y) * 1.5;
    let w = vec2f(fb2(uv + seed * 31.0), fb2(uv * 1.3 + seed * 17.0 + 9.0)) - 0.5;
    let m = fb2(uv * 2.1 + w * 1.8 + seed * 19.0);
    let ms = fb2((uv + sunAxis * 0.22) * 2.1 + w * 1.8 + seed * 19.0);
    let lit = clamp(1.0 + 2.0 * (m - ms) + 0.35 * dot(in.q, sunAxis), 0.42, 1.7);
    let fil = pow(max(1.0 - rr, 0.0), 1.6) * mix(0.60, 1.25, m);
    alpha = clamp(fil * dens * smoothstep(0.0, 0.06, age) * (1.0 - smoothstep(0.35, 1.0, age)), 0.0, 0.28);
    let phase = 0.14 + 0.90 * hg(c, 0.64);
    rgb = (sunE * (mix(0.34, 1.0, vis) * phase) * lit + skyAmb * 0.85) * vec3f(0.97, 0.98, 1.0);
  } else if (kind == 1) {
    // Waterfall plunge-pool mist, cliff-ledge updraft wisps & warm crash dust: low-sun domain-warped FBM torn shreds
    // (rot2 + 2-octave warp), directional sun self-shadowing, height/depth soft ground melt.  Never a smooth circle.
    let v = R_ * (in.q * vec2f(min(st + 1.0, 1.55), 1.0) * 0.85);
    let w1 = vec2f(fb2(v * 1.25 + seed * 61.0), fb2(v * 1.45 + seed * 17.0 + 9.0)) - 0.5;
    let w2 = vec2f(fb2(v * 2.6 + w1 * 1.7 + seed * 29.0 + 3.0), fb2(v * 2.9 - w1 * 1.5 + seed * 43.0 + 7.0)) - 0.5;
    let w = w1 + 0.55 * w2;
    let m = fb2(v * 2.3 + w * 2.5 + seed * 37.0);
    let rrW = rr * (1.0 + 0.95 * w.x + 0.45 * w.y);
    let e = clamp(1.0 - rrW * rrW, 0.0, 1.0) * 1.25 * smoothstep(1.0, 0.62, rr) - (1.0 - m) * mix(0.62, 1.08, age);
    let wisp = smoothstep(0.0, 0.72, e) * mix(0.55, 1.35, fb2(v * 5.0 + w * 2.8 + seed * 7.0));
    let sun2d = R_ * sunAxis;
    let ms = fb2((v + sun2d * 0.28) * 2.3 + w * 2.5 + seed * 37.0);
    let lit = clamp(1.0 + 2.0 * (m - ms) + 0.35 * dot(in.q, sunAxis), 0.42, 1.7);
    let phase = mix(hg(c, 0.76), hg(c, -0.22), 0.24) + 0.14;
    let isDust = smoothstep(0.02, 0.25, F.sunE.w);
    let tint = mix(vec3f(0.96, 0.97, 1.0), vec3f(0.88, 0.80, 0.68), isDust);
    let Lr = sunE * (mix(0.38, 1.0, vis) * phase) + skyAmb * 0.85;
    rgb = Lr * lit * tint;
    let wb = wfBase(wp);                                       // denser at the plunge pool, melts under the pool surface
    alpha = clamp(wisp * dens * (1.0 + 0.7 * wb.x) * wb.y * smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.42, 1.0, age)), 0.0, 0.34);
  } else if (kind == 2) {
    // Tiny dust / snow crystals: subtle sunlit glints
    let tw = pow(0.5 + 0.5 * sin(F.time.x * 11.0 + seed * 91.0), 6.0);
    let n = fb2(in.q * 2.4 + seed * 53.0);
    alpha = clamp(pow(max(1.0 - rr, 0.0), 2.2) * (0.65 + 0.6 * n) * dens * smoothstep(0.0, 0.08, age) * (1.0 - smoothstep(0.55, 1.0, age)), 0.0, 0.30);
    let Lr = sunE * (mix(0.35, 1.0, vis) * (0.20 + 3.2 * tw * hg(c, 0.55))) + skyAmb * 0.95;
    rgb = Lr * vec3f(1.0, 0.97, 0.92);
  } else {
    // Small irregular crash rock chips / clods / snow flecks (never dark black circles)
    let an = seed * 40.0 + age * (seed - 0.5) * 18.0;
    let qr = rot2(an) * in.q;
    let rChip = length(qr) * (1.0 + 0.48 * (fb2(qr * 1.9 + seed * 91.0) - 0.5));
    let chipMask = smoothstep(0.92, 0.70, rChip);
    if (chipMask <= 0.01) { discard; }
    let z2 = sqrt(max(1.0 - min(dot(in.q, in.q), 1.0), 0.0));
    let n = normalize(F.camRight.xyz * in.q.x + F.camUp.xyz * in.q.y - F.camFwd.xyz * z2);
    var alb = mix(vec3f(0.36, 0.32, 0.28), vec3f(0.54, 0.48, 0.42), fract(seed * 19.0));
    if (seed > 0.5 && seed <= 0.8) { alb = mix(vec3f(0.34, 0.25, 0.17), vec3f(0.46, 0.36, 0.24), fract(seed * 29.0)); }
    if (seed > 0.8) { alb = vec3f(0.84, 0.86, 0.90); }
    alb = alb * (0.78 + 0.44 * fb2(qr * 3.0 + seed * 17.0));
    let lam = max(dot(n, L), 0.18);
    rgb = alb * (sunE * (mix(0.28, 1.0, vis) * lam / PI) + skyAmb * 0.85 * (0.6 + 0.4 * n.y));
    alpha = clamp(chipMask * 0.85 * dens * (1.0 - smoothstep(0.80, 1.0, age)), 0.0, 0.85);
  }
  alpha = clamp(alpha * soft * edgeA, 0.0, 1.0);
  if (alpha <= 0.002) { discard; }
  return vec4f(rgb * alpha, alpha);
}
