// ============================================================================
// fx.wgsl — Wing Canyon volumetrics, SSAO and velocity-stretched particles
// Owner: feat/optics-postfx. Self-contained (own Frame struct + bindings) so
// `python3 scripts/validate_wgsl.py src/shaders/fx.wgsl` compiles it alone.
//
// Passes / entry points
//   fsVol      quarter-res jittered 14-step sun-shaft + cloud-deck raymarch  -> rgba16f (rgb = in-scatter, a = transmittance)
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
  let cosV = dot(dir, F.camFwd.xyz);
  let hit = select(vd / max(cosV, 0.2), 240.0, vd > SKY_D);
  let L = clamp(hit, 0.5, 240.0);

  let o = F.camPos.xyz;
  let sunL = F.sunDir.xyz;
  let ct = dot(dir, sunL);
  let sunE = F.sunE.rgb;
  let lumS = luma3(sunE);
  let ambI = vec3f(0.55, 0.75, 1.15) * lumS * 0.28;
  let tm = F.time.x;
  let cloudDens = F.weather.z;
  let cloudTop = F.weather.y;

  let phH = mix(hg(ct, 0.75), hg(ct, -0.25), 0.20);       // aerosol haze: strong forward lobe
  let phC = mix(hg(ct, 0.80), hg(ct, -0.30), 0.25);       // cloud: silver-lining forward lobe + back glow

  let jit = ign(in.pos.xy, F.time.w);
  let dS = L / 14.0;
  var T = 1.0;
  var acc = vec3f(0.0);
  for (var i = 0; i < 14; i = i + 1) {
    let t = (f32(i) + jit) * dS;
    let p = o + dir * t;
    let nz = vnoise3(p * vec3f(0.013, 0.013, 0.021) + vec3f(tm * 0.9, tm * 0.4, 0.0));
    let sigH = 0.0010 * exp(-max(p.z, 0.0) / 950.0) * (0.55 + 0.9 * nz);
    let prof = cloudProfile(p.z);
    let sigC = 0.034 * cloudDens * prof * (0.55 + 0.9 * nz);
    let sigT = sigH + sigC + 1e-6;
    let stepT = exp(-sigT * dS);

    let sv = shadowWide(p);
    // cloud self-shadow: optical depth between the sample and the top of the deck along the sun ray
    let up = clamp(cloudTop - p.z, 0.0, 240.0) / max(sunL.z, 0.12);
    let tauSun = 0.034 * cloudDens * prof * min(up, 200.0) * 0.5;
    let visC = sv * exp(-tauSun) + 0.10 * prof;
    let cloudMix = clamp(sigC / sigT, 0.0, 1.0);
    let ambCol = mix(ambI, vec3f(lumS * 0.30), cloudMix);
    let Lh = sunE * (sv * phH * 0.85) + ambI * (0.85 / (4.0 * PI));
    let Lc = sunE * (visC * phC) + ambCol * (1.0 / (4.0 * PI)) * 1.6;
    let src = sigH * Lh + sigC * Lc;
    acc = acc + T * src * (1.0 - stepT) / sigT;
    T = T * stepT;
  }
  return vec4f(acc, T);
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
  @location(3) @interpolate(flat) e: vec4f,    // viewDepth, stretch(halfLen/r), spare, spare
};

@vertex fn vsParticle(in: PIn) -> POut {
  var o: POut;
  let pos = in.a0.xyz;
  let size = in.a0.w;
  let pv = in.a1.xyz;
  let camV = (F.camPos.xyz - F.camPosPrev.xyz) / max(F.camPosPrev.w, 1e-4);
  let rel = pv - camV;
  let T = max(F.time.y, 1.0 / 120.0) * in.a2.w * 0.5;
  let cc = F.vp * vec4f(pos, 1.0);
  let ca = F.vp * vec4f(pos + rel * T, 1.0);
  let cb = F.vp * vec4f(pos - rel * T, 1.0);
  if (cc.w < 0.25 || ca.w < 0.1 || cb.w < 0.1) {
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
  let minR = 0.75 * 2.0 * F.res.w;
  let r = max(rN, minR);
  let halfLen = min(len * 0.5, 0.45);
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let cr = corners[in.vi];
  let off = dir * (cr.x * (halfLen + r)) + vec2f(-dir.y, dir.x) * (cr.y * r);
  let ndc = (nc + off) / sc;
  o.pos = vec4f(ndc, clamp(cc.z / cc.w, 0.0, 1.0), 1.0);
  o.q = cr;
  let areaFade = min(1.0, (rN * rN) / (r * r));
  o.d = vec4f(in.a2.x, in.a2.y, in.a2.z * areaFade, in.a1.w);
  o.wp = vec4f(pos, size);
  o.e = vec4f(cc.w, halfLen / r, 0.0, 0.0);
  return o;
}

fn skyAmbient(z: f32) -> vec3f {
  let lumS = luma3(F.sunE.rgb);
  let cm = cloudProfile(z) * clamp(F.weather.z * 1.4, 0.0, 1.0);
  return mix(vec3f(0.26, 0.37, 0.62), vec3f(0.55, 0.58, 0.62), cm) * lumS * 0.14;
}

@fragment fn fsParticle(in: POut) -> @location(0) vec4f {
  let kind = i32(in.d.x + 0.5);
  let seed = in.d.y;
  let dens = in.d.z;
  let age = in.d.w;
  let st = in.e.y;
  let size = in.wp.w;
  // capsule footprint: round caps, stretched along the screen-space motion axis
  let a = in.q.x * (st + 1.0);
  let ex = max(abs(a) - st, 0.0);
  let rr = length(vec2f(ex, in.q.y));
  if (rr >= 1.0) { discard; }

  // soft-particle occlusion against scene depth
  let dims = vec2i(textureDimensions(tDepth));
  let ab = projAB();
  let sceneD = min(linD(depthAt(vec2i(in.pos.xy), dims), ab), 8000.0);
  let vd = in.e.x;
  let soft = smoothstep(0.0, 1.0, (sceneD - vd) / (size * 1.2 + 0.15) + 0.5);
  if (soft <= 0.002) { discard; }

  let wp = in.wp.xyz;
  let vdir = normalize(wp - F.camPos.xyz);
  let L = F.sunDir.xyz;
  let c = dot(L, vdir);
  let sunE = F.sunE.rgb;
  let vis = shadowWide(wp);
  let amb = skyAmbient(wp.z);
  let nz = vnoise3(vec3f(in.q * 2.3, 0.0) + vec3f(seed * 37.0, seed * 11.0, age * 1.7));
  let prof = pow(1.0 - rr * rr, 2.0);

  var rgb = vec3f(0.0);
  var alpha = 0.0;
  if (kind == 0) {
    // wingtip / tail vortex condensation: crisp filament that diffuses into a puff
    let fil = pow(1.0 - rr, 1.5) * mix(1.0, 0.55 + 0.9 * nz, smoothstep(0.1, 0.6, age));
    alpha = fil * dens * smoothstep(0.0, 0.05, age) * (1.0 - smoothstep(0.45, 1.0, age));
    let Lr = sunE * vis * (0.08 + 0.95 * hg(c, 0.62)) + amb;
    rgb = Lr * vec3f(0.96, 0.97, 1.0);
  } else if (kind == 1) {
    // waterfall spray & drifting cloud wisps: forward Mie, silver rim, depth-softened
    alpha = prof * (0.45 + 0.8 * nz) * dens * smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.5, 1.0, age));
    let phase = mix(hg(c, 0.80), hg(c, -0.25), 0.22);
    let rim = pow(1.0 - rr, 3.0);
    let Lr = sunE * vis * (0.10 + 1.15 * phase * (0.6 + 0.8 * rim)) + amb * 1.25;
    rgb = Lr * vec3f(0.97, 0.98, 1.0);
  } else if (kind == 2) {
    // dust / snow crystals: tiny, mostly invisible except for sun glints
    let tw = pow(0.5 + 0.5 * sin(F.time.x * 11.0 + seed * 91.0), 6.0);
    alpha = pow(1.0 - rr, 2.2) * dens * smoothstep(0.0, 0.08, age) * (1.0 - smoothstep(0.6, 1.0, age));
    let Lr = sunE * vis * (0.22 + 7.0 * tw * hg(c, 0.55)) + amb * 0.9;
    rgb = Lr * vec3f(1.0, 0.97, 0.93);
  } else {
    // crash debris: shaded rounded clods / stones / torn heather / snow
    let z2 = sqrt(max(1.0 - dot(in.q, in.q), 0.0));
    let n = normalize(F.camRight.xyz * in.q.x + F.camUp.xyz * in.q.y - F.camFwd.xyz * z2);
    var alb = vec3f(0.17, 0.165, 0.16);
    if (seed > 0.5 && seed <= 0.8) { alb = vec3f(0.11, 0.072, 0.045); }
    if (seed > 0.8) { alb = vec3f(0.78, 0.8, 0.84); }
    alb = alb * (0.75 + 0.5 * nz);
    let lam = clamp(dot(n, L), 0.0, 1.0);
    rgb = alb * (sunE * vis * lam / PI + amb * (0.55 + 0.45 * n.y));
    alpha = smoothstep(1.0, 0.82, rr) * 0.96 * dens * (1.0 - smoothstep(0.85, 1.0, age));
  }
  alpha = clamp(alpha * soft, 0.0, 1.0);
  return vec4f(rgb * alpha, alpha);
}
