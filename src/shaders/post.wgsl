// ============================================================================
// post.wgsl — Wing Canyon action-cam optical chain
// Owner: feat/optics-postfx. Self-contained (own Frame struct + bindings).
//
//   taa     Halton-jittered TAA: Blackman-Harris reconstruction, 5-tap Catmull-Rom history,
//           tone-mapped YCoCg 3x3 variance clip, depth disocclusion, (depth,age) packed in .a
//   tile    16x16 tile max velocity  (pilot-tagged pixels excluded -> stay sharp)
//   near    9x9 neighbourhood dilation of the tile velocities
//   blur    14-sample dual-sum (foreground/background) shutter integration
//   downK/down/up   Karis-weighted 13-tap bloom downsample / plain 13-tap / 3x3 tent (additive) upsample
//   adapt   1x1 auto-exposure (35 zones) + sun occlusion (49-tap disc, 64-tap 4deg corona)
//   comp    barrel + edge-only lateral CA, 5-tap B-spline optical-centre presence, depth-gated edge-directed
//           silhouette AA (jag), ringing-free clamped unsharp mask, partial-sun diffraction star + dust bokeh (gh),
//           droplets, surround local contrast, 3-zone WB, film toe + ACES, spatiotemporal grain, IEC sRGB OETF
//
// Velocity tags (written by the world/pilot passes): PILOT 0.985 never streaks (tack-sharp athlete), SPRAY/foliage 0.970
// is TAA-sparkle protected, WORLD 1.0 carries the 180-degree shutter streak (F.rush) for rocks, grass, boughs.
// Tint uniformity: no derivative instructions anywhere in this file; all fetches are textureLoad / textureSampleLevel.
//
// Bind layout (explicit layouts created by PostPipeline):
//   @group(0) 0 Frame uniform | 1 linear clamp sampler
//   @group(1) 0 tSrc 1 tHist 2 tVel 4 tAux 5 tBloom 6 tAdapt (texture_2d<f32>) | 3 tDepth (depth32float, REVERSE-Z: 0 = sky, 1 = near)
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
@group(0) @binding(1) var sampL: sampler;

@group(1) @binding(0) var tSrc: texture_2d<f32>;
@group(1) @binding(1) var tHist: texture_2d<f32>;
@group(1) @binding(2) var tVel: texture_2d<f32>;
@group(1) @binding(3) var tDepth: texture_depth_2d;
@group(1) @binding(4) var tAux: texture_2d<f32>;
@group(1) @binding(5) var tBloom: texture_2d<f32>;
@group(1) @binding(6) var tAdapt: texture_2d<f32>;

const PI: f32 = 3.14159265359;
const SKY_D: f32 = 2500.0;
const MAX_BLUR_PX: f32 = 40.0;
const TILE: i32 = 16;

// ---------------------------------------------------------------- utilities
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn ign(p: vec2f, f: f32) -> f32 {
  let q = p + 5.588238 * (f % 64.0);
  return fract(52.9829189 * fract(0.06711056 * q.x + 0.00583715 * q.y));
}
fn isPilot(tag: f32) -> bool { return abs(tag - 0.985) < 0.004; }   // VEL_TAG.PILOT
fn isFoliage(tag: f32) -> bool { return abs(tag - 0.970) < 0.006; } // VEL_TAG.SPRAY (3D pines/firs/shrubs/spray)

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
fn depthPx(px: vec2i, dims: vec2i) -> f32 {
  return textureLoad(tDepth, clamp(px, vec2i(0), dims - vec2i(1)), 0);
}

// Peripheral rush: 0 in the middle of the frame, 1 in the corners.
fn wide_(uv: vec2f) -> f32 {
  let asp = F.res.x * F.res.w;
  let p = (uv - vec2f(0.5)) * vec2f(asp, 1.0);
  let r = length(p) / (0.5 * sqrt(asp * asp + 1.0));
  let i0 = select(0.35, F.rush.y, F.rush.y > 0.0);
  let o0 = select(1.0, F.rush.z, F.rush.z > 0.0);
  return smoothstep(i0, max(o0, i0 + 0.01), r);
}
fn mbScale(uv: vec2f) -> f32 {
  return F.time.z * (F.rush.w + F.rush.x * wide_(uv));
}
fn velPx(v: vec4f, uv: vec2f, dimsF: vec2f) -> vec2f {
  let p = v.xy * dimsF * mbScale(uv);
  let l = length(p);
  return select(p, p * (MAX_BLUR_PX / l), l > MAX_BLUR_PX);
}

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = vec2f(p[vi].x * 0.5 + 0.5, 0.5 - p[vi].y * 0.5);
  return o;
}

// ------------------------------------------------------------------- Pass 1: TAA
fn rgb2ycc(c: vec3f) -> vec3f {
  return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}
fn ycc2rgb(c: vec3f) -> vec3f { return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
fn tmap(c: vec3f) -> vec3f { let k = max(c, vec3f(0.0)); return k / (1.0 + luma(k)); }
fn itmap(c: vec3f) -> vec3f { return c / max(1.0 - luma(c), 1e-3); }

// 5-tap Catmull-Rom (Jimenez) bicubic history fetch
fn cat(uv: vec2f, dimsF: vec2f) -> vec3f {
  let pos = uv * dimsF;
  let c = floor(pos - 0.5) + 0.5;
  let f = pos - c;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let t12 = (c + w2 / w12) / dimsF;
  let t0 = (c - 1.0) / dimsF;
  let t3 = (c + 2.0) / dimsF;
  var r = textureSampleLevel(tHist, sampL, vec2f(t12.x, t0.y), 0.0).rgb * (w12.x * w0.y);
  r = r + textureSampleLevel(tHist, sampL, vec2f(t0.x, t12.y), 0.0).rgb * (w0.x * w12.y);
  r = r + textureSampleLevel(tHist, sampL, vec2f(t12.x, t12.y), 0.0).rgb * (w12.x * w12.y);
  r = r + textureSampleLevel(tHist, sampL, vec2f(t3.x, t12.y), 0.0).rgb * (w3.x * w12.y);
  r = r + textureSampleLevel(tHist, sampL, vec2f(t12.x, t3.y), 0.0).rgb * (w12.x * w3.y);
  let ws = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
  return max(r / ws, vec3f(0.0));
}

fn clipBox(h: vec3f, mn: vec3f, mx: vec3f) -> vec3f {
  let ctr = 0.5 * (mn + mx);
  let ext = 0.5 * (mx - mn) + vec3f(1e-5);
  let v = h - ctr;
  let a = abs(v / ext);
  let m = max(a.x, max(a.y, a.z));
  return select(h, ctr + v / m, m > 1.0);
}
fn depthEnc(d: f32) -> f32 { return clamp(log2(min(d, 4000.0) + 1.0) / 12.0, 0.0, 0.97); }

@fragment fn taa(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tSrc));
  let dimsF = vec2f(dims);
  let px = vec2i(in.pos.xy);
  let uv = (vec2f(px) + 0.5) / dimsF;
  let ab = projAB();
  let jit = F.jitterEx.zw;

  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  var cur = vec3f(0.0);
  var wsum = 0.0;
  var dmin = 1.0e9;
  var closest = px;
  for (var j = -1; j <= 1; j = j + 1) {
    for (var i = -1; i <= 1; i = i + 1) {
      let sp = clamp(px + vec2i(i, j), vec2i(0), dims - vec2i(1));
      let c = tmap(min(textureLoad(tSrc, sp, 0).rgb, vec3f(2000.0)));
      let y = rgb2ycc(c);
      m1 = m1 + y;
      m2 = m2 + y * y;
      let o = vec2f(f32(i), f32(j)) - jit;
      let w = exp(-2.29 * dot(o, o));
      cur = cur + c * w;
      wsum = wsum + w;
      let dz = linD(textureLoad(tDepth, sp, 0), ab);
      if (dz < dmin) { dmin = dz; closest = sp; }
    }
  }
  cur = cur / wsum;
  let curY = rgb2ycc(cur);
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));

  let velNearest = textureLoad(tVel, closest, 0);
  let velCenter = textureLoad(tVel, px, 0);
  let fol = isFoliage(velNearest.z);
  let vel = select(velNearest, velCenter, !fol && !isPilot(velNearest.z) && length(velNearest.xy * dimsF) > 12.0);
  let prevUV = uv - vel.xy;
  let inside = prevUV.x > 0.0 && prevUV.x < 1.0 && prevUV.y > 0.0 && prevUV.y < 1.0;
  let hpx = clamp(vec2i(floor(prevUV * dimsF)), vec2i(0), dims - vec2i(1));
  let packed = textureLoad(tHist, hpx, 0).a * 4.0;
  let lvlPrev = floor(packed);
  let ldPrev = packed - lvlPrev;
  // For alpha-cutout foliage (0.97), stabilize sky/rock peeking through needle gaps
  // by checking history against the nearest foreground crown depth with wider tolerance.
  let dCheck = select(linD(textureLoad(tDepth, px, 0), ab), dmin, fol || isPilot(velNearest.z));
  let ldCur = depthEnc(dCheck);
  let ldOut = depthEnc(dmin);
  let travel = length(F.camPos.xyz - F.camPosPrev.xyz);
  let baseTol = 0.012 + 1.5 * log2(1.0 + travel / (dmin + 1.0)) / 12.0;
  let tol = select(baseTol, baseTol * 2.4 + 0.032, fol);
  let disocc = !inside || abs(ldCur - ldPrev) > tol;

  let histRGB = cat(clamp(prevUV, vec2f(0.0), vec2f(1.0)), dimsF);
  let vpx = length(vel.xy * dimsF);
  let quickL = clamp(vpx / 12.0, 0.0, 1.0);
  let gamma = select(mix(0.88, 1.35, clamp(lvlPrev / 3.0, 0.0, 1.0)), mix(1.22, 0.88, quickL), fol);
  let histY = clipBox(rgb2ycc(tmap(histRGB)), mean - gamma * sigma, mean + gamma * sigma);

  var ramp = array<f32, 4>(0.5, 0.3, 0.18, 0.0);
  // Foliage ramps fresh-frame weight 0.10 -> 0.32 at high pixel velocity so rushing crowns stay crisp
  let baseFol = mix(0.10, 0.32, quickL);
  let baseStd = 0.09 + clamp(vpx / 16.0, 0.0, 1.0) * 0.12;
  let base = select(baseStd, baseFol, fol);
  var alpha = max(base, select(ramp[u32(clamp(lvlPrev, 0.0, 3.0))], ramp[u32(clamp(lvlPrev, 0.0, 3.0))] * 0.45, fol));
  if (!inside) { alpha = 1.0; }
  else if (disocc) { alpha = select(1.0, max(0.32, baseFol), fol); }
  // Lottes-style luminance weighting: bright sky-through-needle fireflies do not sparkle
  let wc = alpha / (1.0 + curY.x);
  let wh = (1.0 - alpha) / (1.0 + histY.x);
  let b = wc / max(wc + wh, 1e-5);
  let outY = mix(histY, curY, b);
  let col = ycc2rgb(outY);
  let newLvl = select(min(lvlPrev + 1.0, 3.0), select(0.0, 1.0, fol && inside), disocc);
  return vec4f(max(itmap(col), vec3f(0.0)), (newLvl + ldOut) * 0.25);
}

// --------------------------------------------------- Pass 2: 16x16 tile max velocity
@fragment fn tile(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tVel));
  let dimsF = vec2f(dims);
  let base = vec2i(in.pos.xy) * TILE;
  var best = vec2f(0.0);
  var bl = 0.0;
  for (var y = 0; y < TILE; y = y + 1) {
    for (var x = 0; x < TILE; x = x + 1) {
      let p = base + vec2i(x, y);
      if (p.x >= dims.x || p.y >= dims.y) { continue; }
      let v = textureLoad(tVel, p, 0);
      if (isPilot(v.z)) { continue; }          // pilot never streaks, never spreads its velocity
      let vp = velPx(v, (vec2f(p) + 0.5) / dimsF, dimsF);
      let l = dot(vp, vp);
      if (l > bl) { bl = l; best = vp; }
    }
  }
  return vec4f(best, 0.0, 1.0);
}

// --------------------------------------------------- Pass 3: 9x9 tile dilation
@fragment fn near(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tAux));
  let t = vec2i(in.pos.xy);
  var best = vec2f(0.0);
  var bl = 0.0;
  for (var dy = -4; dy <= 4; dy = dy + 1) {
    for (var dx = -4; dx <= 4; dx = dx + 1) {
      let q = t + vec2i(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= dims.x || q.y >= dims.y) { continue; }
      let v = textureLoad(tAux, q, 0).xy;
      let l = length(v);
      let dist = length(vec2f(f32(dx), f32(dy))) * f32(TILE);
      if (l * 0.5 + f32(TILE) >= dist && l > bl) { bl = l; best = v; }
    }
  }
  return vec4f(best, 0.0, 1.0);
}

// --------------------------------------------------- Pass 4: dual-sum motion blur
fn softZ(a: f32, b: f32, ext: f32) -> f32 { return clamp(1.0 - (a - b) / ext, 0.0, 1.0); }

@fragment fn blur(in: VOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(tSrc));
  let dimsF = vec2f(dims);
  let px = vec2i(in.pos.xy);
  let uv = (vec2f(px) + 0.5) / dimsF;
  let col0 = textureLoad(tSrc, px, 0).rgb;
  let v0 = textureLoad(tVel, px, 0);
  if (isPilot(v0.z)) { return vec4f(col0, 1.0); }          // tack-sharp pilot
  let tdim = vec2i(textureDimensions(tAux));
  let vn = textureLoad(tAux, clamp(px / TILE, vec2i(0), tdim - vec2i(1)), 0).xy;
  if (length(vn) < 0.75) { return vec4f(col0, 1.0); }

  let ab = projAB();
  let zc = linD(depthPx(px, dims), ab);
  let ext = max(0.35, 0.10 * min(zc, 600.0));
  let lc = length(velPx(v0, uv, dimsF));
  let jit = ign(in.pos.xy, F.time.w) - 0.5;

  var fgC = vec3f(0.0);
  var fgW = 0.0;
  var bgC = col0;
  var bgW = 1.0;                                            // centre tap
  for (var i = 0; i < 14; i = i + 1) {
    let t = (f32(i) + 0.5 + jit) / 14.0 - 0.5;
    let off = vn * t;
    let sp = clamp(px + vec2i(round(off)), vec2i(0), dims - vec2i(1));
    let suv = (vec2f(sp) + 0.5) / dimsF;
    let ss = textureLoad(tSrc, sp, 0).rgb;
    let sv = textureLoad(tVel, sp, 0);
    var ls = 0.0;
    if (!isPilot(sv.z)) { ls = length(velPx(sv, suv, dimsF)); }
    let zs = linD(depthPx(sp, dims), ab);
    let dist = length(off);
    let fr = softZ(zs, zc, ext);                            // sample in front of centre
    let bk = softZ(zc, zs, ext);                            // sample behind centre
    let coneS = clamp(1.0 - dist / max(ls * 0.5, 0.5), 0.0, 1.0);
    let coneC = clamp(1.0 - dist / max(lc * 0.5, 0.5), 0.0, 1.0);
    let cylS = 1.0 - smoothstep(0.95 * ls * 0.5, 1.05 * ls * 0.5 + 1e-3, dist);
    let cylC = 1.0 - smoothstep(0.95 * lc * 0.5, 1.05 * lc * 0.5 + 1e-3, dist);
    let same = cylS * cylC;
    let wF = fr * coneS + same;
    let wB = bk * coneC + same;
    fgC = fgC + ss * wF; fgW = fgW + wF;
    bgC = bgC + ss * wB; bgW = bgW + wB;
  }
  let bgCol = bgC / max(bgW, 1e-4);
  let fgCol = select(bgCol, fgC / max(fgW, 1e-4), fgW > 1e-3);
  let cov = clamp(fgW * (2.0 / 14.0), 0.0, 1.0);
  return vec4f(mix(bgCol, fgCol, cov), 1.0);
}

// --------------------------------------------------- Pass 5: bloom pyramid
fn S(uv: vec2f) -> vec3f { return min(textureSampleLevel(tSrc, sampL, uv, 0.0).rgb, vec3f(400.0)); }
fn kw(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c)); }

@fragment fn downK(in: VOut) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(tSrc));
  let uv = in.uv;
  let a = S(uv + t * vec2f(-2.0, -2.0)); let b = S(uv + t * vec2f(0.0, -2.0)); let c = S(uv + t * vec2f(2.0, -2.0));
  let d = S(uv + t * vec2f(-2.0, 0.0));  let e = S(uv);                          let f = S(uv + t * vec2f(2.0, 0.0));
  let g = S(uv + t * vec2f(-2.0, 2.0));  let h = S(uv + t * vec2f(0.0, 2.0));  let i = S(uv + t * vec2f(2.0, 2.0));
  let j = S(uv + t * vec2f(-1.0, -1.0)); let k = S(uv + t * vec2f(1.0, -1.0));
  let l = S(uv + t * vec2f(-1.0, 1.0));  let m = S(uv + t * vec2f(1.0, 1.0));
  let g0 = (j + k + l + m) * 0.25;
  let g1 = (a + b + d + e) * 0.25;
  let g2 = (b + c + e + f) * 0.25;
  let g3 = (d + e + g + h) * 0.25;
  let g4 = (e + f + h + i) * 0.25;
  let w0 = 0.5 * kw(g0); let w1 = 0.125 * kw(g1); let w2 = 0.125 * kw(g2); let w3 = 0.125 * kw(g3); let w4 = 0.125 * kw(g4);
  let r = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
  return vec4f(r, 1.0);
}

@fragment fn down(in: VOut) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(tSrc));
  let uv = in.uv;
  let a = S(uv + t * vec2f(-2.0, -2.0)); let b = S(uv + t * vec2f(0.0, -2.0)); let c = S(uv + t * vec2f(2.0, -2.0));
  let d = S(uv + t * vec2f(-2.0, 0.0));  let e = S(uv);                          let f = S(uv + t * vec2f(2.0, 0.0));
  let g = S(uv + t * vec2f(-2.0, 2.0));  let h = S(uv + t * vec2f(0.0, 2.0));  let i = S(uv + t * vec2f(2.0, 2.0));
  let j = S(uv + t * vec2f(-1.0, -1.0)); let k = S(uv + t * vec2f(1.0, -1.0));
  let l = S(uv + t * vec2f(-1.0, 1.0));  let m = S(uv + t * vec2f(1.0, 1.0));
  let r = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  return vec4f(r, 1.0);
}

@fragment fn up(in: VOut) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(tSrc));
  let uv = in.uv;
  var s = S(uv + t * vec2f(-1.0, -1.0)) + 2.0 * S(uv + t * vec2f(0.0, -1.0)) + S(uv + t * vec2f(1.0, -1.0));
  s = s + 2.0 * S(uv + t * vec2f(-1.0, 0.0)) + 4.0 * S(uv) + 2.0 * S(uv + t * vec2f(1.0, 0.0));
  s = s + S(uv + t * vec2f(-1.0, 1.0)) + 2.0 * S(uv + t * vec2f(0.0, 1.0)) + S(uv + t * vec2f(1.0, 1.0));
  return vec4f(s * (0.62 / 16.0), 0.0);     // additive blend onto the finer mip
}

// --------------------------------------------------- sun projection + Pass 6: adapt
// returns (uv.x, uv.y, inFront)
fn sunScreen() -> vec3f {
  let c = F.vpNoJitter * vec4f(F.camPos.xyz + F.sunDir.xyz * 3000.0, 1.0);
  if (c.w <= 0.01) { return vec3f(0.0, 0.0, -1.0); }
  let n = c.xy / c.w;
  return vec3f(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5, 1.0);
}
fn skyAt(uv: vec2f, dims: vec2i, ab: vec2f) -> f32 {
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) { return 1.0; }   // unknown -> assume open
  let px = vec2i(uv * vec2f(dims));
  return select(0.0, 1.0, isSkyZ(depthPx(px, dims), ab));      // reverse-Z: depth <= 1e-6 -> open sky
}

@fragment fn adapt(in: VOut) -> @location(0) vec4f {
  let prev = textureLoad(tAdapt, vec2i(0), 0);
  // 35-zone (7x5) centre/lower-weighted log-luminance meter
  var sumL = 0.0;
  var sumW = 0.0;
  var sumHi = 0.0;
  var sumLum = 0.0;
  for (var j = 0; j < 5; j = j + 1) {
    for (var i = 0; i < 7; i = i + 1) {
      let u = (f32(i) + 0.5) / 7.0;
      let v = 0.06 + 0.88 * (f32(j) + 0.5) / 5.0;
      let skySuppress = mix(0.20, 1.0, smoothstep(0.14, 0.52, v));
      let w = (0.25 + smoothstep(0.75, 0.10, length(vec2f(u - 0.5, v - 0.64)))) * skySuppress;
      let c = vec2f(u, v);
      var l = luma(textureSampleLevel(tSrc, sampL, c + vec2f(-0.032, -0.05), 0.0).rgb);
      l = l + luma(textureSampleLevel(tSrc, sampL, c + vec2f(0.032, -0.05), 0.0).rgb);
      l = l + luma(textureSampleLevel(tSrc, sampL, c + vec2f(-0.032, 0.05), 0.0).rgb);
      l = l + luma(textureSampleLevel(tSrc, sampL, c + vec2f(0.032, 0.05), 0.0).rgb);
      l = clamp(l * 0.25, 1e-4, 10.0);
      sumL = sumL + w * log(l);
      sumW = sumW + w;
      sumHi = sumHi + w * l * l;
      sumLum = sumLum + w * l;
    }
  }
  // canyon-aware centre-weighted log meter + a gentle highlight hold-back: a bright fjord sea / sun-glint zone
  // pulls exposure down a little so it never blows out, while the shaded gorge keeps its +0.33 stop lift in comp.
  let hiL = clamp(sumHi / max(sumLum, 1e-5), 1e-4, 10.0);
  let logL = mix(sumL / sumW, log(hiL), 0.16);

  // sun occlusion: 49-tap depth query around the disc, 64-tap 4 degree corona
  var openD = 0.0;
  var openC = 0.0;
  let ss = sunScreen();
  if (ss.z > 0.0) {
    let dims = vec2i(textureDimensions(tDepth));
    let ab = projAB();
    let asp = F.res.x * F.res.w;
    let tY = F.camFwd.w;
    let r1 = tan(0.0157) / (2.0 * tY);                     // ~0.9 degrees (3.3x the sun radius)
    for (var j = 0; j < 7; j = j + 1) {
      for (var i = 0; i < 7; i = i + 1) {
        let o = (vec2f(f32(i), f32(j)) - vec2f(3.0)) * (r1 / 3.0);
        openD = openD + skyAt(ss.xy + vec2f(o.x / asp, o.y), dims, ab);
      }
    }
    openD = openD / 49.0;
    let r2 = tan(0.0698) / (2.0 * tY);                     // 4 degrees
    for (var k = 0; k < 64; k = k + 1) {
      let a = f32(k) * 2.39996323;
      let r = sqrt((f32(k) + 0.5) / 64.0) * r2;
      let o = vec2f(cos(a), sin(a)) * r;
      openC = openC + skyAt(ss.xy + vec2f(o.x / asp, o.y), dims, ab);
    }
    openC = openC / 64.0;
  }

  let dt = clamp(F.time.y, 0.0, 0.1);
  let up = logL > prev.r;                                   // scene got brighter -> exposure falls quickly
  let kL = 1.0 - exp(-dt / select(1.4, 0.45, up));
  let kS = 1.0 - exp(-dt / 0.05);
  return vec4f(mix(prev.r, logL, kL), mix(prev.g, openD, kS), mix(prev.b, openC, kS), 1.0);
}

// --------------------------------------------------- Pass 7: cinema composite
fn acesN(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + vec3f(0.03))) / (x * (2.43 * x + vec3f(0.59)) + vec3f(0.14)), vec3f(0.0), vec3f(1.0));
}
fn toneMap(x: vec3f) -> vec3f {
  let l = max(luma(x), 1e-4);
  let white = max(F.jitterEx.x, 2.0);
  var t = acesN(x * 0.62);
  let th = acesN(vec3f(l * 0.62)).x;
  var tH = x * (th / l);
  tH = tH / max(1.0, max(tH.x, max(tH.y, tH.z)));
  t = mix(t, tH, smoothstep(0.8, 6.0, l) * 0.85);            // hue-preserving for bright saturated light
  let pk = smoothstep(white * 0.35, white, l);                // HDR peak recovery: sun / glints go clean white
  return mix(t, vec3f(1.0), pk * 0.6);
}
fn oetf(c: vec3f) -> vec3f {
  let k = max(c, vec3f(0.0));
  return select(k * 12.92, 1.055 * pow(k, vec3f(1.0 / 2.4)) - vec3f(0.055), k > vec3f(0.0031308));
}
fn hexD(p: vec2f) -> f32 { let q = abs(p); return max(q.x * 0.866025 + q.y * 0.5, q.y); }

fn hdrAt(uv: vec2f, bm: f32) -> vec3f {
  return textureSampleLevel(tSrc, sampL, uv, 0.0).rgb + bm * textureSampleLevel(tBloom, sampL, uv, 0.0).rgb;
}

// 5-tap B-spline (Jimenez) optical-centre resampler: positive-lobe cubic, no ringing; the unsharp mask restores the bite.
fn pc(uv: vec2f, bm: f32) -> vec3f {
  let dimsF = vec2f(textureDimensions(tSrc));
  let pos = uv * dimsF;
  let c = floor(pos - 0.5) + 0.5;
  let f = pos - c;
  let f2 = f * f;
  let f3 = f2 * f;
  let w0 = (vec2f(1.0) - 3.0 * f + 3.0 * f2 - f3) / 6.0;
  let w1 = (vec2f(4.0) - 6.0 * f2 + 3.0 * f3) / 6.0;
  let w2 = (vec2f(1.0) + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
  let w3 = f3 / 6.0;
  let w12 = w1 + w2;
  let t12 = (c + w2 / w12) / dimsF;
  let t0 = (c - 1.0) / dimsF;
  let t3 = (c + 2.0) / dimsF;
  var r = textureSampleLevel(tSrc, sampL, vec2f(t12.x, t0.y), 0.0).rgb * (w12.x * w0.y);
  r = r + textureSampleLevel(tSrc, sampL, vec2f(t0.x, t12.y), 0.0).rgb * (w0.x * w12.y);
  r = r + textureSampleLevel(tSrc, sampL, vec2f(t12.x, t12.y), 0.0).rgb * (w12.x * w12.y);
  r = r + textureSampleLevel(tSrc, sampL, vec2f(t3.x, t12.y), 0.0).rgb * (w3.x * w12.y);
  r = r + textureSampleLevel(tSrc, sampL, vec2f(t12.x, t3.y), 0.0).rgb * (w12.x * w3.y);
  let ws = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
  return min(max(r / ws, vec3f(0.0)), vec3f(2000.0)) + bm * textureSampleLevel(tBloom, sampL, uv, 0.0).rgb;
}

@fragment fn comp(in: VOut) -> @location(0) vec4f {
  let rdims = vec2f(textureDimensions(tSrc));
  let idims = vec2i(textureDimensions(tSrc));
  let asp = F.res.x * F.res.w;
  let drs = select(1.0, F.camUp.w, F.camUp.w > 0.05);
  let uv = in.pos.xy / (F.res.xy / drs);
  let bm = select(0.14, F.jitterEx.y, F.jitterEx.y > 0.0);
  let wet = clamp(F.weather.w, 0.0, 1.0);

  // --- subtle wide-angle barrel (F.shadowP.z overrides) + edge-only lateral chromatic aberration
  let kBar = select(0.034, clamp(F.shadowP.z, 0.0, 0.12), F.shadowP.z > 0.0);
  let p = (uv * 2.0 - vec2f(1.0)) * vec2f(asp, 1.0);
  let r2 = dot(p, p) / (asp * asp + 1.0);
  let pG = p * ((1.0 + kBar * r2) / (1.0 + kBar));
  let caShiftPx = length(pG) * 0.0014 * r2 * 0.5 * rdims.y;           // actual R/B displacement in render pixels
  let ca = 0.0014 * smoothstep(0.12, 0.34, caShiftPx);                // only where the fringe exceeds ~0.12 px
  let pR = pG * (1.0 + ca * r2);
  let pB = pG * (1.0 - ca * r2);
  let uvG = (pG / vec2f(asp, 1.0)) * 0.5 + vec2f(0.5);
  let uvR = (pR / vec2f(asp, 1.0)) * 0.5 + vec2f(0.5);
  let uvB = (pB / vec2f(asp, 1.0)) * 0.5 + vec2f(0.5);

  // --- exposure (canyon-aware: +0.33 stop lift in a deep shaded gorge)
  let ad = textureLoad(tAdapt, vec2i(0), 0);
  let avgL = exp(ad.r);
  let probeLuma = F.probesPilot[3].w;
  let probeGloom = select(0.0, 0.33 * smoothstep(0.12, 0.04, probeLuma), probeLuma > 1e-5);
  let meterGloom = mix(0.33, 0.0, smoothstep(0.06, 0.55, avgL));
  let gloom = max(probeGloom, meterGloom);
  let gain = select(1.0, F.camPos.w, F.camPos.w > 0.01);
  let expo = clamp(0.19 / avgL * exp2(gloom) * gain, 0.005, 64.0);
  let sunVis = ad.g;                                                  // 0 = sun fully hidden, 1 = fully open
  let nearS = ad.b;

  // --- scene taps (render-resolution texels): B-spline presence in the optical centre
  let tx = 1.0 / rdims;
  let ctr = 1.0 - smoothstep(0.20, 0.85, sqrt(r2));
  let cGb = hdrAt(uvG, bm);
  let cGp = pc(uvG, bm);
  let cG = mix(cGb, cGp, 0.35 + 0.30 * ctr);
  let c0 = vec3f(cG.r + (hdrAt(uvR, bm).r - cGb.r), cG.g, cG.b + (hdrAt(uvB, bm).b - cGb.b)) * expo;
  let cN = hdrAt(uvG + vec2f(0.0, -tx.y), bm) * expo;
  let cS = hdrAt(uvG + vec2f(0.0, tx.y), bm) * expo;
  let cE = hdrAt(uvG + vec2f(tx.x, 0.0), bm) * expo;
  let cW = hdrAt(uvG + vec2f(-tx.x, 0.0), bm) * expo;

  // --- jag: depth-gated, edge-directed silhouette AA (athlete outline vs motion-blurred rock / foliage).
  //     Gated on the pilot velocity tag and on a foreground (< 11 m) vs background depth-ratio step, so suit
  //     emblems, seams, rock cracks and far ridge lines are never touched.
  let ab = projAB();
  let ip = clamp(vec2i(uvG * rdims), vec2i(0), idims - vec2i(1));
  let vC = textureLoad(tVel, ip, 0);
  let dC = linD(depthPx(ip, idims), ab);
  var edge = 0.0;
  var egrad = vec2f(0.0);
  let nbr = array<vec2i, 4>(vec2i(0, -1), vec2i(0, 1), vec2i(1, 0), vec2i(-1, 0));
  for (var n = 0; n < 4; n = n + 1) {
    let q = clamp(ip + nbr[n], vec2i(0), idims - vec2i(1));
    let vq = textureLoad(tVel, q, 0);
    let dq = linD(depthPx(q, idims), ab);
    let pilotEdge = select(0.0, 1.0, isPilot(vq.z) != isPilot(vC.z));
    let nr = max(dq, dC) / max(min(dq, dC), 0.05);                   // background / foreground depth ratio
    let fgNear = 1.0 - smoothstep(9.0, 11.0, min(dq, dC));           // foreground inside 11 m
    let depthEdge = smoothstep(1.10, 1.55, nr) * fgNear;
    let en = max(pilotEdge, depthEdge * 0.75);
    edge = max(edge, en);
    egrad = egrad + vec2f(nbr[n]) * en;
  }
  let tl = length(egrad);
  let tdir = select(vec2f(0.0), vec2f(-egrad.y, egrad.x) / max(tl, 1e-4), tl > 0.05);
  let jagS = 0.5 * (hdrAt(uvG + tdir * tx * 0.8, bm) + hdrAt(uvG - tdir * tx * 0.8, bm)) * expo;
  let c0j = mix(c0, mix(c0, jagS, 0.65), edge);

  // --- ringing-free clamped 4-neighbour unsharp mask in compressed (tone-mapped) space.
  //     Dark undershoot is limited to lb in [-0.1875, 0] of the local range, bright overshoot is forbidden,
  //     and tiny deltas (TAA / dither noise) are rejected so only real micro-contrast is lifted.
  let cc0 = c0j / (1.0 + luma(c0j));
  let ccN = cN / (1.0 + luma(cN));
  let ccS = cS / (1.0 + luma(cS));
  let ccE = cE / (1.0 + luma(cE));
  let ccW = cW / (1.0 + luma(cW));
  let mn = min(min(ccN, ccS), min(ccE, ccW));
  let mx = max(max(ccN, ccS), max(ccE, ccW));
  let dl = cc0 - (ccN + ccS + ccE + ccW) * 0.25;
  let nrej = smoothstep(0.0025, 0.020, abs(luma(dl)));
  let sharp = clamp(select(0.35, F.shadowP.w, F.shadowP.w > 0.0), 0.0, 1.0);
  let amtU = (0.40 + 1.20 * sharp) * (1.0 - edge);
  let lb = -0.1875 * nrej;
  var cs = cc0 + dl * amtU * nrej;
  cs = clamp(cs, min(mn, cc0) + lb * (mx - mn), max(mx, cc0));
  var col = cs / max(vec3f(1.0) - vec3f(luma(cs)), vec3f(1e-3));

  // --- wet lens veil
  col = mix(col, textureSampleLevel(tBloom, sampL, uvG, 0.0).rgb * expo * 1.6, 0.22 * wet) + vec3f(0.006) * wet;

  // --- gh: partial-sun diffraction star spikes + veiling glare (peak when a cliff edge / arch half-eclipses the sun)
  let ss = sunScreen();
  let sunFront = smoothstep(0.1, 0.85, dot(F.camFwd.xyz, F.sunDir.xyz));
  var sunLit = 0.0;
  if (ss.z > 0.0) {
    let margin = min(min(ss.x, 1.0 - ss.x), min(ss.y, 1.0 - ss.y));
    sunLit = smoothstep(-0.35, 0.05, margin);
    let pa = (uv - ss.xy) * vec2f(asp, 1.0);
    let r = length(pa);
    let roll = atan2(F.camRight.z, F.camUp.z);
    let th = atan2(pa.y, pa.x) + roll;
    // irregular multi-length asymmetric rays
    let ak = round((th + 0.31) * 2.5464791);
    let da = th + 0.31 - ak / 2.5464791;
    let hr = fract(sin((ak + 7.0) * 12.9898) * 43758.5453);
    let rayLen = mix(0.11, 0.30, hr * hr) * (1.0 + 0.25 * sin(th * 2.0 + 1.0));
    let sharpRay = exp(-pow(r * sin(da) / (0.0020 + 0.0034 * exp(-r * 28.0)), 2.0)) * pow(max(1.0 - r / rayLen, 0.0), 1.55);
    let cs3 = abs(cos(3.0 * th));
    let spike = pow(cs3, 56.0) * 0.55 + sharpRay * 1.15;
    let half_ = 4.0 * sunVis * (1.0 - sunVis);                        // 1 when the disc is half eclipsed
    let vz = pow(max(sunVis, 0.0), 0.92);
    let starAmp = 0.20 * vz + 2.35 * half_;
    let star = spike * 0.055 / (r + 0.012) * exp(-r * 2.8);
    let halo = exp(-r * 3.2) * 0.055 * nearS * (1.0 - 0.45 * sunVis) + exp(-r * 14.0) * 0.26 * half_;
    let scRaw = F.sunE.rgb / max(luma(F.sunE.rgb), 1e-3);
    let sc = mix(scRaw, vec3f(1.0), 0.48);
    col = col + sc * (star * starAmp + halo) * sunLit;
  }

  // --- 6 front-element dust specks (out-of-focus hex bokeh; light up only when the sun nears their screen position)
  var dust = array<vec4f, 6>(
    vec4f(0.18, 0.27, 0.030, 0.0), vec4f(0.77, 0.19, 0.022, 1.0), vec4f(0.64, 0.71, 0.036, 2.0),
    vec4f(0.31, 0.78, 0.018, 3.0), vec4f(0.90, 0.58, 0.026, 4.0), vec4f(0.47, 0.12, 0.014, 5.0));
  let sunProximity = select(0.0, exp(-length((uv - ss.xy) * vec2f(asp, 1.0)) * 3.4), ss.z > 0.0);
  let dustLight = (0.85 * sunVis + 0.25 * nearS) * sunFront * sunLit * sunProximity;
  if (dustLight > 0.002) {
    for (var i = 0; i < 6; i = i + 1) {
      let dd = (uv - dust[i].xy) * vec2f(asp, 1.0);
      let h = hexD(dd) / dust[i].z;
      let m = (1.0 - smoothstep(0.65, 1.0, h)) * (0.45 + 0.35 * smoothstep(0.50, 0.95, h));
      col = col + vec3f(1.0, 0.93, 0.82) * (m * dustLight * 0.045);
    }
  }

  // --- 8 dynamic condensation droplets (refract + sun rim-glints)
  let sunAspDir = normalize((ss.xy - uv) * vec2f(asp, 1.0) + vec2f(1e-4));
  for (var i = 0; i < 8; i = i + 1) {
    let dr = F.lensDrops[i];
    if (dr.z <= 1e-4) { continue; }
    let rel = (uv - dr.xy) * vec2f(asp, 1.0);
    let outDir = normalize((dr.xy - vec2f(0.5)) * vec2f(asp, 1.0) + vec2f(1e-4));
    let tail = -outDir * dr.w * dr.z * 5.0;                 // streak trails back toward the centre
    let tl2 = max(dot(tail, tail), 1e-8);
    let hh = clamp(dot(rel, tail) / tl2, 0.0, 1.0);
    let radHere = dr.z * (1.0 - 0.45 * hh);
    let q = rel - tail * hh;
    let rr = length(q) / radHere;
    if (rr < 1.0) {
      let mask = smoothstep(1.0, 0.86, rr);
      let n2 = q / radHere;
      let uvRef = dr.xy - ((uv - dr.xy) * 0.7);              // inverted, magnified image
      var refr = hdrAt(uvRef, bm) * expo;
      refr = mix(refr, col, 0.12);
      var dc = mix(col, refr, mask * 0.92);
      let rim = smoothstep(0.72, 0.97, rr);
      dc = dc * (1.0 - 0.38 * rim * mask);
      let lightAmt = 0.12 + 1.6 * nearS * sunFront * sunLit;
      let glint = pow(clamp(dot(n2, sunAspDir), 0.0, 1.0), 6.0) * smoothstep(0.55, 0.95, rr);
      let caustic = pow(clamp(-dot(n2, sunAspDir), 0.0, 1.0), 4.0) * smoothstep(0.30, 0.80, rr);
      let warm = F.sunE.rgb / max(luma(F.sunE.rgb), 1e-3);
      dc = dc + warm * (glint * 2.2 + caustic * 0.9) * lightAmt * mask;
      col = dc;
    }
  }

  // --- crash soil on the lens (corners first)
  let soil = clamp(F.sunE.w, 0.0, 1.0);
  col = mix(col, col * vec3f(0.74, 0.64, 0.52), soil * 0.45 * smoothstep(0.3, 1.0, r2));

  // --- surround local contrast (wd = low-res mip luminance): lift backlit gorge walls, pines & pilot,
  //     hold bright open sky / sea back so highlights never wash out
  let wd = max(luma(textureSampleLevel(tBloom, sampL, uvG, 0.0).rgb) * expo, 0.012);
  let skyM = smoothstep(SKY_D * 0.8, SKY_D, dC);
  let liftPow = mix(0.10, 0.17, sunFront * sunLit) * (1.0 - skyM);
  let surroundLift = clamp(pow(wd / 0.24, -liftPow), 0.90, 1.42);
  col = col * mix(1.0, surroundLift, smoothstep(0.65, 0.04, wd));
  col = col * (1.0 - 0.07 * smoothstep(1.1, 4.0, wd));                 // bright-surround holdback

  // --- 3-zone film white balance read from the surround light:
  //     near sunlit = warm-neutral, near canyon shade = cool sky fill balanced by warm rock bounce,
  //     far (> ~1800 m) = clean Rayleigh sky blue (green held up: no violet cast)
  let farW = smoothstep(160.0, 1800.0, dC);
  let nearW = 1.0 - farW;
  let amb = clamp(vC.w, 0.0, 1.0);
  let sunW = nearW * (1.0 - smoothstep(0.32, 0.78, amb));
  let shdW = nearW - sunW;
  var g = sunW * vec3f(1.022, 0.998, 0.950) + shdW * vec3f(1.045, 1.004, 0.948) + farW * vec3f(0.945, 1.004, 1.080);
  g = mix(g, vec3f(1.0), skyM);
  col = col * g * (luma(col) / max(luma(col * g), 1e-4));
  col = col * (1.0 + 0.08 * shdW);                                    // warm lift in shaded near rock

  // --- lens vignette + film toe contrast BEFORE the ACES shoulder (rich deep shadows, saturated colour)
  col = col * (1.0 - 0.16 * pow(clamp(r2, 0.0, 1.2), 1.3));
  {
    let lc = vec3f(max(luma(col), 1e-4));
    col = col * pow(min(mix(col, lc, 0.6) / 0.36, vec3f(1.0)), vec3f(mix(0.22, 0.18, sunVis)));
  }

  // --- ACES + peak recovery + pure Nordic sky-blue chroma balance + luminance-weighted grain + exact IEC sRGB
  var mapped = toneMap(col * 1.06);
  let ym = luma(mapped);
  let co = clamp((mapped.b - mapped.r) / (mapped.b + 0.001), 0.0, 1.0);
  let wb = (skyM + 0.35 * (1.0 - skyM) * farW) * smoothstep(0.03, 0.24, co);
  mapped = max(vec3f(ym) + (mapped - ym) * mix(0.86, 1.10, smoothstep(0.005, 0.12, ym)) * mix(1.0, 0.80, smoothstep(0.62, 0.97, ym)) * (1.0 + 0.30 * wb), vec3f(0.0));
  mapped = mapped * vec3f(1.0 - co * (0.08 * farW + 0.18 * wb), 1.0 + 0.015 * co * farW, 1.0);
  var o = oetf(mapped);
  let lum = luma(o);
  let n = ign(in.pos.xy, F.time.w) + ign(in.pos.yx * 1.37 + vec2f(41.0, 7.0), F.time.w + 31.0) - 1.0;
  let gw = 0.32 + 1.0 * (1.0 - 0.55 * lum) * sqrt(lum + 0.02);
  o = o + vec3f(n * 0.012 * gw);
  return vec4f(clamp(o, vec3f(0.0), vec3f(1.0)), 1.0);
}
