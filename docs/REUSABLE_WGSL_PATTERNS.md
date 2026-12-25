# Reusable WGSL & 240 Hz Physics Patterns (Production-Verified in Wing Canyon v5.0)

Copy-pasteable, Chrome Dawn/Tint-strict mathematical building blocks distilled from `low-sun`, `rallybench`, and `Wing Canyon v5.0`. Every pattern below passed `validate_wgsl.py`, `headless_render_qa.py --strict`, Node 22 tests, and native `1920×1080` Tesla T4 hardware WebGPU inspection.

---

## 1. Variance-Preserving Mip Roughness & Grazing Reflection Guard (`common.wgsl`)

Eliminates distant specular shimmering on wet cliffs, foliage, and gravel without extra texture taps:

```wgsl
// Folds unresolved sub-pixel normal slope variance into GGX alpha^2 (rallybench wider())
fn wcWiderRough(rough: f32, slopeVar: f32) -> f32 {
  let a = rough * rough;
  return sqrt(sqrt(min(a * a + 2.0 * max(slopeVar, 0.0), 1.0)));
}

// Prevents bumped normals from reflecting grazing rays below the geometric horizon (Cycles rule)
fn wcAboveGeo(n: vec3f, g: vec3f, v: vec3f) -> vec3f {
  let vz = dot(v, g);
  let lim = min(0.9 * vz, 0.01);
  if (2.0 * dot(n, v) * dot(n, g) - vz >= lim) { return n; }
  return normalize(mix(g, n, 0.42));
}
```

---

## 2. Crease-Free Half-Sky 6-Face Ambient Cube (`common.wgsl`)

Replaces classic `max(n, 0)^2` probe evaluation (which creates C1 creases across axis crossings and over-darkens strongly lit sides — `rallybench` benchmark: `11%` mean error vs `24%`, `27%` dark-side error vs `61%`):

```wgsl
fn wcAmbientCubeEval(xp: vec3f, xn: vec3f, yp: vec3f, yn: vec3f, zp: vec3f, zn: vec3f, n: vec3f) -> vec3f {
  let p = max(n, vec3f(0.0)) * n;
  let m = min(n, vec3f(0.0)) * n;
  let e = (n - n * abs(n)) * 0.5;
  let s = xp * p.x + xn * m.x + yp * p.y + yn * m.y + zp * p.z + zn * m.z;
  let q = s + (xp - xn) * e.x + (yp - yn) * e.y + (zp - zn) * e.z;
  let y = q - s * 0.4;
  return max((y + sqrt(y * y + s * s * 0.09)) * 0.5 + s * 0.36459, vec3f(0.0));
}
```

---

## 3. Non-Flipped Two-Sided Foliage Optics (`world.wgsl`, `LL-016`)

**Never flip `if (dot(N, V) < 0.0) N = -N` before GGX specular!** Gate specular to the true front hemisphere while blending front/back ambient irradiance & subsurface transmittance smoothly:

```wgsl
let wSide = clamp(0.5 + 2.5 * dot(N, V), 0.0, 1.0);
let faceN = normalize(mix(-N, N, wSide) + V * 0.08);
let skyFront = wcEnvIrrad(normalize(S + vec3f(0.0, 0.0, 0.45)));
let skyBack = wcEnvIrrad(normalize(-S + vec3f(0.0, 0.0, 0.22))) * vec3f(0.86, 0.92, 0.58);
let skyTwoSided = mix(skyBack, skyFront, 0.35 + 0.65 * wSide);

let mipNormLen = clamp(length(q.xy * 2.0 - 1.0), 0.0, 1.0);
let needleRough = wcWiderRough(0.42, clamp((1.0 - mipNormLen) * 0.22 + 0.038 * mip, 0.0, 0.28));
let frontSpecGate = wSide * smoothstep(-0.05, 0.22, dot(N, L));
```

---

## 4. Dual-Band Anti-Flicker Auto-Exposure + Instant `cut()` Snap (`post.wgsl`)

Prevents `>2 Hz` canopy/arch shadow flicker from pumping exposure while snapping cleanly on camera/track/teleport cuts (zero-contract-change via `F.reserved[3].x`):

```wgsl
if (F.reserved[3].x > 0.5 || F.time.w < 1.5 || prev.a < 0.5) {
  return vec4f(logL, openD, openC, 1.0);
}
let macroShift = smoothstep(0.14, 0.46, abs(logL - prev.r));
let tau = mix(3.40, select(1.30, 0.52, logL > prev.r), macroShift);
let kL = 1.0 - exp(-clamp(F.time.y, 0.0, 0.1) / tau);
```

---

## 5. Sky-Protected Linear-HDR Halation + Optical-Density 3-Layer Grain (`post.wgsl`)

Keeps Nordic cobalt skies crisp (`LL-003`) and dark shadows free of dirty additive grey noise:

```wgsl
// Halation before tone-mapping (strictly attenuated on sky pixels)
let bloomHdr = textureSampleLevel(tBloom, sampL, uvG, 0.0).rgb * expo;
let halExcess = max(bloomHdr - col * 0.84, vec3f(0.0));
let halGate = (1.0 - skyM * 0.90) * smoothstep(0.18, 1.35, luma(bloomHdr));
col = col + halExcess * vec3f(0.115, 0.030, 0.005) * halGate;

// Pre-OETF density-domain dye-coupled film grain (zero shadow floor lift!)
let gCommon = ign(in.pos.xy, F.time.w) + ign(in.pos.yx * 1.37 + vec2f(41.0, 7.0), F.time.w + 31.0) - 1.0;
let gR = ign(in.pos.xy + vec2f(17.0, 59.0), F.time.w + 11.0) - 0.5;
let gB = ign(in.pos.xy + vec2f(83.0, 23.0), F.time.w + 47.0) - 0.5;
let gVec = vec3f(gCommon * 0.84 + gR * 0.24, gCommon * 0.88, gCommon * 0.82 + gB * 0.28);
let densityW = sqrt(clamp(ym, 0.0, 1.0)) * (1.0 - 0.68 * ym) * (1.0 - 0.35 * skyM);
mapped = clamp(mapped * exp2(gVec * 0.052 * densityW), vec3f(0.0), vec3f(1.0));
```

---

## 6. Motion-Decoupled `C∞` Helmet Visor Aperture & Crystal `IOR=1.333` Droplets (`post.wgsl`, `LL-017`)

Run **after** TAA and 180°-shutter motion blur so the bezel and water droplets stay tack-sharp while refracting the motion-blurred exterior world. **Never use `|x|` terms in the center contour or darken droplet refractions!**

```wgsl
let x2 = pVis.x * pVis.x;
let y2 = pVis.y * pVis.y;
let topArch = -0.928 + 0.056 * x2 + 0.018 * x2 * x2;
let botChin = 0.932 - 0.036 * exp(-x2 * 4.2) - 0.062 * x2 * x2;
let sideRim = 0.974 - 0.038 * y2;

// Crystal meniscus refraction (1.03x clarity, Fresnel sky edge, no dark border!)
let nz = sqrt(max(1.0 - rr * rr * 0.90, 0.06));
let refrOff = (n2 / (0.38 + 0.82 * nz)) * radHere * vec2f(1.0 / asp, 1.0) * 1.45;
var refr = hdrAt(clamp(uv - refrOff, vec2f(0.002), vec2f(0.998)), bm * 0.5) * expo * 1.03;
```

---

## 7. Stateless Closed-Form 240 Hz Ballistic-Drag Emitter (`src/sim/fx_emitter.js`)

Exact closed-form solution to `dv/dt = -dragK * v + (0, 0, gz)` — bit-identical across 30 FPS / 60 FPS / 240 FPS and instant frame-0 population on `?s=` jumps or replay scrubbing:

```js
export function flyClosedForm(p0x, p0y, p0z, v0x, v0y, v0z, tau, dragK, gz = 0) {
  if (tau <= 0) return [p0x, p0y, p0z, v0x, v0y, v0z];
  if (dragK < 1e-4) {
    return [p0x + v0x * tau, p0y + v0y * tau, p0z + v0z * tau + 0.5 * gz * tau * tau, v0x, v0y, v0z + gz * tau];
  }
  const ex = Math.exp(-dragK * tau);
  const intE = (1 - ex) / dragK;
  const vt = gz / dragK;
  return [p0x + v0x * intE, p0y + v0y * intE, p0z + vt * tau + (v0z - vt) * intE, v0x * ex, v0y * ex, vt + (v0z - vt) * ex];
}
```
