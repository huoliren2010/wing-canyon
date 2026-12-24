// =============================================================================
// Wing Canyon (风峡翼装) — pilot.wgsl   [owner: feat/v2-six-layer-renderer]
// Photorealistic high-altitude Squirrel / Red-Bull expedition wingsuit:
//   * Matte charcoal-graphite ballistic ripstop body & trailing wing panels
//   * Deep burnt-amber / signal-vermilion ram-air leading-edge cells & shoulder gussets
//   * High-frequency ripstop diamond weave normal + aero-tension micro-creases
//   * Double-stitched seam channels (bump relief + recessed seam AO)
//   * Jimenez multiscatter fabric sheen + 3 mm backlit grazing fabric outline fire
//   * Backlit ripstop ram-air membrane translucency
//   * Curved dark-iridium carbon helmet visor with view-angle iridescent Fresnel
// =============================================================================

struct PilotDraw {
  info: vec4f,   // x isRival (0/1), y canopyDeployFrac (rival), z soil (rival), w farSunVis
  tint: vec4f,   // x membrane inflation override (<0 = use F.flight.w), yzw reserved
};
@group(1) @binding(0) var<uniform> PD: PilotDraw;

struct PIn {
  @location(0) pos: vec4f,
  @location(1) nrm: vec4f,
  @location(2) prv: vec4f,
  @location(3) rest: vec4f,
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

@vertex
fn vsPilotShadow(v: PIn) -> @builtin(position) vec4f {
  if (wcHiddenPart(v.rest.w)) { return vec4f(0.0, 0.0, -2.0, 1.0); }
  return F.sunPilotVP * (wcPModel() * vec4f(v.pos.xyz, 1.0));
}

@vertex
fn vsPilot(v: PIn) -> POut {
  let M = wcPModel();
  let Mp = wcPModelPrev();
  let wp = M * vec4f(v.pos.xyz, 1.0);
  let pp = Mp * vec4f(v.prv.xyz, 1.0);
  let m3 = mat3x3f(M[0].xyz, M[1].xyz, M[2].xyz);
  var o: POut;
  o.pos = F.vp * wp;
  if (wcHiddenPart(v.rest.w)) { o.pos = vec4f(0.0, 0.0, -2.0, 1.0); }
  o.P = wp.xyz;
  o.N = normalize(m3 * v.nrm.xyz);
  o.T = normalize(m3 * vec3f(1.0, 0.0, 0.0));
  o.rest = v.rest.xyz;
  o.cur = F.vpNoJitter * wp;
  o.prv = F.vpPrev * pp;
  o.misc = vec3f(v.pos.w, v.nrm.w, v.nrm.z);
  o.part = v.rest.w;
  return o;
}

// ------------------------------------------------------------ micro material
struct PMat {
  alb: vec3f,
  rough: f32,
  f0: vec3f,
  coat: f32,
  N: vec3f,
  aniso: f32,
  sheen: vec3f,
  fuzz: f32,
  trans: vec3f,
  cavity: f32,
  T: vec3f,
  hgt: f32,
};

// High-frequency ripstop diamond + orthogonal reinforcement weave
fn wcRipDiamond(uv: vec2f, freq: f32, foot: f32) -> vec3f {
  let fade = 1.0 - smoothstep(0.22 / freq, 0.95 / freq, foot);
  if (fade <= 0.001) { return vec3f(0.0); }
  // 45-degree rotated diamond grid
  let ruv = vec2f(uv.x + uv.y, uv.x - uv.y) * (freq * 0.7071);
  let g = fract(ruv);
  let f = abs(g - vec2f(0.5)) * 2.0;
  let lx = smoothstep(0.80, 0.97, f.x);
  let ly = smoothstep(0.80, 0.97, f.y);
  let sx = sign(g.x - 0.5);
  let sy = sign(g.y - 0.5);
  // Subtle micro yarn slub between reinforcement threads
  let slub = (wcVn2(uv * freq * 3.1) - 0.5) * 0.14;
  let dx = (sx * lx + sy * ly) * 0.18 + slub;
  let dy = (sx * lx - sy * ly) * 0.18 - slub;
  return vec3f(dx * fade, dy * fade, max(lx, ly) * fade);
}

// Wing cells: x bulge slope, y double-stitch seam mask, z cell index, w rib valley
fn wcCells(span: f32, pitch: f32, chord: f32, foot: f32) -> vec4f {
  let c = span / pitch;
  let fc = fract(c);
  let slope = cos(fc * WC_PI);
  let d = min(fc, 1.0 - fc) * pitch;
  let w = 0.00075;
  let st1 = 1.0 - smoothstep(w * 0.45, w, abs(d - 0.0032));
  let st2 = 1.0 - smoothstep(w * 0.45, w, abs(d - 0.0068));
  let dash = step(fract(chord * 260.0), 0.64);
  let seamFade = 1.0 - smoothstep(0.0012, 0.0045, foot);
  let valley = 1.0 - smoothstep(0.0, 0.013, d);
  return vec4f(slope, max(st1, st2) * dash * seamFade, floor(c), valley);
}

// Screen-space bump perturbation from relief height (metres)
fn wcBump(P: vec3f, N: vec3f, h: f32) -> vec3f {
  let a = dpdx(P);
  let b = dpdy(P);
  let r1 = cross(b, N);
  let r2 = cross(N, a);
  let d = dot(a, r1);
  let g = sign(d) * (dpdx(h) * r1 + dpdy(h) * r2);
  return normalize(abs(d) * N - g + N * 1e-10);
}

// Aero-tension micro-creases across inflated nylon panels
fn wcFabricCreases(q: vec3f, infl: f32, foot: f32) -> vec2f {
  let vis = 1.0 - smoothstep(0.004, 0.022, foot);
  if (vis <= 0.001) { return vec2f(0.0); }
  let u = abs(q.x) * 18.0 + q.y * 9.0 + 1.4 * wcFb2(q.xy * 6.5);
  let w1 = sin(u * 2.3 + wcVn2(q.xy * 11.0) * 2.2);
  let w2 = sin(q.y * 34.0 - abs(q.x) * 14.0 + wcVn2(q.yx * 14.0) * 1.8);
  let damp = mix(1.0, 0.45, infl);
  let h = (w1 * 0.62 + w2 * 0.38) * 0.0014 * damp * vis;
  let valley = wcSat(-(w1 * 0.62 + w2 * 0.38)) * 0.32 * damp * vis;
  return vec2f(h, valley);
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
  let D = 1.0 / (WC_PI * at * ab * d * d);
  let nv = max(dot(N, V), 1e-4);
  return D * V_ggx(nv, nl, sqrt(at * ab)) * fres(f0, wcSat(dot(V, H))) * nl;
}

@fragment
fn fsPilot(i: POut) -> FO {
  wcFragPx = i.pos.xy;
  let q = i.rest;
  let dqx = dpdx(q);
  let dqy = dpdy(q);
  let foot = max(max(length(dqx), length(dqy)), 1e-5);
  let rival = wcIsRival();
  let part = u32(i.part + 0.5);
  let P = i.P;
  let dist = length(F.camPos.xyz - P);
  let V = (F.camPos.xyz - P) / max(dist, 1e-4);
  let L = F.sunDir.xyz;
  var Ng = normalize(i.N);
  let membrane = part == 1u || part == 2u || part == 7u;
  if (membrane && dot(Ng, V) < 0.0) { Ng = -Ng; }
  let Tg = normalize(i.T - Ng * dot(i.T, Ng) + vec3f(1e-5, 0.0, 0.0));
  let Bg = cross(Ng, Tg);
  let topSide = i.misc.z >= 0.0;
  let infl = select(F.flight.w, PD.tint.x, PD.tint.x >= 0.0 && rival);

  // Photorealistic high-altitude Squirrel / Red-Bull expedition palettes:
  // Player: matte charcoal-graphite ripstop + deep burnt-amber / signal-vermilion leading-edge cells
  // Rival Soren: obsidian-slate ripstop + Arctic deep-crimson leading edge & titanium piping
  let cCharcoal = select(vec3f(0.032, 0.035, 0.040), vec3f(0.025, 0.027, 0.031), rival);
  let cGraphite = select(vec3f(0.052, 0.056, 0.064), vec3f(0.040, 0.043, 0.049), rival);
  let cEmber = select(vec3f(0.560, 0.115, 0.020), vec3f(0.460, 0.042, 0.026), rival);
  let cPiping = select(vec3f(0.72, 0.68, 0.60), vec3f(0.62, 0.65, 0.70), rival);

  var m: PMat;
  m.alb = cCharcoal;
  m.rough = 0.64;
  m.f0 = vec3f(0.035);
  m.coat = 0.0;
  m.N = Ng;
  m.aniso = 0.0;
  m.sheen = vec3f(0.0);
  m.fuzz = 0.0;
  m.trans = vec3f(0.0);
  m.cavity = 1.0;
  m.T = Tg;
  m.hgt = 0.0;

  if (part == 1u || part == 2u) {
    // ---- Ram-air wing panels: charcoal-graphite trailing cells + ember leading-edge cells
    let pitch = select(0.105, 0.090, part == 2u);
    let cell = wcCells(abs(q.x), pitch, q.y, foot);
    let sgn = select(-1.0, 1.0, q.x >= 0.0);
    var n = normalize(Ng + Tg * (cell.x * 0.34 * infl * sgn));
    let rip = wcRipDiamond(q.xy, 210.0, foot);
    let cr = wcFabricCreases(q, infl, foot);
    n = normalize(n + Tg * rip.x + Bg * rip.y);

    // Leading-edge ember band along wing front chord (arm wing y > 0.24 - 0.18*|x|, leg wing front collar)
    let leLine = select(q.y - (0.28 - 0.16 * abs(q.x)), q.y + 0.24, part == 2u);
    let isLeading = smoothstep(-0.012, 0.012, leLine);
    let pipeMask = 1.0 - smoothstep(0.002, 0.0085, abs(leLine));
    let weaveTon = 0.92 + 0.16 * wcFb2(q.xy * 11.0);
    var base = mix(cGraphite, cEmber, isLeading) * weaveTon;
    if (!topSide) { base = mix(base, cCharcoal, 0.60); }
    base = mix(base, cPiping, pipeMask * 0.85);
    base = base * (1.0 - 0.11 * rip.z) * (1.0 - 0.34 * cell.w * infl) * (1.0 - 0.22 * cr.y);

    m.alb = mix(base, vec3f(0.46, 0.44, 0.40), cell.y * 0.65);
    m.rough = mix(0.56, 0.48, isLeading) + 0.10 * rip.z;
    m.sheen = mix(vec3f(0.008, 0.009, 0.011), vec3f(0.09, 0.030, 0.012), isLeading);
    m.aniso = 0.55;
    // Pressurized nylon translucency ONLY in ember leading-edge cells (double-wall charcoal stays opaque!)
    let ribBlock = 1.0 - 0.78 * cell.w;
    m.trans = mix(vec3f(0.003, 0.003, 0.004), vec3f(0.46, 0.13, 0.024), isLeading) * ribBlock * 0.65;
    m.fuzz = 1.0;
    m.cavity = (1.0 - 0.48 * cell.w * infl) * (1.0 - 0.5 * smoothstep(0.15, 0.6, i.misc.y)) * (1.0 - 0.35 * cr.y);
    m.hgt = cr.x - 0.0007 * cell.w - 0.00045 * cell.y + 0.00035 * pipeMask;
    m.N = n;
  } else if (part == 0u) {
    // ---- Suit body: matte ballistic cordura/ripstop charcoal + ember shoulder gussets + double-stitched seams
    let rip = wcRipDiamond(q.xy + vec2f(q.z * 0.5, 0.0), 300.0, foot);
    let cr = wcFabricCreases(q, infl * 0.6, foot);
    let shoulderGusset = smoothstep(0.32, 0.38, q.y) * smoothstep(0.62, 0.56, q.y) * smoothstep(0.09, 0.13, abs(q.x));
    let seamD = abs(abs(q.x) - 0.115);
    let seam = 1.0 - smoothstep(0.0, 0.0045, seamD);
    let stDash = step(fract(q.y * 240.0), 0.62) * (1.0 - smoothstep(0.0012, 0.0045, foot));
    let stLine = max(1.0 - smoothstep(0.0004, 0.0010, abs(seamD - 0.003)), 1.0 - smoothstep(0.0004, 0.0010, abs(seamD - 0.006))) * stDash;
    let trim = (1.0 - smoothstep(0.002, 0.0065, abs(abs(q.x) - 0.145))) * step(0.0, q.y) * step(q.y, 0.52);

    var base = mix(cCharcoal, cEmber * 0.92, shoulderGusset) * (0.92 + 0.16 * wcFb2(q.xy * 9.0 + vec2f(q.z * 7.0)));
    base = mix(base * (1.0 - 0.09 * rip.z), cPiping, trim * 0.78) * (1.0 - 0.32 * seam);
    m.alb = mix(base, vec3f(0.42, 0.40, 0.36), stLine * 0.55);
    m.rough = mix(0.72, 0.38, trim);
    m.sheen = mix(vec3f(0.008, 0.009, 0.010), vec3f(0.08, 0.026, 0.010), shoulderGusset);
    m.fuzz = 0.85;
    m.cavity = 1.0 - 0.28 * seam - 0.25 * cr.y;
    m.hgt = cr.x - 0.0008 * seam + 0.0003 * trim;
    m.N = normalize(Ng + Tg * rip.x + Bg * rip.y - Tg * seam * 0.22 * sign(q.x));
  } else if (part == 3u) {
    // ---- Full-face aero carbon helmet: 2x2 twill carbon under deep satin clearcoat + ember pin-stripe
    let hp = q * 340.0;
    let tw = fract((floor(hp.x + hp.z) + floor(hp.y)) * 0.25);
    let dirA = tw < 0.5;
    let fadeTw = 1.0 - smoothstep(0.0015, 0.006, foot);
    let pin = (1.0 - smoothstep(0.002, 0.006, abs(abs(q.x) - 0.032))) * step(0.06, q.z);
    var base = vec3f(0.015, 0.016, 0.018) * (1.0 + 0.38 * select(0.0, 1.0, dirA) * fadeTw);
    base = mix(base, cEmber, pin * 0.92);
    m.alb = base;
    m.rough = 0.26;
    m.aniso = 0.78 * fadeTw;
    m.T = select(Tg, Bg, dirA);
    m.coat = 1.0;
    m.f0 = vec3f(0.048);
    m.fuzz = 0.15;
  } else if (part == 4u) {
    // ---- Curved dark-iridium polycarbonate visor: sharp skyT/canyon reflection + view-angle iridescent tint
    let scr = smoothstep(0.84, 0.98, wcVn2(vec2f(q.x * 2600.0 + q.z * 900.0, q.y * 40.0))) * (1.0 - smoothstep(0.002, 0.01, foot));
    let gasket = smoothstep(0.25, 0.6, i.misc.y);
    let nvVis = wcSat(dot(Ng, V));
    // Dark smoky bronze-iridium at normal incidence -> sapphire-amber iridium sheen at grazing
    let iridF0 = mix(vec3f(0.22, 0.14, 0.07), vec3f(0.10, 0.19, 0.28), pow(1.0 - nvVis, 1.8));
    m.alb = mix(vec3f(0.004, 0.0045, 0.006), vec3f(0.012), gasket);
    m.f0 = mix(iridF0, vec3f(0.04), gasket);
    m.rough = mix(0.025 + 0.10 * scr, 0.72, gasket);
    m.coat = 1.0 - gasket;
  } else if (part == 5u) {
    // ---- Gloves / boots: matte ballistic leather & rubber grip
    let grip = wcVn2(q.xy * 900.0) * (1.0 - smoothstep(0.001, 0.004, foot));
    m.alb = vec3f(0.024, 0.024, 0.026) * (0.88 + 0.24 * grip);
    m.rough = 0.58 + 0.20 * grip;
    m.sheen = vec3f(0.045);
    m.fuzz = 0.35;
  } else if (part == 6u) {
    // ---- Harness / rig container: heavy cordura + grosgrain webbing + ember pull-handle accent
    let strap = step(abs(fract(q.x * 7.0 + 0.5) - 0.5), 0.18);
    let gros = (0.5 + 0.5 * sin(q.y * 2500.0)) * (1.0 - smoothstep(0.0008, 0.003, foot));
    let web = select(vec3f(0.042, 0.044, 0.048), vec3f(0.08, 0.024, 0.014), rival);
    m.alb = mix(vec3f(0.030, 0.032, 0.036), web, strap);
    m.rough = mix(0.76, 0.52 + 0.10 * gros, strap);
    m.sheen = vec3f(0.045);
    m.fuzz = 0.45;
  } else {
    // ---- Deployed ram-air canopy: alternating ember-vermilion & titanium-grey zero-p ripstop cells
    let cell = wcCells(q.x + 8.0, 0.48, q.y, foot);
    let idx = u32(abs(cell.z));
    let ca = select(vec3f(0.76, 0.18, 0.025), vec3f(0.56, 0.045, 0.028), rival);
    let cb = select(vec3f(0.68, 0.69, 0.67), vec3f(0.045, 0.048, 0.054), rival);
    let base = select(cb, ca, idx % 2u == 0u);
    let rip = wcRipDiamond(q.xy, 160.0, foot);
    let dep = smoothstep(0.3, 1.0, wcCanopyFrac());
    m.N = normalize(Ng + Tg * (cell.x * 0.35 * dep) + Tg * rip.x + Bg * rip.y);
    m.alb = mix(base * (1.0 - 0.08 * rip.z), vec3f(0.50), cell.y * 0.6);
    m.rough = 0.50;
    m.sheen = base * 0.32;
    m.trans = pow(max(base, vec3f(0.0)), vec3f(0.55)) * 0.88 * (1.0 - 0.65 * cell.w);
    m.fuzz = 0.55;
    m.cavity = 1.0 - 0.32 * cell.w;
  }

  // ---- Crash dirt / alpine snow scuff streaks
  let soilAmt = select(F.sunE.w, PD.info.z, rival);
  if (soilAmt > 0.01) {
    let streak = smoothstep(0.45, 0.8, wcVn2(vec2f(q.x * 9.0, q.y * 2.2)) * 0.7 + wcVn2(q.xy * 41.0) * 0.4);
    let amt = wcSat(i.misc.x * 1.5 + soilAmt * 0.25) * streak * soilAmt;
    let snowy = smoothstep(1050.0, 1200.0, P.z);
    let dirt = mix(vec3f(0.15, 0.12, 0.09), vec3f(0.74, 0.76, 0.80), snowy);
    m.alb = mix(m.alb, dirt, amt);
    m.rough = mix(m.rough, 0.92, amt);
    m.sheen *= 1.0 - amt;
    m.coat *= 1.0 - 0.8 * amt;
    m.trans *= 1.0 - amt;
  }

  // Apply micro-seam / crease bump normal
  var N = m.N;
  N = wcBump(P, N, m.hgt);
  if (dot(N, V) < 0.02) { N = normalize(N + V * (0.02 - dot(N, V))); }

  // ---- Direct sun + Jimenez multiscatter sheen
  var sh = shadowWorld(P, Ng, PD.info.w);
  if (!rival) { sh *= shadowPilot(P, Ng); }
  let sunC = F.sunE.rgb * sh;
  let nl = dot(N, L);
  let nlSat = wcSat(nl);
  let nv = max(dot(N, V), 0.02);
  let H = normalize(V + L);
  let nh = wcSat(dot(N, H));
  var specS = sunSpec(N, V, L, m.f0, m.rough);
  if (m.aniso > 0.0) {
    specS = mix(specS, wcAnisoSpec(N, m.T, V, L, m.f0, m.rough, 0.7), m.aniso * 0.6);
  }
  // Matte woven ripstop cloth (m.coat == 0) has NO smooth-plastic grazing mirror Fresnel peak when flying into the sun;
  // clamp cloth specular strictly to subtle yarn sheen while keeping full mirror specular on coated carbon helmet/visor!
  let clothSpec = min(specS * 0.045, vec3f(0.014));
  specS = mix(clothSpec, specS, m.coat);
  let sheenS = min(m.sheen * wcCharlie(m.rough, nh) * wcAshikhmin(nlSat, nv) * nlSat, m.sheen * 0.85);
  let wrapCloth = select(nlSat, pow(wcSat((nl + 0.08) / 1.08), 1.35) * 1.06, part <= 2u || part == 7u);
  var direct = sunC * (m.alb * WC_INV_PI * wrapCloth + specS + sheenS);

  // Backlit ripstop membrane translucency when wings spread against low sun
  if (wcLuma(m.trans) > 0.001) {
    let back = wcSat(-nl * 0.85 + 0.15);
    let glow = pow(wcSat(dot(-V, L)), 5.0);
    direct += sunC * m.trans * WC_INV_PI * (0.42 * back + 1.85 * glow);
  }

  // True 2-pixel silhouette rim fuzz ONLY on high-curvature limb/wing edges (NEVER across flat prone dorsal back!)
  let bk = pow(wcSat(0.5 - 0.5 * dot(V, L)), 2.0);
  let gv = dot(Ng, V);
  let gg = vec2f(dpdx(gv), dpdy(gv));
  if (m.fuzz > 0.01 && bk * sh > 0.002) {
    let gl = max(length(gg), 1e-4);
    let ol = 0.5 * abs(gv) / gl;
    // Require high screen-space normal gradient gl > 0.065 so flat horizontal back/legs (gl < 0.03) get ZERO washout!
    let along = smoothstep(0.065, 0.160, gl);
    let pxW = max(dist * F.camRight.w, 1e-5);
    let lw = clamp(0.0024 / pxW, 0.9, 1.8);
    let ln = ol / lw;
    let outlineFire = exp(-ln * ln * 1.6) * along;
    let fireTint = mix(vec3f(0.95, 0.76, 0.54), vec3f(1.45, 0.48, 0.16), smoothstep(0.08, 0.35, m.alb.r - m.alb.b));
    direct += fireTint * sunC * (outlineFire * 0.14) * smoothstep(-0.45, 0.15, nl) * bk * bk * m.fuzz;
  }

  // Dual-layer clearcoat (carbon helmet & dark-iridium visor)
  let coatF = fres(select(vec3f(0.045), m.f0, part == 4u), max(dot(Ng, V), 1e-4)) * m.coat;
  direct = direct * (vec3f(1.0) - coatF) + sunC * sunSpec(Ng, V, L, select(vec3f(0.045), m.f0, part == 4u), select(0.04, 0.025, part == 4u)) * m.coat;

  // ---- Soft light: probes + capsule occlusion + Jimenez multiBounceAO + backlit separation
  var occ = vec2f(1.0);
  if (!rival) { occ = capsuleOcc(P, Ng, 0u); }
  let ao = (1.0 - 0.58 * wcSat(i.misc.y * 2.0)) * m.cavity * occ.x;
  var amb = liftShade(softLight(rival, P, N), N, m.alb);
  let key = F.keyLight[select(0u, 1u, rival)];
  let keyD = normalize(key.xyz + vec3f(0.0, 0.0, 1e-5));
  let keyL = softLight(rival, P, keyD) * key.w * occ.y;
  // Against the low sun, keep dark charcoal fabric dimensional with subtle cool back-sky fill + warm canyon rim wrap
  let ag = pow(wcSat(dot(-V, L) * 1.15), 2.0);
  if (part <= 2u || part == 6u) {
    let upS = softLight(rival, P, vec3f(0.0, 0.0, 1.0));
    let uL = max(wcLuma(upS), 1e-4);
    let shDot = dot(normalize(L.xy + vec2f(1e-4, 0.0)), N.xy);
    amb = mix(amb, vec3f(wcLuma(amb)) * vec3f(0.90, 1.0, 1.18), ag * 0.55 * wcSat(-shDot * 1.3 + 0.1));
    let glWrap = wcSat(shDot * 0.62 + 0.55);
    amb += upS * vec3f(1.25, 0.96, 0.66) * 0.55 * ag * glWrap * glWrap * (0.75 - 0.25 * N.z) * (0.35 + 0.65 * ao);
    amb *= 1.0 + 0.32 * ag / (1.0 + 4.0 * wcLuma(amb) / uL);
  }
  var ambD = m.alb * (amb * multiBounceAO(ao, m.alb) + keyL * wcSat(dot(N, keyD)) * 0.58 * ao);
  ambD += m.trans * softLight(rival, P, -N) * 0.38 * ao;

  let R = reflect(-V, N);
  let envP = softLight(rival, P, R);
  let gloss = 1.0 - smoothstep(0.15, 0.55, m.rough);
  let specOcc = wcSat(ao * 1.2) * mix(1.0, occ.y, 0.5);
  let clothEnvBRDF = min(envBRDF(m.f0, m.rough, nv), vec3f(0.042));
  let surfBRDF = mix(clothEnvBRDF, envBRDF(m.f0, m.rough, nv), m.coat);
  var envC = mix(envP, wcCanyonEnv(R, m.rough, P), gloss) * surfBRDF * specOcc * mix(0.35, 1.0, m.coat)
           + m.sheen * envP * (0.18 + 0.28 * pow(1.0 - nv, 3.0)) * ao;
  if (m.coat > 0.0) {
    let Rc = reflect(-V, Ng);
    let nvc = max(dot(Ng, V), 1e-4);
    let visRough = select(0.035, 0.015, part == 4u);
    let coatEnv = mix(wcCanyonEnv(Rc, visRough, P), envR(Rc, visRough), select(0.25, 0.55, part == 4u));
    envC = envC * (vec3f(1.0) - coatF) + coatEnv * coatF * specOcc;
    ambD *= vec3f(1.0) - coatF;
  }

  let c = direct + ambD + envC;
  let ambShare = wcSat(wcLuma(ambD + envC) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(fjordFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), PILOT_VEL_TAG, ambShare);
  return o;
}
