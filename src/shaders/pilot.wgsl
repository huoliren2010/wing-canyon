// =============================================================================
// Wing Canyon — pilot.wgsl   [owner: feat/render-shaders]   (common.wgsl prepended)
// Player pilot (PD.info.x = 0) and rival Soren (PD.info.x = 1, ember-red /
// charcoal expedition suit). Vertex buffers come straight from skin.wgsl:
//   slot 0 posOut (local pos, soil)   slot 1 nrmOut (local normal, concavity)
//   slot 2 prtOut (prev local pos, partId)   slot 3 rest (bind pos, partId)
// Entry points: vsPilotShadow (shPilot depth), vsPilot + fsPilot (HDR + velocity,
// vel.z = 0.985 VEL_TAG.PILOT so camera motion blur keeps the pilot sharp).
// Parts: 0 suit body, 1 arm wing, 2 leg wing, 3 carbon helmet, 4 smoked visor,
//        5 gloves/boots, 6 harness/container, 7 canopy (hidden at deploy <= 0.001)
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
};

// ripstop grid (period = 1/freq m): (tangent slope, bitangent slope, thread mask)
fn wcRip(uv: vec2f, freq: f32, foot: f32) -> vec3f {
  let g = uv * freq;
  let f = abs(fract(g) - vec2f(0.5)) * 2.0;
  let fade = 1.0 - smoothstep(0.25 / freq, 0.9 / freq, foot);
  let lx = smoothstep(0.80, 0.97, f.x);
  let ly = smoothstep(0.80, 0.97, f.y);
  let sx = sign(fract(g.x) - 0.5);
  let sy = sign(fract(g.y) - 0.5);
  return vec3f(sx * lx * 0.22 * fade, sy * ly * 0.22 * fade, max(lx, ly) * fade);
}
// wing cells: x bulge slope, y double-stitch seam mask, z cell index, w rib valley
fn wcCells(span: f32, pitch: f32, chord: f32, foot: f32) -> vec4f {
  let c = span / pitch;
  let fc = fract(c);
  let slope = cos(fc * WC_PI);
  let d = min(fc, 1.0 - fc) * pitch;
  let w = 0.0007;
  let st1 = 1.0 - smoothstep(w * 0.5, w, abs(d - 0.003));
  let st2 = 1.0 - smoothstep(w * 0.5, w, abs(d - 0.0065));
  let dash = step(fract(chord * 260.0), 0.62);
  let seamFade = 1.0 - smoothstep(0.0012, 0.004, foot);
  let valley = 1.0 - smoothstep(0.0, 0.012, d);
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
  let V = normalize(F.camPos.xyz - P);
  let L = F.sunDir.xyz;
  var Ng = normalize(i.N);
  let membrane = part == 1u || part == 2u || part == 7u;
  if (membrane && dot(Ng, V) < 0.0) { Ng = -Ng; }
  let Tg = normalize(i.T - Ng * dot(i.T, Ng) + vec3f(1e-5, 0.0, 0.0));
  let Bg = cross(Ng, Tg);
  let topSide = i.misc.z >= 0.0;
  let infl = select(F.flight.w, PD.tint.x, PD.tint.x >= 0.0 && rival);

  // palettes (player: cobalt / graphite / signal orange; rival: ember red / charcoal)
  let cBody = select(vec3f(0.040, 0.046, 0.058), vec3f(0.030, 0.029, 0.031), rival);
  let cWing = select(vec3f(0.030, 0.105, 0.340), vec3f(0.600, 0.060, 0.022), rival);
  let cAccent = select(vec3f(0.880, 0.300, 0.035), vec3f(0.028, 0.028, 0.030), rival);
  let cTrim = select(vec3f(0.74, 0.72, 0.66), vec3f(0.66, 0.66, 0.64), rival);

  var m: PMat;
  m.alb = cBody;
  m.rough = 0.6;
  m.f0 = vec3f(0.04);
  m.coat = 0.0;
  m.N = Ng;
  m.aniso = 0.0;
  m.sheen = vec3f(0.0);
  m.fuzz = 0.0;
  m.trans = vec3f(0.0);
  m.cavity = 1.0;
  m.T = Tg;

  if (part == 1u || part == 2u) {
    // ---- ripstop wing cells
    let pitch = select(0.105, 0.09, part == 2u);
    let cell = wcCells(abs(q.x), pitch, q.y, foot);
    let sgn = select(-1.0, 1.0, q.x >= 0.0);
    var n = normalize(Ng + Tg * (cell.x * 0.32 * infl * sgn));
    let rip = wcRip(q.xy, 200.0, foot);
    n = normalize(n + Tg * rip.x + Bg * rip.y);
    let idx = u32(abs(cell.z));
    var base = cWing;
    if (idx % 5u == 3u) { base = cAccent; }
    if (rival && idx % 7u == 2u) { base = cTrim * 0.8; }
    if (!topSide) { base = mix(base, cBody, 0.55); }
    base = base * (1.0 - 0.10 * rip.z) * (1.0 - 0.35 * cell.w * infl);
    m.alb = mix(base, vec3f(0.55, 0.55, 0.52), cell.y * 0.7);
    m.rough = 0.46 + 0.1 * rip.z;
    m.sheen = mix(base, vec3f(1.0), 0.35) * 0.55;
    m.aniso = 0.6;
    m.trans = pow(max(base, vec3f(0.0)), vec3f(0.55)) * 0.65;
    m.fuzz = 1.0;
    m.cavity = 1.0 - 0.45 * cell.w * infl;
    // air-inlet lips: concave folds darken, convex lips catch light
    m.cavity *= 1.0 - 0.5 * smoothstep(0.15, 0.6, i.misc.y);
    m.alb *= 1.0 + 0.25 * smoothstep(0.2, 0.6, -i.misc.y);
    m.N = n;
  } else if (part == 0u) {
    // ---- suit body: cordura-like weave, panel seams, reflective trim
    let rip = wcRip(q.xy + vec2f(q.z * 0.5, 0.0), 320.0, foot);
    let seamD = abs(abs(q.x) - 0.11);
    let seam = 1.0 - smoothstep(0.0, 0.004, seamD);
    let trim = step(abs(abs(q.x) - 0.14), 0.008) * step(-0.05, q.y) * step(q.y, 0.55);
    m.alb = mix(cBody * (1.0 - 0.08 * rip.z), cTrim, trim) * (1.0 - 0.3 * seam);
    m.rough = mix(0.64, 0.35, trim);
    m.sheen = vec3f(0.12) + cBody;
    m.fuzz = 0.6;
    m.N = normalize(Ng + Tg * rip.x + Bg * rip.y - Tg * seam * 0.2 * sign(q.x));
  } else if (part == 3u) {
    // ---- carbon full-face helmet: 2x2 twill under a clearcoat
    let hp = q * 330.0;
    let tw = fract((floor(hp.x + hp.z) + floor(hp.y)) * 0.25);
    let dirA = tw < 0.5;
    let fadeTw = 1.0 - smoothstep(0.0015, 0.006, foot);
    m.alb = vec3f(0.018, 0.019, 0.021) * (1.0 + 0.35 * select(0.0, 1.0, dirA) * fadeTw);
    m.rough = 0.3;
    m.aniso = 0.75 * fadeTw;
    m.T = select(Tg, Bg, dirA);
    m.coat = 1.0;
    m.f0 = vec3f(0.045);
    if (rival) { m.alb = mix(m.alb, vec3f(0.5, 0.05, 0.02), step(0.04, q.z - 0.06)); }
  } else if (part == 4u) {
    // ---- smoked visor: tinted polycarbonate, gasket, micro-scratches
    let scr = smoothstep(0.82, 0.98, wcVn2(vec2f(q.x * 2600.0 + q.z * 900.0, q.y * 40.0))) * (1.0 - smoothstep(0.002, 0.01, foot));
    let gasket = smoothstep(0.25, 0.6, i.misc.y);
    m.alb = mix(vec3f(0.006, 0.006, 0.007), vec3f(0.012), gasket);
    m.f0 = mix(vec3f(0.07, 0.066, 0.06), vec3f(0.04), gasket);
    m.rough = mix(0.035 + 0.12 * scr, 0.7, gasket);
    m.coat = 1.0 - gasket;
  } else if (part == 5u) {
    // ---- gloves / boots: leather and rubber grip
    let grip = wcVn2(q.xy * 900.0) * (1.0 - smoothstep(0.001, 0.004, foot));
    m.alb = vec3f(0.028, 0.027, 0.026) * (0.9 + 0.2 * grip);
    m.rough = 0.55 + 0.2 * grip;
    m.sheen = vec3f(0.06);
  } else if (part == 6u) {
    // ---- harness / container: cordura + grosgrain webbing
    let strap = step(abs(fract(q.x * 7.0 + 0.5) - 0.5), 0.18);
    let gros = (0.5 + 0.5 * sin(q.y * 2500.0)) * (1.0 - smoothstep(0.0008, 0.003, foot));
    let web = select(vec3f(0.05, 0.05, 0.056), vec3f(0.09, 0.025, 0.012), rival);
    m.alb = mix(vec3f(0.035, 0.036, 0.04), web, strap);
    m.rough = mix(0.72, 0.5 + 0.1 * gros, strap);
    m.sheen = vec3f(0.05);
  } else {
    // ---- deployed canopy: zero-p ripstop cells, strongly backlit
    let cell = wcCells(q.x + 8.0, 0.48, q.y, foot);
    let idx = u32(abs(cell.z));
    let ca = select(vec3f(0.92, 0.36, 0.04), vec3f(0.62, 0.05, 0.03), rival);
    let cb = select(vec3f(0.82, 0.82, 0.78), vec3f(0.035, 0.035, 0.04), rival);
    let base = select(cb, ca, idx % 2u == 0u);
    let rip = wcRip(q.xy, 160.0, foot);
    let dep = smoothstep(0.3, 1.0, wcCanopyFrac());
    m.N = normalize(Ng + Tg * (cell.x * 0.35 * dep) + Tg * rip.x + Bg * rip.y);
    m.alb = mix(base * (1.0 - 0.08 * rip.z), vec3f(0.55), cell.y * 0.6);
    m.rough = 0.5;
    m.sheen = base * 0.4;
    m.trans = pow(max(base, vec3f(0.0)), vec3f(0.5)) * 0.85;
    m.fuzz = 0.5;
    m.cavity = 1.0 - 0.3 * cell.w;
  }

  // ---- crash dirt / snow scuff streaks
  let soilAmt = select(F.sunE.w, PD.info.z, rival);
  if (soilAmt > 0.01) {
    let streak = smoothstep(0.45, 0.8, wcVn2(vec2f(q.x * 9.0, q.y * 2.2)) * 0.7 + wcVn2(q.xy * 41.0) * 0.4);
    let amt = wcSat(i.misc.x * 1.5 + soilAmt * 0.25) * streak * soilAmt;
    let snowy = smoothstep(1050.0, 1200.0, P.z);
    let dirt = mix(vec3f(0.15, 0.115, 0.08), vec3f(0.72, 0.74, 0.78), snowy);
    m.alb = mix(m.alb, dirt, amt);
    m.rough = mix(m.rough, 0.92, amt);
    m.sheen *= 1.0 - amt;
    m.coat *= 1.0 - 0.8 * amt;
    m.trans *= 1.0 - amt;
  }

  // ---- direct sun
  var sh = shadowWorld(P, Ng, PD.info.w);
  if (!rival) { sh *= shadowPilot(P, Ng); }
  let sunC = F.sunE.rgb * sh;
  let N = m.N;
  let nl = wcSat(dot(N, L));
  let nv = max(dot(N, V), 1e-4);
  let H = normalize(V + L);
  let nh = wcSat(dot(N, H));
  var specS = sunSpec(N, V, L, m.f0, m.rough);
  if (m.aniso > 0.0) {
    specS = mix(specS, wcAnisoSpec(N, m.T, V, L, m.f0, m.rough, 0.7), m.aniso * 0.6);
  }
  let sheenS = m.sheen * wcCharlie(m.rough, nh) * wcAshikhmin(nl, nv) * nl;
  var direct = sunC * (m.alb * WC_INV_PI * nl + specS + sheenS);
  // backlit membrane translucency (low sun through single-layer cells)
  let back = wcSat(dot(-N, L));
  let glow = pow(wcSat(dot(-V, L)), 5.0);
  direct += sunC * m.trans * WC_INV_PI * back * (0.45 + 1.6 * glow);
  // 3 mm grazing fabric fuzz rim
  let rim = pow(1.0 - nv, 4.0);
  let backV = wcSat(dot(-V, L) * 0.5 + 0.5);
  direct += sunC * rim * backV * backV * mix(m.alb, vec3f(1.0), 0.5) * 0.09 * m.fuzz;
  // dual-layer clearcoat
  let coatF = fres(vec3f(0.04), max(dot(Ng, V), 1e-4)).x * m.coat;
  direct = direct * (1.0 - coatF) + sunC * sunSpec(Ng, V, L, vec3f(0.04), 0.035) * m.coat;

  // ---- soft light: probes + capsule occlusion + concavity AO
  var occ = vec2f(1.0);
  if (!rival) { occ = capsuleOcc(P, Ng, 0u); }
  let ao = (1.0 - 0.6 * wcSat(i.misc.y * 2.0)) * m.cavity * occ.x;
  let amb = liftShade(softLight(rival, P, N), N, m.alb);
  let key = F.keyLight[select(0u, 1u, rival)];
  let keyD = normalize(key.xyz + vec3f(0.0, 0.0, 1e-5));
  let keyL = softLight(rival, P, keyD) * key.w * occ.y;
  var ambD = m.alb * (amb * multiBounceAO(ao, m.alb) + keyL * wcSat(dot(N, keyD)) * 0.6 * ao);
  ambD += m.trans * softLight(rival, P, -N) * 0.35 * ao;
  let R = reflect(-V, N);
  let envP = softLight(rival, P, R);
  let gloss = 1.0 - smoothstep(0.15, 0.55, m.rough);
  var envC = vec3f(0.0);
  let specOcc = wcSat(ao * 1.2) * mix(1.0, occ.y, 0.5);
  if (gloss > 0.0) {
    envC = mix(envP, wcCanyonEnv(R, m.rough, P), gloss);
  } else {
    envC = envP;
  }
  envC = envC * envBRDF(m.f0, m.rough, nv) * specOcc + m.sheen * envP * 0.25 * ao;
  if (m.coat > 0.0) {
    let Rc = reflect(-V, Ng);
    let nvc = max(dot(Ng, V), 1e-4);
    envC = envC * (1.0 - coatF) + wcCanyonEnv(Rc, 0.03, P) * envBRDF(vec3f(0.04), 0.03, nvc) * m.coat * specOcc;
    ambD *= 1.0 - coatF;
  }

  let c = direct + ambD + envC;
  let ambShare = wcSat(wcLuma(ambD + envC) / max(wcLuma(c), 1e-5));
  var o: FO;
  o.color = vec4f(fjordFog(c, P), 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), PILOT_VEL_TAG, ambShare);
  return o;
}
