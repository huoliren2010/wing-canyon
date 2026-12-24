// =============================================================================
// Wing Canyon — world.wgsl   [owner: feat/render-shaders]   (common.wgsl prepended)
// Entry points
//   shadows : vsWorldNear, vsWorldWide              (depth only, 14-float stride)
//   scene   : vsWorld + fsTerrain                   (granite / scree / heather / snow)
//             vsSea + fsSea                         (procedural Z = 0 fjord plane)
//             vsWaterfall + fsWaterfall             (alpha-blended curtains, F.waterfalls)
//             vsBird + fsBird                       (instanced 13-tri sea eagles / gulls)
//             vsSky + fsSky                         (full-screen sky at reverse-Z far)
// Vertex (56 B): p.xyz | n.xyz | matUV = (matId, u, v, wetness) |
//                lightVis = (farSunVis, skyVis, cavity, wallFactor)
// matId: 0 granite, 1 scree/talus, 2 tundra/heather, 3 snow, 4 sea (discarded:
// the analytic sea plane renders it).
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

// ------------------------------------------------------------------ shadows
@vertex
fn vsWorldNear(v: WIn) -> @builtin(position) vec4f {
  return F.sunNearVP * vec4f(v.p, 1.0);
}
@vertex
fn vsWorldWide(v: WIn) -> @builtin(position) vec4f {
  return F.sunWideVP * vec4f(v.p, 1.0);
}

// ------------------------------------------------------------------ terrain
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

// triplanar albedo + whiteout-blended normals with explicit gradients
fn wcTri(layer: i32, P: vec3f, Ng: vec3f, b: vec3f, sc: f32, dPx: vec3f, dPy: vec3f) -> WcLayer {
  var alb = vec4f(0.0);
  var n = vec3f(0.0);
  if (b.x > 0.0) {
    let uv = P.zy * sc;
    alb += textureSampleGrad(tGround, sW, uv, layer, dPx.zy * sc, dPy.zy * sc) * b.x;
    let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.zy * sc, dPy.zy * sc).xyz * 2.0 - 1.0;
    n += vec3f(t.xy + Ng.zy, abs(t.z) * Ng.x).zyx * b.x;
  }
  if (b.y > 0.0) {
    let uv = P.xz * sc;
    alb += textureSampleGrad(tGround, sW, uv, layer, dPx.xz * sc, dPy.xz * sc) * b.y;
    let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.xz * sc, dPy.xz * sc).xyz * 2.0 - 1.0;
    n += vec3f(t.xy + Ng.xz, abs(t.z) * Ng.y).xzy * b.y;
  }
  if (b.z > 0.0) {
    let uv = P.xy * sc;
    alb += textureSampleGrad(tGround, sW, uv, layer, dPx.xy * sc, dPy.xy * sc) * b.z;
    let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.xy * sc, dPy.xy * sc).xyz * 2.0 - 1.0;
    n += vec3f(t.xy + Ng.xy, abs(t.z) * Ng.z) * b.z;
  }
  var o: WcLayer;
  o.alb = alb;
  o.nrm = normalize(n + Ng * 1e-4);
  return o;
}
// top-down planar sample (gentle ground: heather / snow)
fn wcTop(layer: i32, P: vec3f, Ng: vec3f, sc: f32, dPx: vec3f, dPy: vec3f) -> WcLayer {
  let uv = P.xy * sc;
  var o: WcLayer;
  o.alb = textureSampleGrad(tGround, sW, uv, layer, dPx.xy * sc, dPy.xy * sc);
  let t = textureSampleGrad(tGroundN, sW, uv, layer, dPx.xy * sc, dPy.xy * sc).xyz * 2.0 - 1.0;
  o.nrm = normalize(vec3f(t.xy + Ng.xy, abs(t.z) * Ng.z) + Ng * 1e-4);
  return o;
}

// Close-up micro granite: ~1 cm mineral grains (biotite / quartz / feldspar)
// + cm-scale fracture relief. Returns (normal delta xyz, albedo multiplier).
fn grit(P: vec3f, N: vec3f, dist: f32, foot: f32) -> vec4f {
  let fade = 1.0 - smoothstep(40.0, 85.0, dist);
  if (fade <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let q = P - floor(P / 256.0) * 256.0;
  let h = wcHash33(floor(q * 95.0));
  let grainVis = fade * (1.0 - smoothstep(0.006, 0.03, foot));
  var a = 1.0;
  if (h.x < 0.2) {
    a = 0.48;
  } else if (h.x > 0.84) {
    a = 1.4;
  } else if (h.x > 0.66) {
    a = 1.12;
  }
  let s1 = 9.0;
  let s2 = 37.0;
  let e = 0.004;
  let ex = vec3f(e, 0.0, 0.0);
  let ey = vec3f(0.0, e, 0.0);
  let ez = vec3f(0.0, 0.0, e);
  let f0 = wcVn3(q * s1) + 0.45 * wcVn3(q * s2);
  let fx = wcVn3((q + ex) * s1) + 0.45 * wcVn3((q + ex) * s2);
  let fy = wcVn3((q + ey) * s1) + 0.45 * wcVn3((q + ey) * s2);
  let fz = wcVn3((q + ez) * s1) + 0.45 * wcVn3((q + ez) * s2);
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

  // ---- material weights: baked matId refined by slope / altitude / noise
  var w = vec4f(wcSat(1.0 - abs(matId)), wcSat(1.0 - abs(matId - 1.0)), wcSat(1.0 - abs(matId - 2.0)), wcSat(1.0 - abs(matId - 3.0)));
  let cliff = smoothstep(0.46, 0.66, slope + (nMacro - 0.5) * 0.3);
  w.x = max(w.x, cliff);
  w.y = w.y * (1.0 - cliff * 0.7);
  w.z = w.z * (1.0 - cliff);
  let snowLine = smoothstep(1040.0, 1210.0, P.z + (nMacro - 0.5) * 140.0);
  let ledge = 1.0 - smoothstep(0.35, 0.62, slope);
  w.w = max(w.w * ledge, snowLine * ledge * smoothstep(0.35, 0.6, nMeso + 0.25));
  w = w / max(w.x + w.y + w.z + w.w, 1e-4);

  var b = pow(abs(Ng), vec3f(4.0));
  b = b / max(b.x + b.y + b.z, 1e-5);
  b = select(b, vec3f(0.0), b < vec3f(0.03));
  b = b / max(b.x + b.y + b.z, 1e-5);

  var alb = vec3f(0.0);
  var Nm = vec3f(0.0);
  var rough = 0.0;
  // granite strata with lichen + iron-oxide streaks
  if (w.x > 0.01) {
    let g0 = wcTri(0, P, Ng, b, 1.0 / 7.5, dPx, dPy);
    let g1 = wcTri(1, P, Ng, b, 1.0 / 2.2, dPx, dPy);
    let crack = smoothstep(0.35, 0.7, nMeso);
    var ga = mix(g0.alb.rgb, g0.alb.rgb * g1.alb.rgb * 2.0, 0.55 + 0.3 * crack);
    let gn = normalize(g0.nrm + g1.nrm);
    let tw = vec2f(-Ng.y, Ng.x) + vec2f(1e-4, 0.0);
    let along = dot(P.xy, normalize(tw));
    let band = wcVn2(vec2f(P.z * 0.11 + nMacro * 3.0, along * 0.004));
    ga *= mix(vec3f(0.80, 0.79, 0.77), vec3f(1.12, 1.06, 0.98), band);
    let iron = smoothstep(0.55, 0.85, wcVn2(vec2f(along * 0.45, P.z * 0.018))) * smoothstep(0.3, 0.9, slope);
    ga = mix(ga, ga * vec3f(1.35, 0.78, 0.48), iron * 0.55);
    let lichen = smoothstep(0.58, 0.8, wcFb2(P.xy * 0.35 + vec2f(P.z * 0.21))) * wcSat(Ng.z * 1.6 + 0.4) * (1.0 - wet);
    ga = mix(ga, mix(vec3f(0.42, 0.42, 0.30), vec3f(0.55, 0.50, 0.22), nMeso), lichen * 0.6);
    alb += ga * w.x;
    Nm += gn * w.x;
    rough += mix(0.80, 0.64, crack) * w.x;
  }
  // talus scree boulders
  if (w.y > 0.01) {
    let s0 = wcTri(2, P, Ng, b, 1.0 / 3.0, dPx, dPy);
    let hb = wcHash31(floor(P * 0.7));
    alb += s0.alb.rgb * mix(0.72, 1.18, hb) * vec3f(1.0, 0.98, 0.95) * w.y;
    Nm += s0.nrm * w.y;
    rough += 0.82 * w.y;
  }
  // alpine heather / dry grass tufts
  if (w.z > 0.01) {
    let m0 = wcTop(3, P, Ng, 1.0 / 2.6, dPx, dPy);
    let tint = mix(vec3f(0.62, 0.50, 0.40), vec3f(1.05, 0.92, 0.58), smoothstep(0.3, 0.7, nMeso));
    let tuft = wcVn2(P.xy * 3.7);
    alb += m0.alb.rgb * tint * mix(0.8, 1.15, tuft) * w.z;
    Nm += normalize(m0.nrm + vec3f((tuft - 0.5) * 0.3, (wcVn2(P.yx * 3.1) - 0.5) * 0.3, 0.0)) * w.z;
    rough += 0.9 * w.z;
  }
  // wind-scoured snow with sastrugi ripples
  if (w.w > 0.01) {
    let sn = wcTop(4, P, Ng, 1.0 / 4.0, dPx, dPy);
    let wd = normalize(vec2f(0.32, 0.95));
    let rip = sin(dot(P.xy, wd) * 3.1 + wcVn2(P.xy * 0.6) * 4.0);
    alb += sn.alb.rgb * vec3f(0.97, 0.98, 1.0) * w.w;
    Nm += normalize(sn.nrm + vec3f(wd * rip * 0.1, 0.0)) * w.w;
    rough += 0.55 * w.w;
  }
  Nm = normalize(Nm + Ng * 1e-3);
  alb *= mix(0.84, 1.1, wcFb2(P.xy * 0.0042));

  // ---- close-up micro granite (within 85 m)
  let rockW = w.x + w.y;
  if (dist < 85.0 && rockW > 0.05) {
    let g = grit(P, Ng, dist, foot);
    Nm = normalize(Nm + g.xyz * rockW);
    alb *= mix(1.0, g.w, rockW);
  }

  // ---- waterfall spray apron: dark, glossy, rivulets
  if (wet > 0.001) {
    let riv = smoothstep(0.55, 0.9, wcVn2(vec2f(P.x * 1.7 + P.y * 1.3, P.z * 0.35 + F.time.x * 2.2)));
    alb = alb * mix(1.0, 0.42, wet);
    rough = mix(rough, 0.18, wet);
    rough = mix(rough, 0.06, wet * riv);
    Nm = normalize(mix(Nm, Ng, wet * 0.6));
  }

  // ---- lighting
  let L = F.sunDir.xyz;
  let sh = shadowWorld(P, Ng, i.lv.x) * wcPilotCast(P);
  var occ = vec2f(1.0);
  if (distance(P, F.pilotMat[3].xyz) < 9.0) { occ = capsuleOcc(P, Nm, 0u); }
  let nv = max(dot(Nm, V), 1e-4);
  let nl = wcSat(dot(Nm, L));
  let f0 = mix(vec3f(0.035), vec3f(0.02), wet);
  let sunC = F.sunE.rgb * sh;
  // rough-granite back-scatter keeps low-sun faces from going flat (Oren-Nayar-ish)
  let flatK = 1.0 + 0.25 * (1.0 - wet) * wcSat(dot(V, L)) * (1.0 - nl);
  let direct = sunC * (alb * WC_INV_PI * nl * flatK + sunSpec(Nm, V, L, f0, rough));
  let skyVis = wcSat(i.lv.y);
  let cav = mix(1.0, wcSat(i.lv.z), 0.7) * occ.x;
  let amb = liftShade(envR(Nm, 0.92) * skyVis, Nm, alb);
  let ambD = alb * amb * multiBounceAO(cav, alb);
  let R = reflect(-V, Nm);
  let ao = skyVis * cav;
  let specOcc = wcSat(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao);
  let env = wcCanyonEnv(R, rough, P) * envBRDF(f0, rough, nv) * specOcc;
  var c = direct + ambD + env;

  // snow sparkle: sparse grain glints toward the sun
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

// ---------------------------------------------------------------------- sea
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
  var s = 3320.0;
  var o = -74.0;
  var r = 28.0;
  var h = 92.0;
  if (k == 1u) {
    s = 3580.0; o = 92.0; r = 35.0; h = 118.0;
  } else if (k == 2u) {
    s = 3860.0; o = -115.0; r = 44.0; h = 134.0;
  } else if (k == 3u) {
    s = 4060.0; o = 68.0; r = 22.0; h = 64.0;
  }
  return vec4f(wcSpineX(s) + o, s, r, h);
}
// ray vs tapered vertical stack cylinder -> occlusion 0..1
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

  // 3-octave scrolling wave spectrum (tGroundN layer 6: rg slope, b height)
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
  // distance-adaptive octave fade (footprint vs wavelength)
  let f0 = 1.0 - smoothstep(42.0 * 0.06, 42.0 * 0.5, foot);
  let f1 = 1.0 - smoothstep(13.0 * 0.06, 13.0 * 0.5, foot);
  let f2 = 1.0 - smoothstep(3.7 * 0.06, 3.7 * 0.5, foot);
  let calm = mix(0.55, 1.25, gust);
  let a0 = 0.28 * calm;
  let a1 = 0.20 * calm;
  let a2 = 0.12 * calm;
  let sl0 = (w0.xy * 2.0 - 1.0) * a0;
  let sl1 = transpose(r1) * ((w1.xy * 2.0 - 1.0) * a1);
  let sl2 = (w2.xy * 2.0 - 1.0) * a2;
  // analytic cross-swell sets rolling in from the open sea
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
  let height = A1 * sin(ph1) + A2 * sin(ph2) + (w0.z - 0.5) * 0.9 * calm + (w1.z - 0.5) * 0.5 * calm;
  // filtered (lost) slope variance -> roughness
  let lostVar = ((1.0 - f0) * a0 * a0 + (1.0 - f1) * a1 * a1 + (1.0 - f2) * a2 * a2) * 0.33;
  let rough = clamp(sqrt(0.045 * 0.045 + 2.0 * lostVar), 0.04, 0.5);
  let N = normalize(vec3f(-slope, 1.0));

  // wind-gust whitecaps + shoreline surf
  let crest = smoothstep(0.55, 1.05, height / max(0.9 * calm + A1, 0.1) + 0.35 * (w2.z - 0.5));
  var foam = crest * smoothstep(0.25, 0.85, gust) * (0.55 + 0.45 * wcVn2(P.xy * 0.9 + vec2f(t * 0.3)));
  let su = wcTrackSU(P);
  let dShore = wcHalfWidth(su.x) * 0.88 - abs(su.y);
  var surf = exp(-max(dShore, 0.0) / 7.0) * (0.55 + 0.45 * sin(dShore * 0.75 - t * 1.7));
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
  let skyA = wcSkyAmb();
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

// ---------------------------------------------------------------- waterfalls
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
  // launch outward from the wall toward the canyon centre, then fall
  let sTop = top.y;
  var outward = vec2f(wcSpineX(sTop) - top.x, 0.0);
  outward = select(vec2f(1.0, 0.0), normalize(outward), abs(outward.x) > 1e-3);
  let across = vec2f(-outward.y, outward.x);
  let v = uv.y;
  let width = top.w * (0.7 + 0.9 * v);
  let ctr = mix(top.xyz, bot.xyz, v) + vec3f(outward * top.w * 0.6 * sqrt(v), 0.0);
  let P = ctr + vec3f(across * (uv.x - 0.5) * 2.0 * width, 0.0);
  o.pos = F.vp * vec4f(P, 1.0);
  o.P = P;
  o.uv = uv;
  o.flow = max(bot.w, 0.05);
  return o;
}

// spectral hue for the mist-bow (x: 0 = inner violet .. 1 = outer red)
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
  let fall = sqrt(v) * 9.0 - t * 1.4 * i.flow;
  let s1 = wcVn2(vec2f(x * 34.0, fall * 6.0));
  let s2 = wcVn2(vec2f(x * 90.0 + 7.0, fall * 15.0));
  let edge = smoothstep(0.0, 0.18, x) * (1.0 - smoothstep(0.82, 1.0, x));
  let curtain = wcSat((s1 * 0.65 + s2 * 0.45 - 0.35) * 1.8) * edge * (1.0 - 0.5 * smoothstep(0.85, 1.0, v));
  let mistN = wcVn2(vec2f(x * 5.0 + t * 0.3, v * 6.0 - t * 0.8));
  let mist = smoothstep(0.55, 1.0, v) * (0.35 + 0.4 * mistN) * smoothstep(0.0, 0.35, x) * (1.0 - smoothstep(0.65, 1.0, x));
  let alpha = wcSat(curtain * 0.85 + mist * 0.6) * smoothstep(0.0, 0.03, v);
  let V = normalize(F.camPos.xyz - P);
  let L = F.sunDir.xyz;
  let mu = dot(-V, L);
  let sh = shadowWorld(P, V, 1.0);
  var col = (F.sunE.rgb * sh * (0.12 + 1.6 * wcHG(mu, 0.6)) + wcSkyAmb() * 0.9) * vec3f(0.92, 0.95, 1.0) * 0.8;
  // primary rainbow at ~42 deg from the antisolar point
  let ang = acos(clamp(dot(-V, -L), -1.0, 1.0));
  let bow = exp(-pow((ang - 0.7330) / 0.016, 2.0));
  col += F.sunE.rgb * sh * mist * bow * wcSpectrum(wcSat((ang - 0.7068) / 0.0524)) * 0.08;
  var o: FO;
  o.color = vec4f(fjordFog(col, P) * alpha, alpha);
  o.vel = vec4f(0.0, 0.0, VEL_SPRAY_TAG, 0.0);
  return o;
}
const VEL_SPRAY_TAG: f32 = 0.970;

// -------------------------------------------------------------------- birds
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
  0u, 2u, 1u, 0u, 1u, 3u,          // head
  1u, 2u, 5u, 1u, 5u, 3u,          // back
  2u, 4u, 5u, 3u, 5u, 4u,          // belly
  5u, 6u, 7u,                      // tail fan
  2u, 8u, 12u, 2u, 12u, 5u, 8u, 10u, 12u,   // left wing
  3u, 13u, 9u, 3u, 5u, 13u, 9u, 13u, 11u);  // right wing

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
  var N = normalize(cross(dpdx(P), dpdy(P)));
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
  var c = F.sunE.rgb * sh * alb * WC_INV_PI * (nl + trans) + alb * wcSkyAmb() * 0.8;
  c = fjordFog(c, P);
  var o: FO;
  o.color = vec4f(c, 1.0);
  o.vel = vec4f(wcVel(i.cur, i.prv), 1.0, 0.4);
  return o;
}

// ---------------------------------------------------------------------- sky
struct SkOut {
  @builtin(position) pos: vec4f,
  @location(0) ndc: vec2f,
};

@vertex
fn vsSky(@builtin(vertex_index) vi: u32) -> SkOut {
  let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vi & 2u) * 2.0 - 1.0;
  var o: SkOut;
  o.pos = vec4f(x, y, 0.0, 1.0);     // reverse-Z far plane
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
  // solar disc with limb darkening (capped for fp16)
  let mu = dot(d, F.sunDir.xyz);
  let rad = 0.00465;
  let cr = cos(rad);
  if (mu > cr) {
    let r = wcSat(acos(clamp(mu, -1.0, 1.0)) / rad);
    let ld = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - r * r, 0.0)));
    let disc = F.sunE.rgb / (WC_PI * rad * rad) * ld * F.sunDir.w;
    c += min(disc, vec3f(30000.0)) * smoothstep(1.0, 0.9, r);
  }
  // low sea mist / haze toward the horizon
  let far = F.camPos.xyz + d * 6000.0;
  c = fjordFog(c, far);
  var o: FO;
  o.color = vec4f(c, 1.0);
  o.vel = vec4f(wcVel(F.vpNoJitter * vec4f(d, 0.0), F.vpPrev * vec4f(d, 0.0)), 1.0, 0.0);
  return o;
}
