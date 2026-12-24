// Deterministic Norwegian Fjord & Storm Gorge geometry + analytical SDF (SI metres, Right-Handed Z-up: +X East, +Y North/Down-canyon, +Z Altitude above sea level Z=0).
const { sin, cos, sqrt, hypot, max, min, abs, atan2, exp, PI } = Math;

export const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
export const mix = (a, b, t) => a + (b - a) * t;
export const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
};

export const RUN_CONFIGS = {
  fjord: {
    id: 'fjord',
    title: 'Low-Sun Fjord',
    subtitle: 'Lysefjord West Wall · Sunset 08.4°',
    sunAzDeg: 22.0,
    sunElDeg: 8.4,
    sunE: [15.4, 10.1, 5.6],
    cloudDeck: { zBase: 1950, zTop: 2150, density: 0.06 },
    gustStrength: 1.0,
    worldBin: 'assets/world_fjord.bin',
    worldJson: 'assets/world_fjord.json',
    probesJson: 'assets/probes_fjord.json',
    prototypesJson: 'assets/v2/prototypes.json',
    instancesJson: 'assets/v2/fjord_instances.json',
    instancesBin: 'assets/v2/fjord_instances.bin',
    envTex: 'assets/v2/tex/env_fjord.png'
  },
  storm: {
    id: 'storm',
    title: 'Cloud-Break Gorge',
    subtitle: 'Trollveggen Gap · Clearing Squall',
    sunAzDeg: 342.0,
    sunElDeg: 13.5,
    sunE: [12.8, 11.1, 9.2],
    cloudDeck: { zBase: 610, zTop: 705, density: 0.72 },
    gustStrength: 1.45,
    worldBin: 'assets/world_storm.bin',
    worldJson: 'assets/world_storm.json',
    probesJson: 'assets/probes_storm.json',
    prototypesJson: 'assets/v2/prototypes.json',
    instancesJson: 'assets/v2/storm_instances.json',
    instancesBin: 'assets/v2/storm_instances.bin',
    envTex: 'assets/v2/tex/env_storm.png'
  }
};

// Deterministic hash & 2D value noise matching WGSL & Python baker identically
export function h21(px, py) {
  let qx = (px * 0.1031) % 1; if (qx < 0) qx += 1;
  let qy = (py * 0.1030) % 1; if (qy < 0) qy += 1;
  const d = qx * (qy + 33.33) + qy * (qx + 33.33);
  let r = ((qx + d) * (qy + d)) % 1;
  return r < 0 ? r + 1 : r;
}

export function vn2(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  let fx = x - ix, fy = y - iy;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  const a = h21(ix, iy), b = h21(ix + 1, iy);
  const c = h21(ix, iy + 1), d = h21(ix + 1, iy + 1);
  return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

export function fb2(x, y) {
  let s = 0, a = 0.5, px = x, py = y;
  for (let i = 0; i < 4; i++) {
    s += a * vn2(px, py);
    const nx = px * 2.02 + 17.1, ny = py * 2.02 + 11.7;
    px = nx; py = ny; a *= 0.5;
  }
  return s;
}

export function spineX(s) {
  return 165 * sin(s * 0.00145) + 82 * sin(s * 0.0037 - 0.65) + 34 * sin(s * 0.0081 + 1.2);
}

export function spineDxDs(s) {
  return 165 * 0.00145 * cos(s * 0.00145)
       + 82 * 0.0037 * cos(s * 0.0037 - 0.65)
       + 34 * 0.0081 * cos(s * 0.0081 + 1.2);
}

export function idealFlightZ(s) {
  // Exit platform at 1465m (s=0), steep initial dive, sustained 3.0:1 proximity glide, flattening over fjord bay at 95m (s=4100)
  const t = clamp(s / 4150, 0, 1.05);
  const drop = 1370 * (0.86 * t + 0.14 * (1 - exp(-t * 4.5)) / (1 - exp(-4.5)));
  const undulate = 22 * sin(s * 0.0029 + 0.4) - 16 * smoothstep(1700, 1920, s) * (1 - smoothstep(1920, 2180, s));
  return max(78, 1465 - drop + undulate);
}

export function canyonFloorZ(s) {
  // High rocky talus gorge floor dropping below ideal flight line by 28..75m, plunging into Z=0 fjord water past s=2350m
  const zId = idealFlightZ(s);
  const clearance = mix(32, 68, 0.5 + 0.5 * sin(s * 0.0043 - 0.8)) - 14 * exp(-(((s - 1920) / 140) ** 2));
  const seaDrop = 260 * smoothstep(2250, 2750, s);
  return max(0, zId - clearance - seaDrop);
}

export function canyonHalfWidth(s) {
  // Narrows through granite slots (34m half-width at Needle s=1920), opens wide into fjord bay (>260m past s=3100)
  const base = mix(52, 78, 0.5 + 0.5 * cos(s * 0.0031));
  const slot = -21 * exp(-(((s - 980) / 190) ** 2)) - 24 * exp(-(((s - 1920) / 160) ** 2));
  const fjordOpen = 240 * smoothstep(2700, 3700, s);
  return max(26, base + slot + fjordOpen);
}

export function createTrack(runId = 'fjord') {
  const cfg = RUN_CONFIGS[runId] || RUN_CONFIGS.fjord;
  const az = (cfg.sunAzDeg * PI) / 180;
  const el = (cfg.sunElDeg * PI) / 180;
  const sunDir = [sin(az) * cos(el), cos(az) * cos(el), sin(el)];

  const waterfalls = [
    { s: 1120, side: -1, uOffset: -46, zTop: 1145, zBot: 946, radius: 20 },
    { s: 2580, side: 1, uOffset: 72, zTop: 590, zBot: 4, radius: 25 }
  ];
  const arch = { s: 1920, zOffsetAboveFloor: 46, spanHalfU: 25, crownZThickness: 13, alongHalfS: 16 };
  const mkStack = (s0, u0, r0, h0) => {
    const x0 = spineX(s0), dx0 = spineDxDs(s0), inv0 = 1 / hypot(dx0, 1);
    const rx0 = inv0, ry0 = -dx0 * inv0;
    return [x0 + u0 * rx0, s0 + u0 * ry0, r0, h0];
  };
  const seaStacks = [
    mkStack(3320, -138, 24, 14),
    mkStack(3580,  148, 28, 16),
    mkStack(3840, -162, 32, 18),
    mkStack(4040,  132, 22, 12)
  ];

  function spineAt(s) {
    const cs = clamp(s, -220, 4600);
    const x = spineX(cs);
    const dx = spineDxDs(cs);
    const invL = 1 / hypot(dx, 1);
    const tx = dx * invL, ty = invL;
    const rx = ty, ry = -tx; // Right vector (+u)
    const zIdeal = idealFlightZ(cs);
    const zFloor = canyonFloorZ(cs);
    const halfWidth = canyonHalfWidth(cs);
    const openValley = 1 - 0.68 * smoothstep(2150, 3950, cs);
    const colL = 0.38 + 0.62 * smoothstep(0.22, 0.82, vn2(cs * 0.0029 + 0.4, 3.1));
    const colR = 0.36 + 0.64 * smoothstep(0.24, 0.84, vn2(cs * 0.0027 + 2.1, 9.4));
    const wallHLeft = mix(118, 268, vn2(cs * 0.0021, 1.7)) * colL * openValley;
    const wallHRight = mix(124, 282, vn2(cs * 0.0021, 8.3)) * colR * openValley;
    return { s: cs, x, y: cs, tx, ty, rx, ry, heading: atan2(tx, ty), zIdeal, zFloor, halfWidth, wallHLeft, wallHRight };
  }

  // Project world (x, y) onto track (s, u) where s ~ y refined by 2 Newton/tangent steps
  function projectSU(x, y) {
    let s = clamp(y, -200, 4550);
    for (let i = 0; i < 2; i++) {
      const sx = spineX(s), dx = spineDxDs(s);
      const ds = ((x - sx) * dx + (y - s)) / (dx * dx + 1);
      s = clamp(s + ds, -200, 4550);
    }
    const sp = spineAt(s);
    const u = (x - sp.x) * sp.rx + (y - sp.y) * sp.ry;
    return { s, u, sp };
  }

  function rawTerrainZ(x, y) {
    const { s, u, sp } = projectSU(x, y);
    // Natural Kjerag-style granite summit cliff brow behind launch (C1-continuous, no boxy step!)
    const browMask = smoothstep(19.0, -14.0, s + (fb2(u * 0.08, 3.7) - 0.5) * 6.5)
                   * smoothstep(48.0, 14.0, abs(u) + (vn2(u * 0.12, s * 0.10) - 0.5) * 8.0);
    const au = abs(u);
    const hw = sp.halfWidth;
    const wallH = u < 0 ? sp.wallHLeft : sp.wallHRight;
    // U-shaped glacial fjord gorge profile + stepped granite ledges + talus scree apron
    const normU = au / hw;
    const talus = sp.zFloor > 0.5 ? 13 * Math.pow(clamp(normU, 0, 1.12), 2.1) : 0;
    const wallT = clamp((au - hw * 0.80) / (hw * 1.18), 0, 2.5);
    const bench = 8.5 * sin(wallT * 6.2 + fb2(s * 0.011, u * 0.015) * 2.4) * smoothstep(0.08, 0.45, wallT) * (1 - smoothstep(1.15, 1.85, wallT));
    const ridgeN = 1 - abs(2 * fb2(s * 0.019 + 1.3, u * 0.026 - 0.7) - 1);
    const crags = (ridgeN * ridgeN - 0.28) * 34 * smoothstep(0.15, 0.95, wallT);
    const steep = wallH * (smoothstep(0, 1.08, wallT) * 0.76 + 0.16 * Math.min(wallT, 1.85));
    // Keep open fjord water channel (sp.zFloor <= 0.5 and wallT == 0) 100% below sea level so noise never creates blocky islands!
    const landMask = sp.zFloor > 0.5 ? 1.0 : smoothstep(0.03, 0.28, wallT);
    const strata = (fb2(s * 0.013, u * 0.020) - 0.48) * (10 * landMask + 28 * smoothstep(0.18, 1.05, wallT));
    const gullies = (vn2(s * 0.052 + 3.1, u * 0.038) - 0.5) * 11.5 * smoothstep(0.14, 0.9, wallT);
    // High-frequency 3D chiseled granite cliff terraces & vertical fracture couloirs on outer walls (wallT > 0.22)
    const outerW = smoothstep(0.22, 0.65, wallT);
    const stepPhase = wallT * 13.5 + fb2(s * 0.028, u * 0.032) * 3.2;
    const terrace = (sin(stepPhase) + 0.32 * sin(stepPhase * 2.0)) * 5.2 * outerW;
    const couloir = (1 - abs(2 * vn2(s * 0.115 + 1.9, u * 0.045) - 1) - 0.55) * 9.5 * outerW;
    let z = sp.zFloor + talus + steep + bench + crags + strata + gullies + terrace + couloir;
    if (browMask > 0.0001) {
      const plat = 1462.6 - max(-25, s) * 0.10 + (fb2(s * 0.06, u * 0.06) - 0.5) * 2.2;
      z = mix(z, max(z, plat), browMask);
    }

    // Sea stacks rising out of fjord water (craggy granite islands!)
    let stackRock = 0;
    if (sp.zFloor <= 0.5) {
      for (const [kx, ky, kr, kh] of seaStacks) {
        const d = hypot(x - kx, y - ky);
        if (d < kr * 1.45) {
          const cragS = 0.76 + 0.38 * fb2(x * 0.045, y * 0.045) + 0.16 * (1 - abs(2 * vn2(x * 0.12, y * 0.12) - 1));
          const st = kh * Math.pow(smoothstep(kr * 1.28, kr * 0.22, d), 0.78) * cragS;
          if (st > z) {
            z = st;
            stackRock = max(stackRock, smoothstep(1.5, 14.0, st));
          }
        }
      }
    }
    if (sp.zFloor <= 0.05 && z < 0.45) z = 0;

    const wallFactor = max(smoothstep(0.18, 0.85, wallT), stackRock);
    let wetness = 0;
    for (const wf of waterfalls) {
      const dw = hypot(s - wf.s, u - wf.uOffset);
      wetness = max(wetness, smoothstep(wf.radius * 2.6, wf.radius * 0.45, dw));
    }
    if (sp.zFloor > 1.5 && wallFactor < 0.22) {
      const creekU = 7.5 * sin(s * 0.0085 + 0.6) + 3.5 * cos(s * 0.021);
      wetness = max(wetness, 0.72 * smoothstep(3.4, 0.9, abs(u - creekU)));
    }
    // matId: 0 granite cliff, 1 scree/talus, 2 alpine tundra/moss, 3 snow patch, 4 fjord sea
    let matId = z <= 0.02 && sp.zFloor <= 0.02 ? 4 : wallFactor > 0.45 ? 0 : z > 1395 && wallFactor < 0.25 ? 3 : talus > 4 ? 1 : 2;
    return { z, s, u, wallFactor, matId, wetness };
  }

  function terrainHeightAndNormal(x, y) {
    const e = 0.85;
    const c = rawTerrainZ(x, y);
    if (c.matId === 4 && c.z <= 0.01) {
      return { ...c, z: 0, nx: 0, ny: 0, nz: 1 };
    }
    const zx = rawTerrainZ(x + e, y).z - rawTerrainZ(x - e, y).z;
    const zy = rawTerrainZ(x, y + e).z - rawTerrainZ(x, y - e).z;
    const inv = 1 / hypot(zx, zy, 2 * e);
    return { ...c, nx: -zx * inv, ny: -zy * inv, nz: (2 * e) * inv };
  }

  // Natural granite arch spanning across canyon at arch.s = 1920m (fly UNDER or OVER it!)
  function archSignedDistance(x, y, z) {
    if (abs(y - arch.s) > 65) return 999;
    const { s, u, sp } = projectSU(x, y);
    const ds = abs(s - arch.s) - arch.alongHalfS;
    if (ds > 35) return ds;
    // Arch bridge deck sits at zCenter, curving down into left & right canyon walls
    const span = arch.spanHalfU + 14;
    const archCurveZ = sp.zFloor + arch.zOffsetAboveFloor - 0.018 * u * u;
    const dz = abs(z - archCurveZ) - arch.crownZThickness * (0.75 + 0.35 * clamp((abs(u) / span) ** 2, 0, 1.5));
    const du = abs(u) - (sp.halfWidth + 25);
    const boxD = max(max(ds, dz), du);
    return boxD;
  }

  function rockSignedDistance(x, y, z) {
    const t = terrainHeightAndNormal(x, y);
    const dTerr = (z - t.z) * t.nz;
    const dArch = archSignedDistance(x, y, z);
    if (dArch < dTerr) {
      const e = 0.5;
      const gx = archSignedDistance(x + e, y, z) - archSignedDistance(x - e, y, z);
      const gy = archSignedDistance(x, y + e, z) - archSignedDistance(x, y - e, z);
      const gz = archSignedDistance(x, y, z + e) - archSignedDistance(x, y, z - e);
      const il = 1 / (hypot(gx, gy, gz) || 1);
      return { dist: dArch, nx: gx * il, ny: gy * il, nz: gz * il, matId: 0, s: t.s, u: t.u, wetness: 0 };
    }
    return { dist: dTerr, nx: t.nx, ny: t.ny, nz: t.nz, matId: t.matId, s: t.s, u: t.u, wetness: t.wetness, floorZ: t.z };
  }

  return {
    ...cfg,
    length: 4200,
    startS: 16,
    deployS: 3860,
    finishS: 4100,
    sunDir,
    waterfalls,
    arch,
    seaStacks,
    rival: { name: 'Soren', targetTime: 72.0, headStartS: 14.0 },
    spineAt,
    projectSU,
    rawTerrainZ,
    terrainHeightAndNormal,
    archSignedDistance,
    rockSignedDistance
  };
}
