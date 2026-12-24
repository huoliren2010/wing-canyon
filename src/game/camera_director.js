// Red-Bull Cliff-Panning Cinema Camera Director
// Right-handed Z-up SI metres: +X East, +Y North/Down-canyon, +Z Up.
// Basis convention matches FlightSim (flight_world.js) & WingRenderer (renderer.js):
//   right = unit(cross(fwd, upHint)), up = unit(cross(right, fwd)), right x fwd = up.
import { clamp, mix, smoothstep } from '../track_path.js';

const { sin, cos, sqrt, hypot, abs, atan2, exp, max, min, PI } = Math;

const DEG = PI / 180;
const TELE_FOV_MIN = 26 * DEG; // tight telephoto (~0.4538 rad)
const TELE_FOV_MAX = 62 * DEG; // wide flyby      (~1.0821 rad)
const OPEN_FOV_WIDE = 61 * DEG;
const OPEN_END_S = 110;
const WAKE_RADIUS = 10.0;
const PROX_SHAKE_DIST = 5.0;
const G_BREATHE_START = 2.0;
// low-sun action-cam chase framing (mode 0): the sculpted athlete fills a commanding hero proportion of the frame
const CHASE_DIST_MIN = 2.75; // m follow distance at low airspeed / tight carves
const CHASE_DIST_MAX = 3.15; // m follow distance at full airspeed
const CHASE_FOV_MIN = 55 * DEG;
const CHASE_FOV_MAX = 61 * DEG;
const CHASE_LAT_MAX = 0.34; // m bank-coupled lateral shoulder offset
const CHASE_BANK_FULL = 50 * DEG; // bank angle treated as a full proximity carve
const GRAV = 9.81;

// ---- small allocation-friendly vec3 helpers ----
const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vAdd = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const vScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const vLen = (a) => hypot(a[0], a[1], a[2]);
const vNorm = (a, fb = [0, 1, 0]) => {
  const l = hypot(a[0], a[1], a[2]);
  return l > 1e-8 ? [a[0] / l, a[1] / l, a[2] / l] : [fb[0], fb[1], fb[2]];
};
const vLerp = (a, b, t) => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];

function smootherstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0 || 1e-6), 0, 1);
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function wrapAngle(a) {
  let r = a % (2 * PI);
  if (r > PI) r -= 2 * PI;
  if (r < -PI) r += 2 * PI;
  return r;
}

function orthoBasis(fwdIn, upHintIn) {
  const fwd = vNorm(fwdIn, [0, 1, 0]);
  const upHint = vNorm(upHintIn, [0, 0, 1]);
  let right = vCross(fwd, upHint);
  let rl = vLen(right);
  if (rl < 1e-4) {
    // Near-vertical look: pick orthogonal fallback hint
    const alt = abs(fwd[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
    right = vCross(fwd, alt);
    rl = vLen(right);
  }
  right = [right[0] / rl, right[1] / rl, right[2] / rl];
  const up = vNorm(vCross(right, fwd), [0, 0, 1]);
  return { right, up, fwd };
}

function rotateAroundAxis(v, axis, angle) {
  if (abs(angle) < 1e-8) return [v[0], v[1], v[2]];
  const c = cos(angle);
  const s = sin(angle);
  const d = vDot(axis, v);
  const cx = vCross(axis, v);
  return [
    v[0] * c + cx[0] * s + axis[0] * d * (1 - c),
    v[1] * c + cx[1] * s + axis[1] * d * (1 - c),
    v[2] * c + cx[2] * s + axis[2] * d * (1 - c),
  ];
}

function ensureRockClearance(pos, track, minClear = 2.0) {
  if (!track || typeof track.rockSignedDistance !== 'function') return pos;
  const out = [pos[0], pos[1], pos[2]];
  for (let i = 0; i < 4; i++) {
    const sdf = track.rockSignedDistance(out[0], out[1], out[2]);
    if (!Number.isFinite(sdf.dist) || sdf.dist >= minClear) break;
    const push = (minClear - sdf.dist) * 1.05;
    const n = vNorm([sdf.nx, sdf.ny, sdf.nz], [0, 0, 1]);
    out[0] += n[0] * push;
    out[1] += n[1] * push;
    out[2] += n[2] * push;
  }
  return out;
}

function worldFromSU(track, s, u, z) {
  const sp = track.spineAt(s);
  return [sp.x + sp.rx * u, sp.y + sp.ry * u, z];
}

function buildStations(track) {
  if (!track || typeof track.spineAt !== 'function') return [];
  const wf1 = track.waterfalls?.[0] ?? { s: 1120, side: -1, uOffset: -58, zTop: 1290, zBot: 995, radius: 18 };
  const wf2 = track.waterfalls?.[1] ?? { s: 2580, side: 1, uOffset: 76, zTop: 760, zBot: 15, radius: 24 };
  const arch = track.arch ?? { s: 1920, zOffsetAboveFloor: 46, spanHalfU: 25, crownZThickness: 13, alongHalfS: 16 };

  const rawSpecs = [
    { id: 'launch-lip',  s: 52,      sMin: 0,    sMax: 320,  uFrac: -0.44, zAboveFloor: 52,  kind: 'outcrop' },
    { id: 'slot-entry',  s: 540,     sMin: 320,  sMax: 820,  uFrac: 0.42,  zAboveFloor: 56,  kind: 'outcrop' },
    { id: 'needle-slot', s: 925,     sMin: 820,  sMax: 1030, uFrac: -0.46, zAboveFloor: 42,  kind: 'outcrop' },
    { id: 'waterfall-1', s: wf1.s,   sMin: 1030, sMax: 1420, uAbs: wf1.uOffset * 0.46 + (wf1.side < 0 ? 12 : -12), zAboveFloor: 46, kind: 'waterfall' },
    { id: 'gorge-sweep', s: 1560,    sMin: 1420, sMax: 1760, uFrac: 0.45,  zAboveFloor: 52,  kind: 'outcrop' },
    { id: 'kjerag-arch', s: arch.s,  sMin: 1760, sMax: 2180, uAbs: -11.5, zArchUnder: true, kind: 'arch' },
    { id: 'waterfall-2', s: wf2.s,   sMin: 2180, sMax: 2860, uAbs: wf2.uOffset * 0.48 - wf2.side * 12, zAboveFloor: 215, kind: 'waterfall' },
    { id: 'fjord-gate',  s: 3040,    sMin: 2860, sMax: 3420, uFrac: -0.40, zAboveFloor: 280, kind: 'outcrop' },
    { id: 'sea-stack-1', s: 3490,    sMin: 3420, sMax: 3780, uFrac: 0.34,  zAboveFloor: 230, kind: 'outcrop' },
    { id: 'bay-finish',  s: 3980,    sMin: 3780, sMax: 4260, uFrac: -0.22, zAboveFloor: 118, kind: 'outcrop' },
  ];

  return rawSpecs.map((spec) => {
    const sp = track.spineAt(spec.s);
    const u = spec.uAbs != null ? spec.uAbs : sp.halfWidth * spec.uFrac;
    let z;
    let minClear = 2.6;
    if (spec.zArchUnder) {
      // Directly under the Kjerag granite arch vault, clear of both ceiling and floor.
      const span = arch.spanHalfU + 14;
      const archCurveZ = sp.zFloor + arch.zOffsetAboveFloor - 0.018 * u * u;
      const halfThick = arch.crownZThickness * (0.75 + 0.35 * clamp((abs(u) / span) ** 2, 0, 1.5));
      const archUnderside = archCurveZ - halfThick;
      const floorProbe = track.rawTerrainZ ? track.rawTerrainZ(...worldFromSU(track, spec.s, u, 0).slice(0, 2)).z : sp.zFloor;
      z = clamp(mix(floorProbe, archUnderside, 0.56), floorProbe + 8.0, archUnderside - 11.0);
      minClear = 2.2;
    } else {
      z = sp.zFloor + spec.zAboveFloor;
      const floorZ = track.rawTerrainZ ? track.rawTerrainZ(...worldFromSU(track, spec.s, u, 0).slice(0, 2)).z : sp.zFloor;
      if (z < floorZ + 8.0) z = floorZ + 8.0;
    }
    let pos = worldFromSU(track, spec.s, u, z);
    pos = ensureRockClearance(pos, track, minClear);
    return {
      id: spec.id,
      kind: spec.kind,
      s: spec.s,
      sMin: spec.sMin,
      sMax: spec.sMax,
      u,
      pos,
    };
  });
}

// Critically-damped scalar spring step (stable for any dt >= 0)
function stepSpring(state, target, omega, dt) {
  if (dt <= 0) return state.x;
  const x = state.x - target;
  const expTerm = exp(-omega * dt);
  const c1 = x;
  const c2 = state.v + omega * x;
  state.x = target + (c1 + c2 * dt) * expTerm;
  state.v = (c2 - omega * (c1 + c2 * dt)) * expTerm;
  return state.x;
}

// Shortest-angle critically-damped yaw spring
function stepAngleSpring(state, target, omega, dt) {
  if (dt <= 0) return state.x;
  const err = wrapAngle(state.x - target);
  const expTerm = exp(-omega * dt);
  const c1 = err;
  const c2 = state.v + omega * err;
  state.x = wrapAngle(target + (c1 + c2 * dt) * expTerm);
  state.v = (c2 - omega * (c1 + c2 * dt)) * expTerm;
  return state.x;
}

// Continuous multi-harmonic pseudo-random vibration (deterministic across replays)
function organicWave(t, freqA, freqB, freqC, phase) {
  return (
    0.52 * sin(t * freqA + phase) +
    0.31 * sin(t * freqB + phase * 1.73 + 1.1) +
    0.17 * cos(t * freqC - phase * 0.61 + 2.4)
  );
}

export class CinemaDirector {
  constructor(options = {}) {
    this.openEndS = options.openEndS ?? OPEN_END_S;
    this.transitionBandM = options.transitionBandM ?? 150;
    this.wakeRadius = options.wakeRadius ?? WAKE_RADIUS;
    this._cachedTrackKey = null;
    this._stations = [];
    this.reset();
  }

  reset() {
    this._initialized = false;
    this._lastMode = -1;
    this._lastS = null;
    this._clock = 0;
    this._prevPos = null;
    this._yaw = { x: 0, v: 0 };
    this._pitch = { x: 0, v: 0 };
    this._fov = { x: 52 * DEG, v: 0 };
    this._chase = {
      init: false,
      d: { x: 0.5 * (CHASE_DIST_MIN + CHASE_DIST_MAX), v: 0 },
      lat: { x: 0, v: 0 },
      dz: { x: 0, v: 0 },
      fov: { x: 0.5 * (CHASE_FOV_MIN + CHASE_FOV_MAX), v: 0 },
      bank: { x: 0, v: 0 },
      prevVel: null,
    };
    this._wakeEnergy = 0;
    this._activeStation = null;
    this._openingWeight = 0;
    this._shakeMag = 0;
  }

  get activeStation() {
    return this._activeStation;
  }

  get openingWeight() {
    return this._openingWeight;
  }

  get wakeEnergy() {
    return this._wakeEnergy;
  }

  get shakeMag() {
    return this._shakeMag;
  }

  // Current Chase follow distance (m) after action-cam framing; always within [2.75, 3.15] once initialised.
  get chaseDistance() {
    return this._chase.d.x;
  }

  getStations(track) {
    this._ensureStations(track);
    return this._stations.map((st) => ({ ...st, pos: st.pos.slice() }));
  }

  _ensureStations(track) {
    const key = track
      ? `${track.id ?? 'custom'}:${track.arch?.s ?? 0}:${track.waterfalls?.[0]?.s ?? 0}:${track.waterfalls?.[1]?.s ?? 0}`
      : 'none';
    if (key !== this._cachedTrackKey) {
      this._cachedTrackKey = key;
      this._stations = track ? buildStations(track) : [];
    }
  }

  _blendStationPos(s, track) {
    const stations = this._stations;
    if (!stations.length) return null;
    let idx = stations.length - 1;
    for (let i = 0; i < stations.length; i++) {
      if (s <= stations[i].sMax) {
        idx = i;
        break;
      }
    }
    const cur = stations[idx];
    this._activeStation = cur.id;

    // Smooth dolly glide across station boundaries (keeps camera stationary inside each scenic dwell band)
    const halfBand = this.transitionBandM * 0.5;
    const arcGlide = (a, b, w) => {
      const p = vLerp(a.pos, b.pos, w);
      // Lift gently on an overhead crane arc when crossing between canyon walls so the
      // lens never sweeps directly through the pilot's torso during a station handoff.
      const crossesCenter = a.u * b.u < 0;
      const lift = (crossesCenter ? 16.0 : 8.0) * sin(PI * w);
      p[2] += lift;
      return ensureRockClearance(p, track, 1.8);
    };
    if (idx < stations.length - 1) {
      const bound = cur.sMax;
      if (s > bound - halfBand) {
        const next = stations[idx + 1];
        const w = smootherstep(bound - halfBand, bound + halfBand, s);
        return arcGlide(cur, next, w);
      }
    }
    if (idx > 0) {
      const prev = stations[idx - 1];
      const bound = cur.sMin;
      if (s < bound + halfBand) {
        const w = smootherstep(bound - halfBand, bound + halfBand, s);
        return arcGlide(prev, cur, w);
      }
    }
    return cur.pos.slice();
  }

  _computeOpeningCamera(baseCam, pilotPos, s, track) {
    const startS = Number.isFinite(track?.startS) ? track.startS : 16;
    if (s >= this.openEndS) {
      this._openingWeight = 0;
      return null;
    }
    const w = smootherstep(startS, this.openEndS, s);
    this._openingWeight = 1 - w;

    const sunDir = track?.sunDir ? vNorm(track.sunDir, [-0.82, -0.55, 0.14]) : [-0.82, -0.55, 0.14];
    const sp = track?.spineAt ? track.spineAt(s) : { x: 0, y: s, zFloor: 1420, tx: 0, ty: 1, rx: 1, ry: 0 };
    const sunH = vNorm([sunDir[0], sunDir[1], 0], [-0.8, -0.6, 0]);
    const fwdH = vNorm([sp.tx, sp.ty, 0], [0, 1, 0]);

    // Action-cam cliff-brow vantage placed opposite the low sun (and slightly right-offset + above)
    // so the athlete, launch platform, and diving wingsuit silhouette cleanly into the down-canyon golden sun.
    const rightH = [sp.rx ?? 1, sp.ry ?? 0, 0];
    const lipOut = vNorm(vAdd(vScale(sunH, -0.94), rightH, -0.26), [-0.35, -0.93, 0]);
    const openDist = 4.85;
    let openPos = [
      pilotPos[0] + lipOut[0] * openDist,
      pilotPos[1] + lipOut[1] * openDist,
      pilotPos[2] + 0.68,
    ];
    openPos = ensureRockClearance(openPos, track, 2.2);

    // Branch-cut-free smooth dolly interpolation around the leaping pilot (with minimum torso clearance guard)
    const oRel = vSub(openPos, pilotPos);
    const bRel = vSub(baseCam.pos, pilotPos);
    let rel = vLerp(oRel, bRel, w);
    const minRad = mix(2.6, min(2.6, vLen(bRel)), w);
    const relLen = vLen(rel);
    if (relLen < minRad && relLen > 1e-5) {
      rel = vScale(rel, minRad / relLen);
    }
    let pos = vAdd(pilotPos, rel);
    // Blend safety clearance smoothly down as we converge onto baseCam
    {
      const safe = ensureRockClearance(pos, track, 2.0);
      pos = vLerp(safe, pos, w * w * w);
    }

    // Look slightly toward pilot + sun rim at launch, gliding smoothly onto baseCamera target
    const openLookTarget = [
      pilotPos[0] + sunH[0] * 2.4 + rightH[0] * 0.55,
      pilotPos[1] + sunH[1] * 2.4 + rightH[1] * 0.55,
      pilotPos[2] + 0.35,
    ];
    const baseLookTarget = vAdd(baseCam.pos, baseCam.fwd, max(4.0, vLen(bRel) + 3.0));
    const target = vLerp(openLookTarget, baseLookTarget, w);
    const fwd = vNorm(vSub(target, pos), baseCam.fwd);

    const cant = 0.045 * sin(PI * w);
    const upBase = vLerp([0, 0, 1], baseCam.up, w);
    const upHint = vNorm(rotateAroundAxis(upBase, fwd, cant), [0, 0, 1]);
    const basis = orthoBasis(fwd, upHint);

    // At w === 1 (s >= openEndS), blend lands identically on baseCam.fovYRad
    const fovYRad = mix(OPEN_FOV_WIDE, baseCam.fovYRad, w);
    return { pos, ...basis, fovYRad };
  }

  _computeTelephotoCamera(baseCam, simState, pilotPos, track, safeDt, resetTracking) {
    this._ensureStations(track);
    const s = Number.isFinite(simState?.s) ? simState.s : pilotPos[1];
    let pos = this._blendStationPos(s, track) ?? baseCam.pos.slice();

    // Bias look target toward rival Soren when both pilots share the telephoto frame
    let target = pilotPos.slice();
    const rival = simState?.rival;
    let dualSpread = 0;
    if (rival && rival.visible !== false && Array.isArray(rival.pos) && rival.pos.every(Number.isFinite)) {
      const pairDist = vLen(vSub(rival.pos, pilotPos));
      if (pairDist < 180) {
        const w = 0.24 * (1 - smoothstep(25, 180, pairDist));
        target = vLerp(pilotPos, rival.pos, w);
        dualSpread = smoothstep(10, 95, pairDist) * (1 - smoothstep(95, 180, pairDist));
      }
    }

    const toTarget = vSub(target, pos);
    const dist = vLen(toTarget);
    const pilotDist = vLen(vSub(pilotPos, pos));
    const dir = vNorm(toTarget, baseCam.fwd);
    const desiredYaw = atan2(dir[1], dir[0]);
    const desiredPitch = atan2(dir[2], max(1e-5, hypot(dir[0], dir[1])));

    // Realistic telephoto focal length: tight ~26° far away, wide ~62° on close flybys
    const closeOpen = 1 - smoothstep(8, 125, pilotDist);
    const desiredFov = clamp(
      mix(TELE_FOV_MIN, TELE_FOV_MAX, closeOpen) + dualSpread * (7.5 * DEG),
      TELE_FOV_MIN,
      TELE_FOV_MAX,
    );

    if (resetTracking) {
      this._yaw.x = desiredYaw;
      this._yaw.v = 0;
      this._pitch.x = desiredPitch;
      this._pitch.v = 0;
      this._fov.x = desiredFov;
      this._fov.v = 0;
      this._wakeEnergy = 0;
    } else if (safeDt > 0) {
      // Slightly heavier pan/tilt inertia at long focal lengths; faster whip-pan as pilot closes in
      const panOmega = mix(5.8, 10.5, closeOpen);
      const tiltOmega = mix(5.4, 9.8, closeOpen);
      stepAngleSpring(this._yaw, desiredYaw, panOmega, safeDt);
      stepSpring(this._pitch, desiredPitch, tiltOmega, safeDt);
      stepSpring(this._fov, desiredFov, 5.2, safeDt);
    }

    // Air-wake camera shake spike when the pilot whips < 10 m past the lens
    const airspeed = Number.isFinite(simState?.airspeed) ? simState.airspeed : 56;
    const speedFactor = clamp(airspeed / 58, 0.4, 1.5);
    if (pilotDist < this.wakeRadius) {
      const prox = 1 - pilotDist / this.wakeRadius;
      const targetWake = prox * prox * speedFactor;
      this._wakeEnergy = max(this._wakeEnergy, targetWake);
    } else if (safeDt > 0) {
      this._wakeEnergy *= exp(-4.8 * safeDt);
      if (this._wakeEnergy < 1e-4) this._wakeEnergy = 0;
    }

    const fovClamped = clamp(this._fov.x, TELE_FOV_MIN, TELE_FOV_MAX);
    const t = this._clock;
    const wakeAmp = this._wakeEnergy;
    const yawShake = wakeAmp * 0.042 * organicWave(t, 29.0, 43.0, 61.0, 0.7);
    const pitchShake = wakeAmp * 0.036 * organicWave(t, 33.0, 47.0, 67.0, 2.1);
    const rollShake = wakeAmp * 0.055 * organicWave(t, 21.0, 37.0, 53.0, 4.3);

    const yaw = this._yaw.x + yawShake;
    const pitch = clamp(this._pitch.x + pitchShake, -1.35, 1.35);
    const cp = cos(pitch);
    const fwd = [cp * cos(yaw), cp * sin(yaw), sin(pitch)];
    const upHint = vNorm(rotateAroundAxis([0, 0, 1], fwd, rollShake), [0, 0, 1]);
    const basis = orthoBasis(fwd, upHint);

    if (wakeAmp > 0) {
      const posJitter = wakeAmp * 0.22;
      pos = [
        pos[0] + basis.right[0] * posJitter * organicWave(t, 31.0, 49.0, 71.0, 1.2) + basis.up[0] * posJitter * organicWave(t, 27.0, 41.0, 59.0, 3.4),
        pos[1] + basis.right[1] * posJitter * organicWave(t, 31.0, 49.0, 71.0, 1.2) + basis.up[1] * posJitter * organicWave(t, 27.0, 41.0, 59.0, 3.4),
        pos[2] + basis.right[2] * posJitter * organicWave(t, 31.0, 49.0, 71.0, 1.2) + basis.up[2] * posJitter * organicWave(t, 27.0, 41.0, 59.0, 3.4),
      ];
      pos = ensureRockClearance(pos, track, 1.4);
    }

    this._shakeMag = wakeAmp;
    return { pos, ...basis, fovYRad: fovClamped, distToPilot: dist };
  }

  _applyProxShakeAndGBreathe(cam, simState, mode) {
    const wallProx = Number.isFinite(simState?.wallProx) ? simState.wallProx : 99;
    const gLoad = Number.isFinite(simState?.gLoad) ? simState.gLoad : 1.0;
    const airspeed = Number.isFinite(simState?.airspeed) ? simState.airspeed : 50;

    // Proximity buffeting engages smoothly below 5 m rock clearance
    const proxT = 1 - smoothstep(0.6, PROX_SHAKE_DIST, wallProx);
    const speedT = clamp((airspeed - 30) / 45, 0, 1);
    const gExcess = max(0, gLoad - G_BREATHE_START);
    const gT = clamp(gExcess / 2.2, 0, 1);

    const t = this._clock;
    const isHelmet = mode === 1;
    // Keep Helmet POV displacement tiny so it never clips into visor/helmet rim
    const posScale = isHelmet ? 0.012 : 0.085;
    const angScale = isHelmet ? 0.008 : 0.014;

    const hfRight = organicWave(t, 34.0, 53.0, 79.0, 0.3);
    const hfUp = organicWave(t, 38.0, 59.0, 83.0, 1.9);
    const hfRoll = organicWave(t, 26.0, 44.0, 68.0, 3.1);

    // G-breathing: low-frequency chest/head compression plus subtle FOV expansion under high G
    const breatheWave = sin(t * 2.8) * 0.5 + 0.5;
    const gSag = -gT * (isHelmet ? 0.018 : 0.095) * (0.65 + 0.35 * breatheWave);
    const gRoll = gT * (isHelmet ? 0.007 : 0.010) * organicWave(t, 4.2, 7.3, 11.7, 0.8);
    const gFovDelta = gT * (0.048 * (0.7 + 0.3 * breatheWave)) + proxT * 0.022 * (0.5 + 0.5 * hfUp);

    const shakeStrength = proxT * (0.55 + 0.45 * speedT);
    this._shakeMag = hypot(shakeStrength, gT * 0.6);

    if (shakeStrength < 1e-5 && gT < 1e-5) {
      return cam;
    }

    const dpRight = shakeStrength * posScale * hfRight;
    const dpUp = shakeStrength * posScale * hfUp + gSag;
    const pos = [
      cam.pos[0] + cam.right[0] * dpRight + cam.up[0] * dpUp,
      cam.pos[1] + cam.right[1] * dpRight + cam.up[1] * dpUp,
      cam.pos[2] + cam.right[2] * dpRight + cam.up[2] * dpUp,
    ];

    const yawOff = shakeStrength * angScale * hfRight;
    const pitchOff = shakeStrength * angScale * hfUp - gT * 0.006 * breatheWave;
    const rollOff = shakeStrength * angScale * 0.9 * hfRoll + gRoll;

    let fwd = vAdd(vAdd(cam.fwd, cam.right, yawOff), cam.up, pitchOff);
    fwd = vNorm(fwd, cam.fwd);
    const upHint = vNorm(rotateAroundAxis(cam.up, fwd, rollOff), cam.up);
    const basis = orthoBasis(fwd, upHint);
    const fovYRad = clamp(cam.fovYRad + gFovDelta, 0.42, 1.85);

    return { pos, ...basis, fovYRad };
  }

  // Bank angle (rad, + = right wing down) from whatever the sim exports: explicit bank/roll, the body matrix, or
  // (fallback) lateral acceleration derived from the velocity change.
  _chaseBankTarget(simState, safeDt, resetTracking) {
    let bank = null;
    if (Number.isFinite(simState?.bank)) bank = simState.bank;
    else if (Number.isFinite(simState?.roll)) bank = simState.roll;
    else if (Array.isArray(simState?.pilotMat) && simState.pilotMat.length >= 16) {
      const m = simState.pilotMat; // column-major body->world: col0 = right, col2 = up
      bank = atan2(-m[2], m[10]);
    }
    const vel = Array.isArray(simState?.vel) && simState.vel.every(Number.isFinite) ? simState.vel : null;
    const prev = this._chase.prevVel;
    if (bank === null && vel && prev && safeDt > 1e-6 && !resetTracking) {
      const sp2 = vel[0] * vel[0] + vel[1] * vel[1];
      const pp2 = prev[0] * prev[0] + prev[1] * prev[1];
      if (sp2 > 4 && pp2 > 4) {
        const yawRate = (prev[0] * vel[1] - prev[1] * vel[0]) / sqrt(sp2 * pp2) / safeDt; // + = turning left (CCW)
        bank = -Math.atan(clamp((yawRate * sqrt(sp2)) / GRAV, -2.5, 2.5));
      }
    }
    this._chase.prevVel = resetTracking ? (vel ? vel.slice() : null) : vel ? vel.slice() : prev;
    return clamp(bank ?? 0, -1.1, 1.1);
  }

  // low-sun intimate chase: 2.75 - 3.15 m follow distance, 55 - 61 deg airspeed FOV, organic bank-coupled lateral
  // shoulder offset and a slightly lowered lens during high-bank proximity carves. Everything is spring-smoothed, so
  // the director adds no cut or pop on top of whatever camera the sim supplies.
  _frameChase(baseCam, simState, pilotPos, track, safeDt, resetTracking) {
    const rel = vSub(baseCam.pos, pilotPos);
    const rLen = vLen(rel);
    const ch = this._chase;
    const airspeed = Number.isFinite(simState?.airspeed) ? simState.airspeed : 56;
    const wallProx = Number.isFinite(simState?.wallProx) ? simState.wallProx : 99;
    const speedT = smoothstep(32, 80, airspeed);
    const bankRaw = this._chaseBankTarget(simState, safeDt, resetTracking);
    if (rLen < 0.6) return baseCam; // degenerate (lens inside the pilot): leave the sim camera alone

    if (resetTracking || !ch.init) {
      ch.bank.x = bankRaw;
      ch.bank.v = 0;
    } else if (safeDt > 0) {
      stepSpring(ch.bank, bankRaw, 6.0, safeDt);
    }
    const bank = ch.bank.x;
    const bankAbs = clamp(abs(bank) / CHASE_BANK_FULL, 0, 1);
    const carve = smootherstep(0.25, 1.0, bankAbs) * (0.45 + 0.55 * (1 - smoothstep(4, 22, wallProx)));
    const sway = organicWave(this._clock, 0.9, 1.7, 2.9, 0.4);

    const tD = CHASE_DIST_MIN + (CHASE_DIST_MAX - CHASE_DIST_MIN) * speedT * (1 - 0.7 * carve);
    const tLat = clamp(bank / CHASE_BANK_FULL, -1, 1) * CHASE_LAT_MAX + 0.035 * sway * (0.4 + 0.6 * speedT);
    const tDz = -0.10 - 0.16 * carve;
    const tFov = CHASE_FOV_MIN + (CHASE_FOV_MAX - CHASE_FOV_MIN) * speedT;

    if (resetTracking || !ch.init) {
      ch.d.x = tD; ch.d.v = 0;
      ch.lat.x = tLat; ch.lat.v = 0;
      ch.dz.x = tDz; ch.dz.v = 0;
      ch.fov.x = tFov; ch.fov.v = 0;
      ch.init = true;
    } else if (safeDt > 0) {
      stepSpring(ch.d, tD, 5.0, safeDt);
      stepSpring(ch.lat, tLat, 4.2, safeDt);
      stepSpring(ch.dz, tDz, 4.6, safeDt);
      stepSpring(ch.fov, tFov, 3.6, safeDt);
    }
    const d = clamp(ch.d.x, CHASE_DIST_MIN, CHASE_DIST_MAX);

    const dir = vScale(rel, 1 / rLen);
    let pos = vAdd(pilotPos, dir, d);
    pos = vAdd(pos, baseCam.right, ch.lat.x);
    pos = vAdd(pos, baseCam.up, ch.dz.x);
    if (track) pos = ensureRockClearance(pos, track, 1.7);

    // keep the sim's own aim point (the look target at the original follow distance) so the pilot sits exactly where
    // the sim framed it, only larger
    const aim = vAdd(baseCam.pos, baseCam.fwd, rLen);
    const fwd = vNorm(vSub(aim, pos), baseCam.fwd);
    const upHint = vNorm(rotateAroundAxis(baseCam.up, fwd, bank * 0.10), baseCam.up);
    const basis = orthoBasis(fwd, upHint);
    return { pos, ...basis, fovYRad: clamp(ch.fov.x, CHASE_FOV_MIN, CHASE_FOV_MAX) };
  }

  enhanceCamera(baseCamera, simState = {}, track = null, dt = 1 / 60) {
    const safeDt = Number.isFinite(dt) && dt > 0 ? min(dt, 0.1) : 0;
    const mode = clamp((baseCamera?.mode ?? simState?.camMode ?? simState?.camera?.mode ?? 0) | 0, 0, 2);

    const rawPos = Array.isArray(baseCamera?.pos) ? baseCamera.pos : simState?.pos ?? [0, 0, 1465];
    const rawFwd = Array.isArray(baseCamera?.fwd) ? baseCamera.fwd : [0, 1, -0.25];
    const rawUp = Array.isArray(baseCamera?.up) ? baseCamera.up : [0, 0, 1];
    const rawFov = Number.isFinite(baseCamera?.fovYRad)
      ? baseCamera.fovYRad
      : Number.isFinite(baseCamera?.fovY)
        ? baseCamera.fovY
        : 1.05;
    const baseBasis = orthoBasis(rawFwd, rawUp);
    const baseCam = {
      pos: [rawPos[0], rawPos[1], rawPos[2]],
      ...baseBasis,
      fovYRad: clamp(rawFov, 0.35, 1.9),
    };

    const pilotPos = Array.isArray(simState?.pos)
      ? [simState.pos[0], simState.pos[1], simState.pos[2]]
      : baseCam.pos.slice();
    const s = Number.isFinite(simState?.s) ? simState.s : pilotPos[1];

    const jumped = this._lastS !== null && abs(s - this._lastS) > 200;
    const modeChanged = mode !== this._lastMode;
    const resetTracking = !this._initialized || modeChanged || jumped;

    if (Number.isFinite(simState?.t) && simState.t >= 0) {
      this._clock = simState.t;
    } else {
      this._clock += safeDt;
    }

    let out;
    if (mode === 2) {
      this._openingWeight = 0;
      out = this._computeTelephotoCamera(baseCam, simState, pilotPos, track, safeDt, resetTracking);
    } else {
      this._activeStation = null;
      this._wakeEnergy = 0;
      if (mode === 0) {
        const framed = this._frameChase(baseCam, simState, pilotPos, track, safeDt, resetTracking);
        const skipOpening = Boolean(simState?.thermal) || (Number.isFinite(simState?.t) && simState.t > 6.5);
        out = skipOpening ? ((this._openingWeight = 0), framed) : (this._computeOpeningCamera(framed, pilotPos, s, track) ?? framed);
      } else {
        this._openingWeight = 0;
        out = baseCam;
      }
      out = this._applyProxShakeAndGBreathe(out, simState, mode);
    }

    const finalBasis = orthoBasis(out.fwd, out.up);
    const pos = [out.pos[0], out.pos[1], out.pos[2]];

    let prevPos;
    let vel;
    if (resetTracking || !this._prevPos) {
      prevPos = Array.isArray(baseCamera?.prevPos) && mode !== 2 ? baseCamera.prevPos.slice() : pos.slice();
      vel = Array.isArray(baseCamera?.vel) && mode !== 2 ? baseCamera.vel.slice() : [0, 0, 0];
    } else {
      prevPos = this._prevPos.slice();
      vel = safeDt > 1e-6 ? vScale(vSub(pos, prevPos), 1 / safeDt) : [0, 0, 0];
    }

    this._prevPos = pos.slice();
    this._lastMode = mode;
    this._lastS = s;
    this._initialized = true;

    return {
      mode,
      pos,
      prevPos,
      vel,
      right: finalBasis.right,
      up: finalBasis.up,
      fwd: finalBasis.fwd,
      fovYRad: out.fovYRad,
    };
  }
}
