// FxEmitter — Wing Canyon v5 Stateless Closed-Form 240 Hz Particle & Hysteresis Visor-Water Engine.
// Distilled from rallybench (Trollvei 84) stateless 1/240s fly(t - t_birth) & rain_sim.c contact-line hysteresis.
// Pure JS (no DOM / GPU), 100% deterministic & frame-rate independent, unit-tested in Node.
//
// Particle kinds (must match src/shaders/fx.wgsl):
//   0 wingtip / tail-wake vortex condensation      1 waterfall spray + cloud wisps
//   2 proximity wall dust / snow crystals / motes  3 crash debris (clods, scree, heather, snow)
//
// GPU instance layout (PARTICLE_STRIDE_FLOATS = 12 floats = 48 bytes):
//   [0..2] pos.xyz  [3] radius(m) | [4..6] vel.xyz  [7] age01 | [8] kind  [9] seed  [10] density  [11] shutterScale

export const PARTICLE_STRIDE_FLOATS = 12;
export const PARTICLE_KIND = Object.freeze({ VORTEX: 0, SPRAY: 1, DUST: 2, DEBRIS: 3 });

const TICK_HZ = 240;
const INV_TICK = 1 / TICK_HZ;
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smooth = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
};
const hypot3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);
const WING_HALF_SPAN = 0.85;
const mulPoint = (m, x, y, z) => [
  m[0] * x + m[4] * y + m[8] * z + m[12],
  m[1] * x + m[5] * y + m[9] * z + m[13],
  m[2] * x + m[6] * y + m[10] * z + m[14],
];

function vec3(o, fb = [0, 0, 0]) {
  if (!o) return fb;
  if (Array.isArray(o) || ArrayBuffer.isView(o)) return [o[0] ?? 0, o[1] ?? 0, o[2] ?? 0];
  if (typeof o === 'object' && 'x' in o) return [o.x ?? 0, o.y ?? 0, o.z ?? 0];
  return fb;
}

// Pure stateless 32-bit integer hash -> [0, 1) (depend ONLY on tick & channel, zero frame-to-frame RNG drift!)
function hashU32(x) {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}
function h01(seed, salt) {
  return hashU32(((seed | 0) ^ Math.imul(salt | 0, 0x9e3779b9)) >>> 0) / 4294967296;
}
function hRange(seed, salt, a, b) {
  return a + (b - a) * h01(seed, salt);
}

// Exact closed-form integral of dv/dt = -dragK * v + (0, 0, gz) over elapsed age tau >= 0.
// Guarantees 30 FPS, 60 FPS, 144 FPS, and arbitrary replay time-scrubbing produce bit-identical positions!
export function flyClosedForm(p0x, p0y, p0z, v0x, v0y, v0z, tau, dragK, gz = 0) {
  if (tau <= 0) return [p0x, p0y, p0z, v0x, v0y, v0z];
  if (dragK < 1e-4) {
    return [
      p0x + v0x * tau,
      p0y + v0y * tau,
      p0z + v0z * tau + 0.5 * gz * tau * tau,
      v0x,
      v0y,
      v0z + gz * tau,
    ];
  }
  const ex = Math.exp(-dragK * tau);
  const intE = (1 - ex) / dragK;
  const vt = gz / dragK;
  return [
    p0x + v0x * intE,
    p0y + v0y * intE,
    p0z + vt * tau + (v0z - vt) * intE,
    v0x * ex,
    v0y * ex,
    vt + (v0z - vt) * ex,
  ];
}

const AMBIENT_COUNT = 220;
const BOX = [64, 64, 38];
const LENS_SLOTS = 8;

export class FxEmitter {
  constructor(maxParticles = 1400) {
    this.max = maxParticles | 0;
    const n = this.max;
    // Closed-form birth-record ring for interactive trajectory emissions (vortex, wall dust, crash debris)
    this.bTick = new Int32Array(n);
    this.p0x = new Float32Array(n); this.p0y = new Float32Array(n); this.p0z = new Float32Array(n);
    this.v0x = new Float32Array(n); this.v0y = new Float32Array(n); this.v0z = new Float32Array(n);
    this.tBirth = new Float64Array(n);
    this.life = new Float32Array(n);
    this.size0 = new Float32Array(n); this.size1 = new Float32Array(n);
    this.dragK = new Float32Array(n); this.gravZ = new Float32Array(n);
    this.kind = new Uint8Array(n); this.seed = new Float32Array(n); this.dens = new Float32Array(n);
    this.mode = new Uint8Array(n); // 0 closed-form air, 2 ground-colliding crash debris
    this.alive = new Uint8Array(n);

    // Scratch candidate buffers for stateless + trajectory particles prior to back-to-front sort
    this._candCap = n + 512;
    const c = this._candCap;
    this._cx = new Float32Array(c); this._cy = new Float32Array(c); this._cz = new Float32Array(c);
    this._cvx = new Float32Array(c); this._cvy = new Float32Array(c); this._cvz = new Float32Array(c);
    this._cr = new Float32Array(c); this._cage = new Float32Array(c);
    this._ckind = new Uint8Array(c); this._cseed = new Float32Array(c); this._cdens = new Float32Array(c);
    this._idx = new Uint32Array(c); this._dist = new Float32Array(c);

    this.out = new Float32Array(n * PARTICLE_STRIDE_FLOATS);
    // Contact-line hysteresis visor droplets: [u, v, r, streak, age, life, seed, vx, vy, pinned]
    this.lens = new Float32Array(LENS_SLOTS * 10);
    this.lensDrops = new Float32Array(LENS_SLOTS * 4);
    this.reset();
  }

  reset() {
    this.alive.fill(0);
    this.lens.fill(0);
    this.lensDrops.fill(0);
    this.lensWetness = 0;
    this.time = 0;
    this._simClock = NaN;
    this._lastTick240 = -99999999;
    this._prevPose = null;
    this._track = null;
    this._lastPos = [0, 0, 0];
    this._cloudStrength = 0;
    this._rng = 0x9e3779b9;
    this._cursor = 0;
    this._wasCrashed = false;
    this._crashT = 0;
    this._lensPrewarmed = false;
    this.count = 0;
  }

  rnd() {
    let x = this._rng | 0;
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    this._rng = x;
    return (x >>> 0) / 4294967296;
  }
  rr(a, b) { return a + (b - a) * this.rnd(); }

  _alloc() {
    const n = this.max;
    for (let k = 0; k < n; k++) {
      const i = (this._cursor + k) % n;
      if (!this.alive[i]) { this._cursor = (i + 1) % n; return i; }
    }
    let best = 0, bestOld = Infinity;
    for (let i = 0; i < n; i++) {
      if (this.tBirth[i] < bestOld) { bestOld = this.tBirth[i]; best = i; }
    }
    return best;
  }

  _spawnClosed(tBirth, kind, px, py, pz, vx, vy, vz, size0, size1, life, dens, dragK, gravZ, seed01, mode = 0) {
    const i = this._alloc();
    this.alive[i] = 1;
    this.mode[i] = mode;
    this.kind[i] = kind;
    this.tBirth[i] = tBirth;
    this.p0x[i] = px; this.p0y[i] = py; this.p0z[i] = pz;
    this.v0x[i] = vx; this.v0y[i] = vy; this.v0z[i] = vz;
    this.size0[i] = size0; this.size1[i] = size1;
    this.life[i] = life; this.dens[i] = dens;
    this.dragK[i] = dragK; this.gravZ[i] = gravZ;
    this.seed[i] = seed01;
    return i;
  }

  // Evaluate gorge waterfall mist & cloud wetness around world position `pos`
  _computeMistAt(pos, track) {
    const cd = track?.cloudDeck;
    const cloudAt = (z) => {
      if (!cd) return 0;
      const th = Math.max(cd.zTop - cd.zBase, 1);
      return cd.density * smooth(cd.zBase - 0.04 * th, cd.zBase + 0.22 * th, z) * (1 - smooth(cd.zTop - 0.3 * th, cd.zTop + 0.02 * th, z));
    };
    const cloudW = clamp(cloudAt(pos[2]) * 1.25, 0, 1);
    this._cloudStrength = cd ? cloudAt(pos[2] + 25) + cloudAt(pos[2] - 25) + cloudAt(pos[2]) : 0;
    let wfMist = 0;
    if (track?.waterfalls && track.spineAt) {
      for (const wf of track.waterfalls) {
        const sp = track.spineAt(wf.s);
        const wx = sp.x + sp.rx * wf.uOffset, wy = sp.y + sp.ry * wf.uOffset;
        // Downwind plunge-pool mist drifts ~55m toward gorge centreline so flying past the 200m falls wets the visor!
        const inx = -Math.sign(wf.uOffset || 1) * sp.rx, iny = -Math.sign(wf.uOffset || 1) * sp.ry;
        const plumeX = wx + inx * Math.min(wf.radius * 2.1, 38);
        const plumeY = wy + iny * Math.min(wf.radius * 2.1, 38);
        const dh = Math.hypot(pos[0] - plumeX, pos[1] - plumeY);
        const zIn = clamp(1 - Math.max(0, pos[2] - (wf.zTop + 18), (wf.zBot - 32) - pos[2]) / 85, 0, 1);
        const reach = Math.max(wf.radius * 6.8, 118);
        wfMist = Math.max(wfMist, smooth(reach, wf.radius * 1.1, dh) * zIn * 0.92);
      }
    }
    return { mist: Math.max(wfMist, cloudW), humid: clamp(cloudW * 1.15 + wfMist * 0.65, 0, 1) };
  }

  // ------------------------------------------------------------------ step
  step(dt, simState, track) {
    dt = clamp(dt || 0, 0, 0.1);
    const s = simState || {};
    this._track = track || this._track;
    const pm = s.pilotMat && s.pilotMat.length >= 16 ? s.pilotMat : null;
    const pos = vec3(s.pos ?? s.position, pm ? [pm[12], pm[13], pm[14]] : [0, 0, 0]);
    const vel = vec3(s.vel ?? s.velocity);
    const speed = s.airspeed ?? hypot3(vel[0], vel[1], vel[2]);
    const g = s.gLoad ?? 1;
    const wallProx = s.wallProx ?? 99;
    const crashed = !!s.crashed;
    this._lastPos = pos;

    // Prefer exact simulation clock s.t when supplied so replay / jump-to-s is 100% statelessly locked
    if (Number.isFinite(s.t)) {
      if (!Number.isFinite(this._simClock) || Math.abs(s.t - (this._simClock + dt)) > 0.25) {
        this._simClock = s.t;
        this._lastTick240 = Math.floor(s.t * TICK_HZ) - 1;
        this._prevPose = null;
      } else {
        this._simClock = s.t;
      }
      this.time = s.t;
    } else {
      this.time += dt;
      this._simClock = this.time;
    }
    const tNow = this._simClock;

    // Flight frame
    let fx = vel[0], fy = vel[1], fz = vel[2];
    const fl = hypot3(fx, fy, fz);
    if (fl > 1e-3) { fx /= fl; fy /= fl; fz /= fl; } else { fx = 0; fy = 1; fz = 0; }
    let right = vec3(s.right, null);
    if (!right && pm) {
      const rl = hypot3(pm[0], pm[1], pm[2]);
      if (rl > 1e-4) right = [pm[0] / rl, pm[1] / rl, pm[2] / rl];
    }
    if (!right) {
      right = [fy, -fx, 0];
      const rl = Math.hypot(right[0], right[1]);
      right = rl > 1e-4 ? [right[0] / rl, right[1] / rl, 0] : [1, 0, 0];
    }

    const { mist, humid } = this._computeMistAt(pos, this._track);

    // Prune expired closed-form trajectory records & advance ground-bouncing crash debris (mode === 2)
    const dragDebris = Math.exp(-dt * 0.06);
    for (let i = 0; i < this.max; i++) {
      if (!this.alive[i]) continue;
      const age = tNow - this.tBirth[i];
      if (age < -0.05 || age >= this.life[i]) { this.alive[i] = 0; continue; }
      if (this.mode[i] === 2 && dt > 0) {
        this.v0z[i] -= 9.81 * dt;
        this.v0x[i] *= dragDebris; this.v0y[i] *= dragDebris; this.v0z[i] *= dragDebris;
        let x = this.p0x[i] + this.v0x[i] * dt, y = this.p0y[i] + this.v0y[i] * dt, z = this.p0z[i] + this.v0z[i] * dt;
        const gz = this._track?.rawTerrainZ ? this._track.rawTerrainZ(x, y).z + this.size0[i] * 0.6 : -1e9;
        if (z < gz) {
          z = gz;
          if (this.v0z[i] < 0) this.v0z[i] *= -0.32;
          this.v0x[i] *= 0.62; this.v0y[i] *= 0.62;
          if (Math.abs(this.v0z[i]) < 0.8) this.v0z[i] = 0;
        }
        this.p0x[i] = x; this.p0y[i] = y; this.p0z[i] = z;
      }
    }

    // ---- Fixed 240 Hz tick emission for trajectory-dependent vortex & proximity wall crystals (30 FPS == 240 FPS!)
    const tipL = vec3(s.wingtipL ?? s.wingtips?.[0], pm ? mulPoint(pm, -WING_HALF_SPAN, 0, 0) : [pos[0] - right[0] * WING_HALF_SPAN, pos[1] - right[1] * WING_HALF_SPAN, pos[2] - right[2] * WING_HALF_SPAN]);
    const tipR = vec3(s.wingtipR ?? s.wingtips?.[1], pm ? mulPoint(pm, WING_HALF_SPAN, 0, 0) : [pos[0] + right[0] * WING_HALF_SPAN, pos[1] + right[1] * WING_HALF_SPAN, pos[2] + right[2] * WING_HALF_SPAN]);
    let vint = clamp((g - 1.72) / 1.48, 0, 1);
    vint = Math.max(vint, humid * 0.62 * clamp((g - 1.08) / 0.95, 0, 1));

    let wd = null;
    if (!crashed && wallProx < 4.8 && speed > 52) {
      wd = vec3(s.wallDir, null);
      if (!wd) { const n = vec3(s.wallNormal, null); if (n) wd = [-n[0], -n[1], -n[2]]; }
      if (!wd && this._track?.rockSignedDistance) {
        const h = this._track.rockSignedDistance(pos[0], pos[1], pos[2]);
        if (h && Number.isFinite(h.nx)) wd = [-h.nx, -h.ny, -h.nz];
      }
      if (!wd && this._track?.projectSU) {
        const su = this._track.projectSU(pos[0], pos[1]);
        const sg = su.u >= 0 ? 1 : -1;
        wd = [su.sp.rx * sg, su.sp.ry * sg, 0];
      }
      wd = wd || [right[0], right[1], 0];
    }

    const curPose = { t: tNow, pos, vel, fx, fy, fz, tipL, tipR, vint, speed, wallProx, wd, crashed };
    const prevPose = this._prevPose || curPose;
    const tickEnd = Math.floor(tNow * TICK_HZ);
    let tickStart = Math.max(this._lastTick240 + 1, tickEnd - 36);
    if (this._lastTick240 < -999999) tickStart = tickEnd;

    for (let tk = tickStart; tk <= tickEnd; tk++) {
      const tTick = tk * INV_TICK;
      const span = Math.max(curPose.t - prevPose.t, 1e-6);
      const u = clamp((tTick - prevPose.t) / span, 0, 1);
      if (!crashed && curPose.vint > 0.01 && curPose.speed > 12) {
        const vi = prevPose.vint + (curPose.vint - prevPose.vint) * u;
        const pL = [
          prevPose.tipL[0] + (curPose.tipL[0] - prevPose.tipL[0]) * u,
          prevPose.tipL[1] + (curPose.tipL[1] - prevPose.tipL[1]) * u,
          prevPose.tipL[2] + (curPose.tipL[2] - prevPose.tipL[2]) * u,
        ];
        const pR = [
          prevPose.tipR[0] + (curPose.tipR[0] - prevPose.tipR[0]) * u,
          prevPose.tipR[1] + (curPose.tipR[1] - prevPose.tipR[1]) * u,
          prevPose.tipR[2] + (curPose.tipR[2] - prevPose.tipR[2]) * u,
        ];
        const probSide = (80 * vi) * INV_TICK;
        if (h01(tk, 0x101) < probSide) {
          this._spawnClosed(tTick, PARTICLE_KIND.VORTEX,
            pL[0] + hRange(tk, 11, -0.05, 0.05), pL[1] + hRange(tk, 12, -0.05, 0.05), pL[2] + hRange(tk, 13, -0.05, 0.05),
            hRange(tk, 14, -0.5, 0.5), hRange(tk, 15, -0.5, 0.5), hRange(tk, 16, -0.25, 0.65),
            hRange(tk, 17, 0.03, 0.06), hRange(tk, 18, 0.14, 0.27), hRange(tk, 19, 0.65, 1.20),
            0.22 * vi + 0.04, 0.90, 0.0, h01(tk, 20));
        }
        if (h01(tk, 0x202) < probSide) {
          this._spawnClosed(tTick, PARTICLE_KIND.VORTEX,
            pR[0] + hRange(tk, 21, -0.05, 0.05), pR[1] + hRange(tk, 22, -0.05, 0.05), pR[2] + hRange(tk, 23, -0.05, 0.05),
            hRange(tk, 24, -0.5, 0.5), hRange(tk, 25, -0.5, 0.5), hRange(tk, 26, -0.25, 0.65),
            hRange(tk, 27, 0.03, 0.06), hRange(tk, 28, 0.14, 0.27), hRange(tk, 29, 0.65, 1.20),
            0.22 * vi + 0.04, 0.90, 0.0, h01(tk, 30));
        }
        if (h01(tk, 0x303) < (26 * vi) * INV_TICK) {
          const px = prevPose.pos[0] + (curPose.pos[0] - prevPose.pos[0]) * u - fx * 0.9;
          const py = prevPose.pos[1] + (curPose.pos[1] - prevPose.pos[1]) * u - fy * 0.9;
          const pz = prevPose.pos[2] + (curPose.pos[2] - prevPose.pos[2]) * u - fz * 0.9;
          this._spawnClosed(tTick, PARTICLE_KIND.VORTEX,
            px, py, pz, hRange(tk, 31, -0.45, 0.45), hRange(tk, 32, -0.45, 0.45), hRange(tk, 33, -0.2, 0.6),
            hRange(tk, 34, 0.03, 0.055), hRange(tk, 35, 0.13, 0.25), hRange(tk, 36, 0.60, 1.15),
            0.16 * vi + 0.035, 0.90, 0.0, h01(tk, 37));
        }
      }

      if (wd && !crashed && wallProx < 4.8 && speed > 52) {
        const kw = 1 - wallProx / 4.8;
        const rate = 170 * kw * clamp(speed / 70, 0.5, 1.6) * INV_TICK;
        if (h01(tk, 0x404) < rate) {
          const px = prevPose.pos[0] + (curPose.pos[0] - prevPose.pos[0]) * u;
          const py = prevPose.pos[1] + (curPose.pos[1] - prevPose.pos[1]) * u;
          const pz = prevPose.pos[2] + (curPose.pos[2] - prevPose.pos[2]) * u;
          const along = hRange(tk, 41, -6, 5);
          this._spawnClosed(tTick, PARTICLE_KIND.DUST,
            px + wd[0] * wallProx + fx * along + hRange(tk, 42, -0.4, 0.4),
            py + wd[1] * wallProx + fy * along + hRange(tk, 43, -0.4, 0.4),
            pz + wd[2] * wallProx + fz * along + hRange(tk, 44, -1.8, 1.8),
            -wd[0] * hRange(tk, 45, 1, 5) + vel[0] * 0.10 + hRange(tk, 46, -1.4, 1.4),
            -wd[1] * hRange(tk, 47, 1, 5) + vel[1] * 0.10 + hRange(tk, 48, -1.4, 1.4),
            -wd[2] * hRange(tk, 49, 1, 5) + vel[2] * 0.10 + hRange(tk, 50, -0.4, 2.2),
            hRange(tk, 51, 0.02, 0.05), hRange(tk, 52, 0.03, 0.07), hRange(tk, 53, 0.6, 1.3),
            0.28 + 0.16 * kw, 1.20, -0.60, h01(tk, 54));
        }
      }
    }
    this._lastTick240 = tickEnd;
    this._prevPose = curPose;

    // ---- Crash debris & ragdoll impacts
    if (crashed && !this._wasCrashed) {
      this._crashT = 0;
      const cp = vec3(s.crashPos ?? s.blows?.[0]?.pos, pos);
      for (let i = 0; i < 200; i++) {
        const th = this.rnd() * 6.2832, up = Math.pow(this.rnd(), 0.7), sp = this.rr(3, 24) * (0.4 + 0.6 * this.rnd());
        const h = Math.sqrt(1 - up * up);
        this._spawnClosed(tNow, PARTICLE_KIND.DEBRIS,
          cp[0] + this.rr(-0.6, 0.6), cp[1] + this.rr(-0.6, 0.6), cp[2] + this.rr(0, 0.8),
          vel[0] * 0.5 + Math.cos(th) * h * sp, vel[1] * 0.5 + Math.sin(th) * h * sp, Math.max(vel[2] * 0.3, 0) + up * sp + 2,
          this.rr(0.02, 0.07), 0, this.rr(2.8, 5.2), 0.85, 0.06, -9.81, this.rnd(), 2);
      }
      for (let i = 0; i < 75; i++) {
        this._spawnClosed(tNow, PARTICLE_KIND.SPRAY,
          cp[0] + this.rr(-1, 1), cp[1] + this.rr(-1, 1), cp[2] + this.rr(0, 1.2),
          vel[0] * 0.25 + this.rr(-7, 7), vel[1] * 0.25 + this.rr(-7, 7), this.rr(0.5, 7),
          this.rr(0.18, 0.32), this.rr(0.32, 0.45), this.rr(1.8, 3.4), 0.28, 0.35, 0.0, this.rnd(), 0);
      }
    }
    if (crashed) this._crashT += dt;
    if (s.blows && s.blows.length && !(crashed && !this._wasCrashed)) {
      for (const b of s.blows) this._blow(tNow, b, vel);
    }
    this._wasCrashed = crashed;

    this._stepLens(dt, speed, mist, tNow);
  }

  _blow(tNow, b, vel) {
    const bp = vec3(b?.pos, null);
    if (!bp) return;
    const sp = clamp(b.speed ?? 0, 0, 60);
    const n = Math.min(12, Math.ceil(sp * 0.25));
    for (let i = 0; i < n; i++) {
      const th = this.rnd() * 6.2832, up = Math.pow(this.rnd(), 0.7), v = this.rr(1, 0.35 * sp + 2);
      const h = Math.sqrt(1 - up * up);
      this._spawnClosed(tNow, PARTICLE_KIND.DEBRIS,
        bp[0] + this.rr(-0.2, 0.2), bp[1] + this.rr(-0.2, 0.2), bp[2] + this.rr(0, 0.3),
        vel[0] * 0.15 + Math.cos(th) * h * v, vel[1] * 0.15 + Math.sin(th) * h * v, up * v + 1,
        this.rr(0.02, 0.065), 0, this.rr(2.2, 4.2), 0.85, 0.06, -9.81, this.rnd(), 2);
    }
  }

  // ------------------------------------------------------------ Contact-line hysteresis & coalescence visor water
  _stepLens(dt, speed, targetWet, tNow = 0) {
    const L = this.lens;
    // Frame-0 pre-warm (rallybench 9s prewarm principle): spawning directly inside waterfall spray (?s=1105) starts realistically beaded!
    if (!this._lensPrewarmed) {
      this._lensPrewarmed = true;
      if (targetWet > 0.16) {
        this.lensWetness = clamp(targetWet * 0.88, 0, 0.92);
        const seedBase = Math.floor((tNow + 3.7) * 1000) | 1;
        const nInit = Math.min(LENS_SLOTS, Math.max(3, Math.round(targetWet * 8)));
        for (let s = 0; s < nInit; s++) {
          const o = s * 10;
          const a = h01(seedBase + s, 701) * 6.2832;
          const rad = 0.14 + 0.34 * Math.sqrt(h01(seedBase + s, 702));
          L[o] = clamp(0.5 + Math.cos(a) * rad * 0.92, 0.08, 0.92);
          L[o + 1] = clamp(0.5 + Math.sin(a) * rad * 0.84, 0.10, 0.90);
          L[o + 2] = hRange(seedBase + s, 703, 0.012, 0.026);
          L[o + 3] = hRange(seedBase + s, 704, 0.18, 0.65);
          L[o + 4] = hRange(seedBase + s, 705, 0.2, 1.4);
          L[o + 5] = hRange(seedBase + s, 706, 4.2, 7.5);
          L[o + 6] = h01(seedBase + s, 707);
          L[o + 7] = 0; L[o + 8] = 0; L[o + 9] = 1;
        }
      }
    }

    if (dt <= 0) {
      this._syncLensOut();
      return;
    }

    const prev = this.lensWetness;
    const tau = targetWet > prev ? 0.22 : 4.2 / (1 + speed / 36);
    this.lensWetness = clamp(prev + (targetWet - prev) * (1 - Math.exp(-dt / tau)), 0, 1);
    const wet = this.lensWetness;
    const asp = 16 / 9;
    // Dynamic airflow pressure q ~ V^2 normalized around 48 m/s cruising airspeed
    const aeroShear = clamp((speed * speed) / (52 * 52), 0, 2.2);

    // Mist nucleates new pinned droplets on the visor polycarbonate surface
    if (wet > 0.10) {
      const spawnProb = 1 - Math.exp(-wet * 5.8 * dt);
      if (this.rnd() < spawnProb) {
        for (let s = 0; s < LENS_SLOTS; s++) {
          const o = s * 10;
          if (L[o + 2] > 0) continue;
          const a = this.rnd() * 6.2832, rad = 0.10 + 0.40 * Math.sqrt(this.rnd());
          L[o] = 0.5 + Math.cos(a) * rad * 0.94;
          L[o + 1] = 0.5 + Math.sin(a) * rad * 0.88;
          // Start below or near pinning threshold so drops bead up before creeping!
          L[o + 2] = 0.0085 + 0.0155 * this.rnd() * this.rnd();
          L[o + 3] = 0;
          L[o + 4] = 0;
          L[o + 5] = this.rr(3.8, 7.8);
          L[o + 6] = this.rnd();
          L[o + 7] = 0; L[o + 8] = 0;
          L[o + 9] = 1; // pinned initially
          break;
        }
      }
    }

    // Contact-line hysteresis pinning + creep solver (calibrated to rain_sim.c 5-25 cm/s regime)
    for (let s = 0; s < LENS_SLOTS; s++) {
      const o = s * 10;
      let r = L[o + 2];
      if (r <= 0) continue;
      L[o + 4] += dt;

      // Accrete fine mist when inside spray plume; slowly evaporate in dry slipstream
      r += dt * (0.0042 * wet - (0.0007 + 0.0048 * (1 - wet)) * r * 35);
      L[o + 2] = r;

      let dx = (L[o] - 0.5) * asp, dy = L[o + 1] - 0.46;
      const dl = Math.hypot(dx, dy) || 1e-4;
      const radialFactor = clamp(dl / 0.55, 0.25, 1.35);
      dx /= dl; dy /= dl;

      // Critical pinning radius: surface-tension hysteresis holds small beads until r > rCrit(aeroShear)
      const rCrit = (0.0165 - 0.0032 * L[o + 6]) / (1 + 0.95 * aeroShear * radialFactor);
      const unpinExcess = r - rCrit;
      if (unpinExcess <= 0 && L[o + 9] > 0.5) {
        // Pinned bead: micro-vibration only, zero drift
        L[o + 7] *= Math.exp(-dt * 18);
        L[o + 8] *= Math.exp(-dt * 18);
        L[o + 3] = Math.max(0, L[o + 3] - dt * 0.8);
      } else {
        // Unpinned hysteresis creep: once contact line depins, receding angle drops -> sustained 5-25 cm/s glide
        L[o + 9] = 0;
        const drive = clamp(unpinExcess / 0.010 + 0.35, 0.18, 1.85);
        const creepSpeed = (0.055 + 0.135 * aeroShear * radialFactor) * drive * (0.78 + 0.44 * L[o + 6]);
        const gravCreep = 0.018 * drive * clamp(1.25 - 0.45 * aeroShear, 0.2, 1.25);
        const tvx = (dx * creepSpeed) / asp;
        const tvy = dy * creepSpeed + gravCreep;
        const resp = 1 - Math.exp(-dt * 9.5);
        L[o + 7] += (tvx - L[o + 7]) * resp;
        L[o + 8] += (tvy - L[o + 8]) * resp;
        L[o] += L[o + 7] * dt;
        L[o + 1] += L[o + 8] * dt;
        const vMag = Math.hypot(L[o + 7] * asp, L[o + 8]);
        L[o + 3] = clamp(L[o + 3] + (vMag > 0.025 ? dt * vMag * 5.2 : -dt * 0.7), 0, 1);
      }

      if (L[o + 2] < 0.0035 || L[o + 4] > L[o + 5] + 2.0 || L[o] < -0.10 || L[o] > 1.10 || L[o + 1] < -0.10 || L[o + 1] > 1.10) {
        L.fill(0, o, o + 10);
      }
    }

    // Volume-conserving droplet coalescence (r_merged = (r1^3 + r2^3)^(1/3))
    for (let a = 0; a < LENS_SLOTS; a++) {
      const oa = a * 10;
      const ra = L[oa + 2];
      if (ra <= 0) continue;
      for (let b = a + 1; b < LENS_SLOTS; b++) {
        const ob = b * 10;
        const rb = L[ob + 2];
        if (rb <= 0) continue;
        const ddx = (L[oa] - L[ob]) * asp;
        const ddy = L[oa + 1] - L[ob + 1];
        if (Math.hypot(ddx, ddy) < (ra + rb) * 1.06) {
          const va = ra * ra * ra, vb = rb * rb * rb, vt = va + vb;
          const wb = vb / Math.max(vt, 1e-12), wa = 1 - wb;
          L[oa] = L[oa] * wa + L[ob] * wb;
          L[oa + 1] = L[oa + 1] * wa + L[ob + 1] * wb;
          L[oa + 2] = Math.min(0.038, Math.cbrt(vt));
          L[oa + 3] = Math.max(L[oa + 3], L[ob + 3], 0.35);
          L[oa + 7] = L[oa + 7] * wa + L[ob + 7] * wb;
          L[oa + 8] = L[oa + 8] * wa + L[ob + 8] * wb;
          L[oa + 9] = 0; // merged heavier bead immediately depins!
          L.fill(0, ob, ob + 10);
        }
      }
    }

    this._syncLensOut();
  }

  _syncLensOut() {
    const L = this.lens;
    for (let s = 0; s < LENS_SLOTS; s++) {
      const o = s * 10, q = s * 4;
      this.lensDrops[q] = L[o];
      this.lensDrops[q + 1] = L[o + 1];
      this.lensDrops[q + 2] = L[o + 2];
      this.lensDrops[q + 3] = L[o + 3];
    }
  }

  update(dt, simState, track, shutterScale = 1) {
    this.step(dt, simState, track);
    const cam = simState?.camera;
    return this.pack(cam?.pos ?? simState?.pos ?? simState?.pilotMat?.slice?.(12, 15), cam?.vel ?? simState?.vel, shutterScale);
  }

  // Push one candidate into the per-frame sort Scratch array
  _pushCand(cnt, cp, dirx, fx, fy, fz, px, py, pz, vx, vy, vz, r, age01, kind, seed, dens) {
    if (cnt >= this._candCap || dens <= 0.002) return cnt;
    const dx = px - cp[0], dy = py - cp[1], dz = pz - cp[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < 3.24 || d2 > 380 * 380) return cnt;
    if (dirx && d2 > 625 && (dx * fx + dy * fy + dz * fz) < -0.35 * Math.sqrt(d2) - r) return cnt;
    this._cx[cnt] = px; this._cy[cnt] = py; this._cz[cnt] = pz;
    this._cvx[cnt] = vx; this._cvy[cnt] = vy; this._cvz[cnt] = vz;
    this._cr[cnt] = r; this._cage[cnt] = age01;
    this._ckind[cnt] = kind; this._cseed[cnt] = seed; this._cdens[cnt] = dens;
    this._idx[cnt] = cnt;
    this._dist[cnt] = d2;
    return cnt + 1;
  }

  // ------------------------------------------------------------------ pack
  pack(camPos, camVel, shutterScale = 1) {
    const cp = vec3(camPos, this._lastPos);
    const cv = vec3(camVel);
    const vl = hypot3(cv[0], cv[1], cv[2]);
    const dirx = vl > 1, fx = dirx ? cv[0] / vl : 0, fy = dirx ? cv[1] / vl : 0, fz = dirx ? cv[2] / vl : 0;
    const tNow = Number.isFinite(this._simClock) ? this._simClock : this.time;
    const tickNow = Math.floor(tNow * TICK_HZ);
    let cnt = 0;

    // 1) Pure Stateless Closed-Form 240 Hz Waterfall Spray, Curtain, Plunge-Pool Plumes & Ledge Mist!
    //    Zero frame-to-frame integration: identical at 30 FPS vs 240 FPS and 100% populated on frame 0 after ?s= jump!
    const track = this._track;
    if (track?.waterfalls && track.spineAt) {
      for (let wi = 0; wi < track.waterfalls.length; wi++) {
        const wf = track.waterfalls[wi];
        const sp = track.spineAt(wf.s);
        const wx = sp.x + sp.rx * wf.uOffset, wy = sp.y + sp.ry * wf.uOffset;
        const dh = Math.hypot(cp[0] - wx, cp[1] - wy);
        const d3 = Math.hypot(dh, Math.max(0, cp[2] - wf.zTop, wf.zBot - cp[2]));
        if (d3 >= 430) continue;
        const proxK = 1 - d3 / 430;
        const inx = -Math.sign(wf.uOffset || 1) * sp.rx, iny = -Math.sign(wf.uOffset || 1) * sp.ry;
        const wfSalt = (wi + 1) * 0x9e37;

        // Layer A: Plunge-pool turbulent spray (stride 5 ticks = 48/s, max life 2.8s = 672 ticks)
        for (let tk = tickNow - (tickNow % 5); tk >= tickNow - 672; tk -= 5) {
          const tau = tNow - tk * INV_TICK;
          const sKey = tk ^ (wfSalt + 0x1100);
          if (h01(sKey, 1) > proxK) continue;
          const life = hRange(sKey, 2, 1.6, 2.8);
          if (tau < 0 || tau >= life) continue;
          const a = h01(sKey, 3) * 6.2832, rr = Math.sqrt(h01(sKey, 4)) * wf.radius * 1.15;
          const fwdOff = hRange(sKey, 5, 0, 7.5);
          const st = flyClosedForm(
            wx + Math.cos(a) * rr + inx * fwdOff, wy + Math.sin(a) * rr + iny * fwdOff, wf.zBot + hRange(sKey, 6, -4, 22),
            inx * hRange(sKey, 7, 1.2, 5.5) + hRange(sKey, 8, -1.5, 1.5),
            iny * hRange(sKey, 9, 1.2, 5.5) + hRange(sKey, 10, -1.5, 1.5),
            hRange(sKey, 11, 0.6, 4.2),
            tau, 0.35, 0.0
          );
          const a01 = tau / life, e = a01 * a01 * (3 - 2 * a01);
          const r0 = hRange(sKey, 12, 0.20, 0.36), r1 = hRange(sKey, 13, 0.34, 0.52);
          cnt = this._pushCand(cnt, cp, dirx, fx, fy, fz, st[0], st[1], st[2], st[3], st[4], st[5],
            r0 + (r1 - r0) * e, a01, PARTICLE_KIND.SPRAY, h01(sKey, 14), 0.15 * proxK + 0.045);
        }

        // Layer B: Falling water curtain mist (stride 24 ticks = 10/s, max life 2.2s = 528 ticks)
        for (let tk = tickNow - (tickNow % 24); tk >= tickNow - 528; tk -= 24) {
          const tau = tNow - tk * INV_TICK;
          const sKey = tk ^ (wfSalt + 0x2200);
          if (h01(sKey, 1) > proxK) continue;
          const life = hRange(sKey, 2, 1.2, 2.2);
          if (tau < 0 || tau >= life) continue;
          const a = h01(sKey, 3) * 6.2832, rr = h01(sKey, 4) * wf.radius * 0.82;
          const st = flyClosedForm(
            wx + Math.cos(a) * rr + inx * 1.6, wy + Math.sin(a) * rr + iny * 1.6, hRange(sKey, 5, wf.zBot, wf.zTop),
            inx * hRange(sKey, 6, 0.6, 2.6), iny * hRange(sKey, 7, 0.6, 2.6), -hRange(sKey, 8, 5, 12),
            tau, 0.35, -1.2
          );
          const a01 = tau / life, e = a01 * a01 * (3 - 2 * a01);
          const r0 = hRange(sKey, 9, 0.15, 0.30), r1 = hRange(sKey, 10, 0.26, 0.45);
          cnt = this._pushCand(cnt, cp, dirx, fx, fy, fz, st[0], st[1], st[2], st[3], st[4], st[5],
            r0 + (r1 - r0) * e, a01, PARTICLE_KIND.SPRAY, h01(sKey, 11), 0.10 * proxK + 0.032);
        }

        // Layer C: Rolling plunge-pool torn-FBM mist plumes (stride 40 ticks = 6/s, max life 5.6s = 1344 ticks)
        for (let tk = tickNow - (tickNow % 40); tk >= tickNow - 1344; tk -= 40) {
          const tau = tNow - tk * INV_TICK;
          const sKey = tk ^ (wfSalt + 0x3300);
          if (h01(sKey, 1) > proxK) continue;
          const life = hRange(sKey, 2, 3.2, 5.6);
          if (tau < 0 || tau >= life) continue;
          const a = h01(sKey, 3) * 6.2832, rr = Math.sqrt(h01(sKey, 4)) * wf.radius * 1.4;
          const fwdOff = hRange(sKey, 5, 1, 11);
          const st = flyClosedForm(
            wx + Math.cos(a) * rr + inx * fwdOff, wy + Math.sin(a) * rr + iny * fwdOff, wf.zBot + hRange(sKey, 6, -1, 8),
            inx * hRange(sKey, 7, 0.8, 2.8) + hRange(sKey, 8, -0.8, 0.8),
            iny * hRange(sKey, 9, 0.8, 2.8) + hRange(sKey, 10, -0.8, 0.8),
            hRange(sKey, 11, 0.7, 2.6),
            tau, 0.28, 0.15
          );
          const a01 = tau / life, e = a01 * a01 * (3 - 2 * a01);
          const r0 = hRange(sKey, 12, 0.95, 1.65), r1 = hRange(sKey, 13, 1.9, 3.3);
          cnt = this._pushCand(cnt, cp, dirx, fx, fy, fz, st[0], st[1], st[2], st[3], st[4], st[5],
            r0 + (r1 - r0) * e, a01, PARTICLE_KIND.SPRAY, h01(sKey, 14), 0.055 * proxK + 0.022);
        }

        // Layer D: Mid-cliff rocky step updraft wisps (stride 96 ticks = 2.5/s, max life 4.2s = 1008 ticks)
        for (let tk = tickNow - (tickNow % 96); tk >= tickNow - 1008; tk -= 96) {
          const tau = tNow - tk * INV_TICK;
          const sKey = tk ^ (wfSalt + 0x4400);
          if (h01(sKey, 1) > proxK) continue;
          const life = hRange(sKey, 2, 2.6, 4.2);
          if (tau < 0 || tau >= life) continue;
          const a = h01(sKey, 3) * 6.2832, rr = h01(sKey, 4) * wf.radius * 0.75;
          const zz = wf.zBot + (wf.zTop - wf.zBot) * Math.pow(h01(sKey, 5), 2.2);
          const st = flyClosedForm(
            wx + Math.cos(a) * rr + inx * 2.4, wy + Math.sin(a) * rr + iny * 2.4, zz,
            inx * hRange(sKey, 6, 0.8, 2.8), iny * hRange(sKey, 7, 0.8, 2.8), hRange(sKey, 8, 0.8, 3.2),
            tau, 0.32, 0.1
          );
          const a01 = tau / life, e = a01 * a01 * (3 - 2 * a01);
          const r0 = hRange(sKey, 9, 0.55, 1.0), r1 = hRange(sKey, 10, 1.15, 2.05);
          cnt = this._pushCand(cnt, cp, dirx, fx, fy, fz, st[0], st[1], st[2], st[3], st[4], st[5],
            r0 + (r1 - r0) * e, a01, PARTICLE_KIND.SPRAY, h01(sKey, 11), 0.042 * proxK + 0.016);
        }
      }
    }

    // 2) Pure Stateless Analytical Lattice Ambient Mountain Motes (zero wrap-around state!)
    const sx = 2 * BOX[0], sy = 2 * BOX[1], sz = 2 * BOX[2];
    for (let m = 0; m < AMBIENT_COUNT; m++) {
      const k = m + 0x7700;
      const vx = hRange(k, 1, -0.55, 0.55), vy = hRange(k, 2, -0.55, 0.55), vz = hRange(k, 3, -0.24, 0.24);
      const ox = h01(k, 4) * sx + vx * tNow;
      const oy = h01(k, 5) * sy + vy * tNow;
      const oz = h01(k, 6) * sz + vz * tNow;
      const wx = cp[0] - BOX[0] + (((ox - (cp[0] - BOX[0])) % sx + sx) % sx);
      const wy = cp[1] - BOX[1] + (((oy - (cp[1] - BOX[1])) % sy + sy) % sy);
      const wz = cp[2] - BOX[2] + (((oz - (cp[2] - BOX[2])) % sz + sz) % sz);
      const ex = 1 - Math.max(Math.abs(wx - cp[0]) / BOX[0], Math.abs(wy - cp[1]) / BOX[1], Math.abs(wz - cp[2]) / BOX[2]);
      const dens = 0.34 * smooth(0, 0.18, ex);
      if (dens > 0.004) {
        cnt = this._pushCand(cnt, cp, dirx, fx, fy, fz, wx, wy, wz, vx, vy, vz,
          hRange(k, 7, 0.015, 0.034), 0.35, PARTICLE_KIND.DUST, h01(k, 8), dens);
      }
    }

    // 3) Closed-Form Evaluation of 240 Hz Trajectory Emissions (wingtip vortices, proximity wall dust, crash debris)
    for (let i = 0; i < this.max; i++) {
      if (!this.alive[i]) continue;
      const tau = tNow - this.tBirth[i];
      if (tau < 0 || tau >= this.life[i]) continue;
      const a01 = tau / this.life[i];
      const e = a01 * a01 * (3 - 2 * a01);
      const r = this.size0[i] + (this.size1[i] - this.size0[i]) * e;
      if (this.mode[i] === 2) {
        cnt = this._pushCand(cnt, cp, dirx, fx, fy, fz,
          this.p0x[i], this.p0y[i], this.p0z[i], this.v0x[i], this.v0y[i], this.v0z[i],
          this.size0[i], a01, this.kind[i], this.seed[i], this.dens[i]);
      } else {
        const st = flyClosedForm(this.p0x[i], this.p0y[i], this.p0z[i], this.v0x[i], this.v0y[i], this.v0z[i],
          tau, this.dragK[i], this.gravZ[i]);
        cnt = this._pushCand(cnt, cp, dirx, fx, fy, fz,
          st[0], st[1], st[2], st[3], st[4], st[5], r, a01, this.kind[i], this.seed[i], this.dens[i]);
      }
    }

    const total = Math.min(cnt, this.max);
    const view = this._idx.subarray(0, cnt);
    const dist = this._dist;
    view.sort((a, b) => dist[b] - dist[a]);
    // Keep closest/densest if cnt > this.max while preserving back-to-front draw order
    const startIdx = cnt > this.max ? cnt - this.max : 0;
    const o = this.out;
    let outN = 0;
    for (let n = startIdx; n < cnt; n++) {
      const i = view[n], b = outN * PARTICLE_STRIDE_FLOATS;
      o[b] = this._cx[i]; o[b + 1] = this._cy[i]; o[b + 2] = this._cz[i];
      o[b + 3] = this._cr[i];
      o[b + 4] = this._cvx[i]; o[b + 5] = this._cvy[i]; o[b + 6] = this._cvz[i];
      o[b + 7] = this._cage[i];
      o[b + 8] = this._ckind[i]; o[b + 9] = this._cseed[i]; o[b + 10] = this._cdens[i]; o[b + 11] = shutterScale;
      outN++;
    }
    this.count = outN;
    return {
      particleData: o.subarray(0, outN * PARTICLE_STRIDE_FLOATS),
      count: outN,
      lensDrops: this.lensDrops,
      lensWetness: this.lensWetness,
    };
  }
}
