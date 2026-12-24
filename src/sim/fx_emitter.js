// FxEmitter — CPU side of the Wing Canyon particle + lens-water system.
// Owner: feat/optics-postfx. Pure JS (no DOM / GPU), deterministic (seeded) so it is unit-testable in Node.
//
// Particle kinds (must match src/shaders/fx.wgsl):
//   0 wingtip / tail-wake vortex condensation      1 waterfall spray + cloud wisps
//   2 proximity wall dust / snow crystals / motes  3 crash debris (clods, scree, heather, snow)
//
// GPU instance layout (PARTICLE_STRIDE_FLOATS = 12 floats = 48 bytes):
//   [0..2] pos.xyz  [3] radius(m) | [4..6] vel.xyz  [7] age01 | [8] kind  [9] seed  [10] density  [11] shutterScale
//
// simState fields read (FlightSim.view() output, all optional with sane fallbacks):
//   pos|position, vel|velocity, airspeed, gLoad, wallProx, crashed, blows[{pos,speed,..}], camera{pos,vel},
//   pilotMat (column-major body->world: col0 = right, col1 = forward, col2 = up, col3 = pos) -> right axis and
//   wingtips are derived from it (explicit right / wingtipL / wingtipR / wingtips[] still win when supplied).
//   Wall direction: wallDir | wallNormal | track.rockSignedDistance(pos) normal | track.projectSU fallback.
//   Crash origin: crashPos | blows[0].pos | pos.

export const PARTICLE_STRIDE_FLOATS = 12;
export const PARTICLE_KIND = Object.freeze({ VORTEX: 0, SPRAY: 1, DUST: 2, DEBRIS: 3 });

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smooth = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0 || 1e-6), 0, 1); return t * t * (3 - 2 * t); };
const hypot3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);
const WING_HALF_SPAN = 0.85; // m, arm-wing tip in pilot-local X
const mulPoint = (m, x, y, z) => [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];

function vec3(o, fb = [0, 0, 0]) {
  if (!o) return fb;
  if (Array.isArray(o) || ArrayBuffer.isView(o)) return [o[0] ?? 0, o[1] ?? 0, o[2] ?? 0];
  if (typeof o === 'object' && 'x' in o) return [o.x ?? 0, o.y ?? 0, o.z ?? 0];
  return fb;
}

const AMBIENT_COUNT = 260;
const BOX = [64, 64, 38]; // half extents of the camera-following mote box (m)
const LENS_SLOTS = 8;

export class FxEmitter {
  constructor(maxParticles = 1400) {
    this.max = maxParticles | 0;
    const n = this.max;
    this.px = new Float32Array(n); this.py = new Float32Array(n); this.pz = new Float32Array(n);
    this.vx = new Float32Array(n); this.vy = new Float32Array(n); this.vz = new Float32Array(n);
    this.age = new Float32Array(n); this.life = new Float32Array(n);
    this.size0 = new Float32Array(n); this.size1 = new Float32Array(n);
    this.kind = new Uint8Array(n); this.seed = new Float32Array(n); this.dens = new Float32Array(n);
    this.mode = new Uint8Array(n);   // 0 normal, 1 ambient mote (wraps, immortal), 2 debris (gravity + ground)
    this.alive = new Uint8Array(n);
    this.out = new Float32Array(n * PARTICLE_STRIDE_FLOATS);
    this._idx = new Uint32Array(n);
    this._dist = new Float32Array(n);
    this.lens = new Float32Array(LENS_SLOTS * 9); // x,y,r,streak,age,life,seed,vx,vy
    this.lensDrops = new Float32Array(LENS_SLOTS * 4);
    this.reset();
  }

  reset() {
    this.alive.fill(0);
    this.lens.fill(0);
    this.lensDrops.fill(0);
    this.lensWetness = 0;
    this.time = 0;
    this._rng = 0x9e3779b9;
    this._cursor = 0;
    this._acc = { tipL: 0, tipR: 0, tail: 0, wall: 0, wallPuff: 0, spray: 0, curtain: 0, plume: 0, ledge: 0, wisp: 0, crash: 0, drop: 0 };
    this._motesInit = false;
    this._wasCrashed = false;
    this._crashT = 0;
    this.count = 0;
  }

  // -------------------------------------------------------------- rng / pool
  rnd() { // xorshift32 -> [0,1)
    let x = this._rng | 0;
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    this._rng = x;
    return ((x >>> 0) / 4294967296);
  }
  rr(a, b) { return a + (b - a) * this.rnd(); }

  _alloc() {
    const n = this.max;
    for (let k = 0; k < n; k++) {
      const i = (this._cursor + k) % n;
      if (!this.alive[i]) { this._cursor = (i + 1) % n; return i; }
    }
    // pool full: recycle the oldest non-ambient particle
    let best = -1, bestAge = -1;
    for (let i = 0; i < n; i++) {
      if (this.mode[i] === 1) continue;
      const a = this.age[i] / this.life[i];
      if (a > bestAge) { bestAge = a; best = i; }
    }
    return best;
  }

  _spawn(kind, px, py, pz, vx, vy, vz, size0, size1, life, dens, mode = 0) {
    const i = this._alloc();
    if (i < 0) return -1;
    this.alive[i] = 1; this.kind[i] = kind; this.mode[i] = mode;
    this.px[i] = px; this.py[i] = py; this.pz[i] = pz;
    this.vx[i] = vx; this.vy[i] = vy; this.vz[i] = vz;
    this.size0[i] = size0; this.size1[i] = size1;
    this.age[i] = 0; this.life[i] = life; this.dens[i] = dens; this.seed[i] = this.rnd();
    return i;
  }

  _burst(rate, key, dt) { // stochastic-free fractional emission accumulator
    const a = (this._acc[key] += rate * dt);
    const n = Math.floor(a);
    this._acc[key] = a - n;
    return n;
  }

  // ------------------------------------------------------------------ step
  step(dt, simState, track) {
    dt = clamp(dt || 0, 0, 0.1);
    const s = simState || {};
    const pm = s.pilotMat && s.pilotMat.length >= 16 ? s.pilotMat : null;
    const pos = vec3(s.pos ?? s.position, pm ? [pm[12], pm[13], pm[14]] : [0, 0, 0]);
    const vel = vec3(s.vel ?? s.velocity);
    const speed = s.airspeed ?? hypot3(vel[0], vel[1], vel[2]);
    const g = s.gLoad ?? 1;
    const wallProx = s.wallProx ?? 99;
    const crashed = !!s.crashed;
    this.time += dt;

    // flight frame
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

    const cd = track?.cloudDeck;
    const cloudAt = (z) => {
      if (!cd) return 0;
      const th = Math.max(cd.zTop - cd.zBase, 1);
      return cd.density * smooth(cd.zBase - 0.04 * th, cd.zBase + 0.22 * th, z) * (1 - smooth(cd.zTop - 0.3 * th, cd.zTop + 0.02 * th, z));
    };
    const humid = clamp(cloudAt(pos[2]) * 1.3, 0, 1);

    this._updateParticles(dt, pos, track);
    if (!this._motesInit) { this._initMotes(pos); }

    // ---- kind 0: wingtip + tail-wake vortex condensation (high G or humid air)
    let vint = clamp((g - 1.75) / 1.5, 0, 1);
    vint = Math.max(vint, humid * 0.55 * clamp((g - 1.15) / 1.0, 0, 1));
    if (!crashed && vint > 0.01 && speed > 12) {
      const tipL = vec3(s.wingtipL ?? s.wingtips?.[0], pm ? mulPoint(pm, -WING_HALF_SPAN, 0, 0) : [pos[0] - right[0] * 0.85, pos[1] - right[1] * 0.85, pos[2] - right[2] * 0.85]);
      const tipR = vec3(s.wingtipR ?? s.wingtips?.[1], pm ? mulPoint(pm, WING_HALF_SPAN, 0, 0) : [pos[0] + right[0] * 0.85, pos[1] + right[1] * 0.85, pos[2] + right[2] * 0.85]);
      const nl = this._burst(80 * vint, 'tipL', dt), nr = this._burst(80 * vint, 'tipR', dt);
      for (let i = 0; i < nl; i++) this._vortex(tipL, vint);
      for (let i = 0; i < nr; i++) this._vortex(tipR, vint);
      const nt = this._burst(26 * vint, 'tail', dt);
      for (let i = 0; i < nt; i++) this._vortex([pos[0] - fx * 0.9, pos[1] - fy * 0.9, pos[2] - fz * 0.9], vint * 0.7);
    }

    // ---- kind 1: waterfall spray / curtain mist + cloud wisps; lens wetness sources
    let mist = 0;
    if (track?.waterfalls && track.spineAt) {
      for (const wf of track.waterfalls) {
        const sp = track.spineAt(wf.s);
        const wx = sp.x + sp.rx * wf.uOffset, wy = sp.y + sp.ry * wf.uOffset;
        const inx = -Math.sign(wf.uOffset || 1) * sp.rx, iny = -Math.sign(wf.uOffset || 1) * sp.ry; // toward canyon centre
        const dh = Math.hypot(pos[0] - wx, pos[1] - wy);
        const d3 = Math.hypot(dh, Math.max(0, pos[2] - wf.zTop, wf.zBot - pos[2]));
        if (d3 < 420) {
          const k = 1 - d3 / 420;
          const ns = this._burst(46 * k, 'spray', dt);
          for (let i = 0; i < ns; i++) {
            const a = this.rnd() * 6.2832, rr = Math.sqrt(this.rnd()) * wf.radius * 1.1;
            this._spawn(PARTICLE_KIND.SPRAY,
              wx + Math.cos(a) * rr + inx * this.rr(0, 6), wy + Math.sin(a) * rr + iny * this.rr(0, 6), wf.zBot + this.rr(-4, 22),
              inx * this.rr(1, 5) + this.rr(-1.5, 1.5), iny * this.rr(1, 5) + this.rr(-1.5, 1.5), this.rr(0.5, 4),
              this.rr(0.18, 0.34), this.rr(0.30, 0.45), this.rr(1.6, 2.8), 0.14 * k + 0.04);
          }
          const nc = this._burst(10 * k, 'curtain', dt);
          for (let i = 0; i < nc; i++) {
            const a = this.rnd() * 6.2832, rr = this.rnd() * wf.radius * 0.8;
            this._spawn(PARTICLE_KIND.SPRAY, wx + Math.cos(a) * rr + inx * 1.5, wy + Math.sin(a) * rr + iny * 1.5, this.rr(wf.zBot, wf.zTop),
              inx * this.rr(0.5, 2.5), iny * this.rr(0.5, 2.5), -this.rr(5, 12), this.rr(0.14, 0.28), this.rr(0.24, 0.42), this.rr(1.2, 2.2), 0.10 * k + 0.03);
          }
          // v3: living waterfall base mist. Slow, large, low-density torn-FBM plumes roll off the plunge pool and
          // cling to the rocky steps of the fall face (rendered by fx.wgsl kind 1 with the domain-warped shred + sun self-shadow).
          const npl = this._burst(5.5 * k, 'plume', dt);
          for (let i = 0; i < npl; i++) {
            const a = this.rnd() * 6.2832, rr = Math.sqrt(this.rnd()) * wf.radius * 1.35;
            this._spawn(PARTICLE_KIND.SPRAY,
              wx + Math.cos(a) * rr + inx * this.rr(1, 9), wy + Math.sin(a) * rr + iny * this.rr(1, 9), wf.zBot + this.rr(-1, 7),
              inx * this.rr(0.6, 2.2) + this.rr(-0.8, 0.8), iny * this.rr(0.6, 2.2) + this.rr(-0.8, 0.8), this.rr(0.6, 2.4),
              this.rr(0.9, 1.6), this.rr(1.8, 3.2), this.rr(3.2, 5.6), 0.05 * k + 0.02);
          }
          const nle = this._burst(2.4 * k, 'ledge', dt);
          for (let i = 0; i < nle; i++) {
            const a = this.rnd() * 6.2832, rr = this.rnd() * wf.radius * 0.7;
            const zz = wf.zBot + (wf.zTop - wf.zBot) * Math.pow(this.rnd(), 2.2);     // denser on the lower steps
            this._spawn(PARTICLE_KIND.SPRAY, wx + Math.cos(a) * rr + inx * 2.2, wy + Math.sin(a) * rr + iny * 2.2, zz,
              inx * this.rr(0.8, 2.6), iny * this.rr(0.8, 2.6), this.rr(0.8, 3.2),
              this.rr(0.55, 1.0), this.rr(1.1, 2.0), this.rr(2.6, 4.2), 0.04 * k + 0.015);
          }
        }
        const zIn = clamp(1 - Math.max(0, pos[2] - wf.zTop, wf.zBot - 20 - pos[2]) / 60, 0, 1);
        mist = Math.max(mist, smooth(wf.radius * 2.6, wf.radius * 0.7, dh) * zIn);
      }
    }
    // cloud wisps drifting in canyon air (inside / near the deck)
    const nearDeck = cd ? cloudAt(pos[2] + 25) + cloudAt(pos[2] - 25) + cloudAt(pos[2]) : 0;
    if (nearDeck > 0.02) {
      const nw = this._burst(7 * clamp(nearDeck, 0, 1.5), 'wisp', dt);
      for (let i = 0; i < nw; i++) {
        this._spawn(PARTICLE_KIND.SPRAY,
          pos[0] + this.rr(-110, 110), pos[1] + this.rr(-40, 150), pos[2] + this.rr(-45, 45),
          this.rr(-3, 3) + 3, this.rr(2, 7), this.rr(-0.8, 0.8),
          this.rr(0.20, 0.34), this.rr(0.32, 0.45), this.rr(2.6, 4.8), 0.06 + 0.06 * clamp(nearDeck, 0, 1));
      }
    }

    // ---- kind 2: proximity wall dust / snow crystals kicked off ledges
    if (!crashed && wallProx < 4.5 && speed > 55) {
      const k = 1 - wallProx / 4.5;
      let wd = vec3(s.wallDir, null);
      if (!wd) {
        const n = vec3(s.wallNormal, null);
        if (n) wd = [-n[0], -n[1], -n[2]];
      }
      if (!wd && track?.rockSignedDistance) {     // FlightSim does not export a wall direction: ask the rock SDF (outward normal)
        const h = track.rockSignedDistance(pos[0], pos[1], pos[2]);
        if (h && Number.isFinite(h.nx) && Number.isFinite(h.ny) && Number.isFinite(h.nz)) wd = [-h.nx, -h.ny, -h.nz];
      }
      if (!wd && track?.projectSU) {
        const su = track.projectSU(pos[0], pos[1]);
        const sg = su.u >= 0 ? 1 : -1;
        wd = [su.sp.rx * sg, su.sp.ry * sg, 0];
      }
      wd = wd || [right[0], right[1], 0];
      const rate = 170 * k * clamp(speed / 70, 0.5, 1.6);
      const nd = this._burst(rate, 'wall', dt);
      for (let i = 0; i < nd; i++) {
        const along = this.rr(-6, 5);
        this._spawn(PARTICLE_KIND.DUST,
          pos[0] + wd[0] * wallProx + fx * along + this.rr(-0.4, 0.4), pos[1] + wd[1] * wallProx + fy * along + this.rr(-0.4, 0.4), pos[2] + wd[2] * wallProx + fz * along + this.rr(-1.8, 1.8),
          -wd[0] * this.rr(1, 5) + vel[0] * 0.10 + this.rr(-1.4, 1.4), -wd[1] * this.rr(1, 5) + vel[1] * 0.10 + this.rr(-1.4, 1.4), -wd[2] * this.rr(1, 5) + vel[2] * 0.10 + this.rr(-0.4, 2.2),
          this.rr(0.02, 0.05), this.rr(0.03, 0.07), this.rr(0.6, 1.3), 0.28 + 0.16 * k);
      }
      const np = this._burst(rate * 0.06, 'wallPuff', dt);
      for (let i = 0; i < np; i++) {
        this._spawn(PARTICLE_KIND.SPRAY,
          pos[0] + wd[0] * wallProx + fx * this.rr(-5, 3), pos[1] + wd[1] * wallProx + fy * this.rr(-5, 3), pos[2] + wd[2] * wallProx + this.rr(-1.5, 1.5),
          -wd[0] * this.rr(0.5, 2) + vel[0] * 0.05, -wd[1] * this.rr(0.5, 2) + vel[1] * 0.05, this.rr(0, 1.2),
          this.rr(0.12, 0.22), this.rr(0.24, 0.42), this.rr(0.8, 1.4), 0.12 * k);
      }
    }

    // ---- kind 3 (+ puffs): crash debris, scree, torn heather / snow
    if (crashed && !this._wasCrashed) {
      this._crashT = 0;
      const cp = vec3(s.crashPos ?? s.blows?.[0]?.pos, pos);
      for (let i = 0; i < 230; i++) {
        const th = this.rnd() * 6.2832, up = Math.pow(this.rnd(), 0.7), sp = this.rr(3, 24) * (0.4 + 0.6 * this.rnd());
        const h = Math.sqrt(1 - up * up);
        const r = this.rnd();
        this._spawn(PARTICLE_KIND.DEBRIS, cp[0] + this.rr(-0.6, 0.6), cp[1] + this.rr(-0.6, 0.6), cp[2] + this.rr(0, 0.8),
          vel[0] * 0.5 + Math.cos(th) * h * sp, vel[1] * 0.5 + Math.sin(th) * h * sp, Math.max(vel[2] * 0.3, 0) + up * sp + 2,
          this.rr(0.02, 0.07) * (r > 0.92 ? 1.0 : 0.85), 0, this.rr(2.8, 5.2), 0.85, 2);
      }
      for (let i = 0; i < 90; i++) {
        this._spawn(PARTICLE_KIND.SPRAY, cp[0] + this.rr(-1, 1), cp[1] + this.rr(-1, 1), cp[2] + this.rr(0, 1.2),
          vel[0] * 0.25 + this.rr(-7, 7), vel[1] * 0.25 + this.rr(-7, 7), this.rr(0.5, 7),
          this.rr(0.18, 0.32), this.rr(0.32, 0.45), this.rr(1.8, 3.4), 0.28);
      }
    }
    if (crashed) {
      this._crashT += dt;
      if (this._crashT < 4.5) {
        const nd = this._burst(34 * (1 - this._crashT / 4.5), 'crash', dt);
        for (let i = 0; i < nd; i++) {
          this._spawn(PARTICLE_KIND.SPRAY, pos[0] + this.rr(-2, 2), pos[1] + this.rr(-2, 2), pos[2] + this.rr(0, 1.5),
            vel[0] * 0.08 + this.rr(-2.5, 2.5), vel[1] * 0.08 + this.rr(-2.5, 2.5), this.rr(0.4, 3.5),
            this.rr(0.16, 0.28), this.rr(0.28, 0.45), this.rr(1.6, 3.0), 0.22);
        }
      }
    }
    if (s.blows && s.blows.length && !(crashed && !this._wasCrashed)) {   // follow-up impacts of the ragdoll
      for (const b of s.blows) this._blow(b, vel);
    }
    this._wasCrashed = crashed;

    this._stepLens(dt, speed, Math.max(mist, clamp(cloudAt(pos[2]) * 1.15, 0, 1)));
  }

  // one ragdoll limb impact (FlightSim.blows[]: { part, surface, speed, pos, t })
  _blow(b, vel) {
    const bp = vec3(b?.pos, null);
    if (!bp) return;
    const sp = clamp(b.speed ?? 0, 0, 60);
    const n = Math.min(12, Math.ceil(sp * 0.25));
    for (let i = 0; i < n; i++) {
      const th = this.rnd() * 6.2832, up = Math.pow(this.rnd(), 0.7), v = this.rr(1, 0.35 * sp + 2);
      const h = Math.sqrt(1 - up * up);
      this._spawn(PARTICLE_KIND.DEBRIS, bp[0] + this.rr(-0.2, 0.2), bp[1] + this.rr(-0.2, 0.2), bp[2] + this.rr(0, 0.3),
        vel[0] * 0.15 + Math.cos(th) * h * v, vel[1] * 0.15 + Math.sin(th) * h * v, up * v + 1,
        this.rr(0.02, 0.065), 0, this.rr(2.2, 4.2), 0.85, 2);
    }
    if (sp > 6) {
      this._spawn(PARTICLE_KIND.SPRAY, bp[0], bp[1], bp[2] + 0.3, vel[0] * 0.05 + this.rr(-1, 1), vel[1] * 0.05 + this.rr(-1, 1), this.rr(0.4, 2),
        this.rr(0.16, 0.28), this.rr(0.28, 0.45), this.rr(1.2, 2.4), 0.16 + 0.002 * sp);
    }
  }

  _vortex(p, k) {
    this._spawn(PARTICLE_KIND.VORTEX, p[0] + this.rr(-0.06, 0.06), p[1] + this.rr(-0.06, 0.06), p[2] + this.rr(-0.06, 0.06),
      this.rr(-0.5, 0.5), this.rr(-0.5, 0.5), this.rr(-0.3, 0.7),
      this.rr(0.03, 0.06), this.rr(0.14, 0.28), this.rr(0.65, 1.25), 0.22 * k + 0.04);
  }

  _initMotes(pos) {
    this._motesInit = true;
    for (let i = 0; i < AMBIENT_COUNT; i++) {
      const j = this._spawn(PARTICLE_KIND.DUST,
        pos[0] + this.rr(-BOX[0], BOX[0]), pos[1] + this.rr(-BOX[1], BOX[1]), pos[2] + this.rr(-BOX[2], BOX[2]),
        this.rr(-0.6, 0.6), this.rr(-0.6, 0.6), this.rr(-0.25, 0.25),
        this.rr(0.015, 0.035), this.rr(0.015, 0.035), 1e9, 0.35, 1);
      if (j >= 0) this.age[j] = 0;
    }
  }

  _updateParticles(dt, anchor, track) {
    if (dt <= 0) return;
    const n = this.max;
    const drag = Math.exp(-dt * 0.06);
    for (let i = 0; i < n; i++) {
      if (!this.alive[i]) continue;
      const m = this.mode[i];
      if (m === 1) { // ambient motes wrap inside the camera-following box
        this.px[i] += this.vx[i] * dt; this.py[i] += this.vy[i] * dt; this.pz[i] += this.vz[i] * dt;
        const dx = this.px[i] - anchor[0], dy = this.py[i] - anchor[1], dz = this.pz[i] - anchor[2];
        if (dx > BOX[0]) this.px[i] -= 2 * BOX[0]; else if (dx < -BOX[0]) this.px[i] += 2 * BOX[0];
        if (dy > BOX[1]) this.py[i] -= 2 * BOX[1]; else if (dy < -BOX[1]) this.py[i] += 2 * BOX[1];
        if (dz > BOX[2]) this.pz[i] -= 2 * BOX[2]; else if (dz < -BOX[2]) this.pz[i] += 2 * BOX[2];
        continue;
      }
      this.age[i] += dt;
      if (this.age[i] >= this.life[i]) { this.alive[i] = 0; continue; }
      if (m === 2) { // debris: ballistic + ground contact
        this.vz[i] -= 9.81 * dt;
        this.vx[i] *= drag; this.vy[i] *= drag; this.vz[i] *= drag;
        let x = this.px[i] + this.vx[i] * dt, y = this.py[i] + this.vy[i] * dt, z = this.pz[i] + this.vz[i] * dt;
        const gz = track?.rawTerrainZ ? track.rawTerrainZ(x, y).z + this.size0[i] * 0.6 : -1e9;
        if (z < gz) {
          z = gz;
          if (this.vz[i] < 0) this.vz[i] *= -0.32;
          this.vx[i] *= 0.62; this.vy[i] *= 0.62;
          if (Math.abs(this.vz[i]) < 0.8) this.vz[i] = 0;
        }
        this.px[i] = x; this.py[i] = y; this.pz[i] = z;
        continue;
      }
      const k = this.kind[i];
      const d = k === 3 ? 1 : Math.exp(-dt * (k === 1 ? 0.35 : k === 0 ? 0.9 : 1.2));
      this.vx[i] *= d; this.vy[i] *= d; this.vz[i] = this.vz[i] * d + (k === 2 ? -0.6 * dt : 0);
      this.px[i] += this.vx[i] * dt; this.py[i] += this.vy[i] * dt; this.pz[i] += this.vz[i] * dt;
    }
  }

  // ------------------------------------------------------------ lens water
  _stepLens(dt, speed, targetWet) {
    const prev = this.lensWetness;
    const tau = targetWet > prev ? 0.25 : 4.5 / (1 + speed / 35);
    this.lensWetness = clamp(prev + (targetWet - prev) * (1 - Math.exp(-dt / tau)), 0, 1);
    const wet = this.lensWetness;
    const L = this.lens;
    const asp = 16 / 9;
    const blow = Math.max(0, (speed - 55) / 30);

    if (wet > 0.12) {
      const nd = this._burst(wet * 5.0, 'drop', dt);
      for (let k = 0; k < nd; k++) {
        for (let s = 0; s < LENS_SLOTS; s++) {
          const o = s * 9;
          if (L[o + 2] > 0) continue;
          const a = this.rnd() * 6.2832, rad = 0.12 + 0.42 * Math.sqrt(this.rnd());
          L[o] = 0.5 + Math.cos(a) * rad * 0.95; L[o + 1] = 0.5 + Math.sin(a) * rad;
          L[o + 2] = 0.010 + 0.030 * this.rnd() * this.rnd(); L[o + 3] = 0;
          L[o + 4] = 0; L[o + 5] = this.rr(3, 7); L[o + 6] = this.rnd(); L[o + 7] = 0; L[o + 8] = 0;
          break;
        }
      }
    }
    for (let s = 0; s < LENS_SLOTS; s++) {
      const o = s * 9;
      if (L[o + 2] <= 0) continue;
      L[o + 4] += dt;
      let dx = (L[o] - 0.5) * asp, dy = L[o + 1] - 0.5;
      const dl = Math.hypot(dx, dy) || 1e-4;
      dx /= dl; dy /= dl;
      const out = 0.14 * blow * (0.7 + 0.6 * L[o + 6]);     // screen-heights per second, radially outward
      L[o + 7] += (dx * out / asp - L[o + 7]) * Math.min(1, dt * 8);
      L[o + 8] += (dy * out + 0.012 * (1 - Math.min(blow, 1)) - L[o + 8]) * Math.min(1, dt * 8); // slow gravity creep when still
      L[o] += L[o + 7] * dt; L[o + 1] += L[o + 8] * dt;
      L[o + 3] = clamp(L[o + 3] + (blow > 0.05 ? dt * blow * 1.1 : -dt * 0.6), 0, 1);
      L[o + 2] *= 1 - dt * (0.05 + 0.55 * (1 - wet));      // evaporate faster when dry
      L[o + 2] += dt * 0.0016 * wet;
      if (L[o + 2] < 0.0035 || L[o + 4] > L[o + 5] + 2 || L[o] < -0.12 || L[o] > 1.12 || L[o + 1] < -0.12 || L[o + 1] > 1.12) {
        L.fill(0, o, o + 9);
      }
    }
    for (let s = 0; s < LENS_SLOTS; s++) {
      const o = s * 9, q = s * 4;
      this.lensDrops[q] = L[o]; this.lensDrops[q + 1] = L[o + 1]; this.lensDrops[q + 2] = L[o + 2]; this.lensDrops[q + 3] = L[o + 3];
    }
  }

  // Convenience for the render loop: step the emitter from a FlightSim.view() and pack around its camera.
  update(dt, simState, track, shutterScale = 1) {
    this.step(dt, simState, track);
    const cam = simState?.camera;
    return this.pack(cam?.pos ?? simState?.pos ?? simState?.pilotMat?.slice?.(12, 15), cam?.vel ?? simState?.vel, shutterScale);
  }

  // ------------------------------------------------------------------ pack
  // Returns a view into a reused buffer (valid until the next pack()). Back-to-front sorted around camPos.
  pack(camPos, camVel, shutterScale = 1) {
    const cp = vec3(camPos);
    const cv = vec3(camVel);
    const vl = hypot3(cv[0], cv[1], cv[2]);
    const dirx = vl > 1, fx = dirx ? cv[0] / vl : 0, fy = dirx ? cv[1] / vl : 0, fz = dirx ? cv[2] / vl : 0;
    let cnt = 0;
    const idx = this._idx, dist = this._dist;
    for (let i = 0; i < this.max; i++) {
      if (!this.alive[i]) continue;
      const dx = this.px[i] - cp[0], dy = this.py[i] - cp[1], dz = this.pz[i] - cp[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 3.24) continue;
      const lim = 360;
      if (d2 > lim * lim) continue;
      // cheap rear-hemisphere cull (only when the camera is clearly travelling): keep anything within 25 m
      if (dirx && d2 > 625 && (dx * fx + dy * fy + dz * fz) < -0.35 * Math.sqrt(d2) - this.size1[i]) continue;
      idx[cnt] = i; dist[i] = d2; cnt++;
    }
    const view = idx.subarray(0, cnt);
    view.sort((a, b) => dist[b] - dist[a]);
    const o = this.out;
    for (let n = 0; n < cnt; n++) {
      const i = idx[n], b = n * PARTICLE_STRIDE_FLOATS;
      const mote = this.mode[i] === 1;
      let a01 = mote ? 0.35 : this.age[i] / this.life[i];
      const e = a01 * a01 * (3 - 2 * a01);
      let dens = this.dens[i];
      if (mote) { // fade near the box faces so wrap-around never pops
        const ex = 1 - Math.max(Math.abs(this.px[i] - cp[0]) / BOX[0], Math.abs(this.py[i] - cp[1]) / BOX[1], Math.abs(this.pz[i] - cp[2]) / BOX[2]);
        dens *= smooth(0, 0.18, ex);
      }
      o[b] = this.px[i]; o[b + 1] = this.py[i]; o[b + 2] = this.pz[i];
      o[b + 3] = mote ? this.size0[i] : this.size0[i] + (this.size1[i] - this.size0[i]) * e;
      o[b + 4] = this.vx[i]; o[b + 5] = this.vy[i]; o[b + 6] = this.vz[i];
      o[b + 7] = a01;
      o[b + 8] = this.kind[i]; o[b + 9] = this.seed[i]; o[b + 10] = dens; o[b + 11] = shutterScale;
    }
    this.count = cnt;
    return {
      particleData: o.subarray(0, cnt * PARTICLE_STRIDE_FLOATS),
      count: cnt,
      lensDrops: this.lensDrops,
      lensWetness: this.lensWetness,
    };
  }
}
