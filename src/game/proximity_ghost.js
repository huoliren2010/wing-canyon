// Run-scoped helpers consume immutable FlightSim views. Feed the same view to
// scorer.update(view) and recorder.record(view), then progress.record(view,
// scorer.score, recorder) at the finish. Times are seconds on the pilot clock.
import { clamp, createTrack, mix } from '../track_path.js';

// Integrate a 1x -> 4x ramp over three seconds, including steps crossing the cap.
function comboArea(t) {
  const ramp = Math.min(t, 3);
  return ramp + ramp * ramp / 2 + 4 * (t - ramp);
}

export class ProximityScorer {
  constructor(track) {
    this.track = track;
    this.reset();
  }

  reset() {
    this.banked = 0;
    this.bonuses = [];
    this.previous = null;
    this.done = false;
    this.clearCombo();
  }

  clearCombo() {
    this.unbanked = this.intensity = this.carveSeconds = 0;
    this.multiplier = 1;
  }

  // Display live points, retaining fractional precision while accumulating.
  get score() {
    return Math.round(this.banked + this.unbanked);
  }

  // Landmark awards are permanent and can only be collected once per site.
  award(id, name, points) {
    if (points <= 0 || this.bonuses.some(b => b.id === id)) return;
    this.bonuses.push({ id, name, points });
    this.banked += points;
  }

  update(view, dt = this.previous ? view.t - this.previous.t : view.dt ?? 0) {
    if (this.done) return this;
    if (view.crashed) {
      this.clearCombo();
      this.done = true;
      return this;
    }
    const { pos, airspeed, canopyDeploy = 0 } = view;
    const { s, u } = view.s == null || view.u == null ? this.track.projectSU(...pos) : view;
    const wallProx = view.wallProx ?? this.track.rockSignedDistance(...pos).dist;
    const flying = canopyDeploy === 0 && wallProx > 0;
    // Water shares the collision SDF with granite but is not a carve surface.
    const carving = flying && wallProx < 14 && airspeed > 40 &&
      (pos[2] > 14 || this.track.rawTerrainZ(...pos).matId !== 4);
    if (carving && dt > 0) {
      this.intensity = ((14 - wallProx) / 12) ** 1.8 * (airspeed / 55);
      const start = this.carveSeconds;
      this.carveSeconds += dt;
      this.unbanked += 100 * this.intensity * (comboArea(this.carveSeconds) - comboArea(start));
      this.multiplier = Math.min(4, 1 + this.carveSeconds);
    }
    // A clean exit or finish cashes in the current line.
    if (!carving || view.finished) {
      this.banked += this.unbanked;
      this.clearCombo();
    }
    const current = { s, u, z: pos[2], t: view.t };
    if (flying) this.landmarks(current);
    if (view.finished) {
      // The sim may finish high over the bay. Only a soft, near-surface
      // descent under an open canopy qualifies, within 100 m of the target.
      const vz = view.verticalSpeed ?? view.vel?.[2];
      if (canopyDeploy > 0.8 && vz > -6 && vz <= 0 && pos[2] <= 2 && pos[2] >= 0) {
        const zone = this.track.spineAt(this.track.finishS);
        const miss = Math.hypot(pos[0] - zone.x, pos[1] - zone.y);
        this.award('landing', 'Canopy Touchdown', Math.round(1000 * (1 - miss / 100)));
      }
      this.done = true;
    }
    this.previous = current;
    return this;
  }

  landmarks({ s, u, z }) {
    const { arch, waterfalls } = this.track;
    const prev = this.previous;
    // Interpolate the forward crossing so the result is independent of whether
    // a frame happens to land exactly on the arch plane. Reject solid granite.
    if (prev && prev.s < arch.s && s >= arch.s) {
      const f = (arch.s - prev.s) / (s - prev.s);
      const lateral = mix(prev.u, u, f);
      const altitude = mix(prev.z, z, f);
      const sp = this.track.spineAt(arch.s);
      const crownZ = sp.zFloor + arch.zOffsetAboveFloor;
      if (Math.abs(lateral) < arch.spanHalfU && altitude < crownZ - 4 &&
          this.track.rockSignedDistance(sp.x + lateral * sp.rx, sp.y + lateral * sp.ry, altitude).dist > 0) {
        this.award('arch', 'Kjerag Needle Thread', 1500);
      }
    }
    // Spray is a finite vertical column in track coordinates.
    for (const w of waterfalls) {
      if (z >= w.zBot && z <= w.zTop && Math.hypot(s - w.s, u - w.uOffset) <= w.radius) {
        this.award('mist-' + w.s, 'Waterfall Mist Skim', 500);
      }
    }
  }
}

const HZ = 15;
const HEADER = 24;
const STRIDE = 11;

// FlightSim stores the right/forward/up axes in columns. Choose the largest
// quaternion component to avoid division by a near-zero trace at half turns.
function fromMatrix(m) {
  const trace = m[0] + m[5] + m[10];
  if (trace > 0) return [m[6] - m[9], m[8] - m[2], m[1] - m[4], 1 + trace];
  const i = m[0] > m[5] ? (m[0] > m[10] ? 0 : 2) : (m[5] > m[10] ? 1 : 2);
  const j = (i + 1) % 3, k = (i + 2) % 3;
  const q = [0, 0, 0, m[4 * j + k] - m[4 * k + j]];
  q[i] = 1 + 2 * m[5 * i] - trace;
  q[j] = m[4 * i + j] + m[4 * j + i];
  q[k] = m[4 * i + k] + m[4 * k + i];
  return q;
}

function unit(q) {
  const length = Math.hypot(...q);
  if (!(length > 0 && Number.isFinite(length))) throw new RangeError('Invalid ghost rotation');
  return Array.from(q, v => v / length);
}

// Shortest-arc normalized lerp keeps antipodal representations of a rotation
// from collapsing to zero when the dominant quaternion component changes.
function interpolate(a, b, t) {
  const f = b.t === a.t ? 0 : clamp((t - a.t) / (b.t - a.t), 0, 1);
  const sign = a.quat.reduce((sum, v, i) => sum + v * b.quat[i], 0) < 0 ? -1 : 1;
  return {
    t,
    pos: a.pos.map((v, i) => mix(v, b.pos[i], f)),
    quat: unit(a.quat.map((v, i) => mix(v, sign * b.quat[i], f))),
    canopyDeploy: mix(a.canopyDeploy, b.canopyDeploy, f),
  };
}

function pilotMatrix({ pos, quat: [x, y, z, w] }) {
  return new Float32Array([
    1 - 2*(y*y + z*z), 2*(x*y + z*w), 2*(x*z - y*w), 0,
    2*(x*y - z*w), 1 - 2*(x*x + z*z), 2*(y*z + x*w), 0,
    2*(x*z + y*w), 2*(y*z - x*w), 1 - 2*(x*x + y*y), 0,
    ...pos, 1,
  ]);
}

// "Smallest three": the omitted component's index uses two bits. Its sign
// is made positive, leaving 10 bits for each other component in ±1/sqrt(2).
function packRotation(q) {
  const largest = q.reduce((k, v, i) => Math.abs(v) > Math.abs(q[k]) ? i : k, 0);
  let bits = largest;
  const scale = Math.sign(q[largest]) * Math.SQRT2;
  for (let i = 0; i < 4; i++) {
    if (i !== largest) bits = (bits << 10) | Math.round((q[i] * scale + 1) * 511.5);
  }
  return bits;
}

function unpackRotation(bits) {
  const largest = bits >>> 30;
  const q = [0, 0, 0, 0];
  let remaining = 1;
  for (let i = 3; i >= 0; i--) {
    if (i === largest) continue;
    q[i] = ((bits & 1023) / 511.5 - 1) * Math.SQRT1_2;
    remaining -= q[i] ** 2;
    bits >>>= 10;
  }
  if (remaining < 0) throw new RangeError('Invalid packed ghost rotation');
  q[largest] = Math.sqrt(remaining);
  return q;
}

// WC version 1, layout in contiguous typed-array planes. The frame index
// encodes t at 15 Hz, except for the exact final (possibly short) interval.
function planes(buffer, n) {
  return {
    header: new Float32Array(buffer, 4, 5),
    rotations: new Uint32Array(buffer, HEADER, n),
    deltas: new Int16Array(buffer, HEADER + 4 * n, 3 * n),
    canopy: new Uint8Array(buffer, HEADER + 10 * n, n),
  };
}

export class GhostRecorder {
  constructor() {
    this.reset();
  }

  reset() {
    this.frames = [];
    this.last = null;
  }

  // Resample even across dropped render frames. Copy mutable pilot arrays.
  record({ t, pos, quat, pilotMat, canopyDeploy = 0 }) {
    if (this.last && t <= this.last.t) return;
    const current = {
      t, pos: Array.from(pos), quat: unit(quat ?? fromMatrix(pilotMat)), canopyDeploy,
    };
    if (!Number.isFinite(t) || pos.length !== 3 || !current.pos.every(Number.isFinite) ||
        !Number.isFinite(canopyDeploy)) throw new RangeError('Invalid ghost frame');
    if (!this.last) this.frames.push(current);
    else {
      let next = this.frames[0].t + this.frames.length / HZ;
      while (next <= t + 1e-9) {
        this.frames.push(interpolate(this.last, current, next));
        next = this.frames[0].t + this.frames.length / HZ;
      }
    }
    this.last = current;
  }

  serialize() {
    if (!this.last) return null;
    const frames = this.frames.slice();
    if (this.last.t > frames.at(-1).t + 1e-9) frames.push(this.last);
    const n = frames.length;
    const bytes = new Uint8Array(HEADER + STRIDE * n);
    bytes.set([87, 67, 1, HZ]);
    const { header, rotations, deltas, canopy } = planes(bytes.buffer, n);
    header.set([...frames[0].pos, frames[0].t, n > 1 ? this.last.t - frames[n - 2].t : 0]);
    // Difference already rounded centimetre coordinates to prevent cumulative
    // drift. The signed range is ±327 m per sample, independent of run length.
    const previous = [0, 0, 0];
    frames.forEach(({ pos, quat, canopyDeploy }, i) => {
      for (let j = 0; j < 3; j++) {
        const cm = Math.round(100 * (pos[j] - header[j]));
        const step = cm - previous[j];
        if (step < -32768 || step > 32767) throw new RangeError('Ghost position discontinuity');
        deltas[3 * i + j] = step;
        previous[j] = cm;
      }
      rotations[i] = packRotation(quat);
      canopy[i] = Math.round(255 * clamp(canopyDeploy, 0, 1));
    });
    let binary = '';
    for (const byte of bytes) binary += String.fromCharCode(byte);
    return btoa(binary);
  }
}

// Decode once at run start. Precompute track progress for random-access splits.
export class GhostPlayer {
  constructor(encoded, track = createTrack()) {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const n = (bytes.length - HEADER) / STRIDE;
    if (bytes[0] !== 87 || bytes[1] !== 67 || bytes[2] !== 1 || bytes[3] !== HZ ||
        !Number.isInteger(n) || n < 1) throw new RangeError('Invalid ghost format');
    const { header, rotations, deltas, canopy } = planes(bytes.buffer, n);
    const [, , , start, tail] = header;
    if (!header.every(Number.isFinite) || (n > 1 && !(tail > 0 && tail <= 1 / HZ + 1e-7))) {
      throw new RangeError('Invalid ghost timing');
    }
    const cm = [0, 0, 0];
    this.frames = [];
    this.start = start;
    this.end = n === 1 ? start : start + (n - 2) / HZ + tail;
    // Track the first passage of each station, even if the pilot doubles back.
    this.splits = [];
    for (let i = 0; i < n; i++) {
      const t = i === n - 1 ? this.end : start + i / HZ;
      const pos = cm.map((v, j) => {
        cm[j] = v + deltas[3 * i + j];
        return header[j] + cm[j] / 100;
      });
      const s = track.projectSU(...pos).s;
      this.frames.push({ t, pos, quat: unpackRotation(rotations[i]), canopyDeploy: canopy[i] / 255, s });
      if (!i || s > this.frames[this.splits.at(-1)].s) this.splits.push(i);
    }
  }

  // Positive means the live pilot reached this station later than the PB.
  splitDelta(t, s) {
    let lo = 0, hi = this.splits.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (this.frames[this.splits[mid]].s < s) lo = mid + 1;
      else hi = mid;
    }
    const i = this.splits[lo], b = this.frames[i];
    if (!i) return t - b.t;
    const a = this.frames[i - 1];
    return t - mix(a.t, b.t, clamp((s - a.s) / (b.s - a.s), 0, 1));
  }

  // Pass view.t and view.s for a HUD-ready split. Pose clamps at both ends.
  sample(t, s) {
    const time = clamp(t, this.start, this.end);
    const i = Math.min(Math.floor((time - this.start) * HZ), this.frames.length - 1);
    const pose = interpolate(this.frames[i], this.frames[i + 1] ?? this.frames[i], time);
    const delta = s == null ? null : this.splitDelta(t, s);
    return {
      ...pose, pilotMat: pilotMatrix(pose), delta,
      split: delta == null ? null : (delta < 0 ? '-' : '+') + Math.abs(delta).toFixed(2) + ' s',
    };
  }
}

// Browser privacy settings may throw even on property access.
function browserStorage() {
  try { return globalThis.localStorage; } catch { return null; }
}

function key(id) {
  return 'wing-canyon-pb-' + id;
}

// Treat saved state as untrusted. Keep valid records if only the ghost is bad.
function readRun(storage, id) {
  let data;
  try { data = JSON.parse(storage?.getItem(key(id))); } catch { /* Empty or denied. */ }
  return {
    bestTime: Number.isFinite(data?.bestTime) && data.bestTime > 0 ? data.bestTime : null,
    bestScore: Number.isFinite(data?.bestScore) && data.bestScore >= 0 ? data.bestScore : 0,
    sorenBeaten: data?.sorenBeaten === true,
    ghost: typeof data?.ghost === 'string' ? data.ghost : null,
  };
}

export class RunProgress {
  constructor(storage = browserStorage(), search = globalThis.location?.search ?? '') {
    this.storage = storage;
    this.runs = { fjord: readRun(storage, 'fjord'), storm: readRun(storage, 'storm') };
    // A direct link selects Storm for this visit without forging a Soren win.
    this.selectedRun = new URLSearchParams(search).get('run') === 'storm' ? 'storm' : 'fjord';
  }

  isUnlocked(id) {
    return id === 'fjord' || (id === 'storm' && (this.runs.fjord.sorenBeaten || this.selectedRun === 'storm'));
  }

  ghost(track) {
    const encoded = this.runs[track.id].ghost;
    if (!encoded) return null;
    try { return new GhostPlayer(encoded, track); } catch { return null; }
  }

  // Time and score are independent records. Keep the fastest ghost and time
  // in one atomic storage entry so a quota failure cannot desynchronize them.
  record(view, score = view.proximityScore, recorder = null) {
    const { runId, finishTime, rivalFinishTime, finished, crashed } = view;
    const run = this.runs[runId];
    if (!Object.hasOwn(this.runs, runId) || !finished || crashed ||
        !Number.isFinite(finishTime) || finishTime <= 0) return false;
    const fastest = run.bestTime == null || finishTime < run.bestTime;
    if (fastest) {
      run.bestTime = finishTime;
      run.ghost = null;
      try { run.ghost = recorder?.serialize() ?? null; } catch { /* Keep the valid time. */ }
    }
    if (Number.isFinite(score)) run.bestScore = Math.max(run.bestScore, score);
    // FlightSim reports null while Soren is still flying. Without live rival
    // telemetry use the track's configured target time.
    const target = rivalFinishTime === null ? Infinity : rivalFinishTime ?? createTrack(runId).rival.targetTime;
    run.sorenBeaten ||= finishTime < target;
    try { this.storage?.setItem(key(runId), JSON.stringify(run)); } catch { /* Keep session PBs in memory. */ }
    return fastest;
  }
}
