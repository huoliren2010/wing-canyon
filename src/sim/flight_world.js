// Simulation facade. All mutable state advances on the fixed physics clock.
// Renderer-facing typed arrays are frame-owned copies, safe to retain for TAA.
import { clamp } from '../track_path.js';
import {
  STEP,
  add,
  mul,
  cross,
  unit,
  axes,
  createPilot,
  advancePilot,
  computeAutopilotInput,
  RivalPilot,
} from './aero.js';
import {
  rigFor,
  matrix,
  dualQuaternions,
  capsules,
  worldJoints,
  rotate,
  orientation,
  product,
} from './skeleton.js';
import { Feel } from './feel.js';
import { Membrane } from './membrane.js';
import { CrashXPBD, contact } from './crash_xpbd.js';

export { STEP, computeAutopilotInput, RivalPilot };

function controls(i) {
  const keys = i.keys ?? i;
  const down = (...names) => Number(names.some((k) => keys[k] || keys.has?.(k)));
  const pitch = i.pitch ?? down('KeyS', 's', 'ArrowDown') - down('KeyW', 'w', 'ArrowUp');
  const roll = i.roll ?? i.turn ?? down('KeyD', 'd', 'ArrowRight') - down('KeyA', 'a', 'ArrowLeft');
  const tuck = i.tuck ?? i.shift ?? down('Shift', 'ShiftLeft', 'ShiftRight');
  const flare = i.flare ?? i.space ?? (i.alpha == null ? i.brake : 0) ?? down('Space', ' ');
  const boost = clamp(+(i.boost ?? down('KeyE', 'e', 'E')), 0, 1);
  const deploy = i.deploy || i.pull;
  const active = Boolean(
    i.alpha != null ||
      pitch ||
      roll ||
      tuck ||
      flare ||
      boost ||
      deploy ||
      i.active ||
      i.userInput ||
      i.anyKey ||
      i.hasInput ||
      i.userActive ||
      i.mouse ||
      i.touch ||
      i.pointerActive ||
      keys.size ||
      (i.keys && Object.values(keys).some(Boolean)),
  );
  return {
    bank: i.bank,
    alpha: i.alpha,
    brake: i.alpha == null ? undefined : i.brake,
    pitch: clamp(pitch, -1, 1),
    roll: clamp(roll, -1, 1),
    tuck: clamp(+tuck, 0, 1),
    flare: clamp(+flare, 0, 1),
    boost,
    deploy,
    active,
  };
}

// The chase boom follows velocity with a small lateral lag. Helmet mode
// uses the actual animated head pivot and orientation, including glances.
function camera(p, mode, last, rig, pose) {
  const [right, forward, up] = axes(p),
    sky = [0, 0, 1];
  const dir = p.airspeed > 3 ? unit(p.vel) : forward;
  let pos,
    fwd,
    vertical = sky;
  if (mode === 1) {
    const head = worldJoints(rig, pose, p)[6],
      q = product(orientation(p), pose[6].q);
    pos = add(head, rotate(q, [0, 0.125, 0.115]));
    fwd = unit(rotate(q, [0, 1, -0.31]));
    vertical = rotate(q, sky);
  } else if (mode === 2) {
    const phase = p.t * 0.74;
    pos = add(add(add(p.pos, right, 5 * Math.sin(phase)), dir, 6 * Math.cos(phase)), sky, 1.8);
    fwd = unit(add(p.pos, pos, -1));
  } else {
    const boom = add(add(p.pos, dir, -3.6), sky, 1.05);
    const predicted = last ? add(last.pos, p.vel, STEP) : boom;
    pos = last ? add(predicted, add(boom, predicted, -1), 0.085) : boom;
    fwd = unit(add(add(p.pos, dir, 3), pos, -1));
    vertical = add(sky, up, 0.22);
  }
  const lateral = unit(cross(fwd, vertical));
  return {
    mode,
    pos,
    prevPos: last?.pos ?? pos,
    vel: last ? mul(add(pos, last.pos, -1), 1 / STEP) : p.vel.slice(),
    right: lateral,
    up: unit(cross(lateral, fwd)),
    fwd,
    fovYRad: mode === 1 ? 1.62 : mode === 2 ? 0.89 : 1.04 + 0.002 * p.airspeed,
  };
}

export class FlightSim {
  constructor(track, pilotMeta = null, seed = 1337) {
    this.track = track;
    this.seed = seed;
    this.meta = pilotMeta;
    this.rig = rigFor(pilotMeta);
    this.thermal = false;
    this.lastBoost = 0;
    this.reset();
  }
  reset({ s = this.track.startS, camMode = 0, autopilot = true, thermal = this.thermal } = {}) {
    this.player = createPilot(this.track, s, this.seed);
    this.rival = new RivalPilot(this.track, s, this.seed);
    this.autopilot = autopilot;
    this.thermal = Boolean(thermal);
    this.lastBoost = 0;
    this.feel = new Feel();
    this.rivalFeel = new Feel();
    this.membrane = new Membrane(this.meta);
    this.accumulator = 0;
    this.crash = null;
    this.prevMat = matrix(this.player);
    this.blows = [];
    this.dt = 0;
    this.setCamMode(camMode);
    return this.view();
  }
  setThermal(enabled) {
    const next = Boolean(enabled);
    this.thermal = next;
    if (next) {
      const p = this.player;
      if (p.finished) {
        p.finished = false;
        p.finishTime = null;
      }
      if (p.opening || p.canopyDeploy > 0) {
        p.opening = false;
        p.canopyDeploy = 0;
        const spd = Math.max(54, Math.hypot(...p.vel));
        p.vel = [Math.sin(p.yaw) * spd, Math.cos(p.yaw) * spd, Math.max(2.5, p.vel[2])];
        p.airspeed = Math.hypot(...p.vel);
      }
      if (this.crash || p.crashed || p.pos[2] < 8) {
        return this.recoverMidAir();
      }
    } else {
      this.lastBoost = 0;
    }
    return this.view();
  }
  toggleThermal() {
    return this.setThermal(!this.thermal);
  }
  recoverMidAir() {
    const p = this.player,
      t = this.track;
    const sClamp = clamp(p.s, t.startS, (t.totalLength ?? t.finishS) - 40);
    const sp = t.spineAt(sClamp);
    this.crash = null;
    p.crashed = false;
    p.crashTime = 0;
    p.finished = false;
    p.finishTime = null;
    p.opening = false;
    p.canopyDeploy = 0;
    const safeZ = Math.max(p.pos[2] + 45, sp.zFloor + 95, 72);
    const hit = t.rockSignedDistance(p.pos[0], p.pos[1], safeZ);
    if (hit.dist < 28) {
      p.pos = [sp.x, sp.y, Math.max(safeZ, sp.zFloor + 120)];
      p.yaw = sp.heading;
    } else {
      p.pos = [p.pos[0], p.pos[1], safeZ];
    }
    p.bank = 0;
    p.pitch = 0.1;
    p.rollRate = 0;
    p.pitchRate = 0;
    p.yawRate = 0;
    p.vel = [Math.sin(p.yaw) * 58, Math.cos(p.yaw) * 58, 4.0];
    p.airspeed = Math.hypot(...p.vel);
    const su = t.projectSU(...p.pos);
    p.s = su.s;
    p.u = su.u;
    p.wallProx = t.rockSignedDistance(...p.pos).dist;
    this.membrane.inflation = 0.92;
    this.cam = camera(p, this.mode, null, this.rig, this.pose());
    return this.view();
  }
  setCamMode(mode) {
    this.mode = clamp(mode | 0, 0, 2);
    this.cam = camera(this.player, this.mode, null, this.rig, this.pose());
  }
  pose() {
    return this.crash?.pose(this.player) ?? this.feel.pose(this.rig);
  }
  tick(manual) {
    const p = this.player,
      t = this.track;
    let input;
    if (this.autopilot) {
      if (this.thermal && (p.s >= t.deployS - 240 || p.vel[1] < 0)) {
        const climb = p.pos[2] < 540 ? 0.72 : p.pos[2] > 1280 ? -0.18 : 0.16;
        const turn = 0.46 * Math.sin(p.t * 0.16) + (Math.hypot(p.pos[0], p.pos[1] - 2400) > 2600 ? 0.42 : 0);
        input = { pitch: climb, roll: clamp(turn, -0.85, 0.85), thermal: true, boost: p.pos[2] < 360 ? 0.6 : 0 };
      } else {
        input = this.thermal ? { ...computeAutopilotInput(p, t), thermal: true } : computeAutopilotInput(p, t);
      }
    } else {
      input = this.thermal ? { ...manual, thermal: true } : manual;
    }
    this.lastBoost = this.thermal ? +(input.boost || 0) : 0;
    this.rival.step(t, p.s);
    const r = this.rival.p;
    this.rivalFeel.step(r, { bank: r.bank }, 1 - r.canopyDeploy);
    if (p.finished && !this.thermal) return;
    const hit = t.rockSignedDistance(...p.pos);
    if (this.crash) this.crash.step(p, t, this.blows);
    else advancePilot(p, t, input, hit);
    const after = t.rockSignedDistance(...p.pos);
    p.wallProx = after.dist;
    this.feel.step(p, input, this.membrane.inflation);
    const pose = this.pose();
    if (!this.crash && after.dist < 3.5) {
      const impact = contact(t, capsules(worldJoints(this.rig, pose, p)), after);
      if (impact) {
        if (!this.thermal && impact.hit.matId === 4 && p.vel[2] > -6 && p.canopyDeploy > 0.8) {
          p.finished = true;
          p.finishTime = p.t;
        } else if (this.thermal && impact.hit.matId === 4 && p.vel[2] > -15) {
          p.pos[2] = Math.max(p.pos[2], 3.8);
          p.vel[2] = Math.max(3.6, Math.abs(p.vel[2]) * 0.45);
        } else {
          p.crashed = true;
          p.crashTime = 0;
          this.crash = new CrashXPBD(p, this.rig, pose, impact, this.blows);
        }
      }
    }
    this.membrane.step(p, after);
    this.cam = camera(p, this.mode, this.cam, this.rig, pose);
  }
  step(dt, input = {}) {
    const manual = controls(input ?? {});
    if (manual.active) this.autopilot = false;
    this.blows = [];
    this.dt = Number.isFinite(dt) ? clamp(dt, 0, 0.1) : 0;
    this.prevMat = matrix(this.player);
    const previous = this.cam.pos;
    this.accumulator += this.dt;
    while (this.accumulator + 1e-12 >= STEP) {
      this.tick(manual);
      this.accumulator = Math.max(0, this.accumulator - STEP);
    }
    this.cam.prevPos = previous;
    return this.view();
  }
  view() {
    const p = this.player,
      r = this.rival.p,
      pose = this.pose();
    const rival = Object.freeze({
      visible: true,
      s: r.s,
      u: r.u,
      pos: r.pos.slice(),
      vel: r.vel.slice(),
      airspeed: r.airspeed,
      gapSeconds: (r.s - p.s) / Math.max(9.5, p.airspeed),
      mat: matrix(r),
      boneDQ: dualQuaternions(this.rivalFeel.pose(this.rig)),
      psdCoefs: this.rivalFeel.psdCoefs.slice(),
    });
    const cam = Object.fromEntries(
      Object.entries(this.cam).map(([k, v]) => [k, Array.isArray(v) ? v.slice() : v]),
    );
    return Object.freeze({
      t: p.t,
      dt: this.dt,
      seed: this.seed,
      runId: this.track.id,
      autopilot: this.autopilot,
      thermal: this.thermal,
      thermalBoost: this.lastBoost,
      finished: p.finished,
      finishTime: p.finishTime,
      rivalFinishTime: r.finishTime,
      s: p.s,
      u: p.u,
      pos: p.pos.slice(),
      vel: p.vel.slice(),
      airspeed: p.airspeed,
      verticalSpeed: p.vel[2],
      glideRatio: Math.hypot(p.vel[0], p.vel[1]) / Math.max(0.1, Math.abs(p.vel[2])),
      aoa: p.aoa,
      sideslip: p.sideslip,
      gLoad: p.gLoad,
      membraneInflation: this.membrane.inflation,
      canopyDeploy: p.canopyDeploy,
      wallProx: p.wallProx,
      proximityScore: p.proximityScore,
      crashed: !!p.crashed,
      crashTime: p.crashTime ?? 0,
      soilAmount: this.crash?.soilAmount ?? 0,
      blows: this.blows.map((b) => ({ ...b, pos: b.pos.slice() })),
      pilotMat: matrix(p),
      pilotMatPrev: this.prevMat.slice(),
      boneDQ: dualQuaternions(pose),
      psdCoefs: this.feel.psdCoefs.slice(),
      cageOffsets: this.membrane.cageOffsets.slice(),
      capsules: capsules(worldJoints(this.rig, pose, p)),
      rival,
      camera: Object.freeze(cam),
    });
  }

  // F9 captures both Verlet buffers, the residual time and render history.
  // Static topology and track functions are reconstructed from the same assets.
  exportSnapshot() {
    const { inflation, offset, prev, cageOffsets } = this.membrane;
    return JSON.parse(
      JSON.stringify(
        {
          version: 1,
          track: this.track.id,
          seed: this.seed,
          player: this.player,
          rival: this.rival.p,
          feel: this.feel,
          rivalFeel: this.rivalFeel,
          membrane: { inflation, offset, prev, cageOffsets },
          crash: this.crash,
          cam: this.cam,
          prevMat: this.prevMat,
          dt: this.dt,
          blows: this.blows,
          autopilot: this.autopilot,
          thermal: this.thermal,
          lastBoost: this.lastBoost,
          accumulator: this.accumulator,
        },
        (_, v) => (ArrayBuffer.isView(v) ? Array.from(v) : v),
      ),
    );
  }
  loadSnapshot(json) {
    const data = JSON.parse(typeof json === 'string' ? json : JSON.stringify(json));
    if (
      data.version !== 1 ||
      data.track !== this.track.id ||
      data.membrane.offset.length !== this.membrane.offset.length
    )
      throw new Error('Snapshot requires the original track and pilot cage');
    this.reset({ camMode: data.cam.mode, autopilot: data.autopilot, thermal: Boolean(data.thermal) });
    this.lastBoost = +(data.lastBoost || 0);
    for (const key of ['seed', 'player', 'dt', 'blows', 'cam', 'accumulator']) this[key] = data[key];
    this.rival.p = data.rival;
    this.prevMat.set(data.prevMat);
    for (const key of ['feel', 'rivalFeel']) {
      const feel = this[key],
        saved = data[key];
      for (const field of ['look', 'shoulder', 'flex', 'brace']) Object.assign(feel[field], saved[field]);
      feel.angles = saved.angles;
      feel.psdCoefs.set(saved.psdCoefs);
    }
    this.membrane.inflation = data.membrane.inflation;
    for (const key of ['offset', 'prev', 'cageOffsets']) this.membrane[key].set(data.membrane[key]);
    if (data.crash) this.crash = Object.assign(Object.create(CrashXPBD.prototype), data.crash);
    return this.view();
  }
}
