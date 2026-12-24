// Secondary motion operates on the physics clock, including the visor glance.
import { STEP } from './aero.js';
import { clamp, smoothstep } from '../track_path.js';
import { poseRig } from './skeleton.js';

export class Spring {
  constructor(freq, zeta) {
    this.w = 2 * Math.PI * freq;
    this.zeta = zeta;
    this.x = this.v = 0;
  }
  step(target, h = STEP) {
    // Implicit damped oscillator, stable even for near-rigid joints.
    const k = this.w * this.w;
    this.v = (this.v + h * k * (target - this.x)) / (1 + h * (2 * this.w * this.zeta + h * k));
    return (this.x += h * this.v);
  }
}

export class Feel {
  constructor() {
    this.look = new Spring(5, 0.79);
    this.shoulder = new Spring(2, 0.84);
    this.flex = new Spring(7, 0.65);
    this.brace = new Spring(8, 0.82);
    this.angles = [];
    this.psdCoefs = new Float32Array(24);
  }
  step(p, input, inflation) {
    // v4 Alive Biomechanics: active bank/apex head-look anticipation, climb horizon glance & turbulent wingtip/knee micro-trim
    // (Strictly uses the 4 snapshot-serialized springs: look, shoulder, flex, brace!)
    const turn = (input.bank ?? input.roll ?? 0) + 0.55 * clamp(p.bank || 0, -0.95, 0.95);
    const glance = 0.095 * Math.sin(1.85 * p.t) * Math.max(0, Math.cos(0.63 * p.t)) ** 4
                 + 0.045 * Math.sin(0.92 * p.t + 1.1);
    const look = this.look.step(clamp(turn * 0.46 + glance, -0.68, 0.68));
    const roll = this.shoulder.step(clamp(0.18 * turn, -0.28, 0.28));
    const flex = this.flex.step(0.17 * clamp(p.q / 2000, 0, 2));
    const stall = smoothstep(0.27, 0.39, p.aoa),
      skim = 1 - smoothstep(0, 6.5, p.wallProx);
    const airPocket = 0.018 * clamp(p.airspeed / 58, 0.3, 1.35)
                    * (Math.sin(4.7 * p.t + 0.6 * Math.sin(1.9 * p.t)) + 0.55 * Math.cos(7.3 * p.t));
    const tremor =
      0.024 * (stall + 0.85 * skim) * Math.sin(2 * Math.PI * (5.5 * p.t + 1.5 * p.t - 0.24 * Math.cos(p.t)));
    const brace = this.brace.step(
      p.crashed ? Math.exp(-4 * p.crashTime) : 1 - smoothstep(0.25, 3, p.wallProx),
    );
    const climbLook = clamp((p.vel?.[2] ?? -12) / 36, -0.10, 0.22);
    const pitch = (input.pitch || 0) * 0.08,
      tuck = Number(input.tuck || 0);
    const angles = (this.angles = []);
    angles[3] = [pitch + 0.04 * climbLook, roll, -0.08 * roll];
    angles[5] = [0.05 * climbLook - 0.2 * brace - 0.55 * p.canopyDeploy, 0.11 * turn, -look * 0.58];
    angles[6] = [0.09 + 0.14 * climbLook - 0.3 * brace + tremor - 0.55 * p.canopyDeploy, -roll * 1.15, -look * 0.52];
    for (const sign of [-1, 1]) {
      const arm = sign < 0 ? 8 : 12,
        leg = sign < 0 ? 15 : 18;
      const asymTrim = sign * (0.045 * roll + airPocket);
      const kneeTrim = 0.028 * Math.sin(3.6 * p.t + (sign < 0 ? 0.0 : 1.7)) * clamp(p.airspeed / 55, 0, 1.2);
      angles[arm] = [pitch + asymTrim * 0.5, -roll + sign * tremor + asymTrim, -sign * (0.45 * tuck + 0.14 * stall)];
      angles[arm + 1] = [0, sign * brace * 0.52 + asymTrim * 0.6, -sign * 0.18 * brace];
      angles[arm + 2] = [asymTrim * 0.8, sign * (flex + tremor + 0.6 * airPocket), 0];
      angles[leg] = [pitch + 0.13 * tuck - sign * roll * 0.06, 0, sign * 0.025 * (1 - 0.5 * tuck)];
      angles[leg + 2] = [flex + tremor + kneeTrim, 0, 0];
    }
    // The three PSD banks are independently damped by ram-air tension.
    for (let i = 0; i < 8; i++) {
      const side = i < 4 ? -1 : 1;
      this.psdCoefs[i] = clamp(inflation * (0.97 + tremor + 0.03 * Math.sin(p.t * 4 + i)), 0, 1);
      this.psdCoefs[i + 8] = inflation * clamp(0.38 + pitch + side * roll * (1 + (i % 4)) + tremor, 0, 1);
      this.psdCoefs[i + 16] = inflation * clamp(0.56 + flex - 0.48 * tuck + pitch * (i % 4), 0, 1);
    }
  }
  pose(rig) {
    return poseRig(rig, this.angles);
  }
}
