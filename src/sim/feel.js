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
    const turn = input.bank ?? input.roll ?? 0;
    const glance = 0.075 * Math.sin(2.1 * p.t) * Math.max(0, Math.cos(0.71 * p.t)) ** 6;
    const look = this.look.step(turn * 0.32 + glance);
    const roll = this.shoulder.step(0.14 * turn);
    const flex = this.flex.step(0.17 * clamp(p.q / 2000, 0, 2));
    const stall = smoothstep(0.27, 0.39, p.aoa),
      skim = 1 - smoothstep(0, 4, p.wallProx);
    const tremor =
      0.023 * (stall + skim) * Math.sin(2 * Math.PI * (5.5 * p.t + 1.5 * p.t - 0.24 * Math.cos(p.t)));
    const brace = this.brace.step(
      p.crashed ? Math.exp(-4 * p.crashTime) : 1 - smoothstep(0.25, 3, p.wallProx),
    );
    const pitch = (input.pitch || 0) * 0.07,
      tuck = Number(input.tuck || 0);
    const angles = (this.angles = []);
    angles[3] = [pitch, roll, 0];
    angles[5] = [-0.2 * brace - 0.55 * p.canopyDeploy, 0.08 * turn, -look * 0.55];
    angles[6] = [0.06 - 0.3 * brace + tremor - 0.55 * p.canopyDeploy, -roll, -look * 0.45];
    for (const sign of [-1, 1]) {
      const arm = sign < 0 ? 8 : 12,
        leg = sign < 0 ? 15 : 18;
      angles[arm] = [pitch, -roll + sign * tremor, -sign * (0.45 * tuck + 0.14 * stall)];
      angles[arm + 1] = [0, sign * brace * 0.52, -sign * 0.18 * brace];
      angles[arm + 2] = [0, sign * (flex + tremor), 0];
      angles[leg] = [pitch + 0.13 * tuck, 0, 0];
      angles[leg + 2] = [flex + tremor, 0, 0];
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
