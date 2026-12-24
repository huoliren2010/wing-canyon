// Skinning transforms are bind-relative, xyzw real followed by xyzw dual.
// The pilot matrix carries the large world translation to preserve precision.
import { PILOT_BONES } from '../contracts.js';
import { add, mul, dot, cross, axes } from './aero.js';

export const identity = [0, 0, 0, 1];
export const conjugate = ([x, y, z, w]) => [-x, -y, -z, w];
export const normalizeQ = (q) => q.map((v) => v / (Math.hypot(...q) || 1));
export function product([x, y, z, w], [a, b, c, d]) {
  return [
    w * a + x * d + y * c - z * b,
    w * b + y * d + z * a - x * c,
    w * c + z * d + x * b - y * a,
    w * d - x * a - y * b - z * c,
  ];
}
export function rotate(q, v) {
  const t = mul(cross(q, v), 2);
  return add(add(v, t, q[3]), cross(q, t));
}
export function rotation(v) {
  const a = Math.hypot(...v);
  return [...mul(v, a ? Math.sin(a * 0.5) / a : 0.5), Math.cos(a * 0.5)];
}
export function orientation(p) {
  return product(rotation([0, 0, -p.yaw]), product(rotation([p.pitch, 0, 0]), rotation([0, p.bank, 0])));
}
export function matrix(p) {
  const [r, f, u] = axes(p);
  return new Float32Array([...r, 0, ...f, 0, ...u, 0, ...p.pos, 1]);
}

// Joint centres in metres for the asset-free prone pose.
const bind = [
  [0, 0, 0],
  [0, -0.12, 0],
  [0, 0.03, 0],
  [0, 0.2, 0],
  [0, 0.37, 0],
  [0, 0.55, 0.02],
  [0, 0.69, 0.07],
  [-0.09, 0.4, 0],
  [-0.2, 0.42, 0],
  [-0.49, 0.27, 0],
  [-0.75, 0.12, 0],
  [0.09, 0.4, 0],
  [0.2, 0.42, 0],
  [0.49, 0.27, 0],
  [0.75, 0.12, 0],
  [-0.105, -0.13, 0],
  [-0.19, -0.54, 0],
  [-0.27, -0.94, 0],
  [0.105, -0.13, 0],
  [0.19, -0.54, 0],
  [0.27, -0.94, 0],
  [0, 0.22, 0.16],
];
const hierarchy = [-1, 0, 1, 2, 3, 4, 5, 4, 7, 8, 9, 4, 11, 12, 13, 1, 15, 16, 1, 18, 19, 4];
export function rigFor(meta) {
  const source = meta?.joints,
    stride = source?.length === 88 ? 4 : 3;
  const joints = PILOT_BONES.map((name, i) => {
    const j = source?.[name] ?? source?.[i];
    const point = typeof j === 'number' ? source.slice(stride * i, stride * i + 3) : (j?.pos ?? j);
    return point?.length >= 3 ? Array.from(point).slice(0, 3) : bind[i];
  });
  const parents = hierarchy.map((v, i) => {
    const k = meta?.parents?.[i];
    return k >= 0 && k < i ? k : v;
  });
  return { joints, parents };
}

// Forward kinematics, keeping pivots attached through every parent rotation.
export function poseRig(rig, angles) {
  const pose = [];
  for (let i = 0; i < PILOT_BONES.length; i++) {
    const parent = pose[rig.parents[i]],
      j = rig.joints[i];
    const q = product(parent?.q ?? identity, rotation(angles[i] ?? [0, 0, 0]));
    const point = parent ? transform(parent, j) : j;
    pose.push({ q, d: add(point, rotate(q, j), -1) });
  }
  return pose;
}
export const transform = (bone, v) => add(rotate(bone.q, v), bone.d);
export function dualQuaternions(pose) {
  const out = new Float32Array(PILOT_BONES.length * 8);
  pose.forEach(({ q, d }, i) => {
    out.set(q, i * 8);
    out.set(product([...mul(d, 0.5), 0], q), i * 8 + 4);
  });
  return out;
}

// Torso, pack, helmet, arms, legs, and the two arm-wing spans.
// A.w is radius and B.w is squared length as required by F_OFF.capsules.
const segments = [
  [1, 4, 0.175],
  [4, 6, 0.13],
  [5, 6, 0.16],
  [2, 21, 0.145],
  [8, 9, 0.078],
  [9, 10, 0.069],
  [12, 13, 0.078],
  [13, 14, 0.069],
  [15, 16, 0.106],
  [16, 17, 0.08],
  [18, 19, 0.106],
  [19, 20, 0.08],
  [10, 15, 0.043],
  [14, 18, 0.043],
];
export function worldJoints(rig, pose, p) {
  const root = orientation(p);
  return pose.map((bone, i) => add(p.pos, rotate(root, transform(bone, rig.joints[i]))));
}
export function capsules(points) {
  const out = new Float32Array(112);
  segments.forEach(([ia, ib, r], i) => {
    const a = points[ia],
      b = points[ib],
      d = add(a, b, -1);
    out.set([...a, r, ...b, dot(d, d)], i * 8);
  });
  return out;
}
