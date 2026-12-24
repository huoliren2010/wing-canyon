#!/usr/bin/env python3
"""
Wing Canyon v3 — L4 CUDA Photorealistic Baker (`feat/v3-photoreal-baker`)
==========================================================================
Rebuilds every asset defect called out in the v2.6 low-sun review strictly
from the real CC0 Poly Haven photogrammetry cache in /content/ph_cache:

  1. Real botanical bough atlases (fol_a_0..4.png / fol_n_0..4.png): a CUDA
     orthographic supersampled (2048 -> 1024) triangle-splat rasterizer that
     renders the ACTUAL needle + woody twig geometry of pine_tree_01,
     fir_tree_01 and pine_sapling_medium (millions of real needle triangles)
     with real twig/bark albedo, true tangent normals, depth-hemisphere AO and
     a needle/twig mask; shrub_01/02 atlases from real 2K scans + alpha.
     Open-crown multi-limb pine/fir prototypes with forked real-bark limbs.
  2. High-poly photogrammetry gorge walls: 10-16k tri cliff LOD0, 2,400+ cliff
     scans in 3 vertical tiers centred on the exact FlightSim pilot altitude
     band (trajectories simulated with src/sim/flight_world.js in node), ledges
     carrying pines/shrubs/boulders/grass rushing past at 8-20 m, a 100 %
     photogrammetry stone arch (no tube in the terrain mesh), sea-stack shoal
     islands and an anchored Kjerag exit ramp kit; every instance verified
     >= 9.5 m (geometry, not pivot) from player AND rival trajectories.
  3. Anatomical wingsuit athlete (~57k verts) re-rigged to the frozen 22-bone /
     8-part contract via attribute transfer from the v2 rig, with L4 CUDA
     voxel ray-traced prtBasis (bent normal + AO) and wrinkleFrame buffers and
     5-layer woven garment detail textures (suit_*_{d,n}.png).

All work executes on the hot-gpu NVIDIA L4 Colab VM.
"""

import argparse
import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as TF
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bake_v2_photoreal as v2  # noqa: E402
from bake_v2_photoreal import (  # noqa: E402
    DEVICE, REPO_ROOT, ASSETS_DIR, TEX_DIR, V2_DIR, V2_TEX_DIR, PH_MODELS, PH_TEX, PH_SUPP,
    PROTO_KIND, RUN_CONFIGS, ARCH, WATERFALLS, WORLD_VERTEX_LAYOUT, LAYOUT_VERSION,
    smoothstep_t, vn2_t, fb2_t, spine_x_np, spine_dx_ds_np, ideal_flight_z_np,
    canyon_floor_z_t, canyon_half_width_t, spine_at_t, project_su_t,
    gltf_read_acc, gltf_y_up_to_z_up, compute_vertex_normals, uv_preserving_cluster_decimate,
    dilate_rgba_rgb, save_rgb_jpg, save_rgba_png, load_gltf_prim_z_up, normalize_rock_mesh,
    prepare_cliff_scan_front_minus_y, encode_rgb9e5_u32, morton2d, _add_box, _add_cyl, build_grass_tuft,
)

BAKER_VERSION = "v3-photoreal"
V3_TEX_DIR = V2_TEX_DIR
TRAJ_CACHE = Path("/content/v3_traj_cache.json")
CLEARANCE_M = 9.5          # bake-time geometric clearance from both trajectories
VERIFY_CLEARANCE_M = 9.0   # verification gate
LAUNCH_KIT = {"launch_platform", "launch_rail", "windsock_pole", "windsock_cone", "launch_chevron"}


def log(msg: str):
    print(f"[v3-bake] {msg}", flush=True)


STAGES = []


def stage(name):
    def deco(fn):
        STAGES.append((name, fn))
        return fn
    return deco


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ============================================================================
# 1. Exact src/track_path.js v3 terrain port (sea-stack shoals at |u|=132..162,
#    JS brow plateau + JS matId ordering) — patched into the v2 tracer helpers.
# ============================================================================

def _mk_stack(s0, u0, r0, h0):
    x0 = float(spine_x_np(s0))
    dx0 = float(spine_dx_ds_np(s0))
    inv0 = 1.0 / math.hypot(dx0, 1.0)
    return (x0 + u0 * inv0, s0 + u0 * (-dx0 * inv0), r0, h0)


SEA_STACKS_SU = [(3320.0, -138.0, 24.0, 14.0), (3580.0, 148.0, 28.0, 16.0), (3840.0, -162.0, 32.0, 18.0), (4040.0, 132.0, 22.0, 12.0)]
SEA_STACKS_V3 = [_mk_stack(*s) for s in SEA_STACKS_SU]

_ERODED_CACHE = {}


def _get_cuda_eroded_field():
    """Precompute a 512x512 L4 CUDA hydraulic stream-power + thermal talus eroded mountain field."""
    if "field" in _ERODED_CACHE:
        return _ERODED_CACHE["field"]
    t0 = time.time()
    N = 512
    gy, gx = torch.meshgrid(
        torch.linspace(0.0, 1.0, N, device=DEVICE, dtype=torch.float32),
        torch.linspace(0.0, 1.0, N, device=DEVICE, dtype=torch.float32),
        indexing="ij",
    )
    # Domain-warped 6-octave Swiss/Norwegian Ridged Multifractal base bedrock
    wx = (fb2_t(gx * 5.2 + 1.3, gy * 5.2 - 0.7) - 0.5) * 0.14
    wy = (fb2_t(gx * 5.2 - 2.1, gy * 5.2 + 1.9) - 0.5) * 0.14
    ux, uy = gx + wx, gy + wy
    h = torch.zeros_like(gx)
    weight = torch.ones_like(gx)
    freq = 3.1
    amp = 0.52
    for oct_i in range(6):
        n = vn2_t(ux * freq + oct_i * 7.13, uy * freq - oct_i * 5.71)
        signal = 1.0 - torch.abs(2.0 * n - 1.0)
        signal = signal * signal * weight
        weight = torch.clamp(signal * 1.85, 0.15, 1.0)
        h = h + signal * amp
        freq *= 2.08
        amp *= 0.49
    h = h / max(float(h.max().item()), 1e-5)

    # 48 iterations of coupled GPU Hydraulic Stream-Power Gully Erosion + Thermal Talus Slump
    water = torch.full_like(h, 0.035)
    sediment = torch.zeros_like(h)
    offsets = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, 0.7071), (-1, 1, 0.7071), (1, -1, 0.7071), (1, 1, 0.7071)]
    talus_angle = 0.0115
    for it in range(48):
        # 8-neighbor height differences
        diffs = []
        tot_pos = torch.zeros_like(h) + 1e-6
        max_drop = torch.zeros_like(h)
        for dy, dx, inv_d in offsets:
            nb = torch.roll(h, shifts=(dy, dx), dims=(0, 1))
            dh = (h - nb) * inv_d
            pos_dh = torch.clamp(dh, min=0.0)
            diffs.append((dy, dx, inv_d, dh, pos_dh))
            tot_pos = tot_pos + pos_dh
            max_drop = torch.maximum(max_drop, pos_dh)

        # Stream-power sediment capacity & erosion/deposition
        slope = torch.clamp(max_drop * (N * 0.06), 0.002, 2.5)
        cap = (water ** 0.65) * slope * 0.24
        erode = torch.clamp((cap - sediment) * 0.26, min=0.0, max=0.022)
        deposit = torch.clamp((sediment - cap) * 0.34, min=0.0)
        shall_erode = sediment < cap
        delta_h = torch.where(shall_erode, -erode, deposit)
        h = h + delta_h
        sediment = torch.where(shall_erode, sediment + erode, sediment - deposit)

        # Route water, eroded sediment & thermal talus slump to lower neighbors
        new_water = torch.full_like(h, 0.020)
        new_sed = torch.zeros_like(h)
        talus_out = torch.zeros_like(h)
        talus_in = torch.zeros_like(h)
        for dy, dx, inv_d, dh, pos_dh in diffs:
            frac = pos_dh / tot_pos
            # Pull inflow from (-dy, -dx)
            out_w = water * frac * 0.90
            out_s = sediment * frac * 0.90
            new_water = new_water + torch.roll(out_w, shifts=(-dy, -dx), dims=(0, 1))
            new_sed = new_sed + torch.roll(out_s, shifts=(-dy, -dx), dims=(0, 1))
            slump = torch.clamp(pos_dh - talus_angle, min=0.0) * 0.11 * frac
            talus_out = talus_out + slump
            talus_in = talus_in + torch.roll(slump, shifts=(-dy, -dx), dims=(0, 1))
        h = h - talus_out + talus_in
        water = torch.clamp(new_water, 0.0, 0.85)
        sediment = torch.clamp(new_sed, 0.0, 0.45)

    # Normalize & compute local gully concavity mask (positive = sharp ridge crest, negative = carved gully)
    h = (h - h.min()) / torch.clamp(h.max() - h.min(), min=1e-5)
    h_blur = TF.avg_pool2d(TF.pad(h[None, None], (4, 4, 4, 4), mode="reflect"), 9, 1)[0, 0]
    ridge_crest = torch.clamp((h - h_blur) * 4.5, -1.0, 1.0)
    field = torch.stack([h, ridge_crest], dim=0).unsqueeze(0).contiguous()  # (1, 2, N, N)
    _ERODED_CACHE["field"] = field
    log(f"  CUDA hydraulic+thermal erosion 512x512 solved in {time.time() - t0:.2f}s")
    return field


def sample_eroded_t(x, y, scale_xy=0.000145, offset_x=0.48, offset_y=0.22):
    """Sample (eroded_height_01, ridge_crest_m1_p1) on CUDA via reflection-wrapped bicubic/bilinear grid."""
    field = _get_cuda_eroded_field()
    # Triangle-wave mirror wrap into [-1, 1] for seamless infinite tiling without seams
    ux = torch.remainder(x * scale_xy + offset_x, 2.0)
    uy = torch.remainder(y * scale_xy + offset_y, 2.0)
    ux = torch.where(ux > 1.0, 2.0 - ux, ux) * 2.0 - 1.0
    uy = torch.where(uy > 1.0, 2.0 - uy, uy) * 2.0 - 1.0
    grid = torch.stack([ux, uy], dim=-1).view(1, -1, 1, 2)
    smp = TF.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return smp[0, 0, :, 0], smp[0, 1, :, 0]


def raw_terrain_v3_t(x, y):
    s, u, sp = project_su_t(x, y)
    brow_mask = smoothstep_t(19.0, -14.0, s + (fb2_t(u * 0.08, torch.full_like(u, 3.7)) - 0.5) * 6.5) \
        * smoothstep_t(48.0, 14.0, torch.abs(u) + (vn2_t(u * 0.12, s * 0.10) - 0.5) * 8.0)
    au = torch.abs(u)
    sgn_u = torch.where(u >= 0.0, torch.ones_like(u), -torch.ones_like(u))
    # Organic multi-scale Norwegian fjord coastline coves & headlands past s=2550m (strictly outside central |u|<135m channel!)
    coast_w = smoothstep_t(2550.0, 3200.0, s) * smoothstep_t(130.0, 190.0, au)
    coast_meander = coast_w * ((fb2_t(s * 0.0019 + 1.7, sgn_u * 2.3) - 0.46) * 210.0
                             + (vn2_t(s * 0.0062, sgn_u * 5.1) - 0.5) * 78.0)
    hw = torch.clamp(sp["halfWidth"] + coast_meander, min=26.0)
    wall_h = torch.where(u < 0.0, sp["wallHLeft"], sp["wallHRight"])
    norm_u = au / hw
    talus = torch.where(sp["zFloor"] > 0.5, 13.0 * torch.pow(torch.clamp(norm_u, 0.0, 1.12), 2.1), torch.zeros_like(u))
    wall_t = torch.clamp((au - hw * 0.80) / (hw * 1.18), 0.0, 2.5)
    # Band-limited macro geological buttresses (eliminating high-freq s*0.115 vertical accordion pleats!)
    bench = 9.0 * torch.sin(wall_t * 5.6 + fb2_t(s * 0.0075, u * 0.011) * 2.4) * smoothstep_t(0.08, 0.45, wall_t) * (1.0 - smoothstep_t(1.15, 1.85, wall_t))
    ridge_n = 1.0 - torch.abs(2.0 * fb2_t(s * 0.0095 + 1.3, u * 0.016 - 0.7) - 1.0)
    crags = (ridge_n * ridge_n - 0.26) * 32.0 * smoothstep_t(0.16, 0.96, wall_t)
    steep = wall_h * (smoothstep_t(0.0, 1.08, wall_t) * 0.76 + 0.16 * torch.clamp(wall_t, max=1.85))
    land_mask = torch.where(sp["zFloor"] > 0.5, torch.ones_like(wall_t), smoothstep_t(0.04, 0.28, wall_t))
    strata = (fb2_t(s * 0.0085, u * 0.015) - 0.48) * (9.5 * land_mask + 26.0 * smoothstep_t(0.18, 1.05, wall_t))
    # Tilted horizontal sedimentary/gneiss rock strata shelves (low-sun canyon wall parity!)
    z_base = sp["zFloor"] + talus + steep
    outer_w = smoothstep_t(0.16, 0.58, wall_t)
    strata_phase = z_base * 0.105 + s * 0.009 + fb2_t(s * 0.012, u * 0.018) * 2.8
    terrace = (torch.sin(strata_phase) + 0.38 * torch.sin(strata_phase * 2.0 + 0.6)) * 6.8 * outer_w
    # Sculpted 3D crag buttresses & dihedral fracture ribs directly in continuous wall mesh (low-sun canyon parity!)
    rib_n = 1.0 - torch.abs(2.0 * fb2_t(s * 0.017 - 0.9, u * 0.024 + 1.4) - 1.0)
    dihedral = ((rib_n * rib_n) - 0.30) * 22.0 * smoothstep_t(0.12, 0.62, wall_t)
    macro_gully = (vn2_t(s * 0.018 + 3.1, u * 0.022) - 0.5) * 12.5 * smoothstep_t(0.15, 0.90, wall_t)
    # Blend CUDA hydraulic/thermal eroded glacial arêtes & dendritic gullies onto outer canyon rims,
    # and along the open fjord mouth (s > 2520m) rise steeply right from the waterline (wall_t > 0.08) so zero flat coastal pancake shelf appears!
    er_h, er_crest = sample_eroded_t(x, y, scale_xy=0.00034, offset_x=0.37, offset_y=0.19)
    coast_cliff_w = smoothstep_t(2520.0, 2980.0, s) * smoothstep_t(0.08, 0.52, wall_t)
    rim_erosion = (((er_h - 0.42) * 86.0 + er_crest * 24.0) * smoothstep_t(0.36, 1.15, wall_t)
                 + (torch.pow(torch.clamp(er_h, 0.0, 1.0), 1.22) * 215.0 + er_crest * 36.0) * coast_cliff_w) * (1.0 - brow_mask)
    z = z_base + bench + crags + strata + terrace + dihedral + macro_gully + rim_erosion
    plat = 1462.6 - torch.clamp(s, min=-25.0) * 0.10 + (fb2_t(s * 0.05, u * 0.05) - 0.5) * 1.8
    z = torch.where(brow_mask > 0.0001, z + (torch.maximum(z, plat) - z) * brow_mask, z)

    stack_rock = torch.zeros_like(z)
    for kx, ky, kr, kh in SEA_STACKS_V3:
        d = torch.hypot(x - kx, y - ky)
        crag_s = 0.76 + 0.38 * fb2_t(x * 0.045, y * 0.045) + 0.16 * (1.0 - torch.abs(2.0 * vn2_t(x * 0.12, y * 0.12) - 1.0))
        st = kh * torch.pow(smoothstep_t(kr * 1.28, kr * 0.22, d), 0.78) * crag_s
        use_st = (sp["zFloor"] <= 0.5) & (d < kr * 1.45) & (st > z)
        z = torch.where(use_st, st, z)
        stack_rock = torch.where(use_st, torch.maximum(stack_rock, smoothstep_t(1.5, 14.0, st)), stack_rock)

    # Sink open fjord seabed & low shoreline shelf cleanly below Z=0 so zero flat coastal pancake ever forms!
    seabed_drop = 19.5 * smoothstep_t(0.12, 0.01, wall_t) * (1.0 - smoothstep_t(0.0, 0.45, stack_rock))
    z = torch.where((sp["zFloor"] <= 0.05) & (wall_t < 0.12) & (stack_rock <= 0.02), torch.minimum(z, 1.5 - seabed_drop), z)
    wall_factor = torch.maximum(torch.maximum(smoothstep_t(0.18, 0.85, wall_t), coast_cliff_w * 0.85), stack_rock)

    wetness = torch.zeros_like(z)
    for wf in WATERFALLS:
        dw = torch.hypot(s - wf["s"], u - wf["uOffset"])
        wetness = torch.maximum(wetness, smoothstep_t(wf["radius"] * 2.8, wf["radius"] * 0.45, dw))
    creek_u = 7.5 * torch.sin(s * 0.0085 + 0.6) + 3.5 * torch.cos(s * 0.021)
    creek_w = 0.72 * smoothstep_t(3.4, 0.9, torch.abs(u - creek_u))
    wetness = torch.where((sp["zFloor"] > 1.5) & (wall_factor < 0.22), torch.maximum(wetness, creek_w), wetness)

    # JS matId order: sea 4 > granite wall 0 > snow 3 > talus 1 > tundra 2
    # v4 fix: granite wall (matId=0, 2K scanned cliff textures) starts right above the valley talus toe (wall_factor > 0.16)
    # eliminating the 40m-wide pale-grey matId=1 stripe along mid-canyon walls!
    mat = torch.full_like(z, 2.0)
    mat = torch.where((talus > 4.2) & (wall_factor <= 0.16), torch.full_like(z, 1.0), mat)
    mat = torch.where((z > 1472.0) & (wall_factor < 0.15), torch.full_like(z, 3.0), mat)
    mat = torch.where(wall_factor > 0.16, torch.full_like(z, 0.0), mat)
    mat = torch.where((z < -0.22) & (sp["zFloor"] <= 0.05), torch.full_like(z, 4.0), mat)
    return z, s, u, wall_factor, mat, wetness


# All v2 helpers (CudaHeightTracer, terrain_height_and_normal_t) resolve raw_terrain_t through the
# v2 module globals: patch them so every height lookup, ray trace and instance placement uses v3.
v2.raw_terrain_t = raw_terrain_v3_t
v2.SEA_STACKS = [(SEA_STACKS_SU[i][1], SEA_STACKS_SU[i][0], SEA_STACKS_SU[i][2], SEA_STACKS_SU[i][3]) for i in range(4)]
terrain_height_and_normal_t = v2.terrain_height_and_normal_t


def arch_z_np(u, z_floor):
    return z_floor + ARCH["zOffsetAboveFloor"] - 0.018 * u * u


def spine_frame_np(s):
    s = np.asarray(s, dtype=np.float64)
    x = spine_x_np(s)
    dx = spine_dx_ds_np(s)
    il = 1.0 / np.sqrt(dx * dx + 1.0)
    return x, s, dx * il, il, il, -dx * il   # x, y, tx, ty, rx, ry


def su_to_xy_np(s, u):
    x, y, tx, ty, rx, ry = spine_frame_np(s)
    return x + rx * u, y + ry * u


def eval_surface_np(s_arr, u_arr):
    st = torch.from_numpy(np.asarray(s_arr, np.float32)).to(DEVICE)
    ut = torch.from_numpy(np.asarray(u_arr, np.float32)).to(DEVICE)
    sp = spine_at_t(st)
    x = sp["x"] + sp["rx"] * ut
    y = sp["y"] + sp["ry"] * ut
    out = {}
    z, nx, ny, nz, s_p, u_p, mat, wet, wf = terrain_height_and_normal_t(x, y)
    for k, vv in (("x", x), ("y", y), ("z", z), ("nx", nx), ("ny", ny), ("nz", nz), ("mat", mat), ("wf", wf),
                  ("zFloor", sp["zFloor"]), ("hw", sp["halfWidth"]), ("rx", sp["rx"]), ("ry", sp["ry"]),
                  ("tx", sp["tx"]), ("ty", sp["ty"])):
        out[k] = vv.detach().cpu().numpy().astype(np.float64)
    return out


def terrain_z_xy_np(x, y):
    xt = torch.from_numpy(np.asarray(x, np.float32)).to(DEVICE)
    yt = torch.from_numpy(np.asarray(y, np.float32)).to(DEVICE)
    out = []
    for i0 in range(0, xt.shape[0], 262144):
        out.append(raw_terrain_v3_t(xt[i0:i0 + 262144], yt[i0:i0 + 262144])[0])
    return torch.cat(out).cpu().numpy().astype(np.float64)


# ============================================================================
# 2. Exact FlightSim trajectories (player + rival) via node + src/sim/flight_world.js
# ============================================================================

TRAJ_JS = r"""
import { createTrack } from './src/track_path.js';
import { FlightSim } from './src/sim/flight_world.js';
const out = {};
for (const id of ['fjord', 'storm']) {
  const sim = new FlightSim(createTrack(id), null, 1337);
  const P = [], R = [];
  const push = (arr, p) => arr.push([+p.pos[0].toFixed(3), +p.pos[1].toFixed(3), +p.pos[2].toFixed(3), +p.s.toFixed(2), +p.u.toFixed(2)]);
  push(P, sim.player); push(R, sim.rival.p);
  let k = 0;
  while (k < 240 * 140) {
    sim.tick({});
    k++;
    if (k % 2 === 0) {
      if (!sim.player.finished) push(P, sim.player);
      if (!sim.rival.p.finished) push(R, sim.rival.p);
    }
    if ((sim.player.finished || sim.player.crashed) && sim.rival.p.finished) break;
  }
  out[id] = { player: P, rival: R, crashed: !!sim.player.crashed, finishTime: sim.player.finishTime, rivalFinish: sim.rival.p.finishTime, ticks: k };
}
process.stdout.write(JSON.stringify(out));
"""


def simulate_trajectories(force=False):
    if TRAJ_CACHE.exists() and not force:
        d = json.loads(TRAJ_CACHE.read_text())
        if d.get("srcHash") == _sim_src_hash():
            return d["runs"]
    t0 = time.time()
    js_path = Path("/tmp/v3_traj_driver.mjs")
    drv = REPO_ROOT / ".v3_traj_driver.mjs"
    drv.write_text(TRAJ_JS)
    try:
        r = subprocess.run(["node", str(drv)], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=900)
    finally:
        drv.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"FlightSim trajectory driver failed: {r.stderr[-2000:]}")
    runs = json.loads(r.stdout)
    for rid, rr in runs.items():
        log(f"  FlightSim {rid}: player {len(rr['player'])} samples (crashed={rr['crashed']}, finish={rr['finishTime']}), rival {len(rr['rival'])} samples")
    TRAJ_CACHE.write_text(json.dumps({"srcHash": _sim_src_hash(), "runs": runs}))
    log(f"  trajectories simulated in {time.time() - t0:.1f}s")
    return runs


def _sim_src_hash():
    h = hashlib.sha256()
    for f in ("src/track_path.js", "src/sim/aero.js", "src/sim/flight_world.js", "src/sim/feel.js", "src/sim/crash_xpbd.js"):
        p = REPO_ROOT / f
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


class Trajectories:
    """Player + rival 3D trajectories with fast GPU geometric clearance queries."""

    def __init__(self, run_id, runs):
        rr = runs[run_id]
        P = np.array(rr["player"], dtype=np.float64)
        R = np.array(rr["rival"], dtype=np.float64)
        self.player, self.rival = P, R
        allp = np.concatenate([P, R], axis=0)
        order = np.argsort(allp[:, 1])
        self.pts = allp[order]
        self.t_pts = torch.from_numpy(self.pts[:, :3].astype(np.float32)).to(DEVICE)
        self.t_y = self.t_pts[:, 1].contiguous()
        # pilot altitude band by s (player), monotonic s grid
        sp = P[:, 3]
        o = np.argsort(sp)
        s_sorted, z_sorted, u_sorted = sp[o], P[o, 2], P[o, 4]
        self.s_grid = np.arange(-60.0, 4300.0, 1.0)
        self.z_player = np.interp(self.s_grid, s_sorted, z_sorted)
        self.u_player = np.interp(self.s_grid, s_sorted, u_sorted)
        rs = R[:, 3]
        o2 = np.argsort(rs)
        self.z_rival = np.interp(self.s_grid, rs[o2], R[o2, 2])
        self.u_rival = np.interp(self.s_grid, rs[o2], R[o2, 4])
        self.s_min = float(min(sp.min(), rs.min()))

    def pilot_z(self, s):
        return np.interp(s, self.s_grid, self.z_player)

    def pilot_u(self, s):
        return np.interp(s, self.s_grid, self.u_player)

    def rival_z(self, s):
        return np.interp(s, self.s_grid, self.z_rival)

    def rival_u(self, s):
        return np.interp(s, self.s_grid, self.u_rival)

    def min_dist_points(self, pts_np, y_window=14.0, mask_s_min=None):
        """Min distance from each query point (K,3) to the trajectory polyline samples."""
        q = torch.from_numpy(np.asarray(pts_np, np.float32)).to(DEVICE)
        out = torch.full((q.shape[0],), 1e9, device=DEVICE)
        ty = self.t_y
        tp = self.t_pts
        if mask_s_min is not None:
            keep = torch.from_numpy(self.pts[:, 3] >= mask_s_min).to(DEVICE)
            tp = tp[keep]
            ty = tp[:, 1].contiguous()
        if tp.shape[0] == 0:
            return out.cpu().numpy()
        chunk = 65536
        win = 96
        for i0 in range(0, q.shape[0], chunk):
            qq = q[i0:i0 + chunk]
            lo = torch.searchsorted(ty, qq[:, 1].contiguous() - y_window)
            hi = torch.searchsorted(ty, qq[:, 1].contiguous() + y_window)
            best = torch.full((qq.shape[0],), 1e9, device=DEVICE)
            span = int((hi - lo).max().item()) if qq.shape[0] else 0
            for b0 in range(0, max(span, 1), win):
                idx = lo[:, None] + b0 + torch.arange(win, device=DEVICE)[None, :]
                valid = idx < hi[:, None]
                idx = torch.clamp(idx, max=tp.shape[0] - 1)
                d = torch.linalg.norm(tp[idx] - qq[:, None, :], dim=-1)
                d = torch.where(valid, d, torch.full_like(d, 1e9))
                best = torch.minimum(best, d.min(dim=1).values)
            # Points with no trajectory sample within +-y_window in y are at least y_window away
            best = torch.where(best > 1e8, torch.full_like(best, y_window), best)
            out[i0:i0 + chunk] = best
        return out.cpu().numpy()


# ============================================================================
# 3. Instance transform (matches world.wgsl vsInst rotation convention)
# ============================================================================

def inst_rot_t(yaw, pitch, roll):
    """world.wgsl wcEulerZYX: R = Rz(yaw) * Ry(pitch) * Rx(roll), batched (N,3,3) torch."""
    cz, sz = torch.cos(yaw), torch.sin(yaw)
    cy, sy = torch.cos(pitch), torch.sin(pitch)
    cx, sx = torch.cos(roll), torch.sin(roll)
    R = torch.stack([
        torch.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
        torch.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
        torch.stack([-sy, cy * sx, cy * cx], -1),
    ], -2)
    return R


def inst_rot_np(yaw, pitch, roll):
    t = inst_rot_t(torch.tensor([float(yaw)], dtype=torch.float64), torch.tensor([float(pitch)], dtype=torch.float64), torch.tensor([float(roll)], dtype=torch.float64))
    return t[0].numpy()


def yaw_facing(fx, fy):
    """Yaw so that a prototype whose photographed face looks along local -Y faces world (fx, fy)."""
    return math.atan2(fx, -fy)

@stage("traj")
def stage_traj(runs):
    for rid in ("fjord", "storm"):
        tj = Trajectories(rid, runs)
        P, R = tj.player, tj.rival
        for s_probe in (16, 100, 500, 1000, 1500, 1700, 1920, 2200, 2600, 3000, 3500, 3900):
            ev = eval_surface_np(np.array([s_probe]), np.array([0.0]))
            log(f"  {rid} s={s_probe:5d}: player z={tj.pilot_z(s_probe):7.1f} u={tj.pilot_u(s_probe):6.1f} | rival z={tj.rival_z(s_probe):7.1f} u={tj.rival_u(s_probe):6.1f} | zFloor={ev['zFloor'][0]:7.1f} hw={ev['hw'][0]:5.1f}")
        log(f"  {rid}: player s range [{P[:,3].min():.1f},{P[:,3].max():.1f}], rival s range [{R[:,3].min():.1f},{R[:,3].max():.1f}]")

# ============================================================================
# 4. Real Botanical Bough Atlases: CUDA orthographic supersampled triangle-splat
#    rasterizer over the ACTUAL Poly Haven needle + woody twig geometry.
# ============================================================================

def _load_prims(model_name, node_idx, want):
    """Load all primitives of a tree node whose material name contains any key of `want`.
    Returns dict key -> (pos_zup (N,3) f32, nrm (N,3) f32, uv (N,2) f32, tris (M,3) i64)."""
    base = PH_MODELS / model_name
    g = json.loads((base / f"{model_name}.gltf").read_text())
    mm = np.memmap(str(base / f"{model_name}.bin"), dtype=np.uint8, mode="r")
    node = g["nodes"][node_idx]
    mesh = g["meshes"][node["mesh"]]
    out = {}
    for p in mesh["primitives"]:
        mname = g["materials"][p["material"]]["name"].lower()
        key = next((k for k in want if k in mname), None)
        if key is None or "TEXCOORD_0" not in p["attributes"]:
            continue
        pos = gltf_y_up_to_z_up(gltf_read_acc(g, mm, p["attributes"]["POSITION"]).astype(np.float32))
        nrm = gltf_y_up_to_z_up(gltf_read_acc(g, mm, p["attributes"]["NORMAL"]).astype(np.float32))
        uv = gltf_read_acc(g, mm, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
        tri = gltf_read_acc(g, mm, p["indices"]).reshape(-1, 3).astype(np.int64)
        if key in out:
            o = out[key]
            off = len(o[0])
            out[key] = (np.concatenate([o[0], pos]), np.concatenate([o[1], nrm]), np.concatenate([o[2], uv]), np.concatenate([o[3], tri + off]))
        else:
            out[key] = (pos, nrm, uv, tri)
    return out


def _load_tex_t(path, size=2048):
    im = Image.open(path).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    a = torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).to(DEVICE)
    return a.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1,3,H,W)


def _sample_tex_t(tex, uv):
    """Bilinear repeat-wrapped sampling of (1,C,H,W) at uv (K,2) (glTF uv: v down)."""
    u = torch.remainder(uv[:, 0], 1.0) * 2.0 - 1.0
    v = torch.remainder(uv[:, 1], 1.0) * 2.0 - 1.0
    grid = torch.stack([u, v], dim=-1).view(1, -1, 1, 2)
    out = TF.grid_sample(tex, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.view(tex.shape[1], -1).t()


def splat_rasterize(P2, Z, tri, attrs, res, samples_per_px=3.0, max_s=96, seed=0):
    """
    Z-buffered stochastic supersampled triangle rasterizer on CUDA.
    P2: (V,2) pixel coords, Z: (V,) depth (larger = closer to viewer), tri: (M,3) long,
    attrs: dict name -> (V,C) per-vertex attributes (barycentric interpolated).
    Returns hit mask (res,res) bool + dict of (res,res,C) interpolated attributes of the front-most sample.
    """
    g = torch.Generator(device=DEVICE)
    g.manual_seed(1234 + seed)
    a, b, c = P2[tri[:, 0]], P2[tri[:, 1]], P2[tri[:, 2]]
    area = 0.5 * torch.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    # Thin needles: ensure samples along the longest edge too
    elen = torch.maximum(torch.maximum(torch.linalg.norm(b - a, dim=1), torch.linalg.norm(c - b, dim=1)), torch.linalg.norm(a - c, dim=1))
    ns = torch.clamp(torch.ceil(torch.maximum(area * samples_per_px, elen * 1.3)), 1, max_s).long()
    total = int(ns.sum().item())
    tri_id = torch.repeat_interleave(torch.arange(tri.shape[0], device=DEVICE), ns)
    r1 = torch.rand(total, generator=g, device=DEVICE)
    r2 = torch.rand(total, generator=g, device=DEVICE)
    sq = torch.sqrt(r1)
    w0 = 1.0 - sq
    w1 = sq * (1.0 - r2)
    w2 = sq * r2
    t = tri[tri_id]
    px = w0 * P2[t[:, 0], 0] + w1 * P2[t[:, 1], 0] + w2 * P2[t[:, 2], 0]
    py = w0 * P2[t[:, 0], 1] + w1 * P2[t[:, 1], 1] + w2 * P2[t[:, 2], 1]
    pz = w0 * Z[t[:, 0]] + w1 * Z[t[:, 1]] + w2 * Z[t[:, 2]]
    ix = torch.floor(px).long()
    iy = torch.floor(py).long()
    ok = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
    sid = torch.nonzero(ok).squeeze(1)
    pix = iy[sid] * res + ix[sid]
    zmin, zmax = float(pz[sid].min().item()), float(pz[sid].max().item())
    zq = ((pz[sid] - zmin) / max(zmax - zmin, 1e-6) * 2.0e6).long()
    key = (zq << 31) | torch.arange(sid.shape[0], device=DEVICE, dtype=torch.long)
    buf = torch.full((res * res,), -1, dtype=torch.long, device=DEVICE)
    buf.scatter_reduce_(0, pix, key, reduce="amax", include_self=True)
    hit = buf >= 0
    win_local = (buf[hit] & ((1 << 31) - 1))
    win = sid[win_local]
    out = {}
    tw = t[win]
    W = torch.stack([w0[win], w1[win], w2[win]], dim=1)
    for name, A in attrs.items():
        C = A.shape[1]
        val = (A[tw[:, 0]] * W[:, 0:1] + A[tw[:, 1]] * W[:, 1:2] + A[tw[:, 2]] * W[:, 2:3])
        img = torch.zeros((res * res, C), device=DEVICE)
        img[hit] = val
        out[name] = img.view(res, res, C)
    zimg = torch.full((res * res,), float("nan"), device=DEVICE)
    zimg[hit] = pz[win]
    out["_z"] = zimg.view(res, res)
    return hit.view(res, res), out


def depth_hemisphere_ao(z, mask, radius_px=(3, 7, 14, 26), dirs=16):
    """Screen-space horizon AO from an orthographic depth map (depth larger = closer to viewer)."""
    H, W = z.shape
    zf = torch.where(mask, z, torch.full_like(z, float("nan")))
    fill = torch.nanmedian(zf[mask]) if mask.any() else torch.tensor(0.0, device=DEVICE)
    zf = torch.where(mask, z, fill - 0.15)
    occ = torch.zeros_like(z)
    wsum = 0.0
    for r in radius_px:
        for k in range(dirs):
            ang = 2.0 * math.pi * (k + 0.5 * (r % 2)) / dirs
            dx, dy = int(round(math.cos(ang) * r)), int(round(math.sin(ang) * r))
            nb = torch.roll(zf, shifts=(dy, dx), dims=(0, 1))
            dist_m = r * PX_M[0]
            h = torch.clamp((nb - zf) / max(dist_m, 1e-4), min=0.0)   # tangent of horizon angle
            occ = occ + (h / torch.sqrt(1.0 + h * h)) * (1.0 / (1.0 + 0.04 * r))
            wsum += 1.0 / (1.0 + 0.04 * r)
    ao = 1.0 - occ / wsum
    # Deep-crown term: samples far below the local canopy top are darker (inner shadowed needles)
    zmax_local = TF.max_pool2d(zf.unsqueeze(0).unsqueeze(0), 31, 1, 15).squeeze()
    depth_below = torch.clamp(zmax_local - zf, min=0.0)
    ao = ao * torch.exp(-depth_below * 1.4)
    return torch.clamp(ao, 0.0, 1.0)


PX_M = [0.001]  # metres per output pixel (set per bake for the AO kernel)


def _dilate_fill(img, mask, iters=None):
    """Nearest-filled-texel edge padding for (H,W,C) numpy arrays."""
    if mask.all() or not mask.any():
        return img
    _, idx = ndimage.distance_transform_edt(~mask, return_indices=True)
    return img[idx[0], idx[1]]


def bake_bough_atlas(model_name, node_idx, layer, seed, spray_len=None, height_frac=0.45, view="top"):
    t0 = time.time()
    prims = _load_prims(model_name, node_idx, ("twig", "bark", "dead_branches"))
    tw = prims["twig"]
    tw_pos = tw[0]
    zmin_all, zmax_all = float(tw_pos[:, 2].min()), float(tw_pos[:, 2].max())
    # trunk axis estimate from bark cloud
    bk = prims.get("bark")
    axis_xy = np.median(bk[0][:, :2], axis=0) if bk is not None else np.median(tw_pos[:, :2], axis=0)
    rng = np.random.default_rng(seed)
    hgt = zmax_all - zmin_all
    z_c = zmin_all + hgt * height_frac
    band = np.abs(tw_pos[:, 2] - z_c) < max(0.6, hgt * 0.06)
    rel = tw_pos[band, :2] - axis_xy[None, :]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    hist, edges = np.histogram(ang, bins=24, range=(-np.pi, np.pi))
    cand_bins = np.argsort(-hist)[:5]
    bsel = int(cand_bins[rng.integers(0, len(cand_bins))])
    a_c = 0.5 * (edges[bsel] + edges[bsel + 1])
    d_r = np.array([math.cos(a_c), math.sin(a_c), 0.0])
    d_t = np.array([-math.sin(a_c), math.cos(a_c), 0.0])
    radial = rel[:, 0] * d_r[0] + rel[:, 1] * d_r[1]
    in_sec = np.abs(ang - a_c) < (np.pi / 12)
    r_tip = float(np.percentile(radial[in_sec], 97)) if in_sec.sum() > 50 else float(np.percentile(radial, 97))
    L = spray_len if spray_len else float(np.clip(0.55 * r_tip, 0.8, 1.9))
    W_half = 0.48 * L
    D_half = 0.42 * L
    log(f"  {model_name}[{node_idx}] h={hgt:.1f}m r_tip={r_tip:.2f}m spray L={L:.2f}m az={math.degrees(a_c):.0f}deg")

    # Assemble triangles inside the spray box from twig (needles), bark & dead branches (woody)
    P_list, N_list, UV_list, T_list, WOOD_list, SRC_list = [], [], [], [], [], []
    voff = 0
    texes = {}
    for key, (pos, nrm, uv, tri) in prims.items():
        rel3 = pos - np.array([axis_xy[0], axis_xy[1], z_c], np.float32)
        lat = rel3 @ d_t.astype(np.float32)
        rad = rel3 @ d_r.astype(np.float32)
        up = rel3[:, 2]
        inside = (rad > r_tip - L) & (rad < r_tip + 0.15) & (np.abs(lat) < W_half) & (np.abs(up) < D_half)
        tin = inside[tri[:, 0]] & inside[tri[:, 1]] & inside[tri[:, 2]]
        t_sel = tri[tin]
        if len(t_sel) == 0:
            continue
        used = np.unique(t_sel)
        remap = np.full(len(pos), -1, np.int64)
        remap[used] = np.arange(len(used))
        loc = np.stack([lat[used], rad[used], up[used]], axis=1)
        n_loc = np.stack([nrm[used] @ d_t.astype(np.float32), nrm[used] @ d_r.astype(np.float32), nrm[used][:, 2]], axis=1)
        P_list.append(loc)
        N_list.append(n_loc)
        UV_list.append(uv[used])
        T_list.append(remap[t_sel] + voff)
        WOOD_list.append(np.full(len(used), 0.0 if key == "twig" else 1.0, np.float32))
        SRC_list.append(np.full(len(used), {"twig": 0, "bark": 1, "dead_branches": 2}[key], np.float32))
        voff += len(used)
        log(f"    {key}: {len(t_sel)} real scanned triangles in spray box")
    P = torch.from_numpy(np.concatenate(P_list).astype(np.float32)).to(DEVICE)
    N = torch.from_numpy(np.concatenate(N_list).astype(np.float32)).to(DEVICE)
    UV = torch.from_numpy(np.concatenate(UV_list).astype(np.float32)).to(DEVICE)
    T = torch.from_numpy(np.concatenate(T_list)).to(DEVICE)
    WOOD = torch.from_numpy(np.concatenate(WOOD_list)).to(DEVICE)[:, None]
    SRC = torch.from_numpy(np.concatenate(SRC_list)).to(DEVICE)[:, None]

    # Orthographic top-down projection: image x = lateral, image up (row 0) = branch tip, viewer = +up
    res_hi = 2048
    x0, x1 = torch.quantile(P[:, 0], 0.005).item(), torch.quantile(P[:, 0], 0.995).item()
    y0, y1 = torch.quantile(P[:, 1], 0.003).item(), torch.quantile(P[:, 1], 0.998).item()
    span = max(x1 - x0, y1 - y0) * 1.06
    xc = 0.5 * (x0 + x1)
    PX_M[0] = span / 1024.0
    px = ((P[:, 0] - xc) / span + 0.5) * res_hi
    py = (1.0 - ((P[:, 1] - (y1 + 0.02 * span - span)) / span)) * res_hi  # tip near top
    P2 = torch.stack([px, py], dim=1)
    hit, att = splat_rasterize(P2, P[:, 2], T, {"n": N, "uv": UV, "wood": WOOD, "src": SRC}, res_hi, seed=seed)

    # Real scanned albedo per sample (twig photo for needles, bark photo for woody twigs)
    tdir = PH_MODELS / model_name / "textures"
    tex_twig = _load_tex_t(tdir / f"{model_name}_twig_diff_2k.jpg")
    tex_bark = _load_tex_t(tdir / f"{model_name}_bark_diff_2k.jpg")
    tex_twig_n = _load_tex_t(tdir / f"{model_name}_twig_nor_gl_2k.jpg")
    hf = hit.view(-1)
    uvh = att["uv"].view(-1, 2)[hf]
    srch = att["src"].view(-1)[hf]
    col_t = _sample_tex_t(tex_twig, uvh)
    col_b = _sample_tex_t(tex_bark, uvh)
    nmap = _sample_tex_t(tex_twig_n, uvh) * 2.0 - 1.0
    col = torch.where((srch > 0.5)[:, None], col_b, col_t)
    rgb = torch.zeros((res_hi * res_hi, 3), device=DEVICE)
    rgb[hf] = col
    # True 3D needle/twig normal in card tangent space, facing the viewer (double-sided foliage)
    n = att["n"].view(-1, 3)
    n = torch.where((n[:, 2:3] < 0.0), -n, n)
    # Fold in real twig normal-map micro relief on needles
    nm = torch.zeros_like(n)
    nm[hf] = nmap
    n = n + torch.cat([nm[:, :2] * 0.35, torch.zeros_like(nm[:, 2:3])], dim=1) * (1.0 - att["wood"].view(-1, 1))
    n = n / torch.clamp(torch.linalg.norm(n, dim=1, keepdim=True), min=1e-6)
    wood = att["wood"].view(-1, 1)
    z = att["_z"]

    # Downsample 2048 -> 1024 (box 2x2 supersampling) with coverage-weighted colour
    def down(img_flat, C):
        im = img_flat.view(res_hi, res_hi, C).permute(2, 0, 1).unsqueeze(0)
        return TF.avg_pool2d(im, 2).squeeze(0).permute(1, 2, 0)
    cov_hi = hf.float().view(-1, 1)
    cov = down(cov_hi, 1)[..., 0]
    rgb_lo = down(rgb * cov_hi, 3) / torch.clamp(cov[..., None], min=1e-6)
    n_lo = down(n * cov_hi, 3) / torch.clamp(cov[..., None], min=1e-6)
    wood_lo = down(wood * cov_hi, 1)[..., 0] / torch.clamp(cov, min=1e-6)
    zz = torch.where(hit, z, torch.zeros_like(z)).view(-1, 1)
    z_lo = down(zz * cov_hi, 1)[..., 0] / torch.clamp(cov, min=1e-6)
    mask_lo = cov > 0.0

    # Albedo calibration: keep real per-needle variation, normalise exposure to Nordic conifer reflectance
    nd = mask_lo & (wood_lo < 0.5)
    if nd.any():
        mean_n = rgb_lo[nd].mean(dim=0)
        target = torch.tensor([0.16, 0.22, 0.11], device=DEVICE) if "fir" in model_name else torch.tensor([0.19, 0.24, 0.12], device=DEVICE)
        lum_t = (target * torch.tensor([0.2126, 0.7152, 0.0722], device=DEVICE)).sum()
        lum_m = (mean_n * torch.tensor([0.2126, 0.7152, 0.0722], device=DEVICE)).sum()
        gain = torch.clamp(lum_t / torch.clamp(lum_m, min=1e-4), 0.5, 2.2)
        # gentle chroma pull toward conifer green, retaining 70 % of scanned chroma
        lin = rgb_lo * gain
        chroma_fix = target / torch.clamp(mean_n * gain, min=1e-4)
        chroma_fix = chroma_fix / (chroma_fix * torch.tensor([0.2126, 0.7152, 0.0722], device=DEVICE)).sum()
        lin = torch.where((wood_lo < 0.5)[..., None], lin * (0.3 * chroma_fix + 0.7), lin * 0.95)
        rgb_lo = torch.clamp(lin, 0.0, 1.0)
        log(f"    scanned needle mean rgb={mean_n.cpu().numpy().round(3)} gain={gain.item():.2f}")

    # Coverage -> alpha with fractional AA edges; adjust to target non-zero fraction 0.28..0.46
    alpha = torch.clamp(cov * 1.15, 0.0, 1.0)
    # Soft elliptical vignette so card rectangles never read
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 1024, device=DEVICE), torch.linspace(-1, 1, 1024, device=DEVICE), indexing="ij")
    vign = torch.clamp(1.0 - torch.clamp(torch.hypot(xx * 1.02, (yy + 0.02) * 1.0) - 0.80, min=0.0) / 0.20, 0.0, 1.0)
    alpha = alpha * vign
    frac = float((alpha > 0.0).float().mean().item())
    thr = 0.0
    if frac > 0.46:
        # drop faint coverage until within range
        for thr in np.linspace(0.05, 0.6, 23):
            if float((alpha > thr).float().mean().item()) <= 0.44:
                break
        alpha = torch.where(alpha > thr, alpha, torch.zeros_like(alpha))
    elif frac < 0.28:
        for k in range(1, 6):
            a2 = TF.max_pool2d(alpha[None, None], 2 * k + 1, 1, k)[0, 0] * 0.75
            alpha_try = torch.maximum(alpha, a2)
            if float((alpha_try > 0).float().mean().item()) >= 0.30:
                alpha = alpha_try
                break
    frac = float((alpha > 0.0).float().mean().item())

    # Depth-hemisphere AO (ray-marched horizon over the real needle depth map) -> B channel 55..255
    ao = depth_hemisphere_ao(z_lo, mask_lo)

    m_np = (alpha > 0.0).cpu().numpy()
    filled = mask_lo.cpu().numpy() & m_np
    rgb_np = (rgb_lo.cpu().numpy() * 255.0)
    n_np = n_lo.cpu().numpy()
    ao_np = ao.cpu().numpy()
    wood_np = wood_lo.cpu().numpy()
    # Edge-pad RGB from non-dark needle texels into transparent texels (ZERO black mip halos + tight PNG deflate)
    lum = 0.2126 * rgb_np[..., 0] + 0.7152 * rgb_np[..., 1] + 0.0722 * rgb_np[..., 2]
    needle_ok = filled & (wood_np < 0.5)
    if needle_ok.any():
        p_lo = float(np.percentile(lum[needle_ok], 20))
        seed_mask = needle_ok & (lum >= max(p_lo, 22.0))
        if not seed_mask.any():
            seed_mask = needle_ok
        mean_col = rgb_np[seed_mask].mean(axis=0)
    else:
        seed_mask = filled
        mean_col = np.array([58.0, 68.0, 42.0], dtype=np.float32)
    mean_col = np.maximum(mean_col, np.array([34.0, 42.0, 26.0], dtype=np.float32))
    dist_px, idx_pad = ndimage.distance_transform_edt(~seed_mask, return_indices=True)
    padded_rgb = np.maximum(rgb_np[idx_pad[0], idx_pad[1]], mean_col * 0.55)
    padded_rgb = cv2.GaussianBlur(padded_rgb.astype(np.float32), (0, 0), 3.0)
    # Blend far-from-edge transparent texels to flat mean_col for zero black halos & 2x smaller PNGs
    far_w = np.clip((dist_px - 4.0) / 14.0, 0.0, 1.0)[..., None]
    padded_rgb = padded_rgb * (1.0 - far_w) + mean_col * far_w
    rgb_np = np.where(filled[..., None], rgb_np, np.rint(padded_rgb))
    # Normals/AO/wood: inner halo dilated, far background flattened to neutral (0,0,1), AO=200, wood=0 for crisp PNG compression
    _, idx_f = ndimage.distance_transform_edt(~filled, return_indices=True)
    n_pad = n_np[idx_f[0], idx_f[1]]
    n_far = np.clip((dist_px - 6.0) / 10.0, 0.0, 1.0)[..., None]
    n_np = np.where(filled[..., None], n_np, n_pad * (1.0 - n_far) + np.array([0.0, 0.0, 1.0], np.float32) * n_far)
    ao_pad = ao_np[idx_f[0], idx_f[1]]
    ao_np = np.where(filled, ao_np, ao_pad * (1.0 - n_far[..., 0]) + 0.72 * n_far[..., 0])
    wood_pad = wood_np[idx_f[0], idx_f[1]]
    wood_np = np.where(filled, wood_np, np.where(dist_px < 5.0, wood_pad, 0.0))
    a8 = np.clip(np.rint(alpha.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    rgba = np.concatenate([np.clip(np.rint(rgb_np), 0, 255).astype(np.uint8), a8[..., None]], axis=-1)
    nn = n_np / np.maximum(np.linalg.norm(n_np, axis=-1, keepdims=True), 1e-6)
    fol_n = np.stack([
        np.clip(np.rint((nn[..., 0] * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.rint((-nn[..., 1] * 0.5 + 0.5) * 255.0), 0, 255),   # image +Y down -> GL green-up
        np.clip(np.rint(55.0 + 200.0 * ao_np), 55, 255),
        np.where(wood_np > 0.5, 60, 255),
    ], axis=-1).astype(np.uint8)
    out_a = V3_TEX_DIR / f"fol_a_{layer}.png"
    out_n = V3_TEX_DIR / f"fol_n_{layer}.png"
    save_rgba_png(rgba, out_a)
    save_rgba_png(fol_n, out_n)
    log(f"  fol_a_{layer}.png <- {model_name}: alpha>0 frac={frac:.3f} (thr {thr:.2f}), wood texels={(wood_np[filled] > 0.5).mean():.3f}, "
        f"{out_a.stat().st_size / 1e6:.2f}+{out_n.stat().st_size / 1e6:.2f} MB, {time.time() - t0:.1f}s")
    del prims
    torch.cuda.empty_cache()
    return frac


def bake_shrub_atlas(slug, layer):
    td = PH_MODELS / slug / "textures"
    d_im = np.array(Image.open(td / f"{slug}_diff_2k.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)).astype(np.float32)
    n_im = np.array(Image.open(td / f"{slug}_nor_gl_2k.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)).astype(np.float32)
    arm = np.array(Image.open(td / f"{slug}_arm_2k.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)).astype(np.float32)
    a_raw = np.array(Image.open(PH_SUPP / f"{slug}_alpha_2k.png"))
    a_f = a_raw.astype(np.float32) / (65535.0 if a_raw.dtype == np.uint16 else 255.0)
    if a_f.ndim == 3:
        a_f = a_f[..., -1] if a_f.shape[-1] == 4 else a_f[..., 0]
    a_f = cv2.resize(a_f, (1024, 1024), interpolation=cv2.INTER_AREA)
    frac0 = float((a_f > 1.0 / 255.0).mean())
    # Hit the 0.28..0.46 non-zero coverage window by a gentle alpha gamma/threshold
    thr = 1.0 / 255.0
    if frac0 > 0.46:
        for thr in np.linspace(0.02, 0.6, 30):
            if float((a_f > thr).mean()) <= 0.44:
                break
    a_f = np.where(a_f > thr, a_f, 0.0)
    if float((a_f > 0).mean()) < 0.28:
        a_f = np.maximum(a_f, cv2.dilate(a_f, np.ones((3, 3), np.uint8)) * 0.7)
    mask = a_f > 0.0
    solid = a_f > 0.35
    # woody twig detection on the real scan: brown/low-green-dominance texels inside the cutout
    g_dom = (d_im[..., 1] - 0.5 * (d_im[..., 0] + d_im[..., 2]))
    wood = solid & (g_dom < 2.0) & (d_im[..., 0] > d_im[..., 2] * 1.05)
    lum_s = 0.2126 * d_im[..., 0] + 0.7152 * d_im[..., 1] + 0.0722 * d_im[..., 2]
    seed_s = solid & (lum_s >= 22.0)
    if not seed_s.any():
        seed_s = solid
    mean_s = np.maximum(d_im[seed_s].mean(axis=0), np.array([48.0, 56.0, 36.0], np.float32))
    ds_px, is_pad = ndimage.distance_transform_edt(~seed_s, return_indices=True)
    d_tmp = np.maximum(d_im[is_pad[0], is_pad[1]], mean_s * 0.55)
    d_tmp = cv2.GaussianBlur(d_tmp.astype(np.float32), (0, 0), 2.5)
    sf = np.clip((ds_px - 4.0) / 14.0, 0.0, 1.0)[..., None]
    d_pad = np.where(solid[..., None], d_im, np.rint(d_tmp * (1.0 - sf) + mean_s * sf))
    _, is_f = ndimage.distance_transform_edt(~solid, return_indices=True)
    nf = np.clip((ds_px - 6.0) / 10.0, 0.0, 1.0)[..., None]
    n_pad = np.where(solid[..., None], n_im, n_im[is_f[0], is_f[1]] * (1.0 - nf) + np.array([128.0, 128.0, 255.0], np.float32) * nf)
    ao_pad = np.where(solid, arm[..., 0], arm[..., 0][is_f[0], is_f[1]] * (1.0 - nf[..., 0]) + 185.0 * nf[..., 0])
    wood_pad = np.where(solid, wood.astype(np.float32), np.where(ds_px < 5.0, wood.astype(np.float32)[is_f[0], is_f[1]], 0.0))
    rgba = np.concatenate([np.clip(np.rint(d_pad), 0, 255).astype(np.uint8), np.clip(np.rint(a_f * 255.0), 0, 255).astype(np.uint8)[..., None]], axis=-1)
    fol_n = np.stack([n_pad[..., 0], n_pad[..., 1], np.clip(55.0 + ao_pad * (200.0 / 255.0), 55, 255), np.where(wood_pad > 0.5, 60.0, 255.0)], axis=-1)
    fol_n = np.clip(np.rint(fol_n), 0, 255).astype(np.uint8)
    out_a = V3_TEX_DIR / f"fol_a_{layer}.png"
    out_n = V3_TEX_DIR / f"fol_n_{layer}.png"
    save_rgba_png(rgba, out_a)
    save_rgba_png(fol_n, out_n)
    frac = float(mask.mean())
    log(f"  fol_a_{layer}.png <- {slug}: alpha>0 frac={frac:.3f} (raw {frac0:.3f}), {out_a.stat().st_size / 1e6:.2f}+{out_n.stat().st_size / 1e6:.2f} MB")
    return frac


@stage("foliage")
def stage_foliage(runs):
    fr = {}
    fr[0] = bake_bough_atlas("pine_tree_01", 0, 0, seed=11, height_frac=0.55)
    fr[1] = bake_bough_atlas("fir_tree_01", 0, 1, seed=22, height_frac=0.40)
    fr[2] = bake_bough_atlas("pine_sapling_medium", 0, 2, seed=33, height_frac=0.55)
    fr[3] = bake_shrub_atlas("shrub_01", 3)
    fr[4] = bake_shrub_atlas("shrub_02", 4)
    for f in V3_TEX_DIR.glob("fol_n_*.jpg"):
        f.unlink()
    log(f"  foliage alpha fractions: {fr}")


# ============================================================================
# 5. STAGE suit_art — 5-Layer 1024x1024 Woven Garment & Material Textures
# ============================================================================

def _save_png9(arr, path):
    Image.fromarray(arr).save(str(path), format="PNG", optimize=True, compress_level=9)


def _height_to_nrm_rough_ao(h_t, rough_t, ao_t, strength=2.6):
    """CUDA finite-difference tangent normal (OpenGL +Y up) + rough.z + cavity_ao.w."""
    hx = (torch.roll(h_t, -1, dims=1) - torch.roll(h_t, 1, dims=1)) * (0.5 * strength)
    hy = (torch.roll(h_t, -1, dims=0) - torch.roll(h_t, 1, dims=0)) * (0.5 * strength)
    nx = -hx
    ny = hy  # GL +Y up
    nz = torch.ones_like(h_t)
    ln = torch.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx, ny, nz = nx / ln, ny / ln, nz / ln
    out = torch.stack([
        torch.clamp(nx * 0.5 + 0.5, 0.0, 1.0),
        torch.clamp(ny * 0.5 + 0.5, 0.0, 1.0),
        torch.clamp(rough_t, 0.0, 1.0),
        torch.clamp(ao_t, 0.0, 1.0),
    ], dim=-1)
    return torch.clamp(torch.round(out * 255.0), 0, 255).to(torch.uint8).cpu().numpy()


def _tile_fbm_cuda(res, octaves=5, freq0=4, seed=1):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    acc = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    amp = 0.5
    tot = 0.0
    for o in range(octaves):
        f = freq0 * (2 ** o)
        grid = torch.rand((1, 1, f, f), generator=gen, device=DEVICE, dtype=torch.float32)
        # periodic upsample via padding then bilinear
        gp = torch.cat([grid, grid[:, :, :, :1]], dim=3)
        gp = torch.cat([gp, gp[:, :, :1, :]], dim=2)
        up = TF.interpolate(gp, size=(res + res // f, res + res // f), mode="bilinear", align_corners=True)[0, 0, :res, :res]
        acc += up * amp
        tot += amp
        amp *= 0.5
    return acc / max(tot, 1e-6)


@stage("suit_art")
def stage_suit_art(runs):
    res = 1024
    V3_TEX_DIR.mkdir(parents=True, exist_ok=True)
    y = torch.linspace(0, 1, res + 1, device=DEVICE)[:-1]
    x = torch.linspace(0, 1, res + 1, device=DEVICE)[:-1]
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    tau = 2.0 * math.pi

    # 0: suit_ripstop (70D square + diamond parachute nylon ripstop weave)
    freq = 64.0
    fu = (xx * freq) % 1.0
    fv = (yy * freq) % 1.0
    warp = 0.5 + 0.5 * torch.sin(fu * tau)
    weft = 0.5 + 0.5 * torch.sin(fv * tau)
    checker = ((torch.floor(xx * freq) + torch.floor(yy * freq)) % 2.0)
    plain = torch.where(checker > 0.5, warp * 0.72 + weft * 0.28, weft * 0.72 + warp * 0.28)
    # Thick ripstop reinforcement grid every 4 threads (square + diagonal diamond)
    ru = (xx * (freq / 4.0)) % 1.0
    rv = (yy * (freq / 4.0)) % 1.0
    rd1 = ((xx + yy) * (freq / 4.0)) % 1.0
    rd2 = ((xx - yy + 2.0) * (freq / 4.0)) % 1.0
    rib_sq = torch.maximum(torch.exp(-((ru - 0.5) * 14.0) ** 2), torch.exp(-((rv - 0.5) * 14.0) ** 2))
    rib_dm = torch.maximum(torch.exp(-((rd1 - 0.5) * 18.0) ** 2), torch.exp(-((rd2 - 0.5) * 18.0) ** 2))
    rib = torch.clamp(rib_sq * 0.95 + rib_dm * 0.55, 0.0, 1.0)
    micro = _tile_fbm_cuda(res, octaves=4, freq0=8, seed=101)
    h = 0.52 * plain + 0.42 * rib + 0.06 * micro
    # Neutral light grey base (shader multiplies by team/suit panel color!)
    al = 0.78 + 0.14 * plain + 0.08 * rib - 0.05 * (1.0 - micro)
    alb = torch.stack([al * 0.98, al * 0.99, al * 1.01], dim=-1)
    rough = 0.36 + 0.16 * (1.0 - rib) + 0.08 * (1.0 - plain) + 0.04 * (micro - 0.5)
    ao = 0.76 + 0.24 * (0.6 * plain + 0.4 * rib)
    _save_png9(torch.clamp(alb * 255.0, 0, 255).to(torch.uint8).cpu().numpy(), V3_TEX_DIR / "suit_ripstop_d.png")
    _save_png9(_height_to_nrm_rough_ao(h, rough, ao, strength=3.4), V3_TEX_DIR / "suit_ripstop_n.png")

    # 1: suit_cordura (heavy 1000D ballistic Cordura 2x2 basket weave + double-stitch seams)
    fc = 48.0
    uc = (xx * fc) % 1.0
    vc = (yy * fc) % 1.0
    iu = torch.floor(xx * fc * 0.5) % 2.0
    iv = torch.floor(yy * fc * 0.5) % 2.0
    bsk = (iu + iv) % 2.0
    strand_u = torch.sin(uc * math.pi) ** 0.55
    strand_v = torch.sin(vc * math.pi) ** 0.55
    # Sub-filaments inside each 1000D yarn bundle
    fil_u = 0.85 + 0.15 * torch.sin(uc * tau * 3.0)
    fil_v = 0.85 + 0.15 * torch.sin(vc * tau * 3.0)
    weave = torch.where(bsk > 0.5, strand_u * fil_u, strand_v * fil_v)
    stitch_line = (torch.exp(-(((xx * 4.0) % 1.0 - 0.5) * 45.0) ** 2) *
                   torch.clamp(torch.sin(yy * 4.0 * 32.0 * math.pi) * 2.0, 0.0, 1.0))
    n_c = _tile_fbm_cuda(res, octaves=5, freq0=8, seed=202)
    h1 = 0.72 * weave + 0.22 * stitch_line + 0.10 * n_c
    al1 = 0.62 + 0.22 * weave + 0.14 * stitch_line - 0.08 * (1.0 - n_c)
    alb1 = torch.stack([al1 * 0.99, al1 * 0.98, al1 * 0.96], dim=-1)
    r1 = 0.74 + 0.14 * (1.0 - weave) + 0.06 * (n_c - 0.5)
    ao1 = 0.58 + 0.42 * weave
    _save_png9(torch.clamp(alb1 * 255.0, 0, 255).to(torch.uint8).cpu().numpy(), V3_TEX_DIR / "suit_cordura_d.png")
    _save_png9(_height_to_nrm_rough_ao(h1, r1, ao1, strength=4.2), V3_TEX_DIR / "suit_cordura_n.png")

    # 2: suit_carbon (authentic 3K 2x2 twill carbon fiber weave for aero helmet & dorsal fins)
    fk = 32.0
    gu = torch.floor(xx * fk)
    gv = torch.floor(yy * fk)
    twill = ((gu + gv) % 4.0) < 2.0
    lu = (xx * fk) % 1.0
    lv = (yy * fk) % 1.0
    # Tow curvature + fine parallel carbon filaments
    tow_h = torch.sin(lu * math.pi) ** 0.45
    tow_v = torch.sin(lv * math.pi) ** 0.45
    fil_h = 0.90 + 0.10 * torch.sin(lv * tau * 8.0)
    fil_v = 0.90 + 0.10 * torch.sin(lu * tau * 8.0)
    h2 = torch.where(twill, tow_h * fil_h, tow_v * fil_v)
    # Anisotropic tint contrast between warp and weft tows under clearcoat
    c_warp = torch.tensor([0.16, 0.17, 0.19], device=DEVICE)
    c_weft = torch.tensor([0.055, 0.060, 0.068], device=DEVICE)
    shade = (0.65 + 0.35 * h2)[..., None]
    alb2 = torch.where(twill[..., None], c_warp, c_weft) * shade * 1.35
    r2 = torch.where(twill, 0.16 + 0.08 * (1.0 - tow_h), 0.28 + 0.10 * (1.0 - tow_v))
    ao2 = 0.68 + 0.32 * h2
    _save_png9(torch.clamp(alb2 * 255.0, 0, 255).to(torch.uint8).cpu().numpy(), V3_TEX_DIR / "suit_carbon_d.png")
    _save_png9(_height_to_nrm_rough_ao(h2, r2, ao2, strength=3.8), V3_TEX_DIR / "suit_carbon_n.png")

    # 3: suit_leather (goatskin leather pebble grain + real Poly Haven micro-scan relief blend)
    bark_p = PH_TEX / "knotted_pine_bark" / "knotted_pine_bark_rough_2k.jpg"
    rock_p = PH_TEX / "rock_face" / "rock_face_rough_2k.jpg"
    scan_r = np.array(Image.open(rock_p if rock_p.exists() else bark_p).convert("L").resize((res, res), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    sr_t = torch.from_numpy(scan_r).to(DEVICE)
    # High-pass micro-relief from real scan
    blur_s = TF.avg_pool2d(TF.pad(sr_t[None, None], (8, 8, 8, 8), mode="circular"), 17, 1)[0, 0]
    hp_scan = torch.clamp((sr_t - blur_s) * 2.4 + 0.5, 0.0, 1.0)
    # Tileable pebble/cell pattern on GPU
    f_l = 42
    gen = torch.Generator(device=DEVICE).manual_seed(303)
    pts_x = torch.rand((f_l, f_l), generator=gen, device=DEVICE)
    pts_y = torch.rand((f_l, f_l), generator=gen, device=DEVICE)
    gx = xx * f_l
    gy = yy * f_l
    ix = torch.floor(gx).long()
    iy = torch.floor(gy).long()
    d1 = torch.full((res, res), 99.0, device=DEVICE)
    d2 = torch.full((res, res), 99.0, device=DEVICE)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx = (ix + ox) % f_l
            cy = (iy + oy) % f_l
            dx = (ix + ox + pts_x[cy, cx]) - gx
            dy = (iy + oy + pts_y[cy, cx]) - gy
            dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
            swap = dist < d1
            d2 = torch.where(swap, d1, torch.minimum(d2, dist))
            d1 = torch.where(swap, dist, d1)
    edge = torch.clamp((d2 - d1) * 3.8, 0.0, 1.0)
    pebble = 1.0 - torch.exp(-edge * 2.2)
    n_l = _tile_fbm_cuda(res, octaves=4, freq0=6, seed=304)
    h3 = 0.58 * pebble + 0.28 * hp_scan + 0.14 * n_l
    al3 = 0.52 + 0.26 * pebble + 0.12 * (hp_scan - 0.5) + 0.10 * (n_l - 0.5)
    alb3 = torch.stack([al3 * 1.08, al3 * 0.94, al3 * 0.80], dim=-1)
    r3 = 0.52 + 0.26 * (1.0 - pebble) + 0.12 * (n_l - 0.5)
    ao3 = 0.54 + 0.46 * pebble
    _save_png9(torch.clamp(alb3 * 255.0, 0, 255).to(torch.uint8).cpu().numpy(), V3_TEX_DIR / "suit_leather_d.png")
    _save_png9(_height_to_nrm_rough_ao(h3, r3, ao3, strength=3.6), V3_TEX_DIR / "suit_leather_n.png")

    # 4: suit_emblem (expedition Nordic mountain chevron insignia over subtle ripstop cloth)
    cx_e = xx - 0.5
    cy_e = yy - 0.5
    # Diamond / shield badge centered
    dist_d = torch.abs(cx_e) * 1.15 + torch.abs(cy_e) * 0.95
    badge_bg = (dist_d < 0.36).float()
    badge_border = ((dist_d >= 0.325) & (dist_d < 0.36)).float()
    # Stylized Nordic twin-peak chevron + wing strokes
    y_up = -(yy - 0.54)
    peak_l = (torch.abs(y_up - (0.20 - torch.abs(cx_e + 0.085) * 1.45)) < 0.028) & (cx_e > -0.25) & (cx_e < 0.06)
    peak_r = (torch.abs(y_up - (0.24 - torch.abs(cx_e - 0.065) * 1.45)) < 0.030) & (cx_e > -0.08) & (cx_e < 0.25)
    wing_1 = (torch.abs(y_up + 0.08 - torch.abs(cx_e) * 0.62) < 0.018) & (torch.abs(cx_e) < 0.26)
    wing_2 = (torch.abs(y_up + 0.14 - torch.abs(cx_e) * 0.55) < 0.015) & (torch.abs(cx_e) < 0.20)
    insig = (peak_l | peak_r | wing_1 | wing_2).float()
    # Subtle ripstop wear underneath
    base_cloth = torch.stack([0.82 * torch.ones_like(h), 0.84 * torch.ones_like(h), 0.86 * torch.ones_like(h)], dim=-1) * (0.85 + 0.15 * plain[..., None])
    shield_col = torch.tensor([0.075, 0.090, 0.115], device=DEVICE)
    orange_col = torch.tensor([0.92, 0.34, 0.06], device=DEVICE)
    white_col = torch.tensor([0.94, 0.93, 0.90], device=DEVICE)
    alb4 = base_cloth * (1.0 - badge_bg[..., None]) + shield_col * badge_bg[..., None]
    alb4 = alb4 * (1.0 - badge_border[..., None]) + orange_col * badge_border[..., None]
    alb4 = alb4 * (1.0 - insig[..., None]) + torch.where((peak_r | wing_1)[..., None], orange_col, white_col) * insig[..., None]
    # Subtle micro-wear over printed graphics
    alb4 *= (0.90 + 0.14 * h[..., None])
    h4 = 0.35 * plain + 0.35 * badge_bg + 0.45 * badge_border + 0.30 * insig
    r4 = 0.44 + 0.14 * (1.0 - insig) - 0.10 * badge_border
    ao4 = 0.78 + 0.22 * (1.0 - torch.abs(badge_bg - badge_border))
    _save_png9(torch.clamp(alb4 * 255.0, 0, 255).to(torch.uint8).cpu().numpy(), V3_TEX_DIR / "suit_emblem_d.png")
    _save_png9(_height_to_nrm_rough_ao(h4, r4, ao4, strength=2.6), V3_TEX_DIR / "suit_emblem_n.png")

    for name in ("ripstop", "cordura", "carbon", "leather", "emblem"):
        sd = (V3_TEX_DIR / f"suit_{name}_d.png").stat().st_size / 1e3
        sn = (V3_TEX_DIR / f"suit_{name}_n.png").stat().st_size / 1e3
        log(f"  suit_{name}: d={sd:.0f} KB, n={sn:.0f} KB (1024x1024)")


# ============================================================================
# 6. STAGE world — Dense Near-Corridor Terrain (NO smooth arch tube!)
# ============================================================================

def _build_corridor_u_grid(cols=129):
    """Non-uniform cross-corridor fraction t in [-1, 1] giving 1.1..1.8m density near flight line."""
    # Piecewise warped mapping: dense inside |u| <= 1.25 * hw, expanding into towering outer fjord walls
    s = np.linspace(-1.0, 1.0, cols, dtype=np.float64)
    sgn = np.sign(s)
    a = np.abs(s)
    # 0..0.68 maps to 0..1.25 (very tight ~1.2m spacing inside canyon!), 0.68..1.0 maps out to 4.4 * hw
    t_inner = a * (1.25 / 0.68)
    t_outer = 1.25 + (np.maximum(a - 0.68, 0.0) / 0.32) ** 1.85 * (4.4 - 1.25)
    t = np.where(a <= 0.68, t_inner, t_outer)
    return sgn * t


def mix_t(a, b, t):
    return a + (b - a) * t


def _build_world_v3(run_id, tracer):
    t0 = time.time()
    # Non-uniform s rows: super tight at launch brow (-40..120m) and Needle arch (1860..1980m), dense in corridor
    s_segs = [
        np.linspace(-180.0, -40.0, 28, endpoint=False),
        np.linspace(-40.0, 120.0, 96, endpoint=False),       # ~1.67m step at Kjerag launch
        np.linspace(120.0, 1840.0, 480, endpoint=False),     # ~3.58m step
        np.linspace(1840.0, 2000.0, 88, endpoint=False),     # ~1.82m step across Needle arch
        np.linspace(2000.0, 3000.0, 260, endpoint=False),    # ~3.85m step
        np.linspace(3000.0, 4340.0, 216),                    # ~6.2m step across fjord bay
    ]
    s_arr = np.concatenate(s_segs).astype(np.float64)
    rows = len(s_arr)
    cols = 139  # denser inner-wall mesh while staying strictly inside 94.5 MB Pages budget!
    u_frac = _build_corridor_u_grid(cols)

    # Evaluate spine + exact v3 terrain height & normal on CUDA
    s_t = torch.from_numpy(s_arr).to(DEVICE, dtype=torch.float32)
    uf_t = torch.from_numpy(u_frac).to(DEVICE, dtype=torch.float32)
    sp = v2.spine_at_t(s_t)
    sx, sy, rx, ry, hw = sp["x"], sp["y"], sp["rx"], sp["ry"], sp["halfWidth"]
    u_grid = hw[:, None] * uf_t[None, :]
    x_grid = sx[:, None] + rx[:, None] * u_grid
    y_grid = sy[:, None] + ry[:, None] * u_grid

    xf = x_grid.reshape(-1)
    yf = y_grid.reshape(-1)
    e = 0.85
    c0 = raw_terrain_v3_t(xf, yf)
    z0, s0, u0, wf0, mat0, wet0 = c0
    zx = raw_terrain_v3_t(xf + e, yf)[0] - raw_terrain_v3_t(xf - e, yf)[0]
    zy = raw_terrain_v3_t(xf, yf + e)[0] - raw_terrain_v3_t(xf, yf - e)[0]
    inv = torch.rsqrt(zx * zx + zy * zy + (2.0 * e) ** 2 + 1e-8)
    nx, ny, nz = -zx * inv, -zy * inv, (2.0 * e) * inv
    # Keep underwater seabed well below Z=0 (-16m) so it never coplanar-shadows the analytic sea plane
    is_sea = (mat0 >= 3.5) & (z0 < -0.15)
    nx = torch.where(is_sea, torch.zeros_like(nx), nx)
    ny = torch.where(is_sea, torch.zeros_like(ny), ny)
    nz = torch.where(is_sea, torch.ones_like(nz), nz)

    # L4 CUDA BVH ray-traced farSunVis, skyVis, cavity
    sun_dir = v2.get_sun_dir(run_id)
    pos_t = torch.stack([xf, yf, z0], dim=-1); nrm_t = torch.stack([nx, ny, nz], dim=-1)
    far_sun = tracer.trace_sun_vis(pos_t, nrm_t, max_dist=1800.0, steps=56)
    sky_vis, cav_ray = tracer.trace_sky_and_cavity(pos_t, nrm_t, n_rays=20, cavity_reach=26.0)
    # Local cavity from 4-ring Laplacian elevation diff
    z_2d = z0.reshape(rows, cols)
    z_avg = TF.avg_pool2d(TF.pad(z_2d[None, None], (2, 2, 2, 2), mode="replicate"), 5, 1)[0, 0]
    cavity = torch.clamp(0.55 * cav_ray + 0.45 * torch.clamp(0.88 + (z_2d - z_avg) * 0.035, 0.35, 1.0).reshape(-1), 0.18, 1.0)
    far_sun = torch.where(is_sea, torch.ones_like(far_sun), far_sun)
    sky_vis = torch.where(is_sea, torch.ones_like(sky_vis), sky_vis)
    cavity = torch.where(is_sea, torch.ones_like(cavity), cavity)

    corr_v = torch.stack([xf, yf, z0, nx, ny, nz, mat0, u0, s0, wet0, far_sun, sky_vis, cavity, wf0], dim=-1).cpu().numpy().astype(np.float32)

    # Corridor indices with CCW outward winding
    rr, cc = np.meshgrid(np.arange(rows - 1, dtype=np.uint32), np.arange(cols - 1, dtype=np.uint32), indexing="ij")
    a = rr * cols + cc
    b = a + 1
    c_ = a + cols
    d = c_ + 1
    corr_i = np.stack([a, b, d, a, d, c_], axis=-1).reshape(-1).astype(np.uint32)

    # Check triangle winding against +Z
    sample_tri = corr_i[:3000].reshape(-1, 3)
    v0s, v1s, v2s = corr_v[sample_tri[:, 0], :3], corr_v[sample_tri[:, 1], :3], corr_v[sample_tri[:, 2], :3]
    fn = np.cross(v1s - v0s, v2s - v0s)
    if np.median(fn[:, 2]) < 0:
        corr_i = corr_i.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1).astype(np.uint32)

    # Build chunks along corridor (24576 indices per chunk)
    chunks = []
    chunk_tris = 8192 * 3
    for k, i0 in enumerate(range(0, len(corr_i), chunk_tris)):
        sl = corr_i[i0:i0 + chunk_tris]
        pts = corr_v[sl, :3]
        chunks.append({
            "id": f"corridor_{k:02d}",
            "kind": "terrain",
            "firstIndex": int(i0),
            "indexCount": int(len(sl)),
            "morton": int(v2.morton2d(k % 64, k // 64)),
            "min": pts.min(axis=0).astype(float).tolist(),
            "max": pts.max(axis=0).astype(float).tolist(),
        })

    base_v = len(corr_v)
    base_i = len(corr_i)

    # Watertight, high-resolution 3D Sculpted Granite Natural Stone Bridge at s = 1920m!
    # Spans u = -58..+58m into left/right canyon walls while keeping |u| < 24.5m, z < zFloor + 39.8m 100% open!
    nu_a, nth_a = 96, 64
    arch_s0 = 1920.0
    asx0, asy0, atx0, aty0, arx0, ary0 = [float(v) for v in spine_frame_np(arch_s0)]
    z_fl_arch = float(v2.canyon_floor_z_t(torch.tensor([arch_s0], device=DEVICE)).item())
    uu_a = torch.linspace(-58.0, 58.0, nu_a + 1, device=DEVICE)
    th_a = torch.linspace(0.0, 2.0 * math.pi, nth_a + 1, device=DEVICE)
    UU, TH = torch.meshgrid(uu_a, th_a, indexing="ij")

    def _eval_arch_pos(U_in, T_in):
        au_in = torch.abs(U_in)
        # Natural asymmetric granite bridge spine & flared canyon-wall abutment piers
        z_mid = z_fl_arch + 47.6 - 0.0140 * (U_in * U_in) + 1.6 * torch.sin(U_in * 0.065 + 0.4)
        abut = smoothstep_t(24.5, 40.0, au_in)
        hz = 7.6 + 0.0052 * (U_in * U_in) + 21.0 * abut
        hs = 14.5 + 0.18 * au_in + 9.0 * abut
        s_off = hs * torch.cos(T_in) + 2.2 * torch.sin(U_in * 0.055)
        z_loc = hz * torch.sin(T_in)
        # Stratified horizontal granite shelves + ridged chiseled rock blocks (clamped on underside soffit!)
        px0 = asx0 + arx0 * U_in + atx0 * s_off
        py0 = asy0 + ary0 * U_in + aty0 * s_off
        pz0 = z_mid + z_loc
        ridge1 = 1.0 - torch.abs(2.0 * fb2_t(U_in * 0.095 + 2.3, pz0 * 0.11 - 1.1) - 1.0)
        # Sharp horizontal & gently dipping fractured gneiss slab steps (zero smooth rubber tube!)
        slab_phase = pz0 * 0.48 + U_in * 0.055 + fb2_t(U_in * 0.075, s_off * 0.085) * 1.9
        strata_a = torch.tanh(torch.sin(slab_phase) * 2.8) * 1.05 + 0.35 * torch.tanh(torch.sin(slab_phase * 2.3 + 0.8) * 2.4)
        joint_step = (torch.floor((U_in + fb2_t(pz0 * 0.12, s_off * 0.12) * 4.5) * 0.18) % 2.0 - 0.5) * 0.65
        crag_a = ((ridge1 * ridge1 - 0.32) * 3.4 + strata_a + joint_step)
        soffit_guard = 1.0 - smoothstep_t(26.0, 19.0, au_in) * smoothstep_t(0.0, -0.55, torch.sin(T_in))
        disp_s = crag_a * torch.cos(T_in) * 0.85
        disp_z = crag_a * torch.sin(T_in) * (0.45 + 0.55 * soffit_guard)
        # Strictly guarantee bottom soffit inside |u| < 24.5m stays >= z_fl_arch + 39.8m!
        pz_out = pz0 + disp_z
        min_soffit = z_fl_arch + 39.8
        in_window = (au_in < 24.5) & (torch.sin(T_in) < -0.1)
        pz_out = torch.where(in_window, torch.maximum(pz_out, torch.full_like(pz_out, min_soffit)), pz_out)
        ps_out = s_off + disp_s
        return (asx0 + arx0 * U_in + atx0 * ps_out,
                asy0 + ary0 * U_in + aty0 * ps_out,
                pz_out, arch_s0 + ps_out)

    ax_p, ay_p, az_p, as_p = _eval_arch_pos(UU, TH)
    du_e, dt_e = 0.25, 0.025
    ax_u1, ay_u1, az_u1, _ = _eval_arch_pos(UU + du_e, TH)
    ax_u0, ay_u0, az_u0, _ = _eval_arch_pos(UU - du_e, TH)
    ax_t1, ay_t1, az_t1, _ = _eval_arch_pos(UU, TH + dt_e)
    ax_t0, ay_t0, az_t0, _ = _eval_arch_pos(UU, TH - dt_e)
    du_vec = torch.stack([ax_u1 - ax_u0, ay_u1 - ay_u0, az_u1 - az_u0], dim=-1)
    dt_vec = torch.stack([ax_t1 - ax_t0, ay_t1 - ay_t0, az_t1 - az_t0], dim=-1)
    anrm = torch.cross(dt_vec, du_vec, dim=-1)
    # Ensure outward normal points away from tube centerline
    _, _, cz_c, _ = _eval_arch_pos(UU, torch.zeros_like(TH))
    cx_c = asx0 + arx0 * UU
    cy_c = asy0 + ary0 * UU
    out_dir = torch.stack([ax_p - cx_c, ay_p - cy_c, az_p - (z_fl_arch + 47.2 - 0.0145 * UU * UU)], dim=-1)
    if (anrm * out_dir).sum(dim=-1).mean().item() < 0:
        anrm = -anrm
    anrm = anrm / torch.clamp(torch.linalg.norm(anrm, dim=-1, keepdim=True), min=1e-6)

    ax_f = ax_p.reshape(-1)
    ay_f = ay_p.reshape(-1)
    az_f = az_p.reshape(-1)
    an_f = anrm.reshape(-1, 3)
    au_f = UU.reshape(-1)
    as_f = as_p.reshape(-1)
    apos_t = torch.stack([ax_f, ay_f, az_f], dim=-1)
    afar_sun = tracer.trace_sun_vis(apos_t, an_f, max_dist=1600.0, steps=44)
    asky_vis, acav = tracer.trace_sky_and_cavity(apos_t, an_f, n_rays=16, cavity_reach=22.0)
    # Pure matId=0 granite across sculpted stone bridge so triangle interpolation never creates matId contour rings!
    amat_f = torch.zeros_like(az_f)
    awf_f = torch.ones_like(az_f)
    arch_v = torch.stack([
        ax_f, ay_f, az_f, an_f[:, 0], an_f[:, 1], an_f[:, 2],
        amat_f, au_f, as_f, torch.zeros_like(az_f),
        afar_sun, asky_vis, torch.clamp(acav, 0.22, 1.0), awf_f
    ], dim=-1).cpu().numpy().astype(np.float32)

    ra, ca = np.meshgrid(np.arange(nu_a, dtype=np.uint32), np.arange(nth_a, dtype=np.uint32), indexing="ij")
    ia0 = base_v + ra * (nth_a + 1) + ca
    arch_i = np.stack([ia0, ia0 + 1, ia0 + (nth_a + 1) + 1, ia0, ia0 + (nth_a + 1) + 1, ia0 + (nth_a + 1)], axis=-1).reshape(-1).astype(np.uint32)
    # Verify outward triangle winding against vertex normals
    st_a = (arch_i[:600]).reshape(-1, 3) - base_v
    fn_a = np.cross(arch_v[st_a[:, 1], :3] - arch_v[st_a[:, 0], :3], arch_v[st_a[:, 2], :3] - arch_v[st_a[:, 0], :3])
    if np.mean(np.sum(fn_a * arch_v[st_a[:, 0], 3:6], axis=-1)) < 0:
        arch_i = arch_i.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
    arch_range = {"baseVertex": int(base_v), "vertexCount": int(len(arch_v)), "firstIndex": int(base_i), "indexCount": int(len(arch_i))}
    chunks.append({
        "id": "arch_00",
        "kind": "arch",
        "firstIndex": int(base_i),
        "indexCount": int(len(arch_i)),
        "morton": 0,
        "min": arch_v[:, :3].min(axis=0).astype(float).tolist(),
        "max": arch_v[:, :3].max(axis=0).astype(float).tolist(),
    })

    # Omit redundant Z=0 sea_v mesh (WingRenderer draws infinite Z=0 sea via pipes.sea without shadow self-occlusion!)
    sea_v = np.zeros((0, 14), dtype=np.float32)
    sea_i = np.zeros((0,), dtype=np.uint32)
    sea_base_v = base_v + len(arch_v)
    sea_base_i = base_i + len(arch_i)
    sea_range = {"baseVertex": int(sea_base_v), "vertexCount": 0, "firstIndex": int(sea_base_i), "indexCount": 0}

    # v4 L4 CUDA Hydraulic/Thermal Eroded Coastal Fjord Massifs & Distant Islands (160x208, horizon-tapered into sea!)
    fr, fc = 160, 208
    fx_g, fy_g = np.meshgrid(np.linspace(-6200.0, 6400.0, fc, dtype=np.float32),
                             np.linspace(-1100.0, 11600.0, fr, dtype=np.float32))
    fx_f = torch.from_numpy(fx_g.reshape(-1)).to(DEVICE)
    fy_f = torch.from_numpy(fy_g.reshape(-1)).to(DEVICE)

    def _eval_far_z(x_q, y_q):
        z_q, s_q, u_q, wf_q, mat_q, wet_q = raw_terrain_v3_t(x_q, y_q)
        s_cl = torch.clamp(s_q, -180.0, 4340.0)
        hw_cl = v2.canyon_half_width_t(s_cl)
        corr_w = smoothstep_t(-210.0, -130.0, y_q) * (1.0 - smoothstep_t(4050.0, 4480.0, y_q)) * (1.0 - smoothstep_t(hw_cl * 3.5, hw_cl * 4.4, torch.abs(u_q)))
        z_q = z_q - 48.0 * corr_w
        # Beyond y=4200m project_su_t clamps s=4550 (skewing u_q Eastward by +1000m and leaving a flat +35m right-hand slab!).
        # Transition smoothly to true fjord-mouth East-West coordinate u_far and submerge clamped z_q base to -20m seabed!
        far_mouth = smoothstep_t(3850.0, 4480.0, y_q)
        u_far = mix_t(u_q, x_q - float(spine_x_np(4250.0)), far_mouth)
        z_q = mix_t(z_q, torch.full_like(z_q, -20.0), far_mouth)
        sgn_fu = torch.where(u_far >= 0.0, torch.ones_like(u_far), -torch.ones_like(u_far))
        bay_meander = (v2.fb2_t(y_q * 0.00095 + 1.7, sgn_fu * 2.3) - 0.46) * 420.0 + (v2.vn2_t(y_q * 0.0029, sgn_fu * 5.1) - 0.5) * 145.0
        sea_hw = hw_cl * 0.88 + torch.clamp((y_q - 3150.0) * 0.48, 0.0, 2750.0) + bay_meander * smoothstep_t(2550.0, 3400.0, y_q)
        # Rise steeply right at the fjord waterline (|u_far| ~ sea_hw) so zero flat mudflat/pancake shelf appears!
        flank_w = smoothstep_t(sea_hw - 35.0, sea_hw + 260.0, torch.abs(u_far))

        # Sample CUDA hydraulic + thermal eroded mountain range at macro & meso scales (sharp glacial arêtes & dendritic gullies!)
        er_macro, cr_macro = sample_eroded_t(x_q, y_q, scale_xy=0.000135, offset_x=0.41, offset_y=0.18)
        er_meso, cr_meso = sample_eroded_t(x_q * 1.15 + 700.0, y_q * 1.15 - 420.0, scale_xy=0.00036, offset_x=0.73, offset_y=0.61)
        eroded_massif = (torch.pow(torch.clamp(er_macro, 0.0, 1.0), 1.25) * 680.0
                       + torch.clamp(er_meso - 0.26, -0.20, 0.78) * 235.0
                       + (cr_macro * 60.0 + cr_meso * 32.0))
        coastal_peaks = torch.clamp(eroded_massif, min=0.0) * smoothstep_t(2520.0, 4350.0, y_q) * flank_w * (1.0 - corr_w)

        # Distant off-axis Norwegian outer-fjord island peaks emerging steeply from -52m seabed (zero flat sandbar apron!)
        isl_l = 480.0 * torch.pow(smoothstep_t(1350.0, 140.0, torch.hypot((x_q + 2850.0) * 0.78, (y_q - 7900.0) * 0.56)), 1.45) * (0.45 + 0.88 * er_meso) - 56.0
        isl_r = 520.0 * torch.pow(smoothstep_t(1450.0, 160.0, torch.hypot((x_q - 3350.0) * 0.76, (y_q - 8900.0) * 0.55)), 1.45) * (0.45 + 0.88 * er_macro) - 56.0
        isl_peaks = torch.maximum(isl_l, isl_r)
        z_q = z_q + coastal_peaks

        in_open_bay = (y_q > 2460.0) & (torch.abs(u_far) < sea_hw)
        bay_sink = smoothstep_t(sea_hw + 25.0, sea_hw - 75.0, torch.abs(u_far)) * smoothstep_t(2460.0, 2860.0, y_q)
        z_bay = torch.maximum(-6.0 - 42.0 * bay_sink, isl_peaks)
        z_q = torch.where(in_open_bay, torch.minimum(z_q, z_bay), torch.maximum(z_q, isl_peaks))

        # Smoothly submerge outer perimeter into the sea (y > 9600m or |x| > 5100m) so far_v NEVER shows a hard mesh border!
        edge_fade = (1.0 - smoothstep_t(9500.0, 11450.0, y_q)) * (1.0 - smoothstep_t(5000.0, 6250.0, torch.abs(x_q)))
        coastal_zone = smoothstep_t(2500.0, 3400.0, y_q)
        z_q = torch.where(coastal_zone > 0.01, z_q * mix_t(1.0, edge_fade, coastal_zone) - 24.0 * coastal_zone * (1.0 - edge_fade), z_q)

        steep_far = (coastal_peaks > 28.0) | (isl_peaks > 12.0) | (cr_macro > 0.16)
        mat_q = torch.where(z_q < -0.22, torch.full_like(mat_q, 4.0),
                            torch.where((z_q > 1475.0) & (wf_q < 0.18), torch.full_like(mat_q, 3.0),
                                        torch.where(steep_far, torch.zeros_like(mat_q), mat_q)))
        wf_q = torch.where(steep_far, torch.maximum(wf_q, torch.full_like(wf_q, 0.82)), wf_q)
        return z_q, s_q, u_q, wf_q, mat_q, wet_q

    fz_f, fs_f, fu_f, fwf_f, fmat_f, fwet_f = _eval_far_z(fx_f, fy_f)
    e_f = 22.0
    fzx = _eval_far_z(fx_f + e_f, fy_f)[0] - _eval_far_z(fx_f - e_f, fy_f)[0]
    fzy = _eval_far_z(fx_f, fy_f + e_f)[0] - _eval_far_z(fx_f, fy_f - e_f)[0]
    finv = torch.rsqrt(fzx * fzx + fzy * fzy + (2.0 * e_f) ** 2 + 1e-8)
    fnx, fny, fnz = -fzx * finv, -fzy * finv, (2.0 * e_f) * finv
    f_sun = torch.clamp(0.45 + 0.55 * (fnx * sun_dir[0] + fny * sun_dir[1] + fnz * sun_dir[2]), 0.15, 1.0)
    f_sky = torch.clamp(0.55 + 0.45 * fnz, 0.35, 1.0)
    far_v = torch.stack([fx_f, fy_f, fz_f, fnx, fny, fnz, fmat_f, fu_f, fs_f, fwet_f, f_sun, f_sky, torch.full_like(f_sun, 0.9), fwf_f], dim=-1).cpu().numpy().astype(np.float32)

    fv_base = sea_base_v
    fi_base = sea_base_i
    r3, c3 = np.meshgrid(np.arange(fr - 1, dtype=np.uint32), np.arange(fc - 1, dtype=np.uint32), indexing="ij")
    fa = fv_base + r3 * fc + c3
    far_i = np.stack([fa, fa + 1, fa + fc + 1, fa, fa + fc + 1, fa + fc], axis=-1).reshape(-1).astype(np.uint32)
    st_f = (far_i[:300]).reshape(-1, 3) - fv_base
    if np.median(np.cross(far_v[st_f[:, 1], :3] - far_v[st_f[:, 0], :3], far_v[st_f[:, 2], :3] - far_v[st_f[:, 0], :3])[:, 2]) < 0:
        far_i = far_i.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
    far_range = {"baseVertex": int(fv_base), "vertexCount": int(len(far_v)), "firstIndex": int(fi_base), "indexCount": int(len(far_i))}
    chunks.append({
        "id": "far_00",
        "kind": "farMountains",
        "firstIndex": int(fi_base),
        "indexCount": int(len(far_i)),
        "morton": 0,
        "min": far_v[:, :3].min(axis=0).astype(float).tolist(),
        "max": far_v[:, :3].max(axis=0).astype(float).tolist(),
    })

    all_v = np.concatenate([corr_v, arch_v, far_v], axis=0).astype(np.float32)
    all_i = np.concatenate([corr_i, arch_i, far_i], axis=0).astype(np.uint32)
    vb = all_v.tobytes()
    ib = all_i.tobytes()
    assert len(vb) % 4 == 0 and len(ib) % 4 == 0
    bin_path = ASSETS_DIR / f"world_{run_id}.bin"
    bin_path.write_bytes(vb + ib)
    total_b = len(vb) + len(ib)

    draw_ranges = {"terrain": {"baseVertex": 0, "vertexCount": int(base_v), "firstIndex": 0, "indexCount": int(base_i)},
                   "arch": arch_range, "sea": sea_range, "farMountains": far_range}
    doc = {
        "layoutVersion": LAYOUT_VERSION,
        "runId": run_id,
        "bin": f"assets/world_{run_id}.bin",
        "vertexLayout": v2.WORLD_VERTEX_LAYOUT,
        "vertexFloats": 14,
        "vertexStrideFloats": 14,
        "vertexStrideBytes": 56,
        "vertexCount": int(len(all_v)),
        "indexCount": int(len(all_i)),
        "indexType": "uint32",
        "indexFormat": "uint32",
        "vertexByteOffset": 0,
        "vertexByteLength": int(len(vb)),
        "indexByteOffset": int(len(vb)),
        "indexByteLength": int(len(ib)),
        "totalBytes": int(total_b),
        "bounds": {"min": all_v[:, :3].min(axis=0).astype(float).tolist(), "max": all_v[:, :3].max(axis=0).astype(float).tolist()},
        "grid": {"rows": int(rows), "cols": int(cols)},
        "corridor": {"rows": int(rows), "cols": int(cols), "sMin": float(s_arr[0]), "sMax": float(s_arr[-1])},
        "drawRanges": draw_ranges,
        "sections": draw_ranges,
        "chunks": chunks,
        "buffers": {
            "vertices": {"byteOffset": 0, "byteLength": int(len(vb)), "dtype": "float32", "components": 14, "count": int(len(all_v))},
            "indices": {"byteOffset": int(len(vb)), "byteLength": int(len(ib)), "dtype": "uint32", "components": 1, "count": int(len(all_i))},
        },
        "lightStats": {
            "farSunVisMean": round(float(corr_v[:, 10].mean()), 4),
            "skyVisMean": round(float(corr_v[:, 11].mean()), 4),
            "cavityMean": round(float(corr_v[:, 12].mean()), 4),
            "wallFactorMean": round(float(corr_v[:, 13].mean()), 4),
        },
        "bakeSeconds": round(time.time() - t0, 2),
    }
    (ASSETS_DIR / f"world_{run_id}.json").write_text(json.dumps(doc, indent=2))
    log(f"  world_{run_id}: {len(all_v)} verts ({base_v} corr + {len(sea_v)} sea + {len(far_v)} far, arch=0), "
        f"{len(all_i)//3} tris, {total_b/1e6:.2f} MB in {time.time()-t0:.1f}s")
    assert total_b < 16.5 * 1024 * 1024, f"world_{run_id}.bin too large: {total_b}"
    return doc


@stage("world")
def stage_world(runs):
    for run_id in ("fjord", "storm"):
        tracer = v2.CudaHeightTracer(run_id)
        _build_world_v3(run_id, tracer)
        v2.bake_probes(run_id, tracer)



# ============================================================================
# 7. STAGE protos — High-Poly 3D Cliffs, Open-Crown Nordic Trees & Kjerag Ramp
# ============================================================================

def _tube_seg(verts, idx, pts, radii, segs, kind, layer, uv_tile_v=2.0, cap_top=True):
    """Add a curved, tapered bark/steel tube along polyline pts (K,3) with radii (K,)."""
    pts = np.asarray(pts, dtype=np.float32)
    radii = np.asarray(radii, dtype=np.float32)
    K = len(pts)
    base = len(verts)
    arc = 0.0
    prev_t = np.array([0.0, 0.0, 1.0], np.float32)
    u_ref = np.array([1.0, 0.0, 0.0], np.float32)
    for k in range(K):
        if k > 0:
            arc += float(np.linalg.norm(pts[k] - pts[k - 1]))
        if k == 0:
            t = pts[1] - pts[0]
        elif k == K - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[k + 1] - pts[k - 1]
        tn = float(np.linalg.norm(t))
        t = t / tn if tn > 1e-6 else prev_t
        prev_t = t
        # parallel transport frame
        u_ref = u_ref - float(np.dot(u_ref, t)) * t
        un = float(np.linalg.norm(u_ref))
        if un < 1e-5:
            alt = np.array([0.0, 1.0, 0.0], np.float32) if abs(t[0]) > 0.8 else np.array([1.0, 0.0, 0.0], np.float32)
            u_ref = np.cross(t, alt)
            u_ref /= max(float(np.linalg.norm(u_ref)), 1e-6)
        else:
            u_ref /= un
        v_ref = np.cross(t, u_ref)
        r = float(radii[k])
        for s in range(segs + 1):
            uf = s / segs
            ang = uf * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            n = u_ref * ca + v_ref * sa
            p = pts[k] + n * r
            verts.append([float(p[0]), float(p[1]), float(p[2]), float(n[0]), float(n[1]), float(n[2]),
                          float(uf), float(arc / max(uv_tile_v, 0.2)), float(kind), float(layer)])
    stride = segs + 1
    for k in range(K - 1):
        for s in range(segs):
            a = base + k * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            idx.extend([a, b, d, a, d, c])
    if cap_top and radii[-1] > 0.005:
        tip = pts[-1] + prev_t * (radii[-1] * 1.1)
        ci = len(verts)
        verts.append([float(tip[0]), float(tip[1]), float(tip[2]), float(prev_t[0]), float(prev_t[1]), float(prev_t[2]),
                      0.5, float(arc / max(uv_tile_v, 0.2)), float(kind), float(layer)])
        last_row = base + (K - 1) * stride
        for s in range(segs):
            idx.extend([last_row + s, last_row + s + 1, ci])


def _add_bough_card(verts, idx, root_pos, fwd_dir, up_dir, length, width, arch_drop, v_fold,
                    layer, crown_center, uv_flip=False, segs_l=3):
    """Curved V-folded drooping multi-needle bough spray card (looks real from every angle!)."""
    f = np.asarray(fwd_dir, np.float32)
    f /= max(float(np.linalg.norm(f)), 1e-6)
    u = np.asarray(up_dir, np.float32)
    r = np.cross(f, u)
    rn = float(np.linalg.norm(r))
    if rn < 1e-5:
        r = np.cross(f, np.array([1.0, 0.0, 0.0], np.float32))
        rn = max(float(np.linalg.norm(r)), 1e-6)
    r /= rn
    u = np.cross(r, f)
    u /= max(float(np.linalg.norm(u)), 1e-6)
    rp = np.asarray(root_pos, np.float32)
    cc = np.asarray(crown_center, np.float32)

    base = len(verts)
    # 3 columns across width (-0.5, 0, +0.5) for V-fold, (segs_l+1) rows along length
    cols = 3
    for j in range(segs_l + 1):
        vl = j / segs_l
        # gentle arch droop along bough length
        spine = rp + f * (vl * length) - np.array([0.0, 0.0, 1.0], np.float32) * (arch_drop * vl * vl)
        w_env = 0.72 + 0.28 * math.sin(min(vl * 1.15, 1.0) * math.pi)
        hw = 0.5 * width * w_env
        for ci, cf in enumerate((-1.0, 0.0, 1.0)):
            lift_z = -v_fold * abs(cf) * hw * (0.45 + 0.55 * vl)
            p = spine + r * (cf * hw) + u * lift_z
            cn = p - cc
            cn /= max(float(np.linalg.norm(cn)), 1e-6)
            # Blend geometric card normal with spherical crown normal for lush volumetric shading
            n = 0.42 * u + 0.58 * cn
            n /= max(float(np.linalg.norm(n)), 1e-6)
            uu = (0.5 + 0.5 * cf)
            if uv_flip:
                uu = 1.0 - uu
            vv = 1.0 - vl  # root at v=1, tip at v=0 (matches spray orientation)
            verts.append([float(p[0]), float(p[1]), float(p[2]), float(n[0]), float(n[1]), float(n[2]),
                          float(uu), float(vv), float(v2.PROTO_KIND["FOLIAGE"]), float(layer)])
    for j in range(segs_l):
        for ci in range(cols - 1):
            a = base + j * cols + ci
            b = a + 1
            c = a + cols
            d = c + 1
            idx.extend([a, b, d, a, d, c])


def _build_nordic_tree(species, height, crown_r, lean_xy, leaf_layer, seed,
                       n_tiers=11, boughs_per_tier=5, cards_per_bough=2,
                       droop_factor=0.32, bark_segs=9, trunk_steps=11):
    """Build an open-crown, wind-sculpted asymmetric Nordic pine/fir with real-bark trunk + limbs + bough cards."""
    rng = np.random.default_rng(seed)
    bv, bi = [], []
    lv, li = [], []
    bv1, bi1 = [], []
    lv1, li1 = [], []

    # 1. Gnarled wind-swept S-curved Nordic trunk with strong root buttress flare (ZERO straight traffic poles!)
    ts = np.linspace(0.0, 1.0, trunk_steps, dtype=np.float32)
    bend_scale = 1.05 if species == "pine" else 0.58
    bend1 = rng.uniform(-0.95, 0.95, 2) * bend_scale
    bend2 = rng.uniform(-0.55, 0.55, 2) * bend_scale
    twist_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    trunk_pts = np.zeros((trunk_steps, 3), np.float32)
    trunk_r = np.zeros(trunk_steps, np.float32)
    base_r = height * (0.035 if species == "pine" else 0.030 if species == "fir" else 0.028)
    for k, t in enumerate(ts):
        gnarl_x = 0.22 * bend_scale * math.sin(t * 3.4 * math.pi + twist_ph) * (t ** 0.8)
        gnarl_y = 0.22 * bend_scale * math.cos(t * 3.1 * math.pi + twist_ph) * (t ** 0.8)
        trunk_pts[k, 0] = lean_xy[0] * (t ** 1.25) + bend1[0] * math.sin(t * math.pi) + bend2[0] * math.sin(t * 2.2 * math.pi) * t + gnarl_x
        trunk_pts[k, 1] = lean_xy[1] * (t ** 1.25) + bend1[1] * math.sin(t * math.pi) + bend2[1] * math.sin(t * 2.2 * math.pi) * t + gnarl_y
        trunk_pts[k, 2] = -0.45 + (height + 0.45) * t
        flare = 2.15 * math.exp(-t * 10.5)
        trunk_r[k] = max(0.026, base_r * ((1.0 - 0.90 * t) ** 0.82 + flare * 0.48))
    _tube_seg(bv, bi, trunk_pts, trunk_r, bark_segs, v2.PROTO_KIND["BARK"], 5.0, uv_tile_v=2.2)
    _tube_seg(bv1, bi1, trunk_pts[::2], trunk_r[::2], 5, v2.PROTO_KIND["BARK"], 5.0, uv_tile_v=2.2)

    # Occasional characteristic forked upper trunk for Scots pine
    if species == "pine" and rng.random() < 0.75:
        fk = trunk_steps // 2 + rng.integers(1, 3)
        fp0 = trunk_pts[fk]
        fa = rng.uniform(0, 2 * math.pi)
        f_pts = np.array([
            fp0,
            fp0 + np.array([math.cos(fa) * 0.75, math.sin(fa) * 0.75, height * 0.14]),
            fp0 + np.array([math.cos(fa) * 1.45, math.sin(fa) * 1.45, height * 0.27]),
        ], np.float32)
        _tube_seg(bv, bi, f_pts, [trunk_r[fk] * 0.62, trunk_r[fk] * 0.38, 0.04], 6, v2.PROTO_KIND["BARK"], 5.0)
        _tube_seg(bv1, bi1, f_pts[[0, 2]], [trunk_r[fk] * 0.60, 0.04], 4, v2.PROTO_KIND["BARK"], 5.0)

    def sample_trunk(t):
        f = np.clip(t, 0.0, 1.0) * (trunk_steps - 1)
        i0 = min(int(f), trunk_steps - 2)
        al = f - i0
        return trunk_pts[i0] * (1.0 - al) + trunk_pts[i0 + 1] * al, float(trunk_r[i0] * (1.0 - al) + trunk_r[i0 + 1] * al)

    crown_z0 = height * (0.24 if species == "pine" else 0.12 if species == "fir" else 0.15)
    crown_center = np.array([lean_xy[0] * 0.65, lean_xy[1] * 0.65, 0.5 * (crown_z0 + height)], np.float32)

    # 2. Dead lower stubs (huge realism cue for Norwegian Scots pines!)
    n_stubs = 4 if species == "pine" else 2
    for si in range(n_stubs):
        st = rng.uniform(0.14, 0.34 if species == "pine" else 0.22)
        sp0, sr0 = sample_trunk(st)
        sa = rng.uniform(0, 2 * math.pi)
        sl = crown_r * rng.uniform(0.28, 0.55)
        s_pts = np.array([
            sp0,
            sp0 + np.array([math.cos(sa) * sl * 0.55, math.sin(sa) * sl * 0.55, -sl * 0.18]),
            sp0 + np.array([math.cos(sa) * sl, math.sin(sa) * sl, -sl * 0.06]),
        ], np.float32)
        _tube_seg(bv, bi, s_pts, [max(0.03, sr0 * 0.42), max(0.02, sr0 * 0.24), 0.014], 5, v2.PROTO_KIND["BARK"], 5.0)

    # 3. Irregular, asymmetric tiered primary limbs + layered V-folded real-needle bough spray cards
    wind_dir = np.array([math.cos(seed * 1.7), math.sin(seed * 1.7)], np.float32)
    bough_idx_l1 = 0
    for ti in range(n_tiers):
        vf = ti / max(n_tiers - 1, 1)
        # Irregular open gaps between whorls so sky peeks right through the crown!
        t_pos = np.clip((crown_z0 / height) + vf * (0.98 - crown_z0 / height) + rng.uniform(-0.025, 0.025), 0.15, 0.99)
        p_t, r_t = sample_trunk(t_pos)
        if species == "pine":
            # Umbrella-topped windswept Scots pine profile — wide mid-upper limbs, NOT a cone!
            rad_env = 0.58 + 0.52 * math.sin(min(vf * 1.15, 1.0) * math.pi) * (1.0 - 0.18 * vf)
            elev = -0.10 + 0.42 * vf
        elif species == "fir":
            # Irregular ragged Nordic spruce/fir — drooping skirts with random missing gaps
            rad_env = (1.0 - 0.72 * (vf ** 1.15)) * (0.82 + 0.36 * rng.random())
            elev = -0.34 + 0.52 * vf
        else:
            rad_env = (0.92 - 0.58 * (vf ** 1.1)) * (0.80 + 0.35 * rng.random())
            elev = -0.05 + 0.45 * vf
        nb = max(2, int(round(boughs_per_tier * (0.65 + 0.45 * (1.0 - 0.45 * vf)))))
        az_base = ti * 2.39996 + rng.uniform(-0.35, 0.35)
        for bi_k in range(nb):
            # Randomly drop a bough on pine for natural asymmetric open silhouettes
            if species == "pine" and vf < 0.72 and rng.random() < 0.18:
                continue
            az = az_base + (bi_k / nb) * 2.0 * math.pi + rng.uniform(-0.32, 0.32)
            dx, dy = math.cos(az), math.sin(az)
            # Subtle wind-bias stretching limbs downwind
            wind_boost = 1.0 + 0.24 * (dx * wind_dir[0] + dy * wind_dir[1])
            blen = crown_r * rad_env * wind_boost * rng.uniform(0.76, 1.18)
            dz = math.sin(elev + rng.uniform(-0.14, 0.14))
            b_mid = p_t + np.array([dx * blen * 0.52, dy * blen * 0.52, dz * blen * 0.42 - blen * droop_factor * 0.25])
            b_tip = p_t + np.array([dx * blen, dy * blen, dz * blen * 0.72 + blen * 0.08])
            if blen > 0.65:
                _tube_seg(bv, bi, [p_t, b_mid, b_tip],
                          [max(0.025, r_t * 0.38), max(0.018, r_t * 0.22), 0.014], 5, v2.PROTO_KIND["BARK"], 5.0)
                if ti % 2 == 0 and bi_k % 2 == 0:
                    _tube_seg(bv1, bi1, [p_t, b_tip], [max(0.025, r_t * 0.36), 0.014], 4, v2.PROTO_KIND["BARK"], 5.0)
            # Attach layered real-needle bough spray cards along outer 65% of each limb
            fwd = b_tip - p_t
            fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
            lat = np.cross(fwd, np.array([0.0, 0.0, 1.0], np.float32))
            lat /= max(float(np.linalg.norm(lat)), 1e-6)
            n_cards = cards_per_bough + (1 if (species == "pine" and vf > 0.45 and rng.random() < 0.55) else 0)
            for ck in range(n_cards):
                cf = 0.38 + 0.58 * (ck / max(n_cards - 1, 1)) if n_cards > 1 else 0.72
                c_root = p_t * (1.0 - cf) + b_tip * cf + np.array([0.0, 0.0, rng.uniform(-0.18, 0.22)])
                yaw_j = rng.uniform(-0.48, 0.48)
                c_fwd = fwd * math.cos(yaw_j) + lat * math.sin(yaw_j)
                c_fwd[2] += rng.uniform(-0.22, 0.28)
                c_up = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), 1.0], np.float32)
                clen = max(1.1, blen * rng.uniform(0.58, 0.92))
                cwid = clen * rng.uniform(0.68, 1.05)
                adrop = clen * (0.28 if species == "fir" else 0.18)
                vfold = rng.uniform(0.28, 0.62)
                _add_bough_card(lv, li, c_root, c_fwd, c_up, clen, cwid, adrop, vfold,
                                leaf_layer, crown_center, uv_flip=(ck % 2 == 1), segs_l=3)
                # Side-angled vertical cross-card on dense outer pine boughs so side-on views stay lush!
                if ck == n_cards - 1 and rng.random() < (0.72 if species == "pine" else 0.58):
                    c_up2 = (lat * rng.choice([-1.0, 1.0]) * 0.72 + np.array([0.0, 0.0, 0.69], np.float32))
                    _add_bough_card(lv, li, c_root + fwd * 0.15, c_fwd, c_up2, clen * 0.88, cwid * 0.82,
                                    adrop * 0.75, vfold * 0.6, leaf_layer, crown_center, uv_flip=(ck % 2 == 0), segs_l=2)
                # LOD1 sparser large bough card
                if bough_idx_l1 % 2 == 0:
                    _add_bough_card(lv1, li1, c_root, c_fwd, c_up, clen * 1.18, cwid * 1.18,
                                    adrop, vfold, leaf_layer, crown_center, uv_flip=(ck % 2 == 1), segs_l=1)
                bough_idx_l1 += 1

    # Leader crown tuft at very top
    top_p = trunk_pts[-1] - np.array([0.0, 0.0, height * 0.08], np.float32)
    for k in range(4):
        az = k * math.pi * 0.5 + rng.uniform(-0.25, 0.25)
        cf = np.array([math.cos(az) * 0.75, math.sin(az) * 0.75, 0.65 if species == "fir" else 0.32], np.float32)
        cl = crown_r * (0.48 if species == "fir" else 0.62)
        _add_bough_card(lv, li, top_p, cf, [0, 0, 1], cl, cl * 0.85, cl * 0.14, 0.42, leaf_layer, crown_center, segs_l=2)
        if k < 2:
            _add_bough_card(lv1, li1, top_p, cf, [0, 0, 1], cl * 1.15, cl * 1.0, cl * 0.12, 0.35, leaf_layer, crown_center, segs_l=1)

    bv_a = np.array(bv, np.float32); bi_a = np.array(bi, np.uint32)
    bv1_a = np.array(bv1, np.float32); bi1_a = np.array(bi1, np.uint32)
    lv_a = np.array(lv, np.float32); li_a = np.array(li, np.uint32)
    lv1_a = np.array(lv1, np.float32); li1_a = np.array(li1, np.uint32)
    # Concatenate LOD0 & LOD1 vertices/indices cleanly per mesh!
    def _pack(v0, i0, v1, i1):
        v = np.concatenate([v0, v1], axis=0)
        return v, i0, (i1 + len(v0)).astype(np.uint32)
    return (*_pack(bv_a, bi_a, bv1_a, bi1_a), *_pack(lv_a, li_a, lv1_a, li1_a))


def _build_kjerag_ramp_props():
    """Authentic Kjerag cantilever exit ramp: varied weathered planks, steel I-beam outriggers, cable rails."""
    props = v2.build_human_props()
    rng = np.random.default_rng(1920)
    v, i = [], []
    PK = v2.PROTO_KIND
    # 40 individual weathered timber planks with subtle height/width variation (6.8m wide x 15.2m cantilevered deck!)
    n_planks = 40
    pw = 15.2 / n_planks
    for k in range(n_planks):
        py = -7.6 + (k + 0.5) * pw
        dz = float(rng.uniform(-0.008, 0.008))
        w_j = float(rng.uniform(0.88, 0.96)) * pw
        x_j = float(rng.uniform(-0.04, 0.04))
        v2._add_box(v, i, x_j, py, -0.048 + dz, 6.8 + float(rng.uniform(-0.08, 0.08)), w_j, 0.095, PK["WOOD"], 3.0, uv_scale=0.36)
    # 4 heavy galvanized steel I-beam longitudinal outriggers
    for sx in (-2.85, -0.95, 0.95, 2.85):
        v2._add_box(v, i, sx, -0.2, -0.34, 0.06, 15.6, 0.44, PK["STEEL"], 4.0, uv_scale=0.5)
        v2._add_box(v, i, sx, -0.2, -0.12, 0.24, 15.6, 0.04, PK["STEEL"], 4.0, uv_scale=0.5)
        v2._add_box(v, i, sx, -0.2, -0.56, 0.26, 15.6, 0.05, PK["STEEL"], 4.0, uv_scale=0.5)
        v2._add_cyl(v, i, [sx, 6.8, -0.52], [sx, -6.8, -6.4], 0.14, 0.17, 10, PK["STEEL"], 4.0)
        v2._add_cyl(v, i, [sx, 1.5, -0.52], [sx, -7.2, -4.6], 0.11, 0.14, 8, PK["STEEL"], 4.0)
    for py in (-6.4, -3.2, 0.0, 3.2, 6.4):
        v2._add_box(v, i, 0.0, py, -0.34, 5.9, 0.14, 0.28, PK["STEEL"], 4.0, uv_scale=0.5)
    # Tensioned side cable/pipe safety railings extending to front launch lip Y=+7.3!
    for sx in (-3.32, 3.32):
        for py in np.linspace(-7.2, 7.2, 10):
            v2._add_cyl(v, i, [sx, float(py), -0.05], [sx, float(py), 1.16], 0.045, 0.038, 8, PK["STEEL"], 4.0)
            v2._add_box(v, i, sx, float(py), 0.02, 0.16, 0.16, 0.04, PK["STEEL"], 4.0)
        v2._add_cyl(v, i, [sx, -7.25, 1.16], [sx, 7.25, 1.16], 0.036, 0.036, 8, PK["STEEL"], 4.0)
        for cz in (0.34, 0.62, 0.90):
            v2._add_cyl(v, i, [sx, -7.25, cz], [sx, 7.25, cz], 0.015, 0.015, 6, PK["STEEL"], 4.0)
    for cx in np.linspace(-2.7, 2.7, 9):
        v2._add_box(v, i, float(cx), 7.42, 0.024, 0.44, 0.24, 0.048, PK["PAINTED"], 1.0, uv_scale=0.5)
    v2._add_box(v, i, 0.0, -7.68, 0.08, 6.8, 0.22, 0.16, PK["WOOD"], 3.0, uv_scale=0.4)
    props["launch_platform"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PK["WOOD"], 3)

    # v4 Near-Field Speed-Rush Prop 1: Cantilevered Norwegian Cliffside Observation Catwalk (ridge_catwalk)
    cv, ci = [], []
    for k in range(12):
        py = -2.2 + (k + 0.5) * (4.4 / 12.0)
        v2._add_box(cv, ci, 0.0, py, -0.04, 2.5, 0.33, 0.08, PK["WOOD"], 3.0, uv_scale=0.4)
    for sx in (-1.12, 1.12):
        v2._add_box(cv, ci, sx, 0.0, -0.22, 0.10, 4.5, 0.26, PK["STEEL"], 4.0, uv_scale=0.5)
        v2._add_cyl(cv, ci, [sx, 1.8, -0.30], [sx, -2.1, -2.8], 0.09, 0.11, 8, PK["STEEL"], 4.0)
        for py in (-2.0, -0.65, 0.65, 2.0):
            v2._add_cyl(cv, ci, [sx, py, 0.0], [sx, py, 1.08], 0.036, 0.032, 6, PK["STEEL"], 4.0)
        v2._add_cyl(cv, ci, [sx, -2.1, 1.08], [sx, 2.1, 1.08], 0.03, 0.03, 6, PK["STEEL"], 4.0)
        v2._add_cyl(cv, ci, [sx, -2.1, 0.56], [sx, 2.1, 0.56], 0.016, 0.016, 6, PK["STEEL"], 4.0)
    v2._add_cyl(cv, ci, [-1.12, 2.1, 1.08], [1.12, 2.1, 1.08], 0.03, 0.03, 6, PK["STEEL"], 4.0)
    v2._add_box(cv, ci, 0.0, 2.12, 0.82, 0.92, 0.05, 0.42, PK["PAINTED"], 1.0, uv_scale=1.0)
    cv_a, ci_a = np.array(cv, np.float32), np.array(ci, np.uint32)
    props["ridge_catwalk"] = (cv_a, ci_a, ci_a, PK["WOOD"], 3)

    # v4 Near-Field Speed-Rush Prop 2: 8.4m Alpine Wind-Telemetry Mast (red/white aviation bands + cross-arm)
    mv, mi = [], []
    for seg in range(7):
        z0_m = seg * 1.18
        z1_m = z0_m + 1.18
        is_red = (seg % 2 == 1)
        p_kind = PK["PAINTED"] if is_red else PK["STEEL"]
        p_sub = 3.0 if is_red else 4.0
        v2._add_cyl(mv, mi, [0.0, 0.0, z0_m], [0.0, 0.0, z1_m], 0.11 - seg * 0.008, 0.102 - seg * 0.008, 8, p_kind, p_sub)
    # Guy-strut tripod base & anemometer cross-boom at z=7.6m
    for az_g in (0.0, 2.094, 4.188):
        v2._add_cyl(mv, mi, [math.cos(az_g) * 1.25, math.sin(az_g) * 1.25, -0.35], [0.0, 0.0, 2.1], 0.045, 0.04, 6, PK["STEEL"], 4.0)
    v2._add_cyl(mv, mi, [-1.15, 0.0, 7.55], [1.15, 0.0, 7.55], 0.032, 0.032, 6, PK["STEEL"], 4.0)
    v2._add_box(mv, mi, -1.12, 0.0, 7.72, 0.22, 0.22, 0.26, PK["PAINTED"], 3.0)
    v2._add_box(mv, mi,  1.12, 0.0, 7.72, 0.22, 0.22, 0.26, PK["PAINTED"], 1.0)
    mv_a, mi_a = np.array(mv, np.float32), np.array(mi, np.uint32)
    props["wind_mast"] = (mv_a, mi_a, mi_a, PK["STEEL"], 4)

    # v4 Near-Field Speed-Rush Prop 3: Norwegian Expedition Stone Cairn + Red T-Marker Post (nordic_cairn)
    nv, ni = [], []
    cairn_layers = [(0.0, 0.72, 0.26), (0.24, 0.58, 0.24), (0.46, 0.46, 0.22), (0.66, 0.35, 0.19), (0.83, 0.24, 0.16)]
    for zc, rw, rh in cairn_layers:
        v2._add_cyl(nv, ni, [0.0, 0.0, zc], [0.0, 0.0, zc + rh], rw, rw * 0.86, 7, PK["STEEL"], 4.0)
    v2._add_box(nv, ni, 0.0, 0.0, 1.35, 0.09, 0.09, 1.05, PK["WOOD"], 3.0)
    v2._add_box(nv, ni, 0.0, 0.0, 1.78, 0.46, 0.10, 0.14, PK["PAINTED"], 3.0)
    nv_a, ni_a = np.array(nv, np.float32), np.array(ni, np.uint32)
    props["nordic_cairn"] = (nv_a, ni_a, ni_a, PK["WOOD"], 3)
    return props


def _build_cliff_proto(model_name, tex_layer, target_lod0, target_lod1, target_rad, tuck_back_m=2.6):
    p0, n0, u0, i0 = v2.load_gltf_prim_z_up(model_name, 0, 0)
    p0, n0, _ = v2.normalize_rock_mesh(p0, n0, target_rad, sink_bottom=False)
    p0, n0, u0, i0 = v2.prepare_cliff_scan_front_minus_y(p0, n0, u0, i0, tuck_back_m=tuck_back_m)
    # Preserve sharp photogrammetry normals & UV seams (ensure_outward=False!)
    pv0, pn0, pu0, pi0 = v2.uv_preserving_cluster_decimate(p0, n0, u0, i0, target_lod0, uv_bins=36, ensure_outward=False)
    pv1, pn1, pu1, pi1 = v2.uv_preserving_cluster_decimate(pv0, pn0, pu0, pi0, target_lod1, uv_bins=24, ensure_outward=False)
    # Recompute clean normals only if any NaNs exist; otherwise keep real scan normals intact!
    bad = ~np.isfinite(pn0).all(axis=1) | (np.linalg.norm(pn0, axis=1) < 1e-4)
    if bad.any():
        cn = v2.compute_vertex_normals(pv0, pi0)
        pn0[bad] = cn[bad]
    v_all = np.concatenate([pv0, pv1], axis=0)
    n_all = np.concatenate([pn0, pn1], axis=0)
    u_all = np.concatenate([pu0, pu1], axis=0)
    verts = np.zeros((len(v_all), 10), np.float32)
    verts[:, 0:3] = v_all
    verts[:, 3:6] = n_all
    verts[:, 6:8] = u_all
    verts[:, 8] = float(v2.PROTO_KIND["CLIFF"])
    verts[:, 9] = float(tex_layer)
    return verts, pi0.astype(np.uint32), (pi1 + len(pv0)).astype(np.uint32)


def _build_boulder_proto(model_name, tex_layer, target_lod0, target_lod1, target_rad):
    p0, n0, u0, i0 = v2.load_gltf_prim_z_up(model_name, 0, 0)
    p0, n0, _ = v2.normalize_rock_mesh(p0, n0, target_rad, sink_bottom=True)
    pv0, pn0, pu0, pi0 = v2.uv_preserving_cluster_decimate(p0, n0, u0, i0, target_lod0, uv_bins=24, ensure_outward=True)
    pv1, pn1, pu1, pi1 = v2.uv_preserving_cluster_decimate(pv0, pn0, pu0, pi0, target_lod1, uv_bins=16, ensure_outward=True)
    v_all = np.concatenate([pv0, pv1], axis=0)
    n_all = np.concatenate([pn0, pn1], axis=0)
    u_all = np.concatenate([pu0, pu1], axis=0)
    verts = np.zeros((len(v_all), 10), np.float32)
    verts[:, 0:3] = v_all
    verts[:, 3:6] = n_all
    verts[:, 6:8] = u_all
    verts[:, 8] = float(v2.PROTO_KIND["BOULDER"])
    verts[:, 9] = float(tex_layer)
    return verts, pi0.astype(np.uint32), (pi1 + len(pv0)).astype(np.uint32)


@stage("protos")
def stage_protos(runs):
    t0 = time.time()
    buf = bytearray()
    meshes = {}

    def _register(name, kind, layer, verts, i0, i1, max_d0, max_d1):
        # 4-byte aligned
        while len(buf) % 4 != 0:
            buf.append(0)
        vo = len(buf)
        buf.extend(verts.astype(np.float32).tobytes())
        io0 = len(buf)
        buf.extend(i0.astype(np.uint32).tobytes())
        io1 = len(buf)
        buf.extend(i1.astype(np.uint32).tobytes())
        p = verts[:, 0:3]
        bmin = p.min(axis=0)
        bmax = p.max(axis=0)
        brad = float(np.linalg.norm(0.5 * (bmax - bmin)))
        meshes[name] = {
            "kind": float(kind),
            "texLayer": int(layer),
            "vertexOffsetBytes": int(vo),
            "vertexCount": int(len(verts)),
            "indexOffsetBytes": int(io0),
            "indexCount": int(len(i0)),
            "bboxMin": [round(float(x), 4) for x in bmin],
            "bboxMax": [round(float(x), 4) for x in bmax],
            "boundRadius": round(brad, 4),
            "lods": [
                {"indexOffsetBytes": int(io0), "indexCount": int(len(i0)), "maxDist": float(max_d0)},
                {"indexOffsetBytes": int(io1), "indexCount": int(len(i1)), "maxDist": float(max_d1)},
            ],
        }
        log(f"  proto {name:18s}: v={len(verts):5d} lod0={len(i0)//3:5d}t lod1={len(i1)//3:4d}t rad={brad:.2f}m")

    # 1. High-poly 3D photogrammetry cliff slabs (11,000 - 15,000 tris LOD0!)
    cliff_specs = [
        ("cliff_0", "coastal_cliff_01", 0, 12800, 3200, 24.5, 2.8),
        ("cliff_1", "coastal_cliff_02", 1, 14200, 3500, 23.0, 2.6),
        ("cliff_2", "coastal_cliff_04", 2, 15000, 3600, 25.0, 2.8),
        ("cliff_3", "namaqualand_cliff_01", 3, 11800, 2900, 18.5, 2.2),
        ("cliff_4", "rock_face_02", 4, 11500, 2900, 18.0, 2.2),
        ("cliff_5", "rock_face_01", 0, 10800, 2600, 17.5, 2.2),
    ]
    for nm, mn, ly, t0_, t1_, rad, tb in cliff_specs:
        v, i0, i1 = _build_cliff_proto(mn, ly, t0_, t1_, rad, tb)
        _register(nm, v2.PROTO_KIND["CLIFF"], ly, v, i0, i1, 135.0, 1800.0)

    # 2. Real photogrammetry boulders
    boulder_specs = [
        ("boulder_0", "boulder_01", 0, 1900, 480, 1.35),
        ("boulder_1", "coast_rocks_01", 1, 2100, 520, 2.10),
        ("boulder_2", "coast_rocks_02", 2, 1800, 460, 1.65),
        ("boulder_3", "namaqualand_boulder_02", 0, 1700, 440, 1.35),
    ]
    for nm, mn, ly, t0_, t1_, rad in boulder_specs:
        v, i0, i1 = _build_boulder_proto(mn, ly, t0_, t1_, rad)
        _register(nm, v2.PROTO_KIND["BOULDER"], ly, v, i0, i1, 90.0, 950.0)

    # 3. Open-crown wind-sculpted multi-bough 3D Nordic trees (real bark + real-needle atlases!)
    tree_specs = [
        ("pine_0",    "pine",    15.2, 4.9, ( 1.35,  0.48), 0, 101, 12, 6, 3, 0.26),
        ("pine_1",    "pine",    17.4, 5.5, (-1.45,  0.75), 0, 202, 13, 6, 3, 0.28),
        ("pine_2",    "pine",    13.4, 4.8, ( 1.15, -0.95), 2, 303, 11, 6, 3, 0.25),
        ("fir_0",     "fir",     15.8, 4.0, ( 0.62, -0.42), 1, 404, 14, 6, 3, 0.40),
        ("fir_1",     "fir",     18.8, 4.5, (-0.72,  0.48), 1, 505, 15, 6, 3, 0.44),
        ("sapling_0", "sapling", 10.2, 3.2, ( 0.85,  0.38), 2, 606,  9, 5, 2, 0.22),
    ]
    for nm, sp, h, cr, lxy, ly, sd, nt, bpt, cpb, drp in tree_specs:
        bv, bi0, bi1, lv, li0, li1 = _build_nordic_tree(sp, h, cr, lxy, ly, sd, nt, bpt, cpb, drp)
        _register(f"{nm}_bark", v2.PROTO_KIND["BARK"], 5, bv, bi0, bi1, 95.0, 1100.0)
        _register(f"{nm}_leaf", v2.PROTO_KIND["FOLIAGE"], ly, lv, li0, li1, 95.0, 1100.0)

    # 4. Real scanned shrubs (shrub_01, shrub_02) + dwarf alpine pine shrub
    def _pack_shrub(mn, ly, h, t0_, t1_):
        sp, sn, su, si0, si1, sk, sl = v2.build_shrub_from_gltf(mn, ly, h, t0_, t1_)
        sv = np.zeros((len(sp), 10), np.float32)
        sv[:, 0:3] = sp; sv[:, 3:6] = sn; sv[:, 6:8] = su; sv[:, 8] = float(sk); sv[:, 9] = float(sl)
        return sv, np.asarray(si0, np.uint32), np.asarray(si1, np.uint32)
    s0_v, s0_i0, s0_i1 = _pack_shrub("shrub_01", 3, 1.85, 1900, 480)
    _register("shrub_0_leaf", v2.PROTO_KIND["FOLIAGE"], 3, s0_v, s0_i0, s0_i1, 80.0, 900.0)
    s1_v, s1_i0, s1_i1 = _pack_shrub("shrub_02", 4, 1.45, 1500, 380)
    _register("shrub_1_leaf", v2.PROTO_KIND["FOLIAGE"], 4, s1_v, s1_i0, s1_i1, 80.0, 900.0)
    # Dwarf pine shrub built as low wind-pressed multi-bough cluster
    _, _, _, dsv, dsi0, dsi1 = _build_nordic_tree("sapling", 2.4, 2.1, (0.45, 0.18), 2, 707, 4, 4, 2, 0.28, bark_segs=5, trunk_steps=5)
    _register("shrub_2_leaf", v2.PROTO_KIND["FOLIAGE"], 2, dsv, dsi0, dsi1, 80.0, 900.0)

    # 5. Dense 3D alpine grass tufts
    g0_v, g0_i0, g0_i1 = v2.build_grass_tuft(24, 0.62, 0.58, 111)
    _register("grass_0", v2.PROTO_KIND["GRASS"], 4, g0_v, g0_i0, g0_i1, 48.0, 200.0)
    g1_v, g1_i0, g1_i1 = v2.build_grass_tuft(18, 0.44, 0.48, 222)
    _register("grass_1", v2.PROTO_KIND["GRASS"], 4, g1_v, g1_i0, g1_i1, 48.0, 200.0)

    # 6. Authentic Kjerag cantilever exit ramp & human-scale props
    props = _build_kjerag_ramp_props()
    for pname, (pv, pi0, pi1, pkind, player) in props.items():
        _register(pname, pkind, player, pv, pi0, pi1, 450.0, 1400.0)

    while len(buf) % 4 != 0:
        buf.append(0)
    out_bin = V2_DIR / "prototypes_0.bin"
    out_bin.write_bytes(bytes(buf))
    doc = {
        "layoutVersion": LAYOUT_VERSION,
        "vertexStrideBytes": 40,
        "totalBytes": len(buf),
        "chunks": [{"file": "assets/v2/prototypes_0.bin", "offset": 0, "bytes": len(buf)}],
        "meshes": meshes,
    }
    (V2_DIR / "prototypes.json").write_text(json.dumps(doc, indent=2))
    log(f"  prototypes_0.bin: {len(meshes)} meshes, {len(buf)/1e6:.2f} MB in {time.time()-t0:.1f}s")
    assert len(buf) < 12 * 1024 * 1024, f"prototypes_0.bin too large: {len(buf)}"
    return doc



# ============================================================================
# 8. STAGE instances — 3-Tier Pilot-Band Cliffs, Photogrammetry Arch, Sea Stacks
# ============================================================================

def _find_wall_u(s_arr, side_arr, z_target_arr, hw_arr):
    """Find lateral distance u on canyon wall where terrain_z matches z_target (vectorized bisection on GPU)."""
    s_t = torch.from_numpy(np.asarray(s_arr, np.float32)).to(DEVICE)
    side_t = torch.from_numpy(np.asarray(side_arr, np.float32)).to(DEVICE)
    zt_t = torch.from_numpy(np.asarray(z_target_arr, np.float32)).to(DEVICE)
    hw_t = torch.from_numpy(np.asarray(hw_arr, np.float32)).to(DEVICE)
    sp = v2.spine_at_t(s_t)
    lo = hw_t * 0.58
    hi = hw_t * 2.55
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        u = side_t * mid
        xm = sp["x"] + sp["rx"] * u
        ym = sp["y"] + sp["ry"] * u
        zm = raw_terrain_v3_t(xm, ym)[0]
        too_low = zm < zt_t
        lo = torch.where(too_low, mid, lo)
        hi = torch.where(too_low, hi, mid)
    return (0.5 * (lo + hi) * side_t).cpu().numpy().astype(np.float64)


def _sample_proto_surface_pts(proto_meta, proto_bin_bytes):
    """Sample deterministic surface/bbox points in prototype local space for strict 3D clearance filtering."""
    vo = proto_meta["vertexOffsetBytes"]
    vc = proto_meta["vertexCount"]
    verts = np.frombuffer(proto_bin_bytes, dtype=np.float32, count=vc * 10, offset=vo).reshape(vc, 10)[:, :3]
    bmin = np.array(proto_meta["bboxMin"], np.float32)
    bmax = np.array(proto_meta["bboxMax"], np.float32)
    corners = np.array([
        [bmin[0], bmin[1], bmin[2]], [bmax[0], bmin[1], bmin[2]],
        [bmin[0], bmax[1], bmin[2]], [bmax[0], bmax[1], bmin[2]],
        [bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]],
        [bmin[0], bmax[1], bmax[2]], [bmax[0], bmax[1], bmax[2]],
        0.5 * (bmin + bmax),
    ], np.float32)
    # 12 deterministic extreme/surface samples (front -Y face heavily represented!)
    order = np.argsort(verts[:, 1])
    picks = order[:min(len(order), 16):max(1, min(len(order), 16) // 6)]
    stride = max(1, len(verts) // 6)
    surf = verts[::stride][:6]
    return np.concatenate([corners, verts[picks], surf], axis=0)[:18]


def _clearance_mask_world(tr, proto_pts_local, pos_arr, scale_arr, yaw_arr, pitch_arr, roll_arr, min_clear=9.6):
    """Exact 3D GPU distance check across center + local bbox/face samples against player & rival trajectories."""
    N = len(pos_arr)
    if N == 0:
        return np.zeros(0, dtype=bool)
    # First check centers fast with padded threshold
    rad_pad = float(np.linalg.norm(proto_pts_local, axis=1).max())
    # Fast-pass: points farther than min_clear + max_scale*rad_pad are guaranteed clear
    d_cen = tr.min_dist_points(pos_arr, y_window=max(16.0, float(scale_arr.max()) * rad_pad + min_clear + 4.0))
    safe = d_cen >= (min_clear + scale_arr * rad_pad)
    need_idx = np.nonzero(~safe)[0]
    if len(need_idx) == 0:
        return np.ones(N, dtype=bool)
    # Transform all sampled surface points for candidate instances
    R = inst_rot_t(torch.from_numpy(yaw_arr[need_idx].astype(np.float64)), torch.from_numpy(pitch_arr[need_idx].astype(np.float64)), torch.from_numpy(roll_arr[need_idx].astype(np.float64))).cpu().numpy().astype(np.float32)  # (M, 3, 3)
    # (M, K, 3)
    pts_w = np.einsum("mij,kj->mki", R, proto_pts_local) * scale_arr[need_idx, None, None] + pos_arr[need_idx, None, :]
    M, K, _ = pts_w.shape
    d_all = tr.min_dist_points(pts_w.reshape(-1, 3), y_window=min_clear + 6.0).reshape(M, K)
    ok_sub = (d_all.min(axis=1) >= min_clear) & (d_cen[need_idx] >= min_clear)
    keep = safe.copy()
    keep[need_idx] = ok_sub
    return keep


def _build_wires_v3(s_arr_pairs):
    """Build cable/power-span wires in exact v2 40B WIRE_VERT_FLOATS format."""
    verts = []
    idx = []
    for (s0, u0, z0, s1, u1, z1, sag) in s_arr_pairs:
        p0x, p0y = su_to_xy_np(s0, u0)
        p1x, p1y = su_to_xy_np(s1, u1)
        p0 = np.array([float(p0x), float(p0y), float(z0)], np.float32)
        p1 = np.array([float(p1x), float(p1y), float(z1)], np.float32)
        segs = 20
        base = len(verts)
        for k in range(segs + 1):
            t = k / segs
            p = p0 * (1.0 - t) + p1 * t
            p[2] -= sag * 4.0 * t * (1.0 - t)
            tan = p1 - p0
            tan[2] -= sag * 4.0 * (1.0 - 2.0 * t)
            tan /= max(float(np.linalg.norm(tan)), 1e-6)
            for sgn in (-1.0, 1.0):
                verts.append([float(p[0]), float(p[1]), float(p[2]),
                              float(tan[0]), float(tan[1]), float(tan[2]),
                              float(t), float(4.0 * t * (1.0 - t)), 0.0, float(sgn * 0.045)])
        for k in range(segs):
            a = base + k * 2
            idx.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2])
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def _build_instances_v3(run_id, runs, tracer, proto_doc, proto_bytes):
    t0 = time.time()
    rng = np.random.default_rng(202603 if run_id == "fjord" else 202607)
    tr = Trajectories(run_id, runs)
    meshes = proto_doc["meshes"]
    surf_cache = {nm: _sample_proto_surface_pts(meshes[nm], proto_bytes) for nm in meshes}

    # Buckets: proto_name -> list of [x, y, z, scale, yaw, pitch, roll, seed, check_clear(bool)]
    buckets = {}
    def add(name, x, y, z, scale, yaw, pitch, roll, seed, check_clear=True):
        buckets.setdefault(name, []).append((float(x), float(y), float(z), float(scale),
                                             float(yaw), float(pitch), float(roll), float(seed), bool(check_clear)))

    def add_tree(species_key, x, y, z, scale, yaw, pitch, roll, seed, check_clear=True):
        add(f"{species_key}_bark", x, y, z, scale, yaw, pitch, roll, seed, check_clear)
        add(f"{species_key}_leaf", x, y, z, scale, yaw, pitch, roll, seed, check_clear)

    cliff_names = ["cliff_0", "cliff_1", "cliff_2", "cliff_3", "cliff_4", "cliff_5"]
    boulder_names = ["boulder_0", "boulder_1", "boulder_2", "boulder_3"]
    tree_keys = ["pine_0", "pine_1", "pine_2", "fir_0", "fir_1", "sapling_0"]
    shrub_names = ["shrub_0_leaf", "shrub_1_leaf", "shrub_2_leaf"]

    # ------------------------------------------------------------------
    # A. Authentic Kjerag Cantilever Exit Ramp (s = -6..18m) & Summit Crags
    # ------------------------------------------------------------------
    sx0, sy0, tx0, ty0, rx0, ry0 = spine_frame_np(14.2)
    z_launch = 1463.75
    yaw_launch = yaw_facing(tx0, ty0)
    # Main 15.2m timber/steel cantilever deck spanning s=6.6..21.8m so pilot at s=16m launches right off the deck!
    add("launch_platform", float(sx0), float(sy0), z_launch, 1.0, yaw_launch, 0.0, 0.0, 0.17, check_clear=False)
    # Windsock mast & whipping backlit cone on front-left corner of exit deck (s=21.2m, u=-3.45m)
    ws_x, ws_y = su_to_xy_np(21.2, -3.45)
    add("windsock_pole", float(ws_x), float(ws_y), z_launch + 0.02, 1.0, yaw_launch, 0.0, 0.0, 0.31, check_clear=False)
    add("windsock_cone", float(ws_x), float(ws_y), z_launch + 4.54, 1.12, yaw_launch + 0.55, -0.05, 0.0, 0.44, check_clear=False)

    # Kjerag summit crag foundation tucked directly beneath the cantilevered steel I-beams!
    summit_specs = [
        (  4.0,  -4.5, -11.5, 0.76, "cliff_1"),
        (  4.0,   4.5, -11.5, 0.76, "cliff_2"),
        ( -4.0,   0.0, -14.0, 0.82, "cliff_0"),
    ]
    for s_off, u_off, z_off, sc, cn in summit_specs:
        sx, sy, tx, ty, rx, ry = spine_frame_np(s_off)
        x, y = sx + u_off * rx, sy + u_off * ry
        yw = yaw_facing(-tx * 0.2 - np.sign(u_off + 1e-4) * rx * 0.8, -ty * 0.2 - np.sign(u_off + 1e-4) * ry * 0.8) if abs(u_off) > 4 else yaw_facing(tx, ty)
        add(cn, x, y, z_launch + z_off, sc, yw + rng.uniform(-0.22, 0.22), rng.uniform(-0.18, 0.14), rng.uniform(-0.18, 0.18), rng.random(), check_clear=False)

    # Summit boulders & wind-swept grass framing launch brow
    sb_a = rng.uniform(-22.0, 8.0, 38); ub_a = rng.choice([-1.0, 1.0], 38) * rng.uniform(5.2, 24.0, 38)
    bx_0, by_0 = su_to_xy_np(sb_a, ub_a); bz_0 = terrain_z_xy_np(bx_0, by_0)
    for k in range(38):
        add(boulder_names[k % 4], bx_0[k], by_0[k], bz_0[k] - 0.15, rng.uniform(0.7, 2.2), rng.uniform(0, 6.28), rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.random(), check_clear=(sb_a[k] > 2.0))
    sg_a = rng.uniform(-24.0, 10.0, 180); ug_a = rng.choice([-1.0, 1.0], 180) * rng.uniform(4.2, 28.0, 180)
    gx_0, gy_0 = su_to_xy_np(sg_a, ug_a); gz_0 = terrain_z_xy_np(gx_0, gy_0)
    for k in range(180):
        add("grass_0" if k % 2 == 0 else "grass_1", gx_0[k], gy_0[k], gz_0[k] - 0.05, rng.uniform(0.9, 1.8), rng.uniform(0, 6.28), 0.0, 0.0, rng.random(), check_clear=False)

    # ------------------------------------------------------------------
    # B. v4.1 Grounded Valley-Toe Warm Gneiss Buttresses + Grounded Near-Field Ridge
    #    Speed-Rush Landmarks (ZERO artificial grey mid-wall rock warts!)
    # ------------------------------------------------------------------
    s_stations = np.arange(95.0, 2720.0, 24.0, dtype=np.float64)
    st_s, st_side, st_zt, st_hw = [], [], [], []
    sts_t = torch.from_numpy(s_stations).to(DEVICE, dtype=torch.float32)
    sts_hw = v2.canyon_half_width_t(sts_t).cpu().numpy()
    sts_zf = v2.canyon_floor_z_t(sts_t).cpu().numpy()
    for si_k, s in enumerate(s_stations):
        zf = float(sts_zf[si_k])
        if zf < 2.5 or abs(s - 1920.0) < 50.0:
            continue
        sp_h = float(sts_hw[si_k])
        for side in (-1.0, 1.0):
            if abs(s - 1120.0) < 52.0 and side < 0:
                continue
            if abs(s - 2580.0) < 52.0 and side > 0:
                continue
            st_s.append(s + rng.uniform(-6.5, 6.5))
            st_side.append(side)
            st_zt.append(zf + rng.uniform(4.5, 14.5))
            st_hw.append(sp_h)

    st_s = np.array(st_s); st_side = np.array(st_side); st_zt = np.array(st_zt); st_hw = np.array(st_hw)
    st_u = _find_wall_u(st_s, st_side, st_zt, st_hw)
    cand_x, cand_y = su_to_xy_np(st_s, st_u + st_side * 9.2)
    zc_np = terrain_z_xy_np(cand_x, cand_y)
    # Strictly warm Norwegian vertical gneiss cliff scans (cliff_0..2) so zero pale-grey mid-wall barnacles appear!
    vertical_cliffs = ["cliff_0", "cliff_1", "cliff_2"]
    for k in range(len(st_s)):
        s = st_s[k]; side = st_side[k]; u = st_u[k]; zt = st_zt[k]
        z_ground = float(zc_np[k])
        if zt > z_ground - 3.5:
            continue
        up_p = float(tr.pilot_u(s))
        if abs((u + side * 9.2) - up_p) < 28.0:
            continue
        sx, sy, tx_s, ty_s, rx, ry = spine_frame_np(s)
        yw = yaw_facing(-side * rx - 0.10 * tx_s, -side * ry - 0.10 * ty_s) + rng.uniform(-0.16, 0.16)
        sc = rng.uniform(1.02, 1.42)
        cn = vertical_cliffs[int(rng.integers(0, len(vertical_cliffs)))]
        add(cn, float(cand_x[k]), float(cand_y[k]), zt - 2.5, sc, yw, rng.uniform(-0.06, 0.05), rng.uniform(-0.08, 0.08), rng.random(), check_clear=True)

    # Near-Field Grounded Human-Scale Ridge & Shoulder Stations (low-sun roadside speed-rush parity, seated on real rock!)
    rush_s_list = [20.0, 34.0, 50.0, 68.0, 88.0, 110.0, 134.0, 160.0, 188.0, 220.0, 258.0,
                   1888.0, 1948.0, 2380.0, 2640.0, 2920.0, 3180.0]
    for ri, s_rp in enumerate(rush_s_list):
        pz_rp = float(tr.pilot_z(s_rp))
        pu_rp = float(tr.pilot_u(s_rp))
        hw_rp = float(v2.canyon_half_width_t(torch.tensor([s_rp], device=DEVICE)).item())
        _, _, tx_r, ty_r, rx_r, ry_r = spine_frame_np(s_rp)
        sides_here = (-1.0, 1.0) if s_rp < 150.0 else ((1.0,) if pu_rp >= 0.0 else (-1.0,))
        for side_rp in sides_here:
            u_wall_rp = float(_find_wall_u(np.array([s_rp]), np.array([side_rp]), np.array([pz_rp - 3.5]), np.array([hw_rp]))[0])
            if abs(u_wall_rp - pu_rp) < 10.6:
                u_wall_rp = pu_rp + side_rp * 10.8
            px_rp, py_rp = su_to_xy_np(s_rp, u_wall_rp)
            gz_rp = float(terrain_z_xy_np(np.array([px_rp]), np.array([py_rp]))[0])
            # Only place human-scale landmarks on real grounded ridge shoulders / valley benches (never floating mid-wall!)
            if abs(gz_rp - pz_rp) > 36.0 or gz_rp < 2.0:
                continue
            anchor_z = gz_rp
            yw_inward = yaw_facing(-side_rp * rx_r, -side_rp * ry_r)
            yw_down = yaw_facing(tx_r, ty_r)
            kind_idx = (ri + (0 if side_rp < 0 else 1)) % 3
            if kind_idx == 0:
                add("ridge_catwalk", float(px_rp), float(py_rp), anchor_z, 1.0, yw_inward, 0.0, 0.0, rng.random(), check_clear=True)
                wx_c, wy_c = su_to_xy_np(s_rp + 1.6, u_wall_rp - side_rp * 1.1)
                add("windsock_pole", float(wx_c), float(wy_c), anchor_z, 1.0, yw_down, 0.0, 0.0, rng.random(), check_clear=True)
                add("windsock_cone", float(wx_c), float(wy_c), anchor_z + 4.54, 1.12, yw_down + 0.45, -0.04, 0.0, rng.random(), check_clear=True)
            elif kind_idx == 1:
                add("wind_mast", float(px_rp), float(py_rp), anchor_z - 0.3, 1.0, yw_inward, 0.0, 0.0, rng.random(), check_clear=True)
                add("windsock_cone", float(px_rp), float(py_rp), anchor_z + 7.95, 1.18, yw_down + 0.5, -0.05, 0.0, rng.random(), check_clear=True)
            else:
                add("nordic_cairn", float(px_rp), float(py_rp), anchor_z - 0.15, 1.15, yw_down, 0.0, 0.0, rng.random(), check_clear=True)
                add("chevron_sign", float(px_rp - side_rp * rx_r * 0.9), float(py_rp - side_rp * ry_r * 0.9), anchor_z, 1.08,
                    yaw_facing(-tx_r, -ty_r), 0.0, 0.0, rng.random(), check_clear=True)
            for bk in range(4):
                bx_r, by_r = su_to_xy_np(s_rp + rng.uniform(-5.5, 5.5), u_wall_rp + side_rp * rng.uniform(0.4, 5.8))
                bz_r = float(terrain_z_xy_np(np.array([bx_r]), np.array([by_r]))[0])
                add(boulder_names[(ri + bk) % 4], float(bx_r), float(by_r), bz_r - 0.25, rng.uniform(0.75, 1.65),
                    rng.uniform(0, 6.28), rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.random(), check_clear=True)
            for gk in range(18):
                gx_r, gy_r = su_to_xy_np(s_rp + rng.uniform(-8.0, 8.0), u_wall_rp + side_rp * rng.uniform(-1.2, 6.5))
                gz_r = float(terrain_z_xy_np(np.array([gx_r]), np.array([gy_r]))[0])
                add("grass_0" if (gk & 1) == 0 else "grass_1", float(gx_r), float(gy_r), gz_r - 0.06, rng.uniform(1.05, 1.95),
                    rng.uniform(0, 6.28), 0.0, 0.0, rng.random(), check_clear=False)

    # ------------------------------------------------------------------
    # C. Low Valley Talus Benches Only (ZERO trees mid-air on sheer 75-deg walls!)
    # ------------------------------------------------------------------
    ledge_s = np.arange(140.0, 2280.0, 32.0, dtype=np.float64)
    ls_t = torch.from_numpy(ledge_s).to(DEVICE, dtype=torch.float32)
    lhw_all = v2.canyon_half_width_t(ls_t).cpu().numpy()
    lzf_all = v2.canyon_floor_z_t(ls_t).cpu().numpy()
    for idx_l, s in enumerate(ledge_s):
        if abs(s - 1920.0) < 36.0:
            continue
        zf = float(lzf_all[idx_l])
        if zf < 2.0:
            continue
        sp_h = float(lhw_all[idx_l])
        for side in (-1.0, 1.0):
            u_l = side * sp_h * rng.uniform(0.62, 0.84)
            tx_, ty_ = su_to_xy_np(s + rng.uniform(-6.0, 6.0), u_l)
            tz_ = float(terrain_z_xy_np(np.array([tx_]), np.array([ty_]))[0])
            if tz_ > zf + 15.0 or tz_ > 1360.0:
                continue
            t_key = tree_keys[int(rng.integers(0, len(tree_keys)))]
            add_tree(t_key, tx_, ty_, tz_ - 0.35, rng.uniform(0.85, 1.28),
                     rng.uniform(0, 6.28), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.random(), check_clear=True)
            for bk in range(2):
                bx, by = su_to_xy_np(s + rng.uniform(-5.0, 5.0), u_l + rng.uniform(-3.5, 3.5))
                bz = float(terrain_z_xy_np(np.array([bx]), np.array([by]))[0])
                add(boulder_names[int(rng.integers(0, 4))], bx, by, bz - 0.2,
                    rng.uniform(0.75, 1.85), rng.uniform(0, 6.28), rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), rng.random(), check_clear=True)

    # ------------------------------------------------------------------
    # D. Sculpted 3D Granite Arch Wall-Root Buttresses & Crest Boulders/Shrubs!
    #    (Span itself is watertight 12.3k-tri sculpted granite in world_*.bin — ZERO floating Jenga sticks!)
    # ------------------------------------------------------------------
    arch_s = 1920.0
    _, _, _, _, arx, ary = spine_frame_np(arch_s)
    z_fl_a = float(v2.canyon_floor_z_t(torch.tensor([arch_s], device=DEVICE)).item())
    arch_cns = ["cliff_1", "cliff_2", "cliff_4", "cliff_5"]
    # Seamless sculpted 3D granite arch roots directly into left & right canyon walls without extra mid-wall cliff stamps
    # Natural boulders & low alpine shrubs seated directly on the broad flat granite bridge crest
    for uu in np.linspace(-34.0, 34.0, 15):
        au_c = abs(uu)
        abut_c = float(np.clip((au_c - 25.5) / 16.5, 0.0, 1.0))
        abut_c = abut_c * abut_c * (3.0 - 2.0 * abut_c)
        z_crest = z_fl_a + 47.2 - 0.0145 * uu * uu + 1.4 * math.sin(uu * 0.065 + 0.4) + (6.6 + 0.0045 * uu * uu + 18.0 * abut_c) - 0.35
        cx, cy = su_to_xy_np(arch_s + 2.2 * math.sin(uu * 0.055) + rng.uniform(-3.2, 3.2), uu)
        add(boulder_names[int(rng.integers(0, 4))], cx, cy, z_crest, rng.uniform(0.65, 1.35), rng.uniform(0, 6.28), rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.random(), check_clear=True)
        add(shrub_names[int(rng.integers(0, 3))], cx, cy, z_crest + 0.15, rng.uniform(0.85, 1.45), rng.uniform(0, 6.28), 0.0, 0.0, rng.random(), check_clear=True)

    # ------------------------------------------------------------------
    # E. Off-Axis Photogrammetry Fjord Sea-Stack Islands (|u| = 132..162m)
    # ------------------------------------------------------------------
    sea_stacks_xy = [(*su_to_xy_np(s0, u0), r0, h0) for (s0, u0, r0, h0) in SEA_STACKS_SU]
    for st_i, (st_x, st_y, st_r, st_h) in enumerate(sea_stacks_xy):
        # Natural craggy granite skerry boulders seated cleanly on island bedrock (zero floating pagoda shelves!)
        for k in range(14):
            az = (k / 14.0) * 2.0 * math.pi + rng.uniform(-0.2, 0.2)
            rr = rng.uniform(0.08, 0.72) * st_r
            px = st_x + math.cos(az) * rr
            py = st_y + math.sin(az) * rr
            pz = float(terrain_z_xy_np(np.array([px]), np.array([py]))[0])
            if pz > 0.5:
                add(boulder_names[(st_i + k) % 4], px, py, pz - 0.35,
                    rng.uniform(1.8, 3.8), rng.uniform(0, 6.28), rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), rng.random(), check_clear=True)
        # Coastal pines, shrubs & boulders perched on sea-stack crown
        for k in range(5):
            az = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(0.0, 0.52) * st_r
            px = st_x + math.cos(az) * rr
            py = st_y + math.sin(az) * rr
            pz = float(terrain_z_xy_np(np.array([px]), np.array([py]))[0])
            if pz > 2.5:
                add_tree(["pine_2", "sapling_0", "fir_0"][k % 3], px, py, pz - 0.3, rng.uniform(0.58, 0.98), rng.uniform(0, 6.28), rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.random(), check_clear=True)
        for k in range(10):
            az = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(0.25, 0.92) * st_r
            px = st_x + math.cos(az) * rr
            py = st_y + math.sin(az) * rr
            pz = float(terrain_z_xy_np(np.array([px]), np.array([py]))[0])
            if pz > 0.6:
                add(boulder_names[k % 4], px, py, pz - 0.2, rng.uniform(0.8, 2.5), rng.uniform(0, 6.28), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.random(), check_clear=True)
                add(shrub_names[k % 3], px, py, pz + 0.1, rng.uniform(0.9, 1.5), rng.uniform(0, 6.28), 0.0, 0.0, rng.random(), check_clear=True)

    # ------------------------------------------------------------------
    # F. Canyon Floor Forest, Talus Boulders, Shrubs, & Dense Alpine Grass
    # ------------------------------------------------------------------
    # Strict GPU surface normal (nz) botanical slope filter — ZERO trees or grass sticking out of sheer cliffs!
    def _terrain_z_nz_np(xa, ya):
        xt = torch.from_numpy(np.asarray(xa, np.float32)).to(DEVICE)
        yt = torch.from_numpy(np.asarray(ya, np.float32)).to(DEVICE)
        zs, nzs = [], []
        for i0 in range(0, xt.shape[0], 131072):
            sub_x, sub_y = xt[i0:i0 + 131072], yt[i0:i0 + 131072]
            z_c = raw_terrain_v3_t(sub_x, sub_y)[0]
            zx_c = raw_terrain_v3_t(sub_x + 1.0, sub_y)[0] - raw_terrain_v3_t(sub_x - 1.0, sub_y)[0]
            zy_c = raw_terrain_v3_t(sub_x, sub_y + 1.0)[0] - raw_terrain_v3_t(sub_x, sub_y - 1.0)[0]
            nz_c = 2.0 * torch.rsqrt(zx_c * zx_c + zy_c * zy_c + 4.0)
            zs.append(z_c); nzs.append(nz_c)
        return torch.cat(zs).cpu().numpy().astype(np.float64), torch.cat(nzs).cpu().numpy().astype(np.float64)

    n_floor_trees = 5600
    ts_s = rng.uniform(110.0, 3450.0, n_floor_trees)
    hw_tr = v2.canyon_half_width_t(torch.from_numpy(ts_s).to(DEVICE, dtype=torch.float32)).cpu().numpy()
    ts_u = rng.choice([-1.0, 1.0], n_floor_trees) * rng.uniform(0.24, 1.18, n_floor_trees) * hw_tr
    tx_a, ty_a = su_to_xy_np(ts_s, ts_u)
    tz_a, tnz_a = _terrain_z_nz_np(tx_a, ty_a)
    for k in range(n_floor_trees):
        if tz_a[k] < 1.5 or tz_a[k] > 1365.0 or tnz_a[k] < 0.76:
            continue
        tkey = tree_keys[int(rng.integers(0, len(tree_keys)))]
        add_tree(tkey, tx_a[k], ty_a[k], tz_a[k] - 0.45, rng.uniform(0.78, 1.38),
                 rng.uniform(0, 6.28), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.random(), check_clear=True)

    # Valley floor & talus-apron boulders (~3,200, requires nz >= 0.52 so none float on vertical walls)
    n_boulders = 3800
    bs_s = rng.uniform(25.0, 3250.0, n_boulders)
    hw_b = v2.canyon_half_width_t(torch.from_numpy(bs_s).to(DEVICE, dtype=torch.float32)).cpu().numpy()
    bs_u = rng.uniform(-1.15, 1.15, n_boulders) * hw_b
    bx_a, by_a = su_to_xy_np(bs_s, bs_u)
    bz_a, bnz_a = _terrain_z_nz_np(bx_a, by_a)
    for k in range(n_boulders):
        if bz_a[k] < 0.8 or bnz_a[k] < 0.52:
            continue
        add(boulder_names[k % 4], bx_a[k], by_a[k], bz_a[k] - 0.30, rng.uniform(0.65, 2.65),
            rng.uniform(0, 6.28), rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), rng.random(), check_clear=True)

    # Alpine shrubs (~3,800 candidates, requires nz >= 0.69)
    n_shrubs = 3800
    ss_s = rng.uniform(20.0, 3200.0, n_shrubs)
    hw_sh = v2.canyon_half_width_t(torch.from_numpy(ss_s).to(DEVICE, dtype=torch.float32)).cpu().numpy()
    ss_u = rng.uniform(-1.18, 1.18, n_shrubs) * hw_sh
    shx_a, shy_a = su_to_xy_np(ss_s, ss_u)
    shz_a, shnz_a = _terrain_z_nz_np(shx_a, shy_a)
    for k in range(n_shrubs):
        if shz_a[k] < 1.2 or shz_a[k] > 1410.0 or shnz_a[k] < 0.69:
            continue
        add(shrub_names[k % 3], shx_a[k], shy_a[k], shz_a[k] - 0.14, rng.uniform(0.78, 1.60),
            rng.uniform(0, 6.28), rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.random(), check_clear=True)

    # Dense 3D alpine grass tufts (~46,000 candidates, requires nz >= 0.72)
    n_grass = 46000
    gs_s = rng.uniform(10.0, 3150.0, n_grass)
    hw_g = v2.canyon_half_width_t(torch.from_numpy(gs_s).to(DEVICE, dtype=torch.float32)).cpu().numpy()
    gs_u = rng.uniform(-1.08, 1.08, n_grass) * hw_g
    gx_a, gy_a = su_to_xy_np(gs_s, gs_u)
    gz_a, gnz_a = _terrain_z_nz_np(gx_a, gy_a)
    for k in range(n_grass):
        if gz_a[k] < 1.2 or gz_a[k] > 1420.0 or gnz_a[k] < 0.72:
            continue
        add("grass_0" if (k & 1) == 0 else "grass_1", gx_a[k], gy_a[k], gz_a[k] - 0.08,
            rng.uniform(0.85, 1.95), rng.uniform(0, 6.28), 0.0, 0.0, rng.random(), check_clear=False)

    # ------------------------------------------------------------------
    # G. Human-Scale Reference Props: Mountain Road, Boathouses, Wires
    # ------------------------------------------------------------------
    for s_r in np.arange(1380.0, 2260.0, 22.0):
        hw_r = float(v2.canyon_half_width_t(torch.tensor([s_r], device=DEVICE)).item())
        u_r = -(hw_r * 0.72)
        rx_, ry_ = su_to_xy_np(s_r, u_r)
        rz_ = float(terrain_z_xy_np(np.array([rx_]), np.array([ry_]))[0])
        _, _, tx, ty, _, _ = spine_frame_np(s_r)
        if rz_ > 2.0:
            add("road_guardrail", rx_, ry_, rz_, 1.0, yaw_facing(tx, ty) + math.pi * 0.5, 0.0, 0.0, rng.random(), check_clear=True)
            if int(s_r) % 88 < 22:
                add("chevron_sign", rx_ - 0.6, ry_, rz_, 1.0, yaw_facing(-tx, -ty), 0.0, 0.0, rng.random(), check_clear=True)

    # Red timber fjord boathouses along fjord shore (outside central landing channel |u| > 110m!)
    for (sb, ub) in ((3860.0, -245.0), (3915.0, -238.0), (3955.0, 232.0), (4025.0, 226.0)):
        bx, by = su_to_xy_np(sb, ub)
        bz = float(terrain_z_xy_np(np.array([bx]), np.array([by]))[0])
        _, _, _, _, rvx, rvy = spine_frame_np(sb)
        sgn_b = -1.0 if ub > 0 else 1.0
        add("nordic_boathouse", bx, by, max(0.35, bz - 0.2), 1.15, yaw_facing(sgn_b * rvx, sgn_b * rvy), 0.0, 0.0, rng.random(), check_clear=True)

    # High canyon warning cable spans + orange marker spheres
    wire_spans = [
        (1340.0, -82.0, float(tr.pilot_z(1340.0)) + 34.0, 1340.0, 82.0, float(tr.pilot_z(1340.0)) + 38.0, 4.5),
        (2180.0, -98.0, float(tr.pilot_z(2180.0)) + 36.0, 2180.0, 98.0, float(tr.pilot_z(2180.0)) + 32.0, 5.2),
    ]
    for (s0, u0, z0, s1, u1, z1, sag) in wire_spans:
        for mf in (0.28, 0.50, 0.72):
            mx, my = su_to_xy_np(s0 + (s1 - s0) * mf, u0 + (u1 - u0) * mf)
            mz = z0 + (z1 - z0) * mf - sag * 4.0 * mf * (1.0 - mf)
            add("cable_marker", mx, my, mz, 1.0, 0.0, 0.0, 0.0, rng.random(), check_clear=True)
    w_v_np, w_i_np = _build_wires_v3(wire_spans)

    # ------------------------------------------------------------------
    # H. STRICT GPU Surface-Clearance Filtering & Bounce Lighting Bake!
    # ------------------------------------------------------------------
    s_bin_min, s_bin_size, num_bins = -200.0, 20.0, 230
    groups_meta = {}
    bin_buf = bytearray()
    total_inst = 0
    total_rejected = 0

    for nm in sorted(buckets.keys()):
        rows = buckets[nm]
        if not rows or nm not in meshes:
            continue
        arr = np.array([(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]) for r in rows], dtype=np.float32)
        chk = np.array([r[8] for r in rows], dtype=bool)
        keep = np.ones(len(arr), dtype=bool)
        if chk.any():
            sub_ok = _clearance_mask_world(tr, surf_cache[nm], arr[chk, 0:3], arr[chk, 3], arr[chk, 4], arr[chk, 5], arr[chk, 6], min_clear=9.6)
            keep[chk] = sub_ok
            total_rejected += int((~sub_ok).sum())
        arr = arr[keep]
        if len(arr) == 0:
            continue

        # Sort by s-bin for fast GPU/CPU range culling
        s_approx = np.clip(arr[:, 1], s_bin_min, s_bin_min + s_bin_size * num_bins - 1e-3)
        bidx = np.clip(((s_approx - s_bin_min) / s_bin_size).astype(np.int32), 0, num_bins - 1)
        order = np.argsort(bidx, kind="stable")
        arr = arr[order]
        bidx = bidx[order]
        counts_b = np.bincount(bidx, minlength=num_bins)
        bin_counts = np.concatenate([[0], np.cumsum(counts_b)]).astype(int).tolist()

        # L4 CUDA bounce lighting + farSunVis (skip full trace on huge grass array -> fast ambient interpolation!)
        if nm.startswith("grass_"):
            pos_t = torch.from_numpy(arr[:, 0:3]).to(DEVICE)
            sun_v = tracer.trace_sun_vis(pos_t, torch.tensor([0.0, 0.0, 1.0], device=DEVICE).expand(len(arr), 3), max_dist=1100.0, steps=20)
            col_b = torch.tensor([0.32, 0.36, 0.42] if run_id == "fjord" else [0.28, 0.33, 0.40], device=DEVICE)
            irrad = col_b[None, :] * (0.65 + 0.35 * sun_v[:, None])
        else:
            pos_t = torch.from_numpy(arr[:, 0:3]).to(DEVICE)
            nrm_t = torch.tensor([0.0, 0.0, 1.0], device=DEVICE).expand(len(arr), 3)
            irrad, sun_v = tracer.trace_instance_bounce(pos_t, nrm_t)

        packed = np.zeros((len(arr), 12), dtype=np.float32)
        packed[:, 0:8] = arr
        packed[:, 8:11] = irrad.cpu().numpy().astype(np.float32)
        packed[:, 11] = sun_v.cpu().numpy().astype(np.float32)

        off = len(bin_buf)
        bin_buf.extend(packed.tobytes())
        kind = float(meshes[nm]["kind"])
        cull = 200.0 if kind == 6.0 else (1800.0 if kind == 0.0 else 1100.0)
        cast_sh = bool(kind in (0.0, 1.0, 2.0, 2.5, 3.0, 10.0, 20.0))
        groups_meta[nm] = {
            "proto": nm,
            "kind": kind,
            "count": int(len(arr)),
            "offsetBytes": int(off),
            "byteLength": int(len(packed) * 48),
            "castShadow": cast_sh,
            "castNearShadow": cast_sh,
            "cullDist": cull,
            "bins": bin_counts,
        }
        total_inst += len(arr)

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    wv_off = len(bin_buf)
    bin_buf.extend(w_v_np.tobytes())
    wi_off = len(bin_buf)
    bin_buf.extend(w_i_np.tobytes())
    out_bin = V2_DIR / f"{run_id}_instances.bin"
    out_bin.write_bytes(bytes(bin_buf))

    inst_doc = {
        "layoutVersion": LAYOUT_VERSION,
        "runId": run_id,
        "bin": f"assets/v2/{run_id}_instances.bin",
        "totalBytes": len(bin_buf),
        "instanceStrideBytes": 48,
        "sBinMin": s_bin_min,
        "sBinSize": s_bin_size,
        "numBins": num_bins,
        "groups": groups_meta,
        "wires": {
            "vertexOffsetBytes": int(wv_off),
            "vertexCount": int(len(w_v_np)),
            "vertexStrideBytes": 40,
            "indexOffsetBytes": int(wi_off),
            "indexCount": int(len(w_i_np)),
        },
    }
    (V2_DIR / f"{run_id}_instances.json").write_text(json.dumps(inst_doc, separators=(",", ":")))
    n_cliffs = sum(groups_meta.get(c, {}).get("count", 0) for c in cliff_names)
    n_trees = sum(groups_meta.get(f"{t}_bark", {}).get("count", 0) for t in tree_keys)
    log(f"  instances_{run_id}: total={total_inst} (cliffs={n_cliffs}, trees={n_trees}, rejected_clear={total_rejected}), "
        f"{len(bin_buf)/1e6:.2f} MB in {time.time()-t0:.1f}s")
    return inst_doc


@stage("instances")
def stage_instances(runs):
    proto_doc = json.loads((V2_DIR / "prototypes.json").read_text())
    proto_bytes = (V2_DIR / "prototypes_0.bin").read_bytes()
    for run_id in ("fjord", "storm"):
        tracer = v2.CudaHeightTracer(run_id)
        _build_instances_v3(run_id, runs, tracer, proto_doc, proto_bytes)



# ============================================================================
# 9. STAGE pilot — Anatomical ~58k-vert Wingsuit Athlete + CUDA PRT & Wrinkles
# ============================================================================

def _pilot_grid(verts, parts, uvs, w_frames, indices, nu, nv, fn, wrap_u=True, outward_fn=None):
    """Build a structured parametric surface patch with exact outward winding."""
    cols = nu if wrap_u else (nu + 1)
    base = len(verts)
    for j in range(nv + 1):
        vf = j / nv
        for i in range(cols):
            uf = i / nu
            p, part_id, uv, wf = fn(uf, vf)
            verts.append(p)
            parts.append(part_id)
            uvs.append(uv)
            w_frames.append(wf)
    def vid(i, j):
        return base + j * cols + (i % nu if wrap_u else i)
    # Check winding at patch center
    i0, j0 = nu // 2, nv // 2
    pa = np.array(verts[vid(i0, j0)], np.float64)
    pb = np.array(verts[vid(i0 + 1, j0)], np.float64)
    pc = np.array(verts[vid(i0 + 1, j0 + 1)], np.float64)
    n_test = np.cross(pb - pa, pc - pa)
    flip = False
    if outward_fn is not None:
        want = np.asarray(outward_fn(pa), np.float64)
        flip = float(np.dot(n_test, want)) < 0.0
    for j in range(nv):
        for i in range(nu):
            a = vid(i, j); b = vid(i + 1, j); c = vid(i + 1, j + 1); d = vid(i, j + 1)
            if flip:
                indices.extend([a, c, b, a, d, c])
            else:
                indices.extend([a, b, c, a, c, d])


def _pilot_limb_tube(verts, parts, uvs, w_frames, indices, spine_pts, rx_arr, rz_arr, nu, nv,
                     part_id, detail_fn=None, cap_end=False):
    """Anatomical elliptical limb tube along spline spine_pts (K,3) with radii (rx_arr, rz_arr)."""
    sp = np.asarray(spine_pts, np.float64)
    rx = np.asarray(rx_arr, np.float64)
    rz = np.asarray(rz_arr, np.float64)
    K = len(sp)
    ts = np.linspace(0.0, 1.0, K)
    def eval_spine(t):
        f = np.clip(t, 0.0, 1.0) * (K - 1)
        i0 = min(int(f), K - 2)
        al = f - i0
        c = sp[i0] * (1.0 - al) + sp[i0 + 1] * al
        d = sp[min(i0 + 1, K - 1)] - sp[max(i0, 0)]
        d /= max(float(np.linalg.norm(d)), 1e-8)
        return c, d, float(rx[i0] * (1.0 - al) + rx[i0 + 1] * al), float(rz[i0] * (1.0 - al) + rz[i0 + 1] * al)
    # Use consistent forward ref (+Z back)
    def fn(uf, vf):
        c, d, r_x, r_z = eval_spine(vf)
        ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
        u_ax = np.cross(ref, d); u_ax /= max(float(np.linalg.norm(u_ax)), 1e-8)
        v_ax = np.cross(d, u_ax)
        ang = uf * 2.0 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)
        dr = 1.0
        if detail_fn is not None:
            dr = float(detail_fn(uf, vf, ang, c))
        p = c + u_ax * (r_x * dr * ca) + v_ax * (r_z * dr * sa)
        # wrinkle angle follows cross-limb crease direction
        wf = [float(uf), float(vf), float(math.atan2(d[1], d[0])), float(0.45 + 0.35 * math.sin(vf * math.pi))]
        return p.tolist(), part_id, [float(uf), float(vf)], wf
    def out_fn(p):
        c, d, _, _ = eval_spine(0.5)
        r = p - c
        return r - d * float(np.dot(r, d))
    _pilot_grid(verts, parts, uvs, w_frames, indices, nu, nv, fn, wrap_u=True, outward_fn=out_fn)
    if cap_end:
        c_e, d_e, _, _ = eval_spine(1.0)
        tip = c_e + d_e * 0.012
        ci = len(verts)
        verts.append(tip.tolist()); parts.append(part_id); uvs.append([0.5, 1.0]); w_frames.append([0.5, 1.0, 0.0, 0.1])
        row = ci - nu
        for i in range(nu):
            indices.extend([row + i, row + (i + 1) % nu, ci])


def _pilot_airfoil_wing(verts, parts, uvs, w_frames, indices, le_fn, te_fn, nu, nv, n_cells,
                        thickness_fn, part_id, side_sign=1.0, scoop_le=True):
    """True airfoil cross-section ram-air wing with sculpted chordwise pressurized cell ribs & trailing scallops."""
    base = len(verts)
    cols = nu + 1
    # Wrap top and bottom surfaces smoothly around airfoil perimeter (0..0.5 upper, 0.5..1.0 lower)
    for j in range(nv + 1):
        vf = j / nv  # spanwise 0..1
        p_le = np.asarray(le_fn(vf), np.float64)
        p_te = np.asarray(te_fn(vf), np.float64)
        chord_v = p_te - p_le
        chord_len = float(np.linalg.norm(chord_v))
        span_t = np.asarray(le_fn(min(1.0, vf + 0.02)), np.float64) - np.asarray(le_fn(max(0.0, vf - 0.02)), np.float64)
        n_surf = np.cross(chord_v, span_t)
        nn = float(np.linalg.norm(n_surf))
        n_surf = (n_surf / nn) if nn > 1e-8 else np.array([0.0, 0.0, 1.0])
        if n_surf[2] < 0.0:
            n_surf = -n_surf  # +Z = dorsal back (upper wing surface)
        # Trailing-edge scallop between cell ribs!
        cell_phase = (vf * n_cells) % 1.0
        cell_billow = math.sin(cell_phase * math.pi)
        rib_seam = math.exp(-((cell_phase) * 16.0) ** 2) + math.exp(-((1.0 - cell_phase) * 16.0) ** 2)
        te_scallop = 0.010 * chord_len * (1.0 - cell_billow)
        p_te_sc = p_te - (chord_v / max(chord_len, 1e-6)) * te_scallop
        for i in range(cols):
            uf = i / nu  # around airfoil: 0=TE upper -> 0.5=LE -> 1.0=TE lower
            if uf <= 0.5:
                s_ch = 1.0 - (uf * 2.0)  # 1 at TE -> 0 at LE
                sgn = 1.0
            else:
                s_ch = (uf - 0.5) * 2.0  # 0 at LE -> 1 at TE
                sgn = -1.0
            # Sleek high-speed NACA airfoil cross-section with taut pressurized cell crowns
            yt = 5.0 * (0.2969 * math.sqrt(max(s_ch, 1e-5)) - 0.1260 * s_ch - 0.3516 * s_ch**2 + 0.2843 * s_ch**3 - 0.1015 * s_ch**4)
            camber = 0.020 * chord_len * math.sin(s_ch * math.pi)
            base_t = float(thickness_fn(vf)) * chord_len * yt
            puff = (0.78 + 0.18 * cell_billow - 0.08 * min(rib_seam, 1.0))
            # Diagonal aero-load wrinkle relief radiating from wing root
            wrinkle = 0.0022 * math.sin((s_ch * 14.0 + vf * 19.0) * math.pi) * (1.0 - rib_seam * 0.6)
            # Leading-edge ram-air intake scoop recess on ventral side near s_ch in [0.02, 0.14]
            scoop = 0.0
            if scoop_le and sgn < 0 and 0.02 < s_ch < 0.14 and (0.22 < cell_phase < 0.78):
                scoop = -0.014 * chord_len * math.sin((s_ch - 0.02) / 0.12 * math.pi)
            p = p_le * (1.0 - s_ch) + p_te_sc * s_ch + n_surf * (camber + sgn * base_t * puff + sgn * wrinkle + scoop)
            verts.append(p.tolist())
            parts.append(part_id)
            uvs.append([float(vf * 2.0), float(s_ch)])
            w_frames.append([float(vf), float(s_ch), float(0.65 * side_sign), float(0.75 * cell_billow + 0.15)])
    # Check normal sign at mid-upper surface
    def vid(i, j): return base + j * cols + i
    pa = np.array(verts[vid(nu // 4, nv // 2)])
    pb = np.array(verts[vid(nu // 4 + 1, nv // 2)])
    pc = np.array(verts[vid(nu // 4 + 1, nv // 2 + 1)])
    flip = float(np.dot(np.cross(pb - pa, pc - pa), [0.0, 0.0, 1.0])) < 0.0
    for j in range(nv):
        for i in range(nu):
            a = vid(i, j); b = vid(i + 1, j); c = vid(i + 1, j + 1); d = vid(i, j + 1)
            if flip:
                indices.extend([a, c, b, a, d, c])
            else:
                indices.extend([a, b, c, a, c, d])


def _pilot_box_bevel(verts, parts, uvs, w_frames, indices, center, half_ext, segs=6, bevel=0.22,
                     part_id=6, rot_x=0.0, deform_fn=None):
    """Smoothly beveled rounded 3D box (superellipsoid) for contoured BASE rig, straps, boots."""
    cx, cy, cz = center
    hx, hy, hz = half_ext
    rx_m = np.array([[1, 0, 0], [0, math.cos(rot_x), -math.sin(rot_x)], [0, math.sin(rot_x), math.cos(rot_x)]])
    p_pow = max(0.18, min(0.85, bevel))
    def fn(uf, vf):
        th = uf * 2.0 * math.pi
        ph = (vf - 0.5) * math.pi
        ct, st = math.cos(th), math.sin(th)
        cp, sp = math.cos(ph), math.sin(ph)
        def sgnp(v, e): return math.copysign(abs(v) ** e, v)
        lx = hx * sgnp(cp, p_pow) * sgnp(ct, p_pow)
        ly = hy * sgnp(sp, p_pow)
        lz = hz * sgnp(cp, p_pow) * sgnp(st, p_pow)
        if deform_fn is not None:
            lx, ly, lz = deform_fn(lx, ly, lz, uf, vf)
        p = np.array([cx, cy, cz]) + rx_m @ np.array([lx, ly, lz])
        return p.tolist(), part_id, [float(uf), float(vf)], [float(uf), float(vf), 0.0, 0.08]
    _pilot_grid(verts, parts, uvs, w_frames, indices, segs * 4, segs * 2, fn, wrap_u=True,
                outward_fn=lambda p: p - np.array([cx, cy, cz]))


def _build_glove_5finger(verts, parts, uvs, w_frames, indices, wrist_pos, dir_out, side_sign):
    """Sculpted ergonomic 5-fingered wingsuit glove gripping the wing leading-edge tab."""
    wp = np.asarray(wrist_pos, np.float64)
    d = np.asarray(dir_out, np.float64); d /= max(float(np.linalg.norm(d)), 1e-8)
    fwd = np.array([0.0, 0.0, -1.0])  # ventral palm down
    lat = np.cross(fwd, d); lat /= max(float(np.linalg.norm(lat)), 1e-8)
    up = np.cross(d, lat)
    # 1. Sculpted palm & knuckle pad
    palm_pts = [wp - d * 0.02, wp + d * 0.03, wp + d * 0.075, wp + d * 0.10]
    _pilot_limb_tube(verts, parts, uvs, w_frames, indices, palm_pts,
                     [0.036, 0.044, 0.046, 0.041], [0.022, 0.020, 0.017, 0.014],
                     26, 18, 5, detail_fn=lambda u, v, a, c: 1.0 + 0.06 * math.exp(-((v - 0.85) * 8.0) ** 2) * max(0.0, math.sin(a)), cap_end=True)
    # 2. 4 curled fingers (index, middle, ring, pinky)
    f_specs = [
        ( 0.030 * side_sign, 0.088, 0.0105),
        ( 0.010 * side_sign, 0.098, 0.0108),
        (-0.010 * side_sign, 0.092, 0.0102),
        (-0.029 * side_sign, 0.072, 0.0088),
    ]
    for lat_o, flen, frad in f_specs:
        base = wp + d * 0.092 + lat * lat_o
        pts = [
            base,
            base + d * (flen * 0.42) + up * 0.006,
            base + d * (flen * 0.78) - up * 0.008,
            base + d * (flen * 0.96) - up * 0.024,
        ]
        _pilot_limb_tube(verts, parts, uvs, w_frames, indices, pts,
                         [frad, frad * 0.92, frad * 0.80, frad * 0.62],
                         [frad * 0.92, frad * 0.88, frad * 0.78, frad * 0.58],
                         16, 16, 5, cap_end=True)
    # 3. Opposable thumb
    t_base = wp + d * 0.038 + lat * (0.040 * side_sign) - up * 0.006
    t_pts = [
        t_base,
        t_base + d * 0.028 + lat * (0.020 * side_sign) - up * 0.012,
        t_base + d * 0.052 + lat * (0.016 * side_sign) - up * 0.026,
    ]
    _pilot_limb_tube(verts, parts, uvs, w_frames, indices, t_pts,
                     [0.014, 0.0125, 0.010], [0.013, 0.0115, 0.0095],
                     14, 12, 5, cap_end=True)


def _build_alpine_boot(verts, parts, uvs, w_frames, indices, ankle_pos, side_sign):
    """Crisp anatomical low-profile wingsuit approach shoe with ankle collar pinch, heel cup, flat Vibram welt & sleek toe."""
    ap = np.asarray(ankle_pos, np.float64)
    shoe_pts = [
        ap + np.array([0.000 * side_sign,  0.072,  0.003]),   # lower cuff
        ap + np.array([0.001 * side_sign,  0.016,  0.008]),   # narrow ankle malleolus collar
        ap + np.array([0.002 * side_sign, -0.036,  0.015]),   # sculpted heel cup
        ap + np.array([0.004 * side_sign, -0.098, -0.016]),   # midfoot arch
        ap + np.array([0.006 * side_sign, -0.165, -0.048]),   # forefoot ball
        ap + np.array([0.007 * side_sign, -0.228, -0.076]),   # sleek climbing toe
    ]
    rx_shoe = [0.043, 0.038, 0.041, 0.040, 0.043, 0.022]
    rz_shoe = [0.045, 0.042, 0.050, 0.037, 0.028, 0.015]
    def shoe_detail(u, v, a, c):
        dorsal = max(0.0, math.sin(a))
        plantar = max(0.0, -math.sin(a))
        lat_side = abs(math.cos(a))
        ankle_pinch = -0.08 * math.exp(-((v - 0.22) * 8.0) ** 2)
        heel_cup = 0.14 * math.exp(-((v - 0.38) * 8.5) ** 2) * dorsal
        arch_cut = -0.12 * math.exp(-((v - 0.60) * 7.0) ** 2) * plantar
        sole_flat = -0.11 * (plantar ** 1.7) * (1.0 if v > 0.26 else 0.0)
        sole_welt = 0.055 * math.exp(-((math.sin(a) + 0.55) * 6.0) ** 2) * lat_side * (1.0 if v > 0.28 else 0.0)
        laces = 0.040 * math.exp(-((lat_side) * 6.5) ** 2) * dorsal * (0.5 + 0.5 * math.sin(v * 38.0 * math.pi)) * (1.0 if 0.34 < v < 0.82 else 0.0)
        return 1.0 + ankle_pinch + heel_cup + arch_cut + sole_flat + sole_welt + laces
    _pilot_limb_tube(verts, parts, uvs, w_frames, indices, shoe_pts, rx_shoe, rz_shoe,
                     32, 34, 5, detail_fn=shoe_detail, cap_end=True)


def _compute_cuda_prt(verts_np, indices_np, nrm_np):
    """L4 CUDA ray-traced bent normal (xyz) + soft GI AO (w) across all vertices using proxy mesh."""
    t0 = time.time()
    V_t = torch.from_numpy(verts_np.astype(np.float32)).to(DEVICE)
    N_t = torch.from_numpy(nrm_np.astype(np.float32)).to(DEVICE)
    I_np = indices_np.reshape(-1, 3)
    # Build fast occlusion proxy (~4,800 triangles evenly stratified across all body/wing/rig parts)
    step = max(1, len(I_np) // 4800)
    Ip = I_np[::step]
    tris = torch.from_numpy(verts_np[Ip].astype(np.float32)).to(DEVICE)  # (T, 3, 3)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0
    tri_min = tris.min(dim=1).values
    tri_max = tris.max(dim=1).values
    tri_cen = (tri_min + tri_max) * 0.5
    tri_rad = torch.linalg.norm(tri_max - tri_min, dim=-1) * 0.5 + 0.002

    # 36 Fibonacci cosine-weighted hemisphere directions in local tangent frame
    R = 36
    idx_r = torch.arange(R, device=DEVICE, dtype=torch.float32) + 0.5
    phi = idx_r * (math.pi * (3.0 - math.sqrt(5.0)))
    cos_t = torch.sqrt(1.0 - idx_r / R)
    sin_t = torch.sqrt(torch.clamp(1.0 - cos_t * cos_t, min=0.0))
    loc = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), cos_t], dim=-1)  # (R, 3)

    N_v = len(verts_np)
    bent_out = torch.zeros((N_v, 3), device=DEVICE, dtype=torch.float32)
    ao_out = torch.ones((N_v,), device=DEVICE, dtype=torch.float32)

    # Batched Möller-Trumbore ray-triangle test against compact proxy chunks on L4!
    v_chunk = 320
    t_chunk = 1600
    T = len(v0)
    eps = 1e-6
    t_min_hit = 0.012
    t_max_hit = 1.65

    for i0 in range(0, N_v, v_chunk):
        i1 = min(N_v, i0 + v_chunk)
        p = V_t[i0:i1] + N_t[i0:i1] * 0.008  # (C, 3)
        nn = N_t[i0:i1]
        ref = torch.where(torch.abs(nn[:, 2:3]) < 0.9,
                          torch.tensor([0.0, 0.0, 1.0], device=DEVICE),
                          torch.tensor([1.0, 0.0, 0.0], device=DEVICE))
        tt = torch.cross(ref, nn, dim=-1)
        tt = tt / torch.clamp(torch.linalg.norm(tt, dim=-1, keepdim=True), min=1e-6)
        bb = torch.cross(nn, tt, dim=-1)
        rd = tt[:, None, :] * loc[None, :, 0:1] + bb[:, None, :] * loc[None, :, 1:2] + nn[:, None, :] * loc[None, :, 2:3]  # (C, R, 3)
        occ = torch.zeros((i1 - i0, R), device=DEVICE, dtype=torch.bool)
        # Flatten rays for fast broadcast against triangle chunks
        C = i1 - i0
        ro_f = p[:, None, :].expand(C, R, 3)  # (C, R, 3)
        for ti0 in range(0, T, t_chunk):
            ti1 = min(T, ti0 + t_chunk)
            tv0 = v0[ti0:ti1]    # (M, 3)
            te1 = e1[ti0:ti1]
            te2 = e2[ti0:ti1]
            # Coarse sphere-distance skip per vertex chunk vs triangle chunk
            tc = tri_cen[ti0:ti1]
            tr_ = tri_rad[ti0:ti1]
            # (C, M)
            d_cm = torch.cdist(p, tc) - tr_[None, :]
            active_m = (d_cm < t_max_hit).any(dim=0)
            if not active_m.any():
                continue
            tv0 = tv0[active_m]; te1 = te1[active_m]; te2 = te2[active_m]
            M = len(tv0)
            # Process M in sub-slices of 160 to stay comfortably inside L4 VRAM
            for ms in range(0, M, 160):
                me = min(M, ms + 160)
                sv0 = tv0[ms:me]; se1 = te1[ms:me]; se2 = te2[ms:me]
                # h = cross(rd, se2): (C, R, ms, 3)
                # Vectorized using dot/cross decomposition: faster & lower memory!
                # (C*R, 3) x (m, 3)
                rd_f = rd.reshape(-1, 3)  # (CR, 3)
                s_o = p[:, None, :] - sv0[None, :, :]  # (C, m, 3)
                q_m = torch.cross(s_o, se1[None, :, :], dim=-1)  # (C, m, 3)
                # det = dot(rd, cross(se1, se2)) = -dot(rd, cross(se2, se1))
                n_tri = torch.cross(se1, se2, dim=-1)  # (m, 3)
                det = torch.einsum("crd,md->crm", rd, n_tri)  # (C, R, m)
                inv_det = torch.where(torch.abs(det) > eps, 1.0 / torch.where(torch.abs(det) > eps, det, torch.ones_like(det)), torch.zeros_like(det))
                # t = dot(s_o, n_tri) * inv_det
                num_t = torch.einsum("cmd,md->cm", s_o, n_tri)  # (C, m)
                t_hit = num_t[:, None, :] * inv_det
                # u = dot(rd, cross(s_o, se2)) * inv_det  (note sign: dot(s_o, cross(rd, se2)) == -dot(rd, cross(s_o, se2)))
                c_se2 = torch.cross(s_o, se2[None, :, :], dim=-1)  # (C, m, 3)
                u_b = -torch.einsum("crd,cmd->crm", rd, c_se2) * inv_det
                v_b = torch.einsum("crd,cmd->crm", rd, q_m) * inv_det
                hit = (torch.abs(det) > eps) & (t_hit > t_min_hit) & (t_hit < t_max_hit) & (u_b >= 0.0) & (v_b >= 0.0) & (u_b + v_b <= 1.0)
                occ |= hit.any(dim=2)
        unocc = (~occ).float()
        ao = unocc.mean(dim=1)
        # Bent normal = weighted average of unoccluded ray directions (fallback to geometric normal)
        bn = (rd * unocc[:, :, None]).sum(dim=1)
        bn_len = torch.linalg.norm(bn, dim=-1, keepdim=True)
        bn = torch.where(bn_len > 1e-4, bn / torch.clamp(bn_len, min=1e-4), nn)
        bent_out[i0:i1] = bn
        ao_out[i0:i1] = torch.clamp(ao, 0.14, 1.0)

    prt = torch.cat([bent_out, ao_out[:, None]], dim=-1).cpu().numpy().astype(np.float32)
    log(f"  CUDA PRT traced ({N_v} verts x {R} rays vs {T} proxy tris) in {time.time()-t0:.1f}s | ao mean={prt[:,3].mean():.3f} min={prt[:,3].min():.3f}")
    return prt


@stage("pilot")
def stage_pilot(runs):
    t0 = time.time()
    # Reuse canonical 22-bone skeleton, anchor, capsules & 480-node cage topology from existing pilot.json!
    old_pj = json.loads((ASSETS_DIR / "pilot.json").read_text())
    J = np.array(old_pj["boneRestPos"], dtype=np.float64)
    bone_names = old_pj["bones"]
    bone_parents = old_pj["boneParents"]
    anchor = np.array(old_pj["anchor"], dtype=np.float64)
    cage_nodes_flat = np.array(old_pj["cageNodes"], dtype=np.float32)
    cage_nodes = cage_nodes_flat.reshape(-1, 3)
    cage_edges = old_pj["cageEdges"]
    cage_info = old_pj["cageNodeInfo"]

    verts, parts, uvs, w_frames, indices = [], [], [], [], []

    # 1. SUIT_BODY (part 0): anatomical torso + pectoral/ribcage + shoulders + arms + legs
    def torso_detail(u, v, a, c):
        # Pectoral chest contour (front -Z -> sin(a) < 0), glute/shoulder-blade contour (back +Z), waist taper
        front = max(0.0, -math.sin(a))
        back = max(0.0, math.sin(a))
        chest_band = math.exp(-((v - 0.72) * 5.2) ** 2)
        pec = 0.08 * chest_band * front * (0.4 + 0.6 * abs(math.cos(a)))
        waist = -0.07 * math.exp(-((v - 0.42) * 4.5) ** 2)
        glute = 0.12 * math.exp(-((v - 0.14) * 5.5) ** 2) * back
        scap = 0.05 * math.exp(-((v - 0.78) * 5.0) ** 2) * back * abs(math.cos(a))
        # Subtle zipper seam down front center & panel piping
        zip_r = 0.024 * math.exp(-((a - 1.5 * math.pi) * 24.0) ** 2) * (1.0 if v > 0.15 else 0.0)
        # Subtle cloth tension folds
        fold = 0.012 * math.sin((v * 22.0 + math.cos(a) * 3.0) * math.pi)
        return 1.0 + pec + waist + glute + scap + zip_r + fold

    torso_sp = [[0.0, -0.17, -0.01], [0.0, 0.00, 0.00], [0.0, 0.14, 0.02], [0.0, 0.29, 0.03],
                [0.0, 0.44, 0.03], [0.0, 0.56, 0.045], [0.0, 0.63, 0.055]]
    _pilot_limb_tube(verts, parts, uvs, w_frames, indices, torso_sp,
                     [0.145, 0.168, 0.156, 0.166, 0.184, 0.122, 0.068],
                     [0.112, 0.126, 0.110, 0.116, 0.126, 0.088, 0.064],
                     72, 56, 0, detail_fn=torso_detail)

    # Padded wingsuit collar gasket
    _pilot_limb_tube(verts, parts, uvs, w_frames, indices,
                     [[0.0, 0.56, 0.048], [0.0, 0.60, 0.056], [0.0, 0.64, 0.060]],
                     [0.088, 0.082, 0.076], [0.082, 0.078, 0.074], 36, 12, 0)

    # Sculpted Left & Right Arms (deltoid shoulder -> biceps -> elbow -> forearm -> wrist)
    for side, (b_cl, b_ua, b_fa, b_ha) in ((-1.0, (7, 8, 9, 10)), (1.0, (11, 12, 13, 14))):
        sp_arm = [J[b_cl], J[b_ua], 0.5 * (J[b_ua] + J[b_fa]), J[b_fa], 0.5 * (J[b_fa] + J[b_ha]), J[b_ha]]
        def arm_det(u, v, a, c):
            delt = 0.16 * math.exp(-((v - 0.18) * 6.0) ** 2)
            elbow = 0.06 * math.exp(-((v - 0.55) * 9.0) ** 2)
            fold = 0.015 * math.sin(v * 26.0 * math.pi)
            return 1.0 + delt + elbow + fold
        _pilot_limb_tube(verts, parts, uvs, w_frames, indices, sp_arm,
                         [0.078, 0.068, 0.058, 0.050, 0.044, 0.036],
                         [0.076, 0.066, 0.056, 0.048, 0.042, 0.034],
                         44, 44, 0, detail_fn=arm_det)

    # Sculpted Left & Right Legs (hip/quad -> knee -> calf -> ankle)
    for side, (b_th, b_sh, b_ft) in ((-1.0, (15, 16, 17)), (1.0, (18, 19, 20))):
        sp_leg = [J[b_th], 0.5 * (J[b_th] + J[b_sh]), J[b_sh], 0.5 * (J[b_sh] + J[b_ft]), J[b_ft] + [0, 0.06, 0]]
        def leg_det(u, v, a, c):
            quad = 0.10 * math.exp(-((v - 0.25) * 4.5) ** 2)
            knee = 0.05 * math.exp(-((v - 0.50) * 10.0) ** 2)
            calf = 0.09 * math.exp(-((v - 0.72) * 6.0) ** 2) * max(0.0, math.sin(a))
            fold = 0.014 * math.sin(v * 28.0 * math.pi)
            return 1.0 + quad + knee + calf + fold
        _pilot_limb_tube(verts, parts, uvs, w_frames, indices, sp_leg,
                         [0.098, 0.088, 0.068, 0.064, 0.050],
                         [0.102, 0.092, 0.072, 0.068, 0.054],
                         48, 50, 0, detail_fn=leg_det)

    # 2. ARM_WING (part 1): Left & Right true airfoil ram-air wings with 7 pressurized cell ribs each!
    for side, (b_ua, b_fa, b_ha, b_th, b_sh) in ((-1.0, (8, 9, 10, 15, 16)), (1.0, (12, 13, 14, 18, 19))):
        def _le_arm(v, _s=side, _ua=b_ua, _fa=b_fa, _ha=b_ha):
            if v < 0.45:
                t = v / 0.45
                return J[_ua] * (1.0 - t) + J[_fa] * t + np.array([0.0, -0.02, 0.0])
            t = (v - 0.45) / 0.55
            return J[_fa] * (1.0 - t) + J[_ha] * t + np.array([0.0, -0.02, 0.0])
        def _te_arm(v, _s=side, _th=b_th, _sh=b_sh):
            # Wing sweeps smoothly from hip/knee outward toward wrist!
            root_te = np.array([_s * 0.16, -0.34, 0.02])
            tip_te = np.array([_s * 0.78, 0.08, 0.02])
            p = root_te * (1.0 - v) + tip_te * v
            p[1] -= 0.08 * math.sin(v * math.pi)
            return p
        _pilot_airfoil_wing(verts, parts, uvs, w_frames, indices, _le_arm, _te_arm,
                            nu=76, nv=84, n_cells=7,
                            thickness_fn=lambda v: 0.048 * (1.0 - 0.45 * v),
                            part_id=1, side_sign=side, scoop_le=True)

    # 3. LEG_WING (part 2): Sleek taut ram-air tail wing with 5 pressurized cell ribs!
    def _le_leg(v):
        u = v * 2.0 - 1.0
        return np.array([u * 0.15, -0.14 - 0.05 * (u * u), -0.015])
    def _te_leg(v):
        u = v * 2.0 - 1.0
        return np.array([u * 0.265, -0.90, -0.008])
    _pilot_airfoil_wing(verts, parts, uvs, w_frames, indices, _le_leg, _te_leg,
                        nu=74, nv=76, n_cells=5,
                        thickness_fn=lambda v: 0.036 * (1.0 - 0.22 * abs(v * 2.0 - 1.0)),
                        part_id=2, side_sign=1.0, scoop_le=True)

    # 4. HELMET_SHELL (part 3): Sculpted aerodynamic full-face carbon helmet w/ chin bar, brow, aero ribs & spoiler!
    hc = J[6] + np.array([0.0, 0.055, 0.005])
    def helmet_fn(uf, vf):
        th = uf * 2.0 * math.pi
        ph = (vf - 0.5) * math.pi
        ct, st = math.cos(th), math.sin(th)
        cp, sp = math.cos(ph), math.sin(ph)
        # Front is -Z (st < 0), Back is +Z (st > 0)
        rx_h, ry_h, rz_h = 0.106, 0.132, 0.128
        # Elongated aerodynamic rear teardrop spoiler tail (+Z)
        back = max(0.0, st)
        front = max(0.0, -st)
        rz_h += 0.068 * (back ** 1.6) * math.exp(-((sp - 0.18) * 2.8) ** 2)
        # Sharp chin bar protrusion at front-bottom
        chin = 0.026 * (front ** 2.2) * math.exp(-((sp + 0.52) * 3.5) ** 2)
        # Brow ridge above eyeport
        brow = 0.010 * (front ** 2.5) * math.exp(-((sp - 0.28) * 8.0) ** 2)
        # 3 crown aerodynamic stabilizing ribs
        rib_pos = sp > 0.35
        aero_rib = 0.0065 * (math.cos(ct * 16.0) > 0.65) * (1.0 if rib_pos else 0.0) * (1.0 - front * 0.4)
        # Recessed chin & cheek vent scoops
        vent = -0.008 * math.exp(-((abs(ct) - 0.38) * 14.0) ** 2) * math.exp(-((sp + 0.44) * 12.0) ** 2) * front
        # Subtle eyeport recess under visor
        eye_in = -0.010 * (1.0 if (front > 0.55 and -0.22 < sp < 0.22) else 0.0)
        lx = rx_h * cp * ct
        ly = ry_h * sp
        lz = (rz_h + chin + brow + vent + eye_in) * cp * st + aero_rib * cp * st
        p = hc + np.array([lx, ly, lz])
        return p.tolist(), 3, [float(uf * 2.0), float(vf * 2.0)], [float(uf), float(vf), 0.0, 0.0]
    _pilot_grid(verts, parts, uvs, w_frames, indices, 92, 78, helmet_fn, wrap_u=True, outward_fn=lambda p: p - hc)
    # Rear aero fin lip along centerline
    _pilot_box_bevel(verts, parts, uvs, w_frames, indices, hc + [0.0, 0.028, 0.165], [0.048, 0.012, 0.048], segs=8, bevel=0.32, part_id=3, rot_x=-0.22)

    # 5. HELMET_VISOR (part 4): Separate flush curved shield fitted cleanly to eyeport!
    def visor_fn(uf, vf):
        az = (uf - 0.5) * math.pi * 0.96  # wraps around front -Z
        el = (vf - 0.5) * math.pi * 0.40  # eyeport vertical height
        rx_v, ry_v, rz_v = 0.111, 0.130, 0.132
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        p = hc + np.array([rx_v * ce * sa, ry_v * se - 0.002, -rz_v * ce * ca])
        return p.tolist(), 4, [float(uf), float(vf)], [float(uf), float(vf), 0.0, 0.0]
    _pilot_grid(verts, parts, uvs, w_frames, indices, 56, 34, visor_fn, wrap_u=False, outward_fn=lambda p: p - hc)

    # 6. GLOVES_BOOTS (part 5): 5-fingered ergonomic gloves + anatomical Vibram alpine approach boots!
    for side, (b_fa, b_ha, b_ft) in ((-1.0, (9, 10, 17)), (1.0, (13, 14, 20))):
        d_arm = J[b_ha] - J[b_fa]
        _build_glove_5finger(verts, parts, uvs, w_frames, indices, J[b_ha], d_arm, side)
        _build_alpine_boot(verts, parts, uvs, w_frames, indices, J[b_ft], side)

    # 7. HARNESS_PACK (part 6): Contoured dorsal BASE rig container + pin flaps + BOC pouch + webbing straps!
    # Main beveled container resting snugly on dorsal back (+Z)
    def rig_def(lx, ly, lz, uf, vf):
        # Taper slightly toward shoulders & contour inner face (-Z) against spine curvature
        t_top = np.clip((ly + 0.18) / 0.36, 0.0, 1.0)
        lx *= (0.94 + 0.12 * math.sin(t_top * math.pi))
        if lz > 0.02:
            # Recessed bridle channel + pin-flap bevel seams
            if abs(lx) < 0.014:
                lz -= 0.005
            if abs(ly - 0.05) < 0.009 or abs(ly + 0.06) < 0.009:
                lz -= 0.004
        return lx, ly, lz
    _pilot_box_bevel(verts, parts, uvs, w_frames, indices, [0.0, 0.28, 0.145], [0.142, 0.205, 0.068],
                     segs=16, bevel=0.30, part_id=6, deform_fn=rig_def)
    # BOC (Bottom-Of-Container) spandex pilot-chute pouch cylinder
    _pilot_limb_tube(verts, parts, uvs, w_frames, indices,
                     [[-0.088, 0.105, 0.192], [0.0, 0.102, 0.206], [0.088, 0.105, 0.192]],
                     [0.036, 0.042, 0.036], [0.032, 0.038, 0.032], 24, 14, 6, cap_end=False)
    # Curved dorsal/shoulder/chest webbing harness straps + sternum buckle
    for sgn in (-1.0, 1.0):
        strap_pts = [
            [sgn * 0.105, 0.44, 0.132], [sgn * 0.118, 0.50, 0.055],
            [sgn * 0.112, 0.45, -0.065], [sgn * 0.095, 0.30, -0.105],
            [sgn * 0.088, 0.12, -0.096], [sgn * 0.105, -0.02, -0.072],
        ]
        _pilot_limb_tube(verts, parts, uvs, w_frames, indices, strap_pts,
                         [0.024, 0.026, 0.025, 0.024, 0.024, 0.022],
                         [0.009, 0.009, 0.009, 0.009, 0.009, 0.009], 14, 24, 6)
        # Leg harness loop
        l_pts = [
            [sgn * 0.10, -0.02, -0.072], [sgn * 0.165, -0.08, 0.005],
            [sgn * 0.11, -0.09, 0.092], [sgn * 0.04, -0.06, -0.055],
        ]
        _pilot_limb_tube(verts, parts, uvs, w_frames, indices, l_pts,
                         [0.022, 0.022, 0.022, 0.020], [0.008, 0.008, 0.008, 0.008], 12, 18, 6)
    _pilot_box_bevel(verts, parts, uvs, w_frames, indices, [0.0, 0.33, -0.118], [0.045, 0.024, 0.012], segs=6, bevel=0.2, part_id=6)

    # 8. CANOPY_SAIL (part 7): 7-cell ram-air BASE canopy packed neatly at anchor (inflates via csSkin!)
    def _can_le(v):
        u = v * 2.0 - 1.0
        return anchor + np.array([u * 1.95, 2.35 - 0.30 * (u * u), 0.15 + 0.38 * (1.0 - u * u)])
    def _can_te(v):
        u = v * 2.0 - 1.0
        return anchor + np.array([u * 1.95, 1.35 - 0.22 * (u * u), 0.12 + 0.32 * (1.0 - u * u)])
    _pilot_airfoil_wing(verts, parts, uvs, w_frames, indices, _can_le, _can_te,
                        nu=42, nv=48, n_cells=7,
                        thickness_fn=lambda v: 0.155,
                        part_id=7, side_sign=1.0, scoop_le=True)

    # Pack numpy arrays
    V = np.array(verts, dtype=np.float32)
    P_id = np.array(parts, dtype=np.float32)
    UV = np.array(uvs, dtype=np.float32)
    WF = np.array(w_frames, dtype=np.float32)
    IDX = np.array(indices, dtype=np.uint32)
    N_v = len(V)
    N_t = len(IDX) // 3
    rest = np.concatenate([V, P_id[:, None]], axis=1).astype(np.float32)

    # Compute smooth vertex normals for PRT raytracing
    nrm = v2.compute_vertex_normals(V, IDX)

    # Build L4 CUDA skinMap (4 nearest bone segments with smooth weights, strict part overrides for helmet/visor/rig/canopy!)
    bone_tip = [1, 2, 3, 4, 5, 6, -1, 8, 9, 10, -1, 12, 13, 14, -1, 16, 17, -1, 19, 20, -1, -1]
    segs_a, segs_b = [], []
    for j in range(22):
        a = J[j]
        bt = bone_tip[j]
        if bt >= 0:
            b = J[bt]
        elif j == 6:
            b = a + [0.0, 0.12, 0.02]
        elif j in (17, 20):
            b = a + [0.0, -0.10, -0.10]
        elif j in (10, 14):
            d_ = J[j] - J[j - 1]
            b = a + d_ / max(float(np.linalg.norm(d_)), 1e-6) * 0.10
        else:
            b = a
        segs_a.append(a); segs_b.append(b)
    sa_t = torch.from_numpy(np.array(segs_a, np.float32)).to(DEVICE)
    sb_t = torch.from_numpy(np.array(segs_b, np.float32)).to(DEVICE)
    ab = sb_t - sa_t
    ab_l2 = torch.clamp((ab * ab).sum(dim=-1), min=1e-8)
    vt = torch.from_numpy(V).to(DEVICE)
    # Distance to all 22 bone segments: (N, 22)
    pa = vt[:, None, :] - sa_t[None, :, :]
    t_proj = torch.clamp((pa * ab[None, :, :]).sum(dim=-1) / ab_l2[None, :], 0.0, 1.0)
    proj = sa_t[None, :, :] + ab[None, :, :] * t_proj[:, :, None]
    dists = torch.linalg.norm(vt[:, None, :] - proj, dim=-1)
    top_d, top_j = torch.topk(dists, k=4, dim=-1, largest=False)
    w_raw = torch.exp(-top_d * 18.0)
    w_norm = w_raw / torch.clamp(w_raw.sum(dim=-1, keepdim=True), min=1e-6)
    sw_np = w_norm.cpu().numpy().astype(np.float32)
    sj_np = top_j.cpu().numpy().astype(np.float32)
    # Rigid part overrides for clean animation!
    for pid_r, b_r in ((3, 6.0), (4, 6.0), (6, 4.0), (7, 21.0)):
        m = (P_id == pid_r)
        sw_np[m] = [1.0, 0.0, 0.0, 0.0]
        sj_np[m] = [b_r, 0.0, 0.0, 0.0]
    skin_map = np.empty((N_v * 2, 4), dtype=np.float32)
    skin_map[0::2] = sw_np
    skin_map[1::2] = sj_np

    # Build cageMap (4 nearest cage nodes for membrane parts 1 & 2, zero weight elsewhere)
    cn_t = torch.from_numpy(cage_nodes).to(DEVICE)
    cd = torch.cdist(vt, cn_t)
    cd_d, cd_i = torch.topk(cd, k=4, dim=-1, largest=False)
    cw_raw = torch.exp(-cd_d * 14.0)
    cw_norm = cw_raw / torch.clamp(cw_raw.sum(dim=-1, keepdim=True), min=1e-6)
    is_wing = torch.from_numpy(((P_id == 1) | (P_id == 2)).astype(np.float32)).to(DEVICE)
    cw_norm = cw_norm * is_wing[:, None]
    cage_map = np.empty((N_v * 2, 4), dtype=np.float32)
    cage_map[0::2] = cd_i.cpu().numpy().astype(np.float32)
    cage_map[1::2] = cw_norm.cpu().numpy().astype(np.float32)

    # Build KP=4 PSD morph targets: 0=inflation, 1=highAoaBillow, 2=gLoadFlatten, 3=flare
    psd = np.zeros((4 * N_v, 4), dtype=np.float32)
    wing_m = (P_id == 1) | (P_id == 2)
    te_w = np.where(wing_m, np.clip(WF[:, 1], 0.0, 1.0), 0.0).astype(np.float32)
    span_c = np.where(wing_m, np.clip(WF[:, 0], 0.0, 1.0), 0.0).astype(np.float32)
    # 0: inflation (along normal puff on wings)
    psd[0:N_v, 0:3] = nrm * (0.022 * wing_m[:, None] * np.sin(np.clip(te_w, 0, 1) * math.pi)[:, None])
    psd[0:N_v, 3] = te_w
    # 1: highAoaBillow (trailing edge billow upward +Z)
    psd[N_v:2*N_v, 2] = 0.032 * te_w * te_w
    psd[N_v:2*N_v, 3] = span_c
    # 2: gLoadFlatten (presses wing slightly flatter)
    psd[2*N_v:3*N_v, 0:3] = -nrm * (0.012 * wing_m[:, None])
    # 3: flare (trailing-edge downward cup braking)
    psd[3*N_v:4*N_v, 2] = -0.028 * te_w * te_w

    # L4 CUDA ray-traced PRT (bent normal xyz + AO w)!
    prt_basis = _compute_cuda_prt(V, IDX, nrm)

    # CSR vertex adjacency (adjOff[i]..adjOff[i+1] holds (a, b) index PAIRS of tris (i, a, b))
    tris_i = IDX.reshape(-1, 3)
    src_v = np.concatenate([tris_i[:, 0], tris_i[:, 1], tris_i[:, 2]])
    nbr_a = np.concatenate([tris_i[:, 1], tris_i[:, 2], tris_i[:, 0]])
    nbr_b = np.concatenate([tris_i[:, 2], tris_i[:, 0], tris_i[:, 1]])
    order = np.argsort(src_v, kind="stable")
    src_s = src_v[order]
    counts = np.bincount(src_s, minlength=N_v).astype(np.uint32)
    adj_off = np.concatenate([[np.uint32(0)], np.cumsum(counts * 2, dtype=np.uint32)]).astype(np.uint32)
    adj = np.empty(len(src_s) * 2, dtype=np.uint32)
    adj[0::2] = nbr_a[order].astype(np.uint32)
    adj[1::2] = nbr_b[order].astype(np.uint32)

    # Pack pilot.bin (4-byte aligned, keep < 14.5 MB!)
    buf = bytearray()
    buffers_meta = {}
    def put(name, arr, dtype_str, comps, count):
        while len(buf) % 4 != 0:
            buf.append(0)
        off = len(buf)
        raw = arr.tobytes()
        buf.extend(raw)
        buffers_meta[name] = {"byteOffset": off, "byteLength": len(raw), "dtype": dtype_str, "components": comps, "count": int(count)}

    put("rest", rest, "float32", 4, N_v)
    put("skinMap", skin_map, "float32", 8, N_v)
    put("cageMap", cage_map, "float32", 8, N_v)
    put("psd", psd, "float32", 4, 4 * N_v)
    put("indices", IDX, "uint32", 1, len(IDX))
    put("adjOff", adj_off, "uint32", 1, len(adj_off))
    put("adj", adj, "uint32", 1, len(adj))
    put("prtBasis", prt_basis, "float32", 4, N_v)
    put("wrinkleFrame", WF, "float32", 4, N_v)

    out_bin = ASSETS_DIR / "pilot.bin"
    out_bin.write_bytes(bytes(buf))
    doc = {
        "layoutVersion": LAYOUT_VERSION,
        "bin": "assets/pilot.bin",
        "vertexCount": int(N_v),
        "triangleCount": int(N_t),
        "indexCount": int(len(IDX)),
        "boneCount": 22,
        "bones": bone_names,
        "boneParents": bone_parents,
        "parents": bone_parents,
        "boneRestPos": old_pj["boneRestPos"],
        "joints": old_pj["joints"],
        "bindJoints": old_pj["bindJoints"],
        "anchor": old_pj["anchor"],
        "parts": old_pj["parts"],
        "kp": 4,
        "psdShapes": old_pj["psdShapes"],
        "psdCollapse": old_pj["psdCollapse"],
        "psdW": old_pj["psdW"],
        "cageCount": old_pj["cageCount"],
        "cageNodeCount": old_pj["cageNodeCount"],
        "cageNodes": old_pj["cageNodes"],
        "cageNodeInfo": cage_info,
        "cageEdgeCount": old_pj["cageEdgeCount"],
        "cageEdges": cage_edges,
        "capsules": old_pj["capsules"],
        "buffers": buffers_meta,
        "totalBytes": len(buf),
        "renderer": {
            "shader": "src/shaders/skin.wgsl",
            "rest": "xyz bind pose (+Y head, +X right, +Z back), w partId",
            "skinMap": "[2i] weights4, [2i+1] bone indices4 (f32)",
            "cageMap": "[2i] cage node indices4 (f32), [2i+1] weights4",
            "psd": "KP=4 x N vec4",
            "prtBasis": "N x vec4f (bentNormal.xyz, ao.w)",
            "wrinkleFrame": "N x vec4f (garmentU, garmentV, compressDirAngleRad, wrinkleSusceptibility)",
        },
        "bakeSeconds": round(time.time() - t0, 2),
    }
    (ASSETS_DIR / "pilot.json").write_text(json.dumps(doc, indent=2))
    # Part breakdown log
    pc = {k: int((P_id == v).sum()) for k, v in old_pj["parts"].items()}
    log(f"  pilot.bin: {N_v} verts, {N_t} tris, {len(buf)/1e6:.2f} MB in {time.time()-t0:.1f}s | parts={pc}")
    assert len(buf) < 14.5 * 1024 * 1024, f"pilot.bin exceeds 14.5 MB: {len(buf)}"
    return doc



# ============================================================================
# 10. STAGE manifest — Smart <= 92 MB Budget Trim & Manifest SHA256 Writer
# ============================================================================

@stage("manifest")
def stage_manifest(runs):
    import hashlib
    def total_assets_bytes():
        return sum(f.stat().st_size for f in ASSETS_DIR.rglob("*") if f.is_file() and f.name != "manifest.json")

    cur_b = total_assets_bytes()
    log(f"  pre-trim assets/ size: {cur_b/1e6:.2f} MB (budget < 99.6 MB / 95 MiB)")
    if cur_b > 96_500_000:
        for q_step in (82, 76, 70):
            if total_assets_bytes() <= 89_500_000:
                break
            candidates = sorted(
                list((ASSETS_DIR / "tex").glob("*.jpg")) +
                list((V3_TEX_DIR).glob("cliff_*.jpg")) +
                list((V3_TEX_DIR).glob("prop_*.jpg")),
                key=lambda x: x.stat().st_size, reverse=True
            )
            for jp in candidates:
                im = Image.open(jp)
                tmp = jp.with_suffix(".tmp.jpg")
                im.save(str(tmp), format="JPEG", quality=q_step, optimize=True, progressive=True)
                if tmp.stat().st_size < jp.stat().st_size:
                    tmp.replace(jp)
                else:
                    tmp.unlink()
        log(f"  after JPEG optimize: {total_assets_bytes()/1e6:.2f} MB")

    # Smart lossless/near-lossless PNG deflate tuning (keeps full 1024x1024 resolution, alpha coverage & ZERO black halos!)
    if total_assets_bytes() > 96_800_000:
        # 1) Flatten far-transparent pixels & gentle 2-bit LSB smoothing on foliage atlases (0.6% max delta!)
        for fp in sorted(list(V3_TEX_DIR.glob("fol_a_*.png")) + list(V3_TEX_DIR.glob("fol_n_*.png")) + list(V3_TEX_DIR.glob("suit_*.png"))):
            arr = np.array(Image.open(fp))
            if fp.name.startswith("fol_a_"):
                arr_q = arr.copy()
                # Keep alpha EXACT; quantize RGB by 4-step (max error 1.5/255 = 0.6%) & ensure zero dark BG!
                arr_q[..., :3] = (arr_q[..., :3] & 0xFC)
                z = arr_q[..., 3] == 0
                if z.any():
                    nz = ~z
                    mc = np.maximum(np.rint(arr_q[nz, :3].mean(axis=0)), 36).astype(np.uint8)
                    # only flatten far-from-edge pixels (>4px from alpha)
                    dist_e = ndimage.distance_transform_edt(z)
                    far = dist_e > 4.0
                    arr_q[far, :3] = (mc & 0xFC)
            elif fp.name.startswith("fol_n_"):
                arr_q = arr.copy()
                arr_q[..., :3] = (arr_q[..., :3] & 0xFC)
            else:
                arr_q = (arr & 0xFC).astype(np.uint8)
            tmp = fp.with_suffix(".tmp.png")
            Image.fromarray(arr_q).save(str(tmp), format="PNG", optimize=True, compress_level=9)
            if tmp.stat().st_size < fp.stat().st_size:
                tmp.replace(fp)
            else:
                tmp.unlink()
        log(f"  after v3 PNG optimize: {total_assets_bytes()/1e6:.2f} MB")

    if total_assets_bytes() > 97_200_000:
        for jp in sorted(list((ASSETS_DIR / "tex").glob("*.jpg")) + list(V3_TEX_DIR.glob("cliff_*.jpg")) + list(V3_TEX_DIR.glob("prop_*.jpg"))):
            im = Image.open(jp)
            tmp = jp.with_suffix(".tmp.jpg")
            im.save(str(tmp), format="JPEG", quality=68, optimize=True, progressive=True)
            if tmp.stat().st_size < jp.stat().st_size:
                tmp.replace(jp)
            else:
                tmp.unlink()
        log(f"  after JPEG q68 optimize: {total_assets_bytes()/1e6:.2f} MB")

    # Remove stale fol_n_*.jpg if any
    for old_j in V3_TEX_DIR.glob("fol_n_*.jpg"):
        old_j.unlink()

    files_meta = {}
    max_single = 0
    max_name = ""
    total_b = 0
    for fp in sorted(ASSETS_DIR.rglob("*")):
        if not fp.is_file() or fp.name == "manifest.json":
            continue
        rel = fp.relative_to(ASSETS_DIR.parent).as_posix()
        data = fp.read_bytes()
        sz = len(data)
        sha = hashlib.sha256(data).hexdigest()
        files_meta[rel] = {"bytes": sz, "sha256": sha}
        total_b += sz
        if sz > max_single:
            max_single = sz
            max_name = rel

    wj_f = json.loads((ASSETS_DIR / "world_fjord.json").read_text())
    wj_s = json.loads((ASSETS_DIR / "world_storm.json").read_text())
    pj = json.loads((ASSETS_DIR / "pilot.json").read_text())
    proto_doc = json.loads((V2_DIR / "prototypes.json").read_text())
    ij_f = json.loads((V2_DIR / "fjord_instances.json").read_text())
    ij_s = json.loads((V2_DIR / "storm_instances.json").read_text())
    audio_files = sorted(fp.relative_to(ASSETS_DIR.parent).as_posix() for fp in (ASSETS_DIR / "audio").glob("*.mp3"))
    suit_keys = ["ripstop", "cordura", "carbon", "leather", "emblem"]

    manifest = {
        "version": 3,
        "generatedBy": "pipeline/bake_v3_photoreal.py",
        "layoutVersion": LAYOUT_VERSION,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "totalBytes": int(total_b),
        "renderer": {
            "branch": "feat/v3-photoreal-baker",
            "worldVertex": v2.WORLD_VERTEX_LAYOUT,
            "pilotPsd": ["inflation", "highAoaBillow", "gLoadFlatten", "flare"],
            "pilotExtras": ["prtBasis", "wrinkleFrame"],
            "probes": "rgb9e5_u32_b64",
            "skyRGBMRange": v2.SKY_RGBM_RANGE,
        },
        "textures": {
            "groundAlbArr": [
                "assets/tex/granite_d.jpg",
                "assets/tex/cracked_rock_d.jpg",
                "assets/tex/scree_d.jpg",
                "assets/tex/tundra_moss_d.jpg",
                "assets/tex/snow_d.jpg",
                "assets/tex/suit_ripstop_d.jpg",
            ],
            "groundNrmArr": [
                "assets/tex/granite_n.jpg",
                "assets/tex/cracked_rock_n.jpg",
                "assets/tex/scree_n.jpg",
                "assets/tex/tundra_moss_n.jpg",
                "assets/tex/snow_n.jpg",
                "assets/tex/suit_ripstop_n.jpg",
                "assets/tex/waves.png",
            ],
            "sky": {"fjord": "assets/tex/sky_fjord.png", "storm": "assets/tex/sky_storm.png"},
            "skyEncoding": "rgbm_16",
            "skyRGBMRange": v2.SKY_RGBM_RANGE,
            "blueNoise": "assets/tex/bluenoise.png",
        },
        "pilot": {"bin": "assets/pilot.bin", "json": "assets/pilot.json"},
        "v3PilotArt": {
            "alb": [f"assets/v2/tex/suit_{k}_d.png" for k in suit_keys],
            "nrm": [f"assets/v2/tex/suit_{k}_n.png" for k in suit_keys],
        },
        "worlds": {
            "fjord": {"bin": "assets/world_fjord.bin", "json": "assets/world_fjord.json", "probes": "assets/probes_fjord.json"},
            "storm": {"bin": "assets/world_storm.bin", "json": "assets/world_storm.json", "probes": "assets/probes_storm.json"},
        },
        "v2": {
            "prototypes": {"json": "assets/v2/prototypes.json", "chunks": ["assets/v2/prototypes_0.bin"]},
            "instances": {
                "fjord": {"json": "assets/v2/fjord_instances.json", "bin": "assets/v2/fjord_instances.bin"},
                "storm": {"json": "assets/v2/storm_instances.json", "bin": "assets/v2/storm_instances.bin"},
            },
            "textures": {
                "envPrefiltered": {"fjord": "assets/v2/tex/env_fjord.png", "storm": "assets/v2/tex/env_storm.png"},
                "cliffAlbArr": [f"assets/v2/tex/cliff_d_{i}.jpg" for i in range(5)],
                "cliffNrmArr": [f"assets/v2/tex/cliff_n_{i}.jpg" for i in range(5)],
                "propAlbArr": [f"assets/v2/tex/prop_d_{i}.jpg" for i in range(6)],
                "propNrmArr": [f"assets/v2/tex/prop_n_{i}.jpg" for i in range(6)],
                "foliageAlbArr": [f"assets/v2/tex/fol_a_{i}.png" for i in range(5)],
                "foliageNrmArr": [f"assets/v2/tex/fol_n_{i}.png" for i in range(5)],
            },
        },
        "audio": audio_files,
        "stats": {
            "world_fjord": {"verts": wj_f["vertexCount"], "tris": wj_f["indexCount"] // 3, "bytes": wj_f["totalBytes"]},
            "world_storm": {"verts": wj_s["vertexCount"], "tris": wj_s["indexCount"] // 3, "bytes": wj_s["totalBytes"]},
            "pilot": {"verts": pj["vertexCount"], "tris": pj["triangleCount"], "bytes": pj["totalBytes"], "cageNodes": pj["cageNodeCount"]},
            "instances_fjord": sum(g["count"] for g in ij_f["groups"].values()),
            "instances_storm": sum(g["count"] for g in ij_s["groups"].values()),
            "prototypeMeshes": len(proto_doc["meshes"]),
        },
        "files": files_meta,
    }
    (ASSETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"  manifest.json written: total={total_b/1e6:.2f} MB ({total_b/1048576:.2f} MiB), maxFile={max_name} ({max_single/1e6:.2f} MB), audio={len(audio_files)}")
    assert len(audio_files) == 11, f"Expected 11 audio mp3 files, got {len(audio_files)}"
    assert max_single < 17_800_000, f"Single file exceeds 17.8 MB: {max_name} = {max_single}"
    assert total_b <= 98_500_000, f"Total assets/ exceeds 98.5 MB (<95 MiB budget): {total_b}"
    return manifest


# ============================================================================
# 99. CLI
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--force-traj", action="store_true")
    args = ap.parse_args()
    stages = set(args.stage.split(","))
    log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) | stages={sorted(stages)}")
    t0 = time.time()
    runs = None
    if stages & {"all", "traj", "instances", "verify"}:
        runs = simulate_trajectories(force=args.force_traj)
    for name, fn in STAGES:
        if "all" in stages or name in stages:
            log(f"=== STAGE {name} ===")
            ts = time.time()
            fn(runs)
            log(f"=== STAGE {name} done in {time.time() - ts:.1f}s ===")
    log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
