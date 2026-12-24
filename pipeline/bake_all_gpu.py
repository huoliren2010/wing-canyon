#!/usr/bin/env python3
"""
Wing Canyon (风峡翼装) — NVIDIA L4 CUDA Ray-Traced Asset Baker
Generates:
  - assets/world_fjord.bin + world_fjord.json
  - assets/world_storm.bin + world_storm.json
  - assets/probes_fjord.json + probes_storm.json (2,550 6-dir RGB9E5 light probes)
  - assets/pilot.bin + pilot.json (~19,200 verts, 22 bones, KP=24 PSD, CUDA PRT, CSR adj, 480-node cloth cage)
  - assets/tex/* (6x 1024x1024 PBR albedo+normal, 2x 2048x1024 RGBM HDR skies, 1024x1024 JONSWAP waves, 64x64 blue noise)
  - assets/manifest.json (updated/finalized)
"""

import base64
import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
TEX_DIR = ASSETS_DIR / "tex"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
TEX_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True

RUN_CONFIGS = {
    "fjord": {
        "id": "fjord",
        "title": "Low-Sun Fjord",
        "sunAzDeg": 236.0,
        "sunElDeg": 8.2,
        "sunE": [14.6, 9.7, 5.5],
        "cloudDeck": {"zBase": 1950.0, "zTop": 2150.0, "density": 0.08},
    },
    "storm": {
        "id": "storm",
        "title": "Cloud-Break Gorge",
        "sunAzDeg": 214.0,
        "sunElDeg": 13.8,
        "sunE": [12.4, 10.8, 8.9],
        "cloudDeck": {"zBase": 610.0, "zTop": 705.0, "density": 0.88},
    },
}

WATERFALLS = [
    {"s": 1120.0, "side": -1, "uOffset": -58.0, "zTop": 1290.0, "zBot": 995.0, "radius": 18.0},
    {"s": 2580.0, "side": 1, "uOffset": 76.0, "zTop": 760.0, "zBot": 15.0, "radius": 24.0},
]
ARCH = {"s": 1920.0, "zOffsetAboveFloor": 46.0, "spanHalfU": 25.0, "crownZThickness": 13.0, "alongHalfS": 16.0}

PILOT_BONES = [
    "root", "pelvis", "spine_01", "spine_02", "chest", "neck", "head",
    "clavicle_l", "upperarm_l", "forearm_l", "hand_l",
    "clavicle_r", "upperarm_r", "forearm_r", "hand_r",
    "thigh_l", "shin_l", "foot_l",
    "thigh_r", "shin_r", "foot_r",
    "canopy_riser",
]

PILOT_PARTS = {
    "SUIT_BODY": 0,
    "ARM_WING": 1,
    "LEG_WING": 2,
    "HELMET_SHELL": 3,
    "HELMET_VISOR": 4,
    "GLOVES_BOOTS": 5,
    "HARNESS_PACK": 6,
    "CANOPY_SAIL": 7,
}


# ============================================================================
# 1. Exact PyTorch CUDA Port of src/track_path.js
# ============================================================================

def smoothstep_t(e0, e1, x):
    t = torch.clamp((x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-6 else 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def h21_t(px, py):
    # Use float64 internally to match JS IEEE-754 double modulo identically
    px64 = px.to(torch.float64)
    py64 = py.to(torch.float64)
    qx = torch.remainder(px64 * 0.1031, 1.0)
    qy = torch.remainder(py64 * 0.1030, 1.0)
    d = qx * (qy + 33.33) + qy * (qx + 33.33)
    r = torch.remainder((qx + d) * (qy + d), 1.0)
    return r.to(px.dtype)


def vn2_t(x, y):
    ix = torch.floor(x)
    iy = torch.floor(y)
    fx = x - ix
    fy = y - iy
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    a = h21_t(ix, iy)
    b = h21_t(ix + 1.0, iy)
    c = h21_t(ix, iy + 1.0)
    d = h21_t(ix + 1.0, iy + 1.0)
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


def fb2_t(x, y):
    s = torch.zeros_like(x)
    a = 0.5
    px, py = x, y
    for _ in range(4):
        s = s + a * vn2_t(px, py)
        nx = px * 2.02 + 17.1
        ny = py * 2.02 + 11.7
        px, py = nx, ny
        a *= 0.5
    return s


def spine_x_t(s):
    return (
        165.0 * torch.sin(s * 0.00145)
        + 82.0 * torch.sin(s * 0.0037 - 0.65)
        + 34.0 * torch.sin(s * 0.0081 + 1.2)
    )


def spine_dx_ds_t(s):
    return (
        165.0 * 0.00145 * torch.cos(s * 0.00145)
        + 82.0 * 0.0037 * torch.cos(s * 0.0037 - 0.65)
        + 34.0 * 0.0081 * torch.cos(s * 0.0081 + 1.2)
    )


def spine_x_scalar(s: float) -> float:
    return (
        165.0 * math.sin(s * 0.00145)
        + 82.0 * math.sin(s * 0.0037 - 0.65)
        + 34.0 * math.sin(s * 0.0081 + 1.2)
    )


SEA_STACKS = [
    (spine_x_scalar(3320.0) - 74.0, 3320.0, 28.0, 92.0),
    (spine_x_scalar(3580.0) + 92.0, 3580.0, 35.0, 118.0),
    (spine_x_scalar(3860.0) - 115.0, 3860.0, 44.0, 134.0),
    (spine_x_scalar(4060.0) + 68.0, 4060.0, 22.0, 64.0),
]


def ideal_flight_z_t(s):
    t = torch.clamp(s / 4150.0, 0.0, 1.05)
    denom = 1.0 - math.exp(-4.5)
    drop = 1370.0 * (0.86 * t + 0.14 * (1.0 - torch.exp(-t * 4.5)) / denom)
    undulate = 22.0 * torch.sin(s * 0.0029 + 0.4) - 16.0 * smoothstep_t(1700.0, 1920.0, s) * (
        1.0 - smoothstep_t(1920.0, 2180.0, s)
    )
    return torch.clamp(1465.0 - drop + undulate, min=78.0)


def canyon_floor_z_t(s):
    z_id = ideal_flight_z_t(s)
    clearance = 32.0 + (68.0 - 32.0) * (0.5 + 0.5 * torch.sin(s * 0.0043 - 0.8)) - 14.0 * torch.exp(
        -((s - 1920.0) / 140.0) ** 2
    )
    sea_drop = 260.0 * smoothstep_t(2250.0, 2750.0, s)
    return torch.clamp(z_id - clearance - sea_drop, min=0.0)


def canyon_half_width_t(s):
    base = 52.0 + (78.0 - 52.0) * (0.5 + 0.5 * torch.cos(s * 0.0031))
    slot = -21.0 * torch.exp(-((s - 980.0) / 190.0) ** 2) - 24.0 * torch.exp(-((s - 1920.0) / 160.0) ** 2)
    fjord_open = 240.0 * smoothstep_t(2700.0, 3700.0, s)
    return torch.clamp(base + slot + fjord_open, min=26.0)


def spine_at_t(s):
    cs = torch.clamp(s, -80.0, 4600.0)
    x = spine_x_t(cs)
    dx = spine_dx_ds_t(cs)
    inv_l = torch.rsqrt(dx * dx + 1.0)
    tx = dx * inv_l
    ty = inv_l
    rx = ty
    ry = -tx
    z_floor = canyon_floor_z_t(cs)
    hw = canyon_half_width_t(cs)
    fade = 1.0 - 0.55 * smoothstep_t(3400.0, 4400.0, cs)
    wall_h_left = (340.0 + (520.0 - 340.0) * vn2_t(cs * 0.002, torch.full_like(cs, 1.7))) * fade
    wall_h_right = (360.0 + (540.0 - 360.0) * vn2_t(cs * 0.002, torch.full_like(cs, 8.3))) * fade
    return {
        "s": cs, "x": x, "y": cs, "tx": tx, "ty": ty, "rx": rx, "ry": ry,
        "zFloor": z_floor, "halfWidth": hw, "wallHLeft": wall_h_left, "wallHRight": wall_h_right,
    }


def project_su_t(x, y):
    s = torch.clamp(y, -60.0, 4550.0)
    for _ in range(2):
        sx = spine_x_t(s)
        dx = spine_dx_ds_t(s)
        ds = ((x - sx) * dx + (y - s)) / (dx * dx + 1.0)
        s = torch.clamp(s + ds, -60.0, 4550.0)
    sp = spine_at_t(s)
    u = (x - sp["x"]) * sp["rx"] + (y - sp["y"]) * sp["ry"]
    return s, u, sp


def raw_terrain_t(x, y):
    s, u, sp = project_su_t(x, y)
    au = torch.abs(u)
    hw = sp["halfWidth"]
    wall_h = torch.where(u < 0.0, sp["wallHLeft"], sp["wallHRight"])
    norm_u = au / hw
    talus = torch.where(sp["zFloor"] > 0.5, 14.0 * torch.pow(torch.clamp(norm_u, 0.0, 1.15), 2.2), torch.zeros_like(u))
    wall_t = torch.clamp((au - hw * 0.82) / (hw * 0.95), 0.0, 2.4)
    steep = wall_h * (smoothstep_t(0.0, 1.05, wall_t) * 0.82 + 0.18 * torch.clamp(wall_t, max=2.0))
    strata = (fb2_t(s * 0.014, u * 0.022) - 0.48) * (12.0 + 34.0 * smoothstep_t(0.2, 1.1, wall_t))
    gullies = (vn2_t(s * 0.055 + 3.1, u * 0.04) - 0.5) * 9.5 * smoothstep_t(0.15, 0.9, wall_t)
    z = sp["zFloor"] + talus + steep + strata + gullies

    sea_mask = sp["zFloor"] <= 0.5
    if torch.any(sea_mask):
        for kx, ky, kr, kh in SEA_STACKS:
            d = torch.hypot(x - kx, y - ky)
            m = sea_mask & (d < kr * 1.45)
            if torch.any(m):
                st = kh * smoothstep_t(kr * 1.35, kr * 0.28, d) * (0.82 + 0.32 * fb2_t(x * 0.05, y * 0.05))
                z = torch.where(m, torch.maximum(z, st), z)

    z = torch.where((sp["zFloor"] <= 0.05) & (z < 0.05), torch.zeros_like(z), z)

    wall_factor = smoothstep_t(0.18, 0.85, wall_t)
    wetness = torch.zeros_like(z)
    for wf in WATERFALLS:
        dw = torch.hypot(s - wf["s"], u - wf["uOffset"])
        wetness = torch.maximum(wetness, smoothstep_t(wf["radius"] * 2.2, wf["radius"] * 0.5, dw))

    # Launch cliff platform override
    launch_mask = (s < 18.0) & (au < 28.0)
    plat = 1463.2 - torch.clamp(s, min=0.0) * 0.12
    z = torch.where(launch_mask, plat, z)
    wall_factor = torch.where(launch_mask, torch.zeros_like(wall_factor), wall_factor)
    wetness = torch.where(launch_mask, torch.zeros_like(wetness), wetness)

    # matId: 0 granite cliff, 1 scree/talus, 2 alpine tundra/moss, 3 snow patch, 4 fjord sea
    mat_id = torch.full_like(z, 2.0)
    mat_id = torch.where(talus > 4.0, torch.full_like(z, 1.0), mat_id)
    mat_id = torch.where((z > 1180.0) & (wall_factor < 0.32), torch.full_like(z, 3.0), mat_id)
    mat_id = torch.where(wall_factor > 0.45, torch.zeros_like(z), mat_id)
    mat_id = torch.where((z <= 0.02) & (sp["zFloor"] <= 0.02), torch.full_like(z, 4.0), mat_id)
    mat_id = torch.where(launch_mask, torch.zeros_like(z), mat_id)

    return z, s, u, wall_factor, mat_id, wetness


def terrain_height_and_normal_t(x, y):
    e = 0.85
    z, s, u, wf, mat_id, wetness = raw_terrain_t(x, y)
    zx = raw_terrain_t(x + e, y)[0] - raw_terrain_t(x - e, y)[0]
    zy = raw_terrain_t(x, y + e)[0] - raw_terrain_t(x, y - e)[0]
    inv = torch.rsqrt(zx * zx + zy * zy + (2.0 * e) ** 2)
    nx = -zx * inv
    ny = -zy * inv
    nz = (2.0 * e) * inv
    is_sea = (mat_id == 4.0) & (z <= 0.01)
    z = torch.where(is_sea, torch.zeros_like(z), z)
    nx = torch.where(is_sea, torch.zeros_like(nx), nx)
    ny = torch.where(is_sea, torch.zeros_like(ny), ny)
    nz = torch.where(is_sea, torch.ones_like(nz), nz)
    return z, nx, ny, nz, s, u, mat_id, wetness


def arch_sdf_t(x, y, z):
    far = torch.abs(y - ARCH["s"]) > 65.0
    out = torch.full_like(x, 999.0)
    if torch.all(far):
        return out
    idx = ~far
    xi, yi, zi = x[idx], y[idx], z[idx]
    s, u, sp = project_su_t(xi, yi)
    ds = torch.abs(s - ARCH["s"]) - ARCH["alongHalfS"]
    span = ARCH["spanHalfU"] + 14.0
    arch_curve_z = sp["zFloor"] + ARCH["zOffsetAboveFloor"] - 0.018 * u * u
    dz = torch.abs(zi - arch_curve_z) - ARCH["crownZThickness"] * (
        0.75 + 0.35 * torch.clamp((torch.abs(u) / span) ** 2, 0.0, 1.5)
    )
    du = torch.abs(u) - (sp["halfWidth"] + 25.0)
    box_d = torch.maximum(torch.maximum(ds, dz), du)
    out[idx] = box_d
    return out


# ============================================================================
# 2. Physically-Based Rayleigh + Mie + Nordic Cloud Sky Evaluator (CUDA)
# ============================================================================

def get_sun_dir(run_id: str):
    cfg = RUN_CONFIGS[run_id]
    az = math.radians(cfg["sunAzDeg"])
    el = math.radians(cfg["sunElDeg"])
    return torch.tensor([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)], dtype=torch.float32, device=DEVICE)


def eval_sky_cuda(dirs: torch.Tensor, run_id: str):
    """
    dirs: (..., 3) unit vectors (Z-up)
    Returns linear HDR sky radiance (..., 3) matching fjord sunset / storm cloud-break.
    """
    cfg = RUN_CONFIGS[run_id]
    sun_dir = get_sun_dir(run_id)
    sun_e = torch.tensor(cfg["sunE"], dtype=torch.float32, device=DEVICE)

    dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    z_up = torch.clamp(dz, 0.0, 1.0)
    cos_t = torch.clamp(dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2], -1.0, 1.0)

    # Optical air mass (Kasten-Young approx)
    m_air = 1.0 / (z_up + 0.11 * torch.pow(z_up + 0.025, 0.65) + 0.03)
    rayleigh_phase = 0.75 * (1.0 + cos_t * cos_t)

    # Henyey-Greenstein Mie forward scatter (broad golden halo + tight solar aureole)
    g1, g2 = 0.76, 0.96
    mie1 = (1.0 - g1 * g1) / (4.0 * math.pi * torch.pow(1.0 + g1 * g1 - 2.0 * g1 * cos_t, 1.5) + 1e-4)
    mie2 = (1.0 - g2 * g2) / (4.0 * math.pi * torch.pow(1.0 + g2 * g2 - 2.0 * g2 * cos_t, 1.5) + 1e-4)

    if run_id == "fjord":
        zenith_col = torch.tensor([0.11, 0.24, 0.56], device=DEVICE)
        horiz_col = torch.tensor([1.45, 0.72, 0.34], device=DEVICE)
        anti_horiz = torch.tensor([0.38, 0.42, 0.58], device=DEVICE)
        sun_tint = torch.tensor([1.35, 0.74, 0.36], device=DEVICE)
        cloud_cover = 0.26
    else:
        zenith_col = torch.tensor([0.15, 0.21, 0.30], device=DEVICE)
        horiz_col = torch.tensor([0.82, 0.78, 0.72], device=DEVICE)
        anti_horiz = torch.tensor([0.24, 0.29, 0.36], device=DEVICE)
        sun_tint = torch.tensor([1.15, 0.96, 0.78], device=DEVICE)
        cloud_cover = 0.68

    horiz_blend = torch.pow(1.0 - z_up, 2.8)
    sun_az_mix = torch.clamp(cos_t * 0.5 + 0.5, 0.0, 1.0)
    h_col = anti_horiz + (horiz_col - anti_horiz) * torch.pow(sun_az_mix, 1.4).unsqueeze(-1)
    base_sky = zenith_col * (0.45 + 0.55 * rayleigh_phase.unsqueeze(-1)) * (1.0 - horiz_blend.unsqueeze(-1)) + h_col * horiz_blend.unsqueeze(-1)

    # Atmospheric scattering glow + crisp solar disc
    mie_glow = sun_tint * (0.28 * mie1 + 0.045 * mie2).unsqueeze(-1) * torch.clamp(m_air * 0.14, 0.25, 1.8).unsqueeze(-1)
    sun_disc = sun_e * 0.85 * smoothstep_t(0.99945, 0.99988, cos_t).unsqueeze(-1)

    rad = base_sky + mie_glow + sun_disc

    # Procedural high-altitude clouds projected onto dome
    cloud_uv_scale = 1.0 / (z_up + 0.16)
    cx = dx * cloud_uv_scale * 1.4 + 2.3
    cy = dy * cloud_uv_scale * 1.4 - 1.1
    c_n1 = fb2_t(cx * 1.1, cy * 1.1)
    c_n2 = fb2_t(cx * 3.1 + 4.2, cy * 3.1 - 2.7)
    c_raw = c_n1 * 0.72 + c_n2 * 0.28
    c_dens = smoothstep_t(1.0 - cloud_cover - 0.18, 1.0 - cloud_cover + 0.22, c_raw) * smoothstep_t(0.015, 0.22, z_up)

    # Cloud silver lining near sun + warm under-lighting in fjord sunset
    cloud_lit = (0.22 + 0.78 * torch.pow(sun_az_mix, 2.2) + 1.4 * mie1 * 0.25).unsqueeze(-1) * (sun_tint * 0.9 + 0.25)
    cloud_dark = torch.tensor([0.14, 0.16, 0.22], device=DEVICE) if run_id == "storm" else torch.tensor([0.32, 0.24, 0.26], device=DEVICE)
    cloud_col = cloud_dark + (cloud_lit - cloud_dark) * torch.clamp(1.15 - c_dens.unsqueeze(-1) * 0.65, 0.15, 1.0)
    rad = rad * (1.0 - c_dens.unsqueeze(-1) * 0.82) + cloud_col * (c_dens.unsqueeze(-1) * 0.82)

    # Ground hemisphere reflection (below horizon)
    below = dz < 0.0
    if torch.any(below):
        ground_col = torch.tensor([0.07, 0.08, 0.10], device=DEVICE) if run_id == "storm" else torch.tensor([0.11, 0.09, 0.08], device=DEVICE)
        g_blend = smoothstep_t(0.0, -0.18, dz).unsqueeze(-1)
        rad = torch.where(below.unsqueeze(-1), rad * (1.0 - g_blend) + ground_col * g_blend, rad)

    return torch.clamp(rad, 0.0, 15.8)


# ============================================================================
# 3. CUDA Heightfield Acceleration Grid & Multi-Ray Tracer
# ============================================================================

class CudaCanyonRayTracer:
    def __init__(self, run_id: str, grid_w=1536, grid_h=2048):
        self.run_id = run_id
        self.cfg = RUN_CONFIGS[run_id]
        self.sun_dir = get_sun_dir(run_id)
        self.sun_e = torch.tensor(self.cfg["sunE"], dtype=torch.float32, device=DEVICE)

        # World bounding domain covering canyon + outer walls
        self.x_min, self.x_max = -1100.0, 1300.0
        self.y_min, self.y_max = -350.0, 4650.0
        self.gw, self.gh = grid_w, grid_h
        self.dx = (self.x_max - self.x_min) / (grid_w - 1)
        self.dy = (self.y_max - self.y_min) / (grid_h - 1)

        xs = torch.linspace(self.x_min, self.x_max, grid_w, device=DEVICE)
        ys = torch.linspace(self.y_min, self.y_max, grid_h, device=DEVICE)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        # Evaluate terrain in strips to keep peak VRAM modest
        z_map = torch.empty((grid_h, grid_w), dtype=torch.float32, device=DEVICE)
        mat_map = torch.empty((grid_h, grid_w), dtype=torch.float32, device=DEVICE)
        nx_map = torch.empty((grid_h, grid_w), dtype=torch.float32, device=DEVICE)
        ny_map = torch.empty((grid_h, grid_w), dtype=torch.float32, device=DEVICE)
        nz_map = torch.empty((grid_h, grid_w), dtype=torch.float32, device=DEVICE)

        strip = 128
        for y0 in range(0, grid_h, strip):
            y1 = min(grid_h, y0 + strip)
            z, nx, ny, nz, _, _, mat_id, _ = terrain_height_and_normal_t(xx[y0:y1].reshape(-1), yy[y0:y1].reshape(-1))
            z_map[y0:y1] = z.view(y1 - y0, grid_w)
            mat_map[y0:y1] = mat_id.view(y1 - y0, grid_w)
            nx_map[y0:y1] = nx.view(y1 - y0, grid_w)
            ny_map[y0:y1] = ny.view(y1 - y0, grid_w)
            nz_map[y0:y1] = nz.view(y1 - y0, grid_w)

        self.z_map = z_map
        self.mat_map = mat_map
        self.nx_map = nx_map
        self.ny_map = ny_map
        self.nz_map = nz_map

        # Precompute direct sun visibility on the heightfield for fast 1-bounce GI!
        self.sun_vis_map = self._bake_heightfield_sun_vis(xx, yy)

        # Material base albedos for 1-bounce granite/scree/moss/snow/sea bounce
        self.mat_albedo = torch.tensor(
            [
                [0.34, 0.31, 0.28],  # 0 granite cliff (warm Nordic gneiss)
                [0.27, 0.26, 0.25],  # 1 scree / talus
                [0.17, 0.22, 0.13],  # 2 alpine tundra / moss
                [0.76, 0.80, 0.86],  # 3 alpine snow
                [0.04, 0.08, 0.11],  # 4 fjord sea
            ],
            dtype=torch.float32,
            device=DEVICE,
        )

    def sample_field(self, field, x, y):
        u = (x - self.x_min) / self.dx
        v = (y - self.y_min) / self.dy
        u = torch.clamp(u, 0.0, self.gw - 1.001)
        v = torch.clamp(v, 0.0, self.gh - 1.001)
        ix = u.long()
        iy = v.long()
        fx = u - ix.float()
        fy = v - iy.float()
        f00 = field[iy, ix]
        f10 = field[iy, ix + 1]
        f01 = field[iy + 1, ix]
        f11 = field[iy + 1, ix + 1]
        return (f00 * (1.0 - fx) + f10 * fx) * (1.0 - fy) + (f01 * (1.0 - fx) + f11 * fx) * fy

    def _bake_heightfield_sun_vis(self, xx, yy):
        # March along sunDir from each heightfield cell (fast exponential step schedule)
        vis_map = torch.ones_like(self.z_map)
        sx, sy, sz = self.sun_dir[0].item(), self.sun_dir[1].item(), self.sun_dir[2].item()
        steps = [4.0, 10.0, 20.0, 36.0, 58.0, 88.0, 130.0, 185.0, 255.0, 345.0, 460.0, 610.0, 800.0, 1040.0, 1350.0, 1750.0]
        strip = 256
        for y0 in range(0, self.gh, strip):
            y1 = min(self.gh, y0 + strip)
            px = xx[y0:y1].reshape(-1)
            py = yy[y0:y1].reshape(-1)
            pz = self.z_map[y0:y1].reshape(-1) + 1.2
            occ = torch.zeros_like(px, dtype=torch.bool)
            for t in steps:
                qx = px + sx * t
                qy = py + sy * t
                qz = pz + sz * t
                in_b = (qx >= self.x_min) & (qx <= self.x_max) & (qy >= self.y_min) & (qy <= self.y_max)
                hz = self.sample_field(self.z_map, qx, qy)
                hit = in_b & (qz < hz)
                occ = occ | hit
            vis_map[y0:y1] = (~occ).float().view(y1 - y0, self.gw)
        return vis_map

    def trace_sun_vis(self, pos: torch.Tensor, nrm: torch.Tensor, n_taps=5):
        """Soft penumbra solar visibility against canyon heightfield + granite arch SDF."""
        n = pos.shape[0]
        # Build orthonormal basis around sun_dir
        sd = self.sun_dir
        up = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)
        t1 = torch.cross(up, sd, dim=0)
        t1 = t1 / torch.norm(t1)
        t2 = torch.cross(sd, t1, dim=0)

        # 5-tap solar disc offsets (0.35 deg angular radius for soft canyon rim penumbra)
        rad = 0.0065
        tap_offsets = [(0.0, 0.0), (rad, 0.0), (-rad, 0.0), (0.0, rad), (0.0, -rad)][:n_taps]
        # Dense near steps + long canyon horizon reach up to 2200m
        ts = torch.tensor(
            [1.5, 3.5, 7.0, 12.0, 19.0, 29.0, 42.0, 60.0, 84.0, 115.0, 155.0, 205.0, 270.0,
             350.0, 450.0, 580.0, 740.0, 940.0, 1180.0, 1480.0, 1820.0, 2200.0],
            device=DEVICE,
        )

        vis_accum = torch.zeros(n, dtype=torch.float32, device=DEVICE)
        ox = pos[:, 0] + nrm[:, 0] * 0.65
        oy = pos[:, 1] + nrm[:, 1] * 0.65
        oz = pos[:, 2] + nrm[:, 2] * 0.65

        for du, dv in tap_offsets:
            d = sd + t1 * du + t2 * dv
            d = d / torch.norm(d)
            dx, dy, dz = d[0], d[1], d[2]
            hit = torch.zeros(n, dtype=torch.bool, device=DEVICE)
            for t_val in ts:
                qx = ox + dx * t_val
                qy = oy + dy * t_val
                qz = oz + dz * t_val
                in_b = (qx >= self.x_min) & (qx <= self.x_max) & (qy >= self.y_min) & (qy <= self.y_max)
                hz = self.sample_field(self.z_map, qx, qy)
                h_terr = in_b & (qz < hz - 0.15)
                # Arch shadow check only where y is near arch
                near_arch = torch.abs(qy - ARCH["s"]) < 55.0
                if torch.any(near_arch & (~hit)):
                    m = near_arch & (~hit)
                    ad = arch_sdf_t(qx[m], qy[m], qz[m])
                    h_arch = ad < 0.0
                    hit[m] = hit[m] | h_arch
                hit = hit | h_terr
            vis_accum += (~hit).float()

        return vis_accum / float(len(tap_offsets))

    def trace_rays_radiance(self, origins: torch.Tensor, dirs: torch.Tensor):
        """
        origins: (M, 3), dirs: (M, 3) unit vectors.
        Marches each ray against canyon heightfield + granite arch SDF.
        Escaped rays evaluate physical sky; hit rays compute 1-bounce sunlit granite + sky bounce!
        Returns radiance: (M, 3)
        """
        m = origins.shape[0]
        hit = torch.zeros(m, dtype=torch.bool, device=DEVICE)
        hit_pos = torch.zeros_like(origins)
        hit_arch = torch.zeros(m, dtype=torch.bool, device=DEVICE)

        ts = [2.0, 5.0, 10.0, 18.0, 30.0, 48.0, 74.0, 110.0, 160.0, 225.0, 310.0, 420.0, 560.0]
        ox, oy, oz = origins[:, 0], origins[:, 1], origins[:, 2]
        dx, dy, dz = dirs[:, 0], dirs[:, 1], dirs[:, 2]

        prev_t = 0.0
        for t in ts:
            active = ~hit
            if not torch.any(active):
                break
            qx = ox + dx * t
            qy = oy + dy * t
            qz = oz + dz * t
            in_b = (qx >= self.x_min) & (qx <= self.x_max) & (qy >= self.y_min) & (qy <= self.y_max)
            hz = self.sample_field(self.z_map, qx, qy)
            h_terr = active & in_b & (qz < hz)
            if torch.any(h_terr):
                # Refine intersection linearly
                t_mid = 0.5 * (prev_t + t)
                hit_pos[h_terr, 0] = ox[h_terr] + dx[h_terr] * t_mid
                hit_pos[h_terr, 1] = oy[h_terr] + dy[h_terr] * t_mid
                hit_pos[h_terr, 2] = torch.maximum(oz[h_terr] + dz[h_terr] * t_mid, hz[h_terr])
                hit = hit | h_terr

            near_arch = (~hit) & (torch.abs(qy - ARCH["s"]) < 50.0)
            if torch.any(near_arch):
                ad = arch_sdf_t(qx[near_arch], qy[near_arch], qz[near_arch])
                ha = ad < 0.0
                if torch.any(ha):
                    idx_a = torch.nonzero(near_arch, as_tuple=False).squeeze(-1)[ha]
                    hit_pos[idx_a, 0] = qx[idx_a]
                    hit_pos[idx_a, 1] = qy[idx_a]
                    hit_pos[idx_a, 2] = qz[idx_a]
                    hit[idx_a] = True
                    hit_arch[idx_a] = True
            prev_t = t

        rad = eval_sky_cuda(dirs, self.run_id)

        if torch.any(hit):
            hx = hit_pos[hit, 0]
            hy = hit_pos[hit, 1]
            # Lookup hit surface material, normal, and direct sun visibility
            hm = torch.clamp(torch.round(self.sample_field(self.mat_map, hx, hy)).long(), 0, 4)
            hnx = self.sample_field(self.nx_map, hx, hy)
            hny = self.sample_field(self.ny_map, hx, hy)
            hnz = self.sample_field(self.nz_map, hx, hy)
            hvis = self.sample_field(self.sun_vis_map, hx, hy)

            # Arch hits are granite (mat 0) facing slightly downward/sideways
            ha_sub = hit_arch[hit]
            hm = torch.where(ha_sub, torch.zeros_like(hm), hm)
            albedo = self.mat_albedo[hm]

            ndotl = torch.clamp(hnx * self.sun_dir[0] + hny * self.sun_dir[1] + hnz * self.sun_dir[2], 0.0, 1.0)
            # Direct sunlit granite bounce (warm canyon rock reflection!) + subtle sky ambient bounce
            sky_amb = torch.tensor([0.24, 0.30, 0.42], device=DEVICE) if self.run_id == "fjord" else torch.tensor([0.22, 0.25, 0.30], device=DEVICE)
            direct_bounce = (albedo / math.pi) * self.sun_e * (ndotl * hvis).unsqueeze(-1) * 1.15
            amb_bounce = albedo * sky_amb * (0.35 + 0.45 * torch.clamp(hnz, 0.0, 1.0)).unsqueeze(-1)
            rad[hit] = direct_bounce + amb_bounce

        return rad

    def bake_vertex_gi_and_sun(self, pos: torch.Tensor, nrm: torch.Tensor, n_rays=48, batch_verts=4096):
        """Trace hemisphere sky + 1-bounce warm granite GI + soft sun shadow for every world vertex."""
        nv = pos.shape[0]
        sun_vis = torch.empty(nv, dtype=torch.float32, device=DEVICE)
        gi = torch.empty((nv, 3), dtype=torch.float32, device=DEVICE)

        # Cosine-weighted Fibonacci hemisphere samples in local tangent space (+Z = normal)
        idx = torch.arange(n_rays, dtype=torch.float32, device=DEVICE) + 0.5
        r_disk = torch.sqrt(idx / float(n_rays))
        phi = idx * (2.0 * math.pi / ((1.0 + math.sqrt(5.0)) * 0.5))
        lx = r_disk * torch.cos(phi)
        ly = r_disk * torch.sin(phi)
        lz = torch.sqrt(torch.clamp(1.0 - r_disk * r_disk, min=1e-4))
        local_dirs = torch.stack([lx, ly, lz], dim=-1)  # (R, 3)

        for i0 in range(0, nv, batch_verts):
            i1 = min(nv, i0 + batch_verts)
            p = pos[i0:i1]
            n = nrm[i0:i1]
            b = i1 - i0

            sun_vis[i0:i1] = self.trace_sun_vis(p, n, n_taps=5)

            # Orthonormal tangent frame per vertex
            ref = torch.where(
                (torch.abs(n[:, 2]) < 0.95).unsqueeze(-1),
                torch.tensor([0.0, 0.0, 1.0], device=DEVICE).expand_as(n),
                torch.tensor([1.0, 0.0, 0.0], device=DEVICE).expand_as(n),
            )
            t1 = torch.cross(ref, n, dim=-1)
            t1 = t1 / torch.clamp(torch.norm(t1, dim=-1, keepdim=True), min=1e-6)
            t2 = torch.cross(n, t1, dim=-1)

            # Rotate hemisphere rays into world space: (B, R, 3)
            w_dirs = (
                t1.unsqueeze(1) * local_dirs[None, :, 0:1]
                + t2.unsqueeze(1) * local_dirs[None, :, 1:2]
                + n.unsqueeze(1) * local_dirs[None, :, 2:3]
            )
            w_orig = (p + n * 0.55).unsqueeze(1).expand(b, n_rays, 3)

            rad = self.trace_rays_radiance(w_orig.reshape(-1, 3), w_dirs.reshape(-1, 3))
            # Cosine-weighted hemisphere integral divided by pi = mean(rad)
            gi[i0:i1] = rad.view(b, n_rays, 3).mean(dim=1)

        return gi, sun_vis

    def bake_probes(self, n_slices=425, ds=10.0, u_vals=(-45.0, 0.0, 45.0), h_vals=(4.0, 36.0), n_rays=160):
        """
        Bake 425 * 3 * 2 = 2,550 6-directional light probes on CUDA!
        Cardinal directions order: [+X, -X, +Y, -Y, +Z, -Z]
        """
        s_grid = torch.arange(n_slices, dtype=torch.float32, device=DEVICE) * ds
        u_grid = torch.tensor(u_vals, dtype=torch.float32, device=DEVICE)
        h_grid = torch.tensor(h_vals, dtype=torch.float32, device=DEVICE)

        ss, uu, hh = torch.meshgrid(s_grid, u_grid, h_grid, indexing="ij")
        ss_f = ss.reshape(-1)
        uu_f = uu.reshape(-1)
        hh_f = hh.reshape(-1)

        sp = spine_at_t(ss_f)
        px = sp["x"] + sp["rx"] * uu_f
        py = sp["y"] + sp["ry"] * uu_f
        tz, _, _, _, _, _ = raw_terrain_t(px, py)
        # Keep probe cleanly in open air above canyon floor/slope
        pz = torch.maximum(tz, sp["zFloor"]) + hh_f
        origins = torch.stack([px, py, pz], dim=-1)  # (2550, 3)

        # Fibonacci sphere ray directions (R, 3)
        idx = torch.arange(n_rays, dtype=torch.float32, device=DEVICE) + 0.5
        z_r = 1.0 - 2.0 * idx / float(n_rays)
        rad_xy = torch.sqrt(torch.clamp(1.0 - z_r * z_r, min=0.0))
        phi = idx * (2.0 * math.pi / ((1.0 + math.sqrt(5.0)) * 0.5))
        sphere_dirs = torch.stack([rad_xy * torch.cos(phi), rad_xy * torch.sin(phi), z_r], dim=-1)

        # 6 cardinal basis weights (R, 6): [+X, -X, +Y, -Y, +Z, -Z]
        axes = torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=torch.float32,
            device=DEVICE,
        )
        dots = torch.clamp(sphere_dirs @ axes.T, min=0.0)
        weights = dots * dots
        weights = weights / torch.clamp(weights.sum(dim=0, keepdim=True), min=1e-6)  # (R, 6)

        n_probes = origins.shape[0]
        probe_rgb = torch.empty((n_probes, 6, 3), dtype=torch.float32, device=DEVICE)
        batch = 512
        for i0 in range(0, n_probes, batch):
            i1 = min(n_probes, i0 + batch)
            b = i1 - i0
            orig_b = origins[i0:i1].unsqueeze(1).expand(b, n_rays, 3).reshape(-1, 3)
            dirs_b = sphere_dirs.unsqueeze(0).expand(b, n_rays, 3).reshape(-1, 3)
            rad = self.trace_rays_radiance(orig_b, dirs_b).view(b, n_rays, 3)
            # Weighted projection onto 6 cardinal lobes: (B, 6, 3)
            probe_rgb[i0:i1] = torch.einsum("brc,rd->bdc", rad, weights)

        return probe_rgb.cpu().numpy()


def encode_rgb9e5_u32(rgb_np: np.ndarray) -> np.ndarray:
    """
    Exact OpenGL/WebGPU RGB9E5 encoder matching low-sun light.js decoder:
      scale = 2 ** ((v >>> 27) - 24)
      r = (v & 511) * scale
      g = ((v >>> 9) & 511) * scale
      b = ((v >>> 18) & 511) * scale
    """
    flat = np.clip(rgb_np.reshape(-1, 3).astype(np.float64), 0.0, 65408.0)
    max_c = flat.max(axis=1)
    u32 = np.zeros(flat.shape[0], dtype=np.uint32)
    nonzero = max_c >= (2.0 ** -24)
    if np.any(nonzero):
        mc = max_c[nonzero]
        exp_s = np.clip(np.floor(np.log2(mc)).astype(np.int32) + 16, 0, 31)
        scale = np.ldexp(np.ones_like(mc), exp_s - 24)
        max_q = np.rint(mc / scale)
        bump = (max_q >= 512.0) & (exp_s < 31)
        exp_s = np.where(bump, exp_s + 1, exp_s)
        scale = np.ldexp(np.ones_like(mc), exp_s - 24)
        r = np.clip(np.rint(flat[nonzero, 0] / scale), 0, 511).astype(np.uint32)
        g = np.clip(np.rint(flat[nonzero, 1] / scale), 0, 511).astype(np.uint32)
        b = np.clip(np.rint(flat[nonzero, 2] / scale), 0, 511).astype(np.uint32)
        u32[nonzero] = (exp_s.astype(np.uint32) << 27) | (b << 18) | (g << 9) | r
    return u32


# ============================================================================
# 4. World Mesh Builder (Corridor + Granite Arch + Fjord Sea + Morton Far Mountains)
# ============================================================================

def morton2d(x: int, y: int) -> int:
    def part1by1(n):
        n &= 0x0000FFFF
        n = (n | (n << 8)) & 0x00FF00FF
        n = (n | (n << 4)) & 0x0F0F0F0F
        n = (n | (n << 2)) & 0x33333333
        n = (n | (n << 1)) & 0x55555555
        return n
    return part1by1(x) | (part1by1(y) << 1)


def build_world_geometry(run_id: str, tracer: CudaCanyonRayTracer):
    t0 = time.time()
    all_verts = []
    all_indices = []
    chunks = []
    sections = {}
    vert_offset = 0
    idx_offset = 0

    def add_section(name, kind, verts_np, indices_np, chunk_list):
        nonlocal vert_offset, idx_offset
        nv = verts_np.shape[0]
        ni = indices_np.shape[0]
        all_verts.append(verts_np.astype(np.float32))
        all_indices.append((indices_np + vert_offset).astype(np.uint32))
        sections[name] = {
            "baseVertex": int(vert_offset),
            "vertexCount": int(nv),
            "firstIndex": int(idx_offset),
            "indexCount": int(ni),
        }
        for c in chunk_list:
            c["firstIndex"] += int(idx_offset)
            chunks.append(c)
        vert_offset += nv
        idx_offset += ni

    # --- A. High-Resolution Canyon Corridor Mesh (rows=425, cols=81, s=-40..4200, u up to +-520m) ---
    rows, cols = 425, 81
    s_vals = torch.linspace(-40.0, 4200.0, rows, device=DEVICE)
    t_u = torch.linspace(-1.0, 1.0, cols, device=DEVICE)
    # Non-uniform u spacing: dense near gorge walls & rim, wide outer slopes up to +-520m
    sp_row = spine_at_t(s_vals)
    hw_row = sp_row["halfWidth"]  # (425,)
    abs_t = torch.abs(t_u)
    sign_t = torch.sign(t_u)
    # Inner 50% of columns cover ~1.5*hw (gorge floor + steep vertical cliff walls); outer 50% reach +-520m
    inner_span = torch.clamp(hw_row.unsqueeze(1) * 1.65, max=380.0)
    outer_max = torch.maximum(torch.full_like(inner_span, 520.0), hw_row.unsqueeze(1) * 2.15)
    u_inner = sign_t.unsqueeze(0) * (abs_t.unsqueeze(0) / 0.55) * inner_span
    outer_frac = torch.clamp((abs_t.unsqueeze(0) - 0.55) / 0.45, 0.0, 1.0)
    u_outer = sign_t.unsqueeze(0) * (inner_span + (outer_max - inner_span) * (outer_frac ** 1.45))
    u_grid = torch.where(abs_t.unsqueeze(0) <= 0.55, u_inner, u_outer)  # (425, 81)

    x_grid = sp_row["x"].unsqueeze(1) + sp_row["rx"].unsqueeze(1) * u_grid
    y_grid = sp_row["y"].unsqueeze(1) + sp_row["ry"].unsqueeze(1) * u_grid

    xf, yf = x_grid.reshape(-1), y_grid.reshape(-1)
    zf, nxf, nyf, nzf, sf, uf, matf, wetf = terrain_height_and_normal_t(xf, yf)
    pos_c = torch.stack([xf, yf, zf], dim=-1)
    nrm_c = torch.stack([nxf, nyf, nzf], dim=-1)
    gi_c, sun_c = tracer.bake_vertex_gi_and_sun(pos_c, nrm_c, n_rays=48)

    verts_c = torch.stack(
        [xf, yf, zf, nxf, nyf, nzf, sf, uf, matf, wetf, gi_c[:, 0], gi_c[:, 1], gi_c[:, 2], sun_c],
        dim=-1,
    ).cpu().numpy()

    # Build corridor indices grouped into 16-row spatial culling chunks (~160m each)
    r_idx = np.arange(rows - 1, dtype=np.uint32)
    c_idx = np.arange(cols - 1, dtype=np.uint32)
    corr_indices_parts = []
    corr_chunks = []
    local_idx_cursor = 0
    band_rows = 16
    for r0 in range(0, rows - 1, band_rows):
        r1 = min(rows - 1, r0 + band_rows)
        rr, cc = np.meshgrid(np.arange(r0, r1, dtype=np.uint32), c_idx, indexing="ij")
        v00 = rr * cols + cc
        v10 = (rr + 1) * cols + cc
        v01 = v00 + 1
        v11 = v10 + 1
        tris = np.stack([v00, v01, v10, v01, v11, v10], axis=-1).reshape(-1)
        corr_indices_parts.append(tris)

        sub_v = verts_c[r0 * cols : (r1 + 1) * cols, :3]
        bmin = sub_v.min(axis=0).tolist()
        bmax = sub_v.max(axis=0).tolist()
        center = [0.5 * (bmin[k] + bmax[k]) for k in range(3)]
        radius = float(np.linalg.norm(sub_v - np.array(center), axis=1).max())
        corr_chunks.append({
            "id": f"corridor_{r0 // band_rows:02d}",
            "kind": "terrain",
            "firstIndex": int(local_idx_cursor),
            "indexCount": int(tris.size),
            "morton": int(morton2d(0, r0 // band_rows)),
            "min": bmin,
            "max": bmax,
            "center": center,
            "radius": radius,
        })
        local_idx_cursor += int(tris.size)

    add_section("terrain", "terrain", verts_c, np.concatenate(corr_indices_parts), corr_chunks)

    # --- B. Natural Granite Arch Mesh at s = 1920 m ---
    sp_arch = spine_at_t(torch.tensor([ARCH["s"]], device=DEVICE))
    ax0, ay0 = sp_arch["x"][0].item(), sp_arch["y"][0].item()
    arx, ary = sp_arch["rx"][0].item(), sp_arch["ry"][0].item()
    atx, aty = sp_arch["tx"][0].item(), sp_arch["ty"][0].item()
    az_floor = sp_arch["zFloor"][0].item()
    ahw = sp_arch["halfWidth"][0].item()

    nu_arch, np_arch = 49, 32
    u_arch_lin = np.linspace(-(ahw + 26.0), ahw + 26.0, nu_arch, dtype=np.float32)
    theta_lin = np.linspace(0.0, 2.0 * math.pi, np_arch, endpoint=False, dtype=np.float32)
    uu_a, tt_a = np.meshgrid(u_arch_lin, theta_lin, indexing="ij")
    span = ARCH["spanHalfU"] + 14.0
    arch_cz = az_floor + ARCH["zOffsetAboveFloor"] - 0.018 * (uu_a ** 2)
    thick_z = ARCH["crownZThickness"] * (0.75 + 0.35 * np.clip((np.abs(uu_a) / span) ** 2, 0.0, 1.5))
    half_s = ARCH["alongHalfS"]

    # Superellipse cross-section for chunky natural granite arch bridge + rock crag displacement
    ct, st = np.cos(tt_a), np.sin(tt_a)
    ds_local = np.sign(ct) * (np.abs(ct) ** 0.72) * half_s
    dz_local = np.sign(st) * (np.abs(st) ** 0.72) * thick_z
    # Rock crag roughness along arch
    crag = (
        1.6 * np.sin(uu_a * 0.21 + tt_a * 3.0)
        + 0.95 * np.cos(uu_a * 0.47 - tt_a * 5.0)
        + 0.55 * np.sin(uu_a * 0.85 + tt_a * 7.0)
    )
    ds_local += crag * np.cos(tt_a) * 0.65
    dz_local += crag * np.sin(tt_a) * 0.65

    xa = ax0 + arx * uu_a + atx * ds_local
    ya = ay0 + ary * uu_a + aty * ds_local
    za = arch_cz + dz_local

    # Analytic surface normals via grid finite differences
    p_grid = np.stack([xa, ya, za], axis=-1)
    du_vec = np.gradient(p_grid, axis=0)
    dt_vec = np.roll(p_grid, -1, axis=1) - np.roll(p_grid, 1, axis=1)
    n_arch = np.cross(du_vec, dt_vec)
    n_len = np.linalg.norm(n_arch, axis=-1, keepdims=True)
    n_arch = n_arch / np.maximum(n_len, 1e-6)
    # Verify outward orientation (top of arch at sin(theta)=+1 should have nz > 0)
    top_idx = np_arch // 4
    if n_arch[nu_arch // 2, top_idx, 2] < 0:
        n_arch = -n_arch

    pos_a = torch.tensor(p_grid.reshape(-1, 3), dtype=torch.float32, device=DEVICE)
    nrm_a = torch.tensor(n_arch.reshape(-1, 3), dtype=torch.float32, device=DEVICE)
    gi_a, sun_a = tracer.bake_vertex_gi_and_sun(pos_a, nrm_a, n_rays=48)

    s_a = np.full(pos_a.shape[0], ARCH["s"], dtype=np.float32) + ds_local.reshape(-1)
    u_a = uu_a.reshape(-1)
    verts_a = np.column_stack([
        p_grid.reshape(-1, 3),
        n_arch.reshape(-1, 3),
        s_a,
        u_a,
        np.zeros(pos_a.shape[0], dtype=np.float32),  # matId = 0 granite
        np.zeros(pos_a.shape[0], dtype=np.float32),  # wetness = 0
        gi_a.cpu().numpy(),
        sun_a.cpu().numpy(),
    ]).astype(np.float32)

    arch_tris = []
    for iu in range(nu_arch - 1):
        for ip in range(np_arch):
            ipn = (ip + 1) % np_arch
            v00 = iu * np_arch + ip
            v10 = (iu + 1) * np_arch + ip
            v01 = iu * np_arch + ipn
            v11 = (iu + 1) * np_arch + ipn
            arch_tris.extend([v00, v10, v01, v01, v10, v11])
    arch_tris = np.array(arch_tris, dtype=np.uint32)
    bmin_a = verts_a[:, :3].min(axis=0).tolist()
    bmax_a = verts_a[:, :3].max(axis=0).tolist()
    ctr_a = [0.5 * (bmin_a[k] + bmax_a[k]) for k in range(3)]
    rad_a = float(np.linalg.norm(verts_a[:, :3] - np.array(ctr_a), axis=1).max())
    add_section("arch", "arch", verts_a, arch_tris, [{
        "id": "granite_arch",
        "kind": "arch",
        "firstIndex": 0,
        "indexCount": int(arch_tris.size),
        "morton": int(morton2d(1, 192)),
        "min": bmin_a,
        "max": bmax_a,
        "center": ctr_a,
        "radius": rad_a,
    }])

    # --- C. Open Fjord Sea Grid (Z = 0, s = 2200..4700m) ---
    ns_sea, nu_sea = 56, 44
    s_sea = torch.linspace(2200.0, 4700.0, ns_sea, device=DEVICE)
    u_sea = torch.linspace(-780.0, 780.0, nu_sea, device=DEVICE)
    sp_sea = spine_at_t(s_sea)
    x_sea = (sp_sea["x"].unsqueeze(1) + sp_sea["rx"].unsqueeze(1) * u_sea.unsqueeze(0)).reshape(-1)
    y_sea = (sp_sea["y"].unsqueeze(1) + sp_sea["ry"].unsqueeze(1) * u_sea.unsqueeze(0)).reshape(-1)
    z_sea = torch.zeros_like(x_sea)
    pos_s = torch.stack([x_sea, y_sea, z_sea], dim=-1)
    nrm_s = torch.zeros_like(pos_s)
    nrm_s[:, 2] = 1.0
    gi_s, sun_s = tracer.bake_vertex_gi_and_sun(pos_s, nrm_s, n_rays=32)

    ss_sea, uu_sea = torch.meshgrid(s_sea, u_sea, indexing="ij")
    verts_s = torch.stack([
        x_sea, y_sea, z_sea,
        nrm_s[:, 0], nrm_s[:, 1], nrm_s[:, 2],
        ss_sea.reshape(-1), uu_sea.reshape(-1),
        torch.full_like(x_sea, 4.0),  # matId = 4 fjord sea
        torch.ones_like(x_sea),       # wetness = 1
        gi_s[:, 0], gi_s[:, 1], gi_s[:, 2], sun_s,
    ], dim=-1).cpu().numpy()

    rr_s, cc_s = np.meshgrid(np.arange(ns_sea - 1, dtype=np.uint32), np.arange(nu_sea - 1, dtype=np.uint32), indexing="ij")
    v00 = rr_s * nu_sea + cc_s
    v10 = (rr_s + 1) * nu_sea + cc_s
    sea_tris = np.stack([v00, v00 + 1, v10, v00 + 1, v10 + 1, v10], axis=-1).reshape(-1)
    bmin_s = verts_s[:, :3].min(axis=0).tolist()
    bmax_s = verts_s[:, :3].max(axis=0).tolist()
    ctr_s = [0.5 * (bmin_s[k] + bmax_s[k]) for k in range(3)]
    rad_s = float(np.linalg.norm(verts_s[:, :3] - np.array(ctr_s), axis=1).max())
    add_section("sea", "sea", verts_s, sea_tris, [{
        "id": "fjord_sea",
        "kind": "sea",
        "firstIndex": 0,
        "indexCount": int(sea_tris.size),
        "morton": int(morton2d(2, 250)),
        "min": bmin_s,
        "max": bmax_s,
        "center": ctr_s,
        "radius": rad_s,
    }])

    # --- D. Morton-Order Far Coastal Mountains (Surrounding Fjord Peaks & Distant Massifs) ---
    # 8x8 Morton-ordered tiles, each tile is 10x10 quads (covering X in [-2400..2600], Y in [-800..6200])
    # Tiles that fall purely inside the near corridor (|u| < 460 and s in [-40..4200]) are skirted downward cleanly
    m_tiles = 8
    sub_n = 10  # vertices per tile edge = sub_n + 1 = 11 -> 121 verts/tile
    x_dom = (-2400.0, 2600.0)
    y_dom = (-800.0, 6200.0)
    tile_w = (x_dom[1] - x_dom[0]) / m_tiles
    tile_h = (y_dom[1] - y_dom[0]) / m_tiles

    tile_order = sorted([(morton2d(tx, ty), tx, ty) for ty in range(m_tiles) for tx in range(m_tiles)])
    far_verts_list = []
    far_idx_list = []
    far_chunks = []
    far_v_cursor = 0
    far_i_cursor = 0

    for mcode, tx, ty in tile_order:
        xs = torch.linspace(x_dom[0] + tx * tile_w, x_dom[0] + (tx + 1) * tile_w, sub_n + 1, device=DEVICE)
        ys = torch.linspace(y_dom[0] + ty * tile_h, y_dom[0] + (ty + 1) * tile_h, sub_n + 1, device=DEVICE)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        xf, yf = xx.reshape(-1), yy.reshape(-1)
        s_p, u_p, sp_p = project_su_t(xf, yf)

        # Skip tiles strictly inside the open inner canyon floor so we don't z-fight
        in_corridor = (yf > -20.0) & (yf < 4180.0) & (torch.abs(u_p) < 460.0)
        if torch.all(in_corridor):
            continue

        # Sculpted Norwegian coastal mountain ridges blending smoothly from corridor rim out to dramatic fjord peaks
        dist_from_spine = torch.abs(u_p)
        rim_blend = smoothstep_t(420.0, 680.0, dist_from_spine)
        end_fjord = smoothstep_t(3600.0, 4800.0, yf)
        # Dramatic layered alpine ridges
        ridge1 = 1.0 - torch.abs(fb2_t(xf * 0.00085 + 2.1, yf * 0.00085 - 1.4) * 2.0 - 1.0)
        ridge2 = fb2_t(xf * 0.0022 - 5.3, yf * 0.0022 + 3.7)
        peak_h = (220.0 + 720.0 * (ridge1 ** 1.45) + 210.0 * ridge2) * (1.0 - 0.55 * end_fjord)
        # Carve open sea channel extending north past fjord mouth (s > 4100, |u| < 420)
        mouth_channel = smoothstep_t(3900.0, 4500.0, yf) * (1.0 - smoothstep_t(260.0, 620.0, dist_from_spine))
        base_z = sp_p["zFloor"] + 310.0 * (1.0 - 0.72 * smoothstep_t(2800.0, 4400.0, yf))
        zf = torch.clamp((base_z + peak_h) * (1.0 - mouth_channel * 1.15), min=0.0)

        # Sink vertices inside corridor cleanly below terrain so zero z-fighting at transition
        z_terr_ref = raw_terrain_t(xf, yf)[0]
        zf = torch.where(dist_from_spine < 560.0, torch.minimum(zf, z_terr_ref - 14.0 * (1.0 - rim_blend)), zf)
        zf = torch.clamp(zf, min=0.0)

        # Estimate normal from finite diff on grid
        z2d = zf.view(sub_n + 1, sub_n + 1)
        dx_step = tile_w / sub_n
        dy_step = tile_h / sub_n
        dzdx = torch.gradient(z2d, spacing=dx_step, dim=1)[0].reshape(-1)
        dzdy = torch.gradient(z2d, spacing=dy_step, dim=0)[0].reshape(-1)
        inv = torch.rsqrt(dzdx * dzdx + dzdy * dzdy + 1.0)
        nxf, nyf, nzf = -dzdx * inv, -dzdy * inv, inv

        # Snow on high far peaks (> 980m and not sheer cliff), granite on steep faces, tundra lower
        matf = torch.where(zf <= 0.1, torch.full_like(zf, 4.0),
               torch.where(nzf < 0.74, torch.zeros_like(zf),
               torch.where(zf > 960.0, torch.full_like(zf, 3.0), torch.full_like(zf, 2.0))))
        wetf = torch.zeros_like(zf)

        pos_f = torch.stack([xf, yf, zf], dim=-1)
        nrm_f = torch.stack([nxf, nyf, nzf], dim=-1)
        # Fast physical sky + sun lighting for far peaks
        sun_f = torch.clamp(nxf * tracer.sun_dir[0] + nyf * tracer.sun_dir[1] + nzf * tracer.sun_dir[2], 0.0, 1.0)
        sun_f = smoothstep_t(0.0, 0.18, sun_f) * smoothstep_t(15.0, 180.0, zf)
        sky_rad = eval_sky_cuda(nrm_f, run_id)
        gi_f = sky_rad * 0.55 + torch.tensor([0.14, 0.16, 0.22], device=DEVICE) * 0.35

        v_tile = torch.stack([
            xf, yf, zf, nxf, nyf, nzf, s_p, u_p, matf, wetf,
            gi_f[:, 0], gi_f[:, 1], gi_f[:, 2], sun_f,
        ], dim=-1).cpu().numpy()

        rr_f, cc_f = np.meshgrid(np.arange(sub_n, dtype=np.uint32), np.arange(sub_n, dtype=np.uint32), indexing="ij")
        v00 = rr_f * (sub_n + 1) + cc_f
        v10 = (rr_f + 1) * (sub_n + 1) + cc_f
        t_tris = np.stack([v00, v00 + 1, v10, v00 + 1, v10 + 1, v10], axis=-1).reshape(-1) + far_v_cursor

        bmin_f = v_tile[:, :3].min(axis=0).tolist()
        bmax_f = v_tile[:, :3].max(axis=0).tolist()
        ctr_f = [0.5 * (bmin_f[k] + bmax_f[k]) for k in range(3)]
        rad_f = float(np.linalg.norm(v_tile[:, :3] - np.array(ctr_f), axis=1).max())

        far_verts_list.append(v_tile)
        far_idx_list.append(t_tris)
        far_chunks.append({
            "id": f"far_morton_{mcode:02d}",
            "kind": "farMountains",
            "firstIndex": int(far_i_cursor),
            "indexCount": int(t_tris.size),
            "morton": int(mcode),
            "min": bmin_f,
            "max": bmax_f,
            "center": ctr_f,
            "radius": rad_f,
        })
        far_v_cursor += v_tile.shape[0]
        far_i_cursor += int(t_tris.size)

    add_section("farMountains", "farMountains", np.concatenate(far_verts_list, axis=0), np.concatenate(far_idx_list), far_chunks)

    verts_all = np.concatenate(all_verts, axis=0).astype(np.float32)
    indices_all = np.concatenate(all_indices, axis=0).astype(np.uint32)

    bin_path = ASSETS_DIR / f"world_{run_id}.bin"
    json_path = ASSETS_DIR / f"world_{run_id}.json"

    v_bytes = verts_all.tobytes()
    i_bytes = indices_all.tobytes()
    with open(bin_path, "wb") as f:
        f.write(v_bytes)
        f.write(i_bytes)

    meta = {
        "runId": run_id,
        "vertexStrideBytes": 56,
        "vertexFloats": 14,
        "vertexLayout": ["x", "y", "z", "nx", "ny", "nz", "s", "u", "matId", "wetness", "giR", "giG", "giB", "sunVis"],
        "vertexCount": int(verts_all.shape[0]),
        "indexCount": int(indices_all.shape[0]),
        "indexFormat": "uint32",
        "vertexByteOffset": 0,
        "vertexByteLength": len(v_bytes),
        "indexByteOffset": len(v_bytes),
        "indexByteLength": len(i_bytes),
        "totalBytes": len(v_bytes) + len(i_bytes),
        "bounds": {
            "min": verts_all[:, :3].min(axis=0).tolist(),
            "max": verts_all[:, :3].max(axis=0).tolist(),
        },
        "corridor": {"rows": rows, "cols": cols, "sMin": -40.0, "sMax": 4200.0, "ds": 10.0},
        "sections": sections,
        "chunks": chunks,
        "bakeSeconds": round(time.time() - t0, 2),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"))

    return meta


# ============================================================================
# 5. Articulated 3D Wingsuit Pilot + 7-Cell Ram-Air Canopy + Cloth Cage + CUDA PRT
# ============================================================================

def build_pilot_and_canopy():
    t0 = time.time()

    # Canonical 22-bone skeleton in prone wingsuit flight pose (+Y head-forward, +Z dorsal-up, +X right)
    bone_rest_pos = np.array([
        [0.00,  0.00,  0.00],  # 0 root
        [0.00,  0.00,  0.00],  # 1 pelvis
        [0.00,  0.14,  0.02],  # 2 spine_01
        [0.00,  0.29,  0.03],  # 3 spine_02
        [0.00,  0.44,  0.03],  # 4 chest
        [0.00,  0.58,  0.05],  # 5 neck
        [0.00,  0.72,  0.08],  # 6 head
        [-0.14, 0.45,  0.03],  # 7 clavicle_l
        [-0.30, 0.42,  0.02],  # 8 upperarm_l
        [-0.58, 0.28,  0.00],  # 9 forearm_l
        [-0.82, 0.14, -0.02],  # 10 hand_l
        [ 0.14, 0.45,  0.03],  # 11 clavicle_r
        [ 0.30, 0.42,  0.02],  # 12 upperarm_r
        [ 0.58, 0.28,  0.00],  # 13 forearm_r
        [ 0.82, 0.14, -0.02],  # 14 hand_r
        [-0.11, -0.06, -0.01], # 15 thigh_l
        [-0.18, -0.49, -0.02], # 16 shin_l
        [-0.27, -0.92, -0.03], # 17 foot_l
        [ 0.11, -0.06, -0.01], # 18 thigh_r
        [ 0.18, -0.49, -0.02], # 19 shin_r
        [ 0.27, -0.92, -0.03], # 20 foot_r
        [ 0.00,  0.28,  0.18], # 21 canopy_riser
    ], dtype=np.float32)

    bone_parents = [
        -1, 0, 1, 2, 3, 4, 5,
        4, 7, 8, 9,
        4, 11, 12, 13,
        1, 15, 16,
        1, 18, 19,
        4,
    ]

    pos_list, uv_list, part_list, tri_list = [], [], [], []
    jnt_list, wgt_list = [], []
    v_cursor = 0

    def add_mesh(verts, uvs, tris, part_id, joints, weights):
        nonlocal v_cursor
        verts = np.asarray(verts, dtype=np.float32)
        uvs = np.asarray(uvs, dtype=np.float32)
        tris = np.asarray(tris, dtype=np.uint32) + v_cursor
        joints = np.asarray(joints, dtype=np.uint8)
        weights = np.asarray(weights, dtype=np.float32)
        ws = np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)
        weights = weights / ws
        pos_list.append(verts)
        uv_list.append(uvs)
        part_list.append(np.full(verts.shape[0], part_id, dtype=np.float32))
        tri_list.append(tris)
        jnt_list.append(joints)
        wgt_list.append(weights)
        v_cursor += verts.shape[0]

    def make_tube(spine_pts, rx_arr, rz_arr, n_ring, part_id, bone_ids_along, cap_start=True, cap_end=True, uv_v_range=(0.0, 1.0)):
        """Build a clean manifold closed tube along a 3D spine curve."""
        n_seg = len(spine_pts)
        spine_pts = np.asarray(spine_pts, dtype=np.float32)
        verts, uvs, joints, weights = [], [], [], []
        tris = []

        # Compute smooth parallel-transport frame along spine
        tangents = np.gradient(spine_pts, axis=0)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-6)

        for i in range(n_seg):
            t = tangents[i]
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(t[2]) < 0.85 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            side = np.cross(t, ref)
            side /= max(np.linalg.norm(side), 1e-6)
            up = np.cross(side, t)
            up /= max(np.linalg.norm(up), 1e-6)
            v_coord = uv_v_range[0] + (uv_v_range[1] - uv_v_range[0]) * (i / max(n_seg - 1, 1))
            b_float = bone_ids_along[i]
            b0 = int(b_float[0])
            b1 = int(b_float[1])
            w1 = float(b_float[2])
            w0 = 1.0 - w1
            for j in range(n_ring):
                ang = 2.0 * math.pi * j / n_ring
                ca, sa = math.cos(ang), math.sin(ang)
                p = spine_pts[i] + side * (ca * rx_arr[i]) + up * (sa * rz_arr[i])
                verts.append(p)
                uvs.append([j / n_ring, v_coord])
                joints.append([b0, b1, 0, 0])
                weights.append([w0, w1, 0.0, 0.0])

        for i in range(n_seg - 1):
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                v00 = i * n_ring + j
                v01 = i * n_ring + jn
                v10 = (i + 1) * n_ring + j
                v11 = (i + 1) * n_ring + jn
                tris.append([v00, v01, v10])
                tris.append([v01, v11, v10])

        if cap_start:
            c_idx = len(verts)
            verts.append(spine_pts[0])
            uvs.append([0.5, uv_v_range[0]])
            b0, b1, w1 = int(bone_ids_along[0][0]), int(bone_ids_along[0][1]), float(bone_ids_along[0][2])
            joints.append([b0, b1, 0, 0])
            weights.append([1.0 - w1, w1, 0.0, 0.0])
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                tris.append([c_idx, jn, j])

        if cap_end:
            c_idx = len(verts)
            verts.append(spine_pts[-1])
            uvs.append([0.5, uv_v_range[1]])
            b0, b1, w1 = int(bone_ids_along[-1][0]), int(bone_ids_along[-1][1]), float(bone_ids_along[-1][2])
            joints.append([b0, b1, 0, 0])
            weights.append([1.0 - w1, w1, 0.0, 0.0])
            base = (n_seg - 1) * n_ring
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                tris.append([c_idx, base + j, base + jn])

        add_mesh(verts, uvs, tris, part_id, joints, weights)

    def make_sphere_sculpt(center, radii, n_lat, n_lon, part_id, bone_id, sculpt_fn=None):
        verts, uvs, joints, weights, tris = [], [], [], [], []
        # North pole
        p_top = np.array([center[0], center[1], center[2] + radii[2]], dtype=np.float32)
        if sculpt_fn: p_top = sculpt_fn(p_top, 0.0, 0.0)
        verts.append(p_top); uvs.append([0.5, 1.0]); joints.append([bone_id, 0, 0, 0]); weights.append([1, 0, 0, 0])
        for il in range(1, n_lat):
            phi = math.pi * il / n_lat
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(n_lon):
                th = 2.0 * math.pi * j / n_lon
                p = np.array([
                    center[0] + radii[0] * sp * math.cos(th),
                    center[1] + radii[1] * sp * math.sin(th),
                    center[2] + radii[2] * cp,
                ], dtype=np.float32)
                if sculpt_fn: p = sculpt_fn(p, phi, th)
                verts.append(p)
                uvs.append([j / n_lon, 1.0 - il / n_lat])
                joints.append([bone_id, 0, 0, 0])
                weights.append([1.0, 0.0, 0.0, 0.0])
        p_bot = np.array([center[0], center[1], center[2] - radii[2]], dtype=np.float32)
        if sculpt_fn: p_bot = sculpt_fn(p_bot, math.pi, 0.0)
        bot_idx = len(verts)
        verts.append(p_bot); uvs.append([0.5, 0.0]); joints.append([bone_id, 0, 0, 0]); weights.append([1, 0, 0, 0])

        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([0, 1 + j, 1 + jn])
        for il in range(n_lat - 2):
            r0 = 1 + il * n_lon
            r1 = r0 + n_lon
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                tris.append([r0 + j, r1 + j, r0 + jn])
                tris.append([r0 + jn, r1 + j, r1 + jn])
        last_r = 1 + (n_lat - 2) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([bot_idx, last_r + jn, last_r + j])

        add_mesh(verts, uvs, tris, part_id, joints, weights)

    # --- 1. Sculpted Torso Suit (SUIT_BODY = 0) ---
    n_torso = 48
    ty = np.linspace(-0.14, 0.60, n_torso)
    t_pts, t_rx, t_rz, t_b = [], [], [], []
    for y in ty:
        u = (y + 0.14) / 0.74
        # Pelvis -> athletic waist -> broad chest -> tapered neck collar
        rx = 0.165 - 0.025 * math.exp(-((u - 0.32) / 0.16) ** 2) + 0.065 * math.exp(-((u - 0.72) / 0.22) ** 2)
        if u > 0.84:
            rx *= max(0.32, 1.0 - ((u - 0.84) / 0.16) ** 1.4 * 0.68)
        rz = 0.105 + 0.032 * math.sin(u * math.pi) - 0.022 * max(0.0, (u - 0.85) / 0.15)
        z_arch = 0.015 + 0.035 * math.sin(u * math.pi * 0.85)
        t_pts.append([0.0, y, z_arch])
        t_rx.append(rx)
        t_rz.append(rz)
        if u < 0.25: t_b.append((1, 2, u / 0.25))
        elif u < 0.50: t_b.append((2, 3, (u - 0.25) / 0.25))
        elif u < 0.78: t_b.append((3, 4, (u - 0.50) / 0.28))
        else: t_b.append((4, 5, min(1.0, (u - 0.78) / 0.22)))
    make_tube(t_pts, t_rx, t_rz, 48, PILOT_PARTS["SUIT_BODY"], t_b)

    # --- 2. Left & Right Arms + Gloves ---
    for side_idx, sgn in enumerate([-1.0, 1.0]):
        b_clav = 7 if sgn < 0 else 11
        b_up = 8 if sgn < 0 else 12
        b_fo = 9 if sgn < 0 else 13
        b_ha = 10 if sgn < 0 else 14
        arm_ctrl = np.array([
            [sgn * 0.15, 0.45, 0.03],
            [sgn * 0.30, 0.42, 0.02],
            [sgn * 0.56, 0.29, 0.00],
            [sgn * 0.77, 0.17, -0.018],
        ], dtype=np.float32)
        n_a = 34
        ts = np.linspace(0.0, 1.0, n_a)
        a_pts, a_rx, a_rz, a_b = [], [], [], []
        for t in ts:
            seg = min(2, int(t * 3.0))
            lt = t * 3.0 - seg
            p = arm_ctrl[seg] * (1.0 - lt) + arm_ctrl[seg + 1] * lt
            r = 0.072 * (1.0 - 0.48 * t)
            a_pts.append(p)
            a_rx.append(r * 1.12)
            a_rz.append(r * 0.88)
            if t < 0.33: a_b.append((b_clav, b_up, t / 0.33))
            elif t < 0.67: a_b.append((b_up, b_fo, (t - 0.33) / 0.34))
            else: a_b.append((b_fo, b_ha, (t - 0.67) / 0.33))
        make_tube(a_pts, a_rx, a_rz, 28, PILOT_PARTS["SUIT_BODY"], a_b)

        # Aero Glove (GLOVES_BOOTS = 5)
        glove_pts = [
            [sgn * 0.76, 0.175, -0.018],
            [sgn * 0.83, 0.135, -0.022],
            [sgn * 0.90, 0.098, -0.026],
            [sgn * 0.94, 0.078, -0.028],
        ]
        make_tube(glove_pts, [0.042, 0.046, 0.038, 0.016], [0.024, 0.022, 0.016, 0.008], 16,
                  PILOT_PARTS["GLOVES_BOOTS"], [(b_fo, b_ha, 0.5), (b_ha, b_ha, 1.0), (b_ha, b_ha, 1.0), (b_ha, b_ha, 1.0)])

    # --- 3. Left & Right Legs + Boots ---
    for sgn in [-1.0, 1.0]:
        b_th = 15 if sgn < 0 else 18
        b_sh = 16 if sgn < 0 else 19
        b_ft = 17 if sgn < 0 else 20
        leg_ctrl = np.array([
            [sgn * 0.11, -0.06, -0.01],
            [sgn * 0.15, -0.28, -0.015],
            [sgn * 0.18, -0.50, -0.020],
            [sgn * 0.25, -0.88, -0.028],
        ], dtype=np.float32)
        n_l = 38
        l_pts, l_rx, l_rz, l_b = [], [], [], []
        for t in np.linspace(0.0, 1.0, n_l):
            seg = min(2, int(t * 3.0))
            lt = t * 3.0 - seg
            p = leg_ctrl[seg] * (1.0 - lt) + leg_ctrl[seg + 1] * lt
            r = 0.096 * (1.0 - 0.50 * t)
            l_pts.append(p)
            l_rx.append(r * 1.08)
            l_rz.append(r * 0.92)
            if t < 0.45: l_b.append((1, b_th, t / 0.45))
            elif t < 0.85: l_b.append((b_th, b_sh, (t - 0.45) / 0.40))
            else: l_b.append((b_sh, b_ft, (t - 0.85) / 0.15))
        make_tube(l_pts, l_rx, l_rz, 28, PILOT_PARTS["SUIT_BODY"], l_b)

        # Aero Boot (GLOVES_BOOTS = 5)
        boot_pts = [
            [sgn * 0.25, -0.86, -0.028],
            [sgn * 0.28, -0.96, -0.036],
            [sgn * 0.30, -1.06, -0.052],
            [sgn * 0.31, -1.12, -0.062],
        ]
        make_tube(boot_pts, [0.050, 0.052, 0.044, 0.020], [0.046, 0.042, 0.030, 0.014], 16,
                  PILOT_PARTS["GLOVES_BOOTS"], [(b_sh, b_ft, 0.5), (b_ft, b_ft, 1.0), (b_ft, b_ft, 1.0), (b_ft, b_ft, 1.0)])

    # --- 4. Sculpted Aerodynamic Full-Face Helmet (HELMET_SHELL = 3) & Curved Visor (HELMET_VISOR = 4) ---
    def helmet_sculpt(p, phi, th):
        out = p.copy()
        # Sleek rear aerodynamic ducktail fairing extending backward/upward (+Z, -Y)
        back_factor = max(0.0, -math.sin(th)) * math.sin(phi)
        out[1] -= 0.035 * (back_factor ** 1.6)
        out[2] += 0.022 * (back_factor ** 1.4) * max(0.0, math.cos(phi) + 0.35)
        # Tapered chin guard
        chin = max(0.0, math.sin(th)) * max(0.0, -math.cos(phi))
        out[1] += 0.024 * chin
        return out

    make_sphere_sculpt([0.0, 0.72, 0.085], [0.108, 0.132, 0.114], 36, 48, PILOT_PARTS["HELMET_SHELL"], 6, helmet_sculpt)

    # Curved Panoramic Visor recessed over forward face (+Y, slightly below crown)
    nv_u, nv_v = 36, 24
    v_verts, v_uvs, v_tris, v_j, v_w = [], [], [], [], []
    for iv in range(nv_v):
        fv = iv / (nv_v - 1)
        phi = 0.92 + fv * 1.15  # elevation angle from top
        for iu in range(nv_u):
            fu = iu / (nv_u - 1)
            th = (fu - 0.5) * 1.72 + math.pi * 0.5  # centered on +Y
            r_mult = 1.022
            px = 0.108 * r_mult * math.sin(phi) * math.cos(th)
            py = 0.72 + 0.132 * r_mult * math.sin(phi) * math.sin(th)
            pz = 0.085 + 0.114 * r_mult * math.cos(phi)
            v_verts.append([px, py, pz])
            v_uvs.append([fu, fv])
            v_j.append([6, 0, 0, 0])
            v_w.append([1.0, 0.0, 0.0, 0.0])
    for iv in range(nv_v - 1):
        for iu in range(nv_u - 1):
            a = iv * nv_u + iu
            b = a + 1
            c = a + nv_u
            d = c + 1
            v_tris.append([a, b, c])
            v_tris.append([b, d, c])
    add_mesh(v_verts, v_uvs, v_tris, PILOT_PARTS["HELMET_VISOR"], v_j, v_w)

    # --- 5. Dorsal Harness Container Rig (HARNESS_PACK = 6) ---
    pack_pts = [
        [0.0, 0.02, 0.115],
        [0.0, 0.12, 0.155],
        [0.0, 0.26, 0.168],
        [0.0, 0.39, 0.155],
        [0.0, 0.48, 0.120],
    ]
    make_tube(pack_pts, [0.115, 0.148, 0.156, 0.142, 0.102], [0.032, 0.056, 0.062, 0.052, 0.028], 36,
              PILOT_PARTS["HARNESS_PACK"], [(2, 3, 0.3), (2, 3, 0.8), (3, 4, 0.6), (4, 4, 1.0), (4, 4, 1.0)])

    # --- 6. Pressurized Tri-Cell Arm-Wings (ARM_WING = 1) + Cloth Cage Anchors ---
    # Store cloth cage metadata as we generate wings!
    cage_nodes = []
    cage_edges = []

    def add_arm_wing(sgn: float):
        # Spanwise s_w in [0=body root .. 1=hand tip], Chordwise c_w in [0=leading edge .. 1=trailing edge]
        ns_w, nc_w = 36, 26
        b_clav = 7 if sgn < 0 else 11
        b_up = 8 if sgn < 0 else 12
        b_fo = 9 if sgn < 0 else 13
        b_ha = 10 if sgn < 0 else 14
        b_th = 15 if sgn < 0 else 18

        def wing_point(sw, cw, surface_sgn):
            # Leading edge follows arm from shoulder to hand
            le_x = sgn * (0.17 + 0.67 * sw)
            le_y = 0.44 - 0.31 * sw - 0.02 * math.sin(sw * math.pi)
            le_z = 0.025 - 0.045 * sw
            # Trailing edge sweeps from hip/thigh out to hand tip
            te_x = sgn * (0.14 + 0.70 * (sw ** 0.92))
            te_y = -0.26 + 0.39 * (sw ** 0.85)
            te_z = -0.015 - 0.012 * sw

            x = le_x + (te_x - le_x) * cw
            y = le_y + (te_y - le_y) * cw
            z = le_z + (te_z - le_z) * cw

            # NACA-like cambered airfoil thickness + 3 pressurized chordwise cell ribs!
            cell_wave = abs(math.sin(sw * 3.0 * math.pi))
            cell_inflate = 0.72 + 0.28 * (cell_wave ** 0.65)
            chord_profile = (math.sin(cw * math.pi) ** 0.78) * (1.0 - 0.35 * cw)
            span_taper = math.sin(min(1.0, sw * 0.94 + 0.03) * math.pi) ** 0.55
            thick = 0.068 * chord_profile * span_taper * cell_inflate
            camber = 0.026 * math.sin(cw * math.pi) * span_taper

            # Leading-edge ram-air intake scoop indentation on lower surface near cw in [0.03..0.14]
            inlet = 0.0
            if surface_sgn < 0 and 0.03 < cw < 0.16 and 0.12 < sw < 0.84:
                inlet = -0.016 * math.sin((cw - 0.03) / 0.13 * math.pi) * cell_wave

            z += camber + surface_sgn * thick + inlet
            return np.array([x, y, z], dtype=np.float32)

        def wing_skin(sw, cw):
            # Blend smoothly between arm bones along leading edge and torso/hip along root
            w_body = max(0.0, 1.0 - sw * 1.45) * (0.4 + 0.6 * cw)
            w_arm = 1.0 - w_body
            if sw < 0.35:
                ba, bb, bt = b_clav, b_up, sw / 0.35
            elif sw < 0.72:
                ba, bb, bt = b_up, b_fo, (sw - 0.35) / 0.37
            else:
                ba, bb, bt = b_fo, b_ha, (sw - 0.72) / 0.28
            btor = 4 if cw < 0.35 else (2 if cw < 0.75 else b_th)
            return [ba, bb, btor, 1], [w_arm * (1.0 - bt), w_arm * bt, w_body * 0.8, w_body * 0.2]

        # Build closed double-surfaced airfoil wing (top & bottom joined seamlessly along LE & TE!)
        ring_n = (nc_w - 1) * 2  # closed loop around airfoil chord at each span station
        verts, uvs, joints, weights, tris = [], [], [], [], []
        for isw in range(ns_w):
            sw = isw / (ns_w - 1)
            # Top surface 0 -> 1, then bottom surface (1 - step) -> step
            for ic in range(nc_w):
                cw = ic / (nc_w - 1)
                p = wing_point(sw, cw, +1.0)
                j, w = wing_skin(sw, cw)
                verts.append(p); uvs.append([sw, cw * 0.5]); joints.append(j); weights.append(w)
            for ic in range(nc_w - 2, 0, -1):
                cw = ic / (nc_w - 1)
                p = wing_point(sw, cw, -1.0)
                j, w = wing_skin(sw, cw)
                verts.append(p); uvs.append([sw, 1.0 - cw * 0.5]); joints.append(j); weights.append(w)

        for isw in range(ns_w - 1):
            for ir in range(ring_n):
                irn = (ir + 1) % ring_n
                v00 = isw * ring_n + ir
                v01 = isw * ring_n + irn
                v10 = (isw + 1) * ring_n + ir
                v11 = (isw + 1) * ring_n + irn
                if sgn > 0:
                    tris.append([v00, v10, v01])
                    tris.append([v01, v10, v11])
                else:
                    tris.append([v00, v01, v10])
                    tris.append([v01, v11, v10])

        add_mesh(verts, uvs, tris, PILOT_PARTS["ARM_WING"], joints, weights)

        # Build 16x10 = 160 cloth cage nodes on mid-surface of this arm wing!
        base_node = len(cage_nodes)
        cg_s, cg_c = 16, 10
        wing_id = 0 if sgn < 0 else 1
        for isw in range(cg_s):
            sw = isw / (cg_s - 1)
            for icw in range(cg_c):
                cw = icw / (cg_c - 1)
                pm = 0.5 * (wing_point(sw, cw, +1.0) + wing_point(sw, cw, -1.0))
                # Pin along leading edge (cw==0), body root (sw==0), and hand tip (sw==1)
                pinned = (icw == 0) or (isw == 0) or (isw == cg_s - 1)
                pin_w = 1.0 if pinned else max(0.0, 1.0 - min(cw * 2.8, sw * 3.5, (1.0 - sw) * 3.5))
                inv_m = 0.0 if pinned else (1.0 - 0.65 * pin_w)
                j, _ = wing_skin(sw, cw)
                cage_nodes.append({
                    "pos": pm.tolist(),
                    "invMass": round(float(inv_m), 4),
                    "pinWeight": round(float(pin_w), 4),
                    "bone": int(j[0]),
                    "wingId": wing_id,
                    "uv": [round(sw, 4), round(cw, 4)],
                })
        # Structural + shear edges
        for isw in range(cg_s):
            for icw in range(cg_c):
                u_i = base_node + isw * cg_c + icw
                p_u = np.array(cage_nodes[u_i]["pos"])
                for di, dj, k_stiff, kind in [(1, 0, 0.92, 0), (0, 1, 0.88, 0), (1, 1, 0.52, 1), (1, -1, 0.52, 1)]:
                    ni, nj = isw + di, icw + dj
                    if 0 <= ni < cg_s and 0 <= nj < cg_c:
                        v_i = base_node + ni * cg_c + nj
                        d_len = float(np.linalg.norm(p_u - np.array(cage_nodes[v_i]["pos"])))
                        cage_edges.append([u_i, v_i, round(d_len, 5), k_stiff, kind])

    add_arm_wing(-1.0)
    add_arm_wing(+1.0)

    # --- 7. Pressurized Tail / Leg-Wing (LEG_WING = 2) + 160 Cloth Cage Nodes ---
    ns_lw, nc_lw = 32, 24
    def leg_wing_point(u_span, v_chord, surface_sgn):
        # u_span in [-1 (left leg) .. +1 (right leg)], v_chord in [0 (crotch) .. 1 (ankle trailing edge)]
        y = -0.10 - 0.82 * v_chord
        half_w = 0.11 + 0.155 * v_chord
        x = u_span * half_w
        z = -0.015 - 0.014 * v_chord
        cell_wave = abs(math.sin((u_span * 0.5 + 0.5) * 3.0 * math.pi))
        thick = 0.048 * (math.sin(v_chord * math.pi) ** 0.72) * (1.0 - u_span * u_span * 0.65) * (0.72 + 0.28 * cell_wave)
        camber = 0.018 * math.sin(v_chord * math.pi) * (1.0 - u_span * u_span)
        return np.array([x, y, z + camber + surface_sgn * thick], dtype=np.float32)

    def leg_wing_skin(u_span, v_chord):
        wl = 0.5 * (1.0 - u_span)
        wr = 0.5 * (1.0 + u_span)
        if v_chord < 0.45:
            return [15, 18, 1, 0], [wl * 0.75, wr * 0.75, 0.25, 0.0]
        elif v_chord < 0.82:
            return [15, 16, 18, 19], [wl * 0.4, wl * 0.6, wr * 0.4, wr * 0.6]
        else:
            return [16, 17, 19, 20], [wl * 0.45, wl * 0.55, wr * 0.45, wr * 0.55]

    ring_lw = (nc_lw - 1) * 2
    lw_v, lw_uv, lw_j, lw_w, lw_t = [], [], [], [], []
    for iu in range(ns_lw):
        us = -1.0 + 2.0 * iu / (ns_lw - 1)
        for ic in range(nc_lw):
            vc = ic / (nc_lw - 1)
            j, w = leg_wing_skin(us, vc)
            lw_v.append(leg_wing_point(us, vc, +1.0)); lw_uv.append([us * 0.5 + 0.5, vc * 0.5]); lw_j.append(j); lw_w.append(w)
        for ic in range(nc_lw - 2, 0, -1):
            vc = ic / (nc_lw - 1)
            j, w = leg_wing_skin(us, vc)
            lw_v.append(leg_wing_point(us, vc, -1.0)); lw_uv.append([us * 0.5 + 0.5, 1.0 - vc * 0.5]); lw_j.append(j); lw_w.append(w)
    for iu in range(ns_lw - 1):
        for ir in range(ring_lw):
            irn = (ir + 1) % ring_lw
            a = iu * ring_lw + ir; b = iu * ring_lw + irn
            c = (iu + 1) * ring_lw + ir; d = (iu + 1) * ring_lw + irn
            lw_t.append([a, c, b]); lw_t.append([b, c, d])
    add_mesh(lw_v, lw_uv, lw_t, PILOT_PARTS["LEG_WING"], lw_j, lw_w)

    # 16x10 = 160 cloth cage nodes for leg-wing (total = 160 + 160 + 160 = 480 nodes!)
    base_node = len(cage_nodes)
    cg_u, cg_v = 16, 10
    for iu in range(cg_u):
        us = -1.0 + 2.0 * iu / (cg_u - 1)
        for iv in range(cg_v):
            vc = iv / (cg_v - 1)
            pm = 0.5 * (leg_wing_point(us, vc, +1.0) + leg_wing_point(us, vc, -1.0))
            pinned = (iu == 0) or (iu == cg_u - 1) or (iv == 0)
            pin_w = 1.0 if pinned else max(0.0, 1.0 - min(vc * 3.0, (1.0 - abs(us)) * 3.2))
            inv_m = 0.0 if pinned else (1.0 - 0.65 * pin_w)
            j, _ = leg_wing_skin(us, vc)
            cage_nodes.append({
                "pos": pm.tolist(),
                "invMass": round(float(inv_m), 4),
                "pinWeight": round(float(pin_w), 4),
                "bone": int(j[0]),
                "wingId": 2,
                "uv": [round(us * 0.5 + 0.5, 4), round(vc, 4)],
            })
    for iu in range(cg_u):
        for iv in range(cg_v):
            u_i = base_node + iu * cg_v + iv
            p_u = np.array(cage_nodes[u_i]["pos"])
            for di, dj, k_stiff, kind in [(1, 0, 0.92, 0), (0, 1, 0.88, 0), (1, 1, 0.52, 1), (1, -1, 0.52, 1)]:
                ni, nj = iu + di, iv + dj
                if 0 <= ni < cg_u and 0 <= nj < cg_v:
                    v_i = base_node + ni * cg_v + nj
                    d_len = float(np.linalg.norm(p_u - np.array(cage_nodes[v_i]["pos"])))
                    cage_edges.append([u_i, v_i, round(d_len, 5), k_stiff, kind])

    # --- 8. Overhead Curved 7-Cell Ram-Air Parachute Canopy + Risers (CANOPY_SAIL = 7) ---
    # 7 distinct ram-air cells across span x in [-2.45..+2.45], chord y in [-0.75..+0.85], arch z around 3.2..3.85m
    n_span_c, n_chord_c = 92, 32
    ring_c = (n_chord_c - 1) * 2

    def canopy_pt(su, vc, surface_sgn):
        # su in [-1..+1], vc in [0=nose LE .. 1=tail TE]
        ang = su * 0.68  # curved elliptical arch
        span_r = 3.75
        x = span_r * math.sin(ang)
        z_arch = 3.85 - span_r * (1.0 - math.cos(ang))
        # Taper chord slightly near wingtips (elliptical planform)
        chord_len = 1.68 * (1.0 - 0.24 * (su ** 2))
        y = 0.28 + (0.45 - vc) * chord_len
        # 7 pressurized cell billows
        cell_phase = abs(math.sin((su * 0.5 + 0.5) * 7.0 * math.pi))
        cell_billow = 0.70 + 0.30 * (cell_phase ** 0.55)
        # Clark-Y / ram-air airfoil profile (open nose at vc=0, sharp tail at vc=1)
        thick = 0.26 * (math.sin(vc * math.pi) ** 0.68) * (1.0 - 0.38 * vc) * cell_billow * (1.0 - 0.18 * su * su)
        camber = 0.08 * math.sin(vc * math.pi)
        # Normal along arch radial
        nx_a = math.sin(ang)
        nz_a = math.cos(ang)
        offset = camber + surface_sgn * thick
        return np.array([x + nx_a * offset, y, z_arch + nz_a * offset], dtype=np.float32)

    can_v, can_uv, can_j, can_w, can_t = [], [], [], [], []
    for iu in range(n_span_c):
        su = -1.0 + 2.0 * iu / (n_span_c - 1)
        for ic in range(n_chord_c):
            vc = ic / (n_chord_c - 1)
            can_v.append(canopy_pt(su, vc, +1.0)); can_uv.append([su * 0.5 + 0.5, vc * 0.5])
            can_j.append([21, 0, 0, 0]); can_w.append([1.0, 0.0, 0.0, 0.0])
        for ic in range(n_chord_c - 2, 0, -1):
            vc = ic / (n_chord_c - 1)
            can_v.append(canopy_pt(su, vc, -1.0)); can_uv.append([su * 0.5 + 0.5, 1.0 - vc * 0.5])
            can_j.append([21, 0, 0, 0]); can_w.append([1.0, 0.0, 0.0, 0.0])
    for iu in range(n_span_c - 1):
        for ir in range(ring_c):
            irn = (ir + 1) % ring_c
            a = iu * ring_c + ir; b = iu * ring_c + irn
            c = (iu + 1) * ring_c + ir; d = (iu + 1) * ring_c + irn
            can_t.append([a, c, b]); can_t.append([b, c, d])
    add_mesh(can_v, can_uv, can_t, PILOT_PARTS["CANOPY_SAIL"], can_j, can_w)

    # End-cell stabilizer fins + 8 sculpted suspension line risers connecting harness pack (bone 21) to canopy
    riser_targets = [
        (-1.85,  0.55, 3.25), (-0.85,  0.62, 3.68), ( 0.85,  0.62, 3.68), ( 1.85,  0.55, 3.25),
        (-1.85, -0.35, 3.25), (-0.85, -0.40, 3.68), ( 0.85, -0.40, 3.68), ( 1.85, -0.35, 3.25),
    ]
    for rx_t, ry_t, rz_t in riser_targets:
        sgn_r = -1.0 if rx_t < 0 else 1.0
        pts_r = [
            [sgn_r * 0.11, 0.28, 0.19],
            [sgn_r * 0.18 + rx_t * 0.18, 0.28 + (ry_t - 0.28) * 0.25, 0.95],
            [rx_t * 0.62, 0.28 + (ry_t - 0.28) * 0.65, 2.25],
            [rx_t, ry_t, rz_t],
        ]
        make_tube(pts_r, [0.012, 0.008, 0.006, 0.005], [0.012, 0.008, 0.006, 0.005], 8,
                  PILOT_PARTS["CANOPY_SAIL"], [(21, 21, 1.0)] * 4, cap_start=False, cap_end=False)

    # Concatenate entire pilot + canopy mesh
    pos_np = np.concatenate(pos_list, axis=0).astype(np.float32)
    uv_np = np.concatenate(uv_list, axis=0).astype(np.float32)
    part_np = np.concatenate(part_list, axis=0).astype(np.float32)
    tris_np = np.concatenate(tri_list, axis=0).astype(np.uint32)  # (NT, 3)
    jnt_np = np.concatenate(jnt_list, axis=0).astype(np.uint8)
    wgt_np = np.concatenate(wgt_list, axis=0).astype(np.float32)

    nv = pos_np.shape[0]
    nt = tris_np.shape[0]

    # Compute smooth vertex normals + CSR vertex-triangle adjacency (adjOff, adj) for csNorm!
    v0 = pos_np[tris_np[:, 0]]
    v1 = pos_np[tris_np[:, 1]]
    v2 = pos_np[tris_np[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vnorm = np.zeros_like(pos_np)
    for k in range(3):
        np.add.at(vnorm, tris_np[:, k], fn)
    vnorm /= np.maximum(np.linalg.norm(vnorm, axis=1, keepdims=True), 1e-6)

    # Build CSR adjacency: for each vertex i, adj[adjOff[i]:adjOff[i+1]] lists incident triangle indices!
    flat_v = tris_np.reshape(-1)
    flat_t = np.repeat(np.arange(nt, dtype=np.uint32), 3)
    order = np.argsort(flat_v, kind="stable")
    sorted_v = flat_v[order]
    adj_np = flat_t[order].astype(np.uint32)
    counts = np.bincount(sorted_v, minlength=nv)
    adj_off_np = np.zeros(nv + 1, dtype=np.uint32)
    adj_off_np[1:] = np.cumsum(counts, dtype=np.uint32)

    # --- Compute 4-Nearest Cloth Cage Map (cageMapIdx: NV*4 u16, cageMapWgt: NV*4 f32) ---
    cage_pos_t = torch.tensor([n["pos"] for n in cage_nodes], dtype=torch.float32, device=DEVICE)  # (480, 3)
    cage_wid_t = torch.tensor([n["wingId"] for n in cage_nodes], dtype=torch.int64, device=DEVICE)
    pos_t = torch.tensor(pos_np, dtype=torch.float32, device=DEVICE)
    part_t = torch.tensor(part_np, dtype=torch.float32, device=DEVICE)

    cage_map_idx = torch.zeros((nv, 4), dtype=torch.int64, device=DEVICE)
    cage_map_wgt = torch.zeros((nv, 4), dtype=torch.float32, device=DEVICE)

    # Only wing vertices (ARM_WING=1, LEG_WING=2) receive non-zero cloth cage skinning weights
    for wid, mask in [
        (0, (part_t == 1.0) & (pos_t[:, 0] < 0.0)),
        (1, (part_t == 1.0) & (pos_t[:, 0] >= 0.0)),
        (2, (part_t == 2.0)),
    ]:
        v_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        c_ids = torch.nonzero(cage_wid_t == wid, as_tuple=False).squeeze(-1)
        dists = torch.cdist(pos_t[v_ids], cage_pos_t[c_ids])  # (M, 160)
        vals, topk = torch.topk(dists, k=4, dim=1, largest=False)
        w = 1.0 / (vals + 0.015) ** 2
        w = w / w.sum(dim=1, keepdim=True)
        cage_map_idx[v_ids] = c_ids[topk]
        cage_map_wgt[v_ids] = w

    cage_map_idx_np = cage_map_idx.cpu().numpy().astype(np.uint16)
    cage_map_wgt_np = cage_map_wgt.cpu().numpy().astype(np.float32)

    # --- CUDA Ray-Traced Precomputed Radiance Transfer (PRT: bentNormal.xyz + selfAO) ---
    # Trace 32 hemisphere rays per vertex against pilot triangles on L4 GPU (Möller-Trumbore!)
    # Exclude canopy from occluding pilot body (and vice versa) when canopy is stowed
    nrm_t = torch.tensor(vnorm, dtype=torch.float32, device=DEVICE)
    tris_t = torch.tensor(tris_np.astype(np.int64), device=DEVICE)
    tri_parts = part_t[tris_t[:, 0]]
    body_tri_mask = tri_parts != 7.0
    canopy_tri_mask = tri_parts == 7.0

    def bake_subset_prt(v_mask, t_mask, n_rays=32):
        v_ids = torch.nonzero(v_mask, as_tuple=False).squeeze(-1)
        t_ids = tris_t[t_mask]
        tv0 = pos_t[t_ids[:, 0]]
        te1 = pos_t[t_ids[:, 1]] - tv0
        te2 = pos_t[t_ids[:, 2]] - tv0
        # Bounding sphere per triangle for ultra-fast culling
        t_ctr = (tv0 + pos_t[t_ids[:, 1]] + pos_t[t_ids[:, 2]]) / 3.0
        t_rad = torch.max(torch.norm(tv0 - t_ctr, dim=-1), torch.norm(tv0 + te1 - t_ctr, dim=-1))
        t_rad = torch.maximum(t_rad, torch.norm(tv0 + te2 - t_ctr, dim=-1)) + 1e-4

        idx_r = torch.arange(n_rays, dtype=torch.float32, device=DEVICE) + 0.5
        rr = torch.sqrt(idx_r / float(n_rays))
        phi = idx_r * (2.0 * math.pi / ((1.0 + math.sqrt(5.0)) * 0.5))
        ld = torch.stack([rr * torch.cos(phi), rr * torch.sin(phi), torch.sqrt(torch.clamp(1.0 - rr * rr, min=1e-4))], dim=-1)

        out_prt = torch.zeros((v_ids.shape[0], 4), dtype=torch.float32, device=DEVICE)
        # Process in chunks to keep memory bounded & L4 tensor cores saturated
        v_batch = 32
        t_batch = 2048
        nt_sub = tv0.shape[0]

        for vb0 in range(0, v_ids.shape[0], v_batch):
            vb1 = min(v_ids.shape[0], vb0 + v_batch)
            b = vb1 - vb0
            p = pos_t[v_ids[vb0:vb1]]
            n = nrm_t[v_ids[vb0:vb1]]
            ref = torch.where(
                (torch.abs(n[:, 2]) < 0.95).unsqueeze(-1),
                torch.tensor([0.0, 0.0, 1.0], device=DEVICE).expand_as(n),
                torch.tensor([1.0, 0.0, 0.0], device=DEVICE).expand_as(n),
            )
            t1 = torch.cross(ref, n, dim=-1)
            t1 = t1 / torch.clamp(torch.norm(t1, dim=-1, keepdim=True), min=1e-6)
            t2 = torch.cross(n, t1, dim=-1)
            dirs = (
                t1.unsqueeze(1) * ld[None, :, 0:1]
                + t2.unsqueeze(1) * ld[None, :, 1:2]
                + n.unsqueeze(1) * ld[None, :, 2:3]
            ).reshape(-1, 3)  # (M, 3)
            orig = (p + n * 0.008).unsqueeze(1).expand(b, n_rays, 3).reshape(-1, 3)
            hit = torch.zeros(orig.shape[0], dtype=torch.bool, device=DEVICE)

            for tb0 in range(0, nt_sub, t_batch):
                tb1 = min(nt_sub, tb0 + t_batch)
                # Möller-Trumbore (M, T)
                v0_b = tv0[tb0:tb1].unsqueeze(0)   # (1, T, 3)
                e1_b = te1[tb0:tb1].unsqueeze(0)
                e2_b = te2[tb0:tb1].unsqueeze(0)
                o_b = orig.unsqueeze(1)            # (M, 1, 3)
                d_b = dirs.unsqueeze(1)

                pvec = torch.cross(d_b.expand(-1, tb1 - tb0, -1), e2_b.expand(orig.shape[0], -1, -1), dim=-1)
                det = (e1_b * pvec).sum(dim=-1)
                valid = torch.abs(det) > 1e-6
                inv_det = torch.where(valid, 1.0 / torch.where(valid, det, torch.ones_like(det)), torch.zeros_like(det))
                tvec = o_b - v0_b
                u = (tvec * pvec).sum(dim=-1) * inv_det
                valid = valid & (u >= 0.0) & (u <= 1.0)
                qvec = torch.cross(tvec, e1_b.expand(orig.shape[0], -1, -1), dim=-1)
                v = (d_b * qvec).sum(dim=-1) * inv_det
                valid = valid & (v >= 0.0) & (u + v <= 1.0)
                t_hit = (e2_b * qvec).sum(dim=-1) * inv_det
                valid = valid & (t_hit > 0.005) & (t_hit < 1.25)
                hit = hit | valid.any(dim=1)

            vis = (~hit).float().view(b, n_rays)
            ao = vis.mean(dim=1)
            bent = (dirs.view(b, n_rays, 3) * vis.unsqueeze(-1)).sum(dim=1)
            bent_len = torch.norm(bent, dim=-1, keepdim=True)
            bent = torch.where(bent_len > 1e-4, bent / torch.clamp(bent_len, min=1e-4), n)
            out_prt[vb0:vb1, :3] = bent
            out_prt[vb0:vb1, 3] = torch.clamp(ao, 0.12, 1.0)

        return v_ids, out_prt

    prt_t = torch.zeros((nv, 4), dtype=torch.float32, device=DEVICE)
    for vm, tm in [(part_t != 7.0, body_tri_mask), (part_t == 7.0, canopy_tri_mask)]:
        vi, pr = bake_subset_prt(vm, tm, n_rays=24)
        prt_t[vi] = pr
    prt_np = prt_t.cpu().numpy().astype(np.float32)

    # --- KP = 24 Pose-Space Deformation (PSD) Basis Shapes (KP, NV, 3) ---
    kp = 24
    psd_names = [
        "wing_inflate_l", "wing_inflate_r", "leg_wing_inflate",
        "trailing_billow_l", "trailing_billow_r", "trailing_billow_alt",
        "pitch_camber_pos", "pitch_camber_neg",
        "bank_twist_l", "bank_twist_r",
        "flare_bow", "tuck_dive",
        "shoulder_flex_l", "shoulder_flex_r", "elbow_bend_l", "elbow_bend_r",
        "hip_arch", "knee_flex_l", "knee_flex_r", "stall_buffet",
        "canopy_cell_inflate", "canopy_brake_l", "canopy_brake_r", "canopy_flare",
    ]
    psd_np = np.zeros((kp, nv, 3), dtype=np.float32)
    px, py, pz = pos_np[:, 0], pos_np[:, 1], pos_np[:, 2]
    is_aw_l = (part_np == 1.0) & (px < 0.0)
    is_aw_r = (part_np == 1.0) & (px >= 0.0)
    is_lw = (part_np == 2.0)
    is_can = (part_np == 7.0)
    is_body = (part_np == 0.0)

    # Wing inflation & billowing deformations along vertex normals & vertical airfoil camber
    psd_np[0, is_aw_l] = vnorm[is_aw_l] * (0.028 * np.sin(np.clip((np.abs(px[is_aw_l]) - 0.15) / 0.68, 0, 1) * math.pi))[:, None]
    psd_np[1, is_aw_r] = vnorm[is_aw_r] * (0.028 * np.sin(np.clip((np.abs(px[is_aw_r]) - 0.15) / 0.68, 0, 1) * math.pi))[:, None]
    psd_np[2, is_lw] = vnorm[is_lw] * (0.022 * np.sin(np.clip((-py[is_lw] - 0.10) / 0.80, 0, 1) * math.pi))[:, None]

    # Trailing-edge billow waves
    te_mask_l = is_aw_l & (py < 0.12)
    te_mask_r = is_aw_r & (py < 0.12)
    psd_np[3, te_mask_l, 2] = 0.024 * np.sin(px[te_mask_l] * 18.0) * np.clip((0.12 - py[te_mask_l]) / 0.35, 0, 1)
    psd_np[4, te_mask_r, 2] = 0.024 * np.sin(px[te_mask_r] * 18.0) * np.clip((0.12 - py[te_mask_r]) / 0.35, 0, 1)
    psd_np[5, is_aw_l | is_aw_r | is_lw, 2] = 0.016 * np.cos(px[is_aw_l | is_aw_r | is_lw] * 26.0 + py[is_aw_l | is_aw_r | is_lw] * 14.0)

    # Pitch camber (+AoA lift bulge / -AoA speed reflex)
    wing_all = is_aw_l | is_aw_r | is_lw
    psd_np[6, wing_all, 2] = 0.032 * np.clip(1.0 - np.abs(py[wing_all] - 0.05) * 1.4, 0, 1)
    psd_np[7, wing_all, 2] = -0.020 * np.clip(1.0 - np.abs(py[wing_all] - 0.05) * 1.4, 0, 1)

    # Bank roll twist
    psd_np[8, is_aw_l, 2] = 0.045 * np.clip((0.25 - py[is_aw_l]) * 1.5, -1, 1) * np.clip(np.abs(px[is_aw_l]), 0, 1)
    psd_np[9, is_aw_r, 2] = 0.045 * np.clip((0.25 - py[is_aw_r]) * 1.5, -1, 1) * np.clip(np.abs(px[is_aw_r]), 0, 1)

    # Flare bow & speed tuck
    psd_np[10, is_body | wing_all, 2] = 0.042 * (py[is_body | wing_all] ** 2)
    psd_np[11, wing_all, 0] = -0.065 * px[wing_all]
    psd_np[11, wing_all, 1] = -0.045 * np.abs(px[wing_all])

    # Anatomical joint volume preservation (shoulders, elbows, hip, knees)
    sh_l = np.exp(-((px + 0.24) ** 2 + (py - 0.43) ** 2) / 0.018)
    sh_r = np.exp(-((px - 0.24) ** 2 + (py - 0.43) ** 2) / 0.018)
    el_l = np.exp(-((px + 0.56) ** 2 + (py - 0.28) ** 2) / 0.014)
    el_r = np.exp(-((px - 0.56) ** 2 + (py - 0.28) ** 2) / 0.014)
    hip_m = np.exp(-(py ** 2) / 0.025) * (is_body | is_lw)
    kn_l = np.exp(-((px + 0.18) ** 2 + (py + 0.49) ** 2) / 0.016)
    kn_r = np.exp(-((px - 0.18) ** 2 + (py + 0.49) ** 2) / 0.016)
    psd_np[12] = vnorm * (0.016 * sh_l)[:, None]
    psd_np[13] = vnorm * (0.016 * sh_r)[:, None]
    psd_np[14] = vnorm * (0.014 * el_l)[:, None]
    psd_np[15] = vnorm * (0.014 * el_r)[:, None]
    psd_np[16] = vnorm * (0.018 * hip_m)[:, None]
    psd_np[17] = vnorm * (0.015 * kn_l)[:, None]
    psd_np[18] = vnorm * (0.015 * kn_r)[:, None]

    # Stall buffet tremor across wing membranes
    psd_np[19, wing_all, 2] = 0.028 * np.sin(px[wing_all] * 31.0 - py[wing_all] * 22.0)

    # Canopy cell inflation & brake/flare trailing edge deflections
    psd_np[20, is_can] = vnorm[is_can] * 0.065
    can_te = is_can & (py < -0.15)
    psd_np[21, can_te & (px < 0.0), 2] = -0.28 * np.clip((-0.15 - py[can_te & (px < 0.0)]) / 0.65, 0, 1)
    psd_np[22, can_te & (px >= 0.0), 2] = -0.28 * np.clip((-0.15 - py[can_te & (px >= 0.0)]) / 0.65, 0, 1)
    psd_np[23, can_te, 2] = -0.34 * np.clip((-0.15 - py[can_te]) / 0.65, 0, 1)

    # Quantize PSD into snorm16 (int16) with per-basis max scale to keep pilot.bin compact (~5.5 MB!) AND crisp (<0.02 mm precision!)
    psd_scales = np.maximum(np.abs(psd_np).reshape(kp, -1).max(axis=1), 1e-5).astype(np.float32)
    psd_i16 = np.clip(np.rint(psd_np / psd_scales[:, None, None] * 32767.0), -32767, 32767).astype(np.int16)

    # Pack rest (NV, 4: xyz + partId) and norm (NV, 4: nx, ny, nz, 1.0)
    rest_np = np.column_stack([pos_np, part_np]).astype(np.float32)
    norm_np = np.column_stack([vnorm, np.ones(nv, dtype=np.float32)]).astype(np.float32)
    idx_flat = tris_np.reshape(-1).astype(np.uint32)

    # Write binary sections cleanly aligned to 4 bytes
    sections_bin = [
        ("rest", rest_np, "float32", 4),
        ("norm", norm_np, "float32", 4),
        ("uv", uv_np, "float32", 2),
        ("prt", prt_np, "float32", 4),
        ("joints", jnt_np, "uint8", 4),
        ("weights", wgt_np, "float32", 4),
        ("indices", idx_flat, "uint32", 1),
        ("adjOff", adj_off_np, "uint32", 1),
        ("adj", adj_np, "uint32", 1),
        ("cageMapIdx", cage_map_idx_np, "uint16", 4),
        ("cageMapWgt", cage_map_wgt_np, "float32", 4),
        ("psd", psd_i16, "int16", 3),
    ]

    bin_path = ASSETS_DIR / "pilot.bin"
    buf_meta = {}
    offset = 0
    with open(bin_path, "wb") as f:
        for name, arr, dtype_str, comps in sections_bin:
            raw = arr.tobytes()
            pad = (4 - (len(raw) % 4)) % 4
            f.write(raw)
            if pad:
                f.write(b"\x00" * pad)
            buf_meta[name] = {
                "byteOffset": offset,
                "byteLength": len(raw),
                "dtype": dtype_str,
                "components": comps,
                "count": int(arr.shape[0]) if arr.ndim > 1 else int(arr.size),
            }
            offset += len(raw) + pad

    # 14 canonical collision / self-AO capsules matching F_OFF.capsules
    capsules_def = [
        {"name": "pelvis_spine", "boneA": 1, "boneB": 3, "radius": 0.145},
        {"name": "spine_chest",  "boneA": 3, "boneB": 4, "radius": 0.160},
        {"name": "head_helmet",  "boneA": 5, "boneB": 6, "radius": 0.125},
        {"name": "harness_pack", "boneA": 2, "boneB": 4, "radius": 0.140},
        {"name": "upperarm_l",   "boneA": 7, "boneB": 9, "radius": 0.068},
        {"name": "forearm_l",    "boneA": 9, "boneB": 10, "radius": 0.052},
        {"name": "upperarm_r",   "boneA": 11, "boneB": 13, "radius": 0.068},
        {"name": "forearm_r",    "boneA": 13, "boneB": 14, "radius": 0.052},
        {"name": "thigh_l",      "boneA": 15, "boneB": 16, "radius": 0.092},
        {"name": "shin_l",       "boneA": 16, "boneB": 17, "radius": 0.068},
        {"name": "thigh_r",      "boneA": 18, "boneB": 19, "radius": 0.092},
        {"name": "shin_r",       "boneA": 19, "boneB": 20, "radius": 0.068},
        {"name": "armwing_l",    "boneA": 8, "boneB": 15, "radius": 0.075},
        {"name": "armwing_r",    "boneA": 12, "boneB": 18, "radius": 0.075},
    ]

    pilot_meta = {
        "vertexCount": int(nv),
        "triangleCount": int(nt),
        "indexCount": int(idx_flat.size),
        "boneCount": len(PILOT_BONES),
        "bones": PILOT_BONES,
        "boneParents": bone_parents,
        "boneRestPos": bone_rest_pos.tolist(),
        "parts": PILOT_PARTS,
        "kp": kp,
        "psdNames": psd_names,
        "psdScales": psd_scales.tolist(),
        "psdFormat": "int16_scaled",
        "cageNodeCount": len(cage_nodes),
        "cageEdgeCount": len(cage_edges),
        "cageNodes": cage_nodes,
        "cageEdges": cage_edges,
        "capsules": capsules_def,
        "buffers": buf_meta,
        "totalBytes": offset,
        "bakeSeconds": round(time.time() - t0, 2),
    }
    with open(ASSETS_DIR / "pilot.json", "w", encoding="utf-8") as f:
        json.dump(pilot_meta, f, separators=(",", ":"))

    return pilot_meta


# ============================================================================
# 6. High-Resolution Seamless CUDA PBR Textures, RGBM Skies, JONSWAP Waves & Blue Noise
# ============================================================================

def periodic_noise_cuda(res: int, freq: int, seed: int):
    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)
    grid = torch.rand((1, 1, freq, freq), generator=g, device=DEVICE)
    # Periodic pad by 1 then bicubic upsample for seamless tiling
    padded = torch.cat([grid, grid[:, :, :, :2]], dim=3)
    padded = torch.cat([padded, padded[:, :, :2, :]], dim=2)
    xs = torch.linspace(0.0, float(freq), res + 1, device=DEVICE)[:-1]
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    ix = torch.floor(xx).long()
    iy = torch.floor(yy).long()
    fx = xx - ix.float()
    fy = yy - iy.float()
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    p = padded[0, 0]
    a = p[iy, ix]
    b = p[iy, ix + 1]
    c = p[iy + 1, ix]
    d = p[iy + 1, ix + 1]
    return (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy


def periodic_fbm_cuda(res: int, base_freq: int, octaves: int, seed: int, persistence=0.52):
    acc = torch.zeros((res, res), dtype=torch.float32, device=DEVICE)
    amp = 1.0
    norm = 0.0
    freq = base_freq
    for o in range(octaves):
        acc = acc + amp * periodic_noise_cuda(res, freq, seed + o * 97)
        norm += amp
        amp *= persistence
        freq = min(res // 2, freq * 2)
    return acc / norm


def periodic_voronoi_cuda(res: int, cells: int, seed: int):
    """Seamless tileable 2D Worley/Voronoi returning (f1, f2 - f1 edge dist, cell_id)."""
    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)
    pts = torch.rand((cells, cells, 2), generator=g, device=DEVICE)
    xs = torch.linspace(0.0, float(cells), res + 1, device=DEVICE)[:-1]
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    ix = torch.floor(xx).long()
    iy = torch.floor(yy).long()
    fx = xx - ix.float()
    fy = yy - iy.float()

    d1 = torch.full((res, res), 1e6, device=DEVICE)
    d2 = torch.full((res, res), 1e6, device=DEVICE)
    cid = torch.zeros((res, res), device=DEVICE)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx = (ix + dx) % cells
            ny = (iy + dy) % cells
            p = pts[ny, nx]
            rx = dx + p[..., 0] - fx
            ry = dy + p[..., 1] - fy
            dist = torch.sqrt(rx * rx + ry * ry + 1e-8)
            better1 = dist < d1
            d2 = torch.where(better1, d1, torch.minimum(d2, dist))
            d1 = torch.where(better1, dist, d1)
            cid = torch.where(better1, (ny * cells + nx).float() / float(cells * cells), cid)
    return d1, d2 - d1, cid


def height_to_normal_rgba(h: torch.Tensor, strength: float):
    """Wrap-around Sobel normal map with height stored in alpha channel."""
    h_l = torch.roll(h, 1, dims=1)
    h_r = torch.roll(h, -1, dims=1)
    h_u = torch.roll(h, 1, dims=0)
    h_d = torch.roll(h, -1, dims=0)
    dx = (h_r - h_l) * strength
    dy = (h_d - h_u) * strength
    nz = torch.ones_like(dx)
    inv = torch.rsqrt(dx * dx + dy * dy + nz * nz)
    nx = -dx * inv * 0.5 + 0.5
    ny = -dy * inv * 0.5 + 0.5
    nz = nz * inv * 0.5 + 0.5
    h_n = (h - h.min()) / torch.clamp(h.max() - h.min(), min=1e-5)
    return torch.stack([nx, ny, nz, h_n], dim=-1)


def save_rgb_jpg(tensor_rgb: torch.Tensor, path: Path, quality=88):
    arr = (torch.clamp(tensor_rgb, 0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=quality, optimize=True)


def save_rgba_png(tensor_rgba: torch.Tensor, path: Path):
    arr = (torch.clamp(tensor_rgba, 0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", optimize=True, compress_level=9)


def bake_waves_texture(w_res=1024):
    """Tileable JONSWAP slope/height texture; must match groundNrmArr layer size (WingRenderer texture_2d_array)."""
    # 6. Phillips / JONSWAP Ocean Wave Spectrum (w_res x w_res CUDA 2D FFT, matches normal-array layer size) -> waves.png
    L = 64.0  # 64m tileable fjord wave patch
    g_acc = 9.81
    wind_v = 11.5
    wind_dir = torch.tensor([0.78, 0.62], device=DEVICE)
    kx = torch.fft.fftfreq(w_res, d=L / w_res, device=DEVICE) * 2.0 * math.pi
    ky = torch.fft.fftfreq(w_res, d=L / w_res, device=DEVICE) * 2.0 * math.pi
    kyy, kxx = torch.meshgrid(ky, kx, indexing="ij")
    k_mag = torch.sqrt(kxx * kxx + kyy * kyy)
    k_safe = torch.clamp(k_mag, min=1e-4)
    l_max = (wind_v * wind_v) / g_acc
    k_dot_w = (kxx * wind_dir[0] + kyy * wind_dir[1]) / k_safe
    # Phillips spectrum with JONSWAP peak enhancement + capillary damping
    phillips = (
        0.0085
        * torch.exp(-1.0 / ((k_safe * l_max) ** 2))
        / (k_safe ** 4)
        * (torch.clamp(k_dot_w, min=0.0) ** 2 + 0.15 * (k_dot_w ** 2))
        * torch.exp(-(k_safe * 0.08) ** 2)
    )
    phillips[0, 0] = 0.0
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(777)
    xi_r = torch.randn((w_res, w_res), generator=gen, device=DEVICE)
    xi_i = torch.randn((w_res, w_res), generator=gen, device=DEVICE)
    h_k = torch.complex(xi_r, xi_i) * torch.sqrt(phillips * 0.5)
    h_wave = torch.fft.ifft2(h_k).real
    dh_dx = torch.fft.ifft2(1j * kxx * h_k).real
    dh_dy = torch.fft.ifft2(1j * kyy * h_k).real
    # Normalize slopes & height into RGBA (RG = slope xy, B = nz, A = height)
    slope_scale = 2.8 / (torch.std(dh_dx) + 1e-6) * 0.22
    sx = torch.clamp(-dh_dx * slope_scale, -0.95, 0.95)
    sy = torch.clamp(-dh_dy * slope_scale, -0.95, 0.95)
    inv_n = torch.rsqrt(sx * sx + sy * sy + 1.0)
    h_norm = (h_wave - h_wave.min()) / torch.clamp(h_wave.max() - h_wave.min(), min=1e-6)
    waves_rgba = torch.stack([sx * inv_n * 0.5 + 0.5, sy * inv_n * 0.5 + 0.5, inv_n * 0.5 + 0.5, h_norm], dim=-1)
    save_rgba_png(waves_rgba, TEX_DIR / "waves.png")


def bake_all_pbr_textures():
    t0 = time.time()
    res = 1024

    # 0. Granite (Norwegian Lysefjord banded gneiss with dark water streaks & quartz flecks)
    w_x = periodic_fbm_cuda(res, 6, 4, 101)
    foliation = periodic_fbm_cuda(res, 8, 6, 102)
    grain = periodic_fbm_cuda(res, 64, 4, 103)
    _, cracks_g, _ = periodic_voronoi_cuda(res, 14, 104)
    crack_m = 1.0 - smoothstep_t(0.0, 0.075, cracks_g)
    # Vertical water runoff streaks
    xs = torch.linspace(0, 1, res, device=DEVICE)
    streak = periodic_fbm_cuda(res, 12, 4, 105)
    streak_v = streak.mean(dim=0, keepdim=True) * 0.65 + streak * 0.35
    h_gran = torch.clamp(0.55 * foliation + 0.25 * w_x + 0.20 * grain - 0.32 * crack_m, 0.0, 1.0)
    base_g = torch.tensor([0.36, 0.34, 0.32], device=DEVICE)
    dark_g = torch.tensor([0.16, 0.16, 0.17], device=DEVICE)
    warm_g = torch.tensor([0.46, 0.40, 0.34], device=DEVICE)
    alb_g = base_g + (warm_g - base_g) * foliation.unsqueeze(-1) + (dark_g - base_g) * (crack_m * 0.75 + streak_v * 0.28).unsqueeze(-1)
    alb_g = alb_g + (grain.unsqueeze(-1) - 0.5) * 0.14
    save_rgb_jpg(alb_g, TEX_DIR / "granite_d.jpg", quality=88)
    save_rgb_jpg(height_to_normal_rgba(h_gran, 14.0)[..., :3], TEX_DIR / "granite_n.jpg", quality=92)

    # 1. Cracked Rock (Vertical fjord cliff strata with tectonic fissures & yellow-green Nordic lichen)
    strata = periodic_fbm_cuda(res, 6, 5, 201)
    _, edge1, cid1 = periodic_voronoi_cuda(res, 10, 202)
    _, edge2, _ = periodic_voronoi_cuda(res, 24, 203)
    fissure = (1.0 - smoothstep_t(0.0, 0.09, edge1)) * 0.8 + (1.0 - smoothstep_t(0.0, 0.06, edge2)) * 0.4
    lichen = smoothstep_t(0.58, 0.78, periodic_fbm_cuda(res, 16, 5, 204)) * (1.0 - fissure)
    h_crk = torch.clamp(0.50 * strata + 0.35 * cid1 + 0.15 * periodic_fbm_cuda(res, 48, 3, 205) - 0.48 * fissure, 0.0, 1.0)
    col_rock = torch.tensor([0.28, 0.26, 0.24], device=DEVICE) + torch.tensor([0.15, 0.10, 0.06], device=DEVICE) * strata.unsqueeze(-1)
    col_lichen = torch.tensor([0.34, 0.39, 0.20], device=DEVICE)
    alb_crk = col_rock * (1.0 - fissure.unsqueeze(-1) * 0.72) * (1.0 - lichen.unsqueeze(-1) * 0.55) + col_lichen * (lichen.unsqueeze(-1) * 0.55)
    save_rgb_jpg(alb_crk, TEX_DIR / "cracked_rock_d.jpg", quality=88)
    save_rgb_jpg(height_to_normal_rgba(h_crk, 18.0)[..., :3], TEX_DIR / "cracked_rock_n.jpg", quality=92)

    # 2. Talus Scree (Multi-scale angular granite cobbles & dark gravel cavities)
    d1_a, ed_a, id_a = periodic_voronoi_cuda(res, 22, 301)
    d1_b, ed_b, id_b = periodic_voronoi_cuda(res, 54, 302)
    fine_s = periodic_fbm_cuda(res, 64, 4, 303)
    cobble_a = smoothstep_t(0.0, 0.14, ed_a) * (0.65 + 0.35 * (1.0 - d1_a))
    cobble_b = smoothstep_t(0.0, 0.12, ed_b) * (0.65 + 0.35 * (1.0 - d1_b))
    h_scr = torch.clamp(torch.maximum(cobble_a * 0.82, cobble_b * 0.62) + 0.18 * fine_s, 0.0, 1.0)
    shade = 0.22 + 0.20 * id_a + 0.12 * (fine_s - 0.5)
    alb_scr = torch.stack([shade * 1.04, shade * 1.00, shade * 0.96], dim=-1) * (0.45 + 0.55 * h_scr.unsqueeze(-1))
    save_rgb_jpg(alb_scr, TEX_DIR / "scree_d.jpg", quality=88)
    save_rgb_jpg(height_to_normal_rgba(h_scr, 16.0)[..., :3], TEX_DIR / "scree_n.jpg", quality=92)

    # 3. Alpine Tundra Moss & Heather (Nordic olive/rust cushions + dark peat + granite pebbles)
    tufts = periodic_fbm_cuda(res, 14, 6, 401)
    heather = periodic_fbm_cuda(res, 24, 5, 402)
    peb_d, peb_e, _ = periodic_voronoi_cuda(res, 32, 403)
    pebble = smoothstep_t(0.32, 0.14, peb_d) * smoothstep_t(0.55, 0.72, periodic_fbm_cuda(res, 10, 3, 404))
    h_mos = torch.clamp(0.65 * tufts + 0.25 * heather + 0.22 * pebble, 0.0, 1.0)
    c_moss = torch.tensor([0.16, 0.24, 0.11], device=DEVICE)
    c_rust = torch.tensor([0.32, 0.20, 0.11], device=DEVICE)
    c_peat = torch.tensor([0.10, 0.09, 0.07], device=DEVICE)
    c_peb = torch.tensor([0.36, 0.35, 0.34], device=DEVICE)
    alb_mos = c_peat + (c_moss - c_peat) * tufts.unsqueeze(-1)
    alb_mos = alb_mos + (c_rust - alb_mos) * smoothstep_t(0.45, 0.72, heather).unsqueeze(-1) * 0.65
    alb_mos = alb_mos * (1.0 - pebble.unsqueeze(-1)) + c_peb * pebble.unsqueeze(-1)
    save_rgb_jpg(alb_mos, TEX_DIR / "tundra_moss_d.jpg", quality=88)
    save_rgb_jpg(height_to_normal_rgba(h_mos, 12.0)[..., :3], TEX_DIR / "tundra_moss_n.jpg", quality=92)

    # 4. Wind-Carved Sastrugi Snow
    s_base = periodic_fbm_cuda(res, 6, 5, 501)
    s_wind = periodic_fbm_cuda(res, 12, 4, 502)
    # Anisotropic wind ripples along X
    s_ridge = torch.sin((torch.linspace(0, 12.0 * math.pi, res, device=DEVICE).unsqueeze(0) + s_wind * 5.0)) * 0.5 + 0.5
    s_grain = periodic_fbm_cuda(res, 96, 3, 503)
    h_snw = torch.clamp(0.55 * s_base + 0.32 * s_ridge + 0.13 * s_grain, 0.0, 1.0)
    alb_snw = torch.tensor([0.78, 0.83, 0.90], device=DEVICE) + torch.tensor([0.16, 0.14, 0.09], device=DEVICE) * h_snw.unsqueeze(-1)
    save_rgb_jpg(alb_snw, TEX_DIR / "snow_d.jpg", quality=88)
    save_rgb_jpg(height_to_normal_rgba(h_snw, 7.5)[..., :3], TEX_DIR / "snow_n.jpg", quality=92)

    # 5. Woven Ripstop Nylon (High-denier wingsuit fabric with orthogonal ripstop reinforcement grid!)
    grid_i = torch.arange(res, device=DEVICE)
    gy, gx = torch.meshgrid(grid_i, grid_i, indexing="ij")
    # Fine weave every 2 px + heavy ripstop reinforcement thread every 16 px
    fine_w = (torch.sin(gx.float() * math.pi) * torch.cos(gy.float() * math.pi) * 0.5 + 0.5) * 0.22
    rip_x = torch.exp(-(((gx % 16).float() - 0.5) ** 2) / 0.85)
    rip_y = torch.exp(-(((gy % 16).float() - 0.5) ** 2) / 0.85)
    rip_grid = torch.maximum(rip_x, rip_y)
    micro_crinkle = periodic_fbm_cuda(res, 16, 4, 601) * 0.14
    h_rip = torch.clamp(0.35 + fine_w + 0.42 * rip_grid + micro_crinkle, 0.0, 1.0)
    # Neutral light-grey weave albedo so pilot shader can tint cleanly into Alpine Crimson / Graphite / Slate!
    base_r = 0.80 + 0.12 * rip_grid - 0.06 * fine_w + (micro_crinkle - 0.07) * 0.35
    alb_rip = torch.stack([base_r, base_r, base_r * 1.01], dim=-1)
    save_rgb_jpg(alb_rip, TEX_DIR / "suit_ripstop_d.jpg", quality=90)
    save_rgb_jpg(height_to_normal_rgba(h_rip, 9.0)[..., :3], TEX_DIR / "suit_ripstop_n.jpg", quality=92)

    # 6. Phillips / JONSWAP ocean waves at the ground normal-array resolution
    bake_waves_texture(res)

    # 7. Equirectangular RGBM HDR Skies (2048x1024) for Fjord & Storm
    sky_w, sky_h = 2048, 1024
    u_s = (torch.arange(sky_w, dtype=torch.float32, device=DEVICE) + 0.5) / sky_w
    v_s = (torch.arange(sky_h, dtype=torch.float32, device=DEVICE) + 0.5) / sky_h
    vv, uu = torch.meshgrid(v_s, u_s, indexing="ij")
    az = uu * (2.0 * math.pi)
    el = (0.5 - vv) * math.pi  # +pi/2 zenith at top row, -pi/2 nadir at bottom
    sky_dirs = torch.stack([torch.sin(az) * torch.cos(el), torch.cos(az) * torch.cos(el), torch.sin(el)], dim=-1)

    for rid in ("fjord", "storm"):
        rad = eval_sky_cuda(sky_dirs, rid)
        # RGBM encoding (maxRange = 16.0): linearRGB = rgb * m * 16.0
        rgb_scaled = rad / 16.0
        m = torch.clamp(rgb_scaled.max(dim=-1, keepdim=True).values, 1e-4, 1.0)
        m = torch.ceil(m * 255.0) / 255.0
        rgb_enc = torch.clamp(rgb_scaled / m, 0.0, 1.0)
        sky_rgba = torch.cat([rgb_enc, m], dim=-1)
        save_rgba_png(sky_rgba, TEX_DIR / f"sky_{rid}.png")

    # 8. 64x64 Void-and-Cluster Tileable Spatiotemporal Blue Noise (4 independent channels!)
    bn_size = 64
    bn_rgba = np.zeros((bn_size, bn_size, 4), dtype=np.uint8)
    # Build periodic Gaussian kernel on CUDA for fast void-and-cluster
    gy_b = torch.arange(bn_size, device=DEVICE).float()
    gy_b = torch.minimum(gy_b, bn_size - gy_b)
    d2 = gy_b[:, None] ** 2 + gy_b[None, :] ** 2
    sigma = 1.9
    kernel = torch.exp(-d2 / (2.0 * sigma * sigma))

    for ch in range(4):
        rng = np.random.default_rng(1337 + ch * 101)
        # Phase 1: initial 10% binary pattern refined by swapping tightest cluster <-> largest void
        n_total = bn_size * bn_size
        n_init = n_total // 10
        pat = torch.zeros((bn_size, bn_size), dtype=torch.float32, device=DEVICE)
        init_idx = rng.choice(n_total, size=n_init, replace=False)
        pat.view(-1)[init_idx] = 1.0

        # Periodic energy via FFT convolution
        k_fft = torch.fft.rfft2(kernel)
        def energy(p):
            return torch.fft.irfft2(torch.fft.rfft2(p) * k_fft, s=(bn_size, bn_size))

        for _ in range(180):
            en = energy(pat)
            c_idx = torch.argmax(en - (1.0 - pat) * 1e6)
            pat.view(-1)[c_idx] = 0.0
            en2 = energy(pat)
            v_idx = torch.argmin(en2 + pat * 1e6)
            pat.view(-1)[v_idx] = 1.0
            if c_idx == v_idx:
                break

        # Phase 2 & 3: rank pixels into uniform [0..N-1] blue noise order
        ranks = np.zeros(n_total, dtype=np.int32)
        p_work = pat.clone()
        en = energy(p_work)
        for rank in range(n_init - 1, -1, -1):
            c_idx = int(torch.argmax(en - (1.0 - p_work) * 1e6).item())
            p_work.view(-1)[c_idx] = 0.0
            ranks[c_idx] = rank
            cy, cx = divmod(c_idx, bn_size)
            en = en - torch.roll(kernel, shifts=(cy, cx), dims=(0, 1))

        p_work = pat.clone()
        en = energy(p_work)
        for rank in range(n_init, n_total):
            v_idx = int(torch.argmin(en + p_work * 1e6).item())
            p_work.view(-1)[v_idx] = 1.0
            ranks[v_idx] = rank
            vy, vx = divmod(v_idx, bn_size)
            en = en + torch.roll(kernel, shifts=(vy, vx), dims=(0, 1))

        bn_rgba[:, :, ch] = np.clip(np.rint(ranks.reshape(bn_size, bn_size) / (n_total - 1) * 255.0), 0, 255).astype(np.uint8)

    Image.fromarray(bn_rgba, mode="RGBA").save(TEX_DIR / "bluenoise.png", format="PNG", optimize=True)
    return round(time.time() - t0, 2)


# ============================================================================
# 7. Manifest Generator
# ============================================================================

def write_manifest(stats: dict):
    files = {}
    total_bytes = 0
    for p in sorted(ASSETS_DIR.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(REPO_ROOT).as_posix()
            data = p.read_bytes()
            sz = len(data)
            total_bytes += sz
            files[rel] = {
                "bytes": sz,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    manifest = {
        "version": 1,
        "generatedBy": "pipeline/bake_all_gpu.py",
        "layoutVersion": RENDERER_LAYOUT_VERSION,
        "renderer": {"branch": "feat/render-shaders", "worldVertex": RENDERER_WORLD_LAYOUT, "pilotPsd": RENDERER_PSD_SHAPES,
                     "probes": "list {probes:[{p,c}]}", "skyRGBMRange": SKY_RGBM_RANGE},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "totalBytes": total_bytes,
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
            "sky": {
                "fjord": "assets/tex/sky_fjord.png",
                "storm": "assets/tex/sky_storm.png",
            },
            "skyEncoding": "rgbm_16",
            "skyRGBMRange": SKY_RGBM_RANGE,
            "blueNoise": "assets/tex/bluenoise.png",
        },
        "pilot": {
            "bin": "assets/pilot.bin",
            "json": "assets/pilot.json",
        },
        "worlds": {
            "fjord": {
                "bin": "assets/world_fjord.bin",
                "json": "assets/world_fjord.json",
                "probes": "assets/probes_fjord.json",
            },
            "storm": {
                "bin": "assets/world_storm.bin",
                "json": "assets/world_storm.json",
                "probes": "assets/probes_storm.json",
            },
        },
        "audio": [
            "assets/audio/wind_low.mp3",
            "assets/audio/wind_tear.mp3",
            "assets/audio/suit_flutter.mp3",
            "assets/audio/wall_whoosh.mp3",
            "assets/audio/waterfall.mp3",
            "assets/audio/rival_pass.mp3",
            "assets/audio/canopy_snatch.mp3",
            "assets/audio/canopy_fly.mp3",
            "assets/audio/hit_granite.mp3",
            "assets/audio/hit_scree.mp3",
            "assets/audio/scrape_suit.mp3",
        ],
        "stats": stats,
        "files": files,
    }
    with open(ASSETS_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


# ============================================================================
# 9. WingRenderer-Native Alignment (contract of origin/feat/render-shaders)
#    world.wgsl  WIn (56 B): p.xyz | n.xyz | matUV = (matId, u, v, wetness)
#                            | lightVis = (farSunVis, skyVis, cavity, wallFactor)
#    skin.wgsl   rest[N] (xyz, partId) | skinMap[2N] = (w4, joints4 as f32)
#                | cageMap[2N] = (cageIdx4 as f32, w4) | psd[KP=4][N] xyz delta,
#                  psd[i].w = trailing-edge weight, psd[N+i].w = span coordinate
#                | adjOff/adj = CSR (a, b) triangle pairs around each vertex
#    renderer.js normalizeWorld(json) / normalizePilot(arrays) / ProbeField list
#    flight_world.js rigFor(meta.joints, meta.parents) + Membrane(meta.cageNodes)
# ============================================================================
RENDERER_LAYOUT_VERSION = "wingrenderer-v1"
RENDERER_WORLD_LAYOUT = ["x", "y", "z", "nx", "ny", "nz", "matId", "u", "v", "wetness",
                         "farSunVis", "skyVis", "cavity", "wallFactor"]
RENDERER_PSD_SHAPES = ["inflation", "highAoaBillow", "gLoadFlatten", "flare"]
RENDERER_PSD_COLLAPSE = [
    {"wing_inflate_l": 1.0, "wing_inflate_r": 1.0, "leg_wing_inflate": 1.0, "canopy_cell_inflate": 1.0},
    {"trailing_billow_l": 1.0, "trailing_billow_r": 1.0, "trailing_billow_alt": 0.5, "pitch_camber_pos": 1.0},
    {"pitch_camber_neg": 1.0, "tuck_dive": 0.5},
    {"flare_bow": 1.0, "canopy_flare": 1.0},
]
SKY_RGBM_RANGE = 16.0
PROBE_LIST_S_STRIDE = 2  # every 20 m of arc length -> 1,275 list probes (bounded k-NN cost in ProbeField)
_NP_DT = {"float32": np.float32, "uint32": np.uint32, "uint16": np.uint16, "uint8": np.uint8, "int16": np.int16}


def trace_sky_and_cavity(tracer, pos, nrm, n_rays=64, cavity_reach=24.0, batch_verts=2048):
    """Cosine-weighted hemisphere visibility on CUDA against the canyon heightfield + arch SDF.
    skyVis = escaped fraction, cavity = 1 - fraction blocked within `cavity_reach` metres."""
    nv = pos.shape[0]
    sky = torch.empty(nv, dtype=torch.float32, device=DEVICE)
    cav = torch.empty(nv, dtype=torch.float32, device=DEVICE)
    idx = torch.arange(n_rays, dtype=torch.float32, device=DEVICE) + 0.5
    r_disk = torch.sqrt(idx / float(n_rays))
    phi = idx * (2.0 * math.pi / ((1.0 + math.sqrt(5.0)) * 0.5))
    local = torch.stack([r_disk * torch.cos(phi), r_disk * torch.sin(phi),
                         torch.sqrt(torch.clamp(1.0 - r_disk * r_disk, min=1e-4))], dim=-1)
    ts = [1.0, 2.5, 4.5, 7.5, 12.0, 18.0, 24.0, 34.0, 50.0, 72.0, 100.0, 140.0,
          195.0, 270.0, 370.0, 500.0, 680.0, 920.0, 1250.0, 1650.0]
    zup = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)
    xax = torch.tensor([1.0, 0.0, 0.0], device=DEVICE)
    for i0 in range(0, nv, batch_verts):
        i1 = min(nv, i0 + batch_verts)
        p = pos[i0:i1]
        n = nrm[i0:i1]
        b = i1 - i0
        ref = torch.where((torch.abs(n[:, 2]) < 0.95).unsqueeze(-1), zup.expand_as(n), xax.expand_as(n))
        t1 = torch.cross(ref, n, dim=-1)
        t1 = t1 / torch.clamp(torch.norm(t1, dim=-1, keepdim=True), min=1e-6)
        t2 = torch.cross(n, t1, dim=-1)
        d = (t1.unsqueeze(1) * local[None, :, 0:1] + t2.unsqueeze(1) * local[None, :, 1:2]
             + n.unsqueeze(1) * local[None, :, 2:3]).reshape(-1, 3)
        o = (p + n * 0.5).unsqueeze(1).expand(b, n_rays, 3).reshape(-1, 3)
        hit = torch.zeros(o.shape[0], dtype=torch.bool, device=DEVICE)
        near = torch.zeros_like(hit)
        for t in ts:
            q = o + d * t
            in_b = (q[:, 0] >= tracer.x_min) & (q[:, 0] <= tracer.x_max) & (q[:, 1] >= tracer.y_min) & (q[:, 1] <= tracer.y_max)
            hz = tracer.sample_field(tracer.z_map, q[:, 0], q[:, 1])
            h = in_b & (q[:, 2] < hz)
            na = (~hit) & (torch.abs(q[:, 1] - ARCH["s"]) < 55.0)
            if torch.any(na):
                h_arch = torch.zeros_like(hit)
                h_arch[na] = arch_sdf_t(q[na, 0], q[na, 1], q[na, 2]) < 0.0
                h = h | h_arch
            if t <= cavity_reach:
                near = near | (h & (~hit))
            hit = hit | h
        sky[i0:i1] = (~hit).float().view(b, n_rays).mean(dim=1)
        cav[i0:i1] = 1.0 - near.float().view(b, n_rays).mean(dim=1)
    return sky, cav


def align_world_for_renderer(run_id, tracer=None):
    json_path = ASSETS_DIR / f"world_{run_id}.json"
    bin_path = ASSETS_DIR / f"world_{run_id}.bin"
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if meta.get("layoutVersion") == RENDERER_LAYOUT_VERSION:
        print(f"  world_{run_id}: already {RENDERER_LAYOUT_VERSION}")
        return meta
    t0 = time.time()
    raw = bin_path.read_bytes()
    vc, ic = int(meta["vertexCount"]), int(meta["indexCount"])
    stride = int(meta.get("vertexFloats", 14))
    V = np.frombuffer(raw, dtype=np.float32, count=vc * stride, offset=int(meta["vertexByteOffset"])).reshape(vc, stride).copy()
    I = np.frombuffer(raw, dtype=np.uint32, count=ic, offset=int(meta["indexByteOffset"])).copy()
    col = {k: i for i, k in enumerate(meta["vertexLayout"])}
    if tracer is None:
        tracer = CudaCanyonRayTracer(run_id)
    pos = torch.from_numpy(V[:, 0:3].copy()).to(DEVICE)
    nrm = torch.from_numpy(V[:, 3:6].copy()).to(DEVICE)
    nrm = nrm / torch.clamp(torch.norm(nrm, dim=-1, keepdim=True), min=1e-6)
    sky, cav = trace_sky_and_cavity(tracer, pos, nrm)
    secs = meta.get("drawRanges") or meta.get("sections") or {}
    wall = torch.clamp((1.0 - nrm[:, 2]) * 1.6, 0.0, 1.0)
    if "terrain" in secs:
        a = int(secs["terrain"]["baseVertex"]); b = a + int(secs["terrain"]["vertexCount"])
        wf = raw_terrain_t(pos[a:b, 0], pos[a:b, 1])[3]
        wall[a:b] = torch.clamp(wf, 0.0, 1.0)
    if "arch" in secs:
        a = int(secs["arch"]["baseVertex"]); b = a + int(secs["arch"]["vertexCount"])
        wall[a:b] = 1.0
    if "sea" in secs:
        a = int(secs["sea"]["baseVertex"]); b = a + int(secs["sea"]["vertexCount"])
        wall[a:b] = 0.0; sky[a:b] = 1.0; cav[a:b] = 1.0
    out = np.column_stack([
        V[:, 0:3], nrm.cpu().numpy(),
        V[:, col["matId"]], V[:, col["u"]] / 64.0, V[:, col["s"]] / 64.0, V[:, col["wetness"]],
        np.clip(V[:, col["sunVis"]], 0.0, 1.0), sky.cpu().numpy(), cav.cpu().numpy(), wall.cpu().numpy(),
    ]).astype(np.float32)
    assert out.shape == (vc, 14) and np.isfinite(out).all()
    v_bytes, i_bytes = out.tobytes(), I.tobytes()
    with open(bin_path, "wb") as f:
        f.write(v_bytes)
        f.write(i_bytes)
    meta["drawRanges"] = meta.pop("sections", secs)
    meta.update({
        "layoutVersion": RENDERER_LAYOUT_VERSION,
        "bin": f"assets/world_{run_id}.bin",
        "vertexLayout": RENDERER_WORLD_LAYOUT,
        "vertexFloats": 14, "vertexStrideFloats": 14, "vertexStrideBytes": 56,
        "indexType": "uint32", "indexFormat": "uint32",
        "vertexByteOffset": 0, "vertexByteLength": len(v_bytes),
        "indexByteOffset": len(v_bytes), "indexByteLength": len(i_bytes),
        "totalBytes": len(v_bytes) + len(i_bytes),
        "buffers": {
            "vertices": {"byteOffset": 0, "byteLength": len(v_bytes), "dtype": "float32", "components": 14, "count": vc},
            "indices": {"byteOffset": len(v_bytes), "byteLength": len(i_bytes), "dtype": "uint32", "components": 1, "count": ic},
        },
        "renderer": {
            "shader": "src/shaders/world.wgsl WIn",
            "matUV": "(matId, u, v, wetness)",
            "lightVis": "(farSunVis, skyVis, cavity, wallFactor)",
            "matIds": {"0": "granite", "1": "scree", "2": "tundra", "3": "snow", "4": "sea (discarded; analytic sea plane)"},
            "uv": "u = lateral metres / 64, v = arc length s / 64",
        },
        "lightStats": {
            "farSunVisMean": round(float(out[:, 10].mean()), 4),
            "skyVisMean": round(float(out[:, 11].mean()), 4),
            "cavityMean": round(float(out[:, 12].mean()), 4),
            "wallFactorMean": round(float(out[:, 13].mean()), 4),
        },
        "alignSeconds": round(time.time() - t0, 2),
    })
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"))
    print(f"  world_{run_id}: renderer layout, {vc} verts, light {meta['lightStats']} ({meta['alignSeconds']}s)")
    return meta


def align_probes_for_renderer(run_id):
    path = ASSETS_DIR / f"probes_{run_id}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("layoutVersion") == RENDERER_LAYOUT_VERSION:
        print(f"  probes_{run_id}: already {RENDERER_LAYOUT_VERSION}")
        return doc
    u32 = np.frombuffer(base64.b64decode(doc["data"]), dtype=np.uint32)
    scale = np.ldexp(1.0, (u32 >> 27).astype(np.int32) - 24)
    rgb = np.stack([u32 & 511, (u32 >> 9) & 511, (u32 >> 18) & 511], axis=-1).astype(np.float64) * scale[:, None]
    n, us, hs = int(doc["n"]), list(doc["u"]), list(doc["h"])
    rgb = rgb.reshape(n, len(us), len(hs), 6, 3)
    s_grid = torch.arange(n, dtype=torch.float32, device=DEVICE) * float(doc["ds"]) + float(doc.get("s0", 0.0))
    ss, uu, hh = torch.meshgrid(s_grid, torch.tensor(us, device=DEVICE), torch.tensor(hs, device=DEVICE), indexing="ij")
    sp = spine_at_t(ss.reshape(-1))
    px = sp["x"] + sp["rx"] * uu.reshape(-1)
    py = sp["y"] + sp["ry"] * uu.reshape(-1)
    tz = raw_terrain_t(px, py)[0]
    pz = torch.maximum(tz, sp["zFloor"]) + hh.reshape(-1)
    P3 = torch.stack([px, py, pz], dim=-1).view(n, len(us), len(hs), 3).cpu().numpy()
    probes = []
    for si in range(0, n, PROBE_LIST_S_STRIDE):
        for ui in range(len(us)):
            for hi in range(len(hs)):
                probes.append({
                    "p": [round(float(v), 2) for v in P3[si, ui, hi]],
                    "c": [round(float(v), 5) for v in rgb[si, ui, hi].reshape(-1)],
                })
    doc.update({
        "layoutVersion": RENDERER_LAYOUT_VERSION,
        "probeListStrideS": PROBE_LIST_S_STRIDE,
        "probeCount": len(probes),
        "renderer": {"consumer": "renderer.js ProbeField list mode {probes:[{p,c}]}",
                     "units": "diffuse-radiance-equivalent (E/pi)", "dirs": doc.get("dirs")},
        "probes": probes,
    })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
    mean_dir = rgb.mean(axis=(0, 1, 2)).mean(axis=-1)
    print(f"  probes_{run_id}: {len(probes)} list probes; mean radiance per dir {np.round(mean_dir, 4).tolist()}")
    return doc


def align_pilot_for_renderer():
    json_path, bin_path = ASSETS_DIR / "pilot.json", ASSETS_DIR / "pilot.bin"
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if meta.get("layoutVersion") == RENDERER_LAYOUT_VERSION:
        print(f"  pilot: already {RENDERER_LAYOUT_VERSION}")
        return meta
    t0 = time.time()
    raw = bin_path.read_bytes()

    def sec(name):
        b = meta["buffers"][name]
        dt = np.dtype(_NP_DT[b["dtype"]])
        return np.frombuffer(raw, dtype=dt, count=int(b["byteLength"]) // dt.itemsize, offset=int(b["byteOffset"])).copy()

    N = int(meta["vertexCount"])
    rest = sec("rest").reshape(N, 4).astype(np.float32)
    joints = sec("joints").reshape(N, 4).astype(np.float32)
    weights = sec("weights").reshape(N, 4).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    indices = sec("indices").astype(np.uint32)
    cmi = sec("cageMapIdx").reshape(N, 4).astype(np.float32)
    cmw = sec("cageMapWgt").reshape(N, 4).astype(np.float32)
    kp24 = int(meta["kp"])
    names24 = list(meta["psdNames"])
    scales24 = np.asarray(meta["psdScales"], dtype=np.float32)
    psd24_i16 = sec("psd").reshape(kp24, N, 3)

    # --- collapse the 24 baked PSD bases into the renderer's 4 aerodynamic shapes (CUDA)
    p24 = torch.from_numpy(psd24_i16.astype(np.float32)).to(DEVICE) * torch.from_numpy(scales24 / 32767.0).to(DEVICE)[:, None, None]
    psd4 = torch.zeros((4, N, 4), dtype=torch.float32, device=DEVICE)
    for k, mix in enumerate(RENDERER_PSD_COLLAPSE):
        for nm, wgt in mix.items():
            if nm in names24:
                psd4[k, :, :3] += p24[names24.index(nm)] * wgt
    # trailing-edge weight + span coordinate from the 480-node cage (uv = span, chord)
    node_uv = torch.tensor([c.get("uv", [0.0, 0.0]) for c in meta["cageNodes"]], dtype=torch.float32, device=DEVICE)
    ci = torch.from_numpy(cmi).to(DEVICE).long().clamp(0, node_uv.shape[0] - 1)
    cw = torch.from_numpy(cmw).to(DEVICE)
    wsum = cw.sum(dim=1)
    has = wsum > 1e-4
    span = (node_uv[ci, 0] * cw).sum(dim=1) / torch.clamp(wsum, min=1e-6)
    chord = (node_uv[ci, 1] * cw).sum(dim=1) / torch.clamp(wsum, min=1e-6)
    part = torch.from_numpy(rest[:, 3].copy()).to(DEVICE)
    membrane = (part == 1.0) | (part == 2.0) | (part == 7.0)
    tt = torch.clamp((chord - 0.6) / 0.4, 0.0, 1.0)
    psd4[0, :, 3] = torch.where(has & membrane, tt * tt * (3.0 - 2.0 * tt), torch.zeros_like(tt))
    psd4[1, :, 3] = torch.where(has, span, torch.zeros_like(span))

    # --- CSR adjacency of (a, b) triangle pairs around each vertex (renderer buildAdjacency order)
    tri = torch.from_numpy(indices.astype(np.int64)).to(DEVICE).view(-1, 3)
    owner = torch.cat([tri[:, 0], tri[:, 1], tri[:, 2]])
    pa = torch.cat([tri[:, 1], tri[:, 2], tri[:, 0]])
    pb = torch.cat([tri[:, 2], tri[:, 0], tri[:, 1]])
    tri_id = torch.arange(tri.shape[0], device=DEVICE).repeat(3)
    order = torch.argsort(owner * (tri.shape[0] + 1) + tri_id)
    adj = torch.stack([pa[order], pb[order]], dim=1).reshape(-1).to(torch.int64)
    cnt = torch.bincount(owner, minlength=N) * 2
    adj_off = torch.zeros(N + 1, dtype=torch.int64, device=DEVICE)
    adj_off[1:] = torch.cumsum(cnt, dim=0)

    sections_bin = [
        ("rest", rest, "float32", 4),
        ("skinMap", np.concatenate([weights, joints], axis=1).astype(np.float32), "float32", 8),
        ("cageMap", np.concatenate([cmi, cmw], axis=1).astype(np.float32), "float32", 8),
        ("psd", psd4.reshape(4 * N, 4).cpu().numpy().astype(np.float32), "float32", 4),
        ("indices", indices, "uint32", 1),
        ("adjOff", adj_off.cpu().numpy().astype(np.uint32), "uint32", 1),
        ("adj", adj.cpu().numpy().astype(np.uint32), "uint32", 1),
        ("psd24", psd24_i16.reshape(kp24 * N, 3).astype(np.int16), "int16", 3),
    ]
    buf_meta, offset = {}, 0
    with open(bin_path, "wb") as f:
        for name, arr, dtype_str, comps in sections_bin:
            data = np.ascontiguousarray(arr).tobytes()
            pad = (16 - (len(data) % 16)) % 16
            f.write(data)
            if pad:
                f.write(b"\x00" * pad)
            buf_meta[name] = {"byteOffset": offset, "byteLength": len(data), "dtype": dtype_str,
                              "components": comps, "count": int(arr.shape[0]) if arr.ndim > 1 else int(arr.size)}
            offset += len(data) + pad
    jxyz = [[float(v) for v in j] for j in meta["boneRestPos"]]
    cage_info = meta["cageNodes"]
    new_meta = {
        "layoutVersion": RENDERER_LAYOUT_VERSION,
        "bin": "assets/pilot.bin",
        "vertexCount": N,
        "triangleCount": int(meta["triangleCount"]),
        "indexCount": int(indices.size),
        "boneCount": len(PILOT_BONES),
        "bones": meta["bones"],
        "boneParents": meta["boneParents"],
        "parents": meta["boneParents"],
        "boneRestPos": jxyz,
        "joints": jxyz,
        "bindJoints": [v for j in jxyz for v in j],
        "anchor": jxyz[21],
        "parts": meta["parts"],
        "kp": 4,
        "psdShapes": RENDERER_PSD_SHAPES,
        "psdCollapse": RENDERER_PSD_COLLAPSE,
        "psdW": {"psd[i].w": "trailingEdgeWeight", "psd[N+i].w": "spanCoord"},
        "psd24": {"buffer": "psd24", "names": names24, "scales": scales24.tolist(), "format": "int16_scaled"},
        "cageCount": len(cage_info),
        "cageNodeCount": len(cage_info),
        "cageNodes": [round(float(v), 6) for c in cage_info for v in c["pos"]],
        "cageNodeInfo": cage_info,
        "cageEdgeCount": int(meta.get("cageEdgeCount", len(meta.get("cageEdges", [])))),
        "cageEdges": meta.get("cageEdges", []),
        "capsules": meta.get("capsules", []),
        "buffers": buf_meta,
        "totalBytes": offset,
        "renderer": {
            "shader": "src/shaders/skin.wgsl",
            "rest": "xyz bind pose (+Y head, +X right, +Z back), w partId",
            "skinMap": "[2i] weights4, [2i+1] bone indices4 (f32)",
            "cageMap": "[2i] cage node indices4 (f32), [2i+1] weights4",
            "psd": "KP=4 x N vec4: xyz delta; psd[i].w trailing-edge, psd[N+i].w span",
            "adj": "CSR (a, b) pairs of triangles (i, a, b) around vertex i",
        },
        "bakeSeconds": meta.get("bakeSeconds"),
        "alignSeconds": round(time.time() - t0, 2),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(new_meta, f, separators=(",", ":"))
    print(f"  pilot: renderer layout, {N} verts, adj {int(adj.numel())}, te>0 {int((psd4[0, :, 3] > 0).sum())}, {offset/1e6:.2f} MB ({new_meta['alignSeconds']}s)")
    return new_meta


def align_assets_for_renderer(stats=None):
    t0 = time.time()
    print("[bake_all_gpu] Aligning assets to the WingRenderer contract (feat/render-shaders)...")
    for rid in ("fjord", "storm"):
        tracer = CudaCanyonRayTracer(rid)
        w = align_world_for_renderer(rid, tracer)
        align_probes_for_renderer(rid)
        if stats is not None:
            stats.setdefault(f"world_{rid}", {}).update({"verts": w["vertexCount"], "tris": w["indexCount"] // 3, "bytes": w["totalBytes"]})
        del tracer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    p = align_pilot_for_renderer()
    if stats is not None:
        stats.setdefault("pilot", {}).update({"verts": p["vertexCount"], "tris": p["triangleCount"], "bytes": p["totalBytes"], "cageNodes": p["cageCount"]})
    try:
        nrm_size = Image.open(TEX_DIR / "granite_n.jpg").size
        if Image.open(TEX_DIR / "waves.png").size != nrm_size:
            bake_waves_texture(nrm_size[0])
            print(f"  waves.png re-synthesized at {nrm_size[0]}x{nrm_size[1]} (texture_2d_array layer match)")
    except FileNotFoundError:
        pass
    if stats is not None:
        stats["alignSeconds"] = round(time.time() - t0, 2)
    return stats


def align_only():
    man_path = ASSETS_DIR / "manifest.json"
    stats = json.loads(man_path.read_text(encoding="utf-8")).get("stats", {}) if man_path.exists() else {}
    align_assets_for_renderer(stats)
    manifest = write_manifest(stats)
    print(f"[bake_all_gpu] align-only DONE | assets total: {manifest['totalBytes']/1e6:.2f} MB")


def main():
    t_start = time.time()
    print(f"[bake_all_gpu] Running on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    stats = {}

    for run_id in ("fjord", "storm"):
        t_r = time.time()
        print(f"[bake_all_gpu] Building CUDA ray-tracer & heightfield for '{run_id}'...")
        tracer = CudaCanyonRayTracer(run_id)
        print(f"  heightfield ready in {time.time() - t_r:.2f}s; baking world mesh + vertex GI...")
        w_meta = build_world_geometry(run_id, tracer)
        print(f"  world_{run_id}.bin: {w_meta['vertexCount']} verts, {w_meta['indexCount']//3} tris, {w_meta['totalBytes']/1e6:.2f} MB ({w_meta['bakeSeconds']}s)")

        t_p = time.time()
        probes_rgb = tracer.bake_probes(n_slices=425, ds=10.0, u_vals=(-45.0, 0.0, 45.0), h_vals=(4.0, 36.0), n_rays=160)
        probes_u32 = encode_rgb9e5_u32(probes_rgb)
        b64_data = base64.b64encode(probes_u32.tobytes()).decode("ascii")
        probes_doc = {
            "runId": run_id,
            "format": "rgb9e5_u32_b64",
            "s0": 0.0,
            "ds": 10.0,
            "n": 425,
            "u": [-45.0, 0.0, 45.0],
            "h": [4.0, 36.0],
            "dirs": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
            "layout": "[s][u][h][dir]",
            "countU32": int(probes_u32.size),
            "data": b64_data,
        }
        with open(ASSETS_DIR / f"probes_{run_id}.json", "w", encoding="utf-8") as f:
            json.dump(probes_doc, f, separators=(",", ":"))
        print(f"  probes_{run_id}.json: 2,550 6-dir probes ({len(b64_data)/1024:.1f} KB b64) in {time.time() - t_p:.2f}s")
        stats[f"world_{run_id}"] = {"verts": w_meta["vertexCount"], "tris": w_meta["indexCount"] // 3, "bytes": w_meta["totalBytes"]}

    print("[bake_all_gpu] Building articulated Wingsuit Pilot + 7-Cell Canopy + CUDA PRT + 480-node Cloth Cage...")
    p_meta = build_pilot_and_canopy()
    print(f"  pilot.bin: {p_meta['vertexCount']} verts, {p_meta['triangleCount']} tris, {p_meta['cageNodeCount']} cage nodes, {p_meta['totalBytes']/1e6:.2f} MB ({p_meta['bakeSeconds']}s)")
    stats["pilot"] = {"verts": p_meta["vertexCount"], "tris": p_meta["triangleCount"], "bytes": p_meta["totalBytes"], "cageNodes": p_meta["cageNodeCount"]}

    print("[bake_all_gpu] Synthesizing 1024x1024 CUDA PBR textures, 2048x1024 RGBM skies, JONSWAP waves & blue noise...")
    tex_sec = bake_all_pbr_textures()
    print(f"  textures baked in {tex_sec:.2f}s")
    stats["texturesSeconds"] = tex_sec
    align_assets_for_renderer(stats)
    stats["totalBakeSeconds"] = round(time.time() - t_start, 2)

    manifest = write_manifest(stats)
    print(f"[bake_all_gpu] DONE in {stats['totalBakeSeconds']:.2f}s | assets total (pre-audio): {manifest['totalBytes']/1e6:.2f} MB")


if __name__ == "__main__":
    import sys
    if "--align-only" in sys.argv:
        align_only()
    else:
        main()
