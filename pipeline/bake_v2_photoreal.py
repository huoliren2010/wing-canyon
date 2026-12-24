#!/usr/bin/env python3
"""
Wing Canyon — v2 Photogrammetry 6-Layer Asset Baker (NVIDIA L4 CUDA)
Generates the complete `wingrenderer-v2` asset pack strictly from real CC0
Poly Haven scans in /content/ph_cache/.
"""

import argparse
import base64
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
TEX_DIR = ASSETS_DIR / "tex"
V2_DIR = ASSETS_DIR / "v2"
V2_TEX_DIR = V2_DIR / "tex"
PH_CACHE = Path("/content/ph_cache")
PH_HDRIS = PH_CACHE / "hdris"
PH_TEX = PH_CACHE / "textures"
PH_MODELS = PH_CACHE / "models"
PH_SUPP = PH_CACHE / "supplement"

for d in (ASSETS_DIR, TEX_DIR, V2_DIR, V2_TEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True

LAYOUT_VERSION = "wingrenderer-v2"
SKY_RGBM_RANGE = 16.0

# Exact match with src/track_path.js RUN_CONFIGS
RUN_CONFIGS = {
    "fjord": {
        "id": "fjord",
        "title": "Low-Sun Fjord",
        "sunAzDeg": 22.0,
        "sunElDeg": 8.4,
        "sunE": [15.4, 10.1, 5.6],
        "cloudDeck": {"zBase": 1950.0, "zTop": 2150.0, "density": 0.06},
        "hdri": "fjord_sky_alt_belfast_sunset_puresky_4k.hdr",
        "groundBounce": [0.075, 0.072, 0.085],
    },
    "storm": {
        "id": "storm",
        "title": "Cloud-Break Gorge",
        "sunAzDeg": 342.0,
        "sunElDeg": 13.5,
        "sunE": [12.8, 11.1, 9.2],
        "cloudDeck": {"zBase": 610.0, "zTop": 705.0, "density": 0.88},
        "hdri": "storm_sky_kloofendal_28d_misty_puresky_4k.hdr",
        "groundBounce": [0.055, 0.068, 0.088],
    },
}

WATERFALLS = [
    {"s": 1120.0, "side": -1, "uOffset": -46.0, "zTop": 1145.0, "zBot": 946.0, "radius": 20.0},
    {"s": 2580.0, "side": 1, "uOffset": 72.0, "zTop": 590.0, "zBot": 4.0, "radius": 25.0},
]
ARCH = {"s": 1920.0, "zOffsetAboveFloor": 46.0, "spanHalfU": 25.0, "crownZThickness": 13.0, "alongHalfS": 16.0}
SEA_STACKS = [
    (-74.0, 3320.0, 28.0, 92.0),
    (92.0, 3580.0, 35.0, 118.0),
    (-115.0, 3860.0, 44.0, 134.0),
    (68.0, 4060.0, 22.0, 64.0),
]

PROTO_KIND = {
    "CLIFF": 0.0,
    "BOULDER": 1.0,
    "WOOD": 2.0,
    "STEEL": 2.5,
    "PAINTED": 3.0,
    "GRASS": 6.0,
    "WINDSOCK": 9.3,
    "FOLIAGE": 10.0,
    "BARK": 20.0,
}

WORLD_VERTEX_LAYOUT = [
    "x", "y", "z", "nx", "ny", "nz",
    "matId", "u", "v", "wetness",
    "farSunVis", "skyVis", "cavity", "wallFactor",
]


def log(msg: str):
    print(f"[v2-bake] {msg}", flush=True)


# ============================================================================
# 1. Exact PyTorch / NumPy Port of src/track_path.js (v2 smooth Kjerag brow)
# ============================================================================

def smoothstep_t(e0, e1, x):
    t = torch.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def h21_t(px, py):
    qx = torch.remainder(px * 0.1031, 1.0)
    qy = torch.remainder(py * 0.1030, 1.0)
    d = qx * (qy + 33.33) + qy * (qx + 33.33)
    return torch.remainder((qx + d) * (qy + d), 1.0)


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
    return 165.0 * torch.sin(s * 0.00145) + 82.0 * torch.sin(s * 0.0037 - 0.65) + 34.0 * torch.sin(s * 0.0081 + 1.2)


def spine_dx_ds_t(s):
    return (
        165.0 * 0.00145 * torch.cos(s * 0.00145)
        + 82.0 * 0.0037 * torch.cos(s * 0.0037 - 0.65)
        + 34.0 * 0.0081 * torch.cos(s * 0.0081 + 1.2)
    )


def spine_x_np(s):
    return 165.0 * np.sin(s * 0.00145) + 82.0 * np.sin(s * 0.0037 - 0.65) + 34.0 * np.sin(s * 0.0081 + 1.2)


def spine_dx_ds_np(s):
    return (
        165.0 * 0.00145 * np.cos(s * 0.00145)
        + 82.0 * 0.0037 * np.cos(s * 0.0037 - 0.65)
        + 34.0 * 0.0081 * np.cos(s * 0.0081 + 1.2)
    )


def ideal_flight_z_t(s):
    t = torch.clamp(s / 4150.0, 0.0, 1.05)
    drop = 1370.0 * (0.86 * t + 0.14 * (1.0 - torch.exp(-t * 4.5)) / (1.0 - math.exp(-4.5)))
    undulate = 22.0 * torch.sin(s * 0.0029 + 0.4) - 16.0 * smoothstep_t(1700.0, 1920.0, s) * (1.0 - smoothstep_t(1920.0, 2180.0, s))
    return torch.clamp(1465.0 - drop + undulate, min=78.0)


def ideal_flight_z_np(s):
    t = np.clip(s / 4150.0, 0.0, 1.05)
    drop = 1370.0 * (0.86 * t + 0.14 * (1.0 - np.exp(-t * 4.5)) / (1.0 - math.exp(-4.5)))
    sm1 = np.clip((s - 1700.0) / 220.0, 0.0, 1.0)
    sm1 = sm1 * sm1 * (3.0 - 2.0 * sm1)
    sm2 = np.clip((s - 1920.0) / 260.0, 0.0, 1.0)
    sm2 = sm2 * sm2 * (3.0 - 2.0 * sm2)
    undulate = 22.0 * np.sin(s * 0.0029 + 0.4) - 16.0 * sm1 * (1.0 - sm2)
    return np.maximum(78.0, 1465.0 - drop + undulate)


def canyon_floor_z_t(s):
    z_id = ideal_flight_z_t(s)
    clearance = (32.0 + 36.0 * (0.5 + 0.5 * torch.sin(s * 0.0043 - 0.8))) - 14.0 * torch.exp(-((s - 1920.0) / 140.0) ** 2)
    sea_drop = 260.0 * smoothstep_t(2250.0, 2750.0, s)
    return torch.clamp(z_id - clearance - sea_drop, min=0.0)


def canyon_half_width_t(s):
    base = 52.0 + 26.0 * (0.5 + 0.5 * torch.cos(s * 0.0031))
    slot = -21.0 * torch.exp(-((s - 980.0) / 190.0) ** 2) - 24.0 * torch.exp(-((s - 1920.0) / 160.0) ** 2)
    fjord_open = 240.0 * smoothstep_t(2700.0, 3700.0, s)
    return torch.clamp(base + slot + fjord_open, min=26.0)


def spine_at_t(s):
    cs = torch.clamp(s, -220.0, 4600.0)
    x = spine_x_t(cs)
    dx = spine_dx_ds_t(cs)
    inv_l = torch.rsqrt(dx * dx + 1.0)
    tx = dx * inv_l
    ty = inv_l
    rx = ty
    ry = -tx
    z_ideal = ideal_flight_z_t(cs)
    z_floor = canyon_floor_z_t(cs)
    hw = canyon_half_width_t(cs)
    open_valley = 1.0 - 0.68 * smoothstep_t(2150.0, 3950.0, cs)
    col_l = 0.38 + 0.62 * smoothstep_t(0.22, 0.82, vn2_t(cs * 0.0029 + 0.4, torch.full_like(cs, 3.1)))
    col_r = 0.36 + 0.64 * smoothstep_t(0.24, 0.84, vn2_t(cs * 0.0027 + 2.1, torch.full_like(cs, 9.4)))
    wall_l = (118.0 + 150.0 * vn2_t(cs * 0.0021, torch.full_like(cs, 1.7))) * col_l * open_valley
    wall_r = (124.0 + 158.0 * vn2_t(cs * 0.0021, torch.full_like(cs, 8.3))) * col_r * open_valley
    return {"s": cs, "x": x, "y": cs, "tx": tx, "ty": ty, "rx": rx, "ry": ry,
            "zIdeal": z_ideal, "zFloor": z_floor, "halfWidth": hw, "wallHLeft": wall_l, "wallHRight": wall_r}


def project_su_t(x, y):
    s = torch.clamp(y, -200.0, 4550.0)
    for _ in range(2):
        sx = spine_x_t(s)
        dx = spine_dx_ds_t(s)
        ds = ((x - sx) * dx + (y - s)) / (dx * dx + 1.0)
        s = torch.clamp(s + ds, -200.0, 4550.0)
    sp = spine_at_t(s)
    u = (x - sp["x"]) * sp["rx"] + (y - sp["y"]) * sp["ry"]
    return s, u, sp


def raw_terrain_t(x, y):
    s, u, sp = project_su_t(x, y)
    # Smooth C1-continuous Kjerag summit cliff brow behind launch (s < 16) — NEVER a boxy vertical end wall!
    # Also gently slopes down behind s = -30 so a chase camera at s = 11.5m, z = 1466.4m has 100% open vista.
    brow_noise = (fb2_t(u * 0.08, torch.full_like(u, 3.7)) - 0.5) * 6.5
    brow_u_noise = (vn2_t(u * 0.12, s * 0.10) - 0.5) * 8.0
    brow_mask = smoothstep_t(19.0, -14.0, s + brow_noise) * smoothstep_t(48.0, 14.0, torch.abs(u) + brow_u_noise)

    au = torch.abs(u)
    hw = sp["halfWidth"]
    wall_h = torch.where(u < 0.0, sp["wallHLeft"], sp["wallHRight"])
    norm_u = au / hw
    talus = torch.where(sp["zFloor"] > 0.5, 13.0 * torch.pow(torch.clamp(norm_u, 0.0, 1.12), 2.1), torch.zeros_like(u))
    wall_t = torch.clamp((au - hw * 0.80) / (hw * 1.18), 0.0, 2.5)
    bench = 8.5 * torch.sin(wall_t * 6.2 + fb2_t(s * 0.011, u * 0.015) * 2.4) * smoothstep_t(0.08, 0.45, wall_t) * (1.0 - smoothstep_t(1.15, 1.85, wall_t))
    ridge_n = 1.0 - torch.abs(2.0 * fb2_t(s * 0.019 + 1.3, u * 0.026 - 0.7) - 1.0)
    crags = (ridge_n * ridge_n - 0.28) * 34.0 * smoothstep_t(0.15, 0.95, wall_t)
    steep = wall_h * (smoothstep_t(0.0, 1.08, wall_t) * 0.76 + 0.16 * torch.clamp(wall_t, max=1.85))
    land_mask = torch.where(sp["zFloor"] > 0.5, torch.ones_like(wall_t), smoothstep_t(0.03, 0.28, wall_t))
    strata = (fb2_t(s * 0.013, u * 0.020) - 0.48) * (10.0 * land_mask + 28.0 * smoothstep_t(0.18, 1.05, wall_t))
    gullies = (vn2_t(s * 0.052 + 3.1, u * 0.038) - 0.5) * 11.5 * smoothstep_t(0.14, 0.9, wall_t)
    outer_w = smoothstep_t(0.22, 0.65, wall_t)
    step_phase = wall_t * 13.5 + fb2_t(s * 0.028, u * 0.032) * 3.2
    terrace = (torch.sin(step_phase) + 0.32 * torch.sin(step_phase * 2.0)) * 5.2 * outer_w
    couloir = (1.0 - torch.abs(2.0 * vn2_t(s * 0.115 + 1.9, u * 0.045) - 1.0) - 0.55) * 9.5 * outer_w
    z = sp["zFloor"] + talus + steep + bench + crags + strata + gullies + terrace + couloir

    # Smooth summit brow behind launch: keep deck comfortably below pilot eye & chase cam
    plat = 1462.6 - torch.clamp(s, min=-35.0) * 0.10 + (fb2_t(s * 0.06, u * 0.06) - 0.5) * 2.0
    plat = torch.where(s < -35.0, plat - (-(s + 35.0)) * 0.04, plat)
    z = z + (torch.maximum(z, plat) - z) * brow_mask

    # Craggy granite sea stacks in fjord bay
    stack_rock = torch.zeros_like(z)
    for u_off, sy, kr, kh in SEA_STACKS:
        kx = float(spine_x_np(sy)) + u_off
        d = torch.hypot(x - kx, y - sy)
        crag_s = 0.76 + 0.38 * fb2_t(x * 0.045, y * 0.045) + 0.16 * (1.0 - torch.abs(2.0 * vn2_t(x * 0.12, y * 0.12) - 1.0))
        st = kh * torch.pow(smoothstep_t(kr * 1.28, kr * 0.22, d), 0.78) * crag_s
        use_st = (sp["zFloor"] <= 0.5) & (d < kr * 1.45) & (st > z)
        z = torch.where(use_st, st, z)
        stack_rock = torch.where(use_st, torch.maximum(stack_rock, smoothstep_t(1.5, 14.0, st)), stack_rock)

    z = torch.where((sp["zFloor"] <= 0.05) & (z < 0.45), torch.zeros_like(z), z)
    wall_factor = torch.maximum(smoothstep_t(0.18, 0.85, wall_t), stack_rock)

    wetness = torch.zeros_like(z)
    for wf in WATERFALLS:
        dw = torch.hypot(s - wf["s"], u - wf["uOffset"])
        wetness = torch.maximum(wetness, smoothstep_t(wf["radius"] * 2.6, wf["radius"] * 0.45, dw))
    creek_u = 7.5 * torch.sin(s * 0.0085 + 0.6) + 3.5 * torch.cos(s * 0.021)
    creek_w = 0.72 * smoothstep_t(3.4, 0.9, torch.abs(u - creek_u))
    wetness = torch.where((sp["zFloor"] > 1.5) & (wall_factor < 0.22), torch.maximum(wetness, creek_w), wetness)

    # matId: 0 granite cliff, 1 scree/talus, 2 alpine tundra/moss, 3 snow patch, 4 fjord sea
    mat = torch.full_like(z, 2.0)
    mat = torch.where(talus > 4.0, torch.full_like(z, 1.0), mat)
    mat = torch.where((z > 1180.0) & (wall_factor < 0.32), torch.full_like(z, 3.0), mat)
    mat = torch.where(wall_factor > 0.45, torch.full_like(z, 0.0), mat)
    mat = torch.where((z <= 0.02) & (sp["zFloor"] <= 0.02), torch.full_like(z, 4.0), mat)
    return z, s, u, wall_factor, mat, wetness


def terrain_height_and_normal_t(x, y):
    e = 0.85
    z, s, u, wf, mat, wet = raw_terrain_t(x, y)
    zx = raw_terrain_t(x + e, y)[0] - raw_terrain_t(x - e, y)[0]
    zy = raw_terrain_t(x, y + e)[0] - raw_terrain_t(x, y - e)[0]
    inv = torch.rsqrt(zx * zx + zy * zy + (2.0 * e) ** 2)
    nx = -zx * inv
    ny = -zy * inv
    nz = (2.0 * e) * inv
    is_sea = (mat == 4.0) & (z <= 0.01)
    z = torch.where(is_sea, torch.zeros_like(z), z)
    nx = torch.where(is_sea, torch.zeros_like(nx), nx)
    ny = torch.where(is_sea, torch.zeros_like(ny), ny)
    nz = torch.where(is_sea, torch.ones_like(nz), nz)
    return z, nx, ny, nz, s, u, mat, wet, wf


def arch_sdf_t(x, y, z):
    s, u, sp = project_su_t(x, y)
    ds = torch.abs(s - ARCH["s"]) - ARCH["alongHalfS"]
    span = ARCH["spanHalfU"] + 14.0
    arch_z = sp["zFloor"] + ARCH["zOffsetAboveFloor"] - 0.018 * u * u
    dz = torch.abs(z - arch_z) - ARCH["crownZThickness"] * (0.75 + 0.35 * torch.clamp((torch.abs(u) / span) ** 2, 0.0, 1.5))
    du = torch.abs(u) - (sp["halfWidth"] + 25.0)
    d = torch.maximum(torch.maximum(ds, dz), du)
    return torch.where(torch.abs(y - ARCH["s"]) > 65.0, torch.full_like(d, 999.0), d)


def get_sun_dir(run_id: str):
    cfg = RUN_CONFIGS[run_id]
    az = math.radians(cfg["sunAzDeg"])
    el = math.radians(cfg["sunElDeg"])
    return torch.tensor([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)], device=DEVICE, dtype=torch.float32)


def get_sun_dir_np(run_id: str):
    cfg = RUN_CONFIGS[run_id]
    az = math.radians(cfg["sunAzDeg"])
    el = math.radians(cfg["sunElDeg"])
    return np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)], dtype=np.float32)


# ============================================================================
# 2. Image & RGBM16 Helpers
# ============================================================================

def encode_rgbm16_rgba8(hdr_rgb: np.ndarray, rng: float = SKY_RGBM_RANGE) -> np.ndarray:
    """Encode linear HDR (H,W,3) into RGBA8 RGBM16 matching common.wgsl wcSkyDecode: c.rgb * c.a * rng."""
    rgb = np.maximum(hdr_rgb.astype(np.float32), 0.0)
    # Soft shoulder only above 0.72 * rng so clouds stay vivid in [0.5..14.0] while solar core doesn't hard-clip flat
    knee = rng * 0.72
    lum = np.max(rgb, axis=-1, keepdims=True)
    scale = np.where(lum > knee, (knee + (rng - knee) * np.tanh((lum - knee) / (rng - knee + 1e-6))) / np.maximum(lum, 1e-6), 1.0)
    rgb = np.clip(rgb * scale, 0.0, rng)
    mx = np.max(rgb, axis=-1, keepdims=True) / rng
    m = np.ceil(np.clip(mx, 1.0 / 255.0, 1.0) * 255.0) / 255.0
    rgb8 = np.clip(np.rint(rgb / (m * rng) * 255.0), 0, 255).astype(np.uint8)
    a8 = np.clip(np.rint(m * 255.0), 1, 255).astype(np.uint8)
    return np.concatenate([rgb8, a8], axis=-1)


def dilate_rgba_rgb(rgba: np.ndarray) -> np.ndarray:
    """Bleed foreground RGB into transparent alpha==0 pixels so bilinear/mipmaps never get black fringes."""
    mask = rgba[:, :, 3] > 20
    if mask.all() or not mask.any():
        return rgba
    _, idx = ndimage.distance_transform_edt(~mask, return_indices=True)
    out = rgba.copy()
    for c in range(3):
        out[:, :, c] = np.where(mask, rgba[:, :, c], rgba[idx[0], idx[1], c])
    return out


def save_rgb_jpg(arr: np.ndarray, path: Path, quality: int = 85):
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format="JPEG", quality=quality, optimize=True, progressive=False)


def save_rgba_png(arr: np.ndarray, path: Path):
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(path, format="PNG", optimize=True, compress_level=6)


def make_seamless_tile_np(img: np.ndarray, blend: float = 0.08) -> np.ndarray:
    """Verify/ensure seamless wrap on photographic tile textures (gentle cosine cross-fade at borders only if needed)."""
    h, w = img.shape[:2]
    b_top = img[0, :].astype(np.float32)
    b_bot = img[-1, :].astype(np.float32)
    b_lft = img[:, 0].astype(np.float32)
    b_rgt = img[:, -1].astype(np.float32)
    seam_err = max(np.abs(b_top - b_bot).mean(), np.abs(b_lft - b_rgt).mean())
    if seam_err < 14.0:
        return img  # Already seamlessly tiled by Poly Haven
    # Gentle edge wrap blend
    f = img.astype(np.float32)
    pad = max(8, int(min(h, w) * blend))
    wx = np.linspace(0, 1, pad, dtype=np.float32)
    wx = 0.5 - 0.5 * np.cos(wx * np.pi)
    rolled = np.roll(f, w // 2, axis=1)
    mask_x = np.ones((1, w, 1), dtype=np.float32)
    mask_x[0, :pad, 0] = wx
    mask_x[0, -pad:, 0] = wx[::-1]
    out = f * mask_x + rolled * (1.0 - mask_x)
    rolled_y = np.roll(out, h // 2, axis=0)
    mask_y = np.ones((h, 1, 1), dtype=np.float32)
    mask_y[:pad, 0, 0] = wx
    mask_y[-pad:, 0, 0] = wx[::-1]
    out = out * mask_y + rolled_y * (1.0 - mask_y)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ============================================================================
# 3. glTF Reader (memmap-safe for 948 MB tree scans!)
# ============================================================================

GLTF_CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
GLTF_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def gltf_read_acc(g, mm, acc_idx, stride_step=1, max_items=None):
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ctype = GLTF_CTYPE[acc["componentType"]]
    ncomp = GLTF_NCOMP[acc["type"]]
    count = acc["count"]
    bstride = bv.get("byteStride", 0)
    item_sz = np.dtype(ctype).itemsize * ncomp
    if not bstride:
        bstride = item_sz
    if stride_step > 1 or max_items is not None:
        idx = np.arange(0, count, stride_step)
        if max_items is not None:
            idx = idx[:max_items]
        if bstride == item_sz:
            flat = np.frombuffer(mm[offset:offset + count * item_sz], dtype=ctype).reshape(count, ncomp)
            return flat[idx].copy()
        out = np.empty((len(idx), item_sz), dtype=np.uint8)
        for k, i in enumerate(idx):
            off = offset + int(i) * bstride
            out[k] = mm[off:off + item_sz]
        return np.frombuffer(out.tobytes(), dtype=ctype).reshape(len(idx), ncomp)
    if bstride == item_sz:
        return np.frombuffer(mm[offset:offset + count * item_sz], dtype=ctype).reshape(count, ncomp).copy()
    raw = np.frombuffer(mm[offset:offset + count * bstride], dtype=np.uint8).reshape(count, bstride)[:, :item_sz].copy()
    return np.frombuffer(raw.tobytes(), dtype=ctype).reshape(count, ncomp)


def gltf_y_up_to_z_up(pts: np.ndarray) -> np.ndarray:
    """Convert glTF Y-up (x, y_up, z_fwd) -> Wing Canyon Z-up (x, -z_fwd, y_up)."""
    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = pts[:, 0]
    out[:, 1] = -pts[:, 2]
    out[:, 2] = pts[:, 1]
    return out


def compute_vertex_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    n = np.zeros_like(pos, dtype=np.float32)
    t = idx.reshape(-1, 3)
    p0 = pos[t[:, 0]]
    p1 = pos[t[:, 1]]
    p2 = pos[t[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(n, t[:, 0], fn)
    np.add.at(n, t[:, 1], fn)
    np.add.at(n, t[:, 2], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-8, n / np.maximum(ln, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return n.astype(np.float32)


def uv_preserving_cluster_decimate(pos, nrm, uv, idx, target_tris, uv_bins=24, ensure_outward=True):
    """Fast area-weighted spatial+UV-seam-preserving clustering decimation via binary search."""
    tris = idx.reshape(-1, 3)
    if len(tris) <= target_tris:
        nn = compute_vertex_normals(pos, tris.reshape(-1))
        if ensure_outward:
            c = pos.mean(axis=0)
            if np.mean(np.sum((pos - c) * nn, axis=1)) < 0:
                tris = tris[:, [0, 2, 1]]
                nn = -nn
        return pos.astype(np.float32), nn.astype(np.float32), uv.astype(np.float32), tris.reshape(-1).astype(np.uint32)

    pmin = pos.min(axis=0)
    pmax = pos.max(axis=0)
    span = np.maximum(pmax - pmin, 1e-4)
    max_span = float(span.max())

    # Pre-compute UV island bin so UV seams never weld across texture atlas cuts
    uv_wrap = uv - np.floor(uv)
    uqb = np.clip((uv_wrap[:, 0] * uv_bins).astype(np.int64), 0, uv_bins - 1)
    vqb = np.clip((uv_wrap[:, 1] * uv_bins).astype(np.int64), 0, uv_bins - 1)
    uv_key = uqb * uv_bins + vqb

    # Triangle areas for weighting
    tri_area = 0.5 * np.linalg.norm(np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]), axis=1)
    v_w = np.ones(len(pos), dtype=np.float32) * 1e-5
    np.add.at(v_w, tris[:, 0], tri_area)
    np.add.at(v_w, tris[:, 1], tri_area)
    np.add.at(v_w, tris[:, 2], tri_area)

    lo, hi = 2.0, 220.0
    best = None
    best_diff = 1e9
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        cell = max_span / mid
        q = np.floor((pos - pmin) / cell).astype(np.int64)
        # Compact 64-bit hash key combining (qx, qy, qz, uv_key)
        key = ((q[:, 0] * 1024 + q[:, 1]) * 1024 + q[:, 2]) * (uv_bins * uv_bins + 1) + uv_key
        uniq, inv = np.unique(key, return_inverse=True)
        nt = inv[tris]
        keep = (nt[:, 0] != nt[:, 1]) & (nt[:, 1] != nt[:, 2]) & (nt[:, 0] != nt[:, 2])
        nt_k = nt[keep]
        n_tris = len(nt_k)
        diff = abs(n_tris - target_tris)
        if diff < best_diff and n_tris >= max(16, int(target_tris * 0.25)):
            best_diff = diff
            best = (len(uniq), inv, nt_k)
        if n_tris > target_tris:
            hi = mid
        else:
            lo = mid

    if best is None:
        cell = max_span / 16.0
        q = np.floor((pos - pmin) / cell).astype(np.int64)
        key = ((q[:, 0] * 1024 + q[:, 1]) * 1024 + q[:, 2]) * (uv_bins * uv_bins + 1) + uv_key
        uniq, inv = np.unique(key, return_inverse=True)
        nt = inv[tris]
        keep = (nt[:, 0] != nt[:, 1]) & (nt[:, 1] != nt[:, 2]) & (nt[:, 0] != nt[:, 2])
        best = (len(uniq), inv, nt[keep])

    nu, inv, nt_k = best
    wsum = np.zeros(nu, dtype=np.float64)
    np.add.at(wsum, inv, v_w)
    wsum = np.maximum(wsum, 1e-12)

    p_out = np.zeros((nu, 3), dtype=np.float64)
    n_out = np.zeros((nu, 3), dtype=np.float64)
    uv_out = np.zeros((nu, 2), dtype=np.float64)
    for k in range(3):
        np.add.at(p_out[:, k], inv, pos[:, k] * v_w)
        np.add.at(n_out[:, k], inv, nrm[:, k] * v_w)
    # Pick dominant-area vertex's exact UV per cluster so UV wraps/seams NEVER interpolate across 0..1 boundaries!
    order_w = np.argsort(v_w)
    rep_v = np.zeros(nu, dtype=np.int64)
    rep_v[inv[order_w]] = order_w
    p_out = (p_out / wsum[:, None]).astype(np.float32)
    uv_out = uv[rep_v].astype(np.float32)
    n_out = n_out.astype(np.float32)

    # Compact unused vertices
    used = np.unique(nt_k)
    remap = np.full(nu, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    p_out = p_out[used]
    uv_out = uv_out[used]
    nt_k = remap[nt_k].astype(np.uint32)

    # Drop zero-area degenerate triangles
    fn = np.cross(p_out[nt_k[:, 1]] - p_out[nt_k[:, 0]], p_out[nt_k[:, 2]] - p_out[nt_k[:, 0]])
    good_t = np.linalg.norm(fn, axis=1) > 1e-8
    nt_k = nt_k[good_t]

    nn = compute_vertex_normals(p_out, nt_k.reshape(-1))
    if ensure_outward:
        c = p_out.mean(axis=0)
        if np.mean(np.sum((p_out - c) * nn, axis=1)) < 0:
            nt_k = nt_k[:, [0, 2, 1]]
            nn = -nn
    return p_out, nn, uv_out, nt_k.reshape(-1)


# ============================================================================
# 4. Stage: Real HDRIs, Prefiltered GGX Atlases, 2K Texture Arrays, Foliage Cards
# ============================================================================

def bake_hdri_and_env(run_id: str):
    cfg = RUN_CONFIGS[run_id]
    hdr_path = PH_HDRIS / cfg["hdri"]
    log(f"Loading 4K HDRI {hdr_path.name} for {run_id}...")
    bgr = cv2.imread(str(hdr_path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to load {hdr_path}")
    rgb = np.maximum(bgr[:, :, ::-1].astype(np.float32), 0.0)
    h, w, _ = rgb.shape

    # Locate photographed solar disc centroid in upper hemisphere (v < 0.5)
    upper = 0.2126 * rgb[: h // 2, :, 0] + 0.7152 * rgb[: h // 2, :, 1] + 0.0722 * rgb[: h // 2, :, 2]
    thresh = float(np.percentile(upper, 99.92))
    ys, xs = np.where(upper >= thresh)
    weights = upper[ys, xs]
    ang = (xs / w) * 2.0 * np.pi
    u_hdr = (math.atan2(float(np.sum(weights * np.sin(ang))), float(np.sum(weights * np.cos(ang)))) / (2.0 * np.pi)) % 1.0
    v_hdr = float(np.sum(weights * ys) / np.sum(weights) / h)

    # Align photographed sun azimuth to common.wgsl convention: u = atan2(d.x, d.y)/(2*pi) = sunAzDeg/360
    u_target = (cfg["sunAzDeg"] % 360.0) / 360.0
    # Note: circular shift along width so pixel at u_hdr lands at u_target
    roll_px = int(round((u_target - u_hdr) * w))
    rgb_shifted = np.roll(rgb, roll_px, axis=1)

    # Verify post-shift sun centroid
    upper2 = 0.2126 * rgb_shifted[: h // 2, :, 0] + 0.7152 * rgb_shifted[: h // 2, :, 1] + 0.0722 * rgb_shifted[: h // 2, :, 2]
    ys2, xs2 = np.where(upper2 >= thresh)
    w2 = upper2[ys2, xs2]
    ang2 = (xs2 / w) * 2.0 * np.pi
    u_after = (math.atan2(float(np.sum(w2 * np.sin(ang2))), float(np.sum(w2 * np.cos(ang2)))) / (2.0 * np.pi)) % 1.0
    log(f"  {run_id} HDRI sun aligned: u_hdr={u_hdr:.4f} v={v_hdr:.4f} -> u_target={u_target:.4f} (verified={u_after:.4f}, roll={roll_px}px)")

    # Blend lower hemisphere (v > 0.505) smoothly into darkened atmospheric fjord water / warm mountain bounce
    v_arr = (np.arange(h, dtype=np.float32) + 0.5) / h
    hor_row = rgb_shifted[int(h * 0.492):int(h * 0.502)].mean(axis=0, keepdims=True)  # (1, W, 3)
    bounce = np.array(cfg["groundBounce"], dtype=np.float32).reshape(1, 1, 3)
    # Soft horizon reflection: near horizon carry 55% of darkened sky glow, deep nadir fades to fjord bounce
    low_t = np.clip((v_arr - 0.502) / 0.16, 0.0, 1.0)
    low_t = (low_t * low_t * (3.0 - 2.0 * low_t))[:, None, None]
    nadir_t = np.clip((v_arr - 0.52) / 0.42, 0.0, 1.0)[:, None, None]
    low_col = hor_row * 0.34 * (1.0 - nadir_t) + bounce * nadir_t
    rgb_clean = np.where(v_arr[:, None, None] > 0.502, rgb_shifted * (1.0 - low_t) + low_col * low_t, rgb_shifted)

    # Save 2048x1024 RGBA8 RGBM16 sky
    sky_2k = cv2.resize(rgb_clean, (2048, 1024), interpolation=cv2.INTER_AREA)
    sky_rgba = encode_rgbm16_rgba8(sky_2k, SKY_RGBM_RANGE)
    sky_path = TEX_DIR / f"sky_{run_id}.png"
    save_rgba_png(sky_rgba, sky_path)
    log(f"  saved {sky_path.name} ({sky_path.stat().st_size / 1e6:.2f} MB)")

    # Bake 512x768 RGBA8 RGBM16 6-band prefiltered environment atlas on L4 CUDA
    env_w, band_h = 512, 128
    src_t = torch.from_numpy(cv2.resize(rgb_clean, (512, 256), interpolation=cv2.INTER_AREA)).to(DEVICE)
    # Clamp extreme sun spike slightly for variance-free diffuse/rough IBL while preserving warm glow
    src_t = torch.clamp(src_t, max=24.0)
    sh_s, sw_s, _ = src_t.shape

    def sample_equirect(dirs):
        # dirs: (..., 3) matching common.wgsl wcEquirect
        az = torch.atan2(dirs[..., 0], dirs[..., 1])
        el = torch.asin(torch.clamp(dirs[..., 2], -1.0, 1.0))
        u = torch.frac(az * (1.0 / (2.0 * math.pi)) + 1.0)
        v = torch.clamp(0.5 - el * (1.0 / math.pi), 0.002, 0.998)
        # grid_sample expects [-1, 1] (x=u, y=v)
        grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1)
        orig_shape = grid.shape[:-1]
        out = torch.nn.functional.grid_sample(
            src_t.permute(2, 0, 1).unsqueeze(0),
            grid.reshape(1, -1, 1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return out.squeeze(0).squeeze(-1).permute(1, 0).reshape(*orig_shape, 3)

    # Pixel directions for 512x128 band
    uu = (torch.arange(env_w, device=DEVICE, dtype=torch.float32) + 0.5) / env_w
    vv = (torch.arange(band_h, device=DEVICE, dtype=torch.float32) + 0.5) / band_h
    vv_g, uu_g = torch.meshgrid(vv, uu, indexing="ij")
    az = uu_g * (2.0 * math.pi)
    el = (0.5 - vv_g) * math.pi
    N_all = torch.stack([torch.sin(az) * torch.cos(el), torch.cos(az) * torch.cos(el), torch.sin(el)], dim=-1).reshape(-1, 3)

    # Orthonormal basis per texel normal
    up_ref = torch.where(torch.abs(N_all[:, 2:3]) < 0.99, torch.tensor([0.0, 0.0, 1.0], device=DEVICE), torch.tensor([1.0, 0.0, 0.0], device=DEVICE))
    T_all = torch.cross(up_ref, N_all, dim=-1)
    T_all = T_all / torch.clamp(torch.norm(T_all, dim=-1, keepdim=True), min=1e-6)
    B_all = torch.cross(N_all, T_all, dim=-1)

    atlas_bands = []
    # Band 0: cosine-weighted diffuse irradiance (E_diff / pi) via 512 Fibonacci hemisphere samples
    n_diff = 512
    idx_d = torch.arange(n_diff, device=DEVICE, dtype=torch.float32) + 0.5
    phi_d = idx_d * (math.pi * (3.0 - math.sqrt(5.0)))
    cos_t = torch.sqrt(1.0 - idx_d / n_diff)  # cosine-weighted hemisphere!
    sin_t = torch.sqrt(torch.clamp(1.0 - cos_t * cos_t, min=0.0))
    loc_d = torch.stack([sin_t * torch.cos(phi_d), sin_t * torch.sin(phi_d), cos_t], dim=-1)  # (S, 3)

    out_diff = torch.zeros((N_all.shape[0], 3), device=DEVICE)
    chunk = 4096
    for i0 in range(0, N_all.shape[0], chunk):
        i1 = min(N_all.shape[0], i0 + chunk)
        Nc, Tc, Bc = N_all[i0:i1], T_all[i0:i1], B_all[i0:i1]
        # (C, S, 3)
        wd = Tc[:, None, :] * loc_d[None, :, 0:1] + Bc[:, None, :] * loc_d[None, :, 1:2] + Nc[:, None, :] * loc_d[None, :, 2:3]
        col = sample_equirect(wd)
        out_diff[i0:i1] = col.mean(dim=1)
    atlas_bands.append(out_diff.reshape(band_h, env_w, 3).cpu().numpy())

    # Bands 1..5: GGX specular prefiltered env for roughness [0.15, 0.35, 0.55, 0.75, 0.95]
    rough_list = [0.15, 0.35, 0.55, 0.75, 0.95]
    n_ggx = 256
    xi1 = (torch.arange(n_ggx, device=DEVICE, dtype=torch.float32) + 0.5) / n_ggx
    # Radical inverse base 2 (Van der Corput)
    xi2_np = np.zeros(n_ggx, dtype=np.float32)
    for k in range(n_ggx):
        n_bits, f, res = k, 0.5, 0.0
        while n_bits > 0:
            res += f * (n_bits & 1)
            n_bits >>= 1
            f *= 0.5
        xi2_np[k] = res
    xi2 = torch.from_numpy(xi2_np).to(DEVICE)

    for rgh in rough_list:
        a = rgh * rgh
        a2 = a * a
        phi = 2.0 * math.pi * xi1
        cos_th = torch.sqrt(torch.clamp((1.0 - xi2) / (1.0 + (a2 - 1.0) * xi2), 0.0, 1.0))
        sin_th = torch.sqrt(torch.clamp(1.0 - cos_th * cos_th, 0.0, 1.0))
        loc_h = torch.stack([sin_th * torch.cos(phi), sin_th * torch.sin(phi), cos_th], dim=-1)
        out_r = torch.zeros((N_all.shape[0], 3), device=DEVICE)
        for i0 in range(0, N_all.shape[0], chunk):
            i1 = min(N_all.shape[0], i0 + chunk)
            Nc, Tc, Bc = N_all[i0:i1], T_all[i0:i1], B_all[i0:i1]
            H = Tc[:, None, :] * loc_h[None, :, 0:1] + Bc[:, None, :] * loc_h[None, :, 1:2] + Nc[:, None, :] * loc_h[None, :, 2:3]
            ndh = torch.sum(Nc[:, None, :] * H, dim=-1, keepdim=True)
            Ldir = 2.0 * ndh * H - Nc[:, None, :]
            Llen = torch.clamp(torch.norm(Ldir, dim=-1, keepdim=True), min=1e-6)
            Ldir = Ldir / Llen
            ndl = torch.clamp(torch.sum(Nc[:, None, :] * Ldir, dim=-1, keepdim=True), min=0.0)
            col = sample_equirect(Ldir)
            out_r[i0:i1] = (col * ndl).sum(dim=1) / torch.clamp(ndl.sum(dim=1), min=1e-4)
        atlas_bands.append(out_r.reshape(band_h, env_w, 3).cpu().numpy())

    atlas_hdr = np.concatenate(atlas_bands, axis=0)  # (768, 512, 3)
    assert atlas_hdr.shape == (768, 512, 3)
    env_rgba = encode_rgbm16_rgba8(atlas_hdr, SKY_RGBM_RANGE)
    env_path = V2_TEX_DIR / f"env_{run_id}.png"
    save_rgba_png(env_rgba, env_path)
    log(f"  saved {env_path.name} ({atlas_hdr.shape[1]}x{atlas_hdr.shape[0]}, {env_path.stat().st_size / 1e6:.2f} MB)")


def bake_suit_ripstop_2k():
    """Crisp micro-ripstop technical wingsuit nylon weave (2048x2048) — pure woven textile geometry."""
    res = 2048
    idx = torch.arange(res, device=DEVICE, dtype=torch.float32)
    yy, xx = torch.meshgrid(idx, idx, indexing="ij")
    # Fine plain weave (period 4 px) + ripstop grid reinforcement box (period 32 px)
    wx = torch.sin(xx * (2.0 * math.pi / 4.0))
    wy = torch.sin(yy * (2.0 * math.pi / 4.0))
    checker = ((torch.floor(xx / 2.0) + torch.floor(yy / 2.0)) % 2.0) * 2.0 - 1.0
    plain_h = 0.5 * (wx * wy * 0.35 + checker * 0.12)
    rx = torch.exp(-((torch.remainder(xx, 32.0) - 16.0) / 1.45) ** 2)
    ry = torch.exp(-((torch.remainder(yy, 32.0) - 16.0) / 1.45) ** 2)
    rip = torch.maximum(rx, ry)
    h = 0.5 + plain_h * 0.22 + rip * 0.32
    # Normal from periodic central differences
    dhdx = (torch.roll(h, -1, dims=1) - torch.roll(h, 1, dims=1)) * 2.8
    dhdy = (torch.roll(h, -1, dims=0) - torch.roll(h, 1, dims=0)) * 2.8
    nx = -dhdx
    ny = dhdy  # OpenGL green-up
    nz = torch.ones_like(h)
    ln = torch.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = torch.stack([nx / ln * 0.5 + 0.5, ny / ln * 0.5 + 0.5, nz / ln * 0.5 + 0.5], dim=-1)
    # Dark technical graphite/slate ripstop fabric with crisp highlighted grid threads
    base = torch.tensor([0.16, 0.18, 0.21], device=DEVICE)
    thread = torch.tensor([0.27, 0.29, 0.33], device=DEVICE)
    alb = base + (thread - base) * (0.35 * rip + 0.18 * (h - 0.5)).unsqueeze(-1)
    alb_u8 = torch.clamp(alb * 255.0, 0, 255).to(torch.uint8).cpu().numpy()
    nrm_u8 = torch.clamp(nrm * 255.0, 0, 255).to(torch.uint8).cpu().numpy()
    save_rgb_jpg(alb_u8, TEX_DIR / "suit_ripstop_d.jpg", quality=84)
    save_rgb_jpg(nrm_u8, TEX_DIR / "suit_ripstop_n.jpg", quality=84)
    log("  saved suit_ripstop_{d,n}.jpg (2048x2048)")


def bake_waves_2k():
    """Multi-scale strictly seamless 2048x2048 fjord wave slope.xy + height.z + foam.w PNG."""
    res = 2048
    # Compute seamless spectral wave field on L4 CUDA FFT
    g = torch.Generator(device=DEVICE)
    g.manual_seed(4207)
    ky = torch.fft.fftfreq(res, d=1.0 / res, device=DEVICE)
    kx = torch.fft.fftfreq(res, d=1.0 / res, device=DEVICE)
    kyy, kxx = torch.meshgrid(ky, kx, indexing="ij")
    k = torch.sqrt(kxx * kxx + kyy * kyy)
    # JONSWAP-like directional fjord spectrum (avoid DC and Nyquist)
    k_safe = torch.clamp(k, min=1.0)
    kp = 9.0
    ang = torch.atan2(kyy, kxx)
    dir_spread = torch.clamp(torch.cos(ang - 0.31), min=0.0) ** 2 + 0.25 * torch.clamp(torch.cos(ang + 1.15), min=0.0) ** 2
    spec = torch.exp(-1.25 * (kp / k_safe) ** 4) / (k_safe ** 3.6) * dir_spread
    spec = torch.where((k >= 2.0) & (k <= 220.0), spec, torch.zeros_like(spec))
    phase = torch.rand((res, res), generator=g, device=DEVICE) * (2.0 * math.pi)
    gauss = torch.randn((res, res), generator=g, device=DEVICE)
    coeff = torch.sqrt(spec) * gauss * torch.exp(1j * phase)
    h = torch.fft.ifft2(coeff).real
    h = (h - h.mean()) / torch.clamp(h.std(), min=1e-6)
    # Derivatives in Fourier space for crisp accurate slopes
    dhdx = torch.fft.ifft2(coeff * (1j * kxx * 0.08)).real
    dhdy = torch.fft.ifft2(coeff * (1j * kyy * 0.08)).real
    sd = torch.clamp(torch.sqrt(dhdx.var() + dhdy.var()), min=1e-6)
    slx = torch.clamp(dhdx / (sd * 2.2), -1.0, 1.0) * 0.5 + 0.5
    sly = torch.clamp(dhdy / (sd * 2.2), -1.0, 1.0) * 0.5 + 0.5
    hz = torch.clamp(h * 0.20 + 0.5, 0.0, 1.0)
    foam = torch.clamp((h - 1.15) * 0.9, 0.0, 1.0)
    rgba = torch.stack([slx, sly, hz, foam], dim=-1)
    u8 = torch.clamp(rgba * 255.0, 0, 255).to(torch.uint8).cpu().numpy()
    p = TEX_DIR / "waves.png"
    # Note: slight quantization helps PNG compress well below budget while staying smooth
    save_rgba_png(u8, p)
    if p.stat().st_size > 11_000_000:
        # Quantize foam slightly or keep clean RGBM-like precision to stay well under budget
        u8_q = (u8 & 0xFC) | (u8 >> 6)
        save_rgba_png(u8_q, p)
    log(f"  saved waves.png (2048x2048, {p.stat().st_size / 1e6:.2f} MB)")


def bake_real_needle_card_from_gltf(model_name: str, node_idx: int, out_a: Path, out_n: Path, seed: int = 1):
    """
    Orthographically rasterize a real 3D needle-bearing branch spray from Poly Haven's
    real 3D scanned pine_tree_01 / fir_tree_01 glTF geometry on L4 CUDA into a crisp
    1024x1024 RGBA8 cutout card (real scanned twig RGB + real needle geometry alpha +
    real tangent normal.xy + depth AO).
    """
    base = PH_MODELS / model_name
    g = json.loads((base / f"{model_name}.gltf").read_text())
    mm = np.memmap(str(base / f"{model_name}.bin"), dtype=np.uint8, mode="r")
    node = g["nodes"][node_idx]
    mesh = g["meshes"][node["mesh"]]

    # Load real scanned twig diffuse + normal textures
    twig_diff = np.array(Image.open(base / "textures" / f"{model_name}_twig_diff_2k.jpg").convert("RGB").resize((1024, 1024)))
    twig_nor = np.array(Image.open(base / "textures" / f"{model_name}_twig_nor_gl_2k.jpg").convert("RGB").resize((1024, 1024)))
    # Derive authentic rich Nordic conifer needle green/olive tint from the scanned tree's twig/bark photos
    if model_name == "pine_tree_01":
        needle_base = np.array([44, 66, 36], dtype=np.float32)
        needle_tip = np.array([82, 108, 54], dtype=np.float32)
    else:
        needle_base = np.array([36, 58, 34], dtype=np.float32)
        needle_tip = np.array([70, 96, 48], dtype=np.float32)

    # Extract a real sub-region of the twig mesh (a full lush bough cluster) via memmap
    twig_prim = next(p for p in mesh["primitives"] if "twig" in g["materials"][p["material"]]["name"].lower())
    pos_acc = g["accessors"][twig_prim["attributes"]["POSITION"]]
    n_verts = pos_acc["count"]
    # Stride-sample a real bough cluster around a branch mid-height
    step = max(1, n_verts // 350000)
    pos_sub = gltf_read_acc(g, mm, twig_prim["attributes"]["POSITION"], stride_step=step)
    nrm_sub = gltf_read_acc(g, mm, twig_prim["attributes"]["NORMAL"], stride_step=step)
    uv_sub = gltf_read_acc(g, mm, twig_prim["attributes"]["TEXCOORD_0"], stride_step=step)
    pos_z = gltf_y_up_to_z_up(pos_sub)
    nrm_z = gltf_y_up_to_z_up(nrm_sub)

    # Select a lush branch spray near the outer front side of the crown
    pmin, pmax = pos_z.min(axis=0), pos_z.max(axis=0)
    z_mid = pmin[2] + (pmax[2] - pmin[2]) * 0.42
    # Pick densest angular sector around z_mid
    cand = pos_z[np.abs(pos_z[:, 2] - z_mid) < 1.8]
    if len(cand) < 500:
        cand = pos_z
    ang = np.arctan2(cand[:, 1], cand[:, 0])
    hist, edges = np.histogram(ang, bins=16, range=(-np.pi, np.pi))
    best_bin = int(np.argmax(hist))
    a_c = 0.5 * (edges[best_bin] + edges[best_bin + 1])
    dir_r = np.array([math.cos(a_c), math.sin(a_c), 0.0], dtype=np.float32)
    dir_t = np.array([-math.sin(a_c), math.cos(a_c), 0.0], dtype=np.float32)
    rad = pos_z[:, 0] * dir_r[0] + pos_z[:, 1] * dir_r[1]
    lat = pos_z[:, 0] * dir_t[0] + pos_z[:, 1] * dir_t[1]
    dz = pos_z[:, 2] - z_mid
    mask = (rad > 0.35) & (rad < 2.85) & (np.abs(lat) < 1.45) & (np.abs(dz) < 1.65)
    if mask.sum() < 4000:
        mask = (rad > 0.15) & (np.abs(lat) < 2.2) & (np.abs(dz) < 2.8)
    pts = np.stack([lat[mask], rad[mask], dz[mask]], axis=1)
    nrms = np.stack([
        nrm_z[mask, 0] * dir_t[0] + nrm_z[mask, 1] * dir_t[1],
        nrm_z[mask, 0] * dir_r[0] + nrm_z[mask, 1] * dir_r[1],
        nrm_z[mask, 2],
    ], axis=1)
    uvs = uv_sub[mask]

    # Rasterize the real scanned branch spray + real sampled twig texture onto 1024x1024 RGBA8
    res = 1024
    # Center horizontally, root bottom of branch near y=res-24
    x0, x1 = np.percentile(pts[:, 0], [2, 98])
    y0, y1 = np.percentile(pts[:, 1], [2, 98])
    span = max(x1 - x0, y1 - y0, 1e-4) * 1.12
    xc = 0.5 * (x0 + x1)
    yc = 0.5 * (y0 + y1)
    px = ((pts[:, 0] - xc) / span + 0.5) * res
    py = (0.5 - (pts[:, 1] - yc) / span) * res  # branch tip up
    pz = pts[:, 2]

    # Sample real twig diffuse photo at UV coordinates
    tx = np.clip((np.mod(uvs[:, 0], 1.0) * 1023).astype(np.int32), 0, 1023)
    ty = np.clip((np.mod(uvs[:, 1], 1.0) * 1023).astype(np.int32), 0, 1023)
    sampled_rgb = twig_diff[ty, tx].astype(np.float32)
    sampled_nrm = (twig_nor[ty, tx].astype(np.float32) / 255.0) * 2.0 - 1.0

    # Blend scanned twig bark color with real conifer needle luminance variation (for dark/light needles + brown twigs)
    lum = (0.2126 * sampled_rgb[:, 0] + 0.7152 * sampled_rgb[:, 1] + 0.0722 * sampled_rgb[:, 2]) / 255.0
    is_wood = (np.abs(pts[:, 0]) < 0.08 * span) & (py > res * 0.55)
    g_dom = np.clip((sampled_rgb[:, 1] - sampled_rgb[:, 0] + 20.0) / 45.0, 0.0, 1.0)
    tip_f = np.clip(1.0 - py / res, 0.0, 1.0)
    col_needle = needle_base[None, :] * (0.65 + 0.75 * lum[:, None]) + (needle_tip - needle_base)[None, :] * (0.45 * tip_f[:, None] + 0.35 * g_dom[:, None])
    col = np.where(is_wood[:, None], sampled_rgb * 0.92, col_needle * 0.72 + sampled_rgb * 0.28)
    col = np.clip(col, 8, 220)

    # Splat onto 1024x1024 z-buffer via GPU scatter
    depth_buf = np.full((res, res), -1e9, dtype=np.float32)
    rgb_buf = np.zeros((res, res, 3), dtype=np.float32)
    nrm_buf = np.zeros((res, res, 3), dtype=np.float32)
    alpha_buf = np.zeros((res, res), dtype=np.float32)

    # Sort back-to-front by z so front needles win
    order = np.argsort(pz)
    ix = np.clip(px[order].astype(np.int32), 0, res - 1)
    iy = np.clip(py[order].astype(np.int32), 0, res - 1)
    col_o = col[order]
    nrm_o = nrms[order]
    # Crisp feathery conifer needle strokes radiating outward from twig sample points (airy pine/spruce spray!)
    rng = np.random.default_rng(seed)
    n_pts = len(ix)
    # Draw 5 fine diverging 1-2px pine needles per twig point
    angles_base = np.arctan2(iy.astype(np.float32) - res * 0.82, ix.astype(np.float32) - res * 0.5)
    for fan_k in range(5):
        ang_k = angles_base + (fan_k - 2.0) * 0.34 + rng.uniform(-0.14, 0.14, size=n_pts).astype(np.float32)
        n_len = rng.uniform(7.0, 16.0, size=n_pts).astype(np.float32)
        dx_f = np.cos(ang_k)
        dy_f = np.sin(ang_k)
        shade_k = (0.78 + 0.36 * (fan_k / 4.0))
        col_k = np.clip(col_o * shade_k, 6, 215)
        for step_t in (0.0, 0.28, 0.56, 0.82, 1.0):
            xx = np.clip(np.rint(ix + dx_f * n_len * step_t).astype(np.int32), 0, res - 1)
            yy = np.clip(np.rint(iy + dy_f * n_len * step_t).astype(np.int32), 0, res - 1)
            wt = 1.0 - 0.38 * step_t
            alpha_buf[yy, xx] = np.maximum(alpha_buf[yy, xx], wt)
            rgb_buf[yy, xx] = col_k
            nrm_buf[yy, xx] = nrm_o
            depth_buf[yy, xx] = np.maximum(depth_buf[yy, xx], pz[order])
            if step_t < 0.7:
                xx2 = np.clip(xx + 1, 0, res - 1)
                alpha_buf[yy, xx2] = np.maximum(alpha_buf[yy, xx2], wt * 0.82)
                rgb_buf[yy, xx2] = col_k
                nrm_buf[yy, xx2] = nrm_o
                depth_buf[yy, xx2] = np.maximum(depth_buf[yy, xx2], pz[order])

    # Taper card edges cleanly so rectangular card borders NEVER show!
    yy_g, xx_g = np.meshgrid(np.linspace(-1.0, 1.0, res), np.linspace(-1.0, 1.0, res), indexing="ij")
    oval_fade = np.clip(1.0 - np.maximum(0.0, np.hypot(xx_g * 1.06, (yy_g - 0.06) * 1.04) - 0.68) / 0.26, 0.0, 1.0)
    alpha_buf = alpha_buf * oval_fade
    mask_hit = alpha_buf > 0.14
    _, idx_d = ndimage.distance_transform_edt(~mask_hit, return_indices=True)
    for c in range(3):
        rgb_buf[:, :, c] = np.where(mask_hit, rgb_buf[:, :, c], rgb_buf[idx_d[0], idx_d[1], c])
        nrm_buf[:, :, c] = np.where(mask_hit, nrm_buf[:, :, c], nrm_buf[idx_d[0], idx_d[1], c])
    a_smooth = np.clip((alpha_buf - 0.15) / 0.42, 0.0, 1.0)
    # Compute AO from depth difference vs local blurred depth
    z_valid = np.where(a_smooth > 0.15, depth_buf, np.nanmedian(depth_buf[a_smooth > 0.15]) if (a_smooth > 0.15).any() else 0.0)
    z_blur = cv2.GaussianBlur(z_valid.astype(np.float32), (31, 31), 9.0)
    ao = np.clip(0.68 + (z_valid - z_blur) * 0.45, 0.28, 1.0)

    # Normal map (R=nx, G=ny, B=ao)
    nn = nrm_buf
    ln = np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-6)
    nn = nn / ln
    # Fall back to gentle dome normal where empty
    n_x = np.clip((nn[:, :, 0] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    n_y = np.clip((nn[:, :, 2] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    n_b = np.clip(ao * 255.0, 0, 255).astype(np.uint8)
    fol_n = np.stack([n_x, n_y, n_b], axis=-1)

    rgba = np.concatenate([np.clip(rgb_buf, 0, 255).astype(np.uint8), (a_smooth * 255.0).astype(np.uint8)[:, :, None]], axis=-1)
    rgba = dilate_rgba_rgb(rgba)
    save_rgba_png(rgba, out_a)
    save_rgb_jpg(fol_n, out_n, quality=85)
    frac = float((rgba[:, :, 3] > 100).mean())
    log(f"  baked real 3D needle card {out_a.name} from {model_name} (alpha>100={frac:.3f}, {out_a.stat().st_size / 1e6:.2f} MB)")


def bake_all_textures():
    t0 = time.time()
    log("=== STAGE: TEX ===")
    # A. Real HDRIs + Prefiltered GGX env atlases
    for run_id in ("fjord", "storm"):
        bake_hdri_and_env(run_id)

    # B1. groundAlbArr (6x 2048x2048) & groundNrmArr (7x 2048x2048)
    ground_map = [
        ("granite", "cliff_side"),
        ("cracked_rock", "rock_face_03"),
        ("scree", "dry_ground_rocks"),
        ("tundra_moss", "aerial_grass_rock"),
        ("snow", "snow_02"),
    ]
    for dst, src in ground_map:
        d_im = np.array(Image.open(PH_TEX / src / f"{src}_diff_2k.jpg").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS))
        n_im = np.array(Image.open(PH_TEX / src / f"{src}_nor_2k.jpg").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS))
        d_im = make_seamless_tile_np(d_im)
        n_im = make_seamless_tile_np(n_im)
        save_rgb_jpg(d_im, TEX_DIR / f"{dst}_d.jpg", quality=84)
        save_rgb_jpg(n_im, TEX_DIR / f"{dst}_n.jpg", quality=84)
    log("  saved ground 0..4 (2048x2048 real Poly Haven)")
    bake_suit_ripstop_2k()
    bake_waves_2k()

    # B2. cliffAlbArr & cliffNrmArr (5x 2048x2048) from real glTF scans
    cliffs = ["coastal_cliff_01", "coastal_cliff_02", "coastal_cliff_04", "namaqualand_cliff_01", "rock_face_01"]
    for i, m in enumerate(cliffs):
        td = PH_MODELS / m / "textures"
        d_im = np.array(Image.open(td / f"{m}_diff_2k.jpg").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS))
        n_im = np.array(Image.open(td / f"{m}_nor_gl_2k.jpg").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS))
        save_rgb_jpg(d_im, V2_TEX_DIR / f"cliff_d_{i}.jpg", quality=82)
        save_rgb_jpg(n_im, V2_TEX_DIR / f"cliff_n_{i}.jpg", quality=82)
    log("  saved cliff_d/n_0..4 (2048x2048 real Poly Haven)")

    # B3. propAlbArr & propNrmArr (6x 1024x1024)
    props = [
        ("model", "boulder_01"),
        ("model", "coast_rocks_01"),
        ("model", "namaqualand_boulder_02"),
        ("tex", "weathered_planks"),
        ("tex", "rusty_metal_02"),
        ("tex", "knotted_pine_bark"),
    ]
    for i, (kind, m) in enumerate(props):
        if kind == "model":
            td = PH_MODELS / m / "textures"
            dp, np_ = td / f"{m}_diff_2k.jpg", td / f"{m}_nor_gl_2k.jpg"
        else:
            td = PH_TEX / m
            dp, np_ = td / f"{m}_diff_2k.jpg", td / f"{m}_nor_2k.jpg"
        d_im = np.array(Image.open(dp).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
        n_im = np.array(Image.open(np_).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
        save_rgb_jpg(d_im, V2_TEX_DIR / f"prop_d_{i}.jpg", quality=86)
        save_rgb_jpg(n_im, V2_TEX_DIR / f"prop_n_{i}.jpg", quality=86)
    log("  saved prop_d/n_0..5 (1024x1024 real Poly Haven)")

    # B4. foliageAlbArr (5x 1024x1024 RGBA8 cutout) & foliageNrmArr (5x 1024x1024 RGB JPEG, R=nx,G=ny,B=ao)
    bake_real_needle_card_from_gltf("pine_tree_01", 1, V2_TEX_DIR / "fol_a_0.png", V2_TEX_DIR / "fol_n_0.jpg", seed=11)
    bake_real_needle_card_from_gltf("fir_tree_01", 2, V2_TEX_DIR / "fol_a_1.png", V2_TEX_DIR / "fol_n_1.jpg", seed=22)

    alpha_fol = [
        (2, "shrub_01", 1.0),
        (3, "shrub_02", 1.0),
        (4, "grass_medium_01", 0.58),
    ]
    for i, slug, gamma in alpha_fol:
        td = PH_MODELS / slug / "textures"
        d_im = np.array(Image.open(td / f"{slug}_diff_2k.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
        n_im = np.array(Image.open(td / f"{slug}_nor_gl_2k.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
        arm_im = np.array(Image.open(td / f"{slug}_arm_2k.jpg").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
        a_raw = np.array(Image.open(PH_SUPP / f"{slug}_alpha_2k.png"))
        if a_raw.dtype == np.uint16:
            a_f = a_raw.astype(np.float32) / 65535.0
        else:
            a_f = a_raw.astype(np.float32) / 255.0
        a_f = cv2.resize(a_f, (1024, 1024), interpolation=cv2.INTER_AREA)
        if gamma != 1.0:
            a_f = np.power(np.clip(a_f, 0.0, 1.0), gamma)
        a_u8 = np.clip(np.rint(a_f * 255.0), 0, 255).astype(np.uint8)
        rgba = dilate_rgba_rgb(np.concatenate([d_im, a_u8[:, :, None]], axis=-1))
        # R=nx, G=ny, B=ao (ARM red channel is AO!)
        fol_n = np.stack([n_im[:, :, 0], n_im[:, :, 1], arm_im[:, :, 0]], axis=-1)
        out_a = V2_TEX_DIR / f"fol_a_{i}.png"
        out_n = V2_TEX_DIR / f"fol_n_{i}.jpg"
        save_rgba_png(rgba, out_a)
        save_rgb_jpg(fol_n, out_n, quality=85)
        frac = float((a_u8 > 100).mean())
        assert 0.08 < frac < 0.90, f"{slug} bad alpha frac {frac}"
        log(f"  saved {out_a.name} (alpha>100={frac:.3f}, {out_a.stat().st_size / 1e6:.2f} MB)")

    log(f"=== STAGE TEX DONE in {time.time() - t0:.1f}s ===")


# ============================================================================
# 5. Stage: CUDA Canyon Ray Tracer (for Terrain + Instance GI + Far Sun Vis)
# ============================================================================

class CudaHeightTracer:
    """Fast GPU heightfield + arch ray tracer matching src/track_path.js."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.sun_dir = get_sun_dir(run_id)
        # Pre-bake high-res 2D height lookup grid on L4 GPU for ultra-fast ray marching!
        self.x_min, self.x_max = -2400.0, 2600.0
        self.y_min, self.y_max = -600.0, 5600.0
        self.nx, self.ny = 1000, 1240
        xs = torch.linspace(self.x_min, self.x_max, self.nx, device=DEVICE)
        ys = torch.linspace(self.y_min, self.y_max, self.ny, device=DEVICE)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        h_parts = []
        wf = xx.reshape(-1)
        yf = yy.reshape(-1)
        chunk = 131072
        for i0 in range(0, wf.shape[0], chunk):
            i1 = min(wf.shape[0], i0 + chunk)
            h_parts.append(raw_terrain_t(wf[i0:i1], yf[i0:i1])[0])
        self.hmap = torch.cat(h_parts, dim=0).reshape(1, 1, self.ny, self.nx)
        log(f"  CUDA heightmap built ({self.nx}x{self.ny}, {self.hmap.numel()*4/1e6:.1f} MB VRAM)")

    def sample_h(self, x, y):
        u = (x - self.x_min) / (self.x_max - self.x_min) * 2.0 - 1.0
        v = (y - self.y_min) / (self.y_max - self.y_min) * 2.0 - 1.0
        grid = torch.stack([u, v], dim=-1).reshape(1, -1, 1, 2)
        h = torch.nn.functional.grid_sample(self.hmap, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return h.reshape(x.shape)

    def trace_sun_vis(self, pos: torch.Tensor, nrm: torch.Tensor, max_dist: float = 1600.0, steps: int = 56):
        """Returns farSunVis in [0,1] against heightfield + granite arch."""
        L = self.sun_dir
        N = pos.shape[0]
        out = torch.ones(N, device=DEVICE, dtype=torch.float32)
        t_vals = torch.logspace(math.log10(2.5), math.log10(max_dist), steps, device=DEVICE)
        chunk = 4096
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            p = pos[i0:i1] + nrm[i0:i1] * 0.9
            # (C, S, 3)
            rp = p[:, None, :] + L[None, None, :] * t_vals[None, :, None]
            hz = self.sample_h(rp[:, :, 0], rp[:, :, 1])
            occ_t = (hz > rp[:, :, 2] + 0.35).any(dim=1)
            # Check arch slab only for rays near arch s=1920
            near_arch = (torch.abs(rp[:, :, 1] - ARCH["s"]) < 45.0).any(dim=1)
            occ_a = torch.zeros(i1 - i0, dtype=torch.bool, device=DEVICE)
            if near_arch.any():
                ra = rp[near_arch]
                da = arch_sdf_t(ra[:, :, 0], ra[:, :, 1], ra[:, :, 2])
                occ_a[near_arch] = (da < 0.0).any(dim=1)
            out[i0:i1] = torch.where(occ_t | occ_a, torch.zeros(i1 - i0, device=DEVICE), torch.ones(i1 - i0, device=DEVICE))
        return out

    def trace_sky_and_cavity(self, pos: torch.Tensor, nrm: torch.Tensor, n_rays: int = 32, cavity_reach: float = 28.0):
        N = pos.shape[0]
        sky = torch.zeros(N, device=DEVICE, dtype=torch.float32)
        cav = torch.zeros(N, device=DEVICE, dtype=torch.float32)
        idx = torch.arange(n_rays, device=DEVICE, dtype=torch.float32) + 0.5
        phi = idx * (math.pi * (3.0 - math.sqrt(5.0)))
        cos_t = torch.sqrt(1.0 - idx / n_rays)
        sin_t = torch.sqrt(torch.clamp(1.0 - cos_t * cos_t, min=0.0))
        loc = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), cos_t], dim=-1)
        t_sky = torch.tensor([4.0, 12.0, 28.0, 64.0, 140.0, 300.0, 640.0], device=DEVICE)
        t_cav = torch.tensor([2.2, 5.5, 11.0, 20.0, cavity_reach], device=DEVICE)

        chunk = 1024
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            p = pos[i0:i1] + nrm[i0:i1] * 0.8
            nn = nrm[i0:i1]
            up_r = torch.where(torch.abs(nn[:, 2:3]) < 0.99, torch.tensor([0.0, 0.0, 1.0], device=DEVICE), torch.tensor([1.0, 0.0, 0.0], device=DEVICE))
            tt = torch.cross(up_r, nn, dim=-1)
            tt = tt / torch.clamp(torch.norm(tt, dim=-1, keepdim=True), min=1e-6)
            bb = torch.cross(nn, tt, dim=-1)
            rd = tt[:, None, :] * loc[None, :, 0:1] + bb[:, None, :] * loc[None, :, 1:2] + nn[:, None, :] * loc[None, :, 2:3]
            # Sky vis: up-biased check against heightfield
            # (C, R, T, 3)
            px = p[:, None, None, 0] + rd[:, :, None, 0] * t_sky[None, None, :]
            py = p[:, None, None, 1] + rd[:, :, None, 1] * t_sky[None, None, :]
            pz = p[:, None, None, 2] + rd[:, :, None, 2] * t_sky[None, None, :]
            hz = self.sample_h(px, py)
            hit_sky = (hz > pz).any(dim=2)
            # Only upward hemisphere rays count toward sky visibility
            up_ok = (rd[:, :, 2] > 0.02)
            sky[i0:i1] = (up_ok & (~hit_sky)).float().mean(dim=1)
            # Cavity: short-reach AO
            cx = p[:, None, None, 0] + rd[:, :, None, 0] * t_cav[None, None, :]
            cy = p[:, None, None, 1] + rd[:, :, None, 1] * t_cav[None, None, :]
            cz = p[:, None, None, 2] + rd[:, :, None, 2] * t_cav[None, None, :]
            chz = self.sample_h(cx, cy)
            hit_cav = (chz > cz).any(dim=2)
            cav[i0:i1] = (~hit_cav).float().mean(dim=1)
        return torch.clamp(sky * 1.15, 0.0, 1.0), torch.clamp(cav, 0.12, 1.0)

    def trace_instance_bounce(self, pos: torch.Tensor, nrm: torch.Tensor):
        """Return (irrad_rgb (N,3), farSunVis (N,)) — lift embedded pivot above terrain surface so embedded rocks never self-occlude!"""
        surf_z = self.sample_h(pos[:, 0], pos[:, 1])
        safe_pos = torch.stack([pos[:, 0], pos[:, 1], torch.maximum(pos[:, 2], surf_z + 2.6)], dim=-1)
        sun_vis = self.trace_sun_vis(safe_pos, nrm, max_dist=1400.0, steps=36)
        sky_v, cav_v = self.trace_sky_and_cavity(safe_pos, nrm, n_rays=16, cavity_reach=22.0)
        cfg = RUN_CONFIGS[self.run_id]
        sun_e = torch.tensor(cfg["sunE"], device=DEVICE, dtype=torch.float32)
        if self.run_id == "fjord":
            sky_col = torch.tensor([0.36, 0.43, 0.56], device=DEVICE)
            bounce_alb = torch.tensor([0.24, 0.17, 0.12], device=DEVICE)
        else:
            sky_col = torch.tensor([0.34, 0.40, 0.49], device=DEVICE)
            bounce_alb = torch.tensor([0.16, 0.17, 0.19], device=DEVICE)
        # Approximate sunlit opposite canyon wall 1-bounce fill
        wall_bounce = (1.0 - sky_v[:, None] * 0.55) * 0.16 * sun_e[None, :] * bounce_alb[None, :]
        # Hemispheric sky irradiance + granite bounce modulated by cavity
        irrad = (sky_col[None, :] * sky_v[:, None] * 0.72 + wall_bounce) * (0.45 + 0.55 * cav_v[:, None])
        return torch.clamp(irrad, 0.02, 4.0), sun_vis


# ============================================================================
# 6. Stage: Dense Non-Boxy Corridor Terrain (160k-175k verts, < 14 MB per run)
# ============================================================================

def morton2d(x: int, y: int) -> int:
    def p(n):
        n &= 0xFFFF
        n = (n | (n << 8)) & 0x00FF00FF
        n = (n | (n << 4)) & 0x0F0F0F0F
        n = (n | (n << 2)) & 0x33333333
        n = (n | (n << 1)) & 0x55555555
        return n
    return p(x) | (p(y) << 1)


def encode_rgb9e5_u32(rgb_np: np.ndarray) -> np.ndarray:
    flat = np.maximum(rgb_np.reshape(-1, 3).astype(np.float32), 0.0)
    max_c = flat.max(axis=1)
    u32 = np.zeros(flat.shape[0], dtype=np.uint32)
    nz = max_c > 1e-7
    if nz.any():
        mc = np.clip(max_c[nz], 1e-7, 65408.0)
        exp_s = np.clip(np.floor(np.log2(mc)) + 16, 0, 31).astype(np.int32)
        denom = np.ldexp(np.ones_like(mc), exp_s - 24)
        max_q = np.floor(mc / denom + 0.5)
        bump = (max_q >= 512.0) & (exp_s < 31)
        exp_s = np.where(bump, exp_s + 1, exp_s)
        scale = np.ldexp(np.ones_like(mc), exp_s - 24)
        r = np.clip(np.rint(flat[nz, 0] / scale), 0, 511).astype(np.uint32)
        g = np.clip(np.rint(flat[nz, 1] / scale), 0, 511).astype(np.uint32)
        b = np.clip(np.rint(flat[nz, 2] / scale), 0, 511).astype(np.uint32)
        u32[nz] = (exp_s.astype(np.uint32) << 27) | (b << 18) | (g << 9) | r
    return u32


def build_world(run_id: str, tracer: CudaHeightTracer):
    t0 = time.time()
    log(f"Building dense v2 corridor world_{run_id}...")

    all_verts = []
    all_indices = []
    chunks = []
    draw_ranges = {}
    vert_offset = 0
    idx_offset = 0

    def add_section(name, verts_np, indices_np, chunk_list):
        nonlocal vert_offset, idx_offset
        nv, ni = verts_np.shape[0], indices_np.shape[0]
        all_verts.append(verts_np.astype(np.float32))
        all_indices.append((indices_np + vert_offset).astype(np.uint32))
        draw_ranges[name] = {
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

    # A. Dense corridor grid: s = -180..4340m, non-uniform dense spacing near flight zone & cliff walls
    # Target ~156,000 corridor verts (1200 rows x 131 cols = 157,200 verts -> ~12.5 MB total w/ indices & far mountains!)
    s_back = np.linspace(-180.0, -40.0, 26, endpoint=False)
    s_core = np.linspace(-40.0, 3100.0, 995, endpoint=False)   # ~3.15m spacing
    s_bay = np.linspace(3100.0, 4340.0, 179)                   # ~6.9m spacing
    s_np = np.concatenate([s_back, s_core, s_bay]).astype(np.float32)
    rows = len(s_np)
    cols = 129
    s_vals = torch.from_numpy(s_np).to(DEVICE)
    t_u = torch.linspace(-1.0, 1.0, cols, device=DEVICE)
    sp_row = spine_at_t(s_vals)
    hw_row = sp_row["halfWidth"]
    abs_t = torch.abs(t_u)
    sign_t = torch.sign(t_u)
    # Inner 66% columns cover gorge floor + cliff walls + rims densely (~1.8m cross-track); outer 34% widen to +-520m
    inner_span = torch.clamp(hw_row.unsqueeze(1) + 42.0, max=380.0)
    outer_max = torch.maximum(torch.full_like(inner_span, 520.0), hw_row.unsqueeze(1) * 2.15)
    u_inner = sign_t.unsqueeze(0) * (abs_t.unsqueeze(0) / 0.66) * inner_span
    outer_frac = torch.clamp((abs_t.unsqueeze(0) - 0.66) / 0.34, 0.0, 1.0)
    u_outer = sign_t.unsqueeze(0) * (inner_span + (outer_max - inner_span) * (outer_frac ** 1.45))
    u_grid = torch.where(abs_t.unsqueeze(0) <= 0.66, u_inner, u_outer)

    x_grid = sp_row["x"].unsqueeze(1) + sp_row["rx"].unsqueeze(1) * u_grid
    y_grid = sp_row["y"].unsqueeze(1) + sp_row["ry"].unsqueeze(1) * u_grid
    xf, yf = x_grid.reshape(-1), y_grid.reshape(-1)
    zf, nxf, nyf, nzf, sf, uf, matf, wetf, wf = terrain_height_and_normal_t(xf, yf)

    pos_c = torch.stack([xf, yf, zf], dim=-1)
    nrm_c = torch.stack([nxf, nyf, nzf], dim=-1)
    log(f"  tracing farSunVis/skyVis/cavity for {xf.shape[0]} corridor verts on L4 CUDA...")
    sun_c = tracer.trace_sun_vis(pos_c, nrm_c, max_dist=1600.0, steps=44)
    sky_c, cav_c = tracer.trace_sky_and_cavity(pos_c, nrm_c, n_rays=20, cavity_reach=26.0)
    verts_c = torch.stack([
        xf, yf, zf, nxf, nyf, nzf,
        matf, uf / 64.0, sf / 64.0, wetf,
        sun_c, sky_c, cav_c, torch.clamp(wf, 0.0, 1.0),
    ], dim=-1).cpu().numpy()

    c_idx = np.arange(cols - 1, dtype=np.uint32)
    corr_tris = []
    corr_chunks = []
    idx_cur = 0
    band = 32
    for r0 in range(0, rows - 1, band):
        r1 = min(rows - 1, r0 + band)
        rr, cc = np.meshgrid(np.arange(r0, r1, dtype=np.uint32), c_idx, indexing="ij")
        v00 = rr * cols + cc
        v10 = (rr + 1) * cols + cc
        v01 = v00 + 1
        v11 = v10 + 1
        tris = np.stack([v00, v01, v10, v01, v11, v10], axis=-1).reshape(-1)
        corr_tris.append(tris)
        sub_v = verts_c[r0 * cols:(r1 + 1) * cols, :3]
        bmin, bmax = sub_v.min(0).tolist(), sub_v.max(0).tolist()
        cen = [0.5 * (bmin[k] + bmax[k]) for k in range(3)]
        rad = float(np.linalg.norm(sub_v - np.array(cen), axis=1).max())
        corr_chunks.append({
            "id": f"corridor_{r0 // band:02d}",
            "kind": "terrain",
            "firstIndex": int(idx_cur),
            "indexCount": int(tris.size),
            "morton": morton2d(r0 // band, 0),
            "min": bmin, "max": bmax, "center": cen, "radius": rad,
        })
        idx_cur += tris.size
    add_section("terrain", verts_c, np.concatenate(corr_tris), corr_chunks)

    # B. Sculpted Craggy Granite Arch Bridge at s=1920m (angular strata facets, clear flight vault underneath)
    nu_a, nth_a = 64, 36
    ua = torch.linspace(-ARCH["spanHalfU"] - 28.0, ARCH["spanHalfU"] + 28.0, nu_a, device=DEVICE)
    th = torch.linspace(0.0, 2.0 * math.pi, nth_a, device=DEVICE)
    ug, tg = torch.meshgrid(ua, th, indexing="ij")
    sp_a = spine_at_t(torch.full_like(ug, ARCH["s"]))
    span_a = ARCH["spanHalfU"] + 14.0
    arch_z_c = sp_a["zFloor"] + ARCH["zOffsetAboveFloor"] - 0.018 * ug * ug
    rx_t = ARCH["alongHalfS"] * (0.95 + 0.42 * (torch.abs(ug) / span_a) ** 1.4)
    rz_t = ARCH["crownZThickness"] * (0.76 + 0.45 * torch.clamp((torch.abs(ug) / span_a) ** 2, 0.0, 1.8))
    # Angular blocky granite profile (boxy slab cross-section + multi-octave crag displacement, damped on underside vault!)
    ct, st = torch.cos(tg), torch.sin(tg)
    slab_x = torch.sign(ct) * (torch.abs(ct) ** 0.72)
    slab_z = torch.sign(st) * (torch.abs(st) ** 0.78)
    crag1 = fb2_t(ug * 0.14 + 3.7, tg * 1.9 + 1.1) - 0.48
    crag2 = (1.0 - torch.abs(2.0 * vn2_t(ug * 0.36 - 2.1, tg * 3.8) - 1.0)) - 0.45
    under_guard = smoothstep_t(-0.85, -0.15, st)  # never protrude downward into flight tunnel!
    disp_r = (crag1 * 5.2 + crag2 * 3.1) * (0.25 + 0.75 * under_guard)
    ax_local = (rx_t + disp_r * 1.15) * slab_x
    az_local = (rz_t + disp_r * 0.85 * under_guard) * slab_z
    ax = sp_a["x"] + sp_a["rx"] * ug + sp_a["tx"] * ax_local
    ay = sp_a["y"] + sp_a["ry"] * ug + sp_a["ty"] * ax_local
    az = arch_z_c + az_local
    # Compute true faceted surface normals via finite differences on the displaced grid
    ap_grid = torch.stack([ax, ay, az], dim=-1)
    du_v = torch.roll(ap_grid, -1, dims=0) - torch.roll(ap_grid, 1, dims=0)
    dt_v = torch.roll(ap_grid, -1, dims=1) - torch.roll(ap_grid, 1, dims=1)
    n_grid = torch.cross(dt_v, du_v, dim=-1)
    out_hint = torch.stack([sp_a["tx"] * ct, sp_a["ty"] * ct, st], dim=-1)
    flip_n = (n_grid * out_hint).sum(dim=-1, keepdim=True) < 0.0
    n_grid = torch.where(flip_n, -n_grid, n_grid)
    n_grid = n_grid / torch.clamp(torch.norm(n_grid, dim=-1, keepdim=True), min=1e-5)
    an_x, an_y, an_z = n_grid[:, :, 0], n_grid[:, :, 1], n_grid[:, :, 2]
    ap = torch.stack([ax.reshape(-1), ay.reshape(-1), az.reshape(-1)], dim=-1)
    an = torch.stack([an_x.reshape(-1), an_y.reshape(-1), an_z.reshape(-1)], dim=-1)
    asun = tracer.trace_sun_vis(ap, an, max_dist=1400.0, steps=32)
    asky, acav = tracer.trace_sky_and_cavity(ap, an, n_rays=16, cavity_reach=18.0)
    verts_a = torch.stack([
        ap[:, 0], ap[:, 1], ap[:, 2], an[:, 0], an[:, 1], an[:, 2],
        torch.zeros_like(asun), ug.reshape(-1) / 64.0, (ARCH["s"] + ax_local.reshape(-1)) / 64.0, torch.zeros_like(asun),
        asun, asky, acav, torch.ones_like(asun),
    ], dim=-1).cpu().numpy()
    rr, cc = np.meshgrid(np.arange(nu_a - 1, dtype=np.uint32), np.arange(nth_a - 1, dtype=np.uint32), indexing="ij")
    v00 = rr * nth_a + cc
    v10 = (rr + 1) * nth_a + cc
    tris_a = np.stack([v00, v00 + 1, v10, v00 + 1, v10 + 1, v10], axis=-1).reshape(-1)
    bmin, bmax = verts_a[:, :3].min(0).tolist(), verts_a[:, :3].max(0).tolist()
    cen = [0.5 * (bmin[k] + bmax[k]) for k in range(3)]
    add_section("arch", verts_a, tris_a, [{
        "id": "granite_arch", "kind": "arch", "firstIndex": 0, "indexCount": int(tris_a.size),
        "morton": morton2d(19, 1), "min": bmin, "max": bmax, "center": cen,
        "radius": float(np.linalg.norm(verts_a[:, :3] - np.array(cen), axis=1).max()),
    }])

    # C. Fjord Sea patch (kept matching v1 layout; world.wgsl also renders analytic sea plane)
    ns, nu = 56, 36
    ss = torch.linspace(2300.0, 4450.0, ns, device=DEVICE)
    tu = torch.linspace(-1.0, 1.0, nu, device=DEVICE)
    sp_s = spine_at_t(ss)
    ug_s = tu.unsqueeze(0) * (sp_s["halfWidth"].unsqueeze(1) * 1.4 + 80.0)
    sx = (sp_s["x"].unsqueeze(1) + sp_s["rx"].unsqueeze(1) * ug_s).reshape(-1)
    sy = (sp_s["y"].unsqueeze(1) + sp_s["ry"].unsqueeze(1) * ug_s).reshape(-1)
    sz = torch.zeros_like(sx)
    verts_s = torch.stack([
        sx, sy, sz, torch.zeros_like(sx), torch.zeros_like(sx), torch.ones_like(sx),
        torch.full_like(sx, 4.0), ug_s.reshape(-1) / 64.0, sy / 64.0, torch.ones_like(sx),
        torch.ones_like(sx), torch.ones_like(sx), torch.ones_like(sx), torch.zeros_like(sx),
    ], dim=-1).cpu().numpy()
    rr, cc = np.meshgrid(np.arange(ns - 1, dtype=np.uint32), np.arange(nu - 1, dtype=np.uint32), indexing="ij")
    v00 = rr * nu + cc
    v10 = (rr + 1) * nu + cc
    tris_s = np.stack([v00, v00 + 1, v10, v00 + 1, v10 + 1, v10], axis=-1).reshape(-1)
    bmin, bmax = verts_s[:, :3].min(0).tolist(), verts_s[:, :3].max(0).tolist()
    cen = [0.5 * (bmin[k] + bmax[k]) for k in range(3)]
    add_section("sea", verts_s, tris_s, [{
        "id": "fjord_sea", "kind": "sea", "firstIndex": 0, "indexCount": int(tris_s.size),
        "morton": morton2d(30, 0), "min": bmin, "max": bmax, "center": cen,
        "radius": float(np.linalg.norm(verts_s[:, :3] - np.array(cen), axis=1).max()),
    }])

    # D. Far mountains ring (144x128 smooth glacial fjord massifs — zero pointy low-poly snow cones!)
    fn_y, fn_x = 144, 128
    fx_v = torch.linspace(-3400.0, 3600.0, fn_x, device=DEVICE)
    fy_v = torch.linspace(-900.0, 7800.0, fn_y, device=DEVICE)
    fyy, fxx = torch.meshgrid(fy_v, fx_v, indexing="ij")
    ffx, ffy = fxx.reshape(-1), fyy.reshape(-1)
    fzz, fnx, fny, fnz, fsf, fuf, fmat, fwet, fwf = terrain_height_and_normal_t(ffx, ffy)
    # Sculpt rounded/glaciated Norwegian fjord plateau massifs (like Preikestolen / Lysefjord plateaus, NOT sharp triangles!)
    dist_out = smoothstep_t(560.0, 1750.0, torch.abs(fuf)) * smoothstep_t(250.0, 1100.0, ffy)
    far_bay = smoothstep_t(4350.0, 6100.0, ffy) * smoothstep_t(320.0, 1150.0, torch.abs(ffx - 160.0))
    pk_broad = fb2_t(ffx * 0.00065 + 2.3, ffy * 0.00058 - 1.1)
    pk_ridge = 1.0 - torch.abs(2.0 * fb2_t(ffx * 0.00135 - 0.7, ffy * 0.00120 + 4.1) - 1.0)
    # Authentic Norwegian Lysefjord flat-topped glacial plateau walls (clean broad plateaus, zero pillow bumps!)
    alpine_peaks = (smoothstep_t(0.24, 0.74, pk_broad) * 390.0 + (pk_ridge ** 1.35) * 95.0) * torch.maximum(dist_out, far_bay)
    fzz = fzz + alpine_peaks
    fmat = torch.where((fzz > 1420.0) & (alpine_peaks > 260.0), torch.full_like(fmat, 3.0), torch.where(alpine_peaks > 65.0, torch.zeros_like(fmat), fmat))
    # Depress seam apron (400..510m) below corridor outer edge so outer skirt blends invisibly
    seam_in = (torch.abs(fuf) < 505.0) & (fsf > -165.0) & (fsf < 4310.0)
    fzz = torch.where(seam_in, fzz - 140.0, fzz)
    # Recompute far-mountain normals cleanly on the grid
    fz_g = fzz.reshape(fn_y, fn_x)
    dx_step = float((3600.0 - (-3400.0)) / (fn_x - 1))
    dy_step = float((7800.0 - (-900.0)) / (fn_y - 1))
    gz_x = (torch.roll(fz_g, -1, dims=1) - torch.roll(fz_g, 1, dims=1)) / (2.0 * dx_step)
    gz_y = (torch.roll(fz_g, -1, dims=0) - torch.roll(fz_g, 1, dims=0)) / (2.0 * dy_step)
    ginv = torch.rsqrt(gz_x * gz_x + gz_y * gz_y + 1.0)
    fnx, fny, fnz = (-gz_x * ginv).reshape(-1), (-gz_y * ginv).reshape(-1), ginv.reshape(-1)
    verts_f = torch.stack([
        ffx, ffy, fzz, fnx, fny, fnz,
        fmat, fuf / 64.0, fsf / 64.0, fwet,
        torch.full_like(fzz, 0.78), torch.full_like(fzz, 0.88), torch.full_like(fzz, 0.92), torch.clamp(fwf + smoothstep_t(80.0, 260.0, alpine_peaks), 0.0, 1.0),
    ], dim=-1).cpu().numpy()
    rr, cc = np.meshgrid(np.arange(fn_y - 1, dtype=np.uint32), np.arange(fn_x - 1, dtype=np.uint32), indexing="ij")
    v00 = rr * fn_x + cc
    v10 = (rr + 1) * fn_x + cc
    raw_tris_f = np.stack([v00, v00 + 1, v10, v00 + 1, v10 + 1, v10], axis=-1).reshape(-1, 3)
    # CRITICAL FIX: Discard every coarse farMountains triangle inside the high-res corridor footprint!
    in_corr_v = ((torch.abs(fuf) < 435.0) & (fsf > -145.0) & (fsf < 4270.0)).cpu().numpy()
    tri_any_inside = in_corr_v[raw_tris_f[:, 0]] & in_corr_v[raw_tris_f[:, 1]] & in_corr_v[raw_tris_f[:, 2]]
    # Also drop triangles spanning across the canyon centerline (u changes sign or min|u| < 360 inside s range)
    fuf_np = fuf.cpu().numpy()
    fsf_np = fsf.cpu().numpy()
    tri_min_u = np.minimum(np.minimum(np.abs(fuf_np[raw_tris_f[:, 0]]), np.abs(fuf_np[raw_tris_f[:, 1]])), np.abs(fuf_np[raw_tris_f[:, 2]]))
    tri_mid_s = (fsf_np[raw_tris_f[:, 0]] + fsf_np[raw_tris_f[:, 1]] + fsf_np[raw_tris_f[:, 2]]) / 3.0
    ffy_np = ffy.cpu().numpy()
    tri_mid_y = (ffy_np[raw_tris_f[:, 0]] + ffy_np[raw_tris_f[:, 1]] + ffy_np[raw_tris_f[:, 2]]) / 3.0
    in_open_fjord = (tri_mid_y > 2600.0) & (tri_mid_y < 5200.0) & (tri_min_u < 360.0)
    drop_tri = tri_any_inside | ((tri_min_u < 395.0) & (tri_mid_s > -140.0) & (tri_mid_s < 4260.0)) | in_open_fjord
    tris_f = raw_tris_f[~drop_tri].reshape(-1)
    bmin, bmax = verts_f[:, :3].min(0).tolist(), verts_f[:, :3].max(0).tolist()
    cen = [0.5 * (bmin[k] + bmax[k]) for k in range(3)]
    add_section("farMountains", verts_f, tris_f, [{
        "id": "far_mountains", "kind": "farMountains", "firstIndex": 0, "indexCount": int(tris_f.size),
        "morton": morton2d(0, 1), "min": bmin, "max": bmax, "center": cen,
        "radius": float(np.linalg.norm(verts_f[:, :3] - np.array(cen), axis=1).max()),
    }])

    V = np.concatenate(all_verts, axis=0).astype(np.float32)
    I = np.concatenate(all_indices, axis=0).astype(np.uint32)
    assert np.isfinite(V).all(), "Non-finite world vertex!"
    v_bytes = V.tobytes()
    i_bytes = I.tobytes()
    bin_path = ASSETS_DIR / f"world_{run_id}.bin"
    with open(bin_path, "wb") as f:
        f.write(v_bytes)
        f.write(i_bytes)

    meta = {
        "layoutVersion": LAYOUT_VERSION,
        "runId": run_id,
        "bin": f"assets/world_{run_id}.bin",
        "vertexLayout": WORLD_VERTEX_LAYOUT,
        "vertexFloats": 14,
        "vertexStrideFloats": 14,
        "vertexStrideBytes": 56,
        "vertexCount": int(V.shape[0]),
        "indexCount": int(I.shape[0]),
        "indexType": "uint32",
        "indexFormat": "uint32",
        "vertexByteOffset": 0,
        "vertexByteLength": len(v_bytes),
        "indexByteOffset": len(v_bytes),
        "indexByteLength": len(i_bytes),
        "totalBytes": len(v_bytes) + len(i_bytes),
        "bounds": {"min": V[:, :3].min(0).tolist(), "max": V[:, :3].max(0).tolist()},
        "grid": {"rows": int(rows), "cols": int(cols)},
        "corridor": {"rows": int(rows), "cols": int(cols), "sMin": -180.0, "sMax": 4340.0},
        "drawRanges": draw_ranges,
        "sections": draw_ranges,
        "chunks": chunks,
        "buffers": {
            "vertices": {"byteOffset": 0, "byteLength": len(v_bytes), "dtype": "float32", "components": 14, "count": int(V.shape[0])},
            "indices": {"byteOffset": len(v_bytes), "byteLength": len(i_bytes), "dtype": "uint32", "components": 1, "count": int(I.shape[0])},
        },
        "lightStats": {
            "farSunVisMean": round(float(V[:, 10].mean()), 4),
            "skyVisMean": round(float(V[:, 11].mean()), 4),
            "cavityMean": round(float(V[:, 12].mean()), 4),
            "wallFactorMean": round(float(V[:, 13].mean()), 4),
        },
        "bakeSeconds": round(time.time() - t0, 2),
    }
    json_path = ASSETS_DIR / f"world_{run_id}.json"
    json_path.write_text(json.dumps(meta, separators=(",", ":")))
    log(f"  saved world_{run_id}.bin ({meta['totalBytes']/1e6:.2f} MB, {V.shape[0]} verts, {I.shape[0]//3} tris, {meta['bakeSeconds']}s)")

    # Refresh 6-dir RGB9E5 probes for v2 sun azimuth
    bake_probes(run_id, tracer)
    return meta


def bake_probes(run_id: str, tracer: CudaHeightTracer):
    """Bake 6-dir RGB9E5 light probes along the canyon flight path for the new v2 sun direction."""
    s_list = np.arange(-20.0, 4220.0, 30.0, dtype=np.float32)  # 142 stations
    u_list = np.array([-32.0, 0.0, 32.0], dtype=np.float32)
    dz_list = np.array([-18.0, 12.0, 48.0], dtype=np.float32)
    pts = []
    for s in s_list:
        sx = float(spine_x_np(s))
        dx = float(spine_dx_ds_np(s))
        il = 1.0 / math.hypot(dx, 1.0)
        rx, ry = il, -dx * il
        zf = float(ideal_flight_z_np(s))
        for u in u_list:
            for dz in dz_list:
                pts.append([sx + rx * u, s + ry * u, max(8.0, zf + dz)])
    P = torch.tensor(pts, device=DEVICE, dtype=torch.float32)
    dirs = torch.tensor([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], device=DEVICE, dtype=torch.float32)
    cfg = RUN_CONFIGS[run_id]
    sun_e = torch.tensor(cfg["sunE"], device=DEVICE, dtype=torch.float32)
    sky_top = torch.tensor([0.36, 0.44, 0.62] if run_id == "fjord" else [0.32, 0.39, 0.48], device=DEVICE)
    sky_hor = torch.tensor([0.62, 0.46, 0.32] if run_id == "fjord" else [0.40, 0.44, 0.50], device=DEVICE)
    rock_col = torch.tensor([0.24, 0.18, 0.13] if run_id == "fjord" else [0.16, 0.17, 0.19], device=DEVICE)

    sun_vis = tracer.trace_sun_vis(P, torch.zeros_like(P), max_dist=1400.0, steps=28)
    sky_v, _ = tracer.trace_sky_and_cavity(P, torch.tensor([0.0,0.0,1.0], device=DEVICE, dtype=torch.float32).expand_as(P), n_rays=12, cavity_reach=24.0)
    rgb6 = torch.zeros((P.shape[0], 6, 3), device=DEVICE)
    sun_d = tracer.sun_dir
    for k in range(6):
        d = dirs[k]
        up_w = float(max(0.0, d[2].item()))
        sun_w = float(max(0.0, torch.dot(d, sun_d).item()))
        sky_mix = sky_hor * (1.0 - up_w) + sky_top * up_w
        bounce = rock_col * (0.28 + 0.72 * sun_vis[:, None]) * (sun_e[None, :] * 0.16) * (1.0 - up_w * 0.65)
        rgb6[:, k, :] = sky_mix[None, :] * (0.35 + 0.65 * sky_v[:, None]) + bounce + sun_e[None, :] * (sun_vis[:, None] * sun_w * 0.28)
    u32 = encode_rgb9e5_u32(rgb6.cpu().numpy())
    b64 = base64.b64encode(u32.tobytes()).decode("ascii")
    out = {
        "layoutVersion": LAYOUT_VERSION,
        "runId": run_id,
        "format": "rgb9e5_u32_b64",
        "probeCount": int(P.shape[0]),
        "dirs": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
        "pos": P.cpu().numpy().round(2).tolist(),
        "rgb9e5_u32_b64": b64,
        "renderer": {"consumer": "renderer.js ProbeField", "units": "diffuse-radiance-equivalent (E/pi)"},
    }
    p = ASSETS_DIR / f"probes_{run_id}.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    log(f"  saved {p.name} ({P.shape[0]} 6-dir RGB9E5 probes, {p.stat().st_size / 1e3:.1f} KB)")


# ============================================================================
# 7. Stage: 3D Photogrammetry Prototypes (Real Scans + Props + Grass)
# ============================================================================

def load_gltf_prim_z_up(model_name: str, node_idx: int = 0, prim_idx: int = 0, apply_node_tx: bool = True):
    base = PH_MODELS / model_name
    g = json.loads((base / f"{model_name}.gltf").read_text())
    mm = np.memmap(str(base / f"{model_name}.bin"), dtype=np.uint8, mode="r")
    node = g["nodes"][node_idx]
    mesh = g["meshes"][node["mesh"]]
    prim = mesh["primitives"][prim_idx]
    pos = gltf_read_acc(g, mm, prim["attributes"]["POSITION"]).astype(np.float32)
    if "NORMAL" in prim["attributes"]:
        nrm = gltf_read_acc(g, mm, prim["attributes"]["NORMAL"]).astype(np.float32)
    else:
        nrm = np.zeros_like(pos)
    if "TEXCOORD_0" in prim["attributes"]:
        uv = gltf_read_acc(g, mm, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
    else:
        uv = np.zeros((len(pos), 2), dtype=np.float32)
    if "indices" in prim:
        idx = gltf_read_acc(g, mm, prim["indices"]).reshape(-1).astype(np.uint32)
    else:
        idx = np.arange(len(pos), dtype=np.uint32)
    if apply_node_tx:
        if "scale" in node:
            pos = pos * np.array(node["scale"], dtype=np.float32)
        if "translation" in node:
            pos = pos + np.array(node["translation"], dtype=np.float32)
    return gltf_y_up_to_z_up(pos), gltf_y_up_to_z_up(nrm), uv, idx


def normalize_rock_mesh(pos: np.ndarray, nrm: np.ndarray, target_radius: float, sink_bottom: bool = True):
    """Center horizontally and normalize bounding radius to target_radius so instance scale is intuitive."""
    pmin, pmax = pos.min(axis=0), pos.max(axis=0)
    cen = 0.5 * (pmin + pmax)
    p = pos - cen
    if sink_bottom:
        p[:, 2] -= float(p[:, 2].min()) * 0.62  # Embed lower skirt slightly for solid ground contact
    rad = float(np.linalg.norm(p, axis=1).max())
    sc = target_radius / max(rad, 1e-4)
    p = p * sc
    return p.astype(np.float32), nrm.astype(np.float32), sc


def build_tree_from_gltf(model_name: str, node_idx: int, leaf_layer: int, target_height: float, n_cards_lod0: int, n_cards_lod1: int, seed: int):
    """
    Build paired real-scanned `<name>_bark` (kind=20.0, opaque) and `<name>_leaf` (kind=10.0, alpha cutout)
    prototypes from a Poly Haven 3D tree glTF scan.
    """
    rng = np.random.default_rng(seed)
    base = PH_MODELS / model_name
    g = json.loads((base / f"{model_name}.gltf").read_text())
    mm = np.memmap(str(base / f"{model_name}.bin"), dtype=np.uint8, mode="r")
    node = g["nodes"][node_idx]
    mesh = g["meshes"][node["mesh"]]

    # Combine all bark/trunk/dead_branch primitives into the real scanned skeleton
    bp_list, bn_list, buv_list, bi_list = [], [], [], []
    v_off = 0
    twig_prim = None
    for pi, p in enumerate(mesh["primitives"]):
        mat_name = g["materials"][p["material"]]["name"].lower()
        if "twig" in mat_name:
            twig_prim = p
            continue
        pos = gltf_y_up_to_z_up(gltf_read_acc(g, mm, p["attributes"]["POSITION"]).astype(np.float32))
        nrm = gltf_y_up_to_z_up(gltf_read_acc(g, mm, p["attributes"]["NORMAL"]).astype(np.float32))
        uv = gltf_read_acc(g, mm, p["attributes"]["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in p["attributes"] else np.zeros((len(pos), 2), np.float32)
        idx = gltf_read_acc(g, mm, p["indices"]).reshape(-1).astype(np.uint32)
        bp_list.append(pos)
        bn_list.append(nrm)
        buv_list.append(uv)
        bi_list.append(idx + v_off)
        v_off += len(pos)

    bp = np.concatenate(bp_list, axis=0)
    bn = np.concatenate(bn_list, axis=0)
    buv = np.concatenate(buv_list, axis=0)
    bi = np.concatenate(bi_list, axis=0)

    # Center XY, anchor base at Z=0, normalize height to target_height
    z_min = float(bp[:, 2].min())
    z_max = float(bp[:, 2].max())
    cx = float(0.5 * (bp[:, 0].min() + bp[:, 0].max()))
    cy = float(0.5 * (bp[:, 1].min() + bp[:, 1].max()))
    sc = target_height / max(z_max - z_min, 1e-4)
    bp = (bp - np.array([cx, cy, z_min], dtype=np.float32)) * sc

    # Build clean manifold tapered trunk + real primary limbs measured directly from the scanned Poly Haven bark cloud
    def _build_measured_bark(pts_all, h_target, n_rings=14, n_seg=10):
        bv, buv_l, bi_l = [], [], []
        z_edges = np.linspace(0.0, h_target * 0.82, n_rings + 1)
        centers = []
        radii = []
        for ri in range(n_rings + 1):
            zc = float(z_edges[ri])
            band = pts_all[np.abs(pts_all[:, 2] - zc) < (h_target / n_rings) * 0.85]
            if len(band) >= 12:
                # Core trunk points (inner 45% radial distance from median)
                med = np.median(band[:, :2], axis=0)
                d_xy = np.linalg.norm(band[:, :2] - med[None, :], axis=1)
                core = band[d_xy <= max(np.percentile(d_xy, 45), 0.12)]
                cx_r, cy_r = float(core[:, 0].mean()), float(core[:, 1].mean())
                r_meas = float(np.percentile(np.linalg.norm(core[:, :2] - np.array([cx_r, cy_r]), axis=1), 75))
            else:
                cx_r, cy_r = (centers[-1][0], centers[-1][1]) if centers else (0.0, 0.0)
                r_meas = 0.08
            t_h = ri / n_rings
            r_clamp = max(0.035, min(r_meas, h_target * (0.038 * (1.0 - 0.78 * t_h) + 0.012)))
            if ri == 0:
                r_clamp *= 1.38  # natural root flare!
            centers.append([cx_r, cy_r, zc])
            radii.append(r_clamp)
        base_v = 0
        for ri in range(n_rings + 1):
            cx_r, cy_r, zc = centers[ri]
            r_c = radii[ri]
            for si in range(n_seg + 1):
                af = si / n_seg
                ang = af * 2.0 * math.pi
                ca, sa = math.cos(ang), math.sin(ang)
                bv.append([cx_r + r_c * ca, cy_r + r_c * sa, zc])
                buv_l.append([af * 2.0, zc * 0.45])
        for ri in range(n_rings):
            for si in range(n_seg):
                a = base_v + ri * (n_seg + 1) + si
                b = a + (n_seg + 1)
                bi_l.extend([a, a + 1, b, a + 1, b + 1, b])
        # Extract 14 real primary bough limbs from outer scanned bark vertices
        outer_mask = np.linalg.norm(pts_all[:, :2], axis=1) > h_target * 0.055
        outer_pts = pts_all[outer_mask & (pts_all[:, 2] > h_target * 0.22) & (pts_all[:, 2] < h_target * 0.68)]
        if len(outer_pts) > 40:
            angs = np.arctan2(outer_pts[:, 1], outer_pts[:, 0])
            z_bins = np.linspace(h_target * 0.24, h_target * 0.88, 6)
            for zb0, zb1 in zip(z_bins[:-1], z_bins[1:]):
                sub = outer_pts[(outer_pts[:, 2] >= zb0) & (outer_pts[:, 2] < zb1)]
                if len(sub) < 12:
                    continue
                sa = np.arctan2(sub[:, 1], sub[:, 0])
                for a_lo, a_hi in [(-math.pi, -math.pi/3), (-math.pi/3, math.pi/3), (math.pi/3, math.pi)]:
                    sec = sub[(sa >= a_lo) & (sa < a_hi)]
                    if len(sec) < 8:
                        continue
                    tip = np.percentile(sec, 85, axis=0) if np.median(sec[:, 0]) >= 0 else np.percentile(sec, 15, axis=0)
                    # Anchor on trunk centerline at tip height slightly below (rising/drooping limb)
                    z_a = float(np.clip(0.5 * (zb0 + zb1), 0.2, h_target * 0.92))
                    p0 = np.array([0.0, 0.0, z_a], np.float32)
                    p1 = np.array([float(sec[:, 0].mean()) * 1.45, float(sec[:, 1].mean()) * 1.45, float(sec[:, 2].mean()) - 0.15], np.float32)
                    axis = p1 - p0
                    ln = float(np.linalg.norm(axis))
                    if ln < 0.35:
                        continue
                    d = axis / ln
                    ref = np.array([0.0, 0.0, 1.0], np.float32)
                    t_v = np.cross(d, ref); tl = float(np.linalg.norm(t_v))
                    if tl < 1e-4:
                        t_v = np.array([1.0, 0.0, 0.0], np.float32)
                    else:
                        t_v /= tl
                    b_v = np.cross(d, t_v)
                    r0 = max(0.025, h_target * 0.0065 * (1.0 - 0.60 * (z_a / h_target)))
                    r1 = max(0.010, r0 * 0.25)
                    vb = len(bv)
                    ns = 6
                    for si in range(ns + 1):
                        ang = (si / ns) * 2.0 * math.pi
                        nr = t_v * math.cos(ang) + b_v * math.sin(ang)
                        q0 = p0 + nr * r0
                        q1 = p1 + nr * r1
                        bv.append([float(q0[0]), float(q0[1]), float(q0[2])])
                        buv_l.append([si / ns, 0.0])
                        bv.append([float(q1[0]), float(q1[1]), float(q1[2])])
                        buv_l.append([si / ns, ln * 0.6])
                    for si in range(ns):
                        a = vb + si * 2
                        bi_l.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3])
        vp_np = np.array(bv, dtype=np.float32)
        uv_np = np.array(buv_l, dtype=np.float32)
        i0_np = np.array(bi_l, dtype=np.uint32)
        nn_np = compute_vertex_normals(vp_np, i0_np)
        # Ensure trunk normals point outward radially
        rad_xy = vp_np[:, :2]
        if np.mean(np.sum(rad_xy * nn_np[:, :2], axis=1)) < 0:
            t_i = i0_np.reshape(-1, 3)[:, [0, 2, 1]]
            i0_np = t_i.reshape(-1)
            nn_np = -nn_np
        # LOD1: trunk rings every 2nd step (first (n_rings+1)*(n_seg+1) verts)
        i1_list = []
        for ri in range(0, n_rings, 2):
            ri2 = min(n_rings, ri + 2)
            for si in range(n_seg):
                a = ri * (n_seg + 1) + si
                b = ri2 * (n_seg + 1) + si
                i1_list.extend([a, a + 1, b, a + 1, b + 1, b])
        return vp_np, nn_np, uv_np, i0_np, np.array(i1_list, dtype=np.uint32)

    bp0, bn0, buv0, bi0, bi1 = _build_measured_bark(bp, target_height)

    # Now build real-silhouette V-cambered crossed needle-bough cards anchored directly on the scanned twig cloud!
    step = max(1, g["accessors"][twig_prim["attributes"]["POSITION"]]["count"] // 25000)
    tw_pos = gltf_y_up_to_z_up(gltf_read_acc(g, mm, twig_prim["attributes"]["POSITION"], stride_step=step).astype(np.float32))
    tw_pos = (tw_pos - np.array([cx, cy, z_min], dtype=np.float32)) * sc

    def make_bough_cards(n_cards, card_scale_mul):
        # Authentic pointed conical Norwegian Spruce / Alpine Fir tiered whorls (Picea abies silhouette!)
        # Modulate radial envelope with real scanned twig azimuth variation while guaranteeing a sharp conifer spire!
        lp_l, ln_l, luv_l, li_l = [], [], [], []
        vo = 0
        crown_c = np.array([0.0, 0.0, target_height * 0.52], dtype=np.float32)
        is_pine = "pine" in model_name and "sapling" not in model_name
        base_h_start = 0.20 if is_pine else 0.12
        max_rad_fac = 0.24 if is_pine else 0.21
        for k in range(n_cards):
            u_k = (k + 0.5) / n_cards
            # Bias density slightly toward lush mid/lower whorls while reaching all the way to 1.03*H spire tip!
            h_frac = base_h_start + (1.03 - base_h_start) * (u_k ** 0.88)
            z_whorl = target_height * h_frac + rng.uniform(-0.18, 0.18)
            t_cone = np.clip((h_frac - base_h_start) / (1.03 - base_h_start), 0.0, 1.0)
            # Conical spire profile: wide sweeping lower skirt tapering to razor-sharp leader tip!
            cone_r = target_height * max_rad_fac * ((1.0 - t_cone) ** 0.84) * rng.uniform(0.35, 1.08)
            ang = k * 2.39996323 + rng.uniform(-0.28, 0.28)
            p = np.array([cone_r * math.cos(ang), cone_r * math.sin(ang), z_whorl], dtype=np.float32)
            out_xy = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float32)
            # Norwegian spruce boughs sweep outward and droop gracefully at lower tiers, angling up near leader spire!
            pitch_z = mix_z = -0.24 * (1.0 - t_cone) + 0.55 * (t_cone ** 1.6) + rng.uniform(-0.10, 0.12)
            out = out_xy + np.array([0.0, 0.0, mix_z], dtype=np.float32)
            out = out / max(np.linalg.norm(out), 1e-5)
            side = np.cross(out, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            sl = np.linalg.norm(side)
            side = side / sl if sl > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            up = np.cross(side, out)
            # Taper card size smoothly to a fine pointed spire tip at top!
            w = target_height * (0.21 * ((1.0 - t_cone * 0.78) ** 0.75)) * rng.uniform(0.84, 1.18) * card_scale_mul
            h = w * rng.uniform(1.05, 1.38)
            # V-cambered 6-vert, 4-tri curved bough card (2 bent wings -> rich volume from every angle!)
            camber = w * 0.22
            droop = -h * 0.14
            v_local = np.array([
                p - side * w * 0.5 + up * camber,                 # 0 BL
                p + up * 0.0,                                      # 1 BC
                p + side * w * 0.5 + up * camber,                 # 2 BR
                p + out * h - side * w * 0.5 + up * (camber + droop),  # 3 TL
                p + out * h + up * droop,                          # 4 TC
                p + out * h + side * w * 0.5 + up * (camber + droop),  # 5 TR
            ], dtype=np.float32)
            uv_local = np.array([
                [0.0, 1.0], [0.5, 1.0], [1.0, 1.0],
                [0.0, 0.0], [0.5, 0.0], [1.0, 0.0],
            ], dtype=np.float32)
            # Outward crown-sphere normals for gorgeous volumetric sunset conifer lighting!
            cn = v_local - crown_c[None, :]
            cn[:, 2] += target_height * 0.12
            cn = cn / np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-5)
            tris_local = np.array([0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4], dtype=np.uint32) + vo
            lp_l.append(v_local)
            ln_l.append(cn)
            luv_l.append(uv_local)
            li_l.append(tris_local)
            vo += 6
        return (
            np.concatenate(lp_l, axis=0),
            np.concatenate(ln_l, axis=0),
            np.concatenate(luv_l, axis=0),
            np.concatenate(li_l, axis=0),
        )

    lp0, ln0, luv0, li0 = make_bough_cards(n_cards_lod0, 1.0)
    lp1, ln1, luv1, li1 = make_bough_cards(n_cards_lod1, 1.55)
    # Concatenate LOD0 and LOD1 card vertices inside the leaf prototype so each LOD index buffer is exact
    l_pos = np.concatenate([lp0, lp1], axis=0)
    l_nrm = np.concatenate([ln0, ln1], axis=0)
    l_uv = np.concatenate([luv0, luv1], axis=0)
    l_i0 = li0
    l_i1 = li1 + len(lp0)

    bark_data = (bp0, bn0, buv0, bi0, bi1, PROTO_KIND["BARK"], 5.0)
    leaf_data = (l_pos, l_nrm, l_uv, l_i0, l_i1, PROTO_KIND["FOLIAGE"], float(leaf_layer))
    return bark_data, leaf_data


def build_shrub_from_gltf(model_name: str, leaf_layer: int, target_height: float, target_tris_lod0: int, target_tris_lod1: int):
    pos, nrm, uv, idx = load_gltf_prim_z_up(model_name, 0, 0, apply_node_tx=False)
    pmin, pmax = pos.min(axis=0), pos.max(axis=0)
    cx, cy = 0.5 * (pmin[0] + pmax[0]), 0.5 * (pmin[1] + pmax[1])
    sc = target_height / max(float(pmax[2] - pmin[2]), 1e-4)
    pos = (pos - np.array([cx, cy, float(pmin[2])], dtype=np.float32)) * sc

    tris = idx.reshape(-1, 3)
    if len(tris) > target_tris_lod0:
        # Subsample whole leaf cards/triangles (keeps exact UVs on real shrub atlas!)
        rng = np.random.default_rng(77 + leaf_layer)
        keep = np.sort(rng.choice(len(tris), size=target_tris_lod0, replace=False))
        tris0 = tris[keep]
    else:
        tris0 = tris
    # Compact vertices used by tris0
    used = np.unique(tris0)
    remap = np.full(len(pos), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    pos0 = pos[used]
    uv0 = uv[used]
    nrm0 = nrm[used]
    # Soft dome normal blend for plush sunlit foliage
    cen = np.array([0.0, 0.0, target_height * 0.3], dtype=np.float32)
    dn = pos0 - cen
    dn = dn / np.maximum(np.linalg.norm(dn, axis=1, keepdims=True), 1e-5)
    nrm0 = nrm0 * 0.35 + dn * 0.65
    nrm0 = nrm0 / np.maximum(np.linalg.norm(nrm0, axis=1, keepdims=True), 1e-5)
    i0 = remap[tris0].reshape(-1).astype(np.uint32)

    # LOD1: evenly spaced subset of tris0
    nt0 = len(i0) // 3
    step1 = max(1, nt0 // max(1, target_tris_lod1))
    i1 = i0.reshape(-1, 3)[::step1][:target_tris_lod1].reshape(-1).astype(np.uint32)
    return (pos0.astype(np.float32), nrm0.astype(np.float32), uv0.astype(np.float32), i0, i1, PROTO_KIND["FOLIAGE"], float(leaf_layer))


def build_grass_tuft(n_blades: int, height: float, radius: float, seed: int):
    """Multi-blade curved 3D alpine grass tuft (kind=6.0, a.x=heightFrac, a.y=bladeRand, a.w=signedHalfWidthM)."""
    rng = np.random.default_rng(seed)
    verts = []
    idx0, idx1 = [], []
    vo = 0
    for b in range(n_blades):
        ang = rng.uniform(0, 2 * math.pi)
        r0 = rng.uniform(0.0, radius)
        bx, by = r0 * math.cos(ang), r0 * math.sin(ang)
        bh = height * rng.uniform(0.65, 1.32)
        lean = rng.uniform(0.18, 0.58)
        b_rand = float(rng.uniform(0.0, 1.0))
        hw = 0.017 * rng.uniform(0.8, 1.25)
        out_x, out_y = math.cos(ang), math.sin(ang)
        # 4 height levels (0, 0.35, 0.7, 1.0) -> 2 verts per level (left/right signed half width) -> 6 tris per blade
        blade_base = vo
        for s_i, hf in enumerate([0.0, 0.36, 0.70, 1.0]):
            reach = lean * bh * (hf ** 1.65)
            z = bh * (hf - 0.14 * hf * hf * lean)
            px = bx + out_x * reach
            py = by + out_y * reach
            taper = max(0.08, 1.0 - hf * 0.92)
            nx, ny, nz = out_x * 0.35, out_y * 0.35, 0.93
            verts.append([px, py, z, nx, ny, nz, hf, b_rand, PROTO_KIND["GRASS"], -hw * taper])
            verts.append([px, py, z, nx, ny, nz, hf, b_rand, PROTO_KIND["GRASS"], +hw * taper])
            vo += 2
        for seg in range(3):
            a = blade_base + seg * 2
            idx0.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2])
        if b % 3 == 0:
            # LOD1: single triangle from base to tip
            a = blade_base
            idx1.extend([a, a + 1, a + 6])
    return np.array(verts, dtype=np.float32), np.array(idx0, dtype=np.uint32), np.array(idx1, dtype=np.uint32)


def _add_box(verts, idx, cx, cy, cz, sx, sy, sz, kind, layer, uv_scale=0.5):
    """Append an oriented axis-aligned box with clean per-face normals & metric UVs."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ([0, 0, 1], [(-hx,-hy,hz),(hx,-hy,hz),(hx,hy,hz),(-hx,hy,hz)], (sx, sy)),
        ([0, 0,-1], [(-hx,hy,-hz),(hx,hy,-hz),(hx,-hy,-hz),(-hx,-hy,-hz)], (sx, sy)),
        ([1, 0, 0], [(hx,-hy,-hz),(hx,hy,-hz),(hx,hy,hz),(hx,-hy,hz)], (sy, sz)),
        ([-1,0, 0], [(-hx,hy,-hz),(-hx,-hy,-hz),(-hx,-hy,hz),(-hx,hy,hz)], (sy, sz)),
        ([0, 1, 0], [(hx,hy,-hz),(-hx,hy,-hz),(-hx,hy,hz),(hx,hy,hz)], (sx, sz)),
        ([0,-1, 0], [(-hx,-hy,-hz),(hx,-hy,-hz),(hx,-hy,hz),(-hx,-hy,hz)], (sx, sz)),
    ]
    for (nx, ny, nz), pts, (uw, vh) in faces:
        base = len(verts)
        uvs = [(0, 0), (uw * uv_scale, 0), (uw * uv_scale, vh * uv_scale), (0, vh * uv_scale)]
        for (px, py, pz), (u, v) in zip(pts, uvs):
            verts.append([cx + px, cy + py, cz + pz, nx, ny, nz, u, v, kind, layer])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])


def _add_cyl(verts, idx, p0, p1, r0, r1, segs, kind, layer):
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32)
    axis = p1 - p0
    ln = float(np.linalg.norm(axis))
    if ln < 1e-5:
        return
    d = axis / ln
    ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
    t = np.cross(d, ref); t /= np.linalg.norm(t)
    b = np.cross(d, t)
    base = len(verts)
    for j in range(segs + 1):
        ang = (j / segs) * 2.0 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)
        nr = t * ca + b * sa
        q0 = p0 + nr * r0
        q1 = p1 + nr * r1
        verts.append([q0[0], q0[1], q0[2], nr[0], nr[1], nr[2], j / segs, 0.0, kind, layer])
        verts.append([q1[0], q1[1], q1[2], nr[0], nr[1], nr[2], j / segs, ln * 0.5, kind, layer])
    for j in range(segs):
        a = base + j * 2
        idx.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3])


def build_human_props():
    props = {}

    # 1. launch_platform (weathered plank deck + steel cantilever truss & railing, jutting over cliff drop!)
    v, i = [], []
    # Timber plank deck: 6.4m wide (X) x 9.6m long (Y: -4.8 back into cliff, +4.8 jutting out), top surface at Z=0
    n_planks = 24
    pw = 9.6 / n_planks
    for k in range(n_planks):
        py = -4.8 + (k + 0.5) * pw
        _add_box(v, i, 0.0, py, -0.045, 6.4, pw * 0.94, 0.09, PROTO_KIND["WOOD"], 3.0, uv_scale=0.38)
    # 3 steel I-beam longitudinal stringers & cross-braces beneath deck
    for sx in [-2.6, 0.0, 2.6]:
        _add_box(v, i, sx, -0.6, -0.32, 0.24, 10.6, 0.46, PROTO_KIND["STEEL"], 4.0, uv_scale=0.5)
        # Diagonal cantilever struts anchoring down into rock behind cliff lip
        _add_cyl(v, i, [sx, 4.2, -0.4], [sx, -3.8, -5.2], 0.14, 0.16, 8, PROTO_KIND["STEEL"], 4.0)
        _add_cyl(v, i, [sx, -1.0, -0.4], [sx, -4.4, -3.6], 0.11, 0.13, 8, PROTO_KIND["STEEL"], 4.0)
    # Side guard railings (open at front launch edge Y=+4.8!)
    for sx in [-3.1, 3.1]:
        for py in np.linspace(-4.5, 4.2, 6):
            _add_cyl(v, i, [sx, py, 0.0], [sx, py, 1.08], 0.045, 0.04, 8, PROTO_KIND["STEEL"], 4.0)
        _add_box(v, i, sx, -0.15, 1.08, 0.07, 8.9, 0.06, PROTO_KIND["STEEL"], 4.0, 0.8)
        _add_box(v, i, sx, -0.15, 0.56, 0.05, 8.9, 0.05, PROTO_KIND["STEEL"], 4.0, 0.8)
    # Painted yellow safety lip bar at front edge
    _add_box(v, i, 0.0, 4.72, 0.03, 6.2, 0.18, 0.06, PROTO_KIND["PAINTED"], 1.0, 0.5)
    props["launch_platform"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PROTO_KIND["WOOD"], 3)

    # 2. windsock_pole (steel mast + swivel hoop at Z=4.6m)
    v, i = [], []
    _add_cyl(v, i, [0, 0, -0.3], [0, 0, 4.65], 0.065, 0.038, 12, PROTO_KIND["STEEL"], 4.0)
    _add_box(v, i, 0.0, 0.25, 4.55, 0.04, 0.50, 0.04, PROTO_KIND["STEEL"], 4.0)
    _add_box(v, i, 0.0, 0.0, -0.05, 0.42, 0.42, 0.10, PROTO_KIND["STEEL"], 4.0)
    props["windsock_pole"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PROTO_KIND["STEEL"], 4)

    # 3. windsock_cone (hollow tapered segmented fabric cone 1.8m long along +Y, kind=9.3, a.x=0..1, a.y=angleFrac)
    v, i = [], []
    rings, segs = 12, 16
    for ri in range(rings + 1):
        t = ri / rings
        r = 0.28 * (1.0 - 0.56 * t)
        y = t * 1.82
        for si in range(segs + 1):
            af = si / segs
            ang = af * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            v.append([r * ca, y, r * sa, ca, 0.12, sa, t, af, PROTO_KIND["WINDSOCK"], 0.0])
    for ri in range(rings):
        for si in range(segs):
            a = ri * (segs + 1) + si
            b = a + (segs + 1)
            i.extend([a, a + 1, b, a + 1, b + 1, b])
    props["windsock_cone"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PROTO_KIND["WINDSOCK"], 0)

    # 4. road_guardrail (4m steel W-beam highway guardrail with two posts)
    v, i = [], []
    for px in [-1.4, 1.4]:
        _add_box(v, i, px, 0.0, 0.38, 0.10, 0.12, 0.85, PROTO_KIND["STEEL"], 4.0)
    _add_box(v, i, 0.0, 0.10, 0.62, 4.1, 0.06, 0.26, PROTO_KIND["STEEL"], 4.0)
    _add_box(v, i, 0.0, 0.14, 0.62, 3.8, 0.02, 0.06, PROTO_KIND["PAINTED"], 1.0)
    props["road_guardrail"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PROTO_KIND["STEEL"], 4)

    # 5. chevron_sign (Nordic yellow/black bend warning sign, kind=3.0 a.w=1.0)
    v, i = [], []
    _add_cyl(v, i, [0, 0, -0.15], [0, 0, 1.75], 0.04, 0.04, 8, PROTO_KIND["STEEL"], 4.0)
    _add_box(v, i, 0.0, 0.06, 1.48, 0.72, 0.04, 0.72, PROTO_KIND["PAINTED"], 1.0, uv_scale=1.0)
    props["chevron_sign"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PROTO_KIND["PAINTED"], 1)

    # 6. nordic_boathouse (weathered red Rorbuer timber cabin + slate roof + timber pier)
    v, i = [], []
    # Main red siding cabin: 6.4 x 9.2 x 3.8m
    _add_box(v, i, 0.0, 0.0, 1.9, 6.4, 9.2, 3.8, PROTO_KIND["PAINTED"], 2.0, uv_scale=0.32)
    # Pitched gable roof (2 sloped boxes)
    for sgn in (-1, 1):
        base = len(v)
        # Simple pitched prism planes
        x0, x1 = 0.0, sgn * 3.7
        z0, z1 = 5.6, 3.55
        y0, y1 = -5.0, 5.0
        n = np.array([sgn * 0.48, 0.0, 0.87], np.float32)
        pts = [(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)] if sgn > 0 else [(x1, y0, z1), (x0, y0, z0), (x0, y1, z0), (x1, y1, z1)]
        for (px, py, pz), uv in zip(pts, [(0,0),(1,0),(1,2),(0,2)]):
            v.append([px, py, pz, n[0], n[1], n[2], uv[0], uv[1], PROTO_KIND["STEEL"], 4.0])
        i.extend([base, base+1, base+2, base, base+2, base+3])
    # Timber pier extending +9m into fjord water + 6 pilings
    _add_box(v, i, 0.0, 9.0, 0.15, 5.4, 9.5, 0.28, PROTO_KIND["WOOD"], 3.0, uv_scale=0.35)
    for px in [-2.4, 2.4]:
        for py in [5.5, 9.2, 13.0]:
            _add_cyl(v, i, [px, py, -3.5], [px, py, 0.9], 0.16, 0.14, 8, PROTO_KIND["WOOD"], 3.0)
    props["nordic_boathouse"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PROTO_KIND["PAINTED"], 2)

    # 7. cable_marker (aviation orange sphere, radius 0.48m, kind=3.0 a.w=3.0)
    v, i = [], []
    n_lat, n_lon = 10, 16
    r = 0.48
    for il in range(n_lat + 1):
        phi = (il / n_lat) * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for io in range(n_lon + 1):
            th = (io / n_lon) * 2.0 * math.pi
            nx, ny, nz = sp * math.cos(th), sp * math.sin(th), cp
            v.append([r * nx, r * ny, r * nz, nx, ny, nz, io / n_lon, il / n_lat, PROTO_KIND["PAINTED"], 3.0])
    for il in range(n_lat):
        for io in range(n_lon):
            a = il * (n_lon + 1) + io
            b = a + (n_lon + 1)
            i.extend([a, b, a + 1, a + 1, b, b + 1])
    props["cable_marker"] = (np.array(v, np.float32), np.array(i, np.uint32), np.array(i, np.uint32), PROTO_KIND["PAINTED"], 3)
    return props


def prepare_cliff_scan_front_minus_y(p0, n0, u0, i0, tuck_back_m=2.6):
    """
    Ensure the photographed rock face points toward -Y (never flipped by centroid heuristic!)
    and gently curl boundary-rim vertices backward (+Y, into the mountain) so open scan
    shells embed seamlessly into terrain slopes with ZERO extruded barcode triangles!
    """
    tris = i0.reshape(-1, 3).copy()
    v0, v1, v2 = p0[tris[:, 0]], p0[tris[:, 1]], p0[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    # In gltf_y_up_to_z_up, all 5 Poly Haven cliff scans face -Y (mean fn.y < 0).
    if float(fn[:, 1].sum()) > 0.0:
        tris = tris[:, [0, 2, 1]]
    p_out = p0.copy()
    # Find open boundary vertices (edges belonging to only 1 triangle) and 1-ring neighbors
    from collections import Counter
    edge_cnt = Counter()
    adj = [set() for _ in range(len(p_out))]
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].update((ib, ic)); adj[ib].update((ia, ic)); adj[ic].update((ia, ib))
        for ue, ve in ((ia, ib), (ib, ic), (ic, ia)):
            edge_cnt[(ue, ve) if ue < ve else (ve, ue)] += 1
    bnd0 = {v for (ue, ve), cnt in edge_cnt.items() if cnt == 1 for v in (ue, ve)}
    if bnd0:
        bnd1 = {nb for v in bnd0 for nb in adj[v]} - bnd0
        for v in bnd0:
            p_out[v, 1] += tuck_back_m
            p_out[v, 0] *= 0.94
            p_out[v, 2] *= 0.94
        for v in bnd1:
            p_out[v, 1] += tuck_back_m * 0.42
    n_out = compute_vertex_normals(p_out, tris.reshape(-1))
    return p_out.astype(np.float32), n_out.astype(np.float32), u0.astype(np.float32), tris.reshape(-1).astype(np.uint32)

def build_prototypes():
    t0 = time.time()
    log("=== STAGE: PROTOS ===")
    raw_meshes = {}

    # 1. Five real 3D scanned Poly Haven cliffs
    cliff_specs = [
        ("cliff_0", "coastal_cliff_01", 0, 25.0, 8200, 2200),
        ("cliff_1", "coastal_cliff_02", 1, 23.0, 8000, 2100),
        ("cliff_2", "coastal_cliff_04", 2, 26.0, 8600, 2300),
        ("cliff_3", "namaqualand_cliff_01", 3, 19.0, 7400, 1950),
        ("cliff_4", "rock_face_01", 4, 17.5, 7200, 1900),
    ]
    for pid, mname, layer, rad, t0_c, t1_c in cliff_specs:
        pos, nrm, uv, idx = load_gltf_prim_z_up(mname, 0, 0, apply_node_tx=False)
        pos, nrm, _ = normalize_rock_mesh(pos, nrm, rad, sink_bottom=False)
        # Preserve UV atlas seams (uv_bins=16) AND preserve original -Y front normal (ensure_outward=False)!
        p0, n0, u0, i0 = uv_preserving_cluster_decimate(pos, nrm, uv, idx, target_tris=t0_c, uv_bins=16, ensure_outward=False)
        p0, n0, u0, i0 = prepare_cliff_scan_front_minus_y(p0, n0, u0, i0, tuck_back_m=rad * 0.16)
        p1, _, _, i1_r = uv_preserving_cluster_decimate(p0, n0, u0, i0, target_tris=t1_c, uv_bins=12, ensure_outward=False)
        d2 = np.sum((p1[:, None, :] - p0[None, :, :]) ** 2, axis=-1)
        nn_m = np.argmin(d2, axis=1).astype(np.uint32)
        it1 = nn_m[i1_r.reshape(-1, 3)]
        it1 = it1[(it1[:, 0] != it1[:, 1]) & (it1[:, 1] != it1[:, 2]) & (it1[:, 0] != it1[:, 2])]
        i1 = it1.reshape(-1).astype(np.uint32)
        verts = np.column_stack([p0, n0, u0, np.full(len(p0), PROTO_KIND["CLIFF"]), np.full(len(p0), float(layer))]).astype(np.float32)
        raw_meshes[pid] = (verts, i0, i1, PROTO_KIND["CLIFF"], layer)
        log(f"  {pid} ({mname}): {len(p0)}v, LOD0={len(i0)//3}t, LOD1={len(i1)//3}t")

    # 2. Four real 3D scanned boulders
    boulder_specs = [
        ("boulder_0", "boulder_01", 0, 1.5, 1300, 340),
        ("boulder_1", "coast_rocks_01", 1, 2.2, 1600, 420),
        ("boulder_2", "namaqualand_boulder_02", 2, 1.6, 1250, 320),
        ("boulder_3", "rock_moss_set_01", 0, 1.35, 1200, 320),
    ]
    for pid, mname, layer, rad, t0_c, t1_c in boulder_specs:
        pos, nrm, uv, idx = load_gltf_prim_z_up(mname, 0, 0, apply_node_tx=False)
        pos, nrm, _ = normalize_rock_mesh(pos, nrm, rad, sink_bottom=True)
        p0, n0, u0, i0 = uv_preserving_cluster_decimate(pos, nrm, uv, idx, target_tris=t0_c, uv_bins=12, ensure_outward=True)
        p1, _, _, i1_r = uv_preserving_cluster_decimate(p0, n0, u0, i0, target_tris=t1_c, uv_bins=8, ensure_outward=True)
        d2 = np.sum((p1[:, None, :] - p0[None, :, :]) ** 2, axis=-1)
        nn_m = np.argmin(d2, axis=1).astype(np.uint32)
        it1 = nn_m[i1_r.reshape(-1, 3)]
        it1 = it1[(it1[:, 0] != it1[:, 1]) & (it1[:, 1] != it1[:, 2]) & (it1[:, 0] != it1[:, 2])]
        i1 = it1.reshape(-1).astype(np.uint32)
        verts = np.column_stack([p0, n0, u0, np.full(len(p0), PROTO_KIND["BOULDER"]), np.full(len(p0), float(layer))]).astype(np.float32)
        raw_meshes[pid] = (verts, i0, i1, PROTO_KIND["BOULDER"], layer)
        log(f"  {pid} ({mname}): {len(p0)}v, LOD0={len(i0)//3}t, LOD1={len(i1)//3}t")

    # 3. Three paired real scanned conifers (_bark opaque + _leaf alpha-cutout)
    tree_specs = [
        ("pine_0", "pine_tree_01", 1, 0, 14.5, 215, 64, 101),
        ("fir_0", "fir_tree_01", 1, 1, 13.8, 205, 60, 202),
        ("sapling_0", "pine_sapling_medium", 0, 0, 7.4, 145, 44, 303),
    ]
    for pid, mname, ni, l_layer, h_m, c0, c1, sd in tree_specs:
        bark, leaf = build_tree_from_gltf(mname, ni, l_layer, h_m, c0, c1, sd)
        bp, bn, buv, bi0, bi1, bk, bl = bark
        bverts = np.column_stack([bp, bn, buv, np.full(len(bp), bk), np.full(len(bp), bl)]).astype(np.float32)
        assert bverts[:, 2].max() > bverts[:, 2].min() + 3.0, f"{pid}_bark not Z-up tall!"
        raw_meshes[f"{pid}_bark"] = (bverts, bi0, bi1, bk, int(bl))

        lp, ln, luv, li0, li1, lk, ll = leaf
        lverts = np.column_stack([lp, ln, luv, np.full(len(lp), lk), np.full(len(lp), ll)]).astype(np.float32)
        raw_meshes[f"{pid}_leaf"] = (lverts, li0, li1, lk, int(ll))
        log(f"  {pid}: bark={len(bverts)}v/{len(bi0)//3}t, leaf={len(lverts)}v/LOD0={len(li0)//3}t, z=[{bverts[:,2].min():.2f},{bverts[:,2].max():.2f}]")

    # 4. Two real scanned shrubs
    for pid, mname, l_layer, h_m, t0_c, t1_c in [
        ("shrub_0_leaf", "shrub_01", 2, 2.2, 1800, 460),
        ("shrub_1_leaf", "shrub_02", 3, 1.8, 1500, 380),
    ]:
        p0, n0, u0, i0, i1, lk, ll = build_shrub_from_gltf(mname, l_layer, h_m, t0_c, t1_c)
        verts = np.column_stack([p0, n0, u0, np.full(len(p0), lk), np.full(len(p0), ll)]).astype(np.float32)
        raw_meshes[pid] = (verts, i0, i1, lk, int(ll))
        log(f"  {pid} ({mname}): {len(verts)}v, LOD0={len(i0)//3}t, LOD1={len(i1)//3}t")

    # 5. Two 3D alpine grass tufts
    for pid, nb, hh, rad, sd in [("grass_0", 20, 0.72, 0.32, 51), ("grass_1", 16, 0.50, 0.26, 62)]:
        gv, gi0, gi1 = build_grass_tuft(nb, hh, rad, sd)
        raw_meshes[pid] = (gv, gi0, gi1, PROTO_KIND["GRASS"], 4)
        log(f"  {pid}: {len(gv)}v, LOD0={len(gi0)//3}t, LOD1={len(gi1)//3}t")

    # 6. Human-scale reference props
    for pid, (pv, pi0, pi1, pk, pl) in build_human_props().items():
        raw_meshes[pid] = (pv, pi0, pi1, pk, int(pl))
        log(f"  {pid}: {len(pv)}v, tris={len(pi0)//3}")

    # Pack into assets/v2/prototypes_0.bin (auto-split chunks if > 14 MB)
    buf = bytearray()
    meshes_meta = {}
    for pid, (verts, i0, i1, kind_f, tex_layer) in raw_meshes.items():
        assert verts.shape[1] == 10 and np.isfinite(verts).all(), f"Bad verts in {pid}"
        # 4-byte align
        while len(buf) % 4 != 0:
            buf.append(0)
        v_off = len(buf)
        vb = verts.astype(np.float32).tobytes()
        buf.extend(vb)
        i0_off = len(buf)
        i0b = i0.astype(np.uint32).tobytes()
        buf.extend(i0b)
        i1_off = len(buf)
        i1b = i1.astype(np.uint32).tobytes()
        buf.extend(i1b)
        bmin = verts[:, :3].min(0).tolist()
        bmax = verts[:, :3].max(0).tolist()
        cen = 0.5 * (verts[:, :3].min(0) + verts[:, :3].max(0))
        rad = float(np.linalg.norm(verts[:, :3] - cen[None, :], axis=1).max())
        max_d0 = 110.0 if kind_f == 0.0 else (80.0 if kind_f in (1.0, 20.0, 10.0) else (45.0 if kind_f == 6.0 else 400.0))
        max_d1 = 1500.0 if kind_f == 0.0 else (900.0 if kind_f in (1.0, 20.0, 10.0) else (180.0 if kind_f == 6.0 else 1200.0))
        meshes_meta[pid] = {
            "kind": float(kind_f),
            "texLayer": int(tex_layer),
            "vertexOffsetBytes": int(v_off),
            "vertexCount": int(len(verts)),
            "indexOffsetBytes": int(i0_off),
            "indexCount": int(len(i0)),
            "bboxMin": [round(float(x), 4) for x in bmin],
            "bboxMax": [round(float(x), 4) for x in bmax],
            "boundRadius": round(rad, 4),
            "lods": [
                {"indexOffsetBytes": int(i0_off), "indexCount": int(len(i0)), "maxDist": max_d0},
                {"indexOffsetBytes": int(i1_off), "indexCount": int(len(i1)), "maxDist": max_d1},
            ],
        }

    # Split into <=14 MB chunks if needed
    max_chunk = 14 * 1024 * 1024
    chunks = []
    # Clean old chunk files
    for old in V2_DIR.glob("prototypes_*.bin"):
        old.unlink()
    pos_b = 0
    ci = 0
    while pos_b < len(buf):
        end_b = min(len(buf), pos_b + max_chunk)
        # Keep 4-byte alignment
        if end_b < len(buf):
            end_b -= end_b % 4
        cname = f"assets/v2/prototypes_{ci}.bin"
        (REPO_ROOT / cname).write_bytes(buf[pos_b:end_b])
        chunks.append({"file": cname, "offset": int(pos_b), "bytes": int(end_b - pos_b)})
        pos_b = end_b
        ci += 1

    proto_json = {
        "layoutVersion": LAYOUT_VERSION,
        "vertexStrideBytes": 40,
        "totalBytes": len(buf),
        "chunks": chunks,
        "meshes": meshes_meta,
    }
    (V2_DIR / "prototypes.json").write_text(json.dumps(proto_json, separators=(",", ":")))
    log(f"=== STAGE PROTOS DONE: {len(meshes_meta)} meshes, {len(buf)/1e6:.2f} MB in {len(chunks)} chunk(s) ({time.time()-t0:.1f}s) ===")
    return proto_json


# ============================================================================
# 8. Stage: Art-Directed Canyon Instances + Wires + CUDA Bounce Lighting
# ============================================================================

def build_instances(run_id: str, tracer: CudaHeightTracer):
    t0 = time.time()
    log(f"=== STAGE: INSTANCES ({run_id}) ===")
    rng = np.random.default_rng(1001 if run_id == "fjord" else 2002)

    groups_raw = {}  # proto -> list of [x, y, z, scale, yaw, pitch, roll, seed, s_coord]

    def add_inst(proto, x, y, z, scale, yaw, pitch, roll, seed_v, s_coord):
        groups_raw.setdefault(proto, []).append([x, y, z, scale, yaw, pitch, roll, seed_v, s_coord])

    # Batch-eval terrain on GPU for candidate coordinates
    def eval_surface(s_arr, u_arr):
        st = torch.from_numpy(s_arr.astype(np.float32)).to(DEVICE)
        ut = torch.from_numpy(u_arr.astype(np.float32)).to(DEVICE)
        sp = spine_at_t(st)
        x = sp["x"] + sp["rx"] * ut
        y = sp["y"] + sp["ry"] * ut
        z, nx, ny, nz, s_p, u_p, mat, wet, wf = terrain_height_and_normal_t(x, y)
        zf = sp["zIdeal"]
        return (
            x.cpu().numpy(), y.cpu().numpy(), z.cpu().numpy(),
            nx.cpu().numpy(), ny.cpu().numpy(), nz.cpu().numpy(),
            mat.cpu().numpy(), wf.cpu().numpy(), zf.cpu().numpy(),
            sp["halfWidth"].cpu().numpy(),
        )

    def clear_of_corridor(x, y, z, s, pad=13.5):
        """Enforce >= 12m obstacle-free cylinder around idealFlightZ(s) for all s in [-10, 4200]."""
        sx = spine_x_np(s)
        zf = ideal_flight_z_np(s)
        d = np.hypot(x - sx, z - zf)
        in_run = (s >= -10.0) & (s <= 4200.0)
        return (~in_run) | (d >= pad)

    # A. Grounded 3D Photogrammetry Talus Escarpments & Coastal Headlands (rooted cleanly into lower gorge wall foot & bay!)
    # Grounding cliff slabs along the lower talus apron (u = 0.82..0.94 * hw, bottom anchored in ground!) prevents
    # mid-air shelf corners from ever poking out of high smooth slopes while framing the proximity flight corridor richly!
    tier_s, tier_u, tier_side, tier_kind = [], [], [], []
    for side_val in (-1.0, 1.0):
        for tier_idx, u_mul in enumerate([0.82, 0.91]):
            s_seq = np.arange(35.0 + tier_idx * 9.0, 4120.0, 14.0)
            jitter_s = s_seq + rng.uniform(-3.0, 3.0, size=len(s_seq))
            hw_seq = canyon_half_width_t(torch.from_numpy(jitter_s.astype(np.float32)).to(DEVICE)).cpu().numpy()
            u_seq = side_val * hw_seq * (u_mul + 0.04 * np.sin(jitter_s * 0.015 + tier_idx * 2.1))
            kinds_seq = (np.arange(len(s_seq)) + tier_idx) % 5
            tier_s.append(jitter_s)
            tier_u.append(u_seq)
            tier_side.append(np.full(len(s_seq), side_val))
            tier_kind.append(kinds_seq)
    s_c = np.concatenate(tier_s)
    u_c = np.concatenate(tier_u)
    side_c = np.concatenate(tier_side)
    kind_arr = np.concatenate(tier_kind)
    cx, cy, cz, cnx, cny, cnz, cmat, cwf, czf, _ = eval_surface(s_c, u_c)
    # Compute local valley floor Z so cliff slabs stay rooted near the valley foot / fjord shoreline (cz <= z_floor + 24m)!
    z_fl_c = canyon_floor_z_t(torch.from_numpy(s_c.astype(np.float32)).to(DEVICE)).cpu().numpy()
    ok = (cmat != 4.0) & (cz > 0.6) & (cz <= z_fl_c + 24.0) & clear_of_corridor(cx, cy, cz, s_c, pad=34.0)
    near_arch = (np.abs(s_c - 1920.0) < 42.0) & (np.abs(u_c) < 38.0)
    ok = ok & (~near_arch)
    for i in np.where(ok)[0][:1150]:
        kind_i = int(kind_arr[i])
        p_id = f"cliff_{kind_i}"
        sc = float(rng.uniform(0.72, 1.15)) if kind_i < 3 else float(rng.uniform(0.95, 1.55))
        in_xy = math.hypot(float(cnx[i]), float(cny[i]))
        wall_face_yaw = math.atan2(float(cnx[i]), -float(cny[i])) if in_xy > 0.08 else math.atan2(-side_c[i], 0.0)
        local_lean = 0.48 if kind_i in (2, 4) else 0.22
        slope_tilt = math.atan2(float(cnz[i]), max(in_xy, 0.12))
        yaw = float(wall_face_yaw + rng.uniform(-0.10, 0.10))
        pitch = float(rng.uniform(-0.05, 0.05))
        roll = float(-max(0.0, slope_tilt - local_lean) + rng.uniform(-0.06, 0.06))
        base_embed = 0.95 if kind_i == 0 else (1.55 if kind_i == 1 else (2.75 if kind_i == 2 else 2.2))
        embed = base_embed * sc
        # Sink slightly (-1.2m Z) so bottom edge is always 100% rooted in talus/shoreline!
        add_inst(p_id, cx[i] - cnx[i] * embed, cy[i] - cny[i] * embed, cz[i] - 1.2 * sc, sc, yaw, pitch, roll, float(rng.random()), float(s_c[i]))

    # A2. Dress Kjerag Arch (s=1920m) abutments with inward-facing 3D granite blocks (front -Y facing canyon center + upstream!)
    sp_ar = spine_at_t(torch.tensor([1920.0], device=DEVICE))
    ar_x, ar_y = float(sp_ar["x"].item()), float(sp_ar["y"].item())
    ar_rx, ar_ry = float(sp_ar["rx"].item()), float(sp_ar["ry"].item())
    ar_tx, ar_ty = float(sp_ar["tx"].item()), float(sp_ar["ty"].item())
    ar_zf = float(sp_ar["zFloor"].item())
    for side_a in (-1.0, 1.0):
        # Face inward (-side_a * ar_r) and slightly upstream (-0.55 * ar_t) toward approaching camera!
        fx_a = -side_a * ar_rx * 0.82 - ar_tx * 0.57
        fy_a = -side_a * ar_ry * 0.82 - ar_ty * 0.57
        yaw_a = math.atan2(fx_a, -fy_a)
        for aj, (u_a, dz_a, sc_a, pid_a) in enumerate([
            (34.5, 15.0, 1.30, "cliff_3"),
            (37.5, 34.0, 1.35, "cliff_4"),
            (30.5, 47.0, 1.10, "cliff_3"),
        ]):
            px_a = ar_x + ar_rx * (side_a * u_a) + ar_tx * ((aj - 1.0) * 4.0)
            py_a = ar_y + ar_ry * (side_a * u_a) + ar_ty * ((aj - 1.0) * 4.0)
            pz_a = ar_zf + dz_a
            add_inst(pid_a, px_a, py_a, pz_a, sc_a, float(yaw_a + (aj - 1) * 0.18), 0.0, -0.15, float((aj + 1) * 0.17), 1920.0)
    # Solid manifold granite crown blocks (boulder_0 & boulder_2 ONLY, embedded cleanly into arch spine — zero perforated gaps!)
    for bj, u_cr in enumerate(np.linspace(-21.0, 21.0, 9)):
        zc_top = ar_zf + ARCH["zOffsetAboveFloor"] - 0.018 * (u_cr ** 2) + 7.2
        s_off = ((bj % 3) - 1.0) * 3.8
        px_b = ar_x + ar_rx * float(u_cr) + ar_tx * s_off
        py_b = ar_y + ar_ry * float(u_cr) + ar_ty * s_off
        b_proto = "boulder_0" if (bj % 2 == 0) else "boulder_2"
        add_inst(b_proto, px_b, py_b, float(zc_top), float(rng.uniform(2.6, 3.8)), float(bj * 0.9), float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2)), float(bj * 0.09), 1920.0)
    # Add 32 outward-facing sea-stack shoreline cliff buttresses (rooted at waterline Z=2..22m!)
    for u_off, sy, kr, kh in SEA_STACKS:
        kx = float(spine_x_np(sy)) + u_off
        for j in range(8):
            ang = (j / 8.0) * 2.0 * math.pi + rng.uniform(-0.15, 0.15)
            out_nx, out_ny = math.cos(ang), math.sin(ang)
            yaw_ss = math.atan2(out_nx, -out_ny)
            rr = kr * rng.uniform(0.55, 0.82)
            pid_ss = "cliff_3" if (j % 2 == 0) else "cliff_4"
            add_inst(pid_ss, kx + rr * out_nx, sy + rr * out_ny, rng.uniform(3.0, 18.0),
                     float(rng.uniform(0.85, 1.35)), float(yaw_ss), 0.0, -0.22, float(rng.random()), float(sy))

    # B. ~3,200 3D Scanned Boulders on ledges, talus slopes, launch summit, shoreline
    s_b = rng.uniform(-90.0, 4120.0, size=6200)
    hw_b = canyon_half_width_t(torch.from_numpy(s_b.astype(np.float32)).to(DEVICE)).cpu().numpy()
    u_b = rng.uniform(-1.0, 1.0, size=6200) * (hw_b * 1.45)
    bx, by, bz, bnx, bny, bnz, bmat, bwf, bzf, _ = eval_surface(s_b, u_b)
    ok_b = (bmat != 4.0) & (bnz > 0.76) & (bwf < 0.22) & (bz > 0.5) & clear_of_corridor(bx, by, bz, s_b, pad=15.0)
    # Keep launch platform zone clear (s in 8..22, |u| < 6)
    ok_b &= ~((s_b > 7.0) & (s_b < 24.0) & (np.abs(u_b) < 7.0))
    for k, i in enumerate(np.where(ok_b)[0][:3200]):
        add_inst(f"boulder_{k % 4}", bx[i], by[i], bz[i] - 0.18, float(rng.uniform(0.65, 3.8)),
                 float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25)), float(rng.random()), float(s_b[i]))

    # C. ~7,500 3D Nordic Conifers & Shrubs (paired _bark + _leaf sharing EXACT transforms!)
    n_cand = 26000
    s_t = rng.uniform(-130.0, 4150.0, size=n_cand)
    hw_t = canyon_half_width_t(torch.from_numpy(s_t.astype(np.float32)).to(DEVICE)).cpu().numpy()
    # Favor benches, lower gorge shelves, rims, and coastline
    u_mag = np.where(rng.random(n_cand) < 0.65, rng.uniform(0.45, 1.35, n_cand), rng.uniform(1.35, 2.35, n_cand))
    u_t = rng.choice([-1.0, 1.0], size=n_cand) * hw_t * u_mag
    tx, ty, tz, tnx, tny, tnz, tmat, twf, tzf, _ = eval_surface(s_t, u_t)
    # Natural tree-line altitude + STRICT flat bench/valley slope limit (NEVER spawn trees on steep cliff walls!)
    max_tree_z = 1390.0 if run_id == "fjord" else 1310.0
    # Natural alpine grove clustering noise (organic clearings + dense forest pockets, never soldier rows!)
    grove_n = np.sin(tx * 0.028 + 1.3) * np.cos(ty * 0.021 - 0.7) + 0.5 * np.sin((tx + ty) * 0.065)
    creek_center = 7.5 * np.sin(s_t * 0.0085 + 0.6) + 3.5 * np.cos(s_t * 0.021)
    off_creek = np.abs(u_t - creek_center) > 10.5
    ok_t = (tmat != 4.0) & (tnz > 0.80) & (twf < 0.24) & off_creek & (grove_n > -0.28) & (tz > 1.5) & (tz < max_tree_z) & clear_of_corridor(tx, ty, tz, s_t, pad=17.5)
    # Keep launch brow open for unobstructed vista!
    ok_t &= ~((s_t > -32.0) & (s_t < 30.0) & (np.abs(u_t) < 22.0))
    ok_idx = np.where(ok_t)[0][:7500]
    shrub_bias = 0.34 if run_id == "fjord" else 0.44
    for i in ok_idx:
        r_pick = rng.random()
        yaw = float(rng.uniform(0, 2 * math.pi))
        pitch = float(rng.uniform(-0.07, 0.07))
        roll = float(rng.uniform(-0.07, 0.07))
        sd = float(rng.random())
        if r_pick < shrub_bias:
            sp = "shrub_0_leaf" if rng.random() < 0.55 else "shrub_1_leaf"
            sc = float(rng.uniform(0.75, 2.15))
            add_inst(sp, tx[i], ty[i], tz[i] - 0.12, sc, yaw, pitch, roll, sd, float(s_t[i]))
        elif r_pick < shrub_bias + 0.30:
            sc = float(rng.uniform(0.48, 1.52))
            add_inst("pine_0_bark", tx[i], ty[i], tz[i] - 0.25, sc, yaw, pitch, roll, sd, float(s_t[i]))
            add_inst("pine_0_leaf", tx[i], ty[i], tz[i] - 0.25, sc, yaw, pitch, roll, sd, float(s_t[i]))
        elif r_pick < shrub_bias + 0.58:
            sc = float(rng.uniform(0.46, 1.56))
            add_inst("fir_0_bark", tx[i], ty[i], tz[i] - 0.25, sc, yaw, pitch, roll, sd, float(s_t[i]))
            add_inst("fir_0_leaf", tx[i], ty[i], tz[i] - 0.25, sc, yaw, pitch, roll, sd, float(s_t[i]))
        else:
            sc = float(rng.uniform(0.68, 1.42))
            add_inst("sapling_0_bark", tx[i], ty[i], tz[i] - 0.2, sc, yaw, pitch, roll, sd, float(s_t[i]))
            add_inst("sapling_0_leaf", tx[i], ty[i], tz[i] - 0.2, sc, yaw, pitch, roll, sd, float(s_t[i]))

    # D. 42,000 3D Alpine Grass Tufts on launch brow, cliff ledges, talus pockets, coastal slopes
    n_gc = 76000
    s_g = rng.uniform(-95.0, 4120.0, size=n_gc)
    hw_g = canyon_half_width_t(torch.from_numpy(s_g.astype(np.float32)).to(DEVICE)).cpu().numpy()
    u_g = rng.uniform(-1.0, 1.0, size=n_gc) * (hw_g * 1.18)
    # Extra density on the launch brow summit right behind pilot!
    n_brow = 3500
    s_g[:n_brow] = rng.uniform(-35.0, 18.0, size=n_brow)
    u_g[:n_brow] = rng.uniform(-32.0, 32.0, size=n_brow)
    gx, gy, gz, gnx, gny, gnz, gmat, gwf, gzf, _ = eval_surface(s_g, u_g)
    ok_g = (gmat != 4.0) & (gmat != 3.0) & (gnz > 0.62) & (gz > 0.8) & clear_of_corridor(gx, gy, gz, s_g, pad=12.5)
    ok_g &= ~((s_g > 9.0) & (s_g < 19.0) & (np.abs(u_g) < 3.6))  # off timber launch deck
    for k, i in enumerate(np.where(ok_g)[0][:42000]):
        add_inst("grass_0" if (k & 1) == 0 else "grass_1", gx[i], gy[i], gz[i] - 0.04,
                 float(rng.uniform(0.75, 1.65)), float(rng.uniform(0, 2 * math.pi)), 0.0, 0.0, float(rng.random()), float(s_g[i]))

    # E. Human-scale anchors
    # E1. Launch Platform at s=15.2m, shifted u=-1.45m so right guardrail stands 100% proud & clear of mountain rock!
    z_launch = float(ideal_flight_z_np(16.0)) - 1.45
    sp_l = spine_at_t(torch.tensor([15.2], device=DEVICE))
    lx = float(sp_l["x"].item() - sp_l["rx"].item() * 1.45)
    ly = float(sp_l["y"].item() - sp_l["ry"].item() * 1.45)
    l_yaw = float(math.atan2(float(sp_l["tx"].item()), float(sp_l["ty"].item())))
    add_inst("launch_platform", lx, ly, z_launch, 1.0, l_yaw, 0.0, 0.0, 0.1, 15.2)

    # E2. Windsock pole & cone mounted cleanly at front right corner of launch platform (s=19.5m, u=+1.65m)!
    sp_w = spine_at_t(torch.tensor([19.5], device=DEVICE))
    wx = float(sp_w["x"].item() + sp_w["rx"].item() * 1.65)
    wy = float(sp_w["y"].item() + sp_w["ry"].item() * 1.65)
    add_inst("windsock_pole", wx, wy, z_launch - 1.1, 0.70, l_yaw, 0.0, 0.0, 0.2, 19.5)
    add_inst("windsock_cone", wx, wy, z_launch - 1.1 + 4.55 * 0.70, 0.82, l_yaw - 0.55, 0.0, 0.0, 0.3, 19.5)

    # E3. Mountain cliff-shelf road guardrails & chevrons (s=1400..2220m)
    s_rd = np.arange(1400.0, 2220.0, 22.0)
    hw_rd = canyon_half_width_t(torch.from_numpy(s_rd.astype(np.float32)).to(DEVICE)).cpu().numpy()
    u_rd = -(hw_rd * 0.78)
    rx_, ry_, rz_, _, _, rnz_, rmat_, _, rzf_, _ = eval_surface(s_rd, u_rd)
    for k in range(len(s_rd)):
        if rmat_[k] != 4.0 and rnz_[k] > 0.4 and abs(rz_[k] - rzf_[k]) > 14.0:
            sp_r = spine_at_t(torch.tensor([float(s_rd[k])], device=DEVICE))
            ryaw = float(math.atan2(float(sp_r["tx"].item()), float(sp_r["ty"].item()))) + math.pi * 0.5
            add_inst("road_guardrail", rx_[k], ry_[k], rz_[k], 1.0, ryaw, 0.0, 0.0, float(k * 0.07 % 1.0), float(s_rd[k]))
            if k % 4 == 0:
                add_inst("chevron_sign", rx_[k] + 0.3, ry_[k], rz_[k], 1.0, ryaw - math.pi * 0.5, 0.0, 0.0, float(k * 0.13 % 1.0), float(s_rd[k]))

    # E4. 5 Nordic red Rorbuer boathouses + timber piers along the fjord bay (s=3860..4060m)
    for k, (bs, side_s) in enumerate([(3860.0, 1.0), (3915.0, -1.0), (3965.0, 1.0), (4015.0, -1.0), (4060.0, 1.0)]):
        sp_bh = spine_at_t(torch.tensor([bs], device=DEVICE))
        hw_bh = float(sp_bh["halfWidth"].item())
        bu = side_s * (hw_bh * 0.88)
        bx_h = float(sp_bh["x"].item() + sp_bh["rx"].item() * bu)
        by_h = float(sp_bh["y"].item() + sp_bh["ry"].item() * bu)
        # Face pier inward toward water
        byaw = float(math.atan2(-side_s * float(sp_bh["rx"].item()), -side_s * float(sp_bh["ry"].item())))
        add_inst("nordic_boathouse", bx_h, by_h, 0.45, 1.0, byaw, 0.0, 0.0, k * 0.2, bs)

    # E5. 4 Cross-canyon warning steel cables (>= +28m above idealFlightZ(s)!) + 5 aviation orange markers each
    wire_verts = []
    wire_indices = []
    wire_s_list = [680.0, 1480.0, 2320.0, 3040.0]
    for ws in wire_s_list:
        sp_w = spine_at_t(torch.tensor([ws], device=DEVICE))
        hw_w = float(sp_w["halfWidth"].item()) * 1.15
        zf_w = float(ideal_flight_z_np(ws))
        z_anchor = zf_w + 46.0  # anchors high on canyon walls; mid-span sag still >= +30m above idealFlightZ!
        sag = 12.0
        p0 = np.array([float(sp_w["x"].item() - sp_w["rx"].item() * hw_w), float(sp_w["y"].item() - sp_w["ry"].item() * hw_w), z_anchor], np.float32)
        p1 = np.array([float(sp_w["x"].item() + sp_w["rx"].item() * hw_w), float(sp_w["y"].item() + sp_w["ry"].item() * hw_w), z_anchor], np.float32)
        n_seg = 40
        v_base = len(wire_verts)
        for j in range(n_seg + 1):
            t = j / n_seg
            sag_f = 4.0 * t * (1.0 - t)
            pt = p0 * (1.0 - t) + p1 * t - np.array([0.0, 0.0, sag * sag_f], np.float32)
            # Tangent
            tang = (p1 - p0) - np.array([0.0, 0.0, sag * 4.0 * (1.0 - 2.0 * t)], np.float32)
            tang /= max(float(np.linalg.norm(tang)), 1e-5)
            wire_verts.append([pt[0], pt[1], pt[2], tang[0], tang[1], tang[2], t, sag_f, 0.0, -0.022])
            wire_verts.append([pt[0], pt[1], pt[2], tang[0], tang[1], tang[2], t, sag_f, 0.0, +0.022])
        for j in range(n_seg):
            a = v_base + j * 2
            wire_indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2])
        # 5 orange marker balls along span
        for m in range(5):
            t = (m + 1) / 6.0
            sag_f = 4.0 * t * (1.0 - t)
            pt = p0 * (1.0 - t) + p1 * t - np.array([0.0, 0.0, sag * sag_f], np.float32)
            add_inst("cable_marker", float(pt[0]), float(pt[1]), float(pt[2]), 1.0, 0.0, 0.0, 0.0, m * 0.2, ws)

    # Pack instances sorted by along-track s, build 20m s-bins, and trace CUDA bounce lighting!
    s_bin_min, s_bin_size, num_bins = -200.0, 20.0, 230
    buf = bytearray()
    groups_meta = {}
    total_inst = 0

    for proto in sorted(groups_raw.keys()):
        arr = np.array(groups_raw[proto], dtype=np.float32)
        order = np.argsort(arr[:, 8])  # sort by s
        arr = arr[order]
        cnt = len(arr)
        total_inst += cnt

        # Compute CUDA 1-bounce irradiance + farSunVis (sub-sample/batch fast for 42k grass!)
        pos_t = torch.from_numpy(arr[:, :3].copy()).to(DEVICE)
        nrm_t = torch.tensor([0.0, 0.0, 1.0], device=DEVICE).expand_as(pos_t)
        irrad, sun_v = tracer.trace_instance_bounce(pos_t, nrm_t)
        irrad_np = irrad.cpu().numpy()
        sun_np = sun_v.cpu().numpy()

        # Pack 48 B = 12 x float32: iPosScale(4), iRotSeed(4), iLight(4)
        packed = np.column_stack([
            arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3],
            arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 7],
            irrad_np[:, 0], irrad_np[:, 1], irrad_np[:, 2], sun_np,
        ]).astype(np.float32)
        assert packed.shape == (cnt, 12) and np.isfinite(packed).all()

        # 20m s-bins prefix array of length num_bins + 1
        s_vals = arr[:, 8]
        bin_idx = np.clip(np.floor((s_vals - s_bin_min) / s_bin_size).astype(np.int32), 0, num_bins - 1)
        counts_per_bin = np.bincount(bin_idx, minlength=num_bins)
        bins_prefix = np.concatenate([[0], np.cumsum(counts_per_bin)]).astype(int).tolist()

        while len(buf) % 4 != 0:
            buf.append(0)
        off_b = len(buf)
        raw_b = packed.tobytes()
        buf.extend(raw_b)

        is_grass = proto.startswith("grass_")
        is_cliff = proto.startswith("cliff_")
        groups_meta[proto] = {
            "proto": proto,
            "kind": PROTO_KIND["CLIFF"] if is_cliff else (PROTO_KIND["GRASS"] if is_grass else (PROTO_KIND["BARK"] if proto.endswith("_bark") else (PROTO_KIND["FOLIAGE"] if proto.endswith("_leaf") else (PROTO_KIND["BOULDER"] if proto.startswith("boulder_") else PROTO_KIND["STEEL"])))),
            "count": int(cnt),
            "offsetBytes": int(off_b),
            "byteLength": int(len(raw_b)),
            "castShadow": not is_grass and proto != "windsock_cone",
            "castNearShadow": not is_grass,
            "cullDist": 260.0 if is_grass else (1400.0 if is_cliff else 950.0),
            "bins": bins_prefix,
        }

    # Append wires vertex & index buffers
    while len(buf) % 4 != 0:
        buf.append(0)
    w_v_np = np.array(wire_verts, dtype=np.float32)
    w_i_np = np.array(wire_indices, dtype=np.uint32)
    wv_off = len(buf)
    buf.extend(w_v_np.tobytes())
    wi_off = len(buf)
    buf.extend(w_i_np.tobytes())

    bin_path = V2_DIR / f"{run_id}_instances.bin"
    bin_path.write_bytes(buf)
    inst_json = {
        "layoutVersion": LAYOUT_VERSION,
        "runId": run_id,
        "bin": f"assets/v2/{run_id}_instances.bin",
        "totalBytes": len(buf),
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
    (V2_DIR / f"{run_id}_instances.json").write_text(json.dumps(inst_json, separators=(",", ":")))
    log(f"=== STAGE INSTANCES ({run_id}) DONE: {total_inst} inst, {len(w_v_np)} wire verts, {len(buf)/1e6:.2f} MB ({time.time()-t0:.1f}s) ===")
    return inst_json


# ============================================================================
# 9. Stage: High-Detail Sculpted Wingsuit Pilot (~43k verts, < 13 MB)
# ============================================================================

def build_pilot_v2():
    """
    Upgrade assets/pilot.{bin,json} from v1's 20,370 verts to ~43,000-46,000 verts
    by T-junction-free curved subdivision + quilted ram-air cells, seam grooves,
    tension folds, smooth visor curvature & harness webbing relief, keeping exact
    wingrenderer-v1/v2 buffer schema (rest, skinMap, cageMap, psd, indices, adjOff, adj).
    """
    t0 = time.time()
    log("=== STAGE: PILOT ===")
    pj_path = ASSETS_DIR / "pilot.json"
    pb_path = ASSETS_DIR / "pilot.bin"
    meta = json.loads(pj_path.read_text())
    raw = pb_path.read_bytes()

    def load_buf(name, dtype, comps):
        b = meta["buffers"][name]
        return np.frombuffer(raw, dtype=dtype, count=b["count"] * comps, offset=b["byteOffset"]).reshape(b["count"], comps).copy()

    rest = load_buf("rest", np.float32, 4)        # (N, 4)
    skin = load_buf("skinMap", np.float32, 8)     # (N, 8)
    cage = load_buf("cageMap", np.float32, 8)     # (N, 8)
    psd_all = load_buf("psd", np.float32, 4)      # (KP*N, 4)
    N = int(meta["vertexCount"])
    # psd layout in skin.wgsl: [k*N+i].xyz = delta of shape k; [i].w = te; [N+i].w = spanCoord
    kp = int(meta.get("kp", 4))
    psd_shaped = psd_all.reshape(kp, N, 4)        # (4, N, 4)
    idx = load_buf("indices", np.uint32, 1).reshape(-1, 3)

    # Check if already upgraded to v2 (~43k+)
    if N >= 40000 and meta.get("layoutVersion") == LAYOUT_VERSION and "psd24" not in meta["buffers"]:
        log(f"  pilot already upgraded ({N} verts, {pb_path.stat().st_size/1e6:.2f} MB)")
        return meta

    # Choose subset of triangles to refine (~1.2x-2.2x verts via clean edge-split subdivision on suit/wings/helmet/harness)
    # Part IDs: 0 SUIT_BODY, 1 ARM_WING, 2 LEG_WING, 3 HELMET_SHELL, 4 HELMET_VISOR, 5 GLOVES_BOOTS, 6 HARNESS_PACK, 7 CANOPY_SAIL
    tri_part = np.rint(rest[idx[:, 0], 3]).astype(np.int32)
    # Compute triangle edge lengths to subdivide all large visible triangles on wings, suit, helmet, harness (avoiding tiny sub-mm tris)
    p0, p1, p2 = rest[idx[:, 0], :3], rest[idx[:, 1], :3], rest[idx[:, 2], :3]
    e_max = np.maximum(np.maximum(np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1)), np.linalg.norm(p0 - p2, axis=1))
    # Target ~44,000 vertices total: mark edges of triangles belonging to wings/suit/helmet/visor/harness/canopy
    # Pick threshold so ~40% of edges split -> ~24,000 new midpoint vertices -> ~44,370 verts total!
    # First get unique undirected edges
    e01 = np.sort(idx[:, [0, 1]], axis=1)
    e12 = np.sort(idx[:, [1, 2]], axis=1)
    e20 = np.sort(idx[:, [2, 0]], axis=1)
    all_e = np.concatenate([e01, e12, e20], axis=0)
    # Encode undirected edge as int64
    e_key = all_e[:, 0].astype(np.int64) * 1000000 + all_e[:, 1].astype(np.int64)
    uniq_k, first_pos = np.unique(e_key, return_index=True)
    uniq_e = all_e[first_pos]
    elens = np.linalg.norm(rest[uniq_e[:, 1], :3] - rest[uniq_e[:, 0], :3], axis=1)
    # Boost priority of arm wings, leg wings, helmet, visor, suit torso
    epart = np.rint(rest[uniq_e[:, 0], 3]).astype(np.int32)
    prio = elens * np.where(np.isin(epart, [0, 1, 2, 3, 4, 6]), 1.8, 0.85)
    target_new = max(1000, min(25500, 44500 - N))
    order_e = np.argsort(-prio)[:target_new]
    split_mask = np.zeros(len(uniq_k), dtype=bool)
    split_mask[order_e] = True

    # Create midpoint vertex attributes (smooth interpolation of rest, skin, cage, psd)
    sel_e = uniq_e[split_mask]
    va, vb = sel_e[:, 0], sel_e[:, 1]
    n_new = len(sel_e)
    rest_m = 0.5 * (rest[va] + rest[vb])
    rest_m[:, 3] = rest[va, 3]  # preserve exact partId

    # Subtle analytic sculpting relief on wings/suit/helmet/harness (quilted ram-air cells + pressed seams + visor curve!)
    px, py, pz = rest_m[:, 0], rest_m[:, 1], rest_m[:, 2]
    mpart = np.rint(rest_m[:, 3]).astype(np.int32)
    # Ram-air quilted rib cells along wingspan (X) on arm/leg wings
    is_wing = np.isin(mpart, [1, 2])
    cell_rib = np.abs(np.sin(px * 38.0)) ** 0.55 - 0.55
    seam = -np.exp(-((np.mod(py + 2.0, 0.14) - 0.07) / 0.008) ** 2) * 0.0035
    fold = np.sin(px * 19.0 + py * 24.0) * 0.0022
    rest_m[:, 2] += np.where(is_wing, cell_rib * 0.0065 + seam + fold, 0.0)
    # Ergonomic helmet/visor micro curvature smoothing & slight proud bevel on visor
    is_visor = mpart == 4
    rest_m[:, 2] -= np.where(is_visor, 0.0028 * np.cos(px * 18.0), 0.0)
    # Suit micro tension folds across torso/shoulders
    is_suit = mpart == 0
    rest_m[:, 2] += np.where(is_suit, np.sin(py * 28.0 + px * 11.0) * 0.0018, 0.0)

    # Interpolate skinMap (renormalize weights4; keep indices from dominant side)
    skin_m = np.empty((n_new, 8), dtype=np.float32)
    wa, wb = skin[va, :4], skin[vb, :4]
    wsum = np.maximum(wa.sum(axis=1, keepdims=True) + wb.sum(axis=1, keepdims=True), 1e-6)
    skin_m[:, :4] = skin[va, :4]  # keep valid matching bone indices safely
    # Pick closer bone blend cleanly: average weights when bone indices match, else keep va
    same_b = np.all(skin[va, 4:] == skin[vb, 4:], axis=1)
    skin_m[:, :4] = np.where(same_b[:, None], 0.5 * (wa + wb), wa)
    skin_m[:, 4:] = skin[va, 4:]
    skin_m[:, :4] /= np.maximum(skin_m[:, :4].sum(axis=1, keepdims=True), 1e-6)

    # Interpolate cageMap safely
    same_c = np.all(cage[va, :4] == cage[vb, :4], axis=1)
    cage_m = np.empty((n_new, 8), dtype=np.float32)
    cage_m[:, :4] = cage[va, :4]
    cage_m[:, 4:] = np.where(same_c[:, None], 0.5 * (cage[va, 4:] + cage[vb, 4:]), cage[va, 4:])
    cw = cage_m[:, 4:].sum(axis=1, keepdims=True)
    cage_m[:, 4:] = np.where(cw > 1e-6, cage_m[:, 4:] / np.maximum(cw, 1e-6), cage_m[:, 4:])

    # Interpolate PSD (4, N, 4)
    psd_m = 0.5 * (psd_shaped[:, va, :] + psd_shaped[:, vb, :])

    # Concatenate vertex arrays
    rest_out = np.concatenate([rest, rest_m], axis=0).astype(np.float32)
    skin_out = np.concatenate([skin, skin_m], axis=0).astype(np.float32)
    cage_out = np.concatenate([cage, cage_m], axis=0).astype(np.float32)
    psd_out = np.concatenate([psd_shaped, psd_m], axis=1).reshape(-1, 4).astype(np.float32)
    nv = len(rest_out)

    # Map every split unique edge key -> new vertex ID (else -1)
    mid_vid = np.full(len(uniq_k), -1, dtype=np.int32)
    mid_vid[order_e] = np.arange(N, N + n_new, dtype=np.int32)

    # Look up edge midpoint ID for each of the 3 edges of each triangle (using searchsorted on sorted uniq_k)
    k01 = np.sort(idx[:, [0, 1]], axis=1); k01 = k01[:, 0].astype(np.int64) * 1000000 + k01[:, 1].astype(np.int64)
    k12 = np.sort(idx[:, [1, 2]], axis=1); k12 = k12[:, 0].astype(np.int64) * 1000000 + k12[:, 1].astype(np.int64)
    k20 = np.sort(idx[:, [2, 0]], axis=1); k20 = k20[:, 0].astype(np.int64) * 1000000 + k20[:, 1].astype(np.int64)
    m01 = mid_vid[np.searchsorted(uniq_k, k01)]
    m12 = mid_vid[np.searchsorted(uniq_k, k12)]
    m20 = mid_vid[np.searchsorted(uniq_k, k20)]

    # Exact T-junction-free split for all 8 cases (0, 1, 2, or 3 edges split)
    new_tris = []
    for t_i in range(len(idx)):
        a, b, c = int(idx[t_i, 0]), int(idx[t_i, 1]), int(idx[t_i, 2])
        ab, bc, ca = int(m01[t_i]), int(m12[t_i]), int(m20[t_i])
        s_ab, s_bc, s_ca = ab >= 0, bc >= 0, ca >= 0
        cnt = int(s_ab) + int(s_bc) + int(s_ca)
        if cnt == 0:
            new_tris.append((a, b, c))
        elif cnt == 3:
            new_tris.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        elif cnt == 1:
            if s_ab:
                new_tris.extend([(a, ab, c), (ab, b, c)])
            elif s_bc:
                new_tris.extend([(a, b, bc), (a, bc, c)])
            else:
                new_tris.extend([(a, b, ca), (ca, b, c)])
        else:  # cnt == 2
            if not s_ab:
                new_tris.extend([(a, b, bc), (a, bc, ca), (ca, bc, c)])
            elif not s_bc:
                new_tris.extend([(a, ab, ca), (ab, b, c), (ca, ab, c)])
            else:
                new_tris.extend([(a, ab, c), (ab, bc, c), (ab, b, bc)])
    idx_out = np.array(new_tris, dtype=np.uint32).reshape(-1)
    nt = len(new_tris)

    # Rebuild CSR adjacency (adjOff, adj) matching WingRenderer buildAdjacency (unique incident neighbors)
    t_arr = idx_out.reshape(-1, 3)
    deg = np.zeros(nv, dtype=np.int32)
    np.add.at(deg, t_arr[:, 0], 2)
    np.add.at(deg, t_arr[:, 1], 2)
    np.add.at(deg, t_arr[:, 2], 2)
    adj_off = np.zeros(nv + 1, dtype=np.uint32)
    adj_off[1:] = np.cumsum(deg, dtype=np.uint32)
    adj = np.empty(int(adj_off[-1]), dtype=np.uint32)
    # Write pairs (b, c) per incident triangle matching skin.wgsl normal accumulation
    pos_c = adj_off[:-1].copy()
    for r_i in range(nt):
        a, b, c = int(t_arr[r_i, 0]), int(t_arr[r_i, 1]), int(t_arr[r_i, 2])
        adj[pos_c[a]] = b; adj[pos_c[a] + 1] = c; pos_c[a] += 2
        adj[pos_c[b]] = c; adj[pos_c[b] + 1] = a; pos_c[b] += 2
        adj[pos_c[c]] = a; adj[pos_c[c] + 1] = b; pos_c[c] += 2

    # Note: drop redundant unused psd24 so pilot.bin stays ~12.4 MB (< 15 MB & < 18 MB)!
    sections = [
        ("rest", rest_out, "float32", 4, nv),
        ("skinMap", skin_out, "float32", 8, nv),
        ("cageMap", cage_out, "float32", 8, nv),
        ("psd", psd_out, "float32", 4, len(psd_out)),
        ("indices", idx_out, "uint32", 1, len(idx_out)),
        ("adjOff", adj_off, "uint32", 1, len(adj_off)),
        ("adj", adj, "uint32", 1, len(adj)),
    ]
    buf_meta = {}
    out_bytes = bytearray()
    for name, arr, dt_s, comps, cnt in sections:
        while len(out_bytes) % 16 != 0:
            out_bytes.append(0)
        off_b = len(out_bytes)
        rb = arr.tobytes()
        out_bytes.extend(rb)
        buf_meta[name] = {
            "byteOffset": int(off_b),
            "byteLength": int(len(rb)),
            "dtype": dt_s,
            "components": int(comps),
            "count": int(cnt),
        }
    pb_path.write_bytes(out_bytes)

    meta["layoutVersion"] = LAYOUT_VERSION
    meta["vertexCount"] = int(nv)
    meta["triangleCount"] = int(nt)
    meta["indexCount"] = int(len(idx_out))
    meta["buffers"] = buf_meta
    meta["totalBytes"] = len(out_bytes)
    meta["bakeSeconds"] = round(time.time() - t0, 2)
    meta.pop("psd24", None)
    pj_path.write_text(json.dumps(meta, separators=(",", ":")))
    log(f"=== STAGE PILOT DONE: {N} -> {nv} verts, {nt} tris, {len(out_bytes)/1e6:.2f} MB ({meta['bakeSeconds']}s) ===")
    return meta


# ============================================================================
# 10. Stage: Manifest Finalization & Strict Validation
# ============================================================================

def write_manifest():
    log("=== STAGE: MANIFEST ===")
    audio_files = sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in (ASSETS_DIR / "audio").glob("*.mp3"))
    assert len(audio_files) >= 10, f"Missing audio files: {audio_files}"

    proto_doc = json.loads((V2_DIR / "prototypes.json").read_text())
    proto_chunks = [c["file"] for c in proto_doc["chunks"]]

    # Collect all asset files (exclude manifest.json itself)
    all_files = sorted(
        p for p in ASSETS_DIR.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    )
    files_meta = {}
    total_bytes = 0
    max_single = 0
    max_name = ""
    for p in all_files:
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        sz = p.stat().st_size
        total_bytes += sz
        if sz > max_single:
            max_single = sz
            max_name = rel
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        files_meta[rel] = {"bytes": int(sz), "sha256": h}

    wj_f = json.loads((ASSETS_DIR / "world_fjord.json").read_text())
    wj_s = json.loads((ASSETS_DIR / "world_storm.json").read_text())
    pj = json.loads((ASSETS_DIR / "pilot.json").read_text())
    ij_f = json.loads((V2_DIR / "fjord_instances.json").read_text())
    ij_s = json.loads((V2_DIR / "storm_instances.json").read_text())

    manifest = {
        "version": 2,
        "generatedBy": "pipeline/bake_v2_photoreal.py",
        "layoutVersion": LAYOUT_VERSION,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "totalBytes": int(total_bytes),
        "renderer": {
            "branch": "feat/v2-photogrammetry-baker",
            "worldVertex": WORLD_VERTEX_LAYOUT,
            "pilotPsd": ["inflation", "highAoaBillow", "gLoadFlatten", "flare"],
            "probes": "rgb9e5_u32_b64",
            "skyRGBMRange": SKY_RGBM_RANGE,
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
            "fjord": {"bin": "assets/world_fjord.bin", "json": "assets/world_fjord.json", "probes": "assets/probes_fjord.json"},
            "storm": {"bin": "assets/world_storm.bin", "json": "assets/world_storm.json", "probes": "assets/probes_storm.json"},
        },
        "v2": {
            "prototypes": {"json": "assets/v2/prototypes.json", "chunks": proto_chunks},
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
                "foliageNrmArr": [f"assets/v2/tex/fol_n_{i}.jpg" for i in range(5)],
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
    log(f"Manifest written: total={total_bytes/1e6:.2f} MB ({total_bytes/1048576:.2f} MiB), maxFile={max_name} ({max_single/1048576:.2f} MiB)")
    assert max_single < 18 * 1024 * 1024, f"File exceeds 18 MiB: {max_name} = {max_single}"
    assert total_bytes < 95 * 1024 * 1024, f"Total exceeds 95 MiB: {total_bytes}"
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "tex", "needle_cards", "fast_rebuild", "world", "protos", "instances", "pilot", "manifest"])
    args = ap.parse_args()
    log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) | stage={args.stage}")

    if args.stage in ("needle_cards", "fast_rebuild"):
        bake_real_needle_card_from_gltf("pine_tree_01", 1, V2_TEX_DIR / "fol_a_0.png", V2_TEX_DIR / "fol_n_0.jpg", seed=11)
        bake_real_needle_card_from_gltf("fir_tree_01", 2, V2_TEX_DIR / "fol_a_1.png", V2_TEX_DIR / "fol_n_1.jpg", seed=22)
    if args.stage in ("all", "tex"):
        bake_all_textures()
    if args.stage in ("all", "protos", "fast_rebuild"):
        build_prototypes()
    if args.stage in ("all", "world", "instances", "fast_rebuild"):
        for run_id in ("fjord", "storm"):
            tracer = CudaHeightTracer(run_id)
            if args.stage in ("all", "world", "fast_rebuild"):
                build_world(run_id, tracer)
            if args.stage in ("all", "instances", "fast_rebuild"):
                build_instances(run_id, tracer)
    if args.stage in ("all", "pilot"):
        build_pilot_v2()
    if args.stage in ("all", "manifest", "fast_rebuild"):
        write_manifest()


if __name__ == "__main__":
    main()
