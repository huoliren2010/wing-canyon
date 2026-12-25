#!/usr/bin/env python3
"""
Headless Blender 4.2+ Cycles OptiX/CUDA Ground-Truth Material & Bounce Calibrator.

Renders a physically accurate multi-bounce canyon chamber (sunlit granite wall, shaded opposite
granite wall, curved pilot fabric sphere, and two-sided translucent pine-needle sprays — NO camera flip!)
to linear 32-bit OpenEXR plus AgX JPEG preview, and emits quantitative irradiance ratios to calibrate
real-time WGSL lighting shaders (rallybench Film-First workflow).

Usage (on Colab T4/L4/A100/G4 with Blender 4.2+ installed):
  blender -b -P scripts/cycles_truth_calib.py -- \
    --out-dir /content/_wc_cycles_truth \
    --sun-dir 0.34,0.90,0.27 \
    --samples 96
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/_wc_cycles_truth")
    ap.add_argument("--sun-dir", default="0.34,0.90,0.27", help="Unit or unnormalized vector toward sun (x,y,z)")
    ap.add_argument("--sun-energy", type=float, default=8.8)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--res", default="640x360")
    return ap.parse_args(argv)


def main():
    import bpy
    import mathutils

    args = parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sx, sy, sz = (float(v) for v in args.sun_dir.split(","))
    rw, rh = (int(v) for v in args.res.split("x"))

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            active = [d for d in prefs.devices if d.type in ("OPTIX", "CUDA")]
            if active:
                for d in prefs.devices:
                    d.use = d.type in ("OPTIX", "CUDA")
                scene.cycles.device = "GPU"
                print(f"[CYCLES] Activated GPU backend {dev_type}: {[d.name for d in active]}")
                break
        except Exception as exc:
            print(f"[CYCLES] {dev_type} probe skipped: {exc}")

    scene.cycles.samples = args.samples
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.render.resolution_x = rw
    scene.render.resolution_y = rh
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    def make_mat(name, base_color, rough, trans_color=None, trans_fac=0.36):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.48
        if trans_color is not None:
            transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
            transl.inputs["Color"].default_value = (*trans_color, 1.0)
            mix_s = nt.nodes.new("ShaderNodeMixShader")
            mix_s.inputs["Fac"].default_value = trans_fac
            nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
            nt.links.new(transl.outputs["BSDF"], mix_s.inputs[2])
            nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
        else:
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    mat_granite = make_mat("Gneiss", (0.21, 0.175, 0.145), 0.78)
    mat_needle = make_mat("NordicPine", (0.055, 0.088, 0.042), 0.46, trans_color=(0.135, 0.145, 0.048))
    mat_suit = make_mat("Cordura", (0.055, 0.058, 0.064), 0.62)

    bpy.ops.mesh.primitive_plane_add(size=120, location=(0, 0, 0))
    bpy.context.active_object.data.materials.append(mat_granite)
    for x_pos in (-24, 24):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x_pos, 0, 22))
        wall = bpy.context.active_object
        wall.scale = (6, 120, 44)
        wall.data.materials.append(mat_granite)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=2.2, segments=48, ring_count=24, location=(-3.5, 14, 12))
    bpy.context.active_object.data.materials.append(mat_suit)

    for k in range(18):
        ang = k * 0.62
        bpy.ops.mesh.primitive_plane_add(
            size=1.4,
            location=(3.5 + math.cos(ang) * 1.1, 13 + math.sin(ang) * 1.1, 11.2 + (k % 5) * 0.45),
        )
        leaf = bpy.context.active_object
        leaf.rotation_euler = (0.55 + 0.25 * math.sin(k), 0.35 * math.cos(k * 1.7), ang)
        leaf.data.materials.append(mat_needle)

    sun_dir = mathutils.Vector((sx, sy, sz)).normalized()
    world = bpy.data.worlds.new("FjordSky")
    scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    w_bg = wnt.nodes.new("ShaderNodeBackground")
    w_sky = wnt.nodes.new("ShaderNodeTexSky")
    w_sky.sky_type = "NISHITA"
    w_sky.sun_disc = False
    w_sky.sun_elevation = math.asin(max(-1.0, min(1.0, sun_dir.z)))
    w_sky.sun_rotation = math.atan2(sun_dir.x, sun_dir.y)
    w_sky.ozone_density = 1.35
    w_bg.inputs["Strength"].default_value = 0.85
    wnt.links.new(w_sky.outputs["Color"], w_bg.inputs["Color"])
    wnt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    sun_data = bpy.data.lights.new("LowSun", type="SUN")
    sun_data.energy = args.sun_energy
    sun_data.angle = math.radians(0.53)
    sun_data.color = (1.0, 0.82, 0.62)
    sun_obj = bpy.data.objects.new("LowSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_mode = "QUATERNION"
    sun_obj.rotation_quaternion = sun_dir.to_track_quat("Z", "Y")

    cam_data = bpy.data.cameras.new("TruthCam")
    cam_data.lens = 24
    cam_obj = bpy.data.objects.new("TruthCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 12.0)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.camera = cam_obj

    exr_path = out_dir / "truth_linear.exr"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(exr_path)
    bpy.ops.render.render(write_still=True)

    scene.view_settings.view_transform = "AgX"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 93
    scene.render.filepath = str(out_dir / "truth_agx_preview.jpg")
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(str(exr_path))
    W, H = img.size
    px = list(img.pixels)

    def sample_box(u0, u1, v0, v1):
        rs = gs = bs = n = 0.0
        for y in range(int(v0 * H), int(v1 * H)):
            for x in range(int(u0 * W), int(u1 * W)):
                o = (y * W + x) * 4
                rs += px[o]
                gs += px[o + 1]
                bs += px[o + 2]
                n += 1.0
        n = max(n, 1.0)
        r, g, b = rs / n, gs / n, bs / n
        return {"rgb": [round(r, 5), round(g, 5), round(b, 5)], "luma": round(0.2126 * r + 0.7152 * g + 0.0722 * b, 5)}

    lit_wall = sample_box(0.05, 0.16, 0.40, 0.65)
    shaded_wall = sample_box(0.84, 0.95, 0.40, 0.65)
    sphere_lit = sample_box(0.32, 0.37, 0.48, 0.55)
    sphere_dark = sample_box(0.24, 0.29, 0.45, 0.52)
    backlit_pine = sample_box(0.62, 0.74, 0.42, 0.58)
    sky_patch = sample_box(0.45, 0.55, 0.84, 0.95)

    report = {
        "sun_dir": [round(sun_dir.x, 4), round(sun_dir.y, 4), round(sun_dir.z, 4)],
        "samples": args.samples,
        "lit_wall": lit_wall,
        "shaded_wall": shaded_wall,
        "shaded_to_lit_wall_ratio": round(shaded_wall["luma"] / max(lit_wall["luma"], 1e-6), 4),
        "shaded_wall_r_over_b": round(shaded_wall["rgb"][0] / max(shaded_wall["rgb"][2], 1e-6), 4),
        "sphere_dark_to_lit_ratio": round(sphere_dark["luma"] / max(sphere_lit["luma"], 1e-6), 4),
        "backlit_pine": backlit_pine,
        "sky_patch": sky_patch,
    }
    (out_dir / "cycles_truth_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[CYCLES_TRUTH_REPORT]", json.dumps(report))


if __name__ == "__main__":
    main()
