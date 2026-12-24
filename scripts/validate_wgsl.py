#!/usr/bin/env python3
"""Headless WGSL compiler & validator using wgpu-native (Rust Naga + Mesa Lavapipe)."""
import sys, pathlib
import wgpu

def validate_files(paths, prepend_common=True):
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance") or wgpu.gpu.request_adapter_sync()
    if not adapter:
        raise RuntimeError("No Vulkan/Lavapipe adapter available for wgpu-native")
    device = adapter.request_device_sync()
    common_path = pathlib.Path(__file__).resolve().parent.parent / "src" / "shaders" / "common.wgsl"
    common_src = common_path.read_text() if (prepend_common and common_path.exists()) else ""
    ok_all = True
    for p_str in paths:
        p = pathlib.Path(p_str)
        src = p.read_text()
        full_src = src if (p.name in ("common.wgsl", "skin.wgsl") or "struct Frame" in src) else (common_src + "\n" + src)
        try:
            device.create_shader_module(label=p.name, code=full_src)
            print(f"[WGSL OK] {p}")
        except Exception as e:
            print(f"[WGSL FAIL] {p}:\n{e}", file=sys.stderr)
            ok_all = False
    return ok_all

if __name__ == "__main__":
    args = sys.argv[1:] or [str(p) for p in sorted((pathlib.Path(__file__).resolve().parent.parent / "src" / "shaders").glob("*.wgsl"))]
    if not args:
        print("No .wgsl files found yet.")
        sys.exit(0)
    sys.exit(0 if validate_files(args) else 1)
