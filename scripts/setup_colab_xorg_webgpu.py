#!/usr/bin/env python3
"""
Turnkey Colab GPU (T4 / L4 / A100 / G4) Hardware WebGPU Bootstrapper (LL-015 / LL-018).

Unlocks full 60 FPS hardware NVIDIA Vulkan rendering inside headless Colab Ubuntu 24.04
containers for Chrome Dawn WebGPU AND wgpu-native without falling back to CPU SwiftShader:
  1. Registers /usr/lib64-nvidia in ldconfig.
  2. Installs xserver-xorg-core + xserver-xorg-video-dummy + fonts-noto-cjk (prevents CJK tofu boxes).
  3. Starts Xorg :99 using DummyScreen + Inactive NvidiaGPU (PRIME Render Offload).
  4. Points /etc/vulkan/icd.d/nvidia_icd.json to /usr/lib64-nvidia/libGLX_nvidia.so.0 (23 X11 extensions).
  5. Verifies Chrome navigator.gpu.requestAdapter() explicitly hits vendor='nvidia' (unpacking WebIDL getters).

Usage (inside Colab VM):
  python3 scripts/setup_colab_xorg_webgpu.py [--display :99] [--res 1920x1080] [--skip-chrome-check]
"""
from __future__ import annotations

import argparse
import asyncio
import http.server
import json
import os
import pathlib
import re
import socketserver
import subprocess
import sys
import threading
import time


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def detect_gpu_bus_id() -> tuple[str, str]:
    raw = run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"]).stdout.strip().splitlines()[0]
    parts = re.split(r"[:\.]", raw)
    bus_dec = f"PCI:{int(parts[-3], 16)}:{int(parts[-2], 16)}:{int(parts[-1], 16)}"
    return raw, bus_dec


def ensure_packages() -> None:
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    pkgs = []
    if not (pathlib.Path("/usr/lib/xorg/Xorg").exists() or pathlib.Path("/usr/bin/Xorg").exists()):
        pkgs.append("xserver-xorg-core")
    if not pathlib.Path("/usr/lib/xorg/modules/drivers/dummy_drv.so").exists():
        pkgs.append("xserver-xorg-video-dummy")
    if not pathlib.Path("/usr/bin/vulkaninfo").exists():
        pkgs.extend(["libvulkan1", "vulkan-tools"])
    if not list(pathlib.Path("/usr/share/fonts").rglob("*NotoSansCJK*")):
        pkgs.append("fonts-noto-cjk")
    if pkgs:
        print(f"[setup-webgpu] Installing apt packages: {pkgs}")
        subprocess.run(["apt-get", "update", "-qq"], env=env, check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", *pkgs], env=env, check=True)


def configure_nvidia_icd_and_ldconfig() -> None:
    nv_dir = pathlib.Path("/usr/lib64-nvidia")
    if not nv_dir.exists():
        raise RuntimeError("/usr/lib64-nvidia not found; is this a Colab NVIDIA GPU runtime?")
    pathlib.Path("/etc/ld.so.conf.d/nvidia-colab.conf").write_text("/usr/lib64-nvidia\n", encoding="utf-8")
    subprocess.run(["ldconfig"], check=True)

    glx_lib = nv_dir / "libGLX_nvidia.so.0"
    if not glx_lib.exists():
        raise RuntimeError(f"Missing {glx_lib}")
    os.makedirs("/etc/vulkan/icd.d", exist_ok=True)
    pathlib.Path("/etc/vulkan/icd.d/nvidia_icd.json").write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": str(glx_lib), "api_version": "1.3.280"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def start_prime_xorg(display: str, res: str, bus_dec: str) -> None:
    w, h = res.split("x", 1)
    disp_num = display.lstrip(":")
    conf_path = pathlib.Path(f"/etc/X11/xorg-nvidia-prime-{disp_num}.conf")
    log_path = pathlib.Path(f"/tmp/xorg_prime_{disp_num}.log")
    conf_path.write_text(
        f"""Section "ServerLayout"
    Identifier "Layout0"
    Screen 0 "DummyScreen"
    Inactive "NvidiaGPU"
    Option "AutoAddDevices" "false"
    Option "AutoEnableDevices" "false"
EndSection

Section "Files"
    ModulePath "/usr/lib64-nvidia/xorg/modules"
    ModulePath "/usr/lib64-nvidia/xorg"
    ModulePath "/usr/lib/x86_64-linux-gnu/xorg/modules"
    ModulePath "/usr/lib/xorg/modules"
EndSection

Section "Device"
    Identifier "DummyDevice"
    Driver "dummy"
    VideoRam 256000
EndSection

Section "Device"
    Identifier "NvidiaGPU"
    Driver "nvidia"
    VendorName "NVIDIA Corporation"
    BusID "{bus_dec}"
EndSection

Section "Monitor"
    Identifier "DummyMonitor"
    HorizSync 28.0-80.0
    VertRefresh 48.0-75.0
EndSection

Section "Screen"
    Identifier "DummyScreen"
    Device "DummyDevice"
    Monitor "DummyMonitor"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
        Virtual {int(w)} {int(h)}
    EndSubSection
EndSection
""",
        encoding="utf-8",
    )
    subprocess.run(["pkill", "-9", "-f", f"Xorg {display}"], capture_output=True)
    for stale in (f"/tmp/.X{disp_num}-lock", f"/tmp/.X11-unix/X{disp_num}"):
        pathlib.Path(stale).unlink(missing_ok=True)
    proc = subprocess.Popen(
        ["Xorg", display, "-config", str(conf_path), "-noreset", "-nolisten", "tcp", "-logfile", str(log_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(2.2)
    if proc.poll() is not None:
        tail = log_path.read_text(errors="ignore")[-1500:] if log_path.exists() else "(no log)"
        raise RuntimeError(f"Xorg {display} exited prematurely:\n{tail}")
    print(f"[setup-webgpu] Xorg {display} running (PID={proc.pid}, {w}x{h}, PRIME Offload -> {bus_dec})")


def verify_vulkan_and_chrome(display: str, skip_chrome: bool) -> dict:
    env = dict(
        os.environ,
        DISPLAY=display,
        VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json",
        __NV_PRIME_RENDER_OFFLOAD="1",
        __GLX_VENDOR_LIBRARY_NAME="nvidia",
    )
    vk = subprocess.run(["vulkaninfo", "--summary"], env=env, capture_output=True, text=True)
    if vk.returncode != 0 or "VK_KHR" not in subprocess.run(["vulkaninfo"], env=env, capture_output=True, text=True).stdout:
        raise RuntimeError(f"vulkaninfo failed under {display}:\n{vk.stderr[-600:]}")
    dev_lines = [l.strip() for l in vk.stdout.splitlines() if "deviceName" in l]
    print(f"[setup-webgpu] Vulkan hardware devices: {dev_lines}")

    result = {"display": display, "vulkan": dev_lines, "chrome_adapter": None}
    if skip_chrome:
        return result

    from playwright.async_api import async_playwright

    class _Blank(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<!doctype html><title>webgpu-check</title>")

        def log_message(self, *a):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), _Blank)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    os.environ.update({k: env[k] for k in ("DISPLAY", "VK_ICD_FILENAMES", "__NV_PRIME_RENDER_OFFLOAD", "__GLX_VENDOR_LIBRARY_NAME")})
    chrome_args = [
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-gpu-sandbox",
        "--disable-dev-shm-usage",
        "--enable-unsafe-webgpu",
        "--ignore-gpu-blocklist",
        "--use-angle=vulkan",
        "--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
    ]

    async def _probe():
        async with async_playwright() as p:
            browser = await p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=False, args=chrome_args)
            page = await browser.new_page()
            await page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
            # Explicitly unpack WebIDL getter properties (adapter.info is NOT JSON-enumerable!)
            info = await page.evaluate(
                """async () => {
                    if (!navigator.gpu) return null;
                    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
                    if (!a) return null;
                    const i = a.info || {};
                    return {
                        vendor: i.vendor || '',
                        architecture: i.architecture || '',
                        device: i.device || '',
                        description: i.description || '',
                        maxTex2D: a.limits?.maxTextureDimension2D || 0,
                    };
                }"""
            )
            await browser.close()
            return info

    try:
        info = asyncio.run(_probe())
    finally:
        srv.shutdown()

    result["chrome_adapter"] = info
    print(f"[setup-webgpu] Chrome WebGPU adapter: {json.dumps(info)}")
    if not info or "nvidia" not in info.get("vendor", "").lower():
        raise RuntimeError(f"Expected hardware NVIDIA Chrome WebGPU adapter, got: {info}")
    print(
        f"[setup-webgpu] READY! Export before launching Chrome QA:\n"
        f"  export DISPLAY={display} VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json "
        f"__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia"
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Unlock hardware NVIDIA WebGPU on Colab Ubuntu 24.04")
    ap.add_argument("--display", default=":99")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--skip-chrome-check", action="store_true")
    args = ap.parse_args()

    ensure_packages()
    configure_nvidia_icd_and_ldconfig()
    raw_bus, bus_dec = detect_gpu_bus_id()
    print(f"[setup-webgpu] GPU PCI BusID: {raw_bus} -> {bus_dec}")
    start_prime_xorg(args.display, args.res, bus_dec)
    verify_vulkan_and_chrome(args.display, args.skip_chrome_check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
