#!/usr/bin/env python3
"""
Wing Canyon (风峡翼装) — 48 kHz Studio-Layered Wingsuit Foley Audio Baker
Synthesizes 11 stereo acoustic assets (seamless equal-power loops + cinematic one-shots),
LUFS-normalizes via ffmpeg loudnorm (-16 LUFS, -1.5 dBTP), encodes to compact MP3s,
and updates assets/manifest.json with exact byte sizes & SHA-256 hashes.
"""

import hashlib
import json
import math
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
AUDIO_DIR = ASSETS_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

SR = 48000


def fft_bandpass(x: np.ndarray, f_lo: float, f_hi: float, slope: float = 2.0) -> np.ndarray:
    """Zero-phase smooth spectral bandpass filter on (N,) or (N, 2) array."""
    n = x.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    gain = np.ones_like(freqs)
    if f_lo > 0.0:
        gain *= 1.0 / np.sqrt(1.0 + (f_lo / np.maximum(freqs, 1e-3)) ** (2.0 * slope))
    if f_hi > 0.0:
        gain *= 1.0 / np.sqrt(1.0 + (freqs / f_hi) ** (2.0 * slope))
    gain[0] = 0.0
    if x.ndim == 2:
        spec = np.fft.rfft(x, axis=0) * gain[:, None]
        return np.fft.irfft(spec, n=n, axis=0)
    return np.fft.irfft(np.fft.rfft(x) * gain, n=n)


def fft_peak(x: np.ndarray, fc: float, q: float, boost_db: float) -> np.ndarray:
    """Smooth parametric bell/resonator boost in frequency domain."""
    n = x.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    bw = fc / max(q, 0.25)
    bell = np.exp(-0.5 * ((freqs - fc) / (0.5 * bw)) ** 2)
    g = 1.0 + (10.0 ** (boost_db / 20.0) - 1.0) * bell
    if x.ndim == 2:
        return np.fft.irfft(np.fft.rfft(x, axis=0) * g[:, None], n=n, axis=0)
    return np.fft.irfft(np.fft.rfft(x) * g, n=n)


def make_seamless_loop(stereo: np.ndarray, xfade_sec: float = 0.45) -> np.ndarray:
    """Equal-power overlap-add tail onto head for click-free circular looping."""
    xf = int(xfade_sec * SR)
    n = stereo.shape[0] - xf
    assert n > xf
    head = stereo[:n].copy()
    tail = stereo[n:]
    t = np.linspace(0.0, 1.0, xf, dtype=np.float64)[:, None]
    w_in = np.sin(0.5 * math.pi * t)
    w_out = np.cos(0.5 * math.pi * t)
    head[:xf] = head[:xf] * w_in + tail * w_out
    return head


def stereo_noise(n: int, rng: np.random.Generator, corr: float = 0.35) -> np.ndarray:
    """Generate partially correlated stereo white noise (N, 2)."""
    m = rng.standard_normal(n)
    l = rng.standard_normal(n)
    r = rng.standard_normal(n)
    s_l = corr * m + math.sqrt(max(0.0, 1.0 - corr * corr)) * l
    s_r = corr * m + math.sqrt(max(0.0, 1.0 - corr * corr)) * r
    return np.stack([s_l, s_r], axis=-1)


def slow_mod(n: int, rng: np.random.Generator, f_hi: float = 1.8) -> np.ndarray:
    w = rng.standard_normal((n, 2))
    m = fft_bandpass(w, 0.08, f_hi, slope=2.0)
    m /= max(np.std(m), 1e-6)
    return m


def encode_mp3_loudnorm(stereo: np.ndarray, out_path: Path, bitrate: str = "128k", target_lufs: float = -16.0):
    peak = np.max(np.abs(stereo))
    if peak > 1e-6:
        stereo = stereo / peak * 0.85
    pcm = np.clip(np.rint(stereo * 32767.0), -32768, 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    try:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(pcm.tobytes())

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(wav_path),
            "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
            "-ar", str(SR),
            "-ac", "2",
            "-c:a", "libmp3lame",
            "-b:a", bitrate,
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    finally:
        if wav_path.exists():
            wav_path.unlink()


def synth_wind_low(rng):
    # Helmet boundary-layer sub-bass rumble (7.5s seamless loop)
    dur = 7.5 + 0.5
    n = int(dur * SR)
    raw = stereo_noise(n, rng, corr=0.65)
    sub = fft_bandpass(raw, 22.0, 145.0, slope=2.5)
    sub = fft_peak(sub, 58.0, 3.2, 6.0)
    sub = fft_peak(sub, 112.0, 4.0, 4.0)
    mid_body = fft_bandpass(stereo_noise(n, rng, corr=0.45), 110.0, 340.0, slope=2.0) * 0.35
    swell = 0.78 + 0.22 * np.tanh(slow_mod(n, rng, 0.9) * 0.65)
    sig = (sub + mid_body) * swell
    return make_seamless_loop(sig, 0.5)


def synth_wind_tear(rng):
    # 220 km/h high-velocity turbulent shear (7.5s seamless loop)
    dur = 7.5 + 0.45
    n = int(dur * SR)
    raw = stereo_noise(n, rng, corr=0.18)
    tear = fft_bandpass(raw, 340.0, 8800.0, slope=2.0)
    tear = fft_peak(tear, 1450.0, 1.8, 4.5)
    tear = fft_peak(tear, 3100.0, 2.4, 3.5)
    # Subtle whistling vortex edge
    whistle = fft_bandpass(stereo_noise(n, rng, corr=0.10), 1700.0, 2900.0, slope=4.0) * 0.25
    gust = 0.74 + 0.26 * np.tanh(slow_mod(n, rng, 2.6) * 0.85)
    sig = (tear + whistle) * gust
    return make_seamless_loop(sig, 0.45)


def synth_suit_flutter(rng):
    # Ripstop nylon cell membrane buzz & snap (6.0s seamless loop)
    dur = 6.0 + 0.4
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Quasi-periodic 28-36 Hz membrane oscillation with stereo phase jitter
    f_mod = 31.0 + 4.5 * slow_mod(n, rng, 1.4)
    phase = np.cumsum(2.0 * math.pi * f_mod / SR, axis=0)
    pulse = np.maximum(0.0, np.sin(phase)) ** 2.6
    # Crisp taut nylon snap carrier + lower cell drum resonance
    nylon_hi = fft_bandpass(stereo_noise(n, rng, corr=0.22), 950.0, 5600.0, slope=2.0)
    nylon_lo = fft_bandpass(stereo_noise(n, rng, corr=0.55), 140.0, 520.0, slope=2.5)
    sig = (nylon_hi * 0.85 + nylon_lo * 0.65) * (0.28 + 0.72 * pulse)
    # Add occasional sharp micro-crackle snaps
    snaps = (rng.random((n, 2)) < (45.0 / SR)).astype(np.float64)
    snap_env = fft_bandpass(snaps * rng.standard_normal((n, 2)), 1600.0, 7200.0, slope=1.8) * 14.0
    sig = sig + snap_env * 0.35
    return make_seamless_loop(sig, 0.4)


def synth_wall_whoosh(rng):
    # Close granite proximity broadband air-cushion rush (6.0s seamless loop)
    dur = 6.0 + 0.45
    n = int(dur * SR)
    raw = stereo_noise(n, rng, corr=0.15)
    rush = fft_bandpass(raw, 260.0, 6200.0, slope=1.8)
    rush = fft_peak(rush, 880.0, 1.5, 4.0)
    # Bake subtle rock-face comb coloration (4.8 ms & 8.1 ms early reflection)
    d1, d2 = int(0.0048 * SR), int(0.0081 * SR)
    comb = rush.copy()
    comb[d1:] += 0.32 * rush[:-d1]
    comb[d2:] -= 0.22 * rush[:-d2]
    texture = 0.82 + 0.18 * np.tanh(slow_mod(n, rng, 3.8) * 0.8)
    return make_seamless_loop(comb * texture, 0.45)


def synth_waterfall(rng):
    # Plunging Norwegian glacial cascade roar (8.0s seamless loop)
    dur = 8.0 + 0.5
    n = int(dur * SR)
    basin = fft_bandpass(stereo_noise(n, rng, corr=0.60), 45.0, 230.0, slope=2.2) * 1.15
    column = fft_bandpass(stereo_noise(n, rng, corr=0.35), 240.0, 1600.0, slope=1.8) * 0.85
    mist = fft_bandpass(stereo_noise(n, rng, corr=0.12), 2000.0, 11500.0, slope=1.8) * 0.55
    surge = 0.84 + 0.16 * np.tanh(slow_mod(n, rng, 0.75) * 0.75)
    sig = (basin + column + mist) * surge
    return make_seamless_loop(sig, 0.5)


def synth_rival_pass(rng):
    # Soren wingsuit aerodynamic wake flyby (3.2s one-shot)
    dur = 3.2
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    tc = 1.45
    dt = t - tc
    # Tight inverse-distance proximity envelope
    dist = np.sqrt(1.0 + (dt * 4.2) ** 2)
    env = (1.0 / (dist ** 1.75)) * np.minimum(1.0, t / 0.25) * np.minimum(1.0, (dur - t) / 0.45)
    # Pan left -> right as rival shoots past
    pan = 0.5 + 0.46 * np.tanh(dt * 3.0)
    pan_lr = np.stack([np.sqrt(1.0 - pan), np.sqrt(pan)], axis=-1)

    # Time-varying pitch-shifted whoosh via variable-speed resampling of filtered noise
    raw = fft_bandpass(stereo_noise(n, rng, corr=0.25), 220.0, 4800.0, slope=1.8)
    doppler_rate = 1.38 - 0.62 * (0.5 + 0.5 * np.tanh(dt * 3.6))
    idx = np.cumsum(doppler_rate)
    idx = np.clip(idx * (n - 1) / idx[-1], 0, n - 1)
    whoosh = np.stack([
        np.interp(idx, np.arange(n), raw[:, 0]),
        np.interp(idx, np.arange(n), raw[:, 1]),
    ], axis=-1)
    # Wake low-end thump + taut nylon whip right at CPA
    whip_env = np.exp(-((dt - 0.04) / 0.08) ** 2)
    whip = fft_bandpass(stereo_noise(n, rng, corr=0.5), 90.0, 620.0, slope=2.0) * whip_env[:, None] * 1.4
    return (whoosh * env[:, None] + whip) * pan_lr


def synth_canopy_snatch(rng):
    # Slider-up ram-air canopy deployment bark & inflation (2.8s one-shot)
    dur = 2.8
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros((n, 2), dtype=np.float64)

    # 1. Pilot chute bridle snatch snap (t=0.06..0.22s)
    e_bridle = np.exp(-((t - 0.11) / 0.045) ** 2)
    sig += fft_bandpass(stereo_noise(n, rng, 0.5), 800.0, 5200.0) * e_bridle[:, None] * 0.75

    # 2. Line stretch zip whistle (t=0.18..0.58s)
    e_zip = np.exp(-((t - 0.36) / 0.14) ** 2)
    zip_tone = np.sin(2.0 * math.pi * (420.0 * t + 950.0 * t * t))[:, None]
    sig += (fft_bandpass(stereo_noise(n, rng, 0.3), 1400.0, 7500.0) * 0.5 + zip_tone * 0.15) * e_zip[:, None]

    # 3. Explosive nylon canopy cell inflation bark (t=0.52..1.35s)
    e_bark = np.where(t > 0.50, np.exp(-(t - 0.50) * 3.8) * (1.0 - np.exp(-(t - 0.50) * 45.0)), 0.0)
    thump = fft_bandpass(stereo_noise(n, rng, 0.8), 42.0, 260.0, slope=2.5) * 2.2
    crack = fft_bandpass(stereo_noise(n, rng, 0.4), 600.0, 4200.0, slope=1.8) * 1.3
    # Add 2 secondary cell-fill pops at 0.72s and 0.96s
    pop2 = np.exp(-((t - 0.72) / 0.055) ** 2) + 0.65 * np.exp(-((t - 0.96) / 0.075) ** 2)
    sig += (thump + crack) * (e_bark + 0.55 * pop2)[:, None]

    # 4. Settling slider-down fabric flutter tail
    e_tail = np.where(t > 1.0, np.exp(-(t - 1.0) * 1.6) * (1.0 - np.exp(-(t - 1.0) * 8.0)), 0.0)
    sig += fft_bandpass(stereo_noise(n, rng, 0.25), 280.0, 2600.0) * e_tail[:, None] * 0.45
    return sig


def synth_canopy_fly(rng):
    # Peaceful post-deploy canopy whistle & gentle breeze (6.0s seamless loop)
    dur = 6.0 + 0.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    breeze = fft_bandpass(stereo_noise(n, rng, corr=0.25), 110.0, 1500.0, slope=2.0) * 0.75
    # Delicate rigging-line aeolian whistle
    mod = slow_mod(n, rng, 0.65)
    f1 = 880.0 + 28.0 * mod[:, 0]
    f2 = 1320.0 + 35.0 * mod[:, 1]
    ph1 = np.cumsum(2.0 * math.pi * f1 / SR)
    ph2 = np.cumsum(2.0 * math.pi * f2 / SR)
    whistle = np.stack([np.sin(ph1) + 0.35 * np.sin(ph2), 0.35 * np.sin(ph1) + np.sin(ph2)], axis=-1) * 0.045
    swell = 0.80 + 0.20 * np.tanh(slow_mod(n, rng, 0.55))
    return make_seamless_loop((breeze + whistle) * swell, 0.5)


def synth_hit_granite(rng):
    # Heavy solid granite impact + rock debris clatter + canyon slap echo (1.6s)
    dur = 1.6
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Visceral sub impact
    e_sub = np.exp(-t * 14.0) * (1.0 - np.exp(-t * 300.0))
    sub = (np.sin(2.0 * math.pi * (82.0 * np.exp(-t * 4.5) * t))[:, None] * 0.65
           + fft_bandpass(stereo_noise(n, rng, 0.85), 35.0, 240.0, slope=2.2) * 1.6) * e_sub[:, None]
    # Sharp rock crack transient
    e_crk = np.exp(-t * 36.0)
    crk = fft_bandpass(stereo_noise(n, rng, 0.4), 900.0, 6800.0, slope=1.8) * e_crk[:, None] * 1.4
    # Tumbling granite chips (18 discrete clicks decaying over 0.9s)
    debris = np.zeros((n, 2), dtype=np.float64)
    for k in range(22):
        t0 = 0.04 + rng.exponential(0.24)
        if t0 < dur - 0.15:
            amp = rng.uniform(0.12, 0.45) * math.exp(-t0 * 2.2)
            pan = rng.uniform(0.15, 0.85)
            idx0 = int(t0 * SR)
            L = min(int(0.035 * SR), n - idx0)
            tl = np.arange(L) / SR
            grain = rng.standard_normal(L) * np.exp(-tl * 110.0) * amp
            debris[idx0:idx0 + L, 0] += grain * (1.0 - pan)
            debris[idx0:idx0 + L, 1] += grain * pan
    debris = fft_bandpass(debris, 1100.0, 7200.0)
    dry = sub + crk + debris
    # Canyon wall slap-back reflections at 115ms & 240ms
    out = dry.copy()
    for d_sec, g_r in [(0.115, 0.34), (0.245, 0.18)]:
        d = int(d_sec * SR)
        echo = fft_bandpass(dry[:-d], 140.0, 2400.0) * g_r
        out[d:] += echo[:, ::-1]
    return out


def synth_hit_scree(rng):
    # Talus gravel impact + sliding loose stone cascade (1.8s)
    dur = 1.8
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    e_thud = np.exp(-t * 11.0) * (1.0 - np.exp(-t * 220.0))
    thud = fft_bandpass(stereo_noise(n, rng, 0.7), 45.0, 320.0, slope=2.0) * e_thud[:, None] * 1.4
    # Dense cascading scree gravel slide
    e_slide = np.where(t > 0.03, np.exp(-(t - 0.03) * 2.4) * (1.0 - np.exp(-(t - 0.03) * 35.0)), 0.0)
    gravel_raw = stereo_noise(n, rng, 0.15)
    grains = (rng.random((n, 2)) < (180.0 / SR)).astype(np.float64) * rng.standard_normal((n, 2))
    scree = fft_bandpass(gravel_raw * 0.65 + grains * 6.0, 750.0, 7800.0, slope=1.6) * e_slide[:, None]
    return thud + scree


def synth_scrape_suit(rng):
    # Ripstop nylon & helmet grazing granite ledge (1.4s)
    dur = 1.4
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    e_scr = np.exp(-((t - 0.28) / 0.26) ** 2) * (1.0 - np.exp(-t * 60.0))
    grit = fft_bandpass(stereo_noise(n, rng, 0.20), 900.0, 7200.0, slope=1.8)
    # Gritty modulation simulating rock asperities
    rasp = 0.55 + 0.45 * np.sin(2.0 * math.pi * 48.0 * t + 2.5 * slow_mod(n, rng, 6.0)[:, 0])
    scrape = grit * (e_scr * rasp)[:, None]
    # Hollow composite helmet knock at t=0.14s
    e_k = np.where(t > 0.12, np.exp(-(t - 0.12) * 26.0), 0.0)
    knock = (np.sin(2.0 * math.pi * 340.0 * t) + 0.5 * np.sin(2.0 * math.pi * 790.0 * t))[:, None] * e_k[:, None] * 0.45
    return scrape + knock


def update_manifest():
    m_path = ASSETS_DIR / "manifest.json"
    if not m_path.exists():
        return
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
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
    manifest["totalBytes"] = total_bytes
    manifest["files"] = files
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    t0 = time.time()
    specs = [
        ("wind_low.mp3", synth_wind_low, "128k", -16.0),
        ("wind_tear.mp3", synth_wind_tear, "128k", -16.0),
        ("suit_flutter.mp3", synth_suit_flutter, "128k", -16.0),
        ("wall_whoosh.mp3", synth_wall_whoosh, "128k", -16.0),
        ("waterfall.mp3", synth_waterfall, "128k", -16.0),
        ("rival_pass.mp3", synth_rival_pass, "160k", -15.0),
        ("canopy_snatch.mp3", synth_canopy_snatch, "160k", -14.0),
        ("canopy_fly.mp3", synth_canopy_fly, "128k", -17.0),
        ("hit_granite.mp3", synth_hit_granite, "160k", -14.0),
        ("hit_scree.mp3", synth_hit_scree, "160k", -14.0),
        ("scrape_suit.mp3", synth_scrape_suit, "160k", -15.0),
    ]
    total_b = 0
    for i, (fname, fn, br, lufs) in enumerate(specs):
        rng = np.random.default_rng(9001 + i * 131)
        stereo = fn(rng)
        out_p = AUDIO_DIR / fname
        encode_mp3_loudnorm(stereo, out_p, bitrate=br, target_lufs=lufs)
        sz = out_p.stat().st_size
        total_b += sz
        print(f"  [audio] {fname:18s} {sz/1024:6.1f} KB ({len(stereo)/SR:.2f}s @ 48 kHz, {br}, {lufs} LUFS)")

    update_manifest()
    print(f"[bake_audio] DONE 11 files ({total_b/1e6:.2f} MB) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
