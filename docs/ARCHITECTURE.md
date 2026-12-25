# Wing Canyon (`风峡翼装`) v4.0 — Architecture, Contracts & Cloud Operations

- **Repository**: `https://github.com/huoliren2010/wing-canyon` (`main` branch deploys directly to GitHub Pages)
- **Live Preview URL**: `https://huoliren2010.github.io/wing-canyon/`
- **Baseline Release**: `v5.0` (Cycles OptiX-calibrated two-sided pine transmittance & canyon bounce, variance-preserving mip roughness `wcWiderRough`, crease-free half-sky `wcAmbientCubeEval` probe shading, anti-flicker exposure + `cut()` frame-0 snap, optical-density 3-layer film grain & linear-HDR halation, motion-decoupled 1st-person 3K carbon helmet visor + contact-line hysteresis/coalescence droplets, and 240 Hz stateless closed-form `flyClosedForm` waterfall spray; built atop `v4.0` CUDA hydraulic-eroded fjords, 240 km seamless infinite ocean & 3D depth-occluded carbon-titanium gates)
- **Stack**: Zero-bundler ES2022 modules + Native WebGPU + Hand-written WGSL + WebAudio + Offline PyTorch/CUDA L4 Asset Baker (`< 95 MiB` total `assets/`, `< 18 MB` max single file).

---

## 1. Cloud Execution Topology (Zero Local Dev Rule)

- **Local Mac**: Browser preview and `::orca-visual` inspection ONLY. Never clone full 95 MB assets or run heavy builds locally.
- **Cloud Control Jump Host**: `gcloud compute ssh auto-drama-bot-vm --zone=us-west1-b`
  - Colab CLI binary: `/opt/auto-drama-system/venv/bin/colab`
  - Always include `--public-api` fallback for transient Colab WebSocket drops:
    `timeout 30 $COLAB exec --timeout 20 -s <session> || timeout 30 $COLAB --public-api exec --timeout 20 -s <session>`
  - Launch multi-minute bakes or E2E captures via detached `subprocess.Popen(..., start_new_session=True)` logging to `/content/*.log` and wait with `schedule` timers (never shell `sleep` loops).
  - Note on `$COLAB download`: requires `{remote_path} {local_path}` and wraps output in JSON `{"content": "...", "format": "base64"|"text"}` — always unwrap JSON when `raw[:1] == b"{"`.
  - **Colab T4 (`1.32 CU/hr`) 60 FPS Hardware Chrome WebGPU Recipe (`LL-015` / `LL-018`)**: Run turnkey `python3 scripts/setup_colab_xorg_webgpu.py` (registers `/usr/lib64-nvidia` in `ldconfig`, installs `xserver-xorg-core`, `xserver-xorg-video-dummy`, and `fonts-noto-cjk`, launches `Xorg :99` PRIME Render Offload with `libGLX_nvidia.so.0` ICD, and verifies `vendor: 'nvidia'`).
  - **Headless Blender 4.2+ Cycles OptiX/CUDA Truth Calibrator**: Run `blender -b -P scripts/cycles_truth_calib.py -- --out-dir /content/_wc_cycles_truth --sun-dir 0.34,0.90,0.27 --samples 96` to produce linear EXR multi-bounce irradiance & backlit-foliage calibration JSON.
- **Lightweight Doc/Config Updates (When No GPU Session Is Active)**:
  - `gh` CLI is authenticated as `huoliren2010` (`repo` scope); pure Markdown/script updates can be committed atomically via `gh api` Git Data trees without cloning 95 MB of binary assets locally.

---

## 2. Frozen Engine Contracts (`src/contracts.js` & `src/track_path.js`)

**NEVER modify `src/contracts.js` or `src/track_path.js` without updating `tests/contract_audit.mjs` and re-verifying every shader & test.**

1. **`Frame` Uniform Buffer (`FRAME_FLOATS = 512`, `2048 B`, `@group(0) @binding(0)`)**:
   - `0..95`: `vp`, `vpNoJitter`, `vpPrev`, `sunNearVP`, `sunWideVP`, `sunPilotVP` (`6 × mat4x4f`)
   - `96..143`: `pilotMat`, `pilotMatPrev`, `rivalMat` (`3 × mat4x4f`)
   - `144..203`: `camPos` (`.w = exposureGain`), `camPosPrev` (`.w = dt`), `camRight` (`.w = pixelWorldSizeAt1m`), `camUp` (`.w = drsScale`), `camFwd` (`.w = tanHalfFovY`), `sunDir` (`.w = sunDiscVisibleFrac`), `sunE` (`.w = crashSoilAmount`), `res`, `time` (`tSec, dt, shutterScale, frameIndex`), `jitterEx` (`toneMapWhite, bloomMix, jitterX_px, jitterY_px`), `rush` (`edgeBlurBoost, innerRad, outerRad, globalSpeedBlur`), `weather` (`cloudBaseZ, cloudTopZ, cloudDensity, lensWetness`), `flight`, `whoDebug`, `shadowP`
   - `204..299`: `probesPilot[12]`, `probesRival[12]` (6-dir dual-height RGB9E5 ambient cubes)
   - `300..307`: `keyLight[2]`
   - `308..419`: `capsules[28]` (`14` capsules × `2 vec4f` for `wcAmong`/`wcUnder` analytic soft occlusion)
   - `420..451`: `lensDrops[8]`
   - `452..475`: `waterfalls[4]`, `archInfo`, `rivalVel`
   - `476..511`: `reserved[9]`:
     - `reserved[0]` = `(zNear=0.08, zFar=16000, reverseZ=1, skyRGBMRange=16)`
     - `reserved[1]` = `(pilotFarSunVis, rivalFarSunVis, seaGustBoost, birdCount)`
     - `reserved[2]` = `(dayMix, giLift, exposureGain, presetActiveFlag)`
     - `reserved[3]` = `(exposureCutFlag, isHelmetCamFlag, airspeedNorm, camRollRad)`
2. **Depth & Velocity Conventions**:
   - Main camera is **REVERSE-Z** (`depth32float` clears to `0.0`, compare `greater`, `1.0 = zNear 0.08 m`, `0.0 = sky / >= 16000 m`). Shadow maps (`shPilot`, `shNear`, `shWide`) are standard-Z ortho (`less`, `1 = lit`).
   - Velocity target (`rgba16float`): `xy` = UV motion (`currUV - prevUV`, y-down), `z` = `VEL_TAG` (`PILOT = 0.985`, `SPRAY = 0.97`, terrain/props `<= 0.94`), `w` = ambient share for SSAO modulation.
3. **Rig & Snapshot Serialization (`src/sim/flight_world.js`, `src/sim/feel.js`)**:
   - `PILOT_BONES = 22` (`176` dual-quat floats), `14` capsules (`112` floats), `480`-node XPBD wing-membrane cage.
   - `Feel` (`src/sim/feel.js`) MUST strictly keep its 4 snapshot-serialized springs `['look', 'shoulder', 'flex', 'brace']` so deterministic snapshot/replay in `tests/sim.test.mjs` stays exact to floating-point bit parity.

---

## 3. Repository Module Map

| Layer | Files | Responsibility |
| :--- | :--- | :--- |
| **Contracts & Track** | `src/contracts.js`, `src/track_path.js`, `contracts/SPEC.md` | Frozen uniform layout, bind groups, asset budgets (`< 95 MiB`), deterministic Lysefjord (`fjord`) & Trollveggen (`storm`) spine/SDF/arch/waterfalls/sea-stacks |
| **Offline CUDA Baker** | `pipeline/bake_v3_photoreal.py`, `pipeline/bake_v2_photoreal.py`, `pipeline/bake_audio.py` | L4 PyTorch/CUDA 6-stage asset pipeline: `512×512` 48-iter hydraulic+thermal erosion, 201,937-vert worlds, 37 prototypes (`ridge_catwalk`, `wind_mast`, `nordic_cairn`, gnarled pines, 15k-tri cliffs), ~50k instances/run (>=9.5 m trajectory clearance), 1,278 RGB9E5 probes, 53,929-vert pilot + 36-ray CUDA PRT |
| **Core WebGPU Shaders** | `src/shaders/common.wgsl`, `src/shaders/world.wgsl`, `src/shaders/skin.wgsl`, `src/shaders/pilot.wgsl` | 3-cascade PCSS, 14-capsule occlusion, Rayleigh cobalt sky (`wcSkyDecode` sun-pillar desat), 6-layer photogrammetry world, `wcDistantOcean` 240 km seamless sea horizon, 3-sheet 3D waterfalls, `vsGate/fsGate` hardware depth-occluded 3D carbon gates & thermal ribbons, dual-quat/XPBD compute skinning & G2 woven/PRT pilot |
| **Optics & Post-FX** | `src/shaders/fx.wgsl`, `src/shaders/post.wgsl`, `src/gpu/post_pipeline.js`, `src/sim/fx_emitter.js` | Quarter-res shadow-mapped crepuscular volumetrics, half-res horizon SSAO, velocity-stretched FBM wisps/spray, Halton TAA, 180°-shutter tile motion blur (`F.rush`), partial-sun diffraction spikes, hex dust, droplets, surround backlit fill & ACES film grading |
| **Renderer & Culling** | `src/gpu/renderer.js`, `src/cull/see.js`, `src/loader/asset_loader.js` | O(1) sparse-table `s`-bin frustum/LOD instanced culling, shadow/HDR/gateOpaque/gateTrans/sea/sky passes, chunked `wingrenderer-v2` asset streaming & run-switch caching |
| **Physics & Gameplay** | `src/sim/flight_world.js`, `src/sim/aero.js`, `src/sim/xpbd.js`, `src/sim/cloth.js`, `src/sim/skeleton.js`, `src/sim/feel.js`, `src/game/camera_director.js`, `src/game/sky_challenges.js`, `src/game/proximity_score.js`, `src/game/ghost_replay.js` | 240 Hz wingsuit aerodynamics + canopy deployment + ragdoll, alive head-look/micro-trim, GoPro `CinemaDirector`, 4 modes (`rings`, `race`, `explore`, `zen`), `packGpuGates()` 3D gate packer, Thermal Free-Flight (`KeyT` / `KeyE`), 15 Hz centimeter-accurate ghost replay |
| **UI, Audio & Entry** | `index.html`, `src/main.js`, `src/ui/hud_telemetry.js`, `src/ui/controls_input.js`, `src/ui/clip_recorder.js`, `src/audio/sound.js` | 360° mouse-drag/wheel free-look (`KeyX` hover mode, `KeyQ` recenter), `Esc`/`KeyH` pause/settings/guide modal (3 lighting presets + brightness slider), auto-breathing cinema HUD (`2.8s` idle fade + `KeyU` clean cinema mode), WebM clip recorder, dual-tap gorge slapback foley |

---

## 4. Mandatory 5 Automated QA Gates & 6-Shot 1080p WebGPU Audit

Every code or asset change MUST pass all 5 automated commands with `0` errors and `0` warnings before visual capture:

```bash
python3 scripts/validate_wgsl.py
python3 scripts/headless_render_qa.py --strict
node --test tests/*.test.mjs
AUDIT_NO_GIT=1 AUDIT_STRICT=1 node --test tests/contract_audit.mjs
node scripts/verify_pages_ready.mjs
```

Followed by `xvfb-run -a -s "-screen 0 1920x1080x24"` Chrome WebGPU (`--enable-unsafe-webgpu --use-angle=vulkan`) 6-vista capture using `main.js` deterministic QA query parameters:
- `?off=1&autostart=1&s=455&mode=rings&light=day&noopen=1&hud=idle` — Gorge walls, cobalt sky, 3D gate occluded by wing
- `?off=1&autostart=1&s=102&mode=rings&light=day&noopen=1&hud=clean` — Upper ridge speed-rush props & eroded alpine peaks
- `?off=1&autostart=1&s=1770&mode=rings&light=day&noopen=1&hud=idle` (+ mouse drag/wheel) — Kjerag Natural Arch underside & gnarled dark-bark pines
- `?off=1&autostart=1&s=2150&mode=explore&light=day&yaw=-0.38&pitch=-0.06&noopen=1&hud=idle` — Eroded coastal fjords, 240 km seamless infinite ocean horizon & 3D thermal ribbons
- `?off=1&autostart=1&s=975&mode=race&light=day&yaw=-0.16&noopen=1&hud=clean` — 200 m 3-sheet 3D waterfall & rival Soren in gorge
- `?off=1&autostart=1&s=620&mode=zen&light=day&yaw=0.72&pitch=0.14&noopen=1&hud=clean` (`zoom=0.64`) — Close-up 3K carbon helmet, Cordura/ripstop suit & streamlined flight boots
