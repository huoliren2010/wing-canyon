# Wing Canyon (风峡翼装) — Frozen Architecture & Multi-Agent Contract

## 1. Execution Rule (Strict Zero-Local-Work)
- All development, compilation, baking, testing, and git pushes execute **only on the assigned Colab Cloud VMs**.
- Local Mac does zero building and only opens the deployed HTTPS preview URL.
- Never stop the kept-alive `hot-gpu` L4 session.

## 2. Coordinate & Unit System
- SI units everywhere (`metres`, `kilograms`, `seconds`, `radians`, `newtons`).
- Right-handed Z-up (`+X` East/Right, `+Y` North/Down-canyon, `+Z` Up altitude above sea level `Z = 0`).
- Canonical canyon spline, terrain heightfield, granite arch bridge, waterfalls, and sea stacks live in `src/track_path.js`.

## 3. Parallel Branch & File Ownership
1. **`feat/render-shaders` (Claude Opus 5.5)**:
   - `src/shaders/common.wgsl`, `src/shaders/skin.wgsl`, `src/shaders/pilot.wgsl`, `src/shaders/world.wgsl`
   - `src/gpu/renderer.js`, `src/cull/see.js`
2. **`feat/optics-postfx` (Claude Sonnet 5.5)**:
   - `src/shaders/fx.wgsl`, `src/shaders/post.wgsl`
   - `src/gpu/post_pipeline.js`, `src/sim/fx_emitter.js`
3. **`feat/aero-xpbd-sim` (GPT-6.3-Astra / Codex)**:
   - `src/sim/aero.js`, `src/sim/feel.js`, `src/sim/skeleton.js`, `src/sim/membrane.js`, `src/sim/crash_xpbd.js`, `src/sim/flight_world.js`
   - `tests/sim.test.mjs`
4. **`feat/baker-audio-ui` (Gemini 4 Neon)**:
   - `pipeline/bake_all_gpu.py`, `pipeline/bake_audio.py`, `assets/*`
   - `src/audio/sound.js`, `src/ui/hud_telemetry.js`, `src/ui/clip_recorder.js`, `src/main.js`, `index.html`

5. **`feat/proximity-ghost` (Codex / GPT)**:
   - `src/game/proximity_ghost.js`
   - `tests/proximity_ghost.test.mjs`
6. **`feat/camera-director-input` (Codex / GPT)**:
   - `src/game/camera_director.js`, `src/ui/controls_input.js`
   - `tests/camera_director.test.mjs`
7. **`feat/pages-bundle-guard` (Codex / GPT)**:
   - `src/loader/asset_loader.js`, `scripts/verify_pages_ready.mjs`
   - `tests/asset_loader.test.mjs`
8. **`feat/headless-gpu-qa` (Codex / GPT)**:
   - `scripts/headless_render_qa.py`, `tests/contract_audit.mjs`

## 4. Mandatory Validation Before Branch Push
- WGSL owners MUST run `python3 scripts/validate_wgsl.py` on the Colab VM and achieve 0 Naga/WebGPU errors.
- Simulation owner MUST run `npm test` (`node --test tests/*.test.mjs`) on the Colab VM and achieve 100% pass.
- Baker owner MUST verify all generated `assets/*` stay under `< 35 MB` total and match `src/contracts.js`.


## 5. v2 Photorealism Overhaul (`wingrenderer-v2`) — 6-Layer Photogrammetry Contract
- **Zero Fake Procedural Textures**: All ground, cliff, boulder, bark, foliage, wood, steel, and sky textures come from real CC0 Poly Haven photogrammetry scans and 4K `.hdr` skies cached in `/content/ph_cache` on `hot-gpu`.
- **Asset Budget & Chunking**: Total `assets/` budget `< 95 MB` (target `55–82 MB`), every individual file `< 18 MB` (`V2_ASSET_BUDGET`).
- **6-Layer World Rendering (`@group(0)` frozen 0..10 + `@group(1)` `G1_WORLD_V2_BINDINGS` 0..6)**:
  1. **Base Corridor Terrain (`vsWorld` / `fsTerrain`)**: Dense `~2.5m` near-flight mesh (`14 floats = 56 B`), extended smoothly behind launch (`s = -180..4350m`) with zero boxy end-cap wall, real 2K Poly Haven scans (`cliff_side`, `rock_face_03`, `dry_ground_rocks`, `aerial_grass_rock`, `snow_02`), warm sunlit-wall bounce (`lift` / `calm`), clear first 120m air.
  2. **3D Photogrammetry Cliff Overhangs & Slabs (`vsCliffInst` / `fsCliff`)**: `1,400+` instanced 3D scanned cliffs (`coastal_cliff_01/02/04`, `namaqualand_cliff_01`, `rock_face_01/02`) lining both canyon walls, launch brow, and Kjerag arch abutments; unified Nordic gneiss/granite albedo calibration (`fsCliff` luminance-preserving geological strata + rust/lichen + ledge dust/snow) + `< 70m` triplanar `rock_face_03` micro-relief + halved close-wall motion blur (`1 - 0.62*close(P)`).
  3. **3D Scanned Boulders & Human-Scale Reference Props (`vsPropInst` / `fsRock` & `fsMisc`)**: `3,000+` scanned boulders (`boulder_01`, `coast_rocks_01/02`, `namaqualand_boulder_02`, `rock_moss_set_01`) + weathered timber/steel cantilever jump platform & whipping backlit orange windsock (`s = -4..18m`), cliff-cut Nordic mountain road & guardrails/chevrons (`s = 1380..2260m`), and red timber fjord boathouses & pier (`s = 3850..4080m`).
  4. **3D Scanned Nordic Pines, Firs & Alpine Shrubs (`vsTreeInst` -> `fsTreeZ` + `fsTree`)**: `7,500+` instanced scanned trees/shrubs (`pine_tree_01`, `fir_tree_01`, `pine_sapling_medium`, `shrub_01/02`) with motion-adaptive mip-compensated alpha cutout prepass (`fsTreeZ`), crown self-shadowing, backlit needle translucency, wind sway, and `VEL_TAG.SPRAY (0.97)` TAA foliage anti-sparkle.
  5. **3D Wind-Swept Alpine Grass Tufts (`vsGrassInst` / `fsLeaf`)**: `42,000+` instanced 3D grass tufts (`grass_medium_01`) with `>= 0.62 px` minimum anti-aliased blade width, traveling slope wind-gust waves, and wingsuit proximity air-wake flatten-down.
  6. **Shutter-Integrated Cross-Canyon Warning Cables (`vsWire` / `fsWire`)**: Sub-pixel anti-aliased steel cables with orange marker spheres stretched across high-mountain spans.
- **v2 Parallel Branch File Ownership**:
  9. **`feat/v2-photogrammetry-baker` (Claude Opus 5.5 on `hot-gpu`)**:
     - `pipeline/bake_v2_photoreal.py`, `assets/**`
  10. **`feat/v2-six-layer-renderer` (Claude Opus 5.5 on `wing-v2-cpu1`)**:
     - `src/shaders/common.wgsl`, `src/shaders/world.wgsl`, `src/shaders/pilot.wgsl`, `src/gpu/renderer.js`, `src/cull/see.js`
  11. **`feat/v2-optics-loader-main` (Claude Sonnet 5.5 on `wing-v2-cpu2`)**:
     - `src/shaders/fx.wgsl`, `src/shaders/post.wgsl`, `src/gpu/post_pipeline.js`, `src/sim/fx_emitter.js`, `src/loader/asset_loader.js`, `src/audio/sound.js`, `src/main.js`, `index.html`

## 6. v3 Low-Sun True Photographic Parity Overhaul
- **Parallel Branch Ownership**:
  12. **`feat/v3-world-pilot-shaders` (Claude Opus 5.5 on `wing-v3-cpu1`)**:
      - `src/shaders/common.wgsl`, `src/shaders/skin.wgsl`, `src/shaders/pilot.wgsl`, `src/shaders/world.wgsl`, `src/gpu/renderer.js`, `src/cull/see.js`
  13. **`feat/v3-optics-camera-fx` (Claude Sonnet 5.5 on `wing-v3-cpu2`)**:
      - `src/shaders/fx.wgsl`, `src/shaders/post.wgsl`, `src/gpu/post_pipeline.js`, `src/sim/fx_emitter.js`, `src/game/camera_director.js`, `tests/camera_director.test.mjs`, `src/loader/asset_loader.js`
  14. **`feat/v3-photoreal-baker` (Claude Opus 5.5 / L4 CUDA on `hot-gpu`)**:
      - `pipeline/bake_v3_photoreal.py`, `assets/**`
