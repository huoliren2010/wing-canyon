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
