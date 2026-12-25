# Reference Benchmark 2: `rallybench` & `rallybench-film` (`Trollvei 84` Cycles-to-WebGPU Blueprint)

- **Tweet / Source**: Shared via `https://x.com/Jackmudr/status/2136013329353371744`
- **Live Playable Demo**: `https://rallybenchbymatthewabides.xyz/` (`/?film=150` renders exact film reference frame 150 in real-time WebGPU; `/?auto=1` AI drive)
- **WebGPU Engine Repo**: `https://github.com/matthewthedude/rallybench` (~11k lines TypeScript + WGSL, zero game engine, 60 FPS on Apple M4 Pro)
- **Offline Blender 5.2 / Cycles Ground-Truth Film Repo**: `https://github.com/matthewthedude/rallybench-film` (~100 Python procedural asset/scene/cloth/physics/grade scripts, `1.6 MB` code + 460-line C `0.22 mm` free-surface raindrop solver `rain_sim.c`)

While `low-sun` gave us the runtime 5-pillar GoPro WebGPU template, `rallybench` open-sources the **complete offline Blender Cycles → real-time WebGPU distillation pipeline and 20 mathematical design documents**. It adds **8 major techniques** to our `webgpu-cinema-engine` arsenal:

---

## 1. "Film-First" Cycles Path-Traced Ground-Truth Fitting (`/?film=N` & `reference.py`)

- **Core Paradigm Shift**: Never tune real-time WebGPU materials/lighting blindly by eye alone. First build the scene procedurally in Blender Python (using CC0 Poly Haven scans) and render sparse **5-second/frame Cycles path-traced reference frames** on cloud GPUs (`reference.py`).
- Expose deterministic frame hooks (`/?film=150`, `test/road.html`, `test/light.html`, `in_compare.py`) that lock camera, sun, and pose to the exact Cycles frame and measure **linear HDR numerical error** before tone mapping (e.g., `< 11%` mean irradiance error across `127,000` test plates; `< 0.15 stop` exposure delta vs offline film grade).
- **Application**: In future WebGPU projects (or `Wing Canyon v5`), run headless Blender Cycles on Colab L4 to render 6–10 golden path-traced truth frames, then fit real-time WGSL parameters against linear EXR truth automatically.

---

## 2. Two-Layer Motion-Decoupled Frame Graph (Cockpit / Helmet Visor vs World + Occluder Hull)

When rendering first-person cockpit, helmet-visor, or close vehicle frames where the near hull is stationary relative to the lens while the exterior world rushes past:
1. **Occluder Hull Pre-Pass**: Draw a cheap depth-only interior hull first so the ~40–60% of screen pixels blocked by the cockpit/helmet shell are never shaded in the expensive world pass.
2. **World Layer**: Render exterior world in HDR with its own **World TAA** (upscaling) and **180°-shutter World Motion Blur**.
3. **Foreground Cabin / Helmet Layer**: Render full-resolution cockpit/visor/hands *over* the already motion-blurred world layer, then run **Final TAA** + **Film Post**. Transparent visor/windshield glass refracts the already motion-blurred world buffer through simulated water drops!

---

## 3. 24-Lobe Smooth Cosine-Squared Precomputed Light Transport + 2-Face/Frame Live `128²` EnvCube

- **The 24 Partition-of-Unity Lobes** (8 azimuths `45°·j` × 3 elevation bands `−25°, +8°, +45°`):
  - `A_j(Δaz) = cos²(π/2 · min(|Δaz| / 45°, 1))`
  - Neighboring elevation bands split via `cos²(π t / 2)` and `sin²(π t / 2)` so **`Σ_{i=0..23} b_i(ω) == 1.0` everywhere on the sphere** with zero ringing (unlike low-order SH which can ring/undershoot!).
- **Offline Cycles Bake**: Bake how much multi-bounce radiance reaches each interior/character texel when lobe `i` shines with unit radiance (`T_i(x)`).
- **Real-Time Update**: Update **2 faces per frame** of a `128²` live `envcube` around the player/vehicle using ultra-cheap LODs, integrate the 24 lobe colors `L_i`, and evaluate `light = Σ T_i · L_i`.
- **Result**: Live reflections on visor/paint/droplets AND path-traced soft interior shadows that flicker naturally as trees, arches, or cliff walls rush past!

---

## 4. Weighted Least-Squares 3D `rgb9e5ufloat` Ambient Light Volume & `ambient_eval` Half-Sky Formula

- **Single-Binding 3D Texture**: Pack all 6 `±X ±Y ±Z` ambient cube directions across `(s, d, 6 × (7 + 1))` slices into **one `rgb9e5ufloat` 3D texture** (clamped per-face slice ranges prevent cross-face bleeding; spare slice stores 12.5 cm/texel ground sky-light).
- **Anti-Double-Darkening Fit (`grid.py`)**: Weight the 24M Cycles path-traced volume samples by `(free_air_fraction)²` and fit via weighted least squares to hardware trilinear interpolation, so the 3D grid captures *inter-canopy open-air light*, while each plant vertex stores its own Cycles-baked `own_sky_visibility` (`byte 10`). Product matches Cycles within `20%` across `110,000` leaf checks.
- **Crease-Free `ambient_eval(cube, n)`**: Weight front face by `n(n+1)/2` and back face by `n(n-1)/2` (exact for a half-open sky), blending smoothly into `0.4 * n²` in strongly one-sided light (avoids the visible normal crease of `max(n,0)²` and cuts dark-side error from `61%` down to `27%`!).

---

## 5. 494k Full-Geometry Vegetation: 5 LODs + `2048²` Impostors + Area-Preserving `thin/d` Thinning

- **Zero Alpha-Hole Near Cards**: Every near leaf, needle spray, and blade is real triangle geometry with vertex color; **never flip or bend two-sided leaf normals toward the camera** (flipping makes wet specular gloss `2.6×` too bright!). Use `w = clamp(0.5 + 2.5 * dot(N, V), 0, 1)` to blend front/back ambient irradiance `E(±N)` and transmittance `(1.45, 1.38, 0.80)`.
- **5-Level Geometry LODs → `2048²` AVIF Impostors → Stochastic Distance Thinning**:
  - Small plants/stones: 5 triangle LODs (`6 / 13 / 28 / 55 m`, down to `1–24` tris, scaled by `tan(halfFov) / tan(33°)` for telephoto cameras).
  - Trees/boulders: 3 geometry LODs → Cycles-baked `2048²` impostors (discard `alpha < blueNoise` under TAA for exact coverage).
  - Beyond `thin` distance: keep only fraction `thin / d` of instances and scale survivors by `1.07 * sqrt(d / thin)` to preserve screen coverage at fraction of vertex cost.
- **2-Layer Vertex-Blended Bark/Rock (`byte 11`)**: Low 3 bits = primary texture layer, high 5 bits = secondary layer weight (mossy boulders, blackened birch bases without extra draw calls).

---

## 6. Variance-Preserving Mip Prefiltering (`keep()` / `cov()`) & Millimetre Water-Level Puddles

- **Height-Field Submergence Material**: Model stones, binder/soil, moss, and water as **heights in millimetres** above stone tops; puddles are simply the zero-crossing of `(water_level - ground_height)`, so water fills cracks first and leaves individual wet pebbles poking out along puddle shorelines, shaded with a half-res blurred planar reflection (`mirror` pass).
- **Anti-Sparkle Analytical Prefiltering**: Fit `keep(pixelFootprint)` = remaining noise variance after mip averaging; widen `smoothstep` thresholds by lost variance (`cov()`) and convert unresolved sub-pixel normal slopes directly into GGX roughness!

---

## 7. Stateless Closed-Form 240 Hz Particle FX (`fly(t - t_birth)`)

- **Zero Frame-to-Frame Stateful Particle Integration**: Emit droplets, spray sheets, debris, and steam packets on fixed `1/240 s` ticks of simulation time `state.t` (PRNG seeded solely by tick index). Compute current position AND previous-shutter position in WGSL via closed-form ballistic+drag `fly(t - t_birth)`.
- **Benefits**: Frame-rate independent (30 FPS and 144 FPS show identical spray), zero buffer ping-pong drift, and **scrubbing/reversing replay time works instantaneously with zero jerk**!

---

## 8. Contact-Line Hysteresis Rain Simulation & 0.94 ms Film Print Post-FX

- **Calibrated Windshield / Visor Rain (`src/rain/`)**: Droplet pinning threshold, `5–20 cm/s` creep speed, coalescence, bead trails, and wiper clearing calibrated against a `0.22 mm` free-surface C solver (`rain_sim.c`); pre-warmed by 9 seconds on `reset()` so frame 0 starts realistically wet.
- **Camera-Relative Coordinates (`rel = world - camera`)**: All shader world math runs in camera-relative coordinates to prevent `fp32` sub-millimetre jitter beyond `1–4 km`.
- **Negative + Print Film Grade (`0.94 ms @ 1080p` on M4 Pro)**: Separates optical glare/halation (`flare.wgsl` + `light.wgsl` exposure meter immune to `>2 Hz` tree-shadow flicker within `0.05 stop`) from a baked **3D film print density LUT** (`film.pack`, `2.95 MB`) + density-domain film grain + `film.cut()` instant exposure snap on camera cuts.
