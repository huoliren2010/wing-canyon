# Reference Benchmark Deconstruction: `low-sun` Five Photorealism Pillars

Reference site: `https://github.com/vishnu00027-a11y/low-sun` (zero-bundler native WebGPU + hand-written WGSL downhill longboard cinema experience; ~`213 KB` WGSL shaders + ~`80–95 MB` offline-baked photogrammetry & precomputed radiance/deformation assets).

`low-sun` achieves GoPro live-action realism not through a single post-processing filter, but by locking **five engineering layers** together with zero weak links. Any new photorealistic WebGPU project (wingsuit, downhill MTB, rally, kayak, ski, FPV) must implement all five layers.

---

## Pillar 1: Offline Scan & Precomputed Radiance / Deformation Assets ("Real Base")

Web 3D looks synthetic when geometry, cloth folds, and global illumination are approximated from scratch every frame. `low-sun` shifts heavy compute offline into compact binary buffers and texture channels:

1. **High-Density Hero Character + Precomputed Basis Buffers**:
   - Reference `low-sun` rider: `102,776` vertices, `64` bones (full 5-finger + twist bones), `939` mocap clip frames, `KP = 96` Pose-Space Deformation (PSD) corrective shapes, `KL = 36` Precomputed Radiance Transfer (PRT) self-shadow/SH lighting basis, and `KW = 24` wrinkle tensor field basis — evaluated in a WebGPU compute skinning pass (`csSkin` + `csNorm`), eliminating joint volume collapse and rigid plastic cloth.
   - `Wing Canyon v4` adaptation: `53,929`-vert / `105,088`-tri sculpted wingsuit athlete (`22` dual-quat bones + `480`-node XPBD wing-membrane cage), L4 CUDA 36-ray voxel-traced `prtBasis` (bent normal + AO), `wrinkleFrame` anisotropic tension wrinkles, 5-layer `1024×1024` woven ripstop/Cordura/3K-carbon/visor detail textures, and sleek low-profile climbing/flight boots.
2. **Real CC0 Photogrammetry Scans (Never Pure Procedural Noise Meshes)**:
   - Ground/cliff/boulder/bark/foliage layers built from real CC0 Poly Haven 2K/4K photogrammetry scans (`cliff_d/n_0..4`, `prop_d/n_0..5`, `tGround` 7-layer 2K array).
   - **Botanical Needle Atlases (`fol_a_0..4`, `fol_n_0..4`)**: Orthographic supersampled (`2048 → 1024`) CUDA rasterization of millions of actual 3D pine/fir needle & woody twig triangles with alpha-edge RGB dilation (`black_z = 0.0000` so mipmaps never bleed black halos) and hemisphere depth AO.
   - **Sun-Aligned 4K RGBM Sky HDRI + 6-Band Prefiltered GGX Environment Atlas (`512×768`)** + baked 6-direction dual-altitude **RGB9E5 Ambient Light Probes** along the corridor (`1,278` probes per track).

---

## Pillar 2: Cinema Real-Time Lighting, Shadows & Atmospheric Scattering

1. **3-Cascade Contact-Hardening Blocker-Search PCSS Shadows**:
   - Dedicated `shPilot` (`2048×1024` 12-tap rotated Poisson blocker search + variable solar penumbra `0.5°` disc), `shNear` (`2048²`, ~55 m fine cascade), and `shWide` (`2048²`, ~620 m corridor cascade) with exact light-space surface-slope plane compensation (`wcTilt`) to eliminate steep-cliff self-shadow acne.
   - Dithered alpha-tested tree shadow casters (`fsTreeShadow` using interleaved gradient noise + `wcAir()` 3D bough-gap carving).
2. **14-Capsule Analytic Soft Self- & Ground-Occlusion (`wcBarL` / `wcAmong` / `wcUnder`)**:
   - Evaluates exact solid-angle sky occlusion and directional key-light penumbra from 14 limb/torso/wing capsules onto the athlete's own wingsuit AND onto nearby launch decks/rock ledges (< 9 m).
3. **Directional Canyon Bounce & Warm/Cool Separation (`liftShade` / `wcLit`)**:
   - Shaded rock and foliage never collapse into flat grey-teal: sunward opposite walls bounce warm granite radiance (`rockTint`) into gorge shadows while upward normals receive cool cobalt sky irradiance (`upHem`).
4. **Crystal-Clear Near Air (0–130 m) + Sky-Matched Rayleigh Fog + Shadow-Mapped Volumetrics**:
   - Zero milky haze inside `0..130 m` so near cliffs, pine bark, and the athlete keep full micro-contrast.
   - Beyond `140 m`, extinction matches the elevated HDRI horizon radiance (`wcFog`), while quarter-res 14-step shadow-map raymarching (`fsVol`) carves real golden crepuscular sunbeams only inside the forward solar aureole.
5. **3-Scale Terrain & Botanical Micro-Detail**:
   - Macro triplanar photogrammetry + domain-warped geological gneiss strata folds + `< 28 m` `0.65 m` close-up micro-crumb grain + distant volumetric `wcScrub()` parallax pine crowns (`290..2800 m`) with cast ground shadows.

---

## Pillar 3: High-Rate Biomechanics & Alive Micro-Motion

1. **240 Hz Deterministic Sub-Stepped Physics**:
   - Continuous rigid-body / aerodynamic integration (`FlightSim` at 240 Hz) coupled to XPBD soft-body membrane inflation, speed-dependent billowing flutter, and multi-impact capsule ragdoll recovery with exact deterministic replay.
2. **Anticipation & Alive Rider/Pilot Micro-Trim (`Feel`)**:
   - Real athletes are never frozen mannequins: spring-damper head turn looking into the upcoming apex (`look`), climb horizon glance (`climbLook`), shoulder roll lead, dynamic-pressure elbow/knee flex, wall-proximity brace (< 3 m), and asymmetric turbulent air-pocket wingtip/knee micro-trim.

---

## Pillar 4: Real Action-Cam Framing & 7-Pass Cinema Post-FX Optics

1. **Intimate Wide-Angle GoPro Chase Framing & Cut-Free Camera Director**:
   - Tight `2.75–3.25 m` follow distance with `55°–61°` vertical FOV, bank-coupled lateral shoulder lead, proximity air-wake shake, G-load breathing, and cut-free transitions into helmet/telephoto/360° orbit views.
2. **Velocity-Tagged Halton TAA & 180°-Shutter Peripheral Motion Blur (`post.wgsl`)**:
   - Velocity target (`rgba16float`) encodes `(motionUV.xy, VEL_TAG, ambientShare)`.
   - `VEL_TAG.PILOT = 0.985` keeps the athlete razor-sharp at center frame (`jag` depth-gated silhouette AA + Jimenez 5-tap B-spline optical-center resampler + ringing-free clamped unsharp mask), while near-field catwalks, masts, pines, boulders, and grass rush past in peripheral 180°-shutter tile-maxima directional motion blur (`F.rush` boosted by wall proximity!).
   - `VEL_TAG.SPRAY = 0.97` protects sub-texel foliage/spray from TAA flicker.
3. **Physical Lens Imperfections & Film Color Science**:
   - Subtle barrel distortion (`kBar = 0.034`) + edge-only lateral chromatic aberration (> 0.12 px).
   - 49-tap / 64-tap depth-queried partial-sun occlusion driving asymmetric multi-ray diffraction star spikes (peaking at `4 * sunVis * (1 - sunVis)` when a cliff edge or arch half-eclipses the sun!), 6 front-element hex-bokeh dust specks, and 8 refractive dynamic condensation droplets.
   - Canyon-weighted log-luminance auto-exposure (`+0.36` stop gorge shade lift), low-mip surround backlit shadow fill, 3-zone film white balance, hue-preserving ACES tone mapping with HDR peak white recovery, exact IEC sRGB OETF, and luminance-weighted film grain.

---

## Pillar 5: Spatial Procedural & Sampled Foley Audio

- Multi-layer WebAudio synthesis + real foley stems (`11` MP3 stems + procedural graph): airspeed wind shear, AoA stall buffeting, cloth membrane flutter, low-AGL foliage whoosh shimmer, proximity granite wall reflection, staggered dual-tap canyon slapback echo, and G-load sub-bass.

---

## Multi-Agent Cloud Production Cadence (Reference Execution Blueprint)

To build a brand-new experience at this level without local machine load:
1. **Freeze Contracts First (`main`)**: Freeze `src/contracts.js` (`Frame` uniform offsets, bind-group layouts, binary vertex/instance strides, `VEL_TAG` constants) + analytic track/world SDF (`src/track_path.js`) + automated contract auditor (`tests/contract_audit.mjs`).
2. **Fan Out 4–5 Disjoint File-Owned Cloud Workers in Parallel**:
   - **Worker A (Colab L4 CUDA GPU)**: Photogrammetry & CUDA erosion/PRT/atlas offline baker (`pipeline/`, `assets/`).
   - **Worker B (Cloud CPU VM 1)**: Core world/character/shadow/gate WGSL shaders, O(1) visibility culler, & `Renderer` (`common.wgsl`, `world.wgsl`, `skin.wgsl`, `pilot.wgsl`, `renderer.js`, `see.js`).
   - **Worker C (Cloud CPU VM 2)**: Volumetrics/SSAO/particles, 7-pass cinema post-FX, chunked asset loader, spatial audio (`fx.wgsl`, `post.wgsl`, `post_pipeline.js`, `fx_emitter.js`, `asset_loader.js`, `sound.js`).
   - **Worker D (Cloud CPU VM 3)**: 240 Hz physics/XPBD simulation, biomechanics `Feel`, camera director, controls, gameplay/scoring/ghost replay, HUD (`src/sim/*`, `src/game/*`, `src/ui/*`, `src/main.js`).
   - **Worker E (Cloud CPU VM 3)**: Headless Vulkan/Lavapipe WGSL pipeline QA (`scripts/headless_render_qa.py`) + GitHub Pages zero-bundler static verifier (`scripts/verify_pages_ready.mjs`).
3. **L4 Chrome WebGPU 1080p Visual Loop**: Merge onto `hot-gpu`, run all 5 automated gates, capture 6–8 `1920×1080` frames across critical sun/horizon/arch/closeup angles, inspect every frame via `read_file`, fix any visual artifacts at the mathematical root, then push to `origin/main` (GitHub Pages).
