// FROZEN DAY-1 DATA CONTRACTS — Do NOT alter existing field offsets or binding indices without Coordinator approval.

export const FRAME_FLOATS = 512; // 2048 bytes = 128 x vec4f (@group(0) @binding(0) var<uniform> F: Frame)

// Float32 offsets inside F: Frame uniform buffer
export const F_OFF = Object.freeze({
  vp: 0,             // mat4x4f (16) - jittered view-projection
  vpNoJitter: 16,    // mat4x4f (16) - unjittered view-projection
  vpPrev: 32,        // mat4x4f (16) - previous frame unjittered view-projection
  sunNearVP: 48,     // mat4x4f (16) - 90m fine cascade ortho
  sunWideVP: 64,     // mat4x4f (16) - 950m wide canyon ortho
  sunPilotVP: 80,    // mat4x4f (16) - 10m dual/pilot PCSS shadow ortho
  pilotMat: 96,      // mat4x4f (16) - pilot local -> world
  pilotMatPrev: 112, // mat4x4f (16) - previous pilot local -> world
  rivalMat: 128,     // mat4x4f (16) - rival Soren local -> world
  camPos: 144,       // vec4f: xyz, w = exposureGain
  camPosPrev: 148,   // vec4f: xyz, w = dt
  camRight: 152,     // vec4f: xyz, w = pixelWorldSizeAt1m
  camUp: 156,        // vec4f: xyz, w = drsScale (renderWidth / displayWidth)
  camFwd: 160,       // vec4f: xyz, w = tanHalfFovY
  sunDir: 164,       // vec4f: xyz (unit toward sun), w = sunDiscVisibleFrac
  sunE: 168,         // vec4f: rgb irradiance, w = crashSoilAmount (0..1)
  res: 172,          // vec4f: rw, rh, 1/rw, 1/rh
  time: 176,         // vec4f: tSec, dt, shutterScale, frameIndex
  jitterEx: 180,     // vec4f: toneMapWhite, bloomMix, jitterX_px, jitterY_px
  rush: 184,         // vec4f: edgeBlurBoost, innerRad, outerRad, globalSpeedBlur
  weather: 188,      // vec4f: cloudBaseZ, cloudTopZ, cloudDensity, lensWetness (0..1)
  flight: 192,       // vec4f: airspeedMps, aoaRad, gLoad, membraneInflation (0..1)
  whoDebug: 196,     // vec4f: debugMode, isRivalPass, canopyDeployFrac (0..1), wallProxMeters
  shadowP: 200,      // vec4f: nearBias, wideBias, pilotSoftness, sharpenStrength
  probesPilot: 204,  // array<vec4f, 12> (48 floats): 6-dir low [+X,-X,+Y,-Y,+Z,-Z] + 6-dir high; [0].w=zLow, [1].w=invDz, [3].w=meanLuma
  probesRival: 252,  // array<vec4f, 12> (48 floats): same for rival Soren
  keyLight: 300,     // array<vec4f, 2>  (8 floats) : [0] pilot dominant soft-light dir xyz & weight w, [1] rival
  capsules: 308,     // array<vec4f, 28> (112 floats): 14 rounded capsules for pilot ([2*i]=a.xyz,radius; [2*i+1]=b.xyz,lenSq)
  lensDrops: 420,    // array<vec4f, 8>  (32 floats): dynamic lens condensation droplets [uvX, uvY, radius, streak]
  waterfalls: 452,   // array<vec4f, 4>  (16 floats): [0..1] wf0 topXYZ+rad, botXYZ+flow; [2..3] wf1
  archInfo: 468,     // vec4f: archCenterX, archCenterY, archCrownZ, archSpanHalfU
  rivalVel: 472,     // vec4f: rivalPosDeltaXYZ, rivalAirspeed
  reserved: 476      // array<vec4f, 9>  (36 floats -> total 512)
});

// @group(0) Global Scene BindGroup Layout slots (shared by WORLD, PILOT, FX)
export const G0_BINDINGS = Object.freeze({
  frameUniform: 0,    // uniform buffer (2048 B)
  samplerLinear: 1,   // clamp linear sampler
  samplerRepeat: 2,   // repeat trilinear/anisotropic sampler
  samplerShadow: 3,   // comparison sampler (less)
  skyTex: 4,          // texture_2d<f32> equirectangular HDR/RGBM sky
  shPilotTex: 5,      // texture_depth_2d (pilot 2048x1024 PCSS shadow)
  shNearTex: 6,       // texture_depth_2d (near 2048x2048 cascade)
  shWideTex: 7,       // texture_depth_2d (wide 2048x2048 cascade)
  groundAlbArr: 8,    // texture_2d_array<f32> layers: 0 granite, 1 cracked_rock, 2 scree, 3 tundra_moss, 4 snow, 5 suit_ripstop
  groundNrmArr: 9,    // texture_2d_array<f32> layers: 0..5 normals, 6 ocean_waves_slope_h
  blueNoiseTex: 10    // texture_2d<f32> 64x64 spatiotemporal blue noise
});

// Velocity render-target encoding (@location(1) vel: vec4f in rgba16float)
// vel.xy = screen UV motion (currUV - prevUV)
// vel.z  = object tag: 0.985 = Pilot/Canopy (kept sharp in motion blur!), 0.970 = Foliage/Spray, 1.0 = World rock/sea
// vel.w  = ambient share (0..1) for SSAO modulation
export const VEL_TAG = Object.freeze({
  PILOT: 0.985,
  SPRAY: 0.970,
  WORLD: 1.000
});

// Pilot 22-bone canonical hierarchy order
export const PILOT_BONES = Object.freeze([
  'root', 'pelvis', 'spine_01', 'spine_02', 'chest', 'neck', 'head',
  'clavicle_l', 'upperarm_l', 'forearm_l', 'hand_l',
  'clavicle_r', 'upperarm_r', 'forearm_r', 'hand_r',
  'thigh_l', 'shin_l', 'foot_l',
  'thigh_r', 'shin_r', 'foot_r',
  'canopy_riser'
]);

// Pilot part IDs (stored in rest[i].w)
export const PILOT_PARTS = Object.freeze({
  SUIT_BODY: 0,
  ARM_WING: 1,
  LEG_WING: 2,
  HELMET_SHELL: 3,
  HELMET_VISOR: 4,
  GLOVES_BOOTS: 5,
  HARNESS_PACK: 6,
  CANOPY_SAIL: 7
});


// ============================================================================
// FROZEN V2 PHOTOGRAMMETRY 6-LAYER ENVIRONMENT & CHUNKED ASSET CONTRACTS
// ============================================================================

export const V2_LAYOUT_VERSION = 'wingrenderer-v2';

// @group(1) Photogrammetry 6-Layer World BindGroup Layout slots (used by world.wgsl in v2; @group(0) 0..10 stays frozen)
export const G1_WORLD_V2_BINDINGS = Object.freeze({
  envPrefilteredTex: 0, // texture_2d<f32> 6-roughness-level prefiltered HDRI atlas (RGBM16, 512x768 = 6 vertical bands of 512x128)
  cliffAlbArr: 1,       // texture_2d_array<f32> 2048x2048 rgba8unorm-srgb real Poly Haven scanned cliff diffuse layers
  cliffNrmArr: 2,       // texture_2d_array<f32> 2048x2048 rgba8unorm real scanned cliff normal.xy + rough.z + ao.w
  propAlbArr: 3,        // texture_2d_array<f32> 1024x1024 rgba8unorm-srgb real scanned boulders + wood + steel + bark diffuse
  propNrmArr: 4,        // texture_2d_array<f32> 1024x1024 rgba8unorm real scanned boulders + wood + steel + bark normal.xy + rough.z + ao.w
  foliageAlbArr: 5,     // texture_2d_array<f32> 1024x1024 rgba8unorm-srgb real scanned pine/fir/shrub/grass diffuse + alpha cutout (.a)
  foliageNrmArr: 6      // texture_2d_array<f32> 1024x1024 rgba8unorm real scanned pine/fir/shrub/grass normal.xy + ao.z + leafMask.w
});

export const V2_ASSET_BUDGET = Object.freeze({
  maxTotalBytes: 95 * 1024 * 1024,     // 95 MB ceiling across assets/ (target 55-82 MB real photogrammetry pack)
  maxSingleFileBytes: 18 * 1024 * 1024 // <18 MB per individual .bin chunk or texture file for GitHub & Pages CDN
});

// Prototype vertex a.z kindCode dispatch for v2 6-layer shaders
export const V2_PROTO_KIND = Object.freeze({
  CLIFF: 0.0,     // 3D photogrammetry cliff slabs/overhangs -> fsCliff (a.w = cliffAlbArr layer)
  BOULDER: 1.0,   // 3D photogrammetry boulders/talus/rocks -> fsRock (a.w = propAlbArr layer)
  WOOD: 2.0,      // Weathered timber platform/boathouse/posts -> fsMisc (a.w = propAlbArr wood layer)
  STEEL: 2.5,     // Rusty/galvanized steel beams/guardrails/pylons -> fsMisc (a.w = propAlbArr metal layer)
  PAINTED: 3.0,   // Nordic red boathouse siding / yellow chevron warning signs / orange marker spheres -> fsMisc (a.w = subtype)
  GRASS: 6.0,     // 3D wind-bent alpine grass tufts -> vsGrassInst + fsLeaf (a.x = heightFrac 0..1, a.y = bladeRand, a.w = signedHalfWidthM)
  WINDSOCK: 9.3,  // Animated backlit windsock / banner fabric -> vsPropInst wave + fsMisc translucency (a.x = 0..1 along sock)
  FOLIAGE: 10.0,  // Real scanned 3D pine/fir/shrub alpha cards -> fsTreeZ cutout prepass + fsTree (a.w = foliageAlbArr layer)
  BARK: 20.0      // Real scanned 3D tree trunks & limbs -> fsTree opaque bark path (a.w = propAlbArr bark layer)
});

// Byte & float32 strides for v2 binary buffers
export const V2_STRIDES = Object.freeze({
  TERRAIN_VERT_FLOATS: 14, // 56 B: p(3), n(3), matUV(4), lightVis(4)
  PROTO_VERT_FLOATS: 10,   // 40 B: p(3), n(3), a(u, v, kindCode, layerOrHalfWidth)(4)
  INST_FLOATS: 12,         // 48 B: iPosScale(worldX,worldY,worldZ,scale)(4), iRotSeed(yawRad,pitchRad,rollRad,seed01)(4), iLight(irradR,irradG,irradB,farSunVis)(4)
  WIRE_VERT_FLOATS: 10     // 40 B: p(3), tangent(3), a(uAlong, sagFrac, kind, signedRadiusM)(4)
});


// ============================================================================
// V3 LOW-SUN PARITY: WOVEN GARMENT/EQUIPMENT DETAIL, WRINKLE TENSOR & PRT
// ============================================================================
export const G2_PILOT_V3_BINDINGS = Object.freeze({
  envPrefilteredTex: 0, // texture_2d<f32> 6-roughness-level prefiltered HDRI atlas (RGBM16, 512x768)
  suitArtAlbArr: 1,     // texture_2d_array<f32> 1024x1024 rgba8unorm-srgb: 0 ripstop_wing, 1 cordura_rig, 2 carbon_twill, 3 leather_glove_boot, 4 chest_wing_emblem
  suitArtNrmArr: 2      // texture_2d_array<f32> 1024x1024 rgba8unorm: normal.xy + rough.z + cavity_ao.w for layers 0..4
});
