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
