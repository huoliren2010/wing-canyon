// PostPipeline — owns every post-processing / FX render pass of Wing Canyon.
// Owner: feat/optics-postfx.  Shaders: src/shaders/fx.wgsl + src/shaders/post.wgsl (both fully self-contained).
//
// Frame integration (renderer.js):
//   const post = new PostPipeline(); await post.init(device, canvasFormat); post.resize(rw, rh, cw, ch);
//   per frame:  jitter = haltonJitter(frameIndex)           -> F.jitterEx.zw (pixels) + sub-pixel NDC shift of F.vp
//               scene pass -> hdrView (rgba16float) + velView (rgba16float, vel.xy/tag/ambient) + depthView (depth32float)
//               const packed = emitter.pack(camPos, camVel, shutterScale); post.uploadParticles(packed)
//               post.recordVolAndAO(enc, frameBuf, shWideView, shadowCmpSampler, depthView, velView, hdrView);
//               post.recordPost(enc, frameBuf, hdrView, velView, depthView, swapchainView, frameIndex);
//   F.weather.w <- packed.lensWetness ; F.lensDrops <- packed.lensDrops (32 floats @ F_OFF.lensDrops)
//   F.camUp.w must equal renderWidth / displayWidth (DRS) so comp maps swapchain pixels to render UVs.
//
// v3 optics: fx.wgsl fsVol marches the SAME wide sun shadow map (binding 7) the world pass uses (14-step t^2, low-sun parity)
// and post.wgsl `comp` carries the full low-sun film chain; the optional shadow inputs fall back to 1x1 dummies so a
// frame without a shadow pass (or a cold start) can never produce a WebGPU validation error.
//
// All WebGPU enum/usage values are written as literals so the module can be syntax-checked / smoke-tested in Node.

export const PARTICLE_STRIDE_BYTES = 48;

// ---- Depth contract with render-shaders (WingRenderer): the main camera is finite REVERSE-Z.
//   depth32float clears to 0 (sky), compare 'greater', 1.0 = near plane, F.reserved[0] = (zNear, zFar, 1, skyRGBMRange).
//   fx.wgsl / post.wgsl linearise through that uniform:  zv = zN*zF / (zN + d*(zF - zN))  (metres along camFwd).
export const DEPTH_CONTRACT = Object.freeze({ zNear: 0.08, zFar: 16000, reverseZ: true, reservedOffsetFloats: 476, skyEps: 1e-6 });
export function linearizeReverseZ(d, zNear = DEPTH_CONTRACT.zNear, zFar = DEPTH_CONTRACT.zFar) {
  return d <= DEPTH_CONTRACT.skyEps ? Infinity : (zNear * zFar) / (zNear + d * (zFar - zNear));
}
export function encodeReverseZ(zv, zNear = DEPTH_CONTRACT.zNear, zFar = DEPTH_CONTRACT.zFar) {
  return (zNear * (zFar - zv)) / (zv * (zFar - zNear));
}
// Writes F.reserved[0] into a Float32Array view of the 512-float Frame (what WingRenderer does itself).
export function writeDepthContract(frameFloats, zNear = DEPTH_CONTRACT.zNear, zFar = DEPTH_CONTRACT.zFar, skyRGBMRange = 0) {
  const o = DEPTH_CONTRACT.reservedOffsetFloats;
  frameFloats[o] = zNear; frameFloats[o + 1] = zFar; frameFloats[o + 2] = 1; frameFloats[o + 3] = skyRGBMRange;
  return frameFloats;
}
const V = 1, FR = 2;                       // GPUShaderStage.VERTEX / FRAGMENT
const U_COPY_DST = 0x02, U_TEX = 0x04, U_RT = 0x10;   // GPUTextureUsage
const B_COPY_DST = 0x08, B_VERTEX = 0x20;             // GPUBufferUsage
const HDR = 'rgba16float';

export function halton(i, base) {
  let f = 1, r = 0;
  while (i > 0) { f /= base; r += f * (i % base); i = Math.floor(i / base); }
  return r;
}
// Sub-pixel TAA jitter in pixels, each component in [-0.5, 0.5). 16-phase Halton(2,3).
export function haltonJitter(frameIndex, phases = 16) {
  const i = (frameIndex % phases) + 1;
  return { x: halton(i, 2) - 0.5, y: halton(i, 3) - 0.5 };
}

async function loadText(src) {
  if (typeof src === 'string' && !/^(https?:|file:|\.|\/)/.test(src)) return src;       // raw WGSL passed in
  const url = src instanceof URL ? src : new URL(src, import.meta.url);
  if (url.protocol === 'file:') {
    const fs = await import('node:fs/promises');
    return fs.readFile(url, 'utf8');
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`PostPipeline: failed to load ${url} (${r.status})`);
  return r.text();
}

async function compile(device, code, label) {
  const module = device.createShaderModule({ label, code });
  if (module.getCompilationInfo) {
    const info = await module.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length) throw new Error(`${label}: ` + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
  }
  return module;
}

const ADD = { operation: 'add' };
const BLEND = {
  bloomUp: { color: { srcFactor: 'one', dstFactor: 'one', ...ADD }, alpha: { srcFactor: 'zero', dstFactor: 'one', ...ADD } },
  volUp: { color: { srcFactor: 'one', dstFactor: 'src-alpha', ...ADD }, alpha: { srcFactor: 'zero', dstFactor: 'one', ...ADD } },   // dst*T + inscatter
  aoApply: { color: { srcFactor: 'zero', dstFactor: 'src', ...ADD }, alpha: { srcFactor: 'zero', dstFactor: 'one', ...ADD } },       // dst * ao
  particle: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', ...ADD }, alpha: { srcFactor: 'zero', dstFactor: 'one', ...ADD } },
};

export class PostPipeline {
  constructor() {
    this.device = null;
    this.rw = 0; this.rh = 0; this.cw = 0; this.ch = 0;
    this.taaHist = [null, null];
    this.velTile = null; this.velNear = null; this.blurTex = null;
    this.volQuarter = null;
    this.volFull = null;           // reserved: the bilateral upsample blends straight into the HDR target, no full-res copy needed
    this.aoHalf = null;
    this.bloomMips = [];
    this.adapt = [null, null];
    this.particleBuffer = null; this.particleCount = 0; this._ownBuffer = null;
    this._cache = new Map();
    this._historyClear = true;
    this._cutFrames = 2;
    this.hdrFormat = HDR;
  }

  cut() {
    this._historyClear = true;
    this._cutFrames = 2;
  }

  consumeCutFlag() {
    if (this._cutFrames > 0) {
      this._cutFrames--;
      return 1;
    }
    return 0;
  }

  // ------------------------------------------------------------------ init
  async init(device, canvasFormat, opts = {}) {
    this.device = device;
    this.canvasFormat = canvasFormat;
    this.hdrFormat = opts.hdrFormat || HDR;
    const fxUrl = opts.fxSource ?? new URL('../shaders/fx.wgsl', import.meta.url);
    const postUrl = opts.postSource ?? new URL('../shaders/post.wgsl', import.meta.url);
    const [fxCode, postCode] = await Promise.all([loadText(fxUrl), loadText(postUrl)]);
    const [fxMod, postMod] = await Promise.all([compile(device, fxCode, 'fx.wgsl'), compile(device, postCode, 'post.wgsl')]);

    this.linear = device.createSampler({ label: 'post.linear', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    const tex = (binding, sampleType = 'float') => ({ binding, visibility: FR, texture: { sampleType, viewDimension: '2d' } });
    this.postBGL0 = device.createBindGroupLayout({ label: 'post.g0', entries: [
      { binding: 0, visibility: V | FR, buffer: { type: 'uniform' } },
      { binding: 1, visibility: FR, sampler: { type: 'filtering' } },
    ] });
    this.postBGL1 = device.createBindGroupLayout({ label: 'post.g1', entries: [tex(0), tex(1), tex(2), tex(3, 'depth'), tex(4), tex(5), tex(6)] });
    this.fxBGL0 = device.createBindGroupLayout({ label: 'fx.g0', entries: [
      { binding: 0, visibility: V | FR, buffer: { type: 'uniform' } },
      { binding: 3, visibility: FR, sampler: { type: 'comparison' } },
      tex(7, 'depth'),
    ] });
    this.fxBGL1 = device.createBindGroupLayout({ label: 'fx.g1', entries: [tex(0, 'depth'), tex(1), tex(2), tex(3)] });
    const postLayout = device.createPipelineLayout({ bindGroupLayouts: [this.postBGL0, this.postBGL1] });
    const fxLayout = device.createPipelineLayout({ bindGroupLayouts: [this.fxBGL0, this.fxBGL1] });

    const full = (module, layout, entry, format, blend, label) => device.createRenderPipelineAsync({
      label, layout,
      vertex: { module, entryPoint: 'vsFull' },
      fragment: { module, entryPoint: entry, targets: [{ format, blend }] },
      primitive: { topology: 'triangle-list' },
    });
    const hdr = this.hdrFormat;
    const p = await Promise.all([
      full(postMod, postLayout, 'taa', hdr, undefined, 'post.taa'),
      full(postMod, postLayout, 'tile', hdr, undefined, 'post.tile'),
      full(postMod, postLayout, 'near', hdr, undefined, 'post.near'),
      full(postMod, postLayout, 'blur', hdr, undefined, 'post.blur'),
      full(postMod, postLayout, 'downK', hdr, undefined, 'post.downK'),
      full(postMod, postLayout, 'down', hdr, undefined, 'post.down'),
      full(postMod, postLayout, 'up', hdr, BLEND.bloomUp, 'post.up'),
      full(postMod, postLayout, 'adapt', hdr, undefined, 'post.adapt'),
      full(postMod, postLayout, 'comp', canvasFormat, undefined, 'post.comp'),
      full(fxMod, fxLayout, 'fsVol', hdr, undefined, 'fx.vol'),
      full(fxMod, fxLayout, 'fsVolUp', hdr, BLEND.volUp, 'fx.volUp'),
      full(fxMod, fxLayout, 'fsAO', 'r16float', undefined, 'fx.ao'),
      full(fxMod, fxLayout, 'fsAOApply', hdr, BLEND.aoApply, 'fx.aoApply'),
      device.createRenderPipelineAsync({
        label: 'fx.particle', layout: fxLayout,
        vertex: { module: fxMod, entryPoint: 'vsParticle', buffers: [{
          arrayStride: PARTICLE_STRIDE_BYTES, stepMode: 'instance',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x4' },
            { shaderLocation: 2, offset: 32, format: 'float32x4' },
          ] }] },
        fragment: { module: fxMod, entryPoint: 'fsParticle', targets: [{ format: hdr, blend: BLEND.particle }] },
        primitive: { topology: 'triangle-list' },
      }),
    ]);
    [this.pTaa, this.pTile, this.pNear, this.pBlur, this.pDownK, this.pDown, this.pUp, this.pAdapt, this.pComp,
      this.pVol, this.pVolUp, this.pAO, this.pAOApply, this.pParticle] = p;

    // 1x1 adaptation ping-pong + dummies for unused bind slots
    const mk1 = (label, format, usage) => device.createTexture({ label, size: [1, 1], format, usage });
    this.adapt = [0, 1].map((i) => mk1(`post.adapt${i}`, hdr, U_TEX | U_RT | 0x01));
    this.adaptViews = this.adapt.map((t) => t.createView());
    this.dummyColor = mk1('post.dummyColor', hdr, U_TEX | U_RT);
    this.dummyDepth = mk1('post.dummyDepth', 'depth32float', U_TEX | U_RT);
    this.dummyColorView = this.dummyColor.createView();
    this.dummyDepthView = this.dummyDepth.createView();
    this.dummyCmp = device.createSampler({ label: 'fx.dummyCmp', compare: 'less', magFilter: 'linear', minFilter: 'linear' });
    this._initAdapt();
    return this;
  }

  _initAdapt() {
    const enc = this.device.createCommandEncoder({ label: 'post.adaptInit' });
    for (const v of this.adaptViews) {
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: v, loadOp: 'clear', storeOp: 'store', clearValue: { r: Math.log(0.25), g: 1, b: 1, a: 1 } }] });
      pass.end();
    }
    this.device.queue.submit([enc.finish()]);
  }

  // ---------------------------------------------------------------- resize
  resize(rw, rh, cw, ch) {
    rw = Math.max(16, rw | 0); rh = Math.max(16, rh | 0);
    this.cw = cw | 0; this.ch = ch | 0;
    if (rw === this.rw && rh === this.rh && this.taaHist[0]) return;
    const d = this.device;
    this._destroyTargets();
    this.rw = rw; this.rh = rh;
    const hdr = this.hdrFormat;
    const mk = (label, w, h, format = hdr) => d.createTexture({ label, size: [Math.max(1, w), Math.max(1, h)], format, usage: U_TEX | U_RT | U_COPY_DST | 0x01 });
    const ceil = Math.ceil;
    this.taaHist = [mk('post.taaHist0', rw, rh), mk('post.taaHist1', rw, rh)];
    this.velTile = mk('post.velTile', ceil(rw / 16), ceil(rh / 16));
    this.velNear = mk('post.velNear', ceil(rw / 16), ceil(rh / 16));
    this.blurTex = mk('post.blur', rw, rh);
    this.volQuarter = mk('fx.volQuarter', ceil(rw / 4), ceil(rh / 4));
    this.aoHalf = mk('fx.aoHalf', ceil(rw / 2), ceil(rh / 2), 'r16float');
    this.bloomMips = [1, 2, 3, 4].map((i) => mk(`post.bloom${i - 1}`, ceil(rw / (1 << i)), ceil(rh / (1 << i))));
    this.views = {
      taa: this.taaHist.map((t) => t.createView()),
      tile: this.velTile.createView(), near: this.velNear.createView(), blur: this.blurTex.createView(),
      vol: this.volQuarter.createView(), ao: this.aoHalf.createView(),
      bloom: this.bloomMips.map((t) => t.createView()),
    };
    this._cache.clear();
    this._historyClear = true;
  }

  _destroyTargets() {
    for (const t of [...this.taaHist, this.velTile, this.velNear, this.blurTex, this.volQuarter, this.aoHalf, ...this.bloomMips]) t?.destroy?.();
    this.taaHist = [null, null]; this.bloomMips = [];
  }

  invalidateHistory() { this._historyClear = true; }

  get drsScale() { return this.cw ? this.rw / this.cw : 1; }

  // Dynamic resolution scaling: returns the next render scale in [0.65, 1.0]. Call about once per 20-30 frames.
  recommendRenderScale(avgFrameMs, currentScale = 1.0) {
    const target = 16.0;
    let s = currentScale;
    if (avgFrameMs > target * 1.07) {
      // GPU cost scales ~linearly with pixel count -> area ratio -> linear ratio is its sqrt
      s = currentScale * Math.sqrt(target * 0.97 / avgFrameMs);
      s = Math.max(s, currentScale - 0.08);
    } else if (avgFrameMs < target * 0.82) {
      s = currentScale + 0.025;
    }
    s = Math.round(clampN(s, 0.65, 1.0) * 40) / 40;
    return clampN(s, 0.65, 1.0);
  }

  // ------------------------------------------------------------ particles
  setParticleBuffer(gpuBuffer, count) {
    this.particleBuffer = gpuBuffer || null;
    this.particleCount = gpuBuffer ? Math.max(0, count | 0) : 0;
  }

  // Convenience: upload FxEmitter.pack() output into an internally-owned vertex buffer and bind it.
  uploadParticles(packed, maxParticles = 1400) {
    const d = this.device;
    if (!this._ownBuffer || this._ownBuffer.size < maxParticles * PARTICLE_STRIDE_BYTES) {
      this._ownBuffer?.destroy?.();
      this._ownBuffer = d.createBuffer({ label: 'fx.particles', size: maxParticles * PARTICLE_STRIDE_BYTES, usage: B_VERTEX | B_COPY_DST });
    }
    const n = Math.min(packed.count, maxParticles);
    if (n > 0) d.queue.writeBuffer(this._ownBuffer, 0, packed.particleData.buffer, packed.particleData.byteOffset, n * PARTICLE_STRIDE_BYTES);
    this.setParticleBuffer(this._ownBuffer, n);
  }

  // --------------------------------------------------------------- helpers
  _bg(key, layout, deps, entries) {
    const c = this._cache.get(key);
    if (c && c.deps.length === deps.length && c.deps.every((x, i) => x === deps[i])) return c.bg;
    const bg = this.device.createBindGroup({ label: key, layout, entries: entries() });
    this._cache.set(key, { deps, bg });
    return bg;
  }

  _post0(frameBuffer) {
    return this._bg('post0', this.postBGL0, [frameBuffer, this.linear], () => [
      { binding: 0, resource: { buffer: frameBuffer } },
      { binding: 1, resource: this.linear },
    ]);
  }

  // slots: src, hist, vel, depth, aux, bloom, adapt (unused ones fall back to dummies)
  _post1(key, s) {
    const dc = this.dummyColorView;
    const v = [s.src || dc, s.hist || dc, s.vel || dc, s.depth || this.dummyDepthView, s.aux || dc, s.bloom || dc, s.adapt || dc];
    return this._bg(key, this.postBGL1, v, () => v.map((resource, binding) => ({ binding, resource })));
  }

  _fx0(frameBuffer, shCmp, shWide) {
    return this._bg('fx0', this.fxBGL0, [frameBuffer, shCmp, shWide], () => [
      { binding: 0, resource: { buffer: frameBuffer } },
      { binding: 3, resource: shCmp },
      { binding: 7, resource: shWide },
    ]);
  }

  _fx1(key, depth, vel, vol, ao) {
    const dc = this.dummyColorView;
    const v = [depth, vel || dc, vol || dc, ao || dc];
    return this._bg(key, this.fxBGL1, v, () => v.map((resource, binding) => ({ binding, resource })));
  }

  _pass(enc, label, view, pipeline, bg0, bg1, { load = false, clear = { r: 0, g: 0, b: 0, a: 0 }, draw } = {}) {
    const pass = enc.beginRenderPass({
      label,
      colorAttachments: [{ view, loadOp: load ? 'load' : 'clear', storeOp: 'store', clearValue: clear }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg0);
    pass.setBindGroup(1, bg1);
    if (draw) draw(pass); else pass.draw(3);
    pass.end();
  }

  // ------------------------------------------------- volumetrics + AO + FX
  recordVolAndAO(encoder, frameBuffer, shWideView, shadowCompSampler, depthView, velView, hdrTargetView) {
    const g0 = this._fx0(frameBuffer, shadowCompSampler || this.dummyCmp, shWideView || this.dummyDepthView);
    const gBase = this._fx1('fx1.base', depthView, velView, null, null);
    const gApply = this._fx1('fx1.apply', depthView, velView, null, this.views.ao);
    const gUp = this._fx1('fx1.up', depthView, velView, this.views.vol, null);

    // 1) half-res SSAO, then bilateral multiplicative apply (ambient share only)
    this._pass(encoder, 'fx.ao', this.views.ao, this.pAO, g0, gBase, { clear: { r: 1, g: 0, b: 0, a: 1 } });
    this._pass(encoder, 'fx.aoApply', hdrTargetView, this.pAOApply, g0, gApply, { load: true });
    // 2) quarter-res sun shafts + cloud deck, depth-aware upsample onto HDR
    this._pass(encoder, 'fx.vol', this.views.vol, this.pVol, g0, gBase, { clear: { r: 0, g: 0, b: 0, a: 1 } });
    this._pass(encoder, 'fx.volUp', hdrTargetView, this.pVolUp, g0, gUp, { load: true });
    // 3) instanced velocity-stretched particles (premultiplied alpha, soft against depth)
    if (this.particleBuffer && this.particleCount > 0) {
      this._pass(encoder, 'fx.particles', hdrTargetView, this.pParticle, g0, gBase, {
        load: true,
        draw: (pass) => { pass.setVertexBuffer(0, this.particleBuffer); pass.draw(6, this.particleCount); },
      });
    }
  }

  // ------------------------------------------------------- post chain
  recordPost(encoder, frameBuffer, hdrView, velView, depthView, swapchainView, frameIndex = 0) {
    const cur = frameIndex & 1, prev = cur ^ 1;
    const V_ = this.views;
    const g0 = this._post0(frameBuffer);

    if (this._historyClear) {
      for (const v of V_.taa) {
        encoder.beginRenderPass({ colorAttachments: [{ view: v, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }] }).end();
      }
      this._historyClear = false;
    }

    // Pass 1: TAA (history = previous output) -> taaHist[cur]
    this._pass(encoder, 'post.taa', V_.taa[cur], this.pTaa, g0, this._post1(`taa${cur}`, { src: hdrView, hist: V_.taa[prev], vel: velView, depth: depthView }));
    // Pass 2/3: tile max velocity, dilation
    this._pass(encoder, 'post.tile', V_.tile, this.pTile, g0, this._post1('tile', { vel: velView }));
    this._pass(encoder, 'post.near', V_.near, this.pNear, g0, this._post1('near', { aux: V_.tile }));
    // Pass 4: dual-sum motion blur
    this._pass(encoder, 'post.blur', V_.blur, this.pBlur, g0, this._post1(`blur${cur}`, { src: V_.taa[cur], vel: velView, depth: depthView, aux: V_.near }));
    // Pass 5: bloom pyramid (Karis first level, then plain 13-tap; tent upsample added back up the chain)
    this._pass(encoder, 'post.bloomDown0', V_.bloom[0], this.pDownK, g0, this._post1('bd0', { src: V_.blur }));
    for (let i = 1; i < V_.bloom.length; i++) {
      this._pass(encoder, `post.bloomDown${i}`, V_.bloom[i], this.pDown, g0, this._post1(`bd${i}`, { src: V_.bloom[i - 1] }));
    }
    for (let i = V_.bloom.length - 2; i >= 0; i--) {
      this._pass(encoder, `post.bloomUp${i}`, V_.bloom[i], this.pUp, g0, this._post1(`bu${i}`, { src: V_.bloom[i + 1] }), { load: true });
    }
    // Pass 6: auto-exposure + sun occlusion (1x1)
    this._pass(encoder, 'post.adapt', this.adaptViews[cur], this.pAdapt, g0,
      this._post1(`adapt${cur}`, { src: V_.blur, depth: depthView, adapt: this.adaptViews[prev] }));
    // Pass 7: cinema composite to the swapchain
    this._pass(encoder, 'post.comp', swapchainView, this.pComp, g0,
      this._post1(`comp${cur}`, { src: V_.blur, vel: velView, depth: depthView, bloom: V_.bloom[0], adapt: this.adaptViews[cur] }));
  }

  destroy() {
    this._destroyTargets();
    for (const t of [...this.adapt, this.dummyColor, this.dummyDepth]) t?.destroy?.();
    this._ownBuffer?.destroy?.();
    this._cache.clear();
  }
}

function clampN(x, a, b) { return x < a ? a : x > b ? b : x; }
