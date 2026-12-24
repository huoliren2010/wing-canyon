// Wing Canyon — Resilient GitHub-Pages-safe streaming AssetLoader.
// Guarantees relative URL resolution under subpath deployments (e.g. /wing-canyon/),
// byte-accurate ReadableStream progress, exponential-backoff retries, AbortController
// timeouts, RGB9E5 base64 probe decoding, binary section slicing, and ImageBitmap loading.

import { RUN_CONFIGS } from '../track_path.js';

const RETRYABLE_STATUSES = new Set([408, 425, 429, 500, 502, 503, 504]);
const TEXT_DECODER = new TextDecoder('utf-8');
const RGB9E5_BIAS = 15;
const RGB9E5_MANTISSA_BITS = 9;
const RGB9E5_SCALE_EXP_OFFSET = RGB9E5_BIAS + RGB9E5_MANTISSA_BITS; // 24

const TYPED_ARRAY_CTORS = Object.freeze({
  float32: Float32Array,
  f32: Float32Array,
  Float32Array: Float32Array,
  uint32: Uint32Array,
  u32: Uint32Array,
  Uint32Array: Uint32Array,
  int32: Int32Array,
  i32: Int32Array,
  Int32Array: Int32Array,
  uint16: Uint16Array,
  u16: Uint16Array,
  Uint16Array: Uint16Array,
  int16: Int16Array,
  i16: Int16Array,
  Int16Array: Int16Array,
  uint8: Uint8Array,
  u8: Uint8Array,
  Uint8Array: Uint8Array,
  int8: Int8Array,
  i8: Int8Array,
  Int8Array: Int8Array,
  float16: Uint16Array,
  f16: Uint16Array
});

const MIME_BY_EXT = Object.freeze({
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml'
});

function defaultBaseUri() {
  if (typeof globalThis.document === 'object' && globalThis.document?.baseURI) {
    return globalThis.document.baseURI;
  }
  if (typeof globalThis.location === 'object' && globalThis.location?.href) {
    return globalThis.location.href;
  }
  return new URL('../../', import.meta.url).href;
}

function normalizeBaseUri(baseUri) {
  const raw = baseUri || defaultBaseUri();
  const u = new URL(raw);
  if (u.protocol === 'http:' || u.protocol === 'https:') {
    const lastSeg = u.pathname.slice(u.pathname.lastIndexOf('/') + 1);
    if (!u.pathname.endsWith('/') && lastSeg !== '' && !lastSeg.includes('.')) {
      u.pathname += '/';
    }
  }
  return u.href;
}

/**
 * Resolve an asset path safely relative to a document/subpath base URI.
 * Leading single slashes are rewritten to `./` so deployments under
 * `https://<user>.github.io/<repo>/` never escape to the domain root.
 */
export function resolveAssetUrl(relPath, baseUri, { allowLeadingSlash = true } = {}) {
  if (typeof relPath !== 'string' || relPath.trim() === '') {
    throw new TypeError(`AssetLoader.resolveAssetUrl: expected non-empty string path, got ${typeof relPath}`);
  }
  const trimmed = relPath.trim();
  if (trimmed.startsWith('//')) {
    throw new Error(`AssetLoader.resolveAssetUrl: protocol-relative URL is not allowed: "${trimmed}"`);
  }
  if (/^https?:\/\//i.test(trimmed)) {
    return new URL(trimmed).href;
  }
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)) {
    throw new Error(`AssetLoader.resolveAssetUrl: unsupported URL scheme in "${trimmed}"`);
  }

  let relative = trimmed;
  if (relative.startsWith('/')) {
    if (!allowLeadingSlash) {
      throw new Error(`AssetLoader.resolveAssetUrl: root-slash asset path breaks subpath hosting: "${trimmed}"`);
    }
    relative = `./${relative.replace(/^\/+/, '')}`;
  } else if (!relative.startsWith('./') && !relative.startsWith('../')) {
    relative = `./${relative}`;
  }

  return new URL(relative, normalizeBaseUri(baseUri)).href;
}

function base64ToBytes(b64) {
  if (typeof b64 !== 'string') {
    throw new TypeError('decodeRgb9e5Base64: expected base64 string');
  }
  const clean = b64.replace(/\s+/g, '');
  if (clean.length === 0) return new Uint8Array(0);
  if (typeof Buffer === 'function' && typeof Buffer.from === 'function') {
    const buf = Buffer.from(clean, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength).slice();
  }
  if (typeof globalThis.atob === 'function') {
    const bin = globalThis.atob(clean);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  throw new Error('No base64 decoder available in this runtime');
}

/**
 * Decode a single packed RGB9E5 unsigned 32-bit value (GL/WebGPU shared exponent).
 * Layout: R[0..8], G[9..17], B[18..26], shared E[27..31] with bias 15 and N=9.
 */
export function decodeRgb9e5U32(u32, out = null, offset = 0) {
  const u = u32 >>> 0;
  const r = u & 0x1ff;
  const g = (u >>> 9) & 0x1ff;
  const b = (u >>> 18) & 0x1ff;
  const e = (u >>> 27) & 0x1f;
  const scale = 2 ** (e - RGB9E5_SCALE_EXP_OFFSET);
  const rv = r * scale;
  const gv = g * scale;
  const bv = b * scale;
  if (out) {
    out[offset] = rv;
    out[offset + 1] = gv;
    out[offset + 2] = bv;
    return out;
  }
  return [rv, gv, bv];
}

/**
 * Decode little-endian RGB9E5 uint32 words from a base64 string into a Float32Array (RGB triples).
 */
export function decodeRgb9e5Base64(b64) {
  const bytes = base64ToBytes(b64);
  if (bytes.byteLength % 4 !== 0) {
    throw new RangeError(`decodeRgb9e5Base64: byte length ${bytes.byteLength} is not divisible by 4`);
  }
  const count = bytes.byteLength >>> 2;
  const out = new Float32Array(count * 3);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < count; i++) {
    decodeRgb9e5U32(dv.getUint32(i * 4, true), out, i * 3);
  }
  return out;
}

/**
 * Decode a `probes_<run>.json` payload carrying `rgb9e5_u32_b64` into Float32Array RGB data
 * compatible with `ProbeField` in `src/gpu/renderer.js`.
 */
export function decodeProbesJson(json) {
  if (!json || typeof json !== 'object') {
    throw new TypeError('decodeProbesJson: expected JSON object');
  }
  if (typeof json.rgb9e5_u32_b64 === 'string') {
    const data = decodeRgb9e5Base64(json.rgb9e5_u32_b64);
    const dims = json.dims || json.size || json.count;
    if (Array.isArray(dims) && dims.length === 3) {
      const cells = dims[0] * dims[1] * dims[2];
      if (cells <= 0) {
        throw new RangeError(`decodeProbesJson: invalid probe grid dims [${dims.join(', ')}]`);
      }
      const expectedDirs = json.directions ?? json.dirsPerProbe;
      if (typeof expectedDirs === 'number' && data.length !== cells * expectedDirs * 3) {
        throw new RangeError(
          `decodeProbesJson: decoded ${data.length} floats, expected ${cells * expectedDirs * 3} for dims [${dims.join(', ')}] x ${expectedDirs} dirs`
        );
      }
      if (data.length % (cells * 3) !== 0) {
        throw new RangeError(
          `decodeProbesJson: decoded ${data.length} floats is not divisible by ${cells * 3} (dims [${dims.join(', ')}] x RGB)`
        );
      }
    }
    return {
      ...json,
      format: 'float32-rgb',
      data
    };
  }
  if (Array.isArray(json.probes)) {
    const probes = json.probes.map((entry) => {
      if (entry && typeof entry.rgb9e5_u32_b64 === 'string') {
        const decoded = decodeRgb9e5Base64(entry.rgb9e5_u32_b64);
        return { ...entry, c: decoded };
      }
      return entry;
    });
    return { ...json, probes };
  }
  if (json.data) {
    return {
      ...json,
      data: json.data instanceof Float32Array ? json.data : Float32Array.from(Array.isArray(json.data) ? json.data.flat(3) : json.data)
    };
  }
  return { ...json };
}

function resolveTypedArrayCtor(dtype) {
  const ctor = TYPED_ARRAY_CTORS[dtype || 'float32'];
  if (!ctor) {
    throw new TypeError(`sliceBinarySections: unsupported section dtype "${dtype}"`);
  }
  return ctor;
}

function toArrayBuffer(input) {
  if (input instanceof ArrayBuffer) return input;
  if (ArrayBuffer.isView(input)) {
    return input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength);
  }
  throw new TypeError('sliceBinarySections: expected ArrayBuffer or TypedArray');
}

function extractSectionEntries(manifest) {
  if (Array.isArray(manifest.sections)) {
    return manifest.sections.map((desc, idx) => {
      const name = desc?.name || desc?.id || `section_${idx}`;
      return [name, desc];
    });
  }
  if (manifest.sections && typeof manifest.sections === 'object') {
    const entries = Object.entries(manifest.sections);
    const hasBinaryLengths = entries.length > 0 && entries.every(([, d]) => d && typeof d === 'object' && (
      d.byteLength != null || d.bytes != null || d.count != null || d.length != null || d.elements != null
    ));
    if (hasBinaryLengths || !manifest.buffers) {
      return entries;
    }
  }
  if (Array.isArray(manifest.buffers)) {
    return manifest.buffers.map((desc, idx) => [desc?.name || desc?.id || `buffer_${idx}`, desc]);
  }
  if (manifest.buffers && typeof manifest.buffers === 'object') {
    return Object.entries(manifest.buffers);
  }
  // Direct world.json / flat descriptor fallback (matches renderer.js normalizeWorld)
  const inferred = [];
  const vs = manifest.vertexStrideFloats ?? manifest.strideFloats ?? manifest.floatsPerVertex
    ?? (manifest.vertexStride ? (manifest.vertexStride > 14 ? manifest.vertexStride / 4 : manifest.vertexStride) : 14);
  if (manifest.vertices && typeof manifest.vertices === 'object') {
    inferred.push(['vertices', manifest.vertices]);
  } else {
    const vc = manifest.vertexCount ?? manifest.numVertices ?? (typeof manifest.vertices === 'number' ? manifest.vertices : null);
    if (vc != null) {
      inferred.push(['vertices', {
        byteOffset: manifest.vertexByteOffset ?? 0,
        count: vc * vs,
        dtype: 'float32'
      }]);
    }
  }
  if (manifest.indices && typeof manifest.indices === 'object') {
    inferred.push(['indices', manifest.indices]);
  } else {
    const ic = manifest.indexCount ?? manifest.numIndices ?? (typeof manifest.indices === 'number' ? manifest.indices : null);
    if (ic != null) {
      const vBytes = inferred.find(([n]) => n === 'vertices')?.[1];
      const defaultIOff = vBytes ? (vBytes.byteOffset + vBytes.count * 4) : 0;
      inferred.push(['indices', {
        byteOffset: manifest.indexByteOffset ?? defaultIOff,
        count: ic,
        dtype: manifest.indexType || 'uint32'
      }]);
    }
  }
  return inferred;
}

/**
 * Slice a binary blob (`pilot.bin` or `world_<run>.bin`) into typed arrays using
 * its JSON section manifest (`pilot.json` or `world_<run>.json`).
 */
export function sliceBinarySections(rawBuffer, manifest) {
  const buf = toArrayBuffer(rawBuffer);
  if (!manifest || typeof manifest !== 'object') {
    throw new TypeError('sliceBinarySections: expected manifest object');
  }
  const declaredTotal = manifest.totalBytes ?? manifest.byteLength;
  if (typeof declaredTotal === 'number' && buf.byteLength < declaredTotal) {
    throw new RangeError(
      `sliceBinarySections: binary truncated (${buf.byteLength} bytes < declared ${declaredTotal} bytes)`
    );
  }

  const sections = {};
  for (const [name, desc] of extractSectionEntries(manifest)) {
    if (!desc || typeof desc !== 'object') continue;
    const dtype = desc.dtype ?? desc.type ?? (name === 'indices' || name === 'adj' || name === 'adjOff' ? 'uint32' : 'float32');
    const Ctor = resolveTypedArrayCtor(dtype);
    const bpe = Ctor.BYTES_PER_ELEMENT;
    const byteOffset = desc.byteOffset ?? desc.offset ?? desc.start ?? 0;
    let byteLength = desc.byteLength ?? desc.bytes;
    if (byteLength == null) {
      const elemCount = desc.count ?? desc.length ?? desc.elements;
      if (elemCount == null) {
        throw new RangeError(`sliceBinarySections: section "${name}" missing byteLength/count/length`);
      }
      byteLength = elemCount * bpe;
    }
    if (!Number.isInteger(byteOffset) || byteOffset < 0) {
      throw new RangeError(`sliceBinarySections: section "${name}" has invalid byteOffset ${byteOffset}`);
    }
    if (!Number.isInteger(byteLength) || byteLength < 0) {
      throw new RangeError(`sliceBinarySections: section "${name}" has invalid byteLength ${byteLength}`);
    }
    if (byteOffset + byteLength > buf.byteLength) {
      throw new RangeError(
        `sliceBinarySections: section "${name}" [${byteOffset}, ${byteOffset + byteLength}) exceeds buffer length ${buf.byteLength}`
      );
    }
    if (byteLength % bpe !== 0) {
      throw new RangeError(
        `sliceBinarySections: section "${name}" byteLength ${byteLength} is not a multiple of ${Ctor.name}.BYTES_PER_ELEMENT (${bpe})`
      );
    }
    // slice() creates a properly aligned standalone ArrayBuffer regardless of byteOffset alignment.
    sections[name] = new Ctor(buf.slice(byteOffset, byteOffset + byteLength));
  }

  return { meta: manifest, sections, rawBuffer: buf };
}

// v3: optional pilot PRT-basis / wrinkle-frame buffers. They are normally sliced with every other pilot section, but
// when pilot.json also carries an explicit `sections` table the `buffers` map is shadowed, so recover them here.
const V3_PILOT_OPTIONAL_BUFFERS = Object.freeze(['prtBasis', 'wrinkleFrame']);
function sliceOptionalPilotBuffers(rawBuffer, manifest, sections) {
  const out = {};
  const bufs = manifest?.buffers;
  if (!bufs || typeof bufs !== 'object' || Array.isArray(bufs)) return out;
  for (const name of V3_PILOT_OPTIONAL_BUFFERS) {
    if (sections?.[name] || !bufs[name] || typeof bufs[name] !== 'object') continue;
    out[name] = sliceBinarySections(rawBuffer, { buffers: { [name]: bufs[name] } }).sections[name];
  }
  return out;
}

function inferMimeType(relPath) {
  const clean = relPath.split(/[?#]/, 1)[0];
  const dot = clean.lastIndexOf('.');
  if (dot < 0) return 'application/octet-stream';
  return MIME_BY_EXT[clean.slice(dot).toLowerCase()] || 'application/octet-stream';
}

function isAbortError(err) {
  return err?.name === 'AbortError' || err?.code === 'ABORT_ERR';
}

function isTimeoutError(err) {
  return err?.name === 'TimeoutError';
}

function defaultSleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason || Object.assign(new Error('Aborted'), { name: 'AbortError' }));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener?.('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason || Object.assign(new Error('Aborted'), { name: 'AbortError' }));
    };
    signal?.addEventListener?.('abort', onAbort, { once: true });
  });
}

function createHttpError(url, status, statusText) {
  const err = new Error(`HTTP ${status} ${statusText || ''} while loading ${url}`.trim());
  err.status = status;
  err.url = url;
  err.retryable = RETRYABLE_STATUSES.has(status);
  return err;
}

export class AssetLoader {
  /**
   * @param {object} [options]
   * @param {string} [options.baseUri] - Explicit base URI (defaults to document.baseURI).
   * @param {Function} [options.fetchImpl] - Custom fetch implementation for testing.
   * @param {Function} [options.createImageBitmapImpl] - Custom createImageBitmap for testing.
   * @param {Function} [options.onProgress] - Callback `(loadedBytes, totalBytes, phaseLabel)`.
   * @param {number} [options.retries=3] - Maximum total attempts per request.
   * @param {number} [options.retryBaseDelayMs=250] - Base exponential backoff delay in ms.
   * @param {number} [options.timeoutMs=30000] - Per-attempt AbortController timeout in ms.
   * @param {Function} [options.sleepImpl] - Custom delay helper `(ms, signal) => Promise<void>`.
   */
  constructor(options = {}) {
    this.baseUri = options.baseUri ? normalizeBaseUri(options.baseUri) : null;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch?.bind(globalThis);
    this.createImageBitmapImpl = options.createImageBitmapImpl ?? globalThis.createImageBitmap?.bind(globalThis);
    this.onProgress = typeof options.onProgress === 'function' ? options.onProgress : null;
    this.retries = Math.max(1, options.retries ?? 3);
    this.retryBaseDelayMs = Math.max(0, options.retryBaseDelayMs ?? 250);
    this.timeoutMs = Math.max(1, options.timeoutMs ?? 30000);
    this.sleepImpl = options.sleepImpl ?? defaultSleep;
  }

  resolveUrl(relPath, opts) {
    return resolveAssetUrl(relPath, this.baseUri ?? defaultBaseUri(), opts);
  }

  async _readStreamWithProgress(res, phaseLabel, onProgress, signal) {
    const rawTotal = res.headers?.get?.('content-length');
    const parsedTotal = rawTotal != null ? Number(rawTotal) : 0;
    let totalBytes = Number.isFinite(parsedTotal) && parsedTotal > 0 ? parsedTotal : 0;

    if (!res.body || typeof res.body.getReader !== 'function') {
      const ab = await res.arrayBuffer();
      const out = new Uint8Array(ab);
      const finalTotal = Math.max(totalBytes, out.byteLength);
      onProgress?.(out.byteLength, finalTotal, phaseLabel);
      return out;
    }

    const reader = res.body.getReader();
    const chunks = [];
    let loadedBytes = 0;
    let fastBuf = totalBytes > 0 ? new Uint8Array(totalBytes) : null;

    const onAbort = () => {
      reader.cancel(signal?.reason).catch(() => {});
    };
    signal?.addEventListener?.('abort', onAbort, { once: true });

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        const chunk = value instanceof Uint8Array
          ? value
          : new Uint8Array(value.buffer, value.byteOffset, value.byteLength);

        if (fastBuf && loadedBytes + chunk.byteLength <= fastBuf.byteLength) {
          fastBuf.set(chunk, loadedBytes);
        } else {
          if (fastBuf) {
            chunks.push(fastBuf.subarray(0, loadedBytes));
            fastBuf = null;
          }
          chunks.push(chunk);
        }
        loadedBytes += chunk.byteLength;
        if (loadedBytes > totalBytes) totalBytes = loadedBytes;
        onProgress?.(loadedBytes, totalBytes || loadedBytes, phaseLabel);
      }
    } finally {
      signal?.removeEventListener?.('abort', onAbort);
      reader.releaseLock?.();
    }

    if (fastBuf) {
      const finalBytes = loadedBytes === fastBuf.byteLength ? fastBuf : fastBuf.subarray(0, loadedBytes);
      if (loadedBytes === 0) onProgress?.(0, totalBytes, phaseLabel);
      return finalBytes;
    }
    if (chunks.length === 0) {
      onProgress?.(0, totalBytes, phaseLabel);
      return new Uint8Array(0);
    }
    if (chunks.length === 1) return chunks[0];

    const out = new Uint8Array(loadedBytes);
    let cursor = 0;
    for (const c of chunks) {
      out.set(c, cursor);
      cursor += c.byteLength;
    }
    return out;
  }

  async fetchBytes(relPath, options = {}) {
    if (typeof this.fetchImpl !== 'function') {
      throw new Error('AssetLoader: fetch implementation is not available');
    }
    const url = this.resolveUrl(relPath);
    const phaseLabel = options.phaseLabel ?? relPath;
    const onProgress = options.onProgress ?? this.onProgress;
    const maxAttempts = Math.max(1, options.retries ?? this.retries);
    const timeoutMs = Math.max(1, options.timeoutMs ?? this.timeoutMs);
    const baseDelayMs = Math.max(0, options.retryBaseDelayMs ?? this.retryBaseDelayMs);
    const externalSignal = options.signal ?? null;

    let lastError = null;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      if (externalSignal?.aborted) {
        throw externalSignal.reason || Object.assign(new Error(`Aborted loading ${url}`), { name: 'AbortError' });
      }

      const controller = new AbortController();
      let timedOut = false;
      const timer = setTimeout(() => {
        timedOut = true;
        const tErr = Object.assign(new Error(`Timeout after ${timeoutMs}ms loading ${url}`), { name: 'TimeoutError' });
        controller.abort(tErr);
      }, timeoutMs);

      const onExternalAbort = () => {
        controller.abort(externalSignal.reason || Object.assign(new Error(`Aborted loading ${url}`), { name: 'AbortError' }));
      };
      externalSignal?.addEventListener?.('abort', onExternalAbort, { once: true });

      try {
        const res = await this.fetchImpl(url, {
          signal: controller.signal,
          credentials: options.credentials ?? 'same-origin'
        });
        if (!res.ok) {
          throw createHttpError(url, res.status, res.statusText);
        }
        return await this._readStreamWithProgress(res, phaseLabel, onProgress, controller.signal);
      } catch (err) {
        const effectiveErr = timedOut && !isTimeoutError(err)
          ? Object.assign(new Error(`Timeout after ${timeoutMs}ms loading ${url}`), { name: 'TimeoutError', cause: err })
          : err;
        lastError = effectiveErr;

        // Never retry caller-initiated cancellation or non-retryable HTTP 4xx errors.
        if (externalSignal?.aborted || (isAbortError(effectiveErr) && !timedOut)) {
          throw effectiveErr;
        }
        if (typeof effectiveErr?.retryable === 'boolean' && !effectiveErr.retryable) {
          throw effectiveErr;
        }
        if (attempt + 1 >= maxAttempts) {
          break;
        }
        const delayMs = baseDelayMs * (2 ** attempt);
        if (delayMs > 0) {
          await this.sleepImpl(delayMs, externalSignal);
        }
      } finally {
        clearTimeout(timer);
        externalSignal?.removeEventListener?.('abort', onExternalAbort);
      }
    }

    throw lastError || new Error(`AssetLoader: failed to load ${url}`);
  }

  async fetchText(relPath, options = {}) {
    const bytes = await this.fetchBytes(relPath, options);
    return TEXT_DECODER.decode(bytes);
  }

  async fetchJson(relPath, options = {}) {
    const text = await this.fetchText(relPath, options);
    return JSON.parse(text);
  }

  async loadProbes(runId = 'fjord', options = {}) {
    const cfg = RUN_CONFIGS[runId] || RUN_CONFIGS.fjord;
    const jsonPath = options.probesJson ?? cfg.probesJson;
    const raw = await this.fetchJson(jsonPath, {
      ...options,
      phaseLabel: options.phaseLabel ?? `probes:${cfg.id}`
    });
    return decodeProbesJson(raw);
  }

  async loadPilot(options = {}) {
    const jsonPath = options.pilotJson ?? 'assets/pilot.json';
    const manifest = await this.fetchJson(jsonPath, {
      ...options,
      phaseLabel: options.phaseLabel ? `${options.phaseLabel}:meta` : 'pilot:meta'
    });
    const binPath = options.pilotBin ?? manifest.bin ?? manifest.binary ?? 'assets/pilot.bin';
    const bytes = await this.fetchBytes(binPath, {
      ...options,
      phaseLabel: options.phaseLabel ?? 'pilot:bin'
    });
    const sliced = sliceBinarySections(bytes, manifest);
    const v3Extra = sliceOptionalPilotBuffers(sliced.rawBuffer, manifest, sliced.sections);
    const v3Sections = Object.keys(v3Extra).length ? { ...sliced.sections, ...v3Extra } : sliced.sections;
    const pilotObj = {
      ...v3Sections,
      vertexCount: manifest.vertexCount ?? (sliced.sections.rest ? (sliced.sections.rest.length / 4) | 0 : 0),
      cageCount: manifest.cageCount ?? (sliced.sections.cageNodes ? (sliced.sections.cageNodes.length / 4) | 0 : 0),
      anchor: manifest.anchor ?? null,
      meta: sliced.meta,
      sections: v3Sections
    };
    // non-circular alias for main.js (`loaded.pilot.mesh`): every section incl. prtBasis / wrinkleFrame
    pilotObj.mesh = { meta: sliced.meta, ...v3Sections, vertexCount: pilotObj.vertexCount, cageCount: pilotObj.cageCount, anchor: pilotObj.anchor };
    return pilotObj;
  }

  async loadWorld(runId = 'fjord', options = {}) {
    const cfg = RUN_CONFIGS[runId] || RUN_CONFIGS.fjord;
    const jsonPath = options.worldJson ?? cfg.worldJson;
    const manifest = await this.fetchJson(jsonPath, {
      ...options,
      phaseLabel: options.phaseLabel ? `${options.phaseLabel}:meta` : `world:${cfg.id}:meta`
    });
    const binPath = options.worldBin ?? manifest.bin ?? manifest.binary ?? cfg.worldBin;
    const bytes = await this.fetchBytes(binPath, {
      ...options,
      phaseLabel: options.phaseLabel ?? `world:${cfg.id}:bin`
    });
    const sliced = sliceBinarySections(bytes, manifest);
    return {
      ...sliced.sections,
      bin: sliced.rawBuffer,
      json: sliced.meta,
      meta: sliced.meta,
      sections: sliced.sections
    };
  }

  async loadImageBitmap(relPath, options = {}) {
    if (typeof this.createImageBitmapImpl !== 'function') {
      throw new Error('AssetLoader: createImageBitmap is not available in this runtime');
    }
    const bytes = await this.fetchBytes(relPath, {
      ...options,
      phaseLabel: options.phaseLabel ?? `tex:${relPath}`
    });
    const mimeType = options.mimeType ?? inferMimeType(relPath);
    const blob = new Blob([bytes], { type: mimeType });
    const bitmapOptions = {
      ...(options.bitmapOptions || {}),
      colorSpaceConversion: 'none',
      premultiplyAlpha: options.premultiplyAlpha ?? 'none'
    };
    return this.createImageBitmapImpl(blob, bitmapOptions);
  }

  /**
   * Stream and concatenate a chunked binary resource into a single ArrayBuffer.
   * Accepts either an array of relative chunk paths or `{ chunks, totalBytes? }`.
   */
  async loadChunkedBinary(chunksMeta, options = {}) {
    const chunkList = Array.isArray(chunksMeta)
      ? chunksMeta
      : (Array.isArray(chunksMeta?.chunks) ? chunksMeta.chunks : (chunksMeta?.bin ? [chunksMeta.bin] : []));
    if (!chunkList.length) {
      throw new TypeError('AssetLoader.loadChunkedBinary: expected non-empty chunk list');
    }
    const declaredTotal = !Array.isArray(chunksMeta) && Number.isFinite(chunksMeta?.totalBytes) ? chunksMeta.totalBytes : 0;
    const onProgress = options.onProgress ?? this.onProgress;
    const phaseLabel = options.phaseLabel ?? 'chunks';

    let totalLoaded = 0;
    let estTotal = declaredTotal;
    const parts = [];
    for (let i = 0; i < chunkList.length; i++) {
      const rel = chunkList[i];
      let chunkLoaded = 0;
      const chunkBytes = await this.fetchBytes(rel, {
        ...options,
        phaseLabel: `${phaseLabel}[${i + 1}/${chunkList.length}]`,
        onProgress: onProgress
          ? (loaded, total, label) => {
              const delta = loaded - chunkLoaded;
              chunkLoaded = loaded;
              totalLoaded += delta;
              if (!declaredTotal && total > 0 && loaded === delta) estTotal += total;
              onProgress(totalLoaded, Math.max(estTotal, totalLoaded), label);
            }
          : null
      });
      parts.push(chunkBytes);
    }

    const byteLength = parts.reduce((sum, p) => sum + p.byteLength, 0);
    if (declaredTotal > 0 && byteLength < declaredTotal) {
      throw new RangeError(
        `AssetLoader.loadChunkedBinary: truncated binary (${byteLength} bytes < declared ${declaredTotal} bytes)`
      );
    }
    if (parts.length === 1) {
      const p = parts[0];
      return p.byteOffset === 0 && p.byteLength === p.buffer.byteLength
        ? p.buffer
        : p.buffer.slice(p.byteOffset, p.byteOffset + p.byteLength);
    }
    const merged = new Uint8Array(byteLength);
    let offset = 0;
    for (const p of parts) {
      merged.set(p, offset);
      offset += p.byteLength;
    }
    return merged.buffer;
  }

  /**
   * Load an array of texture paths as ImageBitmaps with colorSpaceConversion:'none' & premultiplyAlpha:'none'.
   */
  async loadImageBitmapArray(paths, options = {}) {
    if (!Array.isArray(paths) || paths.length === 0) return [];
    const label = options.phaseLabel ?? 'texArr';
    return Promise.all(
      paths.map((rel, i) => this.loadImageBitmap(rel, {
        ...options,
        phaseLabel: `${label}[${i + 1}/${paths.length}]`
      }))
    );
  }

  /**
   * Stream a `wingrenderer-v2` 6-layer photogrammetry world pack when `manifest.v2` is present.
   * Shared prototypes + PBR texture arrays are cached on the loader across `switchRun` calls.
   */
  async loadV2WorldPack(manifest, runId = 'fjord', options = {}) {
    const v2 = manifest?.v2;
    if (!v2 || typeof v2 !== 'object') {
      // v3-only manifests still get their suit art (backwards compatible: null when neither v2 nor v3PilotArt exists)
      return this.loadV3PilotArt(manifest, options);
    }

    const cfg = RUN_CONFIGS[runId] || RUN_CONFIGS.fjord;
    const protoCache = options.prototypesCache ?? (this._v2ProtoCache ??= { data: null });
    const texCache = options.texturesCache ?? (this._v2TexCache ??= { data: null });
    const fileSize = (rel) => manifest?.files?.[rel]?.bytes ?? 0;

    // 1. Prototypes (json + chunked bin) — cached across runs
    const loadPrototypes = async () => {
      if (protoCache.data) return protoCache.data;
      const protoMeta = v2.prototypes || {};
      const jsonPath = protoMeta.json ?? cfg.prototypesJson;
      const chunks = Array.isArray(protoMeta.chunks) && protoMeta.chunks.length
        ? protoMeta.chunks
        : (protoMeta.bin ? [protoMeta.bin] : []);
      if (!jsonPath || !chunks.length) {
        throw new Error('AssetLoader.loadV2WorldPack: manifest.v2.prototypes missing json/chunks');
      }
      const totalBytes = protoMeta.totalBytes ?? chunks.reduce((acc, c) => acc + fileSize(c), 0);
      const [json, bin] = await Promise.all([
        this.fetchJson(jsonPath, { ...options, phaseLabel: 'v2:prototypes:meta' }),
        this.loadChunkedBinary({ chunks, totalBytes }, { ...options, phaseLabel: 'v2:prototypes' })
      ]);
      protoCache.data = { json, bin };
      return protoCache.data;
    };

    // 2. Shared 6-layer photogrammetry PBR texture arrays — cached across runs
    const loadSharedTextures = async () => {
      if (texCache.data) return texCache.data;
      const t = v2.textures || {};
      const [cliffAlb, cliffNrm, propAlb, propNrm, foliageAlb, foliageNrm] = await Promise.all([
        this.loadImageBitmapArray(t.cliffAlbArr || [], { ...options, phaseLabel: 'v2:cliffAlb' }),
        this.loadImageBitmapArray(t.cliffNrmArr || [], { ...options, phaseLabel: 'v2:cliffNrm' }),
        this.loadImageBitmapArray(t.propAlbArr || [], { ...options, phaseLabel: 'v2:propAlb' }),
        this.loadImageBitmapArray(t.propNrmArr || [], { ...options, phaseLabel: 'v2:propNrm' }),
        this.loadImageBitmapArray(t.foliageAlbArr || [], { ...options, phaseLabel: 'v2:foliageAlb' }),
        this.loadImageBitmapArray(t.foliageNrmArr || [], { ...options, phaseLabel: 'v2:foliageNrm' })
      ]);
      texCache.data = { cliffAlb, cliffNrm, propAlb, propNrm, foliageAlb, foliageNrm };
      return texCache.data;
    };

    // 3. Per-run instances (json + bin/chunks) and prefiltered HDRI atlas
    const loadRunInstances = async () => {
      const instMeta = v2.instances?.[runId] || { json: cfg.instancesJson, bin: cfg.instancesBin };
      const jsonPath = instMeta.json ?? cfg.instancesJson;
      const chunks = Array.isArray(instMeta.chunks) && instMeta.chunks.length
        ? instMeta.chunks
        : [instMeta.bin ?? cfg.instancesBin];
      const totalBytes = instMeta.totalBytes ?? chunks.reduce((acc, c) => acc + fileSize(c), 0);
      const [json, bin] = await Promise.all([
        this.fetchJson(jsonPath, { ...options, phaseLabel: `v2:${runId}:instances:meta` }),
        this.loadChunkedBinary({ chunks, totalBytes }, { ...options, phaseLabel: `v2:${runId}:instances` })
      ]);
      return { json, bin };
    };

    const envPath = v2.textures?.envPrefiltered?.[runId] ?? cfg.envTex;
    const [prototypes, sharedTex, instances, envTex, suitArt] = await Promise.all([
      loadPrototypes(),
      loadSharedTextures(),
      loadRunInstances(),
      envPath
        ? this.loadImageBitmap(envPath, { ...options, phaseLabel: `v2:${runId}:env` })
        : Promise.resolve(null),
      this.loadV3PilotArt(manifest, options)
    ]);

    const pack = {
      prototypes,
      instances,
      envTex,
      cliffAlb: sharedTex.cliffAlb,
      cliffNrm: sharedTex.cliffNrm,
      propAlb: sharedTex.propAlb,
      propNrm: sharedTex.propNrm,
      foliageAlb: sharedTex.foliageAlb,
      foliageNrm: sharedTex.foliageNrm
    };
    if (suitArt) {
      pack.suitArtAlbBitmaps = suitArt.suitArtAlbBitmaps;
      pack.suitArtNrmBitmaps = suitArt.suitArtNrmBitmaps;
    }
    return pack;
  }

  /**
   * v3 pilot suit art: `manifest.v3PilotArt = { alb: [5 pngs], nrm: [5 pngs] }` is decoded in parallel into
   * `suitArtAlbBitmaps` / `suitArtNrmBitmaps` (colorSpaceConversion:'none', premultiplyAlpha:'none') and cached on the
   * loader so `switchRun` never re-decodes them. Returns null when `manifest.v3PilotArt` is absent (100% backwards compatible).
   */
  async loadV3PilotArt(manifest, options = {}) {
    const art = manifest?.v3PilotArt;
    if (!art || typeof art !== 'object') return null;
    const albPaths = Array.isArray(art.alb) ? art.alb : [];
    const nrmPaths = Array.isArray(art.nrm) ? art.nrm : [];
    if (!albPaths.length && !nrmPaths.length) return null;
    const cache = options.suitArtCache ?? (this._v3ArtCache ??= { promise: null, key: '' });
    const key = JSON.stringify([albPaths, nrmPaths]);
    if (!cache.promise || cache.key !== key) {
      cache.key = key;
      cache.promise = Promise.all([
        this.loadImageBitmapArray(albPaths, { ...options, phaseLabel: 'v3:suitAlb' }),
        this.loadImageBitmapArray(nrmPaths, { ...options, phaseLabel: 'v3:suitNrm' })
      ]).then(([suitArtAlbBitmaps, suitArtNrmBitmaps]) => ({ suitArtAlbBitmaps, suitArtNrmBitmaps }));
      cache.promise.catch(() => { if (cache.key === key) cache.promise = null; });
    }
    return cache.promise;
  }

  /**
   * Convenience orchestration: manifest + probes + pilot + world (+ v2 world pack incl. v3 suit art) for one run.
   * The manifest, the shared v2 prototype/texture bitmaps and the v3 suit-art bitmaps stay cached for `switchRun`.
   */
  async loadAssets(runId = 'fjord', options = {}) {
    const manifest = options.manifest
      ?? await this.fetchJson(options.manifestJson ?? 'assets/manifest.json', { ...options, phaseLabel: 'manifest' });
    this._manifest = manifest;
    const sub = { ...options };
    delete sub.manifest;
    delete sub.manifestJson;
    const [probes, pilot, world, v2] = await Promise.all([
      this.loadProbes(runId, sub),
      this.loadPilot(sub),
      this.loadWorld(runId, sub),
      this.loadV2WorldPack(manifest, runId, sub)
    ]);
    return { manifest, runId, probes, pilot, world, v2 };
  }

  /** Load only the per-run pieces (probes, world, v2 instances); shared bitmaps / suit art come from the caches. */
  async switchRun(runId = 'fjord', options = {}) {
    const manifest = options.manifest ?? this._manifest
      ?? await this.fetchJson(options.manifestJson ?? 'assets/manifest.json', { ...options, phaseLabel: 'manifest' });
    this._manifest = manifest;
    const sub = { ...options };
    delete sub.manifest;
    delete sub.manifestJson;
    const [probes, world, v2] = await Promise.all([
      this.loadProbes(runId, sub),
      this.loadWorld(runId, sub),
      this.loadV2WorldPack(manifest, runId, sub)
    ]);
    return { manifest, runId, probes, world, v2 };
  }
}

/** Module-level convenience: `await loadAssets('fjord', { baseUri })`. */
export async function loadAssets(runId = 'fjord', options = {}) {
  const { loader: given, ...rest } = options;
  const loader = given ?? new AssetLoader(rest);
  return loader.loadAssets(runId, rest);
}
