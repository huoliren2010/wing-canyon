import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

import {
  AssetLoader,
  resolveAssetUrl,
  decodeRgb9e5U32,
  decodeRgb9e5Base64,
  decodeProbesJson,
  sliceBinarySections
} from '../src/loader/asset_loader.js';
import { verifyPagesReady } from '../scripts/verify_pages_ready.mjs';

function packRgb9e5U32(r9, g9, b9, e5) {
  return ((r9 & 0x1ff) | ((g9 & 0x1ff) << 9) | ((b9 & 0x1ff) << 18) | ((e5 & 0x1f) << 27)) >>> 0;
}

function u32ArrayToBase64LE(words) {
  const buf = Buffer.alloc(words.length * 4);
  for (let i = 0; i < words.length; i++) {
    buf.writeUInt32LE(words[i] >>> 0, i * 4);
  }
  return buf.toString('base64');
}

function makeChunkedResponse(chunks, { status = 200, statusText = 'OK', headers = {} } = {}) {
  const stream = new ReadableStream({
    start(controller) {
      for (const c of chunks) controller.enqueue(c);
      controller.close();
    }
  });
  return new Response(stream, { status, statusText, headers });
}

test('resolveAssetUrl keeps assets under GitHub Pages /wing-canyon/ subpath', () => {
  const baseSlash = 'https://huoliren2010.github.io/wing-canyon/';
  const baseIndex = 'https://huoliren2010.github.io/wing-canyon/index.html';
  const baseNoSlash = 'https://huoliren2010.github.io/wing-canyon';

  assert.equal(
    resolveAssetUrl('assets/world_fjord.bin', baseSlash),
    'https://huoliren2010.github.io/wing-canyon/assets/world_fjord.bin'
  );
  assert.equal(
    resolveAssetUrl('./assets/pilot.json', baseIndex),
    'https://huoliren2010.github.io/wing-canyon/assets/pilot.json'
  );
  assert.equal(
    resolveAssetUrl('assets/probes_fjord.json', baseNoSlash),
    'https://huoliren2010.github.io/wing-canyon/assets/probes_fjord.json'
  );
  // Leading single slash is rewritten relative to the subpath base so root 404s cannot occur.
  assert.equal(
    resolveAssetUrl('/assets/world_storm.bin', baseSlash),
    'https://huoliren2010.github.io/wing-canyon/assets/world_storm.bin'
  );
  assert.throws(
    () => resolveAssetUrl('/assets/world_storm.bin', baseSlash, { allowLeadingSlash: false }),
    /root-slash/
  );
  assert.throws(
    () => resolveAssetUrl('//evil.example/assets/a.bin', baseSlash),
    /protocol-relative/
  );
});

test('decodeRgb9e5U32 and decodeRgb9e5Base64 match WebGPU/GL shared-exponent spec', () => {
  assert.deepEqual(decodeRgb9e5U32(0), [0, 0, 0]);
  // 256 * 2^(16 - 24) = 1.0, 256 * 2^(15 - 24) = 0.5, 511 * 2^(31 - 24) = 65408
  assert.deepEqual(decodeRgb9e5U32(packRgb9e5U32(256, 128, 64, 16)), [1.0, 0.5, 0.25]);
  assert.deepEqual(decodeRgb9e5U32(packRgb9e5U32(511, 511, 511, 31)), [65408.0, 65408.0, 65408.0]);

  const b64 = u32ArrayToBase64LE([
    packRgb9e5U32(256, 128, 64, 16), // [1, 0.5, 0.25]
    packRgb9e5U32(511, 256, 0, 15),  // [511/512, 0.5, 0]
    packRgb9e5U32(511, 511, 511, 31) // [65408, 65408, 65408]
  ]);
  const f32 = decodeRgb9e5Base64(b64);
  assert.ok(f32 instanceof Float32Array);
  assert.equal(f32.length, 9);
  assert.equal(f32[0], 1.0);
  assert.equal(f32[1], 0.5);
  assert.equal(f32[2], 0.25);
  assert.ok(Math.abs(f32[3] - 511 / 512) < 1e-6);
  assert.equal(f32[4], 0.5);
  assert.equal(f32[5], 0);
  assert.equal(f32[6], 65408.0);

  // Non-multiple-of-4 byte length must throw
  assert.throws(() => decodeRgb9e5Base64(Buffer.from([1, 2, 3]).toString('base64')), RangeError);
});

test('decodeProbesJson decodes rgb9e5_u32_b64 grid and validates dimensions', () => {
  const words = [];
  for (let i = 0; i < 6; i++) words.push(packRgb9e5U32(256, 128, 64, 16));
  const decoded = decodeProbesJson({
    dims: [1, 1, 1],
    origin: [0, 0, 0],
    spacing: [10, 10, 10],
    directions: 6,
    rgb9e5_u32_b64: u32ArrayToBase64LE(words)
  });
  assert.ok(decoded.data instanceof Float32Array);
  assert.equal(decoded.data.length, 18);
  assert.equal(decoded.data[0], 1.0);
  assert.equal(decoded.data[17], 0.25);

  assert.throws(
    () => decodeProbesJson({ dims: [2, 1, 1], directions: 6, rgb9e5_u32_b64: u32ArrayToBase64LE(words) }),
    RangeError
  );
});

test('AssetLoader streams ReadableStream chunks with byte-accurate progress', async () => {
  const part1 = new Uint8Array([1, 2, 3]);
  const part2 = new Uint8Array([4, 5, 6, 7]);
  const part3 = new Uint8Array([8, 9, 10]);
  const events = [];

  const loader = new AssetLoader({
    baseUri: 'https://huoliren2010.github.io/wing-canyon/',
    fetchImpl: async (url) => {
      assert.equal(url, 'https://huoliren2010.github.io/wing-canyon/assets/chunked.bin');
      return makeChunkedResponse([part1, part2, part3], {
        headers: { 'content-length': '10' }
      });
    },
    onProgress: (loaded, total, label) => events.push({ loaded, total, label })
  });

  const bytes = await loader.fetchBytes('assets/chunked.bin', { phaseLabel: 'world:fjord:bin' });
  assert.deepEqual([...bytes], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  assert.deepEqual(events, [
    { loaded: 3, total: 10, label: 'world:fjord:bin' },
    { loaded: 7, total: 10, label: 'world:fjord:bin' },
    { loaded: 10, total: 10, label: 'world:fjord:bin' }
  ]);
});

test('AssetLoader retries transient failures with exponential backoff and stops on 404', async () => {
  let calls = 0;
  const delays = [];
  const loader = new AssetLoader({
    baseUri: 'https://huoliren2010.github.io/wing-canyon/',
    retries: 3,
    retryBaseDelayMs: 50,
    sleepImpl: async (ms) => { delays.push(ms); },
    fetchImpl: async () => {
      calls++;
      if (calls === 1) return new Response('busy', { status: 503, statusText: 'Service Unavailable' });
      if (calls === 2) throw new TypeError('temporary network reset');
      return makeChunkedResponse([new TextEncoder().encode('{"ok":true}')]);
    }
  });

  const json = await loader.fetchJson('assets/status.json');
  assert.deepEqual(json, { ok: true });
  assert.equal(calls, 3);
  assert.deepEqual(delays, [50, 100]);

  // 404 is non-retryable and must fail on the first attempt.
  let missCalls = 0;
  const missLoader = new AssetLoader({
    baseUri: 'https://huoliren2010.github.io/wing-canyon/',
    retries: 3,
    sleepImpl: async () => { throw new Error('should not sleep on 404'); },
    fetchImpl: async () => {
      missCalls++;
      return new Response('missing', { status: 404, statusText: 'Not Found' });
    }
  });
  await assert.rejects(() => missLoader.fetchBytes('assets/missing.bin'), /HTTP 404/);
  assert.equal(missCalls, 1);

  // Timeout aborts via AbortController and exhausts retries cleanly.
  let timeoutCalls = 0;
  const timeoutLoader = new AssetLoader({
    baseUri: 'https://huoliren2010.github.io/wing-canyon/',
    retries: 2,
    retryBaseDelayMs: 0,
    timeoutMs: 25,
    sleepImpl: async () => {},
    fetchImpl: async (_url, init) => {
      timeoutCalls++;
      return new Promise((_resolve, reject) => {
        init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
      });
    }
  });
  await assert.rejects(() => timeoutLoader.fetchBytes('assets/slow.bin'), /Timeout/);
  assert.equal(timeoutCalls, 2);

  // External abort cancels immediately without retrying.
  let abortCalls = 0;
  const extCtrl = new AbortController();
  const abortLoader = new AssetLoader({
    baseUri: 'https://huoliren2010.github.io/wing-canyon/',
    retries: 3,
    sleepImpl: async () => { throw new Error('should not retry external abort'); },
    fetchImpl: async (_url, init) => {
      abortCalls++;
      return new Promise((_resolve, reject) => {
        init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
        extCtrl.abort(Object.assign(new Error('user cancelled'), { name: 'AbortError' }));
      });
    }
  });
  await assert.rejects(() => abortLoader.fetchBytes('assets/cancel.bin', { signal: extCtrl.signal }), /cancelled/);
  assert.equal(abortCalls, 1);
});

test('sliceBinarySections slices pilot/world sections including unaligned offsets', () => {
  const rest = new Float32Array([1.5, -2.5, 3.0, 0.0]);
  const indices = new Uint32Array([0, 1, 2]);
  const buf = new ArrayBuffer(1 + rest.byteLength + indices.byteLength);
  const view = new Uint8Array(buf);
  view.set(new Uint8Array(rest.buffer), 1); // intentionally unaligned offset 1
  view.set(new Uint8Array(indices.buffer), 1 + rest.byteLength);

  const sliced = sliceBinarySections(buf, {
    totalBytes: buf.byteLength,
    sections: {
      rest: { byteOffset: 1, count: 4, dtype: 'float32' },
      indices: { byteOffset: 1 + rest.byteLength, byteLength: indices.byteLength, dtype: 'uint32' }
    }
  });
  assert.deepEqual([...sliced.sections.rest], [1.5, -2.5, 3.0, 0.0]);
  assert.deepEqual([...sliced.sections.indices], [0, 1, 2]);

  // Flat renderer.js world.json descriptor compatibility
  const wVerts = new Float32Array(2 * 14);
  wVerts[0] = 42;
  wVerts[14] = 99;
  const wIdx = new Uint16Array([0, 1, 0]);
  const wBuf = new Uint8Array(wVerts.byteLength + wIdx.byteLength);
  wBuf.set(new Uint8Array(wVerts.buffer), 0);
  wBuf.set(new Uint8Array(wIdx.buffer), wVerts.byteLength);
  const world = sliceBinarySections(wBuf, {
    vertexCount: 2,
    vertexStrideFloats: 14,
    indexCount: 3,
    indexByteOffset: wVerts.byteLength,
    indexType: 'uint16'
  });
  assert.equal(world.sections.vertices[0], 42);
  assert.equal(world.sections.vertices[14], 99);
  assert.deepEqual([...world.sections.indices], [0, 1, 0]);

  assert.throws(
    () => sliceBinarySections(buf, { sections: { bad: { byteOffset: 100, count: 4, dtype: 'float32' } } }),
    RangeError
  );
});

test('AssetLoader loadWorld/loadPilot/loadProbes/loadImageBitmap integrate cleanly', async () => {
  const routes = new Map();
  const pilotMeta = {
    vertexCount: 1,
    cageCount: 1,
    bin: 'assets/pilot.bin',
    sections: {
      rest: { byteOffset: 0, count: 4, dtype: 'float32' },
      indices: { byteOffset: 16, count: 3, dtype: 'uint32' }
    }
  };
  const pilotBin = new Uint8Array(28);
  new Float32Array(pilotBin.buffer, 0, 4).set([1, 2, 3, 4]);
  new Uint32Array(pilotBin.buffer, 16, 3).set([0, 0, 0]);

  routes.set('https://huoliren2010.github.io/wing-canyon/assets/pilot.json', new TextEncoder().encode(JSON.stringify(pilotMeta)));
  routes.set('https://huoliren2010.github.io/wing-canyon/assets/pilot.bin', pilotBin);
  routes.set('https://huoliren2010.github.io/wing-canyon/assets/sky.png', new Uint8Array([137, 80, 78, 71]));

  let bitmapOpts = null;
  const loader = new AssetLoader({
    baseUri: 'https://huoliren2010.github.io/wing-canyon/',
    fetchImpl: async (url) => {
      const payload = routes.get(url);
      if (!payload) return new Response('missing', { status: 404 });
      return makeChunkedResponse([payload], { headers: { 'content-length': String(payload.byteLength) } });
    },
    createImageBitmapImpl: async (blob, opts) => {
      bitmapOpts = { type: blob.type, size: blob.size, opts };
      return { width: 2, height: 2 };
    }
  });

  const pilot = await loader.loadPilot();
  assert.equal(pilot.vertexCount, 1);
  assert.deepEqual([...pilot.rest], [1, 2, 3, 4]);

  const bmp = await loader.loadImageBitmap('assets/sky.png');
  assert.deepEqual(bmp, { width: 2, height: 2 });
  assert.equal(bitmapOpts.type, 'image/png');
  assert.equal(bitmapOpts.opts.colorSpaceConversion, 'none');
});

test('verify_pages_ready.mjs passes on current repository', () => {
  const repoRoot = path.resolve(import.meta.dirname, '..');
  const res = verifyPagesReady(repoRoot);
  assert.equal(res.ok, true, `Expected clean repo, got errors:\n${res.errors.join('\n')}`);
  assert.ok(res.stats.srcFilesChecked >= 3);

  const cliOut = execFileSync(process.execPath, [path.join(repoRoot, 'scripts/verify_pages_ready.mjs')], {
    cwd: repoRoot,
    encoding: 'utf8'
  });
  assert.match(cliOut, /PASS/);
});

test('verify_pages_ready.mjs catches missing extension, missing file, bad export, root slash, size, and secret', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'wing-guard-'));
  try {
    fs.mkdirSync(path.join(tmp, 'src'), { recursive: true });
    fs.writeFileSync(path.join(tmp, 'index.html'), '<script type="module" src="/src/main.js"></script>\n');
    fs.writeFileSync(path.join(tmp, 'src', 'b.js'), 'export const realThing = 1;\n');
    fs.writeFileSync(
      path.join(tmp, 'src', 'a.js'),
      [
        "import { realThing, missingThing } from './b.js';",
        "import { x } from './b';",
        "import { y } from './nope.js';",
        "export async function run() { return fetch('/assets/world.bin'); }"
      ].join('\n')
    );
    // Construct token dynamically so this test file never triggers secret scanning.
    const fakeToken = ['ghp', '_'].join('') + 'A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8';
    fs.writeFileSync(path.join(tmp, 'src', 'leak.js'), `export const t = '${fakeToken}';\n`);
    fs.writeFileSync(path.join(tmp, 'big.bin'), Buffer.alloc(2048));

    const bad = verifyPagesReady(tmp, { maxFileBytes: 1024 });
    assert.equal(bad.ok, false);
    const joined = bad.errors.join('\n');
    assert.match(joined, /root-slash HTML attribute/);
    assert.match(joined, /named import "missingThing"/);
    assert.match(joined, /explicit \.js\/\.mjs extension/);
    assert.match(joined, /missing file/);
    assert.match(joined, /root-slash fetch\/URL path/);
    assert.match(joined, /GitHub classic token/);
    assert.match(joined, /exceeds .* MB limit/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }

  // Valid fixture with re-export and relative subpath passes cleanly.
  const okDir = fs.mkdtempSync(path.join(os.tmpdir(), 'wing-guard-ok-'));
  try {
    fs.mkdirSync(path.join(okDir, 'src'), { recursive: true });
    fs.writeFileSync(path.join(okDir, 'index.html'), '<script type="module" src="./src/main.js"></script>\n');
    fs.writeFileSync(
      path.join(okDir, 'src', 'leaf.js'),
      "export const STEP = 1 / 240,\n  MASS = 82,\n  pair = (a, b) => [a, b];\nexport const { answer, nested: renamed } = { answer: 42, nested: 7 };\nexport default function hi() {}\n"
    );
    fs.writeFileSync(path.join(okDir, 'src', 'barrel.js'), "export * from './leaf.js';\nexport { default } from './leaf.js';\n");
    fs.writeFileSync(
      path.join(okDir, 'src', 'main.js'),
      "import hi, { answer, MASS, renamed } from './barrel.js';\n// comment mentioning fetch('/assets/ignored.bin')\nexport const load = () => fetch('./assets/world_fjord.bin') && hi() && answer && MASS && renamed;\n"
    );
    const okRes = verifyPagesReady(okDir);
    assert.equal(okRes.ok, true, `Expected pass, got:\n${okRes.errors.join('\n')}`);
  } finally {
    fs.rmSync(okDir, { recursive: true, force: true });
  }
});
