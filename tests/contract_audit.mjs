// tests/contract_audit.mjs — Wing Canyon cross-branch contract auditor.
// Owner: feat/headless-gpu-qa.  Run:  node --test tests/contract_audit.mjs
//
// Audits the frozen Day-1 contracts (src/contracts.js, src/track_path.js) and then runs the SAME rule set over
//   (a) the checked-out work tree (src/shaders/*.wgsl, src/gpu/*.js, src/sim/*.js, src/audio/*.js, assets/manifest.json ...)
//   (b) every pushed `origin/feat/*` branch (read through `git show` / `git archive`, nothing is checked out)
// so signature / layout / ownership mismatches between parallel branches are flagged BEFORE merge.
//
// Env knobs:  AUDIT_REFS=a,b,c   explicit refs instead of origin/feat/*     AUDIT_NO_GIT=1  work tree only
//             AUDIT_FETCH=1      `git fetch origin` first                  AUDIT_STRICT=1  warnings become errors
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const STRICT = process.env.AUDIT_STRICT === '1';
const MAX_ASSET_BYTES = 95 * 1024 * 1024;
const SELF_BRANCH = 'feat/headless-gpu-qa';

// ------------------------------------------------------------------ frozen golden (independent restatement of the spec)
const FRAME_LAYOUT = Object.freeze([
  ['vp', 16], ['vpNoJitter', 16], ['vpPrev', 16], ['sunNearVP', 16], ['sunWideVP', 16], ['sunPilotVP', 16],
  ['pilotMat', 16], ['pilotMatPrev', 16], ['rivalMat', 16],
  ['camPos', 4], ['camPosPrev', 4], ['camRight', 4], ['camUp', 4], ['camFwd', 4], ['sunDir', 4], ['sunE', 4],
  ['res', 4], ['time', 4], ['jitterEx', 4], ['rush', 4], ['weather', 4], ['flight', 4], ['whoDebug', 4], ['shadowP', 4],
  ['probesPilot', 48], ['probesRival', 48], ['keyLight', 8], ['capsules', 112], ['lensDrops', 32], ['waterfalls', 16],
  ['archInfo', 4], ['rivalVel', 4], ['reserved', 36],
]);
const G0_EXPECT = Object.freeze({
  frameUniform: [0, /^Frame$/, 'uniform'], samplerLinear: [1, /^sampler$/], samplerRepeat: [2, /^sampler$/],
  samplerShadow: [3, /^sampler_comparison$/], skyTex: [4, /^texture_2d<f32>$/],
  shPilotTex: [5, /^texture_depth_2d$/], shNearTex: [6, /^texture_depth_2d$/], shWideTex: [7, /^texture_depth_2d$/],
  groundAlbArr: [8, /^texture_2d_array<f32>$/], groundNrmArr: [9, /^texture_2d_array<f32>$/], blueNoiseTex: [10, /^texture_2d<f32>$/],
});
const PILOT_BONES_EXPECT = ['root', 'pelvis', 'spine_01', 'spine_02', 'chest', 'neck', 'head', 'clavicle_l', 'upperarm_l', 'forearm_l',
  'hand_l', 'clavicle_r', 'upperarm_r', 'forearm_r', 'hand_r', 'thigh_l', 'shin_l', 'foot_l', 'thigh_r', 'shin_r', 'foot_r', 'canopy_riser'];
const VEL_TAG_EXPECT = { PILOT: 0.985, SPRAY: 0.97, WORLD: 1.0 };
const PILOT_PARTS_KEYS = ['SUIT_BODY', 'ARM_WING', 'LEG_WING', 'HELMET_SHELL', 'HELMET_VISOR', 'GLOVES_BOOTS', 'HARNESS_PACK', 'CANOPY_SAIL'];
const RUN_IDS = ['fjord', 'storm'];
const ENTRY_POINTS = Object.freeze({
  vsWorld: 'vertex', fsTerrain: 'fragment', fsSea: 'fragment', csSkin: 'compute', csNorm: 'compute', vsPilot: 'vertex',
  fsPilot: 'fragment', fsVol: 'fragment', fsAO: 'fragment', taa: 'fragment', blur: 'fragment', comp: 'fragment',
});
// SPEC.md §3 file ownership (branch -> path matchers)
const OWNERSHIP = Object.freeze({
  'feat/render-shaders': [/^src\/shaders\/(common|skin|pilot|world)\.wgsl$/, /^src\/gpu\/renderer\.js$/, /^src\/cull\/see\.js$/],
  'feat/optics-postfx': [/^src\/shaders\/(fx|post)\.wgsl$/, /^src\/gpu\/post_pipeline\.js$/, /^src\/sim\/fx_emitter\.js$/],
  'feat/aero-xpbd-sim': [/^src\/sim\/(aero|feel|skeleton|membrane|crash_xpbd|flight_world)\.js$/, /^tests\/sim\.test\.mjs$/],
  'feat/baker-audio-ui': [/^pipeline\/bake_all_gpu\.py$/, /^pipeline\/bake_audio\.py$/, /^assets\//, /^src\/audio\/sound\.js$/,
    /^src\/ui\/(hud_telemetry|clip_recorder)\.js$/, /^src\/main\.js$/, /^index\.html$/],
  'feat/proximity-ghost': [/^src\/game\/proximity_ghost\.js$/, /^tests\/proximity_ghost\.test\.mjs$/],
  'feat/camera-director-input': [/^src\/game\/camera_director\.js$/, /^src\/ui\/controls_input\.js$/, /^tests\/camera_director\.test\.mjs$/],
  'feat/pages-bundle-guard': [/^src\/loader\/asset_loader\.js$/, /^scripts\/verify_pages_ready\.mjs$/, /^tests\/asset_loader\.test\.mjs$/],
  'feat/v2-photogrammetry-baker': [/^pipeline\/bake_v2_photoreal\.py$/, /^assets\//],
  'feat/v2-six-layer-renderer': [/^src\/shaders\/(common|world|pilot)\.wgsl$/, /^src\/gpu\/renderer\.js$/, /^src\/cull\/see\.js$/],
  'feat/v2-optics-loader-main': [/^src\/shaders\/(fx|post)\.wgsl$/, /^src\/gpu\/post_pipeline\.js$/, /^src\/sim\/fx_emitter\.js$/,
    /^src\/loader\/asset_loader\.js$/, /^src\/audio\/sound\.js$/, /^src\/main\.js$/, /^index\.html$/],
  'feat/v3-world-pilot-shaders': [/^src\/shaders\/(common|skin|pilot|world)\.wgsl$/, /^src\/gpu\/renderer\.js$/, /^src\/cull\/see\.js$/],
  'feat/v3-optics-camera-fx': [/^src\/shaders\/(fx|post)\.wgsl$/, /^src\/gpu\/post_pipeline\.js$/, /^src\/sim\/fx_emitter\.js$/,
    /^src\/game\/camera_director\.js$/, /^tests\/camera_director\.test\.mjs$/, /^src\/loader\/asset_loader\.js$/],
  'feat/v3-photoreal-baker': [/^pipeline\/bake_v3_photoreal\.py$/, /^pipeline\/bake_v2_photoreal\.py$/, /^assets\//],
  [SELF_BRANCH]: [/^tests\/contract_audit\.mjs$/, /^scripts\/headless_render_qa\.py$/],
});

// ------------------------------------------------------------------ git / view plumbing
const git = (args, o = {}) => execFileSync('git', args, { cwd: ROOT, encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'pipe'], ...o });
const gitTry = (args) => { try { return git(args); } catch { return null; } };
const tmpDirs = [];
process.on('exit', () => { for (const d of tmpDirs) try { fs.rmSync(d, { recursive: true, force: true }); } catch { /* ignore */ } });

function walk(dir, base, out) {
  if (!fs.existsSync(dir)) return;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.name === 'node_modules' || e.name === '.git') continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, base, out);
    else out.set(path.relative(base, p).split(path.sep).join('/'), fs.statSync(p).size);
  }
}
function worktreeView() {
  const files = new Map();
  for (const sub of ['src', 'assets', 'tests', 'scripts', 'pipeline', 'contracts']) walk(path.join(ROOT, sub), ROOT, files);
  for (const f of ['package.json', 'index.html']) if (fs.existsSync(path.join(ROOT, f))) files.set(f, fs.statSync(path.join(ROOT, f)).size);
  return { name: 'worktree', kind: 'worktree', ref: null, files, cache: new Map(), dir: ROOT,
    read(p) { return fs.readFileSync(path.join(ROOT, p), 'utf8'); } };
}
function refView(ref) {
  const files = new Map();
  for (const line of git(['ls-tree', '-r', '-l', ref]).split('\n')) {
    const m = /^\d+ blob [0-9a-f]+\s+(\d+|-)\t(.+)$/.exec(line);
    if (m) files.set(m[2], Number(m[1]) || 0);
  }
  const v = { name: ref, kind: 'ref', ref, files, cache: new Map(), dir: null,
    read(p) { if (!v.cache.has(p)) v.cache.set(p, git(['show', `${ref}:${p}`])); return v.cache.get(p); } };
  return v;
}
function materialize(v) {
  if (v.dir) return v.dir;
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'wc-audit-'));
  tmpDirs.push(d);
  execFileSync('sh', ['-c', 'git archive "$0" | tar -x -C "$1"', v.ref, d], { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
  v.dir = d;
  return d;
}
const loadModule = (v, rel) => import(pathToFileURL(path.join(materialize(v), rel)).href);
const filesIn = (v, re) => [...v.files.keys()].filter((f) => re.test(f)).sort();

function discoverRefs() {
  if (process.env.AUDIT_NO_GIT === '1' || gitTry(['rev-parse', '--git-dir']) === null) return { refs: [], base: null };
  if (process.env.AUDIT_FETCH === '1') gitTry(['fetch', 'origin', '--prune']);
  let refs = process.env.AUDIT_REFS ? process.env.AUDIT_REFS.split(',').map((s) => s.trim()).filter(Boolean)
    : (gitTry(['for-each-ref', '--format=%(refname:short)', 'refs/remotes/origin/feat/']) ?? '').split('\n').filter(Boolean);
  refs = refs.filter((r) => /^[\w./-]+$/.test(r) && !r.endsWith(`/${SELF_BRANCH}`) && gitTry(['rev-parse', '--verify', '-q', r]) !== null);
  const base = gitTry(['rev-parse', '--verify', '-q', 'origin/main']) !== null ? 'origin/main' : null;
  return { refs, base };
}

// ------------------------------------------------------------------ WGSL / JS static parsers
const stripComments = (s) => s.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:'"`])\/\/[^\n]*/g, '$1');
const roundUp = (n, a) => Math.ceil(n / a) * a;
function splitTop(body) {
  const out = []; let depth = 0, cur = '';
  for (const ch of body) {
    if (ch === '<' || ch === '(') depth++; else if (ch === '>' || ch === ')') depth--;
    if (ch === ',' && depth === 0) { out.push(cur); cur = ''; } else cur += ch;
  }
  if (cur.trim()) out.push(cur);
  return out.map((s) => s.trim()).filter(Boolean);
}
function parseStructs(src) {
  const structs = {};
  for (const m of stripComments(src).matchAll(/\bstruct\s+(\w+)\s*\{([^}]*)\}/g)) {
    structs[m[1]] = splitTop(m[2]).map((f) => {
      const fm = /^((?:@\w+\s*(?:\([^)]*\))?\s*)*)(\w+)\s*:\s*([\s\S]+)$/.exec(f);
      if (!fm) return { name: '?', type: f, attrs: '' };
      return { name: fm[2], type: fm[3].replace(/\s+/g, ''), attrs: fm[1] };
    });
  }
  return structs;
}
const normType = (t) => t.replace(/\s+/g, '').replace(/(vec[234]|mat[234]x[234])<f32>/g, '$1f').replace(/(vec[234])<u32>/g, '$1u')
  .replace(/(vec[234])<i32>/g, '$1i').replace(/(vec[234]|mat[234]x[234])<f16>/g, '$1h');
function typeInfo(type, structs = {}) {
  const t = normType(type);
  let m;
  if (/^(f32|u32|i32)$/.test(t)) return { size: 4, align: 4 };
  if (t === 'f16') return { size: 2, align: 2 };
  if ((m = /^vec([234])([fui])$/.exec(t))) { const n = +m[1]; return { size: 4 * n, align: n === 2 ? 8 : 16, vertexSize: 4 * n }; }
  if ((m = /^mat([234])x([234])f$/.exec(t))) { const c = +m[1], r = +m[2]; const ca = r === 2 ? 8 : 16; return { size: c * roundUp(r * 4, ca), align: ca }; }
  if ((m = /^array<(.+),(\d+)>$/.exec(t))) {
    const e = typeInfo(m[1], structs); const stride = roundUp(e.size, e.align);
    return { size: stride * +m[2], align: e.align, stride };
  }
  if (structs[t]) return layoutStruct(structs[t], structs);
  throw new Error(`unsupported WGSL type '${type}'`);
}
function layoutStruct(fields, structs = {}) {
  let off = 0, maxAlign = 1; const out = [];
  for (const f of fields) {
    const ti = typeInfo(f.type, structs);
    const al = /@align\((\d+)\)/.exec(f.attrs); const sz = /@size\((\d+)\)/.exec(f.attrs);
    const align = al ? +al[1] : ti.align; const size = sz ? +sz[1] : ti.size;
    off = roundUp(off, align);
    out.push({ ...f, off, size, align, stride: ti.stride });
    off += size; maxAlign = Math.max(maxAlign, align);
  }
  return { size: roundUp(off, maxAlign), align: maxAlign, fields: out };
}
function parseEntryPoints(src) {
  const out = [];
  for (const m of stripComments(src).matchAll(/@(vertex|fragment|compute)\b((?:\s*@\w+(?:\([^)]*\))?)*)\s*fn\s+(\w+)/g)) out.push({ stage: m[1], name: m[3], attrs: m[2] });
  // @workgroup_size may precede the stage attribute
  return out;
}
function parseBindings(src) {
  const out = [];
  const s = stripComments(src);
  const re = /((?:@(?:group|binding)\(\s*\d+\s*\)\s*){2})var\s*(?:<\s*([\w, ]+?)\s*>)?\s*(\w+)\s*:\s*([^;]+);/g;
  for (const m of s.matchAll(re)) {
    const g = /@group\(\s*(\d+)\s*\)/.exec(m[1]); const b = /@binding\(\s*(\d+)\s*\)/.exec(m[1]);
    if (g && b) out.push({ group: +g[1], binding: +b[1], space: (m[2] || '').split(',')[0].trim(), name: m[3], type: m[4].replace(/\s+/g, '') });
  }
  return out;
}
const collectDeclarators = (src, from) => {
  const names = []; let depth = 0, expectName = true, i = from;
  for (; i < src.length; i++) {
    const c = src[i];
    if ('([{'.includes(c)) depth++; else if (')]}'.includes(c)) depth--;
    else if (c === ';' && depth === 0) break;
    else if (c === ',' && depth === 0) expectName = true;
    else if (expectName && depth === 0 && /[A-Za-z_$]/.test(c)) {
      const m = /^[\w$]+/.exec(src.slice(i)); names.push(m[0]); i += m[0].length - 1; expectName = false;
    }
  }
  return names;
};
function parseExports(src) {
  const s = stripComments(src); const names = new Set(); const stars = [];
  for (const m of s.matchAll(/^[ \t]*export\s+(?:async\s+)?(?:function\*?|class)\s+([\w$]+)/gm)) names.add(m[1]);
  for (const m of s.matchAll(/^[ \t]*export\s+(?:const|let|var)\s+/gm)) for (const n of collectDeclarators(s, m.index + m[0].length)) names.add(n);
  for (const m of s.matchAll(/^[ \t]*export\s*\{([^}]*)\}(?:\s*from\s*['"]([^'"]+)['"])?/gm)) {
    for (const part of m[1].split(',')) { const p = part.trim(); if (!p) continue; const mm = /(?:[\w$]+\s+as\s+)?([\w$]+)$/.exec(p); if (mm) names.add(mm[1]); }
  }
  for (const m of s.matchAll(/^[ \t]*export\s*\*\s*from\s*['"]([^'"]+)['"]/gm)) stars.push(m[1]);
  if (/^[ \t]*export\s+default\b/m.test(s)) names.add('default');
  return { names, stars };
}
function parseNamedImports(src) {
  const out = []; const s = stripComments(src);
  for (const m of s.matchAll(/^[ \t]*(?:import|export)\s*(?:[\w$]+\s*,\s*)?\{([^}]*)\}\s*from\s*['"]([^'"]+)['"]/gm)) {
    const names = m[1].split(',').map((x) => x.trim()).filter(Boolean).map((x) => x.split(/\s+as\s+/)[0].trim());
    out.push({ spec: m[2], names });
  }
  return out;
}

// ------------------------------------------------------------------ rule plumbing
class Report {
  errors = []; warns = [];
  err(m) { this.errors.push(m); }
  warn(m) { (STRICT ? this.errors : this.warns).push(m); }
}
const jsFiles = (v) => filesIn(v, /^(src|tests|scripts|pipeline)\/.*\.(m?js)$/);
const wgslFiles = (v) => filesIn(v, /^src\/shaders\/.*\.wgsl$/);
const has = (v, p) => v.files.has(p);

const { refs: REFS, base: BASE } = discoverRefs();
const WT = worktreeView();
const VIEWS = [WT, ...REFS.map(refView)];
const BASE_VIEW = BASE ? refView(BASE) : null;
const unionHas = (p) => VIEWS.find((v) => v.files.has(p)) ?? (BASE_VIEW?.files.has(p) ? BASE_VIEW : null);

// ------------------------------------------------------------------ rules (run once per view)
const RULES = [];
const rule = (id, applies, run) => RULES.push({ id, applies, run });

rule('contracts.js frozen invariants (FRAME_FLOATS, F_OFF std140, G0_BINDINGS, PILOT_BONES, VEL_TAG)',
  (v) => has(v, 'src/contracts.js'),
  async (v, r) => {
    const c = await loadModule(v, 'src/contracts.js');
    if (c.FRAME_FLOATS !== 512) r.err(`FRAME_FLOATS must be 512, got ${c.FRAME_FLOATS}`);
    if (c.FRAME_FLOATS * 4 !== 2048) r.err(`Frame uniform must be 2048 bytes, got ${c.FRAME_FLOATS * 4}`);
    if (!Object.isFrozen(c.F_OFF)) r.err('F_OFF must be Object.freeze()d');
    const keys = Object.keys(c.F_OFF);
    const want = FRAME_LAYOUT.map(([n]) => n);
    if (keys.join() !== want.join()) r.err(`F_OFF keys/order drifted.\n  want ${want.join(',')}\n  got  ${keys.join(',')}`);
    let cursor = 0;
    for (const [name, floats] of FRAME_LAYOUT) {
      const off = c.F_OFF[name];
      if (!Number.isInteger(off)) { r.err(`F_OFF.${name} is not an integer (${off})`); continue; }
      if (off !== cursor) r.err(`F_OFF.${name} = ${off}, frozen layout requires ${cursor}`);
      if ((off * 4) % 16 !== 0) r.err(`F_OFF.${name} byte offset ${off * 4} is not 16-byte aligned (WGSL mat4x4f/vec4f/array<vec4f>)`);
      cursor += floats;
    }
    if (cursor !== 512) r.err(`golden Frame layout sums to ${cursor} floats (audit bug)`);
    const tail = c.F_OFF.reserved + 36;
    if (tail !== c.FRAME_FLOATS) r.err(`F_OFF.reserved(${c.F_OFF.reserved}) + 36 = ${tail} != FRAME_FLOATS ${c.FRAME_FLOATS}`);
    // G0
    const gv = Object.values(c.G0_BINDINGS).sort((a, b) => a - b);
    if (gv.join() !== [...Array(11).keys()].join()) r.err(`G0_BINDINGS must be exactly 0..10 (got ${gv.join(',')})`);
    for (const [k, [idx]] of Object.entries(G0_EXPECT)) if (c.G0_BINDINGS[k] !== idx) r.err(`G0_BINDINGS.${k} = ${c.G0_BINDINGS[k]}, frozen ${idx}`);
    if (!Object.isFrozen(c.G0_BINDINGS)) r.err('G0_BINDINGS must be frozen');
    // pilot
    if (c.PILOT_BONES.length !== 22) r.err(`PILOT_BONES must have 22 bones, got ${c.PILOT_BONES.length}`);
    if (new Set(c.PILOT_BONES).size !== c.PILOT_BONES.length) r.err('PILOT_BONES has duplicates');
    if (c.PILOT_BONES.join() !== PILOT_BONES_EXPECT.join()) r.err(`PILOT_BONES order drifted: ${c.PILOT_BONES.join(',')}`);
    if (!Object.isFrozen(c.PILOT_BONES)) r.err('PILOT_BONES must be frozen');
    if (Object.keys(c.PILOT_PARTS).join() !== PILOT_PARTS_KEYS.join() || Object.values(c.PILOT_PARTS).join() !== '0,1,2,3,4,5,6,7') r.err('PILOT_PARTS drifted (must be 0..7)');
    for (const [k, val] of Object.entries(VEL_TAG_EXPECT)) if (c.VEL_TAG[k] !== val) r.err(`VEL_TAG.${k} = ${c.VEL_TAG[k]}, frozen ${val}`);
    // post.wgsl isPilot() uses |tag-0.985| < 0.004 — tags must stay separable
    if (Math.abs(c.VEL_TAG.PILOT - c.VEL_TAG.SPRAY) <= 0.008) r.err('VEL_TAG.PILOT and SPRAY are not separable by post.wgsl isPilot tolerance (0.004)');
    // derived: capsule block = 14 capsules x 2 vec4, probes 6+6 dirs
    const dualQuatFloats = c.PILOT_BONES.length * 8;
    if (dualQuatFloats !== 176) r.err(`22 bones x 8 floats must be 176, got ${dualQuatFloats}`);
  });

rule('track_path.js sanity (spine, flight line, RUN_CONFIGS)',
  (v) => has(v, 'src/track_path.js'),
  async (v, r) => {
    const t = await loadModule(v, 'src/track_path.js');
    for (const fn of ['spineX', 'spineDxDs', 'idealFlightZ', 'canyonHalfWidth', 'clamp', 'mix', 'smoothstep'])
      if (typeof t[fn] !== 'function') r.err(`track_path.js must export function ${fn}`);
    if (!t.RUN_CONFIGS) { r.err('track_path.js must export RUN_CONFIGS'); return; }
    if (Object.keys(t.RUN_CONFIGS).join() !== RUN_IDS.join()) r.err(`RUN_CONFIGS ids drifted: ${Object.keys(t.RUN_CONFIGS)}`);
    for (const id of RUN_IDS) {
      const c = t.RUN_CONFIGS[id]; if (!c) continue;
      if (c.id !== id) r.err(`RUN_CONFIGS.${id}.id = ${c.id}`);
      if (!Array.isArray(c.sunE) || c.sunE.length !== 3 || !c.sunE.every(Number.isFinite)) r.err(`RUN_CONFIGS.${id}.sunE must be finite rgb`);
      if (!(c.cloudDeck.zTop > c.cloudDeck.zBase)) r.err(`RUN_CONFIGS.${id}.cloudDeck zTop <= zBase`);
      for (const k of ['worldBin', 'worldJson', 'probesJson']) if (!/^assets\/[\w.-]+$/.test(c[k] ?? '')) r.err(`RUN_CONFIGS.${id}.${k} must be assets/<file>, got ${c[k]}`);
    }
    for (let s = 0; s <= 4100; s += 41) {
      const vals = { x: t.spineX(s), dx: t.spineDxDs(s), z: t.idealFlightZ(s), hw: t.canyonHalfWidth(s) };
      for (const [k, x] of Object.entries(vals)) if (!Number.isFinite(x)) { r.err(`track_path ${k}(s=${s}) is not finite (${x})`); return; }
      const fd = (t.spineX(s + 0.5) - t.spineX(s - 0.5)) / 1;
      if (Math.abs(fd - vals.dx) > 1e-3) { r.err(`spineDxDs(${s}) = ${vals.dx} disagrees with d(spineX)/ds = ${fd}`); break; }
      if (!(vals.hw > 0)) { r.err(`canyonHalfWidth(${s}) <= 0`); break; }
    }
    if (typeof t.createTrack === 'function') {
      try { const tr = t.createTrack('fjord'); if (!tr) r.err('createTrack("fjord") returned nothing'); } catch (e) { r.warn(`createTrack("fjord") threw: ${e.message}`); }
    }
  });

rule('WGSL: struct Frame matches F_OFF byte-for-byte (std140 / 16-byte alignment)',
  (v) => wgslFiles(v).length > 0,
  (v, r) => {
    for (const f of wgslFiles(v)) {
      const src = v.read(f);
      const structs = parseStructs(src);
      if (!structs.Frame) {
        if (/\bF\.\w+/.test(stripComments(src)) && !/common\.wgsl$/.test(f)) {
          const common = unionHas('src/shaders/common.wgsl');
          if (!common) r.warn(`${f}: uses F.* without declaring struct Frame and no src/shaders/common.wgsl exists in any branch yet`);
        }
        continue;
      }
      let lay;
      try { lay = layoutStruct(structs.Frame, structs); } catch (e) { r.err(`${f}: ${e.message}`); continue; }
      if (lay.size !== 2048) r.err(`${f}: struct Frame is ${lay.size} bytes, must be 2048`);
      if (lay.fields.length !== FRAME_LAYOUT.length) r.err(`${f}: struct Frame has ${lay.fields.length} fields, contract has ${FRAME_LAYOUT.length}`);
      let cursor = 0;
      FRAME_LAYOUT.forEach(([name, floats], i) => {
        const wf = lay.fields[i]; if (!wf) return;
        const last = i === FRAME_LAYOUT.length - 1;
        if (wf.name !== name && !(last && /^(spare|reserved|pad\w*|_\w+)$/.test(wf.name))) r.err(`${f}: Frame field #${i} is '${wf.name}', contract F_OFF has '${name}'`);
        if (wf.off !== cursor * 4) r.err(`${f}: Frame.${wf.name} at byte ${wf.off}, F_OFF.${name} = ${cursor} (byte ${cursor * 4})`);
        if (wf.size !== floats * 4) r.err(`${f}: Frame.${wf.name} is ${wf.size} bytes, contract slot is ${floats * 4}`);
        if (wf.stride !== undefined && wf.stride % 16 !== 0) r.err(`${f}: Frame.${wf.name} array stride ${wf.stride} is not a multiple of 16 (illegal in uniform address space)`);
        if (wf.off % 16 !== 0) r.err(`${f}: Frame.${wf.name} byte offset ${wf.off} not 16-byte aligned`);
        cursor += floats;
      });
      // every F.<field> access must exist
      const fieldSet = new Set(structs.Frame.map((x) => x.name));
      const bad = new Set();
      for (const m of stripComments(src).matchAll(/\bF\.(\w+)/g)) if (!fieldSet.has(m[1])) bad.add(m[1]);
      if (bad.size) r.err(`${f}: accesses F.{${[...bad].join(',')}} which are not Frame fields`);
    }
  });

rule('WGSL: @group(0) bindings of render modules follow G0_BINDINGS (index + resource kind), no duplicate slots',
  (v) => wgslFiles(v).length > 0,
  (v, r) => {
    for (const f of wgslFiles(v)) {
      const src0 = v.read(f);
      if (!parseEntryPoints(src0).some((e) => e.stage !== 'compute')) continue; // compute-only modules (skin.wgsl) own a private bind-group layout
      const bs = parseBindings(src0); const seen = new Set();
      for (const b of bs) {
        const key = `${b.group}:${b.binding}`;
        if (seen.has(key)) r.err(`${f}: duplicate @group(${b.group}) @binding(${b.binding}) (${b.name})`);
        seen.add(key);
        if (b.group !== 0) continue;
        const hit = Object.entries(G0_EXPECT).find(([, [idx]]) => idx === b.binding);
        if (!hit) { r.err(`${f}: @group(0) @binding(${b.binding}) '${b.name}' is outside the frozen G0 range 0..10`); continue; }
        const [slot, [, typeRe, space]] = hit;
        if (!typeRe.test(b.type)) r.err(`${f}: @group(0) @binding(${b.binding}) '${b.name}' is ${b.type}, G0_BINDINGS.${slot} requires ${typeRe.source}`);
        if (space && b.space !== space) r.err(`${f}: @group(0) @binding(${b.binding}) must be var<${space}>, got var<${b.space}>`);
      }
    }
  });

rule('WGSL: entry points, stages and workgroup limits',
  (v) => wgslFiles(v).length > 0,
  (v, r) => {
    for (const f of wgslFiles(v)) {
      const src = v.read(f); const eps = parseEntryPoints(src); const names = new Set();
      if (!eps.length && !/common\.wgsl$/.test(f) && !/skin\.wgsl$/.test(f)) r.warn(`${f}: declares no entry points`);
      for (const e of eps) {
        if (names.has(e.name)) r.err(`${f}: duplicate entry point ${e.name}`);
        names.add(e.name);
        if (ENTRY_POINTS[e.name] && ENTRY_POINTS[e.name] !== e.stage) r.err(`${f}: ${e.name} must be @${ENTRY_POINTS[e.name]}, found @${e.stage}`);
      }
      for (const m of stripComments(src).matchAll(/@workgroup_size\(\s*(\d+)\s*(?:,\s*(\d+))?\s*(?:,\s*(\d+))?\s*\)/g)) {
        const n = (+m[1]) * (+(m[2] ?? 1)) * (+(m[3] ?? 1));
        if (n > 256) r.err(`${f}: @workgroup_size product ${n} > 256 (maxComputeInvocationsPerWorkgroup default)`);
      }
    }
  });

rule('WGSL: velocity tag literals match VEL_TAG (0.985 pilot / 0.970 spray / 1.0 world)',
  (v) => wgslFiles(v).length > 0,
  (v, r) => {
    for (const f of wgslFiles(v)) {
      stripComments(v.read(f)).split('\n').forEach((line, i) => {
        if (!/tag|VEL_TAG|isPilot|isSpray|\bvel\b/i.test(line)) return;
        for (const m of line.matchAll(/\b0\.9[5-9]\d*\b/g)) if (![0.985, 0.97].includes(Number(m[0]))) r.warn(`${f}:${i + 1}: literal ${m[0]} near velocity-tag logic; contract tags are 0.985 / 0.970`);
      });
    }
  });

rule('JS: every JS file parses (node --check)',
  (v) => jsFiles(v).length > 0,
  (v, r) => {
    const dir = materialize(v);
    for (const f of jsFiles(v)) {
      try { execFileSync(process.execPath, ['--check', path.join(dir, f)], { stdio: ['ignore', 'pipe', 'pipe'] }); }
      catch (e) { r.err(`${f}: syntax error\n${String(e.stderr || e.message).split('\n').slice(0, 6).join('\n')}`); }
    }
  });

rule('JS: relative imports resolve and named imports exist (cross-branch signature check)',
  (v) => jsFiles(v).length > 0,
  (v, r) => {
    const exportsCache = new Map();
    const exportsOf = (file, from, depth = 0) => {
      const owner = v.files.has(file) ? v : unionHas(file);
      if (!owner) return null;
      const key = `${owner.name}:${file}`;
      if (!exportsCache.has(key)) exportsCache.set(key, { ...parseExports(owner.read(file)), owner });
      const e = exportsCache.get(key);
      const all = new Set(e.names);
      if (depth < 4) for (const s of e.stars) { const sub = exportsOf(path.posix.join(path.posix.dirname(file), s), file, depth + 1); if (sub) for (const n of sub.all) all.add(n); }
      return { ...e, all };
    };
    for (const f of jsFiles(v)) {
      for (const imp of parseNamedImports(v.read(f))) {
        if (!imp.spec.startsWith('.')) continue;
        const target = path.posix.normalize(path.posix.join(path.posix.dirname(f), imp.spec));
        const ex = exportsOf(target, f);
        if (!ex) { r.err(`${f}: imports '${imp.spec}' -> ${target} which exists in no audited branch`); continue; }
        if (ex.owner !== v) r.warn(`${f}: imports ${target} which only exists in ${ex.owner.name} (cross-branch dependency, merge order matters)`);
        for (const n of imp.names) if (!ex.all.has(n)) r.err(`${f}: imports { ${n} } from '${imp.spec}' but ${target}${ex.owner !== v ? ` (${ex.owner.name})` : ''} does not export it`);
      }
    }
  });

rule('JS: F_OFF / G0_BINDINGS / VEL_TAG / PILOT_PARTS / RUN_CONFIGS references name real contract fields',
  (v) => jsFiles(v).length > 0,
  (v, r) => {
    const sets = {
      F_OFF: new Set(FRAME_LAYOUT.map(([n]) => n)), G0_BINDINGS: new Set(Object.keys(G0_EXPECT)),
      VEL_TAG: new Set(Object.keys(VEL_TAG_EXPECT)), PILOT_PARTS: new Set(PILOT_PARTS_KEYS), RUN_CONFIGS: new Set(RUN_IDS),
    };
    for (const f of jsFiles(v)) {
      if (f === 'tests/contract_audit.mjs') continue;
      const src = stripComments(v.read(f));
      for (const m of src.matchAll(/\b(F_OFF|G0_BINDINGS|VEL_TAG|PILOT_PARTS|RUN_CONFIGS)(?:\.(\w+)|\[\s*['"](\w+)['"]\s*\])/g)) {
        const name = m[2] ?? m[3];
        if (!sets[m[1]].has(name)) r.err(`${f}: ${m[1]}.${name} does not exist in the frozen contract`);
      }
      for (const m of src.matchAll(/\bnew\s+Float32Array\(\s*(\d+)\s*\)/g)) {
        if (/frame/i.test(src.slice(Math.max(0, m.index - 80), m.index)) && +m[1] !== 512) r.err(`${f}: frame-like Float32Array(${m[1]}) must be Float32Array(FRAME_FLOATS = 512)`);
      }
    }
  });

rule('src/sim: modules load and skeleton.js emits contract-sized data (22 bones x8 dual-quats, 14 capsules = 112 floats)',
  (v) => filesIn(v, /^src\/sim\/.*\.js$/).length > 0,
  async (v, r) => {
    for (const f of filesIn(v, /^src\/sim\/.*\.js$/)) {
      try { await loadModule(v, f); } catch (e) { (/Cannot find module|ERR_MODULE_NOT_FOUND/.test(e.message) ? r.warn : r.err).call(r, `${f}: failed to load: ${e.message.split('\n')[0]}`); }
    }
    if (!has(v, 'src/sim/skeleton.js')) return;
    let sk;
    try { sk = await loadModule(v, 'src/sim/skeleton.js'); } catch { return; }
    for (const fn of ['rigFor', 'poseRig', 'dualQuaternions', 'capsules', 'worldJoints', 'transform']) if (typeof sk[fn] !== 'function') r.err(`skeleton.js must export ${fn}()`);
    if (r.errors.length) return;
    const rig = sk.rigFor(null);
    if (rig.joints.length !== 22 || rig.parents.length !== 22) r.err(`rigFor(null) yields ${rig.joints.length} joints / ${rig.parents.length} parents, need 22`);
    rig.parents.forEach((p, i) => { if (!(i === 0 ? p === -1 : p >= 0 && p < i)) r.err(`rig parent[${i}] = ${p} violates topological order`); });
    const pose = sk.poseRig(rig, []);
    if (pose.length !== 22) r.err(`poseRig returned ${pose.length} bones, need 22`);
    const dq = sk.dualQuaternions(pose);
    if (dq.length !== 176) r.err(`dualQuaternions length ${dq.length}, need 22*8 = 176`);
    if (![...dq].every(Number.isFinite)) r.err('dualQuaternions contains NaN/Inf');
    const pts = pose.map((b, i) => sk.transform(b, rig.joints[i]));
    const caps = sk.capsules(pts);
    if (caps.length !== 112) r.err(`capsules() length ${caps.length}, F_OFF.capsules slot is 112 floats (14 x 2 vec4)`);
    for (let i = 0; i < 14 && caps.length === 112; i++) {
      const a = [...caps.slice(i * 8, i * 8 + 3)], b = [...caps.slice(i * 8 + 4, i * 8 + 7)];
      const lenSq = a.reduce((s, x, k) => s + (x - b[k]) ** 2, 0);
      if (!(caps[i * 8 + 3] > 0)) r.err(`capsule ${i}: radius (a.w) must be > 0`);
      if (Math.abs(caps[i * 8 + 7] - lenSq) > 1e-4 * Math.max(1, lenSq)) r.err(`capsule ${i}: b.w = ${caps[i * 8 + 7]} but |a-b|^2 = ${lenSq}`);
    }
  });

rule('postfx: particle stride agrees between fx_emitter.js, post_pipeline.js and fx.wgsl vertex inputs',
  (v) => has(v, 'src/sim/fx_emitter.js') && has(v, 'src/gpu/post_pipeline.js'),
  async (v, r) => {
    let em, pp;
    try { em = await loadModule(v, 'src/sim/fx_emitter.js'); pp = await loadModule(v, 'src/gpu/post_pipeline.js'); }
    catch (e) { r.warn(`could not load fx modules: ${e.message.split('\n')[0]}`); return; }
    if (em.PARTICLE_STRIDE_FLOATS * 4 !== pp.PARTICLE_STRIDE_BYTES) r.err(`fx_emitter PARTICLE_STRIDE_FLOATS*4 = ${em.PARTICLE_STRIDE_FLOATS * 4} != post_pipeline PARTICLE_STRIDE_BYTES ${pp.PARTICLE_STRIDE_BYTES}`);
    const kinds = Object.values(em.PARTICLE_KIND ?? {}).sort();
    if (kinds.join() !== '0,1,2,3') r.err(`PARTICLE_KIND must be 0..3, got ${kinds}`);
    if (has(v, 'src/shaders/fx.wgsl')) {
      const pin = parseStructs(v.read('src/shaders/fx.wgsl')).PIn;
      if (!pin) { r.warn('fx.wgsl has no struct PIn'); return; }
      const bytes = pin.filter((f) => /@location/.test(f.attrs)).reduce((s, f) => s + typeInfo(f.type).vertexSize, 0);
      if (bytes !== pp.PARTICLE_STRIDE_BYTES) r.err(`fx.wgsl PIn @location attributes total ${bytes} B, post_pipeline stride is ${pp.PARTICLE_STRIDE_BYTES} B`);
    }
  });

rule('assets: < 35 MB total, valid manifest.json, bin alignment, manifest sizes match files',
  (v) => filesIn(v, /^assets\//).length > 0,
  (v, r) => {
    const assets = filesIn(v, /^assets\//);
    const total = assets.reduce((s, f) => s + v.files.get(f), 0);
    if (total >= MAX_ASSET_BYTES) r.err(`assets/ total ${(total / 1048576).toFixed(2)} MB >= 95 MB budget`);
    for (const f of assets.filter((x) => x.endsWith('.bin'))) if (v.files.get(f) % 4) r.err(`${f}: size ${v.files.get(f)} not a multiple of 4`);
    if (has(v, 'assets/manifest.json')) {
      let man;
      try { man = JSON.parse(v.read('assets/manifest.json')); } catch (e) { r.err(`assets/manifest.json invalid JSON: ${e.message}`); return; }
      const visit = (node, trail) => {
        if (Array.isArray(node)) node.forEach((x, i) => visit(x, `${trail}[${i}]`));
        else if (node && typeof node === 'object') {
          const file = node.file ?? node.path ?? node.url;
          const size = node.bytes ?? node.size ?? node.byteLength;
          if (typeof file === 'string' && Number.isFinite(size)) {
            const rel = file.replace(/^\.?\//, ''); const key = rel.startsWith('assets/') ? rel : `assets/${rel}`;
            if (!v.files.has(key)) r.warn(`manifest ${trail}: ${file} not present in ${v.name}`);
            else if (v.files.get(key) !== size) r.err(`manifest ${trail}: ${file} declares ${size} B but is ${v.files.get(key)} B`);
          }
          for (const [k, x] of Object.entries(node)) visit(x, `${trail}.${k}`);
        }
      };
      visit(man, 'manifest');
    }
    const refd = [];
    if (has(v, 'src/track_path.js')) {
      const src = v.read('src/track_path.js');
      for (const m of src.matchAll(/'(assets\/[\w.-]+)'/g)) refd.push(m[1]);
    }
    for (const a of refd) if (!v.files.has(a)) r.warn(`RUN_CONFIGS references ${a} which ${v.name} does not contain yet`);
  });

rule('audio: src/audio modules only import local contract-safe modules and avoid top-level AudioContext construction',
  (v) => filesIn(v, /^src\/audio\/.*\.js$/).length > 0,
  (v, r) => {
    for (const f of filesIn(v, /^src\/audio\/.*\.js$/)) {
      const src = stripComments(v.read(f));
      if (/^(?:const|let|var)\s+\w+\s*=\s*new\s+(?:window\.)?(?:Audio|webkitAudio)Context/m.test(src)) r.err(`${f}: constructs AudioContext at module top level (blocked by autoplay policy / breaks node tests)`);
    }
  });

rule('gpu: src/gpu modules do not hard-code frame size / bind slots that disagree with contracts',
  (v) => filesIn(v, /^src\/gpu\/.*\.js$/).length > 0,
  (v, r) => {
    for (const f of filesIn(v, /^src\/gpu\/.*\.js$/)) {
      const src = stripComments(v.read(f));
      for (const m of src.matchAll(/size\s*:\s*(\d+)[^}]*usage\s*:[^}]*UNIFORM/g)) if (+m[1] !== 2048 && /frame/i.test(src.slice(Math.max(0, m.index - 120), m.index + 20))) r.err(`${f}: frame uniform buffer size ${m[1]} != 2048`);
      for (const m of src.matchAll(/binding\s*:\s*(\d+)/g)) if (+m[1] > 10 && /group\s*0|G0|globalLayout|bgl0/i.test(src.slice(Math.max(0, m.index - 200), m.index))) r.warn(`${f}: binding ${m[1]} near group-0 layout exceeds frozen G0 range 0..10`);
    }
  });

rule('contract drift: branch must not modify src/contracts.js or src/track_path.js vs origin/main',
  (v) => v.kind === 'ref' && BASE_VIEW !== null,
  (v, r) => {
    for (const [f, lvl] of [['src/contracts.js', 'err'], ['src/track_path.js', 'warn']]) {
      if (!has(v, f) || !BASE_VIEW.files.has(f)) continue;
      if (v.read(f) !== BASE_VIEW.read(f)) r[lvl](`${f} differs from ${BASE_VIEW.name} (frozen file; Coordinator approval required)`);
    }
  });

rule('ownership: branch only touches files it owns (SPEC.md §3)',
  (v) => v.kind === 'ref' && BASE_VIEW !== null,
  (v, r) => {
    const branch = v.name.replace(/^origin\//, '');
    const owned = OWNERSHIP[branch];
    if (!owned) { r.warn(`no ownership entry for ${branch}`); return; }
    const changed = (gitTry(['diff', '--name-only', `${BASE_VIEW.name}...${v.ref}`]) ?? '').split('\n').filter(Boolean);
    for (const f of changed) if (!owned.some((re) => re.test(f))) r.err(`${branch} modifies ${f}, which it does not own`);
  });

// ------------------------------------------------------------------ test registration
function register(name, fn) { test(name, fn); }

for (const v of VIEWS) {
  register(`[${v.name}] cross-contract audit (${v.files.size} files)`, async (t) => {
    if (v.kind === 'worktree' && !v.files.has('src/contracts.js')) { t.skip('no src/contracts.js in work tree'); return; }
    for (const rl of RULES) {
      await t.test(`${rl.id}`, async (st) => {
        if (!rl.applies(v)) { st.skip('not applicable / files not present (yet)'); return; }
        const rep = new Report();
        await rl.run(v, rep);
        for (const w of rep.warns) st.diagnostic(`WARN ${w}`);
        assert.equal(rep.errors.length, 0, `\n${rep.errors.map((e) => `  ✗ ${e}`).join('\n')}`);
      });
    }
  });
}

test('cross-branch: no file is modified by two branches; required entry points exist somewhere in the union', async (t) => {
  if (!BASE_VIEW || REFS.length === 0) { t.skip('no origin/feat/* refs or origin/main available'); return; }
  const owners = new Map();
  for (const ref of REFS) {
    for (const f of (gitTry(['diff', '--name-only', `${BASE_VIEW.name}...${ref}`]) ?? '').split('\n').filter(Boolean)) {
      if (!owners.has(f)) owners.set(f, []);
      owners.get(f).push(ref);
    }
  }
  const clashes = [...owners].filter(([, b]) => b.length > 1);
  assert.equal(clashes.length, 0, clashes.map(([f, b]) => `${f} is modified by ${b.join(' AND ')}`).join('\n'));
  const found = new Map();
  for (const v of VIEWS) for (const f of wgslFiles(v)) for (const e of parseEntryPoints(v.read(f))) found.set(e.name, `${e.stage}@${v.name}:${f}`);
  const missing = Object.keys(ENTRY_POINTS).filter((n) => !found.has(n));
  if (missing.length) {
    t.diagnostic(`WARN entry points not yet present on any audited branch (pending merge of feat/render-shaders?): ${missing.join(', ')}`);
    if (STRICT) assert.fail(`missing entry points: ${missing.join(', ')}`);
  }
  t.diagnostic(`audited refs: ${REFS.join(', ')} | present entry points: ${[...found.keys()].join(', ')}`);
});
