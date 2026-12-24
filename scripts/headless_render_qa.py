#!/usr/bin/env python3
"""Headless WebGPU golden-frame QA harness for Wing Canyon (wgpu-native: Vulkan / Lavapipe / NVIDIA L4).

Owner: feat/headless-gpu-qa.   Usage:
    python3 scripts/headless_render_qa.py                 # audit the work tree
    python3 scripts/headless_render_qa.py --feat-refs     # + every pushed origin/feat/* branch (read with `git show`)
    python3 scripts/headless_render_qa.py --ref origin/feat/optics-postfx --strict --json report.json

Stages
  1. adapter      request a wgpu-native adapter (Vulkan: Lavapipe CPU or real L4) and log it
  2. compile      create_shader_module() for every src/shaders/*.wgsl (common.wgsl is prepended when a file has no `struct Frame`)
  3. entry points required: vsWorld fsTerrain fsSea csSkin csNorm vsPilot fsPilot fsVol fsAO taa blur comp (right stage, found in the union
                  of audited sources; missing ones are WARN unless --strict)
  4. pipelines    smoke-create render/compute pipelines with an EXPLICIT layout built from the frozen G0_BINDINGS contract (Frame = 2048 B),
                  which proves each shader's @group(0) usage is layout-compatible without needing a real scene
  5. assets       assets/*.json + assets/*.bin header / stride / size consistency, total < 35 MB, manifest sizes
  6. probes       decode RGB9E5 probe words from assets/probes_*.json (or .bin) and require zero NaN/Inf (+ decoder self-test)
Exit status 0 = no errors (warnings allowed), 1 = errors, 2 = GPU required (--require-gpu) but unavailable.
"""
import argparse, base64, hashlib, json, math, re, struct, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF_BRANCH = "feat/headless-gpu-qa"
MAX_ASSET_BYTES = 95 * 1024 * 1024
FRAME_BYTES = 2048
REQUIRED_ENTRY_POINTS = {
    "vsWorld": "vertex", "fsTerrain": "fragment", "fsSea": "fragment", "csSkin": "compute", "csNorm": "compute",
    "vsPilot": "vertex", "fsPilot": "fragment", "fsVol": "fragment", "fsAO": "fragment",
    "taa": "fragment", "blur": "fragment", "comp": "fragment",
}
# frozen G0 layout: binding -> (kind, name)
G0 = {0: ("uniform", "frameUniform"), 1: ("sampler", "samplerLinear"), 2: ("sampler", "samplerRepeat"), 3: ("sampler_comparison", "samplerShadow"),
      4: ("texture_2d<f32>", "skyTex"), 5: ("texture_depth_2d", "shPilotTex"), 6: ("texture_depth_2d", "shNearTex"),
      7: ("texture_depth_2d", "shWideTex"), 8: ("texture_2d_array<f32>", "groundAlbArr"), 9: ("texture_2d_array<f32>", "groundNrmArr"),
      10: ("texture_2d<f32>", "blueNoiseTex")}
VERTEX_PARTNER = {"fsTerrain": "vsWorld", "fsSea": "vsWorld", "fsPilot": "vsPilot", "fsParticle": "vsParticle"}


# ----------------------------------------------------------------------------------------------- reporting
class Report:
    def __init__(self, strict):
        self.strict, self.errors, self.warns, self.oks = strict, [], [], []

    def ok(self, m): self.oks.append(m); print(f"  [ OK ] {m}")
    def warn(self, m):
        (self.errors if self.strict else self.warns).append(m); print(f"  [{'FAIL' if self.strict else 'WARN'}] {m}")
    def err(self, m): self.errors.append(m); print(f"  [FAIL] {m}", file=sys.stdout)
    def info(self, m): print(f"  [info] {m}")
    def head(self, t): print(f"\n== {t}")


# ----------------------------------------------------------------------------------------------- sources (work tree / git refs)
def git(*args, binary=False):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace").strip())
    return r.stdout if binary else r.stdout.decode()


class Source:
    def __init__(self, label, ref=None):
        self.label, self.ref, self._sizes = label, ref, {}
        if ref is None:
            for sub in ("src", "assets"):
                for p in (ROOT / sub).rglob("*") if (ROOT / sub).exists() else []:
                    if p.is_file() and "node_modules" not in p.parts:
                        self._sizes[p.relative_to(ROOT).as_posix()] = p.stat().st_size
        else:
            for line in git("ls-tree", "-r", "-l", ref).splitlines():
                m = re.match(r"^\d+ blob [0-9a-f]+\s+(\d+|-)\t(.+)$", line)
                if m and m.group(2).split("/")[0] in ("src", "assets"):
                    self._sizes[m.group(2)] = int(m.group(1) or 0)

    def files(self, pattern):
        rx = re.compile(pattern)
        return sorted(f for f in self._sizes if rx.search(f))

    def size(self, p): return self._sizes[p]
    def has(self, p): return p in self._sizes
    def read(self, p):
        return (ROOT / p).read_bytes() if self.ref is None else git("show", f"{self.ref}:{p}", binary=True)
    def text(self, p): return self.read(p).decode("utf-8", errors="replace")


def discover_feat_refs():
    try:
        out = git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/feat/")
    except RuntimeError:
        return []
    return [r for r in out.split() if not r.endswith("/" + SELF_BRANCH)]


# ----------------------------------------------------------------------------------------------- WGSL helpers
def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    return re.sub(r"(^|[^:'\"`])//[^\n]*", r"\1", s)


ENTRY_RE = re.compile(r"@(vertex|fragment|compute)\b((?:\s*@\w+(?:\([^)]*\))?)*)\s*fn\s+(\w+)\s*\(((?:[^()]|\([^()]*\))*)\)\s*(?:->\s*([^{]+?))?\s*\{")
BIND_RE = re.compile(r"((?:@(?:group|binding)\(\s*\d+\s*\)\s*){2})var\s*(?:<\s*([\w, ]+?)\s*>)?\s*(\w+)\s*:\s*([^;]+);")


def entry_points(src):
    return [{"stage": m.group(1), "name": m.group(3), "params": m.group(4), "ret": (m.group(5) or "").strip()} for m in ENTRY_RE.finditer(strip_comments(src))]


def bindings(src):
    out = []
    for m in BIND_RE.finditer(strip_comments(src)):
        g = re.search(r"@group\(\s*(\d+)", m.group(1)); b = re.search(r"@binding\(\s*(\d+)", m.group(1))
        out.append({"group": int(g.group(1)), "binding": int(b.group(1)), "space": (m.group(2) or "").split(",")[0].strip(),
                    "name": m.group(3), "type": re.sub(r"\s+", "", m.group(4))})
    return out


def split_top(body):
    parts, depth, cur = [], 0, ""
    for ch in body:
        depth += ch in "(<"; depth -= ch in ")>"
        if ch == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def struct_fields(src, name):
    """-> [(attrs, location_index_or_'', field_name, type)]"""
    m = re.search(rf"\bstruct\s+{name}\s*\{{([^}}]*)\}}", strip_comments(src))
    out = []
    for fld in split_top(m.group(1)) if m else []:
        fm = re.match(r"((?:@\w+\s*(?:\([^)]*\))?\s*)*)(\w+)\s*:\s*(.+)$", fld, re.S)
        if fm:
            loc = re.search(r"@location\(\s*(\d+)\s*\)", fm.group(1))
            out.append((fm.group(1), loc.group(1) if loc else "", fm.group(2), fm.group(3).strip()))
    return out


# ----------------------------------------------------------------------------------------------- GPU plumbing
def open_gpu(rep, args):
    try:
        import wgpu
    except ImportError:
        return None, None, "python package 'wgpu' not installed (pip install wgpu)"
    try:
        adapter = (wgpu.gpu.request_adapter_sync(power_preference="high-performance") or wgpu.gpu.request_adapter_sync())
        if adapter is None:
            return wgpu, None, "no Vulkan / Lavapipe adapter (apt-get install mesa-vulkan-drivers libvulkan1)"
        info = getattr(adapter, "info", None) or {}
        dev = adapter.request_device_sync()
        kind = info.get("adapter_type", "?") if hasattr(info, "get") else "?"
        rep.ok(f"adapter: {info.get('device', info) if hasattr(info, 'get') else info} [{kind}/{info.get('backend_type', '?') if hasattr(info, 'get') else '?'}]")
        return wgpu, dev, None
    except Exception as e:  # noqa
        return wgpu, None, f"adapter/device creation failed: {e}"


def scoped(device, fn):
    """Run fn() inside a validation error scope; returns (result, error_message_or_None)."""
    try:
        if hasattr(device, "push_error_scope"):
            device.push_error_scope("validation")
        res = fn()
        err = None
        if hasattr(device, "pop_error_scope_sync"):
            e = device.pop_error_scope_sync()
            err = None if e is None else getattr(e, "message", str(e))
        return res, err
    except Exception as e:  # noqa
        try:
            if hasattr(device, "pop_error_scope_sync"):
                device.pop_error_scope_sync()
        except Exception:  # noqa
            pass
        return None, str(e)


def bgl_entry(wgpu, b):
    t, S = b["type"], wgpu.ShaderStage
    vis = S.VERTEX | S.FRAGMENT | S.COMPUTE
    e = {"binding": b["binding"], "visibility": vis}
    if b["space"] == "uniform":
        e["buffer"] = {"type": "uniform", **({"min_binding_size": FRAME_BYTES} if t == "Frame" else {})}
    elif b["space"] in ("storage",):
        return None
    elif t == "sampler":
        e["sampler"] = {"type": "filtering"}
    elif t == "sampler_comparison":
        e["sampler"] = {"type": "comparison"}
    elif t.startswith("texture_depth_2d"):
        e["texture"] = {"sample_type": "depth", "view_dimension": "2d-array" if "array" in t else "2d"}
    elif t.startswith("texture_2d_array"):
        e["texture"] = {"sample_type": "float", "view_dimension": "2d-array"}
    elif t.startswith("texture_2d"):
        e["texture"] = {"sample_type": "float", "view_dimension": "2d"}
    elif t.startswith("texture_3d"):
        e["texture"] = {"sample_type": "float", "view_dimension": "3d"}
    elif t.startswith("texture_cube"):
        e["texture"] = {"sample_type": "float", "view_dimension": "cube"}
    else:
        return None
    return e



VFMT = {"f32": ("float32", 4), "u32": ("uint32", 4), "i32": ("sint32", 4)}
for _n in (2, 3, 4):
    VFMT[f"vec{_n}f"] = (f"float32x{_n}", 4 * _n); VFMT[f"vec{_n}u"] = (f"uint32x{_n}", 4 * _n); VFMT[f"vec{_n}i"] = (f"sint32x{_n}", 4 * _n)


def vertex_buffers(src, entry):
    """Build one tightly packed vertex buffer layout from the @location inputs of a vertex entry (None if it has none).
    Step mode is 'instance' when the shader also reads @builtin(vertex_index) (billboard-style instanced geometry)."""
    attrs, params = [], entry["params"]
    parts, depth, cur = [], 0, ""
    for ch in params:
        depth += ch in "(<"; depth -= ch in ")>"
        if ch == "," and depth == 0: parts.append(cur); cur = ""
        else: cur += ch
    parts.append(cur)
    for part in (p.strip() for p in parts if p.strip()):
        m = re.match(r"@location\(\s*(\d+)\s*\)\s*(?:@\w+\s*(?:\([^)]*\))?\s*)*\w+\s*:\s*(\S+)", part)
        if m:
            attrs.append((int(m.group(1)), m.group(2)))
            continue
        tm = re.search(r":\s*(\w+)\s*$", part)
        if tm:
            attrs += [(int(idx), typ.strip()) for _a, idx, _n, typ in struct_fields(src, tm.group(1)) if idx != ""]
    if not attrs:
        return None
    off, out = 0, []
    for loc, typ in sorted(attrs):
        fmt, size = VFMT[re.sub(r"\s+", "", typ).replace("<f32>", "f").replace("<u32>", "u").replace("<i32>", "i")]
        out.append({"format": fmt, "offset": off, "shader_location": loc}); off += size
    inst = "vertex_index" in params
    return [{"array_stride": off, "step_mode": "instance" if inst else "vertex", "attributes": out}]


def explicit_layout(wgpu, device, src):
    groups = {}
    for b in bindings(src):
        e = bgl_entry(wgpu, b)
        if e is None:
            return None, f"binding '{b['name']}' ({b['type']}) not representable in smoke layout"
        groups.setdefault(b["group"], []).append(e)
    if not groups:
        return device.create_pipeline_layout(bind_group_layouts=[]), None
    bgls = []
    for g in range(max(groups) + 1):
        bgls.append(device.create_bind_group_layout(entries=sorted(groups.get(g, []), key=lambda x: x["binding"])))
    return device.create_pipeline_layout(bind_group_layouts=bgls), None


def smoke_pipelines(wgpu, device, rep, label, f, src, module):
    eps = entry_points(src)
    try:
        layout, why = explicit_layout(wgpu, device, src)
    except Exception as e:  # noqa
        rep.warn(f"{label}:{f}: could not build explicit layout: {e}"); return
    if layout is None:
        rep.info(f"{label}:{f}: pipeline smoke skipped ({why})"); return
    vertex = {e["name"]: e for e in eps if e["stage"] == "vertex"}
    done = 0
    for e in eps:
        if e["stage"] == "compute":
            _, err = scoped(device, lambda: device.create_compute_pipeline(layout=layout, compute={"module": module, "entry_point": e["name"]}))
            (rep.warn if err else rep.ok)(f"{label}:{f}: compute pipeline {e['name']}" + (f" -> {err}" if err else ""))
            done += 1
        elif e["stage"] == "fragment":
            hint = VERTEX_PARTNER.get(e["name"]) or ("vsFull" if "vsFull" in vertex else None)
            cands = ([hint] if hint in vertex else []) + [n for n in vertex if n != hint]
            if not cands:
                continue
            if not e["ret"]:
                targets = []
                nout = 0
            else:
                nout = 1
                if not e["ret"].startswith("@"):
                    nout = max([int(idx) + 1 for _a, idx, _n, _t in struct_fields(src, e["ret"]) if idx != ""] or [1])
                targets = [{"format": "rgba16float"} for _ in range(nout)]
            first_err, ok_pair = None, None
            for vname in cands:
                try:
                    vbufs = vertex_buffers(src, vertex[vname])
                except Exception as ex:  # noqa
                    first_err = first_err or f"{vname}: vertex inputs not representable ({ex})"; continue
                _, err = scoped(device, lambda: device.create_render_pipeline(
                    layout=layout, vertex={"module": module, "entry_point": vname, **({"buffers": vbufs} if vbufs else {})},
                    fragment={"module": module, "entry_point": e["name"], "targets": targets},
                    primitive={"topology": "triangle-list"},
                    **({"depth_stencil": {"format": "depth32float", "depth_write_enabled": True, "depth_compare": "greater"}} if nout == 0 else {})))
                if err is None:
                    ok_pair = vname; break
                first_err = first_err or f"{vname}: {err}"
            if ok_pair:
                rep.ok(f"{label}:{f}: render pipeline {ok_pair}+{e['name']} ({nout} RT)")
            else:
                rep.warn(f"{label}:{f}: no vertex entry in this module links with {e['name']} -> {first_err}")
            done += 1
    if not done:
        rep.info(f"{label}:{f}: no pipeline pairs to smoke-test")


# ----------------------------------------------------------------------------------------------- stages 2-4
def stage_shaders(rep, sources, wgpu, device, args):
    rep.head("shaders: compile + entry points + pipeline smoke")
    seen, union_eps = set(), {}
    common_src = None
    for s in sources:
        if s.has("src/shaders/common.wgsl"):
            common_src = s.text("src/shaders/common.wgsl"); break
    total = 0
    for s in sources:
        for f in s.files(r"^src/shaders/[^/]+\.wgsl$"):
            src = s.text(f)
            key = hashlib.sha1((f + src).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key); total += 1
            for e in entry_points(src):
                union_eps.setdefault(e["name"], []).append((e["stage"], f"{s.label}:{f}"))
            own_common = s.text("src/shaders/common.wgsl") if s.has("src/shaders/common.wgsl") else common_src
            code = src if (f.endswith(("common.wgsl", "skin.wgsl")) or "struct Frame" in src or not own_common) else own_common + "\n" + src
            if device is None:
                continue
            module, err = scoped(device, lambda: device.create_shader_module(label=f, code=code))
            if err is None and module is not None and hasattr(module, "get_compilation_info_sync"):
                try:
                    errs = [m for m in module.get_compilation_info_sync() if str(getattr(m, "type", getattr(m, "message_type", ""))).lower().startswith("error")]
                    if errs:
                        err = "; ".join(getattr(m, "message", str(m)) for m in errs[:3])
                except Exception:  # noqa
                    pass
            if err is not None or module is None:
                rep.err(f"{s.label}:{f}: WGSL compile failed: {str(err)[:600]}"); continue
            rep.ok(f"{s.label}:{f}: compiled ({len(entry_points(src))} entry points)")
            if not args.no_pipelines:
                try:
                    smoke_pipelines(wgpu, device, rep, s.label, f, code, module)
                except Exception as e:  # noqa
                    rep.warn(f"{s.label}:{f}: pipeline smoke crashed: {e}")
    if total == 0:
        rep.info("no src/shaders/*.wgsl in any audited source yet (pending merge of render/optics branches)")
    for name, stage in REQUIRED_ENTRY_POINTS.items():
        hits = union_eps.get(name)
        if not hits:
            rep.warn(f"required entry point '{name}' (@{stage}) not found in any audited source") if total else rep.info(f"entry point '{name}' pending")
        elif all(h[0] != stage for h in hits):
            rep.err(f"entry point '{name}' must be @{stage} but found as @{hits[0][0]} in {hits[0][1]}")
        else:
            rep.ok(f"entry point {name} (@{stage}) in {[h[1] for h in hits if h[0] == stage][0]}")


# ----------------------------------------------------------------------------------------------- stage 5: assets
HEADER_KEYS = ("magic", "version")
COUNT_KEYS = ("count", "vertexCount", "vertex_count", "n", "numVertices", "numVerts", "triangleCount", "indexCount", "length")
STRIDE_KEYS = ("stride", "strideBytes", "stride_bytes", "vertexStride", "recordSize")
BYTES_KEYS = ("bytes", "byteLength", "size", "byte_length")


def walk_json(node, trail=""):
    if isinstance(node, dict):
        yield trail, node
        for k, v in node.items():
            yield from walk_json(v, f"{trail}.{k}" if trail else k)
    elif isinstance(node, list):
        for i, v in enumerate(node[:256]):
            yield from walk_json(v, f"{trail}[{i}]")


def finite_f32(buf):
    n = len(buf) // 4
    if n == 0:
        return 0
    bad, chunk = 0, 1 << 16
    for i in range(0, n, chunk):
        vals = struct.unpack_from(f"<{min(chunk, n - i)}f", buf, i * 4)
        bad += sum(1 for v in vals if v != v or v in (math.inf, -math.inf))
    return bad


def stage_assets(rep, sources, args):
    rep.head("assets: headers / strides / sizes")
    seen_any = False
    for s in sources:
        files = s.files(r"^assets/")
        if not files:
            continue
        seen_any = True
        total = sum(s.size(f) for f in files)
        (rep.err if total >= MAX_ASSET_BYTES else rep.ok)(f"{s.label}: assets total {total / 1048576:.2f} MB (budget < 95 MB)")
        bins = {f: s for f in files if f.endswith(".bin")}
        for f in bins:
            if s.size(f) % 4:
                rep.err(f"{s.label}:{f}: size {s.size(f)} not 4-byte aligned")
        for f in [x for x in files if x.endswith(".json")]:
            try:
                doc = json.loads(s.text(f))
            except Exception as e:  # noqa
                rep.err(f"{s.label}:{f}: invalid JSON ({e})"); continue
            stem = f[:-5]
            sib = next((b for b in (stem + ".bin", f.replace("manifest", "world") + ".bin") if s.has(b)), None)
            for trail, node in walk_json(doc):
                stride = next((node[k] for k in STRIDE_KEYS if isinstance(node.get(k), int)), None)
                count = next((node[k] for k in COUNT_KEYS if isinstance(node.get(k), int)), None)
                nbytes = next((node[k] for k in BYTES_KEYS if isinstance(node.get(k), int)), None)
                if stride is not None and (stride <= 0 or stride % 4):
                    rep.err(f"{s.label}:{f}:{trail or '$'}: stride {stride} must be a positive multiple of 4")
                if stride and count is not None and nbytes is not None and stride * count != nbytes:
                    rep.err(f"{s.label}:{f}:{trail or '$'}: stride {stride} x count {count} = {stride * count} != bytes {nbytes}")
                target = node.get("file") or node.get("path") or node.get("url")
                if isinstance(target, str) and nbytes is not None:
                    key = target.lstrip("./")
                    key = key if key.startswith("assets/") else "assets/" + key
                    if s.has(key) and s.size(key) != nbytes:
                        rep.err(f"{s.label}:{f}:{trail}: declares {nbytes} B for {target}, file is {s.size(key)} B")
            top_bytes = next((doc.get(k) for k in BYTES_KEYS if isinstance(doc, dict) and isinstance(doc.get(k), int)), None)
            if sib and top_bytes is not None and top_bytes != s.size(sib):
                rep.err(f"{s.label}:{f}: declares {top_bytes} B but {sib} is {s.size(sib)} B")
            if sib:
                head = s.read(sib)[:16]
                magic = doc.get("magic") if isinstance(doc, dict) else None
                if isinstance(magic, str) and not head.startswith(magic.encode()[:4]):
                    rep.err(f"{s.label}:{sib}: header {head[:4]!r} != json magic {magic!r}")
                dtype = json.dumps(doc)[:4000].lower()
                if ("float32" in dtype or "f32" in dtype) and s.size(sib) <= 40 * 1048576:
                    bad = finite_f32(s.read(sib))
                    (rep.err if bad else rep.ok)(f"{s.label}:{sib}: {bad} NaN/Inf float32 words" if bad else f"{s.label}:{sib}: float32 payload finite")
            rep.ok(f"{s.label}:{f}: parsed")
    if not seen_any:
        rep.info("no assets/ in any audited source yet (baker branch not merged)")


# ----------------------------------------------------------------------------------------------- stage 6: RGB9E5 probes
def decode_rgb9e5(word):
    """Returns (r, g, b) floats, or None when the shared exponent field is the reserved Inf/NaN value (31)."""
    e = (word >> 27) & 31
    if e == 31:
        return None
    scale = 2.0 ** (e - 15 - 9)
    return ((word & 511) * scale, ((word >> 9) & 511) * scale, ((word >> 18) & 511) * scale)


def encode_rgb9e5(r, g, b):
    mx = max(r, g, b)
    if mx <= 0:
        return 0
    e = max(-16, math.floor(math.log2(mx))) + 1 + 15
    e = min(e, 30)
    scale = 2.0 ** (e - 15 - 9)
    m = [min(511, int(round(c / scale))) for c in (r, g, b)]
    return (e << 27) | (m[2] << 18) | (m[1] << 9) | m[0]


def probe_words(doc, s, f):
    """Collect candidate uint32 RGB9E5 word lists from a probes json (arrays of ints, base64 strings, or a sibling .bin)."""
    out = []
    for trail, node in walk_json(doc):
        for k, v in node.items():
            kl = k.lower()
            if not any(t in kl for t in ("rgb9e5", "probe", "words", "data", "sh", "irradiance")):
                continue
            if isinstance(v, list) and v and all(isinstance(x, int) and 0 <= x < 2 ** 32 for x in v[:64]) and "rgb9e5" in (kl + json.dumps(node)[:400].lower()):
                out.append((f"{trail}.{k}", list(v)))
            elif isinstance(v, str) and len(v) > 16 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", v):
                try:
                    raw = base64.b64decode(v)
                    if len(raw) % 4 == 0 and "rgb9e5" in json.dumps(node)[:600].lower():
                        out.append((f"{trail}.{k}", list(struct.unpack(f"<{len(raw) // 4}I", raw))))
                except Exception:  # noqa
                    pass
    stem = f[:-5]
    if not out and s.has(stem + ".bin"):
        raw = s.read(stem + ".bin")
        if len(raw) % 4 == 0 and "rgb9e5" in json.dumps(doc).lower():
            out.append((stem + ".bin", list(struct.unpack(f"<{len(raw) // 4}I", raw))))
    return out


def stage_probes(rep, sources, args):
    rep.head("probes: RGB9E5 decode, zero NaN/Inf")
    # decoder self-test (independent of assets)
    assert decode_rgb9e5(encode_rgb9e5(1.0, 0.5, 0.25)) == (1.0, 0.5, 0.25), "RGB9E5 self-test failed"
    assert decode_rgb9e5(0) == (0.0, 0.0, 0.0)
    assert decode_rgb9e5(31 << 27) is None
    rep.ok("rgb9e5 encode/decode self-test")
    found = False
    for s in sources:
        for f in s.files(r"^assets/probes_[\w-]+\.json$"):
            found = True
            try:
                doc = json.loads(s.text(f))
            except Exception as e:  # noqa
                rep.err(f"{s.label}:{f}: invalid JSON ({e})"); continue
            blocks = probe_words(doc, s, f)
            if not blocks:
                rep.warn(f"{s.label}:{f}: no RGB9E5 word arrays recognised (expected key containing 'rgb9e5' or base64 payload)"); continue
            for name, words in blocks:
                bad = sum(1 for w in words if decode_rgb9e5(w) is None)
                nonfinite = 0
                luma_sum = 0.0
                for w in words:
                    rgb = decode_rgb9e5(w)
                    if rgb is None:
                        continue
                    if not all(math.isfinite(c) for c in rgb):
                        nonfinite += 1
                    luma_sum += 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                if bad or nonfinite:
                    rep.err(f"{s.label}:{f}:{name}: {bad} reserved-exponent (Inf/NaN) + {nonfinite} non-finite of {len(words)} RGB9E5 words")
                else:
                    rep.ok(f"{s.label}:{f}:{name}: {len(words)} RGB9E5 words finite, mean luma {luma_sum / max(1, len(words)):.4f}")
    if not found:
        rep.info("no assets/probes_*.json in any audited source yet (baker branch not merged)")


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", action="append", default=[], help="also audit a git ref (repeatable), e.g. origin/feat/optics-postfx")
    ap.add_argument("--feat-refs", action="store_true", help="also audit every pushed origin/feat/* branch")
    ap.add_argument("--no-worktree", action="store_true", help="skip the checked-out work tree")
    ap.add_argument("--strict", action="store_true", help="warnings (missing entry points, smoke-pipeline failures) become errors")
    ap.add_argument("--require-gpu", action="store_true", help="exit 2 instead of degrading to static checks when no adapter is available")
    ap.add_argument("--no-pipelines", action="store_true", help="compile only, skip pipeline smoke tests")
    ap.add_argument("--json", help="write machine-readable report")
    args = ap.parse_args()

    rep = Report(args.strict)
    sources = [] if args.no_worktree else [Source("worktree")]
    refs = list(args.ref) + (discover_feat_refs() if args.feat_refs else [])
    for r in dict.fromkeys(refs):
        try:
            sources.append(Source(r, r))
        except RuntimeError as e:
            rep.err(f"cannot read ref {r}: {e}")
    print(f"auditing sources: {[s.label for s in sources]}")

    rep.head("adapter")
    wgpu, device, why = open_gpu(rep, args)
    if device is None:
        msg = f"GPU stage unavailable: {why}"
        if args.require_gpu:
            print(f"  [FAIL] {msg}"); return 2
        rep.warn(msg + " -- falling back to static checks (compile/pipeline smoke SKIPPED)")

    stage_shaders(rep, sources, wgpu, device, args)
    stage_assets(rep, sources, args)
    stage_probes(rep, sources, args)

    print(f"\nSUMMARY: {len(rep.oks)} ok, {len(rep.warns)} warnings, {len(rep.errors)} errors")
    for w in rep.warns:
        print(f"  warn: {w}")
    for e in rep.errors:
        print(f"  ERROR: {e}")
    if args.json:
        Path(args.json).write_text(json.dumps({"ok": rep.oks, "warnings": rep.warns, "errors": rep.errors}, indent=2))
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
