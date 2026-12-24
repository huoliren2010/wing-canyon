#!/usr/bin/env node
// Wing Canyon — Pre-deploy static guard for GitHub Pages subpath hosting.
// Checks:
//   1. Every relative ES module import/re-export includes .js/.mjs and exists (exact case).
//   2. Every named/default import matches an actual export (including re-exports).
//   3. Zero root-slash asset/code paths in index.html and src/**/*.js (breaks /wing-canyon/).
//   4. No single repository file exceeds 25 MB.
//   5. No credential/secret patterns appear in repository text files.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

export const MAX_FILE_BYTES = 25 * 1024 * 1024; // 25 MB

const IGNORED_DIRS = new Set(['.git', 'node_modules']);
const ASSET_EXT_RE = /\.(?:wgsl|bin|json|png|jpe?g|webp|avif|gif|svg|ico|wav|mp3|ogg|flac|m4a|glb|gltf|ktx2|wasm|css|js|mjs|html|woff2?|ttf|otf)$/i;
const ROOT_PREFIX_RE = /^\/(?:assets|src|shaders|pipeline|contracts|audio|textures|models|scripts)\//i;

const SECRET_PATTERNS = [
  { label: 'GitHub classic token', re: /\bgh[pousr]_[A-Za-z0-9_]{36,}\b/g },
  { label: 'GitHub fine-grained token', re: /\bgithub_pat_[A-Za-z0-9_]{22,}\b/g },
  { label: 'AWS access key ID', re: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g },
  { label: 'API secret key (sk-)', re: /\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{32,}\b/g },
  { label: 'Google API key', re: /\bAIza[0-9A-Za-z_-]{35}\b/g },
  { label: 'Slack token', re: /\bxox[baprs]-[0-9A-Za-z-]{10,}\b/g },
  { label: 'PEM private key block', re: /-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----/g },
  {
    label: 'Hardcoded credential assignment',
    re: /\b(?:password|passwd|api_?key|secret_?key|access_?token|auth_?token)\s*[:=]\s*['"](?!(?:YOUR_|EXAMPLE|PLACEHOLDER|<|\*|process\.env|import\.meta))[^'"\s]{12,}['"]/gi
  }
];

function redactSecret(raw) {
  if (raw.length <= 10) return '***';
  return `${raw.slice(0, 4)}...${raw.slice(-3)}`;
}

function lineNumberAt(text, index) {
  let line = 1;
  for (let i = 0; i < index && i < text.length; i++) {
    if (text.charCodeAt(i) === 10) line++;
  }
  return line;
}

/**
 * Strip JS line/block comments while preserving string/template literals and newlines
 * so regex-based import/export/fetch scans stay accurate without false positives.
 */
function stripJsComments(source) {
  let out = '';
  let i = 0;
  const n = source.length;
  let state = 'code'; // code | sq | dq | bt | line | block

  while (i < n) {
    const ch = source[i];
    const next = source[i + 1];

    if (state === 'code') {
      if (ch === '/' && next === '/') {
        state = 'line';
        out += '  ';
        i += 2;
      } else if (ch === '/' && next === '*') {
        state = 'block';
        out += '  ';
        i += 2;
      } else if (ch === "'") {
        state = 'sq';
        out += ch;
        i++;
      } else if (ch === '"') {
        state = 'dq';
        out += ch;
        i++;
      } else if (ch === '`') {
        state = 'bt';
        out += ch;
        i++;
      } else {
        out += ch;
        i++;
      }
    } else if (state === 'line') {
      if (ch === '\n') {
        state = 'code';
        out += '\n';
      } else {
        out += ' ';
      }
      i++;
    } else if (state === 'block') {
      if (ch === '*' && next === '/') {
        state = 'code';
        out += '  ';
        i += 2;
      } else {
        out += ch === '\n' ? '\n' : ' ';
        i++;
      }
    } else if (state === 'sq' || state === 'dq' || state === 'bt') {
      const quote = state === 'sq' ? "'" : state === 'dq' ? '"' : '`';
      if (ch === '\\' && i + 1 < n) {
        out += ch + next;
        i += 2;
      } else if (ch === quote) {
        state = 'code';
        out += ch;
        i++;
      } else {
        out += ch;
        i++;
      }
    }
  }
  return out;
}

function stripHtmlComments(source) {
  return source.replace(/<!--[\s\S]*?-->/g, (m) => m.replace(/[^\n]/g, ' '));
}

function walkFiles(dir, { filter = null, skipDirs = IGNORED_DIRS } = {}) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      if (skipDirs.has(entry.name)) continue;
      results.push(...walkFiles(path.join(dir, entry.name), { filter, skipDirs }));
    } else if (entry.isFile()) {
      const full = path.join(dir, entry.name);
      if (!filter || filter(full)) results.push(full);
    }
  }
  return results;
}

function existsExactCase(targetPath) {
  const abs = path.resolve(targetPath);
  const parsed = path.parse(abs);
  let current = parsed.root;
  const parts = abs.slice(parsed.root.length).split(path.sep).filter(Boolean);
  for (const part of parts) {
    let entries;
    try {
      entries = fs.readdirSync(current);
    } catch {
      return false;
    }
    if (!entries.includes(part)) return false;
    current = path.join(current, part);
  }
  try {
    return fs.statSync(current).isFile();
  } catch {
    return false;
  }
}

function parseNamedList(rawList) {
  const items = [];
  for (const part of rawList.split(',')) {
    const trimmed = part.trim().replace(/^type\s+/, '');
    if (!trimmed) continue;
    const asMatch = trimmed.match(/^([A-Za-z_$][\w$]*|\*)\s+as\s+([A-Za-z_$][\w$]*)$/);
    if (asMatch) {
      items.push({ imported: asMatch[1], local: asMatch[2] });
    } else if (/^[A-Za-z_$][\w$]*$/.test(trimmed)) {
      items.push({ imported: trimmed, local: trimmed });
    }
  }
  return items;
}

function parseJsImports(cleaned) {
  const imports = [];

  // Static import ... from '...'
  const importFromRe = /\bimport\s+(type\s+)?([\s\S]*?)\s+from\s+(['"])([^'"]+)\3/g;
  for (const m of cleaned.matchAll(importFromRe)) {
    if (m[1]) continue; // ignore TS-style `import type`
    const clause = m[2].trim();
    const spec = m[4];
    const line = lineNumberAt(cleaned, m.index);
    const names = [];
    let hasDefault = false;
    const braceMatch = clause.match(/\{([\s\S]*?)\}/);
    if (braceMatch) {
      for (const it of parseNamedList(braceMatch[1])) {
        names.push(it.imported);
      }
    }
    const beforeBrace = clause.replace(/\{[\s\S]*?\}/, '').replace(/\*\s+as\s+[A-Za-z_$][\w$]*/, '').replace(/,/g, '').trim();
    if (/^[A-Za-z_$][\w$]*$/.test(beforeBrace)) {
      hasDefault = true;
    }
    imports.push({ kind: 'import', spec, names, hasDefault, line });
  }

  // Side-effect import '...'
  const sideEffectRe = /\bimport\s+(['"])([^'"]+)\1/g;
  for (const m of cleaned.matchAll(sideEffectRe)) {
    imports.push({ kind: 'side-effect', spec: m[2], names: [], hasDefault: false, line: lineNumberAt(cleaned, m.index) });
  }

  // Re-export: export { ... } from '...' / export * from '...' / export * as ns from '...'
  const exportFromRe = /\bexport\s+(type\s+)?(\*(?:\s+as\s+[A-Za-z_$][\w$]*)?|\{[\s\S]*?\})\s+from\s+(['"])([^'"]+)\3/g;
  for (const m of cleaned.matchAll(exportFromRe)) {
    if (m[1]) continue;
    const clause = m[2].trim();
    const spec = m[4];
    const names = [];
    if (clause.startsWith('{')) {
      for (const it of parseNamedList(clause.slice(1, -1))) {
        names.push(it.imported);
      }
    }
    imports.push({ kind: 're-export', spec, names, hasDefault: false, line: lineNumberAt(cleaned, m.index) });
  }

  // Dynamic import('...')
  const dynImportRe = /\bimport\s*\(\s*(['"`])([^'"`$]+)\1\s*\)/g;
  for (const m of cleaned.matchAll(dynImportRe)) {
    imports.push({ kind: 'dynamic', spec: m[2], names: [], hasDefault: false, line: lineNumberAt(cleaned, m.index) });
  }

  return imports;
}

function parseDestructuredBindings(pattern) {
  const out = [];
  let depth = 0;
  let token = '';
  const flush = (seg) => {
    const t = seg.trim().split('=')[0].trim();
    if (!t || t.startsWith('...')) {
      const rest = t.replace(/^\.\.\./, '').trim();
      if (/^[A-Za-z_$][\w$]*$/.test(rest)) out.push(rest);
      return;
    }
    const colon = t.indexOf(':');
    if (colon >= 0) {
      const alias = t.slice(colon + 1).trim();
      if (/^[A-Za-z_$][\w$]*$/.test(alias)) out.push(alias);
    } else if (/^[A-Za-z_$][\w$]*$/.test(t)) {
      out.push(t);
    }
  };
  for (const ch of pattern) {
    if (ch === '{' || ch === '[' || ch === '(') depth++;
    else if (ch === '}' || ch === ']' || ch === ')') depth--;
    if (ch === ',' && depth === 0) {
      flush(token);
      token = '';
    } else {
      token += ch;
    }
  }
  flush(token);
  return out;
}

function parseLocalExports(cleaned) {
  const names = new Set();
  const starSources = [];

  // export default ...
  if (/\bexport\s+default\b/.test(cleaned)) names.add('default');

  // export [async] function [*] Name
  for (const m of cleaned.matchAll(/\bexport\s+(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)/g)) {
    names.add(m[1]);
  }
  // export class Name
  for (const m of cleaned.matchAll(/\bexport\s+class\s+([A-Za-z_$][\w$]*)/g)) {
    names.add(m[1]);
  }
  // export const|let|var (supports multi-line comma-separated declarators and destructuring)
  for (const m of cleaned.matchAll(/\bexport\s+(?:const|let|var)\s+/g)) {
    let i = m.index + m[0].length;
    const n = cleaned.length;
    let depth = 0;
    let inInit = false;
    let lhs = '';
    const flushLhs = () => {
      const t = lhs.trim();
      lhs = '';
      if (!t) return;
      if ((t.startsWith('{') && t.endsWith('}')) || (t.startsWith('[') && t.endsWith(']'))) {
        for (const id of parseDestructuredBindings(t.slice(1, -1))) names.add(id);
      } else {
        const id = t.match(/^([A-Za-z_$][\w$]*)/);
        if (id) names.add(id[1]);
      }
    };
    let quote = null;
    while (i < n) {
      const ch = cleaned[i];
      if (quote) {
        if (ch === '\\' && i + 1 < n) { i += 2; continue; }
        if (ch === quote) quote = null;
        if (!inInit) lhs += ch;
        i++;
        continue;
      }
      if (ch === "'" || ch === '"' || ch === '`') {
        quote = ch;
        if (!inInit) lhs += ch;
        i++;
        continue;
      }
      if (ch === '(' || ch === '[' || ch === '{') {
        depth++;
        if (!inInit) lhs += ch;
      } else if (ch === ')' || ch === ']' || ch === '}') {
        depth = Math.max(0, depth - 1);
        if (!inInit) lhs += ch;
      } else if (depth === 0) {
        if (ch === ';') {
          flushLhs();
          break;
        }
        if (ch === '=' && !inInit && cleaned[i + 1] !== '=') {
          inInit = true;
        } else if (ch === ',') {
          flushLhs();
          inInit = false;
        } else if (ch === '\n' && inInit) {
          const rest = cleaned.slice(i + 1);
          const prevNonWs = cleaned.slice(0, i).trimEnd().slice(-1);
          if (
            prevNonWs !== ',' && prevNonWs !== '=' && prevNonWs !== '?' && prevNonWs !== ':' &&
            prevNonWs !== '+' && prevNonWs !== '-' && prevNonWs !== '*' && prevNonWs !== '/' &&
            prevNonWs !== '&' && prevNonWs !== '|' &&
            /^[ \t]*(?:export|import|function|async\s+function|class|const|let|var|return|if|for|while|switch|try)\b/.test(rest)
          ) {
            flushLhs();
            break;
          }
        } else if (!inInit) {
          lhs += ch;
        }
      } else if (!inInit) {
        lhs += ch;
      }
      i++;
    }
    if (lhs.trim()) flushLhs();
  }
  // export { a, b as c } [from '...']
  for (const m of cleaned.matchAll(/\bexport\s+\{([\s\S]*?)\}(?:\s+from\s+(['"])([^'"]+)\2)?/g)) {
    for (const it of parseNamedList(m[1])) {
      names.add(it.local);
    }
  }
  // export * as ns from '...'
  for (const m of cleaned.matchAll(/\bexport\s+\*\s+as\s+([A-Za-z_$][\w$]*)\s+from\s+(['"])([^'"]+)\2/g)) {
    names.add(m[1]);
  }
  // export * from '...'
  for (const m of cleaned.matchAll(/\bexport\s+\*\s+from\s+(['"])([^'"]+)\1/g)) {
    starSources.push(m[2]);
  }

  return { names, starSources };
}

function isRootSlashAssetPath(val) {
  if (!val || typeof val !== 'string') return false;
  if (!val.startsWith('/') || val.startsWith('//')) return false;
  if (val === '/') return false;
  if (ROOT_PREFIX_RE.test(val)) return true;
  const clean = val.split(/[?#]/, 1)[0];
  return ASSET_EXT_RE.test(clean);
}

function findRootSlashPathsInJs(cleaned) {
  const hits = [];
  const seen = new Set();

  // Explicit fetch(...) / new URL(...) calls
  const callRe = /\b(?:fetch|new\s+URL)\s*\(\s*(['"`])(\/[^'"`\s]+)\1/g;
  for (const m of cleaned.matchAll(callRe)) {
    const val = m[2];
    if (val.startsWith('//')) continue;
    const line = lineNumberAt(cleaned, m.index);
    const key = `${line}:${val}`;
    if (!seen.has(key)) {
      seen.add(key);
      hits.push({ line, value: val, reason: 'root-slash fetch/URL path' });
    }
  }

  // String literals referencing root-slash asset/module paths
  const strRe = /(['"`])(\/[^'"`\r\n]+)\1/g;
  for (const m of cleaned.matchAll(strRe)) {
    const val = m[2];
    if (!isRootSlashAssetPath(val)) continue;
    const line = lineNumberAt(cleaned, m.index);
    const key = `${line}:${val}`;
    if (!seen.has(key)) {
      seen.add(key);
      hits.push({ line, value: val, reason: 'root-slash asset path' });
    }
  }

  return hits;
}

function findRootSlashPathsInHtml(rawHtml) {
  const cleaned = stripHtmlComments(rawHtml);
  const hits = [];
  const attrRe = /\b(?:src|href|poster|data)\s*=\s*(['"])(\/[^'"]*)\1/gi;
  for (const m of cleaned.matchAll(attrRe)) {
    const val = m[2];
    if (!val || val.startsWith('//') || val === '/') continue;
    hits.push({ line: lineNumberAt(cleaned, m.index), value: val, reason: 'root-slash HTML attribute' });
  }
  const cssUrlRe = /url\(\s*(['"]?)(\/[^'")\s]+)\1\s*\)/gi;
  for (const m of cleaned.matchAll(cssUrlRe)) {
    const val = m[2];
    if (!val || val.startsWith('//')) continue;
    hits.push({ line: lineNumberAt(cleaned, m.index), value: val, reason: 'root-slash CSS url()' });
  }
  return hits;
}

export function verifyPagesReady(rootDir = process.cwd(), options = {}) {
  const absRoot = path.resolve(rootDir);
  const maxFileBytes = options.maxFileBytes ?? MAX_FILE_BYTES;
  const errors = [];
  const warnings = [];
  const exportsCache = new Map();
  const rel = (p) => path.relative(absRoot, p).replace(/\\/g, '/');

  function getExports(absFile, visiting = new Set()) {
    if (exportsCache.has(absFile)) return exportsCache.get(absFile);
    if (visiting.has(absFile)) return new Set();
    visiting.add(absFile);

    let source;
    try {
      source = fs.readFileSync(absFile, 'utf8');
    } catch {
      return new Set();
    }
    const cleaned = stripJsComments(source);
    const { names, starSources } = parseLocalExports(cleaned);
    for (const starSpec of starSources) {
      if (starSpec.startsWith('./') || starSpec.startsWith('../')) {
        const target = path.resolve(path.dirname(absFile), starSpec);
        if (existsExactCase(target)) {
          for (const n of getExports(target, visiting)) {
            if (n !== 'default') names.add(n);
          }
        }
      }
    }
    visiting.delete(absFile);
    exportsCache.set(absFile, names);
    return names;
  }

  function checkJsFile(absFile) {
    const source = fs.readFileSync(absFile, 'utf8');
    const cleaned = stripJsComments(source);
    const fileRel = rel(absFile);

    // 1. Check imports & re-exports
    for (const imp of parseJsImports(cleaned)) {
      const { spec, names, hasDefault, line, kind } = imp;
      if (spec.startsWith('/') && !spec.startsWith('//')) {
        errors.push(`${fileRel}:${line}: root-slash module specifier "${spec}" breaks GitHub Pages subpath hosting`);
        continue;
      }
      if (!spec.startsWith('./') && !spec.startsWith('../')) continue;

      if (!/\.(?:js|mjs)$/i.test(spec)) {
        errors.push(`${fileRel}:${line}: relative ${kind} "${spec}" must include explicit .js/.mjs extension`);
        continue;
      }

      const targetPath = path.resolve(path.dirname(absFile), spec);
      if (!existsExactCase(targetPath)) {
        errors.push(`${fileRel}:${line}: relative ${kind} "${spec}" resolves to missing file (or case mismatch)`);
        continue;
      }

      if (hasDefault || names.length > 0) {
        const targetExports = getExports(targetPath);
        if (hasDefault && !targetExports.has('default')) {
          errors.push(`${fileRel}:${line}: default import from "${spec}" not exported by ${rel(targetPath)}`);
        }
        for (const name of names) {
          if (name === '*') continue;
          if (!targetExports.has(name)) {
            errors.push(`${fileRel}:${line}: named ${kind} "${name}" is not exported by ${rel(targetPath)}`);
          }
        }
      }
    }

    // 2. Check root-slash fetch / asset paths
    for (const hit of findRootSlashPathsInJs(cleaned)) {
      errors.push(`${fileRel}:${hit.line}: ${hit.reason} "${hit.value}" breaks GitHub Pages subpath hosting`);
    }
  }

  // Scan index.html (if present)
  const indexPath = path.join(absRoot, 'index.html');
  let htmlChecked = false;
  if (fs.existsSync(indexPath)) {
    htmlChecked = true;
    const rawHtml = fs.readFileSync(indexPath, 'utf8');
    for (const hit of findRootSlashPathsInHtml(rawHtml)) {
      errors.push(`index.html:${hit.line}: ${hit.reason} "${hit.value}" breaks GitHub Pages subpath hosting`);
    }
    // Check inline module scripts
    const scriptRe = /<script\b[^>]*type\s*=\s*(['"])module\1[^>]*>([\s\S]*?)<\/script>/gi;
    for (const m of stripHtmlComments(rawHtml).matchAll(scriptRe)) {
      const body = stripJsComments(m[2]);
      const baseLine = lineNumberAt(rawHtml, m.index) - 1;
      for (const imp of parseJsImports(body)) {
        const { spec, line } = imp;
        if (spec.startsWith('/') && !spec.startsWith('//')) {
          errors.push(`index.html:${baseLine + line}: root-slash module import "${spec}" breaks subpath hosting`);
        } else if (spec.startsWith('./') || spec.startsWith('../')) {
          if (!/\.(?:js|mjs)$/i.test(spec)) {
            errors.push(`index.html:${baseLine + line}: relative import "${spec}" must include .js/.mjs extension`);
          } else if (!existsExactCase(path.resolve(absRoot, spec))) {
            errors.push(`index.html:${baseLine + line}: relative import "${spec}" resolves to missing file`);
          }
        }
      }
      for (const hit of findRootSlashPathsInJs(body)) {
        errors.push(`index.html:${baseLine + hit.line}: ${hit.reason} "${hit.value}" breaks subpath hosting`);
      }
    }
  } else {
    warnings.push('index.html not present in repository yet (skipped HTML check)');
  }

  // Scan all src/**/*.js (and .mjs)
  const srcFiles = walkFiles(path.join(absRoot, 'src'), {
    filter: (f) => /\.(?:js|mjs)$/i.test(f)
  }).sort();
  for (const file of srcFiles) {
    checkJsFile(file);
  }

  // Scan entire repo for >25 MB files and credentials
  const allFiles = walkFiles(absRoot);
  for (const file of allFiles) {
    const fileRel = rel(file);
    const stat = fs.statSync(file);
    if (stat.size > maxFileBytes) {
      errors.push(`${fileRel}: file size ${(stat.size / (1024 * 1024)).toFixed(2)} MB exceeds ${(maxFileBytes / (1024 * 1024)).toFixed(2)} MB limit`);
    }
    if (stat.size > 2 * 1024 * 1024) continue; // skip huge files for text secret scan
    const buf = fs.readFileSync(file);
    if (buf.includes(0)) continue; // skip binary files
    const text = buf.toString('utf8');
    for (const pat of SECRET_PATTERNS) {
      pat.re.lastIndex = 0;
      for (const m of text.matchAll(pat.re)) {
        const line = lineNumberAt(text, m.index);
        errors.push(`${fileRel}:${line}: potential ${pat.label} detected (${redactSecret(m[0])})`);
      }
    }
  }

  return {
    ok: errors.length === 0,
    errors,
    warnings,
    stats: {
      htmlChecked,
      srcFilesChecked: srcFiles.length,
      repoFilesChecked: allFiles.length
    }
  };
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (isMain) {
  const targetDir = process.argv[2] ? path.resolve(process.argv[2]) : process.cwd();
  const result = verifyPagesReady(targetDir);
  for (const w of result.warnings) {
    console.warn(`[WARN] ${w}`);
  }
  if (!result.ok) {
    for (const e of result.errors) {
      console.error(`[FAIL] ${e}`);
    }
    console.error(
      `verify_pages_ready: FAILED (${result.errors.length} error(s) across ${result.stats.srcFilesChecked} src module(s), ${result.stats.repoFilesChecked} repo file(s))`
    );
    process.exit(1);
  }
  console.log(
    `verify_pages_ready: PASS (0 errors across ${result.stats.srcFilesChecked} src module(s), ${result.stats.repoFilesChecked} repo file(s), html=${result.stats.htmlChecked})`
  );
}
