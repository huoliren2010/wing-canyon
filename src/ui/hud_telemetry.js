// Wing Canyon (风峡翼装) — src/ui/hud_telemetry.js   [owner: feat/baker-audio-ui]
// Editorial "low-sun" flight HUD + F9 Director Telemetry panel. Pure DOM, zero dependencies.
//
//   const hud = new HudTelemetry(rootEl, { onRunSelect, onCamera, onDebugMode, onCopyCapsule,
//                                          onDirector, onRecord, onSlowMo, onMute, onRestart });
//   hud.setRuns([{ id, title, subtitle, unlocked }], activeId);
//   hud.update({ airspeed (m/s), altitude (m), glide (L/D), wallProx (m), combo, intensity, score,
//                rivalGap (s, + = Soren ahead), ghostDelta (s | null), camMode 0..2, slowMo, recording,
//                recSeconds, muted, autopilot, crashed, finished, fps, frameMs });
//   hud.setDirector(on, { timings, debugMode, frozen, orbit });  hud.toast(title, sub);

const DEBUG_MODES = Object.freeze([
  ['0', 'Final', 'full optical chain'],
  ['1', 'Raw HDR', 'post bypass · ACES blit'],
  ['2', 'Lift ×4', 'exposure +2 EV'],
  ['3', 'Hold ×¼', 'exposure −2 EV'],
  ['4', 'DRS ½', 'half-res render scale'],
  ['5', 'Shutter 0', 'no motion blur'],
  ['6', 'Dry lens', 'no particles / drops'],
]);
const CAM_LABELS = ['Chase', 'Helmet', 'Cinema'];

const CSS = `
.wc-hud{position:fixed;inset:0;pointer-events:none;color:#f4ede2;font:500 13px/1.25 "Inter","SF Pro Text","Helvetica Neue",Arial,sans-serif;
  letter-spacing:.01em;font-variant-numeric:tabular-nums;text-shadow:0 1px 2px rgba(10,8,6,.45);z-index:10;user-select:none}
.wc-hud *{box-sizing:border-box}
.wc-hud .wc-k{font-size:10px;letter-spacing:.18em;text-transform:uppercase;opacity:.62;font-weight:600}
.wc-hud .wc-serif{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:400;letter-spacing:0}
.wc-hud button{pointer-events:auto;font:inherit;color:inherit;background:rgba(18,14,11,.28);border:1px solid rgba(244,237,226,.22);
  border-radius:999px;padding:5px 11px;cursor:pointer;backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);transition:background .18s,border-color .18s,opacity .18s}
.wc-hud button:hover{background:rgba(244,237,226,.14);border-color:rgba(244,237,226,.5)}
.wc-hud button[aria-pressed="true"]{background:#f4ede2;color:#1b1511;border-color:#f4ede2;text-shadow:none}
.wc-hud button[disabled]{opacity:.38;cursor:not-allowed}
.wc-tl{position:absolute;left:clamp(16px,3vw,40px);top:clamp(14px,2.6vw,34px)}
.wc-tl .wc-title{font-size:11px;letter-spacing:.32em;font-weight:700}
.wc-tl .wc-run{font-size:clamp(20px,2.4vw,30px);margin-top:6px}
.wc-tl .wc-sub{opacity:.7;margin-top:2px;font-size:12px}
.wc-tr{position:absolute;right:clamp(16px,3vw,40px);top:clamp(14px,2.6vw,34px);display:flex;flex-direction:column;align-items:flex-end;gap:8px}
.wc-row{display:flex;gap:6px;align-items:center}
.wc-badges{display:flex;gap:10px;align-items:center;min-height:22px}
.wc-badge{display:none;align-items:center;gap:6px;font-size:11px;letter-spacing:.14em;text-transform:uppercase;font-weight:600}
.wc-badge.on{display:inline-flex}
.wc-dot{width:9px;height:9px;border-radius:50%;background:#ff4d3a;box-shadow:0 0 10px #ff4d3a;animation:wcPulse 1.2s ease-in-out infinite}
@keyframes wcPulse{50%{opacity:.35}}
.wc-bl{position:absolute;left:clamp(16px,3vw,40px);bottom:clamp(16px,3vw,38px);display:flex;gap:clamp(18px,2.6vw,34px);align-items:flex-end}
.wc-big{font-size:clamp(40px,5.4vw,72px);line-height:.9;font-weight:300;letter-spacing:-.02em}
.wc-mid{font-size:clamp(20px,2.2vw,28px);font-weight:400}
.wc-unit{font-size:12px;opacity:.6;margin-left:4px;letter-spacing:.06em}
.wc-bc{position:absolute;left:50%;bottom:clamp(16px,3vw,38px);transform:translateX(-50%);width:min(420px,40vw);text-align:center}
.wc-prox{height:3px;background:rgba(244,237,226,.18);border-radius:2px;overflow:hidden;margin:8px 0 6px}
.wc-prox i{display:block;height:100%;width:0;background:linear-gradient(90deg,#f6c98b,#ff7a3d);transition:width .08s linear}
.wc-combo{font-size:clamp(22px,2.4vw,30px)}
.wc-br{position:absolute;right:clamp(16px,3vw,40px);bottom:clamp(16px,3vw,38px);text-align:right;display:flex;flex-direction:column;gap:10px}
.wc-split{font-size:clamp(18px,1.9vw,24px)}
.wc-ahead{color:#9fe3b0}.wc-behind{color:#ffb08a}
.wc-toast{position:absolute;left:50%;top:22%;transform:translate(-50%,8px);text-align:center;opacity:0;transition:opacity .35s,transform .35s}
.wc-toast.on{opacity:1;transform:translate(-50%,0)}
.wc-toast .wc-t1{font-size:clamp(24px,3vw,40px)}
.wc-toast .wc-t2{margin-top:6px;opacity:.75;letter-spacing:.16em;text-transform:uppercase;font-size:11px;font-weight:600}
.wc-hint{position:absolute;left:50%;top:clamp(14px,2.6vw,34px);transform:translateX(-50%);opacity:.55;font-size:11px;letter-spacing:.12em;text-transform:uppercase;white-space:nowrap}
.wc-dir{position:absolute;left:clamp(16px,3vw,40px);top:50%;transform:translateY(-50%);width:min(300px,34vw);padding:16px 16px 14px;display:none;
  background:rgba(14,11,9,.62);border:1px solid rgba(244,237,226,.16);border-radius:14px;backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);pointer-events:auto}
.wc-dir.on{display:block}
.wc-dir h3{margin:0 0 2px;font-size:18px;font-weight:400}
.wc-dir table{width:100%;border-collapse:collapse;margin:10px 0 12px;font-size:12px}
.wc-dir td{padding:2px 0;border-bottom:1px solid rgba(244,237,226,.07)}
.wc-dir td:last-child{text-align:right}
.wc-dir .wc-bar{display:inline-block;height:3px;background:#f6c98b;vertical-align:middle;margin-right:6px;border-radius:2px}
.wc-modes{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:8px 0 12px}
.wc-modes button{border-radius:8px;padding:5px 4px;font-size:11px}
.wc-copy{width:100%;border-radius:10px!important;padding:8px 10px!important;font-weight:600}
.wc-hud.wc-director .wc-bl,.wc-hud.wc-director .wc-bc{opacity:.35}
@media (max-width:720px){.wc-br{bottom:auto;top:132px}.wc-bc{width:70vw}.wc-hint{display:none}}
`;

const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const fmtSigned = (x, d = 2) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(d);

export class HudTelemetry {
  constructor(root = document.body, handlers = {}) {
    this.h = handlers;
    this._cache = new Map();
    this._toastTimer = 0;
    this.director = false;
    if (!document.getElementById('wc-hud-style')) {
      const st = el('style'); st.id = 'wc-hud-style'; st.textContent = CSS; document.head.appendChild(st);
    }
    const r = this.root = el('div', 'wc-hud');
    r.setAttribute('data-ui', 'hud');
    r.innerHTML = `
      <div class="wc-tl"><div class="wc-title">WING CANYON</div><div class="wc-run wc-serif" data-f="run">Low-Sun Fjord</div><div class="wc-sub" data-f="sub"></div></div>
      <div class="wc-hint">WASD / drag · Shift tuck · Space flare · Tab slow-mo · 1 2 3 camera · R clip · F9 director</div>
      <div class="wc-tr">
        <div class="wc-row" data-f="runs"></div>
        <div class="wc-row" data-f="cams"></div>
        <div class="wc-badges">
          <span class="wc-badge" data-f="auto">Autopilot</span>
          <span class="wc-badge" data-f="slow">◐ Slow-mo</span>
          <span class="wc-badge" data-f="mute">Muted</span>
          <span class="wc-badge" data-f="rec"><span class="wc-dot"></span><span data-f="rect">REC 0:00</span></span>
        </div>
      </div>
      <div class="wc-bl">
        <div><div class="wc-k">Airspeed</div><div><span class="wc-big wc-serif" data-f="spd">0</span><span class="wc-unit">km/h</span></div></div>
        <div><div class="wc-k">Altitude</div><div><span class="wc-mid" data-f="alt">0</span><span class="wc-unit">m</span></div></div>
        <div><div class="wc-k">Glide</div><div><span class="wc-mid" data-f="ld">0.0</span><span class="wc-unit">L/D</span></div></div>
      </div>
      <div class="wc-bc">
        <div class="wc-k">Proximity · <span data-f="prox">—</span></div>
        <div class="wc-prox"><i data-f="proxbar"></i></div>
        <div><span class="wc-combo wc-serif" data-f="combo">×1.0</span>&nbsp;&nbsp;<span class="wc-k">Carve score</span> <span data-f="score">0</span></div>
      </div>
      <div class="wc-br">
        <div><div class="wc-k">Rival · Soren</div><div class="wc-split wc-serif" data-f="rival">—</div></div>
        <div><div class="wc-k">PB Ghost</div><div class="wc-split wc-serif" data-f="ghost">no ghost yet</div></div>
      </div>
      <div class="wc-toast" data-f="toast"><div class="wc-t1 wc-serif" data-f="t1"></div><div class="wc-t2" data-f="t2"></div></div>
      <div class="wc-dir" data-f="dir">
        <div class="wc-k">F9 · Director Telemetry</div>
        <h3 class="wc-serif">Physics frozen</h3>
        <div class="wc-sub" style="opacity:.7;font-size:12px">Drag to orbit · wheel to zoom · F9 to resume</div>
        <table data-f="tim"></table>
        <div class="wc-k">Debug view</div>
        <div class="wc-modes" data-f="modes"></div>
        <button class="wc-copy" data-f="copy">Copy Repro Capsule JSON</button>
      </div>`;
    root.appendChild(r);
    this.f = {};
    r.querySelectorAll('[data-f]').forEach((n) => { this.f[n.getAttribute('data-f')] = n; });
    // camera buttons
    CAM_LABELS.forEach((label, i) => {
      const b = el('button', null, `${i + 1} · ${label}`);
      b.addEventListener('click', () => this.h.onCamera?.(i));
      this.f.cams.appendChild(b);
    });
    // debug modes
    DEBUG_MODES.forEach(([k, label, tip]) => {
      const b = el('button', null, `${k} ${label}`); b.title = tip;
      b.addEventListener('click', () => this.h.onDebugMode?.(Number(k)));
      this.f.modes.appendChild(b);
    });
    this.f.copy.addEventListener('click', async () => {
      const okCopy = await this.h.onCopyCapsule?.();
      this.f.copy.textContent = okCopy === false ? 'Copy failed — see console' : 'Copied ✓';
      setTimeout(() => { this.f.copy.textContent = 'Copy Repro Capsule JSON'; }, 1600);
    });
  }

  static get debugModes() { return DEBUG_MODES; }

  _set(key, text) {
    if (this._cache.get(key) === text) return;
    this._cache.set(key, text);
    this.f[key].textContent = text;
  }
  _cls(key, cls, on) { this.f[key].classList.toggle(cls, !!on); }

  setRuns(runs, activeId) {
    this._runs = runs;
    const box = this.f.runs; box.innerHTML = '';
    for (const r of runs) {
      const b = el('button', null, r.unlocked ? r.title : `🔒 ${r.title}`);
      b.setAttribute('aria-pressed', String(r.id === activeId));
      if (!r.unlocked) b.title = 'Beat Soren on Low-Sun Fjord to unlock';
      b.addEventListener('click', () => this.h.onRunSelect?.(r.id));
      box.appendChild(b);
    }
    const a = runs.find((r) => r.id === activeId);
    if (a) { this._set('run', a.title); this._set('sub', a.subtitle || ''); }
  }

  update(d = {}) {
    const kmh = Math.max(0, (d.airspeed || 0) * 3.6);
    this._set('spd', kmh.toFixed(0));
    this._set('alt', Math.max(0, d.altitude || 0).toFixed(0));
    this._set('ld', Number.isFinite(d.glide) ? Math.min(d.glide, 99).toFixed(1) : '—');
    const wp = d.wallProx;
    this._set('prox', Number.isFinite(wp) && wp < 60 ? `${wp.toFixed(1)} m to granite` : 'open air');
    const fill = Number.isFinite(wp) ? Math.max(0, Math.min(1, (14 - wp) / 12)) : 0;
    const pct = `${(fill * 100).toFixed(1)}%`;
    if (this._cache.get('pb') !== pct) { this._cache.set('pb', pct); this.f.proxbar.style.width = pct; }
    this._set('combo', `×${(d.combo || 1).toFixed(1)}`);
    this._set('score', Math.round(d.score || 0).toLocaleString('en-US'));
    if (Number.isFinite(d.rivalGap)) {
      const ahead = d.rivalGap <= 0;
      this._set('rival', ahead ? `you lead ${Math.abs(d.rivalGap).toFixed(2)} s` : `${d.rivalGap.toFixed(2)} s ahead`);
      this._cls('rival', 'wc-ahead', ahead); this._cls('rival', 'wc-behind', !ahead);
    }
    if (Number.isFinite(d.ghostDelta)) {
      this._set('ghost', `${fmtSigned(d.ghostDelta)} s`);
      this._cls('ghost', 'wc-ahead', d.ghostDelta < 0); this._cls('ghost', 'wc-behind', d.ghostDelta >= 0);
    } else this._set('ghost', d.hasGhost ? '—' : 'no ghost yet');
    const cm = d.camMode | 0;
    if (this._cache.get('cm') !== cm) {
      this._cache.set('cm', cm);
      [...this.f.cams.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === cm)));
    }
    this._cls('slow', 'on', d.slowMo);
    this._cls('mute', 'on', d.muted);
    this._cls('auto', 'on', d.autopilot);
    this._cls('rec', 'on', d.recording);
    if (d.recording) {
      const s = Math.floor(d.recSeconds || 0);
      this._set('rect', `REC ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`);
    }
  }

  setDirector(on, info = {}) {
    this.director = !!on;
    this._cls('dir', 'on', on);
    this.root.classList.toggle('wc-director', !!on);
    if (!on) return;
    const t = info.timings || {};
    const rows = Object.entries(t).filter(([, v]) => Number.isFinite(v));
    const total = rows.reduce((s, [, v]) => s + v, 0);
    const maxV = Math.max(0.001, ...rows.map(([, v]) => v));
    let html = rows.map(([k, v]) => `<tr><td>${k}</td><td><span class="wc-bar" style="width:${(48 * v / maxV).toFixed(0)}px"></span>${v.toFixed(2)} ms</td></tr>`).join('');
    if (!rows.length) html = '<tr><td>GPU timestamps</td><td>unavailable</td></tr>';
    html += `<tr><td><b>GPU total</b></td><td><b>${total.toFixed(2)} ms</b></td></tr>`;
    if (Number.isFinite(info.frameMs)) html += `<tr><td>CPU frame</td><td>${info.frameMs.toFixed(2)} ms</td></tr>`;
    if (Number.isFinite(info.drs)) html += `<tr><td>Render scale</td><td>${(info.drs * 100).toFixed(0)}%</td></tr>`;
    if (this._cache.get('tim') !== html) { this._cache.set('tim', html); this.f.tim.innerHTML = html; }
    const dm = info.debugMode | 0;
    if (this._cache.get('dm') !== dm) {
      this._cache.set('dm', dm);
      [...this.f.modes.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === dm)));
    }
  }

  toast(title, sub = '', ms = 2400) {
    this.f.t1.textContent = title;
    this.f.t2.textContent = sub;
    this.f.toast.classList.add('on');
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => this.f.toast.classList.remove('on'), ms);
  }

  dispose() { clearTimeout(this._toastTimer); this.root.remove(); }
}

export default HudTelemetry;
