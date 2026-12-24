// Wing Canyon (风峡翼装) — src/ui/hud_telemetry.js
// Editorial daylight flight HUD + 4 Gameplay Modes + 360° Free-Look & Brightness controls + Pause/Settings/Guide modal.
// Pure DOM, zero dependencies.

import { GAME_MODES, LIGHTING_PRESETS } from '../game/sky_challenges.js';

const DEBUG_MODES = Object.freeze([
  ['0', 'Final', 'full optical chain'],
  ['1', 'Raw HDR', 'post bypass · ACES blit'],
  ['2', 'Lift ×4', 'exposure +2 EV'],
  ['3', 'Hold ×¼', 'exposure −2 EV'],
  ['4', 'DRS ½', 'half-res render scale'],
  ['5', 'Shutter 0', 'no motion blur'],
  ['6', 'Dry lens', 'no particles / drops'],
]);
const CAM_LABELS = ['紧追 Chase', '头盔 Helmet', '长焦 Cinema'];
const DRS_MODES = [
  ['auto', '自适应 DRS'],
  ['native', '100% 极清'],
  ['perf', '75% 高帧率'],
];

const CSS = `
.wc-hud{position:fixed;inset:0;pointer-events:none;color:#f4ede2;font:500 13px/1.3 "Inter","SF Pro Text","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
  letter-spacing:.01em;font-variant-numeric:tabular-nums;text-shadow:0 1px 6px rgba(8,6,4,.75),0 1px 2px rgba(8,6,4,.88);z-index:10;user-select:none}
.wc-hud *{box-sizing:border-box}
.wc-hud .wc-k{font-size:10px;letter-spacing:.18em;text-transform:uppercase;opacity:.72;font-weight:600}
.wc-hud .wc-serif{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:400;letter-spacing:0}
.wc-hud button{pointer-events:auto;font:inherit;color:inherit;background:rgba(18,14,11,.42);border:1px solid rgba(244,237,226,.28);
  border-radius:999px;padding:5px 12px;cursor:pointer;backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);
  transition:background .18s,border-color .18s,transform .12s,opacity .18s,box-shadow .18s;white-space:nowrap}
.wc-hud button:hover{background:rgba(244,237,226,.18);border-color:rgba(244,237,226,.6)}
.wc-hud button:active{transform:scale(.98)}
.wc-hud button[aria-pressed="true"]{background:#f4ede2;color:#1b1511;border-color:#f4ede2;text-shadow:none;font-weight:600}
.wc-hud button[disabled]{opacity:.38;cursor:not-allowed}
.wc-hud button.wc-btn-thermal{border-color:rgba(255,176,102,.52);background:rgba(42,24,12,.52);color:#ffe0ba}
.wc-hud button.wc-btn-thermal:hover{background:rgba(255,152,68,.28);border-color:rgba(255,196,136,.82)}
.wc-hud button.wc-btn-thermal[aria-pressed="true"]{background:linear-gradient(135deg,#ffd194 0%,#ff833a 100%);color:#1c1109;
  border-color:#ffbe7b;box-shadow:0 0 18px rgba(255,136,56,.42);text-shadow:none;font-weight:700}
.wc-hud button.wc-btn-accent{background:rgba(244,237,226,.94);color:#18120e;border-color:#f4ede2;text-shadow:none;font-weight:600}
.wc-hud button.wc-btn-accent:hover{background:#ffffff}

.wc-tl{position:absolute;left:clamp(16px,2.8vw,38px);top:clamp(14px,2.3vw,28px);display:flex;flex-direction:column;gap:8px}
.wc-tl .wc-title{font-size:11px;letter-spacing:.26em;font-weight:700}
.wc-tl .wc-run{font-size:clamp(20px,2.3vw,28px);margin-top:2px}
.wc-tl .wc-sub{opacity:.78;font-size:12px}
.wc-modebar{display:flex;gap:5px;flex-wrap:wrap;margin-top:2px}
.wc-modebar button{padding:5px 11px;font-size:12px}
.wc-mission{display:inline-flex;align-items:center;gap:8px;padding:6px 13px;border-radius:12px;
  background:rgba(16,12,9,.48);border:1px solid rgba(255,212,140,.28);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);
  font-size:12.5px;color:#ffeac7;align-self:flex-start}

.wc-hint{position:absolute;left:50%;bottom:clamp(84px,11vh,112px);transform:translateX(-50%);opacity:.86;font-size:11.5px;
  letter-spacing:.04em;white-space:nowrap;padding:5px 15px;border-radius:999px;background:rgba(15,11,8,.42);
  border:1px solid rgba(244,237,226,.16);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);transition:opacity .25s}

.wc-tr{position:absolute;right:clamp(16px,2.8vw,38px);top:clamp(14px,2.3vw,28px);display:flex;flex-direction:column;align-items:flex-end;gap:7px}
.wc-row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
.wc-badges{display:flex;gap:8px;align-items:center;min-height:22px;flex-wrap:wrap;justify-content:flex-end}
.wc-badge{display:none;align-items:center;gap:5px;font-size:11px;letter-spacing:.08em;font-weight:600;
  padding:2px 9px;border-radius:999px;background:rgba(18,14,11,.44);border:1px solid rgba(244,237,226,.2)}
.wc-badge.on{display:inline-flex}
.wc-badge.wc-b-thermal{color:#ffd8a8;border-color:rgba(255,164,82,.48);background:rgba(52,27,12,.56)}
.wc-badge.wc-b-boost{color:#1b1209;background:linear-gradient(90deg,#ffe0a8,#ff9248);border-color:#ffd093;text-shadow:none}
.wc-badge.wc-b-look{color:#bfefff;border-color:rgba(120,216,255,.45);background:rgba(14,36,48,.56)}
.wc-dot{width:8px;height:8px;border-radius:50%;background:#ff4d3a;box-shadow:0 0 10px #ff4d3a;animation:wcPulse 1.2s ease-in-out infinite}
@keyframes wcPulse{50%{opacity:.35}}

.wc-bl{position:absolute;left:clamp(16px,2.8vw,38px);bottom:clamp(16px,2.8vw,34px);display:flex;gap:clamp(16px,2.2vw,28px);align-items:flex-end}
.wc-big{font-size:clamp(38px,4.8vw,66px);line-height:.9;font-weight:300;letter-spacing:-.02em}
.wc-mid{font-size:clamp(19px,2vw,26px);font-weight:400}
.wc-unit{font-size:12px;opacity:.68;margin-left:4px;letter-spacing:.05em}
.wc-climb-up{color:#a8efc0}.wc-climb-hot{color:#ffd28e}

.wc-bc{position:absolute;left:50%;bottom:clamp(16px,2.8vw,34px);transform:translateX(-50%);width:min(420px,38vw);text-align:center}
.wc-prox{height:3px;background:rgba(244,237,226,.22);border-radius:2px;overflow:hidden;margin:7px 0 6px}
.wc-prox i{display:block;height:100%;width:0;background:linear-gradient(90deg,#f6c98b,#ff7a3d);transition:width .08s linear}
.wc-combo{font-size:clamp(22px,2.3vw,29px)}

.wc-br{position:absolute;right:clamp(16px,2.8vw,38px);bottom:clamp(16px,2.8vw,34px);text-align:right;display:flex;flex-direction:column;gap:9px}
.wc-split{font-size:clamp(17px,1.8vw,22px)}
.wc-ahead{color:#a2f0b5}.wc-behind{color:#ffb692}

.wc-toast{position:absolute;left:50%;top:19%;transform:translate(-50%,8px);text-align:center;opacity:0;transition:opacity .32s,transform .32s;pointer-events:none}
.wc-toast.on{opacity:1;transform:translate(-50%,0)}
.wc-toast .wc-t1{font-size:clamp(23px,2.8vw,36px)}
.wc-toast .wc-t2{margin-top:5px;opacity:.85;letter-spacing:.12em;text-transform:uppercase;font-size:11.5px;font-weight:600}

.wc-dir{position:absolute;left:clamp(16px,2.8vw,38px);top:50%;transform:translateY(-50%);width:min(300px,34vw);padding:16px 16px 14px;display:none;
  background:rgba(14,11,9,.72);border:1px solid rgba(244,237,226,.18);border-radius:14px;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);pointer-events:auto}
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
.wc-tl,.wc-tr,.wc-modebar,.wc-row,.wc-mission,.wc-bl,.wc-bc,.wc-br{transition:opacity .45s cubic-bezier(.22,1,.36,1),transform .45s cubic-bezier(.22,1,.36,1)}
.wc-hud.wc-cinema-idle .wc-modebar,.wc-hud.wc-cinema-idle .wc-tr .wc-row{opacity:.10}
.wc-hud.wc-cinema-idle .wc-modebar:hover,.wc-hud.wc-cinema-idle .wc-tr:hover .wc-row{opacity:1}
.wc-hud.wc-cinema-idle .wc-hint{opacity:0;pointer-events:none}
.wc-hud.wc-cinema-idle .wc-tl>div:first-child{opacity:.52}
.wc-hud.wc-cinema-idle .wc-mission{opacity:.72}
.wc-hud.wc-cinema-clean .wc-tl,.wc-hud.wc-cinema-clean .wc-tr,.wc-hud.wc-cinema-clean .wc-hint,.wc-hud.wc-cinema-clean .wc-bc,.wc-hud.wc-cinema-clean .wc-br{opacity:0;pointer-events:none}
.wc-hud.wc-cinema-clean .wc-bl{opacity:.72}

/* ---- Pause / Settings / Gameplay Guide Modal (Lighter frosted backdrop so bright fjord shines behind!) ---- */
.wc-modal-wrap{position:fixed;inset:0;z-index:30;display:none;align-items:center;justify-content:center;padding:clamp(12px,2vw,26px);
  background:radial-gradient(95% 85% at 50% 45%,rgba(24,18,13,.38) 0%,rgba(10,8,6,.58) 100%);
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);pointer-events:auto;text-shadow:none}
.wc-modal-wrap.on{display:flex}
.wc-modal{width:min(920px,95vw);max-height:min(92vh,850px);display:flex;flex-direction:column;
  background:linear-gradient(165deg,rgba(32,24,18,.90) 0%,rgba(18,14,11,.94) 100%);
  border:1px solid rgba(244,237,226,.25);border-radius:22px;box-shadow:0 26px 76px rgba(0,0,0,.58),inset 0 1px 0 rgba(255,238,218,.14);
  overflow:hidden}
.wc-m-head{display:flex;justify-content:space-between;align-items:center;gap:14px;padding:16px 24px 13px;
  border-bottom:1px solid rgba(244,237,226,.12);flex-wrap:wrap}
.wc-m-title{margin:2px 0 0;font-size:clamp(20px,2.2vw,26px);color:#f8f1e7}
.wc-m-stat{font-size:12px;color:rgba(244,237,226,.72);margin-top:2px}
.wc-m-hbtns{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.wc-m-hbtns button{padding:7px 14px;font-size:12.5px}

.wc-m-tabs{display:flex;gap:8px;padding:10px 24px 0;border-bottom:1px solid rgba(244,237,226,.10)}
.wc-m-tab{border-radius:12px 12px 0 0!important;border-bottom:none!important;padding:8px 18px!important;font-size:13px!important;
  background:rgba(244,237,226,.05)!important;border-color:rgba(244,237,226,.12)!important;color:rgba(244,237,226,.75)!important}
.wc-m-tab[aria-pressed="true"]{background:rgba(246,201,139,.18)!important;color:#ffe0b2!important;
  border-color:rgba(255,184,112,.45)!important;box-shadow:inset 0 -2px 0 #ff9a4d}

.wc-m-body{padding:14px 24px 18px;overflow-y:auto;display:flex;flex-direction:column;gap:11px;
  scrollbar-width:thin;scrollbar-color:rgba(244,237,226,.24) transparent}
.wc-m-body::-webkit-scrollbar{width:6px}
.wc-m-body::-webkit-scrollbar-thumb{background:rgba(244,237,226,.22);border-radius:999px}
.wc-pane{display:none;flex-direction:column;gap:11px}
.wc-pane.on{display:flex}

.wc-hero-card{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:13px 16px;border-radius:15px;
  background:linear-gradient(135deg,rgba(255,152,72,.18) 0%,rgba(54,30,16,.44) 100%);
  border:1px solid rgba(255,180,108,.42);flex-wrap:wrap}
.wc-hero-card h4{margin:0 0 4px;font-size:15px;color:#ffe2ba;display:flex;align-items:center;gap:8px}
.wc-hero-card p{margin:0;font-size:12px;line-height:1.46;color:rgba(244,237,226,.84);max-width:65ch}

.wc-s-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.wc-s-card{padding:11px 14px;border-radius:13px;background:rgba(244,237,226,.05);border:1px solid rgba(244,237,226,.12);
  display:flex;flex-direction:column;justify-content:space-between;gap:8px}
.wc-s-top{display:flex;justify-content:space-between;align-items:center;gap:12px}
.wc-s-top button{flex-shrink:0}
.wc-s-name{font-size:13px;font-weight:600;color:#f7f0e7}
.wc-s-desc{font-size:11.5px;line-height:1.4;color:rgba(244,237,226,.68);margin-top:2px}
.wc-seg{display:flex;gap:5px;flex-wrap:wrap}
.wc-seg button{padding:4px 10px;font-size:11.8px;border-radius:9px}
.wc-vol-row{display:flex;align-items:center;gap:9px}
.wc-vol-row input[type="range"]{pointer-events:auto;flex:1;accent-color:#ff9a4d;cursor:pointer}

.wc-g-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.wc-g-card{padding:12px 14px;border-radius:13px;background:rgba(244,237,226,.05);border:1px solid rgba(244,237,226,.12)}
.wc-g-card.wc-g-hot{background:linear-gradient(135deg,rgba(255,152,72,.15),rgba(244,237,226,.04));border-color:rgba(255,180,108,.35)}
.wc-g-card h4{margin:0 0 5px;font-size:13.8px;color:#ffe0b2}
.wc-g-card p{margin:0;font-size:11.8px;line-height:1.5;color:rgba(244,237,226,.82)}

.wc-k-table{width:100%;border-collapse:collapse;font-size:11.8px;background:rgba(244,237,226,.035);border-radius:12px;overflow:hidden;border:1px solid rgba(244,237,226,.11)}
.wc-k-table th,.wc-k-table td{padding:6px 11px;text-align:left;border-bottom:1px solid rgba(244,237,226,.07)}
.wc-k-table th{font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;color:rgba(244,237,226,.62);background:rgba(244,237,226,.045)}
.wc-k-table tr:last-child td{border-bottom:none}
.wc-kbd{display:inline-block;padding:1.5px 6px;margin:0 2px;border-radius:6px;background:rgba(244,237,226,.14);
  border:1px solid rgba(244,237,226,.26);font:600 10.8px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;color:#ffe6c0}

@media (max-width:1100px){.wc-hint{display:none}}
@media (max-width:740px){
  .wc-br{bottom:auto;top:164px}.wc-bc{width:72vw}
  .wc-s-grid,.wc-g-grid{grid-template-columns:1fr}
}
`;

const el = (tag, cls, html) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html != null) e.innerHTML = html;
  return e;
};
const fmtSigned = (x, d = 2) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(d);
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);

export class HudTelemetry {
  constructor(root = document.body, handlers = {}) {
    this.h = handlers;
    this._cache = new Map();
    this._toastTimer = 0;
    this.director = false;
    this.menuOpen = false;
    this.menuTab = 'settings';
    this._idleTimer = null;
    this._cinemaIdle = false;
    this.cleanCinema = false;
    if (!document.getElementById('wc-hud-style')) {
      const st = el('style');
      st.id = 'wc-hud-style';
      st.textContent = CSS;
      document.head.appendChild(st);
    }
    const r = (this.root = el('div', 'wc-hud'));
    r.setAttribute('data-ui', 'hud');
    r.innerHTML = `
      <div class="wc-tl">
        <div>
          <div class="wc-title">WING CANYON · 风峡翼装</div>
          <div class="wc-run wc-serif" data-f="run">Low-Sun Fjord</div>
          <div class="wc-sub" data-f="sub"></div>
        </div>
        <div class="wc-modebar" data-f="hudModes"></div>
        <div class="wc-mission" data-f="mission">🎯 穿环挑战 · 0 / 18 环 · 瞄准前方光环穿过!</div>
      </div>

      <div class="wc-hint" data-f="hint">WASD 控飞 · 鼠标拖拽/滚轮 360°看四周 (X 免按随动 / Q 回正) · T 热气流无限飞 · Esc 设置与说明</div>

      <div class="wc-tr">
        <div class="wc-row" data-f="actions">
          <button type="button" class="wc-btn-thermal" data-f="btnThermal" aria-pressed="false" title="开启峡谷上升热气流与无限巡航动力 (快捷键 T)">🔥 热气流无限飞 · T</button>
          <button type="button" data-f="btnLook" aria-pressed="false" title="切换免按鼠标随动 360° 自由环视 (快捷键 X，按 Q 视角回正)">👁 随动视角 · X</button>
          <button type="button" data-f="btnLight" title="切换日光 / 夕照光照氛围 (快捷键 L)">☀️ 晴朗日光 · L</button>
          <button type="button" data-f="btnRecover" title="立即在当前位置恢复高空安全飞行姿态 (快捷键 B)">🚀 复飞 · B</button>
          <button type="button" data-f="btnRestart" title="回到山顶跳台重新起跳 (快捷键 Enter)">🔄 重飞</button>
          <button type="button" data-f="btnGuide" title="查看四大玩法规则与键位说明 (快捷键 H)">📖 玩法 · H</button>
          <button type="button" data-f="btnPause" aria-pressed="false" title="暂停游戏并打开设置面板 (快捷键 Esc / P)">⏸ 设置 · Esc</button>
        </div>
        <div class="wc-row"><div class="wc-row" data-f="runs"></div><div class="wc-row" data-f="cams"></div></div>
        <div class="wc-badges">
          <span class="wc-badge wc-b-look" data-f="bLook">👁 360° 自由视角 (Q回正)</span>
          <span class="wc-badge wc-b-thermal" data-f="bThermal">🔥 热气流无限巡航</span>
          <span class="wc-badge wc-b-boost" data-f="bBoost">⚡ 热气流强力爬升</span>
          <span class="wc-badge" data-f="auto">AI 自动领航 (WASD接管)</span>
          <span class="wc-badge" data-f="slow">◐ 慢动作 0.28×</span>
          <span class="wc-badge" data-f="mute">已静音</span>
          <span class="wc-badge" data-f="rec"><span class="wc-dot"></span><span data-f="rect">REC 0:00</span></span>
        </div>
      </div>

      <div class="wc-bl">
        <div><div class="wc-k">Airspeed · 空速</div><div><span class="wc-big wc-serif" data-f="spd">0</span><span class="wc-unit">km/h</span></div></div>
        <div><div class="wc-k">Altitude · 海拔</div><div><span class="wc-mid" data-f="alt">0</span><span class="wc-unit">m</span></div></div>
        <div><div class="wc-k">Climb · 升降率</div><div><span class="wc-mid" data-f="vspd">0.0</span><span class="wc-unit">m/s</span></div></div>
        <div><div class="wc-k">Glide · 滑翔比</div><div><span class="wc-mid" data-f="ld">0.0</span><span class="wc-unit">L/D</span></div></div>
      </div>

      <div class="wc-bc">
        <div class="wc-k">Proximity · <span data-f="prox">—</span></div>
        <div class="wc-prox"><i data-f="proxbar"></i></div>
        <div><span class="wc-combo wc-serif" data-f="combo">×1.0</span>&nbsp;&nbsp;<span class="wc-k">Total score</span> <span data-f="score">0</span></div>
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
      </div>

      <div class="wc-modal-wrap" data-f="modal" role="dialog" aria-modal="true" aria-label="暂停、设置与玩法说明">
        <div class="wc-modal" data-f="modalCard">
          <div class="wc-m-head">
            <div>
              <div class="wc-k">WING CANYON · PAUSED &amp; FLIGHT DECK</div>
              <h2 class="wc-m-title wc-serif" data-f="mTitle">游戏已暂停 · 飞行设置与玩法说明</h2>
              <div class="wc-m-stat" data-f="mStat">当前海拔 1,464 m · 空速 205 km/h</div>
            </div>
            <div class="wc-m-hbtns">
              <button type="button" data-f="mRecenter">👁 视角回正 (Q)</button>
              <button type="button" data-f="mRecover">🚀 高空复飞 (B)</button>
              <button type="button" data-f="mRestart">🔄 山顶重开 (Enter)</button>
              <button type="button" class="wc-btn-accent" data-f="mResume">▶ 继续飞行 (Esc)</button>
            </div>
          </div>
          <div class="wc-m-tabs">
            <button type="button" class="wc-m-tab" data-f="tabSettings" aria-pressed="true">⚙️ 飞行、视角与画面亮度设置</button>
            <button type="button" class="wc-m-tab" data-f="tabGuide" aria-pressed="false">📖 四大玩法与键鼠操作说明</button>
          </div>
          <div class="wc-m-body">
            <div class="wc-pane on" data-f="paneSettings">
              <div class="wc-hero-card">
                <div>
                  <h4>🎮 选择游戏玩法模式 <span class="wc-kbd">F</span> &amp; 上升热气流无限巡航 <span class="wc-kbd">T</span></h4>
                  <p data-f="sModeDesc">瞄准 18 道 3D 空中光环中心穿过，冲击完美连击与天生桥王牌门；也可随时按 T 开启热气流无限自由爬升。</p>
                </div>
                <div class="wc-seg" data-f="sModes"></div>
              </div>

              <div class="wc-s-grid">
                <div class="wc-s-card">
                  <div>
                    <div class="wc-s-name">☀️ 画面光照氛围与亮度增强 <span class="wc-kbd">L</span></div>
                    <div class="wc-s-desc">默认「晴朗日光」提亮峡谷暗部漫反射与蓝天；可自由无级调节画面亮度</div>
                  </div>
                  <div class="wc-seg" data-f="sLights"></div>
                  <div class="wc-vol-row">
                    <span class="wc-k">画面亮度</span>
                    <input type="range" min="65" max="175" step="5" value="100" data-f="sBright" aria-label="画面亮度">
                    <span style="font-size:12px;min-width:40px;text-align:right" data-f="sBrightVal">100%</span>
                  </div>
                </div>

                <div class="wc-s-card">
                  <div>
                    <div class="wc-s-name">👁 鼠标 360° 自由视角控制 <span class="wc-kbd">X</span> <span class="wc-kbd">Q</span></div>
                    <div class="wc-s-desc">鼠标拖拽或滚轮缩放可 360° 观察四周山海；按 X 开启免按随动环视，按 Q 回正</div>
                  </div>
                  <div class="wc-seg" data-f="sMouseModes"></div>
                  <div class="wc-s-top">
                    <span class="wc-s-desc">松开鼠标 1.5 秒后视角自动平滑回正</span>
                    <button type="button" data-f="sAutoReturn" aria-pressed="false">保持观察角度</button>
                  </div>
                </div>

                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🔥 上升热气流 / 无限动力巡航 <span class="wc-kbd">T</span></div>
                      <div class="wc-s-desc">解除终点与开伞限制，按 S 拉起或按住 E 强力爬升重返 1,600m+ 高空</div>
                    </div>
                    <button type="button" class="wc-btn-thermal" data-f="sThermal" aria-pressed="false">已关闭</button>
                  </div>
                </div>

                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🤖 AI 自动领航（Autopilot）</div>
                      <div class="wc-s-desc">开启后 AI 自动沿最佳航线飞行（你可自由转动鼠标看风景）；按 WASD 立即接管</div>
                    </div>
                    <button type="button" data-f="sAutopilot" aria-pressed="true">领航中</button>
                  </div>
                </div>

                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🔊 实录风噪与穿环和弦音效 <span class="wc-kbd">M</span></div>
                      <div class="wc-s-desc">空速风噪、翼膜颤振、岩壁反射、瀑布水声与穿环连击音效</div>
                    </div>
                    <button type="button" data-f="sMute" aria-pressed="true">音效开启</button>
                  </div>
                  <div class="wc-vol-row">
                    <span class="wc-k">主音量</span>
                    <input type="range" min="0" max="100" step="2" value="88" data-f="sVol" aria-label="主音量">
                    <span style="font-size:12px;min-width:40px;text-align:right" data-f="sVolVal">88%</span>
                  </div>
                </div>

                <div class="wc-s-card">
                  <div>
                    <div class="wc-s-name">🎥 摄像机机位 <span class="wc-kbd">1</span><span class="wc-kbd">2</span><span class="wc-kbd">3</span> &amp; 渲染画质</div>
                    <div class="wc-s-desc">紧追支持 360° 无人机环绕，头盔第一人称支持 360° 转头观察</div>
                  </div>
                  <div class="wc-seg" data-f="sCams"></div>
                  <div class="wc-seg" data-f="sDrs"></div>
                </div>

                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🔁 完赛/撞山自动重飞 &amp; 👻 幽灵残影</div>
                      <div class="wc-s-desc">竞速落地自动循环起跳 · 显示历史最佳轨迹残影</div>
                    </div>
                    <div class="wc-seg">
                      <button type="button" data-f="sAutoLoop" aria-pressed="false">自动重飞: 关</button>
                      <button type="button" data-f="sGhost" aria-pressed="true">残影: 开</button>
                    </div>
                  </div>
                </div>

                <div class="wc-s-card">
                  <div>
                    <div class="wc-s-name">🗺 峡湾赛道切换</div>
                    <div class="wc-s-desc">落日峡湾（Low-Sun Fjord）与暴风裂谷（Cloud-Break Gorge）随时畅玩</div>
                  </div>
                  <div class="wc-seg" data-f="sRuns"></div>
                </div>
              </div>
            </div>

            <div class="wc-pane" data-f="paneGuide">
              <div class="wc-g-grid">
                <div class="wc-g-card wc-g-hot">
                  <h4>🎯 玩法一：3D 空中穿环特技赛（默认推荐）</h4>
                  <p>峡谷中布置了 <b>18 道 3D 透视发光航线环</b>（金环 +300、瀑布青蓝特技环 +650、<b>谢拉格天生桥王牌门 +1,500</b>、翠绿热气流加速环）。瞄准光环正中心穿过触发 <b>PERFECT 完美穿环 ×1.5 倍</b>与连击和弦加分！</p>
                </div>
                <div class="wc-g-card">
                  <h4>🔥 玩法二：热气流自由探索（10 座上升气流柱 + 12 枚山巅星环）</h4>
                  <p>切换至<b>「🔥 自由探索」</b>模式：飞入峡谷中可见的 <b>🌀 3D 螺旋上升热气流柱</b>（或按 <span class="wc-kbd">S</span> 拉起 + 按住 <span class="wc-kbd">E</span> 助推）即可直冲 1,600m+ 云端雪峰，自由探索收集分布在山巅、天生桥拱顶与外海孤岛上的 <b>12 枚高空星环</b>！</p>
                </div>
                <div class="wc-g-card">
                  <h4>🏁 玩法三：峡湾竞速对决 &amp; ⚡ 贴壁刻滑 ×4.0 连击</h4>
                  <p>实时 3D 菱形框锁定劲敌 <b>Soren</b>！贴近岩壁或松林 <b>&lt; 14m</b> 高速掠过激活底部刻滑能量条（最高 <b>×4.0 倍率</b>），抢先冲过海湾终点并按 <span class="wc-kbd">Space</span> 开伞精准着陆靶心（+1,000 分），刷新你的 PB Ghost 幽灵纪录！</p>
                </div>
                <div class="wc-g-card">
                  <h4>👁 360° 自由鼠标视角（全方位看山海风景）</h4>
                  <p>• <b>鼠标左键或右键拖拽</b>：360° 环绕翼装飞行员看任意方向（头盔视角下为 360° 转头观察）！<br>• <b>鼠标滚轮 / 触控板双指</b>：自由拉远无人机全景或拉近特写。<br>• 按 <span class="wc-kbd">X</span> 开启<b>免按鼠标随动环视</b>；按 <span class="wc-kbd">Q</span> 或<b>双击画面</b>立即回正视角。</p>
                </div>
              </div>

              <table class="wc-k-table" aria-label="键位操作表">
                <thead>
                  <tr><th>按键 / 鼠标</th><th>飞行与视角功能</th><th>按键</th><th>玩法模式与系统功能</th></tr>
                </thead>
                <tbody>
                  <tr>
                    <td><span class="wc-kbd">W</span> <span class="wc-kbd">S</span> <span class="wc-kbd">A</span> <span class="wc-kbd">D</span> / 方向键</td>
                    <td>俯冲 / 拉起爬升 / 左右压弯转向</td>
                    <td><span class="wc-kbd">F</span></td>
                    <td><b>一键切换四大玩法模式</b>（穿环 / 竞速 / 自由探索 / 纯享）</td>
                  </tr>
                  <tr>
                    <td><b>鼠标左/右键拖拽</b> + <b>滚轮</b></td>
                    <td><b>360° 自由旋转视角看四周 + 远近缩放</b></td>
                    <td><span class="wc-kbd">T</span> / <span class="wc-kbd">E</span>（按住）</td>
                    <td><b>热气流无限飞开关</b> / <b>按住 E 强力爬升飞回山顶</b></td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">X</span> / <span class="wc-kbd">Q</span>（或双击）</td>
                    <td><b>免按鼠标随动环视开关</b> / <b>视角立即回正</b></td>
                    <td><span class="wc-kbd">L</span></td>
                    <td><b>切换画面光照</b>（☀️ 晴朗日光 / 🌅 暖金夕照 / 🎬 高反差）</td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">Shift</span> / <span class="wc-kbd">Space</span></td>
                    <td>收翼极速俯冲 (280km/h) / 拱背减速与开伞</td>
                    <td><span class="wc-kbd">B</span> / <span class="wc-kbd">Enter</span></td>
                    <td><b>原地高空复飞</b> / 回到山顶重新起跳</td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">1</span> <span class="wc-kbd">2</span> <span class="wc-kbd">3</span> 或 <span class="wc-kbd">C</span></td>
                    <td>紧追跟拍 / 头盔第一人称 / 峡谷长焦机位</td>
                    <td><span class="wc-kbd">Esc</span> / <span class="wc-kbd">H</span> / <span class="wc-kbd">Tab</span></td>
                    <td>暂停设置 / 玩法说明 / 0.28× 子弹时间慢动作</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>`;
    root.appendChild(r);
    const wakeHud = () => this.wakeCinemaHud();
    if (typeof window !== 'undefined' && window?.addEventListener) {
      window.addEventListener('pointermove', wakeHud, { passive: true });
      window.addEventListener('pointerdown', wakeHud, { passive: true });
      window.addEventListener('keydown', wakeHud, { passive: true });
    }
    this._wakeHandler = wakeHud;
    this.wakeCinemaHud();
    this.f = {};
    r.querySelectorAll('[data-f]').forEach((n) => {
      this.f[n.getAttribute('data-f')] = n;
    });

    // Gameplay mode buttons (HUD top-left + Settings hero card)
    GAME_MODES.forEach((m) => {
      const hb = el('button', null, m.label);
      hb.title = m.desc;
      hb.setAttribute('data-gmode', m.id);
      hb.addEventListener('click', () => this.h.onGameMode?.(m.id));
      this.f.hudModes.appendChild(hb);

      const sb = el('button', null, m.label);
      sb.title = m.desc;
      sb.setAttribute('data-gmode', m.id);
      sb.addEventListener('click', () => this.h.onGameMode?.(m.id));
      this.f.sModes.appendChild(sb);
    });

    // Lighting preset buttons in Settings
    Object.values(LIGHTING_PRESETS).forEach((lp) => {
      const b = el('button', null, lp.label);
      b.setAttribute('data-lgt', lp.id);
      b.addEventListener('click', () => this.h.onLightingPreset?.(lp.id));
      this.f.sLights.appendChild(b);
    });

    // Mouse mode buttons in Settings
    [
      ['look', '👁 鼠标拖拽看四周 + WASD控飞 (推荐)'],
      ['steer', '🕹 鼠标左键控飞 + 右键看四周'],
    ].forEach(([id, label]) => {
      const b = el('button', null, label);
      b.setAttribute('data-mmode', id);
      b.addEventListener('click', () => this.h.onMouseMode?.(id));
      this.f.sMouseModes.appendChild(b);
    });

    // HUD top-right quick buttons
    this.f.btnThermal.addEventListener('click', () => this.h.onToggleThermal?.());
    this.f.btnLook.addEventListener('click', () => this.h.onToggleHoverLook?.());
    this.f.btnLight.addEventListener('click', () => this.h.onCycleLighting?.());
    this.f.btnRecover.addEventListener('click', () => this.h.onRecover?.());
    this.f.btnRestart.addEventListener('click', () => this.h.onRestart?.());
    this.f.btnGuide.addEventListener('click', () => this.h.onOpenMenu?.('guide'));
    this.f.btnPause.addEventListener('click', () => this.h.onTogglePause?.());

    // Camera buttons & DRS buttons
    CAM_LABELS.forEach((label, i) => {
      const b = el('button', null, `${i + 1} · ${label.split(' ')[0]}`);
      b.title = label;
      b.addEventListener('click', () => this.h.onCamera?.(i));
      this.f.cams.appendChild(b);

      const sb = el('button', null, `${i + 1} · ${label}`);
      sb.addEventListener('click', () => this.h.onCamera?.(i));
      this.f.sCams.appendChild(sb);
    });
    DRS_MODES.forEach(([mode, label]) => {
      const b = el('button', null, label);
      b.setAttribute('data-drs', mode);
      b.addEventListener('click', () => this.h.onDrsMode?.(mode));
      this.f.sDrs.appendChild(b);
    });

    // Modal header & tabs
    this.f.modal.addEventListener('click', (e) => {
      if (e.target === this.f.modal) this.h.onResume?.();
    });
    this.f.mResume.addEventListener('click', () => this.h.onResume?.());
    this.f.mRestart.addEventListener('click', () => this.h.onRestart?.(true));
    this.f.mRecover.addEventListener('click', () => this.h.onRecover?.(true));
    this.f.mRecenter.addEventListener('click', () => this.h.onRecenterLook?.());
    this.f.tabSettings.addEventListener('click', () => this.setMenuTab('settings'));
    this.f.tabGuide.addEventListener('click', () => this.setMenuTab('guide'));

    // Modal controls
    this.f.sThermal.addEventListener('click', () => this.h.onToggleThermal?.());
    this.f.sAutoReturn.addEventListener('click', () => this.h.onToggleAutoReturn?.());
    this.f.sAutoLoop.addEventListener('click', () => this.h.onToggleAutoLoop?.());
    this.f.sAutopilot.addEventListener('click', () => this.h.onToggleAutopilot?.());
    this.f.sGhost.addEventListener('click', () => this.h.onToggleGhost?.());
    this.f.sMute.addEventListener('click', () => this.h.onToggleMute?.());
    this.f.sVol.addEventListener('input', (e) => {
      const pct = Number(e.target.value) || 0;
      this.f.sVolVal.textContent = `${pct}%`;
      this.h.onVolume?.(pct / 100);
    });
    this.f.sBright.addEventListener('input', (e) => {
      const pct = Number(e.target.value) || 100;
      this.f.sBrightVal.textContent = `${pct}%`;
      this.h.onBrightness?.(pct / 100);
    });

    // F9 debug modes
    DEBUG_MODES.forEach(([k, label, tip]) => {
      const b = el('button', null, `${k} ${label}`);
      b.title = tip;
      b.addEventListener('click', () => this.h.onDebugMode?.(Number(k)));
      this.f.modes.appendChild(b);
    });
    this.f.copy.addEventListener('click', async () => {
      const okCopy = await this.h.onCopyCapsule?.();
      this.f.copy.textContent = okCopy === false ? 'Copy failed — see console' : 'Copied ✓';
      setTimeout(() => {
        this.f.copy.textContent = 'Copy Repro Capsule JSON';
      }, 1600);
    });
  }

  static get debugModes() {
    return DEBUG_MODES;
  }

  _set(key, text) {
    if (this._cache.get(key) === text || !this.f[key]) return;
    this._cache.set(key, text);
    this.f[key].textContent = text;
  }
  _cls(key, cls, on) {
    this.f[key]?.classList.toggle(cls, !!on);
  }

  setMenuTab(tab = 'settings') {
    this.menuTab = tab === 'guide' ? 'guide' : 'settings';
    const isGuide = this.menuTab === 'guide';
    this.f.tabSettings.setAttribute('aria-pressed', String(!isGuide));
    this.f.tabGuide.setAttribute('aria-pressed', String(isGuide));
    this._cls('paneSettings', 'on', !isGuide);
    this._cls('paneGuide', 'on', isGuide);
  }

  wakeCinemaHud() {
    if (this._cinemaIdle) {
      this._cinemaIdle = false;
      this.root.classList.remove('wc-cinema-idle');
    }
    clearTimeout(this._idleTimer);
    if (!this.menuOpen && !this.director) {
      this._idleTimer = setTimeout(() => {
        if (!this.menuOpen && !this.director) {
          this._cinemaIdle = true;
          this.root.classList.add('wc-cinema-idle');
        }
      }, 2800);
    }
  }

  setCleanCinema(on) {
    this.cleanCinema = Boolean(on);
    this.root.classList.toggle('wc-cinema-clean', this.cleanCinema);
    return this.cleanCinema;
  }

  setMenu(open, state = {}) {
    this.menuOpen = !!open;
    if (this.menuOpen) {
      clearTimeout(this._idleTimer);
      this._cinemaIdle = false;
      this.root.classList.remove('wc-cinema-idle');
    } else {
      this.wakeCinemaHud();
    }
    this._cls('modal', 'on', this.menuOpen);
    this.f.btnPause.setAttribute('aria-pressed', String(this.menuOpen));
    if (state.tab) this.setMenuTab(state.tab);
    if (Object.keys(state).length) this.syncSettings(state);
  }

  syncSettings(s = {}) {
    if (s.gameMode) {
      const gm = GAME_MODES.find((m) => m.id === s.gameMode) || GAME_MODES[0];
      [...this.f.hudModes.children].forEach((b) => b.setAttribute('aria-pressed', String(b.getAttribute('data-gmode') === gm.id)));
      [...this.f.sModes.children].forEach((b) => b.setAttribute('aria-pressed', String(b.getAttribute('data-gmode') === gm.id)));
      this._set('sModeDesc', gm.desc);
    }
    if (s.lightingPreset) {
      const lp = LIGHTING_PRESETS[s.lightingPreset] || LIGHTING_PRESETS.day;
      this.f.btnLight.textContent = `${lp.label} · L`;
      [...this.f.sLights.children].forEach((b) => b.setAttribute('aria-pressed', String(b.getAttribute('data-lgt') === lp.id)));
    }
    if (Number.isFinite(s.brightness)) {
      const pct = Math.round(clamp(s.brightness, 0.6, 1.8) * 100);
      this.f.sBright.value = String(pct);
      this.f.sBrightVal.textContent = `${pct}%`;
    }
    if (s.mouseMode) {
      [...this.f.sMouseModes.children].forEach((b) => b.setAttribute('aria-pressed', String(b.getAttribute('data-mmode') === s.mouseMode)));
    }
    if (s.autoReturn !== undefined) {
      this.f.sAutoReturn.setAttribute('aria-pressed', String(!!s.autoReturn));
      this.f.sAutoReturn.textContent = s.autoReturn ? '自动回正: 开' : '保持观察角度';
    }
    if (s.hoverLook !== undefined) {
      this.f.btnLook.setAttribute('aria-pressed', String(!!s.hoverLook));
    }
    if (s.thermal !== undefined) {
      const on = !!s.thermal;
      this.f.btnThermal.setAttribute('aria-pressed', String(on));
      this.f.sThermal.setAttribute('aria-pressed', String(on));
      this.f.sThermal.textContent = on ? '🔥 已开启' : '开启热气流';
    }
    if (s.autoLoop !== undefined) {
      this.f.sAutoLoop.setAttribute('aria-pressed', String(!!s.autoLoop));
      this.f.sAutoLoop.textContent = s.autoLoop ? '自动重飞: 开' : '自动重飞: 关';
    }
    if (s.autopilot !== undefined) {
      this.f.sAutopilot.setAttribute('aria-pressed', String(!!s.autopilot));
      this.f.sAutopilot.textContent = s.autopilot ? '领航中' : '手动操控';
    }
    if (s.showGhost !== undefined) {
      this.f.sGhost.setAttribute('aria-pressed', String(!!s.showGhost));
      this.f.sGhost.textContent = s.showGhost ? '残影: 开' : '残影: 关';
    }
    if (s.muted !== undefined) {
      this.f.sMute.setAttribute('aria-pressed', String(!s.muted));
      this.f.sMute.textContent = s.muted ? '已静音' : '音效开启';
    }
    if (Number.isFinite(s.volume)) {
      const pct = Math.round(Math.max(0, Math.min(1, s.volume)) * 100);
      this.f.sVol.value = String(pct);
      this.f.sVolVal.textContent = `${pct}%`;
    }
    if (s.camMode !== undefined) {
      const cm = s.camMode | 0;
      [...this.f.sCams.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === cm)));
    }
    if (s.drsMode) {
      [...this.f.sDrs.children].forEach((b) => b.setAttribute('aria-pressed', String(b.getAttribute('data-drs') === s.drsMode)));
    }
    if (Number.isFinite(s.altitude) || Number.isFinite(s.airspeed)) {
      const alt = Math.max(0, s.altitude || 0).toFixed(0);
      const kmh = Math.max(0, (s.airspeed || 0) * 3.6).toFixed(0);
      const gm = GAME_MODES.find((m) => m.id === s.gameMode) || GAME_MODES[0];
      this._set('mStat', `当前海拔 ${alt} m · 空速 ${kmh} km/h · ${gm.label}`);
    }
  }

  setRuns(runs, activeId) {
    this._runs = runs;
    this._activeRun = activeId;
    for (const box of [this.f.runs, this.f.sRuns]) {
      if (!box) continue;
      box.innerHTML = '';
      for (const r of runs) {
        const b = el('button', null, r.unlocked ? r.title : `🔒 ${r.title}`);
        b.setAttribute('aria-pressed', String(r.id === activeId));
        b.addEventListener('click', () => this.h.onRunSelect?.(r.id));
        box.appendChild(b);
      }
    }
    const a = runs.find((r) => r.id === activeId);
    if (a) {
      this._set('run', a.title);
      this._set('sub', a.subtitle || '');
    }
  }

  update(d = {}) {
    const kmh = Math.max(0, (d.airspeed || 0) * 3.6);
    this._set('spd', kmh.toFixed(0));
    this._set('alt', Math.max(0, d.altitude || 0).toFixed(0));
    const vs = Number.isFinite(d.verticalSpeed) ? d.verticalSpeed : 0;
    this._set('vspd', (vs >= 0 ? '+' : '−') + Math.abs(vs).toFixed(1));
    this._cls('vspd', 'wc-climb-up', vs > 1.2);
    this._cls('vspd', 'wc-climb-hot', d.thermal && (d.thermalBoost > 0.05 || vs > 8));

    this._set('ld', Number.isFinite(d.glide) ? Math.min(d.glide, 99).toFixed(1) : '—');
    const wp = d.wallProx;
    this._set('prox', Number.isFinite(wp) && wp < 60 ? `${wp.toFixed(1)} m to granite` : 'open air');
    const fill = Number.isFinite(wp) ? Math.max(0, Math.min(1, (14 - wp) / 12)) : 0;
    const pct = `${(fill * 100).toFixed(1)}%`;
    if (this._cache.get('pb') !== pct) {
      this._cache.set('pb', pct);
      this.f.proxbar.style.width = pct;
    }
    this._set('combo', `×${(d.combo || 1).toFixed(1)}`);
    this._set('score', Math.round(d.score || 0).toLocaleString('en-US'));

    // Mission status pill
    if (d.challenge) {
      const ch = d.challenge;
      if (ch.mode === 'rings') {
        const nxt = ch.nextDist != null ? ` · 下一环 ${Math.round(ch.nextDist)}m` : ' · 全部完成!';
        const cmb = ch.combo >= 2 ? ` · 🔥${ch.combo}连击` : '';
        this._set('mission', `🎯 穿环特技 ${ch.cleared} / ${ch.total}${cmb}${nxt}`);
        this.f.mission.style.display = 'inline-flex';
      } else if (ch.mode === 'explore') {
        const nxt = ch.nextDist != null ? ` · 最近星环 ${Math.round(ch.nextDist)}m` : ' · 全图星环已集齐!';
        const up = ch.inThermal ? ' · 🌀热气流上升中!' : ' · 飞入青色气流柱或按S/E爬升';
        this._set('mission', `🔥 自由探索 星环 ${ch.cleared} / ${ch.total}${nxt}${up}`);
        this.f.mission.style.display = 'inline-flex';
      } else if (ch.mode === 'race') {
        this._set('mission', '🏁 峡湾竞速 · 贴壁 <14m 攒 ×4 倍率 · 抢先 Soren 冲线解锁暴风裂谷');
        this.f.mission.style.display = 'inline-flex';
      } else {
        this.f.mission.style.display = 'none';
      }
    }

    if (d.thermal) {
      this._set('rival', 'Free-Flight · 自由飞');
      this._cls('rival', 'wc-ahead', true);
      this._cls('rival', 'wc-behind', false);
    } else if (Number.isFinite(d.rivalGap)) {
      const ahead = d.rivalGap <= 0;
      this._set('rival', ahead ? `领先 ${Math.abs(d.rivalGap).toFixed(2)} s` : `落后 ${d.rivalGap.toFixed(2)} s`);
      this._cls('rival', 'wc-ahead', ahead);
      this._cls('rival', 'wc-behind', !ahead);
    }
    if (Number.isFinite(d.ghostDelta)) {
      this._set('ghost', `${fmtSigned(d.ghostDelta)} s`);
      this._cls('ghost', 'wc-ahead', d.ghostDelta < 0);
      this._cls('ghost', 'wc-behind', d.ghostDelta >= 0);
    } else this._set('ghost', d.hasGhost ? '—' : '尚无纪录');

    const cm = d.camMode | 0;
    if (this._cache.get('cm') !== cm) {
      this._cache.set('cm', cm);
      [...this.f.cams.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === cm)));
      [...this.f.sCams.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === cm)));
    }

    const th = !!d.thermal;
    this.f.btnThermal.setAttribute('aria-pressed', String(th));
    this.f.btnLook.setAttribute('aria-pressed', String(!!d.hoverLook));
    this._cls('bLook', 'on', !!d.isLooking);
    this._cls('bThermal', 'on', th);
    this._cls('bBoost', 'on', th && ((d.thermalBoost || 0) > 0.05 || vs > 7.5));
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
    let html = rows
      .map(([k, v]) => `<tr><td>${k}</td><td><span class="wc-bar" style="width:${((48 * v) / maxV).toFixed(0)}px"></span>${v.toFixed(2)} ms</td></tr>`)
      .join('');
    if (!rows.length) html = '<tr><td>GPU timestamps</td><td>unavailable</td></tr>';
    html += `<tr><td><b>GPU total</b></td><td><b>${total.toFixed(2)} ms</b></td></tr>`;
    if (Number.isFinite(info.frameMs)) html += `<tr><td>CPU frame</td><td>${info.frameMs.toFixed(2)} ms</td></tr>`;
    if (Number.isFinite(info.drs)) html += `<tr><td>Render scale</td><td>${(info.drs * 100).toFixed(0)}%</td></tr>`;
    if (this._cache.get('tim') !== html) {
      this._cache.set('tim', html);
      this.f.tim.innerHTML = html;
    }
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

  dispose() {
    clearTimeout(this._toastTimer);
    clearTimeout(this._idleTimer);
    if (this._wakeHandler && typeof window !== 'undefined' && window?.removeEventListener) {
      window.removeEventListener('pointermove', this._wakeHandler);
      window.removeEventListener('pointerdown', this._wakeHandler);
      window.removeEventListener('keydown', this._wakeHandler);
    }
    this.root.remove();
  }
}
export default HudTelemetry;
