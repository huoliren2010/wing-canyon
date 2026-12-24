// Wing Canyon (风峡翼装) — src/ui/hud_telemetry.js
// Editorial "low-sun" flight HUD + Thermal Free-Flight controls + Pause/Settings/Gameplay Guide modal + F9 Director Telemetry.
// Pure DOM, zero dependencies.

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
  letter-spacing:.01em;font-variant-numeric:tabular-nums;text-shadow:0 1px 2px rgba(10,8,6,.48);z-index:10;user-select:none}
.wc-hud *{box-sizing:border-box}
.wc-hud .wc-k{font-size:10px;letter-spacing:.18em;text-transform:uppercase;opacity:.66;font-weight:600}
.wc-hud .wc-serif{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:400;letter-spacing:0}
.wc-hud button{pointer-events:auto;font:inherit;color:inherit;background:rgba(18,14,11,.36);border:1px solid rgba(244,237,226,.24);
  border-radius:999px;padding:5px 12px;cursor:pointer;backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);
  transition:background .18s,border-color .18s,transform .12s,opacity .18s,box-shadow .18s}
.wc-hud button:hover{background:rgba(244,237,226,.16);border-color:rgba(244,237,226,.54)}
.wc-hud button:active{transform:scale(.98)}
.wc-hud button[aria-pressed="true"]{background:#f4ede2;color:#1b1511;border-color:#f4ede2;text-shadow:none;font-weight:600}
.wc-hud button[disabled]{opacity:.38;cursor:not-allowed}
.wc-hud button.wc-btn-thermal{border-color:rgba(255,176,102,.46);background:rgba(42,24,12,.48);color:#ffd9ad}
.wc-hud button.wc-btn-thermal:hover{background:rgba(255,152,68,.24);border-color:rgba(255,196,136,.75)}
.wc-hud button.wc-btn-thermal[aria-pressed="true"]{background:linear-gradient(135deg,#ffd194 0%,#ff833a 100%);color:#1c1109;
  border-color:#ffbe7b;box-shadow:0 0 18px rgba(255,136,56,.42);text-shadow:none;font-weight:700}
.wc-hud button.wc-btn-accent{background:rgba(244,237,226,.92);color:#18120e;border-color:#f4ede2;text-shadow:none;font-weight:600}
.wc-hud button.wc-btn-accent:hover{background:#ffffff}

.wc-tl{position:absolute;left:clamp(16px,2.8vw,38px);top:clamp(14px,2.4vw,30px)}
.wc-tl .wc-title{font-size:11px;letter-spacing:.28em;font-weight:700}
.wc-tl .wc-run{font-size:clamp(20px,2.3vw,29px);margin-top:5px}
.wc-tl .wc-sub{opacity:.72;margin-top:2px;font-size:12px}

.wc-hint{position:absolute;left:38%;top:clamp(14px,2.4vw,30px);transform:translateX(-50%);opacity:.76;font-size:11.5px;
  letter-spacing:.05em;white-space:nowrap;padding:5px 14px;border-radius:999px;background:rgba(15,11,8,.36);
  border:1px solid rgba(244,237,226,.12);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);transition:color .2s,border-color .2s}
@media (max-width:1340px){.wc-hint{display:none}}
.wc-hint.wc-hint-thermal{color:#ffd7a8;border-color:rgba(255,168,88,.38);background:rgba(38,21,10,.46)}

.wc-tr{position:absolute;right:clamp(16px,2.8vw,38px);top:clamp(14px,2.4vw,30px);display:flex;flex-direction:column;align-items:flex-end;gap:7px}
.wc-row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
.wc-badges{display:flex;gap:10px;align-items:center;min-height:22px;flex-wrap:wrap;justify-content:flex-end}
.wc-badge{display:none;align-items:center;gap:5px;font-size:11px;letter-spacing:.1em;text-transform:uppercase;font-weight:600;
  padding:2px 9px;border-radius:999px;background:rgba(18,14,11,.36);border:1px solid rgba(244,237,226,.16)}
.wc-badge.on{display:inline-flex}
.wc-badge.wc-b-thermal{color:#ffd39e;border-color:rgba(255,164,82,.45);background:rgba(52,27,12,.52)}
.wc-badge.wc-b-boost{color:#1b1209;background:linear-gradient(90deg,#ffe0a8,#ff9248);border-color:#ffd093;text-shadow:none}
.wc-dot{width:8px;height:8px;border-radius:50%;background:#ff4d3a;box-shadow:0 0 10px #ff4d3a;animation:wcPulse 1.2s ease-in-out infinite}
@keyframes wcPulse{50%{opacity:.35}}

.wc-bl{position:absolute;left:clamp(16px,2.8vw,38px);bottom:clamp(16px,2.8vw,36px);display:flex;gap:clamp(16px,2.3vw,30px);align-items:flex-end}
.wc-big{font-size:clamp(38px,5vw,68px);line-height:.9;font-weight:300;letter-spacing:-.02em}
.wc-mid{font-size:clamp(19px,2.1vw,27px);font-weight:400}
.wc-unit{font-size:12px;opacity:.62;margin-left:4px;letter-spacing:.05em}
.wc-climb-up{color:#a8efc0}.wc-climb-hot{color:#ffcc88}

.wc-bc{position:absolute;left:50%;bottom:clamp(16px,2.8vw,36px);transform:translateX(-50%);width:min(420px,38vw);text-align:center}
.wc-prox{height:3px;background:rgba(244,237,226,.18);border-radius:2px;overflow:hidden;margin:8px 0 6px}
.wc-prox i{display:block;height:100%;width:0;background:linear-gradient(90deg,#f6c98b,#ff7a3d);transition:width .08s linear}
.wc-combo{font-size:clamp(22px,2.4vw,30px)}

.wc-br{position:absolute;right:clamp(16px,2.8vw,38px);bottom:clamp(16px,2.8vw,36px);text-align:right;display:flex;flex-direction:column;gap:10px}
.wc-split{font-size:clamp(17px,1.8vw,23px)}
.wc-ahead{color:#9fe3b0}.wc-behind{color:#ffb08a}

.wc-toast{position:absolute;left:50%;top:20%;transform:translate(-50%,8px);text-align:center;opacity:0;transition:opacity .32s,transform .32s;pointer-events:none}
.wc-toast.on{opacity:1;transform:translate(-50%,0)}
.wc-toast .wc-t1{font-size:clamp(24px,3vw,38px)}
.wc-toast .wc-t2{margin-top:6px;opacity:.8;letter-spacing:.14em;text-transform:uppercase;font-size:11px;font-weight:600}

.wc-dir{position:absolute;left:clamp(16px,2.8vw,38px);top:50%;transform:translateY(-50%);width:min(300px,34vw);padding:16px 16px 14px;display:none;
  background:rgba(14,11,9,.68);border:1px solid rgba(244,237,226,.18);border-radius:14px;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);pointer-events:auto}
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

/* ---- Pause / Settings / Gameplay Guide Modal ---- */
.wc-modal-wrap{position:fixed;inset:0;z-index:30;display:none;align-items:center;justify-content:center;padding:clamp(14px,2.5vw,32px);
  background:radial-gradient(90% 80% at 50% 45%,rgba(22,15,11,.56) 0%,rgba(9,7,5,.78) 100%);
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);pointer-events:auto;text-shadow:none}
.wc-modal-wrap.on{display:flex}
.wc-modal{width:min(900px,95vw);max-height:min(92vh,840px);display:flex;flex-direction:column;
  background:linear-gradient(165deg,rgba(30,22,17,.92) 0%,rgba(16,12,10,.95) 100%);
  border:1px solid rgba(244,237,226,.22);border-radius:22px;box-shadow:0 28px 80px rgba(0,0,0,.65),inset 0 1px 0 rgba(255,236,214,.12);
  overflow:hidden}
.wc-m-head{display:flex;justify-content:space-between;align-items:center;gap:14px;padding:17px 24px 14px;
  border-bottom:1px solid rgba(244,237,226,.11);flex-wrap:wrap}
.wc-m-title{margin:3px 0 0;font-size:clamp(21px,2.3vw,27px);color:#f8f1e7}
.wc-m-stat{font-size:12px;color:rgba(244,237,226,.68);margin-top:3px}
.wc-m-hbtns{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.wc-m-hbtns button{padding:8px 15px;font-size:12.5px}

.wc-m-tabs{display:flex;gap:8px;padding:12px 24px 0;border-bottom:1px solid rgba(244,237,226,.09)}
.wc-m-tab{border-radius:12px 12px 0 0!important;border-bottom:none!important;padding:9px 18px!important;font-size:13px!important;
  background:rgba(244,237,226,.05)!important;border-color:rgba(244,237,226,.12)!important;color:rgba(244,237,226,.74)!important}
.wc-m-tab[aria-pressed="true"]{background:rgba(246,201,139,.16)!important;color:#ffdca8!important;
  border-color:rgba(255,184,112,.42)!important;box-shadow:inset 0 -2px 0 #ff9a4d}

.wc-m-body{padding:15px 24px 18px;overflow-y:auto;display:flex;flex-direction:column;gap:12px;
  scrollbar-width:thin;scrollbar-color:rgba(244,237,226,.24) transparent}
.wc-m-body::-webkit-scrollbar{width:6px}
.wc-m-body::-webkit-scrollbar-thumb{background:rgba(244,237,226,.22);border-radius:999px}
.wc-pane{display:none;flex-direction:column;gap:12px}
.wc-pane.on{display:flex}

.wc-hero-card{display:flex;justify-content:space-between;align-items:center;gap:18px;padding:16px 18px;border-radius:16px;
  background:linear-gradient(135deg,rgba(255,146,64,.17) 0%,rgba(54,30,16,.46) 100%);
  border:1px solid rgba(255,176,104,.42)}
.wc-hero-card h4{margin:0 0 5px;font-size:16px;color:#ffe0b5;display:flex;align-items:center;gap:8px}
.wc-hero-card p{margin:0;font-size:12.5px;line-height:1.5;color:rgba(244,237,226,.82);max-width:62ch}
.wc-hero-toggle{min-width:146px;padding:11px 18px!important;font-size:13.5px!important}

.wc-s-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:11px}
.wc-s-card{padding:13px 15px;border-radius:14px;background:rgba(244,237,226,.045);border:1px solid rgba(244,237,226,.11);
  display:flex;flex-direction:column;justify-content:space-between;gap:10px}
.wc-s-top{display:flex;justify-content:space-between;align-items:center;gap:12px}
.wc-s-top button{white-space:nowrap;flex-shrink:0}
.wc-s-name{font-size:13.5px;font-weight:600;color:#f6efe6}
.wc-s-desc{font-size:11.5px;line-height:1.42;color:rgba(244,237,226,.65);margin-top:3px}
.wc-seg{display:flex;gap:5px;flex-wrap:wrap}
.wc-seg button{padding:5px 11px;font-size:12px;border-radius:9px}
.wc-vol-row{display:flex;align-items:center;gap:10px}
.wc-vol-row input[type="range"]{pointer-events:auto;flex:1;accent-color:#ff9a4d;cursor:pointer}

.wc-g-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:11px}
.wc-g-card{padding:13px 15px;border-radius:14px;background:rgba(244,237,226,.045);border:1px solid rgba(244,237,226,.11)}
.wc-g-card.wc-g-hot{background:linear-gradient(135deg,rgba(255,148,68,.13),rgba(244,237,226,.04));border-color:rgba(255,176,104,.32)}
.wc-g-card h4{margin:0 0 6px;font-size:14px;color:#ffdca8}
.wc-g-card p{margin:0;font-size:12px;line-height:1.52;color:rgba(244,237,226,.8)}

.wc-k-table{width:100%;border-collapse:collapse;font-size:12px;background:rgba(244,237,226,.03);border-radius:12px;overflow:hidden;border:1px solid rgba(244,237,226,.1)}
.wc-k-table th,.wc-k-table td{padding:7px 12px;text-align:left;border-bottom:1px solid rgba(244,237,226,.07)}
.wc-k-table th{font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;color:rgba(244,237,226,.58);background:rgba(244,237,226,.04)}
.wc-k-table tr:last-child td{border-bottom:none}
.wc-kbd{display:inline-block;padding:2px 7px;margin:0 2px;border-radius:6px;background:rgba(244,237,226,.13);
  border:1px solid rgba(244,237,226,.25);font:600 11px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;color:#ffe4bc}

@media (max-width:960px){.wc-hint{display:none}}
@media (max-width:740px){
  .wc-br{bottom:auto;top:150px}.wc-bc{width:72vw}
  .wc-s-grid,.wc-g-grid{grid-template-columns:1fr}
  .wc-hero-card{flex-direction:column;align-items:stretch}
}
`;

const el = (tag, cls, html) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html != null) e.innerHTML = html;
  return e;
};
const fmtSigned = (x, d = 2) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(d);

export class HudTelemetry {
  constructor(root = document.body, handlers = {}) {
    this.h = handlers;
    this._cache = new Map();
    this._toastTimer = 0;
    this.director = false;
    this.menuOpen = false;
    this.menuTab = 'settings';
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
        <div class="wc-title">WING CANYON · 风峡翼装</div>
        <div class="wc-run wc-serif" data-f="run">Low-Sun Fjord</div>
        <div class="wc-sub" data-f="sub"></div>
      </div>
      <div class="wc-hint" data-f="hint">WASD/拖拽转向 · Shift 俯冲 · Space 刹车 · T 热气流无限飞 · Esc 设置</div>
      <div class="wc-tr">
        <div class="wc-row" data-f="actions">
          <button type="button" class="wc-btn-thermal" data-f="btnThermal" aria-pressed="false" title="开启峡谷上升热气流与无限巡航动力 (快捷键 T)">🔥 热气流无限飞 · T</button>
          <button type="button" data-f="btnRecover" title="立即在当前位置恢复高空安全飞行姿态 (快捷键 B)">🚀 高空复飞 · B</button>
          <button type="button" data-f="btnRestart" title="回到山顶跳台重新起跳 (快捷键 Enter)">🔄 重飞 · Enter</button>
          <button type="button" data-f="btnGuide" title="暂停并查看玩法规则与键位说明 (快捷键 H)">📖 说明 · H</button>
          <button type="button" data-f="btnPause" aria-pressed="false" title="暂停游戏并打开设置面板 (快捷键 Esc / P)">⏸ 暂停 / 设置 · Esc</button>
        </div>
        <div class="wc-row"><div class="wc-row" data-f="runs"></div><div class="wc-row" data-f="cams"></div></div>
        <div class="wc-badges">
          <span class="wc-badge wc-b-thermal" data-f="bThermal">🔥 热气流无限巡航</span>
          <span class="wc-badge wc-b-boost" data-f="bBoost">⚡ 热气流强力爬升</span>
          <span class="wc-badge" data-f="auto">AI 自动领航</span>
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
      </div>

      <div class="wc-modal-wrap" data-f="modal" role="dialog" aria-modal="true" aria-label="暂停、设置与玩法说明">
        <div class="wc-modal" data-f="modalCard">
          <div class="wc-m-head">
            <div>
              <div class="wc-k">WING CANYON · PAUSED &amp; FLIGHT DECK</div>
              <h2 class="wc-m-title wc-serif" data-f="mTitle">游戏已暂停 · 飞行设置与玩法说明</h2>
              <div class="wc-m-stat" data-f="mStat">当前海拔 1,464 m · 空速 205 km/h · 竞速闯关模式</div>
            </div>
            <div class="wc-m-hbtns">
              <button type="button" data-f="mRecover">🚀 原地高空复飞 (B)</button>
              <button type="button" data-f="mRestart">🔄 山顶重开 (Enter)</button>
              <button type="button" class="wc-btn-accent" data-f="mResume">▶ 继续飞行 (Esc)</button>
            </div>
          </div>
          <div class="wc-m-tabs">
            <button type="button" class="wc-m-tab" data-f="tabSettings" aria-pressed="true">⚙️ 飞行与画面设置</button>
            <button type="button" class="wc-m-tab" data-f="tabGuide" aria-pressed="false">📖 玩法规则与操作说明</button>
          </div>
          <div class="wc-m-body">
            <div class="wc-pane on" data-f="paneSettings">
              <div class="wc-hero-card">
                <div>
                  <h4>🔥 上升热气流 / 无限动力巡航（Thermal Free-Flight）<span class="wc-kbd">T</span></h4>
                  <p>开启后取消终点线停机与低空强制开伞，赋予峡谷持续上升热气流与巡航推力。随时按 <span class="wc-kbd">S</span> / <span class="wc-kbd">↓</span> 拉起机头，或按住 <span class="wc-kbd">E</span> 键激发强力热气流爬升重返 1,600m+ 云端山巅，在山谷与大海上空 360° 想飞多久飞多久。</p>
                </div>
                <button type="button" class="wc-btn-thermal wc-hero-toggle" data-f="sThermal" aria-pressed="false">🔥 开启热气流无限飞</button>
              </div>
              <div class="wc-s-grid">
                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🔁 完赛 / 撞山自动重飞</div>
                      <div class="wc-s-desc">竞速落地或擦撞岩壁 2.5 秒后自动回到山顶跳台循环起跳</div>
                    </div>
                    <button type="button" data-f="sAutoLoop" aria-pressed="false">已关闭</button>
                  </div>
                </div>
                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🤖 AI 自动领航（Autopilot）</div>
                      <div class="wc-s-desc">由 AI 沿最佳贴壁航线自动领航观景；按任意方向键立即手动接管</div>
                    </div>
                    <button type="button" data-f="sAutopilot" aria-pressed="true">领航中</button>
                  </div>
                </div>
                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🖱 鼠标免按滑动转向</div>
                      <div class="wc-s-desc">关闭时按住左键拖拽控制方向；开启后直接滑动鼠标/触控板即可转向</div>
                    </div>
                    <button type="button" data-f="sGlide" aria-pressed="false">拖拽模式</button>
                  </div>
                </div>
                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">👻 最佳幽灵残影（PB Ghost）<span class="wc-kbd">G</span></div>
                      <div class="wc-s-desc">在峡谷中投射你历史最快完赛轨迹的半透明翼装残影与实时分差</div>
                    </div>
                    <button type="button" data-f="sGhost" aria-pressed="true">显示中</button>
                  </div>
                </div>
                <div class="wc-s-card">
                  <div class="wc-s-top">
                    <div>
                      <div class="wc-s-name">🔊 实录风噪与峡谷拟音 <span class="wc-kbd">M</span></div>
                      <div class="wc-s-desc">双层空速风噪、翼膜过载颤振、岩壁梳状滤波反射与瀑布空间音效</div>
                    </div>
                    <button type="button" data-f="sMute" aria-pressed="false">音效开启</button>
                  </div>
                  <div class="wc-vol-row">
                    <span class="wc-k">主音量</span>
                    <input type="range" min="0" max="100" step="2" value="88" data-f="sVol" aria-label="主音量">
                    <span style="font-size:12px;min-width:36px;text-align:right" data-f="sVolVal">88%</span>
                  </div>
                </div>
                <div class="wc-s-card">
                  <div>
                    <div class="wc-s-name">🎥 摄像机机位 <span class="wc-kbd">1</span><span class="wc-kbd">2</span><span class="wc-kbd">3</span><span class="wc-kbd">C</span></div>
                    <div class="wc-s-desc">在紧追跟拍、头盔第一人称面罩视角与峡谷长焦电影机位间切换</div>
                  </div>
                  <div class="wc-seg" data-f="sCams"></div>
                </div>
                <div class="wc-s-card">
                  <div>
                    <div class="wc-s-name">🖥 WebGPU 渲染分辨率</div>
                    <div class="wc-s-desc">自适应 DRS 自动稳帧；也可锁定 100% 原生超清或 75% 高帧率</div>
                  </div>
                  <div class="wc-seg" data-f="sDrs"></div>
                </div>
                <div class="wc-s-card">
                  <div>
                    <div class="wc-s-name">🗺 峡湾赛道切换</div>
                    <div class="wc-s-desc">竞速击败 Soren 或开启「热气流无限飞」即可畅游暴风裂谷</div>
                  </div>
                  <div class="wc-seg" data-f="sRuns"></div>
                </div>
              </div>
            </div>

            <div class="wc-pane" data-f="paneGuide">
              <div class="wc-g-grid">
                <div class="wc-g-card wc-g-hot">
                  <h4>🔥 热气流无限自由飞（Thermal Free-Flight）</h4>
                  <p>按 <span class="wc-kbd">T</span> 键或右上角按钮随时开启！解除终点与低空开伞限制。飞行中按 <span class="wc-kbd">S</span> / <span class="wc-kbd">↓</span>（或鼠标下拉）拉起仰角即可借热气流爬升；按住 <span class="wc-kbd">E</span> 键激发强力上升气流（最高 +30 m/s 爬升率），轻松从海面飞回 1,600m+ 山巅并 360° 盘旋畅游整个峡湾与外海。</p>
                </div>
                <div class="wc-g-card">
                  <h4>🏁 峡湾竞速与隐藏地图解锁</h4>
                  <p>从海拔 1,464 m 的谢拉格山顶木质跳台起跳，与右侧红翼 AI 对手 <b>Soren</b> 竞速穿越 4.15 km 峡谷。比 Soren 更早冲过海湾终点即可解锁第二张极端天气地图<b>《暴风裂谷 Cloud-Break Gorge》</b>，并保存你的个人最佳幽灵残影（PB Ghost）。</p>
                </div>
                <div class="wc-g-card">
                  <h4>⚡ 贴壁刻滑连击（Proximity Carve）</h4>
                  <p>距离花岗岩壁或树冠 <b>&lt; 14 m</b> 且空速 <b>&gt; 144 km/h</b> 时激活底部刻滑能量条！贴得越近（2–5 m 极限掠壁）连击倍率涨得越快（最高 <b>×4.0 倍</b>）。飞回安全空域后连击分自动入账；若擦碰撞壁，当前未入账连击将清零。</p>
                </div>
                <div class="wc-g-card">
                  <h4>🏔 三大地标特技加分</h4>
                  <p>• <b>天生桥穿洞（+1,500 分）</b>：在 1.92 km 处压低高度，从巨型花岗岩天生拱桥下方高速穿洞而过！<br>• <b>瀑布掠雾（+500 分）</b>：贴近悬崖双层瀑布水雾区呼啸掠过。<br>• <b>靶心开伞着陆（+1,000 分）</b>：竞速模式下海拔 &lt; 350 m 按 <span class="wc-kbd">Space</span> 开伞精准落入海湾。</p>
                </div>
              </div>

              <table class="wc-k-table" aria-label="键位操作表">
                <thead>
                  <tr><th>按键 / 操作</th><th>飞行控制功能</th><th>按键 / 操作</th><th>模式与辅助功能</th></tr>
                </thead>
                <tbody>
                  <tr>
                    <td><span class="wc-kbd">W</span> / <span class="wc-kbd">↑</span> / 鼠标上推</td>
                    <td>压低机头俯冲提速</td>
                    <td><span class="wc-kbd">T</span></td>
                    <td><b>开启 / 关闭「上升热气流 · 无限动力巡航」</b></td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">S</span> / <span class="wc-kbd">↓</span> / 鼠标下拉</td>
                    <td>拉起仰角（<b>热气流模式下持续爬升</b>）</td>
                    <td><span class="wc-kbd">E</span>（按住）</td>
                    <td><b>热气流强力助推爬升</b>（快速重返高空云端）</td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">A</span> <span class="wc-kbd">D</span> / <span class="wc-kbd">←</span> <span class="wc-kbd">→</span> / 左右拖</td>
                    <td>左右倾侧压弯转向（支持 360° 盘旋调头）</td>
                    <td><span class="wc-kbd">B</span></td>
                    <td><b>原地高空复飞</b>（撞山或低空时立即恢复高空飞行）</td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">Shift</span>（按住）</td>
                    <td>收紧双翼极速俯冲（最高 280+ km/h）</td>
                    <td><span class="wc-kbd">Enter</span></td>
                    <td>立即回到山顶跳台重新起跳</td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">Space</span>（按住）</td>
                    <td>拱背空气刹车减速（竞速 &lt;350m 开伞）</td>
                    <td><span class="wc-kbd">Esc</span> / <span class="wc-kbd">P</span> / <span class="wc-kbd">H</span></td>
                    <td>暂停 / 继续游戏 · 打开设置与玩法说明</td>
                  </tr>
                  <tr>
                    <td><span class="wc-kbd">1</span> <span class="wc-kbd">2</span> <span class="wc-kbd">3</span> 或 <span class="wc-kbd">C</span></td>
                    <td>切换紧追 / 头盔第一人称 / 长焦机位</td>
                    <td><span class="wc-kbd">Tab</span> / <span class="wc-kbd">R</span> / <span class="wc-kbd">F9</span></td>
                    <td>0.28× 子弹时间慢动作 / 录制视频 / 冻结环绕检视</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>`;
    root.appendChild(r);
    this.f = {};
    r.querySelectorAll('[data-f]').forEach((n) => {
      this.f[n.getAttribute('data-f')] = n;
    });

    // HUD top-right quick buttons
    this.f.btnThermal.addEventListener('click', () => this.h.onToggleThermal?.());
    this.f.btnRecover.addEventListener('click', () => this.h.onRecover?.());
    this.f.btnRestart.addEventListener('click', () => this.h.onRestart?.());
    this.f.btnGuide.addEventListener('click', () => this.h.onOpenMenu?.('guide'));
    this.f.btnPause.addEventListener('click', () => this.h.onTogglePause?.());

    // HUD camera buttons & Settings camera buttons
    CAM_LABELS.forEach((label, i) => {
      const b = el('button', null, `${i + 1} · ${label.split(' ')[0]}`);
      b.title = label;
      b.addEventListener('click', () => this.h.onCamera?.(i));
      this.f.cams.appendChild(b);

      const sb = el('button', null, `${i + 1} · ${label}`);
      sb.addEventListener('click', () => this.h.onCamera?.(i));
      this.f.sCams.appendChild(sb);
    });

    // Settings DRS buttons
    DRS_MODES.forEach(([mode, label]) => {
      const b = el('button', null, label);
      b.setAttribute('data-drs', mode);
      b.addEventListener('click', () => this.h.onDrsMode?.(mode));
      this.f.sDrs.appendChild(b);
    });

    // Modal header & backdrop events
    this.f.modal.addEventListener('click', (e) => {
      if (e.target === this.f.modal) this.h.onResume?.();
    });
    this.f.mResume.addEventListener('click', () => this.h.onResume?.());
    this.f.mRestart.addEventListener('click', () => this.h.onRestart?.(true));
    this.f.mRecover.addEventListener('click', () => this.h.onRecover?.(true));
    this.f.tabSettings.addEventListener('click', () => this.setMenuTab('settings'));
    this.f.tabGuide.addEventListener('click', () => this.setMenuTab('guide'));

    // Modal settings toggles
    this.f.sThermal.addEventListener('click', () => this.h.onToggleThermal?.());
    this.f.sAutoLoop.addEventListener('click', () => this.h.onToggleAutoLoop?.());
    this.f.sAutopilot.addEventListener('click', () => this.h.onToggleAutopilot?.());
    this.f.sGlide.addEventListener('click', () => this.h.onToggleGlide?.());
    this.f.sGhost.addEventListener('click', () => this.h.onToggleGhost?.());
    this.f.sMute.addEventListener('click', () => this.h.onToggleMute?.());
    this.f.sVol.addEventListener('input', (e) => {
      const pct = Number(e.target.value) || 0;
      this.f.sVolVal.textContent = `${pct}%`;
      this.h.onVolume?.(pct / 100);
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

  setMenu(open, state = {}) {
    this.menuOpen = !!open;
    this._cls('modal', 'on', this.menuOpen);
    this.f.btnPause.setAttribute('aria-pressed', String(this.menuOpen));
    if (state.tab) this.setMenuTab(state.tab);
    if (Object.keys(state).length) this.syncSettings(state);
  }

  syncSettings(s = {}) {
    if (s.thermal !== undefined) {
      const on = !!s.thermal;
      this.f.btnThermal.setAttribute('aria-pressed', String(on));
      this.f.sThermal.setAttribute('aria-pressed', String(on));
      this.f.sThermal.textContent = on ? '🔥 热气流无限飞：已开启' : '🔥 开启热气流无限飞';
    }
    if (s.autoLoop !== undefined) {
      this.f.sAutoLoop.setAttribute('aria-pressed', String(!!s.autoLoop));
      this.f.sAutoLoop.textContent = s.autoLoop ? '已开启' : '已关闭';
    }
    if (s.autopilot !== undefined) {
      this.f.sAutopilot.setAttribute('aria-pressed', String(!!s.autopilot));
      this.f.sAutopilot.textContent = s.autopilot ? '领航中' : '手动操控';
    }
    if (s.pointerGlide !== undefined) {
      this.f.sGlide.setAttribute('aria-pressed', String(!!s.pointerGlide));
      this.f.sGlide.textContent = s.pointerGlide ? '滑动跟随' : '拖拽模式';
    }
    if (s.showGhost !== undefined) {
      this.f.sGhost.setAttribute('aria-pressed', String(!!s.showGhost));
      this.f.sGhost.textContent = s.showGhost ? '显示中' : '已隐藏';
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
      const modeTxt = s.crashed ? '撞壁暂停 · 可点「原地高空复飞」' : s.thermal ? '🔥 热气流无限自由巡航模式' : '🏁 峡湾竞速闯关模式';
      this._set('mStat', `当前海拔 ${alt} m · 空速 ${kmh} km/h · ${modeTxt}`);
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
        if (!r.unlocked) b.title = '竞速击败 Soren 或开启「热气流无限飞」即可解锁';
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
    if (d.thermal) {
      this._set('rival', 'Free-Flight · 自由飞');
      this._cls('rival', 'wc-ahead', true);
      this._cls('rival', 'wc-behind', false);
    } else if (Number.isFinite(d.rivalGap)) {
      const ahead = d.rivalGap <= 0;
      this._set('rival', ahead ? `you lead ${Math.abs(d.rivalGap).toFixed(2)} s` : `${d.rivalGap.toFixed(2)} s ahead`);
      this._cls('rival', 'wc-ahead', ahead);
      this._cls('rival', 'wc-behind', !ahead);
    }
    if (Number.isFinite(d.ghostDelta)) {
      this._set('ghost', `${fmtSigned(d.ghostDelta)} s`);
      this._cls('ghost', 'wc-ahead', d.ghostDelta < 0);
      this._cls('ghost', 'wc-behind', d.ghostDelta >= 0);
    } else this._set('ghost', d.hasGhost ? '—' : 'no ghost yet');

    const cm = d.camMode | 0;
    if (this._cache.get('cm') !== cm) {
      this._cache.set('cm', cm);
      [...this.f.cams.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === cm)));
      [...this.f.sCams.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === cm)));
    }

    const th = !!d.thermal;
    if (this._cache.get('th') !== th) {
      this._cache.set('th', th);
      this.f.btnThermal.setAttribute('aria-pressed', String(th));
      this._cls('hint', 'wc-hint-thermal', th);
      this._set(
        'hint',
        th
          ? '🔥 热气流无限巡航 · S/↓ 拉起机头爬升 · 按住 E 强力助推升空 · T 切回竞速'
          : 'WASD/拖拽转向 · Shift 俯冲 · Space 刹车 · T 热气流无限飞 · Esc 设置',
      );
    }
    const boosting = th && ((d.thermalBoost || 0) > 0.05 || vs > 7.5);
    this._cls('bThermal', 'on', th);
    this._cls('bBoost', 'on', boosting);
    this._cls('slow', 'on', d.slowMo);
    this._cls('mute', 'on', d.muted);
    this._cls('auto', 'on', d.autopilot);
    this._cls('rec', 'on', d.recording);
    if (d.recording) {
      const s = Math.floor(d.recSeconds || 0);
      this._set('rect', `REC ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`);
    }
    if (this.menuOpen) {
      this.syncSettings({
        thermal: th,
        autopilot: d.autopilot,
        muted: d.muted,
        camMode: cm,
        altitude: d.altitude,
        airspeed: d.airspeed,
        crashed: d.crashed,
      });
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
    this.root.remove();
  }
}
export default HudTelemetry;
