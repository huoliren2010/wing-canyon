// Wing Canyon (风峡翼装) — src/ui/clip_recorder.js   [owner: feat/baker-audio-ui]
// 60 fps canvas + WingSound.stream() capture to a downloadable .mp4 (when the browser can mux it) or .webm.
//
//   const clip = new ClipRecorder(canvas, { audioStream: () => sound.stream(), fps: 60, onState });
//   clip.start(); ... await clip.stop();   // triggers a download, resolves to the Blob
//   clip.toggle(); clip.recording; clip.elapsed;

const MIME_CANDIDATES = [
  'video/mp4;codecs=avc1.640033,mp4a.40.2',
  'video/mp4;codecs=avc1.4d0033,mp4a.40.2',
  'video/mp4;codecs=avc1,mp4a',
  'video/mp4',
  'video/webm;codecs=vp9,opus',
  'video/webm;codecs=vp8,opus',
  'video/webm',
];

export class ClipRecorder {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.fps = opts.fps ?? 60;
    this.audioStream = opts.audioStream ?? null;
    this.videoBitsPerSecond = opts.videoBitsPerSecond ?? 28_000_000;
    this.audioBitsPerSecond = opts.audioBitsPerSecond ?? 192_000;
    this.maxSeconds = opts.maxSeconds ?? 180;
    this.filePrefix = opts.filePrefix ?? 'wing-canyon';
    this.onState = opts.onState ?? null;
    this.autoDownload = opts.autoDownload ?? true;
    this.mimeType = ClipRecorder.pickMime();
    this._rec = null;
    this._chunks = [];
    this._t0 = 0;
    this._stopP = null;
    this._timer = 0;
  }

  static get isSupported() {
    return typeof MediaRecorder !== 'undefined' && typeof HTMLCanvasElement !== 'undefined' && 'captureStream' in HTMLCanvasElement.prototype;
  }

  static pickMime() {
    if (typeof MediaRecorder === 'undefined') return '';
    for (const m of MIME_CANDIDATES) { try { if (MediaRecorder.isTypeSupported(m)) return m; } catch (_) { /* ignore */ } }
    return '';
  }

  get recording() { return !!this._rec && this._rec.state === 'recording'; }
  get elapsed() { return this.recording ? (performance.now() - this._t0) / 1000 : 0; }
  get extension() { return this.mimeType.startsWith('video/mp4') ? 'mp4' : 'webm'; }

  start(label = '') {
    if (this.recording) return true;
    if (!ClipRecorder.isSupported) { console.warn('[ClipRecorder] MediaRecorder/captureStream unavailable'); return false; }
    const stream = this.canvas.captureStream(this.fps);
    try {
      const a = typeof this.audioStream === 'function' ? this.audioStream() : this.audioStream;
      a?.getAudioTracks?.().forEach((t) => stream.addTrack(t));
    } catch (e) { console.warn('[ClipRecorder] audio capture unavailable', e); }
    const opts = { videoBitsPerSecond: this.videoBitsPerSecond, audioBitsPerSecond: this.audioBitsPerSecond };
    if (this.mimeType) opts.mimeType = this.mimeType;
    let rec;
    try { rec = new MediaRecorder(stream, opts); } catch (e) {
      try { rec = new MediaRecorder(stream); this.mimeType = rec.mimeType || 'video/webm'; } catch (e2) { console.warn('[ClipRecorder] cannot start', e2); return false; }
    }
    this._label = label;
    this._chunks = [];
    this._stream = stream;
    rec.ondataavailable = (ev) => { if (ev.data && ev.data.size) this._chunks.push(ev.data); };
    this._stopP = new Promise((resolve) => {
      rec.onstop = () => {
        const type = (rec.mimeType || this.mimeType || 'video/webm').split(';')[0];
        const blob = new Blob(this._chunks, { type });
        this._chunks = [];
        this._stream?.getVideoTracks().forEach((t) => t.stop());
        this._stream = null;
        if (this.autoDownload && blob.size) this.download(blob);
        this.onState?.(false, blob);
        resolve(blob);
      };
    });
    rec.start(250);
    this._rec = rec;
    this._t0 = performance.now();
    clearTimeout(this._timer);
    this._timer = setTimeout(() => this.stop(), this.maxSeconds * 1000);
    this.onState?.(true, null);
    return true;
  }

  async stop() {
    clearTimeout(this._timer);
    if (!this._rec) return null;
    const rec = this._rec;
    this._rec = null;
    if (rec.state !== 'inactive') { try { rec.requestData(); } catch (_) { /* ignore */ } rec.stop(); }
    return this._stopP;
  }

  toggle(label = '') { if (this.recording) { this.stop(); return false; } return this.start(label); }

  download(blob) {
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const name = `${this.filePrefix}${this._label ? '-' + this._label : ''}-${stamp}.${blob.type.includes('mp4') ? 'mp4' : 'webm'}`;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 15000);
    return name;
  }
}

export default ClipRecorder;
