// Wing Canyon (风峡翼装) — Spatial Wingsuit Foley, Proximity Granite Wall Comb-Filter & Acoustic Engine
// Pure Web Audio API with equal-power loop crossfade, procedural SynthFallback, 2-stage dynamics bus & MediaStream capture.

const SOUND_SPEED = 343.0; // m/s at alpine fjord conditions

const AUDIO_FILES = {
  wind_low: 'wind_low.mp3',
  wind_tear: 'wind_tear.mp3',
  suit_flutter: 'suit_flutter.mp3',
  wall_whoosh: 'wall_whoosh.mp3',
  waterfall: 'waterfall.mp3',
  rival_pass: 'rival_pass.mp3',
  canopy_snatch: 'canopy_snatch.mp3',
  canopy_fly: 'canopy_fly.mp3',
  hit_granite: 'hit_granite.mp3',
  hit_scree: 'hit_scree.mp3',
  scrape_suit: 'scrape_suit.mp3'
};

const LOOP_KEYS = ['wind_low', 'wind_tear', 'suit_flutter', 'wall_whoosh', 'waterfall', 'canopy_fly'];

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
};

/**
 * Pure WebAudio procedural fallback synthesizer used seamlessly before MP3 buffers decode or offline.
 */
class SynthFallback {
  constructor(ctx) {
    this.ctx = ctx;
    this.buffers = new Map();
  }

  getBuffer(key) {
    if (this.buffers.has(key)) return this.buffers.get(key);
    const sr = this.ctx.sampleRate || 48000;
    const dur = LOOP_KEYS.includes(key) ? 4.0 : 1.2;
    const len = Math.floor(sr * dur);
    const buf = this.ctx.createBuffer(2, len, sr);

    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let b0 = 0, b1 = 0, b2 = 0, lp = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        const t = i / sr;
        if (key === 'wind_low') {
          lp += (w - lp) * 0.012;
          data[i] = lp * 3.8;
        } else if (key === 'wind_tear' || key === 'wall_whoosh') {
          b0 = 0.997 * b0 + w * 0.03;
          b1 = 0.96 * b1 + w * 0.14;
          data[i] = (w * 0.35 + b1 - b0) * 0.65;
        } else if (key === 'suit_flutter') {
          const mod = 0.25 + 0.75 * Math.pow(Math.max(0, Math.sin(2 * Math.PI * 31 * t + ch * 1.1)), 2.5);
          b2 = 0.85 * b2 + w * 0.25;
          data[i] = (w - b2) * mod * 0.8;
        } else if (key === 'waterfall') {
          b0 = 0.992 * b0 + w * 0.05;
          data[i] = (b0 * 2.1 + w * 0.22) * 0.7;
        } else if (key === 'canopy_fly') {
          lp += (w - lp) * 0.045;
          data[i] = lp * 1.4 + Math.sin(2 * Math.PI * (880 + ch * 18) * t) * 0.03;
        } else if (key === 'canopy_snatch') {
          const env = Math.exp(-t * 4.2) * (1 - Math.exp(-t * 45));
          lp += (w - lp) * 0.08;
          data[i] = (lp * 2.5 + w * 0.45) * env;
        } else if (key === 'hit_granite' || key === 'hit_scree' || key === 'scrape_suit') {
          const env = Math.exp(-t * (key === 'scrape_suit' ? 5.5 : 10.5));
          lp += (w - lp) * (key === 'hit_granite' ? 0.05 : 0.2);
          data[i] = (lp * 2.2 + w * 0.5) * env;
        } else {
          // rival_pass
          const dt = t - 0.55;
          const env = 1 / (1 + dt * dt * 28);
          lp += (w - lp) * 0.14;
          data[i] = lp * env * 1.8;
        }
      }
      // Equal-power loop seam smoothing for loops
      if (LOOP_KEYS.includes(key)) {
        const xf = Math.floor(sr * 0.25);
        for (let i = 0; i < xf; i++) {
          const a = (i / xf) * Math.PI * 0.5;
          const tailIdx = len - xf + i;
          data[i] = data[i] * Math.sin(a) + data[tailIdx] * Math.cos(a);
        }
      }
    }

    this.buffers.set(key, buf);
    return buf;
  }
}

/**
 * Equal-power dual-voice crossfading looper so loop boundaries remain completely seamless even when playbackRate shifts.
 */
class EqualPowerLoop {
  constructor(ctx, destNode, xfadeSec = 0.35) {
    this.ctx = ctx;
    this.dest = destNode;
    this.xfadeSec = xfadeSec;
    this.buffer = null;
    this.rate = 1.0;
    this.active = false;
    this.voices = [];
    this.nextSwapTime = 0;
    this.voiceIdx = 0;
  }

  setBuffer(buffer) {
    this.buffer = buffer;
    if (this.active) {
      this._crossfadeNow();
    }
  }

  start(buffer) {
    if (buffer) this.buffer = buffer;
    if (!this.buffer || this.active) return;
    this.active = true;
    this._spawnVoice(this.ctx.currentTime, false);
  }

  setRate(rate) {
    const r = clamp(rate, 0.45, 2.2);
    this.rate = r;
    const now = this.ctx.currentTime;
    for (const v of this.voices) {
      try {
        v.src.playbackRate.setTargetAtTime(r, now, 0.04);
      } catch (_) {}
    }
  }

  tick() {
    if (!this.active || !this.buffer) return;
    const now = this.ctx.currentTime;
    if (now >= this.nextSwapTime - 0.12) {
      this._spawnVoice(Math.max(now + 0.01, this.nextSwapTime), true);
    }
  }

  _crossfadeNow() {
    const now = this.ctx.currentTime;
    for (const v of this.voices) {
      try {
        v.gain.gain.cancelScheduledValues(now);
        v.gain.gain.setValueAtTime(v.gain.gain.value, now);
        v.gain.gain.linearRampToValueAtTime(0, now + 0.18);
        v.src.stop(now + 0.22);
      } catch (_) {}
    }
    this.voices = [];
    this._spawnVoice(now + 0.01, true);
  }

  _spawnVoice(startTime, fadeIn) {
    if (!this.buffer) return;
    const src = this.ctx.createBufferSource();
    src.buffer = this.buffer;
    src.playbackRate.value = this.rate;
    const g = this.ctx.createGain();
    const dur = Math.max(0.8, this.buffer.duration / Math.max(0.5, this.rate));
    const xf = Math.min(this.xfadeSec, dur * 0.25);

    if (fadeIn) {
      g.gain.setValueAtTime(0.0001, startTime);
      g.gain.linearRampToValueAtTime(1.0, startTime + xf);
    } else {
      g.gain.setValueAtTime(1.0, startTime);
    }

    const fadeOutStart = startTime + dur - xf;
    g.gain.setValueAtTime(1.0, fadeOutStart);
    g.gain.linearRampToValueAtTime(0.0001, startTime + dur);

    src.connect(g);
    g.connect(this.dest);
    src.start(startTime);
    src.stop(startTime + dur + 0.03);

    const voice = { src, gain: g, endTime: startTime + dur + 0.05 };
    this.voices.push(voice);
    src.onended = () => {
      const idx = this.voices.indexOf(voice);
      if (idx >= 0) this.voices.splice(idx, 1);
      try { src.disconnect(); g.disconnect(); } catch (_) {}
    };
    this.nextSwapTime = fadeOutStart;
  }

  stop() {
    this.active = false;
    const now = this.ctx.currentTime;
    for (const v of this.voices) {
      try { v.src.stop(now + 0.05); } catch (_) {}
    }
    this.voices = [];
  }
}

export class WingSound {
  constructor(options = {}) {
    this.baseUrl = options.baseUrl || 'assets/audio/';
    this.track = options.track || null;
    this.ctx = null;
    this.ready = false;
    this.muted = false;
    this.paused = false;
    this.volume = options.volume ?? 0.88;
    this.buffers = new Map();
    this.fallback = null;
    this.loops = new Map();
    this.nodes = {};
    this._mediaDest = null;
    this._preloadPromise = null;

    // Event edge & psychoacoustic masking state
    this._wasDeployed = false;
    this._lastRivalPassTime = -10;
    this._prevRivalDist = 999;
    this._heavyImpactMaskUntil = 0;
    this._windDuckUntil = 0;
    this._lastImpactTime = -10;
    this._simTime = 0;
  }

  setTrack(track) {
    this.track = track;
  }

  init() {
    if (this.ctx) return this;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return this;

    const ctx = new AudioCtx({ latencyHint: 'interactive' });
    this.ctx = ctx;
    this.fallback = new SynthFallback(ctx);

    // 2-Stage Master Dynamics Bus: masterGain -> glue compressor -> fast brickwall limiter -> speakers & MediaStream
    const masterGain = ctx.createGain();
    masterGain.gain.value = this.muted ? 0 : this.volume;

    const glue = ctx.createDynamicsCompressor();
    glue.threshold.value = -14.0;
    glue.knee.value = 18.0;
    glue.ratio.value = 2.5;
    glue.attack.value = 0.015;
    glue.release.value = 0.18;

    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -1.5;
    limiter.knee.value = 0.0;
    limiter.ratio.value = 20.0;
    limiter.attack.value = 0.002;
    limiter.release.value = 0.05;

    try { this._mediaDest = ctx.createMediaStreamDestination?.() || null; } catch (_) { this._mediaDest = null; }

    masterGain.connect(glue);
    glue.connect(limiter);
    limiter.connect(ctx.destination);
    if (this._mediaDest) limiter.connect(this._mediaDest);

    // Wind sub-bus (subject to canopy snatch & heavy-impact ducking)
    const windBus = ctx.createGain();
    windBus.gain.value = 1.0;
    windBus.connect(masterGain);

    // 1. Low helmet boundary-layer wind
    const windLowFilter = ctx.createBiquadFilter();
    windLowFilter.type = 'lowpass';
    windLowFilter.frequency.value = 180;
    windLowFilter.Q.value = 0.9;
    const windLowGain = ctx.createGain();
    windLowGain.gain.value = 0.0001;
    windLowFilter.connect(windLowGain);
    windLowGain.connect(windBus);

    // 2. High-velocity turbulent shear wind
    const windTearFilter = ctx.createBiquadFilter();
    windTearFilter.type = 'bandpass';
    windTearFilter.frequency.value = 1200;
    windTearFilter.Q.value = 0.65;
    const windTearGain = ctx.createGain();
    windTearGain.gain.value = 0.0001;
    windTearFilter.connect(windTearGain);
    windTearGain.connect(windBus);

    // 3. Ripstop nylon cell membrane flutter
    const flutterFilter = ctx.createBiquadFilter();
    flutterFilter.type = 'bandpass';
    flutterFilter.frequency.value = 1800;
    flutterFilter.Q.value = 0.85;
    const flutterGain = ctx.createGain();
    flutterGain.gain.value = 0.0001;
    flutterFilter.connect(flutterGain);
    flutterGain.connect(windBus);

    // 3b. Sub-bass ram-air membrane flutter under G-load
    const flutterSubFilter = ctx.createBiquadFilter();
    flutterSubFilter.type = 'bandpass';
    flutterSubFilter.frequency.value = 92;
    flutterSubFilter.Q.value = 1.6;
    const flutterSubGain = ctx.createGain();
    flutterSubGain.gain.value = 0.0001;
    flutterSubFilter.connect(flutterSubGain);
    flutterSubGain.connect(windBus);

    // 3c. Low-altitude tree-crown / conifer foliage whoosh shimmer
    const foliageFilter = ctx.createBiquadFilter();
    foliageFilter.type = 'bandpass';
    foliageFilter.frequency.value = 3400;
    foliageFilter.Q.value = 0.72;
    const foliageGain = ctx.createGain();
    foliageGain.gain.value = 0.0001;
    const foliagePanner = ctx.createStereoPanner();
    foliagePanner.pan.value = 0.0;
    foliageFilter.connect(foliageGain);
    foliageGain.connect(foliagePanner);
    foliagePanner.connect(masterGain);

    // 4. Proximity Granite Wall Comb-Filter & Slap-Back Reflection Chain
    //    delay = 2 * wallProx / 343 s -> creates unmistakable physical granite wall acoustic comb-filter!
    const wallInput = ctx.createGain();
    wallInput.gain.value = 1.0;
    const wallWhooshGain = ctx.createGain();
    wallWhooshGain.gain.value = 0.0001;
    const wallWhooshFilter = ctx.createBiquadFilter();
    wallWhooshFilter.type = 'bandpass';
    wallWhooshFilter.frequency.value = 950;
    wallWhooshFilter.Q.value = 0.6;
    const wallDelay = ctx.createDelay(0.25);
    wallDelay.delayTime.value = 0.035;
    const wallFeedback = ctx.createGain();
    wallFeedback.gain.value = 0.0;
    const wallDamp = ctx.createBiquadFilter();
    wallDamp.type = 'lowpass';
    wallDamp.frequency.value = 3400;
    const wallWetGain = ctx.createGain();
    wallWetGain.gain.value = 0.0001;
    const wallPanner = ctx.createStereoPanner();
    wallPanner.pan.value = 0.0;

    // Feed both wall_whoosh layer AND wind shear into the granite early-reflection comb line
    wallWhooshFilter.connect(wallWhooshGain);
    wallWhooshGain.connect(wallInput);
    windTearGain.connect(wallInput);

    wallInput.connect(wallDelay);
    wallDelay.connect(wallDamp);
    wallDamp.connect(wallFeedback);
    wallFeedback.connect(wallDelay);
    wallDamp.connect(wallWetGain);
    wallWetGain.connect(wallPanner);
    wallWhooshGain.connect(wallPanner);
    wallPanner.connect(masterGain);

    // Secondary staggered gorge slap-back reflection (opposite wall bounce)
    const wallDelay2 = ctx.createDelay(0.25);
    wallDelay2.delayTime.value = 0.056;
    const wallDamp2 = ctx.createBiquadFilter();
    wallDamp2.type = 'lowpass';
    wallDamp2.frequency.value = 2200;
    const wallWetGain2 = ctx.createGain();
    wallWetGain2.gain.value = 0.0001;
    const wallPanner2 = ctx.createStereoPanner();
    wallPanner2.pan.value = 0.0;
    wallInput.connect(wallDelay2);
    wallDelay2.connect(wallDamp2);
    wallDamp2.connect(wallWetGain2);
    wallWetGain2.connect(wallPanner2);
    wallPanner2.connect(masterGain);

    // 5. Waterfall 3D Spatial Layer
    const wfFilter = ctx.createBiquadFilter();
    wfFilter.type = 'lowpass';
    wfFilter.frequency.value = 2600;
    const wfGain = ctx.createGain();
    wfGain.gain.value = 0.0001;
    const wfPanner = ctx.createStereoPanner();
    wfFilter.connect(wfGain);
    wfGain.connect(wfPanner);
    wfPanner.connect(masterGain);

    // 6. Canopy Flight Layer
    const canopyGain = ctx.createGain();
    canopyGain.gain.value = 0.0001;
    canopyGain.connect(masterGain);

    this.nodes = {
      masterGain, glue, limiter, windBus,
      windLowFilter, windLowGain,
      windTearFilter, windTearGain,
      flutterFilter, flutterGain, flutterSubFilter, flutterSubGain,
      foliageFilter, foliageGain, foliagePanner,
      wallWhooshFilter, wallWhooshGain, wallDelay, wallFeedback, wallDamp, wallWetGain, wallPanner,
      wallDelay2, wallDamp2, wallWetGain2, wallPanner2,
      wfFilter, wfGain, wfPanner,
      canopyGain
    };

    // Create equal-power loopers backed immediately by procedural SynthFallback until MP3s arrive
    const loopTargets = {
      wind_low: windLowFilter,
      wind_tear: windTearFilter,
      suit_flutter: flutterFilter,
      wall_whoosh: wallWhooshFilter,
      waterfall: wfFilter,
      canopy_fly: canopyGain
    };
    for (const key of LOOP_KEYS) {
      const lp = new EqualPowerLoop(ctx, loopTargets[key], 0.38);
      lp.start(this.buffers.get(key) || this.fallback.getBuffer(key));
      this.loops.set(key, lp);
    }
    // Tap existing wind_tear / suit_flutter buffers into secondary sub-flutter & foliage shimmer layers
    const subLp = new EqualPowerLoop(ctx, flutterSubFilter, 0.38);
    subLp.start(this.buffers.get('suit_flutter') || this.fallback.getBuffer('suit_flutter'));
    this.loops.set('suit_flutter_sub', subLp);
    const folLp = new EqualPowerLoop(ctx, foliageFilter, 0.35);
    folLp.start(this.buffers.get('wind_tear') || this.fallback.getBuffer('wind_tear'));
    this.loops.set('foliage_shimmer', folLp);

    this.ready = true;
    this.preload();
    return this;
  }

  async unlock() {
    if (!this.ctx) this.init();
    if (this.ctx && this.ctx.state === 'suspended') {
      try { await this.ctx.resume(); } catch (_) {}
    }
    return this.ready;
  }

  preload() {
    if (this._preloadPromise || !this.ctx) return this._preloadPromise;
    this._preloadPromise = Promise.all(
      Object.entries(AUDIO_FILES).map(async ([key, filename]) => {
        try {
          const res = await fetch(this.baseUrl + filename);
          if (!res.ok) return;
          const arr = await res.arrayBuffer();
          const decoded = await this.ctx.decodeAudioData(arr);
          this.buffers.set(key, decoded);
          if (this.loops.has(key)) {
            this.loops.get(key).setBuffer(decoded);
          }
          if (key === 'suit_flutter' && this.loops.has('suit_flutter_sub')) {
            this.loops.get('suit_flutter_sub').setBuffer(decoded);
          }
          if (key === 'wind_tear' && this.loops.has('foliage_shimmer')) {
            this.loops.get('foliage_shimmer').setBuffer(decoded);
          }
        } catch (_) {
          // Keep SynthFallback seamlessly active if offline or decode fails
        }
      })
    );
    return this._preloadPromise;
  }

  stream() {
    if (!this.ctx) this.init();
    return this._mediaDest ? this._mediaDest.stream : null;
  }

  setPaused(paused) {
    this.paused = !!paused;
    if (this.ctx && this.nodes.masterGain) {
      const now = this.ctx.currentTime;
      const target = this.muted || this.paused ? 0 : this.volume;
      this.nodes.masterGain.gain.setTargetAtTime(target, now, 0.035);
    }
  }

  setMuted(muted) {
    this.muted = !!muted;
    if (this.ctx && this.nodes.masterGain) {
      const now = this.ctx.currentTime;
      const target = this.muted || this.paused ? 0 : this.volume;
      this.nodes.masterGain.gain.setTargetAtTime(target, now, 0.03);
    }
  }

  toggleMute() {
    this.setMuted(!this.muted);
    return this.muted;
  }

  setVolume(v) {
    this.volume = clamp(v, 0, 1.4);
    if (!this.muted && !this.paused && this.ctx && this.nodes.masterGain) {
      this.nodes.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.04);
    }
  }

  playRingChime(combo = 1, perfect = false) {
    if (!this.ctx || this.ctx.state !== 'running' || this.muted || this.paused) return;
    const now = this.ctx.currentTime;
    const semis = Math.min(12, Math.max(0, (combo | 0) - 1));
    const root = 523.25 * Math.pow(2, semis / 12);
    const ratios = perfect ? [1, 1.25, 1.5, 2] : [1, 1.5];
    ratios.forEach((r, idx) => {
      try {
        const osc = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        osc.type = idx === 0 ? 'triangle' : 'sine';
        const t0 = now + idx * 0.032;
        osc.frequency.setValueAtTime(root * r, t0);
        g.gain.setValueAtTime(0.0001, t0);
        g.gain.linearRampToValueAtTime((perfect ? 0.14 : 0.11) / (1 + idx * 0.35), t0 + 0.014);
        g.gain.exponentialRampToValueAtTime(0.0001, t0 + (perfect ? 0.52 : 0.34));
        osc.connect(g);
        g.connect(this.nodes.masterGain);
        osc.start(t0);
        osc.stop(t0 + 0.58);
      } catch (_) {}
    });
  }

  playThermalCatch() {
    if (!this.ctx || this.ctx.state !== 'running' || this.muted || this.paused) return;
    const now = this.ctx.currentTime;
    try {
      const osc = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(196, now);
      osc.frequency.exponentialRampToValueAtTime(392, now + 0.42);
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(0.10, now + 0.06);
      g.gain.exponentialRampToValueAtTime(0.0001, now + 0.48);
      osc.connect(g);
      g.connect(this.nodes.masterGain);
      osc.start(now);
      osc.stop(now + 0.52);
    } catch (_) {}
  }

  _playOneShot(key, { gain = 0.85, rate = 1.0, pan = 0.0, dest = null } = {}) {
    if (!this.ctx || this.ctx.state !== 'running') return;
    const buf = this.buffers.get(key) || this.fallback.getBuffer(key);
    if (!buf) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = clamp(rate, 0.5, 2.0);
    const g = this.ctx.createGain();
    g.gain.value = clamp(gain, 0.001, 1.5);
    const p = this.ctx.createStereoPanner();
    p.pan.value = clamp(pan, -1, 1);
    src.connect(g);
    g.connect(p);
    p.connect(dest || this.nodes.masterGain);
    src.start();
    src.onended = () => {
      try { src.disconnect(); g.disconnect(); p.disconnect(); } catch (_) {}
    };
  }

  triggerCanopyDeploy() {
    if (!this.ctx || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;
    this._playOneShot('canopy_snatch', { gain: 1.05, rate: 1.0, pan: 0.0 });
    // Canopy opening shock ducking (-10 dB on wind layers for 0.45s, smooth recovery)
    this._windDuckUntil = now + 0.55;
    this.nodes.windBus.gain.cancelScheduledValues(now);
    this.nodes.windBus.gain.setValueAtTime(this.nodes.windBus.gain.value, now);
    this.nodes.windBus.gain.linearRampToValueAtTime(0.32, now + 0.06);
    this.nodes.windBus.gain.exponentialRampToValueAtTime(0.85, now + 0.65);
  }

  /**
   * Trigger crash / scrape audio with psychoacoustic blow masking:
   * Heavy trunk/helmet granite hits mask minor scrapes for 220ms.
   */
  triggerImpact(kind = 'granite', intensity = 0.8, pan = 0.0) {
    if (!this.ctx || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;
    const lvl = clamp(intensity, 0.08, 1.0);

    // Psychoacoustic masking: heavy granite/scree blow suppresses minor scrapes
    if (kind === 'scrape' && now < this._heavyImpactMaskUntil) return;
    if (now - this._lastImpactTime < 0.06 && lvl < 0.65) return;

    const key = kind === 'scree' ? 'hit_scree' : kind === 'scrape' ? 'scrape_suit' : 'hit_granite';
    const pitchJitter = 0.92 + Math.random() * 0.16;
    this._playOneShot(key, { gain: 0.35 + 0.75 * lvl, rate: pitchJitter, pan });
    this._lastImpactTime = now;

    if (kind !== 'scrape' && lvl >= 0.55) {
      this._heavyImpactMaskUntil = now + 0.22;
      this._windDuckUntil = now + 0.38;
      this.nodes.windBus.gain.cancelScheduledValues(now);
      this.nodes.windBus.gain.setValueAtTime(this.nodes.windBus.gain.value, now);
      this.nodes.windBus.gain.linearRampToValueAtTime(0.28, now + 0.03);
      this.nodes.windBus.gain.exponentialRampToValueAtTime(1.0, now + 0.45);
    }
  }

  update(simState, dt = 1 / 60) {
    if (!this.ready || !this.ctx || !simState || this.paused) return;
    this._simTime += dt;
    if (this.ctx.state !== 'running') return;

    const now = this.ctx.currentTime;
    for (const lp of this.loops.values()) lp.tick();

    // Extract flight telemetry defensively (handles both flat and nested simState shapes)
    const airspeed = simState.airspeed ?? simState.airspeedMps ?? simState.speed ?? 48.0;
    const aoa = simState.aoa ?? simState.aoaRad ?? 0.12;
    const gLoad = simState.gLoad ?? 1.0;
    const inflation = simState.membraneInflation ?? simState.inflation ?? 0.85;
    const wallProx = simState.wallProx ?? simState.wallProxMeters ?? 40.0;
    const canopyFrac = simState.canopyDeployFrac ?? simState.canopyDeploy ?? (simState.deployed ? 1.0 : 0.0);
    const crashed = !!(simState.crashed || simState.isCrashed);

    // 1. Canopy deployment shock edge detection
    const deployedNow = canopyFrac > 0.06;
    if (deployedNow && !this._wasDeployed) {
      this.triggerCanopyDeploy();
    }
    this._wasDeployed = deployedNow;

    // Handle impact event emitted by FlightSim if present
    if (simState.impactEvent && simState.impactEvent.intensity > 0.05) {
      const ev = simState.impactEvent;
      this.triggerImpact(ev.kind || 'granite', ev.intensity, ev.pan || 0);
    }

    // 2. Dual-layer airspeed wind (v^2 sub-bass rumble + v^3 high-velocity shear + thermal updraft lift)
    const thermalRush = simState.thermal ? clamp(((simState.thermalBoost || 0) * 0.14) + Math.max(0, (simState.verticalSpeed || 0) - 4) * 0.008, 0, 0.22) : 0;
    const vNorm = clamp(airspeed / 62.0 + thermalRush, 0.0, 1.62); // 62 m/s ~= 223 km/h
    const canopyAtten = 1.0 - 0.72 * clamp(canopyFrac, 0, 1);
    const crashAtten = crashed ? 0.18 : 1.0;

    const lowGain = clamp(0.04 + 0.62 * (vNorm * vNorm) * canopyAtten * crashAtten, 0.0001, 0.95);
    const tearGain = clamp(0.015 + 0.74 * (vNorm * vNorm * vNorm) * canopyAtten * crashAtten, 0.0001, 1.05);

    const aoaAbs = Math.abs(aoa);
    this.nodes.windLowGain.gain.setTargetAtTime(lowGain, now, 0.05);
    this.nodes.windLowFilter.frequency.setTargetAtTime(110 + 185 * vNorm + 60 * aoaAbs, now, 0.06);
    this.loops.get('wind_low').setRate(0.78 + 0.42 * vNorm);

    this.nodes.windTearGain.gain.setTargetAtTime(tearGain, now, 0.045);
    this.nodes.windTearFilter.frequency.setTargetAtTime(680 + 2100 * vNorm + 950 * aoaAbs, now, 0.05);
    this.loops.get('wind_tear').setRate(0.82 + 0.48 * vNorm);

    // 3. Ripstop nylon membrane flutter (aoa + gLoad + stall buffet tremor)
    const stallBuffet = smoothstep(0.28, 0.56, aoaAbs);
    const gStress = clamp((Math.abs(gLoad) - 1.0) * 0.52, 0, 1.4);
    const flutGain = clamp(
      (0.03 + 0.34 * vNorm * vNorm * (0.35 + 0.65 * inflation) + 0.42 * stallBuffet + 0.28 * gStress)
      * canopyAtten * crashAtten,
      0.0001,
      0.92
    );
    this.nodes.flutterGain.gain.setTargetAtTime(flutGain, now, 0.04);
    this.nodes.flutterFilter.frequency.setTargetAtTime(1250 + 1650 * vNorm + 900 * stallBuffet, now, 0.05);
    this.loops.get('suit_flutter').setRate(0.85 + 0.45 * vNorm + 0.30 * stallBuffet);

    // Deeper sub-bass ram-air membrane pulse under G-load
    const gSub = smoothstep(1.15, 3.0, Math.abs(gLoad));
    const subGain = clamp((0.02 + 0.42 * gSub + 0.22 * stallBuffet) * vNorm * canopyAtten * crashAtten, 0.0001, 0.72);
    this.nodes.flutterSubGain.gain.setTargetAtTime(subGain, now, 0.045);
    this.nodes.flutterSubFilter.frequency.setTargetAtTime(68 + 62 * gSub + 34 * vNorm, now, 0.05);
    this.loops.get('suit_flutter_sub')?.setRate(0.62 + 0.26 * vNorm + 0.18 * gSub);

    // 4. Proximity Granite Wall Comb-Filter & Dual-Tap Gorge Slap-Back (1.5m..14m)
    const prox = smoothstep(14.0, 1.5, wallProx) * crashAtten;
    const roundTripDelay = clamp((2.0 * Math.max(0.45, wallProx)) / SOUND_SPEED, 0.0026, 0.088);
    const wallSide = simState.wallSide ?? (simState.u !== undefined ? Math.sign(simState.u) : 0);
    const wallPan = clamp(wallSide * (0.35 + 0.58 * prox), -0.95, 0.95);

    this.nodes.wallDelay.delayTime.setTargetAtTime(roundTripDelay, now, 0.025);
    this.nodes.wallFeedback.gain.setTargetAtTime(prox * 0.48, now, 0.035);
    this.nodes.wallWetGain.gain.setTargetAtTime(Math.max(0.0001, prox * 0.70 * (0.4 + 0.6 * vNorm)), now, 0.03);
    this.nodes.wallWhooshGain.gain.setTargetAtTime(Math.max(0.0001, prox * prox * 0.85 * clamp(vNorm, 0.2, 1.4)), now, 0.03);
    this.nodes.wallWhooshFilter.frequency.setTargetAtTime(520 + 2600 * prox + 900 * vNorm, now, 0.035);
    this.nodes.wallPanner.pan.setTargetAtTime(wallPan, now, 0.04);
    this.loops.get('wall_whoosh').setRate(0.90 + 0.45 * vNorm + 0.25 * prox);

    // Secondary staggered opposite-wall slapback reflection
    this.nodes.wallDelay2.delayTime.setTargetAtTime(clamp(roundTripDelay * 1.62 + 0.008, 0.008, 0.145), now, 0.03);
    this.nodes.wallWetGain2.gain.setTargetAtTime(Math.max(0.0001, prox * 0.36 * (0.35 + 0.65 * vNorm)), now, 0.04);
    this.nodes.wallPanner2.pan.setTargetAtTime(-wallPan * 0.55, now, 0.05);

    // 4b. Tree-crown / foliage whoosh shimmer on low-altitude proximity (< 24m AGL or tight wall ledge)
    const pNow = simState.pos || simState.position;
    let agl = Number.isFinite(simState.agl) ? simState.agl : wallProx;
    if (pNow && this.track?.rawTerrainZ) {
      const gz = this.track.rawTerrainZ(pNow[0], pNow[1]).z;
      if (Number.isFinite(gz)) agl = Math.min(agl, Math.max(0, pNow[2] - gz));
    }
    const folProx = smoothstep(24.0, 2.5, agl) * crashAtten;
    const folShimmer = 0.72 + 0.28 * Math.sin(this._simTime * 19.3) * Math.sin(this._simTime * 7.1 + 1.4);
    const folGain = clamp(folProx * folProx * 0.42 * vNorm * folShimmer * canopyAtten, 0.0001, 0.52);
    this.nodes.foliageGain.gain.setTargetAtTime(folGain, now, 0.03);
    this.nodes.foliageFilter.frequency.setTargetAtTime(2600 + 2200 * folProx + 800 * vNorm, now, 0.04);
    this.nodes.foliagePanner.pan.setTargetAtTime(clamp(wallSide * 0.32 * folProx, -0.7, 0.7), now, 0.04);
    this.loops.get('foliage_shimmer')?.setRate(1.18 + 0.55 * vNorm + 0.22 * folProx);

    // 5. Canopy flight loop crossfade
    const canVol = clamp(smoothstep(0.18, 0.85, canopyFrac) * (0.45 + 0.35 * clamp(airspeed / 18, 0, 1.2)), 0.0001, 0.72);
    this.nodes.canopyGain.gain.setTargetAtTime(canVol, now, 0.12);

    // 6. Waterfall 3D Spatial Pass-By
    const pos = simState.pos || simState.position;
    if (pos && this.track && Array.isArray(this.track.waterfalls)) {
      let bestGain = 0.0001;
      let bestPan = 0.0;
      let bestDist = 9999;
      const ps = simState.s ?? pos[1];
      const pu = simState.u ?? 0;
      for (const wf of this.track.waterfalls) {
        const ds = ps - wf.s;
        const du = pu - wf.uOffset;
        const dz = (pos[2] ?? 600) - 0.5 * (wf.zTop + wf.zBot);
        const dist = Math.hypot(ds, du, dz * 0.45);
        if (dist < bestDist) {
          bestDist = dist;
          bestGain = clamp(Math.pow(1.0 / (1.0 + dist / 46.0), 1.85) * 0.92, 0.0001, 0.92);
          bestPan = clamp(-du / (dist + 18.0), -0.92, 0.92);
        }
      }
      this.nodes.wfGain.gain.setTargetAtTime(bestGain, now, 0.06);
      this.nodes.wfPanner.pan.setTargetAtTime(bestPan, now, 0.06);
      this.nodes.wfFilter.frequency.setTargetAtTime(clamp(6800 / (1.0 + bestDist / 85.0), 420, 6800), now, 0.08);
    }

    // 7. Rival Soren Acoustic Doppler Pass-By: f_obs / f_src = 343 / (343 - v_rel)
    const rPos = simState.rivalPos || (simState.rival && simState.rival.pos);
    if (pos && rPos) {
      const dx = rPos[0] - pos[0];
      const dy = rPos[1] - pos[1];
      const dz = rPos[2] - pos[2];
      const dist = Math.hypot(dx, dy, dz);
      const vRel = clamp((this._prevRivalDist - dist) / Math.max(dt, 1e-3), -120, 120);
      this._prevRivalDist = dist;

      if (dist < 34.0 && now - this._lastRivalPassTime > 4.5 && Math.abs(vRel) > 4.0) {
        this._lastRivalPassTime = now;
        const doppler = clamp(SOUND_SPEED / (SOUND_SPEED - vRel), 0.72, 1.42);
        const pan = clamp(dx / (dist + 6.0), -0.9, 0.9);
        const vol = clamp(1.0 - dist / 42.0, 0.25, 0.95);
        this._playOneShot('rival_pass', { gain: vol, rate: doppler, pan });
      }
    }

    // Ensure windBus smoothly returns to 1.0 after ducking windows expire
    if (now > this._windDuckUntil + 0.2) {
      this.nodes.windBus.gain.setTargetAtTime(1.0, now, 0.15);
    }
  }

  dispose() {
    for (const lp of this.loops.values()) lp.stop();
    this.loops.clear();
    if (this.ctx) {
      try { this.ctx.close(); } catch (_) {}
      this.ctx = null;
    }
    this.ready = false;
  }
}

export default WingSound;
