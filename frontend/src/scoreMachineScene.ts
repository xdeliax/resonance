import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { MusicChoreography } from './musicMapping';
import { sectionAt, signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

const TRACE_LEN = 140;
const MATRIX_COLS = 22;
const MATRIX_ROWS = 11;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

function formatScoreTime(seconds: number): string {
  const s = Math.max(0, seconds);
  const mins = Math.floor(s / 60);
  const secs = Math.floor(s % 60);
  const cs = Math.floor((s * 100) % 100);
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}.${cs.toString().padStart(2, '0')}`;
}

/**
 * Mode 4: Kinetic Score Machine — editorial graphic score, shutters, spectral barcode, and kinetic dot-matrix.
 */
export class ScoreMachineArtwork {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private audioSource?: AudioSource;
  private signature: SongSignature = signatureFromAnalysis(null);
  private music = new MusicChoreography();
  private settings: ArtworkSettings;

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private paused = false;
  private disposed = false;

  private inverted = false;
  private invertCooldown = 0;
  private lastSectionStart = -1;
  private shutter = 0;
  private shockwave = 0;
  private shockCenter = { x: 0.5, y: 0.5 };
  private energy = 0;
  private brightness = 0.25;
  private lastOnset = 0;
  private lastBeat = 0;
  private lastDownbeat = 0;
  private beatCount = 0;

  private bands = new Float32Array(6);
  private rmsTrace = new Float32Array(TRACE_LEN);
  private onsetTrace = new Float32Array(TRACE_LEN);
  private traceCursor = 0;
  private traceAccum = 0;

  private pointer = { x: 0.5, y: 0.5, active: false };
  private accentHex = '#e0341b';
  private cyanHex = '#0c8b9e';

  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(private host: HTMLElement, profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    if (profile.palette[3]) this.accentHex = profile.palette[3];
    if (profile.palette[1]) this.cyanHex = profile.palette[1];

    this.canvas = document.createElement('canvas');
    this.canvas.style.cssText = 'width:100%;height:100%;display:block';
    this.canvas.setAttribute(
      'aria-label',
      'Kinetic Score Machine: brutalist graphic score, spectral barcode, shutters, and interference matrix',
    );
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas could not be initialized.');
    this.ctx = ctx;

    host.appendChild(this.canvas);
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerleave', this.onPointerLeave);
    this.observer = new ResizeObserver(this.onResize);
    this.observer.observe(host);
    this.resize();
  }

  private onPointerMove = (e: PointerEvent) => {
    const r = this.canvas.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    this.pointer.x = clamp((e.clientX - r.left) / r.width);
    this.pointer.y = clamp((e.clientY - r.top) / r.height);
    this.pointer.active = true;
  };

  private onPointerLeave = () => {
    this.pointer.active = false;
  };

  setAudioSource(source?: AudioSource) {
    this.audioSource = source;
  }

  setAnalysis(analysis: AudioAnalysis | null) {
    this.signature = signatureFromAnalysis(analysis);
    this.lastSectionStart = -1;
    this.beatCount = 0;
    this.inverted = false;
  }

  setSettings(settings: ArtworkSettings) {
    this.settings = { ...settings };
  }

  setPaused(paused: boolean) {
    this.paused = paused;
  }

  private canvasSize() {
    return Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
  }

  private resize = () => {
    const size = this.canvasSize();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(size * dpr);
    this.canvas.height = Math.round(size * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw(null, false);
  };

  async load() {
    this.previousNow = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  private frame = (now: number) => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.frame);
    const dt = Math.max(0, Math.min((now - (this.previousNow || now)) / 1000, 0.05));
    this.previousNow = now;

    const features = this.audioSource?.sample() ?? null;
    if (this.paused) return;

    this.elapsed += dt;
    const playing = Boolean(this.audioSource?.isPlaying && features);
    const influence = this.settings.audioInfluence;
    const music = features
      ? this.music.update(features, dt, playing, influence)
      : { bassForce: 0, beatCycle: 0, beatAccent: 0, downbeatAccent: 0, fineActivity: 0, intensity: 0 };

    const section = playing && features ? sectionAt(this.signature, features.playbackTime) : null;
    const targetEnergy = playing && features ? clamp(features.rms * 1.15 * Math.min(1.3, influence)) : 0.08;
    const targetBright = playing && features ? clamp(features.brightness) : 0.28;
    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 4.5));
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 6.0));

    for (let i = 0; i < 6; i += 1) {
      const target = playing && features
        ? clamp((features.spectralBands[i] ?? 0) * Math.min(1.4, influence))
        : 0.14 + 0.09 * Math.sin(this.elapsed * 1.4 + i * 0.9);
      this.bands[i] += (target - this.bands[i]) * (1 - Math.exp(-dt * 14));
    }

    this.invertCooldown = Math.max(0, this.invertCooldown - dt);
    this.shutter *= Math.exp(-dt * 7.5);
    this.shockwave *= Math.exp(-dt * 4.2);

    if (playing && features && influence > 0.001) {
      const onsetRising = Math.max(0, features.onsetStrength - this.lastOnset);
      this.lastOnset = features.onsetStrength;
      if (onsetRising > 0.055) {
        this.shockwave = clamp(0.45 + onsetRising * 3.2);
        this.shockCenter = {
          x: clamp(0.15 + features.brightness * 0.7),
          y: clamp(0.25 + (1 - features.bass) * 0.5),
        };
      }
      if (features.beatPulse > 0.72 && this.lastBeat <= 0.72) {
        this.beatCount += 1;
        this.shutter = Math.max(this.shutter, 0.48 * Math.min(1.2, influence));
      }
      if (features.downbeatPulse > 0.72 && this.lastDownbeat <= 0.72) {
        this.shutter = 1.0 * Math.min(1.2, influence);
        if (this.energy > 0.58 && this.invertCooldown <= 0) {
          this.inverted = !this.inverted;
          this.invertCooldown = 3.2;
        }
      }
      this.lastBeat = features.beatPulse;
      this.lastDownbeat = features.downbeatPulse;

      if (section && section.start !== this.lastSectionStart) {
        if (this.lastSectionStart >= 0 && section.change > 0.25 && this.invertCooldown <= 0) {
          this.inverted = !this.inverted;
          this.invertCooldown = 3.2;
        }
        this.lastSectionStart = section.start;
      }
    } else {
      this.lastOnset = 0;
      this.lastBeat = 0;
      this.lastDownbeat = 0;
      this.inverted = false;
    }

    // Record continuous scrolling trace at 30 Hz.
    this.traceAccum += dt;
    while (this.traceAccum >= 1 / 30) {
      this.traceAccum -= 1 / 30;
      this.traceCursor = (this.traceCursor + 1) % TRACE_LEN;
      this.rmsTrace[this.traceCursor] = playing && features ? features.rms : 0.1 + 0.06 * Math.sin(this.elapsed * 1.9);
      this.onsetTrace[this.traceCursor] = playing && features
        ? Math.max(features.onsetStrength, music.beatAccent * 0.8)
        : 0.05;
    }

    this.draw(features, playing);
  };

  private draw(features: AudioFeatures | null, playing: boolean) {
    const size = this.canvasSize();
    const ctx = this.ctx;
    const pad = Math.round(size * 0.055);
    const inner = size - pad * 2;

    const bg = this.inverted ? '#0b0d10' : '#f3efe6';
    const fg = this.inverted ? '#f3efe6' : '#0c0e11';
    const muted = this.inverted ? 'rgba(243,239,230,0.34)' : 'rgba(12,14,17,0.30)';
    const hairline = this.inverted ? 'rgba(243,239,230,0.16)' : 'rgba(12,14,17,0.14)';
    const signal = this.inverted ? '#ff3b1f' : this.accentHex;
    const cyan = this.inverted ? '#23c2d8' : this.cyanHex;

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, size, size);

    // 1. Brutalist shutter bars slamming from left/right margins on beats/downbeats.
    if (this.shutter > 0.02) {
      const shutterW = inner * (0.04 + 0.14 * this.shutter * clamp(this.settings.flowStrength, 0.3, 1.5));
      ctx.fillStyle = fg;
      ctx.fillRect(pad, pad, shutterW, size * 0.014);
      ctx.fillRect(size - pad - shutterW, size - pad - size * 0.014, shutterW, size * 0.014);
      ctx.fillStyle = signal;
      ctx.fillRect(pad, pad + size * 0.022, shutterW * 0.55, 2);
    }

    // 2. Outer architectural registration frame & corner crosshairs.
    ctx.strokeStyle = hairline;
    ctx.lineWidth = 1;
    ctx.strokeRect(pad + 0.5, pad + 0.5, inner - 1, inner - 1);

    const mark = 7;
    ctx.strokeStyle = fg;
    for (const [cx, cy] of [
      [pad, pad],
      [size - pad, pad],
      [pad, size - pad],
      [size - pad, size - pad],
    ]) {
      ctx.beginPath();
      ctx.moveTo(cx - mark, cy);
      ctx.lineTo(cx + mark, cy);
      ctx.moveTo(cx, cy - mark);
      ctx.lineTo(cx, cy + mark);
      ctx.stroke();
    }

    // 3. Top telemetry header.
    const songTime = playing && features ? features.playbackTime : this.elapsed;
    const section = playing && features ? sectionAt(this.signature, features.playbackTime) : null;
    ctx.fillStyle = fg;
    ctx.font = `600 ${Math.max(9, Math.round(size * 0.016))}px "SFMono-Regular", Consolas, monospace`;
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText(
      `SCORE-04 // ${playing ? 'LIVE' : 'STANDBY'} · MOTIF ${section ? section.motif : 0}`,
      pad + 10,
      pad + 10,
    );
    ctx.textAlign = 'right';
    ctx.fillText(
      `T ${formatScoreTime(songTime)} · BEAT ${this.beatCount.toString().padStart(3, '0')}`,
      size - pad - 10,
      pad + 10,
    );

    // 4. Upper lane: Scrolling seismograph & onset needle trace.
    const traceTop = pad + inner * 0.09;
    const traceH = inner * 0.14;
    ctx.strokeStyle = hairline;
    ctx.beginPath();
    ctx.moveTo(pad, traceTop);
    ctx.lineTo(size - pad, traceTop);
    ctx.moveTo(pad, traceTop + traceH);
    ctx.lineTo(size - pad, traceTop + traceH);
    ctx.stroke();

    ctx.strokeStyle = fg;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let i = 0; i < TRACE_LEN; i += 1) {
      const idx = (this.traceCursor + 1 + i) % TRACE_LEN;
      const x = pad + (i / (TRACE_LEN - 1)) * inner;
      const y = traceTop + traceH * (0.85 - this.rmsTrace[idx] * 0.72);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Signal vermilion onset impulses along the seismograph baseline.
    ctx.strokeStyle = signal;
    ctx.lineWidth = 1.25;
    for (let i = 0; i < TRACE_LEN; i += 2) {
      const idx = (this.traceCursor + 1 + i) % TRACE_LEN;
      const onset = this.onsetTrace[idx];
      if (onset < 0.24) continue;
      const x = pad + (i / (TRACE_LEN - 1)) * inner;
      const h = onset * traceH * 0.75;
      ctx.beginPath();
      ctx.moveTo(x, traceTop + traceH);
      ctx.lineTo(x, traceTop + traceH - h);
      ctx.stroke();
    }

    // 5. Center stage: Precision Kinetic Interference Dot-Matrix.
    const matTop = traceTop + traceH + inner * 0.04;
    const matH = inner * 0.49;
    const cellW = inner / MATRIX_COLS;
    const cellH = matH / MATRIX_ROWS;
    const beatPhase = playing && features ? features.beatPhase : (this.elapsed * 0.8) % 1;
    const thickness = clamp(this.settings.ribbonThickness, 0.45, 2.5);

    for (let r = 0; r < MATRIX_ROWS; r += 1) {
      const ny = (r + 0.5) / MATRIX_ROWS;
      for (let c = 0; c < MATRIX_COLS; c += 1) {
        const nx = (c + 0.5) / MATRIX_COLS;
        const cx = pad + nx * inner;
        const cy = matTop + ny * matH;

        const bandIdx = Math.min(5, Math.floor(nx * 6));
        const bandVal = this.bands[bandIdx];
        const wave = 0.5 + 0.5 * Math.sin(nx * 9.0 + ny * 5.0 - beatPhase * Math.PI * 2 + this.elapsed * 1.3);

        // Radial shockwave from latest attack.
        const dist = Math.hypot(nx - this.shockCenter.x, ny - this.shockCenter.y);
        const ring = Math.exp(-Math.pow((dist - (1 - this.shockwave) * 0.75) * 7.5, 2)) * this.shockwave;

        // Pointer probe ripple.
        let ptrBoost = 0;
        if (this.pointer.active) {
          const pd = Math.hypot(cx / size - this.pointer.x, cy / size - this.pointer.y);
          ptrBoost = Math.exp(-pd * pd / 0.015) * this.settings.mouseForce * 1.8;
        }

        const amp = clamp(bandVal * 0.55 + wave * 0.25 + ring * 0.85 + this.energy * 0.25 + ptrBoost);
        const maxR = Math.min(cellW, cellH) * 0.42 * thickness;

        if (amp > 0.64) {
          // Bold filled disc on high energy / shockwave crests.
          ctx.fillStyle = ring > 0.35 ? signal : amp > 0.82 ? fg : cyan;
          ctx.beginPath();
          ctx.arc(cx, cy, maxR * amp, 0, Math.PI * 2);
          ctx.fill();
        } else if (amp > 0.32) {
          // Crisp outlined precision ring.
          ctx.strokeStyle = fg;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(cx, cy, Math.max(1.5, maxR * amp * 0.88), 0, Math.PI * 2);
          ctx.stroke();
        } else {
          // Quiet clinical hairline crosshair tick.
          ctx.strokeStyle = muted;
          ctx.lineWidth = 0.85;
          const tick = 2.4;
          ctx.beginPath();
          ctx.moveTo(cx - tick, cy);
          ctx.lineTo(cx + tick, cy);
          ctx.moveTo(cx, cy - tick);
          ctx.lineTo(cx, cy + tick);
          ctx.stroke();
        }
      }
    }

    // 6. Lower lane: 64-Channel Spectral Barcode + Active Resonance Peak Needles.
    const barTop = matTop + matH + inner * 0.04;
    const barH = inner * 0.17;
    ctx.strokeStyle = hairline;
    ctx.beginPath();
    ctx.moveTo(pad, barTop);
    ctx.lineTo(size - pad, barTop);
    ctx.stroke();

    const slits = 64;
    const slitStep = inner / slits;
    for (let i = 0; i < slits; i += 1) {
      const u = i / (slits - 1);
      const bPos = u * 5;
      const b0 = Math.floor(bPos);
      const b1 = Math.min(5, b0 + 1);
      const val = this.bands[b0] * (1 - (bPos - b0)) + this.bands[b1] * (bPos - b0);
      const jitter = 0.08 * Math.sin(i * 1.9 + this.elapsed * 8.0) * (0.2 + this.brightness);
      const h = clamp(val + jitter) * barH * 0.86;
      const x = pad + i * slitStep + slitStep * 0.25;
      ctx.fillStyle = val > 0.68 ? signal : fg;
      ctx.fillRect(x, barTop + barH - h, Math.max(1.2, slitStep * 0.45), h);
    }

    // Annotate top 3 spectral peak frequencies directly on the barcode.
    const peaks = (playing && features ? features.spectralPeaks : []).slice(0, 3);
    ctx.font = `500 ${Math.max(8, Math.round(size * 0.013))}px "SFMono-Regular", Consolas, monospace`;
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    peaks.forEach((p, idx) => {
      const normX = clamp((Math.log2(p.hz) - Math.log2(65)) / (Math.log2(1900) - Math.log2(65)));
      const px = pad + normX * inner;
      ctx.strokeStyle = signal;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, barTop);
      ctx.lineTo(px, barTop + barH);
      ctx.stroke();
      ctx.fillStyle = signal;
      ctx.fillText(`${Math.round(p.hz)}HZ`, clamp(px + 3, pad + 4, size - pad - 42), barTop + 3 + idx * 11);
    });

    // 7. Bottom phase progress & pointer coordinate probe.
    const footY = size - pad - 14;
    ctx.fillStyle = muted;
    ctx.font = `500 ${Math.max(8, Math.round(size * 0.013))}px "SFMono-Regular", Consolas, monospace`;
    ctx.textBaseline = 'bottom';
    ctx.textAlign = 'left';
    ctx.fillText(
      `RMS ${this.energy.toFixed(2)}  BRI ${this.brightness.toFixed(2)}  PHASE ${beatPhase.toFixed(2)}`,
      pad + 10,
      footY,
    );
    ctx.textAlign = 'right';
    ctx.fillText(
      this.pointer.active ? `PROBE ${this.pointer.x.toFixed(2)},${this.pointer.y.toFixed(2)}` : 'PHASE LOCKED',
      size - pad - 10,
      footY,
    );

    if (this.pointer.active) {
      const px = pad + this.pointer.x * inner;
      const py = pad + this.pointer.y * inner;
      ctx.strokeStyle = signal;
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      ctx.moveTo(px, pad);
      ctx.lineTo(px, size - pad);
      ctx.moveTo(pad, py);
      ctx.lineTo(size - pad, py);
      ctx.stroke();
    }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.canvas.removeEventListener('pointerleave', this.onPointerLeave);
    this.canvas.remove();
  }
}
