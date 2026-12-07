import type { AudioAnalysis } from './analysis';
import type { ArtworkSettings } from './artwork';
import type { AudioFeatures } from './audio';
import type { CoverVisualProfile } from './coverProfile';
import { chooseMaterialPalette, type MaterialPalette } from './materialPalette';
import type { SpectralPeak } from './modalSurface';
import { MusicChoreography } from './musicMapping';
import { PhysicalPlateField, type PlateParameters } from './physicalPlateModel';
import { rememberedPeaks, signatureFromAnalysis, type SongSignature } from './songSignature';
import { buildVisualScore, type VisualScore } from './visualScore';

type AudioFeatureSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

type InkContour = {
  points: { x: number; y: number }[];
  progress: number;
  alpha: number;
  width: number;
  color: string;
};

const GRAIN_COUNT = 4500;
const DEFAULT_SETTINGS: ArtworkSettings = {
  movement: 1.25,
  speed: 1,
  particleSize: 2,
  mouseForce: 0.2,
  flowStrength: 0.8,
  persistence: 0.94,
  ribbonThickness: 1,
  audioInfluence: 1.2,
};

const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));

export class CollageStudyArtwork {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private underpainting: HTMLCanvasElement;
  private paintCtx: CanvasRenderingContext2D;
  private plate = new PhysicalPlateField(72);
  private palette: MaterialPalette;
  private raf = 0;
  private previousTime = 0;
  private elapsed = 0;
  private accumulator = 0;
  private paused = false;
  private disposed = false;
  private settings: ArtworkSettings;
  private audioSource?: AudioFeatureSource;
  private music = new MusicChoreography();
  private signature: SongSignature = signatureFromAnalysis(null);
  private visualScore: VisualScore | null = null;

  // Chladni sand / pigment grains migrating along nodal lines
  private grainX = new Float32Array(GRAIN_COUNT);
  private grainY = new Float32Array(GRAIN_COUNT);
  private grainVx = new Float32Array(GRAIN_COUNT);
  private grainVy = new Float32Array(GRAIN_COUNT);
  private grainColorIdx = new Uint8Array(GRAIN_COUNT);
  private grainSize = new Float32Array(GRAIN_COUNT);

  private contours: InkContour[] = [];
  private lastBeatAccent = 0;
  private lastDownbeatAccent = 0;
  private lastCueTime = -1;
  private scatter = 0;
  private sunBleedAlpha = 0;
  private courseAngle = -0.3;
  private resizeObserver: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(
    private host: HTMLElement,
    private profile: CoverVisualProfile,
    settings = DEFAULT_SETTINGS,
  ) {
    this.settings = { ...settings };
    this.palette = chooseMaterialPalette(profile);

    this.canvas = document.createElement('canvas');
    this.canvas.style.cssText = 'width:100%;height:100%;display:block;';
    this.canvas.setAttribute('aria-label', 'Hybrid Resonance Plate and Live Painting');
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas could not be initialized.');
    this.ctx = ctx;

    this.underpainting = document.createElement('canvas');
    const pCtx = this.underpainting.getContext('2d');
    if (!pCtx) throw new Error('Offscreen underpainting failed.');
    this.paintCtx = pCtx;

    // Seed initial Chladni vibration & grains
    this.plate.step([{ hz: 108, energy: 0.55 }], 1.5, 0.9);
    for (let i = 0; i < GRAIN_COUNT; i++) {
      this.grainX[i] = Math.random();
      this.grainY[i] = Math.random();
      this.grainColorIdx[i] = i % 5;
      this.grainSize[i] = 1.0 + Math.random() * 1.9;
    }

    this.host.appendChild(this.canvas);
    window.addEventListener('resize', this.onResize);
    this.resizeObserver = new ResizeObserver(this.onResize);
    this.resizeObserver.observe(host);
    this.resize();
  }

  async load() {
    this.seedInitialContours();
    this.previousTime = performance.now();
    this.raf = requestAnimationFrame(this.animate);
  }

  // Kept as no-op so App.tsx compiles cleanly without needing photo state
  setPhotos(_images: HTMLImageElement[]) {}

  setPlateParameters(parameters: PlateParameters) {
    this.plate.setParameters(parameters);
  }

  setAudioSource(source?: AudioFeatureSource) {
    this.audioSource = source;
  }

  setAnalysis(analysis: AudioAnalysis | null) {
    this.signature = signatureFromAnalysis(analysis);
    this.visualScore = analysis ? buildVisualScore(analysis, this.profile) : null;
    this.lastCueTime = -1;
    this.scatter = 0;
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

  private resize() {
    const size = this.canvasSize();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(size * dpr);
    this.canvas.height = Math.round(size * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (this.underpainting.width !== this.canvas.width) {
      this.underpainting.width = this.canvas.width;
      this.underpainting.height = this.canvas.height;
      this.paintCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.paintCtx.fillStyle = this.palette.light;
      this.paintCtx.fillRect(0, 0, size, size);
    }
  }

  private seedInitialContours() {
    const size = this.canvasSize();
    for (let i = 0; i < 4; i++) {
      this.spawnModalInkContour(size, 0.45);
    }
  }

  /** Traces an ink contour guided directly by the acoustic plate's nodal valleys */
  private spawnModalInkContour(size: number, intensity: number) {
    const pts: { x: number; y: number }[] = [];
    let u = 0.15 + Math.random() * 0.7;
    let v = 0.15 + Math.random() * 0.7;
    const fieldSize = this.plate.size;
    const steps = 16;

    for (let i = 0; i < steps; i++) {
      pts.push({ x: u * size, y: v * size });
      const ix = clamp(Math.floor(u * fieldSize), 1, fieldSize - 2);
      const iy = clamp(Math.floor(v * fieldSize), 1, fieldSize - 2);
      const idx = iy * fieldSize + ix;

      // Follow tangent along the acoustic contour (perpendicular to vibration gradient)
      const gx = this.plate.gradientX[idx];
      const gy = this.plate.gradientY[idx];
      const mag = Math.hypot(gx, gy) + 0.001;
      const tx = -gy / mag;
      const ty = gx / mag;

      u = clamp(u + (tx * 0.032 + Math.cos(this.courseAngle) * 0.012), 0.04, 0.96);
      v = clamp(v + (ty * 0.032 + Math.sin(this.courseAngle) * 0.012), 0.04, 0.96);
    }

    this.contours.push({
      points: pts,
      progress: 0.05,
      alpha: 0.55 + intensity * 0.35,
      width: 1.1 + intensity * 1.5,
      color: Math.random() < 0.74 ? this.palette.ground : this.palette.accent,
    });
    if (this.contours.length > 18) this.contours.shift();
  }

  /** Paints soft modal washes & flowing cover-art waves onto the persistent underpainting */
  private paintResonantUnderpainting(
    size: number,
    dt: number,
    music: ReturnType<MusicChoreography['update']>,
    swirl: number,
    isLift: boolean,
  ) {
    const pCtx = this.paintCtx;

    // Gentle warm ground fade so older washes soften into memory
    pCtx.save();
    pCtx.globalAlpha = Math.min(0.055, dt * (0.11 + (1 - this.settings.persistence) * 1.1));
    pCtx.fillStyle = this.palette.light;
    pCtx.fillRect(0, 0, size, size);
    pCtx.restore();

    // 1. Paint soft glowing pools at vibrating antinodes of the physical plate
    const fSize = this.plate.size;
    const step = 6;
    const cellW = (size / fSize) * step;
    for (let y = 2; y < fSize - 2; y += step) {
      for (let x = 2; x < fSize - 2; x += step) {
        const vib = this.plate.intensity[y * fSize + x];
        if (vib < 0.32) continue;
        const cx = ((x + 0.5) / fSize) * size;
        const cy = ((y + 0.5) / fSize) * size;
        const color = vib > 0.68 ? this.palette.primary : vib > 0.5 ? this.palette.accent : this.palette.secondary;
        pCtx.save();
        pCtx.globalAlpha = (vib - 0.3) * (isLift ? 0.09 : 0.055);
        pCtx.fillStyle = color;
        pCtx.beginPath();
        pCtx.arc(cx, cy, cellW * (0.7 + vib * 0.6), 0, Math.PI * 2);
        pCtx.fill();
        pCtx.restore();
      }
    }

    // 2. Flowing cover-art brushstroke rivers deflected by the plate's vibration
    const waveColors = [this.palette.secondary, this.palette.primary, this.palette.accent];
    const t = this.elapsed * (0.55 + music.intensity * 0.75 + swirl * 0.35);
    for (let i = 0; i < 3; i++) {
      const yBase = size * (0.22 + i * 0.28) + Math.sin(t + i * 2.1) * size * (0.11 + swirl * 0.05);
      const amp = size * (0.05 + music.bassForce * 0.12 + music.beatCycle * 0.03 + (isLift ? 0.045 : 0));

      pCtx.save();
      pCtx.globalAlpha = (isLift ? 0.068 : 0.042) + music.intensity * 0.048;
      pCtx.strokeStyle = waveColors[i];
      pCtx.lineWidth = (24 + music.downbeatAccent * 34 + (isLift ? 16 : 0)) * this.settings.ribbonThickness;
      pCtx.lineCap = 'round';
      pCtx.beginPath();
      for (let x = -30; x <= size + 30; x += 24) {
        const u = clamp(Math.floor((x / size) * fSize), 1, fSize - 2);
        const v = clamp(Math.floor((yBase / size) * fSize), 1, fSize - 2);
        const platePush = (this.plate.intensity[v * fSize + u] - 0.4) * 38;
        const y = yBase + Math.sin(x * 0.008 + t * (1.2 + i * 0.3)) * amp + platePush;
        if (x === -30) pCtx.moveTo(x, y);
        else pCtx.lineTo(x, y);
      }
      pCtx.stroke();
      pCtx.restore();
    }
  }

  /** Moves Chladni sand/pigment grains into nodal valleys and scatters them on beats */
  private stepGrains(dt: number, playing: boolean) {
    const fSize = this.plate.size;
    const intensity = this.plate.intensity;
    const gx = this.plate.gradientX;
    const gy = this.plate.gradientY;
    const damping = Math.exp(-dt * 3.1);
    const attraction = (playing ? 0.065 : 0.035) * this.settings.movement;

    for (let i = 0; i < GRAIN_COUNT; i++) {
      const x = this.grainX[i];
      const y = this.grainY[i];
      const ix = clamp(Math.floor(x * fSize), 1, fSize - 2);
      const iy = clamp(Math.floor(y * fSize), 1, fSize - 2);
      const idx = iy * fSize + ix;

      const vib = intensity[idx];
      const scatterAngle = i * 1.6180339 + this.elapsed * 2.1;
      const fx = -gx[idx] * attraction + Math.cos(scatterAngle) * this.scatter * 0.22;
      const fy = -gy[idx] * attraction + Math.sin(scatterAngle) * this.scatter * 0.22;

      let vx = clamp(this.grainVx[i] * damping + fx * dt, -0.35, 0.35);
      let vy = clamp(this.grainVy[i] * damping + fy * dt, -0.35, 0.35);
      let nx = x + vx * dt;
      let ny = y + vy * dt;

      if (nx < 0.015 || nx > 0.985) { nx = clamp(nx, 0.015, 0.985); vx *= -0.4; }
      if (ny < 0.015 || ny > 0.985) { ny = clamp(ny, 0.015, 0.985); vy *= -0.4; }

      const settle = Math.exp(-dt * (1 - vib) * 1.4);
      this.grainVx[i] = vx * settle;
      this.grainVy[i] = vy * settle;
      this.grainX[i] = nx;
      this.grainY[i] = ny;
    }
  }

  private animate = (now: number) => {
    this.raf = requestAnimationFrame(this.animate);
    const dt = Math.min((now - this.previousTime) / 1000 || 0, 0.05);
    this.previousTime = now;

    const features = this.audioSource?.sample();
    const playing = Boolean(this.audioSource?.isPlaying && features);
    const mapped = Boolean(features?.analysisMapped && playing);
    const playbackTime = features?.playbackTime ?? 0;

    const visualState = this.visualScore && mapped ? this.visualScore.sample(playbackTime) : null;

    let activeCueReason: 'opening' | 'lift' | 'shift' = 'opening';
    if (this.visualScore && mapped) {
      for (const cue of this.visualScore.cues) {
        if (cue.time <= playbackTime) {
          activeCueReason = cue.reason;
          if (cue.time !== this.lastCueTime && playbackTime - cue.time < 0.35) {
            this.lastCueTime = cue.time;
            this.courseAngle = cue.direction * 0.55 - 0.25;
            if (cue.reason === 'lift') {
              this.sunBleedAlpha = 0.5;
              this.scatter = Math.min(1.4, this.scatter + 0.9);
            }
          }
        } else {
          break;
        }
      }
    }

    const music = features
      ? this.music.update(features, dt, playing, this.settings.audioInfluence)
      : { bassForce: 0, beatCycle: 0, beatAccent: 0, downbeatAccent: 0, fineActivity: 0, intensity: 0 };

    const isLift = activeCueReason === 'lift' || music.intensity > 0.72;
    const size = this.canvasSize();

    if (!this.paused) {
      this.elapsed += dt;
      this.sunBleedAlpha *= Math.exp(-dt * 3.2);
      this.scatter *= Math.exp(-dt / 0.42);

      // Step physical plate physics at 30 Hz
      const livePeaks = playing ? features?.spectralPeaks ?? [] : [];
      const memoryPeaks = playing ? rememberedPeaks(this.signature, playbackTime) : [];
      let peaks: SpectralPeak[];
      if (!playing) {
        peaks = [{ hz: 108, energy: 0.48 + 0.08 * Math.sin(this.elapsed * 0.7) }];
      } else if (livePeaks.length) {
        peaks = livePeaks.map((p) => ({ hz: p.hz, energy: p.energy * (memoryPeaks.length ? 0.8 : 1) }));
        for (const mp of memoryPeaks) {
          if (peaks.every((c) => Math.abs(Math.log(c.hz / mp.hz)) > 0.045)) {
            peaks.push({ hz: mp.hz, energy: mp.energy * 0.25 });
          }
        }
      } else {
        peaks = memoryPeaks;
      }

      this.accumulator += dt;
      if (this.accumulator >= 1 / 30) {
        const step = this.accumulator;
        this.accumulator %= 1 / 30;
        this.plate.step(peaks, step, playing ? this.settings.audioInfluence : 0.85);
      }

      // Beat & downbeat accents scatter Chladni grains & draw nodal ink lines
      const beatTriggered = music.beatAccent > 0.62 && this.lastBeatAccent <= 0.62;
      const downbeatTriggered = music.downbeatAccent > 0.62 && this.lastDownbeatAccent <= 0.62;
      this.lastBeatAccent = music.beatAccent;
      this.lastDownbeatAccent = music.downbeatAccent;

      if (downbeatTriggered) {
        this.scatter = clamp(this.scatter + 0.85, 0, 1.4);
        this.spawnModalInkContour(size, music.intensity);
        if (isLift) this.sunBleedAlpha = Math.max(this.sunBleedAlpha, 0.44);
      } else if (beatTriggered) {
        this.scatter = clamp(this.scatter + 0.42, 0, 1.4);
        if (music.fineActivity > 0.55) this.spawnModalInkContour(size, music.fineActivity);
      }

      this.paintResonantUnderpainting(size, dt, music, visualState?.swirl ?? 0, isLift);
      this.stepGrains(dt, playing);

      for (let i = this.contours.length - 1; i >= 0; i--) {
        const c = this.contours[i];
        c.progress = Math.min(1, c.progress + dt * 2.8);
        c.alpha -= dt * 0.05;
        if (c.alpha <= 0.02) this.contours.splice(i, 1);
      }
    }

    // --- RENDER HYBRID CANVAS ---
    const ctx = this.ctx;
    ctx.clearRect(0, 0, size, size);

    // 1. Live-painted cover washes + resonant modal pools
    ctx.drawImage(this.underpainting, 0, 0, size, size);

    // 2. Chladni pigment grains collected in nodal valleys
    const grainPalette = [
      this.palette.ground,
      this.palette.primary,
      this.palette.secondary,
      this.palette.accent,
      this.palette.shadow,
    ];
    const fSize = this.plate.size;
    for (let i = 0; i < GRAIN_COUNT; i++) {
      const x = this.grainX[i];
      const y = this.grainY[i];
      const ix = clamp(Math.floor(x * fSize), 1, fSize - 2);
      const iy = clamp(Math.floor(y * fSize), 1, fSize - 2);
      const vib = this.plate.intensity[iy * fSize + ix];
      const alpha = clamp((1 - vib * 1.45) * 0.82, 0.08, 0.85);

      ctx.fillStyle = grainPalette[this.grainColorIdx[i]];
      ctx.globalAlpha = alpha;
      ctx.fillRect(x * size, y * size, this.grainSize[i], this.grainSize[i]);
    }
    ctx.globalAlpha = 1;

    // 3. Hand-drawn ink contours tracing the acoustic ridges
    for (const c of this.contours) {
      if (c.points.length < 2) continue;
      const visibleCount = Math.max(2, Math.ceil(c.points.length * c.progress));
      ctx.save();
      ctx.globalAlpha = c.alpha;
      ctx.strokeStyle = c.color;
      ctx.lineWidth = c.width;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (let i = 0; i < visibleCount; i++) {
        const pt = c.points[i];
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 4. Golden sun-bleed on chorus lift peaks
    if (this.sunBleedAlpha > 0.01) {
      ctx.save();
      ctx.globalCompositeOperation = 'screen';
      const grad = ctx.createRadialGradient(size * 0.82, size * 0.18, 12, size * 0.82, size * 0.18, size * 0.85);
      grad.addColorStop(0, `rgba(255, 245, 212, ${this.sunBleedAlpha})`);
      grad.addColorStop(0.45, `rgba(248, 174, 58, ${this.sunBleedAlpha * 0.55})`);
      grad.addColorStop(1, 'rgba(240, 120, 40, 0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, size, size);
      ctx.restore();
    }
  };

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    window.removeEventListener('resize', this.onResize);
    this.resizeObserver.disconnect();
    this.canvas.remove();
  }
}
