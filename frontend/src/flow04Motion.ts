import { interpolateCurve, lowerBound, type AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import {
  strokesFlow04Score, sampleFlow04Score,
  type Flow04Score, type Flow04State,
} from './flow04Score';
import { PhysicalPlateField } from './physicalPlateModel';
import { TravellingWave } from './waveField';
import { MusicChoreography } from './musicMapping';
import { rememberedModes, rememberedPeaks, signatureFromAnalysis, type SongSignature } from './songSignature';

export const FLOW04_STEP = 1 / 60;
export const FLOW04_GRAINS = 8000;

const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const TAU = Math.PI * 2;

/** 2012-style LCG, fixed seed. Every "random" source in this engine uses it,
 *  so an identical restart produces an identical painting (replay-safe). */
function makeSeededRandom(seed: number) {
  let state = (seed >>> 0) | 1;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export type Flow04Diagnostics = {
  time: number;
  phase: number;
  phaseName: string;
  beatCount: number;
  downbeatCount: number;
  attackCount: number;
  peakWave: number;
  peakWaveVel: number;
  plateDrive: number;
  peakKick: number;
  kickX: number;
  kickY: number;
  bass: number;
  mid: number;
  high: number;
  energy: number;
  detail: number;
  forward: number;
  audioForces: boolean;
  playing: boolean;
};

export class Flow04Motion {
  readonly wave = new TravellingWave();
  readonly plate = new PhysicalPlateField(48);
  music = new MusicChoreography();
  readonly score: Flow04Score;
  readonly signature: SongSignature;

  readonly grainX = new Float32Array(FLOW04_GRAINS);
  readonly grainY = new Float32Array(FLOW04_GRAINS);
  readonly grainVX = new Float32Array(FLOW04_GRAINS);
  readonly grainVY = new Float32Array(FLOW04_GRAINS);
  readonly grainSeed = new Float32Array(FLOW04_GRAINS * 3);
  readonly grainPigment = new Uint8Array(FLOW04_GRAINS);

  time = 0;
  bass = 0;
  mid = 0;
  high = 0;
  energy = 0;
  detail = 0;
  forward = 0;
  pinch = 0;
  kickX = 0;
  kickY = 0;
  kick = 0;
  phase = 0;
  phaseName = '';
  state: Flow04State;

  beatCount = 0;
  downbeatCount = 0;
  attackCount = 0;
  audioForces = true;
  paused = false;

  private readonly analysis: AudioAnalysis | null;
  private lastRisingOnset = 0;
  private onsetCooldown = 0;
  private plateTick = 0;
  private readonly bandMemory = new Float32Array(6);
  private readonly random: () => number;

  constructor(analysis: AudioAnalysis | null, score?: Flow04Score) {
    this.analysis = analysis;
    this.score = score ?? strokesFlow04Score;
    this.signature = signatureFromAnalysis(analysis);
    this.random = makeSeededRandom(0x5f356da9);
    this.seedGrains();
    this.state = {
      bands: 4, noiseAmp: 0.55, detail: 0.12, forward: 0.12,
      bandWidth: 1.5, paint: 0.35, grain: 0.35, warm: 0.35, sat: 0.85, value: 0.92, flowSpeed: 0.05,
    };
    this.sampleScore(0);
    // Prime one resting plate step so nodal seams exist from frame 0.
    this.plate.step([{ hz: 140, energy: 0.42 }, { hz: 224, energy: 0.28 }], 1 / 30, 0.7);
  }

  /** Stable, seeded grain field — a restart shows the same material. */
  private seedGrains() {
    let s = 0x5f356da9;
    const r = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let i = 0; i < FLOW04_GRAINS; i += 1) {
      const x = r();
      const y = r();
      this.grainX[i] = x;
      this.grainY[i] = y;
      this.grainVX[i] = 0;
      this.grainVY[i] = 0;
      this.grainSeed[i * 3] = r();
      this.grainSeed[i * 3 + 1] = r();
      this.grainSeed[i * 3 + 2] = r();
      // Coherent mineral patches inspired by Panel 02 (ochre/gold, cream, teal, charcoal, rare vermilion).
      const p = r();
      this.grainPigment[i] = p < 0.36 ? 0 : p < 0.64 ? 1 : p < 0.82 ? 2 : p < 0.94 ? 3 : 4;
    }
  }

  sampleScore(t: number) {
    const { state, phase } = sampleFlow04Score(this.score, t);
    this.state = state;
    this.phase = phase;
    this.phaseName = this.score.phases[phase]?.name ?? '';
  }

  /** Deterministic music features at song time `t`, optionally enriched by live FFT peaks. */
  features(t: number, liveFeatures?: AudioFeatures | null): AudioFeatures {
    const a = this.analysis;
    if (!a && liveFeatures) return liveFeatures;
    const before = Math.max(0, t - FLOW04_STEP);
    let beatPulse = 0, downbeatPulse = 0, beat = 0, beatPhase = 0;
    if (a) {
      const bi = lowerBound(a.beats, before + 1e-6);
      beat = a.beats[bi] !== undefined && a.beats[bi] <= t ? 1 : 0;
      const di = lowerBound(a.downbeats, before + 1e-6);
      downbeatPulse = a.downbeats[di] !== undefined && a.downbeats[di] <= t ? 1 : 0;
      beatPulse = beat;
      if (bi > 0 && a.beats[bi] !== undefined && a.beats[bi] > a.beats[bi - 1]) {
        beatPhase = clamp((t - a.beats[bi - 1]) / (a.beats[bi] - a.beats[bi - 1]));
      }
    }
    const hasModes = rememberedModes(this.signature, t, this.bandMemory);
    const memoryPeaks = rememberedPeaks(this.signature, t);
    const livePeaks = liveFeatures?.spectralPeaks ?? [];
    const peaks = livePeaks.length
      ? [
          ...livePeaks.map((p) => ({ hz: p.hz, energy: p.energy * (memoryPeaks.length ? 0.82 : 1) })),
          ...memoryPeaks.filter((mp) => livePeaks.every((lp) => Math.abs(Math.log(lp.hz / mp.hz)) > 0.045))
            .map((mp) => ({ hz: mp.hz, energy: mp.energy * 0.3 })),
        ]
      : memoryPeaks;
    return {
      bass: hasModes ? (this.bandMemory[0] + this.bandMemory[1]) * 0.5 : (liveFeatures?.bass ?? 0),
      mid: hasModes ? (this.bandMemory[2] + this.bandMemory[3]) * 0.5 : (liveFeatures?.mid ?? 0),
      high: hasModes ? (this.bandMemory[4] + this.bandMemory[5]) * 0.5 : (liveFeatures?.high ?? 0),
      beat, beatAge: 10, beatPulse, downbeatPulse, beatPhase,
      rms: a ? interpolateCurve(a.features.times, a.features.rms, t) : (liveFeatures?.rms ?? 0),
      brightness: a ? interpolateCurve(a.features.times, a.features.brightness, t) : (liveFeatures?.brightness ?? 0),
      onsetStrength: a ? interpolateCurve(a.features.times, a.features.onsetStrength, t) : (liveFeatures?.onsetStrength ?? 0),
      playbackTime: t, analysisMapped: Boolean(a),
      spectralBands: hasModes ? Array.from(this.bandMemory) : (liveFeatures?.spectralBands ?? [0, 0, 0, 0, 0, 0]),
      spectralPeaks: peaks,
    };
  }

  /** Zero the engine and re-seed at `startTime` (reproducible). */
  replay(startTime = 0) {
    this.wave.reset();
    this.plate.intensity.fill(0);
    this.plate.gradientX.fill(0);
    this.plate.gradientY.fill(0);
    this.plate.pixels.fill(0);
    this.music = new MusicChoreography();
    this.time = Math.max(0, startTime);
    this.bass = 0; this.mid = 0; this.high = 0;
    this.energy = 0; this.detail = 0; this.forward = 0;
    this.pinch = 0;
    this.kickX = 0; this.kickY = 0; this.kick = 0;
    this.beatCount = 0; this.downbeatCount = 0; this.attackCount = 0;
    this.lastRisingOnset = 0; this.onsetCooldown = 0;
    this.plateTick = 0;
    this.seedGrains();
    this.sampleScore(this.time);
    this.plate.step([{ hz: 140, energy: 0.42 }, { hz: 224, energy: 0.28 }], 1 / 30, 0.7);
  }// ------------------------------------------------------------------ //
//  step  — one deterministic 60 Hz frame                             //
// ------------------------------------------------------------------ //

  /** Gentle resting motion before audio playback begins (does not advance song time). */
  stepIdle(dt: number, pointer: { x: number; y: number; force: number } | null = null) {
    if (this.paused) return;
    const stepDt = Math.min(dt, 0.05);
    if (pointer && pointer.force > 0.0001) {
      this.wave.impulse(pointer.x, pointer.y, pointer.force * 0.45, 0.04);
    }
    this.wave.step(stepDt);
    this.plateTick += stepDt;
    if (this.plateTick >= 1 / 30) {
      this.plate.step([{ hz: 140, energy: 0.36 }, { hz: 224, energy: 0.24 }], this.plateTick, 0.55);
      this.plateTick = 0;
    }
    this.energy *= Math.exp(-stepDt * 1.2);
    this.pinch *= Math.exp(-stepDt * 3.0);
    this.kickX *= Math.exp(-stepDt * 4.0);
    this.kickY *= Math.exp(-stepDt * 4.0);
    this.kick *= Math.exp(-stepDt * 4.0);
    this.stepGrains(stepDt, false, pointer);
  }

  /** One 60 Hz step. `influence` is the user's audio-influence slider (0
   *  disables every music-driven force, leaving only the score's baseline).
   *  `pointer` is the optional user cursor disturbance (canvas units). */
  step(influence: number, pointer: { x: number; y: number; force: number } | null = null, liveFeatures?: AudioFeatures | null) {
    if (this.paused) return;
    const dt = FLOW04_STEP;
    this.time += dt;
    const t = this.time;
    const f = this.features(t, liveFeatures);
    this.sampleScore(t);
    this.music.update(f, dt, true, influence);
    const sc = this.state;

    if (f.beatPulse > 0.5) this.beatCount += 1;
    if (f.downbeatPulse > 0.5) this.downbeatCount += 1;

    const audio = influence > 0.0001 && this.audioForces;

    // --- onset (attack) -> local ripple & ribbon pinch that propagates outward ---
    const onsetRising = Math.max(0, f.onsetStrength - this.lastRisingOnset);
    this.lastRisingOnset = f.onsetStrength;
    this.onsetCooldown = Math.max(0, this.onsetCooldown - dt);
    if (audio && onsetRising > 0.055 && this.onsetCooldown === 0 && f.rms > 0.05) {
      this.onsetCooldown = 0.14;
      this.attackCount += 1;
      // Position biased toward the bright side; magnitude scales with loudness.
      const x = clamp(0.1 + f.brightness * 0.8 + (f.mid - f.bass) * 0.12, 0.03, 0.97);
      const y = clamp(0.2 + (1 - f.brightness) * 0.55 + (this.random() - 0.5) * 0.24, 0.06, 0.94);
      const radius = clamp(0.018 + f.rms * 0.02, 0.014, 0.048);
      const force = (0.35 + 1.45 * clamp(onsetRising * 3)) * influence * (0.5 + f.rms * 0.6);
      this.wave.impulse(x, y, force, radius);
      this.pinch = clamp(this.pinch + (0.28 + 0.55 * clamp(onsetRising * 3)) * influence, 0, 1.5);
    }

    // --- beat / downbeat -> lateral flow "kick" + ripples (distinct channels) ---
    if (audio) {
      const angle = 0.42 + (f.brightness - 0.5) * 0.45 + (f.mid - f.bass) * 0.35;
      const kickF = f.beatPulse * 0.14 + f.downbeatPulse * 0.3;
      if (kickF > 0.02) {
        this.kickX += Math.cos(angle) * kickF * influence;
        this.kickY += Math.sin(angle) * kickF * influence * 0.8;
        this.kick = clamp(this.kick + kickF * influence, 0, 1.5);
      }
      // Wider, softer ripple on downbeats (bar-level breathing).
      if (f.downbeatPulse > 0.5) {
        this.wave.impulse(this.random(), this.random(), 0.55 * influence * (0.4 + f.rms), 0.05);
        this.pinch = clamp(this.pinch + 0.35 * influence, 0, 1.5);
      }
    }

    // --- pointer (user) -> local disturbance (non-musical) ---
    if (pointer && pointer.force > 0.0001) {
      this.wave.impulse(pointer.x, pointer.y, pointer.force * 0.5, 0.04);
    }

    // --- smooth, distinct continuous channels (different time-constants) ---
    const kFast = 1 - Math.exp(-dt / 0.22);
    const kMed = 1 - Math.exp(-dt / 0.6);
    const kSlow = 1 - Math.exp(-dt / 1.7);
    this.bass += ((f.bass || 0) * (audio ? 1 : 0) - this.bass) * kMed;
    this.mid += ((f.mid || 0) * (audio ? 1 : 0) - this.mid) * kMed;
    this.high += ((f.high || 0) * (audio ? 1 : 0) - this.high) * kFast;
    this.energy += (clamp(f.rms * 1.05) * (audio ? 1 : 0.25) - this.energy) * kSlow;
    this.detail += (clamp(f.brightness * 1.15) * (audio ? 1 : 0.25) - this.detail) * kFast;

    // forward = score's narrative direction, eased by loudness & beat phase.
    const wobble = Math.sin(f.beatPhase * TAU) * 0.08 * (audio ? clamp(f.rms, 0, 1) : 0);
    const target = clamp(sc.forward + wobble, -1, 1) * (0.55 + 0.45 * this.energy);
    this.forward += (target - this.forward) * (1 - Math.exp(-dt / 0.9));

    // kick & pinch decay (momentary impulses, settling smoothly in quiet sections).
    const kd = Math.exp(-dt / 0.22);
    this.kickX *= kd;
    this.kickY *= kd;
    this.kick = Math.max(0, this.kick * kd - dt * 0.15);
    this.pinch *= Math.exp(-dt / 0.32);

    // --- physical plate: slow, elastic, spectral (distinct from the wave) ---
    this.plateTick += dt;
    if (this.plateTick >= 1 / 30) {
      const peaksLive = f.spectralPeaks ?? [];
      if (peaksLive.length) {
        this.plate.step(peaksLive, this.plateTick, audio ? 0.4 + influence * 0.6 : 0.3);
      } else {
        // resting: keep a gentle single-tone mode so the field is never dead.
        this.plate.step([{ hz: 140, energy: 0.35 }], this.plateTick, 0.5);
      }
      this.plateTick = 0;
    }

    // --- wave: propagate + settle (the local ripples) ---
    this.wave.step(dt);

    // --- grains: momentum, damping, gather to plate nodes + diagonal forward drift ---
    this.stepGrains(dt, audio, pointer);
  }/** Move the pigment grains: damping + momentum, gathering toward plate
   *  nodes, lifted by wave wakes, and pushed along the diagonal forward current. */
  private stepGrains(dt: number, audio: boolean, pointer: { x: number; y: number; force: number } | null = null) {
    const n = this.plate.size;
    // Quiet sections allow stronger settling; energetic sections keep grains suspended.
    const settleRate = 2.8 + (1 - this.energy) * 1.6;
    const damping = Math.exp(-dt * settleRate);
    const gather = 0.045 * (0.55 + 0.45 * this.energy);
    const drift = this.forward * (audio ? 0.095 : 0.02);
    const driftCos = 0.913, driftSin = 0.408; // ~24 deg diagonal Panel 04 flow axis
    const x = this.grainX, y = this.grainY, vx = this.grainVX, vy = this.grainVY, seed = this.grainSeed;
    const intensity = this.plate.intensity, gx = this.plate.gradientX, gy = this.plate.gradientY;
    for (let i = 0; i < FLOW04_GRAINS; i += 1) {
      const px = x[i], py = y[i];
      const ix = Math.max(1, Math.min(n - 2, (px * n) | 0));
      const iy = Math.max(1, Math.min(n - 2, (py * n) | 0));
      const idx = iy * n + ix;
      const vib = intensity[idx];
      const s0 = seed[i * 3], s1 = seed[i * 3 + 1];
      const localDrift = drift * (0.65 + 0.35 * s1);
      // Nodal gathering (-grad) plus subtle agitation where plate antinode vibration is high.
      const agitate = vib * this.energy * 0.032;
      let fx = -gx[idx] * gather + localDrift * driftCos + Math.cos(s0 * TAU + this.time * 2.1) * agitate;
      let fy = -gy[idx] * gather + localDrift * driftSin + Math.sin(s0 * TAU + this.time * 2.1) * agitate;
      // Ride wave wakes (mineral pigment lifted by ripples); use the velocity & gradient channels.
      const wx = this.wave.sample(px, py, 1);
      const wy = this.wave.sample(px, py, 2);
      fx += -wy * 0.032;
      fy += wx * 0.032;
      if (pointer && pointer.force > 0.0001) {
        const dx = px - pointer.x, dy = py - pointer.y;
        const f0 = Math.exp(-(dx * dx + dy * dy) / 0.006) * pointer.force;
        fx += -dy * f0 * 3;
        fy += dx * f0 * 3;
      }
      const maxV = 0.3;
      const nodeSettle = Math.exp(-dt * (1 - vib) * 1.4);
      vx[i] = clamp(vx[i] * damping * nodeSettle + fx * dt, -maxV, maxV);
      vy[i] = clamp(vy[i] * damping * nodeSettle + fy * dt, -maxV, maxV);
      let nx = px + vx[i] * dt, ny = py + vy[i] * dt;
      // Toroidal wrap keeps travelling grains flowing continuously without edge pile-up.
      if (nx < 0) nx += 1;
      else if (nx >= 1) nx -= 1;
      if (ny < 0) ny += 1;
      else if (ny >= 1) ny -= 1;
      x[i] = nx;
      y[i] = ny;
    }
  }

  /** Live diagnostics for the canvas and QA scripts. */
  getDiagnostics(): Flow04Diagnostics {
    let plateDrive = 0;
    for (let i = 0; i < this.plate.intensity.length; i += 1) {
      plateDrive = Math.max(plateDrive, this.plate.intensity[i]);
    }
    return {
      time: this.time,
      phase: this.phase,
      phaseName: this.phaseName,
      beatCount: this.beatCount,
      downbeatCount: this.downbeatCount,
      attackCount: this.attackCount,
      peakWave: this.wave.peakHeight(),
      peakWaveVel: this.wave.peakVelocity(),
      plateDrive,
      peakKick: Math.hypot(this.kickX, this.kickY),
      kickX: this.kickX,
      kickY: this.kickY,
      bass: this.bass,
      mid: this.mid,
      high: this.high,
      energy: this.energy,
      detail: this.detail,
      forward: this.forward,
      audioForces: this.audioForces,
      playing: !this.paused,
    };
  }
}