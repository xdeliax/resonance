import type { SpectralPeak } from './modalSurface';
import { rememberedPeaks, type SongSignature } from './songSignature';

const PI = Math.PI;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

/**
 * Fixed 12-mode table (low-to-high complexity) paired 1:1 with the 12 pitch classes (C..B).
 * Constant per song so consonant chords form clean symmetrical skeletons and dissonant
 * chords produce rich interfering creases.
 */
export const CHROMA_MODES: readonly (readonly [number, number])[] = [
  [1, 2],
  [2, 3],
  [1, 3],
  [3, 4],
  [2, 5],
  [1, 4],
  [3, 5],
  [4, 5],
  [2, 7],
  [3, 7],
  [4, 7],
  [5, 7],
];

export const PITCH_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

/** Evaluate a single Chladni standing-wave eigenfunction on UV in [0, 1]^2. */
export function chladniMode(n: number, m: number, x: number, y: number): number {
  return Math.cos(n * PI * x) * Math.cos(m * PI * y) - Math.cos(m * PI * x) * Math.cos(n * PI * y);
}

/** Superimpose the 12 chroma-weighted Chladni modes at UV in [0, 1]^2. */
export function evaluateChladniField(amps: ArrayLike<number>, x: number, y: number): number {
  let sum = 0;
  for (let k = 0; k < 12; k += 1) {
    const a = amps[k] ?? 0;
    if (Math.abs(a) < 1e-5) continue;
    const [n, m] = CHROMA_MODES[k];
    sum += a * chladniMode(n, m, x, y);
  }
  return sum;
}

/** Analytical gradient of the superimposed Chladni field for sand/grain migration along -grad(field). */
export function evaluateChladniGradient(amps: ArrayLike<number>, x: number, y: number): [number, number] {
  let gx = 0;
  let gy = 0;
  for (let k = 0; k < 12; k += 1) {
    const a = amps[k] ?? 0;
    if (Math.abs(a) < 1e-5) continue;
    const [n, m] = CHROMA_MODES[k];
    const np = n * PI;
    const mp = m * PI;
    const ddx = -np * Math.sin(np * x) * Math.cos(mp * y) + mp * Math.sin(mp * x) * Math.cos(np * y);
    const ddy = -mp * Math.cos(np * x) * Math.sin(mp * y) + np * Math.cos(mp * x) * Math.sin(np * y);
    gx += a * ddx;
    gy += a * ddy;
  }
  return [gx, gy];
}

/** Convert spectral peaks (Hz, energy) into a 12-note chroma energy vector. */
export function chromaFromPeaks(peaks: readonly SpectralPeak[], target: Float32Array): void {
  target.fill(0);
  for (let i = 0; i < peaks.length; i += 1) {
    const { hz, energy } = peaks[i];
    if (hz < 40 || hz > 4000 || energy <= 0.005) continue;
    const midi = 69 + 12 * Math.log2(hz / 440);
    const wrapped = ((midi % 12) + 12) % 12;
    const lo = Math.floor(wrapped) % 12;
    const hi = (lo + 1) % 12;
    const frac = wrapped - Math.floor(wrapped);
    target[lo] += energy * (1 - frac);
    target[hi] += energy * frac;
  }
}

/**
 * Tracks the 12-note chroma amplitudes with:
 * - 100ms lookahead anticipation from precomputed `peakCurves`
 * - ~120ms minimum note dwell filter so transient blips don't snap the skeleton
 * - Critically damped spring crossfade so patterns melt rather than snap
 * - L1 normalization (`sum(abs(amp)) = 1`)
 */
export class ChromaSpringTracker {
  readonly amps = new Float32Array(12);
  private springPos = new Float32Array(12);
  private springVel = new Float32Array(12);
  private rawTarget = new Float32Array(12);
  private liveBuffer = new Float32Array(12);
  private filteredTarget = new Float32Array(12);
  private activeTime = new Float32Array(12);

  constructor() {
    // Seed a calm consonant resting dyad (C + G -> modes (1,2) and (4,5)) before playback.
    this.springPos[0] = 0.65;
    this.springPos[7] = 0.35;
    this.filteredTarget.set(this.springPos);
    this.amps.set(this.springPos);
  }

  reset() {
    this.springPos.fill(0);
    this.springVel.fill(0);
    this.springPos[0] = 0.65;
    this.springPos[7] = 0.35;
    this.filteredTarget.set(this.springPos);
    this.activeTime.fill(0);
    this.amps.set(this.springPos);
  }

  /**
   * Advance the chroma spring state by `dt` seconds.
   * Uses `playbackTime + 0.10` (100ms anticipation) on precomputed `signature.peakCurves`
   * blended with live FFT `livePeaks` when playing.
   */
  update(
    dt: number,
    playing: boolean,
    signature: SongSignature,
    playbackTime: number,
    livePeaks: readonly SpectralPeak[] = [],
  ): Float32Array {
    const stepDt = Math.max(0, Math.min(dt, 0.05));
    const lookaheadTime = playbackTime + 0.10; // 100ms precomputed anticipation

    if (!playing) {
      // Calm resting triad drifting gently between (1,2), (1,3), and (4,5).
      this.rawTarget.fill(0);
      this.rawTarget[0] = 0.65;
      this.rawTarget[7] = 0.35;
    } else {
      const precomputed = rememberedPeaks(signature, lookaheadTime);
      chromaFromPeaks(precomputed, this.rawTarget);
      if (livePeaks.length) {
        chromaFromPeaks(livePeaks, this.liveBuffer);
        const hasPrecomputed = precomputed.length > 0;
        const liveWeight = hasPrecomputed ? 0.35 : 1.0;
        for (let k = 0; k < 12; k += 1) {
          this.rawTarget[k] = this.rawTarget[k] * (1 - liveWeight) + this.liveBuffer[k] * liveWeight;
        }
      }
    }

    // Normalize candidate target before ~120ms persistence gating.
    let rawSum = 0;
    for (let k = 0; k < 12; k += 1) rawSum += this.rawTarget[k];
    if (rawSum > 1e-5) {
      for (let k = 0; k < 12; k += 1) this.rawTarget[k] /= rawSum;
    } else if (playing) {
      // Quiet passage fallback: hold previous harmonic posture softly.
      for (let k = 0; k < 12; k += 1) this.rawTarget[k] = this.filteredTarget[k];
    }

    // Ignore notes shorter than ~120ms: require sustained presence to climb above threshold.
    const minNoteSeconds = 0.12;
    for (let k = 0; k < 12; k += 1) {
      const val = this.rawTarget[k];
      if (val > 0.075) {
        this.activeTime[k] = Math.min(minNoteSeconds * 2, this.activeTime[k] + stepDt);
      } else {
        this.activeTime[k] = Math.max(0, this.activeTime[k] - stepDt * 0.85);
      }
      const gate = clamp(this.activeTime[k] / minNoteSeconds);
      const gated = val * (0.15 + 0.85 * gate * gate);
      this.filteredTarget[k] += (gated - this.filteredTarget[k]) * (1 - Math.exp(-stepDt * 12));
    }

    // Critically damped spring crossfade (omega = 9.0 rad/s) so modes melt smoothly.
    const omega = 9.0;
    for (let k = 0; k < 12; k += 1) {
      const displacement = this.springPos[k] - this.filteredTarget[k];
      const acc = -omega * omega * displacement - 2 * omega * this.springVel[k];
      this.springVel[k] += acc * stepDt;
      this.springPos[k] = Math.max(0, this.springPos[k] + this.springVel[k] * stepDt);
    }

    // Normalize final `amps` so sum(abs(amp)) = 1.
    let total = 0;
    for (let k = 0; k < 12; k += 1) total += Math.abs(this.springPos[k]);
    if (total > 1e-6) {
      for (let k = 0; k < 12; k += 1) this.amps[k] = this.springPos[k] / total;
    } else {
      this.amps.fill(0);
      this.amps[0] = 1;
    }
    return this.amps;
  }

  /** Return top `limit` active modes for the Reveal Lens blueprint labels. */
  dominantModes(limit = 3): { pitch: string; n: number; m: number; weight: number }[] {
    return Array.from({ length: 12 }, (_, k) => ({
      pitch: PITCH_NAMES[k],
      n: CHROMA_MODES[k][0],
      m: CHROMA_MODES[k][1],
      weight: this.amps[k],
    }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, limit);
  }
}

/** Normalized Shannon entropy in [0, 1] measuring harmonic complexity across the 12 chroma modes. */
export function harmonicComplexity(amps: ArrayLike<number>): number {
  let sum = 0;
  for (let k = 0; k < 12; k += 1) sum += Math.max(0, amps[k] ?? 0);
  if (sum < 1e-6) return 0;
  let entropy = 0;
  for (let k = 0; k < 12; k += 1) {
    const p = Math.max(0, amps[k] ?? 0) / sum;
    if (p > 1e-5) entropy -= p * Math.log(p);
  }
  return clamp(entropy / Math.log(12), 0, 1);
}

/**
 * Evaluates seamless 3D spherical rest-space Chladni field:
 *   (M(x,y) + M(y,z) + M(z,x)) / 3
 * and its analytical 3D gradient [dF/dx, dF/dy, dF/dz] in one trig pass.
 */
export function evaluateChladni3DWithGrad(
  amps: ArrayLike<number>,
  x: number,
  y: number,
  z: number,
  out: [number, number, number, number] = [0, 0, 0, 0],
): [number, number, number, number] {
  let field = 0;
  let gx = 0;
  let gy = 0;
  let gz = 0;
  const inv3 = 1 / 3;

  for (let k = 0; k < 12; k += 1) {
    const a = amps[k] ?? 0;
    if (Math.abs(a) < 0.008) continue;
    const [n, m] = CHROMA_MODES[k];
    const np = n * PI;
    const mp = m * PI;

    const cnx = Math.cos(np * x);
    const snx = Math.sin(np * x);
    const cmx = Math.cos(mp * x);
    const smx = Math.sin(mp * x);

    const cny = Math.cos(np * y);
    const sny = Math.sin(np * y);
    const cmy = Math.cos(mp * y);
    const smy = Math.sin(mp * y);

    const cnz = Math.cos(np * z);
    const snz = Math.sin(np * z);
    const cmz = Math.cos(mp * z);
    const smz = Math.sin(mp * z);

    const fxy = cnx * cmy - cmx * cny;
    const fyz = cny * cmz - cmy * cnz;
    const fzx = cnz * cmx - cmz * cnx;

    const w = a * inv3;
    field += w * (fxy + fyz + fzx);
    gx += w * ((-np * snx * cmy + mp * smx * cny) + (-mp * cnz * smx + np * cmz * snx));
    gy += w * ((-mp * cnx * smy + np * cmx * sny) + (-np * sny * cmz + mp * smy * cnz));
    gz += w * ((-mp * cny * smz + np * cmy * snz) + (-np * snz * cmx + mp * smz * cnx));
  }

  out[0] = field;
  out[1] = gx;
  out[2] = gy;
  out[3] = gz;
  return out;
}
