/** A designed cymatic surface, not a calibrated metal plate.
 * Square terms use the fixed-edge eigenfunctions of an ideal tensioned
 * membrane: sin(mπx)sin(nπy), f_mn = f11 sqrt((m²+n²)/2).
 * Radial terms are artistic circular resonators; their explicit frequencies
 * and cosine profiles add closed rings but do not share the square boundary.
 */

export type SpectralPeak = { hz: number; energy: number };
export type SurfaceMode = {
  id: string;
  kind: 'square' | 'radial';
  frequency: number;
  m: number;
  n: number;
  sign: number;
};

const PAIRS = [
  [1, 1], [1, 2], [2, 1], [2, 2], [1, 3], [3, 1], [2, 3], [3, 2],
  [3, 3], [1, 4], [4, 1], [2, 4], [4, 2], [3, 4], [4, 3], [4, 4],
  [1, 5], [5, 1], [2, 5], [5, 2], [3, 5], [5, 3], [5, 5], [3, 6],
  [6, 3], [6, 6], [5, 7], [7, 5], [7, 7], [9, 9],
] as const;

export const SURFACE_MODES: readonly SurfaceMode[] = [
  ...PAIRS.map(([m, n]) => ({
    id: `S${m}.${n}`, kind: 'square' as const,
    frequency: 96 * Math.sqrt((m * m + n * n) / 2), m, n,
    sign: m > n ? -1 : 1,
  })),
  ...Array.from({ length: 6 }, (_, index) => ({
    id: `R${index + 1}`, kind: 'radial' as const,
    frequency: 108 * (index + 1), m: index + 1, n: 0,
    sign: index % 2 ? -1 : 1,
  })),
];

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

/** Local maxima with prominence and log-frequency spacing. Input is the
 * browser analyser's byte spectrum; amplitude is relative, not calibrated. */
export function detectSpectralPeaks(bins: Uint8Array, sampleRate: number, limit = 8): SpectralPeak[] {
  const hzPerBin = sampleRate / (bins.length * 2);
  const first = Math.max(2, Math.ceil(65 / hzPerBin));
  const last = Math.min(bins.length - 3, Math.floor(1900 / hzPerBin));
  const candidates: SpectralPeak[] = [];
  for (let i = first; i <= last; i += 1) {
    const value = bins[i];
    if (value < 34 || value < bins[i - 1] || value <= bins[i + 1]) continue;
    const neighborhood = Math.max(bins[Math.max(0, i - 3)], bins[Math.min(bins.length - 1, i + 3)]);
    const prominence = Math.max(0, value - neighborhood);
    const energy = Math.pow(value / 255, 2.2) * (0.48 + Math.min(1, prominence / 28) * 0.52);
    if (energy < 0.045) continue;
    // A parabolic interpolation reduces bin snapping for sustained notes.
    const left = bins[i - 1], right = bins[i + 1];
    const denominator = left - 2 * value + right;
    const fraction = denominator < -0.001 ? clamp(0.5 * (left - right) / denominator, -0.5, 0.5) : 0;
    candidates.push({ hz: (i + fraction) * hzPerBin, energy });
  }
  candidates.sort((a, b) => b.energy - a.energy);
  const result: SpectralPeak[] = [];
  for (const peak of candidates) {
    if (result.every((other) => Math.abs(Math.log(peak.hz / other.hz)) > 0.048)) result.push(peak);
    if (result.length >= limit) break;
  }
  return result;
}

/** Resonance by frequency proximity. Each peak may excite several nearby
 * modes; the narrow log-frequency bandwidth keeps pitches distinguishable. */
export function modeTargets(peaks: readonly SpectralPeak[], modes = SURFACE_MODES): Float32Array {
  const result = new Float32Array(modes.length);
  for (let i = 0; i < modes.length; i += 1) {
    const mode = modes[i];
    let response = 0;
    for (const peak of peaks) {
      const distance = Math.log(peak.hz / mode.frequency);
      const proximity = Math.exp(-0.5 * Math.pow(distance / 0.075, 2));
      // Higher partials may weakly drive a lower mode, as an artistic mapping.
      const octave = Math.exp(-0.5 * Math.pow(Math.log(peak.hz / (mode.frequency * 2)) / 0.065, 2));
      response += peak.energy * (proximity + octave * 0.16);
    }
    result[i] = Math.min(1, response);
  }
  return result;
}

export class ModalSurface {
  readonly size: number;
  readonly field: Float32Array;
  readonly gradientX: Float32Array;
  readonly gradientY: Float32Array;
  readonly pixels: Uint8Array;
  readonly amplitudes = new Float32Array(SURFACE_MODES.length);
  readonly textureData: Uint8Array;
  private basis: Float32Array[];

  constructor(size = 128) {
    this.size = size;
    const count = size * size;
    this.field = new Float32Array(count);
    this.gradientX = new Float32Array(count);
    this.gradientY = new Float32Array(count);
    this.pixels = new Uint8Array(count * 4);
    this.textureData = this.pixels;
    this.basis = SURFACE_MODES.map((mode) => {
      const values = new Float32Array(count);
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          const u = (x + 0.5) / size, v = (y + 0.5) / size;
          const r = Math.hypot(u - 0.5, v - 0.5) * 1.7;
          values[y * size + x] = mode.kind === 'square'
            ? 2 * Math.sin(mode.m * Math.PI * u) * Math.sin(mode.n * Math.PI * v) * mode.sign
            : Math.cos(mode.m * Math.PI * r) * (1 - 0.25 * r * r) * mode.sign;
        }
      }
      return values;
    });
  }

  /** Attack and release are measured in seconds, independent of frame rate. */
  approach(target: Float32Array, dt: number, persistence = 1) {
    for (let i = 0; i < this.amplitudes.length; i += 1) {
      const old = this.amplitudes[i];
      const wanted = target[i] ?? 0;
      const seconds = wanted > old ? 0.19 : 0.95 * persistence;
      this.amplitudes[i] += (wanted - old) * (1 - Math.exp(-dt / seconds));
    }
  }

  renderField() {
    const count = this.size * this.size;
    const field = this.field;
    field.fill(0);
    let energy = 0;
    for (let mode = 0; mode < this.amplitudes.length; mode += 1) {
      const amplitude = this.amplitudes[mode];
      if (amplitude < 0.006) continue;
      energy += amplitude * amplitude;
      const basis = this.basis[mode];
      for (let i = 0; i < count; i += 1) field[i] += basis[i] * amplitude;
    }
    const scale = 1 / Math.max(0.75, Math.sqrt(energy) * 1.25);
    const size = this.size;
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        const i = y * size + x;
        const value = clamp(field[i] * scale, -1.8, 1.8);
        field[i] = value;
        this.pixels[i * 4] = Math.round((clamp(value, -1, 1) * 0.5 + 0.5) * 255);
        this.pixels[i * 4 + 1] = Math.round(clamp(Math.abs(value) / 1.8, 0, 1) * 255);
        this.pixels[i * 4 + 2] = Math.round(clamp(energy / 3, 0, 1) * 255);
        this.pixels[i * 4 + 3] = 255;
      }
    }
    for (let y = 1; y < size - 1; y += 1) {
      for (let x = 1; x < size - 1; x += 1) {
        const i = y * size + x;
        this.gradientX[i] = (field[i + 1] - field[i - 1]) * 0.5;
        this.gradientY[i] = (field[i + size] - field[i - size]) * 0.5;
      }
    }
  }

  sample(u: number, v: number): [number, number, number] {
    const x = clamp(Math.floor(u * this.size), 1, this.size - 2);
    const y = clamp(Math.floor(v * this.size), 1, this.size - 2);
    const i = y * this.size + x;
    return [this.field[i], this.gradientX[i], this.gradientY[i]];
  }

  active(limit = 6) {
    return SURFACE_MODES.map((mode, index) => ({ ...mode, amplitude: this.amplitudes[index] }))
      .sort((a, b) => b.amplitude - a.amplitude).slice(0, limit);
  }
}
