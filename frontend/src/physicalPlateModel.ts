import type { SpectralPeak } from './modalSurface';

/** Kirchhoff–Love thin plate with simply supported edges on all four sides.
 * Material values are illustrative acrylic estimates, not measurements of a
 * particular object. The mode basis and resonant frequencies are analytical.
 * Source for the plate equation and basis:
 * https://pmc.ncbi.nlm.nih.gov/articles/PMC8457049/
 */
export type PlateParameters = {
  sideMeters: number;
  thicknessMeters: number;
  youngsModulusPa: number;
  densityKgM3: number;
  poissonRatio: number;
  dampingRatio: number;
};

export const DEFAULT_PLATE: PlateParameters = {
  sideMeters: 0.30,
  thicknessMeters: 0.0012,
  youngsModulusPa: 3.2e9,
  densityKgM3: 1180,
  poissonRatio: 0.35,
  dampingRatio: 0.035,
};

export type PlateMode = { m: number; n: number; id: string; hz: number; coupling: number };
type Response = { index: number; re: number; im: number; magnitude: number };
type Driver = { peak: SpectralPeak; candidates: Response[]; score: number };
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

/** f_mn = π/2 sqrt(D/(ρh)) [(m/L)^2 + (n/L)^2],
 * D = Eh³/[12(1-ν²)]. The plate is driven at one off-center point. */
export function plateModes(parameters: PlateParameters, maximumOrder = 10): PlateMode[] {
  const { sideMeters: side, thicknessMeters: h, youngsModulusPa: E,
    densityKgM3: rho, poissonRatio: nu } = parameters;
  const rigidity = E * h ** 3 / (12 * (1 - nu * nu));
  const frequencyFactor = Math.PI / 2 * Math.sqrt(rigidity / (rho * h)) / (side * side);
  const modes: PlateMode[] = [];
  for (let m = 1; m <= maximumOrder; m += 1) {
    for (let n = 1; n <= maximumOrder; n += 1) {
      const coupling = Math.sin(m * Math.PI * 0.37) * Math.sin(n * Math.PI * 0.43);
      modes.push({ m, n, id: `${m}×${n}`, hz: frequencyFactor * (m * m + n * n), coupling });
    }
  }
  return modes;
}

/** Complex frequency response of a damped mode to a harmonic drive. The
 * numerator normalizes the resonant peak to about one for visualization. */
export function modeResponse(mode: PlateMode, driveHz: number, dampingRatio: number): { re: number; im: number } {
  const ratio = driveHz / mode.hz;
  const real = 1 - ratio * ratio;
  const imaginary = 2 * dampingRatio * ratio;
  const denominator = Math.max(real * real + imaginary * imaginary, 1e-8);
  const numerator = 2 * dampingRatio * mode.coupling / denominator;
  return { re: numerator * real, im: -numerator * imaginary };
}

/** A time-averaged vibration-energy field. Each detected partial drives the
 * plate separately. Within each partial the modes interfere as complex
 * phasors; energies of different partials add after time averaging. */
export class PhysicalPlateField {
  readonly size: number;
  readonly intensity: Float32Array;
  readonly gradientX: Float32Array;
  readonly gradientY: Float32Array;
  readonly pixels: Uint8Array;
  private target: Float32Array;
  private real: Float32Array;
  private imaginary: Float32Array;
  private basis: Float32Array[];
  private parameters: PlateParameters;
  private modes: PlateMode[];
  private activeModes: { id: string; hz: number; strength: number }[] = [];
  private driveEnvelope = 0;

  constructor(size = 96, parameters: PlateParameters = DEFAULT_PLATE) {
    this.size = size;
    this.parameters = { ...parameters };
    this.modes = plateModes(parameters);
    const count = size * size;
    this.intensity = new Float32Array(count);
    this.gradientX = new Float32Array(count);
    this.gradientY = new Float32Array(count);
    this.target = new Float32Array(count);
    this.real = new Float32Array(count);
    this.imaginary = new Float32Array(count);
    this.pixels = new Uint8Array(count * 4);
    this.basis = this.modes.map(({ m, n }) => {
      const values = new Float32Array(count);
      for (let y = 0; y < size; y += 1) {
        const sinY = Math.sin(n * Math.PI * (y + 0.5) / size);
        for (let x = 0; x < size; x += 1) {
          values[y * size + x] = Math.sin(m * Math.PI * (x + 0.5) / size) * sinY;
        }
      }
      return values;
    });
  }

  setParameters(parameters: PlateParameters) {
    this.parameters = { ...parameters };
    this.modes = plateModes(parameters);
  }

  getModes() { return this.modes; }
  active(limit = 6) { return this.activeModes.slice(0, limit); }

  step(peaks: readonly SpectralPeak[], dt: number, influence = 1) {
    const count = this.size * this.size;
    this.target.fill(0);
    const modeStrength = new Float32Array(this.modes.length);
    const damping = this.parameters.dampingRatio;
    const drivers: Driver[] = [];
    for (const peak of peaks.slice(0, 8)) {
      if (peak.hz < 40 || peak.hz > 2500 || peak.energy < 0.015) continue;
      const candidates: Response[] = [];
      for (let index = 0; index < this.modes.length; index += 1) {
        const response = modeResponse(this.modes[index], peak.hz, damping);
        const magnitude = Math.hypot(response.re, response.im);
        if (magnitude > 0.009) candidates.push({ index, ...response, magnitude });
      }
      candidates.sort((a, b) => b.magnitude - a.magnitude);
      if (candidates.length) drivers.push({ peak, candidates, score: peak.energy * candidates[0].magnitude });
    }
    // A busy recording contains many partials. The plate responds to all of
    // them, but displaying their full sum would fill most nodal gaps. Favor
    // the strongest coupled resonances so the changing structure stays legible.
    drivers.sort((a, b) => b.score - a.score);
    const strongest = drivers[0]?.score ?? 0;
    let driveLevel = 0;
    for (const [rank, driver] of drivers.slice(0, 3).entries()) {
      if (driver.score < strongest * 0.15) continue;
      this.real.fill(0);
      this.imaginary.fill(0);
      for (const response of driver.candidates.slice(0, 9)) {
        const basis = this.basis[response.index];
        const scale = driver.peak.energy * influence * [1, 0.55, 0.30][rank];
        modeStrength[response.index] += response.magnitude * scale;
        for (let i = 0; i < count; i += 1) {
          this.real[i] += basis[i] * response.re * scale;
          this.imaginary[i] += basis[i] * response.im * scale;
        }
      }
      for (let i = 0; i < count; i += 1) {
        this.target[i] += this.real[i] * this.real[i] + this.imaginary[i] * this.imaginary[i];
      }
      driveLevel = Math.max(driveLevel, driver.peak.energy);
    }
    this.activeModes = this.modes.map((mode, index) => ({ id: mode.id, hz: mode.hz,
      strength: modeStrength[index] })).sort((a, b) => b.strength - a.strength).slice(0, 8);
    let maximum = 0;
    for (let i = 0; i < count; i += 1) maximum = Math.max(maximum, this.target[i]);
    const normalization = Math.max(maximum, 1e-6);
    const level = clamp(driveLevel * influence, 0, 1);
    const driveTau = level > this.driveEnvelope ? 0.12 : 0.7;
    this.driveEnvelope += (level - this.driveEnvelope) * (1 - Math.exp(-dt / driveTau));
    for (let i = 0; i < count; i += 1) {
      // Normalize shape independently of loudness. Quiet passages should
      // preserve their nodal geometry; the green channel carries intensity.
      const target = Math.sqrt(this.target[i] / normalization);
      // The visual field is the slowly moving envelope; grains have their own
      // inertia. The underlying acoustic vibration itself is much faster.
      const tau = target > this.intensity[i] ? 0.13 : 0.58 + 0.24 * (damping / 0.035);
      this.intensity[i] += (target - this.intensity[i]) * (1 - Math.exp(-dt / tau));
      const value = clamp(this.intensity[i], 0, 1);
      this.pixels[i * 4] = Math.round(value * 255);
      this.pixels[i * 4 + 1] = Math.round(this.driveEnvelope * 255);
      this.pixels[i * 4 + 2] = 0;
      this.pixels[i * 4 + 3] = 255;
    }
    const size = this.size;
    for (let y = 1; y < size - 1; y += 1) {
      for (let x = 1; x < size - 1; x += 1) {
        const i = y * size + x;
        this.gradientX[i] = (this.intensity[i + 1] - this.intensity[i - 1]) * size * 0.5;
        this.gradientY[i] = (this.intensity[i + size] - this.intensity[i - size]) * size * 0.5;
      }
    }
  }
}
