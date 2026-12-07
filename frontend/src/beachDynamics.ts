import type { AudioAnalysis } from './analysis.ts';
import { lowerBound } from './analysis.ts';

export type BeachCues = { opening: number; build: number; release: number; arrive: number; recover: number; spectralChange: number };

/** One editorial transition chosen among measured downbeats. This is spectral
 * novelty, NOT validated phrase/chorus recognition. No track-title conditions. */
export function beachCues(analysis: AudioAnalysis, start: number): BeachCues {
  const after = (time: number) => analysis.downbeats.find(t => t >= time) ?? time;
  const histogram = (from: number, to: number) => {
    const h = new Float32Array(36), curves = analysis.songProfile?.peakCurves;
    if (curves) for (let i = lowerBound(curves.times, from); i < curves.times.length && curves.times[i] < to; i++) {
      for (const p of curves.peaks[i]) {
        const bin = Math.max(0, Math.min(35, Math.floor(Math.log2(p.hz / 65) * 7)));
        h[bin] += p.energy;
      }
    }
    const sum = h.reduce((a, b) => a + b, 0) || 1;
    return h.map(v => v / sum);
  };
  const candidates = analysis.downbeats.filter(t => t >= start + 12 && t <= start + 22);
  let release = after(start + 14), spectralChange = 0;
  for (const time of candidates) {
    const before = histogram(time - 2, time), after = histogram(time, time + 2);
    const novelty = before.reduce((sum, v, i) => sum + Math.abs(v - after[i]), 0);
    if (novelty > spectralChange) { spectralChange = novelty; release = time; }
  }
  // Eight neighboring detected beats define the material's travel time. This
  // does not assume 4/4, constant tempo, or that every downbeat estimate is right.
  const beat = lowerBound(analysis.beats, release + .01);
  const arrive = analysis.beats[beat + 7] ?? release + 3;
  const opening = after(start + 4);
  return { opening: opening - start, build: after(opening + 1) - start,
    release: release - start, arrive: arrive - start, recover: after(arrive + 3) - start, spectralChange };
}

/** Damped 2D wave envelope, fixed 60 Hz. u_tt = c² Δu - γu_t - ku.
 * c=.32 canvas widths/s, a stable CFL ratio .34 on this grid. Zero-height
 * boundaries and a sponge edge absorb energy. Artistic units, not water physics. */
export class TravellingWave {
  readonly size = 64;
  readonly height = new Float32Array(this.size * this.size);
  readonly velocity = new Float32Array(this.size * this.size);
  readonly data = new Float32Array(this.size * this.size * 4);
  private acceleration = new Float32Array(this.size * this.size);

  impulse(x: number, y: number, force: number, radius = .035) {
    const n = this.size;
    for (let iy = 1; iy < n - 1; iy++) for (let ix = 1; ix < n - 1; ix++) {
      const d2 = (ix / n - x) ** 2 + (iy / n - y) ** 2;
      if (d2 < radius * radius * 12) this.velocity[iy * n + ix] += Math.exp(-d2 / (radius * radius)) * force;
    }
  }
  step(dt: number) {
    const n = this.size, h = this.height, v = this.velocity;
    for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
      const i = y * n + x, edge = Math.min(x, y, n - 1 - x, n - 1 - y) / n;
      this.acceleration[i] = .32 ** 2 * n * n * (h[i - 1] + h[i + 1] + h[i - n] + h[i + n] - 4 * h[i])
        - v[i] * (1.5 + Math.max(0, .09 - edge) * 90) - h[i] * .9;
    }
    for (let i = 0; i < h.length; i++) {
      v[i] = Math.max(-2, Math.min(2, v[i] + this.acceleration[i] * dt));
      h[i] = Math.max(-.22, Math.min(.22, h[i] + v[i] * dt));
    }
    for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
      const i = y * n + x;
      this.data[i * 4] = h[i];
      this.data[i * 4 + 1] = (h[i + 1] - h[i - 1]) * n * .5;
      this.data[i * 4 + 2] = (h[i + n] - h[i - n]) * n * .5;
      this.data[i * 4 + 3] = v[i];
    }
  }
  sample(x: number, y: number, channel: number) {
    const n = this.size, ix = Math.max(1, Math.min(n - 2, Math.floor(x * n)));
    const iy = Math.max(1, Math.min(n - 2, Math.floor(y * n)));
    return this.data[(iy * n + ix) * 4 + channel];
  }
}
