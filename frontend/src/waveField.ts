/** Damped 2D wave envelope, fixed 60 Hz, art-directed (units are artistic,
 * not water physics). c = 0.32 canvas-widths/s, CFL ratio 0.34 on the 64 grid.
 * Zero-height boundaries absorb energy via a soft sponge. See the historical
 * `beachDynamics.ts` TravellingWave (unit-tested) — this is the same class
 * extracted as a reusable field so the Flow 04 mode can share it.
 *
 * `data` is a Float32Array laid out RGBA per cell:
 *   r = height h
 *   g = d h / dx (cell width * 0.5)
 *   b = d h / dy
 *   a = velocity
 */
export class TravellingWave {
  readonly size = 64;
  readonly height = new Float32Array(this.size * this.size);
  readonly velocity = new Float32Array(this.size * this.size);
  readonly data = new Float32Array(this.size * this.size * 4);
  private acceleration = new Float32Array(this.size * this.size);

  /** Impulse at (x, y) in canvas units [0, 1]^2, Gaussian radius. */
  impulse(x: number, y: number, force: number, radius = 0.035) {
    const n = this.size;
    for (let iy = 1; iy < n - 1; iy += 1) {
      for (let ix = 1; ix < n - 1; ix += 1) {
        const d2 = (ix / n - x) ** 2 + (iy / n - y) ** 2;
        if (d2 < radius * radius * 12) {
          this.velocity[iy * n + ix] += Math.exp(-d2 / (radius * radius)) * force;
        }
      }
    }
  }

  /** Explicit Euler step of u_tt = c^2 \Delta u - gamma u_t - k u. */
  step(dt: number) {
    const n = this.size, h = this.height, v = this.velocity;
    for (let y = 1; y < n - 1; y += 1) {
      for (let x = 1; x < n - 1; x += 1) {
        const i = y * n + x;
        const edge = Math.min(x, y, n - 1 - x, n - 1 - y) / n;
        this.acceleration[i] = 0.32 * 0.32 * n * n * (h[i - 1] + h[i + 1] + h[i - n] + h[i + n] - 4 * h[i])
          - v[i] * (1.5 + Math.max(0, 0.09 - edge) * 90) - h[i] * 0.9;
      }
    }
    for (let i = 0; i < h.length; i += 1) {
      v[i] = Math.max(-2, Math.min(2, v[i] + this.acceleration[i] * dt));
      h[i] = Math.max(-0.22, Math.min(0.22, h[i] + v[i] * dt));
    }
    for (let y = 1; y < n - 1; y += 1) {
      for (let x = 1; x < n - 1; x += 1) {
        const i = y * n + x;
        this.data[i * 4] = h[i];
        this.data[i * 4 + 1] = (h[i + 1] - h[i - 1]) * n * 0.5;
        this.data[i * 4 + 2] = (h[i + n] - h[i - n]) * n * 0.5;
        this.data[i * 4 + 3] = v[i];
      }
    }
  }

  /** Sample the wave field at canvas UV (x, y), returning the requested channel (0..3). */
  sample(x: number, y: number, channel: number) {
    const n = this.size;
    const ix = Math.max(1, Math.min(n - 2, Math.floor(x * n)));
    const iy = Math.max(1, Math.min(n - 2, Math.floor(y * n)));
    return this.data[(iy * n + ix) * 4 + channel];
  }

  /** Peak absolute height; used for diagnostics and A/B QA. */
  peakHeight() {
    let peak = 0;
    for (let i = 0; i < this.height.length; i += 1) peak = Math.max(peak, Math.abs(this.height[i]));
    return peak;
  }

  /** Peak absolute velocity. */
  peakVelocity() {
    let peak = 0;
    for (let i = 0; i < this.velocity.length; i += 1) peak = Math.max(peak, Math.abs(this.velocity[i]));
    return peak;
  }

  /** Zero the field. */
  reset() { this.height.fill(0); this.velocity.fill(0); this.data.fill(0); }
}