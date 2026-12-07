import { interpolateCurve, lowerBound, type AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import { PhysicalPlateField } from './physicalPlateModel';
import { MusicChoreography } from './musicMapping';
import { beachCues, TravellingWave, type BeachCues } from './beachDynamics';
import { rememberedModes, rememberedPeaks, signatureFromAnalysis } from './songSignature';

export const BEACH_STEP = 1 / 60;
export const BEACH_NODES = 128;
export const BEACH_GRAINS = 7200;
const TAU = Math.PI * 2;
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const smooth = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (v: number) => { const x = clamp(v); return x * x * (3 - 2 * x); };

/** A local elastic aperture, not a calibrated physical coastline. The existing
 * supported-plate frequency response supplies small-scale forces. */
export class BeachMotion {
  readonly plate = new PhysicalPlateField(48);
  readonly edge = new Float32Array(BEACH_NODES * 4);
  readonly displacement = new Float32Array(BEACH_NODES);
  readonly velocity = new Float32Array(BEACH_NODES);
  readonly positions = new Float32Array(BEACH_GRAINS * 3);
  readonly origins = new Float32Array(BEACH_GRAINS * 2);
  readonly grains = new Float32Array(BEACH_GRAINS * 2);
  readonly sizes = new Float32Array(BEACH_GRAINS);
  readonly alphas = new Float32Array(BEACH_GRAINS);
  readonly music = new MusicChoreography();
  readonly wave = new TravellingWave();
  readonly cues: BeachCues;
  transition = 0;
  remnant = 1;
  complexity = 0;
  release = 0;
  time = 0;
  open = 0;
  bass = 0;
  brightness = 0;
  intensity = 0;
  tension = 0;
  current = 0;
  kick = 0;
  spray = 0;
  beatCount = 0;
  attackCount = 0;
  private lastOnset = 0;
  private cooldown = 0;
  private bandMemory = new Float32Array(6);
  private signature;

  constructor(readonly analysis: AudioAnalysis, readonly start: number) {
    this.signature = signatureFromAnalysis(analysis);
    this.cues = beachCues(analysis, start);
    // Stable grains, never a different random composition on restart.
    let seed = 73471;
    const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
    for (let i = 0; i < BEACH_GRAINS; i++) {
      const u = random();
      // Foam begins at the photograph's shoreline and follows the sweeping edge.
      const x = -.04 + u * .67;
      const y = .09 + .05 * Math.sin(u * 5.1) + u * u * .34;
      this.origins[i * 2] = x;
      this.origins[i * 2 + 1] = y + (random() - .5) * (.014 + .045 * u);
      this.positions[i * 3] = x;
      this.positions[i * 3 + 1] = this.origins[i * 2 + 1];
      this.sizes[i] = .7 + random() * 1.25;
      this.alphas[i] = .35 + random() * .65;
    }
  }

  features(time: number): AudioFeatures {
    const a = this.analysis, c = a.features;
    rememberedModes(this.signature, time, this.bandMemory);
    const before = time - BEACH_STEP;
    const bi = lowerBound(a.beats, before + 1e-6), di = lowerBound(a.downbeats, before + 1e-6);
    const beat = a.beats[bi] <= time, downbeat = a.downbeats[di] <= time;
    const next = lowerBound(a.beats, time + 1e-6), prev = a.beats[next - 1];
    return {
      bass: (this.bandMemory[0] + this.bandMemory[1]) * .5,
      mid: (this.bandMemory[2] + this.bandMemory[3]) * .5,
      high: (this.bandMemory[4] + this.bandMemory[5]) * .5,
      beat: beat ? 1 : 0, beatAge: 10, beatPulse: beat ? 1 : 0, downbeatPulse: downbeat ? 1 : 0,
      beatPhase: prev !== undefined && a.beats[next] > prev ? (time - prev) / (a.beats[next] - prev) : 0,
      rms: interpolateCurve(c.times, c.rms, time), brightness: interpolateCurve(c.times, c.brightness, time),
      onsetStrength: interpolateCurve(c.times, c.onsetStrength, time), playbackTime: time, analysisMapped: true,
      spectralBands: Array.from(this.bandMemory), spectralPeaks: rememberedPeaks(this.signature, time),
    };
  }

  step(influence: number, pointer: { x: number; y: number; force: number } | null = null) {
    const dt = BEACH_STEP;
    this.time += dt;
    const f = this.features(this.start + this.time);
    const m = this.music.update(f, dt, true, influence);
    const onset = Math.max(0, f.onsetStrength - this.lastOnset);
    this.lastOnset = f.onsetStrength;
    this.cooldown = Math.max(0, this.cooldown - dt);
    const attack = onset > .055 && this.cooldown === 0 ? Math.min(1, onset * 4) : 0;
    if (attack) { this.cooldown = .14; this.attackCount++; }
    if (f.beatPulse || f.downbeatPulse) this.beatCount++;
    this.open = ease(this.time / this.cues.opening);
    this.complexity = ease((this.time - this.cues.build) / Math.max(1, this.cues.release - this.cues.build));
    this.transition = ease((this.time - this.cues.release) / Math.max(1, this.cues.arrive - this.cues.release));
    this.remnant = 1 - ease((this.time - this.cues.arrive) / Math.max(1, this.cues.recover - this.cues.arrive));
    const releasing = this.time >= this.cues.release && this.time - dt < this.cues.release;
    this.release = this.time < this.cues.release ? 0 : Math.exp(-(this.time - this.cues.release) / 1.8) * influence;
    const forceScale = influence * (.35 + .65 * this.complexity) * (.55 + .45 * this.remnant);
    const strike = (f.beatPulse * .65 + f.downbeatPulse * .65 + attack * 1.2) * forceScale;
    if (strike) this.wave.impulse(.38 + .20 * f.brightness + this.transition * .12,
      .22 + .14 * f.mid + this.transition * .22, strike * 1.8 * (.75 + .5 * f.rms));
    if (releasing) this.wave.impulse(.48, .40, influence * 4.5, .075);
    if (pointer) this.wave.impulse(pointer.x, pointer.y, pointer.force * .04, .045);
    this.wave.step(dt);
    this.bass = m.bassForce;
    this.brightness = m.fineActivity;
    this.intensity = m.intensity;
    this.tension = smooth(this.tension, ((f.brightness - .5) * .65 + (f.rms - .5) * .45) * influence, 1 - Math.exp(-dt / 3.5));
    this.current = smooth(this.current, (f.mid - f.bass) * .6 * influence + this.tension, 1 - Math.exp(-dt / 2.8));
    this.kick = Math.max(this.kick * Math.exp(-dt * 4.8), (f.beatPulse * .5 + f.downbeatPulse * .6 + attack) * influence);
    this.spray = Math.max(this.spray * Math.exp(-dt * 2.7), (attack + f.beatPulse * .18 + f.downbeatPulse * .35) * influence);
    if (Math.round(this.time / dt) % 2 === 0) this.plate.step(f.spectralPeaks, dt * 2, influence);

    const impulse = (f.beatPulse * .35 + f.downbeatPulse * .65 + attack * .8) * forceScale;
    const angle = -.4 + f.brightness * 2.7 + (f.mid - f.bass) * 1.8;
    for (let i = 0; i < BEACH_NODES; i++) {
      const a = i / BEACH_NODES * TAU;
      const local = Math.exp((Math.cos(a - angle) - 1) * 6);
      this.velocity[i] += impulse * local;
    }
    for (let i = 0; i < BEACH_NODES; i++) {
      const a = i / BEACH_NODES * TAU;
      const neighbors = this.displacement[(i + 1) % BEACH_NODES] + this.displacement[(i + BEACH_NODES - 1) % BEACH_NODES] - 2 * this.displacement[i];
      const target = (this.bass * .032 * Math.sin(a * 2 + this.current * 2) + this.tension * .09 * Math.cos(a * 3) + this.wave.sample(.19 + Math.cos(a) * .35, .49 + Math.sin(a) * .43, 0) * .9);
      this.velocity[i] += ((target - this.displacement[i]) * 48 + neighbors * 270 - this.velocity[i] * 5.8) * dt;
      this.velocity[i] = clamp(this.velocity[i], -1.8, 1.8);
    }
    for (let i = 0; i < BEACH_NODES; i++) {
      this.displacement[i] = clamp(this.displacement[i] + this.velocity[i] * dt, -.16, .16);
      this.edge[i * 4] = this.displacement[i]; this.edge[i * 4 + 1] = this.velocity[i];
      this.edge[i * 4 + 3] = 1;
    }
    const n = this.plate.size;
    for (let i = 0; i < BEACH_GRAINS; i++) {
      const p = i * 3, v = i * 2, x = this.positions[p], y = this.positions[p + 1];
      const sourceX = this.origins[v], sourceY = this.origins[v + 1];
      const u = clamp((sourceX + .04) / .67);
      const ox = smooth(sourceX, .12 + .78 * u, this.transition * .85);
      const oy = smooth(sourceY, .17 + .52 * u + .08 * Math.sin(u * 5), this.transition * .85);
      const cell = clamp(Math.floor(y * n), 1, n - 2) * n + clamp(Math.floor(x * n), 1, n - 2);
      const wake = .3 + .7 * (i % 71) / 70;
      const lift = Math.abs(this.wave.sample(x, y, 3)) * 2.6 * wake;
      let fx = (ox - x) * 2.4 + lift * .34 + this.current * .06;
      let fy = (oy - y) * 2.4 + lift * (.5 + .3 * Math.sin(i * 2.39));
      const wx = this.wave.sample(x, y, 1), wy = this.wave.sample(x, y, 2);
      fx += (-wx - wy * .5) * .055; fy += (-wy + wx * .5) * .055;
      // Same nodal-gradient gathering as Physical Plate; a tangential component
      // gives the grains a current rather than drawing a vibrating plate diagram.
      fx += clamp(-this.plate.gradientX[cell], -4, 4) * .005;
      fy += clamp(-this.plate.gradientY[cell], -4, 4) * .005;
      if (pointer) {
        const dx = x - pointer.x, dy = y - pointer.y;
        const falloff = Math.exp(-(dx * dx + dy * dy) / .006) * pointer.force;
        fx += -dy * falloff * 3; fy += dx * falloff * 3;
      }
      const damping = Math.exp(-dt * 2.7);
      this.grains[v] = clamp(this.grains[v] * damping + fx * dt, -.35, .35);
      this.grains[v + 1] = clamp(this.grains[v + 1] * damping + fy * dt, -.35, .35);
      this.positions[p] += this.grains[v] * dt;
      this.positions[p + 1] += this.grains[v + 1] * dt;
    }
  }
}
