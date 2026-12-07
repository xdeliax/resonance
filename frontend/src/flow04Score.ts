/**
 * Flow 04 — an editable, song-specific visual score (panel 04: Flow × Resonance).
 *
 * This file contains only artistic direction, not rendering code. It fixes the
 * palette, the material's dominant movement, and the handful of major
 * compositional changes across the track. It does NOT decide moment-to-moment
 * motion: flow forces, ripples and beats come from the audio mapping in
 * `flow04Motion.ts`.
 *
 * The default score is written for "The Adults Are Talking" (The Strokes,
 * 287.14 s of audio analysed in backend/cache/). Interpretation: youth,
 * freedom, travel, dancing, hope and forward momentum — "boarding a train with
 * wired headphones, the whole world ahead", strongest around 1:20–2:10.
 * Every transition time below is a *measured detected downbeat* from Beat
 * This! (see the backend cache's `downbeats`), not an assumed bar grid. The
 * score reads no song name or hash; a different recording only needs edited
 * phase times.
 */
export type Flow04Color = { r: number; g: number; b: number };

export type Flow04Palette = {
  cream: Flow04Color;
  turquoise: Flow04Color;
  deepTeal: Flow04Color;
  gold: Flow04Color;
  ochre: Flow04Color;
  red: Flow04Color;
  ink: Flow04Color;
};

export type Flow04State = {
  /** 0..1 band density, scaled in the shader (more fine contour lines). */
  bands: number;
  /** 0..1 fine wrinkle amplitude (delicate, panel-02 grain). */
  noiseAmp: number;
  /** 0..1 brightness-driven local detail (edge line density, salt). */
  detail: number;
  /** -1..1 forward current strength; + is rightward "travel", - gathers back. */
  forward: number;
  /** Contour band width multiplier (larger = calmer, fewer bands). */
  bandWidth: number;
  /** 0..1 rate of new material painted onto the persistent accumulation layer. */
  paint: number;
  /** 0..1 pigment grain (salt) visibility. */
  grain: number;
  /** 0..1 warm/cool shift of the palette (toward gold vs. ink). */
  warm: number;
  /** 0..1 saturation. */
  sat: number;
  /** 0..1 overall lightness. */
  value: number;
  /** Flow-field speed, canvas-widths per second (artistic units). */
  flowSpeed: number;
};

export type Flow04Phase = {
  name: string;
  /** Start time in the score's timeline (seconds, from 0). */
  at: number;
  /** Transition duration toward the next phase, seconds (1..8). */
  transition: number;
  state: Flow04State;
};

export type Flow04Score = {
  palette: Flow04Palette;
  /** Duration of the recording this score was written for; a fallback bound. */
  duration: number;
  /** Ordered phases; the first must start at 0; the final phase holds. */
  phases: readonly Flow04Phase[];
};

export function flow04LerpState(a: Flow04State, b: Flow04State, t: number): Flow04State {
  const l = (x: number, y: number) => x + (y - x) * t;
  return {
    bands: l(a.bands, b.bands),
    noiseAmp: l(a.noiseAmp, b.noiseAmp),
    detail: l(a.detail, b.detail),
    forward: l(a.forward, b.forward),
    bandWidth: l(a.bandWidth, b.bandWidth),
    paint: l(a.paint, b.paint),
    grain: l(a.grain, b.grain),
    warm: l(a.warm, b.warm),
    sat: l(a.sat, b.sat),
    value: l(a.value, b.value),
    flowSpeed: l(a.flowSpeed, b.flowSpeed),
  };
}

const smooth01 = (t: number) => { const x = Math.max(0, Math.min(1, t)); return x * x * (3 - 2 * x); };

/** Read the score's continuous envelope at timeline time `t` (seconds).
 *  Returns the interpolated state and the active phase index so the UI can
 *  show which phase name the piece is in. */
export function sampleFlow04Score(score: Flow04Score, t: number): { state: Flow04State; phase: number } {
  const phases = score.phases;
  if (phases.length === 0) {
    return { state: { bands: 0, noiseAmp: 0, detail: 0, forward: 0, bandWidth: 1, paint: 0, grain: 0, warm: 0, sat: 1, value: 1, flowSpeed: 0 }, phase: 0 };
  }
  let i = 0;
  for (let k = 1; k < phases.length; k += 1) {
    if (phases[k].at <= t) i = k;
    else break;
  }
  const current = phases[i];
  const next = phases[i + 1];
  if (!next) return { state: { ...current.state }, phase: i };
  const span = Math.max(0.001, next.at - current.at);
  const into = Math.max(0, Math.min(span, t - current.at));
  const w = smooth01((into - Math.max(0, span - current.transition)) / Math.max(0.001, current.transition));
  return { state: flow04LerpState(current.state, next.state, w), phase: i };
}

/* ------------------------------------------------------------------ */
/* Strokes score                                                       */
/* ------------------------------------------------------------------ */

const cream = { r: 0.949, g: 0.918, b: 0.863 };       // #f2eadc warm cream/parchment
const turquoise = { r: 0.086, g: 0.604, b: 0.690 };   // #169ab0 cerulean
const deepTeal = { r: 0.031, g: 0.408, b: 0.478 };    // #08687a deep teal
const gold = { r: 0.957, g: 0.745, b: 0.173 };        // #f4be2c cadmium gold
const ochre = { r: 0.898, g: 0.639, b: 0.063 };       // #e5a310 warm ochre
const red = { r: 0.851, g: 0.220, b: 0.118 };         // #d9381e crisp vermilion/terracotta
const ink = { r: 0.067, g: 0.075, b: 0.082 };         // #111315 deep charcoal/ink black

/** The Strokes score. Every `at` is a measured downbeat from the backend
 *  cache's `downbeats` (verified against the user's recording), so each
 *  transition lands on a real detected beat — never on an assumed grid. */
export const strokesFlow04Score: Flow04Score = {
  palette: { cream, turquoise, deepTeal, gold, ochre, red, ink },
  duration: 287.14,
  phases: [
    { name: 'HEADPHONES ON', at: 0.0, transition: 8, state: {
      bands: 4, noiseAmp: 0.55, detail: 0.12, forward: 0.12,
      bandWidth: 1.5, paint: 0.35, grain: 0.35, warm: 0.35, sat: 0.85, value: 0.92, flowSpeed: 0.05 } },
    { name: 'FIRST VERSE', at: 1.74, transition: 4.5, state: {
      bands: 7, noiseAmp: 0.6, detail: 0.18, forward: 0.22,
      bandWidth: 1.25, paint: 0.4, grain: 0.4, warm: 0.38, sat: 0.88, value: 0.9, flowSpeed: 0.1 } },
    { name: 'DRIVE', at: 30.12, transition: 4.5, state: {
      bands: 9, noiseAmp: 0.65, detail: 0.24, forward: 0.3,
      bandWidth: 1.1, paint: 0.45, grain: 0.45, warm: 0.48, sat: 0.9, value: 0.9, flowSpeed: 0.14 } },
    { name: 'ANTICIPATION', at: 46.1, transition: 4, state: {
      bands: 11, noiseAmp: 0.7, detail: 0.28, forward: -0.12,
      bandWidth: 1.0, paint: 0.5, grain: 0.5, warm: 0.45, sat: 0.94, value: 0.88, flowSpeed: 0.16 } },
    { name: 'TAUT', at: 64.3, transition: 3.5, state: {
      bands: 12, noiseAmp: 0.75, detail: 0.3, forward: -0.05,
      bandWidth: 0.95, paint: 0.55, grain: 0.55, warm: 0.48, sat: 0.95, value: 0.86, flowSpeed: 0.18 } },
    { name: 'LAUNCH', at: 80.3, transition: 3, state: {
      bands: 16, noiseAmp: 0.8, detail: 0.4, forward: 0.55,
      bandWidth: 0.9, paint: 0.62, grain: 0.62, warm: 0.58, sat: 1, value: 0.88, flowSpeed: 0.24 } },
    { name: 'ROLL', at: 90.48, transition: 3, state: {
      bands: 18, noiseAmp: 0.78, detail: 0.46, forward: 0.55,
      bandWidth: 0.85, paint: 0.64, grain: 0.64, warm: 0.55, sat: 1, value: 0.88, flowSpeed: 0.26 } },
    { name: 'ROLL HIGH', at: 102.12, transition: 3.5, state: {
      bands: 20, noiseAmp: 0.85, detail: 0.52, forward: 0.62,
      bandWidth: 0.8, paint: 0.68, grain: 0.68, warm: 0.55, sat: 1, value: 0.9, flowSpeed: 0.28 } },
    { name: 'SWELL', at: 115.2, transition: 4.5, state: {
      bands: 18, noiseAmp: 0.8, detail: 0.48, forward: 0.4,
      bandWidth: 0.9, paint: 0.62, grain: 0.62, warm: 0.5, sat: 0.97, value: 0.84, flowSpeed: 0.24 } },
    { name: 'BRIDGE', at: 149.38, transition: 4, state: {
      bands: 10, noiseAmp: 0.72, detail: 0.35, forward: -0.1,
      bandWidth: 1.1, paint: 0.52, grain: 0.5, warm: 0.42, sat: 0.95, value: 0.86, flowSpeed: 0.16 } },
    { name: 'ROLL 2 (CREST)', at: 162.48, transition: 4, state: {
      bands: 19, noiseAmp: 0.85, detail: 0.52, forward: 0.62,
      bandWidth: 0.85, paint: 0.66, grain: 0.66, warm: 0.62, sat: 1, value: 0.9, flowSpeed: 0.28 } },
    { name: 'LAST CHORUS', at: 209.76, transition: 4, state: {
      bands: 19, noiseAmp: 0.82, detail: 0.5, forward: 0.6,
      bandWidth: 0.9, paint: 0.66, grain: 0.66, warm: 0.58, sat: 1, value: 0.9, flowSpeed: 0.26 } },
    { name: 'OUTRO', at: 257.74, transition: 5, state: {
      bands: 10, noiseAmp: 0.72, detail: 0.35, forward: -0.08,
      bandWidth: 1.2, paint: 0.48, grain: 0.45, warm: 0.42, sat: 0.9, value: 0.88, flowSpeed: 0.14 } },
    { name: 'TAILOFF', at: 269.38, transition: 8, state: {
      bands: 4, noiseAmp: 0.55, detail: 0.12, forward: -0.05,
      bandWidth: 1.5, paint: 0.3, grain: 0.3, warm: 0.35, sat: 0.8, value: 0.92, flowSpeed: 0.05 } },
  ],
};