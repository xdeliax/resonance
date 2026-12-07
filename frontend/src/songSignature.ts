import type { AudioAnalysis } from './analysis';
import type { SpectralPeak } from './modalSurface';

export type SongSection = {
  start: number; end: number; bands: [number, number, number];
  energy: number; change: number; toneAngle: number; toneConfidence: number; motif: number;
};

export type SongSignature = {
  version: 1 | 2 | 3; windowSeconds: number; modeWeights: number[];
  sections: SongSection[]; method: string;
  modeCurves?: { times: number[]; bands: number[][] };
  peakCurves?: { times: number[]; peaks: SpectralPeak[][] };
};

export const restingSignature: SongSignature = {
  version: 1, windowSeconds: 6, modeWeights: [0.8, 0.45, 0.6, 0.35, 0.5, 0.3],
  sections: [], method: 'resting surface',
};

export function sectionAt(signature: SongSignature, time: number): SongSection | null {
  const sections = signature.sections;
  let low = 0, high = sections.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (sections[middle].start <= time) low = middle + 1;
    else high = middle;
  }
  return sections[Math.max(0, low - 1)] ?? null;
}

export function signatureFromAnalysis(analysis: AudioAnalysis | null): SongSignature {
  return analysis?.songProfile ?? restingSignature;
}

/** Five-frame-per-second memory; the modal damping blends adjacent frames. */
export function rememberedPeaks(signature: SongSignature, time: number): SpectralPeak[] {
  const curves = signature.peakCurves;
  if (!curves?.times.length || curves.peaks.length !== curves.times.length) return [];
  let low = 0, high = curves.times.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (curves.times[middle] <= time) low = middle + 1;
    else high = middle;
  }
  return curves.peaks[Math.max(0, low - 1)] ?? [];
}

/** Interpolate the full-song spectral memory at the audio player's time. */
export function rememberedModes(signature: SongSignature, time: number, target: Float32Array): boolean {
  const curves = signature.modeCurves;
  if (!curves?.times.length || curves.bands.length !== curves.times.length) return false;
  const times = curves.times;
  let low = 0, high = times.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (times[middle] < time) low = middle + 1;
    else high = middle;
  }
  const next = Math.min(low, times.length - 1);
  const previous = Math.max(0, next - 1);
  const span = times[next] - times[previous];
  const blend = span > 0 ? Math.max(0, Math.min(1, (time - times[previous]) / span)) : 0;
  for (let i = 0; i < 6; i += 1) {
    target[i] = curves.bands[previous][i] * (1 - blend) + curves.bands[next][i] * blend;
  }
  return true;
}
