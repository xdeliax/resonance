import type { CoverVisualProfile } from './coverProfile';

export type MaterialPalette = {
  ground: string;
  primary: string;
  secondary: string;
  accent: string;
  light: string;
  shadow: string;
  roles: { ground: number; primary: number; secondary: number; accent: number; light: number; shadow: number };
};

type Swatch = { index: number; hex: string; weight: number; light: number; saturation: number; hue: number };

function describe(hex: string, index: number, weight: number): Swatch {
  const value = Number.parseInt(hex.slice(1), 16);
  const r = ((value >> 16) & 255) / 255;
  const g = ((value >> 8) & 255) / 255;
  const b = (value & 255) / 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  const d = max - min;
  const light = (max + min) / 2;
  const saturation = d === 0 ? 0 : d / (1 - Math.abs(2 * light - 1));
  let hue = 0;
  if (d > 0) {
    hue = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    hue = ((hue * 60) % 360 + 360) % 360;
  }
  return { index, hex, weight, light, saturation, hue };
}

function hueDistance(a: Swatch, b: Swatch): number {
  const difference = Math.abs(a.hue - b.hue);
  return Math.min(difference, 360 - difference) / 180;
}

function colorDistance(a: Swatch, b: Swatch): number {
  return Math.abs(a.light - b.light) * 0.42
    + Math.abs(a.saturation - b.saturation) * 0.13
    + hueDistance(a, b) * Math.min(a.saturation, b.saturation) * 0.45;
}

/** Six material roles selected from actual cover swatches. Population matters,
 * but a small hue family may still receive a full, visible accent region. */
export function chooseMaterialPalette(profile: Pick<CoverVisualProfile, 'palette' | 'proportions'>): MaterialPalette {
  const swatches = profile.palette.map((hex, index) => describe(hex, index, profile.proportions[index] ?? 0));
  if (!swatches.length) throw new Error('The cover has no sampled colors.');
  const ground = swatches.reduce((best, color) => color.light < best.light ? color : best);
  const light = swatches.reduce((best, color) =>
    color.light - color.saturation * 0.12 > best.light - best.saturation * 0.12 ? color : best);
  const chromatic = swatches.filter((color) => color.saturation > 0.2 && color.index !== ground.index && color.index !== light.index);
  const vivid = chromatic.filter((color) => color.light > 0.28);
  const candidates = vivid.length >= 3 ? vivid : chromatic.length ? chromatic
    : swatches.filter((color) => color.index !== ground.index && color.index !== light.index);
  const primary = candidates.reduce((best, color) =>
    Math.pow(color.weight + 0.006, 0.22) * (0.4 + color.saturation * 0.6) * (0.45 + color.light)
      > Math.pow(best.weight + 0.006, 0.22) * (0.4 + best.saturation * 0.6) * (0.45 + best.light) ? color : best, candidates[0] ?? light);
  const distinct = (chosen: Swatch[], fallback: Swatch) => {
    const remaining = candidates.filter((color) => !chosen.some((item) => item.index === color.index));
    if (!remaining.length) return fallback;
    return remaining.reduce((best, color) => {
      const score = (item: Swatch) => {
        const distance = Math.min(...chosen.map((prior) => colorDistance(item, prior)));
        const hueNovelty = item.saturation > 0.2 && chosen.every((prior) => prior.saturation > 0.2)
          ? 0.25 * Math.min(...chosen.map((prior) => hueDistance(item, prior)))
            + 0.75 * chosen.reduce((total, prior) => total + hueDistance(item, prior), 0) / chosen.length
          : distance;
        return Math.pow(item.weight + 0.003, 0.13) * (0.35 + item.saturation * 0.65)
          * (0.48 + item.light * 0.52) * (0.08 + hueNovelty * 2.4);
      };
      return score(color) > score(best) ? color : best;
    });
  };
  const secondary = distinct([primary], light);
  const accent = distinct([primary, secondary], ground);
  const shadowCandidates = swatches.filter((color) => ![ground.index, light.index, primary.index,
    secondary.index, accent.index].includes(color.index));
  // A second shade in the secondary hue family adds depth without inventing
  // an unrelated pigment (blue beside cyan for the Strokes cover).
  const shadow = shadowCandidates.reduce((best, color) => {
    const score = (item: Swatch) => (1 - hueDistance(item, secondary))
      * (0.3 + item.saturation * 0.7) * (0.35 + item.light * 0.65)
      * Math.pow(item.weight + 0.004, 0.14);
    return score(color) > score(best) ? color : best;
  }, shadowCandidates[0] ?? ground);
  return {
    ground: ground.hex, primary: primary.hex, secondary: secondary.hex,
    accent: accent.hex, light: light.hex, shadow: shadow.hex,
    roles: { ground: ground.index, primary: primary.index, secondary: secondary.index,
      accent: accent.index, light: light.index, shadow: shadow.index },
  };
}
