import * as THREE from 'three';
import type { MaterialPalette } from './materialPalette';
import { sectionAt, type SongSection, type SongSignature } from './songSignature';

const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

function wrapUnitHue(h: number): number {
  const f = h % 1;
  return f < 0 ? f + 1 : f;
}

function shortestHueDelta(from: number, to: number): number {
  let d = wrapUnitHue(to) - wrapUnitHue(from);
  if (d > 0.5) d -= 1;
  if (d < -0.5) d += 1;
  return d;
}

/**
 * Converts a circle-of-fifths `toneAngle` (radians in [-PI, PI]) into a normalized [0, 1] hue.
 */
export function hueFromToneAngle(toneAngle: number): number {
  let a = toneAngle % (Math.PI * 2);
  if (a < 0) a += Math.PI * 2;
  return wrapUnitHue(a / (Math.PI * 2));
}

/**
 * Measures maximum chromatic saturation across the cover's non-ground palette roles.
 */
export function measureCoverSaturation(palette: MaterialPalette): number {
  const hsl = { h: 0, s: 0, l: 0 };
  let maxSat = 0;
  for (const hex of [palette.primary, palette.secondary, palette.accent, palette.light]) {
    new THREE.Color(hex).getHSL(hsl);
    if (hsl.s > maxSat) maxSat = hsl.s;
  }
  return maxSat;
}

/**
 * Builds a 5-slot shader palette [darkBase, primary, secondary, light, accent]
 * for a given similarity cluster (`motif`) and tonal center.
 * When the cover is colorless (max saturation < 0.16), synthesizes rich synesthetic
 * colors from the song's tonal center (`keyHue`) along the circle of fifths.
 */
export function buildClusterSlots(
  palette: MaterialPalette,
  clusterSlot: number,
  keyHue: number,
  section: SongSection | null,
): { slots: THREE.Color[]; isColorlessCover: boolean; resolvedKeyHue: number } {
  const coverSat = measureCoverSaturation(palette);
  const isColorlessCover = coverSat < 0.16;

  if (isColorlessCover) {
    // Synesthesia fallback: monochrome/B&W covers derive vibrant color families from song key hue.
    const energy = section?.energy ?? 0.45;
    const shift = ((clusterSlot % 3) + 3) % 3;
    const h0 = wrapUnitHue(keyHue + (shift === 0 ? 0 : shift === 1 ? 0.083 : -0.167));
    const h1 = wrapUnitHue(h0 + 0.14);
    const hAccent = wrapUnitHue(h0 + 0.42);
    const sat = 0.58 + energy * 0.24;

    const darkBase = new THREE.Color().setHSL(h0, 0.28, 0.045);
    const p0 = new THREE.Color().setHSL(h0, sat, 0.36 + energy * 0.14);
    const p1 = new THREE.Color().setHSL(h1, sat * 0.85, 0.28 + energy * 0.12);
    const light = new THREE.Color().setHSL(h0, 0.35, 0.72 + energy * 0.12);
    const accent = new THREE.Color().setHSL(hAccent, 0.78, 0.50 + energy * 0.10);

    return {
      slots: [darkBase, p0, p1, light, accent],
      isColorlessCover: true,
      resolvedKeyHue: h0,
    };
  }

  const darkBase = new THREE.Color(palette.ground).lerp(new THREE.Color('#090b0f'), 0.62);
  const roles = [
    new THREE.Color(palette.primary),
    new THREE.Color(palette.secondary),
    new THREE.Color(palette.shadow),
  ];
  const r = ((clusterSlot % 3) + 3) % 3;
  const p0 = roles[r].clone();
  const p1 = roles[(r + 1) % 3].clone();
  const light = new THREE.Color(palette.light);
  const accent = new THREE.Color(palette.accent);

  // Subtle cluster character shaping: higher energy boosts warmth/sat; quiet clusters deepen softly.
  if (section) {
    const eDelta = section.energy - 0.45;
    const hsl = { h: 0, s: 0, l: 0 };
    p0.getHSL(hsl);
    // Optional gentle circle-of-fifths key inflection when song shifts key confidently.
    const keyPull = section.toneConfidence > 0.48
      ? shortestHueDelta(hsl.h, hueFromToneAngle(section.toneAngle)) * 0.12
      : 0;
    p0.setHSL(
      wrapUnitHue(hsl.h + keyPull),
      clamp(hsl.s + eDelta * 0.12, 0.08, 0.96),
      clamp(hsl.l + eDelta * 0.08, 0.14, 0.72),
    );
  }

  const primaryHsl = { h: 0, s: 0, l: 0 };
  p0.getHSL(primaryHsl);
  let resolvedKeyHue = primaryHsl.h;
  if (primaryHsl.s < 0.12) {
    accent.getHSL(primaryHsl);
    resolvedKeyHue = primaryHsl.s >= 0.12 ? primaryHsl.h : keyHue;
  }

  return {
    slots: [darkBase, p0, p1, light, accent],
    isColorlessCover: false,
    resolvedKeyHue,
  };
}

/**
 * 3-Layer Color & Section Engine:
 * - SLOW: continuous smoothed tonal center (4-8 bars) + smoothed energy/brightness -> room hue, lum, sat.
 * - MEDIUM: similarity-clustered section triggers with 1-beat lookahead, 12s (~8-bar) min dwell,
 *   hysteresis/confidence gate, creature ink leading + room following over 2-4 bars (~4.5s).
 * - FAST: onset intensity & rare full-spectrum rainbow peak trigger.
 */
export class FinalColorEngine {
  readonly prevInkSlots: THREE.Color[];
  readonly nextInkSlots: THREE.Color[];
  readonly roomColor = new THREE.Color('#09131e');
  private targetRoomColor = new THREE.Color('#09131e');
  private pendingRoomColor = new THREE.Color('#09131e');

  inkTransitionProgress = 1;
  slowKeyHue = 0.55;
  slowEnergy = 0.18;
  slowBrightness = 0.30;
  resolvedFilmHue = 0.55;
  isColorlessCover = false;

  // Medium section cluster state
  private activeMotif = -1;
  private activeClusterSlot = 0;
  private motifToSlot = new Map<number, number>();
  private nextSlotCursor = 0;
  private lastSectionStart = -1;
  private dwellElapsed = 99;
  private roomDelayTimer = 0;
  private roomDelayPending = false;

  // Fast rainbow peak state (rare on strong hits)
  rainbowFlash = 0;
  private rainbowCooldown = 0;

  constructor(private readonly palette: MaterialPalette) {
    const initial = buildClusterSlots(palette, 0, this.slowKeyHue, null);
    this.prevInkSlots = initial.slots.map((c) => c.clone());
    this.nextInkSlots = initial.slots.map((c) => c.clone());
    this.isColorlessCover = initial.isColorlessCover;
    this.resolvedFilmHue = initial.resolvedKeyHue;
    this.targetRoomColor = this.deriveDarkRoomColor(initial.slots[1], this.slowKeyHue, 0.25, 0.35);
    this.roomColor.copy(this.targetRoomColor);
    this.pendingRoomColor.copy(this.targetRoomColor);
  }

  reset(signature: SongSignature) {
    this.motifToSlot.clear();
    this.nextSlotCursor = 0;
    this.activeMotif = -1;
    this.activeClusterSlot = 0;
    this.lastSectionStart = -1;
    this.dwellElapsed = 99;
    this.roomDelayTimer = 0;
    this.roomDelayPending = false;
    this.inkTransitionProgress = 1;
    this.rainbowFlash = 0;
    this.rainbowCooldown = 0;

    const firstSec = signature.sections[0] ?? null;
    if (firstSec && firstSec.toneConfidence > 0.2) {
      this.slowKeyHue = hueFromToneAngle(firstSec.toneAngle);
    }
    const slot = firstSec ? this.slotForMotif(firstSec.motif) : 0;
    this.activeMotif = firstSec?.motif ?? -1;
    this.activeClusterSlot = slot;
    this.lastSectionStart = firstSec?.start ?? -1;

    const built = buildClusterSlots(this.palette, slot, this.slowKeyHue, firstSec);
    this.isColorlessCover = built.isColorlessCover;
    this.resolvedFilmHue = built.resolvedKeyHue;
    for (let i = 0; i < 5; i += 1) {
      this.prevInkSlots[i].copy(built.slots[i]);
      this.nextInkSlots[i].copy(built.slots[i]);
    }
    const darkRoom = this.deriveDarkRoomColor(built.slots[1], this.slowKeyHue, this.slowEnergy, this.slowBrightness);
    this.roomColor.copy(darkRoom);
    this.targetRoomColor.copy(darkRoom);
    this.pendingRoomColor.copy(darkRoom);
  }

  slotForMotif(motif: number): number {
    const existing = this.motifToSlot.get(motif);
    if (existing !== undefined) return existing;
    const assigned = this.nextSlotCursor % 3;
    this.nextSlotCursor += 1;
    this.motifToSlot.set(motif, assigned);
    return assigned;
  }

  /**
   * Computes darkened, lower-saturation room tint (~35-42% max perceptual luminance cap,
   * ~20%+ darker than electric neon rooms so the creature remains the hero).
   */
  deriveDarkRoomColor(
    sectionPrimary: THREE.Color,
    tonalHue: number,
    smoothedEnergy: number,
    smoothedBrightness: number,
  ): THREE.Color {
    const hsl = { h: 0, s: 0, l: 0 };
    sectionPrimary.getHSL(hsl);

    // For desaturated/B&W covers, derive room tint softly from key hue & keep very dark.
    const hue = this.isColorlessCover
      ? tonalHue
      : wrapUnitHue(hsl.h + shortestHueDelta(hsl.h, tonalHue) * 0.22);

    const satCap = this.isColorlessCover
      ? 0.26 + smoothedBrightness * 0.14
      : clamp(hsl.s * (0.48 + smoothedBrightness * 0.22), 0.14, 0.52);

    // Room luminance strictly capped low (~0.075..0.165 HSL -> dark velvet theater ~35% sRGB peak)
    const lum = this.isColorlessCover
      ? clamp(0.055 + smoothedEnergy * 0.055, 0.04, 0.12)
      : clamp(0.08 + smoothedEnergy * 0.085, 0.06, 0.165);

    return new THREE.Color().setHSL(hue, satCap, lum);
  }

  triggerFastHit(hitStrength: number) {
    // Rare full-spectrum rainbow prism flash strictly on strong peaks/onsets.
    if (hitStrength >= 0.72 && this.rainbowCooldown <= 0) {
      this.rainbowFlash = Math.min(1, 0.68 + (hitStrength - 0.72) * 0.8);
      this.rainbowCooldown = 1.45;
    }
  }

  update(
    dt: number,
    playing: boolean,
    signature: SongSignature,
    playbackTime: number,
    instantEnergy: number,
    instantBrightness: number,
    beatDuration = 0.5,
  ) {
    const stepDt = clamp(dt, 0.001, 0.05);
    const beat = clamp(beatDuration, 0.25, 1.2);
    this.dwellElapsed += stepDt;
    this.rainbowCooldown = Math.max(0, this.rainbowCooldown - stepDt);
    this.rainbowFlash *= Math.exp(-stepDt / 0.14);
    if (this.rainbowFlash < 0.01) this.rainbowFlash = 0;

    // 1. SLOW LAYER (continuous ~4-8 bars = ~10s tonal tau; ~4s energy/brightness tau).
    const lookSection = playing ? sectionAt(signature, playbackTime + beat) : signature.sections[0] ?? null;
    const currentSection = playing ? sectionAt(signature, playbackTime) : signature.sections[0] ?? null;

    if (currentSection && currentSection.toneConfidence > 0.24) {
      const targetHue = hueFromToneAngle(currentSection.toneAngle);
      const hueDiff = shortestHueDelta(this.slowKeyHue, targetHue);
      const slowTonalRate = 1 - Math.exp(-stepDt / 10.0);
      this.slowKeyHue = wrapUnitHue(this.slowKeyHue + hueDiff * slowTonalRate * currentSection.toneConfidence);
    }

    const energyTarget = playing ? clamp(instantEnergy) : 0.18;
    const brightTarget = playing ? clamp(instantBrightness) : 0.30;
    this.slowEnergy += (energyTarget - this.slowEnergy) * (1 - Math.exp(-stepDt / 4.0));
    this.slowBrightness += (brightTarget - this.slowBrightness) * (1 - Math.exp(-stepDt / 3.2));

    // 2. MEDIUM LAYER (section boundaries with 1-beat lookahead, confidence threshold, 12s min dwell).
    if (playing && lookSection && lookSection.start !== this.lastSectionStart) {
      this.lastSectionStart = lookSection.start;
      const targetSlot = this.slotForMotif(lookSection.motif);
      const confidence = Math.max(lookSection.change, lookSection.toneConfidence * 0.75);
      const minDwellSeconds = 12.0; // ~8 bars

      // Hysteresis + confidence + minimum dwell prevents 18s random flip-flops; recurring motifs reuse exact slot.
      if (
        this.dwellElapsed >= minDwellSeconds
        && confidence >= 0.24
        && (lookSection.motif !== this.activeMotif || targetSlot !== this.activeClusterSlot)
      ) {
        this.dwellElapsed = 0;
        this.activeMotif = lookSection.motif;
        this.activeClusterSlot = targetSlot;

        for (let i = 0; i < 5; i += 1) {
          this.prevInkSlots[i].copy(this.nextInkSlots[i]);
        }
        const built = buildClusterSlots(this.palette, targetSlot, this.slowKeyHue, lookSection);
        this.isColorlessCover = built.isColorlessCover;
        this.resolvedFilmHue = built.resolvedKeyHue;
        for (let i = 0; i < 5; i += 1) {
          this.nextInkSlots[i].copy(built.slots[i]);
        }
        // Creature ink leads immediately from nodal lines (~1.5-2 beats).
        this.inkTransitionProgress = 0;

        // Room follows ~1 beat later.
        this.pendingRoomColor.copy(
          this.deriveDarkRoomColor(built.slots[1], this.slowKeyHue, this.slowEnergy, this.slowBrightness),
        );
        this.roomDelayTimer = beat;
        this.roomDelayPending = true;
      }
    }

    // Creature ink bleeds smoothly over ~2 beats.
    if (this.inkTransitionProgress < 1) {
      const bleedSeconds = Math.max(0.75, beat * 2.0);
      this.inkTransitionProgress = Math.min(1, this.inkTransitionProgress + stepDt / bleedSeconds);
    }

    // Room follows ~1 beat after ink, then eases smoothly over 2-4 bars (~4.5s).
    if (this.roomDelayPending) {
      this.roomDelayTimer -= stepDt;
      if (this.roomDelayTimer <= 0) {
        this.roomDelayPending = false;
        this.targetRoomColor.copy(this.pendingRoomColor);
      }
    } else {
      // Continuously blend gentle SLOW-layer luminance/tonal drift into the target room color.
      const slowRoom = this.deriveDarkRoomColor(
        this.nextInkSlots[1],
        this.slowKeyHue,
        this.slowEnergy,
        this.slowBrightness,
      );
      this.targetRoomColor.copy(slowRoom);
    }

    const roomEase = 1 - Math.exp(-stepDt / 4.2); // 2-4 bars smooth transition
    this.roomColor.lerp(this.targetRoomColor, roomEase);

    // Keep film hue anchored on cover hue when colorful, or gently tracking slowKeyHue when colorless.
    if (this.isColorlessCover) {
      const hDiff = shortestHueDelta(this.resolvedFilmHue, this.slowKeyHue);
      this.resolvedFilmHue = wrapUnitHue(this.resolvedFilmHue + hDiff * (1 - Math.exp(-stepDt / 2.5)));
    }
  }
}
