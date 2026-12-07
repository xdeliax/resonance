import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import {
  CHROMA_MODES,
  ChromaSpringTracker,
  evaluateChladniField,
  evaluateChladniGradient,
  harmonicComplexity,
  harmonicTension,
} from './finalSkeleton';
import { FinalColorEngine } from './finalColorEngine';
import { chooseMaterialPalette, type MaterialPalette } from './materialPalette';
import { sectionAt, signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

export const VOID_OUTER_HEX = '#04070b';

export interface PlateMotionTunables {
  // Step 2: Flatten / Inflate (squash, not curl)
  squashMin: number;       // 0.02..0.25 (default 0.04)
  inflateBeats: number;    // 0.5..4.0 (default 1.5)
  deflateBeats: number;    // 2.0..12.0 (default 6.0)
  lookaheadBeats: number;  // 0.0..2.0 (default 1.0)
  hystLow: number;         // 0.10..0.55 (default 0.24)
  hystHigh: number;        // 0.30..0.85 (default 0.50)
  cameraTiltRange: number; // 0.0..1.5 (default 1.0)
  // Step 3: Break diagonal + Rotate with the music
  bRange: number;          // 0.0..0.45 (default 0.30)
  keySmoothingSec: number; // 0.4..4.0 (default 1.5)
  driftSpeed: number;      // 0.0..2.0 (default 1.0 -> ~1 full turn / 24 bars)
  kickDeg: number;         // 0.0..4.0 (default 1.5)
}

export const DEFAULT_PLATE_MOTION_TUNABLES: PlateMotionTunables = {
  squashMin: 0.04,
  inflateBeats: 1.5,
  deflateBeats: 6.0,
  lookaheadBeats: 1.0,
  hystLow: 0.24,
  hystHigh: 0.50,
  cameraTiltRange: 1.0,
  bRange: 0.30,
  keySmoothingSec: 1.5,
  driftSpeed: 1.0,
  kickDeg: 1.5,
};

const MESH_SEGMENTS = 128;
const BAKE_RES = 768;
const GRAIN_GRID_RES = 64;
const GRAIN_COUNT = 5500;
const MAX_PIXEL_RATIO = 1.25;
const LENS_RADIUS = 0.19;
const HISTORY_LEN = 160;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const smoothstepJS = (e0: number, e1: number, x: number) => {
  const t = clamp((x - e0) / Math.max(1e-5, e1 - e0));
  return t * t * (3 - 2 * t);
};

const backdropVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.9999, 1.0);
  }
`;

const backdropFragment = /* glsl */ `
  uniform vec3 uNextPalette[5];
  uniform vec3 uOuterBg;
  uniform float uAspect;
  uniform float uBreathScale;
  uniform float uEnergy;
  varying vec2 vUv;

  float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  void main() {
    // Keep the room glow and shadow aligned with the lower creature framing.
    vec2 center = vec2(0.50, 0.54);
    vec2 d = (vUv - center) * vec2(uAspect, 1.0);
    float dist = length(d);

    // Song-tinted room glow: brightest right behind the creature, fading smoothly into outer #04070b corners.
    vec3 roomTint = mix(uNextPalette[1], uNextPalette[4], 0.22);
    float lum = max(0.08, dot(roomTint, vec3(0.299, 0.587, 0.114)));
    vec3 normTint = roomTint / lum;

    float innerGlow = exp(-dist * dist * 4.2) * (0.16 + 0.14 * uEnergy);
    float midWash = exp(-dist * dist * 1.15) * (0.10 + 0.08 * uEnergy);

    // Protect lower-left text cluster contrast so white NOW PLAYING + title remain crisp on every song.
    float llMask = smoothstep(0.10, 0.95, clamp(1.0 - vUv.x * 1.25, 0.0, 1.0) * clamp(1.0 - vUv.y * 1.35, 0.0, 1.0));
    float contrastGuard = 1.0 - llMask * 0.58;

    vec3 col = uOuterBg + normTint * (innerGlow + midWash) * contrastGuard;

    // Studio contact ambient occlusion + directional key-light offset shadow grounding the creature in the void.
    float shadowScale = 1.0 - (uBreathScale - 1.0) * 2.2;
    vec2 sDir = vec2((d.x - 0.045) / (0.28 * shadowScale), (d.y + 0.17) / 0.18);
    vec2 sContact = vec2(d.x / (0.26 * shadowScale), (d.y + 0.22) / 0.095);
    float dropShadow = exp(-dot(sDir, sDir) * 2.2) * 0.36 + exp(-dot(sContact, sContact) * 3.0) * 0.32;
    col *= (1.0 - clamp(dropShadow, 0.0, 0.58));

    // Full-frame film grain pass over the dark room backdrop.
    col += (hash(gl_FragCoord.xy * 0.85) - 0.5) * 0.016;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/** Shared Chladni 12-mode skeleton, rotation, symmetry break, and surface noise math. */
const skeletonGlsl = /* glsl */ `
  float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
      mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
      f.y
    );
  }
  float fbm(vec2 p) {
    float t = 0.0, w = 0.5;
    for (int i = 0; i < 4; i++) {
      t += noise(p) * w;
      p = mat2(1.62, 1.18, -1.18, 1.62) * p + 11.7;
      w *= 0.5;
    }
    return t;
  }

  vec2 rotateUv(vec2 uv, float angle) {
    vec2 p = uv - 0.5;
    float c = cos(angle);
    float s = sin(angle);
    return vec2(c * p.x - s * p.y, s * p.x + c * p.y) + 0.5;
  }

  vec2 rotateDir(vec2 d, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec2(c * d.x - s * d.y, s * d.x + c * d.y);
  }

  float chladni(float n, float m, vec2 uv, float symB) {
    float pi = 3.14159265;
    return cos(n * pi * uv.x) * cos(m * pi * uv.y) - symB * cos(m * pi * uv.x) * cos(n * pi * uv.y);
  }

  float evalChladniSum(vec2 uv, float amps[12], float symB) {
    float s = 0.0;
    s += amps[0]  * chladni(${CHROMA_MODES[0][0]}.0,  ${CHROMA_MODES[0][1]}.0,  uv, symB);
    s += amps[1]  * chladni(${CHROMA_MODES[1][0]}.0,  ${CHROMA_MODES[1][1]}.0,  uv, symB);
    s += amps[2]  * chladni(${CHROMA_MODES[2][0]}.0,  ${CHROMA_MODES[2][1]}.0,  uv, symB);
    s += amps[3]  * chladni(${CHROMA_MODES[3][0]}.0,  ${CHROMA_MODES[3][1]}.0,  uv, symB);
    s += amps[4]  * chladni(${CHROMA_MODES[4][0]}.0,  ${CHROMA_MODES[4][1]}.0,  uv, symB);
    s += amps[5]  * chladni(${CHROMA_MODES[5][0]}.0,  ${CHROMA_MODES[5][1]}.0,  uv, symB);
    s += amps[6]  * chladni(${CHROMA_MODES[6][0]}.0,  ${CHROMA_MODES[6][1]}.0,  uv, symB);
    s += amps[7]  * chladni(${CHROMA_MODES[7][0]}.0,  ${CHROMA_MODES[7][1]}.0,  uv, symB);
    s += amps[8]  * chladni(${CHROMA_MODES[8][0]}.0,  ${CHROMA_MODES[8][1]}.0,  uv, symB);
    s += amps[9]  * chladni(${CHROMA_MODES[9][0]}.0,  ${CHROMA_MODES[9][1]}.0,  uv, symB);
    s += amps[10] * chladni(${CHROMA_MODES[10][0]}.0, ${CHROMA_MODES[10][1]}.0, uv, symB);
    s += amps[11] * chladni(${CHROMA_MODES[11][0]}.0, ${CHROMA_MODES[11][1]}.0, uv, symB);
    return s;
  }

  vec3 chladniGrad(float n, float m, vec2 uv, float symB) {
    float pi = 3.14159265;
    float np = n * pi;
    float mp = m * pi;
    float cnx = cos(np * uv.x);
    float snx = sin(np * uv.x);
    float cmx = cos(mp * uv.x);
    float smx = sin(mp * uv.x);
    float cny = cos(np * uv.y);
    float sny = sin(np * uv.y);
    float cmy = cos(mp * uv.y);
    float smy = sin(mp * uv.y);
    return vec3(
      cnx * cmy - symB * cmx * cny,
      -np * snx * cmy + symB * mp * smx * cny,
      -mp * cnx * smy + symB * np * cmx * sny
    );
  }

  vec3 evalChladniSumWithGrad(vec2 uv, float amps[12], float symB) {
    vec3 s = vec3(0.0);
    s += amps[0]  * chladniGrad(${CHROMA_MODES[0][0]}.0,  ${CHROMA_MODES[0][1]}.0,  uv, symB);
    s += amps[1]  * chladniGrad(${CHROMA_MODES[1][0]}.0,  ${CHROMA_MODES[1][1]}.0,  uv, symB);
    s += amps[2]  * chladniGrad(${CHROMA_MODES[2][0]}.0,  ${CHROMA_MODES[2][1]}.0,  uv, symB);
    s += amps[3]  * chladniGrad(${CHROMA_MODES[3][0]}.0,  ${CHROMA_MODES[3][1]}.0,  uv, symB);
    s += amps[4]  * chladniGrad(${CHROMA_MODES[4][0]}.0,  ${CHROMA_MODES[4][1]}.0,  uv, symB);
    s += amps[5]  * chladniGrad(${CHROMA_MODES[5][0]}.0,  ${CHROMA_MODES[5][1]}.0,  uv, symB);
    s += amps[6]  * chladniGrad(${CHROMA_MODES[6][0]}.0,  ${CHROMA_MODES[6][1]}.0,  uv, symB);
    s += amps[7]  * chladniGrad(${CHROMA_MODES[7][0]}.0,  ${CHROMA_MODES[7][1]}.0,  uv, symB);
    s += amps[8]  * chladniGrad(${CHROMA_MODES[8][0]}.0,  ${CHROMA_MODES[8][1]}.0,  uv, symB);
    s += amps[9]  * chladniGrad(${CHROMA_MODES[9][0]}.0,  ${CHROMA_MODES[9][1]}.0,  uv, symB);
    s += amps[10] * chladniGrad(${CHROMA_MODES[10][0]}.0, ${CHROMA_MODES[10][1]}.0, uv, symB);
    s += amps[11] * chladniGrad(${CHROMA_MODES[11][0]}.0, ${CHROMA_MODES[11][1]}.0, uv, symB);
    return s;
  }

  vec2 warpSkeletonUv(vec2 uv, float flowT, float warpAmount) {
    float wx = fbm(uv * 2.5 + vec2(flowT * 0.22, -flowT * 0.16)) - 0.5;
    float wy = fbm(uv * 2.5 + vec2(-flowT * 0.17 + 5.3, flowT * 0.20 + 2.1)) - 0.5;
    return clamp(uv + vec2(wx, wy) * (0.065 * warpAmount), 0.0, 1.0);
  }

  // Smooth contour distance field: < 0.80 inside, >= 0.80 outside (restrained organic shape when inflated).
  float evalBodyContourDist(vec2 uv, float inflation) {
    float easeI = inflation * inflation * (3.0 - 2.0 * inflation);
    vec2 p = uv * 2.0 - 1.0;
    float plateDist = length(p);

    float waist = 1.0 + 0.12 * sin(p.y * 2.6 + 0.55) - 0.08 * p.y;
    vec2 q = vec2(p.x / waist + 0.05 * sin(p.y * 1.9 - 0.4), p.y * 0.96 - 0.035 * p.x);
    float edgeWarp = (fbm(uv * 2.9 + vec2(1.7, -0.9)) - 0.5) * 0.12;
    float creatureDist = length(q) + edgeWarp;
    return mix(plateDist, creatureDist, easeI);
  }
`;

/** 768x768 single-pass analytical Chladni bake: R=warpedField, G=gradX, B=gradY, A=contourDist */
const bakeVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const bakeFragment = /* glsl */ `
  uniform float uAmps[12];
  uniform float uFlowTime;
  uniform float uInflation;
  uniform float uSymmetryB;
  uniform float uPatternAngle;
  varying vec2 vUv;

  ${skeletonGlsl}

  void main() {
    float easeI = uInflation * uInflation * (3.0 - 2.0 * uInflation);
    float warpAmount = smoothstep(0.04, 0.85, easeI);

    // Step 3: rotate coordinates BEFORE domain warp and Chladni sum (1-pass analytical gradient).
    vec2 rotUv = rotateUv(vUv, uPatternAngle);
    vec2 warpedUv = warpSkeletonUv(rotUv, uFlowTime, warpAmount);
    vec3 fg = evalChladniSumWithGrad(warpedUv, uAmps, uSymmetryB);
    vec2 grad = rotateDir(fg.yz, -uPatternAngle);
    float contourDist = evalBodyContourDist(vUv, uInflation);
    gl_FragColor = vec4(fg.x, grad.x, grad.y, contourDist);
  }
`;

const bodyPosGlsl = /* glsl */ `
  vec3 evalBodyPosFromTex(
    vec2 uv,
    sampler2D fieldTex,
    float breathScale,
    float swellStrength,
    float timeVal,
    float bassMass,
    float inflation,
    float squashMin
  ) {
    vec2 p = uv * 2.0 - 1.0;
    vec4 tex = texture2D(fieldTex, uv);
    float edgeDist = tex.a;
    // Gentle mesh falloff prevents triangle stair-stepping along the crisp per-pixel edge bevel.
    float mask = 1.0 - smoothstep(0.60, 0.86, edgeDist);
    float field = tex.r * mask;

    float easeI = inflation * inflation * (3.0 - 2.0 * inflation);
    float zScale = mix(squashMin, 1.0, easeI);

    float r = length(p);
    float ang = atan(p.y, p.x);
    float waveA = sin(ang * 2.0 + timeVal * 0.44) * cos(ang * 3.0 - timeVal * 0.31);
    float waveB = sin(ang * 5.0 - timeVal * 0.37 + 1.4) * 0.45;
    float rimTaper = smoothstep(0.20, 0.86, r) * mask * easeI;
    // Step 2: Cap radial morph strictly at baseline proportions so it never swells past original silhouette.
    float radialMorph = clamp(
      1.0 + rimTaper * (waveA * 0.018 + waveB * 0.008 + bassMass * 0.010 + clamp(tex.r, -1.0, 1.0) * 0.008),
      0.97,
      1.018
    );

    float dome = cos(clamp(r * 1.12, 0.0, 1.570796)) * 0.52;
    float drapeFold = sin(p.x * 2.4 - p.y * 1.8 + 0.6) * 0.13 * mask * easeI;
    float creaseIndent = (1.0 - smoothstep(0.0, 0.065, abs(field))) * 0.075 * mask;

    float x = ((p.x * 1.48 + sin(p.y * 2.2 + drapeFold * 1.8) * 0.07 * mask * easeI) * radialMorph) * mix(1.0, breathScale, easeI);
    float y = ((p.y * 1.54 + cos(p.x * 2.0 - drapeFold * 1.5) * 0.05 * mask * easeI) * radialMorph + 0.03 * easeI) * mix(1.0, breathScale, easeI);
    // Step 2: Squash geometry cleanly along view axis (z_scale = lerp(squashMin, 1.0, easeInOut(I))).
    float z = (dome + drapeFold + field * swellStrength * 0.65 - creaseIndent) * zScale * mix(1.0, breathScale, easeI);
    return vec3(x, y, z);
  }
`;

const bodyVertex = /* glsl */ `
  uniform sampler2D uFieldTex;
  uniform float uBreathScale;
  uniform float uSwellStrength;
  uniform float uTime;
  uniform float uBassMass;
  uniform float uInflation;
  uniform float uSquashMin;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vBodyMask;

  ${bodyPosGlsl}

  void main() {
    vUv = uv;
    float edgeDist = texture2D(uFieldTex, uv).a;
    vBodyMask = 1.0 - smoothstep(0.73, 0.82, edgeDist);

    vec3 pos = evalBodyPosFromTex(uv, uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass, uInflation, uSquashMin);
    float eps = 0.014;
    vec3 px = evalBodyPosFromTex(uv + vec2(eps, 0.0), uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass, uInflation, uSquashMin);
    vec3 py = evalBodyPosFromTex(uv + vec2(0.0, eps), uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass, uInflation, uSquashMin);
    vNormal = normalize(cross(px - pos, py - pos));
    if (vNormal.z < 0.0) vNormal = -vNormal;

    vWorldPos = pos;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
  }
`;

const bodyFragment = /* glsl */ `
  uniform sampler2D uFieldTex;
  uniform float uAmps[12];
  uniform vec3 uPrevPalette[5]; // [0]=darkBase, [1]=primary, [2]=secondary, [3]=light, [4]=accent
  uniform vec3 uNextPalette[5];
  uniform float uTransitionProgress;

  uniform float uTime;
  uniform float uFlowTime;
  uniform float uEnergy;
  uniform float uBrightness;
  uniform float uLoudnessScale;
  uniform float uBandDensity;
  uniform float uKeyHue;
  uniform float uRainbowFlash;
  uniform float uInflation;
  uniform float uSymmetryB;
  uniform float uPatternAngle;
  uniform vec2 uLensPos;
  uniform float uLensActive;
  uniform vec2 uResolution;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vBodyMask;

  ${skeletonGlsl}

  vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
  }

  vec3 applyAmplitudeContourBands(
    vec3 skin,
    float amp,
    float keyHue,
    float loudnessScale,
    float bandDensity,
    float rainbowFlash,
    float fresnel
  ) {
    float thickness = 0.10 + amp * loudnessScale;
    float phase = thickness * bandDensity;
    vec3 rawCos = 0.5 + 0.5 * cos(6.2831853 * (phase + vec3(0.0, 0.33, 0.67)));

    float ringWave = dot(rawCos, vec3(0.32, 0.48, 0.20));
    float band = smoothstep(0.54, 0.86, ringWave);

    float hueOffset = sin(6.2831853 * (phase + 0.10)) * (60.0 / 360.0);
    float limitedHue = fract(keyHue + hueOffset);
    float fullHue = fract(keyHue + phase * 1.15);
    float finalHue = mix(limitedHue, fullHue, clamp(rainbowFlash, 0.0, 1.0));
    float sat = clamp(0.48 + loudnessScale * 0.34 + rainbowFlash * 0.20, 0.40, 0.96);
    vec3 hueBand = mix(hsv2rgb(vec3(limitedHue, sat, 0.90)), rawCos * 0.95, clamp(rainbowFlash * 0.85, 0.0, 0.85));
    if (rainbowFlash < 0.01) {
      hueBand = hsv2rgb(vec3(finalHue, sat, 0.90));
    }

    float ampGate = smoothstep(0.055, 0.22, amp);
    float loudGate = smoothstep(0.24, 1.05, loudnessScale + rainbowFlash * 0.45);
    float bandStrength = ampGate * loudGate * (0.38 + 0.62 * fresnel) * (1.0 + rainbowFlash * 0.35);

    vec3 sculpted = skin * (1.0 - (1.0 - band) * bandStrength * 0.18);
    return sculpted + hueBand * (band * bandStrength * 0.48);
  }

  // Crisp Flow-Study ink rotated strictly with the field; tight inside lobes at I=0, flowing as I rises.
  vec3 evalCrispInk(vec3 pal[5], vec2 inkUv, float field, vec2 gradDir, float flowT, float easeI) {
    float inkDrift = mix(0.015, 0.11, easeI);
    vec2 ridgeFlow = inkUv - gradDir * (field * inkDrift) + vec2(-gradDir.y, gradDir.x) * (flowT * 0.09 * easeI);
    float m1 = fbm(ridgeFlow * 3.4 + vec2(flowT * 0.14 * easeI, -flowT * 0.10 * easeI));
    float m2 = fbm(ridgeFlow * 6.8 - vec2(m1 * 1.15) + vec2(-flowT * 0.12 * easeI, flowT * 0.15 * easeI));

    vec3 col = pal[0];

    float swellLo = mix(0.11, 0.08, easeI);
    float swellHi = mix(0.20, 0.25, easeI);
    float swell = smoothstep(swellLo, swellHi, abs(field));
    float b1Edge = mix(0.025, 0.05, easeI);
    float band1 = smoothstep(0.42, 0.42 + b1Edge, m1 * (0.42 + 0.20 * easeI) + swell * (0.58 - 0.20 * easeI));
    col = mix(col, pal[1], band1 * 0.92);

    float band2 = smoothstep(0.54, 0.54 + b1Edge, m2 * (0.52 + 0.18 * easeI) + swell * (0.48 - 0.18 * easeI));
    col = mix(col, pal[2], band2 * 0.92);

    float bandLight = smoothstep(0.69, 0.74, m1 * 0.50 + swell * 0.50);
    col = mix(col, pal[3], bandLight * 0.68);

    float accentSeam = smoothstep(0.63, 0.67, m2) * (1.0 - smoothstep(0.72, 0.76, m2)) * swell;
    col = mix(col, pal[4], accentSeam * 0.95);

    return col;
  }

  void main() {
    vec2 res = max(vec2(1.0), uResolution);
    vec2 screenUv = gl_FragCoord.xy / res;
    float aspect = res.x / res.y;
    float lensDist = length(vec2((screenUv.x - uLensPos.x) * aspect, screenUv.y - uLensPos.y));
    float inLens = (1.0 - smoothstep(${(LENS_RADIUS - 0.008).toFixed(4)}, ${LENS_RADIUS.toFixed(4)}, lensDist)) * uLensActive;

    float easeI = uInflation * uInflation * (3.0 - 2.0 * uInflation);

    vec4 baked = texture2D(uFieldTex, vUv);
    float fieldRaw = baked.r;
    vec2 fieldGrad = baked.gb;
    float edgeDist = baked.a;
    float ew = max(fwidth(edgeDist), 0.0028);
    float edgeFeather = mix(0.014, 0.030, easeI);
    float crispAlpha = 1.0 - smoothstep(0.80 - ew * 1.4, 0.80 + edgeFeather + ew * 1.8, edgeDist);
    float bodyMask = 1.0 - smoothstep(0.74, 0.815, edgeDist);

    if (crispAlpha < 0.015 && inLens < 0.02) discard;

    float gradMag = length(fieldGrad);
    vec2 gradDir = gradMag > 0.001 ? fieldGrad / gradMag : vec2(0.0, 1.0);

    float field = fieldRaw * bodyMask;
    float sd = abs(fieldRaw) / max(gradMag, 0.22);

    // Sculpted 3D normal: deformed mesh + smooth lobe relief + crisp crease bevel + tight perimeter lip curvature.
    float crease = 1.0 - smoothstep(0.0, 0.020, sd);
    vec2 rimDir = normalize(vUv * 2.0 - 1.0 + vec2(1e-4));
    float rimBevel = smoothstep(0.64, 0.805, edgeDist);
    vec3 N = normalize(
      vNormal
      + vec3(gradDir * (fieldRaw >= 0.0 ? 1.0 : -1.0), 0.0) * crease * (0.28 + 0.16 * easeI)
      + vec3(gradDir * (fieldRaw * 0.09 * easeI), 0.0)
      + vec3(rimDir * (rimBevel * (0.48 + 0.36 * easeI)), 0.0)
    );
    vec3 V = normalize(cameraPosition - vWorldPos);

    vec3 keyLight = normalize(vec3(0.54, 0.68, 0.82));
    float diff = clamp(dot(N, keyLight), 0.0, 1.0);
    float fresnel = pow(max(0.0001, 1.0 - abs(dot(N, V))), 3.4);

    // Step 3: rotate ink coordinates & gradient by uPatternAngle so ink rotates cleanly with the skeleton.
    vec2 inkUv = rotateUv(vUv, uPatternAngle);
    vec2 inkGradDir = rotateDir(gradDir, uPatternAngle);
    vec3 prevSkin = evalCrispInk(uPrevPalette, inkUv, field, inkGradDir, uFlowTime, easeI);
    vec3 nextSkin = evalCrispInk(uNextPalette, inkUv, field, inkGradDir, uFlowTime, easeI);

    float waveFront = uTransitionProgress * 0.62;
    float frontJitter = (fbm(inkUv * 4.5) - 0.5) * 0.045;
    float transitionMask = uTransitionProgress >= 0.999
      ? 1.0
      : (uTransitionProgress <= 0.001 ? 0.0 : (1.0 - smoothstep(waveFront - 0.015, waveFront + 0.012, sd + frontJitter)));
    vec3 skin = mix(prevSkin, nextSkin, transitionMask);

    skin *= (1.0 - crease * (0.24 + 0.14 * easeI));

    // At I=0, show crisp structural Chladni lines uniformly across the plate; as I rises, localize with organic mask.
    float orgRegion = smoothstep(0.53, 0.68, fbm(inkUv * 1.85 + vec2(uTime * 0.03 * easeI, -uTime * 0.025 * easeI)));
    float regionMask = mix(1.0, orgRegion, easeI);
    float lineWidth = mix(0.0032, mix(0.0018, 0.0052, clamp(uEnergy, 0.0, 1.0)), easeI);
    float fw = max(fwidth(sd), 0.0009);
    float line = (1.0 - smoothstep(lineWidth, lineWidth + fw * 1.4, sd)) * regionMask * bodyMask;
    vec3 ridgePaletteTint = mix(uNextPalette[1], uNextPalette[3], 0.52);
    vec3 lineCol = mix(uNextPalette[0] * 0.48, ridgePaletteTint, 0.34 + 0.38 * uBrightness);
    vec3 plateLineCol = mix(ridgePaletteTint, vec3(0.92, 0.90, 0.84), 0.52);
    skin = mix(skin, mix(plateLineCol, lineCol, easeI), line * mix(0.86, 0.36 + 0.36 * uEnergy, easeI));

    float tooth = noise(inkUv * (240.0 + uBrightness * 260.0));
    float sharpSpec = pow(max(0.0001, diff), 4.2 + uBrightness * 14.0);
    // Keep plate reading bright & crisp top-down at I=0; smoothly shift into rich sculpted shading + deep rim shadow as I rises.
    float rimAmbientOcc = 1.0 - rimBevel * (1.0 - diff) * (0.28 + 0.32 * easeI);
    float lightCurve = mix(0.86 + 0.14 * diff, 0.24 + 0.76 * pow(max(0.0001, diff), 1.22), easeI);
    skin *= lightCurve * rimAmbientOcc * (0.95 + (tooth - 0.5) * (0.06 + 0.12 * uBrightness));
    skin += uNextPalette[3] * sharpSpec * (0.05 + 0.12 * uBrightness) * easeI;

    // Tight studio rim highlight on key-lit edge (avoid grey haze on shadowed underside).
    vec3 rimTint = mix(uNextPalette[1], uNextPalette[3], 0.58);
    skin += rimTint * fresnel * (0.14 + 0.86 * diff) * (0.20 + 0.18 * uEnergy) * easeI;

    float amp = abs(field);
    skin = applyAmplitudeContourBands(skin, amp, uKeyHue, uLoudnessScale * (0.25 + 0.75 * easeI), uBandDensity, uRainbowFlash, fresnel);

    float maxCh = max(skin.r, max(skin.g, skin.b));
    skin /= (0.94 + maxCh * 0.24);

    vec3 finalCol = skin;

    // Reveal Lens math runs ONLY on pixels inside the active cursor circle, rotated identically with uPatternAngle & uSymmetryB.
    if (inLens > 0.01) {
      vec2 lensUv = rotateUv(vUv, uPatternAngle);
      float eps = 0.004;
      float unwarpedField = evalChladniSum(lensUv, uAmps, uSymmetryB);
      float ufx = evalChladniSum(rotateUv(vUv + vec2(eps, 0.0), uPatternAngle), uAmps, uSymmetryB)
                - evalChladniSum(rotateUv(vUv - vec2(eps, 0.0), uPatternAngle), uAmps, uSymmetryB);
      float ufy = evalChladniSum(rotateUv(vUv + vec2(0.0, eps), uPatternAngle), uAmps, uSymmetryB)
                - evalChladniSum(rotateUv(vUv - vec2(0.0, eps), uPatternAngle), uAmps, uSymmetryB);
      float unwarpedSd = abs(unwarpedField) / max(length(vec2(ufx, ufy) / (2.0 * eps)), 0.22);

      vec3 lensCol = vec3(0.032, 0.038, 0.048);
      float gridX = abs(fract(lensUv.x * 10.0) - 0.5);
      float gridY = abs(fract(lensUv.y * 10.0) - 0.5);
      float gridLine = 1.0 - smoothstep(0.0, 0.032, min(gridX, gridY));
      lensCol += vec3(0.08, 0.13, 0.16) * gridLine;

      float lfw = max(fwidth(unwarpedSd), 0.0014);
      float cleanNodal = 1.0 - smoothstep(0.0045, 0.0045 + lfw * 1.5, unwarpedSd);
      float cleanHarmonic = 1.0 - smoothstep(0.0025, 0.0025 + lfw * 1.2, abs(abs(unwarpedField) - 0.30) * 0.35);
      lensCol = mix(lensCol, uNextPalette[1] * 0.75 + 0.22, cleanHarmonic * 0.32);
      lensCol = mix(lensCol, vec3(0.95, 0.93, 0.88), cleanNodal * 0.96);
      finalCol = mix(skin, lensCol, inLens);
    }

    float bezel = 1.0 - smoothstep(0.0, 0.0045, abs(lensDist - ${(LENS_RADIUS - 0.002).toFixed(4)}));
    finalCol = mix(finalCol, vec3(0.94, 0.92, 0.86), bezel * uLensActive * 0.92);

    finalCol += (hash(gl_FragCoord.xy * 0.85) - 0.5) * 0.015;

    float alpha = max(crispAlpha, inLens * 0.96);
    gl_FragColor = vec4(clamp(finalCol, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const grainVertex = /* glsl */ `
  uniform sampler2D uFieldTex;
  uniform float uBreathScale;
  uniform float uSwellStrength;
  uniform float uTime;
  uniform float uBassMass;
  uniform float uInflation;
  uniform float uSquashMin;
  uniform float uPixels;
  uniform float uBrightness;
  uniform float uEnergy;

  attribute vec3 aSeed;
  attribute float aPigment;

  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  ${bodyPosGlsl}

  void main() {
    vec2 uv = position.xy;
    float burstLift = clamp(position.z, 0.0, 1.5);
    vec4 tex = texture2D(uFieldTex, uv);
    float edgeDist = tex.a;
    float bodyMask = 1.0 - smoothstep(0.74, 0.815, edgeDist);
    float field = tex.r * bodyMask;

    float easeI = uInflation * uInflation * (3.0 - 2.0 * uInflation);
    float sandSettled = 1.0 - smoothstep(0.05, 0.32, uInflation);

    vec2 bp = uv * 2.0 - 1.0;
    float waist = 1.0 + 0.22 * sin(bp.y * 2.6 + 0.55) - 0.14 * bp.y;
    vec2 bq = vec2(bp.x / waist + 0.09 * sin(bp.y * 1.9 - 0.4), bp.y * 0.92 - 0.06 * bp.x);
    float bodyDist = mix(length(bp), length(bq), easeI);

    // Keep spores tightly embracing the crisp silhouette instead of spraying messy clouds far outside.
    float haloAlpha = 1.0 - smoothstep(0.75, 0.87, edgeDist);
    float mask = clamp(max(bodyMask, haloAlpha * (0.35 + 0.45 * burstLift) * easeI), 0.0, 1.0) * haloAlpha;

    vec3 bodyPos = evalBodyPosFromTex(uv, uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass, uInflation, uSquashMin);
    bodyPos.z += 0.014 + burstLift * 0.22 * (0.15 + 0.85 * easeI);
    bodyPos.xy += bq * (burstLift * 0.032 * easeI);

    vec4 mvPos = modelViewMatrix * vec4(bodyPos, 1.0);
    // When I < 0.3, emphasize specks settled tightly onto the nodal sand lines (nearNode sharpens).
    float nearNode = 1.0 - smoothstep(0.012, mix(0.30, 0.14, sandSettled), abs(field));
    float liftGlow = clamp(burstLift * 1.15, 0.0, 0.48);
    float baseVisibility = mix(0.20 + 0.54 * nearNode + 0.18 * uEnergy + liftGlow, 0.08 + 0.85 * nearNode, sandSettled * 0.72);
    vAlpha = mask * clamp(baseVisibility * (0.48 + 0.42 * uBrightness + liftGlow * 0.38 + sandSettled * 0.25), 0.08, 0.86);
    vPigment = aPigment;
    vSeed = aSeed.x;

    gl_Position = projectionMatrix * mvPos;
    gl_PointSize = clamp((0.82 + aSeed.z * 1.15 + burstLift * 0.85 * easeI) * (uPixels / 820.0) * (4.4 / max(2.2, -mvPos.z)), 0.75, 3.0);
  }
`;

const grainFragment = /* glsl */ `
  uniform vec3 uGrainColors[4];
  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float wobble = 0.14 * sin(atan(p.y, p.x) * 3.0 + vSeed * 19.0);
    float r = length(p) + wobble;
    if (r > 0.88 || vAlpha < 0.02) discard;
    int idx = int(vPigment + 0.5);
    vec3 col = uGrainColors[0];
    for (int i = 0; i < 4; i++) if (idx == i) col = uGrainColors[i];
    float edge = 1.0 - smoothstep(0.55, 0.88, r);
    gl_FragColor = vec4(col, vAlpha * edge);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/**
 * Mode: FINAL — One Fused Living Organism + Flatten/Inflate Squash + Diagonal Break & Musical Rotation.
 */
export class FinalArtwork {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(42, 1, 0.1, 30);

  private bakeTarget: THREE.WebGLRenderTarget;
  private bakeScene = new THREE.Scene();
  private bakeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private bakeGeometry = new THREE.PlaneGeometry(2, 2);
  private bakeMaterial: THREE.ShaderMaterial;

  private backdropGeometry = new THREE.PlaneGeometry(2, 2);
  private backdropMaterial: THREE.ShaderMaterial;
  private bodyGeometry = new THREE.PlaneGeometry(2, 2, MESH_SEGMENTS, MESH_SEGMENTS);
  private bodyMaterial: THREE.ShaderMaterial;

  private grainGeometry = new THREE.BufferGeometry();
  private grainMaterial: THREE.ShaderMaterial;
  private grainUv = new Float32Array(GRAIN_COUNT * 3);
  private grainVel = new Float32Array(GRAIN_COUNT * 2);
  private grainVelZ = new Float32Array(GRAIN_COUNT);
  private grainSeed = new Float32Array(GRAIN_COUNT * 3);
  private pendingGrainBurst = 0;
  private grainFieldGrid = new Float32Array(GRAIN_GRID_RES * GRAIN_GRID_RES * 3);
  private grainGridDirty = true;
  private gridSymmetryB = 1.0;

  private lensCanvas: HTMLCanvasElement;
  private lensCtx: CanvasRenderingContext2D;

  private tracker = new ChromaSpringTracker();
  private palette: MaterialPalette;
  private colorEngine: FinalColorEngine;
  private tempoEstimates: { timeSeconds: number; bpm: number }[] = [];

  private signature: SongSignature = signatureFromAnalysis(null);
  private rmsTimes: number[] = [];
  private rmsValues: number[] = [];
  private rmsLow = 0.02;
  private rmsHigh = 0.25;

  private audioSource?: AudioSource;
  private settings: ArtworkSettings;
  private tunables: PlateMotionTunables = { ...DEFAULT_PLATE_MOTION_TUNABLES };

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private flowTime = 0;
  private paused = false;
  private disposed = false;

  // Step 2: Flatten / Inflate state
  private inflationPos = 0.0;
  private inflationVel = 0.0;
  private targetInflation = 0.0;
  private sectionLatchedHigh = false;
  private historyAccum = 0;
  private inflationHistory: { i: number; target: number }[] = [];

  // Step 3: Diagonal break (B) + Musical rotation (keyAngle + drift + kick)
  private smoothTension = 0.0;
  private smoothTilt = 1.0;
  private symmetryB = 1.0;

  private keyAnglePos = 0.0;
  private keyAngleVel = 0.0;
  private targetKeyAngle = 0.0;
  private driftAngle = 0.0;
  private kickPos = 0.0;
  private kickVel = 0.0;
  private patternAngle = 0.0;
  private prevPatternAngle = 0.0;

  // Body & FPS state
  private breathScalePos = 1.0;
  private breathScaleVel = 0;
  private breathTarget = 1.0;

  private bassMass = 0;
  private energy = 0;
  private brightness = 0.25;
  private iridescence = 0;
  private loudnessScale = 0.16;
  private grainScatter = 0;
  private lastOnset = 0;
  private onsetCooldown = 0;
  private lastDownbeat = 0;
  private prevAmpsSnapshot = new Float32Array(12);

  private fpsAccum = 0;
  private fpsFrames = 0;
  private displayedFps = 60;
  private showFps = false;

  // Reveal Lens state
  private lensPos = new THREE.Vector2(0.5, 0.5);
  private lensTarget = 0;
  private lensActive = 0;
  private pointerInside = false;
  private hoverOutline = Array.from({ length: 64 }, () => new THREE.Vector2());
  private hoverPoint = new THREE.Vector3();

  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(private host: HTMLElement, profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.palette = chooseMaterialPalette(profile);
    this.colorEngine = new FinalColorEngine(this.palette);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setClearColor(VOID_OUTER_HEX);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.setAttribute(
      'aria-label',
      'Fused organism sculpture driven by chroma Chladni skeleton, cover ink marbling, and onset iridescence',
    );
    this.renderer.domElement.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;';
    host.appendChild(this.renderer.domElement);

    this.bakeTarget = new THREE.WebGLRenderTarget(BAKE_RES, BAKE_RES, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    });
    this.bakeMaterial = new THREE.ShaderMaterial({
      vertexShader: bakeVertex,
      fragmentShader: bakeFragment,
      uniforms: {
        uAmps: { value: this.tracker.amps },
        uFlowTime: { value: 0 },
        uInflation: { value: this.inflationPos },
        uSymmetryB: { value: this.symmetryB },
        uPatternAngle: { value: this.patternAngle },
      },
      depthTest: false,
      depthWrite: false,
    });
    const bakeQuad = new THREE.Mesh(this.bakeGeometry, this.bakeMaterial);
    bakeQuad.frustumCulled = false;
    this.bakeScene.add(bakeQuad);

    this.backdropMaterial = new THREE.ShaderMaterial({
      vertexShader: backdropVertex,
      fragmentShader: backdropFragment,
      uniforms: {
        uNextPalette: { value: this.colorEngine.nextInkSlots.map((c) => c.clone()) },
        uOuterBg: { value: new THREE.Color(VOID_OUTER_HEX) },
        uAspect: { value: 1.6 },
        uBreathScale: { value: 1.0 },
        uEnergy: { value: 0 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const backdrop = new THREE.Mesh(this.backdropGeometry, this.backdropMaterial);
    backdrop.frustumCulled = false;
    backdrop.renderOrder = -2;
    this.scene.add(backdrop);

    this.bodyMaterial = new THREE.ShaderMaterial({
      vertexShader: bodyVertex,
      fragmentShader: bodyFragment,
      uniforms: {
        uFieldTex: { value: this.bakeTarget.texture },
        uAmps: { value: this.tracker.amps },
        uBreathScale: { value: 1.0 },
        uSwellStrength: { value: 0.18 },
        uFlowTime: { value: 0 },
        uTime: { value: 0 },
        uBassMass: { value: 0.14 },
        uEnergy: { value: 0 },
        uBrightness: { value: 0.25 },
        uLoudnessScale: { value: 0.16 },
        uBandDensity: { value: 2.4 },
        uKeyHue: { value: this.colorEngine.resolvedFilmHue },
        uRainbowFlash: { value: 0 },
        uInflation: { value: this.inflationPos },
        uSquashMin: { value: this.tunables.squashMin },
        uSymmetryB: { value: this.symmetryB },
        uPatternAngle: { value: this.patternAngle },
        uPrevPalette: { value: this.colorEngine.prevInkSlots.map((c) => c.clone()) },
        uNextPalette: { value: this.colorEngine.nextInkSlots.map((c) => c.clone()) },
        uTransitionProgress: { value: 1 },
        uLensPos: { value: this.lensPos },
        uLensActive: { value: 0 },
        uResolution: { value: new THREE.Vector2(1280, 800) },
      },
      transparent: true,
      depthTest: true,
      depthWrite: true,
      side: THREE.DoubleSide,
    });
    const body = new THREE.Mesh(this.bodyGeometry, this.bodyMaterial);
    body.frustumCulled = false;
    body.renderOrder = 0;
    this.scene.add(body);

    let s = 0x42c9b117;
    const rand = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const pigments = new Float32Array(GRAIN_COUNT);
    for (let i = 0; i < GRAIN_COUNT; i += 1) {
      this.grainUv[i * 3] = 0.08 + rand() * 0.84;
      this.grainUv[i * 3 + 1] = 0.08 + rand() * 0.84;
      this.grainUv[i * 3 + 2] = 0;
      this.grainSeed[i * 3] = rand();
      this.grainSeed[i * 3 + 1] = rand();
      this.grainSeed[i * 3 + 2] = rand();
      const p = rand();
      pigments[i] = p < 0.36 ? 0 : p < 0.68 ? 1 : p < 0.88 ? 2 : 3;
    }
    this.grainGeometry.setAttribute('position', new THREE.BufferAttribute(this.grainUv, 3).setUsage(THREE.DynamicDrawUsage));
    this.grainGeometry.setAttribute('aSeed', new THREE.BufferAttribute(this.grainSeed, 3));
    this.grainGeometry.setAttribute('aPigment', new THREE.BufferAttribute(pigments, 1));

    this.grainMaterial = new THREE.ShaderMaterial({
      vertexShader: grainVertex,
      fragmentShader: grainFragment,
      uniforms: {
        uFieldTex: { value: this.bakeTarget.texture },
        uBreathScale: { value: 1.0 },
        uSwellStrength: { value: 0.18 },
        uTime: { value: 0 },
        uBassMass: { value: 0.14 },
        uInflation: { value: this.inflationPos },
        uSquashMin: { value: this.tunables.squashMin },
        uPixels: { value: 760 },
        uBrightness: { value: 0.25 },
        uEnergy: { value: 0 },
        uGrainColors: {
          value: [
            this.colorEngine.nextInkSlots[3].clone(),
            this.colorEngine.nextInkSlots[2].clone(),
            this.colorEngine.nextInkSlots[1].clone(),
            this.colorEngine.nextInkSlots[4].clone(),
          ],
        },
      },
      transparent: true,
      depthTest: true,
      depthWrite: false,
    });
    const grains = new THREE.Points(this.grainGeometry, this.grainMaterial);
    grains.frustumCulled = false;
    grains.renderOrder = 1;
    this.scene.add(grains);

    this.lensCanvas = document.createElement('canvas');
    this.lensCanvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;display:block;';
    const lCtx = this.lensCanvas.getContext('2d');
    if (!lCtx) throw new Error('2D lens overlay failed.');
    this.lensCtx = lCtx;
    host.appendChild(this.lensCanvas);

    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave);
    this.observer = new ResizeObserver(this.onResize);
    this.observer.observe(host);
    this.resize();
  }

  private onPointerMove = (e: PointerEvent) => {
    const r = this.renderer.domElement.getBoundingClientRect();
    if (!r.width || !r.height) return;
    this.lensPos.set(
      clamp((e.clientX - r.left) / r.width),
      clamp(1 - (e.clientY - r.top) / r.height),
    );
    this.pointerInside = true;
  };

  private onPointerLeave = () => {
    this.pointerInside = false;
    this.lensTarget = 0;
  };

  private updateLensHover(dt: number) {
    this.lensTarget = 0;
    if (this.pointerInside) {
      const w = this.host.clientWidth, h = this.host.clientHeight;
      const mx = this.lensPos.x * w, my = this.lensPos.y * h;
      this.camera.updateMatrixWorld();
      const tunables = this.tunables ?? DEFAULT_PLATE_MOTION_TUNABLES;
      const iPos = this.inflationPos ?? 1;
      const easeI = iPos * iPos * (3 - 2 * iPos);
      const zScale = tunables.squashMin + (1 - tunables.squashMin) * easeI;
      const breath = 1 + (this.breathScalePos - 1) * easeI;

      for (let i = 0; i < this.hoverOutline.length; i += 1) {
        const angle = (i / this.hoverOutline.length) * Math.PI * 2;
        const cx = Math.cos(angle), cy = Math.sin(angle);
        let lo = 0, hi = Math.min(1 / Math.max(Math.abs(cx), 0.001), 1 / Math.max(Math.abs(cy), 0.001));
        for (let j = 0; j < 12; j += 1) {
          const r = (lo + hi) * 0.5, x = cx * r, y = cy * r;
          const waist = 1 + 0.12 * Math.sin(y * 2.6 + 0.55) - 0.08 * y;
          const dCrest = Math.hypot(x / waist + 0.05 * Math.sin(y * 1.9 - 0.4), y * 0.96 - 0.035 * x);
          const d = r * (1 - easeI) + dCrest * easeI;
          if (d < 0.83) lo = r; else hi = r;
        }
        const r = (lo + hi) * 0.5, x = cx * r, y = cy * r;
        const mask = 1 - smoothstepJS(0.66, 0.88, 0.83);
        const drape = Math.sin(x * 2.4 - y * 1.8 + 0.6) * 0.13 * mask * easeI;
        const waveA = Math.sin(angle * 2 + this.elapsed * 0.44) * Math.cos(angle * 3 - this.elapsed * 0.31);
        const waveB = Math.sin(angle * 5 - this.elapsed * 0.37 + 1.4) * 0.45;
        const morph = clamp(
          1 + smoothstepJS(0.20, 0.86, r) * mask * easeI * (waveA * 0.018 + waveB * 0.008 + this.bassMass * 0.010),
          0.97,
          1.018,
        );
        this.hoverPoint.set(
          (x * 1.48 + Math.sin(y * 2.2 + drape * 1.8) * 0.07 * mask * easeI) * morph * breath,
          ((y * 1.54 + Math.cos(x * 2 - drape * 1.5) * 0.05 * mask * easeI) * morph + 0.03 * easeI) * breath,
          (Math.cos(Math.min(r * 1.12, Math.PI * 0.5)) * 0.52 + drape) * zScale * breath,
        ).project(this.camera);
        this.hoverOutline[i].set((this.hoverPoint.x + 1) * 0.5 * w, (this.hoverPoint.y + 1) * 0.5 * h);
      }

      let inside = false, distanceSquared = Infinity;
      for (let i = 0, j = this.hoverOutline.length - 1; i < this.hoverOutline.length; j = i++) {
        const a = this.hoverOutline[j], b = this.hoverOutline[i];
        if ((a.y > my) !== (b.y > my) && mx < ((b.x - a.x) * (my - a.y)) / (b.y - a.y) + a.x) inside = !inside;
        const dx = b.x - a.x, dy = b.y - a.y;
        const t = clamp(((mx - a.x) * dx + (my - a.y) * dy) / Math.max(dx * dx + dy * dy, 0.0001));
        distanceSquared = Math.min(distanceSquared, (mx - a.x - t * dx) ** 2 + (my - a.y - t * dy) ** 2);
      }
      const margin = clamp(h * 0.025, 12, 28);
      this.lensTarget = inside || distanceSquared <= margin * margin ? 1 : 0;
    }
    this.lensActive += (this.lensTarget - this.lensActive) * (1 - Math.exp(-dt * 14));
    this.bodyMaterial.uniforms.uLensActive.value = this.lensActive;
  }

  setAudioSource(source?: AudioSource) {
    this.audioSource = source;
  }

  setAnalysis(analysis: AudioAnalysis | null) {
    this.signature = signatureFromAnalysis(analysis);
    this.tempoEstimates = analysis?.tempoEstimates ?? [];
    this.rmsTimes = analysis?.features?.times ?? [];
    this.rmsValues = analysis?.features?.rms ?? [];
    if (this.rmsValues.length > 8) {
      const sorted = [...this.rmsValues].sort((a, b) => a - b);
      this.rmsLow = sorted[Math.floor(sorted.length * 0.12)] ?? 0.02;
      this.rmsHigh = Math.max(this.rmsLow + 0.04, sorted[Math.floor(sorted.length * 0.88)] ?? 0.25);
    } else {
      this.rmsLow = 0.02;
      this.rmsHigh = 0.25;
    }

    // Seed resting key orientation immediately from section 0 if confident.
    const firstSec = sectionAt(this.signature, 0);
    if (firstSec && firstSec.toneConfidence >= 0.28) {
      const snapped = Math.round(firstSec.toneAngle / (Math.PI / 6)) * (Math.PI / 6);
      this.targetKeyAngle = snapped;
      this.keyAnglePos = snapped;
      this.patternAngle = snapped + this.driftAngle + this.kickPos;
      this.prevPatternAngle = this.patternAngle;
    }

    this.colorEngine.reset(this.signature);
    this.grainGridDirty = true;
    const prevUniforms = this.bodyMaterial.uniforms.uPrevPalette.value as THREE.Color[];
    const nextUniforms = this.bodyMaterial.uniforms.uNextPalette.value as THREE.Color[];
    const bgUniforms = this.backdropMaterial.uniforms.uNextPalette.value as THREE.Color[];
    for (let i = 0; i < 5; i += 1) {
      prevUniforms[i].copy(this.colorEngine.prevInkSlots[i]);
      nextUniforms[i].copy(this.colorEngine.nextInkSlots[i]);
      bgUniforms[i].copy(this.colorEngine.nextInkSlots[i]);
    }
  }

  /** Section-level energy averaged over ~2-4 bars (~4s window) with song-relative normalization. */
  private sectionEnergyAt(time: number): number {
    const sec = sectionAt(this.signature, time);
    const secEnergy = sec?.energy ?? 0.35;
    if (!this.rmsTimes.length || this.rmsValues.length !== this.rmsTimes.length) {
      return secEnergy;
    }
    const winHalf = 2.0;
    let sum = 0;
    let count = 0;
    const tStart = Math.max(0, time - winHalf);
    const tEnd = time + winHalf;
    // Sample ~16 points smoothly across the 4-second window using binary search start.
    let lo = 0;
    let hi = this.rmsTimes.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.rmsTimes[mid] < tStart) lo = mid + 1;
      else hi = mid;
    }
    const stride = Math.max(1, Math.floor((this.rmsTimes.length / 400)));
    for (let idx = lo; idx < this.rmsTimes.length && this.rmsTimes[idx] <= tEnd; idx += stride) {
      const norm = clamp((this.rmsValues[idx] - this.rmsLow) / Math.max(1e-4, this.rmsHigh - this.rmsLow));
      sum += norm;
      count += 1;
    }
    const avgRms = count > 0 ? sum / count : secEnergy;
    return clamp(avgRms * 0.65 + secEnergy * 0.35);
  }

  private bpmAt(time: number): number {
    if (!this.tempoEstimates.length) return 120;
    let bpm = this.tempoEstimates[0].bpm;
    for (let i = 0; i < this.tempoEstimates.length; i += 1) {
      if (this.tempoEstimates[i].timeSeconds <= time) bpm = this.tempoEstimates[i].bpm;
      else break;
    }
    return bpm;
  }

  setSettings(settings: ArtworkSettings) {
    this.settings = { ...settings };
  }

  setPlateMotionTunables(tunables: Partial<PlateMotionTunables>) {
    this.tunables = { ...this.tunables, ...tunables };
  }

  setPaused(paused: boolean) {
    this.paused = paused;
  }

  setShowFps(visible: boolean) {
    this.showFps = visible;
  }

  private resize = () => {
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);

    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();

    this.lensCanvas.width = Math.round(w * dpr);
    this.lensCanvas.height = Math.round(h * dpr);
    this.lensCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pixelW = this.renderer.domElement.width;
    const pixelH = this.renderer.domElement.height;
    (this.bodyMaterial.uniforms.uResolution.value as THREE.Vector2).set(pixelW, pixelH);
    this.backdropMaterial.uniforms.uAspect.value = w / h;
    this.grainMaterial.uniforms.uPixels.value = pixelH;

    this.bakeField();
    this.renderer.render(this.scene, this.camera);
  };

  private bakeField() {
    this.bakeMaterial.uniforms.uFlowTime.value = this.flowTime;
    this.bakeMaterial.uniforms.uInflation.value = this.inflationPos;
    this.bakeMaterial.uniforms.uSymmetryB.value = this.symmetryB;
    this.bakeMaterial.uniforms.uPatternAngle.value = this.patternAngle;
    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.bakeTarget);
    this.renderer.render(this.bakeScene, this.bakeCamera);
    this.renderer.setRenderTarget(prevTarget);
  }

  private rebuildGrainGridIfNeeded() {
    const amps = this.tracker.amps;
    let delta = Math.abs(this.symmetryB - this.gridSymmetryB) * 4.0;
    for (let i = 0; i < 12; i += 1) {
      delta += Math.abs(amps[i] - this.prevAmpsSnapshot[i]);
    }
    if (!this.grainGridDirty && delta < 0.008) return;
    this.grainGridDirty = false;
    this.gridSymmetryB = this.symmetryB;
    this.prevAmpsSnapshot.set(amps);

    const N = GRAIN_GRID_RES;
    const inv = 1 / (N - 1);
    for (let y = 0; y < N; y += 1) {
      const v = y * inv;
      for (let x = 0; x < N; x += 1) {
        const u = x * inv;
        const idx = (y * N + x) * 3;
        this.grainFieldGrid[idx] = evaluateChladniField(amps, u, v, this.symmetryB);
        const [gx, gy] = evaluateChladniGradient(amps, u, v, this.symmetryB);
        this.grainFieldGrid[idx + 1] = gx;
        this.grainFieldGrid[idx + 2] = gy;
      }
    }
  }

  private stepGrains(dt: number) {
    this.rebuildGrainGridIfNeeded();
    const easeI = this.inflationPos * this.inflationPos * (3 - 2 * this.inflationPos);
    const sandSettled = 1 - smoothstepJS(0.05, 0.32, this.inflationPos);

    const damping = Math.exp(-dt * (3.0 + (1 - this.energy) * 1.4 + sandSettled * 2.0));
    const zDamping = Math.exp(-dt * (4.0 + sandSettled * 6.0));
    const audioWake = 0.25 + 0.75 * smoothstepJS(0.08, 0.45, this.energy + this.iridescence);
    // When I < 0.3, gather specks cleanly onto nodal lines as visible sand; relax into mist as I rises.
    const attract = (0.054 * (0.45 + 0.65 * this.energy) * audioWake) * (1 + sandSettled * 2.4);

    const N = GRAIN_GRID_RES;
    const maxIdx = N - 1;
    const grid = this.grainFieldGrid;
    const burst = this.pendingGrainBurst * (0.2 + 0.8 * easeI);
    this.pendingGrainBurst = 0;

    // Step 3: rotate spores coherently with patternAngle so sand & halo turn with the pattern.
    const dAngle = this.patternAngle - this.prevPatternAngle;
    this.prevPatternAngle = this.patternAngle;
    const dc = Math.cos(-dAngle);
    const ds = Math.sin(-dAngle);
    const rc = Math.cos(this.patternAngle);
    const rs = Math.sin(this.patternAngle);

    for (let i = 0; i < GRAIN_COUNT; i += 1) {
      const o3 = i * 3;
      const o2 = i * 2;
      let u = this.grainUv[o3];
      let v = this.grainUv[o3 + 1];
      let z = this.grainUv[o3 + 2];
      let vz = this.grainVelZ[i];

      if (Math.abs(dAngle) > 1e-6) {
        const pu = u - 0.5;
        const pv = v - 0.5;
        u = dc * pu - ds * pv + 0.5;
        v = ds * pu + dc * pv + 0.5;
      }

      const bpx = u * 2 - 1;
      const bpy = v * 2 - 1;
      const waist = 1.0 + 0.22 * Math.sin(bpy * 2.6 + 0.55) - 0.14 * bpy;
      const qx = bpx / waist + 0.09 * Math.sin(bpy * 1.9 - 0.4);
      const qy = bpy * 0.92 - 0.06 * bpx;
      const bodyDist = Math.hypot(bpx, bpy) * (1 - easeI) + Math.hypot(qx, qy) * easeI;

      const s0 = this.grainSeed[o3];
      const s1 = this.grainSeed[o3 + 1];
      const s2 = this.grainSeed[o3 + 2];

      let vx = this.grainVel[o2];
      let vy = this.grainVel[o2 + 1];

      if (bodyDist > 0.96 || u < 0.03 || u > 0.97 || v < 0.03 || v > 0.97) {
        const ang = s0 * 6.28318 + this.elapsed * 1.7 + i * 0.013;
        const rad = Math.sqrt(s1) * (0.28 + 0.12 * sandSettled);
        u = 0.5 + Math.cos(ang) * rad;
        v = 0.5 + Math.sin(ang) * rad;
        vx = 0;
        vy = 0;
        vz = 0;
        z = 0;
      }

      // Rotate mesh UV into unrotated plate space to sample the 64x64 cached field+gradient grid.
      const lu = rc * (u - 0.5) - rs * (v - 0.5) + 0.5;
      const lv = rs * (u - 0.5) + rc * (v - 0.5) + 0.5;

      const gxCoord = clamp(lu, 0, 1) * maxIdx;
      const gyCoord = clamp(lv, 0, 1) * maxIdx;
      const x0 = Math.min(maxIdx - 1, Math.max(0, gxCoord | 0));
      const y0 = Math.min(maxIdx - 1, Math.max(0, gyCoord | 0));
      const tx = gxCoord - x0;
      const ty = gyCoord - y0;
      const itx = 1 - tx;
      const ity = 1 - ty;

      const i00 = (y0 * N + x0) * 3;
      const i10 = i00 + 3;
      const i01 = i00 + N * 3;
      const i11 = i01 + 3;

      const w00 = itx * ity;
      const w10 = tx * ity;
      const w01 = itx * ty;
      const w11 = tx * ty;

      const field = grid[i00] * w00 + grid[i10] * w10 + grid[i01] * w01 + grid[i11] * w11;
      const gxPlate = grid[i00 + 1] * w00 + grid[i10 + 1] * w10 + grid[i01 + 1] * w01 + grid[i11 + 1] * w11;
      const gyPlate = grid[i00 + 2] * w00 + grid[i10 + 2] * w10 + grid[i01 + 2] * w01 + grid[i11 + 2] * w11;

      // Chain rule R(-angle) * grad_plate maps gradient cleanly back to mesh UV space.
      const gx = rc * gxPlate + rs * gyPlate;
      const gy = -rs * gxPlate + rc * gyPlate;

      if (burst > 0.01) {
        const gLen = Math.hypot(gx, gy);
        const nx = gLen > 0.01 ? gx / gLen : Math.cos(s0 * 62.83);
        const ny = gLen > 0.01 ? gy / gLen : Math.sin(s0 * 62.83);
        const side = s1 > 0.5 ? 1 : -1;
        const rLen = Math.max(0.08, bodyDist);
        const rx = qx / rLen;
        const ry = qy / rLen;
        const scatterAng = s0 * 62.83 + this.elapsed * 7.1;

        const kick = (0.45 + s2 * 0.90) * burst * 0.34;
        vx += (nx * side * 0.54 + rx * 0.28 + Math.cos(scatterAng) * 0.22) * kick;
        vy += (ny * side * 0.54 + ry * 0.28 + Math.sin(scatterAng) * 0.22) * kick;
        vz += (0.35 + s2 * 0.65) * burst * 1.05;
      }

      const insideFactor = Math.max(0, 1 - Math.max(0, bodyDist - 0.68) / 0.14);
      const settleBoost = 1.0 + Math.min(1.4, z * 1.6);
      const scale = clamp(-field / (gx * gx + gy * gy + 0.05), -2.4, 2.4);
      const scatterAng = s0 * 62.83 + this.elapsed * 2.4;

      const swirlGain = 1 - sandSettled * 0.88;
      const quietDrift = (1 - audioWake) * 0.014 * swirlGain;
      const rLen = Math.max(0.08, bodyDist);
      const outX = (qx / rLen) * (quietDrift + (1 - insideFactor) * 0.022 * swirlGain);
      const outY = (qy / rLen) * (quietDrift + (1 - insideFactor) * 0.022 * swirlGain);

      const fx = scale * gx * attract * settleBoost * insideFactor
        - gy * 0.007 * swirlGain * (s0 - 0.5)
        + outX
        + Math.cos(scatterAng) * this.grainScatter * 0.06 * swirlGain;
      const fy = scale * gy * attract * settleBoost * insideFactor
        + gx * 0.007 * swirlGain * (s0 - 0.5)
        + outY
        + Math.sin(scatterAng) * this.grainScatter * 0.06 * swirlGain;

      vx = clamp(vx * damping + fx * dt, -0.78, 0.78);
      vy = clamp(vy * damping + fy * dt, -0.78, 0.78);
      const nu = u + vx * dt;
      const nv = v + vy * dt;

      vz = vz * zDamping - z * (10.5 + sandSettled * 12) * dt;
      z = Math.max(0, Math.min(1.3, z + vz * dt)) * (1 - sandSettled * 0.45);

      this.grainVel[o2] = vx;
      this.grainVel[o2 + 1] = vy;
      this.grainVelZ[i] = vz;
      this.grainUv[o3] = nu;
      this.grainUv[o3 + 1] = nv;
      this.grainUv[o3 + 2] = z;
    }
    (this.grainGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  }

  private drawLensHud() {
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    const ctx = this.lensCtx;
    ctx.clearRect(0, 0, w, h);

    // FPS + Step 2 (I vs target I plot) + Step 3 (B, angle) debug readout when D is toggled on.
    if (this.showFps) {
      const x0 = Math.max(26, w * 0.043);
      ctx.save();
      ctx.fillStyle = 'rgba(245, 242, 235, 0.72)';
      ctx.font = '500 10px "SFMono-Regular", Consolas, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(`${this.displayedFps} FPS`, x0, 72);

      const deg = Math.round((((this.patternAngle * 180) / Math.PI) % 360 + 360) % 360);
      ctx.fillStyle = 'rgba(245, 242, 235, 0.68)';
      ctx.fillText(
        `I ${this.inflationPos.toFixed(2)}  TGT ${this.targetInflation.toFixed(2)}  B ${this.symmetryB.toFixed(2)}  ANG ${deg}°`,
        x0,
        88,
      );

      // Step 2 acceptance plot: I and target I plotted over time.
      const plotX = x0;
      const plotY = 106;
      const plotW = 148;
      const plotH = 38;
      ctx.fillStyle = 'rgba(4, 7, 11, 0.56)';
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = 'rgba(245, 242, 235, 0.28)';
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotW - 1, plotH - 1);

      if (this.inflationHistory.length > 1) {
        const len = this.inflationHistory.length;
        // Target I (dashed cyan)
        ctx.save();
        ctx.setLineDash([3, 2]);
        ctx.strokeStyle = 'rgba(130, 215, 245, 0.78)';
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        for (let idx = 0; idx < len; idx += 1) {
          const px = plotX + 2 + (idx / (HISTORY_LEN - 1)) * (plotW - 4);
          const py = plotY + plotH - 3 - clamp(this.inflationHistory[idx].target) * (plotH - 6);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();

        // Actual spring-driven I (solid bright ivory)
        ctx.strokeStyle = 'rgba(248, 247, 242, 0.94)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let idx = 0; idx < len; idx += 1) {
          const px = plotX + 2 + (idx / (HISTORY_LEN - 1)) * (plotW - 4);
          const py = plotY + plotH - 3 - clamp(this.inflationHistory[idx].i) * (plotH - 6);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    if (this.lensActive < 0.02) return;

    const cx = this.lensPos.x * w;
    const cy = (1 - this.lensPos.y) * h;
    const r = LENS_RADIUS * h;

    ctx.save();
    ctx.globalAlpha = this.lensActive;
    ctx.beginPath();
    ctx.arc(cx, cy, r - 1, 0, Math.PI * 2);
    ctx.clip();

    ctx.strokeStyle = 'rgba(245, 242, 235, 0.48)';
    ctx.lineWidth = 1;
    for (let deg = 0; deg < 360; deg += 15) {
      const rad = (deg * Math.PI) / 180;
      const tick = deg % 45 === 0 ? 7 : 3.5;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(rad) * (r - tick - 2), cy + Math.sin(rad) * (r - tick - 2));
      ctx.lineTo(cx + Math.cos(rad) * (r - 2), cy + Math.sin(rad) * (r - 2));
      ctx.stroke();
    }

    ctx.strokeStyle = 'rgba(245, 242, 235, 0.32)';
    ctx.beginPath();
    ctx.moveTo(cx - 8, cy);
    ctx.lineTo(cx + 8, cy);
    ctx.moveTo(cx, cy - 8);
    ctx.lineTo(cx, cy + 8);
    ctx.stroke();

    const activeModes = this.tracker.dominantModes(3).filter((m) => m.weight >= 0.01);
    ctx.fillStyle = 'rgba(245, 242, 235, 0.92)';
    ctx.font = '500 9px "SFMono-Regular", Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('CHLADNI SKELETON', cx, cy - r + 13);

    ctx.textAlign = 'left';
    activeModes.forEach((m, idx) => {
      const pct = Math.round(m.weight * 100);
      ctx.fillText(`(${m.n},${m.m}) ${m.pitch} ${pct}%`, cx - r * 0.56, cy + r * 0.34 + idx * 12);
    });
    ctx.restore();
  }

  async load() {
    this.previousNow = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  private frame = (now: number) => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.frame);
    const rawDt = Math.max(0, (now - (this.previousNow || now)) / 1000);
    const dt = Math.min(rawDt, 0.05);
    this.previousNow = now;

    this.fpsAccum += rawDt;
    this.fpsFrames += 1;
    if (this.fpsAccum >= 0.4) {
      this.displayedFps = Math.max(1, Math.round(this.fpsFrames / this.fpsAccum));
      this.fpsAccum = 0;
      this.fpsFrames = 0;
    }

    const features = this.audioSource?.sample();
    if (this.paused) {
      this.updateLensHover(dt);
      this.renderer.render(this.scene, this.camera);
      this.drawLensHud();
      return;
    }

    this.elapsed += dt;
    const playing = Boolean(this.audioSource?.isPlaying && features);
    const influence = this.settings.audioInfluence;
    const playbackTime = features?.playbackTime ?? 0;
    const bpm = this.bpmAt(playbackTime);
    const beatDuration = bpm > 30 ? 60 / bpm : 0.5;

    // 1. Skeleton (12-note chroma with 100ms lookahead, 120ms filter, spring crossfade).
    const livePeaks = playing && features ? features.spectralPeaks ?? [] : [];
    this.tracker.update(dt, playing && influence > 0.001, this.signature, playbackTime, livePeaks);

    // 2. Step 2: Section-level energy + 1 beat lookahead + hysteresis -> spring inflation I in [0, 1].
    if (playing && features && influence > 0.001) {
      const lookaheadSec = beatDuration * this.tunables.lookaheadBeats;
      const rawLevel = this.sectionEnergyAt(playbackTime + lookaheadSec) * clamp(influence, 0.25, 1.3);
      const lo = Math.min(this.tunables.hystLow, this.tunables.hystHigh - 0.05);
      const hi = Math.max(this.tunables.hystHigh, lo + 0.05);
      if (rawLevel >= hi) this.sectionLatchedHigh = true;
      else if (rawLevel <= lo) this.sectionLatchedHigh = false;

      if (this.sectionLatchedHigh) {
        this.targetInflation = smoothstepJS(lo * 0.75, hi * 1.15, rawLevel);
      } else {
        this.targetInflation = smoothstepJS(lo * 0.35, hi, rawLevel) * 0.24;
      }
    } else {
      this.sectionLatchedHigh = false;
      this.targetInflation = 0.0;
    }

    const tauBeats = this.targetInflation > this.inflationPos ? this.tunables.inflateBeats : this.tunables.deflateBeats;
    const omegaI = Math.PI / Math.max(0.15, tauBeats * beatDuration * 0.65);
    const accI = -omegaI * omegaI * (this.inflationPos - this.targetInflation) - 2 * omegaI * this.inflationVel;
    this.inflationVel += accI * dt;
    this.inflationPos = clamp(this.inflationPos + this.inflationVel * dt, 0, 1);

    this.historyAccum += dt;
    if (this.historyAccum >= 0.055) {
      this.historyAccum = 0;
      this.inflationHistory.push({ i: this.inflationPos, target: this.targetInflation });
      if (this.inflationHistory.length > HISTORY_LEN) this.inflationHistory.shift();
    }

    const easeI = this.inflationPos * this.inflationPos * (3 - 2 * this.inflationPos);

    // 3. Step 3: Diagonal symmetry break B = 1 +/- bRange driven by smoothed harmonic tension.
    const { tension, tilt } = harmonicTension(this.tracker.amps);
    this.smoothTension += (tension - this.smoothTension) * (1 - Math.exp(-dt * 2.4));
    this.smoothTilt += (tilt - this.smoothTilt) * (1 - Math.exp(-dt * 1.1));
    const tiltSign = this.smoothTilt >= 0 ? 1 : -1;
    const targetB = 1.0 + tiltSign * this.smoothTension * this.tunables.bRange;
    this.symmetryB += (targetB - this.symmetryB) * (1 - Math.exp(-dt * 3.5));

    // 4. Step 3: Pattern rotation angle = keyAngle + drift + kick (never driven by loudness).
    const sec = sectionAt(this.signature, playbackTime);
    if (playing && sec && sec.toneConfidence >= 0.28) {
      this.targetKeyAngle = Math.round(sec.toneAngle / (Math.PI / 6)) * (Math.PI / 6);
    }
    const keyDelta = Math.atan2(Math.sin(this.targetKeyAngle - this.keyAnglePos), Math.cos(this.targetKeyAngle - this.keyAnglePos));
    const omegaKey = 3.2 / Math.max(0.3, this.tunables.keySmoothingSec);
    const accKey = omegaKey * omegaKey * keyDelta - 2 * omegaKey * this.keyAngleVel;
    this.keyAngleVel += accKey * dt;
    this.keyAnglePos += this.keyAngleVel * dt;

    // 5. Body breathing + downbeat kick impulse.
    let downbeatNow = 0;
    if (playing && features && influence > 0.001) {
      downbeatNow = features.downbeatPulse;
      if (features.downbeatPulse > 0.72 && this.lastDownbeat <= 0.72) {
        this.breathScaleVel += 0.28 * Math.min(1.3, influence);
        this.grainScatter = clamp(this.grainScatter + 0.30 * Math.min(1.2, influence) * easeI);
        this.kickVel += (this.tunables.kickDeg * Math.PI / 180) * 14.0;
      }
      this.lastDownbeat = features.downbeatPulse;
      this.breathTarget = 1.0 + Math.sin(features.beatPhase * Math.PI * 2) * 0.012 * Math.min(1.2, influence);

      const baseDriftRate = ((Math.PI * 2) / (24 * 4 * beatDuration)) * this.tunables.driftSpeed;
      const beatEase = 0.55 + 0.45 * Math.cos(features.beatPhase * Math.PI * 2);
      this.driftAngle += baseDriftRate * beatEase * dt;
    } else {
      this.lastDownbeat = 0;
      this.breathTarget = 1.0 + Math.sin(this.elapsed * 0.85) * 0.014;
    }

    const omegaKick = 12.0;
    const accKick = -omegaKick * omegaKick * this.kickPos - 2 * omegaKick * this.kickVel;
    this.kickVel += accKick * dt;
    this.kickPos += this.kickVel * dt;
    this.patternAngle = this.keyAnglePos + this.driftAngle + this.kickPos;

    const omegaBreath = 11.0;
    const breathAcc = -omegaBreath * omegaBreath * (this.breathScalePos - this.breathTarget) - 2 * omegaBreath * this.breathScaleVel;
    this.breathScaleVel += breathAcc * dt;
    this.breathScalePos = clamp(this.breathScalePos + this.breathScaleVel * dt, 0.985, 1.015);

    // 6. Low-end mass & brightness.
    const targetBass = playing && features ? clamp(features.bass * Math.min(1.3, influence)) : 0.14;
    const targetEnergy = playing && features ? clamp(features.rms * 1.15 * Math.min(1.3, influence)) : 0.10;
    this.bassMass += (targetBass - this.bassMass) * (1 - Math.exp(-dt * 2.6));
    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 2.4));

    const targetBright = playing && features ? clamp(features.brightness) : 0.25;
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 5.0));

    // 7. Onsets & rationed iridescence / spore burst.
    this.onsetCooldown = Math.max(0, this.onsetCooldown - dt);
    this.iridescence *= Math.exp(-dt / 0.095);
    if (this.iridescence < 0.01) this.iridescence = 0;
    this.grainScatter *= Math.exp(-dt * 4.5);

    if (playing && features && influence > 0.001) {
      const onsetRising = Math.max(0, features.onsetStrength - this.lastOnset);
      this.lastOnset = features.onsetStrength;
      if ((onsetRising > 0.055 || (features.high > 0.72 && onsetRising > 0.025)) && this.onsetCooldown <= 0) {
        this.onsetCooldown = 0.12;
        const hit = clamp((onsetRising * 4.5 + features.high * 0.55) * Math.min(1.3, influence), 0, 1.3);
        this.iridescence = Math.max(this.iridescence, hit);
        this.grainScatter = Math.max(this.grainScatter, hit * 0.5 * easeI);
        this.pendingGrainBurst = Math.max(this.pendingGrainBurst, hit);
        this.colorEngine.triggerFastHit(hit);
      }
    } else {
      this.lastOnset = 0;
    }

    // 8. Color Engine.
    this.colorEngine.update(
      dt,
      playing && influence > 0.001,
      this.signature,
      playbackTime,
      this.energy,
      this.brightness,
      beatDuration,
    );

    // Ink flow stays quiet & tucked in at I=0, flows cleanly as I rises.
    this.flowTime += dt * (0.04 + 0.96 * easeI) * (0.16 + this.energy * 0.48) * (0.4 + this.settings.flowStrength * 0.75);
    this.stepGrains(dt);
    this.bakeField();

    const swellStrength = (0.14 + this.bassMass * 0.22 + this.energy * 0.16) * (0.45 + this.settings.flowStrength * 0.55);

    const bu = this.backdropMaterial.uniforms;
    const bgUniforms = bu.uNextPalette.value as THREE.Color[];
    for (let i = 0; i < 5; i += 1) {
      bgUniforms[i].copy(this.colorEngine.nextInkSlots[i]);
    }
    bu.uBreathScale.value = 1 + (this.breathScalePos - 1) * easeI;
    bu.uEnergy.value = this.energy * (0.35 + 0.65 * easeI) + downbeatNow * 0.08;

    const targetLoudness = 0.14 + this.energy * 1.25 + this.iridescence * 1.15;
    this.loudnessScale += (targetLoudness - this.loudnessScale) * (1 - Math.exp(-dt * 12.0));
    const bandDensity = 3.2 + harmonicComplexity(this.tracker.amps) * 5.6;

    const mu = this.bodyMaterial.uniforms;
    const prevUniforms = mu.uPrevPalette.value as THREE.Color[];
    const nextUniforms = mu.uNextPalette.value as THREE.Color[];
    for (let i = 0; i < 5; i += 1) {
      prevUniforms[i].copy(this.colorEngine.prevInkSlots[i]);
      nextUniforms[i].copy(this.colorEngine.nextInkSlots[i]);
    }
    const gColors = this.grainMaterial.uniforms.uGrainColors.value as THREE.Color[];
    gColors[0].copy(this.colorEngine.nextInkSlots[3]);
    gColors[1].copy(this.colorEngine.nextInkSlots[2]);
    gColors[2].copy(this.colorEngine.nextInkSlots[1]);
    gColors[3].copy(this.colorEngine.nextInkSlots[4]);

    mu.uBreathScale.value = this.breathScalePos;
    mu.uSwellStrength.value = swellStrength;
    mu.uFlowTime.value = this.flowTime;
    mu.uTime.value = this.elapsed;
    mu.uBassMass.value = this.bassMass;
    mu.uEnergy.value = this.energy;
    mu.uBrightness.value = this.brightness;
    mu.uLoudnessScale.value = this.loudnessScale;
    mu.uBandDensity.value = bandDensity;
    mu.uKeyHue.value = this.colorEngine.resolvedFilmHue;
    mu.uRainbowFlash.value = this.colorEngine.rainbowFlash;
    mu.uInflation.value = this.inflationPos;
    mu.uSquashMin.value = this.tunables.squashMin;
    mu.uSymmetryB.value = this.symmetryB;
    mu.uPatternAngle.value = this.patternAngle;
    mu.uTransitionProgress.value = this.colorEngine.inkTransitionProgress;
    mu.uLensActive.value = this.lensActive;

    const gu = this.grainMaterial.uniforms;
    gu.uBreathScale.value = this.breathScalePos;
    gu.uSwellStrength.value = swellStrength;
    gu.uTime.value = this.elapsed;
    gu.uBassMass.value = this.bassMass;
    gu.uInflation.value = this.inflationPos;
    gu.uSquashMin.value = this.tunables.squashMin;
    gu.uBrightness.value = this.brightness;
    gu.uEnergy.value = this.energy;

    // Step 2: Top-down perpendicular plate view at I=0, tilting into baseline 3/4 view without zooming closer.
    const tiltGain = easeI * this.tunables.cameraTiltRange;
    const orbitAngle = Math.sin(this.elapsed * 0.16) * 0.18 * tiltGain;
    const camY = -0.10 + (-0.20 + Math.cos(this.elapsed * 0.12) * 0.10) * tiltGain;
    const camDist = 5.20;
    this.camera.position.set(Math.sin(orbitAngle) * camDist, camY, Math.cos(orbitAngle) * camDist);
    this.camera.lookAt(0, -0.10, 0);
    this.updateLensHover(dt);

    this.renderer.render(this.scene, this.camera);
    this.drawLensHud();
  };

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.onPointerLeave);
    this.bakeTarget.dispose();
    this.bakeGeometry.dispose();
    this.bakeMaterial.dispose();
    this.backdropGeometry.dispose();
    this.backdropMaterial.dispose();
    this.bodyGeometry.dispose();
    this.bodyMaterial.dispose();
    this.grainGeometry.dispose();
    this.grainMaterial.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.lensCanvas.remove();
  }
}
