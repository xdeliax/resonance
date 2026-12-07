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
} from './finalSkeleton';
import { FinalColorEngine } from './finalColorEngine';
import { chooseMaterialPalette, type MaterialPalette } from './materialPalette';
import { signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

export const VOID_OUTER_HEX = '#04070b';

const MESH_SEGMENTS = 128;
const BAKE_RES = 512;
const GRAIN_GRID_RES = 64;
const GRAIN_COUNT = 6000;
const MAX_PIXEL_RATIO = 1.25;
const LENS_RADIUS = 0.19;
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

    // Subtle soft atmospheric shadow right below the hovering creature.
    float shadowScale = 1.0 - (uBreathScale - 1.0) * 2.5;
    vec2 sPos = vec2(d.x / (0.28 * shadowScale), (d.y + 0.24) / 0.09);
    float contactShadow = exp(-dot(sPos, sPos) * 2.4);
    col *= (1.0 - contactShadow * 0.45);

    // Full-frame film grain pass over the dark room backdrop.
    col += (hash(gl_FragCoord.xy * 0.85) - 0.5) * 0.016;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/** Shared Chladni 12-mode skeleton & surface noise math. */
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

  float chladni(float n, float m, vec2 uv) {
    float pi = 3.14159265;
    return cos(n * pi * uv.x) * cos(m * pi * uv.y) - cos(m * pi * uv.x) * cos(n * pi * uv.y);
  }

  float evalChladniSum(vec2 uv, float amps[12]) {
    float s = 0.0;
    s += amps[0]  * chladni(${CHROMA_MODES[0][0]}.0,  ${CHROMA_MODES[0][1]}.0,  uv);
    s += amps[1]  * chladni(${CHROMA_MODES[1][0]}.0,  ${CHROMA_MODES[1][1]}.0,  uv);
    s += amps[2]  * chladni(${CHROMA_MODES[2][0]}.0,  ${CHROMA_MODES[2][1]}.0,  uv);
    s += amps[3]  * chladni(${CHROMA_MODES[3][0]}.0,  ${CHROMA_MODES[3][1]}.0,  uv);
    s += amps[4]  * chladni(${CHROMA_MODES[4][0]}.0,  ${CHROMA_MODES[4][1]}.0,  uv);
    s += amps[5]  * chladni(${CHROMA_MODES[5][0]}.0,  ${CHROMA_MODES[5][1]}.0,  uv);
    s += amps[6]  * chladni(${CHROMA_MODES[6][0]}.0,  ${CHROMA_MODES[6][1]}.0,  uv);
    s += amps[7]  * chladni(${CHROMA_MODES[7][0]}.0,  ${CHROMA_MODES[7][1]}.0,  uv);
    s += amps[8]  * chladni(${CHROMA_MODES[8][0]}.0,  ${CHROMA_MODES[8][1]}.0,  uv);
    s += amps[9]  * chladni(${CHROMA_MODES[9][0]}.0,  ${CHROMA_MODES[9][1]}.0,  uv);
    s += amps[10] * chladni(${CHROMA_MODES[10][0]}.0, ${CHROMA_MODES[10][1]}.0, uv);
    s += amps[11] * chladni(${CHROMA_MODES[11][0]}.0, ${CHROMA_MODES[11][1]}.0, uv);
    return s;
  }

  vec2 warpSkeletonUv(vec2 uv, float flowT) {
    float wx = fbm(uv * 2.5 + vec2(flowT * 0.22, -flowT * 0.16)) - 0.5;
    float wy = fbm(uv * 2.5 + vec2(-flowT * 0.17 + 5.3, flowT * 0.20 + 2.1)) - 0.5;
    return clamp(uv + vec2(wx, wy) * 0.065, 0.0, 1.0);
  }

  float evalBodyMask(vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    float waist = 1.0 + 0.22 * sin(p.y * 2.6 + 0.55) - 0.14 * p.y;
    vec2 q = vec2(p.x / waist + 0.09 * sin(p.y * 1.9 - 0.4), p.y * 0.92 - 0.06 * p.x);
    float edgeWarp = (fbm(uv * 2.9 + vec2(1.7, -0.9)) - 0.5) * 0.28;
    float d = length(q) + edgeWarp;
    return 1.0 - smoothstep(0.66, 0.88, d);
  }
`;

/** 512x512 single-pass Chladni bake pass: R=warpedField, G=gradX, B=gradY, A=bodyMask */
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
  varying vec2 vUv;

  ${skeletonGlsl}

  void main() {
    vec2 warpedUv = warpSkeletonUv(vUv, uFlowTime);
    float fieldRaw = evalChladniSum(warpedUv, uAmps);
    float eps = 0.004;
    float fx = evalChladniSum(warpedUv + vec2(eps, 0.0), uAmps) - evalChladniSum(warpedUv - vec2(eps, 0.0), uAmps);
    float fy = evalChladniSum(warpedUv + vec2(0.0, eps), uAmps) - evalChladniSum(warpedUv - vec2(0.0, eps), uAmps);
    vec2 grad = vec2(fx, fy) / (2.0 * eps);
    float mask = evalBodyMask(vUv);
    gl_FragColor = vec4(fieldRaw, grad.x, grad.y, mask);
  }
`;

const bodyPosGlsl = /* glsl */ `
  vec3 evalBodyPosFromTex(
    vec2 uv,
    sampler2D fieldTex,
    float breathScale,
    float swellStrength,
    float timeVal,
    float bassMass
  ) {
    vec2 p = uv * 2.0 - 1.0;
    vec4 tex = texture2D(fieldTex, uv);
    float mask = tex.a;
    float field = tex.r * mask;

    float r = length(p);
    // Step 3: Subtle ~8-10% silhouette morph tapered toward the outer edge so interior pattern & ridges stay razor sharp.
    float ang = atan(p.y, p.x);
    float waveA = sin(ang * 2.0 + timeVal * 0.44) * cos(ang * 3.0 - timeVal * 0.31);
    float waveB = sin(ang * 5.0 - timeVal * 0.37 + 1.4) * 0.45;
    float rimTaper = smoothstep(0.20, 0.86, r) * mask;
    float radialMorph = 1.0 + rimTaper * (waveA * 0.052 + waveB * 0.022 + bassMass * 0.032 + clamp(tex.r, -1.0, 1.0) * 0.022);

    float dome = cos(clamp(r * 1.12, 0.0, 1.570796)) * 0.62;
    float drapeFold = sin(p.x * 2.4 - p.y * 1.8 + 0.6) * 0.24 * mask;
    float creaseIndent = (1.0 - smoothstep(0.0, 0.065, abs(field))) * 0.085 * mask;

    float x = ((p.x * 1.48 + sin(p.y * 2.2 + drapeFold * 1.8) * 0.16 * mask) * radialMorph) * breathScale;
    float y = ((p.y * 1.58 + cos(p.x * 2.0 - drapeFold * 1.5) * 0.12 * mask) * radialMorph + 0.06) * breathScale;
    // Keep plate swell small so ridges remain raised and sharp.
    float z = (dome + drapeFold + field * swellStrength * 0.72 - creaseIndent) * breathScale;
    return vec3(x, y, z);
  }
`;

const bodyVertex = /* glsl */ `
  uniform sampler2D uFieldTex;
  uniform float uBreathScale;
  uniform float uSwellStrength;
  uniform float uTime;
  uniform float uBassMass;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vBodyMask;

  ${bodyPosGlsl}

  void main() {
    vUv = uv;
    vBodyMask = texture2D(uFieldTex, uv).a;

    vec3 pos = evalBodyPosFromTex(uv, uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass);
    float eps = 0.014;
    vec3 px = evalBodyPosFromTex(uv + vec2(eps, 0.0), uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass);
    vec3 py = evalBodyPosFromTex(uv + vec2(0.0, eps), uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass);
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

  // Amplitude-driven thin-film contour bands: constrained to ~120 deg hue slice around key hue by default,
  // opening briefly to full-spectrum prism rainbow on rare strong onsets & peaks (uRainbowFlash).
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

    // Crisp stepped interference crest with dark valleys between contour rings.
    float ringWave = dot(rawCos, vec3(0.32, 0.48, 0.20));
    float band = smoothstep(0.54, 0.86, ringWave);

    // Palette-limited ~120 deg sweep normally; brief full-spectrum prism sweep on rare peak flashes.
    float hueOffset = sin(6.2831853 * (phase + 0.10)) * (60.0 / 360.0);
    float limitedHue = fract(keyHue + hueOffset);
    float fullHue = fract(keyHue + phase * 1.15);
    float finalHue = mix(limitedHue, fullHue, clamp(rainbowFlash, 0.0, 1.0));
    float sat = clamp(0.48 + loudnessScale * 0.34 + rainbowFlash * 0.20, 0.40, 0.96);
    vec3 hueBand = mix(hsv2rgb(vec3(limitedHue, sat, 0.90)), rawCos * 0.95, clamp(rainbowFlash * 0.85, 0.0, 0.85));
    // Keep hue coherence while letting rare peaks sparkle full prism.
    if (rainbowFlash < 0.01) {
      hueBand = hsv2rgb(vec3(finalHue, sat, 0.90));
    }

    // Quiet moments: nearly zero film; loud moments / hits: sharp contour bands radiating out of ridges.
    float ampGate = smoothstep(0.055, 0.22, amp);
    float loudGate = smoothstep(0.24, 1.05, loudnessScale + rainbowFlash * 0.45);
    float bandStrength = ampGate * loudGate * (0.38 + 0.62 * fresnel) * (1.0 + rainbowFlash * 0.35);

    // Subtle dark trough between bands protects ink saturation; bright crest steps cleanly onto lobe.
    vec3 sculpted = skin * (1.0 - (1.0 - band) * bandStrength * 0.18);
    return sculpted + hueBand * (band * bandStrength * 0.48);
  }

  // Crisp Flow-Study ink color using tight 4+1 palette with zero muddy airbrushing.
  vec3 evalCrispInk(vec3 pal[5], vec2 inkUv, float field, vec2 gradDir, float flowT) {
    vec2 ridgeFlow = inkUv - gradDir * (field * 0.11) + vec2(-gradDir.y, gradDir.x) * (flowT * 0.09);
    float m1 = fbm(ridgeFlow * 3.4 + vec2(flowT * 0.14, -flowT * 0.10));
    float m2 = fbm(ridgeFlow * 6.8 - vec2(m1 * 1.15) + vec2(-flowT * 0.12, flowT * 0.15));

    vec3 col = pal[0];

    // Wider petal containment keeps dandelion/maple starbursts lush even in darker frames.
    float swell = smoothstep(0.08, 0.25, abs(field));
    float band1 = smoothstep(0.42, 0.47, m1 * 0.62 + swell * 0.38);
    col = mix(col, pal[1], band1 * 0.92);

    float band2 = smoothstep(0.54, 0.59, m2 * 0.70 + swell * 0.30);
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

    if (vBodyMask < 0.03 && inLens < 0.02) discard;

    // Sample pre-baked 512x512 Chladni field & gradient texture (1 lookup instead of 60 eigenmode calls).
    vec4 baked = texture2D(uFieldTex, vUv);
    float fieldRaw = baked.r;
    vec2 fieldGrad = baked.gb;
    float gradMag = length(fieldGrad);
    vec2 gradDir = gradMag > 0.001 ? fieldGrad / gradMag : vec2(0.0, 1.0);

    float field = fieldRaw * vBodyMask;
    float sd = abs(fieldRaw) / max(gradMag, 0.22);

    float crease = 1.0 - smoothstep(0.0, 0.022, sd);
    vec3 N = normalize(vNormal + vec3(gradDir * (fieldRaw >= 0.0 ? 1.0 : -1.0), 0.0) * crease * 0.38);
    vec3 V = normalize(cameraPosition - vWorldPos);

    vec3 keyLight = normalize(vec3(0.54, 0.68, 0.82));
    float diff = clamp(dot(N, keyLight), 0.0, 1.0);
    float fresnel = pow(max(0.0001, 1.0 - abs(dot(N, V))), 2.6);

    vec3 prevSkin = evalCrispInk(uPrevPalette, vUv, field, gradDir, uFlowTime);
    vec3 nextSkin = evalCrispInk(uNextPalette, vUv, field, gradDir, uFlowTime);

    float waveFront = uTransitionProgress * 0.62;
    float frontJitter = (fbm(vUv * 4.5) - 0.5) * 0.045;
    float transitionMask = uTransitionProgress >= 0.999
      ? 1.0
      : (uTransitionProgress <= 0.001 ? 0.0 : (1.0 - smoothstep(waveFront - 0.015, waveFront + 0.012, sd + frontJitter)));
    vec3 skin = mix(prevSkin, nextSkin, transitionMask);

    skin *= (1.0 - crease * 0.34);

    // Thinner, sharper ridges tinted subtly from song palette so ink stays the star.
    float regionMask = smoothstep(0.53, 0.68, fbm(vUv * 1.85 + vec2(uTime * 0.03, -uTime * 0.025)));
    float lineWidth = mix(0.0018, 0.0052, clamp(uEnergy, 0.0, 1.0));
    float fw = max(fwidth(sd), 0.0011);
    float line = (1.0 - smoothstep(lineWidth, lineWidth + fw * 1.5, sd)) * regionMask * vBodyMask;
    vec3 ridgePaletteTint = mix(uNextPalette[1], uNextPalette[3], 0.52);
    vec3 lineCol = mix(uNextPalette[0] * 0.48, ridgePaletteTint, 0.34 + 0.38 * uBrightness);
    skin = mix(skin, lineCol, line * (0.36 + 0.36 * uEnergy));

    float tooth = noise(vUv * (220.0 + uBrightness * 260.0));
    float sharpSpec = pow(max(0.0001, diff), 3.4 + uBrightness * 14.0);
    skin *= (0.28 + 0.72 * pow(max(0.0001, diff), 1.25)) * (0.94 + (tooth - 0.5) * (0.08 + 0.16 * uBrightness));
    skin += uNextPalette[3] * sharpSpec * (0.04 + 0.10 * uBrightness);

    // Faint warm/palette rim catch along silhouette edge.
    vec3 rimTint = mix(uNextPalette[1], uNextPalette[3], 0.50);
    skin += rimTint * fresnel * (0.22 + 0.18 * uEnergy);

    // Sharp amplitude-driven contour bands stepping outward from ridges.
    float amp = abs(field);
    skin = applyAmplitudeContourBands(skin, amp, uKeyHue, uLoudnessScale, uBandDensity, uRainbowFlash, fresnel);

    // Filmic soft-shoulder cap prevents loud/bright moments from blowing out into milky eggshell.
    float maxCh = max(skin.r, max(skin.g, skin.b));
    skin /= (0.94 + maxCh * 0.24);

    vec3 finalCol = skin;

    // Reveal Lens math runs ONLY on pixels inside the active cursor circle.
    if (inLens > 0.01) {
      float eps = 0.004;
      float unwarpedField = evalChladniSum(vUv, uAmps);
      float ufx = evalChladniSum(vUv + vec2(eps, 0.0), uAmps) - evalChladniSum(vUv - vec2(eps, 0.0), uAmps);
      float ufy = evalChladniSum(vUv + vec2(0.0, eps), uAmps) - evalChladniSum(vUv - vec2(0.0, eps), uAmps);
      float unwarpedSd = abs(unwarpedField) / max(length(vec2(ufx, ufy) / (2.0 * eps)), 0.22);

      vec3 lensCol = vec3(0.032, 0.038, 0.048);
      float gridX = abs(fract(vUv.x * 10.0) - 0.5);
      float gridY = abs(fract(vUv.y * 10.0) - 0.5);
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

    // Unified final film grain across the organism matching the room void.
    finalCol += (hash(gl_FragCoord.xy * 0.85) - 0.5) * 0.015;

    float alpha = max(vBodyMask, inLens * 0.96);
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
    float field = tex.r * tex.a;

    // Organic waisted body distance so halo spores drift around the creature contour, never a square frame.
    vec2 bp = uv * 2.0 - 1.0;
    float waist = 1.0 + 0.22 * sin(bp.y * 2.6 + 0.55) - 0.14 * bp.y;
    vec2 bq = vec2(bp.x / waist + 0.09 * sin(bp.y * 1.9 - 0.4), bp.y * 0.92 - 0.06 * bp.x);
    float bodyDist = length(bq);

    // Full opacity inside creature silhouette, soft exponential/smooth fade in surrounding spore halo.
    float haloAlpha = 1.0 - smoothstep(0.68, 0.98, bodyDist);
    float mask = clamp(max(tex.a, haloAlpha * (0.45 + 0.45 * burstLift)), 0.0, 1.0) * haloAlpha;

    vec3 bodyPos = evalBodyPosFromTex(uv, uFieldTex, uBreathScale, uSwellStrength, uTime, uBassMass);
    bodyPos.z += 0.015 + burstLift * 0.28;
    bodyPos.xy += bq * (burstLift * 0.06);

    vec4 mvPos = modelViewMatrix * vec4(bodyPos, 1.0);
    float nearNode = 1.0 - smoothstep(0.02, 0.34, abs(field));
    float liftGlow = clamp(burstLift * 1.15, 0.0, 0.52);
    vAlpha = mask * clamp((0.24 + 0.54 * nearNode + 0.20 * uEnergy + liftGlow) * (0.50 + 0.45 * uBrightness + liftGlow * 0.40), 0.10, 0.95);
    vPigment = aPigment;
    vSeed = aSeed.x;

    gl_Position = projectionMatrix * mvPos;
    gl_PointSize = clamp((0.95 + aSeed.z * 1.35 + burstLift * 1.10) * (uPixels / 820.0) * (4.4 / max(2.2, -mvPos.z)), 0.85, 3.8);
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
 * Mode: FINAL — One Fused Living Organism.
 * Monument sculptural 3D body & breathing spring + 12-note Chladni skeleton
 * (baked 512x512 field texture, 128x128 mesh, DPR <= 1.25, fast grain grid, FPS readout,
 *  and cursor Reveal Lens) + crisp Flow Study ink + rationed 300ms onset iridescence.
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

  private lensCanvas: HTMLCanvasElement;
  private lensCtx: CanvasRenderingContext2D;

  private tracker = new ChromaSpringTracker();
  private palette: MaterialPalette;
  private colorEngine: FinalColorEngine;
  private tempoEstimates: { timeSeconds: number; bpm: number }[] = [];

  private signature: SongSignature = signatureFromAnalysis(null);
  private audioSource?: AudioSource;
  private settings: ArtworkSettings;

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private flowTime = 0;
  private paused = false;
  private disposed = false;

  // Motion & FPS state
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

    // 512x512 GPU field bake target (RGBA16F linear filtering on WebGL2).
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
      // A coarse silhouette proxy follows the shader's waist, dome, drape,
      // breathing and rim morph. A small proximity margin covers its fine edge noise.
      for (let i = 0; i < this.hoverOutline.length; i++) {
        const angle = i / this.hoverOutline.length * Math.PI * 2;
        const cx = Math.cos(angle), cy = Math.sin(angle);
        let lo = 0, hi = Math.min(1 / Math.max(Math.abs(cx), .001), 1 / Math.max(Math.abs(cy), .001));
        for (let j = 0; j < 12; j++) {
          const r = (lo + hi) * .5, x = cx * r, y = cy * r;
          const waist = 1 + .22 * Math.sin(y * 2.6 + .55) - .14 * y;
          const d = Math.hypot(x / waist + .09 * Math.sin(y * 1.9 - .4), y * .92 - .06 * x);
          if (d < .83) lo = r; else hi = r;
        }
        const r = (lo + hi) * .5, x = cx * r, y = cy * r;
        const mask = 1 - smoothstepJS(.66, .88, .83);
        const drape = Math.sin(x * 2.4 - y * 1.8 + .6) * .24 * mask;
        const waveA = Math.sin(angle * 2 + this.elapsed * .44) * Math.cos(angle * 3 - this.elapsed * .31);
        const waveB = Math.sin(angle * 5 - this.elapsed * .37 + 1.4) * .45;
        const morph = 1 + smoothstepJS(.20, .86, r) * mask * (waveA * .052 + waveB * .022 + this.bassMass * .032);
        this.hoverPoint.set(
          (x * 1.48 + Math.sin(y * 2.2 + drape * 1.8) * .16 * mask) * morph * this.breathScalePos,
          ((y * 1.58 + Math.cos(x * 2 - drape * 1.5) * .12 * mask) * morph + .06) * this.breathScalePos,
          (Math.cos(Math.min(r * 1.12, Math.PI * .5)) * .62 + drape) * this.breathScalePos,
        ).project(this.camera);
        this.hoverOutline[i].set((this.hoverPoint.x + 1) * .5 * w, (this.hoverPoint.y + 1) * .5 * h);
      }
      let inside = false, distanceSquared = Infinity;
      for (let i = 0, j = this.hoverOutline.length - 1; i < this.hoverOutline.length; j = i++) {
        const a = this.hoverOutline[j], b = this.hoverOutline[i];
        if ((a.y > my) !== (b.y > my) && mx < (b.x - a.x) * (my - a.y) / (b.y - a.y) + a.x) inside = !inside;
        const dx = b.x - a.x, dy = b.y - a.y;
        const t = clamp(((mx - a.x) * dx + (my - a.y) * dy) / Math.max(dx * dx + dy * dy, .0001));
        distanceSquared = Math.min(distanceSquared, (mx - a.x - t * dx) ** 2 + (my - a.y - t * dy) ** 2);
      }
      const margin = clamp(h * .025, 12, 28);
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
    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.bakeTarget);
    this.renderer.render(this.bakeScene, this.bakeCamera);
    this.renderer.setRenderTarget(prevTarget);
  }

  private rebuildGrainGridIfNeeded() {
    const amps = this.tracker.amps;
    let delta = 0;
    for (let i = 0; i < 12; i += 1) {
      delta += Math.abs(amps[i] - this.prevAmpsSnapshot[i]);
    }
    if (!this.grainGridDirty && delta < 0.008) return;
    this.grainGridDirty = false;
    this.prevAmpsSnapshot.set(amps);

    const N = GRAIN_GRID_RES;
    const inv = 1 / (N - 1);
    for (let y = 0; y < N; y += 1) {
      const v = y * inv;
      for (let x = 0; x < N; x += 1) {
        const u = x * inv;
        const idx = (y * N + x) * 3;
        this.grainFieldGrid[idx] = evaluateChladniField(amps, u, v);
        const [gx, gy] = evaluateChladniGradient(amps, u, v);
        this.grainFieldGrid[idx + 1] = gx;
        this.grainFieldGrid[idx + 2] = gy;
      }
    }
  }

  private stepGrains(dt: number) {
    this.rebuildGrainGridIfNeeded();
    const damping = Math.exp(-dt * (3.0 + (1 - this.energy) * 1.4));
    const zDamping = Math.exp(-dt * 4.0);
    // Active beats gather spores tightly back to nodal ridges; quiet parts relax tether so spores drift off gently.
    const audioWake = 0.25 + 0.75 * smoothstepJS(0.08, 0.45, this.energy + this.iridescence);
    const attract = 0.054 * (0.45 + 0.65 * this.energy) * audioWake;
    const N = GRAIN_GRID_RES;
    const maxIdx = N - 1;
    const grid = this.grainFieldGrid;
    const burst = this.pendingGrainBurst;
    this.pendingGrainBurst = 0;

    for (let i = 0; i < GRAIN_COUNT; i += 1) {
      const o3 = i * 3;
      const o2 = i * 2;
      let u = this.grainUv[o3];
      let v = this.grainUv[o3 + 1];
      let z = this.grainUv[o3 + 2];
      let vz = this.grainVelZ[i];

      // Organic creature contour distance matching shader evalBodyMask waisted profile.
      const bpx = u * 2 - 1;
      const bpy = v * 2 - 1;
      const waist = 1.0 + 0.22 * Math.sin(bpy * 2.6 + 0.55) - 0.14 * bpy;
      const qx = bpx / waist + 0.09 * Math.sin(bpy * 1.9 - 0.4);
      const qy = bpy * 0.92 - 0.06 * bpx;
      const bodyDist = Math.hypot(qx, qy);

      const s0 = this.grainSeed[o3];
      const s1 = this.grainSeed[o3 + 1];
      const s2 = this.grainSeed[o3 + 2];

      let vx = this.grainVel[o2];
      let vy = this.grainVel[o2 + 1];

      // Re-seed spores that drifted past the outer halo & faded out back onto the creature's interior.
      if (bodyDist > 0.99 || u < 0.02 || u > 0.98 || v < 0.02 || v > 0.98) {
        const ang = s0 * 6.28318 + this.elapsed * 1.7 + i * 0.013;
        const rad = Math.sqrt(s1) * 0.30;
        u = 0.5 + Math.cos(ang) * rad;
        v = 0.5 + Math.sin(ang) * rad;
        vx = 0;
        vy = 0;
        vz = 0;
        z = 0;
      }

      // Bilinear lookup into 64x64 cached CPU Chladni grid (~30x faster than per-grain 12-mode trig).
      const gxCoord = clamp(u, 0, 1) * maxIdx;
      const gyCoord = clamp(v, 0, 1) * maxIdx;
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
      const gx = grid[i00 + 1] * w00 + grid[i10 + 1] * w10 + grid[i01 + 1] * w01 + grid[i11 + 1] * w11;
      const gy = grid[i00 + 2] * w00 + grid[i10 + 2] * w10 + grid[i01 + 2] * w01 + grid[i11 + 2] * w11;

      // Onset burst: spores shed outward off nodal lines & creature perimeter, lifting into halo.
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

      // Interior spores pull back toward Chladni ridges; halo spores outside contour drift outward softly and fade.
      const insideFactor = Math.max(0, 1 - Math.max(0, bodyDist - 0.68) / 0.14);
      const settleBoost = 1.0 + Math.min(1.4, z * 1.6);
      const scale = clamp(-field / (gx * gx + gy * gy + 0.05), -2.4, 2.4);
      const scatterAng = s0 * 62.83 + this.elapsed * 2.4;

      // Subtle quiet outward spore drift off surface when audio rests/quiet.
      const quietDrift = (1 - audioWake) * 0.014;
      const rLen = Math.max(0.08, bodyDist);
      const outX = (qx / rLen) * (quietDrift + (1 - insideFactor) * 0.022);
      const outY = (qy / rLen) * (quietDrift + (1 - insideFactor) * 0.022);

      const fx = scale * gx * attract * settleBoost * insideFactor - gy * 0.007 * (s0 - 0.5) + outX + Math.cos(scatterAng) * this.grainScatter * 0.06;
      const fy = scale * gy * attract * settleBoost * insideFactor + gx * 0.007 * (s0 - 0.5) + outY + Math.sin(scatterAng) * this.grainScatter * 0.06;

      vx = clamp(vx * damping + fx * dt, -0.78, 0.78);
      vy = clamp(vy * damping + fy * dt, -0.78, 0.78);
      const nu = u + vx * dt;
      const nv = v + vy * dt;

      // Spring Z lift smoothly back down to the surface ridges.
      vz = vz * zDamping - z * 10.5 * dt;
      z = Math.max(0, Math.min(1.3, z + vz * dt));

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

    // FPS readout stays hidden unless debug mode (D key) is toggled on.
    if (this.showFps) {
      ctx.save();
      ctx.fillStyle = 'rgba(245, 242, 235, 0.55)';
      ctx.font = '500 10px "SFMono-Regular", Consolas, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(`${this.displayedFps} FPS`, Math.max(26, w * 0.043), 72);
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

    // Update FPS estimate every ~0.4s.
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

    // 1. Skeleton (12-note chroma with 100ms lookahead, 120ms filter, spring crossfade).
    const livePeaks = playing && features ? features.spectralPeaks ?? [] : [];
    this.tracker.update(dt, playing && influence > 0.001, this.signature, playbackTime, livePeaks);

    // 2. Body breathing: critically damped spring 2-4% scale impulse on downbeats + phase poise.
    if (playing && features && influence > 0.001) {
      if (features.downbeatPulse > 0.72 && this.lastDownbeat <= 0.72) {
        this.breathScaleVel += 0.28 * Math.min(1.3, influence);
        this.grainScatter = clamp(this.grainScatter + 0.30 * Math.min(1.2, influence));
      }
      this.lastDownbeat = features.downbeatPulse;
      this.breathTarget = 1.0 + Math.sin(features.beatPhase * Math.PI * 2) * 0.012 * Math.min(1.2, influence);
    } else {
      this.lastDownbeat = 0;
      this.breathTarget = 1.0 + Math.sin(this.elapsed * 0.85) * 0.014;
    }
    const omegaBreath = 11.0;
    const breathAcc = -omegaBreath * omegaBreath * (this.breathScalePos - this.breathTarget) - 2 * omegaBreath * this.breathScaleVel;
    this.breathScaleVel += breathAcc * dt;
    this.breathScalePos = clamp(this.breathScalePos + this.breathScaleVel * dt, 0.96, 1.045);

    // 3. Low-end mass & sustained swelling.
    const targetBass = playing && features ? clamp(features.bass * Math.min(1.3, influence)) : 0.14;
    const targetEnergy = playing && features ? clamp(features.rms * 1.15 * Math.min(1.3, influence)) : 0.10;
    this.bassMass += (targetBass - this.bassMass) * (1 - Math.exp(-dt * 2.6));
    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 2.4));

    // 4. Brightness -> surface sharpness & grain crispness.
    const targetBright = playing && features ? clamp(features.brightness) : 0.25;
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 5.0));

    // 5. Onsets & bright hits -> rationed iridescent glints decaying over ~300ms (tau = 0.095s).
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
        this.grainScatter = Math.max(this.grainScatter, hit * 0.5);
        this.pendingGrainBurst = Math.max(this.pendingGrainBurst, hit);
        this.colorEngine.triggerFastHit(hit);
      }
    } else {
      this.lastOnset = 0;
    }

    // 6. 3-Layer Color System: SLOW continuous tonal drift + MEDIUM motif-clustered sections + FAST hits.
    const bpm = this.bpmAt(playbackTime);
    const beatDuration = bpm > 30 ? 60 / bpm : 0.5;
    this.colorEngine.update(
      dt,
      playing && influence > 0.001,
      this.signature,
      playbackTime,
      this.energy,
      this.brightness,
      beatDuration,
    );

    this.flowTime += dt * (0.16 + this.energy * 0.48) * (0.4 + this.settings.flowStrength * 0.75);
    this.stepGrains(dt);

    // Bake 512x512 Chladni height & gradient texture once per frame.
    this.bakeField();

    // Keep plate swell restrained so nodal ridges stay crisp and prominent.
    const swellStrength = (0.14 + this.bassMass * 0.22 + this.energy * 0.16) * (0.45 + this.settings.flowStrength * 0.55);

    const bu = this.backdropMaterial.uniforms;
    const bgUniforms = bu.uNextPalette.value as THREE.Color[];
    for (let i = 0; i < 5; i += 1) {
      bgUniforms[i].copy(this.colorEngine.nextInkSlots[i]);
    }
    bu.uBreathScale.value = this.breathScalePos;
    bu.uEnergy.value = this.energy;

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
    mu.uTransitionProgress.value = this.colorEngine.inkTransitionProgress;
    mu.uLensActive.value = this.lensActive;

    const gu = this.grainMaterial.uniforms;
    gu.uBreathScale.value = this.breathScalePos;
    gu.uSwellStrength.value = swellStrength;
    gu.uTime.value = this.elapsed;
    gu.uBassMass.value = this.bassMass;
    gu.uBrightness.value = this.brightness;
    gu.uEnergy.value = this.energy;

    // Larger framing; raising the camera's aim places the creature lower on screen.
    const orbitAngle = Math.sin(this.elapsed * 0.16) * 0.22;
    const camY = -0.34 + Math.cos(this.elapsed * 0.12) * 0.14;
    const camDist = 5.0 - this.energy * 0.24;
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
