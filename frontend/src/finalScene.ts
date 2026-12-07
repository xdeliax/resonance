import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import {
  CHROMA_MODES,
  ChromaSpringTracker,
  evaluateChladni3DWithGrad,
  harmonicComplexity,
} from './finalSkeleton';
import { FinalColorEngine } from './finalColorEngine';
import { chooseMaterialPalette, type MaterialPalette } from './materialPalette';
import { signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

export const VOID_OUTER_HEX = '#04070b';

export interface Step1Tunables {
  morphAmplitude: number; // 0..0.18 of radius (default 0.08)
  morphPeriod: number;    // 4..8 seconds (default 6.0)
  massGain: number;       // 0..2.0 (default 1.0 -> ~3-6% bass inflation)
  breathGain: number;     // 0..2.0 (default 1.0 -> ~2-3% downbeat spring)
  pseudopodGain: number;  // 0..2.0 (default 1.0 -> ~3% onset travelling bump)
  swellAmplitude: number; // 0..0.025 of radius (default 0.012 <= 1.5%)
}

export const DEFAULT_STEP1_TUNABLES: Step1Tunables = {
  morphAmplitude: 0.08,
  morphPeriod: 6.0,
  massGain: 1.0,
  breathGain: 1.0,
  pseudopodGain: 1.0,
  swellAmplitude: 0.012,
};

const SPHERE_SEGMENTS = 144;
const GRAIN_COUNT = 5500;
const MAX_PIXEL_RATIO = 1.25;
const LENS_RADIUS = 0.19;
const MAX_PSEUDOPODS = 6;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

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
    vec2 center = vec2(0.50, 0.54);
    vec2 d = (vUv - center) * vec2(uAspect, 1.0);
    float dist = length(d);

    // Song-tinted room glow restored cleanly: brightest behind creature, dark #04070b corners.
    vec3 roomTint = mix(uNextPalette[1], uNextPalette[4], 0.22);
    float lum = max(0.08, dot(roomTint, vec3(0.299, 0.587, 0.114)));
    vec3 normTint = roomTint / lum;

    float innerGlow = exp(-dist * dist * 4.2) * (0.16 + 0.14 * uEnergy);
    float midWash = exp(-dist * dist * 1.15) * (0.10 + 0.08 * uEnergy);

    float llMask = smoothstep(0.10, 0.95, clamp(1.0 - vUv.x * 1.25, 0.0, 1.0) * clamp(1.0 - vUv.y * 1.35, 0.0, 1.0));
    float contrastGuard = 1.0 - llMask * 0.58;

    vec3 col = uOuterBg + normTint * (innerGlow + midWash) * contrastGuard;

    // Soft atmospheric contact shadow under the hovering 3D creature.
    float shadowScale = 1.0 - (uBreathScale - 1.0) * 2.5;
    vec2 sPos = vec2(d.x / (0.28 * shadowScale), (d.y + 0.24) / 0.09);
    float contactShadow = exp(-dot(sPos, sPos) * 2.4);
    col *= (1.0 - contactShadow * 0.45);

    // Full-frame 35mm film grain pass.
    col += (hash(gl_FragCoord.xy * 0.85) - 0.5) * 0.016;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/** Shared 3D rest-space noise & seamless spherical Chladni field+analytical gradient solver. */
const skeleton3DGlsl = /* glsl */ `
  float hash3(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash3(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash3(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash3(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash3(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash3(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash3(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash3(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash3(i + vec3(1.0, 1.0, 1.0));
    return mix(
      mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
      mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
      f.z
    );
  }

  float fbm3Raw(vec3 p) {
    float t = 0.0, w = 0.5;
    for (int i = 0; i < 4; i++) {
      t += noise3(p) * w;
      p = p * 2.04 + vec3(11.3, 7.9, 5.1);
      w *= 0.5;
    }
    return t;
  }

  // Variance-normalized 3D FBM matching 2D contrast for razor-sharp Flow Study starburst ink edges.
  float fbm3Crisp(vec3 p) {
    return clamp((fbm3Raw(p) - 0.5) * 1.42 + 0.5, 0.0, 1.0);
  }

  // Evaluate (M(x,y) + M(y,z) + M(z,x)) / 3 and exact analytical 3D gradient in one pass.
  vec4 evalChladni3DWithGrad(vec3 p, float amps[12]) {
    float pi = 3.14159265;
    float field = 0.0;
    vec3 grad = vec3(0.0);
    float inv3 = 0.33333333;

    float ns[12];
    float ms[12];
    ns[0]  = ${CHROMA_MODES[0][0]}.0;  ms[0]  = ${CHROMA_MODES[0][1]}.0;
    ns[1]  = ${CHROMA_MODES[1][0]}.0;  ms[1]  = ${CHROMA_MODES[1][1]}.0;
    ns[2]  = ${CHROMA_MODES[2][0]}.0;  ms[2]  = ${CHROMA_MODES[2][1]}.0;
    ns[3]  = ${CHROMA_MODES[3][0]}.0;  ms[3]  = ${CHROMA_MODES[3][1]}.0;
    ns[4]  = ${CHROMA_MODES[4][0]}.0;  ms[4]  = ${CHROMA_MODES[4][1]}.0;
    ns[5]  = ${CHROMA_MODES[5][0]}.0;  ms[5]  = ${CHROMA_MODES[5][1]}.0;
    ns[6]  = ${CHROMA_MODES[6][0]}.0;  ms[6]  = ${CHROMA_MODES[6][1]}.0;
    ns[7]  = ${CHROMA_MODES[7][0]}.0;  ms[7]  = ${CHROMA_MODES[7][1]}.0;
    ns[8]  = ${CHROMA_MODES[8][0]}.0;  ms[8]  = ${CHROMA_MODES[8][1]}.0;
    ns[9]  = ${CHROMA_MODES[9][0]}.0;  ms[9]  = ${CHROMA_MODES[9][1]}.0;
    ns[10] = ${CHROMA_MODES[10][0]}.0; ms[10] = ${CHROMA_MODES[10][1]}.0;
    ns[11] = ${CHROMA_MODES[11][0]}.0; ms[11] = ${CHROMA_MODES[11][1]}.0;

    for (int k = 0; k < 12; k++) {
      float a = amps[k];
      if (abs(a) < 0.008) continue;
      float np = ns[k] * pi;
      float mp = ms[k] * pi;

      float cnx = cos(np * p.x), snx = sin(np * p.x);
      float cmx = cos(mp * p.x), smx = sin(mp * p.x);
      float cny = cos(np * p.y), sny = sin(np * p.y);
      float cmy = cos(mp * p.y), smy = sin(mp * p.y);
      float cnz = cos(np * p.z), snz = sin(np * p.z);
      float cmz = cos(mp * p.z), smz = sin(mp * p.z);

      float fxy = cnx * cmy - cmx * cny;
      float fyz = cny * cmz - cmy * cnz;
      float fzx = cnz * cmx - cmz * cnx;

      float w = a * inv3;
      field += w * (fxy + fyz + fzx);
      grad.x += w * ((-np * snx * cmy + mp * smx * cny) + (-mp * cnz * smx + np * cmz * snx));
      grad.y += w * ((-mp * cnx * smy + np * cmx * sny) + (-np * sny * cmz + mp * smy * cnz));
      grad.z += w * ((-mp * cny * smz + np * cmy * snz) + (-np * snz * cmx + mp * smz * cnx));
    }
    return vec4(field, grad);
  }

  float evalChladni3DFast(vec3 p, float amps[12]) {
    float pi = 3.14159265;
    float field = 0.0;
    float inv3 = 0.33333333;

    float ns[12];
    float ms[12];
    ns[0]  = ${CHROMA_MODES[0][0]}.0;  ms[0]  = ${CHROMA_MODES[0][1]}.0;
    ns[1]  = ${CHROMA_MODES[1][0]}.0;  ms[1]  = ${CHROMA_MODES[1][1]}.0;
    ns[2]  = ${CHROMA_MODES[2][0]}.0;  ms[2]  = ${CHROMA_MODES[2][1]}.0;
    ns[3]  = ${CHROMA_MODES[3][0]}.0;  ms[3]  = ${CHROMA_MODES[3][1]}.0;
    ns[4]  = ${CHROMA_MODES[4][0]}.0;  ms[4]  = ${CHROMA_MODES[4][1]}.0;
    ns[5]  = ${CHROMA_MODES[5][0]}.0;  ms[5]  = ${CHROMA_MODES[5][1]}.0;
    ns[6]  = ${CHROMA_MODES[6][0]}.0;  ms[6]  = ${CHROMA_MODES[6][1]}.0;
    ns[7]  = ${CHROMA_MODES[7][0]}.0;  ms[7]  = ${CHROMA_MODES[7][1]}.0;
    ns[8]  = ${CHROMA_MODES[8][0]}.0;  ms[8]  = ${CHROMA_MODES[8][1]}.0;
    ns[9]  = ${CHROMA_MODES[9][0]}.0;  ms[9]  = ${CHROMA_MODES[9][1]}.0;
    ns[10] = ${CHROMA_MODES[10][0]}.0; ms[10] = ${CHROMA_MODES[10][1]}.0;
    ns[11] = ${CHROMA_MODES[11][0]}.0; ms[11] = ${CHROMA_MODES[11][1]}.0;

    for (int k = 0; k < 12; k++) {
      float a = amps[k];
      if (abs(a) < 0.008) continue;
      float np = ns[k] * pi;
      float mp = ms[k] * pi;
      float fxy = cos(np * p.x) * cos(mp * p.y) - cos(mp * p.x) * cos(np * p.y);
      float fyz = cos(np * p.y) * cos(mp * p.z) - cos(mp * p.y) * cos(np * p.z);
      float fzx = cos(np * p.z) * cos(mp * p.x) - cos(mp * p.z) * cos(np * p.x);
      field += a * inv3 * (fxy + fyz + fzx);
    }
    return field;
  }

  // Organic 3D rest-space domain warp so spherical skeleton flows without seams.
  vec3 warpRestPos(vec3 restDir, float flowT) {
    vec3 w = vec3(
      fbm3Raw(restDir * 1.85 + vec3(flowT * 0.16, 1.3, -2.1)) - 0.5,
      fbm3Raw(restDir * 1.85 + vec3(-2.4, flowT * 0.15, 4.7)) - 0.5,
      fbm3Raw(restDir * 1.85 + vec3(3.1, -1.9, -flowT * 0.17)) - 0.5
    );
    return normalize(restDir + w * 0.075);
  }

  // 5-Layer Living Silhouette displacement evaluated strictly in 3D sphere rest-position space.
  vec3 evalLivingSpherePos(
    vec3 restDir,
    float amps[12],
    float timeVal,
    float flowT,
    float morphAmp,
    float morphPeriod,
    float bassMass,
    float massGain,
    float breathScale,
    float breathGain,
    float pseudopodGain,
    float swellAmp,
    vec4 pseudopods[${MAX_PSEUDOPODS}]
  ) {
    // 1. Slow morph: 3D curl-like multi-octave noise, period 4-8s, default ~8% radius.
    float freqT = timeVal * (6.2831853 / max(2.0, morphPeriod)) * 0.25;
    vec3 curlShift = vec3(sin(freqT), cos(freqT * 0.87 + 1.2), sin(freqT * 0.73 - 0.8)) * 0.55;
    float morphNoise = (fbm3Raw(restDir * 1.55 + curlShift) - 0.5) * 2.0;
    float layerMorph = morphNoise * morphAmp;

    // 2. Mass: smoothed bass inflates body 3-6% & pushes soft bulges outward.
    float bulge = 0.65 + 0.55 * sin(restDir.y * 2.3 + restDir.x * 1.7 + timeVal * 0.42);
    float layerMass = bassMass * 0.048 * massGain * bulge;

    // 3. Breath: downbeat/phase spring scales whole body 2-3%.
    float layerBreath = (breathScale - 1.0) * breathGain;

    // 4. Pseudopods: onset-spawned bumps travelling across surface (~600ms lifetime, ~3% amp).
    float layerPseudo = 0.0;
    for (int i = 0; i < ${MAX_PSEUDOPODS}; i++) {
      float life = pseudopods[i].w;
      if (life > 0.005) {
        float align = max(0.0, dot(restDir, normalize(pseudopods[i].xyz)));
        layerPseudo += pow(max(0.0001, align), 10.0) * life * 0.032 * pseudopodGain;
      }
    }

    // 5. Plate swell: kept SMALL (<= 1.5% radius) so nodal ridges stay the dominant relief.
    vec3 warped = warpRestPos(restDir, flowT);
    float field = evalChladni3DFast(warped, amps);
    float creaseIndent = (1.0 - smoothstep(0.0, 0.055, abs(field))) * 0.015;
    float layerSwell = clamp(field * swellAmp, -0.022, 0.022) - creaseIndent;

    float radius = 1.26 * clamp(1.0 + layerMorph + layerMass + layerBreath + layerPseudo + layerSwell, 0.74, 1.38);
    return restDir * radius;
  }
`;

const bodyVertex = /* glsl */ `
  uniform float uAmps[12];
  uniform float uTime;
  uniform float uFlowTime;
  uniform float uMorphAmp;
  uniform float uMorphPeriod;
  uniform float uBassMass;
  uniform float uMassGain;
  uniform float uBreathScale;
  uniform float uBreathGain;
  uniform float uPseudopodGain;
  uniform float uSwellAmp;
  uniform vec4 uPseudopods[${MAX_PSEUDOPODS}];

  varying vec3 vRestDir;
  varying vec3 vMacroNormal;
  varying vec3 vWorldPos;

  ${skeleton3DGlsl}

  void main() {
    vec3 restDir = normalize(position);
    vRestDir = restDir;

    vec3 pos = evalLivingSpherePos(
      restDir, uAmps, uTime, uFlowTime,
      uMorphAmp, uMorphPeriod, uBassMass, uMassGain,
      uBreathScale, uBreathGain, uPseudopodGain, uSwellAmp, uPseudopods
    );

    // Pole-free tangent-frame finite difference for smooth large-scale deformed normal.
    vec3 upRef = abs(restDir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t1 = normalize(cross(upRef, restDir));
    vec3 t2 = cross(restDir, t1);
    float eps = 0.018;
    vec3 p1 = evalLivingSpherePos(
      normalize(restDir + t1 * eps), uAmps, uTime, uFlowTime,
      uMorphAmp, uMorphPeriod, uBassMass, uMassGain,
      uBreathScale, uBreathGain, uPseudopodGain, uSwellAmp, uPseudopods
    );
    vec3 p2 = evalLivingSpherePos(
      normalize(restDir + t2 * eps), uAmps, uTime, uFlowTime,
      uMorphAmp, uMorphPeriod, uBassMass, uMassGain,
      uBreathScale, uBreathGain, uPseudopodGain, uSwellAmp, uPseudopods
    );
    vec3 macroN = normalize(cross(p1 - pos, p2 - pos));
    if (dot(macroN, restDir) < 0.0) macroN = -macroN;
    vMacroNormal = macroN;

    vWorldPos = pos;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
  }
`;

const bodyFragment = /* glsl */ `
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

  varying vec3 vRestDir;
  varying vec3 vMacroNormal;
  varying vec3 vWorldPos;

  ${skeleton3DGlsl}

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

  // Crisp Flow-Study starburst ink evaluated in 3D REST-POSITION space so it stretches like a tattoo.
  vec3 evalCrispInk3D(vec3 pal[5], vec3 restDir, float field, vec3 gradDir, float flowT) {
    vec3 tangentSwirl = cross(restDir, gradDir);
    vec3 ridgeFlow = restDir * 0.65 - gradDir * (field * 0.13) + tangentSwirl * (flowT * 0.075);
    float m1 = fbm3Crisp(ridgeFlow * 3.1 + vec3(flowT * 0.11, -flowT * 0.08, flowT * 0.06));
    float m2 = fbm3Crisp(ridgeFlow * 5.9 - vec3(m1 * 1.15) + vec3(-flowT * 0.09, flowT * 0.11, -flowT * 0.07));

    vec3 col = pal[0];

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

    // 1. Evaluate Chladni field & gradient strictly in 3D sphere REST-POSITION space.
    vec3 restDir = normalize(vRestDir);
    vec3 warpedRest = warpRestPos(restDir, uFlowTime);
    vec4 fg = evalChladni3DWithGrad(warpedRest, uAmps);
    float field = fg.x;
    vec3 grad3D = fg.yzw;

    // Project 3D gradient onto deformed macro surface tangent plane.
    vec3 macroN = normalize(vMacroNormal);
    vec3 gradTan = grad3D - macroN * dot(grad3D, macroN);
    float gradMag = length(gradTan);
    vec3 upRef = abs(macroN.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 gradDir = gradMag > 0.001 ? gradTan / gradMag : normalize(cross(upRef, macroN));

    float sd = abs(field) / max(gradMag, 0.22);

    // 2. Two Normals: large-scale deformed macro normal + Chladni detail normal blended on top.
    float crease = 1.0 - smoothstep(0.0, 0.022, sd);
    vec3 detailNormal = gradDir * (field >= 0.0 ? 1.0 : -1.0) * crease * 0.44;
    vec3 N = normalize(macroN + detailNormal);
    vec3 V = normalize(cameraPosition - vWorldPos);

    vec3 keyLight = normalize(vec3(0.54, 0.68, 0.82));
    float diff = clamp(dot(N, keyLight), 0.0, 1.0);
    float fresnel = pow(max(0.0001, 1.0 - abs(dot(N, V))), 2.6);

    // 3. Rest-space starburst ink + outward nodal section transition.
    vec3 prevSkin = evalCrispInk3D(uPrevPalette, restDir, field, gradDir, uFlowTime);
    vec3 nextSkin = evalCrispInk3D(uNextPalette, restDir, field, gradDir, uFlowTime);

    float waveFront = uTransitionProgress * 0.62;
    float frontJitter = (fbm3Crisp(restDir * 3.8) - 0.5) * 0.045;
    float transitionMask = uTransitionProgress >= 0.999
      ? 1.0
      : (uTransitionProgress <= 0.001 ? 0.0 : (1.0 - smoothstep(waveFront - 0.015, waveFront + 0.012, sd + frontJitter)));
    vec3 skin = mix(prevSkin, nextSkin, transitionMask);

    skin *= (1.0 - crease * 0.34);

    // Thinner, palette-tinted nodal ridges (~30% visible via rest-space mask).
    float regionMask = smoothstep(0.50, 0.66, fbm3Crisp(restDir * 1.45 + vec3(uTime * 0.03, -uTime * 0.025, 0.0)));
    float lineWidth = mix(0.0018, 0.0052, clamp(uEnergy, 0.0, 1.0));
    float fw = max(fwidth(sd), 0.0011);
    float line = (1.0 - smoothstep(lineWidth, lineWidth + fw * 1.5, sd)) * regionMask;
    vec3 ridgePaletteTint = mix(uNextPalette[1], uNextPalette[3], 0.52);
    vec3 lineCol = mix(uNextPalette[0] * 0.48, ridgePaletteTint, 0.34 + 0.38 * uBrightness);
    skin = mix(skin, lineCol, line * (0.36 + 0.36 * uEnergy));

    float tooth = noise3(restDir * (120.0 + uBrightness * 140.0));
    float sharpSpec = pow(max(0.0001, diff), 3.4 + uBrightness * 14.0);
    skin *= (0.28 + 0.72 * pow(max(0.0001, diff), 1.25)) * (0.94 + (tooth - 0.5) * (0.08 + 0.16 * uBrightness));
    skin += uNextPalette[3] * sharpSpec * (0.04 + 0.10 * uBrightness);

    // Grazing Fresnel rim light separating 3D silhouette cleanly from void.
    vec3 rimTint = mix(uNextPalette[1], uNextPalette[3], 0.50);
    skin += rimTint * fresnel * (0.24 + 0.20 * uEnergy);

    // Stepped amplitude-driven thin-film contour bands + rare peak full-spectrum flashes.
    float amp = abs(field);
    skin = applyAmplitudeContourBands(skin, amp, uKeyHue, uLoudnessScale, uBandDensity, uRainbowFlash, fresnel);

    float maxCh = max(skin.r, max(skin.g, skin.b));
    skin /= (0.94 + maxCh * 0.24);

    vec3 finalCol = skin;

    // 4. Reveal Lens blueprint evaluated cleanly in unwarped rest-position coordinates inside active circle.
    if (inLens > 0.01) {
      vec4 ufg = evalChladni3DWithGrad(restDir, uAmps);
      float unwarpedField = ufg.x;
      vec3 uTan = ufg.yzw - macroN * dot(ufg.yzw, macroN);
      float unwarpedSd = abs(unwarpedField) / max(length(uTan), 0.22);

      vec3 lensCol = vec3(0.032, 0.038, 0.048);
      vec3 gCoord = restDir * 5.0;
      float gx = abs(fract(gCoord.x) - 0.5);
      float gy = abs(fract(gCoord.y) - 0.5);
      float gz = abs(fract(gCoord.z) - 0.5);
      float gridLine = 1.0 - smoothstep(0.0, 0.036, min(gx, min(gy, gz)));
      lensCol += vec3(0.08, 0.13, 0.16) * gridLine;

      float lfw = max(fwidth(unwarpedSd), 0.0014);
      float cleanNodal = 1.0 - smoothstep(0.0045, 0.0045 + lfw * 1.5, unwarpedSd);
      float cleanHarmonic = 1.0 - smoothstep(0.0025, 0.0025 + lfw * 1.2, abs(abs(unwarpedField) - 0.28) * 0.35);
      lensCol = mix(lensCol, uNextPalette[1] * 0.75 + 0.22, cleanHarmonic * 0.32);
      lensCol = mix(lensCol, vec3(0.95, 0.93, 0.88), cleanNodal * 0.96);
      finalCol = mix(skin, lensCol, inLens);
    }

    float bezel = 1.0 - smoothstep(0.0, 0.0045, abs(lensDist - ${(LENS_RADIUS - 0.002).toFixed(4)}));
    finalCol = mix(finalCol, vec3(0.94, 0.92, 0.86), bezel * uLensActive * 0.92);

    // Unified final film grain across the organism matching the room backdrop.
    finalCol += (fbm3Raw(vec3(gl_FragCoord.xy * 0.65, 1.0)) - 0.5) * 0.015;

    gl_FragColor = vec4(clamp(finalCol, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const grainVertex = /* glsl */ `
  uniform float uAmps[12];
  uniform float uTime;
  uniform float uFlowTime;
  uniform float uMorphAmp;
  uniform float uMorphPeriod;
  uniform float uBassMass;
  uniform float uMassGain;
  uniform float uBreathScale;
  uniform float uBreathGain;
  uniform float uPseudopodGain;
  uniform float uSwellAmp;
  uniform vec4 uPseudopods[${MAX_PSEUDOPODS}];
  uniform float uPixels;
  uniform float uBrightness;
  uniform float uEnergy;

  attribute vec3 aSeed;
  attribute float aPigment;
  attribute float aLift;

  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  ${skeleton3DGlsl}

  void main() {
    vec3 restDir = normalize(position);
    float burstLift = clamp(aLift, 0.0, 1.4);

    vec3 bodyPos = evalLivingSpherePos(
      restDir, uAmps, uTime, uFlowTime,
      uMorphAmp, uMorphPeriod, uBassMass, uMassGain,
      uBreathScale, uBreathGain, uPseudopodGain, uSwellAmp, uPseudopods
    );
    // Spores hover just outside the deformed 3D skin & burst outward along surface normal.
    bodyPos += restDir * (0.016 + burstLift * 0.26);

    float field = evalChladni3DFast(warpRestPos(restDir, uFlowTime), uAmps);
    vec4 mvPos = modelViewMatrix * vec4(bodyPos, 1.0);

    // Gentle distance fade when spores lift far out into the halo.
    float haloFade = 1.0 - smoothstep(0.65, 1.35, burstLift);
    float nearNode = 1.0 - smoothstep(0.02, 0.34, abs(field));
    float liftGlow = clamp(burstLift * 1.15, 0.0, 0.52);
    vAlpha = haloFade * clamp((0.24 + 0.54 * nearNode + 0.20 * uEnergy + liftGlow) * (0.50 + 0.45 * uBrightness + liftGlow * 0.40), 0.10, 0.95);
    vPigment = aPigment;
    vSeed = aSeed.x;

    gl_Position = projectionMatrix * mvPos;
    gl_PointSize = clamp((0.95 + aSeed.z * 1.35 + burstLift * 1.15) * (uPixels / 820.0) * (4.4 / max(2.2, -mvPos.z)), 0.85, 3.8);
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
 * Mode: FINAL — Step 1 Living Silhouette (3D Sphere).
 * 3D rest-position skin (Chladni ridges, starburst ink, stepped contour bands, 3D spores)
 * layered over a 144-segment 3D sphere with 5 shape layers:
 * 1) 8% slow 3D noise morph (4-8s), 2) bass mass, 3) downbeat spring breath,
 * 4) onset travelling pseudopods (~600ms, ~3%), 5) small <=1.5% plate swell.
 */
export class FinalArtwork {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(42, 1, 0.1, 30);

  private backdropGeometry = new THREE.PlaneGeometry(2, 2);
  private backdropMaterial: THREE.ShaderMaterial;
  private bodyGeometry = new THREE.SphereGeometry(1, SPHERE_SEGMENTS, SPHERE_SEGMENTS);
  private bodyMaterial: THREE.ShaderMaterial;

  private grainGeometry = new THREE.BufferGeometry();
  private grainMaterial: THREE.ShaderMaterial;
  private grainPos = new Float32Array(GRAIN_COUNT * 3); // rest-position unit vectors on S^2
  private grainVel = new Float32Array(GRAIN_COUNT * 3);
  private grainLift = new Float32Array(GRAIN_COUNT);
  private grainVelLift = new Float32Array(GRAIN_COUNT);
  private grainSeed = new Float32Array(GRAIN_COUNT * 3);
  private pendingGrainBurst = 0;
  private grainWorkOut: [number, number, number, number] = [0, 0, 0, 0];

  private lensCanvas: HTMLCanvasElement;
  private lensCtx: CanvasRenderingContext2D;

  private tracker = new ChromaSpringTracker();
  private palette: MaterialPalette;
  private colorEngine: FinalColorEngine;
  private tempoEstimates: { timeSeconds: number; bpm: number }[] = [];

  private signature: SongSignature = signatureFromAnalysis(null);
  private audioSource?: AudioSource;
  private settings: ArtworkSettings;
  private tunables: Step1Tunables = { ...DEFAULT_STEP1_TUNABLES };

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

  private bassMass = 0.14;
  private energy = 0.12;
  private brightness = 0.25;
  private iridescence = 0;
  private loudnessScale = 0.16;
  private grainScatter = 0;
  private lastOnset = 0;
  private onsetCooldown = 0;
  private lastDownbeat = 0;

  private pseudopods: THREE.Vector4[] = Array.from(
    { length: MAX_PSEUDOPODS },
    () => new THREE.Vector4(0, 1, 0, 0),
  );
  private pseudopodVel: THREE.Vector3[] = Array.from(
    { length: MAX_PSEUDOPODS },
    () => new THREE.Vector3(0, 0, 0),
  );
  private pseudopodCursor = 0;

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
      'Living 3D Chladni organism responding to chroma, bass, downbeat, loudness, and cover ink',
    );
    this.renderer.domElement.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;';
    host.appendChild(this.renderer.domElement);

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

    const pseudopodUniforms = this.pseudopods.map((v) => v.clone());

    this.bodyMaterial = new THREE.ShaderMaterial({
      vertexShader: bodyVertex,
      fragmentShader: bodyFragment,
      uniforms: {
        uAmps: { value: this.tracker.amps },
        uTime: { value: 0 },
        uFlowTime: { value: 0 },
        uMorphAmp: { value: this.tunables.morphAmplitude },
        uMorphPeriod: { value: this.tunables.morphPeriod },
        uBassMass: { value: 0.14 },
        uMassGain: { value: this.tunables.massGain },
        uBreathScale: { value: 1.0 },
        uBreathGain: { value: this.tunables.breathGain },
        uPseudopodGain: { value: this.tunables.pseudopodGain },
        uSwellAmp: { value: this.tunables.swellAmplitude },
        uPseudopods: { value: pseudopodUniforms },
        uEnergy: { value: 0 },
        uBrightness: { value: 0.25 },
        uLoudnessScale: { value: 0.16 },
        uBandDensity: { value: 3.2 },
        uKeyHue: { value: this.colorEngine.resolvedFilmHue },
        uRainbowFlash: { value: 0 },
        uPrevPalette: { value: this.colorEngine.prevInkSlots.map((c) => c.clone()) },
        uNextPalette: { value: this.colorEngine.nextInkSlots.map((c) => c.clone()) },
        uTransitionProgress: { value: 1 },
        uLensPos: { value: this.lensPos },
        uLensActive: { value: 0 },
        uResolution: { value: new THREE.Vector2(1280, 800) },
      },
    });
    const body = new THREE.Mesh(this.bodyGeometry, this.bodyMaterial);
    body.frustumCulled = false;
    body.renderOrder = 0;
    this.scene.add(body);

    // Distribute spores uniformly across unit sphere S^2 via Fibonacci spiral + subtle jitter.
    let s = 0x42c9b117;
    const rand = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const pigments = new Float32Array(GRAIN_COUNT);
    for (let i = 0; i < GRAIN_COUNT; i += 1) {
      const y = 1 - (i / (GRAIN_COUNT - 1)) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * i + (rand() - 0.5) * 0.2;
      const nx = Math.cos(theta) * r;
      const nz = Math.sin(theta) * r;
      this.grainPos[i * 3] = nx;
      this.grainPos[i * 3 + 1] = y;
      this.grainPos[i * 3 + 2] = nz;
      this.grainSeed[i * 3] = rand();
      this.grainSeed[i * 3 + 1] = rand();
      this.grainSeed[i * 3 + 2] = rand();
      const p = rand();
      pigments[i] = p < 0.36 ? 0 : p < 0.68 ? 1 : p < 0.88 ? 2 : 3;
    }
    this.grainGeometry.setAttribute('position', new THREE.BufferAttribute(this.grainPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.grainGeometry.setAttribute('aSeed', new THREE.BufferAttribute(this.grainSeed, 3));
    this.grainGeometry.setAttribute('aPigment', new THREE.BufferAttribute(pigments, 1));
    this.grainGeometry.setAttribute('aLift', new THREE.BufferAttribute(this.grainLift, 1).setUsage(THREE.DynamicDrawUsage));

    this.grainMaterial = new THREE.ShaderMaterial({
      vertexShader: grainVertex,
      fragmentShader: grainFragment,
      uniforms: {
        uAmps: { value: this.tracker.amps },
        uTime: { value: 0 },
        uFlowTime: { value: 0 },
        uMorphAmp: { value: this.tunables.morphAmplitude },
        uMorphPeriod: { value: this.tunables.morphPeriod },
        uBassMass: { value: 0.14 },
        uMassGain: { value: this.tunables.massGain },
        uBreathScale: { value: 1.0 },
        uBreathGain: { value: this.tunables.breathGain },
        uPseudopodGain: { value: this.tunables.pseudopodGain },
        uSwellAmp: { value: this.tunables.swellAmplitude },
        uPseudopods: { value: pseudopodUniforms.map((v) => v.clone()) },
        uPixels: { value: 800 },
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
      const w = this.host.clientWidth;
      const h = this.host.clientHeight;
      const mx = this.lensPos.x * w;
      const my = this.lensPos.y * h;
      this.camera.updateMatrixWorld();

      // View-plane basis vectors for projecting the 3D living sphere's morphed silhouette.
      const camRight = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).normalize();
      const camUp = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 1).normalize();
      const morphGain = this.tunables?.morphAmplitude ?? 0.08;

      for (let i = 0; i < this.hoverOutline.length; i += 1) {
        const angle = (i / this.hoverOutline.length) * Math.PI * 2;
        const rx = Math.cos(angle);
        const ry = Math.sin(angle);
        const bulge = Math.sin(angle * 2 + this.elapsed * 0.65) * morphGain * 0.5;
        const rad = 1.26 * (1 + bulge + (this.bassMass ?? 0) * 0.048) * (this.breathScalePos ?? 1);
        this.hoverPoint
          .copy(camRight)
          .multiplyScalar(rx * rad)
          .addScaledVector(camUp, ry * rad)
          .project(this.camera);
        this.hoverOutline[i].set((this.hoverPoint.x + 1) * 0.5 * w, (this.hoverPoint.y + 1) * 0.5 * h);
      }

      let inside = false;
      let distanceSquared = Infinity;
      for (let i = 0, j = this.hoverOutline.length - 1; i < this.hoverOutline.length; j = i++) {
        const a = this.hoverOutline[j];
        const b = this.hoverOutline[i];
        if ((a.y > my) !== (b.y > my) && mx < ((b.x - a.x) * (my - a.y)) / (b.y - a.y) + a.x) {
          inside = !inside;
        }
        const dx = b.x - a.x;
        const dy = b.y - a.y;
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
    this.colorEngine.reset(this.signature);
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

  setStep1Tunables(tunables: Step1Tunables) {
    this.tunables = { ...tunables };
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

    this.renderer.render(this.scene, this.camera);
  };

  private spawnPseudopod(strength: number) {
    const idx = this.pseudopodCursor;
    this.pseudopodCursor = (this.pseudopodCursor + 1) % MAX_PSEUDOPODS;

    // Random unit point on the visible/lateral sphere surface + tangent drift direction.
    const u = Math.random();
    const v = Math.random();
    const theta = u * Math.PI * 2;
    const phi = Math.acos(2 * v - 1);
    const px = Math.sin(phi) * Math.cos(theta);
    const py = Math.cos(phi);
    const pz = Math.sin(phi) * Math.sin(theta);

    this.pseudopods[idx].set(px, py, pz, clamp(strength, 0.25, 1.0));

    // Orthogonal tangent travel velocity across the sphere (~1.2 rad/s during its 600ms lifetime).
    const rx = Math.random() - 0.5;
    const ry = Math.random() - 0.5;
    const rz = Math.random() - 0.5;
    const tx = py * rz - pz * ry;
    const ty = pz * rx - px * rz;
    const tz = px * ry - py * rx;
    const len = Math.max(1e-4, Math.hypot(tx, ty, tz));
    this.pseudopodVel[idx].set((tx / len) * 1.25, (ty / len) * 1.25, (tz / len) * 1.25);
  }

  private stepGrains(dt: number) {
    const amps = this.tracker.amps;
    const damping = Math.exp(-dt * (3.2 + (1 - this.energy) * 1.4));
    const liftDamping = Math.exp(-dt * 4.0);
    const attract = 0.056 * (0.55 + 0.65 * this.energy);
    const burst = this.pendingGrainBurst;
    this.pendingGrainBurst = 0;

    for (let i = 0; i < GRAIN_COUNT; i += 1) {
      const o3 = i * 3;
      const x = this.grainPos[o3];
      const y = this.grainPos[o3 + 1];
      const z = this.grainPos[o3 + 2];

      const [field, gx, gy, gz] = evaluateChladni3DWithGrad(amps, x, y, z, this.grainWorkOut);
      // Project 3D gradient onto unit sphere tangent plane.
      const gDotP = gx * x + gy * y + gz * z;
      const tx = gx - gDotP * x;
      const ty = gy - gDotP * y;
      const tz = gz - gDotP * z;

      const s0 = this.grainSeed[o3];
      const s1 = this.grainSeed[o3 + 1];
      const s2 = this.grainSeed[o3 + 2];

      let vx = this.grainVel[o3];
      let vy = this.grainVel[o3 + 1];
      let vz = this.grainVel[o3 + 2];
      let lift = this.grainLift[i];
      let vLift = this.grainVelLift[i];

      // Onset burst: spores scatter tangentially off nodal ridges & lift into halo around sphere.
      if (burst > 0.01) {
        const tLen = Math.hypot(tx, ty, tz);
        const nx = tLen > 0.01 ? tx / tLen : 0;
        const ny = tLen > 0.01 ? ty / tLen : 0;
        const nz = tLen > 0.01 ? tz / tLen : 0;
        const side = s1 > 0.5 ? 1 : -1;
        // Orthogonal swirl tangent cross(restDir, tNorm)
        const sx = y * nz - z * ny;
        const sy = z * nx - x * nz;
        const sz = x * ny - y * nx;
        const swirl = (s0 - 0.5) * 0.9;
        const kick = (0.45 + s2 * 0.90) * burst * 0.42;

        vx += (nx * side * 0.72 + sx * swirl) * kick;
        vy += (ny * side * 0.72 + sy * swirl) * kick;
        vz += (nz * side * 0.72 + sz * swirl) * kick;
        vLift += (0.35 + s2 * 0.65) * burst * 1.1;
      }

      // Chladni restoring pull draws spores smoothly back onto spherical nodal ridges.
      const tSq = tx * tx + ty * ty + tz * tz;
      const scale = clamp(-field / (tSq + 0.05), -2.4, 2.4);
      const settleBoost = 1.0 + Math.min(1.4, lift * 1.6);
      const ax = scale * tx * attract * settleBoost;
      const ay = scale * ty * attract * settleBoost;
      const az = scale * tz * attract * settleBoost;

      vx = clamp(vx * damping + ax * dt, -0.82, 0.82);
      vy = clamp(vy * damping + ay * dt, -0.82, 0.82);
      vz = clamp(vz * damping + az * dt, -0.82, 0.82);

      // Step along S^2 and re-normalize strictly onto unit sphere.
      const nx = x + vx * dt;
      const ny = y + vy * dt;
      const nz = z + vz * dt;
      const rLen = Math.max(1e-5, Math.hypot(nx, ny, nz));
      this.grainPos[o3] = nx / rLen;
      this.grainPos[o3 + 1] = ny / rLen;
      this.grainPos[o3 + 2] = nz / rLen;

      // Remove radial component from tangent velocity.
      const px = this.grainPos[o3];
      const py = this.grainPos[o3 + 1];
      const pz = this.grainPos[o3 + 2];
      const vDotP = vx * px + vy * py + vz * pz;
      this.grainVel[o3] = vx - vDotP * px;
      this.grainVel[o3 + 1] = vy - vDotP * py;
      this.grainVel[o3 + 2] = vz - vDotP * pz;

      vLift = vLift * liftDamping - lift * 10.5 * dt;
      lift = Math.max(0, Math.min(1.3, lift + vLift * dt));
      this.grainLift[i] = lift;
      this.grainVelLift[i] = vLift;
    }

    (this.grainGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.grainGeometry.getAttribute('aLift') as THREE.BufferAttribute).needsUpdate = true;
  }

  private drawLensHud() {
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    const ctx = this.lensCtx;
    ctx.clearRect(0, 0, w, h);

    if (this.showFps) {
      ctx.save();
      ctx.fillStyle = 'rgba(245, 242, 235, 0.58)';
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

    this.fpsAccum += rawDt;
    this.fpsFrames += 1;
    if (this.fpsAccum >= 0.4) {
      this.displayedFps = Math.max(1, Math.round(this.fpsFrames / this.fpsAccum));
      this.fpsAccum = 0;
      this.fpsFrames = 0;
    }

    const features = this.audioSource?.sample();
    if (this.paused) return;

    this.elapsed += dt;
    const playing = Boolean(this.audioSource?.isPlaying && features);
    const influence = this.settings.audioInfluence;
    const playbackTime = features?.playbackTime ?? 0;

    // 1. Chroma 12-mode skeleton (+100ms lookahead, 120ms filter, spring crossfade).
    const livePeaks = playing && features ? features.spectralPeaks ?? [] : [];
    this.tracker.update(dt, playing && influence > 0.001, this.signature, playbackTime, livePeaks);

    // 2. Breath: downbeat/phase critically damped spring (~2-3% radius).
    if (playing && features && influence > 0.001) {
      if (features.downbeatPulse > 0.72 && this.lastDownbeat <= 0.72) {
        this.breathScaleVel += 0.24 * Math.min(1.3, influence);
        this.grainScatter = clamp(this.grainScatter + 0.30 * Math.min(1.2, influence));
      }
      this.lastDownbeat = features.downbeatPulse;
      this.breathTarget = 1.0 + Math.sin(features.beatPhase * Math.PI * 2) * 0.012 * Math.min(1.2, influence);
    } else {
      this.lastDownbeat = 0;
      this.breathTarget = 1.0 + Math.sin(this.elapsed * 0.85) * 0.012;
    }
    const omegaBreath = 11.0;
    const breathAcc = -omegaBreath * omegaBreath * (this.breathScalePos - this.breathTarget) - 2 * omegaBreath * this.breathScaleVel;
    this.breathScaleVel += breathAcc * dt;
    this.breathScalePos = clamp(this.breathScalePos + this.breathScaleVel * dt, 0.965, 1.038);

    // 3. Mass (smoothed bass) & Energy & Brightness.
    const targetBass = playing && features ? clamp(features.bass * Math.min(1.3, influence)) : 0.14;
    const targetEnergy = playing && features ? clamp(features.rms * 1.15 * Math.min(1.3, influence)) : 0.10;
    this.bassMass += (targetBass - this.bassMass) * (1 - Math.exp(-dt * 2.6));
    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 2.4));

    const targetBright = playing && features ? clamp(features.brightness) : 0.25;
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 5.0));

    // 4. Advance & decay travelling pseudopods (~600ms lifetime, tau = 0.21s).
    for (let i = 0; i < MAX_PSEUDOPODS; i += 1) {
      const p = this.pseudopods[i];
      if (p.w > 0) {
        const v = this.pseudopodVel[i];
        const nx = p.x + v.x * dt;
        const ny = p.y + v.y * dt;
        const nz = p.z + v.z * dt;
        const len = Math.max(1e-5, Math.hypot(nx, ny, nz));
        p.x = nx / len;
        p.y = ny / len;
        p.z = nz / len;
        p.w *= Math.exp(-dt / 0.21);
        if (p.w < 0.01) p.w = 0;
      }
    }

    // 5. Onsets -> thin-film pulse, spore burst, rare peak rainbow, and travelling pseudopods.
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
        this.spawnPseudopod(hit);
      }
    } else {
      this.lastOnset = 0;
    }

    // 6. Color system (motif clusters + B&W synesthesia + rare rainbow).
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
    const gu = this.grainMaterial.uniforms;
    const prevUniforms = mu.uPrevPalette.value as THREE.Color[];
    const nextUniforms = mu.uNextPalette.value as THREE.Color[];
    const bodyPods = mu.uPseudopods.value as THREE.Vector4[];
    const grainPods = gu.uPseudopods.value as THREE.Vector4[];
    for (let i = 0; i < 5; i += 1) {
      prevUniforms[i].copy(this.colorEngine.prevInkSlots[i]);
      nextUniforms[i].copy(this.colorEngine.nextInkSlots[i]);
    }
    for (let i = 0; i < MAX_PSEUDOPODS; i += 1) {
      bodyPods[i].copy(this.pseudopods[i]);
      grainPods[i].copy(this.pseudopods[i]);
    }
    const gColors = gu.uGrainColors.value as THREE.Color[];
    gColors[0].copy(this.colorEngine.nextInkSlots[3]);
    gColors[1].copy(this.colorEngine.nextInkSlots[2]);
    gColors[2].copy(this.colorEngine.nextInkSlots[1]);
    gColors[3].copy(this.colorEngine.nextInkSlots[4]);

    mu.uTime.value = this.elapsed;
    mu.uFlowTime.value = this.flowTime;
    mu.uMorphAmp.value = this.tunables.morphAmplitude;
    mu.uMorphPeriod.value = this.tunables.morphPeriod;
    mu.uBassMass.value = this.bassMass;
    mu.uMassGain.value = this.tunables.massGain;
    mu.uBreathScale.value = this.breathScalePos;
    mu.uBreathGain.value = this.tunables.breathGain;
    mu.uPseudopodGain.value = this.tunables.pseudopodGain;
    mu.uSwellAmp.value = this.tunables.swellAmplitude;
    mu.uEnergy.value = this.energy;
    mu.uBrightness.value = this.brightness;
    mu.uLoudnessScale.value = this.loudnessScale;
    mu.uBandDensity.value = bandDensity;
    mu.uKeyHue.value = this.colorEngine.resolvedFilmHue;
    mu.uRainbowFlash.value = this.colorEngine.rainbowFlash;
    mu.uTransitionProgress.value = this.colorEngine.inkTransitionProgress;
    mu.uLensActive.value = this.lensActive;

    gu.uTime.value = this.elapsed;
    gu.uFlowTime.value = this.flowTime;
    gu.uMorphAmp.value = this.tunables.morphAmplitude;
    gu.uMorphPeriod.value = this.tunables.morphPeriod;
    gu.uBassMass.value = this.bassMass;
    gu.uMassGain.value = this.tunables.massGain;
    gu.uBreathScale.value = this.breathScalePos;
    gu.uBreathGain.value = this.tunables.breathGain;
    gu.uPseudopodGain.value = this.tunables.pseudopodGain;
    gu.uSwellAmp.value = this.tunables.swellAmplitude;
    gu.uBrightness.value = this.brightness;
    gu.uEnergy.value = this.energy;

    // Slow camera yaw/tilt (a few degrees, period ~20s) so the 3D form reads.
    const orbitAngle = Math.sin(this.elapsed * (Math.PI * 2 / 20)) * 0.24;
    const camY = -0.34 + Math.cos(this.elapsed * (Math.PI * 2 / 24)) * 0.14;
    const camDist = 6.35 - this.energy * 0.24;
    this.camera.position.set(Math.sin(orbitAngle) * camDist, camY, Math.cos(orbitAngle) * camDist);
    this.camera.lookAt(0, -0.52, 0);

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
