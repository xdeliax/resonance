import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { CHROMA_MODES, ChromaSpringTracker, evaluateChladniField, evaluateChladniGradient } from './finalSkeleton';
import { chooseMaterialPalette, type MaterialPalette } from './materialPalette';
import { sectionAt, signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

const MESH_SEGMENTS = 160;
const GRAIN_COUNT = 10000;
const MAX_PIXEL_RATIO = 1.5;
const LENS_RADIUS = 0.19;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

const backdropVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.9999, 1.0);
  }
`;

const backdropFragment = /* glsl */ `
  uniform float uBreathScale;
  uniform float uEnergy;
  varying vec2 vUv;

  float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    // Deep black gallery void with subtle contact shadow pool underneath the floating sculpture.
    vec3 col = vec3(0.016, 0.018, 0.022);
    float fy = (p.y + 0.72) * 3.8;
    float floorLift = exp(-(fy * fy)) * exp(-p.x * p.x * 1.4);
    col += vec3(0.022, 0.025, 0.030) * floorLift * (0.65 + 0.35 * uEnergy);

    // Contact shadow right beneath the body's lower edge, narrowing subtly as the body breathes upward.
    float shadowScale = 1.0 - (uBreathScale - 1.0) * 2.5;
    vec2 sPos = vec2(p.x / (0.62 * shadowScale), (p.y + 0.76) / 0.13);
    float contactShadow = exp(-dot(sPos, sPos) * 2.2);
    col *= (1.0 - contactShadow * 0.75);

    col += (hash(vUv * 860.0) - 0.5) * 0.014;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/** Shared Chladni 12-mode skeleton & asymmetric 3D sculptural body math. */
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
    // Low-frequency ~6.5% domain warp so the skeleton is organic, never a science grid.
    float wx = fbm(uv * 2.5 + vec2(flowT * 0.22, -flowT * 0.16)) - 0.5;
    float wy = fbm(uv * 2.5 + vec2(-flowT * 0.17 + 5.3, flowT * 0.20 + 2.1)) - 0.5;
    return clamp(uv + vec2(wx, wy) * 0.065, 0.0, 1.0);
  }

  float evalBodyMask(vec2 uv) {
    // Asymmetric, sculpted organic silhouette (shouldered & waisted, NOT a circular disc).
    vec2 p = uv * 2.0 - 1.0;
    float waist = 1.0 + 0.22 * sin(p.y * 2.6 + 0.55) - 0.14 * p.y;
    vec2 q = vec2(p.x / waist + 0.09 * sin(p.y * 1.9 - 0.4), p.y * 0.92 - 0.06 * p.x);
    float edgeWarp = (fbm(uv * 2.9 + vec2(1.7, -0.9)) - 0.5) * 0.28;
    float d = length(q) + edgeWarp;
    return 1.0 - smoothstep(0.66, 0.88, d);
  }

  vec3 evalBodyPos(vec2 uv, float amps[12], float breathScale, float swellStrength, float flowT) {
    vec2 p = uv * 2.0 - 1.0;
    float mask = evalBodyMask(uv);
    vec2 warped = warpSkeletonUv(uv, flowT);
    float field = evalChladniSum(warped, amps) * mask;

    // Monument-like 3D sculptural mass: folded oblique lobes + volumetric depth curl.
    float r = length(p);
    float dome = cos(clamp(r * 1.12, 0.0, 1.570796)) * 0.62;
    float drapeFold = sin(p.x * 2.4 - p.y * 1.8 + 0.6) * 0.24 * mask;
    float creaseIndent = (1.0 - smoothstep(0.0, 0.065, abs(field))) * 0.09 * mask;

    float x = (p.x * 1.48 + sin(p.y * 2.2 + drapeFold * 1.8) * 0.16 * mask) * breathScale;
    float y = (p.y * 1.58 + cos(p.x * 2.0 - drapeFold * 1.5) * 0.12 * mask + 0.08) * breathScale;
    float z = (dome + drapeFold + field * swellStrength - creaseIndent) * breathScale;
    return vec3(x, y, z);
  }
`;

const bodyVertex = /* glsl */ `
  uniform float uAmps[12];
  uniform float uBreathScale;
  uniform float uSwellStrength;
  uniform float uFlowTime;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vBodyMask;

  ${skeletonGlsl}

  void main() {
    vUv = uv;
    vBodyMask = evalBodyMask(uv);

    vec3 pos = evalBodyPos(uv, uAmps, uBreathScale, uSwellStrength, uFlowTime);
    float eps = 0.014;
    vec3 px = evalBodyPos(uv + vec2(eps, 0.0), uAmps, uBreathScale, uSwellStrength, uFlowTime);
    vec3 py = evalBodyPos(uv + vec2(0.0, eps), uAmps, uBreathScale, uSwellStrength, uFlowTime);
    vNormal = normalize(cross(px - pos, py - pos));
    if (vNormal.z < 0.0) vNormal = -vNormal;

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
  uniform float uIridescence;
  uniform vec2 uLensPos;
  uniform float uLensActive;
  uniform float uResolution;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vBodyMask;

  ${skeletonGlsl}

  vec3 thinFilmSpectrum(float t) {
    return 0.5 + 0.5 * cos(6.2831853 * (t + vec3(0.0, 0.33, 0.67)));
  }

  // Crisp Flow-Study ink color using tight 4+1 palette with zero muddy airbrushing.
  vec3 evalCrispInk(vec3 pal[5], vec2 inkUv, float field, vec2 gradDir, float flowT) {
    // Advect ink swirls smoothly along the ridges (-grad) & tangent direction.
    vec2 ridgeFlow = inkUv - gradDir * (field * 0.11) + vec2(-gradDir.y, gradDir.x) * (flowT * 0.09);
    float m1 = fbm(ridgeFlow * 3.4 + vec2(flowT * 0.14, -flowT * 0.10));
    float m2 = fbm(ridgeFlow * 6.8 - vec2(m1 * 1.15) + vec2(-flowT * 0.12, flowT * 0.15));

    // Dark obsidian/charcoal baseline (restrained, expensive look).
    vec3 col = pal[0];

    // Hard-edged ink strata (narrow smoothstep band) pooling in antinode swells.
    float swell = smoothstep(0.14, 0.30, abs(field));
    float band1 = smoothstep(0.46, 0.50, m1 * 0.65 + swell * 0.35);
    col = mix(col, pal[1], band1 * 0.92);

    float band2 = smoothstep(0.56, 0.60, m2 * 0.72 + swell * 0.28);
    col = mix(col, pal[2], band2 * 0.92);

    // Sculpted highlight ink catch along high crests.
    float bandLight = smoothstep(0.70, 0.74, m1 * 0.5 + swell * 0.52);
    col = mix(col, pal[3], bandLight * 0.72);

    // Crisp single accent ribbon tucked along select ridge borders.
    float accentSeam = smoothstep(0.64, 0.67, m2) * (1.0 - smoothstep(0.72, 0.75, m2)) * swell;
    col = mix(col, pal[4], accentSeam * 0.95);

    return col;
  }

  void main() {
    vec2 screenUv = gl_FragCoord.xy / max(1.0, uResolution);
    float lensDist = length(screenUv - uLensPos);
    float inLens = (1.0 - smoothstep(${(LENS_RADIUS - 0.008).toFixed(4)}, ${LENS_RADIUS.toFixed(4)}, lensDist)) * uLensActive;

    if (vBodyMask < 0.03 && inLens < 0.02) discard;

    // Evaluate Chladni field & smooth analytical gradient directly per-pixel to eliminate triangle/dFdx sawtooth aliasing.
    vec2 warpedUv = warpSkeletonUv(vUv, uFlowTime);
    float fieldRaw = evalChladniSum(warpedUv, uAmps);
    float eps = 0.004;
    float fx = evalChladniSum(warpedUv + vec2(eps, 0.0), uAmps) - evalChladniSum(warpedUv - vec2(eps, 0.0), uAmps);
    float fy = evalChladniSum(warpedUv + vec2(0.0, eps), uAmps) - evalChladniSum(warpedUv - vec2(0.0, eps), uAmps);
    vec2 fieldGrad = vec2(fx, fy) / (2.0 * eps);
    float gradMag = length(fieldGrad);
    vec2 gradDir = gradMag > 0.001 ? fieldGrad / gradMag : vec2(0.0, 1.0);

    // Euclidean signed distance to nodal lines (smooth, uniform width, zero sawtooth!).
    float field = fieldRaw * vBodyMask;
    float sd = abs(fieldRaw) / max(gradMag, 0.22);

    // Smoothly sharpened crease normal along nodal lines (no 2x2 block dFdx).
    float crease = 1.0 - smoothstep(0.0, 0.032, sd);
    vec3 N = normalize(vNormal + vec3(gradDir * (fieldRaw >= 0.0 ? 1.0 : -1.0), 0.0) * crease * 0.42);
    vec3 V = normalize(cameraPosition - vWorldPos);

    // Gallery chiaroscuro lighting: key light + grazing Fresnel rim light.
    vec3 keyLight = normalize(vec3(0.54, 0.68, 0.82));
    float diff = clamp(dot(N, keyLight), 0.0, 1.0);
    float fresnel = pow(max(0.0001, 1.0 - abs(dot(N, V))), 2.6);

    // Crisp Flow-Study ink on previous & next palettes.
    vec3 prevSkin = evalCrispInk(uPrevPalette, vUv, field, gradDir, uFlowTime);
    vec3 nextSkin = evalCrispInk(uNextPalette, vUv, field, gradDir, uFlowTime);

    // Section transition: new palette bleeds outward from the nodal lines (sd = 0), never passing through grey!
    float waveFront = uTransitionProgress * 0.62;
    float frontJitter = (fbm(vUv * 4.5) - 0.5) * 0.045;
    float transitionMask = uTransitionProgress >= 0.999
      ? 1.0
      : (uTransitionProgress <= 0.001 ? 0.0 : (1.0 - smoothstep(waveFront - 0.015, waveFront + 0.012, sd + frontJitter)));
    vec3 skin = mix(prevSkin, nextSkin, transitionMask);

    // Deepen nodal crease shadow slightly so folds feel physical.
    skin *= (1.0 - crease * 0.42);

    // Rationed lines: low-frequency regional mask shows ~30% of line length and leaves smooth zones intact.
    float regionMask = smoothstep(0.53, 0.68, fbm(vUv * 1.85 + vec2(uTime * 0.03, -uTime * 0.025)));
    float lineWidth = mix(0.0032, 0.0135, clamp(uEnergy, 0.0, 1.0));
    float fw = max(fwidth(sd), 0.0012);
    float line = (1.0 - smoothstep(lineWidth, lineWidth + fw * 1.6, sd)) * regionMask * vBodyMask;
    vec3 lineCol = mix(uNextPalette[0] * 0.5, uNextPalette[3], 0.35 + 0.45 * uBrightness);
    skin = mix(skin, lineCol, line * (0.45 + 0.50 * uEnergy));

    // Brightness controls surface sharpness & subtle mineral tooth.
    float tooth = noise(vUv * (220.0 + uBrightness * 260.0));
    float sharpSpec = pow(max(0.0001, diff), 3.0 + uBrightness * 14.0);
    skin *= (0.22 + 0.86 * pow(max(0.0001, diff), 1.25)) * (0.93 + (tooth - 0.5) * (0.09 + 0.20 * uBrightness));
    skin += uNextPalette[3] * sharpSpec * (0.06 + 0.16 * uBrightness);

    // Crisp sculptural Fresnel rim light separating the dark body from the black void.
    vec3 rimTint = mix(uNextPalette[1], uNextPalette[3], 0.45);
    skin += rimTint * fresnel * (0.28 + 0.25 * uEnergy);

    // Rationed Optics thin-film iridescence: ONLY on onsets & bright hits, strictly along high-curvature ridges.
    float ridgeCatch = clamp(crease * 0.85 + line * 0.9, 0.0, 1.0) * (0.35 + 0.65 * fresnel);
    vec3 oilGlint = thinFilmSpectrum(fresnel * 1.7 + sd * 3.5 + uBrightness * 0.4);
    skin += oilGlint * uIridescence * ridgeCatch;

    // Reveal Lens: clean, unwarped, un-masked mathematical Chladni skeleton blueprint inside cursor circle.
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

    float bezel = 1.0 - smoothstep(0.0, 0.0045, abs(lensDist - ${(LENS_RADIUS - 0.002).toFixed(4)}));
    vec3 finalCol = mix(skin, lensCol, inLens);
    finalCol = mix(finalCol, vec3(0.94, 0.92, 0.86), bezel * uLensActive * 0.92);

    float alpha = max(vBodyMask, inLens * 0.96);
    gl_FragColor = vec4(clamp(finalCol, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const grainVertex = /* glsl */ `
  uniform float uAmps[12];
  uniform float uBreathScale;
  uniform float uSwellStrength;
  uniform float uFlowTime;
  uniform float uPixels;
  uniform float uBrightness;
  uniform float uEnergy;

  attribute vec3 aSeed;
  attribute float aPigment;

  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  ${skeletonGlsl}

  void main() {
    vec2 uv = position.xy;
    float mask = evalBodyMask(uv);
    vec2 warped = warpSkeletonUv(uv, uFlowTime);
    float field = evalChladniSum(warped, uAmps) * mask;

    vec3 bodyPos = evalBodyPos(uv, uAmps, uBreathScale, uSwellStrength, uFlowTime);
    bodyPos.z += 0.015;

    vec4 mvPos = modelViewMatrix * vec4(bodyPos, 1.0);
    float nearNode = 1.0 - smoothstep(0.02, 0.36, abs(field));
    vAlpha = mask * clamp((0.24 + 0.56 * nearNode + 0.22 * uEnergy) * (0.50 + 0.50 * uBrightness), 0.12, 0.88);
    vPigment = aPigment;
    vSeed = aSeed.x;

    gl_Position = projectionMatrix * mvPos;
    gl_PointSize = clamp((0.95 + aSeed.z * 1.35) * (uPixels / 840.0) * (3.8 / max(1.5, -mvPos.z)), 0.85, 3.1);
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

/** Build a restrained 5-slot palette [darkBase, primary, secondary, light, accent] from the cover. */
function makePaletteSlots(palette: MaterialPalette, rotation = 0): THREE.Color[] {
  const darkBase = new THREE.Color(palette.ground).lerp(new THREE.Color('#090b0f'), 0.62);
  const roles = [
    new THREE.Color(palette.primary),
    new THREE.Color(palette.secondary),
    new THREE.Color(palette.shadow),
  ];
  const r = ((rotation % 3) + 3) % 3;
  const p0 = roles[r];
  const p1 = roles[(r + 1) % 3];
  const light = new THREE.Color(palette.light);
  const accent = new THREE.Color(palette.accent);
  return [darkBase, p0, p1, light, accent];
}

/**
 * Mode: FINAL — One Fused Living Organism.
 * Monument sculptural 3D body & breathing spring + 12-note Chladni skeleton
 * (30% rationed lines, migrating sand, outward section ink bleed, per-pixel SDF anti-aliasing,
 * and cursor Reveal Lens) + crisp Flow Study ink + rationed 300ms onset iridescence.
 */
export class FinalArtwork {
  readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(42, 1, 0.1, 30);

  private backdropGeometry = new THREE.PlaneGeometry(2, 2);
  private backdropMaterial: THREE.ShaderMaterial;
  private bodyGeometry = new THREE.PlaneGeometry(2, 2, MESH_SEGMENTS, MESH_SEGMENTS);
  private bodyMaterial: THREE.ShaderMaterial;

  private grainGeometry = new THREE.BufferGeometry();
  private grainMaterial: THREE.ShaderMaterial;
  private grainUv = new Float32Array(GRAIN_COUNT * 3);
  private grainVel = new Float32Array(GRAIN_COUNT * 2);
  private grainSeed = new Float32Array(GRAIN_COUNT * 3);

  private lensCanvas: HTMLCanvasElement;
  private lensCtx: CanvasRenderingContext2D;

  private tracker = new ChromaSpringTracker();
  private palette: MaterialPalette;
  private prevPaletteSlots: THREE.Color[];
  private nextPaletteSlots: THREE.Color[];
  private paletteRotation = 0;
  private transitionProgress = 1;

  private signature: SongSignature = signatureFromAnalysis(null);
  private audioSource?: AudioSource;
  private settings: ArtworkSettings;

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private flowTime = 0;
  private paused = false;
  private disposed = false;

  // Critically damped spring for 2-4% downbeat body breathing scale.
  private breathScalePos = 1.0;
  private breathScaleVel = 0;
  private breathTarget = 1.0;

  private bassMass = 0;
  private energy = 0;
  private brightness = 0.25;
  private iridescence = 0;
  private grainScatter = 0;
  private lastSectionStart = -1;
  private lastOnset = 0;
  private onsetCooldown = 0;
  private lastDownbeat = 0;

  private lensPos = new THREE.Vector2(0.5, 0.5);
  private lensTarget = 0;
  private lensActive = 0;

  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(private host: HTMLElement, profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.palette = chooseMaterialPalette(profile);
    this.prevPaletteSlots = makePaletteSlots(this.palette, 0);
    this.nextPaletteSlots = makePaletteSlots(this.palette, 0);

    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor('#050608');
    this.renderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
    this.renderer.domElement.setAttribute(
      'aria-label',
      'Final fused artwork: living 3D sculptural organism driven by Chladni harmonic skeleton and crisp cover-art ink',
    );
    host.appendChild(this.renderer.domElement);

    this.camera.position.set(0, 0.2, 4.9);
    this.camera.lookAt(0, 0, 0);

    this.backdropMaterial = new THREE.ShaderMaterial({
      vertexShader: backdropVertex,
      fragmentShader: backdropFragment,
      uniforms: {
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
        uAmps: { value: this.tracker.amps },
        uBreathScale: { value: 1.0 },
        uSwellStrength: { value: 0.24 },
        uFlowTime: { value: 0 },
        uTime: { value: 0 },
        uEnergy: { value: 0 },
        uBrightness: { value: 0.25 },
        uIridescence: { value: 0 },
        uPrevPalette: { value: this.prevPaletteSlots },
        uNextPalette: { value: this.nextPaletteSlots },
        uTransitionProgress: { value: 1 },
        uLensPos: { value: this.lensPos },
        uLensActive: { value: 0 },
        uResolution: { value: 760 },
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
        uAmps: { value: this.tracker.amps },
        uBreathScale: { value: 1.0 },
        uSwellStrength: { value: 0.24 },
        uFlowTime: { value: 0 },
        uPixels: { value: 760 },
        uBrightness: { value: 0.25 },
        uEnergy: { value: 0 },
        uGrainColors: {
          value: [
            this.nextPaletteSlots[3],
            this.nextPaletteSlots[2],
            this.nextPaletteSlots[1],
            this.nextPaletteSlots[4],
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
    if (r.width <= 0 || r.height <= 0) return;
    this.lensPos.set(
      clamp((e.clientX - r.left) / r.width),
      clamp(1 - (e.clientY - r.top) / r.height),
    );
    this.lensTarget = 1;
  };

  private onPointerLeave = () => {
    this.lensTarget = 0;
  };

  setAudioSource(source?: AudioSource) {
    this.audioSource = source;
  }

  setAnalysis(analysis: AudioAnalysis | null) {
    this.signature = signatureFromAnalysis(analysis);
    this.tracker.reset();
    this.lastSectionStart = -1;
    this.paletteRotation = 0;
    this.transitionProgress = 1;
    const resetSlots = makePaletteSlots(this.palette, 0);
    for (let i = 0; i < 5; i += 1) {
      this.prevPaletteSlots[i].copy(resetSlots[i]);
      this.nextPaletteSlots[i].copy(resetSlots[i]);
    }
  }

  setSettings(settings: ArtworkSettings) {
    this.settings = { ...settings };
  }

  setPaused(paused: boolean) {
    this.paused = paused;
  }

  private resize = () => {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(size, size, false);

    this.lensCanvas.width = Math.round(size * dpr);
    this.lensCanvas.height = Math.round(size * dpr);
    this.lensCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pixelDim = this.renderer.domElement.width;
    this.bodyMaterial.uniforms.uResolution.value = pixelDim;
    this.grainMaterial.uniforms.uPixels.value = pixelDim;
    this.renderer.render(this.scene, this.camera);
  };

  private stepGrains(dt: number) {
    const amps = this.tracker.amps;
    const damping = Math.exp(-dt * (3.2 + (1 - this.energy) * 1.6));
    const attract = 0.044 * (0.65 + 0.55 * this.energy);

    for (let i = 0; i < GRAIN_COUNT; i += 1) {
      const o3 = i * 3;
      const o2 = i * 2;
      const u = this.grainUv[o3];
      const v = this.grainUv[o3 + 1];

      const field = evaluateChladniField(amps, u, v);
      const [gx, gy] = evaluateChladniGradient(amps, u, v);
      const scale = clamp(-field / (gx * gx + gy * gy + 0.05), -2.2, 2.2);

      const s0 = this.grainSeed[o3];
      const scatterAng = s0 * 62.83 + this.elapsed * 3.1;
      const fx = scale * gx * attract - gy * 0.008 * (s0 - 0.5) + Math.cos(scatterAng) * this.grainScatter * 0.14;
      const fy = scale * gy * attract + gx * 0.008 * (s0 - 0.5) + Math.sin(scatterAng) * this.grainScatter * 0.14;

      let vx = clamp(this.grainVel[o2] * damping + fx * dt, -0.32, 0.32);
      let vy = clamp(this.grainVel[o2 + 1] * damping + fy * dt, -0.32, 0.32);
      let nu = u + vx * dt;
      let nv = v + vy * dt;

      if (nu < 0.05 || nu > 0.95) { nu = clamp(nu, 0.05, 0.95); vx *= -0.4; }
      if (nv < 0.05 || nv > 0.95) { nv = clamp(nv, 0.05, 0.95); vy *= -0.4; }

      this.grainVel[o2] = vx;
      this.grainVel[o2 + 1] = vy;
      this.grainUv[o3] = nu;
      this.grainUv[o3 + 1] = nv;
    }
    (this.grainGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  }

  private drawLensHud() {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    const ctx = this.lensCtx;
    ctx.clearRect(0, 0, size, size);
    if (this.lensActive < 0.02) return;

    const cx = this.lensPos.x * size;
    const cy = (1 - this.lensPos.y) * size;
    const r = LENS_RADIUS * size;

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
    const dt = Math.max(0, Math.min((now - (this.previousNow || now)) / 1000, 0.05));
    this.previousNow = now;

    const features = this.audioSource?.sample();
    if (this.paused) return;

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
        // Impulse pushes spring velocity upward for a natural 2-4% chest expansion.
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
      }
    } else {
      this.lastOnset = 0;
    }

    // 6. Section change -> outward palette bleed from nodal lines (never crossfading through grey).
    if (playing && features) {
      const section = sectionAt(this.signature, playbackTime);
      if (section && section.start !== this.lastSectionStart) {
        if (this.lastSectionStart >= 0) {
          for (let i = 0; i < 5; i += 1) {
            this.prevPaletteSlots[i].copy(this.nextPaletteSlots[i]);
          }
          this.paletteRotation = (this.paletteRotation + 1) % 3;
          const nextSlots = makePaletteSlots(this.palette, this.paletteRotation);
          for (let i = 0; i < 5; i += 1) {
            this.nextPaletteSlots[i].copy(nextSlots[i]);
          }
          this.transitionProgress = 0;
        }
        this.lastSectionStart = section.start;
      }
    }
    if (this.transitionProgress < 1) {
      this.transitionProgress = Math.min(1, this.transitionProgress + dt / 1.35);
    }

    this.flowTime += dt * (0.16 + this.energy * 0.48) * (0.4 + this.settings.flowStrength * 0.75);
    this.lensActive += (this.lensTarget - this.lensActive) * (1 - Math.exp(-dt * 14));
    this.stepGrains(dt);

    const swellStrength = (0.20 + this.bassMass * 0.36 + this.energy * 0.24) * (0.45 + this.settings.flowStrength * 0.65);

    const bu = this.backdropMaterial.uniforms;
    bu.uBreathScale.value = this.breathScalePos;
    bu.uEnergy.value = this.energy;

    const mu = this.bodyMaterial.uniforms;
    mu.uBreathScale.value = this.breathScalePos;
    mu.uSwellStrength.value = swellStrength;
    mu.uFlowTime.value = this.flowTime;
    mu.uTime.value = this.elapsed;
    mu.uEnergy.value = this.energy;
    mu.uBrightness.value = this.brightness;
    mu.uIridescence.value = this.iridescence;
    mu.uTransitionProgress.value = this.transitionProgress;
    mu.uLensActive.value = this.lensActive;

    const gu = this.grainMaterial.uniforms;
    gu.uBreathScale.value = this.breathScalePos;
    gu.uSwellStrength.value = swellStrength;
    gu.uFlowTime.value = this.flowTime;
    gu.uBrightness.value = this.brightness;
    gu.uEnergy.value = this.energy;

    // Slow camera tilt / orbit around the 3D body so its sculptural volume & silhouette read clearly.
    const orbitAngle = Math.sin(this.elapsed * 0.16) * 0.24;
    const camY = 0.24 + Math.cos(this.elapsed * 0.12) * 0.18;
    const camDist = 4.9 - this.energy * 0.32;
    this.camera.position.set(Math.sin(orbitAngle) * camDist, camY, Math.cos(orbitAngle) * camDist);
    this.camera.lookAt(0, 0.04, 0);

    this.renderer.render(this.scene, this.camera);
    this.drawLensHud();
  };

  dispose() {
    if (this.disposed) return;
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
