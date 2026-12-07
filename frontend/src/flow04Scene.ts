import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import {
  FLOW04_GRAINS, FLOW04_STEP, Flow04Motion,
  type Flow04Diagnostics,
} from './flow04Motion';
import type { Flow04Color } from './flow04Score';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

const FLOW_SIZE = 160;
const HISTORY_SIZE = 768;
const MAX_PIXEL_RATIO = 1.5;

const fullScreenVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const noiseGlsl = /* glsl */ `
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
    float total = 0.0, weight = 0.5;
    for (int i = 0; i < 4; i++) {
      total += noise(p) * weight;
      p = mat2(1.62, 1.18, -1.18, 1.62) * p + 11.7;
      weight *= 0.5;
    }
    return total;
  }
`;

/** Shared diagonal undulating ribbon wave coordinate & mass field for Panel 04. */
const fieldMathGlsl = /* glsl */ `
  struct Panel04Field {
    float stream;
    float along;
    float across;
    float corridor;
    float ripple;
    vec2 waveGrad;
    float plateVal;
    float plateGradMag;
    vec2 matUv;
  };

  Panel04Field evalPanel04Field(
    vec2 uv,
    vec4 flow,
    vec4 wave,
    vec4 plate,
    vec2 plateGrad,
    float time,
    float energy,
    float forward,
    float bandWidth,
    float flowStrength
  ) {
    Panel04Field res;
    res.ripple = wave.r;
    res.waveGrad = wave.gb;
    res.plateVal = plate.r;
    res.plateGradMag = length(plateGrad);

    // Advected material coordinates preserve the history of past surges and turns.
    res.matUv = uv - flow.zw * (0.46 + 0.34 * energy) * (0.75 + 0.35 * flowStrength)
      + res.waveGrad * 0.012;

    // Sweeping ~25 deg upward-right diagonal axis (Panel 04 orientation).
    float ang = 0.43;
    float c = cos(ang), s = sin(ang);
    vec2 p = res.matUv - 0.5;
    res.along = p.x * c + p.y * s;
    res.across = -p.x * s + p.y * c;

    // Gentle traveling undulation along the diagonal ribbon river.
    float drift = time * (0.14 + 0.16 * max(0.0, forward)) + flow.z * 1.4;
    float undulation =
      0.135 * sin(res.along * 5.2 - drift + 0.35)
      + 0.058 * sin(res.along * 9.8 + drift * 0.7 - 1.1)
      + 0.028 * cos(res.along * 15.4 - drift * 1.3)
      + (fbm(res.matUv * 2.7 + vec2(flow.w * 0.6, -flow.z * 0.5)) - 0.5) * 0.17;

    // Attacks (TravellingWave) & acoustic modes (PhysicalPlateField) bend and pinch the stream.
    float wavePush = res.ripple * 0.68;
    float plateWarp = (res.plateVal - 0.36) * 0.13;
    res.stream = res.across - undulation + wavePush + plateWarp;

    // Central sweeping contour corridor + secondary outer wave folds.
    float width = 0.24 + 0.10 * bandWidth;
    float mainBand = exp(-pow(res.stream / width, 2.0));
    float upperFold = exp(-pow((res.stream - 0.46) / (width * 0.72), 2.0)) * 0.72;
    float lowerFold = exp(-pow((res.stream + 0.44) / (width * 0.68), 2.0)) * 0.78;
    res.corridor = clamp(mainBand + upperFold + lowerFold, 0.0, 1.0);
    return res;
  }
`;

const flowFragment = /* glsl */ `
  uniform sampler2D uPrevious;
  uniform sampler2D uWave;
  uniform sampler2D uPlate;
  uniform float uTime;
  uniform float uDelta;
  uniform float uFlowStrength;
  uniform float uPersistence;
  uniform float uFlowSpeed;
  uniform float uForward;
  uniform float uBass;
  uniform float uEnergy;
  uniform vec2 uKick;
  uniform vec3 uPointer;
  varying vec2 vUv;
  ${noiseGlsl}

  void main() {
    vec2 uv = vUv;
    vec2 oldVel = texture2D(uPrevious, uv).xy;
    vec2 backUv = clamp(uv - oldVel * uDelta * 0.72, 0.002, 0.998);
    vec4 carried = texture2D(uPrevious, backUv);
    vec2 texel = vec2(1.0 / ${FLOW_SIZE}.0);
    vec4 neighbors = (
      texture2D(uPrevious, backUv + vec2(texel.x, 0.0))
      + texture2D(uPrevious, backUv - vec2(texel.x, 0.0))
      + texture2D(uPrevious, backUv + vec2(0.0, texel.y))
      + texture2D(uPrevious, backUv - vec2(0.0, texel.y))
    ) * 0.25;
    vec2 vel = mix(carried.xy, neighbors.xy, 0.10);

    // Diagonal curl field aligned with Panel 04 sweep.
    vec2 diag = vec2(0.909, 0.417);
    float eps = 0.015;
    vec2 p = uv * 3.0 + diag * (uTime * (0.04 + uFlowSpeed * 0.22));
    float n1 = fbm(p + vec2(0.0, eps));
    float n0 = fbm(p - vec2(0.0, eps));
    float m1 = fbm(p + vec2(eps, 0.0));
    float m0 = fbm(p - vec2(eps, 0.0));
    vec2 curl = vec2(n1 - n0, m0 - m1) / (2.0 * eps);

    // Plate nodal gradient pushes pigment toward seams.
    vec2 plateGrad = vec2(
      texture2D(uPlate, uv + vec2(0.02, 0.0)).r - texture2D(uPlate, uv - vec2(0.02, 0.0)).r,
      texture2D(uPlate, uv + vec2(0.0, 0.02)).r - texture2D(uPlate, uv - vec2(0.0, 0.02)).r
    );
    vec4 wave = texture2D(uWave, uv);

    vec2 force = curl * (0.045 + 0.08 * uBass + 0.06 * uEnergy) * uFlowStrength;
    force += diag * (uForward * (0.045 + 0.12 * uFlowSpeed + 0.08 * uEnergy) * uFlowStrength);
    force += uKick * 0.42;
    force += vec2(-wave.g - wave.b * 0.35, -wave.b + wave.g * 0.35) * 0.22;
    force -= plateGrad * 0.16;

    vec2 mouse = uv - uPointer.xy;
    float mFalloff = exp(-dot(mouse, mouse) / 0.004);
    force += vec2(-mouse.y, mouse.x) * mFalloff * uPointer.z * 1.4;

    // Quiet sections damp more strongly so waves and grains settle smoothly.
    float quietDamp = mix(3.2, 1.35, clamp(uEnergy * 1.15, 0.0, 1.0));
    float damping = mix(quietDamp + 1.2, quietDamp * 0.65, clamp(uPersistence, 0.0, 1.0));
    vel = clamp(vel * exp(-damping * uDelta) + force * uDelta, vec2(-0.18), vec2(0.18));

    float travelDecay = mix(0.45, 0.16, clamp(uPersistence * 0.65 + uEnergy * 0.35, 0.0, 1.0));
    vec2 travel = carried.zw * exp(-travelDecay * uDelta) + vel * (1.85 * uDelta);
    travel = travel / max(1.0, length(travel) / 0.24);
    gl_FragColor = vec4(vel, travel);
  }
`;

const historyFragment = /* glsl */ `
  uniform sampler2D uHistory;
  uniform sampler2D uFlow;
  uniform sampler2D uWave;
  uniform sampler2D uPlate;
  uniform vec3 uCream;
  uniform vec3 uCerulean;
  uniform vec3 uDeepTeal;
  uniform vec3 uGold;
  uniform vec3 uOchre;
  uniform vec3 uRed;
  uniform vec3 uInk;
  uniform float uTime;
  uniform float uDelta;
  uniform float uEnergy;
  uniform float uDetail;
  uniform float uForward;
  uniform float uBandWidth;
  uniform float uFlowStrength;
  uniform float uPaint;
  uniform float uWarm;
  uniform float uNoiseAmp;
  uniform float uSeedMix;
  varying vec2 vUv;
  ${noiseGlsl}
  ${fieldMathGlsl}

  vec3 evalVelvetMasses(vec2 uv, Panel04Field f) {
    float warp = (fbm(f.matUv * 3.4) - 0.5) * (0.10 + 0.08 * uNoiseAmp);
    float s = f.stream + warp;

    // Velvety tonal modulation inside the broad teal and cream masses.
    float velvet = fbm(f.matUv * 4.2 + vec2(1.7, -2.3));
    float fineTooth = noise(uv * 85.0);
    vec3 tealMass = mix(uDeepTeal, uCerulean, smoothstep(0.24, 0.78, velvet + f.plateVal * 0.18));
    vec3 goldMass = mix(uOchre, uGold, smoothstep(0.25, 0.78, velvet + uWarm * 0.25));
    vec3 creamMass = uCream * (0.94 + 0.08 * velvet);

    // Base alternation across the diagonal sweep:
    // upper-left deep teal/charcoal -> central warm gold & cream -> lower-right charcoal/teal.
    vec3 col = tealMass;

    // Broad cream parchment ribbon below center and upper-mid pocket.
    float creamLower = smoothstep(-0.34, -0.14, s) * (1.0 - smoothstep(-0.02, 0.14, s));
    float creamUpper = smoothstep(0.28, 0.42, s) * (1.0 - smoothstep(0.56, 0.74, s));
    col = mix(col, creamMass, clamp(creamLower + creamUpper * 0.85, 0.0, 1.0));

    // Central undulating ochre/gold wave corridor (expands during warm/energetic surges).
    float goldWidth = 0.12 + 0.11 * uWarm + 0.06 * uEnergy;
    float goldWave = exp(-pow((s - 0.02 * sin(f.along * 4.0)) / goldWidth, 2.0));
    float goldIsland = smoothstep(0.45, 0.78, velvet) * f.corridor * (0.45 + 0.45 * uWarm);
    col = mix(col, goldMass, clamp(goldWave * (0.72 + 0.25 * uWarm) + goldIsland * 0.55, 0.0, 0.96));

    // Deep charcoal/ink grounding masses in upper-left & lower-right diagonal bands.
    float inkLower = smoothstep(-0.56, -0.38, s) * (1.0 - smoothstep(-0.26, -0.16, s));
    float inkCorner = smoothstep(0.42, 0.72, -f.along * 0.45 + s * 0.85);
    col = mix(col, uInk * (0.92 + 0.12 * fineTooth), clamp(inkLower * 0.92 + inkCorner * 0.88, 0.0, 0.96));

    // Crisp vermilion/terracotta slivers tucked along specific fold seams (upper-left & lower-right).
    float redSeamLower = exp(-pow((s + 0.35 + 0.04 * sin(f.along * 6.0)) / 0.022, 2.0))
      * smoothstep(-0.15, 0.38, f.along);
    float redSeamUpper = exp(-pow((s - 0.43 - 0.03 * cos(f.along * 5.0)) / 0.020, 2.0))
      * smoothstep(0.05, 0.45, -f.along);
    float redMask = clamp((redSeamLower + redSeamUpper) * (0.65 + 0.45 * uDetail + 0.35 * abs(f.ripple) * 3.0), 0.0, 0.94);
    col = mix(col, uRed, redMask);

    return col;
  }

  void main() {
    vec2 uv = vUv;
    vec4 flow = texture2D(uFlow, uv);
    vec4 wave = texture2D(uWave, uv);
    vec4 plate = texture2D(uPlate, uv);
    vec2 plateGrad = vec2(
      texture2D(uPlate, uv + vec2(0.022, 0.0)).r - texture2D(uPlate, uv - vec2(0.022, 0.0)).r,
      texture2D(uPlate, uv + vec2(0.0, 0.022)).r - texture2D(uPlate, uv - vec2(0.0, 0.022)).r
    );

    Panel04Field f = evalPanel04Field(
      uv, flow, wave, plate, plateGrad, uTime, uEnergy, uForward, uBandWidth, uFlowStrength
    );
    vec3 fresh = evalVelvetMasses(uv, f);

    if (uSeedMix > 0.5) {
      gl_FragColor = vec4(fresh, 1.0);
      return;
    }

    // Advect persistent history gently along the velocity field so past wakes linger.
    vec2 prevUv = clamp(uv - flow.xy * uDelta * 0.14, 0.001, 0.999);
    vec3 prev = texture2D(uHistory, prevUv).rgb;
    float rate = clamp(uDelta * (0.8 + uPaint * 3.2 + uEnergy * 2.2), 0.015, 0.24);
    vec3 blended = mix(prev, fresh, rate);
    gl_FragColor = vec4(blended, 1.0);
  }
`;

const displayFragment = /* glsl */ `
  uniform sampler2D uHistory;
  uniform sampler2D uFlow;
  uniform sampler2D uWave;
  uniform sampler2D uPlate;
  uniform vec3 uCream;
  uniform vec3 uCerulean;
  uniform vec3 uDeepTeal;
  uniform vec3 uGold;
  uniform vec3 uOchre;
  uniform vec3 uRed;
  uniform vec3 uInk;
  uniform float uTime;
  uniform float uBands;
  uniform float uNoiseAmp;
  uniform float uDetail;
  uniform float uForward;
  uniform float uBandWidth;
  uniform float uGrain;
  uniform float uWarm;
  uniform float uSat;
  uniform float uValue;
  uniform float uEnergy;
  uniform float uPinch;
  uniform float uFlowStrength;
  uniform float uRibbonThickness;
  varying vec2 vUv;
  ${noiseGlsl}
  ${fieldMathGlsl}

  vec3 adjustSatVal(vec3 col, float sat, float val) {
    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(luma), col, sat);
    return col * val;
  }

  void main() {
    vec2 uv = vUv;
    vec4 flow = texture2D(uFlow, uv);
    vec4 wave = texture2D(uWave, uv);
    vec4 plate = texture2D(uPlate, uv);
    vec2 plateGrad = vec2(
      texture2D(uPlate, uv + vec2(0.022, 0.0)).r - texture2D(uPlate, uv - vec2(0.022, 0.0)).r,
      texture2D(uPlate, uv + vec2(0.0, 0.022)).r - texture2D(uPlate, uv - vec2(0.0, 0.022)).r
    );

    Panel04Field f = evalPanel04Field(
      uv, flow, wave, plate, plateGrad, uTime, uEnergy, uForward, uBandWidth, uFlowStrength
    );

    // Base velvety pigment from the evolving visual history buffer.
    vec3 color = texture2D(uHistory, uv).rgb;

    // Crisp live seam/fold shading for sculptural depth without muddying history.
    float foldShadow = exp(-pow((f.stream + 0.16) / 0.065, 2.0)) * 0.14
      + exp(-pow((f.stream - 0.30) / 0.055, 2.0)) * 0.12;
    color *= (1.0 - foldShadow);

    // --- Panel 04: Dense parallel contour lines ---
    // Attacks (waveGrad + uPinch) and plate nodes compress/pinch the contour spacing.
    float pinch = 1.0
      + clamp(length(f.waveGrad) * 0.32 + abs(f.ripple) * 3.0 + uPinch * 0.45, 0.0, 1.55)
      + f.plateGradMag * 0.09;
    float fineWrinkle = (fbm(f.matUv * 5.2 + vec2(f.along * 1.4, 0.0)) - 0.5) * (0.32 + uNoiseAmp * 0.42);
    float bandFreq = mix(9.0, 26.0, clamp((uBands - 4.0) / 16.0, 0.0, 1.0));
    float contourCoord = (f.stream + fineWrinkle * 0.085) * bandFreq * pinch;

    float fw = max(fwidth(contourCoord), 0.002);
    float phase = fract(contourCoord);
    float distToLine = min(phase, 1.0 - phase);
    float halfWidth = clamp(0.095 * uRibbonThickness, 0.04, 0.24);
    float line = 1.0 - smoothstep(halfWidth, halfWidth + fw * 1.45, distToLine);

    // Subtle 3D ridge shading inside each ribbon stratum (lit crest, crisp ink groove).
    float ridge = smoothstep(0.16, 0.52, phase) * (1.0 - smoothstep(0.62, 0.94, phase));
    float corridorMask = smoothstep(0.16, 0.68, f.corridor);

    // Alternate dark ink grooves in light/gold zones and crisp cream/cerulean grooves in dark zones.
    float bgLuma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    vec3 grooveColor = mix(uDeepTeal * 0.45, uInk, smoothstep(0.14, 0.48, bgLuma));
    vec3 crestColor = mix(uCream, uGold, clamp(uWarm * 0.65 + (1.0 - abs(f.stream) * 2.2) * 0.35, 0.0, 1.0));

    color = mix(color, crestColor, ridge * corridorMask * 0.19);
    color = mix(color, grooveColor, line * corridorMask * (0.72 + 0.16 * uDetail));

    // --- Panel 02: Tactile granular pigment & mineral edge deposits along wave crests & seams ---
    float seamBand = exp(-pow((abs(f.stream) - 0.12) / 0.055, 2.0))
      + exp(-pow((abs(f.stream) - 0.36) / 0.045, 2.0)) * 0.75;
    float crestDeposit = smoothstep(0.35, 0.85, f.corridor) * (0.45 + 0.55 * clamp(abs(f.ripple) * 3.5 + f.plateVal, 0.0, 1.0));
    float macroGranule = fbm(f.matUv * 26.0 + vec2(flow.z * 2.5, -flow.w * 2.0));
    float microGranule = noise(uv * 190.0 + f.waveGrad * 0.5);
    float mineralSalt = noise(uv * 340.0);

    float goldCrust = smoothstep(0.56, 0.80, macroGranule * 0.65 + microGranule * 0.35)
      * clamp(seamBand * 0.9 + crestDeposit * 0.45, 0.0, 1.0)
      * (0.42 + 0.58 * uGrain);
    vec3 mineralGold = mix(uOchre, uGold, smoothstep(0.35, 0.85, mineralSalt));
    color = mix(color, mineralGold, clamp(goldCrust * 0.85, 0.0, 0.88));

    // Fine pale parchment & dark mineral speckles along seams.
    float creamSpeck = smoothstep(0.84, 0.96, mineralSalt) * clamp(seamBand + f.plateGradMag * 0.15, 0.0, 1.0);
    color = mix(color, uCream, creamSpeck * (0.40 + 0.45 * uGrain));
    float darkSpeck = smoothstep(0.86, 0.97, noise(uv * 290.0 + 17.3)) * seamBand;
    color = mix(color, uInk, darkSpeck * 0.42);

    // Matte cotton-rag paper tooth across the whole artwork (no plastic smoothness).
    float paperFiber = noise(uv * 220.0) * 0.6 + noise(uv * 540.0) * 0.4;
    color *= 0.93 + 0.13 * paperFiber;

    color = adjustSatVal(color, uSat, uValue);
    gl_FragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const grainVertex = /* glsl */ `
  uniform sampler2D uWave;
  uniform sampler2D uPlate;
  uniform float uPixels;
  uniform float uGrain;
  uniform float uParticleScale;
  attribute vec3 aSeed;
  attribute float aPigment;
  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  void main() {
    vec2 uv = position.xy;
    float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    vec4 wave = texture2D(uWave, uv);
    float plateVib = texture2D(uPlate, uv).r;

    // Mineral pigment gathers along Chladni nodal seams and lifts along wave wakes.
    float nodal = 1.0 - smoothstep(0.08, 0.62, plateVib);
    float wake = clamp(abs(wave.r) * 3.8 + length(wave.gb) * 0.28, 0.0, 1.0);
    vAlpha = clamp((0.30 + 0.52 * nodal + 0.36 * wake) * (0.55 + 0.55 * uGrain), 0.08, 0.92)
      * smoothstep(0.004, 0.032, edge);
    vPigment = aPigment;
    vSeed = aSeed.x;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.02, 1.0);
    gl_PointSize = clamp((1.15 + aSeed.z * 1.65) * (uPixels / 780.0) * uParticleScale, 1.0, 5.0);
  }
`;

const grainFragment = /* glsl */ `
  uniform vec3 uGrainColors[5];
  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    // Slightly irregular mineral crumb silhouette (never a soft glowing halo).
    float wobble = 0.14 * sin(atan(p.y, p.x) * 3.0 + vSeed * 19.0);
    float r = length(p) + wobble;
    if (r > 0.88 || vAlpha < 0.02) discard;
    int idx = int(vPigment + 0.5);
    vec3 col = uGrainColors[0];
    for (int i = 0; i < 5; i++) {
      if (idx == i) col = uGrainColors[i];
    }
    float edgeSoft = 1.0 - smoothstep(0.60, 0.88, r);
    gl_FragColor = vec4(col, vAlpha * edgeSoft);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function toLinearColor(c: Flow04Color): THREE.Color {
  return new THREE.Color().setRGB(c.r, c.g, c.b, THREE.SRGBColorSpace);
}

/**
 * Panel 04 — Flow × Resonance renderer.
 * Reusable WebGL visualization driven by `Flow04Motion` and `Flow04Score`.
 */
export class Flow04Artwork {
  readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
  private scene = new THREE.Scene();
  private flowScene = new THREE.Scene();
  private historyScene = new THREE.Scene();
  private camera = new THREE.Camera();
  private plane = new THREE.PlaneGeometry(2, 2);

  private flowTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private historyTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private flowRead = 0;
  private historyRead = 0;
  private historySeeded = false;

  private waveData = new Float32Array(64 * 64 * 4);
  private plateData = new Uint8Array(48 * 48 * 4);
  private waveTexture: THREE.DataTexture;
  private plateTexture: THREE.DataTexture;

  private flowMaterial: THREE.ShaderMaterial;
  private historyMaterial: THREE.ShaderMaterial;
  private displayMaterial: THREE.ShaderMaterial;
  private grainMaterial: THREE.ShaderMaterial;
  private grainGeometry = new THREE.BufferGeometry();

  private engine: Flow04Motion;
  private analysis: AudioAnalysis | null = null;
  private source?: AudioSource;
  private audio?: HTMLAudioElement;
  private onStop = () => {};

  private raf = 0;
  private previousNow = 0;
  private accumulator = 0;
  private idleClock = 0;
  private paused = false;
  private disposed = false;
  private hasSyncedPlayback = false;
  private previewPlaying = false;
  private settings: ArtworkSettings;
  private pointer = new THREE.Vector3(-2, -2, 0);
  private pointerActive = false;
  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(private host: HTMLElement, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.engine = new Flow04Motion(null);

    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor('#111315');
    this.renderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
    this.renderer.domElement.setAttribute(
      'aria-label',
      'Panel 04 — Flow × Resonance: undulating ribbon contours and granular pigment waves',
    );
    host.appendChild(this.renderer.domElement);

    const flowOpts: THREE.RenderTargetOptions = {
      format: THREE.RGBAFormat,
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    };
    this.flowTargets = [
      new THREE.WebGLRenderTarget(FLOW_SIZE, FLOW_SIZE, flowOpts),
      new THREE.WebGLRenderTarget(FLOW_SIZE, FLOW_SIZE, flowOpts),
    ];
    this.historyTargets = [
      new THREE.WebGLRenderTarget(HISTORY_SIZE, HISTORY_SIZE, flowOpts),
      new THREE.WebGLRenderTarget(HISTORY_SIZE, HISTORY_SIZE, flowOpts),
    ];

    this.waveTexture = new THREE.DataTexture(
      this.waveData,
      this.engine.wave.size,
      this.engine.wave.size,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    this.waveTexture.minFilter = THREE.LinearFilter;
    this.waveTexture.magFilter = THREE.LinearFilter;
    this.waveTexture.needsUpdate = true;

    this.plateTexture = new THREE.DataTexture(
      this.plateData,
      this.engine.plate.size,
      this.engine.plate.size,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.plateTexture.minFilter = THREE.LinearFilter;
    this.plateTexture.magFilter = THREE.LinearFilter;
    this.plateTexture.needsUpdate = true;

    const pal = this.engine.score.palette;
    const cream = toLinearColor(pal.cream);
    const cerulean = toLinearColor(pal.turquoise);
    const deepTeal = toLinearColor(pal.deepTeal);
    const gold = toLinearColor(pal.gold);
    const ochre = toLinearColor(pal.ochre);
    const red = toLinearColor(pal.red);
    const ink = toLinearColor(pal.ink);

    this.flowMaterial = new THREE.ShaderMaterial({
      vertexShader: fullScreenVertex,
      fragmentShader: flowFragment,
      uniforms: {
        uPrevious: { value: this.flowTargets[0].texture },
        uWave: { value: this.waveTexture },
        uPlate: { value: this.plateTexture },
        uTime: { value: 0 },
        uDelta: { value: FLOW04_STEP },
        uFlowStrength: { value: this.settings.flowStrength },
        uPersistence: { value: this.settings.persistence },
        uFlowSpeed: { value: this.engine.state.flowSpeed },
        uForward: { value: this.engine.forward },
        uBass: { value: 0 },
        uEnergy: { value: 0 },
        uKick: { value: new THREE.Vector2(0, 0) },
        uPointer: { value: this.pointer },
      },
      depthTest: false,
      depthWrite: false,
    });
    this.flowScene.add(new THREE.Mesh(this.plane, this.flowMaterial));

    const paletteUniforms = {
      uCream: { value: cream },
      uCerulean: { value: cerulean },
      uDeepTeal: { value: deepTeal },
      uGold: { value: gold },
      uOchre: { value: ochre },
      uRed: { value: red },
      uInk: { value: ink },
    };

    this.historyMaterial = new THREE.ShaderMaterial({
      vertexShader: fullScreenVertex,
      fragmentShader: historyFragment,
      uniforms: {
        ...paletteUniforms,
        uHistory: { value: this.historyTargets[0].texture },
        uFlow: { value: this.flowTargets[0].texture },
        uWave: { value: this.waveTexture },
        uPlate: { value: this.plateTexture },
        uTime: { value: 0 },
        uDelta: { value: FLOW04_STEP },
        uEnergy: { value: 0 },
        uDetail: { value: 0 },
        uForward: { value: 0 },
        uBandWidth: { value: this.engine.state.bandWidth },
        uFlowStrength: { value: this.settings.flowStrength },
        uPaint: { value: this.engine.state.paint },
        uWarm: { value: this.engine.state.warm },
        uNoiseAmp: { value: this.engine.state.noiseAmp },
        uSeedMix: { value: 1 },
      },
      depthTest: false,
      depthWrite: false,
    });
    this.historyScene.add(new THREE.Mesh(this.plane, this.historyMaterial));

    this.displayMaterial = new THREE.ShaderMaterial({
      vertexShader: fullScreenVertex,
      fragmentShader: displayFragment,
      uniforms: {
        ...paletteUniforms,
        uHistory: { value: this.historyTargets[0].texture },
        uFlow: { value: this.flowTargets[0].texture },
        uWave: { value: this.waveTexture },
        uPlate: { value: this.plateTexture },
        uTime: { value: 0 },
        uBands: { value: this.engine.state.bands },
        uNoiseAmp: { value: this.engine.state.noiseAmp },
        uDetail: { value: this.engine.state.detail },
        uForward: { value: this.engine.forward },
        uBandWidth: { value: this.engine.state.bandWidth },
        uGrain: { value: this.engine.state.grain },
        uWarm: { value: this.engine.state.warm },
        uSat: { value: this.engine.state.sat },
        uValue: { value: this.engine.state.value },
        uEnergy: { value: 0 },
        uPinch: { value: 0 },
        uFlowStrength: { value: this.settings.flowStrength },
        uRibbonThickness: { value: this.settings.ribbonThickness },
      },
      depthTest: false,
      depthWrite: false,
    });
    this.scene.add(new THREE.Mesh(this.plane, this.displayMaterial));

    const positions = new Float32Array(FLOW04_GRAINS * 3);
    const pigments = new Float32Array(FLOW04_GRAINS);
    for (let i = 0; i < FLOW04_GRAINS; i += 1) {
      pigments[i] = this.engine.grainPigment[i];
    }
    this.grainGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
    this.grainGeometry.setAttribute('aSeed', new THREE.BufferAttribute(this.engine.grainSeed, 3));
    this.grainGeometry.setAttribute('aPigment', new THREE.BufferAttribute(pigments, 1));

    this.grainMaterial = new THREE.ShaderMaterial({
      vertexShader: grainVertex,
      fragmentShader: grainFragment,
      uniforms: {
        uWave: { value: this.waveTexture },
        uPlate: { value: this.plateTexture },
        uPixels: { value: 780 },
        uGrain: { value: this.engine.state.grain },
        uParticleScale: { value: this.settings.particleSize * 0.5 },
        uGrainColors: { value: [gold, cream, deepTeal, ink, red] },
      },
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    const points = new THREE.Points(this.grainGeometry, this.grainMaterial);
    points.frustumCulled = false;
    points.renderOrder = 1;
    this.scene.add(points);

    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave);
    this.observer = new ResizeObserver(this.onResize);
    this.observer.observe(host);

    this.clearTargets();
    this.resize();
  }

  private onPointerMove = (e: PointerEvent) => {
    const r = this.renderer.domElement.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    this.pointer.set(
      (e.clientX - r.left) / r.width,
      1 - (e.clientY - r.top) / r.height,
      Math.max(0.15, this.settings.mouseForce * 2.2),
    );
    this.pointerActive = true;
  };

  private onPointerLeave = () => {
    this.pointerActive = false;
    this.pointer.z = 0;
  };

  private clearTargets() {
    const prevColor = new THREE.Color();
    this.renderer.getClearColor(prevColor);
    const prevAlpha = this.renderer.getClearAlpha();
    this.renderer.setClearColor(0x000000, 0);
    for (const t of this.flowTargets) {
      this.renderer.setRenderTarget(t);
      this.renderer.clear();
    }
    for (const t of this.historyTargets) {
      this.renderer.setRenderTarget(t);
      this.renderer.clear();
    }
    this.renderer.setRenderTarget(null);
    this.renderer.setClearColor(prevColor, prevAlpha);
    this.flowRead = 0;
    this.historyRead = 0;
    this.historySeeded = false;
  }

  bindPlayback(audio: HTMLAudioElement, onStop: () => void) {
    this.audio = audio;
    this.onStop = onStop;
  }

  setAudioSource(source?: AudioSource) {
    this.source = source;
  }

  setAnalysis(analysis: AudioAnalysis | null) {
    if (analysis === this.analysis) return;
    this.analysis = analysis;
    this.engine = new Flow04Motion(analysis);
    this.engine.paused = this.paused;
    this.bindEngineTextures();
    this.hasSyncedPlayback = false;
    this.previewPlaying = false;
    this.clearTargets();
    this.syncTexturesAndUniforms();
    this.stepGpuHistory(FLOW04_STEP);
    this.renderFrame();
  }

  setSettings(settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.flowMaterial.uniforms.uFlowStrength.value = settings.flowStrength;
    this.flowMaterial.uniforms.uPersistence.value = settings.persistence;
    this.historyMaterial.uniforms.uFlowStrength.value = settings.flowStrength;
    this.displayMaterial.uniforms.uFlowStrength.value = settings.flowStrength;
    this.displayMaterial.uniforms.uRibbonThickness.value = settings.ribbonThickness;
    this.grainMaterial.uniforms.uParticleScale.value = Math.max(0.5, settings.particleSize * 0.5);
  }

  setPaused(paused: boolean) {
    this.paused = paused;
    this.engine.paused = paused;
    if (paused && this.audio && !this.audio.paused) {
      this.audio.pause();
      this.onStop();
    }
  }

  preparePlayback() {
    this.paused = false;
    this.engine.paused = false;
    this.previewPlaying = false;
  }

  /** Reset deterministically at `startTime` (e.g. 0s for full restart, or 74s for 1:20–2:10 with lead-in). */
  replayAt(startTime = 0, previewWithoutAudio = false) {
    const clampedStart = this.analysis
      ? Math.min(Math.max(0, startTime), Math.max(0, this.analysis.audio.durationSeconds - 2))
      : Math.max(0, startTime);
    this.engine.replay(clampedStart);
    this.paused = false;
    this.engine.paused = false;
    this.accumulator = 0;
    this.idleClock = 0;
    this.clearTargets();

    if (this.audio && this.audio.src) {
      this.audio.currentTime = clampedStart;
      this.hasSyncedPlayback = true;
      this.previewPlaying = false;
    } else {
      this.hasSyncedPlayback = false;
      this.previewPlaying = previewWithoutAudio;
    }

    this.syncTexturesAndUniforms();
    this.stepGpuHistory(FLOW04_STEP);
    this.renderFrame();
  }

  restart() {
    if (this.audio && !this.audio.paused) {
      this.audio.pause();
      this.onStop();
    }
    this.hasSyncedPlayback = false;
    this.previewPlaying = false;
    this.replayAt(0, false);
  }

  getDiagnostics(): Flow04Diagnostics {
    return this.engine.getDiagnostics();
  }

  async load() {
    this.syncTexturesAndUniforms();
    this.stepGpuHistory(FLOW04_STEP);
    this.renderFrame();
    this.previousNow = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  private bindEngineTextures() {
    this.waveData.set(this.engine.wave.data);
    this.waveTexture.needsUpdate = true;
    this.plateData.set(this.engine.plate.pixels);
    this.plateTexture.needsUpdate = true;
    this.grainGeometry.setAttribute(
      'aSeed',
      new THREE.BufferAttribute(this.engine.grainSeed, 3),
    );
  }

  private resize = () => {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(size, size, false);
    this.grainMaterial.uniforms.uPixels.value = this.renderer.domElement.width;
    this.renderFrame();
  };

  private syncTexturesAndUniforms() {
    const e = this.engine;
    const sc = e.state;
    this.waveData.set(e.wave.data);
    this.waveTexture.needsUpdate = true;
    this.plateData.set(e.plate.pixels);
    this.plateTexture.needsUpdate = true;

    const posAttr = this.grainGeometry.getAttribute('position') as THREE.BufferAttribute;
    const pos = posAttr.array as Float32Array;
    for (let i = 0; i < FLOW04_GRAINS; i += 1) {
      pos[i * 3] = e.grainX[i];
      pos[i * 3 + 1] = e.grainY[i];
      pos[i * 3 + 2] = 0;
    }
    posAttr.needsUpdate = true;

    const activeClock = this.hasSyncedPlayback || this.previewPlaying ? e.time : this.idleClock * 0.35;

    const fu = this.flowMaterial.uniforms;
    fu.uTime.value = activeClock;
    fu.uFlowSpeed.value = sc.flowSpeed;
    fu.uForward.value = e.forward;
    fu.uBass.value = e.bass;
    fu.uEnergy.value = e.energy;
    fu.uKick.value.set(e.kickX, e.kickY);

    const hu = this.historyMaterial.uniforms;
    hu.uTime.value = activeClock;
    hu.uEnergy.value = e.energy;
    hu.uDetail.value = e.detail;
    hu.uForward.value = e.forward;
    hu.uBandWidth.value = sc.bandWidth;
    hu.uPaint.value = sc.paint;
    hu.uWarm.value = sc.warm;
    hu.uNoiseAmp.value = sc.noiseAmp;

    const du = this.displayMaterial.uniforms;
    du.uTime.value = activeClock;
    du.uBands.value = sc.bands;
    du.uNoiseAmp.value = sc.noiseAmp;
    du.uDetail.value = Math.max(sc.detail, e.detail);
    du.uForward.value = e.forward;
    du.uBandWidth.value = sc.bandWidth;
    du.uGrain.value = sc.grain;
    du.uWarm.value = sc.warm;
    du.uSat.value = sc.sat;
    du.uValue.value = sc.value;
    du.uEnergy.value = e.energy;
    du.uPinch.value = e.pinch;

    this.grainMaterial.uniforms.uGrain.value = sc.grain;
  }

  private stepGpuFlow(dt: number) {
    const fu = this.flowMaterial.uniforms;
    fu.uPrevious.value = this.flowTargets[this.flowRead].texture;
    fu.uDelta.value = dt;
    this.renderer.setRenderTarget(this.flowTargets[1 - this.flowRead]);
    this.renderer.render(this.flowScene, this.camera);
    this.renderer.setRenderTarget(null);
    this.flowRead = 1 - this.flowRead;
  }

  private stepGpuHistory(dt: number) {
    const flowTex = this.flowTargets[this.flowRead].texture;
    const hu = this.historyMaterial.uniforms;
    hu.uFlow.value = flowTex;
    hu.uHistory.value = this.historyTargets[this.historyRead].texture;
    hu.uDelta.value = dt;
    hu.uSeedMix.value = this.historySeeded ? 0 : 1;
    this.renderer.setRenderTarget(this.historyTargets[1 - this.historyRead]);
    this.renderer.render(this.historyScene, this.camera);
    this.renderer.setRenderTarget(null);
    this.historyRead = 1 - this.historyRead;
    this.historySeeded = true;
  }

  private renderFrame() {
    this.displayMaterial.uniforms.uFlow.value = this.flowTargets[this.flowRead].texture;
    this.displayMaterial.uniforms.uHistory.value = this.historyTargets[this.historyRead].texture;
    this.renderer.render(this.scene, this.camera);
  }

  private activePointer() {
    return this.pointerActive && this.pointer.z > 0.0001
      ? { x: this.pointer.x, y: this.pointer.y, force: this.pointer.z }
      : null;
  }

  private stepSimulation(dt: number, liveFeatures?: AudioFeatures | null) {
    this.engine.step(this.settings.audioInfluence, this.activePointer(), liveFeatures);
    this.pointer.z *= Math.exp(-dt * 2.5);
    this.syncTexturesAndUniforms();
    this.stepGpuFlow(dt);
    this.stepGpuHistory(dt);
  }

  private frame = (now: number) => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.frame);
    const frameDelta = Math.min((now - (this.previousNow || now)) / 1000, 0.05);
    this.previousNow = now;

    // Keep audio meters and live FFT active when audio is connected.
    const liveFeatures = this.source?.sample();
    if (this.paused) return;

    const audio = this.audio;
    const hasAudioSrc = Boolean(audio && audio.src);

    if (hasAudioSrc && audio) {
      if (audio.ended) {
        this.onStop();
        return;
      }
      if (audio.seeking) return;

      if (!audio.paused) {
        this.hasSyncedPlayback = true;
        this.previewPlaying = false;
        const target = audio.currentTime;
        // Re-anchor cleanly if the user seeks backwards or jumps far ahead.
        if (target < this.engine.time - 0.18 || target > this.engine.time + 1.5) {
          this.replayAt(target, false);
          return;
        }
        let steps = 0;
        while (this.engine.time + FLOW04_STEP <= target + 1e-5 && steps++ < 60) {
          this.stepSimulation(FLOW04_STEP, liveFeatures);
        }
        if (steps > 0) this.renderFrame();
        return;
      }

      // Audio is paused: hold the exact frame if playback has already begun.
      if (this.hasSyncedPlayback) return;
    }

    // Score-only passage preview (when user clicks 1:20–2:10 replay before loading audio).
    if (this.previewPlaying) {
      this.accumulator = Math.min(0.1, this.accumulator + frameDelta);
      let steps = 0;
      while (this.accumulator >= FLOW04_STEP && steps++ < 12) {
        this.stepSimulation(FLOW04_STEP, null);
        this.accumulator -= FLOW04_STEP;
        if (this.engine.time >= 132) {
          this.previewPlaying = false;
          break;
        }
      }
      if (steps > 0) this.renderFrame();
      return;
    }

    // Gentle idle breathing before playback starts so Panel 04 is immediately alive.
    this.accumulator = Math.min(0.08, this.accumulator + frameDelta);
    let steps = 0;
    while (this.accumulator >= FLOW04_STEP && steps++ < 4) {
      this.idleClock += FLOW04_STEP;
      this.engine.stepIdle(FLOW04_STEP, this.activePointer());
      this.pointer.z *= Math.exp(-FLOW04_STEP * 2.5);
      this.syncTexturesAndUniforms();
      this.stepGpuFlow(FLOW04_STEP);
      this.stepGpuHistory(FLOW04_STEP);
      this.accumulator -= FLOW04_STEP;
    }
    if (steps > 0) this.renderFrame();
  };

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.onPointerLeave);
    this.flowTargets.forEach((t) => t.dispose());
    this.historyTargets.forEach((t) => t.dispose());
    this.waveTexture.dispose();
    this.plateTexture.dispose();
    this.plane.dispose();
    this.grainGeometry.dispose();
    this.flowMaterial.dispose();
    this.historyMaterial.dispose();
    this.displayMaterial.dispose();
    this.grainMaterial.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
