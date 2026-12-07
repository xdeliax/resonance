import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { MusicChoreography } from './musicMapping';
import { PhysicalPlateField } from './physicalPlateModel';
import { rememberedPeaks, sectionAt, signatureFromAnalysis, type SongSignature } from './songSignature';
import { TravellingWave } from './waveField';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

const VEIL_LAYERS = 5;
const VEIL_SEG_X = 112;
const VEIL_SEG_Y = 56;
const DUST_COUNT = 12000;
const MAX_PIXEL_RATIO = 1.5;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

const backdropVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.9999, 1.0);
  }
`;

const backdropFragment = /* glsl */ `
  uniform vec3 uDeepBg;
  uniform vec3 uFieldPrimary;
  uniform vec3 uFieldAccent;
  uniform vec3 uSlitColor;
  uniform float uTime;
  uniform float uEnergy;
  uniform float uOpen;
  uniform float uDownbeat;

  varying vec2 vUv;

  float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float r = length(p * vec2(0.88, 1.05));

    // James Turrell / Romance-inspired atmospheric gallery field.
    float aura = exp(-r * r * (1.75 - 0.65 * uOpen));
    float sideX = (p.x + 0.35 * sin(uTime * 0.12)) * 1.4;
    float sideGlow = exp(-(sideX * sideX)) * exp(-p.y * p.y * 1.2);
    vec3 col = mix(uDeepBg, uFieldPrimary, aura * (0.48 + 0.34 * uOpen));
    col = mix(col, uFieldAccent, sideGlow * (0.20 + 0.42 * uEnergy) * aura);

    // Monumental cinema horizon slit / volumetric projector beam behind the sculpture.
    float slitWidth = 0.008 + 0.045 * uOpen + 0.024 * uDownbeat;
    float sy = p.y / slitWidth;
    float hy = p.y / (slitWidth * 5.5);
    float sx = p.x * 0.85;
    float hx = p.x * 0.65;
    float slit = exp(-(sy * sy)) * exp(-(sx * sx));
    float halo = exp(-(hy * hy)) * exp(-(hx * hx));
    col += uSlitColor * (slit * (0.28 + 0.82 * uOpen + 0.35 * uDownbeat) + halo * (0.12 + 0.25 * uEnergy));

    // Subtle analog 35mm cinema film grain.
    float grain = (hash(vUv * 920.0 + fract(uTime * 13.7)) - 0.5) * 0.035;
    col += grain;

    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const veilVertex = /* glsl */ `
  uniform sampler2D uPlate;
  uniform sampler2D uWave;
  uniform float uTime;
  uniform float uEnergy;
  uniform float uBass;
  uniform float uBrightness;
  uniform float uOpen;
  uniform float uBeatAccent;
  uniform float uDownbeat;
  uniform float uFoldStrength;
  uniform vec2 uPointer;
  uniform float uPointerEnergy;

  attribute float aLayer;
  attribute float aSeed;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vLayer;
  varying float vPlate;
  varying float vWave;
  varying float vCrest;

  vec3 evalSculpture(vec2 uv, float layer, float seed) {
    vec2 p = uv * 2.0 - 1.0;
    float lNorm = layer / ${(VEIL_LAYERS - 1).toFixed(1)};

    // Sample acoustic plate modes & travelling wave ripples.
    vec2 plateUv = clamp(uv * 0.86 + 0.07, 0.01, 0.99);
    float plate = texture2D(uPlate, plateUv).r;
    vec4 waveTex = texture2D(uWave, uv);
    float ripple = (waveTex.r - 0.5) * 2.0;

    // Organic jellyfish-bell & billowing shadowbox silk silhouette.
    float t = uTime * (0.34 + 0.28 * uEnergy);
    float fan = 0.82 + 0.38 * uOpen + 0.12 * sin(p.y * 2.4 + lNorm * 2.2);
    float x = p.x * (1.72 - lNorm * 0.16) * fan;
    float y = p.y * (1.42 + 0.28 * uOpen);

    // Sweeping diagonal drapery folds + acoustic standing waves.
    float phase = p.x * (2.6 + lNorm * 1.1) - p.y * 1.9 + lNorm * 1.45 + seed * 4.0;
    float primaryFold = sin(phase - t * 0.9) * (0.32 + 0.28 * uFoldStrength)
      + cos(p.x * 4.4 + p.y * 2.8 + t * 0.65 + lNorm * 2.1) * (0.15 + 0.14 * uBass);
    float pleat = sin(p.x * (9.0 + uBrightness * 5.0) + primaryFold * 2.4 - t * 1.4) * (0.045 + 0.055 * uEnergy);

    // Curled vertical & lateral sweep so folds look 3D and sculptural from front and side.
    float curlX = sin(primaryFold * 2.1 + p.y * 2.3) * (0.18 + 0.16 * uOpen);
    float liftY = cos(p.x * 2.1 + t * 0.55 + lNorm) * (0.14 + 0.14 * uBass + 0.08 * uDownbeat);

    float z = (lNorm - 0.5) * (0.85 + 0.55 * uOpen)
      + primaryFold
      + pleat
      + (plate - 0.38) * (0.42 + 0.25 * uFoldStrength)
      + ripple * 0.65;

    x += curlX + ripple * 0.18 * p.x;
    y += liftY + uBeatAccent * 0.04 * sin(p.x * 3.0);

    // Gentle pointer disturbance pulling nearby silk folds.
    vec2 toPtr = vec2(x, y) - (uPointer * 2.0 - 1.0) * 1.65;
    float ptrFalloff = exp(-dot(toPtr, toPtr) / 0.42) * uPointerEnergy;
    z += ptrFalloff * 0.55;
    x += toPtr.x * ptrFalloff * 0.16;
    y += toPtr.y * ptrFalloff * 0.16;

    return vec3(x, y, z);
  }

  void main() {
    vUv = uv;
    vLayer = aLayer;

    vec3 pos = evalSculpture(uv, aLayer, aSeed);
    float eps = 0.015;
    vec3 px = evalSculpture(uv + vec2(eps, 0.0), aLayer, aSeed);
    vec3 py = evalSculpture(uv + vec2(0.0, eps), aLayer, aSeed);
    vNormal = normalize(cross(px - pos, py - pos));
    if (vNormal.z < 0.0) vNormal = -vNormal;

    vPlate = texture2D(uPlate, clamp(uv * 0.86 + 0.07, 0.01, 0.99)).r;
    vWave = (texture2D(uWave, uv).r - 0.5) * 2.0;
    vCrest = clamp(pos.z * 0.55 + 0.5, 0.0, 1.0);
    vWorldPos = pos;

    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
  }
`;

const veilFragment = /* glsl */ `
  uniform vec3 uPrimary;
  uniform vec3 uSecondary;
  uniform vec3 uAccent;
  uniform vec3 uHighlight;
  uniform vec3 uShadow;
  uniform vec3 uSlitColor;
  uniform float uTime;
  uniform float uEnergy;
  uniform float uOpen;
  uniform float uBrightness;
  uniform float uGrainStrength;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vLayer;
  varying float vPlate;
  varying float vWave;
  varying float vCrest;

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

  void main() {
    // Crisp yet organic draped cloth silhouette (velvety folded edge, not a blurry fog).
    vec2 q = vUv * 2.0 - 1.0;
    float edgeNoise = (noise(vUv * 5.2 + vLayer * 1.7) - 0.5) * 0.22;
    float radial = length(q * vec2(0.92, 0.88)) + edgeNoise;
    float silhouette = 1.0 - smoothstep(0.79, 0.94, radial);
    if (silhouette < 0.02) discard;

    vec3 N = normalize(vNormal);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 keyLight = normalize(vec3(0.55, 0.65, 0.85));
    vec3 backLight = normalize(vec3(-0.25, 0.10, -1.0));

    float diff = clamp(dot(N, keyLight), 0.0, 1.0);
    float fresnel = pow(max(0.0001, 1.0 - abs(dot(N, V))), 2.4);
    float rimBack = pow(max(0.0001, 1.0 - max(0.0, dot(N, -backLight))), 2.0);

    // Rich sculptural color bands: deep shadow valleys -> cobalt/cerulean -> warm ochre/gold -> crimson folds.
    float bandNoise = noise(vUv * 3.6 + vec2(vCrest * 1.6, vLayer * 0.9));
    vec3 col = mix(uShadow, uPrimary, smoothstep(0.18, 0.54, vCrest + bandNoise * 0.20));
    col = mix(col, uSecondary, smoothstep(0.52, 0.86, vCrest + vPlate * 0.30));

    // Crisp vermilion/crimson ribbon veins along folded crests & acoustic wave ridges.
    float accentMask = smoothstep(0.46, 0.76, abs(vWave) * 2.4 + vPlate * 0.58 + bandNoise * 0.22);
    col = mix(col, uAccent, accentMask * (0.62 + 0.34 * uEnergy));

    // High-contrast gallery chiaroscuro lighting + fine tactile mineral sand tooth.
    float mineral = noise(vUv * 260.0) * 0.6 + noise(vUv * 580.0) * 0.4;
    float crestSand = smoothstep(0.68, 0.92, mineral) * smoothstep(0.48, 0.88, vCrest);
    col = mix(col, uHighlight, crestSand * (0.28 + 0.35 * uGrainStrength));
    col *= (0.16 + 0.94 * pow(max(0.0001, diff), 1.25)) * (0.88 + 0.24 * mineral);

    // Translucent backlit organza rim glow from the cinema light slit behind the sculpture.
    float slitY = vWorldPos.y / (0.34 + 0.45 * uOpen);
    float slitProx = exp(-(slitY * slitY));
    col += uSlitColor * fresnel * (0.45 + 0.75 * uOpen + 0.40 * slitProx);
    col += uHighlight * rimBack * (0.10 + 0.22 * uBrightness);

    // Sculptural layered silk opacity: solid velvety folds with sheer glowing edges.
    float lNorm = vLayer / ${(VEIL_LAYERS - 1).toFixed(1)};
    float density = mix(0.76, 0.96, smoothstep(0.18, 0.72, vCrest)) * (0.78 + 0.22 * lNorm);
    float alpha = silhouette * clamp(density + fresnel * 0.18, 0.0, 0.98);

    gl_FragColor = vec4(clamp(col, 0.0, 1.0), alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const dustVertex = /* glsl */ `
  uniform float uPixels;
  uniform float uEnergy;
  uniform float uOpen;
  attribute vec3 aSeed;
  attribute float aPigment;
  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  void main() {
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    float slitY = position.y / (0.55 + 0.6 * uOpen);
    float slitGlow = exp(-(slitY * slitY));
    vAlpha = clamp((0.18 + 0.38 * slitGlow + 0.28 * uEnergy) * (0.45 + 0.55 * aSeed.y), 0.08, 0.68);
    vPigment = aPigment;
    vSeed = aSeed.x;
    gl_Position = projectionMatrix * mvPos;
    gl_PointSize = clamp((0.9 + aSeed.z * 1.45) * (uPixels / 860.0) * (3.6 / max(1.5, -mvPos.z)), 0.8, 3.2);
  }
`;

const dustFragment = /* glsl */ `
  uniform vec3 uDustColors[4];
  varying float vAlpha;
  varying float vPigment;
  varying float vSeed;

  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float wobble = 0.14 * sin(atan(p.y, p.x) * 3.0 + vSeed * 17.0);
    float r = length(p) + wobble;
    if (r > 0.88 || vAlpha < 0.02) discard;
    int idx = int(vPigment + 0.5);
    vec3 col = uDustColors[0];
    for (int i = 0; i < 4; i++) if (idx == i) col = uDustColors[i];
    float soft = 1.0 - smoothstep(0.45, 0.88, r);
    gl_FragColor = vec4(col, vAlpha * soft);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function buildLayeredVeilGeometry(): THREE.BufferGeometry {
  const base = new THREE.PlaneGeometry(2, 2, VEIL_SEG_X, VEIL_SEG_Y);
  const basePos = base.getAttribute('position').array as Float32Array;
  const baseUv = base.getAttribute('uv').array as Float32Array;
  const baseIdx = base.getIndex()!.array;

  const vertsPerLayer = basePos.length / 3;
  const totalVerts = vertsPerLayer * VEIL_LAYERS;
  const positions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const layers = new Float32Array(totalVerts);
  const seeds = new Float32Array(totalVerts);
  const indices: number[] = [];

  for (let l = 0; l < VEIL_LAYERS; l += 1) {
    const vOff = l * vertsPerLayer;
    positions.set(basePos, vOff * 3);
    uvs.set(baseUv, vOff * 2);
    layers.fill(l, vOff, vOff + vertsPerLayer);
    seeds.fill(((l * 0.37 + 0.19) % 1), vOff, vOff + vertsPerLayer);
    for (let i = 0; i < baseIdx.length; i += 1) {
      indices.push(baseIdx[i] + vOff);
    }
  }
  base.dispose();

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setAttribute('aLayer', new THREE.BufferAttribute(layers, 1));
  geom.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geom.setIndex(indices);
  return geom;
}

/**
 * The Living Monument — unified gallery sculpture + cinema light + acoustic physics.
 */
export class MonumentArtwork {
  readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(44, 1, 0.1, 40);

  private plate = new PhysicalPlateField(48);
  private wave = new TravellingWave();
  private waveBytes = new Uint8Array(64 * 64 * 4);
  private plateTexture: THREE.DataTexture;
  private waveTexture: THREE.DataTexture;

  private backdropGeometry = new THREE.PlaneGeometry(2, 2);
  private backdropMaterial: THREE.ShaderMaterial;
  private veilGeometry = buildLayeredVeilGeometry();
  private veilMaterial: THREE.ShaderMaterial;

  private dustGeometry = new THREE.BufferGeometry();
  private dustMaterial: THREE.ShaderMaterial;
  private dustPos = new Float32Array(DUST_COUNT * 3);
  private dustVel = new Float32Array(DUST_COUNT * 3);
  private dustSeed = new Float32Array(DUST_COUNT * 3);

  private audioSource?: AudioSource;
  private signature: SongSignature = signatureFromAnalysis(null);
  private music = new MusicChoreography();
  private settings: ArtworkSettings;

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private plateAccum = 0;
  private waveAccum = 0;
  private paused = false;
  private disposed = false;

  private energy = 0;
  private bass = 0;
  private brightness = 0.25;
  private open = 0.18;
  private lastOnset = 0;
  private onsetCooldown = 0;
  private lastBeat = 0;
  private lastDownbeat = 0;
  private pointer = new THREE.Vector2(0.5, 0.5);
  private lastPointer = new THREE.Vector2(0.5, 0.5);
  private pointerEnergy = 0;

  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(private host: HTMLElement, profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor('#060709');
    this.renderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
    this.renderer.domElement.setAttribute(
      'aria-label',
      'The Living Monument: sculptural folded silk and mineral pigment in cinema light',
    );
    host.appendChild(this.renderer.domElement);

    this.camera.position.set(0, 0.1, 5.1);
    this.camera.lookAt(0, 0, 0);

    // Prime plate and wave textures cleanly with Uint8 RGBA for universal WebGL filtering.
    this.plate.step([{ hz: 112, energy: 0.52 }, { hz: 196, energy: 0.34 }], 1 / 30, 0.85);
    this.plateTexture = new THREE.DataTexture(
      this.plate.pixels,
      this.plate.size,
      this.plate.size,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.plateTexture.minFilter = THREE.LinearFilter;
    this.plateTexture.magFilter = THREE.LinearFilter;
    this.plateTexture.needsUpdate = true;

    this.waveBytes.fill(128);
    this.waveTexture = new THREE.DataTexture(
      this.waveBytes,
      this.wave.size,
      this.wave.size,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.waveTexture.minFilter = THREE.LinearFilter;
    this.waveTexture.magFilter = THREE.LinearFilter;
    this.waveTexture.needsUpdate = true;

    // Pick the two most saturated cover colors so the sculpture keeps bold cobalt/crimson/gold contrast.
    const sortedChroma = [...profile.palette]
      .map((hex) => {
        const c = new THREE.Color(hex);
        const hsl = { h: 0, s: 0, l: 0 };
        c.getHSL(hsl);
        return { c, score: hsl.s * (1 - Math.abs(hsl.l - 0.5) * 1.4) };
      })
      .sort((a, b) => b.score - a.score);
    const vibrantA = sortedChroma[0]?.c ?? new THREE.Color('#1a66d9');
    const vibrantB = sortedChroma[1]?.c ?? new THREE.Color('#e0341b');

    const primary = new THREE.Color('#1448b8').lerp(vibrantA, 0.34);
    const secondary = new THREE.Color('#eb9f1e').lerp(vibrantB, 0.28);
    const accent = new THREE.Color('#e02820').lerp(vibrantA, 0.22);
    const highlight = new THREE.Color('#f4ede0');
    const shadow = new THREE.Color('#070b12');
    const deepBg = new THREE.Color('#040508');
    const slitColor = new THREE.Color('#ffd0a8').lerp(accent, 0.35);

    this.backdropMaterial = new THREE.ShaderMaterial({
      vertexShader: backdropVertex,
      fragmentShader: backdropFragment,
      uniforms: {
        uDeepBg: { value: deepBg },
        uFieldPrimary: { value: primary },
        uFieldAccent: { value: accent },
        uSlitColor: { value: slitColor },
        uTime: { value: 0 },
        uEnergy: { value: 0 },
        uOpen: { value: this.open },
        uDownbeat: { value: 0 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const backdrop = new THREE.Mesh(this.backdropGeometry, this.backdropMaterial);
    backdrop.frustumCulled = false;
    backdrop.renderOrder = -2;
    this.scene.add(backdrop);

    this.veilMaterial = new THREE.ShaderMaterial({
      vertexShader: veilVertex,
      fragmentShader: veilFragment,
      uniforms: {
        uPlate: { value: this.plateTexture },
        uWave: { value: this.waveTexture },
        uTime: { value: 0 },
        uEnergy: { value: 0 },
        uBass: { value: 0 },
        uBrightness: { value: 0.25 },
        uOpen: { value: this.open },
        uBeatAccent: { value: 0 },
        uDownbeat: { value: 0 },
        uFoldStrength: { value: settings.flowStrength },
        uGrainStrength: { value: settings.ribbonThickness * 0.7 },
        uPointer: { value: this.pointer },
        uPointerEnergy: { value: 0 },
        uPrimary: { value: primary },
        uSecondary: { value: secondary },
        uAccent: { value: accent },
        uHighlight: { value: highlight },
        uShadow: { value: shadow },
        uSlitColor: { value: slitColor },
      },
      transparent: true,
      depthTest: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const veils = new THREE.Mesh(this.veilGeometry, this.veilMaterial);
    veils.frustumCulled = false;
    veils.renderOrder = 0;
    this.scene.add(veils);

    // Seed mineral pigment dust caught in the theater beam.
    let s = 0x91e4a7c3;
    const rand = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const pigments = new Float32Array(DUST_COUNT);
    for (let i = 0; i < DUST_COUNT; i += 1) {
      this.dustPos[i * 3] = (rand() * 2 - 1) * 2.1;
      this.dustPos[i * 3 + 1] = (rand() * 2 - 1) * 1.9;
      this.dustPos[i * 3 + 2] = (rand() * 2 - 1) * 1.1;
      this.dustSeed[i * 3] = rand();
      this.dustSeed[i * 3 + 1] = rand();
      this.dustSeed[i * 3 + 2] = rand();
      const p = rand();
      pigments[i] = p < 0.35 ? 0 : p < 0.65 ? 1 : p < 0.85 ? 2 : 3;
    }
    this.dustGeometry.setAttribute('position', new THREE.BufferAttribute(this.dustPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.dustGeometry.setAttribute('aSeed', new THREE.BufferAttribute(this.dustSeed, 3));
    this.dustGeometry.setAttribute('aPigment', new THREE.BufferAttribute(pigments, 1));

    this.dustMaterial = new THREE.ShaderMaterial({
      vertexShader: dustVertex,
      fragmentShader: dustFragment,
      uniforms: {
        uPixels: { value: 760 },
        uEnergy: { value: 0 },
        uOpen: { value: this.open },
        uDustColors: { value: [highlight, secondary, primary, accent] },
      },
      transparent: true,
      depthTest: true,
      depthWrite: false,
    });
    const dust = new THREE.Points(this.dustGeometry, this.dustMaterial);
    dust.frustumCulled = false;
    dust.renderOrder = 2;
    this.scene.add(dust);

    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave);
    this.observer = new ResizeObserver(this.onResize);
    this.observer.observe(host);
    this.resize();
  }

  private onPointerMove = (e: PointerEvent) => {
    const r = this.renderer.domElement.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const x = clamp((e.clientX - r.left) / r.width);
    const y = clamp(1 - (e.clientY - r.top) / r.height);
    const moved = Math.hypot(x - this.lastPointer.x, y - this.lastPointer.y);
    this.pointer.set(x, y);
    this.pointerEnergy = Math.max(0.25, this.settings.mouseForce * 2.4);
    if (moved > 0.02) {
      this.lastPointer.copy(this.pointer);
      this.wave.impulse(x, y, this.pointerEnergy * 0.45, 0.045);
    }
  };

  private onPointerLeave = () => {
    this.pointerEnergy = 0;
  };

  setAudioSource(source?: AudioSource) {
    this.audioSource = source;
  }

  setAnalysis(analysis: AudioAnalysis | null) {
    this.signature = signatureFromAnalysis(analysis);
  }

  setSettings(settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.veilMaterial.uniforms.uFoldStrength.value = settings.flowStrength;
    this.veilMaterial.uniforms.uGrainStrength.value = settings.ribbonThickness * 0.7;
  }

  setPaused(paused: boolean) {
    this.paused = paused;
  }

  private resize = () => {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(size, size, false);
    this.camera.aspect = 1;
    this.camera.updateProjectionMatrix();
    this.dustMaterial.uniforms.uPixels.value = this.renderer.domElement.width;
    this.renderer.render(this.scene, this.camera);
  };

  private syncWaveTexture() {
    const src = this.wave.data;
    const dst = this.waveBytes;
    const count = this.wave.size * this.wave.size;
    for (let i = 0; i < count; i += 1) {
      const o = i * 4;
      dst[o] = Math.round(clamp(0.5 + src[o] * 2.4) * 255);
      dst[o + 1] = Math.round(clamp(0.5 + src[o + 1] * 0.14) * 255);
      dst[o + 2] = Math.round(clamp(0.5 + src[o + 2] * 0.14) * 255);
      dst[o + 3] = 255;
    }
    this.waveTexture.needsUpdate = true;
  }

  private stepDust(dt: number) {
    const n = this.plate.size;
    const gx = this.plate.gradientX;
    const gy = this.plate.gradientY;
    const damping = Math.exp(-dt * (2.6 + (1 - this.energy) * 1.4));
    const lift = 0.04 + this.energy * 0.16;

    for (let i = 0; i < DUST_COUNT; i += 1) {
      const o = i * 3;
      let x = this.dustPos[o];
      let y = this.dustPos[o + 1];
      let z = this.dustPos[o + 2];

      const uvx = clamp(x / 4.2 + 0.5, 0.02, 0.98);
      const uvy = clamp(y / 3.8 + 0.5, 0.02, 0.98);
      const ix = Math.max(1, Math.min(n - 2, (uvx * n) | 0));
      const iy = Math.max(1, Math.min(n - 2, (uvy * n) | 0));
      const idx = iy * n + ix;

      const s0 = this.dustSeed[o];
      const s1 = this.dustSeed[o + 1];
      const wx = this.wave.sample(uvx, uvy, 1);
      const wy = this.wave.sample(uvx, uvy, 2);

      const fx = -gx[idx] * 0.08 - wy * 0.06 + Math.sin(this.elapsed * 0.6 + s0 * 12) * lift * 0.3;
      const fy = -gy[idx] * 0.08 + wx * 0.06 + lift * (0.35 + 0.65 * s1);
      const fz = Math.cos(this.elapsed * 0.45 + s1 * 10) * lift * 0.25;

      this.dustVel[o] = clamp(this.dustVel[o] * damping + fx * dt, -0.45, 0.45);
      this.dustVel[o + 1] = clamp(this.dustVel[o + 1] * damping + fy * dt, -0.45, 0.45);
      this.dustVel[o + 2] = clamp(this.dustVel[o + 2] * damping + fz * dt, -0.45, 0.45);

      x += this.dustVel[o] * dt;
      y += this.dustVel[o + 1] * dt;
      z += this.dustVel[o + 2] * dt;

      if (x < -2.1) x += 4.2;
      else if (x > 2.1) x -= 4.2;
      if (y < -1.9) y += 3.8;
      else if (y > 1.9) y -= 3.8;
      if (z < -1.1) z += 2.2;
      else if (z > 1.1) z -= 2.2;

      this.dustPos[o] = x;
      this.dustPos[o + 1] = y;
      this.dustPos[o + 2] = z;
    }
    (this.dustGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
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
    const music = features
      ? this.music.update(features, dt, playing, influence)
      : { bassForce: 0, beatCycle: 0, beatAccent: 0, downbeatAccent: 0, fineActivity: 0, intensity: 0 };

    const section = playing && features ? sectionAt(this.signature, features.playbackTime) : null;
    const targetEnergy = playing && features ? clamp(features.rms * 1.15 * Math.min(1.3, influence)) : 0.10;
    const targetBass = playing && features ? clamp(features.bass * Math.min(1.3, influence)) : 0.08;
    const targetBright = playing && features ? clamp(features.brightness) : 0.28;

    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 2.2));
    this.bass += (targetBass - this.bass) * (1 - Math.exp(-dt * 3.5));
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 4.0));

    // Cinema light slit opens dramatically during sustained lifts & section surges.
    const targetOpen = playing
      ? clamp((this.energy - 0.16) * 1.45 + (section?.energy ?? 0) * 0.38)
      : 0.18 + 0.06 * Math.sin(this.elapsed * 0.45);
    this.open += (targetOpen - this.open) * (1 - Math.exp(-dt * 1.25));

    // Attacks ripple the silk folds; downbeats pulse the horizon slit.
    this.onsetCooldown = Math.max(0, this.onsetCooldown - dt);
    if (playing && features && influence > 0.001) {
      const onsetRising = Math.max(0, features.onsetStrength - this.lastOnset);
      this.lastOnset = features.onsetStrength;
      if (onsetRising > 0.05 && this.onsetCooldown <= 0) {
        this.onsetCooldown = 0.12;
        const ix = clamp(0.15 + features.brightness * 0.7, 0.08, 0.92);
        const iy = clamp(0.2 + (1 - features.bass) * 0.6, 0.08, 0.92);
        this.wave.impulse(ix, iy, (0.5 + onsetRising * 2.2) * Math.min(1.4, influence), 0.042);
      }
      if (features.beatPulse > 0.72 && this.lastBeat <= 0.72) {
        this.wave.impulse(0.5 + Math.sin(this.elapsed * 2.1) * 0.25, 0.5, 0.42 * Math.min(1.4, influence), 0.048);
      }
      if (features.downbeatPulse > 0.72 && this.lastDownbeat <= 0.72) {
        this.wave.impulse(0.5, 0.5, 0.9 * Math.min(1.4, influence), 0.075);
      }
      this.lastBeat = features.beatPulse;
      this.lastDownbeat = features.downbeatPulse;
    } else {
      this.lastOnset = 0;
      this.lastBeat = 0;
      this.lastDownbeat = 0;
    }

    // Step acoustic plate skeleton at 30 Hz.
    this.plateAccum += dt;
    if (this.plateAccum >= 1 / 30) {
      const livePeaks = playing && features ? features.spectralPeaks ?? [] : [];
      const memPeaks = playing && features ? rememberedPeaks(this.signature, features.playbackTime) : [];
      const peaks = livePeaks.length
        ? livePeaks
        : memPeaks.length
          ? memPeaks
          : [{ hz: 112 + Math.sin(this.elapsed * 0.25) * 14, energy: 0.48 }, { hz: 196, energy: 0.30 }];
      this.plate.step(peaks, this.plateAccum, playing ? 0.45 + Math.min(1.2, influence) * 0.55 : 0.7);
      this.plateTexture.needsUpdate = true;
      this.plateAccum = 0;
    }

    // Step travelling wave at 60 Hz.
    this.waveAccum = Math.min(0.08, this.waveAccum + dt);
    let waveStepped = false;
    while (this.waveAccum >= 1 / 60) {
      this.wave.step(1 / 60);
      this.waveAccum -= 1 / 60;
      waveStepped = true;
    }
    if (waveStepped) this.syncWaveTexture();

    this.stepDust(dt);
    this.pointerEnergy *= Math.exp(-dt * 2.8);

    // Subtle slow theater camera drift + push-in during chorus surges.
    const camX = Math.sin(this.elapsed * 0.22) * (0.24 + this.open * 0.35);
    const camY = Math.cos(this.elapsed * 0.17) * 0.14;
    this.camera.position.set(camX, 0.1 + camY, 5.1 - this.open * 0.85);
    this.camera.lookAt(camX * 0.2, 0, 0);

    const bu = this.backdropMaterial.uniforms;
    bu.uTime.value = this.elapsed;
    bu.uEnergy.value = this.energy;
    bu.uOpen.value = this.open;
    bu.uDownbeat.value = music.downbeatAccent;

    const vu = this.veilMaterial.uniforms;
    vu.uTime.value = this.elapsed;
    vu.uEnergy.value = this.energy;
    vu.uBass.value = this.bass;
    vu.uBrightness.value = this.brightness;
    vu.uOpen.value = this.open;
    vu.uBeatAccent.value = music.beatAccent;
    vu.uDownbeat.value = music.downbeatAccent;
    vu.uPointerEnergy.value = this.pointerEnergy;

    const du = this.dustMaterial.uniforms;
    du.uEnergy.value = this.energy;
    du.uOpen.value = this.open;

    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.onPointerLeave);
    this.plateTexture.dispose();
    this.waveTexture.dispose();
    this.backdropGeometry.dispose();
    this.backdropMaterial.dispose();
    this.veilGeometry.dispose();
    this.veilMaterial.dispose();
    this.dustGeometry.dispose();
    this.dustMaterial.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
