import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { chooseMaterialPalette, type MaterialPalette } from './materialPalette';
import { ModalSurface, SURFACE_MODES, modeTargets, type SpectralPeak } from './modalSurface';
import { rememberedPeaks, sectionAt, signatureFromAnalysis, type SongSignature } from './songSignature';
import { buildVisualScore, type VisualScore } from './visualScore';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };
export type ResonanceDiagnostics = { peaks: SpectralPeak[]; modes: { id: string; frequency: number; amplitude: number }[];
  palette: MaterialPalette; rhythmicDensity: number; source: 'live + memory' | 'live' | 'memory' | 'idle' };

const GRAIN_COUNT = 55000;
const MAX_DPR = 1.5;
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

const planeVertex = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
`;

const planeFragment = /* glsl */ `
  uniform sampler2D uField;
  uniform sampler2D uCoverMap;
  uniform vec3 uColors[6];
  uniform float uBrightness;
  uniform float uAccentFocus;
  uniform float uColorShift;
  varying vec2 vUv;

  float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
  }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
      mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
  }

  void main() {
    vec4 sampleField = texture2D(uField, vUv);
    float field = sampleField.r * 2.0 - 1.0;
    float distance = abs(field);
    float node = 1.0 - smoothstep(0.025, 0.22, distance);
    vec3 cover = texture2D(uCoverMap, vUv).rgb;
    float grain = noise(vUv * (100.0 + uBrightness * 42.0));
    float broad = noise(vUv * 2.25 + vec2(field * 0.35, -field * 0.24));
    float split = smoothstep(-0.17, 0.17, field + uColorShift * 0.16 + (broad - 0.5) * 0.12);
    vec3 material = mix(uColors[1], uColors[2], split);
    material = mix(uColors[5], material, 0.78);
    float dark = smoothstep(0.68, 1.0, distance) * (0.68 + 0.18 * (1.0 - broad));
    material = mix(material, uColors[0], dark);
    // Red or another cover-derived accent occupies connected contour bands,
    // rather than a handful of randomly colored points.
    float accentBand = smoothstep(0.16, 0.32, distance)
      * (1.0 - smoothstep(0.46, 0.67, distance));
    float accentPatch = smoothstep(0.53, 0.70, broad + (cover.b - 0.35) * 0.18);
    material = mix(material, uColors[3], accentBand * accentPatch * (0.78 + uAccentFocus * 0.18));
    material = mix(material, uColors[4], node * (0.56 + cover.g * 0.12));
    float roughness = (grain - 0.5) * (0.07 + cover.b * 0.07);
    float shade = clamp(0.95 + roughness + cover.g * 0.045 - node * 0.025, 0.83, 1.06);
    gl_FragColor = vec4(material * shade, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const grainVertex = /* glsl */ `
  uniform sampler2D uField;
  uniform float uPointPixels;
  uniform float uScatter;
  attribute float aSeed;
  attribute float aColor;
  varying float vAlpha;
  varying float vColor;
  void main() {
    vec2 uv = position.xy * 0.5 + 0.5;
    float field = texture2D(uField, uv).r * 2.0 - 1.0;
    float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    vAlpha = (1.0 - smoothstep(0.08, 0.68, abs(field)))
      * smoothstep(0.005, 0.045, edge) * (0.84 + uScatter * 0.16);
    vColor = aColor;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = uPointPixels * (0.82 + 0.38 * aSeed);
  }
`;

const grainFragment = /* glsl */ `
  uniform vec3 uGrainColors[5];
  varying float vAlpha;
  varying float vColor;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    if (dot(p, p) > 0.86 || vAlpha < 0.015) discard;
    int index = int(vColor + 0.5);
    vec3 color = uGrainColors[0];
    for (int i = 0; i < 5; i++) if (index == i) color = uGrainColors[i];
    gl_FragColor = vec4(color, vAlpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function mapTexture(profile: CoverVisualProfile): THREE.DataTexture {
  const data = new Uint8Array(profile.width * profile.height * 4);
  for (let y = 0; y < profile.height; y += 1) {
    for (let x = 0; x < profile.width; x += 1) {
      const from = (profile.height - 1 - y) * profile.width + x;
      const to = (y * profile.width + x) * 4;
      data[to] = profile.luminance[from];
      data[to + 1] = profile.edges[from];
      data[to + 2] = profile.detail[from];
      data[to + 3] = 255;
    }
  }
  const texture = new THREE.DataTexture(data, profile.width, profile.height, THREE.RGBAFormat);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

function grainGeometry(): THREE.BufferGeometry {
  const positions = new Float32Array(GRAIN_COUNT * 3);
  const seeds = new Float32Array(GRAIN_COUNT);
  const colors = new Float32Array(GRAIN_COUNT);
  let state = 0x19beef42;
  const random = () => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 0x100000000);
  for (let i = 0; i < GRAIN_COUNT; i += 1) {
    const x = random(), y = random();
    positions[i * 3] = x * 2 - 1;
    positions[i * 3 + 1] = y * 2 - 1;
    positions[i * 3 + 2] = 0.04;
    seeds[i] = random();
    // Coarse material patches keep a coherent pigment identity as grains travel.
    const tile = ((Math.floor(x * 9) * 73856093) ^ (Math.floor(y * 9) * 19349663)) >>> 0;
    const value = (tile % 997) / 997;
    colors[i] = value < 0.27 ? 0 : value < 0.52 ? 1 : value < 0.76 ? 2 : value < 0.91 ? 3 : 4;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geometry.setAttribute('aColor', new THREE.BufferAttribute(colors, 1));
  return geometry;
}

export class ResonanceStudyArtwork {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 5);
  private planeMaterial: THREE.ShaderMaterial;
  private grainMaterial: THREE.ShaderMaterial;
  private planeGeometry = new THREE.PlaneGeometry(2, 2);
  private grains = grainGeometry();
  private grainVelocity = new Float32Array(GRAIN_COUNT * 2);
  private surface = new ModalSurface(128);
  private fieldTexture: THREE.DataTexture;
  private coverTexture: THREE.DataTexture;
  private palette: MaterialPalette;
  private colors: THREE.Color[];
  private grainColors: THREE.Color[];
  private resizeObserver: ResizeObserver;
  private raf = 0;
  private previousFrame = 0;
  private elapsed = 0;
  private fieldAccumulator = 0;
  private paused = false;
  private disposed = false;
  private audioSource?: AudioSource;
  private signature: SongSignature = signatureFromAnalysis(null);
  private motifMemory = new Map<number, { first: number; colorBias: number }>();
  private score: VisualScore | null = null;
  private settings: ArtworkSettings;
  private pointer = new THREE.Vector2(-3, -3);
  private pointerEnergy = 0;
  private scatter = 0;
  private priorBeat = 0;
  private priorDownbeat = 0;
  private priorPlayback = 0;
  private lastSectionStart = -1;
  private beatTimes: number[] = [];
  private rhythmicDensity = 0;
  private accentFocus = 0.5;
  private colorShift = 0;
  private latestPeaks: SpectralPeak[] = [];
  private sourceLabel: ResonanceDiagnostics['source'] = 'idle';
  private readonly onResize = () => this.resize();
  private readonly onPointer = (event: PointerEvent) => {
    const bounds = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set((event.clientX - bounds.left) / bounds.width,
      1 - (event.clientY - bounds.top) / bounds.height);
    this.pointerEnergy = 1;
  };

  constructor(private host: HTMLElement, private profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.palette = chooseMaterialPalette(profile);
    this.colors = [this.palette.ground, this.palette.primary, this.palette.secondary,
      this.palette.accent, this.palette.light, this.palette.shadow].map((hex) => new THREE.Color(hex));
    this.grainColors = [this.colors[0], this.colors[1], this.colors[2], this.colors[3], this.colors[5]];
    this.surface.amplitudes[0] = 0.33;
    this.surface.amplitudes[SURFACE_MODES.length - 6] = 0.62;
    this.surface.renderField();
    this.fieldTexture = new THREE.DataTexture(this.surface.textureData, this.surface.size,
      this.surface.size, THREE.RGBAFormat);
    this.fieldTexture.minFilter = THREE.LinearFilter;
    this.fieldTexture.magFilter = THREE.LinearFilter;
    this.fieldTexture.needsUpdate = true;
    this.coverTexture = mapTexture(profile);
    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, MAX_DPR));
    this.renderer.domElement.setAttribute('aria-label', 'Resonance Study: cover-colored grains on a cymatics-inspired modal surface');
    host.appendChild(this.renderer.domElement);
    this.camera.position.z = 2;
    const uniforms = { uField: { value: this.fieldTexture }, uCoverMap: { value: this.coverTexture },
      uColors: { value: this.colors }, uBrightness: { value: 0 }, uAccentFocus: { value: 0.5 },
      uColorShift: { value: 0 }, uScatter: { value: 0 } };
    this.planeMaterial = new THREE.ShaderMaterial({ uniforms, vertexShader: planeVertex,
      fragmentShader: planeFragment, depthWrite: false });
    this.grainMaterial = new THREE.ShaderMaterial({ uniforms: { ...uniforms,
      uGrainColors: { value: this.grainColors }, uPointPixels: { value: 2 } },
    vertexShader: grainVertex, fragmentShader: grainFragment, transparent: true, depthWrite: false });
    this.scene.add(new THREE.Mesh(this.planeGeometry, this.planeMaterial));
    this.scene.add(new THREE.Points(this.grains, this.grainMaterial));
    this.renderer.domElement.addEventListener('pointermove', this.onPointer);
    window.addEventListener('resize', this.onResize);
    this.resizeObserver = new ResizeObserver(this.onResize);
    this.resizeObserver.observe(host);
    this.resize();
  }

  async load() { this.previousFrame = performance.now(); this.raf = requestAnimationFrame(this.animate); }
  setAudioSource(source?: AudioSource) { this.audioSource = source; }
  setAnalysis(analysis: AudioAnalysis | null) {
    this.signature = signatureFromAnalysis(analysis);
    this.motifMemory.clear();
    for (const section of this.signature.sections) {
      if (!this.motifMemory.has(section.motif)) this.motifMemory.set(section.motif, {
        first: section.start,
        colorBias: clamp((section.bands[2] - section.bands[0]) * 0.7
          + Math.sin(section.toneAngle) * section.toneConfidence * 0.35, -0.8, 0.8),
      });
    }
    this.score = analysis ? buildVisualScore(analysis, this.profile) : null;
    this.scatter = 0;
    this.lastSectionStart = -1;
    this.priorBeat = 0;
    this.priorDownbeat = 0;
    this.priorPlayback = 0;
    this.beatTimes = [];
  }
  setSettings(settings: ArtworkSettings) { this.settings = { ...settings }; }
  setPaused(paused: boolean) { this.paused = paused; }
  getDiagnostics(): ResonanceDiagnostics {
    return { peaks: this.latestPeaks.slice(0, 6), modes: this.surface.active(6),
      palette: this.palette, rhythmicDensity: this.rhythmicDensity, source: this.sourceLabel };
  }

  private resize() {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    const dpr = Math.min(devicePixelRatio, MAX_DPR);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(size, size);
    this.grainMaterial.uniforms.uPointPixels.value = clamp(size * dpr / 250, 1.1, 5.4);
    this.camera.updateProjectionMatrix();
  }

  private moveGrains(dt: number, energy: number, brightness: number) {
    const positions = (this.grains.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
    const seeds = (this.grains.getAttribute('aSeed') as THREE.BufferAttribute).array as Float32Array;
    const velocity = this.grainVelocity;
    const field = this.surface.field, gx = this.surface.gradientX, gy = this.surface.gradientY;
    const size = this.surface.size;
    const damping = Math.exp(-dt * (2.3 + energy * 1.3));
    const attraction = 0.68 + energy * 0.48;
    const tangential = 0.035 + brightness * 0.035;
    for (let particle = 0; particle < GRAIN_COUNT; particle += 1) {
      const offset = particle * 3, speed = particle * 2;
      const x = positions[offset] * 0.5 + 0.5, y = positions[offset + 1] * 0.5 + 0.5;
      const ix = clamp(Math.floor(x * size), 1, size - 2);
      const iy = clamp(Math.floor(y * size), 1, size - 2);
      const at = iy * size + ix;
      const value = field[at], gradX = gx[at], gradY = gy[at];
      const normal = clamp(-value / (gradX * gradX + gradY * gradY + 0.018), -1.7, 1.7);
      const length = Math.sqrt(gradX * gradX + gradY * gradY + 0.001);
      const direction = Math.sin(seeds[particle] * 21.7) > 0 ? 1 : -1;
      const pointerX = x - this.pointer.x, pointerY = y - this.pointer.y;
      const pointerDistance = pointerX * pointerX + pointerY * pointerY;
      const pointerForce = pointerDistance < 0.045
        ? Math.exp(-pointerDistance / 0.012) * this.pointerEnergy * 0.9 / Math.sqrt(pointerDistance + 0.002) : 0;
      const scatterAngle = seeds[particle] * 73.1 + particle * 0.24;
      const fx = normal * gradX * attraction - gradY / length * tangential * direction
        + Math.cos(scatterAngle) * this.scatter * 0.19 + pointerX * pointerForce;
      const fy = normal * gradY * attraction + gradX / length * tangential * direction
        + Math.sin(scatterAngle) * this.scatter * 0.19 + pointerY * pointerForce;
      let vx = clamp(velocity[speed] * damping + fx * dt, -0.34, 0.34);
      let vy = clamp(velocity[speed + 1] * damping + fy * dt, -0.34, 0.34);
      let nextX = x + vx * dt, nextY = y + vy * dt;
      if (nextX < 0.015 || nextX > 0.985) { nextX = clamp(nextX, 0.015, 0.985); vx *= -0.45; }
      if (nextY < 0.015 || nextY > 0.985) { nextY = clamp(nextY, 0.015, 0.985); vy *= -0.45; }
      velocity[speed] = vx;
      velocity[speed + 1] = vy;
      positions[offset] = nextX * 2 - 1;
      positions[offset + 1] = nextY * 2 - 1;
    }
    (this.grains.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  }

  private animate = (now: number) => {
    this.raf = requestAnimationFrame(this.animate);
    const dt = clamp((now - this.previousFrame) / 1000 || 0, 0, 0.05);
    this.previousFrame = now;
    const features = this.audioSource?.sample();
    if (!this.paused) {
      this.elapsed += dt;
      const playing = Boolean(this.audioSource?.isPlaying && features);
      const playbackTime = features?.playbackTime ?? 0;
      const livePeaks = playing ? features?.spectralPeaks ?? [] : [];
      const memoryPeaks = playing ? rememberedPeaks(this.signature, playbackTime) : [];
      this.sourceLabel = !playing ? 'idle' : livePeaks.length && memoryPeaks.length ? 'live + memory'
        : livePeaks.length ? 'live' : memoryPeaks.length ? 'memory' : 'idle';
      this.latestPeaks = livePeaks.length ? livePeaks : memoryPeaks;
      const live = modeTargets(livePeaks);
      const remembered = modeTargets(memoryPeaks);
      const target = new Float32Array(SURFACE_MODES.length);
      const mix = memoryPeaks.length && livePeaks.length ? 0.42 : memoryPeaks.length ? 1 : 0;
      const influence = this.settings.audioInfluence;
      for (let i = 0; i < target.length; i += 1) {
        target[i] = playing ? clamp((live[i] * (1 - mix) + remembered[i] * mix)
          * (0.74 + (features?.rms ?? 0) * 0.46) * influence, 0, 1.1)
          : i === 0 ? 0.28 + Math.sin(this.elapsed * 0.18) * 0.06
            : i === SURFACE_MODES.length - 6 ? 0.52 + Math.cos(this.elapsed * 0.23) * 0.07 : 0;
      }
      const section = playing ? sectionAt(this.signature, playbackTime) : null;
      const rememberedMotif = section ? this.motifMemory.get(section.motif) : undefined;
      const returningMotif = Boolean(section && rememberedMotif && section.start > rememberedMotif.first);
      const persistence = 0.86 + (section?.toneConfidence ?? 0) * 0.38
        + (1 - (section?.change ?? 0)) * 0.18 + (returningMotif ? 0.18 : 0);
      this.surface.approach(target, dt, persistence);
      if (playing && features) {
        const jump = playbackTime - this.priorPlayback;
        if (jump < 0 || jump > 0.3) {
          this.scatter = 0; this.beatTimes = [];
        } else {
          const beat = features.beatPulse > this.priorBeat + 0.38;
          const downbeat = features.downbeatPulse > this.priorDownbeat + 0.38;
          if (beat || downbeat) {
            this.scatter = clamp(this.scatter + (downbeat ? 0.8 : 0.45) * influence, 0, 1.4);
            this.beatTimes.push(playbackTime);
          }
          if (features.onsetStrength > 0.64) this.scatter = Math.max(this.scatter,
            (features.onsetStrength - 0.64) * 0.48 * influence);
        }
        this.priorPlayback = playbackTime;
        this.priorBeat = features.beatPulse;
        this.priorDownbeat = features.downbeatPulse;
        if (section && section.start !== this.lastSectionStart) {
          if (this.lastSectionStart >= 0) this.scatter = Math.max(this.scatter, section.change * 0.72);
          this.lastSectionStart = section.start;
        }
        this.beatTimes = this.beatTimes.filter((time) => playbackTime - time < 4);
      } else {
        this.priorBeat = 0; this.priorDownbeat = 0;
        this.beatTimes = [];
      }
      this.rhythmicDensity += ((this.beatTimes.length / 4) - this.rhythmicDensity) * (1 - Math.exp(-dt / 2));
      this.scatter *= Math.exp(-dt / (0.35 + this.rhythmicDensity * 0.08));
      this.pointerEnergy *= Math.exp(-dt / 0.7);
      const state = playing && features?.analysisMapped ? this.score?.sample(playbackTime) : null;
      const targetAccent = playing ? clamp(0.48 + (features?.brightness ?? 0) * 0.18
        + (features?.onsetStrength ?? 0) * 0.16 + (section?.change ?? 0) * 0.14, 0.35, 1) : 0.55;
      this.accentFocus += (targetAccent - this.accentFocus) * (1 - Math.exp(-dt / 1.1));
      const colorDirection = (state?.direction ?? 0) * 0.65 + (rememberedMotif?.colorBias ?? 0) * 0.35;
      this.colorShift += (colorDirection - this.colorShift) * (1 - Math.exp(-dt / 1.4));
      this.fieldAccumulator += dt;
      if (this.fieldAccumulator >= 1 / 30) {
        this.fieldAccumulator %= 1 / 30;
        this.surface.renderField();
        this.fieldTexture.needsUpdate = true;
      }
      this.moveGrains(dt, playing ? features?.rms ?? 0 : 0, playing ? features?.brightness ?? 0 : 0);
      this.planeMaterial.uniforms.uBrightness.value = playing ? features?.brightness ?? 0 : 0;
      this.planeMaterial.uniforms.uAccentFocus.value = this.accentFocus;
      this.planeMaterial.uniforms.uColorShift.value = this.colorShift;
      this.planeMaterial.uniforms.uScatter.value = this.scatter;
    }
    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    window.removeEventListener('resize', this.onResize);
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.onPointer);
    this.planeGeometry.dispose();
    this.grains.dispose();
    this.planeMaterial.dispose();
    this.grainMaterial.dispose();
    this.fieldTexture.dispose();
    this.coverTexture.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
