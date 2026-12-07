import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { chooseMaterialPalette, type MaterialPalette } from './materialPalette';
import type { SpectralPeak } from './modalSurface';
import { PhysicalPlateField, type PlateParameters } from './physicalPlateModel';
import { rememberedPeaks, signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };
export type PhysicalPlateDiagnostics = {
  source: 'live + memory' | 'live' | 'memory' | 'preview' | 'paused' | 'awaiting spectrum';
  peaks: SpectralPeak[];
  modes: { id: string; hz: number; strength: number }[];
  palette: MaterialPalette;
  fundamentalHz: number;
};

const GRAIN_COUNT = 55000;
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

const vertex = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
`;

const plateFragment = /* glsl */ `
  uniform sampler2D uField;
  uniform sampler2D uCoverMap;
  uniform vec3 uColors[6];
  varying vec2 vUv;
  float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * .1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
  }
  void main() {
    vec4 field = texture2D(uField, vUv);
    float vibration = field.r;
    vec3 cover = texture2D(uCoverMap, vUv).rgb;
    float detail = hash(floor(vUv * 710.0)) - .5;
    float node = 1.0 - smoothstep(.04, .19, vibration);
    float cyan = smoothstep(.08, .46, vibration);
    float yellow = smoothstep(.37, .78, vibration);
    float redBand = smoothstep(.50, .59, vibration) * (1.0 - smoothstep(.65, .73, vibration));
    vec3 pigment = mix(uColors[0], uColors[2], cyan * .72);
    pigment = mix(pigment, uColors[1], yellow * .76);
    pigment = mix(pigment, uColors[3], redBand * (.70 + cover.b * .16));
    pigment = mix(pigment, uColors[4], node * .82);
    float surfaceGrain = detail * (.10 + cover.b * .07);
    pigment *= clamp(.94 + surfaceGrain + cover.g * .055, .78, 1.08);
    pigment = mix(uColors[0], pigment, .55 + .45 * smoothstep(.02, .30, field.g));
    gl_FragColor = vec4(pigment, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const grainVertex = /* glsl */ `
  uniform sampler2D uField;
  uniform float uPointPixels;
  attribute float aSeed;
  attribute float aPigment;
  varying float vAlpha;
  varying float vPigment;
  void main() {
    vec2 uv = position.xy * .5 + .5;
    float vibration = texture2D(uField, uv).r;
    float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    vAlpha = (1.0 - smoothstep(.045, .40, vibration))
      * smoothstep(.012, .055, edge) * .91;
    vPigment = aPigment;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = uPointPixels * (.80 + .38 * aSeed);
  }
`;

const grainFragment = /* glsl */ `
  uniform vec3 uGrainColors[5];
  varying float vAlpha;
  varying float vPigment;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    if (dot(p, p) > .87 || vAlpha < .02) discard;
    int index = int(vPigment + .5);
    vec3 color = uGrainColors[0];
    for (int i = 0; i < 5; i++) if (index == i) color = uGrainColors[i];
    gl_FragColor = vec4(color, vAlpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function coverMap(profile: CoverVisualProfile): THREE.DataTexture {
  const data = new Uint8Array(profile.width * profile.height * 4);
  for (let y = 0; y < profile.height; y += 1) {
    for (let x = 0; x < profile.width; x += 1) {
      const from = (profile.height - y - 1) * profile.width + x;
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

function grains(): THREE.BufferGeometry {
  const positions = new Float32Array(GRAIN_COUNT * 3);
  const seeds = new Float32Array(GRAIN_COUNT);
  const pigments = new Float32Array(GRAIN_COUNT);
  let state = 0x29c0ffee;
  const random = () => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 0x100000000);
  const hash = (x: number, y: number) => {
    let value = Math.imul(x, 374761393) + Math.imul(y, 668265263);
    value = Math.imul(value ^ (value >>> 13), 1274126177);
    return ((value ^ (value >>> 16)) >>> 0) / 0x100000000;
  };
  const colorNoise = (x: number, y: number) => {
    const ix = Math.floor(x), iy = Math.floor(y);
    const fx = x - ix, fy = y - iy;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const top = hash(ix, iy) * (1 - sx) + hash(ix + 1, iy) * sx;
    const bottom = hash(ix, iy + 1) * (1 - sx) + hash(ix + 1, iy + 1) * sx;
    return top * (1 - sy) + bottom * sy;
  };
  for (let i = 0; i < GRAIN_COUNT; i += 1) {
    const x = random(), y = random();
    positions[i * 3] = x * 2 - 1;
    positions[i * 3 + 1] = y * 2 - 1;
    positions[i * 3 + 2] = .05;
    seeds[i] = random();
    // Smooth pigment territories keep grains from forming a visible tile grid.
    const value = .68 * colorNoise(x * 6.5, y * 6.5)
      + .32 * colorNoise(x * 14.5, y * 14.5) + (random() - .5) * .075;
    pigments[i] = value < .32 ? 0 : value < .43 ? 1 : value < .55 ? 2 : value < .68 ? 3 : 4;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geometry.setAttribute('aPigment', new THREE.BufferAttribute(pigments, 1));
  return geometry;
}

/** The acoustic field is modal physics; pigment and grain shading are art. */
export class PhysicalPlateArtwork {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .1, 5);
  private plane = new THREE.PlaneGeometry(2, 2);
  private grainGeometry = grains();
  private grainVelocity = new Float32Array(GRAIN_COUNT * 2);
  private field = new PhysicalPlateField(96);
  private fieldTexture: THREE.DataTexture;
  private coverTexture: THREE.DataTexture;
  private plateMaterial: THREE.ShaderMaterial;
  private grainMaterial: THREE.ShaderMaterial;
  private palette: MaterialPalette;
  private resizeObserver: ResizeObserver;
  private audioSource?: AudioSource;
  private signature: SongSignature = signatureFromAnalysis(null);
  private settings: ArtworkSettings;
  private pointer = new THREE.Vector2(-3, -3);
  private pointerEnergy = 0;
  private scatter = 0;
  private priorBeat = 0;
  private priorDownbeat = 0;
  private priorPlayback = 0;
  private latestPeaks: SpectralPeak[] = [];
  private sourceLabel: PhysicalPlateDiagnostics['source'] = 'preview';
  private hasPlayedAudio = false;
  private raf = 0;
  private previousFrame = 0;
  private elapsed = 0;
  private accumulator = 0;
  private paused = false;
  private disposed = false;
  private readonly onResize = () => this.resize();
  private readonly onPointer = (event: PointerEvent) => {
    const bounds = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set((event.clientX - bounds.left) / bounds.width,
      1 - (event.clientY - bounds.top) / bounds.height);
    this.pointerEnergy = 1;
  };

  constructor(private host: HTMLElement, profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.palette = chooseMaterialPalette(profile);
    const colors = [this.palette.ground, this.palette.primary, this.palette.secondary,
      this.palette.accent, this.palette.light, this.palette.shadow].map((hex) => new THREE.Color(hex));
    const grainColors = [colors[4], colors[0], colors[2], colors[3], colors[1]];
    this.field.step([{ hz: 108, energy: .48 }], 2, .85);
    this.fieldTexture = new THREE.DataTexture(this.field.pixels, this.field.size, this.field.size, THREE.RGBAFormat);
    this.fieldTexture.minFilter = THREE.LinearFilter;
    this.fieldTexture.magFilter = THREE.LinearFilter;
    this.fieldTexture.needsUpdate = true;
    this.coverTexture = coverMap(profile);
    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.setAttribute('aria-label', 'Physical Plate: an audio-driven thin-plate modal study');
    host.appendChild(this.renderer.domElement);
    this.camera.position.z = 2;
    const uniforms = { uField: { value: this.fieldTexture }, uCoverMap: { value: this.coverTexture },
      uColors: { value: colors } };
    this.plateMaterial = new THREE.ShaderMaterial({ uniforms, vertexShader: vertex,
      fragmentShader: plateFragment, depthWrite: false });
    this.grainMaterial = new THREE.ShaderMaterial({ uniforms: { uField: { value: this.fieldTexture },
      uGrainColors: { value: grainColors }, uPointPixels: { value: 2 } },
    vertexShader: grainVertex, fragmentShader: grainFragment, transparent: true, depthWrite: false });
    this.scene.add(new THREE.Mesh(this.plane, this.plateMaterial));
    this.scene.add(new THREE.Points(this.grainGeometry, this.grainMaterial));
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
    this.hasPlayedAudio = false;
    this.scatter = 0;
    this.priorBeat = 0;
    this.priorDownbeat = 0;
    this.priorPlayback = 0;
  }
  setSettings(settings: ArtworkSettings) { this.settings = { ...settings }; }
  setPaused(paused: boolean) { this.paused = paused; }
  setPlateParameters(parameters: PlateParameters) {
    this.field.setParameters(parameters);
  }
  getDiagnostics(): PhysicalPlateDiagnostics {
    return { source: this.sourceLabel, peaks: this.latestPeaks.slice(0, 6),
      modes: this.field.active(6), palette: this.palette,
      fundamentalHz: this.field.getModes()[0].hz };
  }

  private resize() {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    const dpr = Math.min(window.devicePixelRatio, 1.5);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(size, size);
    this.grainMaterial.uniforms.uPointPixels.value = clamp(size * dpr / 245, 1.1, 5.5);
    this.camera.updateProjectionMatrix();
  }

  private moveGrains(dt: number, playing: boolean) {
    const attribute = this.grainGeometry.getAttribute('position') as THREE.BufferAttribute;
    const positions = attribute.array as Float32Array;
    const seeds = (this.grainGeometry.getAttribute('aSeed') as THREE.BufferAttribute).array as Float32Array;
    const velocity = this.grainVelocity;
    const size = this.field.size;
    const intensity = this.field.intensity;
    const gx = this.field.gradientX, gy = this.field.gradientY;
    const damping = Math.exp(-dt * 2.8);
    for (let particle = 0; particle < GRAIN_COUNT; particle += 1) {
      const offset = particle * 3, speed = particle * 2;
      const x = positions[offset] * .5 + .5, y = positions[offset + 1] * .5 + .5;
      const ix = clamp(Math.floor(x * size), 1, size - 2);
      const iy = clamp(Math.floor(y * size), 1, size - 2);
      const index = iy * size + ix;
      const intensityHere = intensity[index];
      const attraction = playing ? 0.05 : 0.03;
      const pointerX = x - this.pointer.x, pointerY = y - this.pointer.y;
      const pointerDistance = pointerX * pointerX + pointerY * pointerY;
      const pointerForce = pointerDistance < .04
        ? Math.exp(-pointerDistance / .012) * this.pointerEnergy * .1 / Math.sqrt(pointerDistance + .002) : 0;
      const scatterAngle = seeds[particle] * 67.3 + particle * .18;
      const drift = .004 * Math.sin(seeds[particle] * 25 + this.elapsed * .5);
      const fx = -gx[index] * attraction + drift * gy[index]
        + Math.cos(scatterAngle) * this.scatter * .13 + pointerX * pointerForce;
      const fy = -gy[index] * attraction - drift * gx[index]
        + Math.sin(scatterAngle) * this.scatter * .13 + pointerY * pointerForce;
      let vx = clamp(velocity[speed] * damping + fx * dt, -.26, .26);
      let vy = clamp(velocity[speed + 1] * damping + fy * dt, -.26, .26);
      let nextX = x + vx * dt, nextY = y + vy * dt;
      if (nextX < .02 || nextX > .98) { nextX = clamp(nextX, .02, .98); vx *= -.3; }
      if (nextY < .02 || nextY > .98) { nextY = clamp(nextY, .02, .98); vy *= -.3; }
      // Grains in a quiet region settle rather than wandering endlessly.
      const rest = Math.exp(-dt * (1 - intensityHere) * 1.2);
      velocity[speed] = vx * rest;
      velocity[speed + 1] = vy * rest;
      positions[offset] = nextX * 2 - 1;
      positions[offset + 1] = nextY * 2 - 1;
    }
    attribute.needsUpdate = true;
  }

  private animate = (now: number) => {
    this.raf = requestAnimationFrame(this.animate);
    const dt = clamp((now - this.previousFrame) / 1000 || 0, 0, .05);
    this.previousFrame = now;
    const features = this.audioSource?.sample();
    if (!this.paused) {
      this.elapsed += dt;
      const playing = Boolean(this.audioSource?.isPlaying && features);
      if (playing) this.hasPlayedAudio = true;
      const time = features?.playbackTime ?? 0;
      const live = playing ? features?.spectralPeaks ?? [] : [];
      const memory = playing ? rememberedPeaks(this.signature, time) : [];
      this.sourceLabel = !playing ? this.hasPlayedAudio ? 'paused' : 'preview'
        : live.length && memory.length ? 'live + memory'
          : live.length ? 'live' : memory.length ? 'memory' : 'awaiting spectrum';
      let peaks: SpectralPeak[];
      if (!playing && !this.hasPlayedAudio) {
        peaks = [{ hz: 108, energy: .48 + .07 * Math.sin(this.elapsed * .7) }];
      } else if (live.length) {
        peaks = live.map((peak) => ({ hz: peak.hz, energy: peak.energy * (memory.length ? .8 : 1) }));
        for (const peak of memory) {
          if (peaks.every((candidate) => Math.abs(Math.log(candidate.hz / peak.hz)) > .045)) {
            peaks.push({ hz: peak.hz, energy: peak.energy * .2 });
          }
        }
      } else peaks = memory;
      this.latestPeaks = peaks;
      this.accumulator += dt;
      if (this.accumulator >= 1 / 30) {
        const step = this.accumulator;
        this.accumulator %= 1 / 30;
        this.field.step(peaks, step, playing ? this.settings.audioInfluence : .85);
        this.fieldTexture.needsUpdate = true;
      }
      if (playing && features) {
        const jump = time - this.priorPlayback;
        if (jump < 0 || jump > .3) this.scatter = 0;
        else {
          const beat = features.beatPulse > this.priorBeat + .38;
          const downbeat = features.downbeatPulse > this.priorDownbeat + .38;
          if (beat || downbeat) this.scatter = clamp(this.scatter + (downbeat ? .85 : .48), 0, 1.4);
          this.scatter = Math.max(this.scatter, Math.max(0, features.onsetStrength - .68) * .35);
        }
        this.priorPlayback = time;
        this.priorBeat = features.beatPulse;
        this.priorDownbeat = features.downbeatPulse;
      } else {
        this.priorBeat = 0;
        this.priorDownbeat = 0;
      }
      this.scatter *= Math.exp(-dt / .42);
      this.pointerEnergy *= Math.exp(-dt / .7);
      this.moveGrains(dt, playing);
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
    this.plane.dispose();
    this.grainGeometry.dispose();
    this.plateMaterial.dispose();
    this.grainMaterial.dispose();
    this.fieldTexture.dispose();
    this.coverTexture.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
