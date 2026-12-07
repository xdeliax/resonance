import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { MusicChoreography } from './musicMapping';
import { sectionAt, signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

const COLS = 96;
const ROWS = 128;
const MAX_PIXEL_RATIO = 1.5;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

const skyVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.9999, 1.0);
  }
`;

const skyFragment = /* glsl */ `
  uniform vec3 uSkyTop;
  uniform vec3 uHorizon;
  uniform vec3 uGold;
  uniform float uEnergy;
  varying vec2 vUv;
  void main() {
    float h = smoothstep(0.0, 0.85, vUv.y);
    vec3 col = mix(uHorizon, uSkyTop, h);
    float glow = exp(-pow((vUv.y - 0.56) * 3.4, 2.0)) * exp(-pow((vUv.x - 0.5) * 1.4, 2.0));
    col += uGold * glow * (0.08 + 0.18 * uEnergy);
    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const terrainVertex = /* glsl */ `
  uniform sampler2D uHistory;
  uniform float uScrollV;
  uniform float uHeightScale;
  uniform float uBeatKick;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying float vHeight;
  varying float vAttack;
  varying float vBright;
  varying float vDist;

  float sampleHeight(vec2 uv) {
    vec4 s = texture2D(uHistory, vec2(clamp(uv.x, 0.0, 1.0), uv.y + uScrollV));
    // Sculpt a sweeping winding river canyon flanked by stepped ridges.
    float meander = 0.14 * sin(uv.y * 5.5 + uScrollV * 6.28318) + 0.06 * cos(uv.y * 11.0);
    float xCentered = (uv.x - 0.5 - meander) * 2.0;
    float valley = pow(max(0.0001, abs(xCentered)), 1.55) * 0.78;
    float edgeFade = smoothstep(0.0, 0.05, uv.y) * (1.0 - smoothstep(0.92, 1.0, uv.y));
    return (s.r * uHeightScale * 1.15 + valley * (0.55 + 0.55 * s.r) + s.g * 0.42) * edgeFade;
  }

  void main() {
    vUv = uv;
    vec4 tex = texture2D(uHistory, vec2(uv.x, uv.y + uScrollV));
    float h = sampleHeight(uv);

    float dx = 1.0 / ${COLS}.0;
    float dy = 1.0 / ${ROWS}.0;
    float hL = sampleHeight(uv - vec2(dx, 0.0));
    float hR = sampleHeight(uv + vec2(dx, 0.0));
    float hD = sampleHeight(uv - vec2(0.0, dy));
    float hU = sampleHeight(uv + vec2(0.0, dy));

    vec3 worldPos = position;
    worldPos.y += h + uBeatKick * 0.06 * tex.g;

    vec3 tangentX = normalize(vec3(2.0 * dx * 11.0, hR - hL, 0.0));
    vec3 tangentZ = normalize(vec3(0.0, hU - hD, -2.0 * dy * 13.0));
    vNormal = normalize(cross(tangentZ, tangentX));
    if (vNormal.y < 0.0) vNormal = -vNormal;

    vHeight = h;
    vAttack = tex.g;
    vBright = tex.b;

    vec4 mvPos = modelViewMatrix * vec4(worldPos, 1.0);
    vDist = clamp(-mvPos.z / 16.5, 0.0, 1.0);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const terrainFragment = /* glsl */ `
  uniform vec3 uDeepTeal;
  uniform vec3 uCerulean;
  uniform vec3 uGold;
  uniform vec3 uCream;
  uniform vec3 uInk;
  uniform vec3 uRed;
  uniform vec3 uHorizon;
  uniform float uContourDensity;
  uniform float uRibbonThickness;
  uniform float uEnergy;

  varying vec2 vUv;
  varying vec3 vNormal;
  varying float vHeight;
  varying float vAttack;
  varying float vBright;
  varying float vDist;

  void main() {
    // Directional golden-hour sunlight from upper right.
    vec3 lightDir = normalize(vec3(0.58, 0.72, 0.38));
    float diffuse = clamp(dot(vNormal, lightDir), 0.0, 1.0);
    float rim = pow(max(0.0001, 1.0 - max(0.0, vNormal.y)), 1.6);

    // Elevation-based velvety mineral color ramp: deep ink/teal valleys -> cerulean -> warm gold/cream crests.
    float elev = clamp(vHeight / 2.6, 0.0, 1.0);
    vec3 col = mix(uInk, uDeepTeal, smoothstep(0.04, 0.28, elev));
    col = mix(col, uCerulean, smoothstep(0.24, 0.56, elev));
    col = mix(col, uGold, smoothstep(0.46, 0.80, elev + diffuse * 0.24));
    col = mix(col, uCream, smoothstep(0.76, 0.98, elev + vBright * 0.16));

    // Shaded slopes deepen into rich teal/ink; sunlit faces bloom warm gold.
    col *= (0.45 + 0.75 * diffuse);
    col += uGold * rim * (0.18 + 0.28 * uEnergy);

    // Crisp, densely stacked topographic contour strata lines (compressed by attack intensity).
    float strataFreq = uContourDensity * (1.0 + vAttack * 0.85);
    float contourCoord = vHeight * strataFreq;
    float fw = max(fwidth(contourCoord), 0.015);
    float phase = fract(contourCoord);
    float distToLine = min(phase, 1.0 - phase);
    float lineW = clamp(0.08 * uRibbonThickness, 0.03, 0.22);
    float contour = 1.0 - smoothstep(lineW, lineW + fw * 1.4, distToLine);

    vec3 contourColor = mix(uInk, uCream, smoothstep(0.42, 0.85, elev));
    col = mix(col, contourColor, contour * 0.76);

    // Sharp vermilion ridge strata on high-attack canyon crests.
    float ridgePhase = fract(vHeight * strataFreq * 0.25);
    float ridgeLine = 1.0 - smoothstep(0.04, 0.10, min(ridgePhase, 1.0 - ridgePhase));
    col = mix(col, uRed, ridgeLine * smoothstep(0.25, 0.78, vAttack) * 0.92);

    // Atmospheric horizon mist dissolves far edge smoothly into sky.
    float fog = smoothstep(0.42, 0.98, vDist);
    col = mix(col, uHorizon, fog);

    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/**
 * Mode 2: Time-Slice Horizon Canyon — the song sculpted live into a scrolling 3D contour terrain.
 */
export class HorizonArtwork {
  readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(45, 1, 0.1, 40);

  private historyData = new Uint8Array(COLS * ROWS * 4);
  private historyTexture: THREE.DataTexture;
  private writeRow = 0;

  private skyGeometry = new THREE.PlaneGeometry(2, 2);
  private skyMaterial: THREE.ShaderMaterial;
  private terrainGeometry = new THREE.PlaneGeometry(14, 18, 160, 136);
  private terrainMaterial: THREE.ShaderMaterial;

  private audioSource?: AudioSource;
  private signature: SongSignature = signatureFromAnalysis(null);
  private music = new MusicChoreography();
  private settings: ArtworkSettings;

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private stepAccumulator = 0;
  private paused = false;
  private disposed = false;

  private bands = new Float32Array(6);
  private energy = 0;
  private brightness = 0.2;
  private attackEnv = 0;
  private lastOnset = 0;
  private lastBeat = 0;
  private lastDownbeat = 0;
  private pointerX = 0.5;
  private pointerEnergy = 0;

  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(private host: HTMLElement, profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor('#0a1116');
    this.renderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
    this.renderer.domElement.setAttribute(
      'aria-label',
      'Time-Slice Horizon Canyon: 3D contoured terrain carved by the music over time',
    );
    host.appendChild(this.renderer.domElement);

    this.camera.position.set(0, 2.0, 5.2);
    this.camera.lookAt(0, 0.75, -5.5);

    this.historyTexture = new THREE.DataTexture(
      this.historyData,
      COLS,
      ROWS,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.historyTexture.minFilter = THREE.LinearFilter;
    this.historyTexture.magFilter = THREE.LinearFilter;
    this.historyTexture.wrapS = THREE.ClampToEdgeWrapping;
    this.historyTexture.wrapT = THREE.RepeatWrapping;

    const skyTop = new THREE.Color('#070b10');
    const horizon = new THREE.Color('#132a32');
    const deepTeal = new THREE.Color('#08687a');
    const cerulean = new THREE.Color('#169ab0');
    const gold = new THREE.Color('#f4be2c');
    const cream = new THREE.Color('#f2eadc');
    const ink = new THREE.Color('#111315');
    const red = new THREE.Color('#d9381e');
    if (profile.palette[1]) cerulean.lerp(new THREE.Color(profile.palette[1]), 0.22);
    if (profile.palette[2]) gold.lerp(new THREE.Color(profile.palette[2]), 0.22);
    if (profile.palette[3]) red.lerp(new THREE.Color(profile.palette[3]), 0.25);

    this.skyMaterial = new THREE.ShaderMaterial({
      vertexShader: skyVertex,
      fragmentShader: skyFragment,
      uniforms: {
        uSkyTop: { value: skyTop },
        uHorizon: { value: horizon },
        uGold: { value: gold },
        uEnergy: { value: 0 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const sky = new THREE.Mesh(this.skyGeometry, this.skyMaterial);
    sky.frustumCulled = false;
    sky.renderOrder = -1;
    this.scene.add(sky);

    // Lay the plane horizontally into depth (-Z is far horizon, +Z is foreground).
    this.terrainGeometry.rotateX(-Math.PI / 2);
    this.terrainMaterial = new THREE.ShaderMaterial({
      vertexShader: terrainVertex,
      fragmentShader: terrainFragment,
      uniforms: {
        uHistory: { value: this.historyTexture },
        uScrollV: { value: 0 },
        uHeightScale: { value: 1.55 },
        uBeatKick: { value: 0 },
        uDeepTeal: { value: deepTeal },
        uCerulean: { value: cerulean },
        uGold: { value: gold },
        uCream: { value: cream },
        uInk: { value: ink },
        uRed: { value: red },
        uHorizon: { value: horizon },
        uContourDensity: { value: 11.5 },
        uRibbonThickness: { value: settings.ribbonThickness },
        uEnergy: { value: 0 },
      },
    });
    const terrain = new THREE.Mesh(this.terrainGeometry, this.terrainMaterial);
    terrain.position.set(0, -0.35, -2.5);
    terrain.frustumCulled = false;
    this.scene.add(terrain);

    this.seedInitialLandscape();

    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave);
    this.observer = new ResizeObserver(this.onResize);
    this.observer.observe(host);
    this.resize();
  }

  private seedInitialLandscape() {
    this.writeRow = 0;
    for (let row = 0; row < ROWS; row += 1) {
      const t = row / ROWS;
      for (let col = 0; col < COLS; col += 1) {
        const u = col / (COLS - 1);
        const ridge = 0.24 + 0.14 * Math.sin(u * 7.2 + t * 9.0) + 0.08 * Math.sin(u * 15.0 - t * 6.0);
        const canyon = Math.abs(u * 2 - 1);
        const h = clamp(ridge * (0.35 + 0.65 * canyon));
        const idx = (row * COLS + col) * 4;
        this.historyData[idx] = Math.round(h * 255);
        this.historyData[idx + 1] = Math.round(clamp(0.18 + 0.16 * Math.sin(t * 16.0 + u * 5.0)) * 255);
        this.historyData[idx + 2] = 95;
        this.historyData[idx + 3] = 255;
      }
    }
    this.historyTexture.needsUpdate = true;
  }

  private writeSlice(playing: boolean) {
    this.writeRow = (this.writeRow + 1) % ROWS;
    const rowOffset = this.writeRow * COLS * 4;
    const t = this.elapsed;

    for (let col = 0; col < COLS; col += 1) {
      const u = col / (COLS - 1);
      // Map horizontal coordinate across symmetric & asymmetric 6-band spectral profile.
      const sym = Math.abs(u * 2 - 1);
      const bandPos = sym * 5;
      const b0 = Math.floor(bandPos);
      const b1 = Math.min(5, b0 + 1);
      const frac = bandPos - b0;
      const spectral = this.bands[b0] * (1 - frac) + this.bands[b1] * frac;

      const wave = 0.10 * Math.sin(u * 11.0 + t * 1.8) + 0.06 * Math.cos(u * 23.0 - t * 2.7);
      const ptrDist = Math.abs(u - this.pointerX);
      const ptrBump = Math.exp(-ptrDist * ptrDist / 0.008) * this.pointerEnergy * 0.45;

      const base = playing
        ? 0.10 + spectral * (0.58 + 0.35 * this.energy) + this.energy * 0.24 + wave * (0.5 + this.energy)
        : 0.22 + 0.14 * Math.sin(u * 9.5 + t * 1.1) + 0.08 * Math.cos(u * 18.0 - t * 1.6);

      const heightVal = clamp(base + ptrBump);
      const attackVal = clamp(this.attackEnv * (0.45 + 0.55 * spectral) + ptrBump * 0.8);
      const brightVal = clamp(this.brightness * (0.55 + 0.45 * spectral));

      const i = rowOffset + col * 4;
      this.historyData[i] = Math.round(heightVal * 255);
      this.historyData[i + 1] = Math.round(attackVal * 255);
      this.historyData[i + 2] = Math.round(brightVal * 255);
      this.historyData[i + 3] = 255;
    }

    this.historyTexture.needsUpdate = true;
    // Scroll V so newly written row enters at the far horizon (uv.y = 1) and travels toward foreground (uv.y = 0).
    this.terrainMaterial.uniforms.uScrollV.value = (this.writeRow + 1) / ROWS;
  }

  private onPointerMove = (e: PointerEvent) => {
    const r = this.renderer.domElement.getBoundingClientRect();
    if (r.width <= 0) return;
    this.pointerX = clamp((e.clientX - r.left) / r.width);
    this.pointerEnergy = Math.max(0.25, this.settings.mouseForce * 2.2);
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
    this.terrainMaterial.uniforms.uRibbonThickness.value = settings.ribbonThickness;
    this.terrainMaterial.uniforms.uHeightScale.value = 1.0 + settings.flowStrength * 0.85;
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
    this.renderer.render(this.scene, this.camera);
  };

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
    const targetEnergy = playing && features ? clamp(features.rms * 1.15 * Math.min(1.3, influence)) : 0.08;
    const targetBright = playing && features ? clamp(features.brightness) : 0.25;
    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 3.0));
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 4.5));

    for (let i = 0; i < 6; i += 1) {
      const target = playing && features
        ? clamp((features.spectralBands[i] ?? 0) * Math.min(1.4, influence))
        : 0.14 + 0.06 * Math.sin(this.elapsed * 0.7 + i);
      this.bands[i] += (target - this.bands[i]) * (1 - Math.exp(-dt * 10));
    }

    if (playing && features && influence > 0.001) {
      const onsetRising = Math.max(0, features.onsetStrength - this.lastOnset);
      this.lastOnset = features.onsetStrength;
      const beatHit = features.beatPulse > 0.7 && this.lastBeat <= 0.7 ? 0.55 : 0;
      const downHit = features.downbeatPulse > 0.7 && this.lastDownbeat <= 0.7 ? 0.95 : 0;
      this.lastBeat = features.beatPulse;
      this.lastDownbeat = features.downbeatPulse;
      const spike = Math.max(onsetRising * 4.5, beatHit, downHit) * Math.min(1.3, influence);
      this.attackEnv = Math.max(this.attackEnv * Math.exp(-dt * 5.2), clamp(spike));
    } else {
      this.attackEnv *= Math.exp(-dt * 4.0);
      this.lastOnset = 0;
      this.lastBeat = 0;
      this.lastDownbeat = 0;
    }

    // Advance the time-slice buffer at ~30 slices/sec (faster during energetic surges).
    const sliceInterval = 1 / (24 + this.energy * 26 + (section?.energy ?? 0) * 10);
    this.stepAccumulator += dt;
    while (this.stepAccumulator >= sliceInterval) {
      this.stepAccumulator -= sliceInterval;
      this.writeSlice(playing);
    }

    this.pointerEnergy *= Math.exp(-dt * 3.0);

    // Subtle camera horizon glide & elevation breath.
    const camX = Math.sin(this.elapsed * 0.25) * (0.28 + this.energy * 0.35);
    const camY = 1.95 + this.energy * 0.35 + music.downbeatAccent * 0.12;
    this.camera.position.set(camX, camY, 5.2 - this.energy * 0.45);
    this.camera.lookAt(camX * 0.35, 0.75, -5.5);

    this.skyMaterial.uniforms.uEnergy.value = this.energy;
    const tu = this.terrainMaterial.uniforms;
    tu.uEnergy.value = this.energy;
    tu.uBeatKick.value = music.beatAccent;
    tu.uContourDensity.value = 10.5 + this.energy * 5.0 + this.brightness * 3.0;

    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.onPointerLeave);
    this.historyTexture.dispose();
    this.skyGeometry.dispose();
    this.skyMaterial.dispose();
    this.terrainGeometry.dispose();
    this.terrainMaterial.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
