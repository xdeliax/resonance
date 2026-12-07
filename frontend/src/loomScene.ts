import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { MusicChoreography } from './musicMapping';
import { sectionAt, signatureFromAnalysis, type SongSignature } from './songSignature';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

const STRAND_COUNT = 168;
const SEGMENTS_PER_STRAND = 64;
const CLUSTER_COUNT = 24;
const MAX_PIXEL_RATIO = 1.5;
const TAU = Math.PI * 2;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

const backdropVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.999, 1.0);
  }
`;

const backdropFragment = /* glsl */ `
  uniform vec3 uTeal;
  uniform vec3 uGold;
  uniform float uEnergy;
  uniform float uOpen;
  varying vec2 vUv;
  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float r = length(p);
    float core = exp(-r * r * (2.6 - 0.9 * uOpen));
    vec3 col = vec3(0.025, 0.032, 0.042);
    col += uTeal * core * (0.14 + 0.12 * uOpen);
    col += uGold * exp(-r * r * 5.2) * (0.04 + 0.14 * uEnergy);
    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const loomVertex = /* glsl */ `
  uniform float uTime;
  uniform float uFlightZ;
  uniform float uTwist;
  uniform float uOpen;
  uniform float uEnergy;
  uniform float uBrightness;
  uniform float uBeatAccent;
  uniform float uDownbeat;
  uniform float uThickness;
  uniform float uBands[6];
  uniform float uClusterDisp[${CLUSTER_COUNT}];
  uniform vec2 uPointer;
  uniform float uPointerEnergy;

  attribute float aStrand;
  attribute float aU;
  attribute float aSide;
  attribute float aFamily;
  attribute float aBand;
  attribute float aSeed;

  varying float vU;
  varying float vSide;
  varying float vFamily;
  varying float vSeed;
  varying float vDepth;
  varying float vEnergy;
  varying float vPluck;

  vec3 strandCenter(float id, float u, float family, float seed) {
    float ang = id * ${TAU.toFixed(6)};
    // Wrap per-strand Z behind camera (+4.5) back to far depth (-17.5) so no strand tears across screen.
    float zBase = mod(seed * 22.0 + uFlightZ, 22.0) - 17.5;

    if (family < 0.5) {
      // Family 0: Cathedral harp ribs curving from outer walls into sweeping overhead/underfoot arches.
      float sideSign = mod(floor(id * 24.0), 2.0) * 2.0 - 1.0;
      float radius = mix(1.05, 2.25, fract(seed * 3.7)) + uOpen * 0.55;
      float arch = sin(u * 3.14159265);
      float x = sideSign * (radius * (0.38 + 0.62 * (1.0 - arch * 0.65))) + sin(u * 3.14159 + ang) * 0.28 * uOpen;
      float y = mix(-1.75, 1.75, u) + sideSign * arch * (0.35 + 0.35 * uOpen);
      float z = zBase + (u - 0.5) * 4.2;
      return vec3(x, y, z);
    } else if (family < 1.5) {
      // Family 1: Hyperbolic paraboloid canopy strands weaving through the central viewport.
      float zAnchor = mod(seed * 22.0 + uFlightZ * 0.85, 22.0) - 17.5;
      float z = zAnchor + (u - 0.5) * 8.0;
      float twistAng = ang + z * (0.14 + uTwist * 0.22) + uTime * (0.10 + uEnergy * 0.16);
      float rad = mix(0.55, 1.75, 0.5 + 0.5 * sin(u * 3.14159 + seed * 4.0)) * (0.85 + 0.40 * uOpen);
      rad *= mix(0.62, 1.12, smoothstep(0.1, 0.9, abs(u - 0.5) * 2.0) * (1.0 - uOpen * 0.45) + uOpen * 0.5);
      return vec3(cos(twistAng) * rad, sin(twistAng) * rad * 0.88, z);
    } else {
      // Family 2: Transverse cross-weave rings binding the architectural frames.
      float ringAng = u * ${TAU.toFixed(6)} + seed * 2.1 + uTime * 0.08 * (mod(floor(id * 10.0), 2.0) * 2.0 - 1.0);
      float rad = mix(0.72, 1.92, fract(seed * 5.13)) + uOpen * 0.42;
      float z = zBase + sin(ringAng * 2.0 + uTwist) * 0.38;
      return vec3(cos(ringAng) * rad, sin(ringAng) * rad * 0.85, z);
    }
  }

  vec3 displaceStrand(vec3 pos, float id, float u, float family, float bandIdx, float seed) {
    int bi = int(clamp(bandIdx, 0.0, 5.0) + 0.5);
    float bandE = uBands[0];
    for (int i = 0; i < 6; i++) if (i == bi) bandE = uBands[i];

    int ci = int(mod(floor(id * ${CLUSTER_COUNT}.0), ${CLUSTER_COUNT}.0));
    float clusterD = uClusterDisp[0];
    for (int i = 0; i < ${CLUSTER_COUNT}; i++) if (i == ci) clusterD = uClusterDisp[i];

    // Physical standing-wave harmonics anchored at both ends (sin(k * pi * u)).
    float anchor = sin(u * 3.14159265);
    float harm1 = sin(u * 3.14159265);
    float harm2 = sin(u * 6.28318530 + seed * 1.7);
    float harm3 = sin(u * 9.42477796 - uTime * 2.4);

    float vib = (clusterD * (0.38 * harm1 + 0.18 * harm2) + bandE * (0.14 + 0.12 * uBrightness) * harm3) * anchor;
    vec2 radialDir = normalize(pos.xy + vec2(0.0001));
    vec2 tangentDir = vec2(-radialDir.y, radialDir.x);

    pos.xy += radialDir * vib + tangentDir * (clusterD * 0.18 * harm2 * anchor);
    pos.z += uDownbeat * 0.22 * harm1 * anchor;

    // Subtle pointer plectrum bow in screen-projected XY.
    vec2 screenApprox = pos.xy / max(1.5, -pos.z + 3.5);
    vec2 toPtr = screenApprox - (uPointer * 2.0 - 1.0);
    float ptrFalloff = exp(-dot(toPtr, toPtr) / 0.06) * uPointerEnergy * anchor;
    pos.xy += normalize(toPtr + vec2(0.0001)) * ptrFalloff * 0.55;

    return pos;
  }

  void main() {
    float eps = 0.012;
    vec3 p0 = displaceStrand(strandCenter(aStrand, aU, aFamily, aSeed), aStrand, aU, aFamily, aBand, aSeed);
    vec3 p1 = displaceStrand(strandCenter(aStrand, min(1.0, aU + eps), aFamily, aSeed), aStrand, min(1.0, aU + eps), aFamily, aBand, aSeed);
    vec3 tangent = normalize(p1 - p0 + vec3(0.0, 0.0, 0.0001));

    vec3 viewDir = normalize(cameraPosition - p0);
    vec3 sideVec = normalize(cross(tangent, viewDir) + vec3(0.0001, 0.0001, 0.0));

    int ci = int(mod(floor(aStrand * ${CLUSTER_COUNT}.0), ${CLUSTER_COUNT}.0));
    float clusterD = uClusterDisp[0];
    for (int i = 0; i < ${CLUSTER_COUNT}; i++) if (i == ci) clusterD = uClusterDisp[i];

    float endTaper = smoothstep(0.0, 0.06, aU) * (1.0 - smoothstep(0.94, 1.0, aU));
    float baseWidth = aFamily < 0.5 ? 0.034 : (aFamily < 1.5 ? 0.028 : 0.022);
    float width = baseWidth * uThickness * (0.75 + 0.55 * endTaper) * (1.0 + abs(clusterD) * 0.9 + uBeatAccent * 0.3);

    vec3 finalPos = p0 + sideVec * (aSide * width);
    vec4 mvPos = modelViewMatrix * vec4(finalPos, 1.0);
    gl_Position = projectionMatrix * mvPos;

    vU = aU;
    vSide = aSide;
    vFamily = aFamily;
    vSeed = aSeed;
    vDepth = clamp((-mvPos.z - 0.5) / 21.0, 0.0, 1.0);
    vEnergy = uEnergy;
    vPluck = clamp(abs(clusterD) * 2.2, 0.0, 1.0);
  }
`;

const loomFragment = /* glsl */ `
  uniform vec3 uCream;
  uniform vec3 uTeal;
  uniform vec3 uGold;
  uniform vec3 uAccent;
  uniform float uWarm;
  uniform float uBrightness;
  uniform float uDownbeat;

  varying float vU;
  varying float vSide;
  varying float vFamily;
  varying float vSeed;
  varying float vDepth;
  varying float vEnergy;
  varying float vPluck;

  void main() {
    // Anti-aliased luminous silk filament profile across ribbon width.
    float dist = abs(vSide);
    float core = 1.0 - smoothstep(0.18, 0.96, dist);
    if (core < 0.02) discard;

    // Specular highlight along the crown of each tensioned thread.
    float crown = exp(-dist * dist * 3.8);
    vec3 col = mix(uTeal, uCream, smoothstep(0.18, 0.82, vSeed));
    if (vFamily > 1.5) {
      col = mix(uTeal * 1.25, uCream, 0.5 + 0.35 * uBrightness);
    }

    // Golden-hour light swells across plucked & energetic inner threads.
    float goldMix = clamp(vPluck * 0.65 + uWarm * 0.52 * crown + vEnergy * 0.25, 0.0, 1.0);
    col = mix(col, uGold, goldMix);

    // Sparse crisp vermilion tension threads on select structural strands.
    float isTension = step(0.86, fract(vSeed * 13.37));
    col = mix(col, uAccent, isTension * (0.65 + 0.35 * vPluck + 0.25 * uDownbeat));

    // Rim-light boost along the center of the strand + smooth depth fade.
    col *= (0.85 + 0.65 * crown + 0.45 * vPluck);
    float depthFade = 1.0 - smoothstep(0.04, 1.0, vDepth);
    float endFade = smoothstep(0.0, 0.06, vU) * (1.0 - smoothstep(0.94, 1.0, vU));
    float alpha = core * depthFade * endFade * (0.74 + 0.26 * vEnergy + 0.25 * vPluck);

    gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function buildLoomGeometry(): THREE.BufferGeometry {
  const vertsPerStrand = (SEGMENTS_PER_STRAND + 1) * 2;
  const totalVerts = STRAND_COUNT * vertsPerStrand;

  const positions = new Float32Array(totalVerts * 3);
  const strandIds = new Float32Array(totalVerts);
  const us = new Float32Array(totalVerts);
  const sides = new Float32Array(totalVerts);
  const families = new Float32Array(totalVerts);
  const bands = new Float32Array(totalVerts);
  const seeds = new Float32Array(totalVerts);
  const indices: number[] = [];

  let state = 0x714b9e21;
  const rand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };

  for (let s = 0; s < STRAND_COUNT; s += 1) {
    const idNorm = s / STRAND_COUNT;
    const family = s < 64 ? 0 : s < 136 ? 1 : 2;
    const band = s % 6;
    const seed = rand();

    for (let seg = 0; seg <= SEGMENTS_PER_STRAND; seg += 1) {
      const u = seg / SEGMENTS_PER_STRAND;
      const base = (s * (SEGMENTS_PER_STRAND + 1) + seg) * 2;
      for (let side = 0; side < 2; side += 1) {
        const vi = base + side;
        strandIds[vi] = idNorm;
        us[vi] = u;
        sides[vi] = side === 0 ? -1 : 1;
        families[vi] = family;
        bands[vi] = band;
        seeds[vi] = seed;
      }
      if (seg < SEGMENTS_PER_STRAND) {
        const a = base;
        const b = base + 1;
        const c = base + 2;
        const d = base + 3;
        indices.push(a, c, b, b, c, d);
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('aStrand', new THREE.BufferAttribute(strandIds, 1));
  geometry.setAttribute('aU', new THREE.BufferAttribute(us, 1));
  geometry.setAttribute('aSide', new THREE.BufferAttribute(sides, 1));
  geometry.setAttribute('aFamily', new THREE.BufferAttribute(families, 1));
  geometry.setAttribute('aBand', new THREE.BufferAttribute(bands, 1));
  geometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geometry.setIndex(indices);
  return geometry;
}

/**
 * Mode 1: Acoustic Loom — Architectural 3D tensioned threads & woven cathedral tunnel.
 */
export class LoomArtwork {
  readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(48, 1, 0.1, 60);
  private backdropGeometry = new THREE.PlaneGeometry(2, 2);
  private backdropMaterial: THREE.ShaderMaterial;
  private geometry = buildLoomGeometry();
  private material: THREE.ShaderMaterial;

  private audioSource?: AudioSource;
  private signature: SongSignature = signatureFromAnalysis(null);
  private music = new MusicChoreography();
  private settings: ArtworkSettings;

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private flightZ = 0;
  private twist = 0;
  private open = 0;
  private energy = 0;
  private warm = 0.35;
  private brightness = 0;
  private paused = false;
  private disposed = false;

  private clusterDisp = new Float32Array(CLUSTER_COUNT);
  private clusterVel = new Float32Array(CLUSTER_COUNT);
  private bands = new Float32Array(6);
  private lastOnset = 0;
  private onsetCooldown = 0;
  private lastBeat = 0;
  private lastDownbeat = 0;
  private pointer = new THREE.Vector2(0.5, 0.5);
  private pointerEnergy = 0;
  private lastPointerCluster = -1;

  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(private host: HTMLElement, profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor('#080a0d');
    this.renderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
    this.renderer.domElement.setAttribute(
      'aria-label',
      'Acoustic Loom: 3D tensioned threads and woven architectural space reacting to music',
    );
    host.appendChild(this.renderer.domElement);

    this.camera.position.set(0, 0.08, 4.2);
    this.camera.lookAt(0, 0, -8);

    // Architectural obsidian palette subtly tinted by the selected cover art's accents.
    const cream = new THREE.Color('#f2eadc');
    const teal = new THREE.Color('#169ab0');
    const gold = new THREE.Color('#f4be2c');
    const accent = new THREE.Color('#d9381e');
    if (profile.palette[1]) teal.lerp(new THREE.Color(profile.palette[1]), 0.25);
    if (profile.palette[2]) gold.lerp(new THREE.Color(profile.palette[2]), 0.25);
    if (profile.palette[3]) accent.lerp(new THREE.Color(profile.palette[3]), 0.3);

    this.backdropMaterial = new THREE.ShaderMaterial({
      vertexShader: backdropVertex,
      fragmentShader: backdropFragment,
      uniforms: {
        uTeal: { value: teal },
        uGold: { value: gold },
        uEnergy: { value: 0 },
        uOpen: { value: 0.12 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const backdrop = new THREE.Mesh(this.backdropGeometry, this.backdropMaterial);
    backdrop.frustumCulled = false;
    backdrop.renderOrder = -1;
    this.scene.add(backdrop);

    this.material = new THREE.ShaderMaterial({
      vertexShader: loomVertex,
      fragmentShader: loomFragment,
      uniforms: {
        uTime: { value: 0 },
        uFlightZ: { value: 0 },
        uTwist: { value: 0 },
        uOpen: { value: 0 },
        uEnergy: { value: 0 },
        uBrightness: { value: 0 },
        uBeatAccent: { value: 0 },
        uDownbeat: { value: 0 },
        uThickness: { value: settings.ribbonThickness },
        uBands: { value: this.bands },
        uClusterDisp: { value: this.clusterDisp },
        uPointer: { value: this.pointer },
        uPointerEnergy: { value: 0 },
        uCream: { value: cream },
        uTeal: { value: teal },
        uGold: { value: gold },
        uAccent: { value: accent },
        uWarm: { value: 0.35 },
      },
      transparent: true,
      depthTest: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });

    const mesh = new THREE.Mesh(this.geometry, this.material);
    mesh.frustumCulled = false;
    this.scene.add(mesh);

    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave);
    this.observer = new ResizeObserver(this.onResize);
    this.observer.observe(host);
    this.resize();
  }

  private onPointerMove = (e: PointerEvent) => {
    const r = this.renderer.domElement.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const nx = (e.clientX - r.left) / r.width;
    const ny = 1 - (e.clientY - r.top) / r.height;
    this.pointer.set(nx, ny);
    this.pointerEnergy = Math.max(0.35, this.settings.mouseForce * 3.0);

    // Physically pluck the string cluster swept by the pointer.
    const cluster = Math.max(0, Math.min(CLUSTER_COUNT - 1, Math.floor(nx * CLUSTER_COUNT)));
    if (cluster !== this.lastPointerCluster) {
      this.clusterVel[cluster] += (ny - 0.5) * 4.5;
      this.lastPointerCluster = cluster;
    }
  };

  private onPointerLeave = () => {
    this.pointerEnergy = 0;
    this.lastPointerCluster = -1;
  };

  setAudioSource(source?: AudioSource) {
    this.audioSource = source;
  }

  setAnalysis(analysis: AudioAnalysis | null) {
    this.signature = signatureFromAnalysis(analysis);
  }

  setSettings(settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.material.uniforms.uThickness.value = settings.ribbonThickness;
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

  private pluckCluster(index: number, strength: number) {
    const wrapped = ((index % CLUSTER_COUNT) + CLUSTER_COUNT) % CLUSTER_COUNT;
    for (let offset = -1; offset <= 1; offset += 1) {
      const idx = (wrapped + offset + CLUSTER_COUNT) % CLUSTER_COUNT;
      const w = offset === 0 ? 1 : 0.45;
      this.clusterVel[idx] += strength * w * (idx % 2 === 0 ? 1 : -1);
    }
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
    const targetEnergy = playing && features ? clamp(features.rms * 1.15 * Math.min(1.2, influence)) : 0.06;
    const targetBright = playing && features ? clamp(features.brightness) : 0.25;
    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 2.4));
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 4.5));

    // Smoothly open the architectural tunnel & golden light during sustained surges.
    const targetOpen = playing ? clamp((this.energy - 0.18) * 1.45 + (section?.energy ?? 0) * 0.35) : 0.12 + 0.05 * Math.sin(this.elapsed * 0.4);
    this.open += (targetOpen - this.open) * (1 - Math.exp(-dt * 1.1));
    this.warm += ((playing ? 0.22 + this.energy * 0.72 + this.brightness * 0.25 : 0.25) - this.warm) * (1 - Math.exp(-dt * 1.4));

    const speedScale = (0.3 + this.settings.flowStrength * 0.9) * (0.18 + this.open * 2.4 + this.energy * 1.8);
    this.flightZ += dt * speedScale;
    this.twist += dt * (0.08 + this.energy * 0.35) * (section && section.change > 0.3 ? -1 : 1);

    // Smooth 6 spectral bands for thread vibration.
    for (let i = 0; i < 6; i += 1) {
      const target = playing && features ? (features.spectralBands[i] ?? 0) * Math.min(1.3, influence) : 0.08 + 0.04 * Math.sin(this.elapsed * 0.8 + i);
      this.bands[i] += (target - this.bands[i]) * (1 - Math.exp(-dt * 9));
    }

    // Physical string plucks from attacks, beats, and downbeats.
    this.onsetCooldown = Math.max(0, this.onsetCooldown - dt);
    if (playing && features && influence > 0.001) {
      const onsetRising = Math.max(0, features.onsetStrength - this.lastOnset);
      this.lastOnset = features.onsetStrength;
      if (onsetRising > 0.05 && this.onsetCooldown <= 0) {
        this.onsetCooldown = 0.09;
        const centerCluster = Math.floor(features.brightness * (CLUSTER_COUNT - 1));
        this.pluckCluster(centerCluster, (3.2 + onsetRising * 12) * Math.min(1.4, influence));
      }
      if (features.beatPulse > 0.7 && this.lastBeat <= 0.7) {
        const beatCluster = Math.floor((features.playbackTime * 7.3) % CLUSTER_COUNT);
        this.pluckCluster(beatCluster, 2.4 * Math.min(1.4, influence));
      }
      if (features.downbeatPulse > 0.7 && this.lastDownbeat <= 0.7) {
        // Full architectural chord pluck on downbeats.
        for (let c = 0; c < CLUSTER_COUNT; c += 4) {
          this.pluckCluster(c, 3.8 * Math.min(1.4, influence));
        }
      }
      this.lastBeat = features.beatPulse;
      this.lastDownbeat = features.downbeatPulse;
    } else {
      this.lastOnset = 0;
      this.lastBeat = 0;
      this.lastDownbeat = 0;
    }

    // Step damped harmonic oscillators (tensioned string stiffness + quiet settling).
    const stiffness = 68;
    const damping = 5.2 + (1 - this.energy) * 2.4;
    for (let i = 0; i < CLUSTER_COUNT; i += 1) {
      const acc = -stiffness * this.clusterDisp[i] - damping * this.clusterVel[i];
      this.clusterVel[i] = clamp(this.clusterVel[i] + acc * dt, -14, 14);
      this.clusterDisp[i] = clamp(this.clusterDisp[i] + this.clusterVel[i] * dt, -1.2, 1.2);
    }

    // Subtle architectural camera sway responding to downbeats & energy.
    const camSwayX = Math.sin(this.elapsed * 0.34) * (0.14 + this.open * 0.35);
    const camSwayY = Math.cos(this.elapsed * 0.27) * (0.09 + this.open * 0.22) + music.downbeatAccent * 0.06;
    this.camera.position.set(camSwayX, 0.06 + camSwayY, 4.2 - this.open * 0.9);
    this.camera.lookAt(camSwayX * 0.25, camSwayY * 0.25, -8.0);
    this.camera.rotation.z = Math.sin(this.elapsed * 0.21) * 0.04 * (0.3 + this.open);

    this.pointerEnergy *= Math.exp(-dt * 2.8);

    const u = this.material.uniforms;
    u.uTime.value = this.elapsed;
    u.uFlightZ.value = this.flightZ;
    u.uTwist.value = this.twist;
    u.uOpen.value = this.open;
    u.uEnergy.value = this.energy;
    u.uBrightness.value = this.brightness;
    u.uBeatAccent.value = music.beatAccent;
    u.uDownbeat.value = music.downbeatAccent;
    u.uWarm.value = this.warm;
    u.uPointerEnergy.value = this.pointerEnergy;

    this.backdropMaterial.uniforms.uEnergy.value = this.energy;
    this.backdropMaterial.uniforms.uOpen.value = this.open;

    this.renderer.render(this.scene, this.camera);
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
    this.geometry.dispose();
    this.material.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
