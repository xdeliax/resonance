import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { MusicChoreography } from './musicMapping';
import { TravellingWave } from './waveField';

type AudioSource = { sample: () => AudioFeatures; readonly isPlaying?: boolean };

const MAX_PIXEL_RATIO = 1.5;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

const opticsVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const opticsFragment = /* glsl */ `
  uniform sampler2D uCover;
  uniform sampler2D uWave;
  uniform float uCoverAspect;
  uniform float uTime;
  uniform float uBass;
  uniform float uEnergy;
  uniform float uBrightness;
  uniform float uRefraction;
  uniform float uCaustics;
  uniform float uBands[6];

  varying vec2 vUv;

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

  float glassHeight(vec2 uv) {
    // Packed wave height in [0, 1] centered at 0.5.
    vec4 w = texture2D(uWave, uv);
    float ripple = (w.r - 0.5) * 2.0;

    // Slow molten optical glass swells driven by bass and spectral bands.
    float swellAmp = (0.045 + 0.14 * uBass + 0.10 * uEnergy);
    float s1 = sin(uv.x * 5.2 + uTime * 0.65 + uBands[0] * 1.4) * cos(uv.y * 4.6 - uTime * 0.52);
    float s2 = sin((uv.x + uv.y) * 7.8 - uTime * 0.85 + uBands[2] * 1.6) * 0.5;
    float s3 = (noise(uv * 4.5 + vec2(uTime * 0.18, -uTime * 0.14)) - 0.5) * (0.6 + 0.8 * uBands[4]);
    float swell = (s1 + s2 + s3) * swellAmp;

    return ripple * 0.36 + swell;
  }

  vec2 coverUvFit(vec2 uv) {
    // Aspect-preserving fit inside the square canvas, mirrored smoothly if refraction reaches an edge.
    vec2 centered = uv - 0.5;
    if (uCoverAspect > 1.0) {
      centered.x /= uCoverAspect;
    } else if (uCoverAspect < 1.0) {
      centered.y *= uCoverAspect;
    }
    vec2 mapped = centered + 0.5;
    // Mirror-repeat near borders so strong lens distortion never smears border pixels.
    vec2 m = mod(mapped, 2.0);
    return vec2(m.x > 1.0 ? 2.0 - m.x : m.x, m.y > 1.0 ? 2.0 - m.y : m.y);
  }

  void main() {
    vec2 uv = vUv;
    float eps = 0.008;

    float hC = glassHeight(uv);
    float hL = glassHeight(uv - vec2(eps, 0.0));
    float hR = glassHeight(uv + vec2(eps, 0.0));
    float hD = glassHeight(uv - vec2(0.0, eps));
    float hU = glassHeight(uv + vec2(0.0, eps));

    vec2 grad = vec2(hR - hL, hU - hD) / (2.0 * eps);
    float laplacian = (hL + hR + hD + hU - 4.0 * hC) / (eps * eps);

    // Optical surface normal and chromatic Snell refraction.
    vec3 N = normalize(vec3(-grad.x * uRefraction, -grad.y * uRefraction, 1.0));
    vec2 refractOffset = N.xy * (0.095 * uRefraction);
    float dispersion = (0.004 + 0.014 * (uEnergy + uBrightness * 0.6)) * length(N.xy) * uRefraction;
    vec2 dispDir = normalize(N.xy + vec2(0.0001, 0.0001));

    float r = texture2D(uCover, coverUvFit(uv - refractOffset - dispDir * dispersion)).r;
    float g = texture2D(uCover, coverUvFit(uv - refractOffset)).g;
    float b = texture2D(uCover, coverUvFit(uv - refractOffset + dispDir * dispersion)).b;
    vec3 refracted = vec3(r, g, b);

    // Subtle deep-water optical tinting where glass thickens.
    float thicknessTint = clamp(0.5 + hC * 1.4, 0.0, 1.0);
    vec3 glassTint = mix(vec3(0.92, 0.98, 1.0), vec3(1.0, 0.98, 0.94), thicknessTint);
    vec3 col = refracted * glassTint;

    // Optical caustics: converging light filaments where wave curvature focuses rays.
    float focus = clamp(-laplacian * 0.00065, 0.0, 1.5);
    float caustic = pow(max(0.0001, focus), 1.45) * (0.35 + 0.65 * uCaustics);
    // Fine secondary optical shimmer inside caustic crests.
    float microCaustic = smoothstep(0.62, 0.96, noise(uv * 18.0 + N.xy * 4.5 + uTime * 0.35)) * focus;
    vec3 causticLight = mix(vec3(0.75, 0.94, 1.0), vec3(1.0, 0.93, 0.74), uBrightness * 0.7 + 0.25);
    col += causticLight * (caustic * 0.42 + microCaustic * 0.22);

    // Crisp Fresnel & specular glass reflection from upper-right light.
    vec3 lightDir = normalize(vec3(0.45, 0.62, 1.0));
    vec3 viewDir = vec3(0.0, 0.0, 1.0);
    vec3 halfVec = normalize(lightDir + viewDir);
    float spec = pow(max(0.0001, dot(N, halfVec)), 48.0);
    float fresnel = pow(max(0.0001, 1.0 - max(0.0, N.z)), 2.4);
    col += vec3(1.0, 0.98, 0.94) * (spec * 0.48 + fresnel * 0.22);

    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function fallbackCoverTexture(profile: CoverVisualProfile): THREE.DataTexture {
  const w = profile.width;
  const h = profile.height;
  const data = new Uint8Array(w * h * 4);
  const colors = profile.palette.map((hex) => new THREE.Color(hex));
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = (h - 1 - y) * w + x;
      const lum = profile.luminance[idx] / 255;
      const cIdx = Math.min(colors.length - 1, Math.floor(lum * colors.length));
      const c = colors[cIdx] ?? colors[0];
      const out = (y * w + x) * 4;
      data[out] = Math.round(c.r * 255);
      data[out + 1] = Math.round(c.g * 255);
      data[out + 2] = Math.round(c.b * 255);
      data[out + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Mode 3: Optics & Caustics — physical liquid-glass lens & caustic light refraction over cover art.
 */
export class OpticsArtwork {
  readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
  private scene = new THREE.Scene();
  private camera = new THREE.Camera();
  private plane = new THREE.PlaneGeometry(2, 2);
  private material: THREE.ShaderMaterial;

  private wave = new TravellingWave();
  private waveBytes = new Uint8Array(64 * 64 * 4);
  private waveTexture: THREE.DataTexture;
  private coverTexture: THREE.Texture;
  private ownCoverTexture?: THREE.Texture;

  private audioSource?: AudioSource;
  private music = new MusicChoreography();
  private settings: ArtworkSettings;

  private raf = 0;
  private previousNow = 0;
  private elapsed = 0;
  private waveAccum = 0;
  private paused = false;
  private disposed = false;

  private bands = new Float32Array(6);
  private bass = 0;
  private energy = 0;
  private brightness = 0.2;
  private lastOnset = 0;
  private onsetCooldown = 0;
  private lastBeat = 0;
  private lastDownbeat = 0;
  private pointer = new THREE.Vector2(-2, -2);
  private lastPointer = new THREE.Vector2(-2, -2);
  private pointerEnergy = 0;

  private observer: ResizeObserver;
  private readonly onResize = () => this.resize();

  constructor(
    private host: HTMLElement,
    private coverUrl: string,
    profile: CoverVisualProfile,
    settings: ArtworkSettings,
  ) {
    this.settings = { ...settings };
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor('#111315');
    this.renderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
    this.renderer.domElement.setAttribute(
      'aria-label',
      'Optics & Caustics: cover artwork refracted through sound-driven liquid glass',
    );
    host.appendChild(this.renderer.domElement);

    this.coverTexture = fallbackCoverTexture(profile);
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
    this.waveTexture.wrapS = THREE.ClampToEdgeWrapping;
    this.waveTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.waveTexture.needsUpdate = true;

    this.material = new THREE.ShaderMaterial({
      vertexShader: opticsVertex,
      fragmentShader: opticsFragment,
      uniforms: {
        uCover: { value: this.coverTexture },
        uWave: { value: this.waveTexture },
        uCoverAspect: { value: profile.aspect || 1 },
        uTime: { value: 0 },
        uBass: { value: 0 },
        uEnergy: { value: 0 },
        uBrightness: { value: 0.2 },
        uRefraction: { value: 0.8 + settings.flowStrength * 0.55 },
        uCaustics: { value: settings.ribbonThickness * 0.85 },
        uBands: { value: this.bands },
      },
      depthTest: false,
      depthWrite: false,
    });
    this.scene.add(new THREE.Mesh(this.plane, this.material));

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
    if (moved > 0.015) {
      this.lastPointer.copy(this.pointer);
      this.pointerEnergy = Math.max(0.25, this.settings.mouseForce * 2.5);
      this.wave.impulse(x, y, this.pointerEnergy * 0.9, 0.036);
    }
  };

  private onPointerLeave = () => {
    this.pointerEnergy = 0;
  };

  setAudioSource(source?: AudioSource) {
    this.audioSource = source;
  }

  setAnalysis(_analysis: AudioAnalysis | null) {
    // Optics responds seamlessly to both saved analysis curves and live FFT features via AudioSource.
  }

  setSettings(settings: ArtworkSettings) {
    this.settings = { ...settings };
    this.material.uniforms.uRefraction.value = 0.45 + settings.flowStrength * 0.85;
    this.material.uniforms.uCaustics.value = settings.ribbonThickness * 0.85;
  }

  setPaused(paused: boolean) {
    this.paused = paused;
  }

  private resize = () => {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(size, size, false);
    this.renderer.render(this.scene, this.camera);
  };

  private syncWaveTexture() {
    const src = this.wave.data;
    const dst = this.waveBytes;
    const count = this.wave.size * this.wave.size;
    for (let i = 0; i < count; i += 1) {
      const o = i * 4;
      dst[o] = Math.round(clamp(0.5 + src[o] * 2.2) * 255);
      dst[o + 1] = Math.round(clamp(0.5 + src[o + 1] * 0.14) * 255);
      dst[o + 2] = Math.round(clamp(0.5 + src[o + 2] * 0.14) * 255);
      dst[o + 3] = 255;
    }
    this.waveTexture.needsUpdate = true;
  }

  async load() {
    const loader = new THREE.TextureLoader();
    loader.setCrossOrigin('anonymous');
    try {
      const loaded = await loader.loadAsync(this.coverUrl);
      if (this.disposed) {
        loaded.dispose();
        return;
      }
      loaded.colorSpace = THREE.SRGBColorSpace;
      loaded.minFilter = THREE.LinearMipmapLinearFilter;
      loaded.magFilter = THREE.LinearFilter;
      loaded.needsUpdate = true;
      this.ownCoverTexture = loaded;
      this.material.uniforms.uCover.value = loaded;
      const img = loaded.image as { width?: number; height?: number } | undefined;
      if (img?.width && img?.height) {
        this.material.uniforms.uCoverAspect.value = img.width / img.height;
      }
    } catch {
      // Keep the fallback cover-palette texture if a remote cover host disallows WebGL CORS.
    }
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
    if (features) this.music.update(features, dt, playing, influence);

    const targetBass = playing && features ? clamp(features.bass * Math.min(1.3, influence)) : 0.04;
    const targetEnergy = playing && features ? clamp(features.rms * 1.1 * Math.min(1.3, influence)) : 0.05;
    const targetBright = playing && features ? clamp(features.brightness) : 0.2;

    this.bass += (targetBass - this.bass) * (1 - Math.exp(-dt * 4.0));
    this.energy += (targetEnergy - this.energy) * (1 - Math.exp(-dt * 2.8));
    this.brightness += (targetBright - this.brightness) * (1 - Math.exp(-dt * 4.5));

    for (let i = 0; i < 6; i += 1) {
      const target = playing && features ? clamp((features.spectralBands[i] ?? 0) * Math.min(1.3, influence)) : 0.08;
      this.bands[i] += (target - this.bands[i]) * (1 - Math.exp(-dt * 8.0));
    }

    this.onsetCooldown = Math.max(0, this.onsetCooldown - dt);
    if (playing && features && influence > 0.001) {
      const onsetRising = Math.max(0, features.onsetStrength - this.lastOnset);
      this.lastOnset = features.onsetStrength;
      if (onsetRising > 0.05 && this.onsetCooldown <= 0) {
        this.onsetCooldown = 0.11;
        const rx = clamp(0.15 + features.brightness * 0.7 + Math.sin(this.elapsed * 3.1) * 0.1, 0.08, 0.92);
        const ry = clamp(0.15 + (1 - features.bass) * 0.7 + Math.cos(this.elapsed * 2.7) * 0.1, 0.08, 0.92);
        this.wave.impulse(rx, ry, (0.55 + onsetRising * 2.2) * Math.min(1.4, influence), 0.032);
      }
      if (features.beatPulse > 0.72 && this.lastBeat <= 0.72) {
        const angle = this.elapsed * 1.7;
        this.wave.impulse(0.5 + Math.cos(angle) * 0.24, 0.5 + Math.sin(angle) * 0.24, 0.45 * Math.min(1.4, influence), 0.038);
      }
      if (features.downbeatPulse > 0.72 && this.lastDownbeat <= 0.72) {
        this.wave.impulse(0.5, 0.5, 0.85 * Math.min(1.4, influence), 0.06);
      }
      this.lastBeat = features.beatPulse;
      this.lastDownbeat = features.downbeatPulse;
    } else {
      this.lastOnset = 0;
      this.lastBeat = 0;
      this.lastDownbeat = 0;
    }

    // Step damped 2D optical wave field at fixed 60 Hz.
    this.waveAccum = Math.min(0.08, this.waveAccum + dt);
    let stepped = false;
    while (this.waveAccum >= 1 / 60) {
      this.wave.step(1 / 60);
      this.waveAccum -= 1 / 60;
      stepped = true;
    }
    if (stepped) this.syncWaveTexture();

    const u = this.material.uniforms;
    u.uTime.value = this.elapsed;
    u.uBass.value = this.bass;
    u.uEnergy.value = this.energy;
    u.uBrightness.value = this.brightness;

    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.onPointerLeave);
    this.plane.dispose();
    this.material.dispose();
    this.waveTexture.dispose();
    this.coverTexture.dispose();
    this.ownCoverTexture?.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
