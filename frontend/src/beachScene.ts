import * as THREE from 'three';
import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import { BeachMotion, BEACH_GRAINS, BEACH_NODES, BEACH_STEP } from './beachMotion';
import { foldVertex, foldFragment } from './beachMaterial';

const vertex = /* glsl */ `varying vec2 vUv;
void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}`;
const noise = /* glsl */ `
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);}
float fbm(vec2 p){return noise(p)*.57+noise(p*2.03+13.)*.28+noise(p*4.1+7.)*.15;}
`;
// A deliberately designed, damped advection field, adapted from Flow Study.
// It retains velocity and travel between frames; it is not a fluid pressure solver.
const flowFragment = /* glsl */ `
uniform sampler2D uPrevious,uPlate,uWave;
uniform float uTime,uKick,uBass,uCurrent,uDelta;
uniform vec3 uPointer;
varying vec2 vUv;
${noise}
void main(){
 vec2 uv=vUv,vel=texture2D(uPrevious,uv).xy;
 vec4 old=texture2D(uPrevious,clamp(uv-vel*uDelta,.002,.998));
 float t=uTime*.08;
 vec2 p=uv*3.1+vec2(t,-t*.5);float e=.02;
 vec2 curl=vec2(fbm(p+vec2(0,e))-fbm(p-vec2(0,e)),fbm(p-vec2(e,0))-fbm(p+vec2(e,0)))/e;
 vec2 plate=vec2(texture2D(uPlate,uv+vec2(.02,0)).r-texture2D(uPlate,uv-vec2(.02,0)).r,
 texture2D(uPlate,uv+vec2(0,.02)).r-texture2D(uPlate,uv-vec2(0,.02)).r);
 vec2 d=uv-vec2(.28,.44);vec2 tangent=vec2(-d.y,d.x);
 vec2 force=curl*(.025+.035*uBass)+tangent*(.09+.16*uKick)+vec2(.025,.016)*(1.+uCurrent)-plate*.11;
 vec4 wave=texture2D(uWave,uv);
 force+=vec2(-wave.g-wave.b*.4,-wave.b+wave.g*.4)*.18;
 vec2 mouse=uv-uPointer.xy;force+=vec2(-mouse.y,mouse.x)*exp(-dot(mouse,mouse)/.008)*uPointer.z*2.;
 vel=clamp(old.xy*exp(-uDelta*1.6)+force*uDelta,vec2(-.20),vec2(.20));
 vec2 travel=clamp(old.zw*exp(-uDelta*.22)+vel*uDelta,vec2(-.22),vec2(.22));
 gl_FragColor=vec4(vel,travel);
}`;
const surfaceFragment = /* glsl */ `
uniform sampler2D uPhoto,uGate,uFlow,uEdge,uPlate,uWave;
uniform vec3 uTurquoise,uGold,uCream,uBlack;
uniform float uOpen,uTime,uBass,uTension,uCurrent,uBrightness,uTransition,uRemnant,uComplexity;
varying vec2 vUv;
${noise}
void main(){
 vec2 uv=vUv;
 if(uOpen<.00001){gl_FragColor=vec4(uTurquoise,1.);
#include <colorspace_fragment>
 return;}
 vec4 flow=texture2D(uFlow,uv), vibration=texture2D(uWave,uv);
 vec2 material=uv+flow.zw*.38+vibration.gb*.012;
 float paper=hash(floor(uv*1900.)),fiber=fbm(uv*210.);
 vec3 color=uTurquoise*(.90+.13*fbm(uv*6.)+.10*(paper-.5));
 // The opening has elastic edges; the photographed subject has stable UVs.
 vec2 center=mix(vec2(.316,.362),vec2(.19,.49),uOpen);
 vec2 q=(uv-center)/vec2(.35,.43);q.x+=.12*sin(q.y*3.3);
 float angle=atan(q.y,q.x),a=fract(angle/6.2831853+1.);
 float elastic=texture2D(uEdge,vec2(a,.5)).r;
 float contour=length(q)-uOpen*(1.+.11*sin(angle*3.+.5)+.055*cos(angle*5.-1.));
 contour-=elastic*.85*uOpen;
 contour+=(fbm(material*5.6)-.5)*.18*uOpen+flow.z*.36*uOpen;
 contour-=vibration.r*.85*uOpen;
 float irregular=(fbm(uv*290.)-.5)*.012;
 float edge=contour+irregular;
 // A travelling material front cuts the beach into remnants. It never fades
 // the photograph's opacity: visible fragments stay photographically solid.
 float incision=uv.x+.09*sin(uv.y*10.+material.y*2.)+.06*fbm(uv*9.);
 float cut=mix(1.3,-.25,clamp(uTransition*.72+(1.-uRemnant)*.28,0.,1.));
 float travelingCut=max(edge,(incision-cut)*2.);
 float fragments=min(length((uv-vec2(.105,.67))/vec2(.22,.23)),
                     length((uv-vec2(.15,.19))/vec2(.25,.105)))-sqrt(max(uRemnant,0.));
 edge=mix(travelingCut,max(edge,fragments),smoothstep(.35,.92,uTransition));
 vec2 photoUv=vec2(.028)+((uv-vec2(-.18,-.07))/vec2(.90,1.20))*.944;
 vec3 photo=texture2D(uPhoto,clamp(photoUv,.029,.971)).rgb;
 float insidePhoto=step(.028,photoUv.x)*step(photoUv.x,.972)*step(.028,photoUv.y)*step(photoUv.y,.972);
 float opening=(1.-smoothstep(-.008,.008,edge))*insidePhoto;
 color=mix(color,photo,opening);
 // Unequal banks of yellow, rather than a uniform outline.
 float bank=.028+.14*pow(max(sin(angle*2.-.8),0.),3.)+.045*uComplexity;
 float rim=smoothstep(.008,.016,edge)*(1.-smoothstep(bank,bank+.012,edge));
 float broken=smoothstep(.23,.31,fbm(material*11.)+paper*.035);
 float bankShade=.80+.18*smoothstep(.008,bank,edge)+.08*fiber;
 color=mix(color,uGold*bankShade,rim*broken*.98);
 float foam=exp(-pow((edge-.006)/.016,2.))*smoothstep(.79,.9,paper+fiber*.1);
 color=mix(color,uCream,foam*.8);
 // The second photograph is a tall opening arriving from the right, with its
 // own stable composition. Its person and gate are never texture-warped.
 float gateLeft=mix(1.13,.37,uTransition)+.07*sin(uv.y*6.8+.4);
 gateLeft+=flow.z*.35+vibration.r*.65+.015*(fbm(material*12.)-.5);
 float gateEdge=max(gateLeft-uv.x,(.028+.027*sin(uv.x*8.4)+vibration.r*.2)-uv.y);
 float gateMask=(1.-smoothstep(-.004,.006,gateEdge))*smoothstep(0.,.04,uTransition);
 vec2 gateUv=vec2(.028)+((uv-vec2(.30,.015))/vec2(.79,1.05333))*.944;
 vec3 gate=texture2D(uGate,clamp(gateUv,.029,.971)).rgb;
 color=mix(color,gate,gateMask);
 float gateBank=smoothstep(.004,.012,gateEdge)*(1.-smoothstep(.041,.047,gateEdge+irregular*.3))*uTransition;
 color=mix(color,uGold*(.82+.13*fiber),gateBank);
 float gateShadow=exp(-abs(gateEdge+.006)*95.)*gateMask;
 color*=1.-gateShadow*.20;
 // Long, fine shoreline current beneath the raised pigment sheets.
 float sweep=.035+.77*pow(max(uv.x,0.),1.18)+.09*sin(uv.x*5.5+uCurrent*2.);
 sweep+=flow.z*.35+flow.w*.3+vibration.r*.8;
 float wave=uv.y-sweep;
 float outside=smoothstep(.015,.10,edge)*(1.-gateMask);
 float ink=1.-smoothstep(.0005,.0017,abs(wave-.075));
 color=mix(color,uBlack,ink*outside*uOpen*.7);
 float cream=1.-smoothstep(.002,.009,abs(wave+.045));
 color=mix(color,uCream,cream*outside*uOpen*(.3+.4*fiber));
 float dust=exp(-abs(edge-.08)*12.)*smoothstep(.975,.995,paper)*outside;
 color=mix(color,uCream,dust*.65*uOpen);
 gl_FragColor=vec4(color,1.);
 #include <colorspace_fragment>
}`;
const grainVertex = /* glsl */ `
attribute float aSize,aAlpha;
uniform float uPixels,uOpen;
varying float vAlpha;
void main(){gl_Position=vec4(position.xy*2.-1.,.01,1.);gl_PointSize=max(1.,aSize*uPixels/900.);
vAlpha=aAlpha*smoothstep(.25,.8,uOpen);}`;
const grainFragment = /* glsl */ `
uniform vec3 uCream;varying float vAlpha;
void main(){float r=length(gl_PointCoord-.5);if(r>.5)discard;
gl_FragColor=vec4(uCream,vAlpha*(1.-smoothstep(.28,.5,r)));
#include <colorspace_fragment>
}`;

type Source = { sample(): AudioFeatures; readonly isPlaying?: boolean };
/** Scene 01: a 32-second, playback-locked study. Other renderers are untouched. */
export class BeachSceneArtwork {
  readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
  private scene = new THREE.Scene();
  private flowScene = new THREE.Scene();
  private camera = new THREE.Camera();
  private targets: THREE.WebGLRenderTarget[];
  private read = 0;
  private flow: THREE.ShaderMaterial;
  private surface: THREE.ShaderMaterial;
  private grainMaterial: THREE.ShaderMaterial;
  private grainGeometry = new THREE.BufferGeometry();
  private plane = new THREE.PlaneGeometry(2, 2);
  private edgeData = new Float32Array(BEACH_NODES * 4);
  private edgeTexture = new THREE.DataTexture(this.edgeData, BEACH_NODES, 1, THREE.RGBAFormat, THREE.FloatType);
  private plateTexture = new THREE.DataTexture(new Uint8Array(48 * 48 * 4), 48, 48);
  private photo?: THREE.Texture;
  private gate?: THREE.Texture;
  private waveData = new Float32Array(64 * 64 * 4);
  private waveTexture = new THREE.DataTexture(this.waveData, 64, 64, THREE.RGBAFormat, THREE.FloatType);
  private foldGeometry = new THREE.PlaneGeometry(2, 2, 144, 24);
  private folds: THREE.ShaderMaterial[] = [];
  private audioForces = true;
  private sequenceEnabled = true;
  private engine?: BeachMotion;
  private analysis: AudioAnalysis | null = null;
  private source?: Source;
  private audio?: HTMLAudioElement;
  private onStop = () => {};
  private observer: ResizeObserver;
  private raf = 0;
  private disposed = false;
  private paused = false;
  private settings: ArtworkSettings;
  private pointer = new THREE.Vector3(-2, -2, 0);
  private draws = 0;
  private stopped = false;
  private start = 80;
  private end = 112;

  constructor(private host: HTMLElement, settings: ArtworkSettings) {
    this.settings = settings;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor('#00a9b2');
    this.renderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
    this.renderer.domElement.setAttribute('aria-label', 'Moroccan beach, music-driven photographic scene');
    host.appendChild(this.renderer.domElement);
    this.targets = [0, 1].map(() => new THREE.WebGLRenderTarget(128, 128, {
      type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false,
    }));
    this.edgeTexture.minFilter = this.edgeTexture.magFilter = THREE.LinearFilter;
    this.edgeTexture.wrapS = THREE.RepeatWrapping;
    this.plateTexture.minFilter = this.plateTexture.magFilter = THREE.LinearFilter;
    this.waveTexture.minFilter = this.waveTexture.magFilter = THREE.LinearFilter;
    const cream = new THREE.Color('#fff1c8');
    this.flow = new THREE.ShaderMaterial({ vertexShader: vertex, fragmentShader: flowFragment, uniforms: {
      uWave: { value: this.waveTexture }, uPrevious: { value: this.targets[0].texture }, uPlate: { value: this.plateTexture },
      uTime: { value: 0 }, uDelta: { value: BEACH_STEP }, uKick: { value: 0 }, uBass: { value: 0 }, uCurrent: { value: 0 }, uPointer: { value: this.pointer },
    }});
    this.surface = new THREE.ShaderMaterial({ vertexShader: vertex, fragmentShader: surfaceFragment, uniforms: {
      uPhoto: { value: null }, uGate: { value: null }, uWave: { value: this.waveTexture }, uFlow: { value: this.targets[0].texture }, uEdge: { value: this.edgeTexture }, uPlate: { value: this.plateTexture },
      uTurquoise: { value: new THREE.Color('#00a9b2') }, uGold: { value: new THREE.Color('#ffbb16') },
      uCream: { value: cream }, uBlack: { value: new THREE.Color('#08292a') },
      uTransition: { value: 0 }, uRemnant: { value: 1 }, uComplexity: { value: 0 }, uOpen: { value: 0 }, uTime: { value: 0 }, uBass: { value: 0 }, uTension: { value: 0 }, uCurrent: { value: 0 }, uBrightness: { value: 0 },
    }, depthTest: false, depthWrite: false });
    this.scene.add(new THREE.Mesh(this.plane, this.surface));
    for (let layer = 0; layer < 3; layer++) {
      const material = new THREE.ShaderMaterial({ vertexShader: foldVertex, fragmentShader: foldFragment,
        uniforms: { ...this.surface.uniforms, uLayer: { value: layer } }, side: THREE.DoubleSide });
      this.folds.push(material);
      const sheet = new THREE.Mesh(this.foldGeometry, material); sheet.frustumCulled = false; sheet.renderOrder = 1;
      this.scene.add(sheet);
    }
    this.flowScene.add(new THREE.Mesh(this.plane, this.flow));
    this.grainMaterial = new THREE.ShaderMaterial({ vertexShader: grainVertex, fragmentShader: grainFragment, uniforms: {
      uPixels: { value: 900 }, uOpen: { value: 0 }, uCream: { value: cream },
    }, transparent: true, depthTest: false, depthWrite: false });
    this.grainGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(BEACH_GRAINS * 3), 3).setUsage(THREE.DynamicDrawUsage));
    this.grainGeometry.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(BEACH_GRAINS), 1));
    this.grainGeometry.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(BEACH_GRAINS), 1));
    const points = new THREE.Points(this.grainGeometry, this.grainMaterial); points.frustumCulled = false; points.renderOrder = 2;
    this.scene.add(points);
    this.observer = new ResizeObserver(this.resize); this.observer.observe(host);
    this.renderer.domElement.addEventListener('pointermove', this.pointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.pointerLeave);
    this.clearFlow(); this.resize();
  }

  private resize = () => {
    const size = Math.max(1, Math.min(this.host.clientWidth, this.host.clientHeight));
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5));
    this.renderer.setSize(size, size, false);
    this.grainMaterial.uniforms.uPixels.value = this.renderer.domElement.width;
    this.render();
  };
  private pointerMove = (e: PointerEvent) => {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set((e.clientX - r.left) / r.width, 1 - (e.clientY - r.top) / r.height, this.settings.mouseForce);
  };
  private pointerLeave = () => { this.pointer.z = 0; };
  private clearFlow() {
    this.renderer.setClearColor(0, 0);
    for (const target of this.targets) { this.renderer.setRenderTarget(target); this.renderer.clear(); }
    this.renderer.setRenderTarget(null); this.read = 0;
  }
  bindPlayback(audio: HTMLAudioElement, onStop: () => void) { this.audio = audio; this.onStop = onStop; }
  setAudioSource(source?: Source) { this.source = source; }
  setSettings(settings: ArtworkSettings) { this.settings = { ...settings }; }
  /** Development A/B: same seed, score, timing and textures; only forces differ. */
  setAudioForcesEnabled(enabled: boolean) { this.audioForces = enabled; this.restart(); }
  setSequenceEnabled(enabled: boolean) { this.sequenceEnabled = enabled; this.restart(); }
  setPaused(paused: boolean) { this.paused = paused; if (paused) { this.audio?.pause(); this.onStop(); } }
  setAnalysis(analysis: AudioAnalysis | null) {
    if (analysis === this.analysis) return;
    this.analysis = analysis;
    this.start = analysis && analysis.audio.durationSeconds > 85 ? 80 : 0;
    this.end = Math.min(this.start + 32, analysis?.audio.durationSeconds ?? 112);
    this.restart();
  }
  restart() {
    this.audio?.pause(); this.onStop(); this.stopped = false;
    if (this.audio && this.analysis) this.audio.currentTime = this.start;
    this.engine = this.analysis ? new BeachMotion(this.analysis, this.start) : undefined;
    this.clearFlow(); this.pointer.z = 0; this.sync(); this.render();
  }
  preparePlayback() { if (this.stopped) this.restart(); this.paused = false; }
  getDiagnostics() {
    const e = this.engine;
    return { time: e?.time ?? 0, start: this.start, end: this.end, draws: this.draws, stopped: this.stopped,
      audioForces: this.audioForces, cues: e?.cues, transition: e?.transition, waveRange: e ? Math.max(...e.wave.height) - Math.min(...e.wave.height) : 0,
      beats: e?.beatCount ?? 0, attacks: e?.attackCount ?? 0, open: e?.open ?? 0,
      edgeRange: e ? Math.max(...e.displacement) - Math.min(...e.displacement) : 0, peaks: e?.features(this.start + e.time).spectralPeaks ?? [] };
  }
  async load() {
    const loader = new THREE.TextureLoader();
    const loaded = await Promise.allSettled([
      loader.loadAsync('/assets/scenes/moroccan-beach.jpg'), loader.loadAsync('/assets/scenes/moroccan-gate.jpg'),
    ]);
    if (this.disposed || loaded.some(r => r.status === 'rejected')) {
      for (const r of loaded) if (r.status === 'fulfilled') r.value.dispose();
      if (!this.disposed) throw new Error('The Beach 01 photographs could not load. Please refresh.');
      return;
    }
    const [photo, gate] = loaded.map(r => (r as PromiseFulfilledResult<THREE.Texture>).value);
    photo.colorSpace = gate.colorSpace = THREE.SRGBColorSpace;
    this.photo = photo; this.gate = gate;
    this.surface.uniforms.uPhoto.value = photo; this.surface.uniforms.uGate.value = gate; this.render();
    this.raf = requestAnimationFrame(this.frame);
  }
  private sync() {
    const e = this.engine, u = this.surface.uniforms;
    u.uTransition.value = this.sequenceEnabled ? e?.transition ?? 0 : 0;
    u.uRemnant.value = this.sequenceEnabled ? e?.remnant ?? 1 : 1;
    u.uComplexity.value = e?.complexity ?? 0;
    u.uOpen.value = e?.open ?? 0; u.uTime.value = e?.time ?? 0;
    u.uBass.value = e?.bass ?? 0; u.uTension.value = e?.tension ?? 0;
    u.uCurrent.value = e?.current ?? 0; u.uBrightness.value = e?.brightness ?? 0;
    this.grainMaterial.uniforms.uOpen.value = e?.open ?? 0;
    if (e) {
      this.waveData.set(e.wave.data); this.waveTexture.needsUpdate = true;
      this.edgeData.set(e.edge); this.edgeTexture.needsUpdate = true;
      (this.plateTexture.image.data as Uint8Array).set(e.plate.pixels); this.plateTexture.needsUpdate = true;
      (this.grainGeometry.attributes.position.array as Float32Array).set(e.positions); this.grainGeometry.attributes.position.needsUpdate = true;
      (this.grainGeometry.attributes.aSize.array as Float32Array).set(e.sizes); this.grainGeometry.attributes.aSize.needsUpdate = true;
      (this.grainGeometry.attributes.aAlpha.array as Float32Array).set(e.alphas); this.grainGeometry.attributes.aAlpha.needsUpdate = true;
    }
  }
  private step() {
    const e = this.engine!;
    e.step(this.audioForces ? this.settings.audioInfluence : 0, this.pointer.z ? { x: this.pointer.x, y: this.pointer.y, force: this.pointer.z } : null);
    this.sync();
    const u = this.flow.uniforms;
    u.uPrevious.value = this.targets[this.read].texture; u.uTime.value = e.time;
    u.uKick.value = e.kick; u.uBass.value = e.bass; u.uCurrent.value = e.current;
    this.renderer.setRenderTarget(this.targets[1 - this.read]); this.renderer.render(this.flowScene, this.camera);
    this.read = 1 - this.read; this.renderer.setRenderTarget(null);
  }
  private render() {
    this.surface.uniforms.uFlow.value = this.targets[this.read].texture;
    this.renderer.render(this.scene, this.camera); this.draws++;
  }
  private frame = () => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.frame);
    this.source?.sample(); // Keep the existing live meters and analyzer connected.
    const a = this.audio, e = this.engine;
    if (!a || !e || a.seeking || this.paused || this.stopped) return;
    if (a.ended) { this.stopped = true; this.onStop(); return; }
    if (a.paused) return;
    const target = Math.min(a.currentTime, this.end) - this.start;
    // This short study has no seek UI. An external seek resets to its blank opening.
    if (target < e.time - .1 || target > e.time + 1) { this.restart(); return; }
    let steps = 0;
    while (e.time + BEACH_STEP <= target + 1e-5 && steps++ < 60) this.step();
    if (steps) this.render();
    if (a.currentTime >= this.end || a.ended) { a.pause(); this.stopped = true; this.onStop(); }
  };
  dispose() {
    this.disposed = true; cancelAnimationFrame(this.raf); this.observer.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.pointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.pointerLeave);
    this.targets.forEach(t => t.dispose()); this.edgeTexture.dispose(); this.plateTexture.dispose(); this.photo?.dispose(); this.gate?.dispose(); this.waveTexture.dispose();
    this.folds.forEach(m => m.dispose()); this.foldGeometry.dispose(); this.plane.dispose(); this.grainGeometry.dispose(); this.surface.dispose(); this.flow.dispose(); this.grainMaterial.dispose();
    this.renderer.dispose(); this.renderer.domElement.remove();
  }
}
