import type { AudioAnalysis } from './analysis';
import type { AudioFeatures } from './audio';
import type { ArtworkSettings } from './artwork';
import type { CoverVisualProfile } from './coverProfile';
import { PaintingEngine, PAINT_STEP, type PaintingInput } from './paintingScore';
import { PaintingSurface } from './paintingSurface';
export { PaintingEngine } from './paintingScore';
export type { PaintingInput, PaintingContext } from './paintingScore';

type Source = { sample(): AudioFeatures; readonly isPlaying?: boolean };
export class PaintingArtwork {
  readonly surface: PaintingSurface;
  private engine?: PaintingEngine;
  private analysis: AudioAnalysis | null = null;
  private source?: Source;
  private audio?: HTMLAudioElement;
  private raf = 0;
  private paused = false;
  private disposed = false;
  private deposited = 0;
  private finishStart = 0;
  private ready = false;
  private settledAt = 0;
  private previous = 0;
  private settleCredit = 0;
  private input: PaintingInput | null = null;
  private status: (ready: boolean) => void = () => {};
  private stopAudio: () => void = () => {};
  private settings: ArtworkSettings;
  private exporting = false;
  private draws = 0;
  constructor(host: HTMLElement, private profile: CoverVisualProfile, settings: ArtworkSettings) {
    this.settings = settings;
    this.surface = new PaintingSurface(profile);
    const canvas = this.surface.renderer.domElement;
    canvas.style.cssText = 'width:100%;height:100%;display:block;object-fit:contain';
    canvas.setAttribute('aria-label', 'Sound-driven ink painting');
    host.appendChild(canvas);
    canvas.addEventListener('pointermove', this.pointer);
    canvas.addEventListener('pointerleave', this.leave);
  }
  private pointer = (event: PointerEvent) => {
    const r = this.surface.renderer.domElement.getBoundingClientRect();
    this.input = { x: (event.clientX-r.left)/r.width, y: (event.clientY-r.top)/r.height, strength: 1 };
  };
  private leave = () => { this.input = null; };
  bindPlayback(audio: HTMLAudioElement, status: (ready: boolean) => void, stop: () => void) {
    this.audio=audio; this.status=status; this.stopAudio=stop;
  }
  setAudioSource(source?: Source) { this.source=source; }
  setSettings(settings: ArtworkSettings) { this.settings=settings; }
  setPaused(paused: boolean) { this.paused=paused; }
  setAnalysis(analysis: AudioAnalysis|null) {
    if(analysis===this.analysis)return;
    this.analysis=analysis;this.restart();
  }
  restart() {
    this.engine=this.analysis?new PaintingEngine(this.analysis):undefined;
    this.deposited=0;this.finishStart=0;this.ready=false;this.settleCredit=0;this.settledAt=0;this.draws=0;
    this.input=null;this.status(false);this.surface.reset();
    if(this.audio)this.audio.currentTime=0;
  }
  get finished(){return this.finishStart>0;}
  getDiagnostics(){return {time:this.engine?.time??0,layers:this.engine?.layers.length??0,draws:this.draws,settled:this.engine?.settled??false,ready:this.ready};}
  async load(){this.raf=requestAnimationFrame(this.frame);}
  private frame=(now:number)=>{
    if(this.disposed)return;
    this.raf=requestAnimationFrame(this.frame);
    const dt=Math.min(.1,(now-(this.previous||now))/1000);this.previous=now;
    this.source?.sample();
    const engine=this.engine,audio=this.audio;
    if(!engine||!audio||this.paused)return;
    let changed=false;
    if(!this.finishStart&&!audio.paused){
      // Seeking is intentionally unavailable until history reconstruction is implemented.
      if(audio.currentTime<engine.time-.15||audio.currentTime>engine.time+1.5){this.restart();return;}
      const target=Math.min(audio.currentTime,engine.duration);
      let steps=0;
      while(engine.time+PAINT_STEP<=target+1e-6&&steps++<45){engine.step(this.input,this.settings.audioInfluence);changed=true;}
    }
    if(!this.finishStart&&audio.ended&&engine.time>0){
      // The ended event can arrive between draws. Consume the remaining score
      // steps so the final painting does not depend on that frame boundary.
      while(engine.time+PAINT_STEP<=engine.duration+1e-6)engine.step(this.input,this.settings.audioInfluence);
      this.stopAudio();this.finishStart=now;
    }
    if(this.finishStart&&!this.ready){
      this.settleCredit+=dt;
      while(this.settleCredit>=PAINT_STEP&&!engine.settled){engine.step(null,this.settings.audioInfluence,true);this.settleCredit-=PAINT_STEP;changed=true;}
      if(engine.settled&&!this.settledAt)this.settledAt=now;
      if(this.settledAt&&now-this.settledAt>2500){this.ready=true;this.status(true);}
    }
    while(this.deposited<engine.layers.length)this.surface.deposit(engine.layers[this.deposited++]);
    if(changed){this.surface.draw(engine.state);this.draws++;}
  };
  async exportPng(title:string,artist:string){
    if(!this.ready||!this.engine||this.exporting)return;
    this.exporting=true;
    let output:PaintingSurface|undefined;
    try{
      // Re-render field geometry, grain and every historical layer at 2048²;
      // this never scales the display bitmap. Yield between passes for responsive UI.
      output=new PaintingSurface(this.profile,2048);
      const layers=this.engine.layers.slice(),last=this.engine.snapshot();
      for(let i=0;i<layers.length;i++){
        if(this.disposed)throw new Error('Export cancelled because the artwork was closed.');
        output.deposit(layers[i]);
        if(i%3===0)await new Promise<void>(resolve=>requestAnimationFrame(()=>resolve()));
      }
      output.draw(last);
      const blob=await output.png();
      const url=URL.createObjectURL(blob),link=document.createElement('a');
      link.download=`${artist} - ${title} - Resonance.png`.replace(/[<>:"/\\|?*]/g,'_');
      link.href=url;link.click();setTimeout(()=>URL.revokeObjectURL(url),10000);
    }finally{output?.dispose();this.exporting=false;}
  }
  dispose(){
    this.disposed=true;cancelAnimationFrame(this.raf);
    const canvas=this.surface.renderer.domElement;
    canvas.removeEventListener('pointermove',this.pointer);canvas.removeEventListener('pointerleave',this.leave);
    this.surface.dispose();
  }
}
