import type { AudioAnalysis } from './analysis';
import { interpolateCurve } from './analysis';
import { PhysicalPlateField } from './physicalPlateModel';
import { rememberedPeaks, signatureFromAnalysis } from './songSignature';

export type PaintingInput = { x: number; y: number; strength: number };
// Separate extension point; no lyrical meaning is inferred from spectral data.
export type PaintingContext = { mood?: string; source?: string };
export const PAINT_STEP = 1 / 30;
export const PAINT_FIELD_SIZE = 48;
export type SheetPose = { sway: number; bend: number; spread: number; lift: number; charge: number };
export type InkState = {
  time: number; growth: number; energy: number; brightness: number;
  pulse: number; impact: number; turn: number; fold: number; drift: number;
  relations: [number, number, number]; gesture: [number, number, number];
  printVoice: number; voices: SheetPose[]; detail: number; deposition: number; erosion: number;
  center: [number, number]; architecture: [number, number, number]; pointer: [number, number, number]; field: Uint8Array;
};
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const follow = (a: number, b: number, tau: number) => a + (b - a) * (1 - Math.exp(-PAINT_STEP / tau));

/** Sound-driven art direction, independent of palette and renderer. No random track seed.
 * Fixed steps + recorded states allow exact geometric replay for export.
 */
export class PaintingEngine {
  readonly duration: number;
  readonly layers: InkState[] = [];
  readonly plate = new PhysicalPlateField(PAINT_FIELD_SIZE);
  time = 0;
  settled = false;
  state: InkState = { time: 0, growth: 0, energy: 0, brightness: 0,
    pulse: 0, impact: 0, turn: -.55, fold: 0, drift: 0,
    relations: [.45,.35,.4], gesture: [0,0,0], printVoice: 0, voices: Array.from({length:4},()=>({sway:0,bend:0,spread:0,lift:0,charge:0})), detail: .5, deposition: .22, erosion: 0,
    center: [.46, .51], architecture: [.5,.5,.5], pointer: [-1, -1, 0], field: new Uint8Array(PAINT_FIELD_SIZE ** 2 * 4) };
  private velocities = Array.from({length:4},()=>({sway:0,bend:0,spread:0,lift:0,charge:0}));
  private slowEnergy = 0;
  private slowBrightness = 0;
  private previousOnset = 0;
  private beatCursor = 0;
  private downbeatCursor = 0;
  private lastDeposit = 0;
  private activity = 0;
  private settlingTime = 0;
  private pitchMemory = 0;
  private longPitch = 0;
  private bassBalance = .5;
  private density = 0;
  private lastGesture = -10;
  private direction = 0;
  private novelty = 0;
  private course = -.55;
  private travel: [number,number] = [0,0];
  constructor(readonly analysis: AudioAnalysis) {
    this.duration = analysis.audio.durationSeconds;
  }
  snapshot(): InkState { return { ...this.state, voices: this.state.voices.map(v=>({...v})), center: [...this.state.center], architecture: [...this.state.architecture], relations: [...this.state.relations], gesture: [...this.state.gesture], pointer: [...this.state.pointer], field: this.state.field.slice() }; }
  step(input: PaintingInput | null = null, influence = 1.5, settling = false) {
    if (this.settled) return;
    const dt = PAINT_STEP;
    if (settling) {
      this.settlingTime += dt;
      this.state.pulse *= Math.exp(-dt * 4);
      this.state.impact *= Math.exp(-dt * 3);
      this.state.pointer[2] *= Math.exp(-dt * 4);
      // Elastic response settles in place; preserve the final arrangement.
      for(let i=0;i<4;i++)for(const key of ['sway','bend','spread','lift','charge'] as const){
        this.velocities[i][key]*=Math.exp(-dt*5);
        this.state.voices[i][key]+=this.velocities[i][key]*dt;
      }
      if (this.settlingTime >= 2.8) {
        this.state.pulse = this.state.impact = this.state.pointer[2] = 0;
        this.state.erosion = 0;
        this.layers.push(this.snapshot()); this.settled = true;
      }
      return;
    }
    this.time += dt;
    const t = Math.min(this.time, this.duration), f = this.analysis.features;
    const energy = interpolateCurve(f.times, f.rms, t);
    const bright = interpolateCurve(f.times, f.brightness, t);
    const onset = interpolateCurve(f.times, f.onsetStrength, t);
    let beat = false, downbeat = false;
    while ((this.analysis.beats[this.beatCursor] ?? Infinity) <= t) { this.beatCursor++; beat = true; }
    while ((this.analysis.downbeats[this.downbeatCursor] ?? Infinity) <= t) { this.downbeatCursor++; downbeat = true; }
    const attack = Math.max(0, onset - this.previousOnset);
    this.previousOnset = onset;
    const active = energy > .012 || onset > .045;
    const strength = clamp(influence, 0, 2);
    if (!active) {
      // A fade-out is not a new compositional instruction. Preserve the last
      // established structure; only the immediate vibration settles.
      this.state.time=t;
      this.state.energy=follow(this.state.energy,0,.3);
      this.state.pulse*=Math.exp(-dt*6);
      this.state.impact*=Math.exp(-dt*3.4);
      this.state.pointer[2]*=Math.exp(-dt*5);
      this.state.erosion=0;
      return;
    }
    this.slowEnergy = follow(this.slowEnergy, energy, 3.5);
    this.slowBrightness = follow(this.slowBrightness, bright, 5);
    const peaks = rememberedPeaks(signatureFromAnalysis(this.analysis), t);
    this.plate.step(peaks, dt, 1);
    const weight = peaks.reduce((sum, p) => sum + p.energy, 0);
    const pitch = weight > .01 ? peaks.reduce((sum, p) => sum + Math.log2(p.hz / 90) * p.energy, 0) / weight : bright * 3;
    this.pitchMemory = follow(this.pitchMemory, pitch, .6);
    this.longPitch = follow(this.longPitch, pitch, 12);
    const bass = weight > .01 ? peaks.reduce((sum,p)=>sum+(p.hz<260?p.energy:0),0)/weight : 1-bright;
    this.bassBalance = follow(this.bassBalance,bass,2.5);
    this.density = follow(this.density,onset,4);
    const contrast = clamp(Math.abs(this.pitchMemory-this.longPitch)*.6 + Math.abs(energy-this.slowEnergy)*1.4 + Math.abs(bright-this.slowBrightness)*1.8);
    this.novelty = follow(this.novelty,contrast,1.2);
    // Reorient only on a sustained contrast, aligned to an audible accent when
    // available. No bar-count schedule, preset cycling or track-specific layout.
    if(active && this.novelty>.19 && t-this.lastGesture>8 && (downbeat||attack>.12)){
      this.direction = clamp((this.pitchMemory-this.longPitch)*1.5 + (bright-this.slowBrightness)*3,-1,1);
      // A new gesture continues from the previous one. Signed spectral change
      // bends its course; it does not pick a new random layout or reset a pose.
      this.course = clamp(this.course + this.direction*.42,-1.5,1.5);
      this.travel = [clamp(this.travel[0]+Math.cos(this.course)*this.direction*.035,-.09,.09),
        clamp(this.travel[1]+Math.sin(this.course)*this.direction*.045,-.09,.09)];
      this.lastGesture=t;
    }
    this.activity += active ? dt * (.35 + energy * .65) : 0;
    const s = this.state;
    s.time = t;
    s.energy = follow(s.energy, energy, energy > s.energy ? .07 : .3);
    s.brightness = follow(s.brightness, bright, .18);
    s.pulse = Math.max(s.pulse * Math.exp(-dt * 6), active && beat ? .55 * strength : 0);
    s.impact = Math.max(s.impact * Math.exp(-dt * 3.4), active ? clamp(attack * 3.2 + (downbeat ? .32 : 0)) * strength : 0);
    // Cumulative activity grows the material; a silent passage cannot reveal paint.
    // Growth introduces material, then stops increasing its size. Later music
    // redistributes reach and balance instead of inflating one central disk.
    s.growth = clamp(this.activity / Math.min(9,this.duration*.10));
    s.fold = follow(s.fold, this.pitchMemory * .8 + bright * 1.4, .45);
    // Musical changes accumulate orientation and spatial bias; no timer-selected presets.
    s.turn = follow(s.turn,this.course,5);
    s.drift = follow(s.drift,(energy-this.slowEnergy)*1.5+(bright-this.slowBrightness)*2,3);
    s.center = [follow(s.center[0],.47+this.travel[0],5),follow(s.center[1],.51+this.travel[1],5)];
    s.architecture = [this.bassBalance,this.slowEnergy,this.density];
    // Openings widen during spectral/dynamic contrasts and lean passages;
    // sustained bass brings the forms toward one another without filling all gaps.
    s.relations = [follow(s.relations[0],clamp(.25+(1-this.bassBalance)*.55+this.novelty*.35),3),
      follow(s.relations[1],clamp(.25+this.novelty*.7+(1-this.slowEnergy)*.3),4),
      follow(s.relations[2],clamp(.2+this.bassBalance*.65),2)];
    s.gesture = [follow(s.gesture[0],this.direction,3),
      follow(s.gesture[1],clamp((this.longPitch-1.2)*1.3),4),
      follow(s.gesture[2],clamp(this.novelty*2.5),3)];
    s.detail = follow(s.detail,clamp(bright*.6+this.density*.8),2);
    // Budget is proportional to track duration: about 40–55 selective prints over
    // a full track, with selective edge erosion only during musical contrasts.
    s.deposition = .72;
    // An ensemble of damped gesture responses. A beat injects velocity rather
    // than simply scaling the whole picture; sustained tones set the held pose.
    const bandEdges=[260,700,1400,Infinity];
    const bandEnergy=[0,0,0,0];
    for(const peak of peaks){const j=bandEdges.findIndex(edge=>peak.hz<edge);bandEnergy[j]+=peak.energy;}
    const total=Math.max(.1,bandEnergy.reduce((a,b)=>a+b,0));
    const beatTime=this.analysis.beats[Math.max(0,this.beatCursor-1)]??0;
    const nextBeat=this.analysis.beats[this.beatCursor]??beatTime+.5;
    const phase=clamp((t-beatTime)/Math.max(.15,nextBeat-beatTime));
    for(let i=0;i<4;i++){
      const voice=s.voices[i],velocity=this.velocities[i];
      const weight=peaks.length?clamp(bandEnergy[i]/total*2.3):[1-bright,.5,bright,onset][i];
      const sign=i%2===0?1:-1;
      const target={
        sway: sign*((this.longPitch-1.8)*.32+this.direction*.22)+(Math.sin(phase*Math.PI*2+i*.9)*.12*energy),
        bend: (weight-.4)*.9 + (energy-this.slowEnergy)*.75,
        spread: clamp(this.novelty*.5+Math.max(0,energy-this.slowEnergy)*1.4),
        lift: (bright-.5)*.28*sign+weight*.13,
        charge: weight,
      };
      if(beat)velocity.bend+=sign*strength*(.7+weight*1.6);
      if(attack>.04)velocity.sway+=sign*attack*strength*3;
      if(downbeat)velocity.spread+=strength*.6;
      for(const key of ['sway','bend','spread','lift','charge'] as const){
        const stiffness=key==='charge'?10:key==='bend'?32:12;
        const damping=key==='bend'?7:6;
        velocity[key]+=(stiffness*(target[key]-voice[key])-damping*velocity[key])*dt;
        velocity[key]=clamp(velocity[key],-3,3);
        voice[key]=clamp(voice[key]+velocity[key]*dt,key==='charge'?0:-1.3,1.3);
      }
    }
    s.printVoice=this.velocities.reduce((best,v,i)=>Math.abs(v.bend)+Math.abs(v.sway)>Math.abs(this.velocities[best].bend)+Math.abs(this.velocities[best].sway)?i:best,0);
    s.erosion = .12+this.novelty*.25;
    s.pointer = input ? [input.x, 1 - input.y, clamp(input.strength) * .7] : [s.pointer[0], s.pointer[1], s.pointer[2] * Math.exp(-dt * 5)];
    s.field = this.plate.pixels;
    const interval = Math.max(1.8,this.duration/48);
    if (active && s.growth > .002 && (t-this.lastDeposit>=interval*1.3 || ((downbeat||attack>.12)&&t-this.lastDeposit>=interval))) {
      this.layers.push(this.snapshot()); this.lastDeposit = t;
    }
  }
}
