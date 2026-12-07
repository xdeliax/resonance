import * as THREE from 'three';
import type { CoverVisualProfile } from './coverProfile';
import { chooseMaterialPalette } from './materialPalette';
import { PAINT_FIELD_SIZE, type InkState } from './paintingScore';

const noise = /* glsl */ `
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),mix(hash(i+vec2(0.,1.)),hash(i+1.),f.x),f.y);}
`;
const sheetVertex = /* glsl */ `
uniform float uGrowth,uEnergy,uPulse,uImpact,uFold,uDrift,uTurn,uVoice,uDetail;
uniform vec3 uRelations,uGesture,uPointer,uArchitecture;
uniform vec2 uCenter;
uniform vec4 uPose;
uniform float uCharge;
uniform sampler2D uField;
varying vec2 vUv;
varying vec3 vPosition;
${noise}
void main(){
 vUv=uv;
 float i=uVoice;
 float a=uv.x*2.-1., b=uv.y*2.-1.;
 float opening=smoothstep(i*.07,i*.07+.32,uGrowth);
 float bass=uArchitecture.x, bright=uDetail;
 float lengthScale=(.63+.35*uCharge+.12*uGesture.y)*(i<.5?1.0:.80);
 float width=(.19+.17*bass+.065*uCharge)*(i<.5?1.0:.68);
 // Each voice is a broad folded sheet. It has an actual depth coordinate,
 // not concentric contours applied to one circular distance field.
 float bow=(.16+uPose.y*.14)*sin(a*2.1+uFold*.35+i*1.8)+uDrift*.065;
 float kink=sin(a*3.8+i*1.7+uFold*.5)*(.12+.12*uImpact);
 float twist=a*(2.2+bright*.8)+i*1.9+uGesture.x*.8+uPose.y*.9;
 float edge=pow(max(0.,1.-a*a),.35)*(.80+.20*sin(a*4.1+i));
 float flutter=sin(a*12.+b*5.+uFold*1.8+i)*(.018+.025*uImpact);
 float field=texture2D(uField,uv).r-.45;
 vec3 p=vec3(a*lengthScale,
   bow+b*width*edge*cos(twist)+kink,
   .16*sin(a*2.6+i)+b*width*edge*sin(twist)+flutter+field*.035);
 // Two independent traveling folds visibly recoil on attacks.
 p.y+=sin(a*5.5+uFold+i)*(.025+uPulse*.055)*edge;
 p.z+=cos(b*5.+a*4.+uFold)*(.08+.06*uImpact)*edge;
 p.y+=sin(b*4.+a*5.+i)*.035*edge;
 p.z+=sin(b*14.+a*7.)*.008*edge;
 p*=opening;
 float angle=uTurn*.65 + (i-1.5)*.62 + uPose.x*.8+(uCharge-.35)*.7;
 mat2 r=mat2(cos(angle),sin(angle),-sin(angle),cos(angle));
 p.xy=r*p.xy;
 vec2 offset=i<.5?vec2(-.10,.14):i<1.5?vec2(.22,-.02):i<2.5?vec2(-.26,-.27):vec2(.03,.32);
 offset+=normalize(offset+vec2(.001))*(uPose.z*.20);
 offset+=vec2(uPose.x*.08,uPose.w);
 p.xy+=offset*opening+(uCenter-.5)*.7;
 p.z+=i*.055+uPose.w*.4;
 vec2 d=p.xy-(uPointer.xy*2.-1.);
 p.xy+=d*exp(-dot(d,d)/.08)*uPointer.z*.25;
 vPosition=p;
 gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
}
`;
const sheetFragment=/* glsl */ `
precision highp float;
varying vec2 vUv;
varying vec3 vPosition;
uniform vec3 uBase,uAccent,uLight,uDark;
uniform float uGrowth,uVoice,uDetail,uEnergy,uPrinting;
${noise}
void main(){
 float opening=smoothstep(uVoice*.07,uVoice*.07+.32,uGrowth);
 if(opening<.002)discard;
 vec3 n=normalize(cross(dFdx(vPosition),dFdy(vPosition)));
 if(!gl_FrontFacing)n=-n;
 float lighting=.48+.52*max(0.,dot(n,normalize(vec3(-.5,.7,1.4))));
 float fiber=noise(vUv*vec2(530.,220.));
 float fine=noise(vUv*vec2(2100.,700.));
 float wash=noise(vUv*4.+uVoice*6.);
 float grain=mix(fiber,fine,.55);
 float seam=sin(vUv.x*8.+noise(vUv*3.)*2.+uVoice);
 float accent=smoothstep(.45,.52,seam+vUv.y*.7);
 vec3 pigment=mix(uBase,uAccent,accent*.88);
 // Dry, ink-like grain and wide pigment passages, rather than rainbow stripes.
 pigment=mix(pigment,uLight,smoothstep(.67,.77,wash)*.42);
 float border=min(vUv.y,1.-vUv.y);
 float line=1.-smoothstep(.006,.011,abs(border-.025));
 pigment=mix(pigment,uDark,line*.55);
 float stria=pow(.5+.5*sin(vUv.y*150.+sin(vUv.x*11.)*7.),18.);
 float granulation=noise(vUv*vec2(980.,640.));
 pigment*=mix(lighting,.86,uPrinting)*(.72+.28*grain);
 pigment=mix(pigment,uDark,smoothstep(.66,.83,granulation)*.26);
 pigment=mix(pigment,uLight,stria*.11*uDetail);
 gl_FragColor=vec4(pigment,1.);
}
`;
const quadVertex='varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}';
const composite=/* glsl */ `
precision highp float;
varying vec2 vUv;
uniform sampler2D uHistory,uActive;
uniform vec3 uGround;
uniform float uDisplay,uDeposit,uClear,uErosion;
${noise}
void main(){
 if(uClear>.5){gl_FragColor=vec4(uGround,0.);return;}
 vec4 h=texture2D(uHistory,vUv),a=texture2D(uActive,vUv);
 // Historical prints remain flatter and quieter than the moving material.
 // On a musical transition, a broad clearance opens breathing room again.
 float reserve=smoothstep(.42,.65,noise(vUv*5.2));
 float clearing=uDisplay>.5?0.:uErosion*(1.-reserve)*.6;
 vec3 history=mix(h.rgb,uGround,clearing);
 float alpha=a.a*(uDisplay>.5?1.:uDeposit);
 vec3 color=mix(history,a.rgb,alpha);
 gl_FragColor=vec4(color,uDisplay>.5?1.:max(h.a*(1.-clearing),alpha));
 if(uDisplay>.5){
  #include <colorspace_fragment>
 }
}
`;

/** Folded pigment sheets on a shallow 3D stage, with printed gesture history.
 * This is an authored material model, not a calibrated cloth/fluid simulation.
 * All geometry is rerendered at export resolution from recorded musical states.
 */
export class PaintingSurface {
 readonly renderer: THREE.WebGLRenderer;
 private targets: [THREE.WebGLRenderTarget,THREE.WebGLRenderTarget];
 private active: THREE.WebGLRenderTarget;
 private scene=new THREE.Scene();
 private camera=new THREE.OrthographicCamera(-1.4,1.4,1.4,-1.4,.1,10);
 private sheets: THREE.ShaderMaterial[]=[];
 private sheetGeometry=new THREE.PlaneGeometry(2,2,144,48);
 private quadGeometry=new THREE.PlaneGeometry(2,2);
 private quadScene=new THREE.Scene();
 private quadCamera=new THREE.Camera();
 private composite: THREE.ShaderMaterial;
 private field: THREE.DataTexture;
 private disposed=false;
 private growth=0;
 constructor(profile:CoverVisualProfile,readonly size=1024){
  this.renderer=new THREE.WebGLRenderer({antialias:false,alpha:false,preserveDrawingBuffer:true});
  this.renderer.setPixelRatio(1);this.renderer.setSize(size,size,false);
  this.renderer.outputColorSpace=THREE.SRGBColorSpace;
  this.camera.position.set(0,0,4);this.camera.lookAt(0,0,0);
  const p=chooseMaterialPalette(profile);
  const ground=new THREE.Color(p.ground);
  const palette=[p.secondary,p.primary,p.accent,p.light,p.shadow].map(c=>new THREE.Color(c));
  const levels=[ground,...palette].map(c=>c.r*.2126+c.g*.7152+c.b*.0722);
  if(Math.max(...levels)-Math.min(...levels)<.025)ground.set(levels[0]<.4?'#e5e3dc':'#171717');
  this.field=new THREE.DataTexture(new Uint8Array(PAINT_FIELD_SIZE**2*4),PAINT_FIELD_SIZE,PAINT_FIELD_SIZE);
  this.field.minFilter=this.field.magFilter=THREE.LinearFilter;this.field.needsUpdate=true;
  for(let i=0;i<4;i++){
   const material=new THREE.ShaderMaterial({vertexShader:sheetVertex,fragmentShader:sheetFragment,side:THREE.DoubleSide,
    uniforms:{uPrinting:{value:0},uVoice:{value:i},uPose:{value:new THREE.Vector4()},uCharge:{value:0},uBase:{value:palette[i]},uAccent:{value:palette[(i+2)%5]},uLight:{value:palette[3]},uDark:{value:ground},
     uField:{value:this.field},uGrowth:{value:0},uEnergy:{value:0},uPulse:{value:0},uImpact:{value:0},uFold:{value:0},uDrift:{value:0},uTurn:{value:0},uDetail:{value:0},
     uRelations:{value:new THREE.Vector3()},uGesture:{value:new THREE.Vector3()},uPointer:{value:new THREE.Vector3(-1,-1,0)},uCenter:{value:new THREE.Vector2(.5,.5)},uArchitecture:{value:new THREE.Vector3()}}});
   this.sheets.push(material);const mesh=new THREE.Mesh(this.sheetGeometry,material);mesh.frustumCulled=false;this.scene.add(mesh);
  }
  this.targets=[this.target(),this.target()];this.active=this.target(true);
  this.composite=new THREE.ShaderMaterial({vertexShader:quadVertex,fragmentShader:composite,depthTest:false,depthWrite:false,
   uniforms:{uHistory:{value:this.targets[0].texture},uActive:{value:this.active.texture},uGround:{value:ground},uDisplay:{value:0},uDeposit:{value:.2},uClear:{value:0},uErosion:{value:0}}});
  this.quadScene.add(new THREE.Mesh(this.quadGeometry,this.composite));this.reset();
 }
 private target(depth=false){return new THREE.WebGLRenderTarget(this.size,this.size,{depthBuffer:depth,stencilBuffer:false,minFilter:THREE.LinearFilter,magFilter:THREE.LinearFilter});}
 reset(){
  this.growth=0;this.renderer.setClearColor(0,0);this.renderer.setRenderTarget(this.active);this.renderer.clear();
  const u=this.composite.uniforms;u.uHistory.value=this.field;u.uClear.value=1;u.uDisplay.value=0;
  for(const t of this.targets){this.renderer.setRenderTarget(t);this.renderer.render(this.quadScene,this.quadCamera);}
  u.uClear.value=0;this.renderer.setRenderTarget(null);this.draw(null);
 }
 private state(s:InkState){
  this.growth=s.growth;
  for(const [i,m] of this.sheets.entries()){const u=m.uniforms;
   const pose=s.voices[i];u.uPose.value.set(pose.sway,pose.bend,pose.spread,pose.lift);u.uCharge.value=pose.charge;
   u.uGrowth.value=s.growth;u.uEnergy.value=s.energy;u.uPulse.value=s.pulse;u.uImpact.value=s.impact;
   u.uFold.value=s.fold;u.uDrift.value=s.drift;u.uTurn.value=s.turn;u.uDetail.value=s.detail;
   u.uRelations.value.set(...s.relations);u.uGesture.value.set(...s.gesture);u.uPointer.value.set(...s.pointer);u.uCenter.value.set(...s.center);u.uArchitecture.value.set(...s.architecture);
  }
  (this.field.image.data as Uint8Array).set(s.field);this.field.needsUpdate=true;
 }
 private renderActive(printVoice=-1){
  this.renderer.setRenderTarget(this.active);this.renderer.setClearColor(0,0);this.renderer.clear();
  for(const [i,m] of this.sheets.entries()){
   this.scene.children[i].visible=printVoice<0||i===printVoice;
   m.uniforms.uPrinting.value=printVoice<0?0:1;
  }
  if(this.growth>0)this.renderer.render(this.scene,this.camera);
 }
 deposit(s:InkState){
  this.state(s);this.renderActive(s.printVoice);const u=this.composite.uniforms;
  u.uDisplay.value=0;u.uDeposit.value=s.deposition;u.uErosion.value=s.erosion;
  u.uHistory.value=this.targets[0].texture;
  this.renderer.setRenderTarget(this.targets[1]);this.renderer.render(this.quadScene,this.quadCamera);this.targets.reverse();this.renderer.setRenderTarget(null);
 }
 draw(s:InkState|null){
  if(s)this.state(s);this.renderActive();const u=this.composite.uniforms;
  u.uDisplay.value=1;u.uHistory.value=this.targets[0].texture;this.renderer.setRenderTarget(null);this.renderer.render(this.quadScene,this.quadCamera);
 }
 async png(){return new Promise<Blob>((resolve,reject)=>this.renderer.domElement.toBlob(b=>b?resolve(b):reject(new Error('PNG export failed.')),'image/png'));}
 dispose(){if(this.disposed)return;this.disposed=true;this.targets.forEach(t=>t.dispose());this.active.dispose();this.sheets.forEach(m=>m.dispose());this.composite.dispose();this.sheetGeometry.dispose();this.quadGeometry.dispose();this.field.dispose();this.renderer.dispose();this.renderer.domElement.remove();}
}
