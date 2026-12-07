/** Parametric pigment sheets. Their displacement samples the same travelling
 * wave as the aperture and grains; the folds themselves are art-directed. */
export const foldVertex = /* glsl */ `
uniform sampler2D uWave,uFlow;
uniform float uOpen,uComplexity,uTransition,uCurrent,uBrightness,uLayer;
varying vec2 vMaterial;
varying vec3 vSurface;
varying float vAcross,vVisible;
void main(){
 float s=uv.x,b=uv.y*2.-1.;
 float development=smoothstep(.18,.95,uOpen);
 float reach=mix(.36,1.,development)*(.82+.18*uTransition);
 float t=s*reach;
 // Sheets share their root at the beach's seam and separate into a broad fold,
 // a turquoise underside and a narrow cream stream.
 float layer=uLayer;
 vec2 p=vec2(.43+.83*t,.17+.95*t);
 p.x+=.055*sin(t*6.8+.3)*(1.+uComplexity*.5);
 p.y+=.10*sin(t*5.7+uCurrent*.7);
 // During the handover the flowing bank curls into a vertical left edge,
 // freeing the gate and palm for their own quiet photographic moment.
 vec2 gatePath=vec2(.36+.065*sin((-.06+1.16*s)*6.8+.4),-.06+1.16*s);
 p=mix(p,gatePath,uTransition);
 p+=vec2(-.025,.015)*layer;
 float breadth=(.035+.15*pow(sin(t*3.14159),2.))*(1.+.45*uComplexity);
 breadth*=mix(smoothstep(0.,.06,s),1.,uTransition)*mix(1.,.60,uTransition);
 breadth*=layer<.5?1.:(layer<1.5?1.15:.10);
 float twist=sin(t*7.2+.2+uCurrent)*.85;
 vec2 normal=normalize(mix(vec2(-.90,.78),vec2(-1.,.15),uTransition));
 p+=normal*b*breadth*cos(twist);
 vec4 wave=texture2D(uWave,clamp(p,.001,.999));
 vec4 flow=texture2D(uFlow,clamp(p,.001,.999));
 // Envelope displacement travels through the sheet; distant vertices respond
 // later than nearby vertices. No whole-image scale or photo UV deformation.
 p+=vec2(wave.g-wave.b*.35,wave.b+wave.g*.35)*.012;
 p+=normal*wave.r*1.3+flow.zw*.20;
 // Reserve the figure's photographic centre even at the strongest impulse.
 vec2 subject=p-vec2(.318,.350);
 float distanceToSubject=length(subject);
 p+=normalize(subject+vec2(.00001))*max(0.,.115-distanceToSubject)*(1.-uTransition);
 float z=.07-.018*layer+b*breadth*sin(twist)*.7;
 z+=.016*cos(b*3.14159)+wave.r*.65;
 z+=sin(s*40.+b*3.)*.002*uBrightness*(.35+.65*b*b);
 vSurface=vec3(p,z);vMaterial=uv;vAcross=b;
 vVisible=development;
 gl_Position=vec4(p*2.-1.,-(z+.34-.13*layer),1.);
}`;
export const foldFragment = /* glsl */ `
uniform vec3 uGold,uCream,uTurquoise;
uniform float uLayer;
varying vec2 vMaterial;
varying vec3 vSurface;
varying float vAcross,vVisible;
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
void main(){
 if(vVisible<.001)discard;
 float taper=1.;
 if(abs(vAcross)>taper)discard;
 vec3 normal=normalize(cross(dFdx(vSurface),dFdy(vSurface)));
 if(normal.z<0.)normal=-normal;
 float light=clamp(dot(normal,normalize(vec3(-.35,.55,1.))),0.,1.);
 float grain=hash(floor(vSurface.xy*2000.));
 float crease=exp(-pow((vAcross+.65)/.16,2.));
 vec3 pigment=uLayer<.5?uGold:(uLayer<1.5?uTurquoise:uCream);
 float shade=.72+.28*light-.14*crease;
 shade+=.07*(grain-.5)+.009*sin(vMaterial.y*140.+sin(vMaterial.x*80.)*3.);
 vec3 color=pigment*shade;
 float lip=smoothstep(.94,1.,abs(vAcross));
 color=mix(color,uCream,lip*.32);
 gl_FragColor=vec4(color,1.);
 #include <colorspace_fragment>
}`;
