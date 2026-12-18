// Matched by OrbitColour.pack and prepare in colour.js. Eleven uniform lanes.
struct OCParams {
  stops: array<vec4f,5>, options: vec4f, controls: vec4f,
  powers: vec4f, weights: vec4f, extra: vec4f, tint: vec4f,
}

fn ocSample(c:OCParams,v:f32,m:vec4f,gainFactor:f32)->vec4f {
  let measure=u32(c.options.x);
  let axis=u32(c.options.y);
  let base=mix(v,m.x,c.controls.z);
  let mass=mix(m.y,m.z,c.controls.z);
  let mean=m.y/v;
  var early=mean;
  if(m.x>0.0){early=m.z/m.x;}
  let deviation=sqrt(max(0.0,m.w/v-mean*mean));
  var potential=mean;
  if(base>0.0){potential=mass/base;}
  let spread=deviation/(1.0+mean+deviation);
  var d=base;
  switch measure {
    case 1u: {d=m.x;}
    case 2u: {d=max(0.0,v-m.x);}
    case 3u: {d=mass;}
    case 4u: {d=v*spread;}
    case 5u: {d=v*(1.0-spread);}
    case 6u: {d=m.w;}
    case 7u: {d=v/(1.0+mean);}
    case 8u: {d=mean;}
    case 9u: {d=sqrt(max(0.0,m.w/v));}
    case 10u: {d=deviation;}
    case 11u: {d=clamp(m.x/v,0.0,1.0);}
    case 12u: {
      let power=dot(c.powers,vec4f(log2(max(1e-30,base*gainFactor)),log2(1.0+potential),
                       log2(clamp(m.x/v,1.0/4096.0,1.0)),spread));
      d=select(0.0,exp2(clamp(power,-40.0,40.0)),base>0.0);
    }
    default: {}
  }
  if(measure<8u){d*=gainFactor;}
  let descriptors=clamp(vec4f(log2(1.0+d*4096.0)/48.0,log(1.0+potential)/8.31776617,
    log(1.0+96.0*m.x/v)/4.57471098,spread),vec4f(0.0),vec4f(1.0));
  let bias=clamp(0.5+0.5*(early-mean)/(1.0+mean+early),0.0,1.0);
  var coord=0.0;
  switch axis {
    case 0u: {coord=(48.0*descriptors.x-5.0)/12.0;}
    case 1u: {coord=(8.31776617*descriptors.y-1.0)/log(c.tint.w*0.75);}
    case 2u: {coord=(descriptors.z-0.12)*1.55;}
    case 3u: {coord=spread*2.5;}
    case 4u: {coord=0.5+2.4*(bias-0.42);}
    default: {coord=clamp(0.5+dot(c.weights,descriptors-vec4f(0.5))+c.extra.x*(bias-0.5),0.0,1.0);}
  }
  let typical=sqrt(2.0*c.tint.w);
  switch measure {
    case 1u,7u: {d*=typical;}
    case 3u: {d/=typical;}
    case 4u: {d*=3.0;}
    case 6u: {d/=2.0*c.tint.w;}
    case 8u,10u: {d*=0.25;}
    case 9u: {d*=0.2;}
    case 11u: {d*=48.0;}
    default: {}
  }
  return vec4f(d,coord,potential,spread);
}
fn ocShade(c:OCParams,z:vec2f,extras:vec4f,gainFactor:f32,gradient:f32)->vec3f{
  let web=c.extra.y>0.5;
  if(z.x<=0.0){return select(vec3f(0.0),c.stops[0].rgb,web);}
  let mode=u32(c.options.z);
  let classic=c.options.w>0.5;
  let contrast=c.controls.y;
  let gate=c.controls.w;
  let ageTint=c.extra.y==1.0&&c.options.y==1.0&&c.controls.z==0.0;
  let fast=ageTint&&c.options.x==0.0&&mode<2u&&gate<0.0;
  var lum=c.controls.x;
  var coord=0.0;
  var strength=z.x*gainFactor;
  if(!fast){
    let packed=ocSample(c,z.x,extras,gainFactor);
    strength=packed.x;
    coord=packed.y;
    if(mode==2u||mode==4u){lum*=1.0+contrast*clamp(gradient,-0.35,0.35)*min(1.0,strength/0.25);}
    if(mode>=3u){lum*=1.0+0.35*contrast*packed.w;}
    if(gate>=0.0){
      let octave=(log(1.0+packed.z)/8.31776617-gate)/0.18;
      lum*=0.22+0.78*exp(-0.5*octave*octave);
    }
  }
  if(ageTint){coord=clamp(3.6*(z.y/z.x-0.38),0.0,1.0);}
  let t=clamp(0.5+contrast*(coord-0.5),0.0,1.0);
  var rgb=vec3f(0.0);
  if(web){
    let f2=strength*strength;
    let lift=f2/(f2+1.8);
    let core=f2/(f2+15.0);
    let glow=f2/(f2+160.0);
    let color=mix(c.stops[2],c.stops[3],t);
    rgb=(c.stops[0]*(1.0-lift)+c.stops[1]*(lift-core)+color*(core-glow)+c.stops[4]*glow).rgb;
    if(classic){lum*=asinh(3.0*clamp(strength/6.0,0.0,1.0))/1.81844646;}
  }else{
    let x=clamp(strength/64.0,0.0,1.0);
    lum*=select(pow(log(1.0+60.0*x)/4.11087386,0.82),asinh(3.0*x)/1.81844646,classic);
    let pos=t*4.0;
    let k=min(3u,u32(pos));
    var table=c.stops;
    rgb=mix(table[k].rgb,table[k+1u].rgb,pos-f32(k));
  }
  let luma=vec3f(0.2126,0.7152,0.0722);
  let neutral=vec3f(dot(rgb,luma));
  if(mode==0u){rgb=select(vec3f(1.0),neutral,web);}
  else if(contrast<1.0){rgb=mix(neutral,rgb,contrast);}
  let peak=max(rgb.x,max(rgb.y,rgb.z));
  let result=rgb*c.extra.z+vec3f(dot(rgb,luma)*c.extra.w)+peak*c.tint.xyz;
  return clamp(lum*result,vec3f(0.0),vec3f(1.0));
}
