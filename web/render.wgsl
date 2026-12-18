// The seed IDs and CDF make frozen views reproducible without a path buffer.
// A dispatch accumulates six bounded fixed-point values, then transfers
// them to float history. Three vec2f fields keep the bin stride at 24 bytes.
struct View {
  dims: vec4u, opts: vec4u, frame: vec4f, blend: vec4f,
  q0: Sed, u: Sed, seedX: Sed, seedY: Sed, projX: Sed, projY: Sed,
  projZ: Sed, projW: Sed, originC: Sed,
  seed: vec4u, gate: vec4f, modes: vec4u, controls: vec4f,
  bases: array<vec4u,16>,
  colour: OCParams,
}
@group(0) @binding(0) var<uniform> p: View;
struct Bin {
  weight: atomic<u32>, age: atomic<u32>, inverseAge: atomic<u32>,
  scalarSum: atomic<u32>, earlySum: atomic<u32>, squareSum: atomic<u32>,
}
struct Density { mass: vec2f, first: vec2f, second: vec2f }
@group(0) @binding(1) var<storage,read_write> scatter: array<Bin>;
@group(0) @binding(2) var<storage,read_write> historyBins: array<Density>;
@group(0) @binding(3) var<storage,read_write> horizontal: array<Density>;
@group(0) @binding(4) var<storage,read_write> smoothed: array<Density>;
@group(0) @binding(5) var<storage,read_write> partial: array<f32>;
@group(0) @binding(6) var<storage,read_write> exposure: array<f32>;
@group(0) @binding(7) var<storage,read> displayBins: array<Density>;
@group(0) @binding(8) var<storage,read> displayBlur: array<Density>;
@group(0) @binding(9) var<storage,read> displayGain: array<f32>;
@group(0) @binding(10) var<storage,read> cdf: array<vec4f>;

fn hashWord(n:u32)->u32 {
  var h=n;
  h=(h^(h>>16u))*0x7feb352du;
  h=(h^(h>>15u))*0x846ca68bu;
  return h^(h>>16u);
}
fn inner16(x:Sed,y:Sed)->f32 {
  return (dot(x.a,y.a)+dot(x.b,y.b))+(dot(x.c,y.c)+dot(x.d,y.d));
}

fn rnd(sid:u32)->f32{return f32(hashWord(sid)>>8u)*(1.0/16777216.0);}
fn sampleDomain(sid:u32)->vec2f{
  let kind=p.seed.x;
  let a=rnd(sid^0x490eb3d9u);
  let b=rnd(sid^0x35a86f27u);
  if(kind==0u){return vec2f(-2.1+3.45*a,-1.65+3.3*b);}
  if(kind<3u){
    let x=2.0*a-1.0;
    let y=2.0*b-1.0;
    var r=0.0;
    var phi=0.0;
    if(abs(x)>abs(y)){r=x;phi=0.7853981634*y/x;}
    else if(y!=0.0){r=y;phi=1.5707963268-0.7853981634*x/y;}
    let center=select(0.0,-0.5,kind==1u);
    return vec2f(center,0.0)+vec2f(cos(phi),sin(phi))*(r*select(2.0,1.692568751,kind==1u));
  }
  let marker=rnd(sid^0x15825287u);
  var lo=0u;
  var hi=p.seed.y-1u;
  while(lo<hi){
    let mid=(lo+hi)/2u;
    if(marker>=cdf[mid].w){lo=mid+1u;}else{hi=mid;}
  }
  let cell=cdf[lo];
  if(kind==3u){return sqrt(a)*mix(cell.xy,cdf[(lo+1u)%p.seed.y].xy,b);}
  return cell.xy+cell.z*vec2f(a,b)-vec2f(0.5);
}
fn atPlane(m:f32,n:f32)->Sed{
  return Sed(p.originC.a+p.seedX.a*m+p.seedY.a*n,p.originC.b+p.seedX.b*m+p.seedY.b*n,
             p.originC.c+p.seedX.c*m+p.seedY.c*n,p.originC.d+p.seedX.d*m+p.seedY.d*n);
}
fn sliceWeight(q:Sed)->f32{
  var weight=1.0;
  if(p.modes.x!=2u){
    let z=(inner16(q,p.projZ)-p.gate.x)/p.gate.z;
    if(abs(z)>select(1.0,3.0,p.modes.x==1u)){return 0.0;}
    if(p.modes.x==1u){weight=exp(-0.5*z*z);}
  }
  if(p.modes.y!=0u){
    let w=(inner16(q,p.projW)-p.gate.y)/p.gate.w;
    if(abs(w)>select(1.0,3.0,p.modes.y==2u)){return 0.0;}
    if(p.modes.y==2u){weight*=exp(-0.5*w*w);}
  }
  return weight;
}
@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) gid:vec3u) {
  if(gid.x>=p.dims.z){return;}
  let off=p.dims.w+gid.x;
  var sid=p.seed.z+off;
  if(p.seed.w!=0u){
    let chunk=off>>12u;
    sid=p.bases[chunk>>2u][chunk&3u]+(off&4095u);
  }
  let uv=sampleDomain(sid);
  let c=atPlane(uv.x,uv.y);
  let square=p.opts.z!=0u;
  var cut=p.controls.x;
  if(p.blend.z>0.0){
    let growth=0.5000038146972656*(1.0+sqrt(1.0+4.0*p.blend.z*sqrt(inner16(c,c))))/p.blend.z;
    cut=max(cut,min(1e30,growth*growth));
  }
  var q=p.q0;
  var steps=0u;
  var norm=0.0;
  for(var j=0u;j<p.opts.x;j++){
    q=sedStep(q,c,p.u);
    norm=inner16(q,q);
    if(!(norm<=cut)){break;}
    steps++;
  }
  if(steps<p.modes.w || (square && steps==p.opts.x)){return;}
  let wt=select(1.0,0.014,steps==p.opts.x&&p.modes.z>0u);
  var potential=0.0;
  if(square){potential=clamp(f32(steps+1u)-log2(0.5*log(norm)),0.0,p.controls.w);}
  let position=f32(steps)*(1.0-p.controls.y);
  let tail=max(2.0,0.22*f32(steps));
  q=p.q0;
  for(var j=0u;j<steps;j++){
    q=sedStep(q,c,p.u);
    let t=f32(j+1u);
    if(j<p.modes.z||(p.controls.y>=0.0&&(t<position||t>position+tail))){continue;}
    let v=p.frame.yz+vec2f(inner16(q,p.projX),-inner16(q,p.projY))*p.frame.x;
    if(all(v>=vec2f(0)) && all(v<vec2f(p.dims.xy))){
      let k=u32(v.x)+u32(v.y)*p.dims.x;
      let weight=wt*sliceWeight(q)*p.controls.z;
      if(weight<=0.0){continue;}
      let a=select(t,potential,square);
      let u=a/p.controls.w;
      // Correlated stochastic rounding keeps faint soft-slice visits and
      // low second moments unbiased, with a common 32-bit overflow bound.
      let d=rnd(sid^(j*0x79b9f5e7u));
      atomicAdd(&scatter[k].weight,u32(weight+d));
      atomicAdd(&scatter[k].age,u32(weight*f32(j)/f32(j+10u)+d));
      atomicAdd(&scatter[k].inverseAge,u32(weight/t+d));
      atomicAdd(&scatter[k].scalarSum,u32(weight*u+d));
      atomicAdd(&scatter[k].earlySum,u32(weight*u/t+d));
      atomicAdd(&scatter[k].squareSum,u32(weight*u*u+d));
    }
  }
}
@compute @workgroup_size(128)
fn accumulate(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;
  if(i>=p.dims.x*p.dims.y){return;}
  let mass=vec2u(atomicExchange(&scatter[i].weight,0u),atomicExchange(&scatter[i].age,0u));
  let first=vec2u(atomicExchange(&scatter[i].inverseAge,0u),atomicExchange(&scatter[i].scalarSum,0u));
  let second=vec2u(atomicExchange(&scatter[i].earlySum,0u),atomicExchange(&scatter[i].squareSum,0u));
  let scale=1.0/p.controls.z;
  let limit=p.controls.w;
  let old=historyBins[i];
  historyBins[i]=Density(old.mass*p.blend.y+vec2f(mass)*scale,
    old.first*p.blend.y+vec2f(first)*vec2f(1.0,limit)*scale,
    old.second*p.blend.y+vec2f(second)*vec2f(limit,limit*limit)*scale);
}
fn plus(a:Density,b:Density)->Density{
  return Density(a.mass+b.mass,a.first+b.first,a.second+b.second);
}
fn scaled(a:Density,t:f32)->Density{
  return Density(a.mass*t,a.first*t,a.second*t);
}
@compute @workgroup_size(128)
fn blurRows(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;
  let w=p.dims.x;
  if(i>=w*p.dims.y){return;}
  let x=i%w;
  let lo=i-min(x,p.opts.y);
  let hi=i+min(w-1u-x,p.opts.y);
  var s:Density;
  for(var j=lo;j<=hi;j++){s=plus(s,historyBins[j]);}
  horizontal[i]=scaled(s,1.0/f32(hi-lo+1u));
}
var<workgroup> sums:array<f32,128>;
fn blockSum(i:u32,z:f32)->f32{
  sums[i]=z;
  workgroupBarrier();
  for(var d=64u;d>0u;d/=2u){
    if(i<d){sums[i]+=sums[i+d];}
    workgroupBarrier();
  }
  return sums[0];
}
@compute @workgroup_size(128)
fn blurColumns(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) group:vec3u){
  let i=gid.x;
  let w=p.dims.x;
  var s:Density;
  if(i<w*p.dims.y){
    let y=i/w;
    let lo=i-min(y,p.opts.y)*w;
    let hi=i+min(p.dims.y-1u-y,p.opts.y)*w;
    for(var j=lo;j<=hi;j+=w){s=plus(s,horizontal[j]);}
    s=scaled(s,1.0/f32((hi-lo)/w+1u));
    smoothed[i]=s;
  }
  let v=blockSum(lid,sqrt(max(0.0,s.mass.x)));
  if(lid==0u){partial[group.x]=v;}
}
@compute @workgroup_size(128)
fn gain(@builtin(local_invocation_index) lid:u32){
  var s=0.0;
  for(var i=lid;i<p.opts.w;i+=128u){s+=partial[i];}
  let avg=blockSum(lid,s)/f32(p.dims.x*p.dims.y);
  if(lid==0u){exposure[0]=1.0/max(1e-12,0.24*p.frame.w+0.76*avg*avg);}
}
@vertex fn fullscreen(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
  let x=select(-1.0,3.0,i==1u);
  let y=select(-1.0,3.0,i==2u);
  return vec4f(x,y,0.0,1.0);
}
fn averageScalar(i:u32)->f32{
  let a=displayBlur[i];
  let b=displayBins[i];
  return mix(a.first.y,b.first.y,p.blend.x)/max(1e-9,mix(a.mass.x,b.mass.x,p.blend.x));
}
@fragment fn present(@builtin(position) pos:vec4f)->@location(0) vec4f{
  let w=p.dims.x;
  let x=u32(pos.x);
  let y=u32(pos.y);
  let i=x+y*w;
  let a=displayBlur[i];
  let b=displayBins[i];
  let z=mix(a.mass,b.mass,p.blend.x);
  let extras=mix(vec4f(a.first,a.second),vec4f(b.first,b.second),p.blend.x);
  var gradient=0.0;
  if(p.colour.options.z==2.0||p.colour.options.z==4.0){
    let dx=averageScalar(i+min(1u,w-1u-x))-averageScalar(i-min(1u,x));
    let dy=averageScalar(i+min(1u,p.dims.y-1u-y)*w)-averageScalar(i-min(1u,y)*w);
    gradient=clamp(-0.0225*dx-0.015*dy,-0.35,0.35);
  }
  return vec4f(ocShade(p.colour,z,extras,displayGain[0],gradient),1.0);
}
