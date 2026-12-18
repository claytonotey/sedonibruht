'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {Flight}=require('../web/geometry.js');
const read=k=>fs.readFileSync(require.resolve('../web/'+k),'utf8');
const shared=read('renderer.js').split('// END_SHARED_SAMPLING')[0];
const src=read('cpu.in.js').replace('/* GEOMETRY */',()=>[read('geometry.js'),read('colour.js'),shared,read('../apps/sedonibruht/step.js')].join('\n'));
const M={};new Function('module',src)(M);
const {reset,paint,accumulate,OrbitSeeds}=M.exports;
const cfg={...Flight.defaults(),width:136,height:136,depth:0,domain:0,renderOrder:3};
for(let scene=0;scene<=8;scene++){
  const s=reset({...cfg,...Flight.preset(scene),domain:scene?3:0});
  accumulate(s,4096);assert(s.hits>0,'missing scene '+scene);
  assert(s.fields.length===6&&s.fields.every(field=>field.every(a=>Number.isFinite(a)&&a>=0)));
  const initial=paint(s);
  Object.assign(s.v,{mode:4,measure:1,colourAxis:3});
  assert.notDeepEqual(initial,paint(s));
}
const ring=OrbitSeeds.contour();
assert.equal(ring.data.length,2048);assert(ring.scale>0);
for(let i=7;i<ring.data.length;i+=4)assert(ring.data[i]>ring.data[i-4]);
for(let domain=0;domain<=2;domain++){
  const s=reset({...cfg,domain});
  for(let i=0;i<200;i++){
    const [a,b]=OrbitSeeds.seedUV(s.source,i,[0,0]);
    if(domain===0)assert(a>=-2.1&&a<=1.35&&Math.abs(b)<=1.65);
    if(domain===1)assert(Math.hypot(a+.5,b)<=1.692568751);
    if(domain===2)assert(Math.hypot(a,b)<=2);
  }
}
const render=(settings,pop,n=4096)=>{
  const s=reset({...cfg,...settings},pop);
  accumulate(s,n);
  return s;
};
const ref=render({});
const hard=render({depthMode:0,sigma:.03});
const soft=render({depthMode:1,sigma:.03});
const slabReference=render({plane:1});
const slab=render({plane:1,slabMode:1,thickness:.05});
const reverse=render({reverse:.5},undefined,512);
assert(hard.hits<soft.hits&&soft.hits<ref.hits);
assert(slab.hits>0&&slab.hits<slabReference.hits);
assert(reverse.hits>0&&reverse.hits<ref.hits/8);
assert.notDeepEqual(render({twist:0,radiusIndex:0}).all,render({twist:0,radiusIndex:2}).all);
console.log('All scenes, six histogram channels, contour, both disks, slicing, reverse and escape radius passed.');

const pop=new OrbitSeeds.Population();
const before=render({domain:3},pop,8256),buffer=before.all.slice();
pop.freeze();
const moved=render({paused:true,x:.1,domain:3},pop,8256);
assert.notDeepEqual(buffer,moved.all);
assert.deepEqual(moved.source.c0,before.source.c0);
const back=render({paused:true,domain:3},pop,8256);
assert.deepEqual(buffer,back.all);
assert.equal(pop.retained,8256);
const twist=render({paused:true,domain:3,twist:20},pop,8256);
assert.notDeepEqual(buffer,twist.all);
pop.thaw();assert.equal(pop.target,0);
for(let order=0;order<4;order++){
  const offsets=OrbitSeeds.schedule(before.source,before.geom,2751,8256,order,[6847,2751]);
  assert.deepEqual([...offsets.slice(0,2)].sort((a,b)=>a-b),[2751,6847]);
  assert.equal(offsets[2],10943);
}
pop.count=800000;pop.freeze();assert.equal(pop.retained,262144);
const data=new Uint8ClampedArray([0,0,0,255,255,255,255,255]);
const raster={width:2,height:1,data};
const images=new OrbitSeeds.Images({image:raster,depth:raster});
for(const invertDepth of [false,true]){
  const v={...cfg,domain:4,imageLevel:5,depthMix:1,invertDepth};
  const s=OrbitSeeds.source(v,before.geom,images);
  let sum=0;
  for(let i=0;i<1000;i++)sum+=OrbitSeeds.seedUV(s,i,[0,0])[0];
  assert(invertDepth?sum< -180:sum>180);
}
for(const useSobel of [true,false]){
  const data=images.atlas({imageLevel:0,useSobel,depthMix:0});
  assert.equal(data.at(-1),1);assert(data.every(Number.isFinite));
}
console.log('Frozen seed reprojection, reclassification, render ordering, retention limit and image/depth fields passed.');

const oc=require('../web/colour.js');
const {OrbitGPU}=require('../web/renderer.js');
const shader=read('render.wgsl');
assert.match(shader,/bases: array<vec4u,16>/);
assert.match(shader,/@binding\(10\)/);
// Pack the actual uniforms for both projection modes. This checks byte
// offsets and the six-channel counter bound without requiring a device.
const uniform=new Function('OrbitColour','OrbitSeeds','return ('+OrbitGPU.prototype.uniform.toString().replace(/^uniform/,'function')+')')(oc,OrbitSeeds);
for(let scene=0;scene<=8;scene++)for(let depth=0;depth<=3;depth++){
  const v={...cfg,...Flight.preset(scene),domain:3,depth};
  const s=reset(v);s.population.count=4096;
  const b=uniform.call({geom:s.geom,v,population:s.population,w:900,h:900,blocks:6329,rateCount:4096},4096,1);
  const f=new Float32Array(b),u=new Uint32Array(b);
  assert.equal(b.byteLength,1136);
  assert.equal(u[160],3);assert.equal(u[161],512);
  assert.equal(u[168],v.depthMode);assert.equal(u[169],v.slabMode);
  assert(f[174]*4096*s.geom.steps<=4e9);
  assert.equal(f[175],s.geom.steps+32);
  const expected=new Float32Array(44);oc.pack(expected,0,v);
  assert.deepEqual(f.slice(240),expected);
}
console.log('WebGPU view packing and six-channel bounds passed. Shader execution still requires a WebGPU adapter.');
