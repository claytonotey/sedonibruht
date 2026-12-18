#!/usr/bin/env node
// Direct Cayley–Dickson reference, portable source checks, host emulation.
'use strict';
const assert=require('node:assert/strict');
const {readFileSync,writeFileSync,mkdtempSync,rmSync}=require('node:fs');
const {join}=require('node:path');
const {tmpdir}=require('node:os');
const {execFileSync}=require('node:child_process');

execFileSync(process.execPath,[join(__dirname,'generate.cjs'),'--check']);
const f32=Math.fround;
const read=p=>readFileSync(join(__dirname,p),'utf8');
const sedStep16=new Function(read('step.js')+'\nreturn sedStep16;')();
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const add=(x,y)=>x.map((v,i)=>v+y[i]);
const sub=(x,y)=>x.map((v,i)=>v-y[i]);
const conj=x=>x.map((v,i)=>i?-v:v);
function product(x,y){
  if(x.length===1)return [x[0]*y[0]];
  const h=x.length/2, a=x.slice(0,h), b=x.slice(h), c=y.slice(0,h), d=y.slice(h);
  return [...sub(product(a,c),product(conj(d),b)),...add(product(d,a),product(b,conj(c)))];
}
const reference=(q,c,u)=>add(product(product(product(q,u),q),conj(u)),c);
const zero=()=>Array(16).fill(0);
const vec=(o)=>Object.assign(zero(),o);
const unit=x=>x.map(v=>v/Math.hypot(...x));
let seed=23983;
const next=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/(2**31)-1};
const trial=(x,y,z)=>[x,y,z].map(v=>v.map(f32));
function randomTrial(){
  const q=seq(16,()=>next()*.5),c=seq(16,()=>next()),u=zero();
  for(const j of [0,1,8,9,10])u[j]=next();
  return trial(q,c,unit(u));
}
const samples=[
  randomTrial(),randomTrial(),
  trial(vec({0:.22,4:.35}),vec({0:-.71,1:.37}),unit(vec({1:1,10:1}))),
  trial(vec({0:-.75,1:.25,10:-1,15:.43}),vec({4:.69,9:.8}),vec({0:1})),
  trial(vec({4:1,15:-1}),vec({1:.1}),unit(vec({1:1,10:1}))),
  trial(vec({4:1,15:1}),vec({1:.1}),unit(vec({1:1,10:1})))
];
const vector={src:samples.flat(2),cfg:[samples.length],expected:samples.flatMap(v=>reference(...v).map(f32)),tolerance:0.00003,groups:1,lanes:64};
if(process.argv.includes('--update'))writeFileSync(join(__dirname,'vector.json'),JSON.stringify(vector)+'\n');
assert.deepEqual(JSON.parse(read('vector.json')),JSON.parse(JSON.stringify(vector)));
const tests=samples.slice();
for(let j of [0,1,8,9,10])for(let i=0;i<16;i++)
  tests.push(trial(vec({[i]:1}),zero(),vec({[j]:1})));
for(let i=0;i<700;i++)tests.push(randomTrial());
const want=tests.flatMap(v=>reference(...v));
function compare(name,out,bound){
  assert.equal(out.length,want.length);
  let peak=0;
  for(let i=0;i<out.length;i++){
    const delta=Math.abs(want[i]-out[i]);
    assert.ok(delta<=bound,name+' failed on row '+Math.floor(i/16)+', component '+(i%16)+', error '+delta);
    peak=Math.max(peak,delta);
  }
  console.log(name+' checked '+tests.length+' steps, max absolute error '+peak);
}
compare('JS',tests.flatMap(([q,c,u])=>sedStep16(q.slice(),c,u)),2e-13);

// Emulate only the generated WGSL scalar expressions. GPU tests run separately.
const stepWGSL=read('kernel.wgsl').split('// END_SED_MATH')[0].split('fn sedStep')[1]
  .split('{').slice(1).join('{').split('return result;')[0]
  .replace('var result: Sed;','const result = [];')
  .replace(/([qcu]|result)\.([abcd])\.([xyzw])/g,(_,s,a,b)=>s+'['+(4*'abcd'.indexOf(a)+'xyzw'.indexOf(b))+']')
  .replace(/dot\(q\.([abcd]), q\.[abcd]\)/g,(_,a)=>'dot('+4*'abcd'.indexOf(a)+')');
const runWGSL=new Function('q','c','u','const fma=(x,y,z)=>x*y+z, dot=i=>q.slice(i,i+4).reduce((a,v)=>a+v*v,0);\n'+stepWGSL+'\nreturn result;');
compare('WGSL arithmetic in JS',tests.flatMap(v=>runWGSL(...v)),2e-13);
if(process.argv.includes('--js-only'))process.exit(0);

let original='';
const at=process.argv.indexOf('--native');
if(at>=0){
  const text=readFileSync(process.argv[at+1],'utf8');
  const match=text.match(/static BRUHT_DYN SeedPoint dynCanonical16\([^]*?return r;\s*\}/);
  assert(match,'Could not find dynCanonical16 in supplied source');
  original=['#define BRUHT_DYN','struct SeedPoint {float v[16];};',
    'static inline float dynFM(float a,float b,float c){return fmaf(a,b,c);}',match[0]].join('\n');
}
const source=`
#include <cmath>
#include <cstdio>
#include <cstring>
using std::fmaf;
using std::fma;
struct Id{unsigned x;};
static Id blockIdx,blockDim{64},threadIdx;
static unsigned get_global_id(unsigned){return blockIdx.x*64+threadIdx.x;}
#define __global__
#define __global
#define __kernel
#define spiral_main stepCUDA
#include "kernel.cu"
#undef spiral_main
#define spiral_main stepCL
#include "kernel.cl"
#undef spiral_main
${original}
int main(){
  constexpr unsigned rows=${tests.length};
  unsigned cfg[]={rows};
  float input[rows*48], output[rows*16+16];
  if (std::fread(input,sizeof(float),rows*48,stdin)!=rows*48)return 1;
  for (int mode=0;mode<${original?3:2};mode++) {
    for(float& value:output)value=-17;
    for (unsigned i=0;i<rows+1;i++) {
      blockIdx.x=i/64;threadIdx.x=i%64;
      if(mode==0) stepCUDA(input,output,cfg);
      if(mode==1) stepCL(input,output,cfg);
      ${original?`if(mode==2 && i<rows){
        SeedPoint q,c,u;
        std::memcpy(q.v,input+i*48,64);
        std::memcpy(c.v,input+i*48+16,64);
        std::memcpy(u.v,input+i*48+32,64);
        SeedPoint z=dynCanonical16(q,c,u);
        std::memcpy(output+i*16,z.v,64);
      }`:''}
    }
    for (unsigned i=0;i<16;++i)if(output[16*rows+i]!=-17)return 2;
    std::fwrite(output,sizeof(float),16*rows,stdout);
  }
}
`;
const work=mkdtempSync(join(tmpdir(),'sed-test-'));
try {
  const exe=join(work,'check');
  execFileSync(process.env.CXX||'g++',['-std=c++17','-O2','-I'+__dirname,'-x','c++','-','-o',exe],{input:source});
  const got=execFileSync(exe,[],{input:Buffer.from(new Float32Array(tests.flat(2)).buffer)});
  const out=new Float32Array(got.buffer,got.byteOffset,got.byteLength/4);
  const names=['CUDA math on CPU','OpenCL math on CPU'];
  if(original)names.push('native dynCanonical16 on CPU');
  assert.equal(out.length,names.length*want.length);
  for(const [i,name] of names.entries())compare(name,out.subarray(i*want.length,(i+1)*want.length),vector.tolerance);
} finally {rmSync(work,{recursive:true,force:true})}
