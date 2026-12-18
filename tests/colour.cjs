// Browser appearance, 176-byte uniform packing, and native statistic checks.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const {execFileSync}=require('node:child_process');
const C=require('../web/colour.js');
const native=fs.readFileSync(path.join(__dirname,'../sedonibruht-2.1.9.cpp'),'utf8');
const wgsl=fs.readFileSync(path.join(__dirname,'../web/colour.wgsl'),'utf8');
assert.match(wgsl,/fn ocShade\(c:OCParams/);
assert.equal(C.measures(true).length,12);
assert.equal(C.measures(false).length,12);
assert.equal(C.axes(true).length,5);
assert.equal(C.axes(false).length,5);
const rawStops=native.split('static constexpr Palette palettes[]={')[1].split('};')[0];
const paletteRows=Array.from(rawStops.matchAll(/\{"([^"]+)",\s*\{([^}]+)\}/g));
assert.equal(paletteRows.length,6);
for(const [i,row] of paletteRows.entries()){
  const palette=C.palettes[i+4];
  assert.equal(row[1],palette.toUpperCase());
  assert.deepEqual(C.swatches({palette}),row[2].split(',').map(x=>x.replace('0x','#')));
}
assert.deepEqual(C.swatches({palette:'lagoon'}),['#050911','#184a7a','#2fd4e2','#ffb353','#fff6de']);
assert.deepEqual(C.swatches({palette:'Aurora'}),['#51ff9d','#4de6cb','#759de9','#bb89ef','#ffdeff']);
assert.equal(C.prepare({twist:0}).fast,false);
const square=C.prepare({twist:0}),near=new Uint8ClampedArray(4),far=new Uint8ClampedArray(4);
square.pixel(near,0,4,2,.5,16,2,64,2,0);
square.pixel(far,0,4,2,.5,240,30,14400,2,0);
assert.notDeepEqual(near,far);
const p=new Uint8ClampedArray(4);
let comparisons=0;
for(const [palette,stops] of Object.entries(C.legacy)){
  const oc=C.prepare({palette});
  assert(oc.fast);
  for(const gain of [.0001,.2,.5,2,24,10_000])for(let j=0;j<50;j++){
    const raw=(j*97)%13,age=raw*j/50;
    oc.pixel(p,0,raw,age,0,0,0,0,gain,0);
    const f=raw*gain,h=raw?Math.max(0,Math.min(1,3.6*(age/raw-.38))):0;
    const lift=f*f/(f*f+1.8), core=f*f/(f*f+15), glow=f*f/(f*f+160);
    const weights=[1-lift,lift-core,(core-glow)*(1-h),(core-glow)*h,glow];
    const want=new Uint8ClampedArray([0,1,2].map(k=>weights.reduce((a,w,i)=>a+w*stops[i][k],0)).concat(255));
    assert.deepEqual(p,want);
    comparisons++;
  }
}
console.log('Legacy density appearance matched',comparisons,'cases.');
let seed=2468987;
const next=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
const s=C.defaults();
for(let j=0;j<100;j++){
  for(const field of ['palette','colourAxis','measure'])C.random(s,field,next);
  assert(Math.abs(s.axisWeights.reduce((a,x)=>a+Math.abs(x),0)-1)<1e-12);
  assert(C.swatches(s).every(x=>/^#[a-f0-9]{6}$/.test(x)));
  const u=new Float32Array(48).fill(-54);
  assert.equal(C.pack(u,2,s),46);
  assert.equal(u[1],-54);assert.equal(u[46],-54);
  assert.equal(u[22],12);assert.equal(u[23],5);assert.equal(u[39],0);
  assert.deepEqual(u.slice(40,45),Float32Array.from(s.mod));
  assert(u.every(Number.isFinite));
}
for(const palette of C.palettes)for(const mode of [0,1,2,3,4]){
  for(let measure=0;measure<=11;measure++)for(let colourAxis=0;colourAxis<=4;colourAxis++){
    const st={palette,measure,mode,colourAxis,gate:!!(mode&1),contrast:255,time:127,hue:198};
    const oc=C.prepare(st),rgb=new Float32Array(4);
    oc.pixel(rgb,0,4,2,.5,60,4,1100,2,.2);
    assert(rgb.every(Number.isFinite));assert.equal(rgb[3],255);
    if(mode===0)assert(rgb[0]===rgb[1]&&rgb[0]===rgb[2]);
    if(mode===2||mode===4)assert(oc.relief);
  }
}
C.prepare({mod:[0,0,1,0,0]}).pixel(p,0,4,2,.5,60,4,1100,2,0);
assert(p[0]>0&&p[1]===0&&p[2]===0);
console.log('Recipes, uniform layout, audio tint and 3000 colour combinations passed.');

// Use the native equations directly. One browser visit corresponds to 4096
// native fixed-point units. Its scalar moments have one additional factor 16.
const shader=native.slice(native.indexOf('struct ColorSettings {'),native.indexOf('COLOR_FN unsigned shadePixel'));
assert(shader.includes('COLOR_FN ColorSample colorSample'));
const program=`#include <cmath>
#include <cstdio>
#define COLOR_FN inline
${shader}
int main(){
  float row[18];
  while(std::fread(row,sizeof(float),18,stdin)==18){
    ColorSettings opt{};
    opt.measure=int(row[0]);opt.axis=int(row[1]);opt.time=row[2];opt.visitScale=row[3];
    for(int i=0;i<4;i++)opt.measureParams[i]=row[4+i];
    for(int i=0;i<5;i++)opt.axisWeights[i]=row[8+i];
    auto s=colorSample(4096*row[13],4096*row[14],65536*row[15],65536*row[16],65536*row[17],opt);
    float out[]={s.density/4096,s.coordinate,s.potential,s.spread};
    std::fwrite(out,sizeof(float),4,stdout);
  }
}`;
const input=[],reference=[];
for(let m=0;m<=12;m++)for(let a=0;a<=5;a++)for(const time of [0,127,255]){
  const st={measure:m,colourAxis:a,time,palette:'Aurora'};
  if(m===12)C.random(st,'measure',next);
  if(a===5)C.random(st,'colourAxis',next);
  const opt=C.prepare(st);
  for(const [v,inv,sum,early,squared] of [[0,0,0,0,0],[2,.375,12,2,80],[12,.5,300,9,11000]]){
    const gain=.375;
    input.push(m,a,time/255,gain,...(st.measureParams||[1,0,0,0]),...(st.axisWeights||[1,0,0,0,0]),v,inv,sum,early,squared);
    reference.push(...opt.sample(v,inv,sum,early,squared,gain));
  }
}
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'sed-colour-'));
try{
  const bin=path.join(tmp,'check');
  execFileSync(process.env.CXX||'g++',['-std=c++17','-O2','-x','c++','-','-o',bin],{input:program});
  const result=execFileSync(bin,[],{input:Buffer.from(Float32Array.from(input).buffer)});
  const actual=new Float32Array(result.buffer,result.byteOffset,result.byteLength/4);
  assert.equal(actual.length,reference.length);
  let max=0;
  for(let i=0;i<actual.length;i++)max=Math.max(max,Math.abs(actual[i]-reference[i])/Math.max(1,Math.abs(reference[i])));
  assert(max<1e-5);
  console.log('Native colour statistics checked',reference.length/4,'cases. Max scaled error',max);
}finally{fs.rmSync(tmp,{recursive:true,force:true})}
