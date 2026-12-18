// Validate JSON and produce a single local binary stream for vectors.cpp.
// No source code or shell commands are synthesized from user input.
'use strict';
const fs = require('node:fs');
const validateGalaxy = require('../../apps/galaxy/validate.js');
const jobs = ['sedonibruht', 'sbsms', 'reelsort', 'galaxy', 'galaxy/m2l'];
const u32 = n => Number.isInteger(n) && n>=0 && n<=0xffffffff;
const f32 = n => typeof n==='number' && Number.isFinite(Math.fround(n));
function validate(app,v) {
  function check(ok,field){ if(!ok)throw Error('Invalid '+app+' '+field); }
  check(v && typeof v==='object' && (!v.name || v.name===app),'capture name');
  const {src,cfg,expected,tolerance,groups,lanes} = v;
  for (const [data,valid] of [[src,f32],[cfg,u32],[expected,f32]]) {
    check(Array.isArray(data) && data.length && data.length<=16777216 && data.every(valid),'buffer');
  }
  check(u32(groups) && groups>0 && groups<=65535 && u32(lanes) && lanes>0 && lanes<=256 &&
        f32(tolerance) && tolerance>=0 && tolerance<=.001,'shape or tolerance');
  if(app==='galaxy' || app==='galaxy/m2l') return validateGalaxy(app,v);
  if(app==='sedonibruht'){
    check(cfg.length===1 && src.length===48*cfg[0] && expected.length===16*cfg[0] &&
          lanes===64 && groups===Math.ceil(cfg[0]/64),'orbit dimensions');
    for(let j=32;j<src.length;j+=48) for(let k=0;k<16;k++)
      check([0,1,8,9,10].includes(k) || src[j+k]===0,'unsupported twist component');
  }else if(app==='sbsms'){
    check(groups<=80 && lanes===256 && cfg.length===2+2*groups && cfg[0]===groups &&
          src.length===2*cfg[1] && expected.length===src.length,'FFT dimensions');
    let end=0;
    for(let i=0;i<groups;i++){
      const n=cfg[3+2*i];
      check([512,1024,2048].includes(n) && cfg[2+2*i]===end,'FFT rows');
      end+=n;
    }
    check(end===cfg[1],'FFT strides');
  }else if(app==='reelsort'){
    const [w,h,channels,scale,cell,t,tail]=cfg, step=cell/scale, n=w*h*channels;
    check(cfg.length===7 && w>0 && h>0 && w<=65536 && h<=65536 && [1,2,4].includes(channels) &&
      [1,2].includes(scale) && cell>=8 && cell<=65536 && !(cell&(cell-1)) && t<=256 && tail<=256 &&
      groups===Math.ceil(w*h/256) && lanes===256 && expected.length===n &&
      src.length===2*n+4*Math.ceil(w/step)*Math.ceil(h/step),'plane dimensions');
    for(let j=0;j<2*n;j++) check(u32(src[j]) && src[j]<=255,'pixel');
    for(let j=2*n;j<src.length;j+=4){
      check(Number.isInteger(src[j]) && Math.abs(src[j])<=65535 &&
            Number.isInteger(src[j+1]) && Math.abs(src[j+1])<=65535 &&
            u32(src[j+2]) && src[j+2]<=256 && [1,2,4].includes(src[j+3]),'motion cell');
    }
  }
}
const [kind,path]=process.argv.slice(2);
if(kind && (!jobs.includes(kind)||!path)) throw Error('Unknown app or missing JSON path');
const list=kind?[kind]:jobs;
function output(view) {process.stdout.write(Buffer.from(view.buffer));}
output(new Uint32Array([list.length]));
for (const name of list){
  for(const ext of ['.cu','.cl','.wgsl']) fs.accessSync('apps/'+name+'/kernel'+ext);
  const file=path||'apps/'+name+'/vector.json';
  const stat=fs.statSync(file);
  if(!stat.isFile() || stat.size>128*1024*1024) throw Error('Expected an ordinary JSON file under 128 MiB');
  const v=JSON.parse(fs.readFileSync(file,'utf8'));
  validate(name,v);
  const {src,cfg,expected,tolerance,groups,lanes}=v;
  output(new Uint32Array([jobs.indexOf(name),src.length,cfg.length,expected.length,groups,lanes]));
  output(new Float64Array([tolerance]));
  output(new Float32Array(src));
  output(new Uint32Array(cfg));
  output(new Float32Array(expected));
}
