'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const validate=require('./validate.js'),near=require('./vector.json'),far=require('./m2l/vector.json');
const pack=require('./pack.js');
const verify=(stage,v)=>{
  validate(stage,v);
  const invalid=change=>{
    const other=JSON.parse(JSON.stringify(v));
    change(other);
    assert.throws(()=>validate(stage,other),/Invalid Galaxy/);
  };
  invalid(a=>a.name='unknown');invalid(a=>a.groups++);invalid(a=>a.lanes++);
  invalid(a=>a.cfg.pop());invalid(a=>a.cfg[3]=0xffffffff);
  invalid(a=>a.src[0]=1e80);invalid(a=>a.expected[0]=NaN);
  invalid(a=>a.tolerance=1);invalid(a=>a.cfg[1]=-1);
  if(stage==='galaxy'){
    invalid(a=>a.cfg[2]=0);invalid(a=>a.cfg[5]=0);
    invalid(a=>a.cfg[6+2*a.cfg[1]]=0xffffffff);
    invalid(a=>a.cfg[6+3*a.cfg[1]]=a.cfg[1]);
  }else{
    invalid(a=>a.cfg[a.cfg.length-1]++);invalid(a=>a.cfg[7]=0xffffffff);
    invalid(a=>a.cfg[7+a.cfg[2]+a.cfg[5]+6]=0xffffffff);
    invalid(a=>a.cfg[7+a.cfg[2]]=a.cfg[1]);
  }
};
verify('galaxy',near);verify('galaxy/m2l',far);
const args=[.25,near.src.slice(0,24),near.src.slice(24),[0,2,3,6],[0,4,8,11],[2,3,2],
            [0,1,-1,-1,0,1,2,-1,1,2,-1]];
const data=pack(...args);
assert.deepEqual(data.cfg,Uint32Array.from(near.cfg));
assert.deepEqual(data.src,Float32Array.from(near.src));
assert.equal(data.outputCount,near.expected.length);
assert.throws(()=>pack(...args,1),/overflow/);
args[6][0]=1;
assert.throws(()=>pack(...args),/duplicate/);
if(process.argv[2]){
  const read=file=>JSON.parse(fs.readFileSync(path.join(process.argv[2],file+'.json'),'utf8'));
  const n=read('near'),f=read('m2l');
  assert.equal(n.name,'galaxy');assert.equal(f.name,'galaxy/m2l');
  assert.deepEqual(f.cfg.slice(6,12),[0,1,1,2,2,0]);
  assert.deepEqual(n.cfg.slice(-10),[0,1,0,0,1,2,0,1,2,0]);
  verify(n.name,n);verify(f.name,f);
}
console.log('Galaxy capture validation, browser packing and malformed input tests passed.');
