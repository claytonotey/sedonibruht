'use strict';
const pack=require('./pack.js'),v=require('./vector.json'),assert=require('node:assert/strict');
const record=i=>({center:v.src.slice(i*60,i*60+3),exponent:v.src[i*60+3],coeff:v.src.slice(i*60+4,i*60+60)});
const result=pack(5,.103,[record(0),record(1)],[record(2)],[0,2],[0,1]);
assert.deepEqual(result.cfg,Uint32Array.from(v.cfg));
assert.deepEqual(result.src,Float32Array.from(v.src));
assert.equal(result.outputCount,v.expected.length);
for(const p of [3,4,5]){
  const q=pack(p,.103,[record(0),record(1)],[record(2)],[0,2],[0,1]);
  const w=q.cfg[4];
  assert.equal(w,[20,35,56][p-3]);
  for(let k=0;k<w;++k){
    const row=10+8*k;
    const n=q.cfg[row+6],start=q.cfg[row+7];
    assert.ok(start+n<=q.cfg.length);
    for(let j=0;j<n;j++)assert.ok(q.cfg[start+j]<w);
  }
}
assert.throws(()=>pack(3,0,[record(0)],[record(0)],[0,1],[0]),/coincident/);
assert.throws(()=>pack(5,1,[record(0)],[record(1)],[0,1],[1]),/index/);
console.log('Browser and C++ M2L fixture agree. Orders, derivative indices and invalid links passed.');
