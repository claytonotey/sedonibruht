'use strict';
const compose=require('./packet.js');
const v=require('./vector.json');
const assert=require('node:assert/strict');
const w=v.cfg[0], h=v.cfg[1], n=w*h, count=n*4;
const repeat=a=>a.flatMap(i=>[i,i,i,i]);
const cells=v.src.slice(2*n);
const a=Uint8Array.from(repeat(v.src.slice(0,n)));
const b=Uint8Array.from(repeat(v.src.slice(n,2*n)));
const opts={width:w,height:h,lanes:4,scale:2,cell:8,t:77,timeMix:53};
(async()=>{
  for(const batch of [4,2,1]) {
    let calls=0;
    const max=(2*n*batch+cells.length)*4;
    const mock={
      device:{limits:{maxStorageBufferBindingSize:max,maxBufferSize:max,maxComputeWorkgroupsPerDimension:1}},
      async run(name,src,length,cfg,groups) {
        assert.equal(name,'reelsort');assert.equal(groups,1);
        assert.deepEqual([...cfg],[6,2,batch,2,8,77,53]);
        const lanes=a=>a.flatMap(i=>Array.from({length:batch},(_,j)=>i+j+calls*batch));
        assert.deepEqual([...src],[...lanes(v.src.slice(0,2*n)),...cells]);
        assert.equal(length,batch*n);
        const result=Float32Array.from(lanes(v.expected));
        calls++;return result;
      }
    };
    const distinguish=x=>Uint8Array.from(x,(v,i)=>v+(i%4));
    const got=await compose(mock,distinguish(a),distinguish(b),cells,opts);
    assert.deepEqual(got,distinguish(repeat(v.expected)));
    assert.equal(calls,4/batch);
    await assert.rejects(()=>compose(mock,a,b,cells.slice(1),opts),RangeError);
    await assert.rejects(()=>compose(mock,a,b,cells,{...opts,cell:9}),RangeError);
    await assert.rejects(()=>compose(mock,a,b,cells,{...opts,t:-1}),RangeError);
  }
  console.log('PASS ReelSort browser packet layout, channel splitting and rejection checks');
})().catch(e=>{console.error(e);process.exitCode=1});
