'use strict';
const assert=require('node:assert/strict');
const Packet=require('./packet.js');
const v=require('./vector.json');
const single=new Packet([512]);
const input=new Float32Array(1024);
input.set([.25,.125],0);
input.set([.5,-.25],6);
input.set([-.125,.125],126);
input.set([.0625,.25],758);
const packed=single.pack(input);
assert.deepEqual(Array.from(packed),v.src);
assert.deepEqual(Array.from(single.cfg),v.cfg);
for (let k=0;k<512;++k) {
    let x=0,y=0;
    for (let t=0;t<512;++t) {
        const a=-2*Math.PI*t*k/512, c=Math.cos(a),s=Math.sin(a);
        x+=input[2*t]*c-input[2*t+1]*s;
        y+=input[2*t+1]*c+input[2*t]*s;
    }
    assert.ok(Math.abs(x-v.expected[2*k])<1e-7 && Math.abs(y-v.expected[2*k+1])<1e-7);
}
for (const ch of [1,2]) {
    const p=Packet.fromViews(ch,[512,512,512,512,512,512,512,1024,1024,2048]);
    const x=Float32Array.from({length:p.words},(_,i)=>i);
    assert.equal(p.cfg[0],40*ch);
    assert.equal(p.cfg[1],(37*512+2*1024+2048)*ch);
    assert.deepEqual(p.pack(p.pack(x)),x);
    assert.throws(()=>p.pack(x,x));
    p.run({run(name,src,n,cfg,groups){
        assert.equal(name,'sbsms');
        assert.equal(groups,40*ch);
        assert.equal(src.length,n);
        assert.equal(n,2*cfg[1]);
    }},x);
}
assert.throws(()=>new Packet([256]));
assert.throws(()=>new Packet([2048,999]));
console.log('SBSMS web packing, dispatch dimensions and direct DFT fixture passed');
