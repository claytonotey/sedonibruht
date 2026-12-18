/* Run from the repository root with node tests/web-math.cjs.
   Independent reference using recursive Cayley–Dickson multiplication.
   No external dependencies or graphics device. */
'use strict';
const assert = require('node:assert/strict');
const {step, reset, accumulate, paint} = require('../web/engine.js');
const support = [0, 1, 4, 5, 10, 11, 14, 15];
const conj = x => x.map((v,i) => i ? -v : v);
const add = (x,y) => x.map((v,i) => v+y[i]);
const sub = (x,y) => x.map((v,i) => v-y[i]);
function mul(x,y) {
  if (x.length === 1) return [x[0]*y[0]];
  const h = x.length/2;
  const a=x.slice(0,h), b=x.slice(h), c=y.slice(0,h), d=y.slice(h);
  return [...sub(mul(a,c), mul(conj(d),b)), ...add(mul(d,a),mul(b,conj(c)))];
}
function expand(q) {
  const out = Array(16).fill(0);
  support.forEach((idx,i)=>out[idx]=q[i]);
  return out;
}
let peakError = 0;
for (const theta of [0, 1, 20, 45, 65, 89, 90]) {
  const {a,b} = reset({width:1,height:1,twist:theta});
  const u = expand([a,b,0,0,b,0,0,0]);
  for (let test=0;test<50;test++) {
    const q=Float64Array.from(support,(_,i)=>Math.sin((test+1)*(i+2)*3.221));
    const original=expand(q), m=.16*test-.87, n=.57-test*.12;
    const expected = mul(mul(mul(original,u),original),conj(u));
    expected[0]+=m; expected[1]+=n;
    step(q,a,b,m,n);
    expand(q).forEach((value,i) => {
      const err = Math.abs(value-expected[i]);
      peakError = Math.max(err,peakError);
      assert.ok(err < 2e-13, 'basis '+i+', twist '+theta+', case '+test+': error '+err);
    });
  }
}
console.log('350 comparisons to the full 16-coordinate product passed. Peak absolute error',peakError);
for (const twist of [0,45,65,90]) {
  const config={width:160,height:100,twist,yaw:15,pitch:86,zoom:1.36};
  const left=reset(config), right=reset(config);
  accumulate(left,16384); accumulate(right,8192); accumulate(right,8192);
  assert.ok(left.hits>500);
  assert.equal(left.samples,16384);
  const image=paint(left);
  assert.equal(image.length,160*100*4);
  assert.ok(image.some((v,i)=>i%4===1 && v>100));
  assert.deepEqual(paint(right),image);
  left.palette='iris';
  assert.notDeepEqual(paint(left),image);
  assert.equal(left.samples,16384);
}
console.log('Progressive rendering, batching, recoloring and endpoints passed.');

// Exercise the worker message contract without a browser or real timers.
const fs=require('node:fs'), vm=require('node:vm');
const timers=new Set(), frames=[];
let time=0;
const self={postMessage(frame,transfers){
  frames.push(structuredClone(frame,{transfer:transfers}));
}};
const scope={self, performance:{now:()=>time+=20},
  setTimeout(fn){timers.add(fn);return fn;},
  clearTimeout(fn){timers.delete(fn);}};
vm.runInNewContext(fs.readFileSync(require.resolve('../web/engine.js'),'utf8'),scope);
function runNext(){
  assert.equal(timers.size,1);
  const fn=[...timers][0];
  timers.delete(fn); fn();
}
const send=(type,id,params={})=>self.onmessage({data:{type,id,...params}});
send('render',10,{width:120,height:98});
send('render',11,{width:120,height:98,paused:true});
runNext();
assert.equal(frames.length,1);
assert.equal(frames[0].id,11);
assert.equal(frames[0].pixels.length,120*98*4);
assert.equal(timers.size,0);
send('recolor',10,{palette:'iris'});
assert.equal(frames.length,1);
send('recolor',11,{palette:'iris'});
assert.equal(frames[1].samples,frames[0].samples);
assert.notDeepEqual(frames[0].pixels,frames[1].pixels);
send('resume',11);
runNext();
assert.ok(frames[2].samples>frames[1].samples);
send('pause',11);
assert.equal(timers.size,0);
console.log('Worker coalescing, transfer, stale commands, pause and resume passed.');
