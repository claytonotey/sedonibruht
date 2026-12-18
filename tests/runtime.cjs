'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const {chooseBatch}=require('../web/renderer.js');
const {orbitGeometry}=require('../web/geometry.js');
const {reset,accumulate,paint}=require('../web/engine.js');
const SpiralGPU=require('../web/compute.js');
const text=file=>fs.readFileSync(require.resolve('../web/'+file),'utf8');
const page=text('index.html');
assert(page.includes(text('engine.js'))&&page.includes(text('registry.js')));
assert(page.includes(text('controller.js'))&&page.includes(text('renderer.js')));
assert(!/\bsrc\s*=\s*["'](?:https?:)?\/\//i.test(page));
for(const steps of [84,128,256,512]){
  let batch=4096;
  for(const cost of [...Array(48).fill(1),...Array(48).fill(250)]){
    batch=chooseBatch(steps,batch,cost,50);
    assert(batch>=256&&batch%64===0&&batch*steps*500<2**32);
  }
  assert.equal(batch,256);
}
const cfg={width:156,height:97,twist:65,yaw:15,pitch:86,zoom:1.36,x:0,y:0,palette:'lagoon',hz:20};
for(let plane=0;plane<8;plane++)for(let axis=0;axis<7;axis++){
  const s=reset({...cfg,plane,axis});
  assert.equal(s.interval,50);
  for(const basis of ['u','px','py','sx','sy'])assert(Math.abs(Math.hypot(...s.geom[basis])-1)<1e-11);
  accumulate(s,1024);
  assert(s.all.every(Number.isFinite));
  assert.equal(paint(s).length,4*cfg.width*cfg.height);
}
const f=reset(cfg),g=reset(cfg);g.full=true;
accumulate(f,4096);accumulate(g,4096);
assert(Math.abs(f.hits-g.hits)<f.hits*.01);
console.log('Display bounds, sample budgets, 56 plane/direction combinations and default 20 Hz passed.');

async function run(){
  // Verify the host side of rendering and command encoding. No GPU
  // instructions are evaluated in this section.
  const registry=vm.runInNewContext(text('registry.js')+'\nkernelRegistry');
  const verify=new SpiralGPU.Executor(null,registry);
  let count=0;
  for(const [key,entry] of Object.entries(registry)){
    const v=entry.vector;
    verify.run=async(name,src,len,cfg,n)=>{
      assert.equal(name,key);assert.equal(src.length,v.src.length);assert.equal(len,v.expected.length);
      assert.equal(cfg.length,v.cfg.length);assert.equal(n,v.groups);
      return Float32Array.from(v.expected);
    };
    count+=(await verify.verify(key)).count;
    verify.run=async()=>Float32Array.of(NaN);
    await assert.rejects(verify.verify(key),/differs at/);
  }
  assert.equal(count,1212);
  const dispatched=[],bindings=[],frames=[];
  const pipeline={getBindGroupLayout:()=>({})};
  const device={
    pushErrorScope(filter){assert.equal(filter,'validation')},popErrorScope:async()=>null,
    createShaderModule:()=>({}),createComputePipelineAsync:async()=>pipeline,createRenderPipelineAsync:async()=>pipeline,
    createBindGroup({entries}){bindings.push(entries.map(b=>b.binding));return {}},
    createBuffer({size}){return {size,destroy(){}}},
    createCommandEncoder(){
      const pass={setPipeline(){},setBindGroup(){},end(){},dispatchWorkgroups(n){dispatched.push(n)},draw(n){assert.equal(n,3)}};
      return {beginRenderPass:()=>pass,beginComputePass:()=>pass,clearBuffer(){},finish(){}};
    },
    queue:{writeBuffer(b,offset,data){assert.equal(b.size,data.byteLength);assert([16,1136].includes(b.size))},submit(){},async onSubmittedWorkDone(){}}
  };
  const canvas={getContext:()=>({configure(){},unconfigure(){},getCurrentTexture:()=>({createView:()=>({})})})};
  const ctx={OrbitColour:require('../web/colour.js'),SpiralGPU,performance,clearTimeout,navigator:{gpu:{getPreferredCanvasFormat:()=>'rgba8unorm'}},
    document:{hidden:false},GPUBufferUsage:{UNIFORM:1,STORAGE:2,COPY_DST:4},orbitGeometry,orbitPalettes:{lagoon:Array(5).fill([1,2,3])}};
  const GPU=vm.runInNewContext(text('renderer.js')+'\nOrbitGPU',ctx);
  const gpu=new GPU(device,canvas,x=>frames.push(x),assert.fail);
  gpu.schedule=()=>{};
  await gpu.init('mock');
  gpu.postMessage({...cfg,id:10,type:'render',paused:true});await gpu.draw();
  assert.deepEqual(JSON.parse(JSON.stringify(bindings)),[[0,1,10],[0,1,2],[0,2,3],[0,3,4,5],[0,5,6],[0,7,8,9]]);
  assert.deepEqual(dispatched,[64,119,119,119,1]);
  gpu.postMessage({id:10,type:'recolor',palette:'lagoon'});await gpu.draw();
  assert.equal(frames.length,2);assert.equal(frames[1].samples,4096);assert.equal(dispatched.length,5);
  gpu.stop();assert(gpu.dead);
  console.log('WebGPU mock covered all five packet layouts, reference comparison and rendering commands.');
}
run().catch(e=>{console.error(e);process.exitCode=1});
for(const name of ['gpuCanvas','cpuCanvas'])assert(page.includes('id="'+name+'" width="900" height="900"'));
assert(!page.includes('id="quality"')&&!page.includes('devicePixelRatio'));
const screen=text('screen.js');
assert(screen.includes('const SIZE=900,HZ=20;'));
const pushed=[];
const env={location:{pathname:'/'},document:{hidden:false,getElementById:()=>({getContext(){}})},state:{},mock:{postMessage:m=>pushed.push(m)}};
vm.createContext(env);
vm.runInContext(screen+'\nworker=mock;',env);
for(const size of [320,720,900,1440,3840]){
  for(const pixelRatio of [1,1.5,2,3]){
    Object.assign(env,{innerWidth:size,innerHeight:720,devicePixelRatio:pixelRatio});
    env.render();
    const msg=pushed.at(-1);
    assert.deepEqual([msg.width,msg.height,msg.hz],[900,900,20]);
  }
}
console.log('Fixed 900 × 900 rendering verified across sizes and pixel ratios.');
