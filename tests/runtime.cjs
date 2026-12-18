'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const {chooseBatch}=require('../web/renderer.js');
const {orbitGeometry}=require('../web/geometry.js');
const {reset,accumulate,paint}=require('../web/engine.js');
const OrbitDevice=require('../web/compute.js');
const text=file=>fs.readFileSync(require.resolve('../web/'+file),'utf8');
const page=text('index.html');
assert(page.includes(text('engine.js')));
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
  const code=text('../orbit/kernel.wgsl');
  const vector=JSON.parse(text('../orbit/vector.json'));
  assert(page.includes('const orbitCode='+JSON.stringify(code)));
  assert(page.includes('const orbitVector='+JSON.stringify(vector)));
  const answer=Float32Array.from(vector.expected);
  const outputs=[],sent=[];
  let disposed=0;
  const testDevice={
    pushErrorScope(){},popErrorScope:async()=>null,
    createShaderModule(spec){assert.equal(spec.code,code);return {}},
    createComputePipelineAsync:async({compute})=>{
      assert.equal(compute.entryPoint,'orbit_step');
      assert(code.includes('fn '+compute.entryPoint+'('));
      return {getBindGroupLayout:()=>({})};
    },
    createBuffer({size}){
      return {size,destroy(){disposed++},mapAsync:async()=>{},unmap(){},getMappedRange(){return answer.buffer}};
    },
    createBindGroup({entries}){
      assert.deepEqual(entries.map(x=>x.resource.buffer.size),[vector.src.length*4,answer.byteLength,vector.cfg.length*4]);
      return {};
    },
    createCommandEncoder(){return {
      beginComputePass(){return {setPipeline(){},setBindGroup(){},dispatchWorkgroups(n){outputs.push(n)},end(){}}},
      copyBufferToBuffer(a,b,c,d,n){assert.equal(n,answer.byteLength)},finish(){}
    }},
    queue:{writeBuffer(b,offset,data){sent.push(Array.from(data))},submit(){}}
  };
  global.GPUBufferUsage={STORAGE:1,COPY_DST:2,COPY_SRC:4,MAP_READ:8};
  global.GPUMapMode={READ:1};
  const info=await OrbitDevice.verify(testDevice,code,vector);
  assert.equal(info.count,96);
  assert.deepEqual(sent,[Array.from(Float32Array.from(vector.src)),vector.cfg]);
  assert.deepEqual(outputs,[vector.groups]);
  answer[1]=NaN;
  await assert.rejects(OrbitDevice.verify(testDevice,code,vector),/differs at/);
  assert.equal(disposed,8);
  delete global.GPUBufferUsage;
  delete global.GPUMapMode;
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
  const ctx={OrbitColour:require('../web/colour.js'),OrbitDevice,performance,clearTimeout,navigator:{gpu:{getPreferredCanvasFormat:()=>'rgba8unorm'}},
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
  console.log('WebGPU mock covered the orbit step, reference comparison and rendering commands.');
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
