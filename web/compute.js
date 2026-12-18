// Device setup and a one-step sedenion comparison on the selected adapter.
'use strict';
const OrbitDevice = (() => {
  async function connect(){
    if(!globalThis.isSecureContext)throw Error('WebGPU needs HTTPS or localhost.');
    if(!navigator.gpu)throw Error('This browser does not expose WebGPU.');
    const a=await navigator.gpu.requestAdapter({powerPreference:'high-performance'}) ||
            await navigator.gpu.requestAdapter();
    if(!a)throw Error('No WebGPU adapter was available.');
    const device=await a.requestDevice();
    const info=a.info||{};
    return {device, label:[info.vendor,info.description||info.architecture].filter(Boolean).join(' ')||'Default adapter',software:!!(info.isFallbackAdapter||a.isFallbackAdapter)};
  }
  async function shader(device,code,label){
    // Isolate errors in an optional diagnostic shader from the active view.
    // Pop synchronously before yielding so parallel compiles cannot overlap.
    device.pushErrorScope('validation');
    let mod,validation;
    try{mod=device.createShaderModule({label,code})}
    finally{validation=device.popErrorScope()}
    const failure=await validation;
    if(mod.getCompilationInfo){
      const errors=(await mod.getCompilationInfo()).messages.filter(x=>x.type==='error');
      if(errors.length)throw Error(label+' line '+errors[0].lineNum+' · '+errors[0].message);
    }
    if(failure)throw Error(label+' · '+failure.message);
    return mod;
  }
  async function verify(device,code,vector){
    const label='Sedonibruht orbit step';
    const module=await shader(device,code,label);
    const pipeline=await device.createComputePipelineAsync({
      label,layout:'auto',compute:{module,entryPoint:'orbit_step'}
    });
    const U=GPUBufferUsage,allocated=[];
    function buffer(size,usage){
      const b=device.createBuffer({size,usage,label});
      allocated.push(b);
      return b;
    }
    try{
      const src=new Float32Array(vector.src),cfg=new Uint32Array(vector.cfg);
      const bytes=vector.expected.length*4;
      const input=buffer(src.byteLength,U.STORAGE|U.COPY_DST);
      const output=buffer(bytes,U.STORAGE|U.COPY_SRC);
      const config=buffer(cfg.byteLength,U.STORAGE|U.COPY_DST);
      const result=buffer(bytes,U.COPY_DST|U.MAP_READ);
      device.queue.writeBuffer(input,0,src);
      device.queue.writeBuffer(config,0,cfg);
      const bind=device.createBindGroup({label, layout:pipeline.getBindGroupLayout(0),
        entries:[input,output,config].map((b,binding)=>({binding,resource:{buffer:b}}))});
      const encoder=device.createCommandEncoder({label});
      const pass=encoder.beginComputePass({label});
      pass.setPipeline(pipeline);pass.setBindGroup(0,bind);
      pass.dispatchWorkgroups(vector.groups);pass.end();
      encoder.copyBufferToBuffer(output,0,result,0,bytes);
      device.queue.submit([encoder.finish()]);
      await result.mapAsync(GPUMapMode.READ);
      const actual=new Float32Array(result.getMappedRange().slice(0));
      result.unmap();
      if(actual.length!==vector.expected.length)throw Error('Incomplete orbit result');
      let peak=0;
      for(let i=0;i<actual.length;i++){
        const error=Math.abs(actual[i]-vector.expected[i]);
        if(!(error<=vector.tolerance))throw Error('Orbit step differs at coordinate '+i);
        peak=Math.max(peak,error);
      }
      return {peak,count:actual.length};
    }finally{for(const b of allocated)b.destroy()}
  }
  return {connect,shader,verify};
})();
if(typeof module!=='undefined')module.exports=OrbitDevice;
