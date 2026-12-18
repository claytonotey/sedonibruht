/* Standalone WebGPU execution for Spiral. No network access, dependencies or
   global adapter. One Executor can own all pipelines for a chosen GPUDevice. */
'use strict';
const SpiralGPU = (() => {
  const pos = (n,max) => Number.isSafeInteger(n) && n>0 && n<=max;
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
  class Executor {
    constructor(device,registry){this.device=device;this.registry=registry;this.pipelines=new Map()}
    async compile(name){
      if(!Object.hasOwn(this.registry,name))throw Error('Unknown kernel '+name);
      if(!this.pipelines.has(name)){
        const pending=(async()=>{
          const module=await shader(this.device,this.registry[name].code,name);
          return this.device.createComputePipelineAsync({label:name,layout:'auto',compute:{module,entryPoint:'spiral_main'}});
        })();
        this.pipelines.set(name,pending);
      }
      return this.pipelines.get(name);
    }
    // Encode into the caller's command buffer to avoid copies between dispatches.
    async encode(name,encoder,src,dst,cfg,groups){
      if(!pos(groups,this.device.limits.maxComputeWorkgroupsPerDimension))throw RangeError('Invalid group count');
      if(src===dst||cfg===dst||cfg===src)throw Error('Expected three distinct buffers');
      const pipeline=await this.compile(name);
      const bind=this.device.createBindGroup({label:name,layout:pipeline.getBindGroupLayout(0),
        entries:[src,dst,cfg].map((buffer,binding)=>({binding,resource:{buffer}}))});
      const pass=encoder.beginComputePass({label:name});
      pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(groups);pass.end();
    }
    // Synchronous layout at the JS boundary. Use encode() for hot paths.
    async run(name,src,outputCount,cfg,groups){
      if(!(src instanceof Float32Array)||!(cfg instanceof Uint32Array))throw TypeError('Expected Float32Array and Uint32Array');
      const d=this.device,U=GPUBufferUsage,limit=Math.floor(Math.min(d.limits.maxStorageBufferBindingSize,d.limits.maxBufferSize)/4);
      if(![src.length,cfg.length,outputCount].every(n=>pos(n,limit)))throw RangeError('Invalid buffer length');
      const temp=[];
      const make=(size,usage)=>{const b=d.createBuffer({size,usage,label:name});temp.push(b);return b};
      try{
        const input=make(src.byteLength,U.STORAGE|U.COPY_DST),output=make(4*outputCount,U.STORAGE|U.COPY_SRC);
        const config=make(cfg.byteLength,U.STORAGE|U.COPY_DST),staging=make(4*outputCount,U.COPY_DST|U.MAP_READ);
        d.queue.writeBuffer(input,0,src);d.queue.writeBuffer(config,0,cfg);
        const e=d.createCommandEncoder({label:name});await this.encode(name,e,input,output,config,groups);
        e.copyBufferToBuffer(output,0,staging,0,4*outputCount);d.queue.submit([e.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const out=new Float32Array(staging.getMappedRange().slice(0));staging.unmap();return out;
      }finally{for(const b of temp)b.destroy()}
    }
    async verify(name,v=this.registry[name].vector,relative=false){
      const out=await this.run(name,new Float32Array(v.src),v.expected.length,new Uint32Array(v.cfg),v.groups);
      let peak=0;
      for(let i=0;i<out.length;i++){
        const err=Math.abs(out[i]-v.expected[i]);
        const limit=v.tolerance*(relative?Math.max(1,Math.abs(v.expected[i])):1);
        if(!(err<=limit))throw Error(name+' differs at '+i+' ('+out[i]+' vs '+v.expected[i]+')');
        peak=Math.max(peak,err);
      }
      return {peak,count:out.length};
    }
  }
  return {connect,shader,Executor};
})();
if(typeof module!=='undefined')module.exports=SpiralGPU;
