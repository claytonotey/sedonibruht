'use strict';
// Every candidate is identified by a counter. Its CDF, affine sampling
// frame and counter regenerate the same 16D parameter after a camera edit.
// This avoids storing either full 16D paths or a growing array of seeds.
const OrbitSeeds=(()=>{
  const block=4096,capacity=64*block;
  const empty=new Float32Array([0,0,1,1]);
  function uniform(x){
    x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);
    return ((x^(x>>>16))>>>8)/16777216;
  }
  let oval;
  // Equi-potential outline of the exterior Mandelbrot map. The distribution
  // is piecewise uniform in area via integrated fan-triangle areas.
  function contour(){
    if(oval)return oval;
    function potential(a,b){
      let x=a,y=b,s=1;
      for(let i=0;i<16;i++){
        const n=x*x+y*y;
        if(n>1e20)return .5*s*Math.log(n);
        const u=x*x-y*y+a;y=2*x*y+b;x=u;s*=.5;
      }
      return .5*s*Math.log(Math.max(1,x*x+y*y));
    }
    const data=new Float32Array(512*4);
    for(let i=0;i<512;i++){
      const a=2*Math.PI*i/512,x=Math.cos(a),y=Math.sin(a);
      let lo=0,hi=4;
      for(let k=0;k<42;k++){
        const r=(hi+lo)*.5;
        if(potential(-.5+r*x,r*y)<.65)lo=r;else hi=r;
      }
      data[4*i]=lo*x;data[4*i+1]=lo*y;
    }
    let total=0,fit=0;
    for(let i=0;i<data.length;i+=4){
      const j=(i+4)%data.length;
      const area=data[i]*data[j+1]-data[i+1]*data[j];
      data[i+3]=total+=area;
      fit=Math.max(fit,.5*(Math.abs(data[i]-data[j])+Math.abs(data[i+1]-data[j+1]))/area);
    }
    for(let i=3;i<data.length;i+=4)data[i]/=total;
    data[data.length-1]=1;
    return oval={data,scale:1.2*fit};
  }
  function luminance(image,n){
    const a=new Float32Array(n*n),{width,height,data}=image;
    if(!(width>0&&height>0&&width<=512&&height<=512&&data?.length===width*height*4))throw Error('Invalid seed image.');
    for(let j=0;j<n;j++){
      const row=Math.floor((j+.5)*height/n)*width;
      for(let i=0;i<n;i++){
        const k=4*(row+Math.floor((i+.5)*width/n));
        a[j*n+i]=(.2126*data[k]+.7152*data[k+1]+.0722*data[k+2])*data[k+3]/65025;
      }
    }
    return a;
  }
  function detail(a,n,sobel){
    const d=new Float32Array(n*n);
    if(sobel){
      for(let y=0;y<n;y++)for(let x=0;x<n;x++){
        const t=Math.max(0,y-1)*n,b=Math.min(n-1,y+1)*n,m=y*n,l=Math.max(0,x-1),r=Math.min(n-1,x+1);
        const gx=a[t+r]+2*a[m+r]+a[b+r]-a[t+l]-2*a[m+l]-a[b+l];
        const gy=a[b+l]+2*a[b+x]+a[b+r]-a[t+l]-2*a[t+x]-a[t+r];
        d[m+x]=Math.sqrt(gx*gx+gy*gy);
      }
    }else{
      // Information gain of four 4×4 quadrants in a sliding 8×8 window,
      // with the same fixed 32 intensity bins used by the desktop viewer.
      const table=Float64Array.from({length:65},(_,i)=>i===0?0:i*Math.log2(i));
      const hist=new Uint8Array(5*32),bins=Uint8Array.from(a,x=>Math.min(31,Math.floor(32*x+1e-6)));
      for(let y=0;y<n;y++)for(let x=0;x<n;x++){
        const x0=Math.max(0,Math.min(n-8,x-4)),y0=Math.max(0,Math.min(n-8,y-4));
        let delta=0;
        hist.fill(0);
        for(let j=0;j<8;j++)for(let i=0;i<8;i++){
          const k=bins[(y0+j)*n+x0+i],q=32+(j&4)*16+(i&4)*8+k;
          const total=hist[k]++,part=hist[q]++;
          delta+=table[part+1]-table[part]-table[total+1]+table[total];
        }
        d[y*n+x]=Math.max(0,2+delta/64);
      }
    }
    return d;
  }
  class Images{
    constructor(message){
      this.rgb=message.image&&luminance(message.image,512);
      this.map=message.depth&&luminance(message.depth,512);
      if(this.map){
        let lo=Infinity,hi=-Infinity;
        for(const value of this.map){lo=Math.min(lo,value);hi=Math.max(hi,value)}
        for(let i=0;i<this.map.length;i++)this.map[i]=hi===lo ? .5 :(this.map[i]-lo)/(hi-lo);
      }
    }
    atlas(v){
      const level=Math.min(9,Math.max(0,v.imageLevel??6)),stride=512>>level;
      const mix=this.map?(this.rgb?Math.max(0,Math.min(1,v.depthMix??.5)):1):0;
      const invert=!!v.invertDepth,sobel=v.useSobel!==false;
      const key=[level,mix,invert,sobel].join(',');
      if(key===this.key)return this.data;
      if(this.rgb&&this.sobel!==sobel){
        this.sobel=sobel;this.detail=detail(this.rgb,512,sobel);
      }
      const depth=new Float32Array(1<<(2*level));
      let avg=0,mean=0;
      for(let k=0;k<512*512;k++){
        avg+=this.detail?.[k]||0;
        if(!this.map)continue;
        const i=(Math.floor((k>>9)/stride)<<level)+Math.floor((k&511)/stride);
        const z=invert?1-this.map[k]:this.map[k];
        depth[i]+=z/(stride*stride);mean+=z;
      }
      avg/=512*512;mean/=512*512;
      const cells=new Float32Array(512*512*4);
      let sum=0;
      for(let y=0;y<512;y++)for(let x=0;x<512;x++){
        const i=512*y+x,j=4*i,d=depth[(Math.floor(y/stride)<<level)+Math.floor(x/stride)];
        const mass=.02+.98*((1-mix)*(avg>0?this.detail[i]/avg:1)+mix*(mean>0?d/mean:1));
        cells[j]=x/512;cells[j+1]=y/512;cells[j+2]=1/512;cells[j+3]=sum+=mass;
      }
      for(let i=3;i<cells.length;i+=4)cells[i]/=sum;
      cells[cells.length-1]=1;
      this.key=key;
      return this.data=cells;
    }
  }
  function source(v,g,images){
    let domain=v.domain|0;
    if(domain===4&&!(images?.rgb||images?.map))domain=0;
    let atlas=empty,sx=g.sx,sy=g.sy,c0=g.c0||Array(16).fill(0);
    if(domain===3||domain===4){
      const image=domain===4;
      const span=g.span||2.9/v.zoom;
      const k=image?span:span*contour().scale;
      atlas=image?images.atlas(v):contour().data;
      const right=g.px.map(x=>x*k),down=g.py.map(y=>-y*k);
      sx=image?right:down;sy=image?down:right;
      c0=g.center||c0;
    }
    return {domain,atlas,sx,sy,c0};
  }
  // Desktop dynamics. A lower bound of zero occurs on the annihilator
  // direction. Such paths may return after a large excursion and must be
  // followed to the horizon, subject to a numerical stop before overflow.
  function policy(v,g,source){
    const native=v.scene>0;
    const radius2=[4,16,64][v.radiusIndex|0]||4;
    if(!native)return {skip:2,min:6,lower:g.square?1:0,cut:g.square?radius2:radius2*2.5e9};
    const classic=!g.q0.some(Boolean)&&!g.c0.some(Boolean)&&g.sx[0]===1&&g.sy[1]===1&&radius2===4;
    const u=g.u,core=[u,g.q0,source.c0,source.sx,source.sy].every(row=>row.every((v,i)=>!(i&4)||!v));
    const sig2=u[0]**2+u[8]**2+u[9]**2+(Math.abs(u[1])-Math.abs(u[10]))**2;
    const m=g.square?1:(core?1:sig2*Math.sqrt(sig2))*.999996;
    const lower=m>1e-14?m:0;
    return {skip:0,min:g.square&&!classic?31:1,lower,cut:lower?radius2:1e30};
  }
  function seedUV(source,sid,uv){
    const d=source.domain,x=uniform(sid^0x490eb3d9),y=uniform(sid^0x35a86f27);
    if(d===0){
      uv[0]=-2.1+3.45*x;uv[1]=-1.65+3.3*y;
    }else if(d<3){
      const a=2*x-1,b=2*y-1,first=Math.abs(a)>Math.abs(b);
      const r=(d===1?1.692568751:2)*(first?a:b);
      const phi=first?Math.PI/4*b/a:b!==0?Math.PI/2-Math.PI/4*a/b:0;
      uv[0]=(d===1?-.5:0)+r*Math.cos(phi);uv[1]=r*Math.sin(phi);
    }else{
      const cells=source.atlas,z=uniform(sid^0x15825287);
      let lo=0,hi=cells.length/4-1;
      while(lo<hi){
        const mid=(lo+hi)>>>1;
        if(z>=cells[4*mid+3])lo=mid+1;else hi=mid;
      }
      const i=4*lo;
      if(d===3){
        const j=(i+4)%cells.length,r=Math.sqrt(x);
        uv[0]=r*(cells[i]+y*(cells[j]-cells[i]));
        uv[1]=r*(cells[i+1]+y*(cells[j+1]-cells[i+1]));
      }else{
        uv[0]=cells[i]+cells[i+2]*x-.5;uv[1]=cells[i+1]+cells[i+2]*y-.5;
      }
    }
    return uv;
  }
  // Reorder complete blocks only. A partial tail must never duplicate a
  // candidate or bring a future ID into a frozen population.
  function schedule(source,g,base,n,order,viewStarts=[]){
    const ids=Array.from({length:Math.floor(n/block)},(_,i)=>i);
    if(order===2)ids.reverse();
    if(order===1&&viewStarts.length){
      // Most recently generated view first, then oldest-to-newest within
      // the selected view. Truncation of the ring drops older boundaries.
      const epoch=ids.map(i=>viewStarts.findIndex(x=>x<=base+i*block));
      ids.sort((a,b)=>(epoch[a]<0?Infinity:epoch[a])-(epoch[b]<0?Infinity:epoch[b]));
    }
    if(order===0&&ids.length>1){
      const uv=[0,0];
      const score=ids.map(i=>{
        let result=0;
        for(let j=0;j<12;j++){
          seedUV(source,base+i*block+331*j,uv);
          let d2=0;
          for(let l=0;l<16;l++){
            const q=source.c0[l]+uv[0]*source.sx[l]+uv[1]*source.sy[l]-(g.center?.[l]||0);
            d2+=q*q;
          }
          result+=1/(.01+d2);
        }
        return result;
      });
      ids.sort((a,b)=>score[b]-score[a]);
    }
    const offsets=new Uint32Array(64);
    for(let i=0;i<64;i++)offsets[i]=base+(ids[i]??i)*block;
    return offsets;
  }
  class Population{
    constructor(){this.count=0;this.base=0;this.held=null;this.images=null;this.starts=[]}
    image(m){this.images=new Images(m);this.held=null;this.source=null}
    freeze(){
      if(!this.source||!this.count||this.held)return;
      const total=Math.max(this.count,this.finishing||0),n=Math.min(capacity,total);
      this.held={source:this.source,size:n,base:this.base+total-n};
    }
    thaw(){
      this.held=null;
      if(this.count<this.target){
        // An early thaw continues the pending permutation first.
        this.finishing=this.target;
      }
      this.target=0;
    }
    reset(v,g,initial){
      const requested=v.paused||(Number.isFinite(v.reverse)&&v.reverse>=0&&v.reverse<=1);
      this.freeze();
      const current=source(v,g,this.images);
      if(this.held&&(this.held.source.domain!==current.domain||this.held.source.atlas!==current.atlas))
        this.held=null;
      if(requested&&!this.held)this.held={source:current,size:Math.min(capacity,initial),base:0};
      this.source=requested?this.held.source:current;
      this.count=0;this.base=this.held?.base||0;
      const n=this.held?.size||0;
      this.target=requested?n:0;this.finishing=requested?0:n;
      if(!n)this.starts=[];
      this.offsets=schedule(this.source,g,this.base,n,v.renderOrder|0,this.starts);
      this.replay=!!n;
      if(!requested){
        const next=this.base+n;
        this.starts=[next,...this.starts.filter(x=>x>=this.base&&x<next)].slice(0,64);
        this.held=null;
      }
    }
    get pending(){return this.target>this.count}
    get retained(){return this.held?.size||Math.min(capacity,Math.max(this.count,this.finishing))}
    batch(n){
      if(this.target)return Math.min(n,Math.max(0,this.target-this.count));
      if(this.finishing>this.count)return Math.min(n,this.finishing-this.count);
      this.replay=false;return n;
    }
  }
  return {uniform,capacity,Images,source,policy,seedUV,schedule,Population,contour};
})();
// END_SHARED_SAMPLING
async function loadOrbitImage(file){
  if(!file||!file.size||file.size>64*1024*1024)throw new Error('Choose a local image up to 64 MiB.');
  if(/svg/i.test(file.type)||/\.svgz?$/i.test(file.name))throw new Error('Choose a PNG, JPEG or WebP image.');
  let image;
  try{
    image=await createImageBitmap(file);
    const scale=Math.min(1,512/Math.max(image.width,image.height));
    const c=document.createElement('canvas');
    c.width=Math.max(1,Math.round(image.width*scale));c.height=Math.max(1,Math.round(image.height*scale));
    const ctx=c.getContext('2d');
    ctx.drawImage(image,0,0,c.width,c.height);
    return {width:c.width,height:c.height,data:ctx.getImageData(0,0,c.width,c.height).data};
  }finally{image?.close()}
}
function chooseBatch(steps,prev,ms,budget){
  // An atomically accumulated u32 can never see more than this much weight,
  // even if every plotted sample in this batch falls in one pixel.
  const cap=Math.min(65536,Math.floor(4000000000/(500*steps)/64)*64);
  const factor=Math.max(.5,Math.min(1.55,(budget*.63)/Math.max(1,ms)));
  return Math.max(256,Math.min(cap,64*Math.round(prev*(.7+.3*factor)/64)));
}
class OrbitGPU {
  constructor(device,canvas,frame,onerror){
    this.d=device;this.canvas=canvas;this.frame=frame;this.error=onerror;
    this.context=canvas.getContext('webgpu');
    if(!this.context)throw Error('No WebGPU canvas context');
    this.format=navigator.gpu.getPreferredCanvasFormat();
    this.pipes={};this.bind={};this.bufs=[];this.count=4096;
    this.dead=false;this.running=false;this.busy=false;this.last=-1e6;
    this.population=new OrbitSeeds.Population();
    this.defs=[['trace',[0,1,10]],['accumulate',[0,1,2]],['blurRows',[0,2,3]],['blurColumns',[0,3,4,5]],['gain',[0,5,6]],['present',[0,7,8,9]]];
  }
  async init(code){
    const d=this.d;
    const module=await OrbitDevice.shader(d,code,'Sedenion renderer');
    await Promise.all(this.defs.map(async ([entry])=>{
      this.pipes[entry]=entry==='present'?await d.createRenderPipelineAsync({
        label:'Orbit density',layout:'auto',vertex:{module,entryPoint:'fullscreen'},
        fragment:{module,entryPoint:'present',targets:[{format:this.format}]}
      }):await d.createComputePipelineAsync({label:entry,layout:'auto',compute:{module,entryPoint:entry}});
    }));
    this.context.configure({device:d,format:this.format,alphaMode:'opaque'});
  }
  allocate(w,h){
    const d=this.d,U=GPUBufferUsage,n=w*h;
    if(n*24>Math.min(d.limits?.maxStorageBufferBindingSize||134217728,d.limits?.maxBufferSize||268435456))
      throw Error('The graphics adapter cannot hold the requested orbit history.');
    if(this.w!==w||this.h!==h){
      this.release();
      this.w=this.canvas.width=w;this.h=this.canvas.height=h;
      this.blocks=Math.ceil(n/128);
      const sizes=[1136,n*24,n*24,n*24,n*24,this.blocks*4,4];
      this.renderBytes=sizes.reduce((a,b)=>a+b,0);
      for(let i=0;i<sizes.length;i++){
        this.bufs.push(d.createBuffer({size:sizes[i],usage:U.COPY_DST|(i?U.STORAGE:U.UNIFORM),label:'Orbit data '+i}));
      }
    }
    const atlas=this.population.source.atlas;
    if(this.atlas===atlas)return;
    this.lookup?.destroy();this.atlas=atlas;
    this.lookup=d.createBuffer({size:atlas.byteLength,usage:U.COPY_DST|U.STORAGE,label:'Seed distribution'});
    d.queue.writeBuffer(this.lookup,0,atlas);
    const arr=[...this.bufs,this.bufs[2],this.bufs[4],this.bufs[6],this.lookup];
    for(const [name,idx] of this.defs){
      this.bind[name]=d.createBindGroup({layout:this.pipes[name].getBindGroupLayout(0),label:name,
        entries:idx.map(binding=>({binding,resource:{buffer:arr[binding]}}))});
    }
  }
  release(){
    this.lookup?.destroy();this.lookup=this.atlas=null;
    for(const b of this.bufs)b.destroy();this.bufs=[];this.bind={};
  }
  stop(){this.dead=true;clearTimeout(this.timer);this.release();this.context.unconfigure()}
  postMessage(m){
    if(this.dead)return;
    if(m.type==='image'){
      // Do not switch an active dispatch's resource until the next render.
      this.nextImage=m;return;
    }
    if(m.type==='render'){
      if(this.nextImage){this.population.image(this.nextImage);this.nextImage=null}
      this.v={...m};this.geom=orbitGeometry(m);this.clear=true;this.recolor=false;
      this.population.reset(m,this.geom,this.count);
      this.rateCount=0;this.samples=0;this.running=!m.paused&&!this.population.target;
    }else if(!this.v||m.id!==this.v.id)return;
    else if(m.type==='pause'){this.running=false;this.population.freeze()}
    else if(m.type==='resume'){this.population.thaw();this.running=true}
    else if(m.type==='recolor'){
      const {type,id,...color}=m;
      Object.assign(this.v,color);this.recolor=true;
    }
    this.schedule();
  }
  get needsFrame(){return this.running||this.clear||this.recolor||this.population.pending}
  schedule(){
    if(this.dead||this.busy||this.timer||document.hidden||!this.needsFrame)return;
    this.timer=setTimeout(()=>{this.timer=0;this.draw().catch(e=>{if(!this.dead)this.error(e)})},
      Math.max(0,this.last+1000/this.v.hz-performance.now()));
  }
  uniform(batch,decay){
    const g=this.geom,n=this.v,bytes=new ArrayBuffer(1136),ui=new Uint32Array(bytes),fl=new Float32Array(bytes);
    const pop=this.population,s=pop.source;
    const rate=this.rateCount/(g.mag*g.mag);
    const radius=Math.min(10,Math.floor(1.22/Math.sqrt(rate)+.83));
    const reverse=Number.isFinite(n.reverse)&&n.reverse>=0&&n.reverse<=1?n.reverse:-1;
    const bits=Math.min(16384,Math.floor(4000000000/(Math.max(1,batch)*g.steps)));
    const policy=OrbitSeeds.policy(n,g,s);
    ui.set([this.w,this.h,batch,(pop.count-batch)>>>0,g.steps,radius,g.square?1:0,this.blocks]);
    fl.set([g.scale,g.cx,g.cy0,rate,radius ? .54*rate/(rate+1.1) : 1,decay,policy.lower,0],8);
    let i=16;
    for(const vec of [g.q0,g.u,s.sx,s.sy,g.px,g.py,g.pz,g.pw,s.c0]){fl.set(vec,i);i+=16}
    ui.set([s.domain,s.atlas.length/4,pop.base,pop.replay?1:0],i);i+=4;
    fl.set([g.z,g.w,g.sigma,g.thickness],i);i+=4;
    ui.set([g.depthMode,g.slabMode,policy.skip,policy.min],i);i+=4;
    fl.set([policy.cut,reverse,bits,g.steps+32],i);i+=4;
    ui.set(pop.offsets,i);i+=64;
    OrbitColour.pack(fl,i,n);
    return bytes;
  }
  present(enc){
    const pass=enc.beginRenderPass({colorAttachments:[{view:this.context.getCurrentTexture().createView(),loadOp:'clear',storeOp:'store',clearValue:[0,0,0,1]}]});
    pass.setPipeline(this.pipes.present);pass.setBindGroup(0,this.bind.present);pass.draw(3);pass.end();
  }
  capture(){
    if(!this.w)return;
    const enc=this.d.createCommandEncoder();this.present(enc);this.d.queue.submit([enc.finish()]);
  }
  async draw(){
    if(this.dead||this.busy||document.hidden||!this.needsFrame)return;
    this.busy=true;
    const d=this.d,n=this.v,start=this.last=performance.now(),id=n.id,pop=this.population;
    this.allocate(n.width,n.height);
    const enc=d.createCommandEncoder({label:'Sedonibruht frame'});
    const initial=this.clear;
    if(initial){enc.clearBuffer(this.bufs[1]);enc.clearBuffer(this.bufs[2])}
    this.clear=this.recolor=false;
    const steps=this.geom.steps;
    const max=Math.min(this.count,Math.floor(4000000000/(steps*500)/64)*64);
    const batch=(initial||this.running||pop.pending)?pop.batch(max):0;
    const decay=this.rateCount>=134217728&&batch ? .5 : 1;
    pop.count+=batch;this.samples=pop.count;this.rateCount=this.rateCount*decay+batch;
    d.queue.writeBuffer(this.bufs[0],0,this.uniform(batch,decay));
    if(batch){
      for(let i=0;i<5;i++){
        const entry=this.defs[i][0];
        const pass=enc.beginComputePass({label:entry});
        pass.setPipeline(this.pipes[entry]);pass.setBindGroup(0,this.bind[entry]);
        pass.dispatchWorkgroups(i===0?Math.ceil(batch/64):i===4?1:this.blocks);pass.end();
      }
    }
    this.present(enc);d.queue.submit([enc.finish()]);
    const info={id,samples:pop.count,width:n.width,height:n.height,retained:pop.retained,
      frozen:!this.running,cacheBytes:this.renderBytes+this.atlas.byteLength};
    await d.queue.onSubmittedWorkDone();
    if(this.dead)return;
    info.ms=performance.now()-start;
    const budget=1000/n.hz*(1.25-.5*(n.responsiveness??.5));
    if(batch===max)this.count=chooseBatch(steps,batch,info.ms,budget);
    this.busy=false;
    this.frame(info);
    this.schedule();
  }
}
if(typeof module!=='undefined')module.exports={chooseBatch,OrbitGPU,OrbitSeeds};
