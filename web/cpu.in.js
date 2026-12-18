/* Sedonibruht — progressive orbit-density worker.
   Pack components [0, 1, 4, 5, 10, 11, 14, 15]. This set is XOR-closed.
   It includes both e4 and e15 of the annihilator pair for e1+e10.
   Same Cayley–Dickson signs and parentheses as the 2.1.9 desktop kernel,
   with JS double arithmetic and a finite viewing horizon. */
'use strict';
/* GEOMETRY */
const SPAN = 2.9;
const palettes = {
  lagoon: [[5,9,17], [24,74,122], [47,212,226], [255,179,83], [255,246,222]],
  iris:   [[9,7,20], [62,45,140], [163,128,252], [255,116,114], [255,237,225]],
  ember:  [[13,5,9], [111,24,38], [228,62,24], [255,180,52], [255,248,215]],
  silver: [[6,8,10], [55,59,64], [151,157,163], [220,224,228], [255,255,255]]
};
// q <- ((q u) q) conjugate(u) + c, u = a + b(e1+e10), c = m+n e1.
// The mixed terms in s=(q u) q are essential in this subspace.
function step(q,a,b,m,n) {
  const r=q[0], i=q[1], j=q[2], k=q[3], l=q[4], p=q[5], t=q[6], v=q[7];
  const d=2*(a*r-b*(i+l)), z=r*r+i*i+j*j+k*k+l*l+p*p+t*t+v*v;
  const w=2*b, u=b*z+w*(j*v-k*t);
  const s0=d*r-a*z, s1=d*i+u, s10=d*l+u;
  const s4=d*j-w*(i*v+k*p), s5=d*k+w*(i*t+j*p);
  const s11=d*p-w*(j*t+k*v), s14=d*t+w*(j*p+k*l), s15=d*v+w*(k*p-j*l);
  q[0]=m+a*s0+b*(s1+s10);
  q[1]=n+a*s1-b*(s0+s11);
  q[2]=a*s4+b*(s14-s5);
  q[3]=a*s5+b*(s4+s15);
  q[4]=a*s10+b*(s11-s0);
  q[5]=a*s11+b*(s1-s10);
  q[6]=a*s14-b*(s15+s4);
  q[7]=a*s15+b*(s14-s5);
}

function dot8(q,x){
  return q[0]*x[0]+q[1]*x[1]+q[2]*x[4]+q[3]*x[5]+q[4]*x[10]+q[5]*x[11]+q[6]*x[14]+q[7]*x[15];
}
function dot16(q,x){
  let v=0;for(let i=0;i<16;i++)v+=q[i]*x[i];return v;
}
function reset(msg,population=new OrbitSeeds.Population(),prior){
  const v={twist:65,yaw:15,pitch:86,zoom:1.36,x:0,y:0,palette:'lagoon',...msg};
  const {width,height}=v,geom=orbitGeometry(v),total=width*height;
  const buffers=prior?.all.length===total?prior.fields.map(b=>b.fill(0)):Array.from({length:6},()=>new Float32Array(total));
  population.reset(v,geom,512);
  const source=population.source;
  const full=!geom.fast||source.domain>=3||geom.u.some((x,i)=>x&&i!==0&&i!==1&&i!==10)||geom.u[1]!==geom.u[10]||
    geom.q0.some((x,i)=>x&&i!==0&&i!==4)||geom.q0[0]!==.22||geom.q0[4]!==.35;
  return {id:v.id,width,height,scale:geom.scale,zoom:v.zoom,palette:v.palette,a:geom.u[0],b:geom.u[1],geom,interval:1000/(v.hz||20),
    v,source,population,full,policy:OrbitSeeds.policy(v,geom,source),q16:new Float64Array(16),c16:new Float64Array(16),
    fields:buffers,all:buffers[0],late:buffers[1],scratch:prior?.all.length===total?prior.scratch:[],
    q:new Float64Array(8),pts:new Int32Array(geom.steps),weights:new Float32Array(geom.steps),
    uv:[0,0],samples:0,hits:0};
}
function accumulate(s,count) {
  const {width,height,scale,a,b,q,pts,weights,geom:g,q16,c16,source,uv,population:pop,v}=s;
  const [all,late,inverse,sum,early,squareSum]=s.fields;
  const HORIZON=g.steps;
  const {cut:cutoff,skip,min,lower}=s.policy;
  const reverse=Number.isFinite(v.reverse)&&v.reverse>=0&&v.reverse<=1?v.reverse:-1;
  const fast=!s.full;
  let hits=0;
  for(let sample=0;sample<count;sample++) {
    const pos=s.samples+sample;
    const sid=pop.replay?pop.offsets[pos>>>12]+(pos&4095):pos+pop.base;
    OrbitSeeds.seedUV(source,sid,uv);
    const m=uv[0],n=uv[1];
    if(fast){
      q[0]=g.q0[0];q[2]=g.q0[4];q[1]=q[3]=q[4]=q[5]=q[6]=q[7]=0;
    }else{
      for(let d=0;d<16;d++){c16[d]=source.c0[d]+source.sx[d]*m+source.sy[d]*n;q16[d]=g.q0[d]}
    }
    let k=0,norm=0,cut=cutoff;
    if(lower){
      const c=Math.sqrt(fast?m*m+n*n:dot16(c16,c16));
      const growth=.5000038146972656*(1+Math.sqrt(1+4*c*lower))/lower;
      cut=Math.max(cutoff,Math.min(1e30,growth*growth));
    }
    for(;k<HORIZON;k++){
      if(fast){
        step(q,a,b,m,n);
        norm=q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]+q[4]*q[4]+q[5]*q[5]+q[6]*q[6]+q[7]*q[7];
      }else{
        sedStep16(q16,c16,g.u);norm=dot16(q16,q16);
      }
      if(!(norm<=cut))break;
      pts[k]=-1;
      if(k<skip)continue;
      const x=g.cx+scale*(fast?dot8(q,g.px):dot16(q16,g.px));
      if(!(x>=0&&x<width))continue;
      const y=g.cy0-scale*(fast?dot8(q,g.py):dot16(q16,g.py));
      if(!(y>=0&&y<height))continue;
      let factor=1;
      if(g.depthMode!==2){
        const z=((fast?dot8(q,g.pz):dot16(q16,g.pz))-g.z)/g.sigma;
        if(Math.abs(z)>(g.depthMode===0?1:3))continue;
        if(g.depthMode===1)factor=Math.exp(-.5*z*z);
      }
      if(g.slabMode){
        const w=((fast?dot8(q,g.pw):dot16(q16,g.pw))-g.w)/g.thickness;
        if(Math.abs(w)>(g.slabMode===1?1:3))continue;
        if(g.slabMode===2)factor*=Math.exp(-.5*w*w);
      }
      pts[k]=(x|0)+(y|0)*width;weights[k]=factor;
    }
    if(k<min||(g.square&&k===HORIZON))continue;
    const weight=k===HORIZON&&skip ? .014 : 1;
    const lambda=g.square?Math.max(0,Math.min(HORIZON+32,k+1-Math.log2(.5*Math.log(norm)))):0;
    const position=k*(1-reverse),tail=Math.max(2,.22*k);
    for(let h=skip;h<k;h++){
      const index=pts[h];
      if(index<0||(reverse>=0&&(h+1<position||h+1>position+tail)))continue;
      const wt=weight*weights[h],scalar=g.square?lambda:h+1;
      all[index]+=wt;late[index]+=wt*h/(h+10);
      inverse[index]+=wt/(h+1);sum[index]+=wt*scalar;early[index]+=wt*scalar/(h+1);squareSum[index]+=wt*scalar*scalar;
      hits++;
    }
  }
  s.samples+=count;s.hits+=hits;pop.count=s.samples;
}
// A shrinking, separable density estimate keeps the first sparse frames
// readable. The raw histogram is always retained for later frames.
function smooth(src,dst,col,width,height,radius) {
  col.fill(0);
  for(let y=-radius;y<height;y++){
    const add=y+radius,sub=y-radius-1;
    if(add<height)for(let x=0,j=add*width;x<width;x++)col[x]+=src[j++];
    if(sub>=0)for(let x=0,j=sub*width;x<width;x++)col[x]-=src[j++];
    if(y<0)continue;
    const rows=Math.min(add,height-1)-Math.max(0,y-radius)+1;
    let sum=0;
    for(let x=-radius,j=y*width;x<width;x++){
      if(x+radius<width)sum+=col[x+radius];
      if(x>radius)sum-=col[x-radius-1];
      if(x>=0)dst[j++]=Math.max(0,sum)/(rows*(Math.min(width-1,x+radius)-Math.max(0,x-radius)+1));
    }
  }
}

function paint(s) {
  const {width,height,all}=s,count=all.length;
  const pixels=new Uint8ClampedArray(count*4);
  const oc=OrbitColour.prepare({...s.v,palette:s.palette});
  const rate=Math.max(1,s.samples)/(s.scale*SPAN)**2;
  const radius=Math.min(10,Math.floor(1.22/Math.sqrt(rate)+.83));
  const active=oc.fast?2:6;
  if(radius){
    if(!s.col)s.col=new Float64Array(width);
    for(let n=0;n<active;n++){
      const dst=s.scratch[n]||(s.scratch[n]=new Float32Array(count));
      smooth(s.fields[n],dst,s.col,width,height,radius);
    }
  }
  let sum=0;
  for(let i=0;i<count;i+=7)sum+=Math.sqrt(radius?s.scratch[0][i]:all[i]);
  const reference=Math.max(.15*rate,.24*rate+.76*(7*sum/count)**2);
  const gain=1/reference,detail=radius ? .54*rate/(rate+1.1):1,mix=1-detail;
  const [vis,age,inv,scalar,early,squared]=s.fields;
  const [b0,b1,b2,b3,b4,b5]=radius?s.scratch:s.fields;
  const mean=i=>(detail*scalar[i]+mix*b3[i])/Math.max(1e-9,detail*vis[i]+mix*b0[i]);
  for(let i=0,off=0;i<count;i++,off+=4){
    const raw=detail*vis[i]+mix*b0[i],late=detail*age[i]+mix*b1[i];
    if(oc.fast||!raw){oc.pixel(pixels,off,raw,late,0,0,0,0,gain,0);continue}
    let gradient=0;
    if(oc.relief){
      const x=i%width;
      const dx=mean(x===width-1?i:i+1)-mean(x===0?i:i-1);
      const dy=mean(i+width>=count?i:i+width)-mean(i<width?i:i-width);
      gradient=Math.max(-.35,Math.min(.35,-.0225*dx-.015*dy));
    }
    oc.pixel(pixels,off,raw,late,detail*inv[i]+mix*b2[i],detail*scalar[i]+mix*b3[i],
      detail*early[i]+mix*b4[i],detail*squared[i]+mix*b5[i],gain,gradient);
  }
  return pixels;
}
let state,pending,timer,paused=false,paintTime=0,nextFrame=0;
const population=new OrbitSeeds.Population();
function publish(start){
  const beginPaint=performance.now();
  const {width,height,id,samples}=state,pixels=paint(state);
  const done=performance.now(),ms=start===undefined?0:done-start;
  paintTime=paintTime ? .75*paintTime+.25*(done-beginPaint) : done-beginPaint;
  const cacheBytes=(state.fields.length+state.scratch.length)*width*height*4+state.source.atlas.byteLength;
  self.postMessage({id,width,height,samples,pixels,ms,retained:population.retained,
    frozen:paused,cacheBytes},[pixels.buffer]);
}
function tick(){
  const start=performance.now();
  if(pending){
    state=reset(pending,population,state);pending=null;
  }
  if(!state||(paused&&!population.pending))return;
  const budget=state.interval;
  nextFrame=start+budget;
  const responsiveness=Math.max(0,Math.min(1,state.v.responsiveness??.5));
  const samplingTime=Math.max(1,Math.min(25,budget*(.56-.3*responsiveness),budget*.93-paintTime));
  do{
    const n=population.batch(state.full?Math.max(32,Math.floor(21504/state.geom.steps)):512);
    if(!n)break;
    accumulate(state,n);
  }while((population.target===0||population.pending)&&performance.now()-start<samplingTime);
  publish(start);
  if(paused||population.target){
    if(!population.pending)return;
  }
  timer=setTimeout(tick,Math.max(1,budget-(performance.now()-start)));
}
if(typeof self!=='undefined')self.onmessage=({data:m})=>{
  if(m.type==='image'){population.image(m);return}
  if(m.type==='render'){
    clearTimeout(timer);
    pending=m;paused=!!m.paused;
    // Coalesce drag events until the same 50 ms deadline as a still frame.
    // A continuous stream of edits must not postpone the deadline.
    timer=setTimeout(tick,Math.max(0,nextFrame-performance.now()));return;
  }
  const active=pending||state;
  if(!active||(m.id!==undefined&&m.id!==active.id))return;
  if(m.type==='pause'){
    paused=true;
    if(pending)pending.paused=true;
    else{
      // A second pause (e.g. the tab became hidden) must not strand a
      // partially reprojected frozen frame. Replay has a finite target.
      if(!population.pending)clearTimeout(timer);
      population.freeze();
    }
  }else if(m.type==='resume'&&paused){
    paused=false;population.thaw();
    if(pending)pending.paused=false;
    else{clearTimeout(timer);timer=setTimeout(tick,0)}
  }else if(m.type==='recolor'){
    const {id,type,...color}=m;
    if(pending)Object.assign(pending,color);
    else{
      Object.assign(state.v,color);state.palette=state.v.palette;
      if(paused&&!population.pending)publish();
    }
  }
};
if(typeof module!=='undefined')module.exports={step,reset,accumulate,paint,OrbitSeeds};
