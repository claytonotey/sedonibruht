// Run the translation compositor with one tightly packed pair of byte planes.
// Cells are interleaved dx16, dy16, confidence (0..256), subdivision (1, 2 or 4).
'use strict';
async function composeReelSort(executor, left, right, cells, options) {
  const {width:w,height:h,lanes=1,scale=1,cell=8,t,timeMix=t,name='reelsort'}=options;
  const int=(v,lo,hi)=>Number.isInteger(v) && v>=lo && v<=hi;
  const bytes=a=>a instanceof Uint8Array || a instanceof Uint8ClampedArray;
  if(!int(w,1,65536)||!int(h,1,65536)||![1,2,4].includes(lanes)||![1,2].includes(scale)||
     !int(cell,8,65536)||(cell&(cell-1))||!int(t,0,256)||!int(timeMix,0,256))
    throw RangeError('Invalid ReelSort plane geometry or temporal weights');
  const pixels=w*h, side=cell/scale;
  if(!bytes(left)||!bytes(right)||left.length!==pixels*lanes||right.length!==left.length||
     !cells||cells.length!==4*Math.ceil(w/side)*Math.ceil(h/side))
    throw RangeError('Invalid ReelSort plane or cell size');
  for(let i=0;i<cells.length;i+=4) {
    if(!int(cells[i],-65535,65535)||!int(cells[i+1],-65535,65535)||
       !int(cells[i+2],0,256)||![1,2,4].includes(cells[i+3]))
      throw RangeError('Invalid ReelSort displacement, mask or subdivision');
  }
  // Process channels separately when a packed BGRA pair would exceed the
  // storage binding limit. The cell field is shared across all color lanes.
  const lim=executor.device.limits;
  const limit=Math.min(lim.maxStorageBufferBindingSize,lim.maxBufferSize)/4;
  const groups=Math.ceil(pixels/256);
  if(groups>lim.maxComputeWorkgroupsPerDimension || 2*pixels+cells.length>Math.min(limit,0x7fffffff))
    throw RangeError('Plane exceeds WebGPU limits even with individual channels');
  let batch=lanes;
  while(2*pixels*batch+cells.length>Math.min(limit,0x7fffffff)) batch/=2;
  const n=pixels*batch, src=new Float32Array(2*n+cells.length);
  const dst=new Uint8Array(left.length);
  const cfg=new Uint32Array([w,h,batch,scale,cell,t,timeMix]);
  src.set(cells,2*n);
  for(let start=0;start<lanes;start+=batch) {
    if(lanes===batch) {
      src.set(left);src.set(right,n);
    }else {
      for(let i=0;i<pixels;i++)for(let c=0;c<batch;c++){
        const j=lanes*i+start+c;
        src[batch*i+c]=left[j];src[n+batch*i+c]=right[j];
      }
    }
    const result=await executor.run(name,src,n,cfg,groups);
    if(lanes===batch) dst.set(result);
    else for(let i=0;i<pixels;i++)for(let c=0;c<batch;c++)
      dst[lanes*i+start+c]=result[batch*i+c];
  }
  return dst;
}
if(typeof module!=='undefined')module.exports=composeReelSort;
