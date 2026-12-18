// Browser and Node adapter. The WGSL shader consumes the same packed arrays as m2l.hpp.
function packGalaxyM2L(order,epsilon,sources,targets,offsets,links) {
  const p=order, ns=sources.length, nt=targets.length, eps=Math.fround(epsilon);
  const requireValue=(ok,msg)=>{if(!ok)throw new RangeError('M2L '+msg)};
  const width=d=>(d+1)*(d+2)*(d+3)/6;
  const f=new Float32Array(1), u=new Uint32Array(f.buffer);
  const bits=x=>{f[0]=x;return u[0]};
  requireValue([3,4,5].includes(p)&&eps>=0&&Number.isFinite(eps),'order / epsilon');
  const w=width(p);
  requireValue(nt>0&&(nt+ns)*(4+w)<=0xffffffff&&offsets.length===nt+1&&offsets[0]===0&&
    offsets[nt]===links.length&&nt+links.length<0xffffffff-1024,'shape');
  const src=new Float32Array((ns+nt)*(4+w));
  for(let i=0;i<ns+nt;++i){
    const r=i<ns?sources[i]:targets[i-ns],base=(4+w)*i;
    requireValue(r.center.length===3&&r.coeff.length>=w&&Number.isInteger(r.exponent)&&
                 r.exponent>=-32&&r.exponent<=126,'geometry or coefficients');
    src.set(r.center,base);src[base+3]=r.exponent;
    for(let k=0;k<w;k++)src[base+4+k]=r.coeff[k];
  }
  requireValue(src.every(Number.isFinite),'non-finite cell');
  for(let t=0;t<nt;++t){
    requireValue(Number.isInteger(offsets[t+1])&&offsets[t+1]>=offsets[t]&&offsets[t+1]<=links.length,'offset');
    const a=(ns+t)*(4+w);
    for(let j=offsets[t];j<offsets[t+1];++j){
      const s=links[j];
      requireValue(Number.isInteger(s)&&s>=0&&s<ns,'source index');
      const b=s*(4+w);
      let separated=false;
      for(let q=0;q<3;++q){
        const d=Math.fround(src[a+q]-src[b+q]);
        requireValue(Number.isFinite(d),'overflowing separation');
        separated ||= d!==0;
      }
      requireValue(separated,'coincident far cells');
    }
  }
  const table=7+nt+links.length;
  const tri=[],rows=[],terms=[],fact=[1,1,2,6,24,120];
  const flat=([x,y,z])=>{const d=x+y+z;return width(d-1)+z*(2*d+3-z)/2+y};
  for(let d=0;d<=p;++d)for(let z=0;z<=d;++z)for(let y=0;y<=d-z;++y)tri.push([d-y-z,y,z]);
  for(const k of tri){
    const [x,y,z]=k,d=x+y+z,a=z?2:y?1:0,prev=k.slice(),prev2=k.slice();
    if(k[a])--prev[a];if(k[a]>1)prev2[a]-=2;
    rows.push(d,bits(1/(fact[x]*fact[y]*fact[z])),flat(prev),flat(prev2),a,
              Math.max(k[a]-1,0),width(p-d),table+8*w+terms.length);
    for(let n=0;n<width(p-d);++n)terms.push(flat(k.map((v,j)=>v+tri[n][j])));
  }
  const cfg=new Uint32Array(table+rows.length+terms.length);
  cfg.set([p,ns,nt,bits(eps),w,links.length]);cfg.set(offsets,6);cfg.set(links,7+nt);
  cfg.set(rows,table);cfg.set(terms,table+rows.length);
  return {src,cfg,outputCount:nt*w,groups:Math.min(nt,65535),lanes:64};
}
if(typeof module!=='undefined')module.exports=packGalaxyM2L;
