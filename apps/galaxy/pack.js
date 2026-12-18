// The sorted particle and inherited-local arrays each use four floats per body.
// Only live interaction slots are copied. The caller owns tree traversal.
function packGalaxyNear(epsilon,sorted,inherited,split,offset,used,link,abortStatus=0){
  const check=(ok,m)=>{if(!ok)throw new RangeError('Galaxy '+m)};
  const index=x=>Number.isInteger(x)&&x>=0&&x<=0xffffffff;
  const n=sorted.length/4,L=used.length,cap=link.length,eps=Math.fround(epsilon);
  check(abortStatus===0,'wait for list overflow retry');
  check(eps>0&&Number.isFinite(Math.fround(eps*eps))&&eps*eps>=2**-126,'softening');
  check(index(n)&&n>0&&n<=0x1fffffff&&L>0&&L<=n&&6+3*L+cap<=0xffffffff,'size');
  check(split.length===L+1&&offset.length===L+1&&split[0]===0&&split[L]===n&&
    offset[0]===0&&offset[L]===cap,'boundaries');
  check(inherited==null||inherited.length===4*n,'inherited local length');
  const src=new Float32Array(8*n),cfg=new Uint32Array(6+3*L+cap);
  src.set(sorted);
  if(inherited!=null)src.set(inherited,n*4);
  check(src.every(Number.isFinite),'nonfinite particle or local data');
  cfg.set([n,L,new Uint32Array(new Float32Array([eps]).buffer)[0],cap]);
  cfg.set(split,4);cfg.set(offset,5+L);cfg.set(used,6+2*L);
  const seen=new Uint32Array(L);
  for(let i=0;i<L;i++){
    check(index(split[i+1])&&split[i+1]>split[i]&&split[i+1]-split[i]<=32,'leaf size');
    check(index(offset[i+1])&&offset[i+1]<=cap&&index(used[i])&&used[i]>0&&
      used[i]<=offset[i+1]-offset[i],'open row');
    for(let k=offset[i];k<offset[i]+used[i];k++){
      const j=link[k];
      check(index(j)&&j<L&&seen[j]!==i+1,'invalid or duplicate leaf');
      seen[j]=i+1;
      cfg[6+3*L+k]=j;
    }
    check(seen[i]===i+1,'missing self cell');
  }
  return {src,cfg,outputCount:4*n,groups:Math.min(L,65535),lanes:128};
}
if(typeof module!=='undefined')module.exports=packGalaxyNear;
