// Validate an imported, untrusted Galaxy replay BEFORE turning it into GPU buffers.
// Diagnostic caps keep one upload small and bound work per dispatch.
function validateGalaxyVector(name,v){
  const check=(ok,m)=>{if(!ok)throw new Error('Invalid Galaxy capture. '+m)};
  check(name==='galaxy'||name==='galaxy/m2l','Unknown stage');
  check(v&&typeof v==='object'&&(v.name===undefined||v.name===name),'Wrong stage');
  const {cfg:c,src,expected,groups,lanes,tolerance}=v;
  const f32=x=>typeof x==='number'&&Number.isFinite(Math.fround(x));
  const word=x=>Number.isInteger(x)&&x>=0&&x<=4294967295;
  for(const [arr,criterion] of [[c,word],[src,f32],[expected,f32]]){
    check(Array.isArray(arr)&&arr.length>0&&arr.length<=4194304,'Array size');
    for(let k=0;k<arr.length;k++)check(criterion(arr[k]),'Invalid numeric value');
  }
  check(word(groups)&&groups>0&&groups<=65535&&f32(tolerance)&&tolerance>0&&tolerance<=.001,'Dispatch size or tolerance');
  const f=new Float32Array(1),u=new Uint32Array(f.buffer);
  const value=x=>{u[0]=x;return f[0]};
  const bits=x=>{f[0]=x;return u[0]};
  if(name==='galaxy'){
    const [n,L,e,cap]=c;
    const eps=value(e),ofs=5+L,used=ofs+L+1,links=used+L;
    check(n>0&&n<=16384&&L>0&&L<=n&&groups===L&&lanes===128,'Near grid shape');
    check(src.length===8*n&&expected.length===4*n&&c.length===links+cap,'Near buffer size');
    check(eps>0&&Number.isFinite(Math.fround(eps*eps))&&eps*eps>=2**-126,'Softening');
    check(c[4]===0&&c[4+L]===n&&c[ofs]===0&&c[ofs+L]===cap,'Table endpoints');
    for(let i=0;i<L;i++){
      const count=c[5+i]-c[4+i];
      check(count>0&&count<=32&&c[used+i]>0&&c[used+i]<=c[ofs+i+1]-c[ofs+i],'Leaf bounds');
    }
    const seen=new Uint32Array(L);
    let work=0;
    for(let i=0;i<L;i++){
      for(let k=0;k<c[used+i];k++){
        const j=c[links+c[ofs+i]+k];
        check(j<L&&seen[j]!==i+1,'Invalid or duplicate near cell');
        seen[j]=i+1;
        work+=(c[5+i]-c[4+i])*(c[5+j]-c[4+j]);
        check(work<=67108864,'Near capture exceeds diagnostic work limit');
      }
      check(seen[i]===i+1,'Missing self cell');
    }
    return;
  }
  const [p,ns,nt,e,w,m]=c,eps=value(e);
  const size=d=>(d+1)*(d+2)*(d+3)/6;
  check(p>=3&&p<=5&&w===size(p)&&ns<=16384&&nt>0&&nt<=16384&&groups===nt&&lanes===64,'M2L grid shape');
  check(eps>=0&&Number.isFinite(eps)&&src.length===(ns+nt)*(4+w)&&expected.length===nt*w,'M2L buffer size');
  const base=7+nt,table=base+m;
  check(m<=131072&&table+8*w<=c.length&&c[6]===0&&c[6+nt]===m,'M2L table bounds');
  for(let i=0;i<ns+nt;i++){
    const exponent=src[i*(4+w)+3];
    check(Number.isInteger(exponent)&&exponent>=-32&&exponent<=126,'Cell exponent');
  }
  const seen=new Uint32Array(ns);
  for(let t=0;t<nt;t++){
    const start=c[6+t],stop=c[7+t];
    check(start<=stop&&stop<=m&&stop-start<=4096,'Far row offsets');
    const a=(ns+t)*(w+4);
    for(let i=start;i<stop;i++){
      const j=c[base+i];
      check(j<ns&&seen[j]!==t+1,'Invalid or duplicate far cell');
      seen[j]=t+1;
      let separated=false;
      for(let d=0;d<3;d++){
        const dist=Math.fround(Math.fround(src[a+d])-Math.fround(src[j*(4+w)+d]));
        check(Number.isFinite(dist),'Overflowing cell separation');
        separated=separated||Math.abs(dist)>=2**-126;
      }
      check(separated,'Coincident far cells');
    }
  }
  // Verify every lookup, including loop bounds, rather than trusting the
  // stored table to specify indices inside the shared-memory arrays.
  const fact=[1,1,2,6,24,120],indices=[];
  const flat=([x,y,z])=>{const d=x+y+z;return size(d-1)+z*(2*d+3-z)/2+y};
  for(let d=0;d<=p;d++)for(let z=0;z<=d;z++)for(let y=0;y<=d-z;y++)indices.push([d-y-z,y,z]);
  let at=table+8*w;
  for(let i=0;i<w;i++){
    const k=indices[i],[x,y,z]=k,d=x+y+z,axis=z?2:y?1:0,one=k.slice(),two=k.slice();
    if(k[axis])one[axis]--;
    if(k[axis]>1)two[axis]-=2;
    const terms=size(p-d);
    const row=[d,bits(1/(fact[x]*fact[y]*fact[z])),flat(one),flat(two),axis,Math.max(k[axis]-1,0),terms,at];
    for(let j=0;j<8;j++)check(c[table+i*8+j]===row[j],'M2L recurrence table');
    for(let j=0;j<terms;j++)check(c[at++]===flat(k.map((v,q)=>v+indices[j][q])),'M2L derivative index');
  }
  check(at===c.length,'Extra table data');
}
if(typeof module!=='undefined')module.exports=validateGalaxyVector;
