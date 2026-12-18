// node tests/flight.cjs [--scout ./sedonibruht-scout]
// Pure JS regressions plus an optional direct comparison with native snapshots.
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),os=require('node:os'),path=require('node:path');
const {execFileSync}=require('node:child_process');
const {Flight:F,orbitGeometry:geometry}=require('../web/geometry.js');
const close=(a,b,eps=1e-9)=>assert(Math.abs(a-b)<eps, a+' differs from '+b);
const eq=(a,b,eps)=>{assert.equal(a.length,b.length);a.forEach((x,i)=>close(x,b[i],eps))};
const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
const axes=a=>a.forEach((v,i)=>a.forEach((w,j)=>close(dot(v,w),+(i===j))));
const D=Math.PI/180;
const base={...F.defaults(),width:900,height:550};
const g=geometry(base),cy=Math.cos(base.yaw*D),sy=Math.sin(base.yaw*D),sp=Math.sin(base.pitch*D);
assert(g.fast);
close(g.cx,450+.36*cy*g.scale);
close(g.cy0,275+.36*sy*sp*g.scale);
close(g.px[0],cy);close(g.px[4],sy*Math.SQRT1_2);
close(g.py[0],-sy*sp);close(g.py[1],Math.cos(base.pitch*D));
for(const field of [{axis:1},{plane:1},{qImag:.36},{qReal:.23},{offsetDirection:7}])assert(!geometry({...base,...field}).fast);
for(let view=0;view<11;view++)for(let plane=0;plane<8;plane++){
  const s={...base,viewPlane:view,plane,roll:-37};
  const g=geometry(s);
  axes(g.axes);
  close(g.cx+g.scale*dot(g.px,g.center),450);
  close(g.cy0-g.scale*dot(g.py,g.center),275);
  const c=F.position(s);
  F.setView(s,(view+1)%11);eq(F.position(s),c);
  F.commit(s);eq(geometry(s).q0,c);
  F.pan(s,-.05,.03);F.focus(s);eq(F.position(s),c);
  const x=s.x+.23/s.zoom,y=s.y-.28/s.zoom;
  F.zoom(s,1.52,.23,-.28);close(s.x+.23/s.zoom,x);close(s.y-.28/s.zoom,y);
}
for(let n=0;n<=8;n++){
  const s=F.preset(n),g=geometry(s);
  axes(g.axes);
  close(dot(g.u,g.u),1);
  for(let bank=0;bank<4;bank++)for(let slot=0;slot<4;slot++){
    s.bank=bank;s.slot=slot;
    const p=F.position(s);
    F.turn(s,.2,-.12);F.roll(s,11,slot);
    axes(s.axes);eq(F.position(s),p);
    F.fly(s,1,-2,2,.18);
    close(Math.hypot(...F.position(s).map((x,i)=>x-p[i])),.07*g.span);
    const old=F.position(s);F.travel(s,.1,.2);F.travel(s,-.1,-.2);eq(F.position(s),old);
  }
  F.home(s);eq(F.position(s),g.center);eq(geometry(s).u,g.u);eq(geometry(s).q0,g.q0);
  const before=F.dir(s);F.steer(s,.25,-.06,.19);F.steer(s,-.25,.06,-.19);
  eq(before,F.dir(s));axes([F.dir(s),...s.tangent]);
}
const split=F.defaults(),one=F.defaults();
const custom=F.preset(8);
const eye=Array.from({length:16},(_,i)=>Math.sin(i*.49));
const q0=Array.from({length:16},(_,i)=>Math.cos(i*.831));
F.setPosition(custom,eye);F.setQ0(custom,q0);
eq(F.position(custom),eye);eq(geometry(custom).q0,q0);
const len=custom.qImag;
custom.qImag*=.5;
eq(geometry(custom).q0,q0.map((x,i)=>i?x/2:x));
custom.qImag=len;
F.focus(custom);eq(F.position(custom),q0);
assert.throws(()=>F.setQ0(custom,[1,2,3]));
assert.throws(()=>F.setPosition(custom,Array(16).fill(Infinity)));
assert.throws(()=>F.setPosition(custom,Array(16).fill(10001)));
eq(F.position(custom),q0);
for(let k=0;k<500;k++){
  custom.bank=k%4;
  F.turn(custom,.09*Math.cos(k),.15*Math.sin(k),(k>>2)%4);
}
eq(F.position(custom),q0,1e-8);axes(custom.axes);
for(let j=0;j<10;j++)F.steer(split,.012,-.027);
F.steer(one,.12,-.27);eq(F.dir(split),F.dir(one));
for(let j=0;j<3;j++)eq(split.tangent[j],one.tangent[j]);
F.setAxis(one,7,[2,0,0,-2]);eq(F.dir(one),[Math.SQRT1_2,0,0,-Math.SQRT1_2]);
assert.equal(F.sanitize({axes:[],twist:Infinity}).axes,null);
assert.equal(F.sanitize({zoom:-100}).zoom,F.bounds.zoom[0]);
assert.throws(()=>F.fromNative({}));
// Verify every signed permutation preserves the Cayley–Dickson product,
// independently deriving the basis table through recursive multiplication.
const conj=x=>x.map((v,i)=>i?-v:v);
function product(a,b){
  if(a.length===1)return [a[0]*b[0]];
  const h=a.length/2,l=a.slice(0,h),r=a.slice(h),x=b.slice(0,h),y=b.slice(h);
  const ac=product(l,x),db=product(conj(y),r),da=product(y,l),bc=product(r,conj(x));
  return [...ac.map((v,i)=>v-db[i]),...da.map((v,i)=>v+bc[i])];
}
const identity=Array.from({length:16},(_,i)=>Array.from({length:16},(_,j)=>+(i===j)));
const table=identity.map((a,i)=>identity.map((b,j)=>product(a,b)[i^j]));
const transformed=new Set();
const state={...F.defaults(),axes:identity,yaw:0,pitch:0,x:.12,y:-.25,z:.04};
const p=F.position(state);
for(let n=0;n<2688;n++){
  F.setUnit(state,n>>4,n&15);
  eq(F.position(state),p);
  const perm=state.axes.map(v=>v.findIndex(x=>x!==0)),sign=state.axes.map((v,i)=>v[perm[i]]);
  transformed.add(perm.map((x,i)=>(x+1)*sign[i]).join(','));
  for(let i=0;i<16;i++)for(let j=0;j<16;j++){
    assert.equal(perm[i^j],perm[i]^perm[j]);
    assert.equal(table[i][j]*sign[i^j],sign[i]*sign[j]*table[perm[i]][perm[j]]);
  }
}
assert.equal(transformed.size,2688);
F.setUnit(state,0,0);state.axes.forEach((v,i)=>eq(v,identity[i]));
console.log('Flight passed 88 camera/seed-plane pairs, four navigation banks, twist transport and 2,688 signed unit maps.');

if(process.argv[2]==='--scout'){
  const exe=path.resolve(process.argv[3]||'./sedonibruht-scout');
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'sedonibruht-flight-'));
  try{
    const lines=Array.from({length:8},(_,i)=>'preset '+(i+1)+'\npreview 256\n').join('')+'quit\n';
    execFileSync(exe,['--scout',dir,'--scout-size','64x64','--scout-budget','256'],{input:lines,cwd:dir});
    const files=fs.readdirSync(dir).filter(x=>/-view\d+\.params$/.test(x)).sort();
    assert.equal(files.length,8);
    let exact=0;
    files.forEach((file,i)=>{
      const dict={};
      const content=fs.readFileSync(path.join(dir,file),'utf8');
      for(const [,type,k,v] of content.matchAll(/^(\w) "([^"]+)" "([^"]+)"$/gm)){
        dict[k]=type==='v'?v.split(' ').slice(1).map(Number):type==='s'?v:type==='b'?v==='1':Number(v);
      }
      const native=F.fromNative(dict),s=F.preset(i+1),g=geometry(s);
      assert.equal(native.scene,i+1);
      eq(g.u,dict['frame.u']);eq(g.q0,dict['frame.q0']);eq(g.sx,dict['frame.seed_x']);eq(g.sy,dict['frame.seed_y']);
      eq(g.center,F.position(native));close(g.span,dict['camera.span']);
      for(const k of ['depthMode','slabMode','sigma','thickness'])close(g[k],native[k]);
      g.axes.forEach((a,i)=>eq(a,dict['camera.axis.'+i]));
      for(const bank of [0,1,2,3])for(let j=0;j<7;j++){
        const state={...s,bank};
        F.travel(state,(j&1)?0:1/g.span,(j&1)?1/g.span:0,j>>1);
        const step=F.position(state).map((x,i)=>x-g.center[i]);
        const prefix='navigation.'+(bank<2?'core':'singular')+'.';
        const reference=dict[prefix+(7*(bank%2)+j)];
        // The fan has exactly degenerate core directions. Fused operations
        // can select different bases inside the very same preferred space.
        if(step.every((x,k)=>Math.abs(x-reference[k])<1e-6))exact++;
        else if(i===7&&bank<2){
          close(dot(step,step),1);
          const overlapping=Array.from({length:7},(_,k)=>dot(step,dict[prefix+(7*bank+k)])**2);
          close(overlapping.reduce((sum,x)=>sum+x,0),1,1e-9);
        }else eq(step,reference,1e-6);
      }
      assert.throws(()=>F.fromNative({...dict,'camera.axis.0':dict['camera.axis.1']}));
      assert.throws(()=>F.fromNative({...dict,'camera.span':-1}));
      assert.throws(()=>F.fromNative({...dict,'frame.u':Array(16).fill(0)}));
    });
    console.log('All eight presets, camera axes and 224 direction subspace checks passed against native snapshots.');
    console.log(exact+' directions matched component-wise. '+(224-exact)+' used an equivalent basis within the fan projection.');
  }finally{fs.rmSync(dir,{recursive:true,force:true})}
}
