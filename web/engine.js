/* Sedonibruht — progressive orbit-density worker.
   Pack components [0, 1, 4, 5, 10, 11, 14, 15]. This set is XOR-closed.
   It includes both e4 and e15 of the annihilator pair for e1+e10.
   Same Cayley–Dickson signs and parentheses as the 2.1.9 desktop kernel,
   with JS double arithmetic and a finite viewing horizon. */
'use strict';
// 16-dimensional frame, control surfaces and native scene definitions.
// The worker and the UI share this file. No DOM state is needed.
const Flight=(()=>{
  'use strict';
  const D=Math.PI/180,SPAN=2.9;
  const make=(n,f)=>Array.from({length:n},(_,i)=>f(i));
  const basis=(n,j)=>make(n,i=>+(i===j));
  const zero=n=>Array(n).fill(0);
  const dot=(x,y)=>{let s=0;for(let i=0;i<x.length;i++)s+=x[i]*y[i];return s};
  const add=(x,y,a=1,b=1)=>x.map((v,i)=>a*v+b*y[i]);
  const mul=(x,a)=>x.map(v=>a*v);
  const unit=x=>mul(x,1/Math.sqrt(dot(x,x)));
  const sum=(x,y)=>unit(add(x,y));
  const bound=(v,a,b)=>Math.max(a,Math.min(b,v));
  const near=(a,b)=>Math.abs(a-b)<1e-6;
  const same=(x,y)=>x.every((a,i)=>near(a,y[i]));
  const vec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(z=>Number.isFinite(z)&&Math.abs(z)<=1e6);
  const frame=(a,n)=>Array.isArray(a)&&a.length===n&&a.every((v,i)=>vec(v,n)&&near(dot(v,v),1)&&a.slice(0,i).every(r=>near(dot(v,r),0)));
  function orthogonal(x,rows){
    let v=x.slice();
    for(let k=0;k<2;k++)for(const axis of rows)v=add(v,axis,1,-dot(v,axis));
    return v;
  }
  function complete(rows){
    const n=rows[0].length,a=rows.map(row=>row.slice());
    for(let i=0;i<n&&a.length<n;i++){
      const v=orthogonal(basis(n,i),a);
      if(dot(v,v)>1e-16)a.push(unit(v));
    }
    return a;
  }
  function spin(a,i,j,r){
    if(!r)return;
    const c=Math.cos(r),s=Math.sin(r),x=a[i],y=a[j];
    a[i]=add(x,y,c,s);a[j]=add(y,x,c,-s);
  }
  function weighted(rows,weights){
    const out=zero(rows[0].length);
    for(let i=0;i<rows.length;i++)if(weights[i])for(let k=0;k<out.length;k++)out[k]+=weights[i]*rows[i][k];
    return out;
  }

  const E=make(16,i=>basis(16,i)),[one,i,j,k]=E;
  const fan=unit(make(16,n=>!n?0:n%3===0?-1:1));
  const rawCross=make(16,n=>!n?0:n%2?1:-1);
  const cross=unit(add(rawCross,fan,1,-dot(rawCross,fan)));
  const tilted=unit(add(one,E[15],1,.38)),beam=unit(add(one,cross,1,.4));
  const annihilator=unit(add(E[4],E[15],1,-1));
  const planes=[[one,i],[one,j],[i,j],[sum(one,i),sum(j,k)],[sum(one,j),sum(i,k)],
    [one,E[8]],[tilted,sum(i,E[8])],[beam,fan]];
  const views=[[i,one],[j,one],[i,j],[j,k],[sum(i,j),sum(one,k)],
    [k,one],[E[8],one],[sum(i,E[8]),tilted],[fan,beam],null,[annihilator,one]];
  const offsets=[null,i,j,k,sum(i,j),sum(j,k),E[12],sum(k,E[11]),E[15],E[4],annihilator];
  const directions=[[1,0,0,1],[1,1,1,1],[1,0,1,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]].map(unit);
  const names={
    scenes:['Classic','Quaternion twist','Octonion core','Canonical twist','Zero divisor','Basis e₈','Near zero','Transverse fan'],
    views:['e₁, 1','e₂, 1','e₁, e₂','e₂, e₃','e₁ + e₂, 1 + e₃','e₃, 1','e₈, 1','e₁ + e₈, tilted e₁₅','Fan plane','Follow seed plane','e₄ − e₁₅, 1'],
    planes:['1, e₁','1, e₂','e₁, e₂','1 + e₁, e₂ + e₃','1 + e₂, e₁ + e₃','1, e₈','Tilted e₁₅, e₁ + e₈','Fan plane'],
    offsets:['Second seed axis','e₁','e₂','e₃','e₁ + e₂','e₂ + e₃','e₁₂','e₃ + e₁₁','e₁₅','e₄','Free direction'],
    banks:['Core','Transverse','Compression','Expansion'],
    axes:['e₁ + e₁₀','e₁ + e₈ + e₉ + e₁₀','e₁ + e₉','e₁','e₈','e₉','e₁₀','Custom']
  };
  const bounds={
    twist:[0,90],yaw:[-180,180],pitch:[-180,180],roll:[-180,180],
    zoom:[SPAN/48,SPAN/1e-7],x:[-1e4,1e4],y:[-1e4,1e4],z:[-1e4,1e4],w:[-1e4,1e4],
    qReal:[-1e4,1e4],qImag:[0,1e4],sigma:[.004,2],thickness:[.005,5],
    scene:[0,8],plane:[0,7],viewPlane:[0,10],axis:[0,7],offsetDirection:[0,10],
    bank:[0,3],slot:[0,3],unitMap:[0,167],unitSigns:[0,15],depthMode:[0,2],slabMode:[0,2]
  };
  const integers=new Set(['scene','plane','viewPlane','axis','offsetDirection','bank','slot','unitMap','unitSigns','depthMode','slabMode']);
  const defaults=()=>({
    scene:0,twist:65,yaw:15,pitch:86,roll:0,zoom:1.36,x:0,y:0,z:0,w:0,hidden:zero(12),
    plane:0,viewPlane:9,axes:null,axis:0,qDir:null,tangent:null,bank:0,slot:0,unitMap:0,unitSigns:0,
    qReal:.22,qImag:.35,offsetDirection:9,freeQ:null,origin:null,
    depthMode:2,slabMode:0,sigma:.18,thickness:.5
  });
  function dir(s){
    return s.axis===7&&vec(s.qDir,4)&&dot(s.qDir,s.qDir)>1e-20?
      unit(s.qDir):(directions[s.axis]||directions[0]).slice();
  }
  function sanitize(s){
    const d=defaults();
    for(const key in bounds){
      let value=Number.isFinite(s[key])?s[key]:d[key];
      s[key]=bound(integers.has(key)?Math.round(value):value,...bounds[key]);
    }
    if(!vec(s.hidden,12))s.hidden=d.hidden;
    if(!vec(s.freeQ,16))s.freeQ=null;
    if(!vec(s.origin,16))s.origin=null;
    if(!frame(s.axes,16))s.axes=null;
    s.qDir=s.axis===7?dir(s):null;
    if(!Array.isArray(s.tangent)||s.tangent.length!==3||!frame([dir(s),...s.tangent],4))s.tangent=null;
    return s;
  }
  function tangents(direction,previous){
    const out=[direction],initial=previous||[[0,1,0,0],[0,0,1,0],unit([1,0,0,-1])];
    for(const row of initial){
      for(let k=-1;k<4;k++){
        const v=orthogonal(k<0?row:basis(4,k),out);
        if(dot(v,v)>1e-20){out.push(unit(v));break}
      }
    }
    return out.slice(1);
  }
  function setAxis(s,index,custom){
    const d=dir(s);
    s.axis=bound(index|0,0,7);
    s.qDir=s.axis===7?(vec(custom,4)&&dot(custom,custom)>1e-20?unit(custom):d):null;
    s.tangent=tangents(dir(s),s.tangent);
    return s;
  }
  function setOffset(s,index){
    const prev=offset(s);
    s.offsetDirection=bound(index|0,0,10);
    s.freeQ=s.offsetDirection===10?prev.slice():null;
    return s;
  }
  function offset(s){
    if(s.offsetDirection===0)return planes[s.plane][1];
    if(s.offsetDirection===10&&s.freeQ){
      const v=s.freeQ.slice();v[0]=0;
      return dot(v,v)>1e-20?unit(v):j;
    }
    return offsets[s.offsetDirection]||E[4];
  }
  function multiplier(s){
    const v=zero(16),a=s.twist*D,d=dir(s);
    v[0]=s.twist===90?0:Math.cos(a);
    [1,8,9,10].forEach((k,j)=>v[k]=Math.sin(a)*d[j]);
    return v;
  }
  function steer(s,dx,dy,dz=0,slot=s.slot){
    const v=dir(s),rows=s.tangent||tangents(v),theta=Math.PI*Math.hypot(dx,dy,dz);
    if(!theta)return s;
    const coeff=zero(3);
    [dx,dy,-dz].forEach((x,i)=>coeff[((slot|0)+i)%3]=Math.PI*x/theta);
    const along=weighted(rows,coeff),c=Math.cos(theta),sn=Math.sin(theta);
    s.axis=7;s.qDir=unit(add(v,along,c,sn));
    const change=add(along,v,c-1,-sn);
    s.tangent=rows.map((r,i)=>add(r,change,1,coeff[i]));
    return s;
  }

  // Same Fano-plane ordering and signed doubling generator as algebraUnitMaps.
  function sign(a,b,n=16){
    if(n===1)return 1;
    const h=n/2;
    if(a<h)return b<h?sign(a,b,h):sign(b-h,a,h);
    if(b<h)return (b?-1:1)*sign(a-h,b,h);
    return (b===h?-1:1)*sign(b-h,a-h,h);
  }
  const generators=[];
  for(let a=1;a<8;a++)for(let b=1;b<8;b++)if(a!==b)
    for(let c=1;c<8;c++)if(c!==a&&c!==b&&c!==(a^b))generators.push([a,b,c,8]);
  function unitTransform(index,mask){
    const p=zero(16),sgn=zero(16);sgn[0]=1;
    generators[index].forEach((image,k)=>{
      const h=1<<k;p[h]=image;sgn[h]=mask&h?-1:1;
      for(let j=1;j<h;j++){
        p[h^j]=p[j]^image;
        sgn[h^j]=sign(j,h)*sgn[j]*sgn[h]*sign(p[j],image);
      }
    });
    return (v,inverse=false)=>{
      const out=zero(16);
      for(let j=0;j<16;j++){
        if(inverse)out[j]=sgn[j]*v[p[j]];
        else out[p[j]]=sgn[j]*v[j];
      }
      return out;
    };
  }
  function basisFrame(s){
    const [sx,sy]=planes[s.plane];
    const raw=views[s.viewPlane]||[sx,mul(sy,-1),unit(orthogonal(sum(E[4],E[10]),[sx,sy]))];
    const a=s.axes?s.axes.slice():complete(raw);
    if(!s.axes&&(s.unitMap||s.unitSigns)){
      const apply=unitTransform(s.unitMap,s.unitSigns);
      for(let j=0;j<16;j++)a[j]=apply(a[j]);
    }
    spin(a,0,2,s.yaw*D);spin(a,1,2,-s.pitch*D);spin(a,0,1,s.roll*D);
    return a;
  }
  function pivot(s,axis){
    return s.viewPlane===9&&!s.axes?-.36*dot(axis,planes[s.plane][0]):0;
  }
  function camera(s,axes){
    return [s.x*SPAN+pivot(s,axes[0]),s.y*SPAN+pivot(s,axes[1]),s.z,s.w,...s.hidden];
  }
  function writeCenter(s,axes,point){
    const c=axes.map(a=>dot(a,point));
    s.x=(c[0]-pivot(s,axes[0]))/SPAN;
    s.y=(c[1]-pivot(s,axes[1]))/SPAN;
    s.z=c[2];s.w=c[3];s.hidden=c.slice(4);
    return s;
  }
  function geometry(v){
    const s=sanitize({...v}),axes=basisFrame(s),coord=camera(s,axes);
    const width=v.width||1,height=v.height||1,mag=s.zoom*Math.min(width,height),scale=mag/SPAN;
    const [sx,sy]=planes[s.plane],q0=add(one,offset(s),s.qReal,s.qImag),u=multiplier(s);
    const c0=s.origin||zero(16);
    const fast=s.plane===0&&s.axis===0&&s.qReal===.22&&s.qImag===.35&&s.offsetDirection===9&&c0.every(x=>x===0);
    return {q0,u,sx,sy,px:axes[0],py:mul(axes[1],-1),pz:axes[2],pw:axes[3],axes,center:weighted(axes,coord),c0,
      z:s.z,w:s.w,sigma:s.sigma,thickness:s.thickness,depthMode:s.depthMode,slabMode:s.slabMode,
      mag,span:SPAN/s.zoom,scale,cx:width/2-coord[0]*scale,cy0:height/2-coord[1]*scale,
      steps:[84,128,256,512][v.depth|0]||84,square:s.twist===0,fast};
  }
  const position=s=>geometry(s).center;
  function checkPoint(point){
    if(!vec(point,16)||Math.hypot(...point)>1e4)
      throw new RangeError('Enter 16 finite coordinates with a total length of at most 10000.');
  }
  function setPosition(s,point){
    checkPoint(point);
    return writeCenter(s,geometry(s).axes,point);
  }
  function setQ0(s,q){
    checkPoint(q);
    s.freeQ=q.slice();s.qReal=q[0];s.qImag=Math.hypot(...q.slice(1));s.offsetDirection=10;
    return s;
  }
  function focus(s){
    const g=geometry(s);
    return writeCenter(s,g.axes,g.q0);
  }
  function commit(s){
    s.freeQ=position(s);s.qReal=s.freeQ[0];s.qImag=Math.hypot(...s.freeQ.slice(1));s.offsetDirection=10;
    return s;
  }
  function setView(s,index){
    const point=position(s);
    Object.assign(s,{axes:null,viewPlane:bound(index|0,0,10),unitMap:0,unitSigns:0,yaw:0,pitch:0,roll:0});
    return writeCenter(s,basisFrame(s),point);
  }
  function bake(s,axes,point){
    s.axes=axes;s.yaw=s.pitch=s.roll=0;
    return writeCenter(s,axes,point);
  }
  function setUnit(s,map,signs){
    const g=geometry(s),old=unitTransform(s.unitMap|0,s.unitSigns|0);
    s.unitMap=(map%168+168)%168;s.unitSigns=(signs%16+16)%16;
    const next=unitTransform(s.unitMap,s.unitSigns);
    return bake(s,g.axes.map(a=>next(old(a,true))),g.center);
  }
  function pan(s,dx,dy){s.x-=dx/s.zoom;s.y-=dy/s.zoom;return s}
  function zoom(s,factor,x=0,y=0){
    const prev=s.zoom;
    s.zoom=bound(s.zoom*factor,...bounds.zoom);
    s.x+=x*(1/prev-1/s.zoom);s.y+=y*(1/prev-1/s.zoom);
    return s;
  }

  // Real symmetric Jacobi diagonalization. The eigenvectors are returned as
  // rows, in decreasing eigenvalue order. Ties preserve the old grip.
  function jacobi(a){
    const n=a.length,rows=make(n,i=>basis(n,i));
    const eps=2e-15*Math.max(1,...a.flat().map(Math.abs));
    for(let sweep=0;sweep<80;sweep++){
      let done=true;
      for(let p=0;p<n;p++)for(let q=p+1;q<n;q++){
        const off=a[p][q];
        if(Math.abs(off)<=eps)continue;
        done=false;
        const tau=(a[q][q]-a[p][p])/(2*off);
        const t=(tau<0||Object.is(tau,-0)?-1:1)/(Math.abs(tau)+Math.hypot(1,tau));
        const c=1/Math.sqrt(1+t*t),s=t*c;
        a[p][p]-=t*off;a[q][q]+=t*off;a[p][q]=a[q][p]=0;
        for(let k=0;k<n;k++){
          if(k!==p&&k!==q){
            const x=a[k][p],y=a[k][q];
            a[k][p]=a[p][k]=c*x-s*y;a[k][q]=a[q][k]=s*x+c*y;
          }
          const x=rows[p][k],y=rows[q][k];
          rows[p][k]=c*x-s*y;rows[q][k]=s*x+c*y;
        }
      }
      if(done)break;
    }
    return rows.map((v,i)=>({v,x:a[i][i]})).sort((l,r)=>r.x-l.x);
  }
  function rightProduct(q,u){
    const out=zero(16);
    for(let j=0;j<16;j++)if(u[j])for(let i=0;i<16;i++)out[i^j]+=sign(i,j)*q[i]*u[j];
    return out;
  }
  const overlap=(a,b)=>dot(a.slice(0,7),b.slice(0,7));
  const gram=(rows,f)=>rows.map(a=>rows.map(b=>f(a,b)));
  function navigation(axes,u,singular){
    const rows=axes.slice(2);
    const metric=singular?gram(rows.map(q=>rightProduct(q,u)),(a,b)=>-dot(a,b)):
      gram(rows.map(q=>[0,1,2,3,8,9,10,11].map(i=>q[i])),dot);
    const eig=jacobi(metric),cut=.5*(eig[6].x+eig[7].x);
    const tolerance=1e-9*Math.max(1,...eig.map(e=>Math.abs(e.x)));
    const target=eig.filter(e=>e.x>cut+tolerance).map(e=>e.v);
    if(target.length<7){
      const repeated=eig.filter(e=>Math.abs(e.x-cut)<=tolerance).map(e=>e.v);
      const closest=jacobi(gram(repeated,overlap));
      for(let i=0;target.length<7;i++)target.push(weighted(repeated,closest[i].v));
    }
    // Transport each bank by its principal angles. Repeated eigenvalues
    // describe subspaces and must not randomly permute individual controls.
    const result=rows.slice(),along=[];
    for(const e of jacobi(gram(target,overlap))){
      const towards=weighted(target,e.v);
      let a=towards.slice(0,7),b=towards.slice(7);
      const ca=Math.sqrt(dot(a,a)),sa=Math.sqrt(dot(b,b));
      if(ca>1e-10)a=mul(a,1/ca);
      else{
        for(let i=0;i<7;i++){
          const v=orthogonal(basis(7,i),along);
          if(dot(v,v)>1e-12){a=unit(v);break}
        }
      }
      along.push(a);
      if(sa<1e-10)continue;
      b=mul(b,1/sa);
      const x=weighted(rows.slice(0,7),a),y=weighted(rows.slice(7),b);
      const angle=Math.atan2(sa,ca),c=Math.cos(angle)-1,s=Math.sin(angle);
      for(let j=0;j<14;j++){
        const ax=j<7?a[j]:0,by=j<7?0:b[j-7];
        result[j]=add(add(result[j],x,1,c*ax-s*by),y,1,s*ax+c*by);
      }
    }
    return result;
  }
  // Camera movement transports the active navigation basis. Use a weak
  // cache so temporary navigation frames never bloat bookmarks or URLs.
  const grips=new WeakMap();
  function grip(s,g){
    const old=grips.get(s);
    if(old&&old.u.every((x,i)=>x===g.u[i])&&old.axes.every((a,i)=>a.every((x,k)=>x===g.axes[i][k])))return old;
    const next={axes:g.axes,u:g.u,core:navigation(g.axes,g.u,false),singular:navigation(g.axes,g.u,true)};
    grips.set(s,next);
    return next;
  }
  function pair(gr,s,slot){
    const rows=s.bank>=2?gr.singular:gr.core;
    const i=7*(s.bank&1)+2*(slot|0);
    return [rows[i],slot===3?null:rows[i+1]];
  }
  function spinGrip(gr,a,b,r){
    if(!r||!a||!b)return;
    const c=Math.cos(r)-1,s=Math.sin(r);
    for(const key of ['axes','core','singular']){
      gr[key]=gr[key].map(v=>{
        const x=dot(v,a),y=dot(v,b);
        return add(add(v,a,1,c*x-s*y),b,1,s*x+c*y);
      });
      // Repeated rotations must not slowly skew the frame.
      // Restore an orthogonal frame before errors become visible or spill
      // into the saved camera state. Leave well-conditioned bases unchanged.
      const checked=key==='axes'?[]:gr.axes.slice(0,2);
      for(let k=0;k<gr[key].length;k++){
        let v=gr[key][k];
        if(Math.abs(dot(v,v)-1)>1e-12||checked.some(row=>Math.abs(dot(v,row))>1e-12)){
          v=unit(orthogonal(v,checked));
          gr[key][k]=v;
        }
        checked.push(v);
      }
    }
  }
  function turn(s,dx,dy,slot=s.slot){
    if(!dx&&!dy)return s;
    const g=geometry(s),gr=grip(s,g);
    spinGrip(gr,gr.axes[0],pair(gr,s,slot)[0],Math.PI*dx);
    spinGrip(gr,gr.axes[1],pair(gr,s,slot)[1],Math.PI*dy);
    return bake(s,gr.axes,g.center);
  }
  function roll(s,degrees,slot=0){
    if(!degrees||slot===3)return s;
    const g=geometry(s),gr=grip(s,g);
    const [a,b]=slot?pair(gr,s,slot):gr.axes;
    spinGrip(gr,a,b,degrees*D);
    return bake(s,gr.axes,g.center);
  }
  function fly(s,forward,right,up,dt,slot=s.slot,gain=1){
    const speed=Math.hypot(forward,right,up);
    if(!speed||dt<=0)return s;
    const g=geometry(s),gr=grip(s,g),direction=pair(gr,s,slot)[0];
    const dist=bound(dt,0,.1)*.7*g.span*gain/speed;
    const move=add(add(direction,g.axes[0],forward,right),g.axes[1],1,-up);
    return writeCenter(s,g.axes,add(g.center,move,1,dist));
  }
  function travel(s,dx,dy=0,slot=s.slot){
    const g=geometry(s),[a,b]=pair(grip(s,g),s,slot);
    return writeCenter(s,g.axes,add(add(g.center,a,1,dx*g.span),b||a,1,b?dy*g.span:0));
  }

  // Seed plane, q0 direction, view, q0 real/imaginary parts, projected
  // center, span, falloff widths, then multiplier on {1,e1,e8,e9,e10}.
  const general=[.37905,-.41895,.27930,.52868,-.56858];
  const scenes=[
    [0,2,0,0,0,-.5,3.2,.18,.50,[1,0,0,0,0]],
    [0,2,0,.22,.35,-.5,3,.18,.50,[Math.cos(.45),Math.sin(.45),0,0,0]],
    [2,3,2,.16,.20,0,2.9,.22,.50,[.82,0,.31,.27,.38]],
    [3,3,4,.20,.35,-.22,2.8,.26,.50,general],
    [0,10,10,0,1,0,3.2,.32,.55,[0,1,0,0,1]],
    [5,6,6,.40,.36,-.27,2.5,.40,.75,[0,0,1,0,0]],
    [6,10,10,0,1,0,3.2,.30,.60,[.05,1,0,0,1]],
    [7,8,8,-.20,.55,0,2.6,.42,.65,general]
  ];
  function fromDirection(s,d){
    const index=directions.findIndex(x=>same(x,d));
    setAxis(s,index<0?7:index,d);
  }
  function preset(n){
    if(!Number.isInteger(n)||n<0||n>8)throw new RangeError('Expected a scene from 0 to 8');
    if(!n)return defaults();
    const [plane,offsetDirection,viewPlane,qReal,qImag,centerY,span,sigma,thickness,u]=scenes[n-1];
    const s={...defaults(),scene:n,plane,offsetDirection,viewPlane,qReal,qImag,sigma,thickness,
      yaw:0,pitch:0,y:centerY/SPAN,zoom:SPAN/span,twist:Math.atan2(Math.hypot(...u.slice(1)),u[0])/D};
    if(n===2||n===3||n===4){s.depthMode=1;s.slabMode=2}
    if(n===5||n===7)s.freeQ=annihilator.slice();
    if(n===6||n===8){
      // Rotate the complete frame in ambient coordinates. Preserving the
      // same rounding here keeps degenerate eigenspaces ordered like SDL.
      const gr={axes:complete(views[viewPlane]),core:[],singular:[]};
      const rotate=(a,b,r)=>spinGrip(gr,gr.axes[a],gr.axes[b],r);
      if(n===6)rotate(1,2,.54);
      else{rotate(0,2,.25);rotate(1,3,.15)}
      s.axes=gr.axes;
    }
    if(n!==1)fromDirection(s,unit(u.slice(1)));
    return s;
  }
  function home(s){
    const next=preset(s.scene||0);
    for(const key of ['yaw','pitch','roll','axes','viewPlane','unitMap','unitSigns','bank','slot','x','y','z','w','zoom','hidden','depthMode','slabMode','thickness','sigma'])s[key]=next[key];
    grips.delete(s);
    return s;
  }

  function fromNative(dict){
    const check=(ok,key)=>{if(!ok)throw new TypeError('Invalid native camera field '+key)};
    const vector=(key,n=16)=>{
      const v=dict[key];check(vec(v,n),key);return v.slice();
    };
    const number=(key,a,b,integer=false)=>{
      const x=dict[key];
      check(Number.isFinite(x)&&x>=a&&x<=b&&(!integer||Number.isInteger(x)),key);
      return x;
    };
    const axes=make(16,i=>vector('camera.axis.'+i));
    check(frame(axes,16),'camera.axis');
    const q0=vector('frame.q0'),hidden=vector('camera.hidden',14);
    const index=number('session.unitPermutation',0,2687,true);
    const s={
      ...defaults(),scene:number('options.preset',1,8,true),
      axes,yaw:0,pitch:0,roll:0,bank:number('camera.bank',0,3,true),
      origin:vector('frame.origin'),plane:number('parameters.parameterPlane',0,7,true),
      viewPlane:number('parameters.viewPlane',0,8,true),offsetDirection:number('parameters.offsetDirection',0,8,true),
      unitMap:Math.floor(index/16),unitSigns:index%16,
      x:number('camera.x',-29000,29000)/SPAN,y:number('camera.y',-29000,29000)/SPAN,
      zoom:SPAN/number('camera.span',1e-7,48),z:hidden[0],w:hidden[1],hidden:hidden.slice(2),
      depthMode:number('camera.depth_mode',0,2,true),slabMode:number('camera.slab_mode',0,2,true),
      sigma:number('camera.sigma',1e-6,100),thickness:number('camera.thickness',1e-6,100),
      qReal:q0[0],qImag:Math.hypot(...q0.slice(1)),twist:number('navigation.angle',0,Math.PI/2)/D
    };
    if(dict['session.freeQ0']||!same(q0,add(one,offset(s),s.qReal,s.qImag))){
      s.freeQ=q0;s.offsetDirection=10;
    }
    const direction=vector('navigation.direction',4),tangent=make(3,j=>vector('navigation.tangent.'+j,4));
    check(frame([direction,...tangent],4),'navigation.direction');
    fromDirection(s,direction);s.tangent=tangent;
    const u=vector('frame.u');
    check(same(multiplier(s),u[0]<0?mul(u,-1):u),'frame.u');
    return sanitize(s);
  }
  return {names,bounds,defaults,preset,sanitize,fromNative,position,geometry,dir,
    setAxis,setView,setUnit,setOffset,setPosition,setQ0,home,focus,commit,pan,zoom,fly,turn,roll,travel,steer};
})();
function orbitGeometry(v){return Flight.geometry(v)}
if(typeof module!=='undefined')module.exports={Flight,orbitGeometry};

// Sedonibruht browser colour controls. The first four palette keys match 1.1
// links. Native palette indices are offset by four, with case preserved.
const OrbitColour=(()=>{
  'use strict';
  const legacy={
    lagoon:[[5,9,17],[24,74,122],[47,212,226],[255,179,83],[255,246,222]],
    iris:[[9,7,20],[62,45,140],[163,128,252],[255,116,114],[255,237,225]],
    ember:[[13,5,9],[111,24,38],[228,62,24],[255,180,52],[255,248,215]],
    silver:[[6,8,10],[55,59,64],[151,157,163],[220,224,228],[255,255,255]]
  };
  const native={
    Silver:[0xa7a7a7,0xbdbdbd,0xd5d5d5,0xebebeb,0xffffff],
    Aurora:[0x51ff9d,0x4de6cb,0x759de9,0xbb89ef,0xffdeff],
    Ember:[0x713f94,0xc44a72,0xf37a48,0xffbd59,0xfff0be],
    Abyss:[0x4c3896,0x3c65c2,0x249da6,0x88d59e,0xf0f3c4],
    'Ice fire':[0x4885dc,0x8dc5ef,0xf3eee3,0xf2a36d,0xd44b53],
    Spectrum:[0x9564ec,0x4aa7ef,0x5fe4b5,0xf3cf60,0xe45e75]
  };
  const palettes=[...Object.keys(legacy),...Object.keys(native)];
  const modes=['Mono','Palette','Relief','Spread','Relief + spread'];
  const knobs=['Hue','Contrast','Time'];
  function measures(square=false){
    return square?
      ['Visits','Early','Late','Potential mass','Spread mass','Coherent mass','Potential energy','Low potential mass','Mean potential','Potential RMS','Potential deviation','Early fraction']:
      ['Visits','Early','Late','Age mass','Age spread mass','Coherent mass','Age energy','Young age mass','Mean age','Age RMS','Age deviation','Early fraction'];
  }
  function axes(square=false){
    return square?['Density','Escape potential','Inverse time','Potential spread','Early bias']:
      ['Density','Orbit age','Inverse time','Age spread','Early age bias'];
  }
  function defaults(){
    return {palette:'lagoon',measure:0,colourAxis:1,mode:1,hue:0,contrast:128,time:0,
      exposure:1,gate:false,classicTone:false,octave:.5,knob:0,
      measureParams:null,axisWeights:null,paletteParams:null,mod:[1,0,0,0,0]};
  }
  const sat=x=>Math.min(1,Math.max(0,x));
  const luma=(r,g,b)=>.2126*r+.7152*g+.0722*b;
  const array=(a,n)=>!!a&&a.length===n&&Array.from(a).every(Number.isFinite);
  function hsv(h,s,v){
    const hue=(h-Math.floor(h))*6;
    const f=n=>v*(1-s*sat(Math.min((hue+n)%6,4-(hue+n)%6)));
    return [f(5),f(3),f(1)];
  }
  function rotate([r,g,b],angle){
    const hi=Math.max(r,g,b),d=hi-Math.min(r,g,b);
    if(!d||!angle)return [r,g,b];
    const h=(hi===r?(g-b)/d:hi===g?2+(b-r)/d:4+(r-g)/d)/6;
    return hsv(h+angle,d/hi,hi);
  }
  function stops(s){
    const p=s.paletteParams,h=(s.hue||0)/256;
    if(array(p,8)){
      return [0,.25,.5,.75,1].map(t=>{
        const a=p[0]+p[1]*(t+p[7]*t*(1-t))+h;
        const saturation=sat(p[2]+(p[3]-p[2])*t*t*(3-2*t));
        const rgb=hsv(a,saturation,1),v=luma(...rgb);
        const goal=sat(p[4]+(p[5]-p[4])*t**Math.max(.01,p[6]));
        return rgb.map(x=>sat(v>goal?x*goal/v:v<goal?x+(goal-v)/(1-v)*(1-x):x));
      });
    }
    const key=palettes.includes(s.palette)?s.palette:'lagoon';
    const raw=legacy[key]||native[key].map(x=>[x>>16,(x>>8)&255,x&255]);
    return raw.map(rgb=>rotate(rgb.map(x=>x/255),h));
  }
  const swatches=s=>stops(s).map(rgb=>'#'+rgb.map(x=>Math.round(255*x).toString(16).padStart(2,'0')).join(''));
  function random(s,name,next=Math.random){
    if(name==='measure')s.measureParams=[.65+.60*next(),-.80+1.80*next(),-.60+1.50*next(),-1.50+3*next()];
    else if(name==='palette')s.paletteParams=[next(),(next()<.5?-1:1)*(.12+.42*next()),.65+.30*next(),.20+.40*next(),.25+.17*next(),.82+.14*next(),.75+.60*next(),-.55+1.10*next()];
    else if(name==='colourAxis'){
      const dominant=Math.min(4,Math.floor(5*next())),strength=.60+.25*next();
      const a=Array.from({length:5},(_,i)=>i===dominant?0:.1+next());
      const rest=a.reduce((s,x)=>s+x,0);
      s.axisWeights=a.map((x,i)=>(next()<.5?-1:1)*(i===dominant?strength:(1-strength)*x/rest));
    }else throw RangeError('Unknown colour recipe');
    return s;
  }
  // Eleven 16-byte lanes. This is also the source of the CPU shade constants.
  function pack(f,offset,state={}){
    const s={...defaults(),...state},base=offset;
    const custom=array(s.paletteParams,8);
    const web=(!custom&&Object.hasOwn(legacy,s.palette||'lagoon'));
    const weights=array(s.axisWeights,5)?s.axisWeights:null;
    const powers=array(s.measureParams,4)?s.measureParams:null;
    const mod=array(s.mod,5)?s.mod:[1,0,0,0,0];
    const contrast=s.contrast<=128?s.contrast/128:1+(s.contrast-128)/127;
    for(const rgb of stops(s)){f.set([...rgb,1],offset);offset+=4}
    f.set([powers?12:s.measure,weights?5:s.colourAxis,s.mode,+!!s.classicTone,
       s.exposure,contrast,s.time/255,s.gate?sat(s.octave):-1,
       ...(powers||[1,0,0,0]),...(weights||[1,0,0,0,0]),web?(s.twist===0?2:1):0,...mod,
       [84,128,256,512][s.depth|0]||84],offset);
    return base+44;
  }
  function prepare(s={}){
    const f=new Float64Array(44);pack(f,0,s);
    const [measure,axis,mode,classic,exposure,contrast,time,gate]=f.subarray(20,28);
    const [web,source,lumaGain,tr,tg,tb,steps]=f.subarray(37);
    const relief=mode===2||mode===4;
    const ageTint=web===1&&axis===1&&time===0;
    const fast=ageTint&&measure===0&&mode<2&&gate<0;
    const audio=source!==1||lumaGain!==0||tr!==0||tg!==0||tb!==0;
    const conventional=Math.sqrt(steps*2);
    // For the browser's incremental exposure model a mean occupied pixel
    // carries a normalized mass of one. Per-measure scales keep a common
    // display range without a second cross-device histogram readback.
    const scale=[1,conventional,1,1/conventional,3,1,1/(steps*2),conventional,
                 1/4,1/5,1/4,48,1][measure]||1;
    const blend=Math.min(1,contrast),pal=f.subarray(0,20).map(x=>x*255);
    const bg=web?[pal[0],pal[1],pal[2]]:[0,0,0];
    // Reuse scratch words across pixels. Sample returns the same array.
    const values=new Float64Array(4);
    function sample(v,inv,sum,earlySum,squared,gain){
      if(v<=0)return values.fill(0);
      const base=(1-time)*v+time*inv;
      const mass=(1-time)*sum+time*earlySum;
      const mean=sum/v,early=inv>0?earlySum/inv:mean;
      const deviation=Math.sqrt(Math.max(0,squared/v-mean*mean));
      const potential=base>0?mass/base:mean,spread=deviation/(1+mean+deviation);
      let density;
      switch(measure){
        case 1:density=inv;break;
        case 2:density=Math.max(0,v-inv);break;
        case 3:density=mass;break;
        case 4:density=v*spread;break;
        case 5:density=v*(1-spread);break;
        case 6:density=squared;break;
        case 7:density=v/(1+mean);break;
        case 8:density=mean;break;
        case 9:density=Math.sqrt(Math.max(0,squared/v));break;
        case 10:density=deviation;break;
        case 11:density=sat(inv/v);break;
        case 12:{
          const p=f[28]*Math.log2(Math.max(1e-30,base*gain))+f[29]*Math.log2(1+potential)+
            f[30]*Math.log2(Math.max(1/4096,sat(inv/v)))+f[31]*spread;
          density=base>0?2**Math.max(-40,Math.min(40,p)):0;
          break;
        }
        default:density=base;break;
      }
      if(measure<8)density*=gain;
      let coord;
      switch(axis){
        case 0:coord=Math.log2(1+density*4096)/48;break;
        case 1:coord=Math.log1p(potential)/8.31776617;break;
        case 2:coord=Math.log1p(96*inv/v)/4.57471098;break;
        case 3:coord=spread;break;
        case 4:coord=.5+.5*(early-mean)/(1+mean+early);break;
        default:coord=.5+f[32]*(sat(Math.log2(1+density*4096)/48)-.5)
          +f[33]*(sat(Math.log1p(potential)/8.31776617)-.5)
          +f[34]*(sat(Math.log1p(96*inv/v)/4.57471098)-.5)
          +f[35]*(sat(spread)-.5)+f[36]*(sat(.5+.5*(early-mean)/(1+mean+early))-.5);
      }
      values[0]=density;values[1]=sat(coord);values[2]=potential;values[3]=spread;
      return values;
    }
    // The common case has no per-pixel logarithms or trigonometry. Keep it
    // separate so the worker can inline this even with the full colour stack.
    function veil(p,i,v,age,_a,_b,_c,_d,gain){
      p[i+3]=255;
      if(!(v>0)){p[i]=pal[0];p[i+1]=pal[1];p[i+2]=pal[2];return}
      const strength=v*gain,f2=strength*strength,t=sat(3.6*(age/v-.38));
      const lift=f2/(f2+1.8),core=f2/(f2+15),glow=f2/(f2+160);
      const a=1-lift,h=lift-core,c=(core-glow)*(1-t),d=(core-glow)*t;
      p[i]=exposure*(a*pal[0]+h*pal[4]+c*pal[8]+d*pal[12]+glow*pal[16]);
      p[i+1]=exposure*(a*pal[1]+h*pal[5]+c*pal[9]+d*pal[13]+glow*pal[17]);
      p[i+2]=exposure*(a*pal[2]+h*pal[6]+c*pal[10]+d*pal[14]+glow*pal[18]);
    }
    function pixel(p,i,v,age,inv,sum,earlySum,squared,gain,gradient=0){
      p[i+3]=255;
      if(!(v>0)){p[i]=bg[0];p[i+1]=bg[1];p[i+2]=bg[2];return}
      let strength,coord,lum=exposure;
      if(fast){strength=v*gain;coord=0}
      else{
        sample(v,inv,sum,earlySum,squared,gain);
        strength=values[0]*scale;
        coord=values[1];
        // Calibrate coordinate ranges against the chosen finite step horizon.
        if(axis===0)coord=(48*coord-5)/12;
        else if(axis===1)coord=(8.31776617*coord-1)/Math.log(steps*.75);
        else if(axis===2)coord=(coord-.12)*1.55;
        else if(axis===3)coord*=2.5;
        else if(axis===4)coord=.5+2.4*(coord-.42);
        if(relief)lum*=1+contrast*Math.max(-.35,Math.min(.35,gradient))*Math.min(1,strength/.25);
        if(mode>=3)lum*=1+.35*contrast*values[3];
        if(gate>=0){const z=(Math.log1p(values[2])/8.31776617-gate)/.18;lum*=.22+.78*Math.exp(-.5*z*z)}
      }
      if(ageTint)coord=sat(3.6*(age/v-.38));
      const t=sat(.5+contrast*(coord-.5));
      let r,g,b;
      if(web){
        const f2=strength*strength;
        const lift=f2/(f2+1.8),core=f2/(f2+15),glow=f2/(f2+160);
        const a=1-lift,h=lift-core,c=(core-glow)*(1-t),d=(core-glow)*t;
        r=a*pal[0]+h*pal[4]+c*pal[8]+d*pal[12]+glow*pal[16];
        g=a*pal[1]+h*pal[5]+c*pal[9]+d*pal[13]+glow*pal[17];
        b=a*pal[2]+h*pal[6]+c*pal[10]+d*pal[14]+glow*pal[18];
        if(classic)lum*=Math.asinh(3*sat(strength/6))/1.81844646;
      }else{
        const x=sat(strength/64);
        lum*=classic?Math.asinh(3*x)/1.81844646:Math.pow(Math.log1p(60*x)/4.11087386,.82);
        const pos=t*4,k=Math.min(3,Math.floor(pos)),w=pos-k,o=k*4;
        r=pal[o]+w*(pal[o+4]-pal[o]);
        g=pal[o+1]+w*(pal[o+5]-pal[o+1]);
        b=pal[o+2]+w*(pal[o+6]-pal[o+2]);
      }
      if(mode===0){r=g=b=web?luma(r,g,b):255}
      else if(blend<1){
        const gray=luma(r,g,b)*(1-blend);
        r=gray+blend*r;g=gray+blend*g;b=gray+blend*b;
      }
      if(audio){
        const y=luma(r,g,b)*lumaGain,peak=Math.max(r,g,b);
        r=source*r+y+peak*tr;g=source*g+y+peak*tg;b=source*b+y+peak*tb;
      }
      p[i]=lum*r;p[i+1]=lum*g;p[i+2]=lum*b;
    }
    const direct=fast&&mode===1&&!classic&&!audio&&contrast===1;
    return {fast,relief,pixel:direct?veil:pixel,sample};
  }
  return {legacy,palettes,modes,knobs,axes,measures,defaults,random,pack,swatches,prepare};
})();
if(typeof module!=='undefined')module.exports=OrbitColour;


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

// Generated by generate.cjs. Sedonibruht 2.1.9 canonical twist.
// q, c span all 16 coordinates. u is supported on 0, 1, 8, 9, 10.
function sedStep16(q, c, u) {
  const q0 = q[0];
  const q1 = q[1];
  const q2 = q[2];
  const q3 = q[3];
  const q4 = q[4];
  const q5 = q[5];
  const q6 = q[6];
  const q7 = q[7];
  const q8 = q[8];
  const q9 = q[9];
  const q10 = q[10];
  const q11 = q[11];
  const q12 = q[12];
  const q13 = q[13];
  const q14 = q[14];
  const q15 = q[15];
  const u0 = u[0];
  const u1 = u[1];
  const u8 = u[8];
  const u9 = u[9];
  const u10 = u[10];
  const tw1 = 2 * u1;
  const tw9 = 2 * u9;
  const tw10 = 2 * u10;
  const scaleD = 2 * (((((q0 * u0 + q1 * -u1) + q8 * -u8) + q9 * -u9) + q10 * -u10));
  const len0 = (((q0 * q0 + q1 * q1) + q2 * q2) + q3 * q3);
  const len1 = (((q4 * q4 + q5 * q5) + q6 * q6) + q7 * q7);
  const len2 = (((q8 * q8 + q9 * q9) + q10 * q10) + q11 * q11);
  const len3 = (((q12 * q12 + q13 * q13) + q14 * q14) + q15 * q15);
  const n2 = (len0 + len1) + (len2 + len3);
  const m0 = (((q4 * q15 + -q5 * q14) + q6 * q13) + -q7 * q12);
  const m1 = (((q4 * q14 + q5 * q15) + -q6 * q12) + -q7 * q13);
  const m2 = (((q4 * q13 + -q5 * q12) + -q6 * q15) + q7 * q14);
  const m3 = (((q2 * q15 + -q3 * q14) + q6 * q11) + -q7 * q10);
  const m4 = (((q1 * q15 + -q3 * q13) + q5 * q11) + -q7 * q9);
  const m5 = (((q2 * q14 + q3 * q15) + -q6 * q10) + -q7 * q11);
  const m6 = (((q1 * q14 + -q3 * q12) + q4 * q11) + -q6 * q9);
  const m7 = (((q2 * q13 + q3 * q12) + -q4 * q11) + -q5 * q10);
  const m8 = (((q1 * q13 + q3 * q15) + -q5 * q9) + -q7 * q11);
  const m9 = (((q2 * q12 + -q3 * q13) + -q4 * q10) + q5 * q11);
  const m10 = (((q1 * q12 + q3 * q14) + -q4 * q9) + -q6 * q11);
  const s0 = (-n2 * u0 + scaleD * q0);
  const s1 = ((n2 * u1 + scaleD * q1) + tw10 * m0);
  const s2 = (scaleD * q2 + -tw9 * m0);
  const s3 = ((scaleD * q3 + tw9 * m1) + -tw10 * m2);
  const s4 = ((scaleD * q4 + tw9 * m3) + -tw10 * m4);
  const s5 = ((scaleD * q5 + -tw9 * m5) + tw10 * m6);
  const s6 = ((scaleD * q6 + tw9 * m7) + -tw10 * m8);
  const s7 = ((scaleD * q7 + -tw9 * m9) + tw10 * m10);
  const s8 = (n2 * u8 + scaleD * q8);
  const s9 = (n2 * u9 + scaleD * q9);
  const s10 = ((n2 * u10 + scaleD * q10) + tw1 * m0);
  const s11 = (scaleD * q11 + -tw1 * m1);
  const s12 = (scaleD * q12 + -tw1 * m3);
  const s13 = (scaleD * q13 + tw1 * m5);
  const s14 = (scaleD * q14 + -tw1 * m7);
  const s15 = (scaleD * q15 + tw1 * m9);
  q[0] = (((((c[0] + s0 * u0) + s1 * u1) + s8 * u8) + s9 * u9) + s10 * u10);
  q[1] = (((((c[1] + s1 * u0) + -s0 * u1) + s9 * u8) + -s8 * u9) + -s11 * u10);
  q[2] = (((((c[2] + s2 * u0) + -s3 * u1) + s10 * u8) + s11 * u9) + -s8 * u10);
  q[3] = (((((c[3] + s3 * u0) + s2 * u1) + s11 * u8) + -s10 * u9) + s9 * u10);
  q[4] = (((((c[4] + s4 * u0) + -s5 * u1) + s12 * u8) + s13 * u9) + s14 * u10);
  q[5] = (((((c[5] + s5 * u0) + s4 * u1) + s13 * u8) + -s12 * u9) + s15 * u10);
  q[6] = (((((c[6] + s6 * u0) + s7 * u1) + s14 * u8) + -s15 * u9) + -s12 * u10);
  q[7] = (((((c[7] + s7 * u0) + -s6 * u1) + s15 * u8) + s14 * u9) + -s13 * u10);
  q[8] = (((((c[8] + s8 * u0) + -s9 * u1) + -s0 * u8) + s1 * u9) + s2 * u10);
  q[9] = (((((c[9] + s9 * u0) + s8 * u1) + -s1 * u8) + -s0 * u9) + -s3 * u10);
  q[10] = (((((c[10] + s10 * u0) + s11 * u1) + -s2 * u8) + s3 * u9) + -s0 * u10);
  q[11] = (((((c[11] + s11 * u0) + -s10 * u1) + -s3 * u8) + -s2 * u9) + s1 * u10);
  q[12] = (((((c[12] + s12 * u0) + s13 * u1) + -s4 * u8) + s5 * u9) + s6 * u10);
  q[13] = (((((c[13] + s13 * u0) + -s12 * u1) + -s5 * u8) + -s4 * u9) + s7 * u10);
  q[14] = (((((c[14] + s14 * u0) + -s15 * u1) + -s6 * u8) + -s7 * u9) + -s4 * u10);
  q[15] = (((((c[15] + s15 * u0) + s14 * u1) + -s7 * u8) + s6 * u9) + -s5 * u10);
  return q;
}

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
