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
