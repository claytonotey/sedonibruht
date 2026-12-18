// Galaxy 0.12.4 Plummer M2L for a complete level of previously accepted far links.
// One target per group. Each active lane owns one Cartesian Taylor coefficient.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> cfg: array<u32>;

var<workgroup> shape: vec2<u32>;
var<workgroup> interval: vec2<u32>;
var<workgroup> radial: array<f32,6>;
var<workgroup> deriv: array<f32,112>;
var<workgroup> moment: array<f32,336>;

fn weight(bits:u32, shift:i32)->f32 {
  let expBits=i32(bits >> 23u)+shift;
  if (expBits<=0) {return 0.0;}
  return bitcast<f32>((bits & 0x7fffffu) | (u32(expBits)<<23u));
}

@compute @workgroup_size(64)
fn spiral_main(@builtin(workgroup_id) group:vec3<u32>, @builtin(num_workgroups) grid:vec3<u32>,
               @builtin(local_invocation_index) k:u32) {
  if(k==0u){shape=vec2<u32>(cfg[0],cfg[2]);}
  let info=workgroupUniformLoad(&shape);
  let p=info.x; let ns=cfg[1]; let nt=info.y; let eps=bitcast<f32>(cfg[3]);
  let w=cfg[4];
  for(var t=group.x;t<nt;t+=grid.x){
    let row=6u+t; let edgeBase=7u+nt;
    let table=edgeBase+cfg[5]+8u*min(k,w-1u);
    let degree=cfg[table]; let fbits=cfg[table+1u];
    let prev=cfg[table+2u]; let prev2=cfg[table+3u];
    let axis=cfg[table+4u]; let num=f32(cfg[table+5u]);
    let terms=cfg[table+6u]; let indices=cfg[table+7u];
    let a=(ns+t)*(4u+w);
    let centerA=vec3<f32>(src[a],src[a+1u],src[a+2u]);
    let targetExp=i32(src[a+3u]);
    var acc=0.0;
    if(k<w){acc=src[a+4u+k];}
    if(k==0u){interval=vec2<u32>(cfg[row],cfg[row+1u]);}
    let edges=workgroupUniformLoad(&interval);
    for(var edge=edges.x;edge<edges.y;edge++) {
      let b=cfg[edgeBase+edge]*(4u+w);
      let delta=vec3<f32>(src[b],src[b+1u],src[b+2u])-centerA;
      let sourceExp=i32(src[b+3u]);
      let extent=max(abs(delta.x),max(abs(delta.y),abs(delta.z)));
      let expDist=i32(bitcast<u32>(extent)>>23u)-127;
      let scaleExp=clamp(max(max(sourceExp,targetExp),expDist),-32,126);
      let invScale=bitcast<f32>(u32(127-scaleExp)<<23u);
      let d=delta*invScale;
      if(k==0u){
        let e=eps*invScale;
        let inv=inverseSqrt(dot(d,d)+e*e);
        let inv2=inv*inv;
        var g=-inv;
        for(var i=0u;i<=p;i++){
          let u=g*invScale;
          radial[i]=select(u,0.0,(bitcast<u32>(u)&0x7f800000u)==0x7f800000u);
          if(i<p){g=-f32(2u*i+1u)*g*inv2;}
        }
        deriv[0]=radial[p];
      }
      if(k<w){
        let m=src[b+4u+k];
        for(var j=0u;j<=p-degree;j++){
          let exponent=i32(degree)*(sourceExp-scaleExp)+i32(j)*(targetExp-scaleExp);
          moment[j*w+k]=m*weight(fbits,exponent);
        }
      }
      workgroupBarrier();
      // Tausch recurrence. Alternate shared rows so no old term is overwritten.
      var old=0u;
      for(var level=1u;level<=p;level++){
        let next=56u-old;
        if(k==0u){deriv[next]=radial[p-level];}
        else if(k<w && degree<=level){
          var v=d[axis]*deriv[old+prev];
          if(num>0.0){v+=num*deriv[old+prev2];}
          deriv[next+k]=v;
        }
        workgroupBarrier();
        old=next;
      }
      if(k<w){
        var sum=0.0;
        for(var n=0u;n<terms;n++){sum+=deriv[old+cfg[indices+n]]*moment[degree*w+n];}
        let factor=bitcast<f32>(fbits);
        acc+=sum*select(factor,-factor,(degree&1u)==1u);
      }
      workgroupBarrier();
    }
    if(k<w){dst[t*w+k]=acc;}
    workgroupBarrier();
  }
}
