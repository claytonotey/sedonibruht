// JZ-FMM Plummer leaf pass, Galaxy 0.12.4. See LICENSE-JZ-FMM.
// Input and output layout is in README.md. Launch exactly 128 lanes.
__kernel void spiral_main(__global const float* src,__global float* dst,__global const unsigned* cfg) {
    const unsigned lane=get_local_id(0), grid=get_num_groups(0);
    const unsigned n=cfg[0], leaves=cfg[1];
    const float eps=as_float(cfg[2]);
    const unsigned ofs=5u+leaves, used=ofs+leaves+1u, links=used+leaves;
    __local float partials[4][128];
    for(unsigned leaf=get_group_id(0);leaf<leaves;leaf+=grid){
        const unsigned lo=cfg[4+leaf], size=cfg[5+leaf]-lo;
        const unsigned stripes=128/size, stripe=lane/size, i=lo+lane%size;
        float acc[4]={0,0,0,0};
        const float x=src[4*i], y=src[4*i+1], z=src[4*i+2];
        if(stripe<stripes){
            const unsigned start=cfg[ofs+leaf], stop=start+cfg[used+leaf];
            for(unsigned slot=start;slot<stop;++slot){
                const unsigned other=cfg[links+slot], end=cfg[5+other];
                for(unsigned j=cfg[4+other]+stripe;j<end;j+=stripes){
                    if(i==j)continue;
                    const float dx=src[4*j]-x, dy=src[4*j+1]-y, dz=src[4*j+2]-z;
                    const float inv=rsqrt(dx*dx+dy*dy+dz*dz+eps*eps);
                    const float pot=-src[4*j+3]*inv, grad=pot*(inv*inv);
                    acc[0]+=pot;acc[1]+=grad*dx;acc[2]+=grad*dy;acc[3]+=grad*dz;
                }
            }
        }
        for(unsigned a=0;a<4;++a)partials[a][lane]=acc[a];
        barrier(CLK_LOCAL_MEM_FENCE);
        if(stripe==0){
            for(unsigned a=0;a<4;++a){
                float sum=0, carry=0;
                for(unsigned k=0;k<stripes;++k){
                    const float addend=partials[a][lane+k*size]-carry;
                    const float next=sum+addend;
                    carry=(next-sum)-addend;
                    sum=next;
                }
                dst[4*i+a]=src[4*(n+i)+a]+sum;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
