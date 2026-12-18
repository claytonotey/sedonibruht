// One bit-reversed complex row per workgroup. Offsets count complex pairs.
__kernel void spiral_main(__global const float* src, __global float* dst,
                          __global const unsigned* cfg) {
    const unsigned row=get_group_id(0), lane=get_local_id(0), stride=get_local_size(0);
    if(row>=cfg[0]) return;
    const unsigned base=cfg[2+2*row], n=cfg[3+2*row];
    if((n!=512 && n!=1024 && n!=2048) || base>cfg[1] || n>cfg[1]-base) return;
    __local float re[2048], im[2048];
    for(unsigned j=lane;j<n;j+=stride){
        re[j]=src[2*(base+j)];
        im[j]=src[2*(base+j)+1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(unsigned span=1;span<n;span*=2){
        for(unsigned pair=lane;pair<n/2;pair+=stride){
            const unsigned k=pair&(span-1), p=2*pair-k, q=p+span;
            const float angle=-3.141592653589793f*(float)k/(float)span;
            const float c=cos(angle), s=sin(angle);
            const float ar=re[p], ai=im[p], br=re[q], bi=im[q];
            const float vr=br*c-bi*s, vi=bi*c+br*s;
            re[p]=ar+vr; im[p]=ai+vi;
            re[q]=ar-vr; im[q]=ai-vi;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for(unsigned j=lane;j<n;j+=stride){
        dst[2*(base+j)]=re[j];
        dst[2*(base+j)+1]=im[j];
    }
}
