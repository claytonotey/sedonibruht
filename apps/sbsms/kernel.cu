// One bit-reversed complex row per block. Offsets count complex pairs.
extern "C" __global__ void spiral_main(const float* src, float* dst, const unsigned* cfg) {
    const unsigned row=blockIdx.x, lane=threadIdx.x, stride=blockDim.x;
    if(row>=cfg[0]) return;
    const unsigned base=cfg[2+2*row], n=cfg[3+2*row];
    if((n!=512 && n!=1024 && n!=2048) || base>cfg[1] || n>cfg[1]-base) return;
    __shared__ float re[2048], im[2048];
    for(unsigned j=lane;j<n;j+=stride){
        re[j]=src[2*(base+j)];
        im[j]=src[2*(base+j)+1];
    }
    __syncthreads();
    for(unsigned span=1;span<n;span*=2){
        for(unsigned pair=lane;pair<n/2;pair+=stride){
            const unsigned k=pair&(span-1), p=2*pair-k, q=p+span;
            const float angle=-3.141592653589793f*float(k)/float(span);
            const float c=cosf(angle), s=sinf(angle);
            const float ar=re[p], ai=im[p], br=re[q], bi=im[q];
            const float vr=br*c-bi*s, vi=bi*c+br*s;
            re[p]=ar+vr; im[p]=ai+vi;
            re[q]=ar-vr; im[q]=ai-vi;
        }
        __syncthreads();
    }
    for(unsigned j=lane;j<n;j+=stride){
        dst[2*(base+j)]=re[j];
        dst[2*(base+j)+1]=im[j];
    }
}
