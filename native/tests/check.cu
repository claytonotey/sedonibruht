extern "C" __global__ void spiral_main(const float *src,float *dst,const unsigned *cfg){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cfg[0]) dst[i]=2*src[i]+__uint_as_float(cfg[1]);
}
