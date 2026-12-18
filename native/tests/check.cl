__kernel void spiral_main(__global const float *src,__global float *dst,__global const unsigned *cfg){
    const size_t i=get_global_id(0);
    if(i<cfg[0]) dst[i]=2*src[i]+as_float(cfg[1]);
}
