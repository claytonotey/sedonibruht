#!/usr/bin/env bash
# Emit standalone OpenCL C and NVRTC inputs. No include paths required.
set -euo pipefail
cd "$(dirname "$0")"
{
    cat <<'CL'
// Generated from pixel.inc by bake.sh
#define RS_FN static inline
#define RS_RO __global const float*
#define RS_RW __global float*
#define RS_CFG __global const unsigned*
CL
    cat pixel.inc
    cat <<'CL'
__kernel void spiral_main(RS_RO src, RS_RW dst, RS_CFG cfg) {
    rs_pixel(src,dst,cfg,(unsigned)get_global_id(0));
}
CL
} > kernel.cl
{
    cat <<'CU'
// Generated from pixel.inc by bake.sh
#define RS_FN static __device__ __forceinline__
#define RS_RO const float*
#define RS_RW float*
#define RS_CFG const unsigned*
CU
    cat pixel.inc
    cat <<'CU'
extern "C" __global__ void spiral_main(RS_RO src, RS_RW dst, RS_CFG cfg) {
    rs_pixel(src,dst,cfg,blockIdx.x*blockDim.x+threadIdx.x);
}
CU
} > kernel.cu
