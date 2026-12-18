// Test-only CPU execution of the distributed CUDA and OpenCL source bodies.
// A workgroup runs as one pthread per lane. Groups execute serially.
// These checks exercise formulas, indexing and barriers, not driver codegen.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace simulated {
struct Dim { unsigned x; };
static thread_local Dim threadIdx,blockIdx,blockDim,gridDim;
static pthread_barrier_t groupBarrier;
static unsigned get_group_id(int){return blockIdx.x;}
static unsigned get_local_id(int){return threadIdx.x;}
static unsigned get_num_groups(int){return gridDim.x;}
static unsigned get_local_size(int){return blockDim.x;}
static unsigned get_global_id(int){return blockIdx.x*blockDim.x + threadIdx.x;}
static float rsqrt(float x){return 1.f/std::sqrt(x);}
static unsigned as_uint(float v){unsigned out;std::memcpy(&out,&v,4);return out;}
static float as_float(unsigned v){float out;std::memcpy(&out,&v,4);return out;}
using std::fma;
using std::sin;
using std::cos;
using std::fabs;
using std::fmax;
#define __local static
#define __kernel
#define __global
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __uint_as_float as_float
#define __float_as_uint as_uint
#define rsqrtf rsqrt
#define barrier(flags) ((void)pthread_barrier_wait(&groupBarrier))
#define __syncthreads() barrier(0)

namespace cl {
namespace sed {
#include "../../apps/sedonibruht/kernel.cl"
}
namespace fft {
#include "../../apps/sbsms/kernel.cl"
}
namespace reel {
#include "../../apps/reelsort/kernel.cl"
}
#undef RS_FN
#undef RS_RO
#undef RS_RW
#undef RS_CFG
namespace near_field {
#include "../../apps/galaxy/kernel.cl"
}
namespace m2l {
#include "../../apps/galaxy/m2l/kernel.cl"
}
}
namespace cu {
// extern "C" needs different names for each imported CUDA kernel.
#define spiral_main spiral_sed
#include "../../apps/sedonibruht/kernel.cu"
#undef spiral_main
#define spiral_main spiral_fft
#include "../../apps/sbsms/kernel.cu"
#undef spiral_main
#define spiral_main spiral_reel
#include "../../apps/reelsort/kernel.cu"
#undef spiral_main
#undef RS_FN
#undef RS_RO
#undef RS_RW
#undef RS_CFG
#define spiral_main spiral_near
#include "../../apps/galaxy/kernel.cu"
#undef spiral_main
#define spiral_main spiral_m2l
#include "../../apps/galaxy/m2l/kernel.cu"
#undef spiral_main
}
#undef __local
#undef __kernel
#undef __global
#undef __global__
#undef __device__
#undef __forceinline__
#undef __shared__
#undef __uint_as_float
#undef __float_as_uint
#undef rsqrtf
#undef barrier
#undef __syncthreads

using Kernel=void(*)(const float*,float*,const unsigned*);
static Kernel choose(const std::string& stem,bool cuda){
    if(stem=="apps/sedonibruht/kernel") return cuda?cu::spiral_sed:cl::sed::spiral_main;
    if(stem=="apps/sbsms/kernel") return cuda?cu::spiral_fft:cl::fft::spiral_main;
    if(stem=="apps/reelsort/kernel") return cuda?cu::spiral_reel:cl::reel::spiral_main;
    if(stem=="apps/galaxy/kernel") return cuda?cu::spiral_near:cl::near_field::spiral_main;
    if(stem=="apps/galaxy/m2l/kernel") return cuda?cu::spiral_m2l:cl::m2l::spiral_main;
    throw std::runtime_error("Missing emulated kernel "+stem);
}
struct Job {
    Kernel kernel;
    const float* src;
    float* dst;
    const unsigned* cfg;
    unsigned groups,lanes;
    std::mutex lock;
    std::condition_variable cv;
    int start=0;
    struct Worker { Job* job; unsigned lane; };
    static void* launch(void* data){
        auto& worker=*static_cast<Worker*>(data);
        Job& j=*worker.job;
        {
            std::unique_lock<std::mutex> guard(j.lock);
            j.cv.wait(guard,[&]{return j.start!=0;});
            if(j.start<0) return nullptr;
        }
        blockDim.x=j.lanes;gridDim.x=j.groups;threadIdx.x=worker.lane;
        for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x) {
            j.kernel(j.src,j.dst,j.cfg);
            pthread_barrier_wait(&groupBarrier);
        }
        return nullptr;
    }
    void run(){
        std::vector<pthread_t> threads(lanes);
        std::vector<Worker> workers(lanes);
        if(pthread_barrier_init(&groupBarrier,nullptr,lanes))
            throw std::runtime_error("Cannot create test barrier");
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr,512*1024);
        unsigned count=0;
        for(;count<lanes;++count){
            workers[count]={this,count};
            if(pthread_create(&threads[count],&attr,launch,&workers[count])) break;
        }
        pthread_attr_destroy(&attr);
        {
            std::lock_guard<std::mutex> guard(lock);
            start=count==lanes?1:-1;
        }
        cv.notify_all();
        for(unsigned i=0;i<count;++i) pthread_join(threads[i],nullptr);
        pthread_barrier_destroy(&groupBarrier);
        if(count<lanes) throw std::runtime_error("Too few threads for the emulation test");
    }
};
} // namespace simulated
