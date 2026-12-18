// Deliberately small fake driver for the check.cl and check.cu host ABI.
// No kernel source is executed. Counters check lifetime and compile caches.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>

using H=void*;
using S=std::size_t;
using U=unsigned;
using B=std::uint64_t;
using D=unsigned long long;
static int objects,programs,depth,launches,builds;
static int platform,device,context,queue,kernel,module,entry;
static H args[3];
struct Validate {
    ~Validate(){
        assert(objects==0 && programs==0 && depth==0);
        assert((launches==12 && builds==2) || (launches==6 && builds==1));
    }
} validate;
static void compute(H a,H b,H c,S work) {
    auto src=static_cast<const float*>(a);
    auto dst=static_cast<float*>(b);
    auto cfg=static_cast<const U*>(c);
    float shift;
    std::memcpy(&shift,cfg+1,4);
    assert(cfg[0]<=work && work-cfg[0]<64);
    for(unsigned i=0;i<cfg[0];++i)dst[i]=2*src[i]+shift;
    ++launches;
}
extern "C" {
int clGetPlatformIDs(U,H* p,U* n){if(n)*n=1;if(p)*p=&platform;return 0;}
int clGetDeviceIDs(H p,B type,U,H* d,U* n){assert(p==&platform&&type==4);if(n)*n=1;if(d)*d=&device;return 0;}
int clGetDeviceInfo(H d,U id,S,H out,S* n){
    assert(d==&device && id==0x102b);if(n)*n=5;if(out)std::memcpy(out,"Mock",5);return 0;
}
H clCreateContext(const std::intptr_t*,U n,const H* d,void(*)(const char*,const void*,S,H),H,int* err){
    assert(n==1 && *d==&device);++objects;*err=0;return &context;
}
int clReleaseContext(H p){assert(p==&context);--objects;return 0;}
H clCreateCommandQueue(H c,H d,B props,int* err){
    assert(c==&context&&d==&device&&!props);++objects;*err=0;return &queue;
}
int clGetCommandQueueInfo(H q,U key,S,H out,S*){
    assert(q==&queue);
    if(key==0x1090)*static_cast<H*>(out)=&context;
    else if(key==0x1091)*static_cast<H*>(out)=&device;
    else if(key==0x1093)*static_cast<B*>(out)=0;
    else return -1;
    return 0;
}
int clReleaseCommandQueue(H p){assert(p==&queue);--objects;return 0;}
H clCreateProgramWithSource(H,U count,const char** source,const S*,int* err) {
    assert(count==1 && std::strstr(*source,"__kernel"));++programs;*err=0;return &programs;
}
int clBuildProgram(H,U,const H*,const char* opts,void(*)(H,H),H) {
    assert(!std::strcmp(opts,"-cl-std=CL1.2"));++builds;return 0;
}
int clGetProgramBuildInfo(H,H,U,S,H,S*){return -1;}
int clReleaseProgram(H){--programs;return 0;}
H clCreateKernel(H,const char* name,int* err) {
    assert(!std::strcmp(name,"spiral_main"));*err=0;++objects;return &kernel;
}
int clReleaseKernel(H k){assert(k==&kernel);--objects;return 0;}
H clCreateBuffer(H,B,S n,H,int* err){++objects;*err=0;return std::malloc(n);}
int clReleaseMemObject(H p){--objects;std::free(p);return 0;}
int clSetKernelArg(H k,U i,S bytes,const void* ptr){
    assert(k==&kernel && i<3 && bytes==sizeof(H));args[i]=*static_cast<const H*>(ptr);return 0;
}
int clEnqueueWriteBuffer(H,H b,U blocking,S off,S n,const void* p,U,const H*,H*){
    assert(blocking && !off);std::memcpy(b,p,n);return 0;
}
int clEnqueueReadBuffer(H,H b,U blocking,S off,S n,H p,U,const H*,H*){
    assert(blocking && !off);std::memcpy(p,b,n);return 0;
}
int clEnqueueNDRangeKernel(H q,H k,U dims,const S*,const S* global,const S* local,U,const H*,H*){
    assert(q==&queue && k==&kernel && dims==1 && *local==64);
    compute(args[0],args[1],args[2],*global);return 0;
}
int clFinish(H){return 0;}

int cuInit(U flags){assert(!flags);return 0;}
int cuDeviceGet(int* d,int i){*d=i;return 0;}
int cuDeviceGetName(char* dst,int n,int){assert(n>4);std::strcpy(dst,"Mock");return 0;}
int cuDeviceGetAttribute(int* p,int which,int){*p=which==75?12:0;return 0;}
int cuDevicePrimaryCtxRetain(H* c,int){++objects;*c=&context;return 0;}
int cuDevicePrimaryCtxRelease_v2(int){--objects;return 0;}
int cuCtxPushCurrent_v2(H c){assert(c==&context);++depth;return 0;}
int cuCtxPopCurrent_v2(H* c){*c=&context;--depth;return 0;}
int cuModuleLoadData(H* m,const void* ptx){
    assert(depth==1 && !std::strcmp(static_cast<const char*>(ptx),"PTX"));
    *m=&module;++objects;return 0;
}
int cuModuleGetFunction(H* f,H m,const char* name){
    assert(m==&module && !std::strcmp(name,"spiral_main"));*f=&entry;return 0;
}
int cuModuleUnload(H m){assert(m==&module);--objects;return 0;}
int cuGetErrorName(int,const char**){return -1;}
int cuMemAlloc_v2(D* p,S n){*p=reinterpret_cast<D>(std::malloc(n));++objects;return 0;}
int cuMemFree_v2(D p){std::free(reinterpret_cast<H>(p));--objects;return 0;}
int cuMemcpyHtoD_v2(D dst,const void* src,S n){std::memcpy(reinterpret_cast<H>(dst),src,n);return 0;}
int cuMemcpyDtoH_v2(void* dst,D src,S n){std::memcpy(dst,reinterpret_cast<H>(src),n);return 0;}
int cuLaunchKernel(H f,U gx,U gy,U gz,U lx,U ly,U lz,U bytes,H,void** params,void** extra){
    assert(f==&entry&&gy==1&&gz==1&&lx==64&&ly==1&&lz==1&&!bytes&&!extra&&depth==1);
    auto ptr=[&](int i){return reinterpret_cast<H>(*static_cast<const D*>(params[i]));};
    compute(ptr(0),ptr(1),ptr(2),gx*lx);return 0;
}
int cuStreamSynchronize(H){return 0;}

int nvrtcGetNumSupportedArchs(int* n){*n=3;return 0;}
int nvrtcGetSupportedArchs(int* a){a[0]=75;a[1]=86;a[2]=121;return 0;}
int nvrtcCreateProgram(H* p,const char* text,const char*,int,const char*const*,const char*const*){
    assert(std::strstr(text,"__global__"));*p=&programs;++programs;return 0;
}
int nvrtcDestroyProgram(H* p){*p=nullptr;--programs;return 0;}
int nvrtcCompileProgram(H,int n,const char*const* opts){
    assert(n==2 && std::strstr(opts[0],"compute_86") && std::strstr(opts[1],"c++17"));++builds;return 0;
}
int nvrtcGetProgramLogSize(H,S*){return -1;}
int nvrtcGetProgramLog(H,char*){return -1;}
int nvrtcGetPTXSize(H,S* n){*n=4;return 0;}
int nvrtcGetPTX(H,char* dst){std::strcpy(dst,"PTX");return 0;}
const char* nvrtcGetErrorString(int){return "mock";}
}
