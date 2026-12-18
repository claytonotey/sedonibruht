// Spiral compute 1.0. C++17, 64-bit Linux, -ldl.
// This is the host ABI for the three-buffer kernels, not a kernel translator.
#pragma once
#include <algorithm>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace spiral {
enum class Backend { OpenCL, CUDA };

// Caller owns all three handles. Use an in-order OpenCL queue.
struct OpenCLBinding {
    void *context = nullptr, *device = nullptr, *queue = nullptr;
};

namespace gpu_detail {
using std::size_t;
using Word = std::uint32_t;
using Bits = std::uint64_t;
using Handle = void*;
static_assert(sizeof(float)==4 && sizeof(unsigned)==4 && sizeof(void*)==8,
              "Spiral compute requires the 64-bit Linux GPU driver ABI");

class Library {
    Handle handle = nullptr;
public:
    explicit Library(std::initializer_list<const char*> names) {
        std::string message;
        for (const char* name : names) {
            handle=dlopen(name,RTLD_NOW|RTLD_LOCAL);
            if (handle) return;
            const char* err=dlerror();
            if (message.empty()) message = err ? err : name;
        }
        throw std::runtime_error("Could not load GPU library: "+message);
    }
    ~Library(){ if (handle) dlclose(handle); }
    Library(const Library&)=delete;
    Library& operator=(const Library&)=delete;
    template<class Signature>
    Signature* symbol(const char* name) {
        auto f=reinterpret_cast<Signature*>(dlsym(handle,name));
        if(!f) throw std::runtime_error(std::string("Missing GPU function ")+name);
        return f;
    }
};

inline std::string source(const std::string& path) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    if(!in) throw std::runtime_error("Cannot read kernel "+path);
    auto length=in.tellg();
    if(length<=0 || length>16*1024*1024)
        throw std::runtime_error("Invalid kernel length for "+path);
    std::string s(static_cast<size_t>(length),'\0');
    if(!in.seekg(0).read(s.data(),length) || s.find('\0')!=std::string::npos)
        throw std::runtime_error("Invalid kernel source in "+path);
    return s;
}

inline size_t bytes(size_t n) {
    if(!n || n>std::numeric_limits<Word>::max())
        throw std::invalid_argument("GPU buffer must have 1 to 2^32-1 words");
    return n*4;
}
inline void shape(size_t groups,size_t lanes) {
    if(!groups || !lanes || lanes>1024 || groups>std::numeric_limits<Word>::max()/lanes)
        throw std::invalid_argument("Invalid 1-D GPU dispatch dimensions");
}

struct Buffers {
    const float* input;
    float* output;
    const Word* config;
    size_t inputBytes,outputBytes,configBytes;
};

template<class T> struct Buffer {
    T ptr{};
    size_t capacity{};
};

// The dynamically linked ABI below uses opaque pointer handles, uint32
// selectors and uint64 bitfields. OpenCL and NVIDIA are loaded independently.
struct OpenCL {
    Library lib{"libOpenCL.so.1","libOpenCL.so"};
    using I=std::int32_t;
    using U=Word;
    using H=Handle;
    using S=size_t;
    using ErrorCallback=void(*)(const char*,const void*,S,void*);
    using BuildCallback=void(*)(H,void*);
#define SPIRAL_CL_FN(name, ...) using name##_fn=__VA_ARGS__; name##_fn* name=lib.symbol<name##_fn>(#name)
    SPIRAL_CL_FN(clGetPlatformIDs,I(U,H*,U*));
    SPIRAL_CL_FN(clGetDeviceIDs,I(H,Bits,U,H*,U*));
    SPIRAL_CL_FN(clGetDeviceInfo,I(H,U,S,H,S*));
    SPIRAL_CL_FN(clCreateContext,H(const std::intptr_t*,U,const H*,ErrorCallback,H,I*));
    SPIRAL_CL_FN(clReleaseContext,I(H));
    SPIRAL_CL_FN(clCreateCommandQueue,H(H,H,Bits,I*));
    SPIRAL_CL_FN(clGetCommandQueueInfo,I(H,U,S,H,S*));
    SPIRAL_CL_FN(clReleaseCommandQueue,I(H));
    SPIRAL_CL_FN(clCreateProgramWithSource,H(H,U,const char**,const S*,I*));
    SPIRAL_CL_FN(clBuildProgram,I(H,U,const H*,const char*,BuildCallback,H));
    SPIRAL_CL_FN(clGetProgramBuildInfo,I(H,H,U,S,H,S*));
    SPIRAL_CL_FN(clReleaseProgram,I(H));
    SPIRAL_CL_FN(clCreateKernel,H(H,const char*,I*));
    SPIRAL_CL_FN(clReleaseKernel,I(H));
    SPIRAL_CL_FN(clCreateBuffer,H(H,Bits,S,H,I*));
    SPIRAL_CL_FN(clReleaseMemObject,I(H));
    SPIRAL_CL_FN(clSetKernelArg,I(H,U,S,const void*));
    SPIRAL_CL_FN(clEnqueueWriteBuffer,I(H,H,U,S,S,const void*,U,const H*,H*));
    SPIRAL_CL_FN(clEnqueueReadBuffer,I(H,H,U,S,S,H,U,const H*,H*));
    SPIRAL_CL_FN(clEnqueueNDRangeKernel,I(H,H,U,const S*,const S*,const S*,U,const H*,H*));
    SPIRAL_CL_FN(clFinish,I(H));
#undef SPIRAL_CL_FN
    OpenCLBinding bind;
    bool owned=false;
    std::string name;
    std::map<std::string,H> kernels;
    Buffer<H> input,output,config;

    static void check(I status,const std::string& op) {
        if(status==-1001)
            throw std::runtime_error("No OpenCL platforms. Install a device vendor OpenCL runtime.");
        if(status) throw std::runtime_error(op+" failed with OpenCL status "+std::to_string(status));
    }
    void identify() {
        S n=0;
        check(clGetDeviceInfo(bind.device,0x102B,0,nullptr,&n),"CL_DEVICE_NAME");
        std::vector<char> s(n+1);
        check(clGetDeviceInfo(bind.device,0x102B,n,s.data(),nullptr),"CL_DEVICE_NAME");
        name=std::string("OpenCL / ")+s.data();
    }
    void init(unsigned index) {
        U count=0;
        check(clGetPlatformIDs(0,nullptr,&count),"clGetPlatformIDs");
        std::vector<H> platforms(count);
        if(count) check(clGetPlatformIDs(count,platforms.data(),nullptr),"clGetPlatformIDs");
        for(H p : platforms) {
            U n=0;
            constexpr Bits GPU=4;
            I status=clGetDeviceIDs(p,GPU,0,nullptr,&n);
            if(status==-1) continue; // CL_DEVICE_NOT_FOUND
            check(status,"clGetDeviceIDs");
            if(index>=n){index-=n;continue;}
            std::vector<H> devices(n);
            check(clGetDeviceIDs(p,GPU,n,devices.data(),nullptr),"clGetDeviceIDs");
            bind.device=devices[index];
            break;
        }
        if(!bind.device) throw std::runtime_error("Requested OpenCL GPU not present");
        identify();
        owned=true;
        I status=0;
        bind.context=clCreateContext(nullptr,1,&bind.device,nullptr,nullptr,&status);
        check(status,"clCreateContext");
        bind.queue=clCreateCommandQueue(bind.context,bind.device,0,&status);
        check(status,"clCreateCommandQueue");
    }
    void init(OpenCLBinding supplied) {
        if(!supplied.context || !supplied.device || !supplied.queue)
            throw std::invalid_argument("Incomplete OpenCL binding");
        bind=supplied;
        H context=nullptr, device=nullptr;
        Bits properties=0;
        check(clGetCommandQueueInfo(bind.queue,0x1090,sizeof(H),&context,nullptr),"CL_QUEUE_CONTEXT");
        check(clGetCommandQueueInfo(bind.queue,0x1091,sizeof(H),&device,nullptr),"CL_QUEUE_DEVICE");
        check(clGetCommandQueueInfo(bind.queue,0x1093,sizeof(Bits),&properties,nullptr),"CL_QUEUE_PROPERTIES");
        if(bind.context!=context || bind.device!=device || (properties&1))
            throw std::invalid_argument("Use a matching OpenCL context, device and in-order queue");
        identify();
    }
    ~OpenCL() {
        for(auto& item:kernels) if(item.second) clReleaseKernel(item.second);
        for(auto p:{input.ptr,output.ptr,config.ptr}) if(p) clReleaseMemObject(p);
        if(owned && bind.queue) clReleaseCommandQueue(bind.queue);
        if(owned && bind.context) clReleaseContext(bind.context);
    }
    H compile(const std::string& stem) {
        auto& result=kernels[stem];
        if(result) return result;
        const auto path=stem+".cl";
        const auto text=source(path);
        const char* code=text.c_str();
        I err=0;
        H program=clCreateProgramWithSource(bind.context,1,&code,nullptr,&err);
        check(err,"clCreateProgramWithSource");
        std::unique_ptr<void,decltype(clReleaseProgram)> guard(program,clReleaseProgram);
        err=clBuildProgram(program,1,&bind.device,"-cl-std=CL1.2",nullptr,nullptr);
        if(err) {
            S length=0;
            clGetProgramBuildInfo(program,bind.device,0x1183,0,nullptr,&length);
            std::vector<char> log(length+1);
            if(length) clGetProgramBuildInfo(program,bind.device,0x1183,length,log.data(),nullptr);
            check(err,"clBuildProgram "+path+"\n"+log.data());
        }
        H kernel=clCreateKernel(program,"spiral_main",&err);
        check(err,"clCreateKernel "+path);
        result=kernel;
        return result;
    }
    void reserve(Buffer<H>& buf,S needed,Bits flags) {
        if(buf.capacity>=needed) return;
        if(buf.ptr) { check(clReleaseMemObject(buf.ptr),"clReleaseMemObject"); buf={}; }
        I status=0;
        H mem=clCreateBuffer(bind.context,flags,needed,nullptr,&status);
        check(status,"clCreateBuffer");
        buf={mem,needed};
    }
    void dispatch(H kernel,H src,H dst,H cfg,S groups,S lanes) {
        S total=groups*lanes;
        check(clSetKernelArg(kernel,0,sizeof(H),&src),"clSetKernelArg source");
        check(clSetKernelArg(kernel,1,sizeof(H),&dst),"clSetKernelArg destination");
        check(clSetKernelArg(kernel,2,sizeof(H),&cfg),"clSetKernelArg configuration");
        check(clEnqueueNDRangeKernel(bind.queue,kernel,1,nullptr,&total,&lanes,0,nullptr,nullptr),
              "clEnqueueNDRangeKernel");
    }
    void run(const std::string& stem,Buffers b,S groups,S lanes) {
        auto k=compile(stem);
        reserve(input,b.inputBytes,4);  // CL_MEM_READ_ONLY
        reserve(output,b.outputBytes,1); // CL_MEM_READ_WRITE
        reserve(config,b.configBytes,4);
        check(clEnqueueWriteBuffer(bind.queue,input.ptr,1,0,b.inputBytes,b.input,0,nullptr,nullptr),"OpenCL input");
        check(clEnqueueWriteBuffer(bind.queue,config.ptr,1,0,b.configBytes,b.config,0,nullptr,nullptr),"OpenCL config");
        dispatch(k,input.ptr,output.ptr,config.ptr,groups,lanes);
        check(clEnqueueReadBuffer(bind.queue,output.ptr,1,0,b.outputBytes,b.output,0,nullptr,nullptr),"OpenCL result");
    }
};

struct CUDA {
    Library driver{"libcuda.so.1","libcuda.so"};
    Library rtc{"libnvrtc.so","libnvrtc.so.13","libnvrtc.so.12","libnvrtc.so.11.2",
                "/opt/cuda/lib64/libnvrtc.so","/usr/local/cuda/lib64/libnvrtc.so"};
    using H=Handle;
    using U=unsigned;
    using S=size_t;
    using P=unsigned long long;
#define SPIRAL_CU_FN(name, ...) using name##_fn=int(__VA_ARGS__); name##_fn* name=driver.symbol<name##_fn>(#name)
    SPIRAL_CU_FN(cuInit,U);
    SPIRAL_CU_FN(cuDeviceGet,int*,int);
    SPIRAL_CU_FN(cuDeviceGetName,char*,int,int);
    SPIRAL_CU_FN(cuDeviceGetAttribute,int*,int,int);
    SPIRAL_CU_FN(cuDevicePrimaryCtxRetain,H*,int);
    SPIRAL_CU_FN(cuDevicePrimaryCtxRelease_v2,int);
    SPIRAL_CU_FN(cuCtxPushCurrent_v2,H);
    SPIRAL_CU_FN(cuCtxPopCurrent_v2,H*);
    SPIRAL_CU_FN(cuModuleLoadData,H*,const void*);
    SPIRAL_CU_FN(cuModuleGetFunction,H*,H,const char*);
    SPIRAL_CU_FN(cuModuleUnload,H);
    SPIRAL_CU_FN(cuGetErrorName,int,const char**);
    SPIRAL_CU_FN(cuMemAlloc_v2,P*,S);
    SPIRAL_CU_FN(cuMemFree_v2,P);
    SPIRAL_CU_FN(cuMemcpyHtoD_v2,P,const void*,S);
    SPIRAL_CU_FN(cuMemcpyDtoH_v2,void*,P,S);
    SPIRAL_CU_FN(cuLaunchKernel,H,U,U,U,U,U,U,U,H,void**,void**);
    SPIRAL_CU_FN(cuStreamSynchronize,H);
#undef SPIRAL_CU_FN
#define SPIRAL_RTC_FN(name, ...) using name##_fn=int(__VA_ARGS__); name##_fn* name=rtc.symbol<name##_fn>(#name)
    SPIRAL_RTC_FN(nvrtcGetNumSupportedArchs,int*);
    SPIRAL_RTC_FN(nvrtcGetSupportedArchs,int*);
    SPIRAL_RTC_FN(nvrtcCreateProgram,H*,const char*,const char*,int,const char*const*,const char*const*);
    SPIRAL_RTC_FN(nvrtcDestroyProgram,H*);
    SPIRAL_RTC_FN(nvrtcCompileProgram,H,int,const char*const*);
    SPIRAL_RTC_FN(nvrtcGetProgramLogSize,H,S*);
    SPIRAL_RTC_FN(nvrtcGetProgramLog,H,char*);
    SPIRAL_RTC_FN(nvrtcGetPTXSize,H,S*);
    SPIRAL_RTC_FN(nvrtcGetPTX,H,char*);
#undef SPIRAL_RTC_FN
    using ErrName=const char*(int);
    ErrName* nvrtcGetErrorString=rtc.symbol<ErrName>("nvrtcGetErrorString");
    int device=0;
    H context=nullptr;
    std::string arch,name;
    struct Compiled { H module=nullptr,function=nullptr; };
    std::map<std::string,Compiled> kernels;
    Buffer<P> input,output,config;

    void check(int status,const std::string& op) {
        if(!status) return;
        const char* message=nullptr;
        cuGetErrorName(status,&message);
        throw std::runtime_error(op+" failed: "+(message?message:std::to_string(status)));
    }
    void compiler(int status,const std::string& op) {
        if(status) throw std::runtime_error(op+" failed: "+nvrtcGetErrorString(status));
    }
    void init(unsigned index) {
        check(cuInit(0),"cuInit");
        if(index>0x7fffffffU) throw std::invalid_argument("Invalid CUDA index");
        check(cuDeviceGet(&device,static_cast<int>(index)),"cuDeviceGet");
        char gpu[256]={};
        check(cuDeviceGetName(gpu,sizeof(gpu)-1,device),"cuDeviceGetName");
        int major=0,minor=0,n=0;
        check(cuDeviceGetAttribute(&major,75,device),"CUDA compute capability major");
        check(cuDeviceGetAttribute(&minor,76,device),"CUDA compute capability minor");
        compiler(nvrtcGetNumSupportedArchs(&n),"nvrtcGetNumSupportedArchs");
        if(n<=0) throw std::runtime_error("NVRTC advertises no CUDA architectures");
        std::vector<int> supported(static_cast<S>(n));
        compiler(nvrtcGetSupportedArchs(supported.data()),"nvrtcGetSupportedArchs");
        int best=0;
        for(int a:supported) if(a<=10*major+minor) best=std::max(best,a);
        if(!best) throw std::runtime_error("Installed NVRTC cannot target this GPU");
        arch="--gpu-architecture=compute_"+std::to_string(best);
        name=std::string("CUDA / ")+gpu+" / compute_"+std::to_string(best);
        check(cuDevicePrimaryCtxRetain(&context,device),"cuDevicePrimaryCtxRetain");
    }
    struct Current {
        CUDA& cuda;
        explicit Current(CUDA& c):cuda(c){ c.check(c.cuCtxPushCurrent_v2(c.context),"cuCtxPushCurrent"); }
        ~Current(){ H previous=nullptr; cuda.cuCtxPopCurrent_v2(&previous); }
        Current(const Current&)=delete;
    };
    ~CUDA() {
        if(!context) return;
        if(!cuCtxPushCurrent_v2(context)) {
            for(auto& item:kernels) if(item.second.module) cuModuleUnload(item.second.module);
            for(auto p:{input.ptr,output.ptr,config.ptr}) if(p) cuMemFree_v2(p);
            H previous=nullptr;
            cuCtxPopCurrent_v2(&previous);
        }
        cuDevicePrimaryCtxRelease_v2(device);
    }
    H compile(const std::string& stem) {
        auto& result=kernels[stem];
        if(result.function) return result.function;
        const auto path=stem+".cu";
        const auto text=source(path);
        H program=nullptr;
        compiler(nvrtcCreateProgram(&program,text.c_str(),path.c_str(),0,nullptr,nullptr),"nvrtcCreateProgram");
        struct Guard {
            H program;
            nvrtcDestroyProgram_fn* release;
            ~Guard(){release(&program);}
        } guard{program,nvrtcDestroyProgram};
        const char* options[]={arch.c_str(),"--std=c++17"};
        int status=nvrtcCompileProgram(program,2,options);
        if(status) {
            S n=0;
            nvrtcGetProgramLogSize(program,&n);
            std::vector<char> log(n+1);
            if(n) nvrtcGetProgramLog(program,log.data());
            compiler(status,"nvrtcCompileProgram "+path+"\n"+log.data());
        }
        S n=0;
        compiler(nvrtcGetPTXSize(program,&n),"nvrtcGetPTXSize");
        std::vector<char> ptx(n);
        compiler(nvrtcGetPTX(program,ptx.data()),"nvrtcGetPTX");
        Compiled fresh;
        check(cuModuleLoadData(&fresh.module,ptx.data()),"cuModuleLoadData "+path);
        int err=cuModuleGetFunction(&fresh.function,fresh.module,"spiral_main");
        if(err){cuModuleUnload(fresh.module);check(err,"cuModuleGetFunction "+path);}
        result=fresh;
        return result.function;
    }
    void reserve(Buffer<P>& b,S n) {
        if(b.capacity>=n) return;
        if(b.ptr){ check(cuMemFree_v2(b.ptr),"cuMemFree"); b={}; }
        P addr=0;
        check(cuMemAlloc_v2(&addr,n),"cuMemAlloc");
        b={addr,n};
    }
    void dispatch(H kernel,P src,P dst,P cfg,S groups,S lanes,H stream) {
        void* args[]={&src,&dst,&cfg};
        check(cuLaunchKernel(kernel,static_cast<U>(groups),1,1,static_cast<U>(lanes),1,1,
                             0,stream,args,nullptr),"cuLaunchKernel");
    }
    void run(const std::string& stem,Buffers b,S groups,S lanes) {
        Current scope(*this);
        H k=compile(stem);
        reserve(input,b.inputBytes);
        reserve(output,b.outputBytes);
        reserve(config,b.configBytes);
        check(cuMemcpyHtoD_v2(input.ptr,b.input,b.inputBytes),"CUDA input");
        check(cuMemcpyHtoD_v2(config.ptr,b.config,b.configBytes),"CUDA config");
        dispatch(k,input.ptr,output.ptr,config.ptr,groups,lanes,nullptr);
        check(cuMemcpyDtoH_v2(b.output,output.ptr,b.outputBytes),"CUDA result");
    }
};
} // namespace gpu_detail

class Executor {
    using S=std::size_t;
    using Word=std::uint32_t;
    mutable std::mutex gate_;
    std::unique_ptr<gpu_detail::OpenCL> cl_;
    std::unique_ptr<gpu_detail::CUDA> cu_;
public:
    explicit Executor(Backend backend,unsigned device=0) {
        if(backend==Backend::OpenCL) {
            cl_=std::make_unique<gpu_detail::OpenCL>();
            cl_->init(device);
        } else if(backend==Backend::CUDA) {
            cu_=std::make_unique<gpu_detail::CUDA>();
            cu_->init(device);
        } else throw std::invalid_argument("Unknown GPU backend");
    }
    explicit Executor(OpenCLBinding binding):cl_(std::make_unique<gpu_detail::OpenCL>()) {
        cl_->init(binding);
    }
    Backend backend() const noexcept {return cl_?Backend::OpenCL:Backend::CUDA;}
    const std::string& name() const noexcept {return cl_?cl_->name:cu_->name;}
    OpenCLBinding opencl_binding() const {
        if(!cl_) throw std::invalid_argument("Executor is not OpenCL");
        return cl_->bind;
    }

    // Counts are elements. A kernel must write the entire specified output.
    // Shape and kernel-specific configuration are the caller's responsibility.
    void run(const std::string& stem,const float* src,S srcCount,float* dst,S dstCount,
             const Word* cfg,S cfgCount,S groups,S lanes) {
        if(!src || !dst || !cfg) throw std::invalid_argument("Null GPU host buffer");
        gpu_detail::shape(groups,lanes);
        gpu_detail::Buffers b{src,dst,cfg,gpu_detail::bytes(srcCount),
                             gpu_detail::bytes(dstCount),gpu_detail::bytes(cfgCount)};
        std::lock_guard<std::mutex> lock(gate_);
        if(cl_) cl_->run(stem,b,groups,lanes);
        else cu_->run(stem,b,groups,lanes);
    }

    // External buffers are borrowed. Each call is synchronous on its queue.
    void run_opencl(const std::string& stem,void* src,void* dst,void* cfg,S groups,S lanes) {
        if(!cl_ || !src || !dst || !cfg) throw std::invalid_argument("Expected three OpenCL buffers");
        gpu_detail::shape(groups,lanes);
        std::lock_guard<std::mutex> lock(gate_);
        cl_->dispatch(cl_->compile(stem),src,dst,cfg,groups,lanes);
        gpu_detail::OpenCL::check(cl_->clFinish(cl_->bind.queue),"clFinish");
    }
    void run_cuda(const std::string& stem,std::uint64_t src,std::uint64_t dst,std::uint64_t cfg,
                  S groups,S lanes,void* stream=nullptr) {
        if(!cu_ || !src || !dst || !cfg) throw std::invalid_argument("Expected three CUDA device addresses");
        gpu_detail::shape(groups,lanes);
        std::lock_guard<std::mutex> lock(gate_);
        gpu_detail::CUDA::Current scope(*cu_);
        cu_->dispatch(cu_->compile(stem),src,dst,cfg,groups,lanes,stream);
        cu_->check(cu_->cuStreamSynchronize(stream),"cuStreamSynchronize");
    }
};
} // namespace spiral
