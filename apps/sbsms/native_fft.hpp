#pragma once
#include "packet.hpp"
#include "../../native/spiral_gpu.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>

namespace spiral::sbsms {
// Written once by the standalone command-line parser, before audio threads start.
inline std::string requested;
inline void select(const std::string& value) {
    if(value!="cpu" && value!="opencl" && value!="cuda" && value!="auto")
        throw std::invalid_argument("--backend expects cpu, opencl, cuda or auto");
    requested=value;
}

class NativeFFT {
    Packet packet;
    std::string stem;
    std::unique_ptr<spiral::Executor> executor;
    bool allowFallback=false;

    void start(spiral::Backend backend){
        auto next=std::make_unique<spiral::Executor>(backend);
        // Compile and reserve outside the tick loop. Check all row lengths
        // and channels with distinct impulses before consuming a live frame.
        const auto& cfg=packet.config();
        struct Sample{float x,y;};
        std::vector<Sample> test(cfg[1]);
        for(unsigned r=0;r<cfg[0];++r){
            const unsigned base=cfg[2+2*r], n=cfg[3+2*r];
            test[base].x=float(r+1);
            test[base+n/2].x=.25f;  // t=1 in bit-reversed order
        }
        packet.run(*next,stem,test.data(),test.size());
        for(unsigned r=0;r<cfg[0];++r)
            for(unsigned j=0;j<cfg[3+2*r];++j){
                const Sample z=test[cfg[2+2*r]+j];
                const double a=-6.2831853071795864769*j/cfg[3+2*r];
                if(!(std::abs(z.x-float(r+1)-.25*std::cos(a))<.001 &&
                     std::abs(z.y-.25*std::sin(a))<.001))
                    throw std::runtime_error("SBSMS FFT start-up check failed");
            }
        executor=std::move(next);
        std::cerr<<"SBSMS analysis FFT on "<<executor->name()<<"\n";
    }
public:
    template<class Specs> NativeFFT(unsigned channels,const Specs& specs){
        const char* env=std::getenv("SPIRAL_SBSMS");
        const std::string which=requested.empty()?(env?env:"cpu"):requested;
        if(which=="cpu")return;
        const char* root=std::getenv("SPIRAL_KERNELS");
#ifdef SPIRAL_SBSMS_ROOT
        if(!root || !*root)root=SPIRAL_SBSMS_ROOT;
#endif
        if(!root || !*root){
            if(which=="auto"){ std::cerr<<"SPIRAL_KERNELS unset, using CPU FFT\n"; return; }
            throw std::runtime_error("Set SPIRAL_KERNELS to the Spiral apps directory");
        }
        stem=std::string(root)+"/sbsms/kernel";
        packet=Packet(channels,specs);
        if(which=="opencl")start(spiral::Backend::OpenCL);
        else if(which=="cuda")start(spiral::Backend::CUDA);
        else if(which=="auto"){
            allowFallback=true;
            for(const auto device:{spiral::Backend::OpenCL,spiral::Backend::CUDA}){
                try{ start(device);return; }
                catch(const std::exception& e){std::cerr<<"SBSMS FFT unavailable. "<<e.what()<<"\n";}
            }
            std::cerr<<"SBSMS analysis FFT on CPU\n";
        }else throw std::invalid_argument("SPIRAL_SBSMS expects cpu, opencl, cuda or auto");
    }
    template<class Pair> bool run(Pair* data,std::size_t count){
        if(!executor)return false;
        try{ packet.run(*executor,stem,data,count);return true; }
        catch(const std::exception& e){
            if(!allowFallback)throw;
            executor.reset();
            std::cerr<<"SBSMS GPU FFT failed, resuming CPU FFT. "<<e.what()<<"\n";
            return false;
        }
    }
};
}
