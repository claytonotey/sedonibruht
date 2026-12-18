#pragma once
#include "packet.hpp"
#include "../../native/spiral_gpu.hpp"
#include <cstdlib>
#include <cstdio>
#include <memory>

// The unmodified compositor remains available at every call. A failure in
// one frame disables this opt-in native adapter for the calling thread.
namespace spiral::reelsort {
class Hook {
    enum class Mode { original,cpu,opencl,cuda };
    Mode mode=Mode::original;
    std::unique_ptr<spiral::Executor> gpu;
    Packet packet;
    std::string stem;
    bool first=true;
public:
    Hook() {
        const char* choice=std::getenv("SPIRAL_REELSORT");
        if(!choice || !*choice) return;
        const std::string value=choice;
        if(value=="cpu") mode=Mode::cpu;
        else if(value=="opencl") mode=Mode::opencl;
        else if(value=="cuda") mode=Mode::cuda;
        else if(value!="original")
            std::fprintf(stderr,"Invalid SPIRAL_REELSORT. Using native ReelSort.\n");
    }
    template<class Plane, class Shifts>
    bool compose(const Plane& a,const Plane& b,const Plane& dst,int w,int h,
                 int cell,const Shifts& shifts,int t,int time_mix) {
        if(mode==Mode::original) return false;
        try {
            if(mode!=Mode::cpu && !gpu) {
                const auto* root=std::getenv("SPIRAL_KERNELS");
                if(!root || root[0]!='/') throw std::invalid_argument("Set SPIRAL_KERNELS to the absolute path of apps/");
                stem=std::string(root)+"/reelsort/kernel";
                gpu=std::make_unique<spiral::Executor>(mode==Mode::cuda?spiral::Backend::CUDA:spiral::Backend::OpenCL);
            }
            packet.pack(a,b,w,h,cell,shifts,t,time_mix);
            if(gpu) packet.run(*gpu,stem); else packet.reference();
            packet.write(dst);
            if(first) {
                std::fprintf(stderr,"Spiral ReelSort translation running on %s\n",
                             mode==Mode::cuda?"CUDA":mode==Mode::opencl?"OpenCL":"CPU reference");
                first=false;
            }
            return true;
        } catch(const std::exception& e) {
            mode=Mode::original;
            gpu.reset();
            std::fprintf(stderr,"Spiral translation unavailable (%s). Using native ReelSort.\n",e.what());
            return false;
        }
    }
};
inline Hook& hook() {
    thread_local Hook state;
    return state;
}
} // namespace spiral::reelsort
