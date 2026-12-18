// Run from the port root using bash native/check.sh BACKEND.
#include "../spiral_gpu.hpp"
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#ifdef SPIRAL_EMULATE
#include "emulate.hpp"
#endif

int main(int argc,char** argv) try {
    if(argc!=2 && argc!=3) return 2;
    const std::string target(argv[1]);
    if(target!="cuda" && target!="opencl") return 2;
#ifdef SPIRAL_EMULATE
    std::cout<<"CPU emulation of "<<target<<" source bodies\n";
#else
    spiral::Executor exec(target=="cuda"?spiral::Backend::CUDA:spiral::Backend::OpenCL,
                          argc==3?std::stoul(argv[2]):0);
    std::cout<<exec.name()<<'\n';
#endif
    std::uint32_t jobs=0;
    unsigned tests=0, failures=0;
    auto verify=[&](const std::string& stem,const auto& src,const auto& cfg,const auto& expected,
                    unsigned groups,unsigned lanes,double tolerance) {
        ++tests;
        try {
            std::vector<float> values(std::size(expected),std::numeric_limits<float>::quiet_NaN());
#ifdef SPIRAL_EMULATE
            simulated::Job job{simulated::choose(stem,target=="cuda"),src.data(),values.data(),cfg.data(),
                               groups,lanes,{},{},0};
            job.run();
#else
            exec.run(stem,src.data(),src.size(),values.data(),values.size(),cfg.data(),cfg.size(),groups,lanes);
#endif
            // Galaxy captures can span many orders of magnitude.
            const bool scaled=jobs==1 && stem.rfind("apps/galaxy/",0)==0;
            double worst=0,peak=0;
            size_t index=0;
            for(size_t i=0;i<values.size();++i) {
                if(!std::isfinite(values[i])) throw std::runtime_error("Nonfinite value at "+std::to_string(i));
                const double delta=std::abs(double(values[i])-expected[i]);
                peak=std::max(peak,delta);
                const double err=scaled?delta/std::max(1.,std::abs(double(expected[i]))):delta;
                if(err>worst){worst=err;index=i;}
            }
            if(worst>tolerance) {
                std::cerr<<"FAIL "<<stem<<" at "<<index<<" expected "<<expected[index]<<" got "
                         <<values[index]<<(scaled?" scaled error ":" absolute error ")<<worst<<", tolerance "<<tolerance<<'\n';
                ++failures;
            } else {
                std::cout<<"PASS "<<stem<<" / "<<values.size()<<" outputs / max absolute error "
                         <<peak<<(scaled?" (scale-aware test)":"")<<'\n';
            }
        } catch(const std::exception& e) {
            std::cerr<<"FAIL "<<stem<<" / "<<e.what()<<'\n';
            ++failures;
        }
    };
    // Only read data produced by the adjacent JSON validator.
    const char* names[]={"sedonibruht","sbsms","reelsort","galaxy","galaxy/m2l"};
    auto load=[](auto* p,size_t n) {
        if(!std::cin.read(reinterpret_cast<char*>(p),n*sizeof(*p)))
            throw std::runtime_error("Truncated fixture");
    };
    load(&jobs,1);
    if(jobs<1 || jobs>std::size(names)) throw std::runtime_error("Invalid fixture count");
    for(unsigned i=0;i<jobs;++i) {
        std::uint32_t h[6];
        double tolerance;
        load(h,6);load(&tolerance,1);
        if(h[0]>=std::size(names) || !h[1] || !h[2] || !h[3] ||
            std::max({h[1],h[2],h[3]})>16777216u) throw std::runtime_error("Invalid fixture header");
        std::vector<float> src(h[1]), expected(h[3]);
        std::vector<std::uint32_t> cfg(h[2]);
        load(src.data(),src.size());load(cfg.data(),cfg.size());load(expected.data(),expected.size());
        verify(std::string("apps/")+names[h[0]]+"/kernel",src,cfg,expected,h[4],h[5],tolerance);
    }
    return tests==jobs && !failures?0:1;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
