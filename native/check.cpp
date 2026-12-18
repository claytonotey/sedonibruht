#include "spiral_gpu.hpp"
#include <cstring>
#include <iostream>
#include <vector>

static void expect(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
template<class F> static void invalid(F f) {
    try {f();} catch(const std::invalid_argument&) {return;}
    throw std::runtime_error("Invalid call accepted");
}
static void exercise(spiral::Executor& exec,const std::string& stem) {
    const std::size_t lanes=64;
    std::uint32_t cfg[2]={};
    float src=0, dst=0;
    invalid([&]{exec.run(stem,&src,0,&dst,1,cfg,2,1,1);});
    invalid([&]{exec.run(stem,&src,1,&dst,1,cfg,2,0,1);});
    invalid([&]{exec.run(stem,&src,1,&dst,1,cfg,2,1,0);});
    invalid([&]{exec.run(stem,&src,1,&dst,1,cfg,2,1,1025);});
    invalid([&]{exec.run(stem,&src,1,&dst,1,cfg,2,0xffffffffu,2);});
    invalid([&]{exec.run(stem,nullptr,1,&dst,1,cfg,2,1,1);});
    for(unsigned count : {1u,257u,511u,16u,1024u,1024u}){
        const float shift=(count%3)*.25f;
        std::vector<float> input(count),output(count+1,-123);
        for(unsigned i=0;i<count;++i) input[i]=static_cast<float>(i)-5.f;
        cfg[0]=count;
        std::memcpy(cfg+1,&shift,4);
        exec.run(stem,input.data(),count,output.data(),count,cfg,2,(count+lanes-1)/lanes,lanes);
        for(unsigned i=0;i<count;++i) expect(output[i]==2*input[i]+shift,"Wrong dispatch result");
        expect(output[count]==-123,"Output guard changed");
    }
}
int main(int argc,char** argv) try {
    if(argc<2 || argc>3 || (std::string(argv[1])!="opencl" && std::string(argv[1])!="cuda")){
        std::cerr<<"Usage: check opencl|cuda [device-index]\n"; return 2;
    }
    auto backend=std::string(argv[1])=="opencl"?spiral::Backend::OpenCL:spiral::Backend::CUDA;
    spiral::Executor exec(backend,argc==3?std::stoul(argv[2]):0);
    std::cout<<exec.name()<<'\n';
    exercise(exec,"tests/check");
    if(backend==spiral::Backend::OpenCL) {
        spiral::Executor borrowed(exec.opencl_binding());
        exercise(borrowed,"tests/check");
    } else invalid([&]{exec.opencl_binding();});
    std::cout<<"PASS launch, resizing, reused allocations and bounds\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"Native check failed: "<<e.what()<<'\n';
    return 1;
}
