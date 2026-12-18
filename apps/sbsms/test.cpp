// Compile each native kernel as scalar C++ for a hardware-independent test.
// One emulated lane performs every butterfly. Synchronization is tested only
// by running the actual GPU backend on a machine with the appropriate driver.
#include "packet.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#ifdef SBSMS_SOURCE_TEST
#include "analysis.h"
#endif

namespace as_opencl {
using std::cos;
using std::sin;
static unsigned block;
static unsigned get_group_id(int){return block;}
static unsigned get_local_id(int){return 0;}
static unsigned get_local_size(int){return 1;}
#define __kernel
#define __global
#define __local
#define barrier(...)
#define spiral_main fft_cl
#include "kernel.cl"
#undef spiral_main
#undef __kernel
#undef __global
#undef __local
#undef barrier
}
namespace as_cuda {
static struct Index{unsigned x;} blockIdx{},threadIdx{},blockDim{1};
#define __global__
#define __shared__
#define __syncthreads()
#define spiral_main fft_cu
#include "kernel.cu"
#undef spiral_main
#undef __global__
#undef __shared__
#undef __syncthreads
}
using F=std::complex<float>;
using D=std::complex<double>;
static constexpr double tau=6.283185307179586476925286766559;
static void check(bool condition,const char* text){if(!condition)throw std::runtime_error(text);}
static unsigned reverse_bits(unsigned i,unsigned n){
    unsigned k=0;for(;n>1;n>>=1,i>>=1)k=2*k+(i&1);return k;
}
static D dft(const F* data,unsigned n,unsigned bin){
    D acc{};
    for(unsigned j=0;j<n;++j)acc+=D(data[reverse_bits(j,n)])*std::polar(1.,-tau*j*bin/n);
    return acc;
}
struct Scalar {
    bool cuda;
    bool fail=false;
    void run(const std::string&,const float* src,std::size_t in,float* dst,std::size_t out,
             const std::uint32_t* cfg,std::size_t words,std::size_t groups,std::size_t lanes){
        check(words==2+2*groups && groups==cfg[0] && lanes==256 && in==out && in==2*cfg[1],"ABI mismatch");
        for(unsigned i=0;i<groups;++i){
            if(cuda){
                as_cuda::blockIdx.x=i;
                as_cuda::fft_cu(src,dst,cfg);
            }else{
                as_opencl::block=i;
                as_opencl::fft_cl(src,dst,cfg);
            }
        }
        if(fail)throw std::runtime_error("Test error after dispatch");
    }
};

static void smoke_vector(const char* file){
    constexpr unsigned n=512;
    std::array<F,n> row{};
    row[reverse_bits(0,n)]={.25f,.125f};
    row[reverse_bits(3,n)]={.5f,-.25f};
    row[reverse_bits(63,n)]={-.125f,.125f};
    row[reverse_bits(379,n)]={.0625f,.25f};
    std::ofstream out(file);
    out<<std::setprecision(9)<<"{\"src\":[";
    for(unsigned j=0;j<n;++j)out<<(j?",":"")<<row[j].real()<<','<<row[j].imag();
    out<<"],\"cfg\":[1,512,0,512],\"expected\":[";
    for(unsigned k=0;k<n;++k){
        auto z=dft(row.data(),n,k);
        out<<(k?",":"")<<z.real()<<','<<z.imag();
    }
    out<<"],\"tolerance\":0.001,\"groups\":1,\"lanes\":256}\n";
    check(out.good(),"Unable to write vector");
}
int main(int argc,char** argv){
    if(argc==3 && std::string(argv[1])=="--vector")smoke_vector(argv[2]);
    struct Spec{int longN;};
    std::array<Spec,3> specs{{{512},{1024},{2048}}};
    spiral::sbsms::Packet fft(2,specs);
    auto& cfg=fft.config();
    check(cfg[0]==24 && cfg[1]==16384,"Invalid bank dimensions");
    std::vector<F> input(cfg[1]+512);
    for(unsigned r=0;r<cfg[0];++r){
        const auto off=cfg[2+2*r], n=cfg[3+2*r];
        for(unsigned j=0;j<n;++j)
            input[off+reverse_bits(j,n)]={float(std::sin(.137*j+.17*r)),float(std::cos(.31*j-.23*r))};
    }
    input.back()=F(17,-27);
    for(bool use_cuda:{false,true}){
        Scalar exec{use_cuda,true};
        auto out=input;
        bool thrown=false;
        try{fft.run(exec,"",out.data(),out.size());}catch(const std::runtime_error&){thrown=true;}
        check(thrown && input==out,"Dispatch failure modified source");
        exec.fail=false;
        fft.run(exec,"",out.data(),out.size());
        check(out.back()==input.back(),"End padding modified");
        double peak=0.;
        for(unsigned r=0;r<cfg[0];++r){
            const auto off=cfg[2+2*r], n=cfg[3+2*r];
            for(unsigned k:{0u,1u,3u,11u,45u,n/2-1,n/2+1,n-101,n-1}){
                const double e=std::abs(D(out[off+k])-dft(input.data()+off,n,k));
                check(e<.001,"FFT differs from direct DFT");
                peak=std::max(peak,e);
            }
        }
        std::cout<<(use_cuda?"CUDA":"OpenCL")<<" kernel in scalar emulation, maximum DFT error "<<peak<<'\n';
    }
#ifdef SBSMS_SOURCE_TEST
    using namespace sbsms_live;
    double peak=0;
    for(auto mapping:{SpectrumMapping::reference,SpectrumMapping::jointCrossover,SpectrumMapping::fineTreble,SpectrumMapping::localTreble})
    for(unsigned ch:{1u,2u})for(int rate:{44100,48000,96000}){
        const auto layout1=layout(rate,mapping);
        spiral::sbsms::Packet bank(ch,layout1);
        const auto& c=bank.config();
        const auto size=(c[1]+4*fftN-1)/(4*fftN)*(4*fftN);
        std::vector<C> orig(size);
        for(unsigned j=0;j<c[1];++j)orig[j]={float(.1*std::sin(j*.13)),float(.1*std::cos(j*.63))};
        auto candidate=orig;
        Scalar exec{true};
        bank.run(exec,"",candidate.data(),candidate.size());
        transform512(orig.data(),int(size)/fftN);
        unsigned off=0;
        for(const auto& view:layout1){
            off+=shortRows*ch*fftN;
            for(unsigned j=0;j<ch;++j){
                finishLongFFT(orig.data()+off,view.longN);
                off+=view.longN;
            }
        }
        check(off==c[1],"Original analysis bank offset mismatch");
        for(unsigned j=0;j<size;++j){
            const double delta=std::hypot(candidate[j].x-orig[j].x,candidate[j].y-orig[j].y);
            check(delta<.001,"Mismatch against SBSMS 1.2.0");
            peak=std::max(peak,delta);
        }
    }
    std::cout<<"24 SBSMS Live 1.2.0 bank comparisons, maximum complex error "<<peak<<'\n';
#endif
}
