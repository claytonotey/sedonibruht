// g++ -std=c++17 -O2 -pthread test.cpp -o test-m2l && ./test-m2l
#include "m2l.hpp"
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
#include <cassert>
#include <sstream>
#ifdef TEST_SPIRAL_DEVICE
#include "../../../native/spiral_gpu.hpp"
#endif
namespace host {
using namespace spiral::m2l;
struct Block { unsigned x; };
thread_local Block threadIdx;
Block blockIdx,gridDim;
float __uint_as_float(U x){float f;std::memcpy(&f,&x,4);return f;}
U __float_as_uint(float f){return bits(f);}
float rsqrtf(float x){return 1.f/std::sqrt(x);}
struct Barrier {
    std::mutex m; std::condition_variable wake;
    int n=0,pass=0;
    void wait(){
        std::unique_lock<std::mutex> guard(m);const int tag=pass;
        if(++n==64){n=0;++pass;wake.notify_all();}
        else wake.wait(guard,[&]{return pass!=tag;});
    }
} barrier;
void __syncthreads(){barrier.wait();}
#define __global__
#define __shared__ static
#include "kernel.cu"
#undef __shared__
#undef __global__
// Run the kernel body exactly, using one OS thread per lane. This checks
// indexing, normalization, weights and barrier sequencing without a GPU.
std::vector<float> execute(const Batch& b){
    std::vector<float> out(b.cfg[2]*b.cfg[4]);
    gridDim.x=std::min<U>(b.cfg[2],2); // exercise a second row in one work group
    for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x){
        std::array<std::thread,64> lanes;
        for(unsigned k=0;k<64;++k)lanes[k]=std::thread([&,k]{
            threadIdx.x=k;
            spiral_main(b.src.data(),out.data(),b.cfg.data());
        });
        for(auto& t:lanes)t.join();
    }
    return out;
}
}
using namespace spiral::m2l;
Problem example(int p){
    Problem q;
    q.order=p;q.epsilon=.103f;
    q.sources.resize(3);q.targets.resize(3);
    q.sources[0].center={1.4f,-2.2f,.25f};q.sources[0].exponent=-2;
    q.sources[1].center={-4.f,4.5f,6.3f};q.sources[1].exponent=-1;
    q.sources[2].center={5.8f,-3.2f,-3.7f};q.sources[2].exponent=0;
    q.targets[0].center={.2f,.35f,-.25f};q.targets[0].exponent=-1;
    q.targets[1].center={-1.2f,-.9f,1.1f};q.targets[1].exponent=-2;
    q.targets[2].center={0,0,0};q.targets[2].exponent=0;
    q.offsets={0,2,5,5};q.links={0,1,0,2,1};
    auto keys=indices(p);
    for(int j=0;j<3;++j){
        const std::array<double,3> offset={.21+j*.08,-.27+j*.03,.19-j*.07};
        for(int k=0;k<width(p);++k){
            auto m=keys[k];assert(flat(m)==k);
            double v=1.37+j;
            for(int a=0;a<3;++a)v*=std::pow(offset[a],m[a]);
            q.sources[j].coeff[k]=float(v);
            q.targets[j].coeff[k]=float(.01*std::sin(.21*k+j));
        }
    }
    return q;
}
template<class T> void list(const std::vector<T>& v){
    std::cout<<'[';
    for(std::size_t i=0;i<v.size();++i){if(i)std::cout<<',';std::cout<<v[i];}
    std::cout<<']';
}
double compare(const std::vector<float>& gpu,const std::vector<double>& ref){
    assert(gpu.size()==ref.size());double err=0;
    for(std::size_t i=0;i<ref.size();++i){
        double e=std::abs(double(gpu[i])-ref[i]);
        if(!(e<=2e-5*(1+std::abs(ref[i]))))throw std::runtime_error("Mismatch at coefficient "+std::to_string(i));
        err=std::max(err,e);
    }
    return err;
}
int main(int argc,char** argv){
    std::string mode=argc==2?argv[1]:"";
    if(mode=="--vector"){
        auto q=example(5);
        q.targets.resize(1);q.sources.resize(2);q.offsets={0,2};q.links.resize(2);
        const auto b=pack(q);
        std::cout<<std::setprecision(10)<<"{\"groups\":1,\"lanes\":64,\"tolerance\":0.00002,\"src\":";
        list(b.src);std::cout<<",\"cfg\":";list(b.cfg);std::cout<<",\"expected\":";list(reference(q));std::cout<<"}\n";
        return 0;
    }
#ifdef TEST_SPIRAL_DEVICE
    if(mode!="--opencl" && mode!="--cuda")return 2;
    spiral::Executor gpu(mode=="--opencl"?spiral::Backend::OpenCL:spiral::Backend::CUDA);
#else
    if(!mode.empty())return 2;
#endif
    for(int p:{3,4,5}){
        Problem q=example(p);
        const auto batch=pack(q);const auto ref=reference(q);
        auto local=host::execute(batch);
        std::cout<<"p="<<p<<"  max absolute error "<<compare(local,ref)<<" across "<<ref.size()<<" coefficients\n";
#ifdef TEST_SPIRAL_DEVICE
        std::cout<<"device error "<<compare(batch.run(gpu,"kernel"),ref)<<'\n';
#endif
        q.links[0]=99;bool rejected=false;
        try{pack(q);}catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
    }
    auto q=example(5);
    q.epsilon=.125f;q.offsets={0,1,1,1};q.links={0};
    q.sources[0]=Cell{};q.sources[0].center={2,0,0};q.sources[0].coeff[0]=1;
    q.targets[0]=Cell{};q.targets[0].exponent=0;
    const auto loc=host::execute(pack(q));
    const double inv=1/std::sqrt(4.+q.epsilon*q.epsilon);
    assert(std::abs(loc[0]+inv)<1.e-6 && std::abs(loc[1]+2*inv*inv*inv)<1.e-6);
    assert(loc[2]==0 && loc[3]==0);
    const auto geom=fromBounds({1,-.45f,-.1f},{1.4f,.3f,.2f},loc.data(),5);
    assert(geom.exponent==-1 && std::abs(geom.center[0]-1.2f)<1e-6);
    std::cout<<"Monopole gradient, input validation and geometry passed.\n";
}
