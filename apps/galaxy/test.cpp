// Build with g++ -std=c++17 -O2 -pthread test.cpp -o /tmp/galaxy-test
// Add -DTEST_DEVICE -ldl to enable the optional hardware checks.
#include "galaxy.hpp"
#include <condition_variable>
#include <future>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#ifdef TEST_DEVICE
#include "../../native/spiral_gpu.hpp"
#endif
namespace {
using namespace spiral::galaxy;
void check(bool yes){if(!yes)throw std::runtime_error("Galaxy test failure");}
template<typename Function>void rejects(Function f){
    try{f();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("Invalid Galaxy job accepted");
}
// Compile the actual CUDA and OpenCL kernel bodies as C++17. This emulates
// one workgroup with a reusable barrier. It tests the group-stride path.
class Barrier {
    std::mutex lock;
    std::condition_variable signal;
    unsigned pending=0, round=0;
public:
    void wait(){
        std::unique_lock<std::mutex> hold(lock);
        const auto ticket=round;
        if(++pending==128){
            pending=0;
            ++round;
            signal.notify_all();
        }else signal.wait(hold,[&]{return round!=ticket;});
    }
} syncPoint;
struct Dim{unsigned x;};
thread_local Dim threadIdx;
constexpr Dim blockIdx{0},gridDim{1};
float rsqrtf(float x){return 1.f/std::sqrt(x);}
#define __global__
#define __shared__ static
#define __uint_as_float(x) unpack(x)
#define __syncthreads() syncPoint.wait()
#define spiral_main emulate_cuda
#include "kernel.cu"
#undef spiral_main
#undef __syncthreads
#undef __uint_as_float
#undef __shared__
#undef __global__
#define __global
#define __local static
#define __kernel
#define spiral_main emulate_opencl
#define get_group_id(axis) blockIdx.x
#define get_num_groups(axis) gridDim.x
#define get_local_id(axis) threadIdx.x
#define barrier(x) syncPoint.wait()
#define as_float(x) unpack(x)
#define rsqrt(x) rsqrtf(x)
#include "kernel.cl"
#undef get_group_id
#undef get_num_groups
#undef get_local_id
#undef barrier
#undef as_float
#undef rsqrt
#undef spiral_main
#undef __kernel
#undef __local
#undef __global
template<typename Kernel>
std::vector<float> emulate(const Job& job,Kernel kernel){
    std::vector<float> out(job.src.size()/2,std::numeric_limits<float>::quiet_NaN());
    std::array<std::thread,128> group;
    for(unsigned id=0;id<128;++id)group[id]=std::thread([&,id]{
        threadIdx.x=id;
        kernel(job.src.data(),out.data(),job.cfg.data());
    });
    for(auto& lane:group)lane.join();
    return out;
}
void compare(const std::vector<float>& x,const std::vector<double>& expected,const char* label) {
    check(x.size()==expected.size());
    double high=0;
    for (std::size_t i=0;i<x.size();i++){
        check(std::isfinite(x[i]));
        const double error=std::abs(x[i]-expected[i]);
        high=std::max(high,error);
        check(error<.0002+.00002*std::abs(expected[i]));
    }
    std::cout<<label<<"  maximum absolute difference "<<high<<"\n";
}
struct HostRow{float x,y,z,gm;};
void suite(int argc,char** argv){
    std::vector<int> sizes={1,2,3,7,11,13,17,23,25,32};
    const int L=int(sizes.size());
    std::vector<int> split={0},offset={0},used,links,owner;
    for(int l=0;l<L;++l){
        split.push_back(split.back()+sizes[l]);
        owner.insert(owner.end(),sizes[l],l);
        for(int j=L-1;j>=0;--j)if(std::abs(l-j)<=2)links.push_back(j);
        used.push_back(int(links.size())-offset.back());
        links.insert(links.end(),l%4,-1);
        offset.push_back(int(links.size()));
    }
    int n=split.back();
    std::vector<Row> sorted(n),far(n);
    std::vector<int> index(n);
    std::vector<HostRow> scattered(n);
    std::mt19937 rng(45);
    auto random=[&](){return float(rng()%4096)/4096;};
    for(int i=0;i<n;++i){
        sorted[i]={float(owner[i])+.3f*random(),random(),random(),random()};
        far[i]={random(),random(),random(),random()};
        index[i]=n-1-i;
    }
    sorted[1]=sorted[0];sorted[5][3]=0;
    for(int i=0;i<n;++i)scattered[index[i]].gm=sorted[i][3];
    const float eps=.25f;
    const ListView view{n,L,int(links.size()),split.data(),offset.data(),used.data(),links.data(),eps};
    const Job job=pack(view,sorted.data(),far.data());
    // Independent binary64 sum with a geometric selection rather than row traversal.
    std::vector<double> expected(4*n);
    for(int i=0;i<n;i++){
        for(int k=0;k<4;k++)expected[4*i+k]=far[i][k];
        for(int j=0;j<n;j++){
            if(i==j || std::abs(owner[i]-owner[j])>2)continue;
            double r2=double(eps)*eps;
            for(int d=0;d<3;d++)r2+=std::pow(double(sorted[i][d])-sorted[j][d],2);
            const double mass=sorted[j][3], r=std::sqrt(r2);
            expected[4*i]-=mass/r;
            for(int d=0;d<3;d++)
                expected[4*i+d+1]+=mass*(double(sorted[i][d])-sorted[j][d])/(r2*r);
        }
    }
    auto native=job.cpu();
    compare(native,expected,"Scalar FP32 + double summation");
    compare(emulate(job,emulate_cuda),expected,"CUDA body in C++");
    compare(emulate(job,emulate_opencl),expected,"OpenCL body in C++");
    std::vector<Row> restored(n);
    store_local(native,restored.data(),n);
    scatter(native,index.data(),scattered.data(),n);
    for(int i=0;i<n;i++){
        const auto& r=scattered[index[i]];
        check(r.gm==sorted[i][3] && r.x==-restored[i][1] && r.y==-restored[i][2] && r.z==-restored[i][3]);
    }
    for(int d=0;d<3;d++){
        double residual=0;
        for(int i=0;i<n;i++)residual+=sorted[i][3]*(restored[i][d+1]-far[i][d+1]);
        std::cout<<"residual "<<residual<<"\n";check(std::abs(residual)<.0002);
    }
    auto bad=view;bad.abortStatus=1;rejects([&]{pack(bad,sorted.data(),far.data());});
    bad=view;bad.epsilon=0;rejects([&]{pack(bad,sorted.data(),far.data());});
    bad=view;bad.capacity--;rejects([&]{pack(bad,sorted.data(),far.data());});
    links[0]=links[1];rejects([&]{pack(view,sorted.data(),far.data());});
    links[0]=-1;rejects([&]{pack(view,sorted.data(),far.data());});
    index[0]=index[1];rejects([&]{scatter(native,index.data(),scattered.data(),n);});
    int one[]={0,1},oneUsed[]={1},self[]={0};
    const Job isolated=pack({1,1,1,one,one,oneUsed,self,eps},sorted.data(),far.data());
    check(isolated.cpu()==std::vector<float>(far[0].begin(),far[0].end()));
    std::cout<<"Sparse leaf selection, permutation, momentum, self, spill and padding checks passed.\n";
#ifdef TEST_DEVICE
    if(argc>1){
        std::string name=argv[1];
        check(name=="cuda" || name=="opencl");
        spiral::Executor device(name=="cuda"?spiral::Backend::CUDA:spiral::Backend::OpenCL);
        compare(job.run(device,argc>2?argv[2]:"kernel"),expected,name.c_str());
    }
#else
    (void)argv;check(argc==1);
#endif
}
} // anonymous
int main(int argc,char** argv){
    try {suite(argc,argv);return 0;}
    catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
