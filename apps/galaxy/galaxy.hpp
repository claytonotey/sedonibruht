#pragma once
// Host bridge for Galaxy JZ-FMM. Include with or without spiral_gpu.hpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace spiral { namespace galaxy {
using U32 = std::uint32_t;
using Row = std::array<float,4>;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559, "IEEE binary32 needed");
inline U32 bits(float x) { U32 w; std::memcpy(&w,&x,4); return w; }
inline float unpack(U32 x) { float f; std::memcpy(&f,&x,4); return f; }
inline void require(bool condition,const char* message){
    if(!condition)throw std::invalid_argument(message);
}

// A complete, non-overflowed leaf list from downward<P>(). Each pointer
// refers to a host span. PM and Local are both packed as four FP32 values.
struct ListView {
    int n,leaves,capacity;
    const int* split;   // leaves+1
    const int* offset;  // leaves+1, including any padded capacity
    const int* used;    // leaves
    const int* link;    // capacity, only live slots will be read
    float epsilon;
    int abortStatus=0;
};

struct Job {
    std::vector<float> src;
    std::vector<U32> cfg;
    static constexpr unsigned lanes=128;

    void validate() const {
        require(cfg.size()>=4,"Galaxy header missing");
        const std::size_t n=cfg[0], leaves=cfg[1], capacity=cfg[3];
        const float eps=unpack(cfg[2]);
        require(n && n<=0x1fffffffu && leaves && leaves<=n,"Invalid particle or leaf count");
        require(eps>0 && std::isnormal(eps*eps),"Expected positive finite Plummer epsilon and normal square");
        require(src.size()==8*n && cfg.size()==6+3*leaves+capacity && cfg.size()<=0xffffffffu,
                "Wrong Galaxy source or configuration buffer length");
        const U32* split=cfg.data()+4;
        const U32* offset=split+leaves+1;
        const U32* used=offset+leaves+1;
        const U32* link=used+leaves;
        require(!split[0] && split[leaves]==n && !offset[0] && offset[leaves]==capacity,
                "Invalid Galaxy leaf boundaries");
        std::vector<U32> seen(leaves,0);
        for(U32 i=0;i<leaves;++i){
            require(split[i]<split[i+1] && split[i+1]<=n && split[i+1]-split[i]<=32,
                    "Leaf size outside 1..32");
            require(offset[i]<offset[i+1] && offset[i+1]<=capacity && used[i]<=offset[i+1]-offset[i],
                    "Corrupt or incomplete Galaxy row");
            for(U32 k=0;k<used[i];++k){
                const U32 j=link[offset[i]+k];
                require(j<leaves && seen[j]!=i+1,"Invalid or duplicate source leaf");
                seen[j]=i+1;
            }
            require(seen[i]==i+1,"Near row missing its own leaf");
        }
        for(float f:src)require(std::isfinite(f),"Non-finite input");
    }

    // Binary32 scalar reference. The GPU uses a different summation order.
    std::vector<float> cpu()const{
        validate();
        const U32 n=cfg[0], leaves=cfg[1];
        const float eps=unpack(cfg[2]);
        const U32 *split=cfg.data()+4, *offset=split+leaves+1, *used=offset+leaves+1, *link=used+leaves;
        std::vector<float> out(src.begin()+4*n,src.end());
        for(U32 leaf=0;leaf<leaves;++leaf)for(U32 i=split[leaf];i<split[leaf+1];++i){
            double total[4]={};
            for(U32 k=0;k<used[leaf];++k){
                const U32 other=link[offset[leaf]+k];
                for(U32 j=split[other];j<split[other+1];++j){
                    if(i==j)continue;
                    const float dx=src[4*j]-src[4*i],dy=src[4*j+1]-src[4*i+1],dz=src[4*j+2]-src[4*i+2];
                    const float inv=1.f/std::sqrt(dx*dx+dy*dy+dz*dz+eps*eps);
                    const float pot=-src[4*j+3]*inv, grad=pot*(inv*inv);
                    total[0]+=pot;total[1]+=grad*dx;total[2]+=grad*dy;total[3]+=grad*dz;
                }
            }
            for(unsigned d=0;d<4;d++)out[4*i+d]+=float(total[d]);
        }
        return out;
    }

    template<class Executor>
    std::vector<float> run(Executor& executor,const std::string& stem="apps/galaxy/kernel") const {
        validate();
        std::vector<float> result(4ull*cfg[0]);
        executor.run(stem,src.data(),src.size(),result.data(),result.size(),cfg.data(),cfg.size(),
                     std::min<U32>(cfg[1],65535u),lanes);
        return result;
    }
};

// Positions in kpc, masses pre-multiplied by G. Pass nullptr for far field
// via pack<PM,Local>(...) when testing only the near-field stage.
template<class PM,class Local>
Job pack(const ListView& a,const PM* sorted,const Local* far){
    static_assert(std::is_trivially_copyable<PM>::value && sizeof(PM)==16,"Expected four floats per PM");
    static_assert(std::is_trivially_copyable<Local>::value && sizeof(Local)==16,"Expected four floats per Local");
    require(!a.abortStatus,"Wait for the list overflow retry before gathering Galaxy jobs");
    require(a.n>0 && a.n<=0x1fffffff && a.leaves>0 && a.leaves<=a.n && a.capacity>=a.leaves,
            "Invalid Galaxy buffer sizes");
    require(sorted && a.split && a.offset && a.used && a.link,"Missing Galaxy input");
    const std::size_t n=a.n, leaves=a.leaves, capacity=a.capacity;
    require(6+3*leaves+capacity<=0xffffffffu,"Galaxy link table exceeds U32 indices");
    Job job;
    job.cfg.resize(6+3*leaves+capacity);
    job.cfg[0]=U32(n);job.cfg[1]=U32(leaves);job.cfg[2]=bits(a.epsilon);job.cfg[3]=U32(capacity);
    U32* split=job.cfg.data()+4; U32* offset=split+leaves+1; U32* used=offset+leaves+1; U32* link=used+leaves;
    std::copy_n(a.split,leaves+1,split);
    std::copy_n(a.offset,leaves+1,offset);
    std::copy_n(a.used,leaves,used);
    for(std::size_t i=0;i<leaves;i++){
        require(offset[i]<=capacity && used[i]<=capacity-offset[i],"Unfinished Galaxy list");
        std::copy_n(a.link+offset[i],used[i],link+offset[i]);
    }
    job.src.resize(8*n);
    std::memcpy(job.src.data(),sorted,n*16);
    if(far)std::memcpy(job.src.data()+4*n,far,n*16);
    job.validate();
    return job;
}

template<class Local> void store_local(const std::vector<float>& field, Local* sorted,std::size_t n){
    static_assert(std::is_trivially_copyable<Local>::value && sizeof(Local)==16,"Expected four floats per Local");
    require(sorted && n<=0x1fffffffu && field.size()==4*n,"Wrong local expansion output size");
    std::memcpy(static_cast<void*>(sorted),field.data(),n*16);
}
// Match scatterForce, writing accelerations in original order. Preserve G*m.
template<class JzRow> void scatter(const std::vector<float>& field,const int* index,JzRow* dst,std::size_t n){
    require(index && dst && n<=0x1fffffffu && field.size()==4*n,"Wrong scatter size");
    std::vector<unsigned char> seen(n,0);
    for(std::size_t i=0;i<n;i++) {
        require(index[i]>=0 && std::size_t(index[i])<n && !seen[index[i]],"Not a permutation");
        seen[index[i]]=1;
    }
    for(std::size_t i=0;i<n;i++){
        auto& row=dst[index[i]];
        row.x=-field[4*i+1];row.y=-field[4*i+2];row.z=-field[4*i+3];
    }
}
}} // namespace spiral::galaxy
