#pragma once
// Optional host-side diagnostic for Galaxy 0.12.4. Only used by capture.patch.
// Include before the vendor headers to avoid their global macro definitions.
#include "galaxy.hpp"
#include "m2l/m2l.hpp"
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>

namespace spiral { namespace galaxy {
class Capture {
    bool recording=false, farSaved=false;
    std::filesystem::path dir;
    float eps=0;
    std::vector<float> incoming;
    Job leafJob;

    template<class T,class Copy>
    static std::vector<T> pull(Copy read,const void* p,std::size_t count){
        std::vector<T> data(count);
        if(count)read(data.data(),p,count*sizeof(T));
        return data;
    }
    template<class T>
    static void array(std::ostream& f,const std::vector<T>& x){
        f<<'[';
        for(std::size_t i=0;i<x.size();++i){
            if(!std::isfinite(x[i]))throw std::runtime_error("Nonfinite Galaxy capture");
            f<<(i?",":"")<<x[i];
        }
        f<<']';
    }
    template<class Payload>
    void save(const char* name,const Payload& packet,const std::vector<float>& expected,
              std::size_t groups,unsigned lanes){
        const auto path=dir/name;
        auto tmp=path;tmp+=".partial";
        std::ofstream file;
        file.exceptions(std::ios::badbit|std::ios::failbit);
        file.open(tmp);file.imbue(std::locale::classic());
        file<<std::setprecision(std::numeric_limits<float>::max_digits10);
        const char* stage=lanes==64?"galaxy/m2l":"galaxy";
        file<<"{\n  \"name\":\""<<stage<<"\",\n  \"src\":";array(file,packet.src);
        file<<",\n  \"cfg\":";array(file,packet.cfg);
        file<<",\n  \"expected\":";array(file,expected);
        file<<",\n  \"groups\":"<<groups<<",\n  \"lanes\":"<<lanes<<",\n  \"tolerance\":0.00005\n}\n";
        file.close();
        std::filesystem::rename(tmp,path);
    }

public:
    void start(int n,float epsilon){
        const char* root=std::getenv("SPIRAL_CAPTURE");
        if(!root || !*root)return;
        // One initial cold solve. Never read uninitialized or pending rows.
        static std::atomic<bool> taken{false};
        if(taken.exchange(true))return;
        require(n>1 && n<=16384,"Use -n 8192 or smaller for SPIRAL_CAPTURE (max 16384)");
        dir=root;
        require(std::filesystem::create_directory(dir),"SPIRAL_CAPTURE needs a fresh directory");
        eps=epsilon;recording=true;
    }
    bool active()const{return recording;}
    bool wantLevel()const{return recording && !farSaved;}
    template<class Copy>
    void beforeLevel(Copy read,int p,int cells,const float* local){
        incoming=pull<float>(read,local,std::size_t(m2l::width(p))*cells);
    }
    template<class Copy>
    void afterLevel(Copy read,int p,int cells,const void* boxes,const float* mp,const float* local,
                    int parents,const int* parentSplit,const int* parentOffset,const int* parentUsed,
                    const int* parentLinks,const int* childOffset,const int* childUsed,const int* childLinks){
        const int w=m2l::width(p);
        const auto split=pull<int>(read,parentSplit,parents+1);
        const auto off=pull<int>(read,parentOffset,parents+1);
        const auto len=pull<int>(read,parentUsed,parents);
        const auto links=pull<int>(read,parentLinks,off.back());
        const auto co=pull<int>(read,childOffset,cells+1);
        const auto cu=pull<int>(read,childUsed,cells);
        const auto cl=pull<int>(read,childLinks,co.back());
        // At this level the parent's open cells expand to candidates. The
        // complement of the child's live near row is the accepted far row.
        // This retains per-cell angle caps without recomputing the predicate.
        m2l::Problem q;
        q.order=p;q.epsilon=eps;q.offsets.push_back(0);
        std::vector<int> opened(cells,-1);
        require(split.front()==0 && split.back()==cells && std::is_sorted(split.begin(),split.end()),
                "Invalid parent splits");
        for(int a=0;a<parents;++a){
            for(int i=split[a];i<split[a+1];++i){
                for(int k=0;k<cu[i];++k)opened.at(cl.at(co[i]+k))=i;
                for(int k=0;k<len[a];++k){
                    const int b=links.at(off[a]+k);
                    for(int j=split.at(b);j<split.at(b+1);++j)if(opened[j]!=i)q.links.push_back(j);
                }
                q.offsets.push_back(U32(q.links.size()));
            }
        }
        if(q.links.empty())return;
        const auto box=pull<std::array<float,6>>(read,boxes,cells);
        const auto moments=pull<float>(read,mp,cells*w);
        for(int i=0;i<cells;i++){
            const auto& b=box[i];
            const m2l::F lo={b[0],b[1],b[2]},hi={b[3],b[4],b[5]};
            q.sources.push_back(m2l::fromBounds(lo,hi,moments.data()+w*i,p));
            q.targets.push_back(m2l::fromBounds(lo,hi,incoming.data()+w*i,p));
        }
        save("m2l.json",m2l::pack(q),pull<float>(read,local,cells*w),cells,64);
        farSaved=true;
    }
    template<class Copy>
    void beforeNear(Copy read,int n,int leaves,const int* split,const int* offset,const int* used,
                    const int* links,const void* sorted,const void* local){
        const auto s=pull<int>(read,split,leaves+1);
        const auto o=pull<int>(read,offset,leaves+1);
        const auto u=pull<int>(read,used,leaves);
        const auto l=pull<int>(read,links,o.back());
        const auto pm=pull<Row>(read,sorted,n);
        const auto f=pull<Row>(read,local,n);
        leafJob=pack({n,leaves,o.back(),s.data(),o.data(),u.data(),l.data(),eps},pm.data(),f.data());
    }
    template<class Copy>
    void afterNear(Copy read,const void* local){
        save("near.json",leafJob,pull<float>(read,local,4ull*leafJob.cfg[0]),leafJob.cfg[1],128);
        recording=false;
        leafJob=Job{};
        incoming.clear();
    }
};
}} // spiral::galaxy
