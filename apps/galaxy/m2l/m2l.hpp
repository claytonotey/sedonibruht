#pragma once
// Host adapter and independent numerical reference for Galaxy 0.12.4, JZ-FMM.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace spiral { namespace m2l {
using U = std::uint32_t;
using I = std::array<int,3>;
using F = std::array<float,3>;
inline U bits(float x) { U b; static_assert(sizeof b==sizeof x,"float size"); std::memcpy(&b,&x,sizeof b); return b; }
inline int degree(I k){return k[0]+k[1]+k[2];}
inline int width(int p){return (p+1)*(p+2)*(p+3)/6;}
inline int flat(I k){const int p=degree(k);return width(p-1)+k[2]*(2*p+3-k[2])/2+k[1];}
inline int fact(int n){return n<2?1:n*fact(n-1);}
inline int factorial(I k){return fact(k[0])*fact(k[1])*fact(k[2]);}
inline std::vector<I> indices(int p){
    std::vector<I> a;
    for(int d=0;d<=p;++d)for(int z=0;z<=d;++z)for(int y=0;y<=d-z;++y)a.push_back({d-z-y,y,z});
    return a;
}
struct Cell {
    F center{};
    int exponent=-32;
    std::array<float,56> coeff{};  // input moments or inherited locals
};
inline Cell fromBounds(F lower,F upper,const float* coefficients,int p){
    if(p<3 || p>5 || !coefficients)throw std::invalid_argument("invalid moment array");
    Cell out;
    float extent=0;
    for(int a=0;a<3;++a){
        float lo=lower[a], hi=upper[a];
        if(!(hi>=lo) || !std::isfinite(hi) || !std::isfinite(lo))throw std::invalid_argument("invalid bounds");
        float mid=lo==hi?lo:std::signbit(lo)==std::signbit(hi)?lo+(hi-lo)*.5f:lo*.5f+hi*.5f;
        out.center[a]=mid;
        extent=std::max({extent,mid-lo,hi-mid});
    }
    if(extent>std::ldexp(1.f,-32)){
        int e=std::ilogb(extent);
        out.exponent=std::min(126,e+(extent>std::ldexp(1.f,e)));
    }
    std::copy_n(coefficients,width(p),out.coeff.data());
    return out;
}
struct Problem {
    int order=5;
    float epsilon=.1f;
    std::vector<Cell> sources,targets;
    std::vector<U> offsets,links; // accepted far rows, CSR
};
struct Batch {
    std::vector<float> src;
    std::vector<U> cfg;
    template<class Executor>
    std::vector<float> run(Executor& backend,const std::string& stem="apps/galaxy/m2l/kernel") const {
        if(cfg.size()<6)throw std::invalid_argument("empty M2L batch");
        std::vector<float> dst(std::size_t(cfg[2])*cfg[4]);
        backend.run(stem,src.data(),src.size(),dst.data(),dst.size(),cfg.data(),cfg.size(),std::min<U>(cfg[2],65535u),64);
        return dst;
    }
};
inline Batch pack(const Problem& q){
    const int p=q.order;
    constexpr auto maxU=std::numeric_limits<U>::max();
    if(p<3 || p>5 || q.epsilon<0 || !std::isfinite(q.epsilon) || q.targets.empty() ||
       q.targets.size()>maxU/60 || q.sources.size()>maxU/60-q.targets.size() ||
       q.links.size()>maxU-q.targets.size()-1024 ||
       q.offsets.size()!=q.targets.size()+1 || q.offsets.front()!=0 || q.offsets.back()!=q.links.size() ||
       !std::is_sorted(q.offsets.begin(),q.offsets.end()))throw std::invalid_argument("invalid M2L shape or CSR rows");
    const U w=U(width(p)),ns=U(q.sources.size()),nt=U(q.targets.size());
    Batch b;
    auto& cfg=b.cfg;
    cfg={U(p),ns,nt,bits(q.epsilon),w,U(q.links.size())};
    cfg.insert(cfg.end(),q.offsets.begin(),q.offsets.end());
    cfg.insert(cfg.end(),q.links.begin(),q.links.end());
    for(const auto* rows:{&q.sources,&q.targets})for(const auto& r:*rows){
        if(r.exponent < -32 || r.exponent>126)throw std::invalid_argument("invalid scale");
        b.src.insert(b.src.end(),r.center.begin(),r.center.end());
        b.src.push_back(float(r.exponent));
        b.src.insert(b.src.end(),r.coeff.data(),r.coeff.data()+w);
    }
    for(float x:b.src)if(!std::isfinite(x))throw std::invalid_argument("nonfinite M2L input");
    for(U t=0;t<nt;++t)for(U e=q.offsets[t];e<q.offsets[t+1];++e){
        U s=q.links[e];
        if(s>=ns || q.targets[t].center==q.sources[s].center)throw std::invalid_argument("invalid far link");
        for(int d=0;d<3;++d)if(!std::isfinite(q.targets[t].center[d]-q.sources[s].center[d]))
            throw std::invalid_argument("center separation overflow");
    }
    const auto multi=indices(p);
    U table=U(cfg.size()); cfg.resize(table+8*w);
    for(U f=0;f<w;++f){
        const I k=multi[f];int d=degree(k), a=k[2]?2:k[1]?1:0;
        I prev=k,prev2=k;
        if(k[a])--prev[a];
        if(k[a]>1)prev2[a]-=2;
        const int terms=width(p-d);
        U row[]={U(d),bits(float(1./factorial(k))),U(flat(prev)),U(flat(prev2)),U(a),
                 U(std::max(0,k[a]-1)),U(terms),U(cfg.size())};
        std::copy_n(row,8,cfg.data()+table+8*f);
        for(int n=0;n<terms;++n){
            I s=k;
            for(int j=0;j<3;++j)s[j]+=multi[n][j];
            cfg.push_back(U(flat(s)));
        }
    }
    return b;
}

// Independent double-precision Cartesian derivatives by enumerating disjoint
// pairs of like axes. Unlike the GPU this does not use the Tausch recurrence.
inline double derivative(I k,const std::array<double,3>& d,double eps) {
    double r2=eps*eps;
    for(double x:d)r2+=x*x;
    const int deg=degree(k);
    double G[6]={-1/std::sqrt(r2)};
    for(int i=1;i<=deg;++i)G[i]=-(2*i-1)*G[i-1]/r2;
    double sum=0;
    for(int a=0;2*a<=k[0];++a)for(int b=0;2*b<=k[1];++b)for(int c=0;2*c<=k[2];++c){
        I pairs={a,b,c};
        double v=G[deg-a-b-c];
        for(int axis=0;axis<3;++axis){
            int count=k[axis], j=pairs[axis];
            v*=std::pow(d[axis],count-2*j)*fact(count)/double((1<<j)*fact(j)*fact(count-2*j));
        }
        sum+=v;
    }
    return sum;
}
inline std::vector<double> reference(const Problem& q) {
    (void)pack(q); // validate
    auto multi=indices(q.order); int w=width(q.order);
    std::vector<double> result;
    for(std::size_t t=0;t<q.targets.size();++t){
        const auto& a=q.targets[t];result.insert(result.end(),a.coeff.begin(),a.coeff.begin()+w);
        for(U e=q.offsets[t];e<q.offsets[t+1];++e){
            const auto& b=q.sources[q.links[e]];
            std::array<double,3> delta{};
            for(int j=0;j<3;++j)delta[j]=double(b.center[j])-a.center[j];
            std::array<double,56> dn{};
            for(int f=0;f<w;++f)dn[f]=derivative(multi[f],delta,q.epsilon);
            for(int f=0;f<w;++f){
                I k=multi[f];int kd=degree(k);double sum=0;
                for(int n=0;n<width(q.order-kd);++n){
                    I m=multi[n],s=k;
                    for(int j=0;j<3;++j)s[j]+=m[j];
                    sum+=dn[flat(s)]*std::ldexp(double(b.coeff[n]),degree(m)*b.exponent)/factorial(m);
                }
                result[t*w+f]+=std::ldexp(sum,kd*a.exponent)*(kd&1?-1:1)/factorial(k);
            }
        }
    }
    return result;
}
}} // spiral::m2l
