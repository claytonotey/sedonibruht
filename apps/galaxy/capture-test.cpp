// Exercise the optional hook on host arrays. Actual Galaxy outputs require CUDA.
#include "capture.hpp"
#include <cassert>

int main(){
    using namespace spiral;
    constexpr int p=3,n=3,w=20;
    const auto read=[](void* a,const void* b,std::size_t bytes){std::memcpy(a,b,bytes);};
    galaxy::Capture capture;
    capture.start(n,.25f);
    assert(capture.active() && capture.wantLevel());
    const int parents[]={0,3}, parentOffsets[]={0,1}, one[]={1}, zero[]={0};
    const int offsets[]={0,3,7,10}, used[]={2,3,2}, links[]={0,1,-1,0,1,2,-1,1,2,-1};
    const int split[]={0,1,2,3};
    const galaxy::Row points[]={{0,0,0,1},{1,0,0,1.5f},{3,0,0,.75f}};
    float moments[n*w]={}, locals[n*w]={};
    std::array<float,6> boxes[n];
    m2l::Problem q;
    q.epsilon=.25f;q.order=p;q.offsets={0,1,1,2};q.links={2,0};
    for(int i=0;i<n;i++){
        moments[w*i]=points[i][3];
        locals[w*i]=.5f*i;
        const float x=points[i][0];
        const m2l::F lo={x-.25f,-.25f,-.25f},hi={x+.25f,.25f,.25f};
        boxes[i]={lo[0],lo[1],lo[2],hi[0],hi[1],hi[2]};
        q.sources.push_back(m2l::fromBounds(lo,hi,moments+w*i,p));
        q.targets.push_back(m2l::fromBounds(lo,hi,locals+w*i,p));
    }
    capture.beforeLevel(read,p,n,locals);
    auto ref=m2l::reference(q);
    std::copy(ref.begin(),ref.end(),locals);
    capture.afterLevel(read,p,n,boxes,moments,locals,1,parents,parentOffsets,one,zero,
                       offsets,used,links);
    assert(!capture.wantLevel());
    galaxy::Row inherited[n];
    for(int i=0;i<n;i++){
        // Our test positions coincide with their cell centers. Scale back L1.
        const auto c=locals+w*i;
        inherited[i]={c[0],4*c[1],4*c[2],4*c[3]};
    }
    capture.beforeNear(read,n,n,split,offsets,used,links,points,inherited);
    auto total=galaxy::pack({n,n,10,split,offsets,used,links,.25f},points,inherited).cpu();
    capture.afterNear(read,total.data());
    assert(!capture.active());
    // All missing pairs were supplied by M2L in this three-monopole example.
    for(int i=0;i<n;i++){
        double phi=.5*i,grad=0;
        for(int j=0;j<n;j++)if(i!=j){
            double dx=points[j][0]-points[i][0];
            double inv=1/std::sqrt(dx*dx+.25*.25);
            phi-=points[j][3]*inv;grad-=points[j][3]*dx*inv*inv*inv;
        }
        assert(std::abs(total[i*4]-phi)<1e-6 && std::abs(total[i*4+1]-grad)<1e-6);
    }
}
