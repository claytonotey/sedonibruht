#include "packet.hpp"
#include <iostream>
#include <cmath>
#include <random>
#include <algorithm>
#include <string>
#include <stdexcept>
#include <vector>
#ifdef RS_TEST_ORIGINAL
#include "reelsort_motion.hpp"
#endif
#ifdef RS_TEST_DEVICE
#include "../../native/spiral_gpu.hpp"
#include <memory>
static std::unique_ptr<spiral::Executor> device;
static std::string stem;
#endif

static void require(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}

using spiral::reelsort::Packet;
#ifdef RS_TEST_ORIGINAL
using Plane=rs_time::Plane;
using Shift=rs_time::Between::Shift;
#else
struct Plane {std::uint8_t* data; int stride,lanes,scale;};
struct Shift {int x,y;bool smooth;int mix;};
#endif
static void execute(Packet& p) {
#ifdef RS_TEST_DEVICE
    p.run(*device,stem);
    const auto gpu=p.output();
    p.reference();
    require(p.output()==gpu,"Device differs from the CPU compositor");
#else
    p.reference();
#endif
}
static void fixture() {
    std::uint8_t a[]={0,40,80,120,160,200,110,32,11,42,98,70};
    std::uint8_t b[]={100,200,90,150,240,60,25,2,21,152,213,199};
    const std::vector<Shift> shifts={{43,-21,true,219},{-7,11,false,108}};
    Packet p;
    p.pack(Plane{a,6,1,2},Plane{b,6,1,2},6,2,8,shifts,77,53);
    execute(p);
    const std::vector<float> expected={65,54,82,130,179,172,101,54,46,75,127,107};
    require(p.output()==expected,"Unexpected smoke test pixel");
    require(p.groups()==1 && p.input().size()==32,"Wrong packet length");
    auto error=[&](int stride,int cell,int phase){
        try{p.pack(Plane{a,stride,1,2},Plane{b,6,1,2},6,2,cell,shifts,phase,53);}
        catch(const std::invalid_argument&){return true;}
        return false;
    };
    require(error(3,8,0)&&error(6,0,1)&&error(6,8,257)&&error(6,16,128),"Bad input accepted");
}

#ifdef RS_TEST_ORIGINAL
// The test harness makes Between's original members accessible by compiling
// a temporary copy with the sole change from "class" to "struct".
template<int lanes>
static void original(Plane a,Plane b,Plane out,int w,int h,int cell,const std::vector<Shift>& shifts,int t,int tail) {
    rs_time::Between original;
    const int step=cell/a.scale, nx=(w+step-1)/step, ny=(h+step-1)/step;
    original.shifts=shifts; original.nx=nx; original.ny=ny;
    original.cell=cell; original.scale=cell/8;
    for(int j=0;j<ny;++j) for(int i=0;i<nx;++i) {
        const auto m=shifts[j*nx+i];
        const int x=i*step, y=j*step, end=std::min(w,x+step), bottom=std::min(h,y+step);
        if(!m.x && !m.y){
            original.tile<lanes>(a,b,out,w,h,x,end,y,bottom,m,m.mix?t:tail);
            continue;
        }
        if(!m.smooth) original.tile<lanes>(a,b,out,w,h,x,end,y,bottom,m,t);
        else {
            const int count=cell==8?4:2, sub=step/count;
            for(int v=0;v<count && y+v*sub<bottom;++v) for(int u=0;u<count && x+u*sub<end;++u) {
                const int xx=x+u*sub, yy=y+v*sub;
                const auto vec=original.refine(i,j,4*(2*u+1-count)/count,4*(2*v+1-count)/count,m);
                original.tile<lanes>(a,b,out,w,h,xx,std::min(end,xx+sub),yy,std::min(bottom,yy+sub),vec,t);
            }
        }
        original.mix_tile<lanes>(a,b,out,i,j,x,end,y,bottom,tail);
    }
}
#endif

int main(int argc,char** argv) try {
#ifdef RS_TEST_DEVICE
    require(argc==3 && (std::string(argv[1])=="opencl" || std::string(argv[1])=="cuda"),
            "Specify opencl or cuda followed by the kernel stem");
    device=std::make_unique<spiral::Executor>(std::string(argv[1])=="cuda"?spiral::Backend::CUDA:spiral::Backend::OpenCL);
    stem=argv[2];
#else
    (void)argc;(void)argv;
#endif
    fixture();
    std::mt19937 rng(255);
    int cases=0;
    std::size_t bytes=0;
    for(int lanes:{1,2,4}) for(int scale:{1,2}) for(int cell:{8,16,32,64})
    for(int phase:{0,1,64,77,128,255,256}) for(int s=0;s<3;++s){
        const int w=s?int(rng()%117)+2:1, h=s?int(rng()%83)+3:1;
        const int step=cell/scale, nx=(w+step-1)/step, ny=(h+step-1)/step;
        const int tail=s==0?phase:int(std::lround(128.*(1.-std::cos(3.141592653589793*phase/256.))));
        std::vector<Shift> shifts;
        for(int k=0;k<nx*ny;++k) {
            const int dx=int(rng()%253)-127, dy=int(rng()%253)-127;
            const int mix=k%4==0?256:k%4==1?0:int(rng()%257);
            const bool move=k%5!=2 && mix;
            shifts.push_back({move?dx:0,move?dy:0,(rng()&1)!=0,mix});
        }
        const int strideA=w*lanes+7, strideB=w*lanes+3, strideD=w*lanes+11;
        std::vector<std::uint8_t> a(strideA*h), b(strideB*h), result(strideD*h,21), expected=result;
        for(auto& x:a) x=std::uint8_t(rng());
        for(auto& x:b) x=std::uint8_t(rng());
        const Plane l{a.data(),strideA,lanes,scale},r{b.data(),strideB,lanes,scale};
        Packet p;
        p.pack(l,r,w,h,cell,shifts,phase,tail);
        execute(p);
        p.write(Plane{result.data(),strideD,lanes,scale});
        for(int y=0;y<h;++y)for(int x=w*lanes;x<strideD;++x)
            require(result[y*strideD+x]==21,"Overwrote row padding");
        if(phase==0 || phase==256)for(int y=0;y<h;++y) {
            const auto* ref=phase?b.data()+y*strideB:a.data()+y*strideA;
            require(std::equal(ref,ref+w*lanes,result.data()+y*strideD),"Endpoint identity failed");
        }
#ifdef RS_TEST_ORIGINAL
        const Plane d{expected.data(),strideD,lanes,scale};
        if(lanes==1) original<1>(l,r,d,w,h,cell,shifts,phase,tail);
        if(lanes==2) original<2>(l,r,d,w,h,cell,shifts,phase,tail);
        if(lanes==4) original<4>(l,r,d,w,h,cell,shifts,phase,tail);
        require(expected==result,"Mismatch with the original ReelSort compositor");
#endif
        ++cases; bytes+=w*h*lanes;
    }
    std::cout<<"PASS ReelSort compositor, "<<cases<<" planes, "<<bytes<<" channel values";
#ifdef RS_TEST_ORIGINAL
    std::cout<<", exact match with original ReelSort";
#endif
#ifdef RS_TEST_DEVICE
    std::cout<<", exact GPU comparison";
#endif
    std::cout<<"\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
