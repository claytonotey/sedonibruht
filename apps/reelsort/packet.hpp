#pragma once
#include "reference.hpp"
#include <array>
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

// Only the small packet and its host buffers outlive a dispatch.
// Input planes can have unequal padded positive strides.
namespace spiral::reelsort {
class Packet {
    std::array<std::uint32_t,7> cfg{};
    std::vector<float> source,result;
    template<class Plane>
    static void check(const Plane& p,int width,int lanes,int scale) {
        if(!p.data || p.scale!=scale || p.lanes!=lanes || p.stride<width*lanes)
            throw std::invalid_argument("Incompatible ReelSort plane");
    }
public:
    // Pass ReelSort's internal Shift array. Its displacement unit is 1/16
    // luma pixel. Width and height are the dimensions of this color plane.
    template<class Plane,class Shifts>
    void pack(const Plane& a,const Plane& b,int w,int h,int cell,
              const Shifts& shifts,int t,int time_mix) {
        const int scale=a.scale, lanes=a.lanes;
        if(w<1 || h<1 || w>65536 || h>65536 || (scale!=1 && scale!=2) ||
           (lanes!=1 && lanes!=2 && lanes!=4) || cell<8 || cell>65536 || (cell&(cell-1)) ||
           t<0 || t>256 || time_mix<0 || time_mix>256)
            throw std::invalid_argument("Invalid ReelSort geometry or time weights");
        check(a,w,lanes,scale); check(b,w,lanes,scale);
        const int side=cell/scale;
        const std::size_t cells=std::size_t((w+side-1)/side)*((h+side-1)/side);
        const std::size_t pixels=std::size_t(w)*h, n=pixels*lanes;
        if(shifts.size()!=cells || 2*n+4*cells>0x7fffffffu)
            throw std::invalid_argument("Wrong ReelSort cell count or plane too large");
        cfg={unsigned(w),unsigned(h),unsigned(lanes),unsigned(scale),
             unsigned(cell),unsigned(t),unsigned(time_mix)};
        source.resize(2*n+4*cells);
        result.resize(n);
        auto* ptr=source.data()+2*n;
        for(const auto& m:shifts) {
            if(m.x < -65535 || m.x>65535 || m.y < -65535 || m.y>65535 ||
               m.mix<0 || m.mix>256)
                throw std::invalid_argument("ReelSort motion field outside compositor range");
            *ptr++=float(m.x); *ptr++=float(m.y);
            *ptr++=float(m.mix); *ptr++=m.smooth ? (cell==8?4.f:2.f) : 1.f;
        }
        const std::size_t row=std::size_t(w)*lanes;
        for(int y=0;y<h;++y) {
            std::copy_n(a.data+std::size_t(y)*a.stride,row,source.data()+y*row);
            std::copy_n(b.data+std::size_t(y)*b.stride,row,source.data()+n+y*row);
        }
    }
    const auto& config() const noexcept {return cfg;}
    const auto& input() const noexcept {return source;}
    const auto& output() const noexcept {return result;}
    std::size_t groups() const noexcept {return (std::size_t(cfg[0])*cfg[1]+255)/256;}
    template<class Executor>
    void run(Executor& gpu,const std::string& stem) {
        if(result.empty()) throw std::logic_error("Pack a plane before rendering");
        gpu.run(stem,source.data(),source.size(),result.data(),result.size(),
                cfg.data(),cfg.size(),groups(),256);
    }
    void reference() {
        if(result.empty()) throw std::logic_error("Pack a plane before rendering");
        cpu(source.data(),result.data(),cfg.data());
    }
    template<class Plane>
    void write(const Plane& out) const {
        if(result.empty()) throw std::logic_error("Pack a plane before writing");
        check(out,int(cfg[0]),int(cfg[2]),int(cfg[3]));
        const std::size_t row=std::size_t(cfg[0])*cfg[2];
        for(unsigned y=0;y<cfg[1];++y) {
            auto* p=out.data+std::size_t(y)*out.stride;
            const auto* q=result.data()+y*row;
            for(std::size_t x=0;x<row;++x) {
                if(!(q[x]>=0.f && q[x]<=255.f)) throw std::runtime_error("Invalid ReelSort output pixel");
                p[x]=std::uint8_t(q[x]);
            }
        }
    }
};
} // namespace spiral::reelsort
