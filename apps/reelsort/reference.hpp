#pragma once
#include <cstdint>

namespace spiral::reelsort {
static_assert(sizeof(unsigned)==4 && sizeof(float)==4, "32-bit words required");
#define RS_FN static inline
#define RS_RO const float*
#define RS_RW float*
#define RS_CFG const std::uint32_t*
#include "pixel.inc"
#undef RS_FN
#undef RS_RO
#undef RS_RW
#undef RS_CFG

// The input must meet the layout and bounds in README.md.
inline void cpu(const float* src, float* dst, const std::uint32_t* cfg) {
    for(unsigned i=0; i<cfg[0]*cfg[1]; ++i) rs_pixel(src,dst,cfg,i);
}
} // namespace spiral::reelsort
