#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace spiral::sbsms {
// Each view packs three short rows followed by one long row, channels adjacent
// within each row. Padding at the end of the native bank is left untouched.
class Packet {
    std::vector<std::uint32_t> cfg;
    std::vector<float> source, result;
public:
    Packet()=default;
    template<class Specs>
    Packet(unsigned channels,const Specs& specs) {
        if((channels!=1 && channels!=2) || specs.empty() || specs.size()>10)
            throw std::invalid_argument("Unsupported SBSMS packet layout");
        cfg.reserve(2+specs.size()*8*channels);
        cfg.push_back(0);
        cfg.push_back(0);
        for(const auto& view:specs){
            const unsigned size=view.longN;
            if(size!=512 && size!=1024 && size!=2048)
                throw std::invalid_argument("Unsupported SBSMS transform length");
            for(unsigned r=0;r<4*channels;++r){
                const unsigned n=r<3*channels?512:size;
                const auto off=cfg[1];
                cfg.push_back(off); cfg.push_back(n);
                ++cfg[0]; cfg[1]+=n;
            }
        }
        source.resize(2*cfg[1]);
        result.resize(source.size());
    }
    const std::vector<std::uint32_t>& config() const noexcept { return cfg; }
    template<class Executor,class Pair>
    void run(Executor& gpu,const std::string& stem,Pair* bank,std::size_t count) {
        static_assert(sizeof(float)==4 && sizeof(Pair)==8 && std::is_trivially_copyable_v<Pair>,
                      "Bank entries must be two adjacent floats");
        if(cfg.empty() || !bank || count<cfg[1])
            throw std::invalid_argument("Undersized SBSMS bank");
        // A failed upload, dispatch or readback must leave the original rows
        // available to the SIMD fallback, including all bit-reversed inputs.
        std::memcpy(source.data(),bank,source.size()*sizeof(float));
        gpu.run(stem,source.data(),source.size(),result.data(),result.size(),
                cfg.data(),cfg.size(),cfg[0],256);
        std::memcpy(static_cast<void*>(bank),result.data(),result.size()*sizeof(float));
    }
};
}
