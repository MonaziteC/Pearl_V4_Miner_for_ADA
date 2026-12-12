// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define V83_QUANT_HD __host__ __device__
#else
#define V83_QUANT_HD
#endif
namespace v83q {
constexpr unsigned a_rows=1600, cols=4096, tile_rows=16, tile_cols=8;
constexpr unsigned warp_tiles=(a_rows/tile_rows)*(cols/tile_cols);
struct Pair { unsigned row,col,owner; };
V83_QUANT_HD constexpr Pair pair(unsigned tile,unsigned lane,unsigned row_half) {
    return {(tile/(cols/tile_cols))*tile_rows+(lane>>2)+row_half*8,
            (tile%(cols/tile_cols))*tile_cols+2*(lane&3u),
            lane&~1u};
}
V83_QUANT_HD constexpr bool coin(uint32_t first_bits) { return ((first_bits>>8)&127u)<112u; }
V83_QUANT_HD constexpr uint8_t select(uint8_t q,uint32_t meta,bool take) {
    return (take&&(q&127u)<(meta&255u))
        ?uint8_t((q&128u)|((meta>>8)<<3)|(q&7u)|1u):q;
}
}
#undef V83_QUANT_HD
