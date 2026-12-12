// SPDX-License-Identifier: ISC
#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__CUDACC__)
#define V75_HD __host__ __device__
#else
#define V75_HD
#endif
namespace v75 {
constexpr unsigned k=4096, rows=1600, nr=25, nc=160, windows=128;
constexpr unsigned b_group=16, rows_tile=64, plane_bytes=rows_tile*32, record_bytes=7u*plane_bytes;
constexpr unsigned blocks=nr*nc, allocation=nr*windows*record_bytes;
struct Tile { unsigned row,col; };
V75_HD constexpr Tile tile(unsigned q){
    const unsigned group=q/(nr*b_group), in=q%(nr*b_group);
    return {in/b_group,group*b_group+in%b_group};
}
V75_HD constexpr unsigned index(unsigned tile_row,unsigned window){return (tile_row*windows+window)*record_bytes;}
V75_HD constexpr unsigned coef(unsigned row,int p,unsigned stored_word){
    return unsigned(p)*plane_bytes+row*32+stored_word*4;
}
V75_HD constexpr unsigned tag(unsigned row,unsigned stored_half){
    return 5u*plane_bytes+row*64+stored_half*2;
}
}
#undef V75_HD
