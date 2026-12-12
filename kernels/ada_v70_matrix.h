// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define V70_HD __host__ __device__
#else
#define V70_HD
#endif
namespace v70 {
// Keep the original raw bytes and A/B exponent planes in their original layout.
// Only the five signed-Toom shared coefficient matrices use this involution.
V70_HD constexpr int stored_word(int row,int logical_word) {return logical_word^(row&4);}
V70_HD constexpr int stored_half(int row,int half) {return 16*half^((row&4)<<2);}
V70_HD constexpr int a_row(int lane) {return lane&15;}
V70_HD constexpr int a_half(int lane) {return lane>>4;}
V70_HD constexpr int bp_row(int lane) {return (lane&7)+8*(lane>>4);}
V70_HD constexpr int bp_half(int lane) {return (lane>>3)&1;}
}
#undef V70_HD
