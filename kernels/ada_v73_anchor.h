// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define V73_HD __host__ __device__
#else
#define V73_HD
#endif
namespace v73 {
// Positive BF16 weight (with a 5-bit mantissa/sign payload), NOT the
// arithmetic value. Previous Carry and all FP8 products remain integer.
V73_HD constexpr uint16_t tag(uint8_t x) {
    const unsigned e=(x>>3)&15u, m=(x&7u)+(e?8u:0u);
    return m?uint16_t(((72u+(e?e-1u:0u)*8u)<<7)|m|((x&128u)>>3)):0;
}
V73_HD constexpr unsigned swizzle(int row) {return unsigned(row>>1&3)*8u;}
V73_HD constexpr unsigned index(int row,unsigned k) {return k^swizzle(row);}
V73_HD constexpr unsigned max_exp_sum(uint32_t bits) {return bits>>26;}
V73_HD constexpr int32_t residue(uint16_t a,uint16_t b,uint32_t low) {
    // Only active terms are supplied; low tags sum to less than 1024.
    const unsigned shift=((unsigned(a)+unsigned(b))>>10)-18u;
    const uint32_t z=(((unsigned(a)&15u)*(unsigned(b)&15u))<<shift)&low;
    const uint32_t neg=0u-unsigned(((a^b)&16u)!=0u);
    return int32_t((z^neg)-neg);
}
}
#undef V73_HD
