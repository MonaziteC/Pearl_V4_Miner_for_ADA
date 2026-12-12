// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define V80_HD __host__ __device__
#else
#define V80_HD
#endif
namespace v80 {
constexpr unsigned unbias=18432u-31u;
V80_HD constexpr uint16_t tag(uint8_t x) {
    const unsigned e=(x>>3)&15u;
    const int m=int(x&7u)+(e?8:0);
    const int sign_m=(x&128u)?-m:m;
    return m?uint16_t(int((72u+(e?e-1u:0u)*8u)<<7)+sign_m):uint16_t(0);
}
// B-only shared transform: A is independently encoded before the scan.
V80_HD constexpr uint64_t b_lut_word(uint64_t old,uint8_t raw) {
    const uint32_t neg2=(0u-uint32_t((old>>16)&255u))&255u;
    return (old&0x0000ffffff0000ffull)|((old>>32)&0xff00ull)|
           (uint64_t(neg2)<<16)|(uint64_t(tag(raw))<<48);
}
V80_HD constexpr int sbyte(unsigned x) { return int((x&255u)^128u)-128; }
V80_HD constexpr int32_t residue(uint16_t a,uint16_t b,uint32_t clip) {
    const int32_t product=sbyte(a)*sbyte(b);
    const unsigned shift=(unsigned(a)+unsigned(b)-unbias)>>10;
    const uint32_t fragment=(uint32_t(product)<<shift)&clip;
    return product<0&&fragment?int32_t(fragment)-int32_t(clip)-1:int32_t(fragment);
}
}
#undef V80_HD
