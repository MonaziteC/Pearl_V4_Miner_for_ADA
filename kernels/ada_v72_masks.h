// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define V72_HD __host__ __device__
#else
#define V72_HD
#endif

// Actual positive-shift replay has t in [3,24]. This bit embedding is valid
// on the whole five-bit domain. Seven-bit spacing prevents copy overlap.
V72_HD constexpr uint32_t v72_spread5(uint32_t t){return t*0x10204080u;}
template<int I> V72_HD inline uint32_t v72_flag_byte(uint32_t w){
    static_assert(I>=0 && I<=3,"flag byte");
#ifdef __CUDA_ARCH__
    uint32_t v;
    // PTX generic PRMT selector nibbles 8..11 replicate the selected
    // input byte's sign into each output byte.
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(v) : "r"(w),"n"(0x8888+0x1111*I));
    return v;
#else
    return 0u-((w>>(8*I+7))&1u);
#endif
}
V72_HD inline uint32_t v72_flag_high(uint32_t t){return uint32_t(int32_t(t<<27)>>31);}
V72_HD inline uint32_t v72_qpair(uint32_t bottom,uint32_t upper,int sh){
    // Right shift of [upper:bottom] on nonnegative sh. For sh<0, use
    // [bottom:0] >> (32+sh), the same low word as bottom << -sh.
    const uint32_t lo=sh<0?0u:bottom,hi=sh<0?bottom:upper;
    const uint32_t s=uint32_t(sh)&31u;
#ifdef __CUDA_ARCH__
    return __funnelshift_r(lo,hi,s);
#else
    return s?(lo>>s)|(hi<<(32-s)):lo;
#endif
}
#undef V72_HD
