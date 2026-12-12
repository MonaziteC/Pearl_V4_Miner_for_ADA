// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#include "ada_v72_masks.h"
#if defined(__CUDACC__)
#define V71_HD __host__ __device__
#else
#define V71_HD
#endif
struct V71Term { uint32_t sig; int exp; bool neg; };
static_assert((int32_t(-1)>>1)==-1, "V71 requires arithmetic signed right shifts");
static_assert(int32_t(0xffffffffu)==-1, "V71 requires two's-complement bit values");
V71_HD inline V71Term v71_normal_or_zero(uint32_t prev) {
    // All nonzero reachable carries are normal and multiples of 2^-18.
    // For zero, this synthetic hidden bit has e=-127 and necessarily aligns
    // past all 32 bits in a nonempty window (anchor >= -12). Empty is not fed here.
    return {(prev&0x7fffffu)|0x800000u, int((prev>>23)&255u)-127, bool(prev>>31)};
}
V71_HD inline uint32_t v71_aligned_magnitude(V71Term x,int anchor){
    const uint32_t shift=uint32_t(anchor-x.exp);
#ifdef __CUDA_ARCH__
    return __funnelshift_rc(x.sig<<2,0u,shift);
#else
    return shift<32?(x.sig<<2)>>shift:0u;
#endif
}
template<int R,bool QPAIR=false>
V71_HD inline uint32_t v71_finish_split(int32_t low,int32_t high,int32_t residue,int anchor,
                                        uint32_t carry_mag,bool carry_negative){
    static_assert(R==12||R==15,"only audited radix domains");
    const int sh=anchor-7;
    const int32_t z=low-residue;
    const int32_t top=high+(z>>R);
    const uint32_t bottom=uint32_t(z)+(uint32_t(high)<<R);
    const uint32_t upper=uint32_t(top>>(32-R));
    uint32_t q;
    if constexpr(QPAIR)q=v72_qpair(bottom,upper,sh);
    else{
        if(sh<0)q=bottom<<(-sh);
#ifdef __CUDA_ARCH__
        else q=__funnelshift_r(bottom,upper,uint32_t(sh));
#else
        else q=sh==0?bottom:((bottom>>sh)|(upper<<(32-sh)));
#endif
    }
    const int32_t c=carry_negative?-int32_t(carry_mag):int32_t(carry_mag);
    const uint32_t qhi=uint32_t(top>>31),chi=uint32_t(c>>31);
    uint32_t sum,sign;
#ifdef __CUDA_ARCH__
    asm("{.reg .u32 tmp_lo,tmp_hi;\n\t"
        "add.cc.u32 tmp_lo,%2,%3;\n\t"
        "addc.u32 tmp_hi,%4,%5;\n\t"
        "mov.u32 %0,tmp_lo;\n\t"
        "mov.u32 %1,tmp_hi;\n\t"
        "}" : "=r"(sum),"=r"(sign) : "r"(q),"r"(uint32_t(c)),"r"(qhi),"r"(chi));
#else
    sum=q+uint32_t(c);
    sign=qhi+chi+uint32_t(sum<q);
#endif
    const uint32_t mag=(sum^sign)-sign;
    if(!mag)return 0;
#ifdef __CUDA_ARCH__
    const uint32_t fbits=__float_as_uint(__uint2float_rz(mag));
#else
    int width=0;
    for(uint32_t x=mag;x;x>>=1)++width;
    const uint32_t sig=width>24?mag>>(width-24):mag<<(24-width);
    const uint32_t fbits=(uint32_t(width+126)<<23)|(sig&0x7fffffu);
#endif
    return (sign&0x80000000u)|(fbits+((uint32_t(anchor)-25u)<<23));
}
V71_HD constexpr int v71_r15_lo(int p) {
    constexpr int weights[5]={-2015,-2112,-2016,10912,-3968};
    return weights[p]; // Inputs d0, d0-d1, -d2, d3-d2, d4.
}
V71_HD constexpr int v71_r15_hi(int p) {
    constexpr int weights[5]={0,4,0,1,496};
    return weights[p];
}
V71_HD constexpr uint64_t v71_pack_b_signs(uint64_t p) {
    const uint64_t neg1=(0u-uint32_t(p>>8))&255u;
    const uint64_t neg2=(0u-uint32_t(p>>16))&255u;
    return (p&0xffffffffffull)|(neg1<<40)|(neg2<<48);
}
#undef V71_HD
