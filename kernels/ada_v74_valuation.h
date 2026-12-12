// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define V74_HD __host__ __device__
#else
#define V74_HD
#endif
namespace v74 {
// Four independently packed bytes; effective exponent of a finite nonzero
// FP8 sample is 1..15 on the fixed 2^-9 lattice. If the raw fraction is zero,
// a nonzero normal's mantissa is 8, with three trailing zeroes. Zero itself
// is encoded as sentinel 0, distinct from every nonzero valuation class.
V74_HD constexpr uint32_t packed_valuation(uint32_t raw) {
    constexpr uint32_t bit=0x01010101u;
    const uint32_t mag=raw&0x7f7f7f7fu;
    const uint32_t nz=((mag+0x7f7f7f7fu)>>7)&bit;
    const uint32_t exponent=(raw>>3)&0x0f0f0f0fu;
    const uint32_t normal=((exponent+0x7f7f7f7fu)>>7)&bit;
    const uint32_t e=exponent|(nz&~normal);
    const uint32_t b0=raw, b1=raw>>1, b2=raw>>2;
    const uint32_t t0=(~b0&(b1|~b2))&nz;
    const uint32_t t1=(~(b0|b1))&nz;
    const uint32_t value=e+t0+(t1<<1);
    // No carry/borrow can cross byte boundaries (value<=18; each byte
    // in high-(high>>4) independently evaluates to 0 or 15).
    const uint32_t high=value&0x10101010u;
    return (value|(high-(high>>4)))&0x0f0f0f0fu;
}
V74_HD constexpr uint32_t local_plane(uint32_t values,unsigned p,unsigned part) {
    return (((((values>>p)&0x01010101u)*0x01020408u)>>24)&15u)<<(4*part);
}
}
#undef V74_HD
