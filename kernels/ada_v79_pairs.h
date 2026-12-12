// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define V79_HD __host__ __device__
#else
#define V79_HD
#endif
namespace v79 {
struct PairB { unsigned row,k; };
// x4 addresses concatenate the two old x2 address sets without transposition.
V79_HD constexpr PairB addr(unsigned lane) {
    return {(lane&7u)+8u*(lane>>4),8u*((lane>>3)&1u)};
}
// Prioritize the left pending mask in each lane. A warp can have different
// arms active in different lanes, but each round does exactly one replay body.
V79_HD constexpr bool right(uint32_t left) { return left==0; }
V79_HD constexpr uint32_t step(uint32_t mask) { return mask&(mask-1u); }
V79_HD constexpr unsigned b_index(unsigned b_swizzle,unsigned k,bool second) {
    return (k^b_swizzle)+32u*unsigned(second);
}
}
#undef V79_HD
