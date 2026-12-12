// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v70_matrix.h"
struct V70BPair { BFrag lo,hi; };
template<int P> struct V70Plane { static constexpr int value=P; };
__device__ __forceinline__ uint32_t v70_a_addr(const uint8_t (*base)[32],int lane) {
    const int row=v70::a_row(lane);
    return uint32_t(__cvta_generic_to_shared(base[row]+v70::stored_half(row,v70::a_half(lane))));
}
__device__ __forceinline__ uint32_t v70_b_addr(const uint8_t (*base)[32],int lane) {
    const int row=v70::bp_row(lane);
    return uint32_t(__cvta_generic_to_shared(base[row]+v70::stored_half(row,v70::bp_half(lane))));
}
template<int Offset>
__device__ __forceinline__ AFrag v70_a_matrix(uint32_t addr) {
    AFrag a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];"
        : "=r"(a.v[0]),"=r"(a.v[1]),"=r"(a.v[2]),"=r"(a.v[3]) : "r"(addr),"n"(Offset) : "memory");
    return a;
}
template<int Offset>
__device__ __forceinline__ V70BPair v70_b_matrix_pair(uint32_t addr) {
    V70BPair b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];"
        : "=r"(b.lo.v[0]),"=r"(b.lo.v[1]),"=r"(b.hi.v[0]),"=r"(b.hi.v[1]) : "r"(addr),"n"(Offset) : "memory");
    return b;
}
