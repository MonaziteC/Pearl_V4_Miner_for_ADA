// SPDX-License-Identifier: ISC
// Included in namespace v122 after s1_peel_opt and before a2_tri_pre_v122.
#pragma once
// Use the exact N9F d<=13 mask even when a later expansion will be needed.
// Each half of high is either 0x0000 or 0xffff. The two packed comparisons
// use upper fp32 words, so boundaries are exact powers of two.
__device__ __forceinline__ uint32_t d14_prefix(
    const ExpPlanes& a, const ExpPlanes& b, const ExpPlanes& c,
    uint32_t pair, uint32_t& m0, uint32_t& m1) {
    uint32_t high;
    asm("{\n\t"
        ".reg .b32 mag,cut,x,y,h; .reg .pred u,v;\n\t"
        "abs.f16x2 mag,%3;\n\t"
        "mov.b32 cut,0x46804680; setp.ge.f16x2 u|v,mag,cut;\n\t"
        "mov.b32 cut,0x47004700; set.ge.u32.f16x2 h,mag,cut;\n\t"
        "and.b32 x,%4,%6; and.b32 y,%4,%8;\n\t"
        "@!u bra D14_X; lop3.b32 x,%5,%7,x,0xea;\n\t"
        "D14_X: @!v bra D14_Y; lop3.b32 y,%5,%9,y,0xea;\n\t"
        "D14_Y: mov.b32 %0,x; mov.b32 %1,y; mov.b32 %2,h;\n\t"
        "}"
        : "=r"(m0),"=r"(m1),"=r"(high)
        : "r"(pair),"r"(a.b[0]),"r"(a.b[1]),"r"(b.b[0]),"r"(b.b[1]),
          "r"(c.b[0]),"r"(c.b[1]));
    return high;
}

// m is the mask BEFORE peeling. Keep the peeled bit out even when its
// value is also represented by D. If m was empty, replay every new bit.
// The caller ORs in both tiny masks, including in the universal d>=15 case.
__device__ __forceinline__ void d14_extend(
    uint32_t pair,uint32_t da,uint32_t db0,uint32_t db1,
    uint32_t na,uint32_t nb,uint32_t nc,
    uint32_t m0,uint32_t m1,uint32_t& r0,uint32_t& r1) {
    // The packed high flag was consumed by the combined entry branch.
    // Regenerate both predicates together, avoiding scalar mask extraction.
    asm volatile("{\n\t"
        ".reg .b32 a,b,c,x,y,mag,cut,r,s; .reg .pred big0,big1,hi0,hi1;\n\t"
        "ld.shared.u32 a,[%3]; ld.shared.u32 b,[%4]; ld.shared.u32 c,[%5];\n\t"
        "abs.f16x2 mag,%2; mov.b32 cut,0x47804780;\n\t"
        "setp.ge.f16x2 big0|big1,mag,cut;\n\t"
        "mov.b32 cut,0x47004700; setp.ge.f16x2 hi0|hi1,mag,cut;\n\t"
        "mov.b32 r,%0; mov.b32 s,%1;\n\t"
        "and.b32 x,a,b; and.b32 y,a,c;\n\t"
        "lop3.b32 x,%8,%9,x,0xa8; lop3.b32 y,%8,%10,y,0xa8;\n\t"
        "@big0 mov.b32 x,0xffffffff; @big1 mov.b32 y,0xffffffff;\n\t"
        "@!hi0 bra D14_A; lop3.b32 r,x,%6,r,0xba;\n\t"
        "D14_A: @!hi1 bra D14_B; lop3.b32 s,y,%7,s,0xba;\n\t"
        "D14_B: mov.b32 %0,r; mov.b32 %1,s;\n\t"
        "}" : "+r"(r0),"+r"(r1)
        : "r"(pair),"r"(da),"r"(db0),"r"(db1),"r"(m0),"r"(m1),"r"(na),"r"(nb),"r"(nc)
        : "memory");
}
