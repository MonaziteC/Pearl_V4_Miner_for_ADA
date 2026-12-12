// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v79_pairs.h"
#include "ada_v80_tags.h"

#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t v79_anchor_b_addr(const uint16_t (*b)[32],unsigned lane) {
    const auto z=v79::addr(lane);
    return uint32_t(__cvta_generic_to_shared(b[z.row]+v73::index(z.row,z.k)));
}
__device__ __forceinline__ void v79_anchor_two(uint32_t a,uint32_t b,uint32_t (&h)[2]) {
    float left[4]={},right[4]={};
#pragma unroll
    for(unsigned step=0;step<2;++step){
        const auto af=v70_a_matrix<0>(a^(step<<5));
        BFrag b0,b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b0.v[0]),"=r"(b0.v[1]),"=r"(b1.v[0]),"=r"(b1.v[1])
            : "r"(b^(step<<5)) : "memory");
        v73_hmma(af,b0,left);v73_hmma(af,b1,right);
    }
    // Pack the four six-bit anchors before entering the INT8 tensor block,
    // making only one scalar per 8-column stripe live across Toom.
    auto pack=[](const float (&f)[4]){
        const uint32_t a=__byte_perm(__float_as_uint(f[0]),__float_as_uint(f[1]),0x0073u);
        const uint32_t b=__byte_perm(__float_as_uint(f[2]),__float_as_uint(f[3]),0x0073u);
        return (__byte_perm(a,b,0x5410u)>>2)&0x3f3f3f3fu;
    };
    h[0]=pack(left);h[1]=pack(right);
}

#endif

HD inline uint32_t v79_sparse_for(const ExpPlanes& a,const ExpPlanes& b,int h) {
    return h>7?v74_sparse_mask<true>(a,b,unsigned(h-5)):0u;
}
template<bool SIGNED_TAGS=false,bool DESCENDING=false> HD inline void v79_replay_pair(const uint16_t* a,const uint16_t (*b)[32],
    unsigned ai,unsigned bi,const ExpPlanes& ap,const ExpPlanes& bp0,const ExpPlanes& bp1,
    uint32_t x0,uint32_t x1,uint32_t& p0,uint32_t& p1,
    int32_t lo0,int32_t hi0,int32_t lo1,int32_t hi1) {
    static_assert(!DESCENDING||SIGNED_TAGS,"descending replay uses signed tags");
    const auto c0=v71_normal_or_zero(p0),c1=v71_normal_or_zero(p1);
    const int e0=int(x0)-14,e1=int(x1)-14;
    const int h0=e0>=c0.exp?e0:c0.exp,h1=e1>=c1.exp?e1:c1.exp;
    uint32_t m0=x0?v79_sparse_for(ap,bp0,h0):0u;
    uint32_t m1=x1?v79_sparse_for(ap,bp1,h1):0u;
    const uint32_t q0=1u<<unsigned(h0>7?h0-7:0),q1=1u<<unsigned(h1>7?h1-7:0);
    const uint32_t l0=q0-1u,l1=q1-1u;
    int32_t r0=0,r1=0;
#ifdef __CUDA_ARCH__
    const uint32_t as=uint32_t(__cvta_generic_to_shared(a));
    const uint32_t bs=uint32_t(__cvta_generic_to_shared(b));
    const uint32_t ax=ai<<1,bx=bi<<1;
    // V81 tags are 128B aligned. The paired B column starts at an even
    // row, so bit 6 selects the right physical row without carrying.
    // Fold row/address bits before traversing the descending pending mask.
    const uint32_t da=as|((31u^ai)<<1);
    const uint32_t db0=bs|((31u^bi)<<1);
    while(m0|m1){
        // Mask scheduling is per lane. Exactly two LDS.U16 issue sites in
        // this unified loop even when different lanes choose different B rows.
        // Move the common tag exponent bias before its shift:
        // ((a+b)>>10)-18 == (a+b-18432)>>10 for nonzero V73 tags.
        if constexpr(DESCENDING)asm volatile(
          "{\n\t"
          ".reg .pred choose;\n\t"
          ".reg .u32 mask,clip,idx,aptr,bptr,at,bt,b8,sh,z,clear;\n\t"
          "setp.eq.u32 choose,%0,0;\n\t"
          "selp.b32 mask,%1,%0,choose;\n\t"
          "selp.b32 clip,%7,%6,choose;\n\t"
          "bfind.shiftamt.u32 idx,mask;\n\t"
          "shr.u32 clear,0x7fffffff,idx;\n\t"
          "shl.b32 idx,idx,1;\n\t"
          "xor.b32 aptr,idx,%4;\n\t"
          "selp.b32 bptr,64,0,choose;\n\t"
          "lop3.b32 bptr,bptr,idx,%5,0x96;\n\t"
          "ld.shared.u16 at,[aptr];\n\t"
          "ld.shared.u16 bt,[bptr];\n\t"
          "and.b32 clear,clear,mask;\n\t"
          "@choose mov.b32 %1,clear;\n\t"
          "@!choose mov.b32 %0,clear;\n\t"
          "add.u32 sh,at,bt;\n\t"
          "add.u32 sh,sh,0xffffb81f;\n\t"
          "shr.u32 sh,sh,10;\n\t"
          "and.b32 b8,bt,255;\n\t"
          "dp4a.s32.s32 z,at,b8,0;\n\t"
          "shr.s32 b8,z,31;\n\t"
          "shl.b32 z,z,sh;\n\t"
          "add.s32 z,z,b8;\n\t"
          "lop3.b32 z,z,clip,b8,0xb8;\n\t"
          "sub.s32 z,z,b8;\n\t"
          "@choose add.s32 %3,%3,z;\n\t"
          "@!choose add.s32 %2,%2,z;\n\t"
          "}"
          : "+r"(m0),"+r"(m1),"+r"(r0),"+r"(r1)
          : "r"(da),"r"(db0),"r"(0u-q0),"r"(0u-q1)
          : "memory");
        else if constexpr(SIGNED_TAGS)asm volatile(
          "{\n\t"
          ".reg .pred choose;\n\t"
          ".reg .u32 mask,clip,idx,aptr,bptr,at,bt,b8,sh,z,clear;\n\t"
          "setp.eq.u32 choose,%0,0;\n\t"
          "selp.b32 mask,%1,%0,choose;\n\t"
          "selp.b32 clip,%9,%8,choose;\n\t"
          "brev.b32 idx,mask;\n\t"
          "bfind.shiftamt.u32 idx,idx;\n\t"
          "shl.b32 idx,idx,1;\n\t"
          "xor.b32 aptr,idx,%6;\n\t"
          "xor.b32 bptr,idx,%7;\n\t"
          "@choose or.b32 bptr,bptr,64;\n\t"
          "add.u32 aptr,aptr,%4;\n\t"
          "add.u32 bptr,bptr,%5;\n\t"
          "ld.shared.u16 at,[aptr];\n\t"
          "ld.shared.u16 bt,[bptr];\n\t"
          "add.u32 clear,mask,0xffffffff;\n\t"
          "and.b32 clear,clear,mask;\n\t"
          "@choose mov.b32 %1,clear;\n\t"
          "@!choose mov.b32 %0,clear;\n\t"
          "add.u32 sh,at,bt;\n\t"
          "add.u32 sh,sh,0xffffb81f;\n\t"
          "shr.u32 sh,sh,10;\n\t"
          "and.b32 b8,bt,255;\n\t"
          "dp4a.s32.s32 z,at,b8,0;\n\t"
          "shr.s32 b8,z,31;\n\t"
          "shl.b32 z,z,sh;\n\t"
          "add.s32 z,z,b8;\n\t"
          "lop3.b32 z,z,clip,b8,0xb8;\n\t"
          "sub.s32 z,z,b8;\n\t"
          "@choose add.s32 %3,%3,z;\n\t"
          "@!choose add.s32 %2,%2,z;\n\t"
          "}"
          : "+r"(m0),"+r"(m1),"+r"(r0),"+r"(r1)
          : "r"(as),"r"(bs),"r"(ax),"r"(bx),"r"(0u-q0),"r"(0u-q1)
          : "memory");
        else asm volatile(
          "{\n\t"
          ".reg .pred choose,negative;\n\t"
          ".reg .u32 mask,clip,idx,aptr,bptr,at,bt,ls0,ls1,sh,z,clear;\n\t"
          "setp.eq.u32 choose,%0,0;\n\t"
          "selp.b32 mask,%1,%0,choose;\n\t"
          "selp.b32 clip,%9,%8,choose;\n\t"
          "brev.b32 idx,mask;\n\t"
          "clz.b32 idx,idx;\n\t"
          "shl.b32 idx,idx,1;\n\t"
          "xor.b32 aptr,idx,%6;\n\t"
          "xor.b32 bptr,idx,%7;\n\t"
          "@choose or.b32 bptr,bptr,64;\n\t"
          "add.u32 aptr,aptr,%4;\n\t"
          "add.u32 bptr,bptr,%5;\n\t"
          "ld.shared.u16 at,[aptr];\n\t"
          "ld.shared.u16 bt,[bptr];\n\t"
          "add.u32 clear,mask,0xffffffff;\n\t"
          "and.b32 clear,clear,mask;\n\t"
          "@choose mov.b32 %1,clear;\n\t"
          "@!choose mov.b32 %0,clear;\n\t"
          "add.u32 sh,at,bt;\n\t"
          "add.u32 sh,sh,0xffffb800;\n\t"
          "shr.u32 sh,sh,10;\n\t"
          "and.b32 ls0,at,15;\n\t"
          "and.b32 ls1,bt,15;\n\t"
          "mul.lo.u32 z,ls0,ls1;\n\t"
          "shl.b32 z,z,sh;\n\t"
          "and.b32 z,z,clip;\n\t"
          "xor.b32 ls0,at,bt;\n\t"
          "and.b32 ls0,ls0,16;\n\t"
          "setp.ne.u32 negative,ls0,0;\n\t"
          "@negative neg.s32 z,z;\n\t"
          "@choose add.s32 %3,%3,z;\n\t"
          "@!choose add.s32 %2,%2,z;\n\t"
          "}"
          : "+r"(m0),"+r"(m1),"+r"(r0),"+r"(r1)
          : "r"(as),"r"(bs),"r"(ax),"r"(bx),"r"(l0),"r"(l1)
          : "memory");
    }
#else
    while(m0|m1){
        const bool second=v79::right(m0);
        const uint32_t selected=second?m1:m0;
        // Integer residues sum exactly inside this single K32; carry and
        // Fold still consume the original sequence of K32 windows.
        unsigned idx=0;
        if constexpr(DESCENDING)while(!(selected&(0x80000000u>>idx)))++idx;
        const unsigned k=DESCENDING?31u-idx:unsigned(first32(selected));
        // b points to the start of the even column, next row is exactly 64B
        // and same row swizzle: avoid divergent tag load instruction sites.
        const uint32_t kd=k^bi;
        const int32_t r=SIGNED_TAGS?v80::residue(a[k^ai],b[unsigned(second)][kd],second?l1:l0)
            :v73::residue(a[k^ai],b[unsigned(second)][kd],second?l1:l0);
        const uint32_t rem=DESCENDING?(selected&(0x7fffffffu>>idx)):v79::step(selected);
        if(second){m1=rem;r1+=r;}
        else {m0=rem;r0+=r;}
    }
#endif
    if(x0)p0=v71_finish_split<15>(lo0,hi0,r0,h0,v71_aligned_magnitude(c0,h0),c0.neg);
    if(x1)p1=v71_finish_split<15>(lo1,hi1,r1,h1,v71_aligned_magnitude(c1,h1),c1.neg);
}
