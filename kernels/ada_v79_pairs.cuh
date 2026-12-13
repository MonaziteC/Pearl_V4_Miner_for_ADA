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
#ifdef __CUDA_ARCH__
__device__ __forceinline__ uint32_t a2_pending(const ExpPlanes& ap,const ExpPlanes& bp,int h) {
    uint32_t lt;
        const unsigned n=37u-unsigned(max(h,7));
        const uint32_t packed=v72_spread5(n);
        const uint32_t z0=v72_flag_byte<0>(packed),z1=v72_flag_byte<1>(packed);
        const uint32_t z2=v72_flag_byte<2>(packed),z3=v72_flag_byte<3>(packed);
        const uint32_t z4=uint32_t((h-22)>>31);
        const uint32_t c0=maj32(ap.b[0],bp.b[0],z0), c1=maj32(ap.b[1],bp.b[1],z1);
        const uint32_t c2=maj32(ap.b[2],bp.b[2],z2), c3=maj32(ap.b[3],bp.b[3],z3);
        const uint32_t s1=xor32(ap.b[1],bp.b[1],z1), s2=xor32(ap.b[2],bp.b[2],z2);
        const uint32_t s3=xor32(ap.b[3],bp.b[3],z3);
        // No second carry from bit0: the carry-save row starts at bit1.
        const uint32_t c=(c0&s1);
        lt=~maj32(z4,c3,maj32(s3,c2,maj32(s2,c1,c)));
    return lt&v73_nonzero(ap)&v73_nonzero(bp);
}
#endif
template<bool SIGNED_TAGS=false,bool DESCENDING=false,bool A3_CORE=false> HD inline void v79_replay_pair(const uint16_t* a,const uint16_t (*b)[32],
    unsigned ai,unsigned bi,const ExpPlanes& ap,const ExpPlanes& bp0,const ExpPlanes& bp1,
    uint32_t x0,uint32_t x1,uint32_t& p0,uint32_t& p1,
    int32_t lo0,int32_t hi0,int32_t lo1,int32_t hi1) {
    static_assert(!DESCENDING||SIGNED_TAGS,"descending replay uses signed tags");
#ifdef ADA_A3_RTZ_LOWACC
    constexpr bool lowacc=A3_CORE;
#else
    constexpr bool lowacc=false;
#endif
    // The optional V82 exact path removes both redundant zero-anchor
    // guards: x=0 implies the overlap of active input positions is empty.
    // All radix products are zero. Finishing at max(carry_exp,-14)
    // preserves the old carry bitwise; lifted 2^-39 units are finer than
    // the exact 2^-18 FP8 grid, otherwise native FP32's 24 bits fit.
    const auto c0=v71_normal_or_zero(p0),c1=v71_normal_or_zero(p1);
    const int e0=int(x0)-14,e1=int(x1)-14;
    const int h0=e0>=c0.exp?e0:c0.exp,h1=e1>=c1.exp?e1:c1.exp;
    uint32_t m0,m1;
#ifdef __CUDA_ARCH__
    if constexpr(lowacc){
        m0=a2_pending(ap,bp0,h0);
        m1=a2_pending(ap,bp1,h1);
    }else
#endif
    {
        m0=(lowacc||x0)?v79_sparse_for(ap,bp0,h0):0u;
        m1=(lowacc||x1)?v79_sparse_for(ap,bp1,h1):0u;
    }
    const uint32_t q0=1u<<unsigned(h0>7?h0-7:0),q1=1u<<unsigned(h1>7?h1-7:0);
    const uint32_t l0=q0-1u,l1=q1-1u;
    // Use the two existing low words as the running correction state.
    // PTX add/sub is modular 2^32, so (low - terms) produces the same
    // bits as low - sum(terms). No extra r0/r1 are live across the loop.
    int32_t r0=lowacc?lo0:0,r1=lowacc?lo1:0;
#ifdef __CUDA_ARCH__
    const uint32_t as=uint32_t(__cvta_generic_to_shared(a));
    const uint32_t bs=uint32_t(__cvta_generic_to_shared(b));
    const uint32_t ax=ai<<1,bx=bi<<1;
    // V81 tags are 128B aligned. The paired B column starts at an even
    // row, so bit 6 selects the right physical row without carrying.
    // Fold row/address bits before traversing the descending pending mask.
    const uint32_t da=as|((31u^ai)<<1);
    const uint32_t db0=bs|((31u^bi)<<1);
#if defined(ADA_A3_REPLAY_ALU)
    uint32_t rc0=0,rc1=0;
    if constexpr(DESCENDING&&lowacc) {
        // A side with h<=7 has a zero pending mask; its clip is never selected.
        asm("bmsk.clamp.b32 %0,%1,32;" : "=r"(rc0) : "r"(uint32_t(h0-7)));
        asm("bmsk.clamp.b32 %0,%1,32;" : "=r"(rc1) : "r"(uint32_t(h1-7)));
    }
#endif
    while(m0|m1){
        // Mask scheduling is per lane. Exactly two LDS.U16 issue sites in
        // this unified loop even when different lanes choose different B rows.
        // Move the common tag exponent bias before its shift:
        // ((a+b)>>10)-18 == (a+b-18432)>>10 for nonzero V73 tags.
        #if defined(ADA_A3_REPLAY_ALU)
        if constexpr(DESCENDING&&lowacc)asm volatile(
          "{\n\t"
          ".reg .pred choose,neg,extend;\n\t"
          ".reg .u32 mask,clip,idx,aptr,bptr,at,bt,b8,sh,z,clear,ab,bb;\n\t"
          "setp.eq.u32 choose,%0,0;\n\t"
          "selp.b32 mask,%1,%0,choose;\n\t"
          "selp.b32 clip,%7,%6,choose;\n\t"
          "bfind.u32 idx,mask;\n\t"
          "bmsk.clamp.b32 clear,0,idx;\n\t"
          "shl.b32 idx,idx,1;\n\t"
          "xor.b32 ab,%4,62;\n\t"
          "xor.b32 aptr,idx,ab;\n\t"
          "selp.b32 bptr,64,0,choose;\n\t"
          "xor.b32 bb,%5,62;\n\t"
          "lop3.b32 bptr,bptr,idx,bb,0x96;\n\t"
          "ld.shared.u16 at,[aptr];\n\t"
          "ld.shared.u16 bt,[bptr];\n\t"
          "@choose and.b32 %1,%1,clear;\n\t"
          "@!choose and.b32 %0,%0,clear;\n\t"
          "add.u32 sh,at,bt;\n\t"
          "add.u32 sh,sh,0xffffb81f;\n\t"
          "shr.u32 sh,sh,10;\n\t"
          "and.b32 b8,bt,255;\n\t"
          "dp4a.s32.s32 z,at,b8,0;\n\t"
          "setp.lt.s32 neg,z,0;\n\t"
          "shl.b32 z,z,sh;\n\t"
          "lop3.and.b32 z|extend,z,clip,0,0x30,neg;\n\t"
          "@extend or.b32 z,z,clip;\n\t"
          "@choose sub.s32 %3,%3,z;\n\t"
          "@!choose sub.s32 %2,%2,z;\n\t"
          "}"
          : "+r"(m0),"+r"(m1),"+r"(r0),"+r"(r1)
          : "r"(da),"r"(db0),"r"(rc0),"r"(rc1)
          : "memory");
        #else
        if constexpr(DESCENDING&&lowacc)asm volatile(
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
          "@choose sub.s32 %3,%3,z;\n\t"
          "@!choose sub.s32 %2,%2,z;\n\t"
          "}"
          : "+r"(m0),"+r"(m1),"+r"(r0),"+r"(r1)
          : "r"(da),"r"(db0),"r"(0u-q0),"r"(0u-q1)
          : "memory");
        #endif
        else if constexpr(DESCENDING)asm volatile(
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
        if(second){m1=rem;if constexpr(lowacc)r1=int32_t(uint32_t(r1)-uint32_t(r));else r1+=r;}
        else {m0=rem;if constexpr(lowacc)r0=int32_t(uint32_t(r0)-uint32_t(r));else r0+=r;}
    }
#endif
    if(lowacc||x0)p0=v71_finish_split<15>(lowacc?r0:lo0,hi0,lowacc?0:r0,h0,v71_aligned_magnitude(c0,h0),c0.neg);
    if(lowacc||x1)p1=v71_finish_split<15>(lowacc?r1:lo1,hi1,lowacc?0:r1,h1,v71_aligned_magnitude(c1,h1),c1.neg);
}

#ifdef __CUDA_ARCH__
__device__ __forceinline__ void a2_tri_pending_pair(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t& mask0, uint32_t& mask1) {
    // P is the official prefix divided by 64, zero or [2^-24,2^24) in
    // magnitude. The anchor contributes at most d=9; threshold decisions
    // d>=12,14,17 depend solely on |P|>=2^13,15,18. These FP32 cuts have
    // zero low words, so comparisons on each upper 16-bit half are exact.
    // Their absolute codes are zero or 0x3380..0x4b7f, finite normals
    // interpreted as f16. No FP32->FP16 conversion, no prefix rounding.
    //
    // S1 planes: N (v=3..7), D' (3..13), Y (T or C), sign.
    // For each column h = D'A & D'B; narrow to CxC below 14,
    // then clear below 12. At d>=17 OR must keep h, even when
    // neither N is set. Return M before peeling and restoring T.
    // B5: use short per-lane PTX edges, as in the 709 classifier.
    // Both last alternatives read the same h; neither consumes the other.
    asm volatile(
        "{\n\t"
        ".reg .b32 mag, cut, m0, m1;\n\t"
        ".reg .pred c0,c1,d0,d1,e0,e1;\n\t"
        "abs.f16x2 mag,%2;\n\t"
        "mov.b32 cut,0x47004700; setp.ge.f16x2 d0|d1,mag,cut;\n\t"
        "and.b32 m0,%4,%7;\n\t"
        "and.b32 m1,%4,%10;\n\t"
        "@d0 bra B5D0;\n\t"
        "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
        "B5D0: @d1 bra B5D1;\n\t"
        "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
        "B5D1: \n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
        "@e0 bra B5H0;\n\t"
        "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
        "bra B5N0;\n\t"
        "B5H0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
        "B5N0: @e1 bra B5H1;\n\t"
        "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
        "bra B5N1;\n\t"
        "B5H1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
        "B5N1: \n\t"
        "mov.b32 %0,m0;\n\t"
        "mov.b32 %1,m1;\n\t"
        "}"
        : "=r"(mask0),"=r"(mask1)
        : "r"(pair),
          "r"(a.b[0]),"r"(a.b[1]),"r"(a.b[2]),
          "r"(b0.b[0]),"r"(b0.b[1]),"r"(b0.b[2]),
          "r"(b1.b[0]),"r"(b1.b[1]),"r"(b1.b[2]));
}

template<bool RawM=false>
__device__ __forceinline__ uint32_t a2_s1_peel(uint32_t m,uint32_t tiny,
    uint32_t sa,uint32_t sb,uint32_t clip,int32_t& low) {
    // Unsigned wrap also covers M=0 and bit 31. All tiny bits are
    // restored, even if the picked bit was a tiny x N at d>=17.
    // TN: the two's complement t=-M isolates the chosen bit via
    // M & t, and clears that very bit via M & ~t. Both consumers
    // use one unsigned subtraction, including M=0 and M=0x80000000.
    uint32_t out,neg;
    asm("{ .reg .u32 t,s,n;\n\t"
        "sub.u32 t,0,%2;\n\t"
        "lop3.b32 s,t,%4,%5,0x60;\n\t" // t & (sa ^ sb)
        "and.b32 n,s,%2;\n\t"
        "lop3.b32 %0,%3,t,%2,0xf2;\n\t" // tiny | (M & ~t)
        "mov.b32 %1,n; }"
        : "=r"(out),"=r"(neg) : "r"(m),"r"(tiny),"r"(sa),"r"(sb));
    // A negative omitted product is short by its discarded residue.
    // Bias before the original integer replay, not after FP32 conversion.
    // |low| <= 64*32*127^2 + 32*(60*229376) + (2^22-1) < 2^29 (also D2R).
    if constexpr(RawM){
        // D2R j2 only: M is the signed W dot. Select the bias before
        // multiplying by -64. A picked sign may be bit 31 or zero.
        asm volatile("{ .reg .pred p; .reg .b32 b;\n\t"
            "setp.ne.u32 p,%1,0;\n\t"
            "selp.b32 b,%2,0,p;\n\t"
            "mad.lo.s32 %0,%0,-64,b; }"
            : "+r"(low) : "r"(neg),"r"(clip));
    }else{
        if(neg!=0u) low+=int32_t(clip);
    }
    return out;
}
#endif
#ifdef __CUDA_ARCH__
template<long long HighScale=3932160ll>
__device__ __forceinline__ uint32_t a2_tri_end(int32_t low,int32_t high,int32_t neg_j,uint32_t clip) {
    // NR: one signed factor doubles as the low-word alignment mask.
    // nrc = -2^(d+8), in [-2^30,-256]. The signed wide product
    // (-j)*(-rc) restores exactly j*rc, not a zero-extended u32.
    int32_t nrc;
    asm volatile("mad.lo.s32 %0,%1,-256,-256;" : "=r"(nrc) : "r"(int32_t(clip)));
    static_assert(HighScale==3932160ll || HighScale==3948544ll);
    const long long q=HighScale*high+256ll*low+(long long)neg_j*nrc;
    // At this K32 the complete integer Q is a multiple of rc.
    // Here q-Q is 256*r or 256*(clip-r), with 0<=r<=clip, or
    // zero / 256*clip if no term was removed. Thus Q<=q<Q+rc
    // and |q| <= 256*4096*229376^2 + 2^30 < 2^56. rc divides
    // 2^32, so even for negative Q the high word cannot change.
    // Restore Q before both exact I2Fs and the original FFMA.RZ.
    const int32_t u=int32_t(q>>32);
    const uint32_t v=uint32_t(q)&uint32_t(nrc);
    return __float_as_uint(__fmaf_rz(__uint2float_rn(v),0x1p-32f,__int2float_rn(u)));

}
#endif
#ifdef __CUDACC__
template<long long HighScale=3932160ll>
__device__ __forceinline__ void a2_tri(bool raw,bool early_hi,uint32_t da,uint32_t db,uint32_t oa,uint32_t ob,
    const ExpPlanes& ap,const ExpPlanes& bp0,const ExpPlanes& bp1,
    uint32_t x0,uint32_t x1,uint32_t& p0,uint32_t& p1,
    int32_t lo0,int32_t hi0,int32_t lo1,int32_t hi1) {
#ifdef __CUDA_ARCH__
    // The positive anchor exponent is 128+max(0,beta-19).
    // abs(prev/64) has exponent 121+floor(log2(abs(prev))) for a
    // nonzero official prefix prev. MAX yields E=128+d; BMSK.WRAP
    // takes E mod 32=d in [0,22] directly, including the zero-width case.
    // The full HMMA results are nonnegative. PRMT selects byte 3 and
    // byte 7 into the upper byte of each half; their sign extensions
    // supply two zero bytes. Shifting right by 3 cannot leak across
    // halves. Bits 26..30 supply the exact original anchor exponent.
    // Finite positive upper words sort as f16 in the same order as
    // unsigned codes. The lower e0 only needs 9 low bits: its bit 8
    // before adding 104 is the cleared sign of the lower half.
    // All higher bits vanish under <<23 or the BMSK.WRAP width mask.
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;":"=r"(pair):"r"(p0),"r"(p1));
    uint32_t e0,e1;
    if(raw){
        uint32_t tops,mx;
        asm("prmt.b32 %0,%1,%2,0x7f3b;":"=r"(tops):"r"(x0),"r"(x1));
        const uint32_t cut=(tops>>3)+0x40004000u;
        asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}"
            :"=r"(mx):"r"(pair),"r"(cut));
        if(early_hi){
            // ZH, j=0 q=2 only: finish both H4 high words before replay.
            // SHF.R inserts hi0/hi1 from bit 25/9 respectively. BMSK.WRAP
            // reads only bits 0..4; (e+104u)<<23 uses only bits 0..8.
            // The upper source never participates in a comparison or address.
            asm volatile("shf.r.clamp.b32 %0,%1,%2,7;"
                : "=r"(e0) : "r"(mx),"r"(uint32_t(hi0)));
            asm volatile("shf.r.clamp.b32 %0,%1,%2,23;"
                : "=r"(e1) : "r"(mx),"r"(uint32_t(hi1)));
        } else {
            e0=mx>>7;
            e1=mx>>23;
        }
    } else {
        e0=__float_as_uint(fmaxf(fabsf(__uint_as_float(p0)),__uint_as_float(x0)))>>23;
        e1=__float_as_uint(fmaxf(fabsf(__uint_as_float(p1)),__uint_as_float(x1)))>>23;
    }
    // S1-C2: keep only the converted prefix and clip per column across
    // replay. Compared to (E-152u)<<23, (E+104u)<<23 differs by
    // 0x80000000 modulo 2^32. Subtraction thus flips only the sign
    // of the adjusted FP32 operand. Its magnitude is below 2^26,
    // so signed truncation gives -j, including zero for either input zero.
    uint32_t clip0,clip1;
    int32_t pre0,pre1;
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0-((e0+104u)<<23))));
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1-((e1+104u)<<23))));
    uint32_t m0,m1;
    a2_tri_pending_pair(ap,bp0,bp1,pair,m0,m1);
    // T = Y & ~D'. Non-tiny bits already contain the full product
    // in the three projections. Peel one per column where possible;
    // the original replay still handles all remaining bits, including T.
    const uint32_t ta=ap.b[2]&~ap.b[1];
    constexpr bool raw_m=(HighScale==3948544ll);
    m0=a2_s1_peel<raw_m>(m0,ta|(bp0.b[2]&~bp0.b[1]),ap.b[3],bp0.b[3],clip0,lo0);
    m1=a2_s1_peel<raw_m>(m1,ta|(bp1.b[2]&~bp1.b[1]),ap.b[3],bp1.b[3],clip1,lo1);
    // Each tag uses 512 + 1024*s plus a payload <=252. Two payloads
    // add without a carry. For zero tags m' is zero; the PTX shift is
    // defined even when the unsigned exponent subtraction wraps.
    // Tiny operands have zero projection, so add the exact clipped product;
    // all other operands only need the (negative) discarded residue.
    // The most significant bit of m0|m1 occurs in max(m0,m1).
    // Each column still clears its own top set bit in descending order.
    while(m0|m1){
        asm volatile(
          "{\n\t"
          ".reg .pred choose,neg,tiny;\n\t"
          ".reg .u32 clip,idx,aptr,bptr,at,bt,sh,z,clear,tmp,aa,bb,p,q,sgn,rr;\n\t"
          "setp.gt.u32 choose,%1,%0;\n\t"
          "selp.b32 clip,%7,%6,choose;\n\t"
          "bfind.u32 idx,%8;\n\t"
          "bmsk.clamp.b32 clear,0,idx;\n\t"
          "mad.lo.u32 aptr,idx,2,%4;\n\t"
          "mad.lo.u32 bptr,idx,2,%5;\n\t"
          "@choose add.u32 bptr,bptr,1040;\n\t"
          "add.u32 aptr,aptr,%9;ld.shared.u16 at,[aptr];\n\t"
          "add.u32 bptr,bptr,%10;ld.shared.u16 bt,[bptr];\n\t"
          "@choose and.b32 %1,%1,clear;\n\t"
          "@!choose and.b32 %0,%0,clear;\n\t"

          "add.u32 sh,at,bt;\n\t"
          "add.u32 sh,sh,-1024;\n\t"
          "shr.u32 sh,sh,10;\n\t"
          "setp.eq.s32 neg,0,0; lop3.and.b32 _|neg,at,bt,64,0x28,neg;\n\t"
          "and.b32 aa,at,63;\n\t"
          "and.b32 bb,bt,63;\n\t"
          "mul.lo.s32 p,aa,bb;\n\t"
          "setp.eq.s32 tiny,0,0; lop3.and.b32 _|tiny,at,bt,128,0xa8,tiny;\n\t"
          "shl.b32 p,p,sh;\n\t"
          "lop3.b32 z,p,clip,0,0x30;\n\t"
          "@!tiny sub.u32 z,z,p;\n\t"
          "@neg neg.s32 z,z;\n\t"
          "@choose add.u32 %3,%3,z;\n\t"
          "@!choose add.u32 %2,%2,z;\n\t"
          "}"
          : "+r"(m0),"+r"(m1),"+r"(lo0),"+r"(lo1)
          : "r"(da),"r"(db),"r"(clip0),"r"(clip1),"r"(m0|m1),"r"(oa),"r"(ob)
          : "memory");
    }
    p0=a2_tri_end<HighScale>(lo0,hi0,pre0,clip0);
    p1=a2_tri_end<HighScale>(lo1,hi1,pre1,clip1);
#endif
}
#endif
