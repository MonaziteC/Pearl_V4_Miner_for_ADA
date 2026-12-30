// SPDX-License-Identifier: ISC
// Included inside namespace v122::r256 after Astra-R256.cuh.
// Astra-ZR v1 (ZeroReplay):
//   - ZR_FAST  (QUAD=0, Z9=0): Per-j single-VOTE d>=14 + hoisted-address fast d14_onehot_u_fast (-4 insts/iter)
//   - ZR_QUAD4 (QUAD=1, Z9=0): 4-acc coalesced Quad4 warp replay (-17.7% warp iters, -25.2% divergence, ~2.5 KiB smaller loop)
//                              + per-j single-VOTE d>=14 + hoisted SMEM pointers
//   - ZR_Z9    (QUAD=1, Z9=1): Asymmetric zero-10x10 Z9 bitplanes (b0=4..9, b1=10, dp=11) + Quad4 + single-VOTE d>=14
#pragma once

__host__ __device__ __forceinline__ void z9_planes(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t& n, uint32_t& z10, uint32_t& z11) {
    n   = (c & ~d) | (d & ~(b | c));   // z in 4..9
    z10 = d & ~c & b & ~a;             // z == 10 (exact, zero 10x10 false positive!)
    z11 = d & ~c & b & a;              // z == 11 (exact, cold d>=14)
}

// Hoisted-pointer SMEM one-hot pair replay (-4 loop-invariant adds/iter vs d14_onehot_u).
__device__ __forceinline__ void d14_onehot_u_fast(
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t sx0, uint32_t sx1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, uint32_t& lo0, uint32_t& lo1) {
    const uint32_t a_base = da + oa;
    const uint32_t b_base = db + ob;
    uint32_t u = m0 | m1;
    do {
        asm volatile(
            "{\n\t"
            ".reg .pred choose,tiny,neg;\n\t"
            ".reg .u32 clip,idx,bit,aptr,bptr,xa,xb,ea,eb,ma,mb,sh,p,z,tm,sb;\n\t"
            "setp.gt.u32 choose,%1,%0;\n\t"
            "selp.b32 clip,%13,%12,choose;\n\t"
            "bfind.u32 idx,%4;\n\t"
            "bmsk.clamp.b32 bit,idx,1;\n\t"
            "add.u32 aptr,%5,idx;\n\t"
            "add.u32 bptr,%6,idx;\n\t"
            "@choose add.u32 bptr,bptr,1040;\n\t"
            "ld.shared.u8 xa,[aptr+32];\n\t"
            "ld.shared.u8 xb,[bptr+32];\n\t"
            "@choose xor.b32 %1,%1,bit;\n\t"
            "@!choose xor.b32 %0,%0,bit;\n\t"
            "shr.u32 ea,xa,4;\n\t"
            "shr.u32 eb,xb,4;\n\t"
            "add.u32 sh,ea,eb;\n\t"
            "and.b32 ma,xa,15;\n\t"
            "and.b32 mb,xb,15;\n\t"
            "mul.lo.u32 p,ma,mb;\n\t"
            "shl.b32 p,p,sh;\n\t"
            "selp.b32 tm,%9,%8,choose;\n\t"
            "lop3.b32 tm,tm,%7,bit,0xa8;\n\t"
            "setp.ne.u32 tiny,tm,0;\n\t"
            "selp.b32 sb,%11,%10,choose;\n\t"
            "and.b32 sb,sb,bit;\n\t"
            "setp.ne.u32 neg,sb,0;\n\t"
            "lop3.b32 z,p,clip,0,0x30;\n\t"
            "@!tiny sub.u32 z,z,p;\n\t"
            "@neg neg.s32 z,z;\n\t"
            "@choose add.u32 %3,%3,z;\n\t"
            "@!choose add.u32 %2,%2,z;\n\t"
            "or.b32 %4,%0,%1;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1), "+r"(u)
            : "r"(a_base), "r"(b_base),
              "r"(ta), "r"(tb0), "r"(tb1),
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1)
            : "memory");
    } while (u != 0u);
}

// Coalesced 4-Acc Quad Warp Replay (r=0 and r=1 merged into 1 loop per j-slice).
// Cuts warp replay iterations -17.7%, divergence entries -25.2%, and eliminates 4 inline loop copies (~2.5 KiB).
__device__ __forceinline__ void d14_onehot_q4(
    uint32_t da_base, uint32_t db_base,
    uint32_t ta0, uint32_t ta1, uint32_t tb0, uint32_t tb1,
    uint32_t sx00, uint32_t sx01, uint32_t sx10, uint32_t sx11,
    uint32_t clip00, uint32_t clip01, uint32_t clip10, uint32_t clip11,
    uint32_t& r00, uint32_t& r01, uint32_t& r10, uint32_t& r11,
    uint32_t& lo00, uint32_t& lo01, uint32_t& lo10, uint32_t& lo11) {
    uint32_t u0 = r00 | r01;
    uint32_t u1 = r10 | r11;
    uint32_t u  = u0 | u1;
    do {
        asm volatile(
            "{\n\t"
            ".reg .pred cr, cc, tiny, neg, p00, p01, p10, p11;\n\t"
            ".reg .u32 rm0, rm1, c0, c1, clip, s0, s1, sb, ta, tb, tm;\n\t"
            ".reg .u32 idx, bit, aptr, bptr, xa, xb, ea, eb, ma, mb, sh, p, z;\n\t"
            "setp.gt.u32 cr, %10, %9;\n\t"
            "selp.b32 rm0, %2, %0, cr;\n\t"
            "selp.b32 rm1, %3, %1, cr;\n\t"
            "setp.gt.u32 cc, rm1, rm0;\n\t"
            "bfind.u32 idx, %8;\n\t"
            "bmsk.clamp.b32 bit, idx, 1;\n\t"
            "add.u32 aptr, %11, idx;\n\t"
            "@cr add.u32 aptr, aptr, 128;\n\t"
            "add.u32 bptr, %12, idx;\n\t"
            "@cc add.u32 bptr, bptr, 1040;\n\t"
            "ld.shared.u8 xa, [aptr+32];\n\t"
            "ld.shared.u8 xb, [bptr+32];\n\t"
            "and.pred p11, cr, cc;\n\t"
            "and.pred p10, cr, !cc;\n\t"
            "and.pred p01, !cr, cc;\n\t"
            "and.pred p00, !cr, !cc;\n\t"
            "@p00 xor.b32 %0, %0, bit;\n\t"
            "@p01 xor.b32 %1, %1, bit;\n\t"
            "@p10 xor.b32 %2, %2, bit;\n\t"
            "@p11 xor.b32 %3, %3, bit;\n\t"
            "shr.u32 ea, xa, 4;\n\t"
            "shr.u32 eb, xb, 4;\n\t"
            "add.u32 sh, ea, eb;\n\t"
            "and.b32 ma, xa, 15;\n\t"
            "and.b32 mb, xb, 15;\n\t"
            "mul.lo.u32 p, ma, mb;\n\t"
            "shl.b32 p, p, sh;\n\t"
            "selp.b32 ta, %14, %13, cr;\n\t"
            "selp.b32 tb, %16, %15, cc;\n\t"
            "lop3.b32 tm, ta, tb, bit, 0xa8;\n\t"
            "setp.ne.u32 tiny, tm, 0;\n\t"
            "selp.b32 s0, %19, %17, cr;\n\t"
            "selp.b32 s1, %20, %18, cr;\n\t"
            "selp.b32 sb, s1, s0, cc;\n\t"
            "and.b32 sb, sb, bit;\n\t"
            "setp.ne.u32 neg, sb, 0;\n\t"
            "selp.b32 c0, %23, %21, cr;\n\t"
            "selp.b32 c1, %24, %22, cr;\n\t"
            "selp.b32 clip, c1, c0, cc;\n\t"
            "lop3.b32 z, p, clip, 0, 0x30;\n\t"
            "@!tiny sub.u32 z, z, p;\n\t"
            "@neg neg.s32 z, z;\n\t"
            "@p00 add.u32 %4, %4, z;\n\t"
            "@p01 add.u32 %5, %5, z;\n\t"
            "@p10 add.u32 %6, %6, z;\n\t"
            "@p11 add.u32 %7, %7, z;\n\t"
            "or.b32 %9, %0, %1;\n\t"
            "or.b32 %10, %2, %3;\n\t"
            "or.b32 %8, %9, %10;\n\t"
            "}"
            : "+r"(r00), "+r"(r01), "+r"(r10), "+r"(r11),
              "+r"(lo00), "+r"(lo01), "+r"(lo10), "+r"(lo11),
              "+r"(u), "+r"(u0), "+r"(u1)
            : "r"(da_base), "r"(db_base),
              "r"(ta0), "r"(ta1), "r"(tb0), "r"(tb1),
              "r"(sx00), "r"(sx01), "r"(sx10), "r"(sx11),
              "r"(clip00), "r"(clip01), "r"(clip10), "r"(clip11)
            : "memory");
    } while (u != 0u);
}

// Per-j Single-VOTE d>=14 mask builder for all 4 accumulators (r=0,1 x c=0,1).
// Halves VOTE.ANY (8->4), HSETP2(>=7) (8->4), PLOP3 (8->4), cold dp blocks (8->4), and shares bdp0/bdp1 loads!
// Z9_MODE=0: N9F planes (b0=4..9, b1=4,10, dp=4,5,10,11).
// Z9_MODE=1: Asymmetric Z9 planes (b0=4..9, b1=10, dp=11) — zero 10x10 / 11x11 false positives!
template<int Z9_MODE>
__device__ __forceinline__ void pending_quad_r256(
    const ExpPlanes& a0, const ExpPlanes& a1,
    const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair0, uint32_t pair1,
    uint32_t da_dp0, uint32_t da_dp1, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& m00, uint32_t& m01, uint32_t& m10, uint32_t& m11,
    uint32_t& d15_bad) {
    if constexpr (Z9_MODE == 0) {
        asm("{\n\t"
            ".reg .b32 mag0, mag1, mxj, cut, q00, q01, q10, q11;\n\t"
            ".reg .b32 adp0, adp1, bdp0, bdp1, t00, t01, t10, t11, r00, r01, r10, r11;\n\t"
            ".reg .pred c00, c01, c10, c11, dj0, dj1, pdj, pd_any;\n\t"
            ".reg .pred d00, d01, d10, d11, e0, e1, e_any;\n\t"
            "abs.f16x2 mag0, %5;\n\t"
            "abs.f16x2 mag1, %6;\n\t"
            "max.f16x2 mxj, mag0, mag1;\n\t"
            "mov.b32 cut, 0x47004700; setp.ge.f16x2 dj0|dj1, mxj, cut;\n\t"
            "or.pred pdj, dj0, dj1;\n\t"
            "vote.sync.any.pred pd_any, pdj, 0xffffffff;\n\t"
            "mov.b32 cut, 0x46804680;\n\t"
            "setp.ge.f16x2 c00|c01, mag0, cut;\n\t"
            "setp.ge.f16x2 c10|c11, mag1, cut;\n\t"
            "and.b32 q00, %7, %11;\n\t"
            "and.b32 q01, %7, %13;\n\t"
            "and.b32 q10, %9, %11;\n\t"
            "and.b32 q11, %9, %13;\n\t"
            "@c00 lop3.b32 q00, %8,  %12, q00, 0xea;\n\t"
            "@c01 lop3.b32 q01, %8,  %14, q01, 0xea;\n\t"
            "@c10 lop3.b32 q10, %10, %12, q10, 0xea;\n\t"
            "@c11 lop3.b32 q11, %10, %14, q11, 0xea;\n\t"
            "@!pd_any bra ZRQ_N9_DONE;\n\t"
            "ld.shared.u32 adp0, [%15];\n\t"
            "ld.shared.u32 adp1, [%16];\n\t"
            "ld.shared.u32 bdp0, [%17];\n\t"
            "ld.shared.u32 bdp1, [%18];\n\t"
            "mov.b32 cut, 0x47804780; setp.ge.f16x2 e0|e1, mxj, cut;\n\t"
            "or.pred e_any, e0, e1;\n\t"
            "@e_any or.b32 %4, %4, 1;\n\t"
            "mov.b32 cut, 0x47004700;\n\t"
            "setp.ge.f16x2 d00|d01, mag0, cut;\n\t"
            "setp.ge.f16x2 d10|d11, mag1, cut;\n\t"
            "and.b32 t00, adp0, bdp0; lop3.b32 r00, %7, %11, t00, 0xe8; @d00 mov.b32 q00, r00;\n\t"
            "and.b32 t01, adp0, bdp1; lop3.b32 r01, %7, %13, t01, 0xe8; @d01 mov.b32 q01, r01;\n\t"
            "and.b32 t10, adp1, bdp0; lop3.b32 r10, %9, %11, t10, 0xe8; @d10 mov.b32 q10, r10;\n\t"
            "and.b32 t11, adp1, bdp1; lop3.b32 r11, %9, %13, t11, 0xe8; @d11 mov.b32 q11, r11;\n\t"
            "ZRQ_N9_DONE:\n\t"
            "mov.b32 %0, q00; mov.b32 %1, q01; mov.b32 %2, q10; mov.b32 %3, q11;\n\t"
            "}"
            : "=r"(m00), "=r"(m01), "=r"(m10), "=r"(m11), "+r"(d15_bad)
            : "r"(pair0), "r"(pair1),
              "r"(a0.b[0]), "r"(a0.b[1]), "r"(a1.b[0]), "r"(a1.b[1]),
              "r"(b0.b[0]), "r"(b0.b[1]), "r"(b1.b[0]), "r"(b1.b[1]),
              "r"(da_dp0), "r"(da_dp1), "r"(db_dp0), "r"(db_dp1)
            : "memory");
    } else {
        asm("{\n\t"
            ".reg .b32 mag0, mag1, mxj, cut, q00, q01, q10, q11;\n\t"
            ".reg .b32 adp0, adp1, bdp0, bdp1;\n\t"
            ".reg .pred c00, c01, c10, c11, dj0, dj1, pdj, pd_any;\n\t"
            ".reg .pred d00, d01, d10, d11, e0, e1, e_any;\n\t"
            "abs.f16x2 mag0, %5;\n\t"
            "abs.f16x2 mag1, %6;\n\t"
            "max.f16x2 mxj, mag0, mag1;\n\t"
            "mov.b32 cut, 0x47004700; setp.ge.f16x2 dj0|dj1, mxj, cut;\n\t"
            "or.pred pdj, dj0, dj1;\n\t"
            "vote.sync.any.pred pd_any, pdj, 0xffffffff;\n\t"
            "mov.b32 cut, 0x46804680;\n\t"
            "setp.ge.f16x2 c00|c01, mag0, cut;\n\t"
            "setp.ge.f16x2 c10|c11, mag1, cut;\n\t"
            "and.b32 q00, %7, %11;\n\t"
            "and.b32 q01, %7, %13;\n\t"
            "and.b32 q10, %9, %11;\n\t"
            "and.b32 q11, %9, %13;\n\t"
            "@c00 lop3.b32 q00, %7,  %12, q00, 0xea;\n\t"
            "@c00 lop3.b32 q00, %8,  %11, q00, 0xea;\n\t"
            "@c01 lop3.b32 q01, %7,  %14, q01, 0xea;\n\t"
            "@c01 lop3.b32 q01, %8,  %13, q01, 0xea;\n\t"
            "@c10 lop3.b32 q10, %9,  %12, q10, 0xea;\n\t"
            "@c10 lop3.b32 q10, %10, %11, q10, 0xea;\n\t"
            "@c11 lop3.b32 q11, %9,  %14, q11, 0xea;\n\t"
            "@c11 lop3.b32 q11, %10, %13, q11, 0xea;\n\t"
            "@!pd_any bra ZRQ_Z9_DONE;\n\t"
            "ld.shared.u32 adp0, [%15];\n\t"
            "ld.shared.u32 adp1, [%16];\n\t"
            "ld.shared.u32 bdp0, [%17];\n\t"
            "ld.shared.u32 bdp1, [%18];\n\t"
            "mov.b32 cut, 0x47804780; setp.ge.f16x2 e0|e1, mxj, cut;\n\t"
            "or.pred e_any, e0, e1;\n\t"
            "@e_any or.b32 %4, %4, 1;\n\t"
            "mov.b32 cut, 0x47004700;\n\t"
            "setp.ge.f16x2 d00|d01, mag0, cut;\n\t"
            "setp.ge.f16x2 d10|d11, mag1, cut;\n\t"
            "@d00 lop3.b32 q00, %7,   bdp0, q00, 0xea;\n\t"
            "@d00 lop3.b32 q00, adp0, %11,  q00, 0xea;\n\t"
            "@d01 lop3.b32 q01, %7,   bdp1, q01, 0xea;\n\t"
            "@d01 lop3.b32 q01, adp0, %13,  q01, 0xea;\n\t"
            "@d10 lop3.b32 q10, %9,   bdp0, q10, 0xea;\n\t"
            "@d10 lop3.b32 q10, adp1, %11,  q10, 0xea;\n\t"
            "@d11 lop3.b32 q11, %9,   bdp1, q11, 0xea;\n\t"
            "@d11 lop3.b32 q11, adp1, %13,  q11, 0xea;\n\t"
            "ZRQ_Z9_DONE:\n\t"
            "mov.b32 %0, q00; mov.b32 %1, q01; mov.b32 %2, q10; mov.b32 %3, q11;\n\t"
            "}"
            : "=r"(m00), "=r"(m01), "=r"(m10), "=r"(m11), "+r"(d15_bad)
            : "r"(pair0), "r"(pair1),
              "r"(a0.b[0]), "r"(a0.b[1]), "r"(a1.b[0]), "r"(a1.b[1]),
              "r"(b0.b[0]), "r"(b0.b[1]), "r"(b1.b[0]), "r"(b1.b[1]),
              "r"(da_dp0), "r"(da_dp1), "r"(db_dp0), "r"(db_dp1)
            : "memory");
    }
}

struct ZRQuadState {
    uint32_t lo00, lo01, lo10, lo11;
    uint32_t e00, e01, e10, e11;
};

// Prepare all 4 accumulators of a j-slice: single-VOTE d>=14, s1_peel_opt, and either
//   QUAD_MODE=0: two hoisted d14_onehot_u_fast calls
//   QUAD_MODE=1: ONE coalesced 4-acc d14_onehot_q4 call (sc/F2I deferred to tri_end -> 8 fewer live regs!)
template<int QUAD_MODE, int Z9_MODE>
__device__ __forceinline__ ZRQuadState zr_quad_pre(
    uint32_t da_p8, uint32_t db_p8, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap0, const ExpPlanes& ap1,
    const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta0, uint32_t ta1, uint32_t tb0, uint32_t tb1,
    uint32_t tops0, uint32_t tops1,
    uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11,
    uint32_t lo00, uint32_t lo01, uint32_t lo10, uint32_t lo11,
    uint32_t& d15_bad) {

    uint32_t pair0, pair1;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair0) : "r"(p00), "r"(p01));
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair1) : "r"(p10), "r"(p11));

    uint32_t mx0, mx1;
    const uint32_t cut0 = (tops0 >> 3) + 0x3b003b00u;
    const uint32_t cut1 = (tops1 >> 3) + 0x3b003b00u;
    asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx0) : "r"(pair0), "r"(cut0));
    asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx1) : "r"(pair1), "r"(cut1));
    const uint32_t e00 = mx0 >> 7, e01 = mx0 >> 23;
    const uint32_t e10 = mx1 >> 7, e11 = mx1 >> 23;

    uint32_t clip00, clip01, clip10, clip11;
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip00) : "r"(e00));
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip01) : "r"(e01));
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip10) : "r"(e10));
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip11) : "r"(e11));

    uint32_t m00, m01, m10, m11;
    pending_quad_r256<Z9_MODE>(
        ap0, ap1, bp0, bp1, pair0, pair1,
        da_dp, da_dp + 32u, db_dp0, db_dp1,
        m00, m01, m10, m11, d15_bad);

    const uint32_t sx00 = ap0.b[3] ^ bp0.b[3];
    const uint32_t sx01 = ap0.b[3] ^ bp1.b[3];
    const uint32_t sx10 = ap1.b[3] ^ bp0.b[3];
    const uint32_t sx11 = ap1.b[3] ^ bp1.b[3];

    int32_t s00 = int32_t(lo00), s01 = int32_t(lo01);
    int32_t s10 = int32_t(lo10), s11 = int32_t(lo11);
    uint32_t r00 = s1_peel_opt(m00, tb0, sx00, clip00, s00);
    uint32_t r01 = s1_peel_opt(m01, tb1, sx01, clip01, s01);
    uint32_t r10 = s1_peel_opt(m10, tb0, sx10, clip10, s10);
    uint32_t r11 = s1_peel_opt(m11, tb1, sx11, clip11, s11);
    lo00 = uint32_t(s00); lo01 = uint32_t(s01);
    lo10 = uint32_t(s10); lo11 = uint32_t(s11);

    if constexpr (QUAD_MODE == 1) {
        const uint32_t any0 = r00 | r01 | ta0;
        const uint32_t any1 = r10 | r11 | ta1;
        if (__builtin_expect((any0 | any1) != 0u, 0)) {
            uint32_t ta0_c = ta0, ta1_c = ta1;
            asm("" : "+r"(ta0_c), "+r"(ta1_c));
            r00 |= ta0_c; r01 |= ta0_c;
            r10 |= ta1_c; r11 |= ta1_c;
            d14_onehot_q4(
                da_p8, db_p8 + ob,
                ta0_c, ta1_c, tb0, tb1,
                sx00, sx01, sx10, sx11,
                clip00, clip01, clip10, clip11,
                r00, r01, r10, r11,
                lo00, lo01, lo10, lo11);
        }
    } else {
        if (__builtin_expect((r00 | r01 | ta0) != 0u, 0)) {
            uint32_t ta0_c = ta0;
            asm("" : "+r"(ta0_c));
            r00 |= ta0_c; r01 |= ta0_c;
            d14_onehot_u_fast(da_p8, db_p8, 0u, ob, ta0_c, tb0, tb1, sx00, sx01,
                              clip00, clip01, r00, r01, lo00, lo01);
        }
        if (__builtin_expect((r10 | r11 | ta1) != 0u, 0)) {
            uint32_t ta1_c = ta1;
            asm("" : "+r"(ta1_c));
            r10 |= ta1_c; r11 |= ta1_c;
            d14_onehot_u_fast(da_p8, db_p8, 128u, ob, ta1_c, tb0, tb1, sx10, sx11,
                              clip10, clip11, r10, r11, lo10, lo11);
        }
    }
    return ZRQuadState{lo00, lo01, lo10, lo11, e00, e01, e10, e11};
}

__device__ __forceinline__ uint32_t zr_tri_end_from_e(
    uint32_t lo_u, int32_t hi_b, uint32_t p_old, uint32_t e) {
    uint32_t sc;
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc) : "r"(e));
    return r256_tri_end_f2i(lo_u, hi_b, p_old, e, sc);
}

// =========================================================================
// Astra-ZR v1 2-CTA DB Scan Kernel (16 IMMA + 4 QMMA, 38,400 B SMEM, EB6)
//  - <0, 0>: ASTRA_ZR_FAST  (per-j single-VOTE d>=14 + hoisted d14_onehot_u_fast)
//  - <1, 0>: ASTRA_ZR_QUAD4 (per-j single-VOTE d>=14 + 4-acc coalesced d14_onehot_q4)
//  - <1, 1>: ASTRA_ZR_Z9    (asymmetric zero-10x10 Z9 planes + Quad4 + single-VOTE d>=14)
// =========================================================================
template<int QUAD_MODE, int Z9_MODE, bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) zr_scan_db2cta(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t smem_base = smem_addr(dyn_smem);
    const unsigned row0 = wr * 16u + g;
    const unsigned col0 = wc * 32u + 2u * t;

    const uint32_t da0_p8_base = smem_base + AUX_OFF_R256 + 16u * row0 + 1024u * (row0 & 3u);
    const uint32_t db0_p8_base = smem_base + AUX_OFF_R256 + 4160u + 16u * col0 + 1024u * (col0 & 3u);
    const uint32_t da0_s1_base = smem_base + S1_OFF_R256 + 16u * row0;
    const uint32_t db0_s1_base = smem_base + S1_OFF_R256 + 1024u + 16u * col0;
    const uint32_t da0_dp_base = smem_base + DP_OFF_R256 + 4u * row0;
    const uint32_t db0_dp_base = smem_base + DP_OFF_R256 + 256u + 4u * col0;

    const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
    const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);

    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = v100::single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
    const bool load_s1 = !(kline & 1024u);
    const unsigned r_dp = tx & 63u;
    const unsigned s1_dst = S1_OFF_R256 + side * 1024u + kline;
    const unsigned dp_dst = DP_OFF_R256 + side * 256u + 4u * r_dp;
    const unsigned dp_src_off = 8192u - 12u * r_dp;
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE_R256) + kline;

    auto issue_stage_all = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t enc_b = smem_base + stage_off;
        const uint32_t de = enc_b + xy;
        const uint32_t dt = enc_b + AUX_OFF_R256 + xy;
        cp_async16_ca(de, base);
        cp_async16_ca(de + 2080u, base + 2048u);
        cp_async16_ca(dt, base + 4096u);
        cp_async16_ca(dt + 2080u, base + 6144u);
        if (load_s1) {
            cp_async16_ca(enc_b + s1_dst, base + 8192u);
        } else {
            cp_async4_ca(enc_b + dp_dst, base + dp_src_off);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto issue_p3_a = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t de = smem_base + stage_off + xy;
        cp_async16_ca(de, base);
        cp_async16_ca(de + 2080u, base + 2048u);
    };
    auto issue_p3_b = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t enc_b = smem_base + stage_off;
        const uint32_t dt = enc_b + AUX_OFF_R256 + xy;
        cp_async16_ca(dt, base + 4096u);
        cp_async16_ca(dt + 2080u, base + 6144u);
        if (load_s1) {
            cp_async16_ca(enc_b + s1_dst, base + 8192u);
        } else {
            cp_async4_ca(enc_b + dp_dst, base + dp_src_off);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[4][4] = {};
    uint32_t bar_pin_acc = 0u;
    uint32_t d15_bad = 0u;

    int bias4[4];
    asm volatile(
        "{ .reg .u32 z0, z1, z2, z3;\n\t"
        "mov.u32 z0, %%tid.y;\n\t"
        "mov.u32 z1, %%tid.z;\n\t"
        "mov.u32 z2, %%ctaid.y;\n\t"
        "mov.u32 z3, %%ctaid.z;\n\t"
        "add.s32 %0, z0, -65536;\n\t"
        "add.s32 %1, z1, -65536;\n\t"
        "add.s32 %2, z2, -65536;\n\t"
        "add.s32 %3, z3, -65536;\n\t"
        "}"
        : "=r"(bias4[0]), "=r"(bias4[1]), "=r"(bias4[2]), "=r"(bias4[3]));

    issue_stage_all(panel_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* nbase) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_R256 : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_R256;
        const uint32_t enc_b = smem_base + cur_off;
        const uint32_t av = enc_b + qa, bv = enc_b + 4160u + qb;
        const uint32_t da_p8 = da0_p8_base + cur_off;
        const uint32_t db_p8 = db0_p8_base + cur_off;
        const uint32_t da_s1 = da0_s1_base + cur_off;
        const uint32_t db_s1 = db0_s1_base + cur_off;
        const uint32_t da_dp = da0_dp_base + cur_off;
        const uint32_t db_dp = db0_dp_base + cur_off;

        uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
        AFrag aq[2];
        int vv0[4] = {}, uu0[4] = {}, cr0[4];

        const uint32_t aux_a = enc_b + AUX_OFF_R256 + qa;
        const uint32_t aux_b_ptr = enc_b + AUX_OFF_R256 + 4160u + qb;
        const AFrag a_e5 = v70_a_matrix<0>(aux_a);
        auto run_e5 = [&](int jj, uint32_t& p_lo, uint32_t& p_hi) {
            float a[4] = {};
            e5m2_qmma(a_e5, bsingle(aux_b_ptr + 128u * unsigned(jj)), a);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_lo) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_hi) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        };

        aq[0] = v70_a_matrix<0>(av);
        const BFrag bv0 = bsingle(bv);
        run_e5(0, t0, t1);
        adj_mma8(aq[0], bv0, vv0);
        aq[1] = v70_a_matrix<32>(av);
        const BFrag bu0 = bsingle(bv + 32u);
        run_e5(1, t2, t3);
        adj_mma8(aq[1], bu0, uu0);
        run_e5(2, t4, t5);
        adj_mma8_seed(aq[1], bv0, cr0, bias4);
        run_e5(3, t6, t7);
        adj_mma8(aq[0], bu0, cr0);

        int hi0[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) hi0[i] = int32_t((uint32_t(uu0[i]) << 8) + uint32_t(cr0[i]));

        const uint32_t m_tops = min_f16x2(
            min_f16x2(min_f16x2(t0, t1), min_f16x2(t2, t3)),
            min_f16x2(min_f16x2(t4, t5), min_f16x2(t6, t7)));
        uint32_t any_fb;
        asm("{ .reg .pred f0,f1,f; .reg .b32 th;\n\t"
            "mov.b32 th,0x3c003c00;\n\t"
            "setp.lt.f16x2 f0|f1,%1,th;\n\t"
            "or.pred f,f0,f1;\n\t"
            "vote.sync.any.pred f,f,0xffffffff;\n\t"
            "selp.u32 %0,1,0,f; }"
            : "=r"(any_fb) : "r"(m_tops));
        if (__builtin_expect(any_fb != 0u, 0)) {
            patch_all_e5m2_tops_once<COUNT_FB>(
                da_p8, db_p8, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
        }

        const ExpPlanes ap0_h = a2p_load(da_s1);
        const ExpPlanes ap1_h = a2p_load(da_s1 + 128u);
        ExpPlanes bp0_c = a2p_load(db_s1);
        ExpPlanes bp1_c = a2p_load(db_s1 + 16u);
        const uint32_t ta0_h = ap0_h.b[2];
        const uint32_t ta1_h = ap1_h.b[2];

        if constexpr (STEP_MODE != 2) {
            issue_p3_a(nbase, nxt_off);
        }

        int vv_c[4], hi_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; hi_c[i] = hi0[i]; }

        uint32_t j2r1_lo0 = 0u, j2r1_lo1 = 0u, j2r1_e0 = 0u, j2r1_e1 = 0u;
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);
            const uint32_t tb0 = bp0_c.b[2], tb1 = bp1_c.b[2];
            const uint32_t dp_b0 = db_dp + unsigned(j) * 32u;

            // Unified 4-acc pre (single VOTE d>=14 + coalesced Quad4 or fast pair replay)
            const ZRQuadState qs = zr_quad_pre<QUAD_MODE, Z9_MODE>(
                da_p8, db_p8, unsigned(j) * 128u,
                da_dp, dp_b0, dp_b0 + 4u,
                ap0_h, ap1_h, bp0_c, bp1_c,
                ta0_h, ta1_h, tb0, tb1, pair0, pair1,
                prev[j][0], prev[j][1], prev[j][2], prev[j][3],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u,
                (uint32_t(vv_c[1]) << 6) + 0x40000000u,
                (uint32_t(vv_c[2]) << 6) + 0x40000000u,
                (uint32_t(vv_c[3]) << 6) + 0x40000000u,
                d15_bad);

            // Immediately finish r=0 (frees 4 regs before j+1 IMMA!)
            prev[j][0] = zr_tri_end_from_e(qs.lo00, hi_c[0], prev[j][0], qs.e00);
            prev[j][1] = zr_tri_end_from_e(qs.lo01, hi_c[1], prev[j][1], qs.e01);

            // Compute next j+1 4-IMMA slice (overlapped with r=1 tri_end!)
            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            const BFrag bv_n = bsingle(bv + 128u * unsigned(j + 1));
            const BFrag bu_n = bsingle(bv + 32u + 128u * unsigned(j + 1));
            adj_mma8(aq[0], bv_n, vv_n);
            adj_mma8(aq[1], bu_n, uu_n);
            adj_mma8_seed(aq[1], bv_n, cr_n, bias4);
            adj_mma8(aq[0], bu_n, cr_n);
            int hi_n[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hi_n[i] = int32_t((uint32_t(uu_n[i]) << 8) + uint32_t(cr_n[i]));
            const ExpPlanes bp0_n = a2p_load(db_s1 + unsigned(j + 1) * 128u);
            const ExpPlanes bp1_n = a2p_load(db_s1 + unsigned(j + 1) * 128u + 16u);

            if constexpr (j == 2) {
                // EB6: defer j=2 r=1 until after BAR.SYNC!
                j2r1_lo0 = qs.lo10; j2r1_lo1 = qs.lo11;
                j2r1_e0  = qs.e10;  j2r1_e1  = qs.e11;
                hi_j2r1_0 = hi_c[2]; hi_j2r1_1 = hi_c[3];
            } else {
                prev[j][2] = zr_tri_end_from_e(qs.lo10, hi_c[2], prev[j][2], qs.e10);
                prev[j][3] = zr_tri_end_from_e(qs.lo11, hi_c[3], prev[j][3], qs.e11);
            }

            if constexpr (STEP_MODE != 2 && j == 0) {
                issue_p3_b(nbase, nxt_off);
            }

#pragma unroll
            for (int i = 0; i < 4; ++i) { vv_c[i] = vv_n[i]; hi_c[i] = hi_n[i]; }
            bp0_c = bp0_n;
            bp1_c = bp1_n;
        };

        step_pipe(JTag<0>{});
        step_pipe(JTag<1>{});
        step_pipe(JTag<2>{});

        // j=3 unified quad pre + BAR.SYNC.DEFER_BLOCKING + 6 deferred ShiftSplit F2I tri_ends (EB6!)
        const uint32_t tb0 = bp0_c.b[2], tb1 = bp1_c.b[2];
        const ZRQuadState qs3 = zr_quad_pre<QUAD_MODE, Z9_MODE>(
            da_p8, db_p8, 384u,
            da_dp, db_dp + 96u, db_dp + 100u,
            ap0_h, ap1_h, bp0_c, bp1_c,
            ta0_h, ta1_h, tb0, tb1, t6, t7,
            prev[3][0], prev[3][1], prev[3][2], prev[3][3],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u,
            (uint32_t(vv_c[1]) << 6) + 0x40000000u,
            (uint32_t(vv_c[2]) << 6) + 0x40000000u,
            (uint32_t(vv_c[3]) << 6) + 0x40000000u,
            d15_bad);

        if constexpr (STEP_MODE != 2) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint32_t clk_u;
            asm volatile("mov.u32 %0, %%clock;" : "=r"(clk_u) :: "memory");
            bar_pin_acc ^= clk_u;
        }

        prev[2][2] = zr_tri_end_from_e(j2r1_lo0, hi_j2r1_0, prev[2][2], j2r1_e0);
        prev[2][3] = zr_tri_end_from_e(j2r1_lo1, hi_j2r1_1, prev[2][3], j2r1_e1);
        prev[3][0] = zr_tri_end_from_e(qs3.lo00, hi_c[0], prev[3][0], qs3.e00);
        prev[3][1] = zr_tri_end_from_e(qs3.lo01, hi_c[1], prev[3][1], qs3.e01);
        prev[3][2] = zr_tri_end_from_e(qs3.lo10, hi_c[2], prev[3][2], qs3.e10);
        prev[3][3] = zr_tri_end_from_e(qs3.lo11, hi_c[3], prev[3][3], qs3.e11);
    };

    const uint8_t* next_ptr = panel_base + STRIDE_R256;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_ptr);
        next_ptr += STRIDE_R256;
    }
    run_step(JTag<2>{}, 127, next_ptr);
    bar_pin_acc ^= uint32_t(bias4[0] ^ bias4[1] ^ bias4[2] ^ bias4[3]);
    if (__builtin_expect(diag != nullptr, 0) && lane == 0u) {
        diag[0] = static_cast<unsigned long long>(bar_pin_acc);
    }

    uint32_t out_cta, out_tid;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(out_tid) :: "memory");
    const auto out_tc = v100::single_pass_tile(out_cta);
    const uint32_t bad_d15 = __ballot_sync(0xffffffffu, d15_bad != 0u);
    if (__builtin_expect(bad_d15 != 0u, 0)) {
        r256_repair_d15<false>(prev, pack_a, pack_b, out_tc.row, out_tc.col,
                               out_tid >> 6, (out_tid >> 5) & 1u, out_tid & 31u, bad_d15);
    }
    v122_epilogue_tile(prev, out_tc.row, out_tc.col, out_tid & 3u, out_tid & 31u,
                       key, bound, count, hits, digests);
}

// =========================================================================
// Asymmetric Z9 Packer (9,472 B/panel; b0=4..9, b1=10, dp=11)
// =========================================================================
template<int ROWS>
__global__ void __maxnreg__(36) zr_z9_pack(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed) {
    static_assert(ROWS == 1600 || ROWS == 10240);
    constexpr bool IS_A = (ROWS == 1600);
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned local = (chunk >> 7) & 63u;
    const unsigned tile_idx = chunk >> 13;
    const unsigned k_idx = chunk & 127u;
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    uint32_t wv = 0u, wu = 0u, we5 = 0u, p8_word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u;
        encode_r256(x, v, u);
        const uint8_t e5 = v100::encode_e5m2_anchor(x, IS_A);
        const uint8_t exp = (x >> 3) & 0xfu;
        const uint8_t p8 = exp ? uint8_t(((exp - 1u) << 4) | 8u | (x & 7u)) : uint8_t(x & 7u);
        wv |= uint32_t(uint8_t(v)) << (8 * i);
        wu |= uint32_t(uint8_t(u)) << (8 * i);
        we5 |= uint32_t(e5) << (8 * i);
        p8_word |= uint32_t(p8) << (8 * i);
    }
    const unsigned start = 4u * part;
    const unsigned tr = (local >> 2) | ((local & 3u) << 4);
    uint8_t* const line = packed + (size_t(tile_idx) * 128u + size_t(k_idx)) * STRIDE_R256;
    *reinterpret_cast<uint32_t*>(line + 64u * tr + start) = wv;
    *reinterpret_cast<uint32_t*>(line + 64u * tr + 32u + start) = wu;
    *reinterpret_cast<uint32_t*>(line + 4096u + 64u * tr + start) = we5;
    *reinterpret_cast<uint32_t*>(line + 4096u + 64u * tr + 32u + start) = p8_word;

    const uint32_t v = v74::packed_valuation(word);
    uint32_t planes[4];
#pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        uint32_t bits = v74::local_plane(v, p, part);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 4, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 2, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 1, 8);
        planes[p] = bits;
    }
    uint32_t signs = v74::local_plane(word, 7u, part);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 4, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 2, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 1, 8);
    if (!part) {
        const uint32_t a = planes[0], b = planes[1], c = planes[2], d = planes[3];
        const uint32_t tiny = (a | b) & ~(c | d);
        uint32_t N, z10, z11;
        z9_planes(a, b, c, d, N, z10, z11);
        *reinterpret_cast<uint4*>(line + 8192u + 16u * local) = make_uint4(N, z10, tiny, signs);
        *reinterpret_cast<uint32_t*>(line + 9216u + 4u * local) = z11;
    }
}
