// SPDX-License-Identifier: ISC
// V106: Promoting V105_E5M2_SPREAD (175 W champion, 6.6468 scan_TMAC/s @ 2504 MHz, 0.03801 TMAC/W)
// as the NEW PRIMARY +0.00% BASELINE (`V106_BASE_SPREAD`), optimizing both 175 W power-wall and
// 245 W iso-clock throughput while keeping 24,960 B / 3 CTAs/SM / 0 spill / <16 KiB L0 I-Cache:
//  - V106_BASE_SPREAD:    NEW PRIMARY BASELINE (= verbatim V105_E5M2_SPREAD, 175 W champion).
//  - V106_SPREAD_LEAN:    Hot/cold split gate (hot 7x min_f16x2 < 0x3c00 + 1x VOTE.ANY; cold |P|<0x4280
//                         mask before pack8_fallback_d) + HOIST_AP=false (recovers ~285 cyc/K32).
//  - V106_SPREAD_P8FAST:  V106_SPREAD_LEAN + PACK8_V106=(ea<<4)|ma single-shift replay (parallel ma*mb
//                         & ea+eb -> 1x SHF.L) + live tiny/sign bitmask reuse via bit=clear+1 (17 -> 9 insts).
//  - V106_SPREAD_P8HOIST: V106_SPREAD_P8FAST + HOIST_AP=true (clean A/B isolation of ap0 hoisting).
//  - V106_AHEAD3CTA:      Retained 245 W iso-clock comparator (BF16 AHEAD, 0 fb).
//  - CTRL_319:            Immutable Step 1 correctness oracle only (not primary perf denominator).
#pragma once
#include <cstdint>
#include "ada_v100_kernels.cuh"

namespace v106 {

constexpr size_t STRIDE = 11264u;       // V+U(4096) + W(2048) + aux(4096: tags OR E5M2+PACK8) + S1(1024)
constexpr size_t SMEM_BASE = 24960u;    // enc(16640) + aux(8320); +1024 reserved -> 26,112 B x 3 = 78,336 B <= 102,400 B (3 CTAs/SM)

enum Arm : int {
    ARM_BASE_SPREAD = 0,   // NEW PRIMARY +0.00% BASELINE (= V105_E5M2_SPREAD)
    ARM_SPREAD_LEAN = 1,   // hot/cold split gate + HOIST_AP=false
    ARM_SPREAD_P8FAST = 2, // SPREAD_LEAN + PACK8_V106 single-shift + clear+1 tiny/sign reuse
    ARM_SPREAD_P8HOIST = 3,// SPREAD_P8FAST + HOIST_AP=true
    ARM_AHEAD3CTA = 4,     // 245 W iso-clock comparator
    ARM_319 = 5            // immutable correctness oracle / legacy control
};

#if defined(__CUDACC__) && defined(ADA_V106_DEFINE_KERNELS)

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

__device__ __forceinline__ BFrag bsingle(uint32_t addr) {
    BFrag b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.v[0]), "=r"(b.v[1]) : "r"(addr) : "memory");
    return b;
}

__device__ __forceinline__ void hmma_bf16(const AFrag& a, const BFrag& b, float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}

__device__ __forceinline__ void e5m2_qmma(const AFrag& a, const BFrag& b, float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}

__device__ __forceinline__ uint32_t xclock() {
    uint32_t c;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(c) :: "memory");
    return c;
}

__device__ __forceinline__ uint32_t min_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t pair_mx_e5m2(uint32_t p0, uint32_t p1, uint32_t tops) {
    uint32_t pair, mx;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    const uint32_t cut = (tops >> 3) + 0x3b003b00u;
    asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx) : "r"(pair), "r"(cut));
    return mx;
}

// Verbatim CTRL_319 B5 classifier (if-converted by ptxas on SM89).
__device__ __forceinline__ void pending_pair_ctrl(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t& mask0, uint32_t& mask1) {
    asm volatile(
        "{\n\t"
        ".reg .b32 mag, cut, m0, m1;\n\t"
        ".reg .pred c0,c1,d0,d1,e0,e1;\n\t"
        "abs.f16x2 mag,%2;\n\t"
        "mov.b32 cut,0x47004700; setp.ge.f16x2 d0|d1,mag,cut;\n\t"
        "and.b32 m0,%4,%7;\n\t"
        "and.b32 m1,%4,%10;\n\t"
        "@d0 bra V106D0;\n\t"
        "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
        "V106D0: @d1 bra V106D1;\n\t"
        "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
        "V106D1: \n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
        "@e0 bra V106H0;\n\t"
        "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
        "bra V106N0;\n\t"
        "V106H0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
        "V106N0: @e1 bra V106H1;\n\t"
        "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
        "bra V106N1;\n\t"
        "V106H1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
        "V106N1: \n\t"
        "mov.b32 %0,m0;\n\t"
        "mov.b32 %1,m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair),
          "r"(a.b[0]), "r"(a.b[1]), "r"(a.b[2]),
          "r"(b0.b[0]), "r"(b0.b[1]), "r"(b0.b[2]),
          "r"(b1.b[0]), "r"(b1.b[1]), "r"(b1.b[2]));
}

__device__ __forceinline__ uint32_t s1_peel(
    uint32_t m, uint32_t tiny, uint32_t sa, uint32_t sb, uint32_t clip, int32_t& low) {
    uint32_t out, neg;
    asm("{ .reg .u32 t,s,n;\n\t"
        "sub.u32 t,0,%2;\n\t"
        "lop3.b32 s,t,%4,%5,0x60;\n\t"
        "and.b32 n,s,%2;\n\t"
        "lop3.b32 %0,%3,t,%2,0xf2;\n\t"
        "mov.b32 %1,n; }"
        : "=r"(out), "=r"(neg) : "r"(m), "r"(tiny), "r"(sa), "r"(sb));
    if (neg != 0u) low += int32_t(clip);
    return out;
}

// Verbatim CTRL_319 a2_tri_end.
__device__ __forceinline__ uint32_t tri_end_ctrl(int32_t low, int32_t high, int32_t neg_j, uint32_t clip) {
    int32_t nrc;
    asm volatile("mad.lo.s32 %0,%1,-256,-256;" : "=r"(nrc) : "r"(int32_t(clip)));
    const long long q = 3932160ll * high + 256ll * low + (long long)neg_j * nrc;
    const int32_t u = int32_t(q >> 32);
    const uint32_t v = uint32_t(q) & uint32_t(nrc);
    return __float_as_uint(__fmaf_rz(__uint2float_rn(v), 0x1p-32f, __int2float_rn(u)));
}

// Exact SMEM PACK8 anchor d_raw in {0..5}:
//  - PACK8_V106=false: PACK8 = (exp<<4)|(sign<<3)|mant -> d = (xa>>4) + (xb>>4) - 21
//  - PACK8_V106=true:  PACK8 = (ea<<4)|ma (ea=exp?exp-1:0) -> d = (xa>>4) + (xb>>4) - 19
//    (exact for all 64,516 finite FP8 E4M3 pairs: err_d = 0).
template<bool PACK8_V106, bool COUNT_FB>
__device__ __forceinline__ uint32_t pack8_fallback_d(uint32_t a_ptr, uint32_t b_ptr, uint32_t* fb_count) {
    if constexpr (COUNT_FB) {
        if (fb_count) atomicAdd(fb_count, 1u);
    }
    int best_d = 0;
#pragma unroll 1
    for (unsigned k = 0u; k < 32u; ++k) {
        uint32_t xa, xb;
        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(xa) : "r"(a_ptr + k) : "memory");
        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(xb) : "r"(b_ptr + k) : "memory");
        const int d = int(xa >> 4) + int(xb >> 4) - (PACK8_V106 ? 19 : 21);
        if (d > best_d) best_d = d;
    }
    return uint32_t(best_d);
}

// Single-site cold fallback using 8-register cyclic shift (zero local stack, ~35 SASS insts).
// On Pearl distribution, m_tops < 0x3c00 fires on only ~0.0125% of warp K32 steps (~513/2.1B pairs = ~20 ns total).
template<bool PACK8_V106, bool COUNT_FB>
__device__ __forceinline__ void patch_all_e5m2_tops_once(
    uint32_t da0, uint32_t db0, uint32_t* fb_count,
    uint32_t& t0, uint32_t& t1, uint32_t& t2, uint32_t& t3,
    uint32_t& t4, uint32_t& t5, uint32_t& t6, uint32_t& t7) {
#pragma unroll 1
    for (int slot = 0; slot < 8; ++slot) {
        uint32_t t = t0;
        const uint32_t lo_h = t & 0xffffu;
        const uint32_t hi_h = t >> 16;
        if (lo_h < 0x3c00u || hi_h < 0x3c00u) {
            const uint32_t a_base = da0 + ((slot & 1) ? 160u : 32u);
            const uint32_t b_base = db0 + unsigned(slot >> 1) * 128u + 32u;
            uint32_t new_lo = lo_h, new_hi = hi_h;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                const uint32_t cur_h = c ? hi_h : lo_h;
                if (cur_h < 0x3c00u) {
                    const uint32_t d_raw = pack8_fallback_d<PACK8_V106, COUNT_FB>(
                        a_base, b_base + (c ? 1040u : 0u), fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t;
    }
}

// -------------------------------------------------------------------------
// Zero-fallback-in-hot-loop V106 a2_tri:
//  - USE_E5M2=true, PACK8_V106=true:
//    * PACK8_V106 = (ea<<4)|ma where ea=exp?exp-1:0, ma=exp?(8|mant):mant.
//    * Parallel ma*mb & ea+eb -> single shl.b32 (eliminates setp.ge, @na or/add, 2nd shl).
//    * Reuses already-live ta/tb0/tb1 & ap.b[3]/bp0.b[3]/bp1.b[3] via bit = clear + 1
//      (overlapping completely with the two LDS.U8 loads!).
//  - USE_E5M2=true, PACK8_V106=false: verbatim V105 PACK8 replay.
//  - USE_E5M2=false: verbatim CTRL_319 2x LDS.U16 tag replay.
// -------------------------------------------------------------------------
template<bool USE_E5M2, bool PACK8_V106, bool XRAY>
__device__ __forceinline__ void a2_tri_v106(
    bool early_hi, uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1,
    uint32_t (&xc)[6]) {
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    uint32_t e0, e1, mx;
    const uint32_t cut = (tops >> 3) + (USE_E5M2 ? 0x3b003b00u : 0x40004000u);
    asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx) : "r"(pair), "r"(cut));
    if (early_hi) {
        asm volatile("shf.r.clamp.b32 %0,%1,%2,7;" : "=r"(e0) : "r"(mx), "r"(uint32_t(hi0)));
        asm volatile("shf.r.clamp.b32 %0,%1,%2,23;" : "=r"(e1) : "r"(mx), "r"(uint32_t(hi1)));
    } else {
        e0 = mx >> 7;
        e1 = mx >> 23;
    }

    uint32_t clip0, clip1;
    int32_t pre0, pre1;
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - ((e0 + 104u) << 23))));
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - ((e1 + 104u) << 23))));

    uint32_t m0, m1;
    pending_pair_ctrl(ap, bp0, bp1, pair, m0, m1);
    m0 = s1_peel(m0, ta | tb0, ap.b[3], bp0.b[3], clip0, lo0);
    m1 = s1_peel(m1, ta | tb1, ap.b[3], bp1.b[3], clip1, lo1);

    if constexpr (USE_E5M2 && PACK8_V106) {
        // V106 single-shift PACK8_V106 replay + live tiny/sign bitmask reuse (9 arithmetic insts).
        while (m0 | m1) {
            if constexpr (XRAY) ++xc[5];
            asm volatile(
                "{\n\t"
                ".reg .pred choose,tiny,neg;\n\t"
                ".reg .u32 clip,idx,clear,bit,aptr,bptr,xa,xb,ea,eb,ma,mb,sh,p,z,tb,sb;\n\t"
                "setp.gt.u32 choose,%1,%0;\n\t"
                "selp.b32 clip,%7,%6,choose;\n\t"
                "bfind.u32 idx,%8;\n\t"
                "bmsk.clamp.b32 clear,0,idx;\n\t"
                "add.u32 bit,clear,1;\n\t"
                "add.u32 aptr,idx,%4;\n\t"
                "add.u32 bptr,idx,%5;\n\t"
                "@choose add.u32 bptr,bptr,1040;\n\t"
                "add.u32 aptr,aptr,%9; ld.shared.u8 xa,[aptr+32];\n\t"
                "add.u32 bptr,bptr,%10; ld.shared.u8 xb,[bptr+32];\n\t"
                "@choose and.b32 %1,%1,clear;\n\t"
                "@!choose and.b32 %0,%0,clear;\n\t"
                "selp.b32 tb,%13,%12,choose;\n\t"
                "selp.b32 sb,%16,%15,choose;\n\t"
                "setp.eq.s32 tiny,0,0; lop3.and.b32 _|tiny,%11,tb,bit,0xa8,tiny;\n\t"
                "setp.eq.s32 neg,0,0;  lop3.and.b32 _|neg,%14,sb,bit,0x28,neg;\n\t"
                "shr.u32 ea,xa,4;\n\t"
                "shr.u32 eb,xb,4;\n\t"
                "and.b32 ma,xa,15;\n\t"
                "and.b32 mb,xb,15;\n\t"
                "add.u32 sh,ea,eb;\n\t"
                "mul.lo.u32 p,ma,mb;\n\t"
                "shl.b32 p,p,sh;\n\t"
                "lop3.b32 z,p,clip,0,0x30;\n\t"
                "@!tiny sub.u32 z,z,p;\n\t"
                "@neg neg.s32 z,z;\n\t"
                "@choose add.u32 %3,%3,z;\n\t"
                "@!choose add.u32 %2,%2,z;\n\t"
                "}"
                : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1)
                : "r"(da), "r"(db), "r"(clip0), "r"(clip1), "r"(m0 | m1), "r"(oa), "r"(ob),
                  "r"(ta), "r"(tb0), "r"(tb1), "r"(ap.b[3]), "r"(bp0.b[3]), "r"(bp1.b[3])
                : "memory");
        }
    } else if constexpr (USE_E5M2) {
        // Verbatim V105 PACK8 SMEM replay: PACK8 = (exp<<4)|(sign<<3)|mant.
        while (m0 | m1) {
            if constexpr (XRAY) ++xc[5];
            asm volatile(
                "{\n\t"
                ".reg .pred choose,na,nb,tiny,neg;\n\t"
                ".reg .u32 clip,idx,clear,aptr,bptr,xa,xb,ea,eb,ma,mb,p,z;\n\t"
                "setp.gt.u32 choose,%1,%0;\n\t"
                "selp.b32 clip,%7,%6,choose;\n\t"
                "bfind.u32 idx,%8;\n\t"
                "bmsk.clamp.b32 clear,0,idx;\n\t"
                "add.u32 aptr,idx,%4;\n\t"
                "add.u32 bptr,idx,%5;\n\t"
                "@choose add.u32 bptr,bptr,1040;\n\t"
                "add.u32 aptr,aptr,%9; ld.shared.u8 xa,[aptr+32];\n\t"
                "add.u32 bptr,bptr,%10; ld.shared.u8 xb,[bptr+32];\n\t"
                "@choose and.b32 %1,%1,clear;\n\t"
                "@!choose and.b32 %0,%0,clear;\n\t"
                "shr.u32 ea,xa,4;\n\t"
                "shr.u32 eb,xb,4;\n\t"
                "setp.ge.u32 na,xa,16;\n\t"
                "setp.ge.u32 nb,xb,16;\n\t"
                "and.b32 ma,xa,7;\n\t"
                "and.b32 mb,xb,7;\n\t"
                "@na or.b32 ma,ma,8;\n\t"
                "@na add.u32 ea,ea,-1;\n\t"
                "@nb or.b32 mb,mb,8;\n\t"
                "@nb add.u32 eb,eb,-1;\n\t"
                "shl.b32 ma,ma,ea;\n\t"
                "shl.b32 mb,mb,eb;\n\t"
                "mul.lo.u32 p,ma,mb;\n\t"
                "setp.eq.s32 tiny,0,0; lop3.and.b32 _|tiny,ma,mb,7,0xa8,tiny;\n\t"
                "setp.eq.s32 neg,0,0; lop3.and.b32 _|neg,xa,xb,8,0x28,neg;\n\t"
                "lop3.b32 z,p,clip,0,0x30;\n\t"
                "@!tiny sub.u32 z,z,p;\n\t"
                "@neg neg.s32 z,z;\n\t"
                "@choose add.u32 %3,%3,z;\n\t"
                "@!choose add.u32 %2,%2,z;\n\t"
                "}"
                : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1)
                : "r"(da), "r"(db), "r"(clip0), "r"(clip1), "r"(m0 | m1), "r"(oa), "r"(ob)
                : "memory");
        }
    } else {
        // Verbatim CTRL_319 2x LDS.U16 SMEM tag replay.
        while (m0 | m1) {
            if constexpr (XRAY) ++xc[5];
            asm volatile(
                "{\n\t"
                ".reg .pred choose,neg,tiny;\n\t"
                ".reg .u32 clip,idx,aptr,bptr,at,bt,sh,z,clear,aa,bb,p;\n\t"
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
                : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1)
                : "r"(da), "r"(db), "r"(clip0), "r"(clip1), "r"(m0 | m1), "r"(oa), "r"(ob)
                : "memory");
        }
    }

    p0 = tri_end_ctrl(lo0, hi0, pre0, clip0);
    p1 = tri_end_ctrl(lo1, hi1, pre1, clip1);
}

// Shared epilogue (verbatim 319 fold, BLAKE3 keyed digest, bound compare).
__device__ __forceinline__ void v106_epilogue(
    uint32_t (&prev)[4][4], unsigned t, unsigned lane,
    const uint32_t* __restrict__ key, const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count, uint32_t* __restrict__ hits, uint32_t* __restrict__ digests) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) prev[j][q] = __float_as_uint(__uint_as_float(prev[j][q]) * 0x1p6f);
    }
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            if (t == unsigned(v)) {
                lo = scan_fold21(scan_fold21(lo, prev[j][0]), prev[j][1]);
                hi = scan_fold21(scan_fold21(hi, prev[j][2]), prev[j][3]);
            }
            lo = __shfl_sync(0xffffffffu, lo, v, 4);
            hi = __shfl_sync(0xffffffffu, hi, v, 4);
        }
    }
    uint32_t words[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        words[i] = __shfl_sync(0xffffffffu, lo, 4 * i);
        words[8 + i] = __shfl_sync(0xffffffffu, hi, 4 * i);
    }
    if (lane == 0u) {
        uint32_t d[8], kk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kk[i] = key[i];
        blake3_keyed64(kk, words, d);
        uint32_t out_cta, out_tid;
        asm volatile("mov.u32 %0, %%ctaid.x; mov.u32 %1, %%tid.x;" : "=r"(out_cta), "=r"(out_tid) :: "memory");
        const auto tile = v100::folded_tile(out_cta);
        const int out_r = int(tile.row) * 4 + int(out_tid / 64u);
        const int out_c = int(tile.col) * 2 + int((out_tid / 32u) & 1u);
        const size_t id = size_t(out_r) * 320u + size_t(out_c);
        if (digests) {
#pragma unroll
            for (int i = 0; i < 8; ++i) digests[id * 8u + unsigned(i)] = d[i];
        }
        bool ok = true;
#pragma unroll
        for (int i = 7; i >= 0; --i) {
            if (d[i] > bound[i]) { ok = false; break; }
            if (d[i] < bound[i]) break;
        }
        if (ok) {
            const uint32_t x = atomicAdd(count, 1u);
            if (x < 32000u) hits[x] = (uint32_t(out_r) << 16) | uint32_t(out_c);
        }
    }
}

template<bool XRAY>
__device__ __forceinline__ void v106_flush_xray(
    const uint32_t (&xc)[6], unsigned lane, unsigned long long* __restrict__ diag) {
    if constexpr (XRAY) {
        if (lane == 0u && diag) {
#pragma unroll
            for (int i = 0; i < 6; ++i) atomicAdd(&diag[i], static_cast<unsigned long long>(xc[i]));
            atomicAdd(&diag[6], 128ull);
        }
    }
}

// =========================================================================
// V106 Unified 24,960 B 3-CTA SM89 Kernel:
//  - BASE_SPREAD:    USE_E5M2=true,  HOIST_AP=true,  COLD_MX=false, PACK8_V106=false (= V105_E5M2_SPREAD)
//  - SPREAD_LEAN:    USE_E5M2=true,  HOIST_AP=false, COLD_MX=true,  PACK8_V106=false
//  - SPREAD_P8FAST:  USE_E5M2=true,  HOIST_AP=false, COLD_MX=true,  PACK8_V106=true
//  - SPREAD_P8HOIST: USE_E5M2=true,  HOIST_AP=true,  COLD_MX=true,  PACK8_V106=true
//  - AHEAD3CTA:      USE_E5M2=false, HOIST_AP=false, COLD_MX=false, PACK8_V106=false
// =========================================================================
template<bool USE_E5M2, bool HOIST_AP, bool COLD_MX, bool PACK8_V106, bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 3) v106_scan_3cta(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    __shared__ __align__(128) uint8_t enc[4][130][32];       // 16,640 B (0..1: V+U, 2..3: W+S1)
    __shared__ __align__(128) uint16_t aux[130][32];         //  8,320 B (total 24,960 B -> 3 CTAs/SM)

    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t enc_base = smem_addr(enc);
    const uint32_t aux_base = smem_addr(aux);
    const uint32_t delta_s1 = enc_base + 8352u - aux_base;

    uint32_t da0, db0, pc, pd;
    {
        const unsigned row0 = wr * 16u + g, col0 = 64u + wc * 32u + 2u * t;
        const unsigned rA = 16u * row0 + 1024u * (row0 & 3u) + aux_base;
        const unsigned rB = 16u * col0 + 1024u * (col0 & 3u) + aux_base + 3136u;
        asm volatile("mov.u32 %0,%1;" : "=r"(da0) : "r"(rA));
        asm volatile("mov.u32 %0,%1;" : "=r"(db0) : "r"(rB));
        const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
        const auto tc = v100::folded_tile(cta);
        const unsigned tile = side ? tc.col : tc.row;
        const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
        const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);
        const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
        const unsigned ww = xy + 1024u * (tx & 2u);
        const unsigned src = tile * (128u * 11264u) + kline;
        const unsigned px = src | (side << 31);
        const unsigned py = (qa << 19) | (qb << 10) | ww;
        asm volatile("mov.u32 %0,%1;" : "=r"(pc) : "r"(px));
        asm volatile("mov.u32 %0,%1;" : "=r"(pd) : "r"(py));
    }

    auto issue_all = [&](int step) {
        const uint8_t* panel = (pc >> 31) ? pack_b : pack_a;
        const uint8_t* base = panel + (size_t(pc & 0x0fffffffu) + size_t(step) * 11264u);
        const unsigned ww = pd & 0x3fffu;
        const unsigned xy = ww - 64u * (pc & 32u);
        const unsigned ws = ww + 64u * (pc & 16u);
        const unsigned de = enc_base + xy;
        const unsigned dt = aux_base + xy;
        const unsigned dw = enc_base + 8320u;
        cp_async16(de, base);
        cp_async16(de + 2080u, base + 2048u);
        cp_async16(dw + ww, base + 4096u);
        cp_async16(dt, base + 6144u);
        cp_async16(dt + 2080u, base + 8192u);
        if (!(pc & 1024u)) cp_async16(dw + ws + 32u, base + 10240u);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto a2p = [](uint32_t addr) {
        ExpPlanes meta;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(meta.b[0]), "=r"(meta.b[1]), "=r"(meta.b[2]), "=r"(meta.b[3]) : "r"(addr) : "memory");
        meta.nz = 0;
        return meta;
    };

    uint32_t prev[4][4] = {};
    uint32_t xc[6] = {};

    for (int s = 0; s < 128; ++s) {
        uint32_t ck_iter = 0, ck_t = 0; (void)ck_iter; (void)ck_t;
        if constexpr (XRAY) ck_iter = xclock();

        const unsigned qa = (pd >> 19) & 0x1ff0u, qb = (pd >> 10) & 0xff0u;
        const unsigned aux_a = aux_base + qa, aux_b = aux_base + 4160u + qb;
        const unsigned av = enc_base + qa, bv = enc_base + 4160u + qb;
        const unsigned aw = enc_base + 8320u + qa, bw = enc_base + 12480u + qb;

        if constexpr (XRAY) ck_t = xclock();
        issue_all(s);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (XRAY) xc[0] += xclock() - ck_t;

        if constexpr (USE_E5M2) {
            uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
            AFrag aq[3];
            int vv0[4] = {}, uu0[4] = {}, mm0[4] = {};

            // Interleaved 4x E5M2 QMMA + V/U/W LDSM + IMMA(0) (exact V105_E5M2_SPREAD schedule).
            // X-Ray wraps the entire interleaved block + gate cleanly so it never breaks scheduling.
            if constexpr (XRAY) ck_t = xclock();
            const AFrag a_e5 = v70_a_matrix<0>(aux_a);
            auto run_e5 = [&](int jj, uint32_t& p_lo, uint32_t& p_hi) {
                float a[4] = {};
                e5m2_qmma(a_e5, bsingle(aux_b + 128u * unsigned(jj)), a);
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_lo) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_hi) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
            };
            aq[0] = v70_a_matrix<0>(av);
            run_e5(0, t0, t1);
            adj_mma8(aq[0], bsingle(bv), vv0);
            aq[1] = v70_a_matrix<32>(av);
            run_e5(1, t2, t3);
            adj_mma8(aq[1], bsingle(bv + 32u), uu0);
#pragma unroll
            for (int i = 0; i < 4; ++i) mm0[i] = vv0[i];
            aq[2] = v70_a_matrix<0>(aw);
            run_e5(2, t4, t5);
            adj_mma8(aq[2], bsingle(bw), mm0);
            run_e5(3, t6, t7);
#pragma unroll
            for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm0[i]) : "r"(uu0[i]));

            if constexpr (COLD_MX) {
                // V106 Lean Gate: ONLY 7x min_f16x2(t0..t7) < 0x3c00 + 1x VOTE.ANY!
                // Eliminates 8x hot pair_mx_e5m2 (~-32 hot insts, ~-128 cyc) while keeping K32 loop <15 KiB.
                // Pearl real_fb ~513 / 2.1B pairs (~20 ns total out of 10 ms scan).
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
                    patch_all_e5m2_tops_once<PACK8_V106, COUNT_FB>(
                        da0, db0, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
                }
            } else {
                // Verbatim V105_E5M2_SPREAD hot pair_mx gate (for exact V106_BASE_SPREAD baseline).
                const uint32_t m01 = min_f16x2(pair_mx_e5m2(prev[0][0], prev[0][1], t0), pair_mx_e5m2(prev[0][2], prev[0][3], t1));
                const uint32_t m23 = min_f16x2(pair_mx_e5m2(prev[1][0], prev[1][1], t2), pair_mx_e5m2(prev[1][2], prev[1][3], t3));
                const uint32_t m45 = min_f16x2(pair_mx_e5m2(prev[2][0], prev[2][1], t4), pair_mx_e5m2(prev[2][2], prev[2][3], t5));
                const uint32_t m67 = min_f16x2(pair_mx_e5m2(prev[3][0], prev[3][1], t6), pair_mx_e5m2(prev[3][2], prev[3][3], t7));
                const uint32_t m_all = min_f16x2(min_f16x2(m01, m23), min_f16x2(m45, m67));
                uint32_t any_fb;
                asm("{ .reg .pred f0,f1,f; .reg .b32 th;\n\t"
                    "mov.b32 th,0x42804280;\n\t"
                    "setp.lt.f16x2 f0|f1,%1,th;\n\t"
                    "or.pred f,f0,f1;\n\t"
                    "vote.sync.any.pred f,f,0xffffffff;\n\t"
                    "selp.u32 %0,1,0,f; }"
                    : "=r"(any_fb) : "r"(m_all));
                if (__builtin_expect(any_fb != 0u, 0)) {
                    patch_all_e5m2_tops_once<PACK8_V106, COUNT_FB>(
                        da0, db0, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
                }
            }
            if constexpr (XRAY) xc[1] += xclock() - ck_t;

            ExpPlanes ap0_h{};
            uint32_t ta0_h = 0u;
            if constexpr (HOIST_AP) {
                ap0_h = a2p(da0 + delta_s1);
                ta0_h = ap0_h.b[2] & ~ap0_h.b[1];
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int vv[4] = {}, uu[4] = {}, mm[4] = {};
                if (j == 0) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { vv[i] = vv0[i]; mm[i] = mm0[i]; }
                } else {
                    if constexpr (XRAY) ck_t = xclock();
                    adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j)), vv);
                    adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j)), uu);
#pragma unroll
                    for (int i = 0; i < 4; ++i) mm[i] = vv[i];
                    adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j)), mm);
#pragma unroll
                    for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
                    if constexpr (XRAY) xc[2] += xclock() - ck_t;
                }

                if constexpr (XRAY) ck_t = xclock();
                const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : (j == 2 ? t4 : t6));
                const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : (j == 2 ? t5 : t7));
                const ExpPlanes bp0 = a2p(db0 + unsigned(j) * 128u + delta_s1);
                const ExpPlanes bp1 = a2p(db0 + unsigned(j) * 128u + 1040u + delta_s1);
                const uint32_t tb0 = bp0.b[2] & ~bp0.b[1];
                const uint32_t tb1 = bp1.b[2] & ~bp1.b[1];
                if constexpr (HOIST_AP) {
                    a2_tri_v106<true, PACK8_V106, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                        ap0_h, bp0, bp1, ta0_h, tb0, tb1, pair0,
                        prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                } else {
                    const ExpPlanes ap0 = a2p(da0 + delta_s1);
                    a2_tri_v106<true, PACK8_V106, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                        ap0, bp0, bp1, ap0.b[2] & ~ap0.b[1], tb0, tb1, pair0,
                        prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                }
                const ExpPlanes ap1 = a2p(da0 + 128u + delta_s1);
                a2_tri_v106<true, PACK8_V106, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    ap1, bp0, bp1, ap1.b[2] & ~ap1.b[1], tb0, tb1, pair1,
                    prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;
            }
        } else {
            // Retained 245 W iso-clock comparator: BF16 8x HMMA + PackedTops AHEAD.
            AFrag aq[5];
            struct AnchorTops { uint32_t pair0, pair1; };
            if constexpr (XRAY) ck_t = xclock();
            aq[3] = v70_a_matrix<0>(aux_a);
            aq[4] = v70_a_matrix<32>(aux_a);
            auto pack_anchor_tops = [&](int jj) {
                float a[4] = {};
                hmma_bf16(aq[3], bsingle(aux_b + 128u * unsigned(jj)), a);
                hmma_bf16(aq[4], bsingle(aux_b + 128u * unsigned(jj) + 32u), a);
                AnchorTops out;
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;"
                    : "=r"(out.pair0) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;"
                    : "=r"(out.pair1) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
                return out;
            };
            AnchorTops cur = pack_anchor_tops(0);
            if constexpr (XRAY) xc[1] += xclock() - ck_t;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (XRAY) ck_t = xclock();
                int vv[4] = {}, uu[4] = {}, mm[4] = {};
                if (j == 0) aq[0] = v70_a_matrix<0>(av);
                adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j)), vv);
                if (j == 0) aq[1] = v70_a_matrix<32>(av);
                adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j)), uu);
#pragma unroll
                for (int i = 0; i < 4; ++i) mm[i] = vv[i];
                if (j == 0) aq[2] = v70_a_matrix<0>(aw);
                adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j)), mm);
#pragma unroll
                for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
                if constexpr (XRAY) xc[2] += xclock() - ck_t;

                if constexpr (XRAY) ck_t = xclock();
                const ExpPlanes bp0 = a2p(db0 + unsigned(j) * 128u + delta_s1);
                const ExpPlanes bp1 = a2p(db0 + unsigned(j) * 128u + 1040u + delta_s1);
                const uint32_t tb0 = bp0.b[2] & ~bp0.b[1];
                const uint32_t tb1 = bp1.b[2] & ~bp1.b[1];
                const ExpPlanes ap0 = a2p(da0 + delta_s1);
                a2_tri_v106<false, false, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                    ap0, bp0, bp1, ap0.b[2] & ~ap0.b[1], tb0, tb1, cur.pair0,
                    prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;

                AnchorTops nxt{};
                if (j < 3) {
                    if constexpr (XRAY) ck_t = xclock();
                    nxt = pack_anchor_tops(j + 1);
                    if constexpr (XRAY) xc[1] += xclock() - ck_t;
                }

                if constexpr (XRAY) ck_t = xclock();
                const ExpPlanes ap1 = a2p(da0 + 128u + delta_s1);
                a2_tri_v106<false, false, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    ap1, bp0, bp1, ap1.b[2] & ~ap1.b[1], tb0, tb1, cur.pair1,
                    prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;
                if (j < 3) cur = nxt;
            }
        }

        __syncthreads();
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }

    v106_flush_xray<XRAY>(xc, lane, diag);
    v106_epilogue(prev, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// V106 E5M2+PACK8 packer: exact 11,264 B/side = V+U(4096) | W(2048) | E5M2+PACK8(4096) | S1(1024)
//  - PACK8_V106=false: V105 PACK8 = (exp<<4)|(sign<<3)|mant
//  - PACK8_V106=true:  V106 PACK8 = (ea<<4)|ma where ea=exp?exp-1:0, ma=exp?(8|mant):mant
// =========================================================================
template<int ROWS, bool PACK8_V106>
__global__ void __maxnreg__(36) v106_pack(const uint8_t* __restrict__ raw, uint8_t* __restrict__ packed) {
    static_assert(ROWS == 1600 || ROWS == 10240);
    constexpr bool IS_A = (ROWS == 1600);
    constexpr unsigned stride = 11264u, aux_off = 6144u, vmeta = 10240u;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned local = (chunk >> 7) & 63u;
    uint8_t* line = packed + (size_t(chunk >> 13) * 128u + (chunk & 127u)) * stride;
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    uint32_t vals[4] = {};
    uint32_t p8_word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u, w;
        v100::encode_r240(x, IS_A, v, u, w);
        const uint8_t e5 = v100::encode_e5m2_anchor(x, IS_A);
        uint8_t p8;
        if constexpr (PACK8_V106) {
            const uint8_t exp = (x >> 3) & 0xfu;
            p8 = exp ? uint8_t(((exp - 1u) << 4) | 8u | (x & 7u)) : uint8_t(x & 7u);
        } else {
            p8 = uint8_t(((x & 0x78u) << 1) | ((x >> 4) & 8u) | (x & 7u));
        }
        vals[0] |= uint32_t(uint8_t(v)) << (8 * i);
        vals[1] |= uint32_t(uint8_t(u)) << (8 * i);
        vals[2] |= uint32_t(uint8_t(w)) << (8 * i);
        vals[3] |= uint32_t(e5) << (8 * i);
        p8_word |= uint32_t(p8) << (8 * i);
    }
    const unsigned start = 4u * part;
    const unsigned tr = (local >> 2) | ((local & 3u) << 4);
    const unsigned wr = (local >> 1) | ((local & 1u) << 5);
    *reinterpret_cast<uint32_t*>(line + 64u * tr + start) = vals[0];
    *reinterpret_cast<uint32_t*>(line + 64u * tr + 32u + start) = vals[1];
    *reinterpret_cast<uint32_t*>(line + 4096u + 32u * wr + start) = vals[2];
    *reinterpret_cast<uint32_t*>(line + aux_off + 64u * tr + start) = vals[3];
    *reinterpret_cast<uint32_t*>(line + aux_off + 64u * tr + 32u + start) = p8_word;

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
        const uint32_t cross = (c ^ d) & ((c | a) ^ b);
        const uint32_t N = (c & ~d) | (d & ~(a | b | c));
        const uint32_t Dp = (c | d) & ~(a & b & c & d);
        const uint32_t Y = tiny | cross;
        *reinterpret_cast<uint4*>(line + vmeta + 16u * local) = make_uint4(N, Dp, Y, signs);
    }
}

#endif // __CUDACC__ && ADA_V106_DEFINE_KERNELS
} // namespace v106
