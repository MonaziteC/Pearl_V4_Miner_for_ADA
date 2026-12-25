// SPDX-License-Identifier: ISC
// V111: Unconditional Zero-Divergence Structural Speedups against retained 175 W champion V106_SPREAD_P8HOIST:
//  - V111_BASE_P8HOIST: PRIMARY +0.00% BASELINE (= verbatim V106_SPREAD_P8HOIST, 3 CTAs/SM, 80 regs, 24,960 B).
//  - V111_I32_END:      Universal Pearl V4 exact 32-bit tri_end_i32 (S32 = shf.r.wrap(15360*hi+lo, e) - neg_j;
//                       cvt.rz.f32.s32(S32) * __uint_as_float((e - 25u) << 23)) at 3 CTAs/SM, 80 regs:
//                       unconditionally cuts 32x IMAD.WIDE, 16x I2FP (-50% XU), 16x IMAD(nrc), 16x LOP3.
//  - V111_B2X_128x64:   128x64 CTA (2x A + 1x B = 37,440 B SMEM, 2 CTAs/SM leaving 25.5 KiB L1, <=128 regs,
//                       13x1 B-reuse snake: 12 full + 1 tail = 2,080 CTAs, -48% GDDR6X B reads, -50% B LDSM/LDS.128,
//                       -50% BAR.SYNC/MAC) fused with I32_END.
//  - V111_E5M2_DB2CTA:  V106 E5M2 + I32_END + cliff-free HOIST=2 (10 LDS.128, <=128 regs) + race-free 2-stage
//                       dynamic SMEM double buffering (49,920 B, 2 CTAs/SM, 1 BAR.SYNC/K32, 100% overlapped S0).
//  - V111_AHEAD3CTA:    Retained 245 W iso-clock comparator (BF16 AHEAD, 0 fb, 3 CTAs/SM).
//  - CTRL_319:          Immutable Step 1 correctness oracle only.
#pragma once
#include <cstdint>
#include "ada_v100_kernels.cuh"

namespace v111 {

constexpr size_t STRIDE     = 11264u; // V+U(4096) + W(2048) + E5M2+PACK8(4096) + S1(1024)
constexpr size_t SMEM_3CTA  = 24960u; // enc(16640) + aux(8320); +1024 -> 26,112 x 3 = 78,336 <= 102,400 (3 CTAs/SM)
constexpr size_t SMEM_B2X   = 37440u; // enc[6](24960) + aux[3](12480); +1024 -> 38,528 x 2 = 77,056 <= 102,400 (2 CTAs/SM, 25.5 KiB L1)
constexpr size_t SMEM_DB2   = 49920u; // 2 x 24,960 B dynamic SMEM; +1024 -> 51,072 x 2 = 102,144 <= 102,400 (2 CTAs/SM)

template<int V> struct JTag { static constexpr int value = V; };

enum Arm : int {
    ARM_BASE_P8HOIST = 0, // PRIMARY +0.00% BASELINE (= V106_SPREAD_P8HOIST)
    ARM_I32_END      = 1, // 3-CTA universal exact 32-bit tri_end_i32
    ARM_B2X_128x64   = 2, // 2-CTA 128x64 2x B-reuse + I32_END
    ARM_E5M2_DB2CTA  = 3, // 2-CTA E5M2 + I32_END + HOIST=2 + 49,920 B DB (1 BAR.SYNC)
    ARM_AHEAD3CTA    = 4, // 245 W iso-clock comparator
    ARM_319          = 5  // immutable Step 1 oracle / legacy control
};

#if defined(__CUDACC__) && defined(ADA_V111_DEFINE_KERNELS)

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

__device__ __forceinline__ ExpPlanes a2p_load(uint32_t addr) {
    ExpPlanes meta;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(meta.b[0]), "=r"(meta.b[1]), "=r"(meta.b[2]), "=r"(meta.b[3]) : "r"(addr) : "memory");
    meta.nz = 0;
    return meta;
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
        "@d0 bra V111D0;\n\t"
        "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
        "V111D0: @d1 bra V111D1;\n\t"
        "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
        "V111D1: \n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
        "@e0 bra V111H0;\n\t"
        "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
        "bra V111N0;\n\t"
        "V111H0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
        "V111N0: @e1 bra V111H1;\n\t"
        "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
        "bra V111N1;\n\t"
        "V111H1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
        "V111N1: \n\t"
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

// Baseline CTRL_319 / V106 64-bit tri_end (3x IMAD.WIDE + 2x I2FP + 1x IMAD + 1x LOP3 + 1x FFMA).
__device__ __forceinline__ uint32_t tri_end_ctrl(int32_t low, int32_t high, int32_t neg_j, uint32_t clip) {
    int32_t nrc;
    asm volatile("mad.lo.s32 %0,%1,-256,-256;" : "=r"(nrc) : "r"(int32_t(clip)));
    const long long q = 3932160ll * high + 256ll * low + (long long)neg_j * nrc;
    const int32_t u = int32_t(q >> 32);
    const uint32_t v = uint32_t(q) & uint32_t(nrc);
    return __float_as_uint(__fmaf_rz(__uint2float_rn(v), 0x1p-32f, __int2float_rn(u)));
}

// Universal Pearl V4 exact 32-bit tri_end (1x IMAD.WIDE + 1x SHF.R.W + 1x IADD3 + 1x I2FP.RZ + 1x FMUL):
// Proof: for all finite Pearl FP8 K=4096 inputs, |prev| <= 12,845,056 < 2^24, e in [128..150] (bit 8 == 0),
// s = e & 31 in [0..22], |S32| = |(15360*high + low) >> s - neg_j| < 2^30 < 2^31.
// Scaling by __uint_as_float((e - 25u) << 23) = 2^(s - 24) shifts out any upper bits of e (= mx >> 7),
// maps S32 == 0 -> +0.0f branchlessly, and runs on Ada SM89's idle 128-wide FP32 pipe.
__device__ __forceinline__ uint32_t tri_end_i32(int32_t low, int32_t high, int32_t neg_j, uint32_t e) {
    uint32_t d_lo, d_hi;
    asm("{\n\t"
        ".reg .s64 d;\n\t"
        "cvt.s64.s32 d, %3;\n\t"
        "mad.wide.s32 d, %2, 15360, d;\n\t"
        "mov.b64 {%0, %1}, d;\n\t"
        "}"
        : "=r"(d_lo), "=r"(d_hi)
        : "r"(high), "r"(low));
    int32_t d_sh;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d_sh) : "r"(d_lo), "r"(d_hi), "r"(e));
    const int32_t s32 = d_sh - neg_j;
    float f;
    asm("cvt.rz.f32.s32 %0, %1;" : "=f"(f) : "r"(s32));
    const float scale = __uint_as_float((e - 25u) << 23);
    return __float_as_uint(f * scale);
}

// Exact SMEM PACK8_V106 anchor d_raw in {0..5}: PACK8_V106 = (ea<<4)|ma -> d = (xa>>4) + (xb>>4) - 19.
template<bool COUNT_FB>
__device__ __forceinline__ uint32_t pack8_fallback_d_smem(uint32_t a_ptr, uint32_t b_ptr, uint32_t* fb_count) {
    if constexpr (COUNT_FB) {
        if (fb_count) atomicAdd(fb_count, 1u);
    }
    int best_d = 0;
#pragma unroll 1
    for (unsigned k = 0u; k < 32u; ++k) {
        uint32_t xa, xb;
        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(xa) : "r"(a_ptr + k) : "memory");
        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(xb) : "r"(b_ptr + k) : "memory");
        const int d = int(xa >> 4) + int(xb >> 4) - 19;
        if (d > best_d) best_d = d;
    }
    return uint32_t(best_d);
}

template<bool COUNT_FB>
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
            uint32_t new_lo = lo_h, new_hi = hi_h;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                const uint32_t cur_h = c ? hi_h : lo_h;
                if (cur_h < 0x3c00u) {
                    const uint32_t a_base = da0 + ((slot & 1) ? 160u : 32u);
                    const uint32_t b_base = db0 + unsigned(slot >> 1) * 128u + 32u;
                    const uint32_t d_raw = pack8_fallback_d_smem<COUNT_FB>(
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

// Single-j fallback for B2X_128x64 (patches 2 half-pair tops = 4 elements via register rotation -> 0 stack frame!).
template<bool COUNT_FB>
__device__ __forceinline__ void patch_pair_e5m2_once(
    uint32_t da0, uint32_t db0, unsigned j_off, uint32_t* fb_count,
    uint32_t& p_lo, uint32_t& p_hi) {
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        uint32_t t = p_lo;
        const uint32_t lo_h = t & 0xffffu;
        const uint32_t hi_h = t >> 16;
        if (lo_h < 0x3c00u || hi_h < 0x3c00u) {
            uint32_t new_lo = lo_h, new_hi = hi_h;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                const uint32_t cur_h = c ? hi_h : lo_h;
                if (cur_h < 0x3c00u) {
                    const uint32_t a_base = da0 + (r ? 160u : 32u);
                    const uint32_t b_base = db0 + j_off + 32u;
                    const uint32_t d_raw = pack8_fallback_d_smem<COUNT_FB>(
                        a_base, b_base + (c ? 1040u : 0u), fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        p_lo = p_hi;
        p_hi = t;
    }
}

// Ultra-compact PACK8_V106 SMEM replay (29 insts, 0 SGXT, identical to V106).
template<bool XRAY>
__device__ __forceinline__ void replay_pack8_smem(
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t tiny0, uint32_t tiny1,
    uint32_t sa, uint32_t sb0, uint32_t sb1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, int32_t& lo0, int32_t& lo1,
    uint32_t (&xc)[6]) {
    while (m0 | m1) {
        if constexpr (XRAY) ++xc[5];
        asm volatile(
            "{\n\t"
            ".reg .pred choose,tiny,neg;\n\t"
            ".reg .u32 clip,idx,clear,bit,aptr,bptr,xa,xb,ea,eb,ma,mb,sh,p,z,tm,sb;\n\t"
            "setp.gt.u32 choose,%1,%0;\n\t"
            "selp.b32 clip,%14,%13,choose;\n\t"
            "bfind.u32 idx,%15;\n\t"
            "bmsk.clamp.b32 clear,0,idx;\n\t"
            "add.u32 aptr,%4,32;\n\t"
            "add.u32 bptr,%5,32;\n\t"
            "add.u32 aptr,aptr,%6;\n\t"
            "add.u32 bptr,bptr,%7;\n\t"
            "@choose add.u32 bptr,bptr,1040;\n\t"
            "add.u32 aptr,aptr,idx; ld.shared.u8 xa,[aptr];\n\t"
            "add.u32 bptr,bptr,idx; ld.shared.u8 xb,[bptr];\n\t"
            "@choose and.b32 %1,%1,clear;\n\t"
            "@!choose and.b32 %0,%0,clear;\n\t"
            "shr.u32 ea,xa,4;\n\t"
            "shr.u32 eb,xb,4;\n\t"
            "add.u32 sh,ea,eb;\n\t"
            "and.b32 ma,xa,15;\n\t"
            "and.b32 mb,xb,15;\n\t"
            "mul.lo.u32 p,ma,mb;\n\t"
            "shl.b32 p,p,sh;\n\t"
            "shl.b32 bit,1,idx;\n\t"
            "selp.b32 tm,%9,%8,choose;\n\t"
            "and.b32 tm,tm,bit;\n\t"
            "setp.ne.u32 tiny,tm,0;\n\t"
            "selp.b32 sb,%12,%11,choose;\n\t"
            "xor.b32 sb,%10,sb;\n\t"
            "and.b32 sb,sb,bit;\n\t"
            "setp.ne.u32 neg,sb,0;\n\t"
            "lop3.b32 z,p,clip,0,0x30;\n\t"
            "@!tiny sub.u32 z,z,p;\n\t"
            "@neg neg.s32 z,z;\n\t"
            "@choose add.u32 %3,%3,z;\n\t"
            "@!choose add.u32 %2,%2,z;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1)
            : "r"(da), "r"(db), "r"(oa), "r"(ob),
              "r"(tiny0), "r"(tiny1),
              "r"(sa), "r"(sb0), "r"(sb1),
              "r"(clip0), "r"(clip1), "r"(m0 | m1)
            : "memory");
    }
}

// Unified a2_tri supporting BASE (tri_end_ctrl) and I32_END (tri_end_i32) + BF16 AHEAD3CTA.
template<bool USE_E5M2, bool USE_I32_END, bool XRAY>
__device__ __forceinline__ void a2_tri_v111(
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
    const uint32_t tiny0 = ta | tb0;
    const uint32_t tiny1 = ta | tb1;
    m0 = s1_peel(m0, tiny0, ap.b[3], bp0.b[3], clip0, lo0);
    m1 = s1_peel(m1, tiny1, ap.b[3], bp1.b[3], clip1, lo1);

    if constexpr (USE_E5M2) {
        replay_pack8_smem<XRAY>(
            da, db, oa, ob,
            tiny0, tiny1, ap.b[3], bp0.b[3], bp1.b[3],
            clip0, clip1, m0, m1, lo0, lo1, xc);
    } else {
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

    if constexpr (USE_I32_END) {
        p0 = tri_end_i32(lo0, hi0, pre0, e0);
        p1 = tri_end_i32(lo1, hi1, pre1, e1);
    } else {
        p0 = tri_end_ctrl(lo0, hi0, pre0, clip0);
        p1 = tri_end_ctrl(lo1, hi1, pre1, clip1);
    }
}

__device__ __forceinline__ void v111_epilogue_tile(
    uint32_t (&prev)[4][4], unsigned tile_row, unsigned tile_col,
    unsigned t, unsigned lane,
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
        uint32_t out_tid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(out_tid) :: "memory");
        const int out_r = int(tile_row) * 4 + int(out_tid / 64u);
        const int out_c = int(tile_col) * 2 + int((out_tid / 32u) & 1u);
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
__device__ __forceinline__ void v111_flush_xray(
    const uint32_t (&xc)[6], unsigned lane, unsigned long long samples_per_warp,
    unsigned long long* __restrict__ diag) {
    if constexpr (XRAY) {
        if (lane == 0u && diag) {
#pragma unroll
            for (int i = 0; i < 6; ++i) atomicAdd(&diag[i], static_cast<unsigned long long>(xc[i]));
            atomicAdd(&diag[6], samples_per_warp);
        }
    }
}

// =========================================================================
// KERNEL 1: 3-CTA 24,960 B (80 regs)
//  - MODE=0: V111_BASE_P8HOIST (verbatim V106_SPREAD_P8HOIST primary baseline)
//  - MODE=1: V111_I32_END      (universal exact 32-bit tri_end_i32)
//  - MODE=2: V111_AHEAD3CTA    (retained 245 W BF16 iso-clock comparator)
// =========================================================================
template<int MODE, bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 3) v111_scan_3cta(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    __shared__ __align__(128) uint8_t enc[4][130][32]; // 16,640 B
    __shared__ __align__(128) uint16_t aux[130][32];   //  8,320 B (total 24,960 B -> 3 CTAs/SM)

    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t enc_base = smem_addr(enc);
    const uint32_t aux_base = smem_addr(aux);
    const uint32_t delta_s1 = enc_base + 8352u - aux_base;
    constexpr bool USE_I32_END = (MODE == 1);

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
        const unsigned src = tile * unsigned(128u * STRIDE) + kline;
        const unsigned px = src | (side << 31);
        const unsigned py = (qa << 19) | (qb << 10) | ww;
        asm volatile("mov.u32 %0,%1;" : "=r"(pc) : "r"(px));
        asm volatile("mov.u32 %0,%1;" : "=r"(pd) : "r"(py));
    }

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
        {
            const uint8_t* panel = (pc >> 31) ? pack_b : pack_a;
            const uint8_t* base = panel + (size_t(pc & 0x0fffffffu) + size_t(s) * STRIDE);
            const unsigned ww = pd & 0x3fffu;
            const unsigned xy = ww - 64u * (pc & 32u);
            const unsigned ws = ww + 64u * (pc & 16u);
            const unsigned de = enc_base + xy;
            const unsigned dw = enc_base + 8320u;
            const unsigned dt = aux_base + xy;
            cp_async16(de, base);
            cp_async16(de + 2080u, base + 2048u);
            cp_async16(dw + ww, base + 4096u);
            cp_async16(dt, base + 6144u);
            cp_async16(dt + 2080u, base + 8192u);
            if (!(pc & 1024u)) cp_async16(dw + ws + 32u, base + 10240u);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        if constexpr (XRAY) xc[0] += xclock() - ck_t;

        if constexpr (MODE == 0 || MODE == 1) {
            uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
            AFrag aq[3];
            int vv0[4] = {}, uu0[4] = {}, mm0[4] = {};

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
                    da0, db0, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
            }
            if constexpr (XRAY) xc[1] += xclock() - ck_t;

            const ExpPlanes ap0_h = a2p_load(da0 + delta_s1);
            const uint32_t ta0_h = ap0_h.b[2] & ~ap0_h.b[1];

            auto step_j = [&](auto jtag) {
                constexpr int j = decltype(jtag)::value;
                int vv[4] = {}, uu[4] = {}, mm[4] = {};
                if constexpr (j == 0) {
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
                const ExpPlanes bp0 = a2p_load(db0 + unsigned(j) * 128u + delta_s1);
                const ExpPlanes bp1 = a2p_load(db0 + unsigned(j) * 128u + 1040u + delta_s1);
                const uint32_t tb0 = bp0.b[2] & ~bp0.b[1];
                const uint32_t tb1 = bp1.b[2] & ~bp1.b[1];
                a2_tri_v111<true, USE_I32_END, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                    ap0_h, bp0, bp1, ta0_h, tb0, tb1, pair0,
                    prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                const ExpPlanes ap1 = a2p_load(da0 + 128u + delta_s1);
                a2_tri_v111<true, USE_I32_END, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    ap1, bp0, bp1, ap1.b[2] & ~ap1.b[1], tb0, tb1, pair1,
                    prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;
            };
            step_j(JTag<0>{});
            step_j(JTag<1>{});
            step_j(JTag<2>{});
            step_j(JTag<3>{});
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
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(out.pair0) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(out.pair1) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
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
                const ExpPlanes bp0 = a2p_load(db0 + unsigned(j) * 128u + delta_s1);
                const ExpPlanes bp1 = a2p_load(db0 + unsigned(j) * 128u + 1040u + delta_s1);
                const uint32_t tb0 = bp0.b[2] & ~bp0.b[1];
                const uint32_t tb1 = bp1.b[2] & ~bp1.b[1];
                const ExpPlanes ap0 = a2p_load(da0 + delta_s1);
                a2_tri_v111<false, false, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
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
                const ExpPlanes ap1 = a2p_load(da0 + 128u + delta_s1);
                a2_tri_v111<false, false, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    ap1, bp0, bp1, ap1.b[2] & ~ap1.b[1], tb0, tb1, cur.pair1,
                    prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;
                if (j < 3) cur = nxt;
            }
        }
        __syncthreads();
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }

    v111_flush_xray<XRAY>(xc, lane, 128ull, diag);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const auto tc = v100::folded_tile(out_cta);
    v111_epilogue_tile(prev, tc.row, tc.col, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// KERNEL 2: V111_B2X_128x64 (2 CTAs/SM, <=128 regs, 0 spill, <16 KiB L0 I-Cache, 37,440 B SMEM + 25.5 KiB L1)
//  - 128x64 CTA: 2x A panels (A0, A1) + 1x B panel (B), grid = 13 x 160 = 2,080 CTAs
//  - 13x1 snake: 112 concurrent CTAs touch <=9 B cols (12.9 MiB) + all A (34.3 MiB) = 47.2 MiB < 48 MiB L2
//  - Rolled 2-iteration j2={0,2} loop (1 swap of prev[0..1]<->prev[2..3] per iter = 16 MOVs/64x64 equiv):
//    fits inside 16 KiB L0 I-Cache, 0 spill, shares B LDSM (-50%) & bp0/bp1 LDS.128 (-50%) across A0 & A1!
//  - Fused with universal exact I32_END!
// =========================================================================
template<bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 2) v111_scan_b2x_128x64(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    // 3 identical 12,480 B side slabs: A0 (enc[0,2]+aux[0]), B (enc[1,3]+aux[1]), A1 (enc[4,5]+aux[2])
    __shared__ __align__(128) uint8_t enc[6][130][32]; // 24,960 B
    __shared__ __align__(128) uint16_t aux[3][65][32]; // 12,480 B (total 37,440 B -> 2 CTAs/SM, 25.5 KiB L1)

    const unsigned cta = blockIdx.x;
    if (cta >= 2080u) return; // 13 row-pairs x 160 B-columns
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t enc_base = smem_addr(enc);
    const uint32_t aux_base = smem_addr(aux);
    const uint32_t delta_s1_0 = enc_base + 8352u - aux_base;
    const uint32_t delta_s1_1 = enc_base + 20832u - (aux_base + 8320u);

    uint32_t da0, db0, pc0, pc1, pd;
    {
        const unsigned row0 = wr * 16u + g, col0 = 64u + wc * 32u + 2u * t;
        const unsigned rA = 16u * row0 + 1024u * (row0 & 3u) + aux_base;
        const unsigned rB = 16u * col0 + 1024u * (col0 & 3u) + aux_base + 3136u;
        asm volatile("mov.u32 %0,%1;" : "=r"(da0) : "r"(rA));
        asm volatile("mov.u32 %0,%1;" : "=r"(db0) : "r"(rB));

        const unsigned col_panel = cta / 13u;
        const unsigned r_raw = cta - col_panel * 13u;
        const unsigned pair_r = (col_panel & 1u) ? (12u - r_raw) : r_raw;
        const unsigned row_panel0 = pair_r * 2u;
        const unsigned row_panel1 = (row_panel0 < 24u) ? (row_panel0 + 1u) : 24u;

        const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
        const unsigned tile0 = side ? col_panel : row_panel0;
        const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
        const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);
        const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
        const unsigned ww = xy + 1024u * (tx & 2u);
        const unsigned src0 = tile0 * unsigned(128u * STRIDE) + kline;
        const unsigned src1 = row_panel1 * unsigned(128u * STRIDE) + kline;
        const unsigned px0 = src0 | (side << 31);
        const unsigned py  = (qa << 19) | (qb << 10) | ww;
        asm volatile("mov.u32 %0,%1;" : "=r"(pc0) : "r"(px0));
        asm volatile("mov.u32 %0,%1;" : "=r"(pc1) : "r"(src1));
        asm volatile("mov.u32 %0,%1;" : "=r"(pd)  : "r"(py));
    }

    uint32_t prev0[4][4] = {};
    uint32_t prev1[4][4] = {};
    uint32_t xc[6] = {};

    for (int s = 0; s < 128; ++s) {
        uint32_t ck_iter = 0, ck_t = 0; (void)ck_iter; (void)ck_t;
        if constexpr (XRAY) ck_iter = xclock();

        // S0: Load A0 + B (6 LDGSTS) + A1 (3 LDGSTS balanced across all 256 threads) — compact pc0/pc1/pd (0 extra regs!)
        if constexpr (XRAY) ck_t = xclock();
        {
            const unsigned side = pc0 >> 31;
            const size_t soff = size_t(s) * STRIDE;
            const uint8_t* b0 = (side ? pack_b : pack_a) + (size_t(pc0 & 0x0fffffffu) + soff);
            const uint8_t* b1 = pack_a + (size_t(pc1) + soff);
            const unsigned ww = pd & 0x3fffu;
            const unsigned xy = ww - 64u * (pc0 & 32u);
            const unsigned ws = ww + 64u * (pc0 & 16u);
            const unsigned line = xy - side * 4160u;
            const unsigned ww_a1 = ww - side * 4160u;
            const unsigned ws_a1 = ws - side * 4160u;
            const bool load_s1 = !(pc0 & 1024u);

            const uint32_t de0 = enc_base + xy;
            const uint32_t dw0 = enc_base + 8320u;
            const uint32_t dt0 = aux_base + xy;
            cp_async16(de0, b0);
            cp_async16(de0 + 2080u, b0 + 2048u);
            cp_async16(dw0 + ww, b0 + 4096u);
            cp_async16(dt0, b0 + 6144u);
            cp_async16(dt0 + 2080u, b0 + 8192u);
            if (load_s1) cp_async16(dw0 + ws + 32u, b0 + 10240u);

            cp_async16(enc_base + 16640u + side * 2080u + line, b1 + side * 2048u);
            cp_async16(aux_base +  8320u + side * 2080u + line, b1 + 6144u + side * 2048u);
            if (side == 0u) cp_async16(enc_base + 20800u + ww_a1, b1 + 4096u);
            else if (load_s1) cp_async16(enc_base + 20800u + ws_a1 + 32u, b1 + 10240u);

            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        if constexpr (XRAY) xc[0] += xclock() - ck_t;

        const unsigned qa = (pd >> 19) & 0x1ff0u, qb = (pd >> 10) & 0xff0u;
        const unsigned aux_a0 = aux_base + qa, aux_b = aux_base + 4160u + qb, aux_a1 = aux_base + 8320u + qa;
        const unsigned av0 = enc_base + qa, bv = enc_base + 4160u + qb, av1 = enc_base + 16640u + qa;
        const unsigned aw0 = enc_base + 8320u + qa, bw = enc_base + 12480u + qb, aw1 = enc_base + 20800u + qa;
        const uint32_t da1 = da0 + 8320u;

        // Load A0 and A1 QMMA/IMMA fragments once per K32!
        if constexpr (XRAY) ck_t = xclock();
        const AFrag ae5_0 = v70_a_matrix<0>(aux_a0);
        const AFrag ae5_1 = v70_a_matrix<0>(aux_a1);
        const AFrag av_00 = v70_a_matrix<0>(av0);
        const AFrag av_01 = v70_a_matrix<32>(av0);
        const AFrag aw_00 = v70_a_matrix<0>(aw0);
        const AFrag av_10 = v70_a_matrix<0>(av1);
        const AFrag av_11 = v70_a_matrix<32>(av1);
        const AFrag aw_10 = v70_a_matrix<0>(aw1);
        if constexpr (XRAY) xc[1] += xclock() - ck_t;

        // Hoist ap0_h0 & ap0_h1 (row 0 of A0 & A1 -> saves 6 LDS.128 while staying well inside 128 regs, 0 spill!)
        const ExpPlanes ap0_h0 = a2p_load(da0 + delta_s1_0);
        const uint32_t ta0_h0 = ap0_h0.b[2] & ~ap0_h0.b[1];
        const ExpPlanes ap0_h1 = a2p_load(da1 + delta_s1_1);
        const uint32_t ta0_h1 = ap0_h1.b[2] & ~ap0_h1.b[1];

        // Rolled 2-step j2={0,2} loop -> 2x smaller I-Cache (<16 KiB!), 0 spill, shares B LDSM & bp0/bp1 across A0 & A1!
#pragma unroll 1
        for (int j2 = 0; j2 < 4; j2 += 2) {
            auto step_sub = [&](auto stag) {
                constexpr int js = decltype(stag)::value;
                const unsigned joff = unsigned(j2 + js) * 128u;

                // S1: 1x B E5M2 LDSM -> 2x E5M2 QMMA (A0 & A1) + warp-vote fallback gate
                if constexpr (XRAY) ck_t = xclock();
                const BFrag be5 = bsingle(aux_b + joff);
                float e0[4] = {}, e1[4] = {};
                e5m2_qmma(ae5_0, be5, e0);
                e5m2_qmma(ae5_1, be5, e1);
                uint32_t t0_lo, t0_hi, t1_lo, t1_hi;
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t0_lo) : "r"(__float_as_uint(e0[0])), "r"(__float_as_uint(e0[1])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t0_hi) : "r"(__float_as_uint(e0[2])), "r"(__float_as_uint(e0[3])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t1_lo) : "r"(__float_as_uint(e1[0])), "r"(__float_as_uint(e1[1])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t1_hi) : "r"(__float_as_uint(e1[2])), "r"(__float_as_uint(e1[3])));

                const uint32_t m_t = min_f16x2(min_f16x2(t0_lo, t0_hi), min_f16x2(t1_lo, t1_hi));
                uint32_t any_fb;
                asm("{ .reg .pred f0,f1,f; .reg .b32 th;\n\t"
                    "mov.b32 th,0x3c003c00;\n\t"
                    "setp.lt.f16x2 f0|f1,%1,th;\n\t"
                    "or.pred f,f0,f1;\n\t"
                    "vote.sync.any.pred f,f,0xffffffff;\n\t"
                    "selp.u32 %0,1,0,f; }"
                    : "=r"(any_fb) : "r"(m_t));
                if (__builtin_expect(any_fb != 0u, 0)) {
                    patch_pair_e5m2_once<COUNT_FB>(da0, db0, joff, fb_count, t0_lo, t0_hi);
                    patch_pair_e5m2_once<COUNT_FB>(da1, db0, joff, fb_count, t1_lo, t1_hi);
                }
                if constexpr (XRAY) xc[1] += xclock() - ck_t;

                // S2: 3x B LDSM -> 6x IMMA (3 for A0 + 3 for A1)
                if constexpr (XRAY) ck_t = xclock();
                int v0[4] = {}, u0[4] = {}, m0[4] = {};
                int v1[4] = {}, u1[4] = {}, m1[4] = {};
                {
                    const BFrag b_v = bsingle(bv + joff);
                    adj_mma8(av_00, b_v, v0);
                    adj_mma8(av_10, b_v, v1);
                }
                {
                    const BFrag b_u = bsingle(bv + 32u + joff);
                    adj_mma8(av_01, b_u, u0);
                    adj_mma8(av_11, b_u, u1);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) { m0[i] = v0[i]; m1[i] = v1[i]; }
                {
                    const BFrag b_w = bsingle(bw + joff);
                    adj_mma8(aw_00, b_w, m0);
                    adj_mma8(aw_10, b_w, m1);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(m0[i]) : "r"(u0[i]));
                    asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(m1[i]) : "r"(u1[i]));
                }
                if constexpr (XRAY) xc[2] += xclock() - ck_t;

                // S3: Load bp0/bp1 ONCE, reuse across ALL 4 a2_tri calls (A0 row0/1 + A1 row0/1)!
                if constexpr (XRAY) ck_t = xclock();
                const ExpPlanes bp0 = a2p_load(db0 + joff + delta_s1_0);
                const ExpPlanes bp1 = a2p_load(db0 + joff + 1040u + delta_s1_0);
                const uint32_t tb0 = bp0.b[2] & ~bp0.b[1];
                const uint32_t tb1 = bp1.b[2] & ~bp1.b[1];

                a2_tri_v111<true, true, XRAY>(false, da0, db0, 0u, joff,
                    ap0_h0, bp0, bp1, ta0_h0, tb0, tb1, t0_lo,
                    prev0[js][0], prev0[js][1], 64 * v0[0], m0[0], 64 * v0[1], m0[1], xc);
                {
                    const ExpPlanes ap1_h0 = a2p_load(da0 + 128u + delta_s1_0);
                    a2_tri_v111<true, true, XRAY>(false, da0, db0, 128u, joff,
                        ap1_h0, bp0, bp1, ap1_h0.b[2] & ~ap1_h0.b[1], tb0, tb1, t0_hi,
                        prev0[js][2], prev0[js][3], 64 * v0[2], m0[2], 64 * v0[3], m0[3], xc);
                }
                a2_tri_v111<true, true, XRAY>(false, da1, db0, 0u, joff,
                    ap0_h1, bp0, bp1, ta0_h1, tb0, tb1, t1_lo,
                    prev1[js][0], prev1[js][1], 64 * v1[0], m1[0], 64 * v1[1], m1[1], xc);
                {
                    const ExpPlanes ap1_h1 = a2p_load(da1 + 128u + delta_s1_1);
                    a2_tri_v111<true, true, XRAY>(false, da1, db0, 128u, joff,
                        ap1_h1, bp0, bp1, ap1_h1.b[2] & ~ap1_h1.b[1], tb0, tb1, t1_hi,
                        prev1[js][2], prev1[js][3], 64 * v1[2], m1[2], 64 * v1[3], m1[3], xc);
                }
                if constexpr (XRAY) xc[3] += xclock() - ck_t;
            };
            step_sub(JTag<0>{});
            step_sub(JTag<1>{});
            // Swap (0,1) <-> (2,3) in-register (after 2 iters, prev0 & prev1 return to exact order!)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t tmp0 = prev0[r][q]; prev0[r][q] = prev0[r + 2][q]; prev0[r + 2][q] = tmp0;
                    uint32_t tmp1 = prev1[r][q]; prev1[r][q] = prev1[r + 2][q]; prev1[r + 2][q] = tmp1;
                }
            }
        }

        __syncthreads();
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }

    // Report cycles per 64x64 half-tile equivalent (256 half-tile slices per CTA)
    v111_flush_xray<XRAY>(xc, lane, 256ull, diag);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const unsigned col_panel = out_cta / 13u;
    const unsigned r_raw = out_cta - col_panel * 13u;
    const unsigned pair_r = (col_panel & 1u) ? (12u - r_raw) : r_raw;
    const unsigned row_panel0 = pair_r * 2u;
    v111_epilogue_tile(prev0, row_panel0, col_panel, t, lane, key, bound, count, hits, digests);
    if (row_panel0 < 24u) {
        v111_epilogue_tile(prev1, row_panel0 + 1u, col_panel, t, lane, key, bound, count, hits, digests);
    }
}

// =========================================================================
// KERNEL 3: V111_E5M2_DB2CTA (2 CTAs/SM, <=128 regs, 49,920 B dynamic SMEM)
//  - Race-free 2-stage double buffering: 1 BAR.SYNC per K32, S0 100% overlapped behind S1+S2+S3!
//  - Cliff-free HOIST=2 (ap0 + ap1 hoisted -> 10 LDS.128) + universal exact I32_END!
// =========================================================================
template<bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 2) v111_scan_e5m2_db2cta(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    extern __shared__ __align__(128) uint8_t dyn_smem[]; // 2 x 24,960 B = 49,920 B -> 2 CTAs/SM

    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t smem_base = smem_addr(dyn_smem);
    constexpr uint32_t STAGE_BYTES = 24960u;
    constexpr uint32_t AUX_OFF     = 16640u;
    constexpr uint32_t DELTA_S1    = 8352u - AUX_OFF; // signed wrap: enc+8352 - (enc+16640) = -8288

    const unsigned row0 = wr * 16u + g, col0 = 64u + wc * 32u + 2u * t;
    const uint32_t da0_base = 16u * row0 + 1024u * (row0 & 3u) + smem_base + AUX_OFF;
    const uint32_t db0_base = 16u * col0 + 1024u * (col0 & 3u) + smem_base + AUX_OFF + 3136u;

    const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
    const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);

    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = v100::folded_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
    const unsigned ww = xy + 1024u * (tx & 2u);
    const unsigned ws = ww + 64u * (kline & 16u);
    const bool load_s1 = !(kline & 1024u);
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE) + kline;

    auto issue_stage = [&](int step, uint32_t stage_off) {
        const uint8_t* base = panel_base + size_t(step) * STRIDE;
        const uint32_t enc_b = smem_base + stage_off;
        const uint32_t aux_b = enc_b + AUX_OFF;
        const uint32_t de = enc_b + xy;
        const uint32_t dw = enc_b + 8320u;
        const uint32_t dt = aux_b + xy;
        cp_async16(de, base);
        cp_async16(de + 2080u, base + 2048u);
        cp_async16(dw + ww, base + 4096u);
        cp_async16(dt, base + 6144u);
        cp_async16(dt + 2080u, base + 8192u);
        if (load_s1) cp_async16(dw + ws + 32u, base + 10240u);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[4][4] = {};
    uint32_t xc[6] = {};

    // Prime stage 0 before K32 loop
    {
        uint32_t ck_t = 0; (void)ck_t;
        if constexpr (XRAY) ck_t = xclock();
        issue_stage(0, 0u);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (XRAY) xc[0] += xclock() - ck_t;
    }

    for (int s = 0; s < 128; ++s) {
        uint32_t ck_iter = 0, ck_t = 0; (void)ck_iter; (void)ck_t;
        if constexpr (XRAY) ck_iter = xclock();

        const uint32_t cur_off = (s & 1) ? STAGE_BYTES : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES;

        // Overlap cp.async(s + 1) into the OTHER stage buffer (100% race-free after previous BAR.SYNC!)
        if (s + 1 < 128) {
            if constexpr (XRAY) ck_t = xclock();
            issue_stage(s + 1, nxt_off);
            if constexpr (XRAY) xc[0] += xclock() - ck_t;
        }

        const uint32_t enc_b = smem_base + cur_off;
        const uint32_t aux_b = enc_b + AUX_OFF;
        const uint32_t aux_a = aux_b + qa, aux_b_ptr = aux_b + 4160u + qb;
        const uint32_t av = enc_b + qa, bv = enc_b + 4160u + qb;
        const uint32_t aw = enc_b + 8320u + qa, bw = enc_b + 12480u + qb;
        const uint32_t da0 = da0_base + cur_off;
        const uint32_t db0 = db0_base + cur_off;

        uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
        AFrag aq[3];
        int vv0[4] = {}, uu0[4] = {}, mm0[4] = {};

        if constexpr (XRAY) ck_t = xclock();
        const AFrag a_e5 = v70_a_matrix<0>(aux_a);
        auto run_e5 = [&](int jj, uint32_t& p_lo, uint32_t& p_hi) {
            float a[4] = {};
            e5m2_qmma(a_e5, bsingle(aux_b_ptr + 128u * unsigned(jj)), a);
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
                da0, db0, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
        }
        if constexpr (XRAY) xc[1] += xclock() - ck_t;

        // Cliff-free HOIST=2 (ap0 + ap1 hoisted -> 10 hot LDS.128, <=128 regs!)
        const ExpPlanes ap0_h = a2p_load(da0 + DELTA_S1);
        const uint32_t ta0_h = ap0_h.b[2] & ~ap0_h.b[1];
        const ExpPlanes ap1_h = a2p_load(da0 + 128u + DELTA_S1);
        const uint32_t ta1_h = ap1_h.b[2] & ~ap1_h.b[1];

        auto step_j = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            int vv[4] = {}, uu[4] = {}, mm[4] = {};
            if constexpr (j == 0) {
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
            const ExpPlanes bp0 = a2p_load(db0 + unsigned(j) * 128u + DELTA_S1);
            const ExpPlanes bp1 = a2p_load(db0 + unsigned(j) * 128u + 1040u + DELTA_S1);
            const uint32_t tb0 = bp0.b[2] & ~bp0.b[1];
            const uint32_t tb1 = bp1.b[2] & ~bp1.b[1];
            a2_tri_v111<true, true, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                ap0_h, bp0, bp1, ta0_h, tb0, tb1, pair0,
                prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
            a2_tri_v111<true, true, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                ap1_h, bp0, bp1, ta1_h, tb0, tb1, pair1,
                prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
            if constexpr (XRAY) xc[3] += xclock() - ck_t;
        };
        step_j(JTag<0>{});
        step_j(JTag<1>{});
        step_j(JTag<2>{});
        step_j(JTag<3>{});

        // SINGLE BAR.SYNC per K32: guarantees both cp.async(s+1) completion and safe reuse of stage cur_off!
        if constexpr (XRAY) ck_t = xclock();
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (XRAY) xc[0] += xclock() - ck_t;
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }

    v111_flush_xray<XRAY>(xc, lane, 128ull, diag);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const auto out_tc = v100::folded_tile(out_cta);
    v111_epilogue_tile(prev, out_tc.row, out_tc.col, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// V111 Unified Packer (identical 11,264 B/side layout shared by ALL 4 E5M2 arms!)
// =========================================================================
template<int ROWS>
__global__ void __maxnreg__(36) v111_pack(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed) {
    static_assert(ROWS == 1600 || ROWS == 10240);
    constexpr bool IS_A = (ROWS == 1600);
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned local = (chunk >> 7) & 63u;
    const size_t panel_s = size_t(chunk >> 13) * 128u + (chunk & 127u);
    uint8_t* line = packed + panel_s * STRIDE;
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    uint32_t vals[4] = {};
    uint32_t p8_word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u, w;
        v100::encode_r240(x, IS_A, v, u, w);
        const uint8_t e5 = v100::encode_e5m2_anchor(x, IS_A);
        const uint8_t exp = (x >> 3) & 0xfu;
        const uint8_t p8 = exp ? uint8_t(((exp - 1u) << 4) | 8u | (x & 7u)) : uint8_t(x & 7u);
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
    *reinterpret_cast<uint32_t*>(line + 6144u + 64u * tr + start) = vals[3];
    *reinterpret_cast<uint32_t*>(line + 6144u + 64u * tr + 32u + start) = p8_word;

    const unsigned base_mask = 1u << (4u * part);
    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        const unsigned e = (x >> 3) & 15u;
        const unsigned bit = base_mask << i;
        if (e < 12u) {
            m0 |= bit;
            if (e < 10u) m1 |= bit;
            if (e < 9u || e < 4u) m2 |= bit;
            if (e < 4u) m1 &= ~bit; // tiny: m2=1, m1=0 -> ta = b[2] & ~b[1]
        }
        if (x & 128u) m3 |= bit;
    }
    const uint32_t b0 = m0 | __shfl_xor_sync(0xffffffffu, m0, 1);
    const uint32_t b1 = m1 | __shfl_xor_sync(0xffffffffu, m1, 1);
    const uint32_t b2 = m2 | __shfl_xor_sync(0xffffffffu, m2, 1);
    const uint32_t b3 = m3 | __shfl_xor_sync(0xffffffffu, m3, 1);
    const uint32_t c0 = b0 | __shfl_xor_sync(0xffffffffu, b0, 2);
    const uint32_t c1 = b1 | __shfl_xor_sync(0xffffffffu, b1, 2);
    const uint32_t c2 = b2 | __shfl_xor_sync(0xffffffffu, b2, 2);
    const uint32_t c3 = b3 | __shfl_xor_sync(0xffffffffu, b3, 2);
    const uint32_t d0 = c0 | __shfl_xor_sync(0xffffffffu, c0, 4);
    const uint32_t d1 = c1 | __shfl_xor_sync(0xffffffffu, c1, 4);
    const uint32_t d2 = c2 | __shfl_xor_sync(0xffffffffu, c2, 4);
    const uint32_t d3 = c3 | __shfl_xor_sync(0xffffffffu, c3, 4);
    if (part == 0u) {
        uint4 out = make_uint4(d0, d1, d2, d3);
        *reinterpret_cast<uint4*>(line + 10240u + 16u * tr) = out;
    }
}

#endif // defined(__CUDACC__) && defined(ADA_V111_DEFINE_KERNELS)
} // namespace v111
