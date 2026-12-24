// SPDX-License-Identifier: ISC
// V110: High-Leverage Structural Speedups against retained 175 W champion V106_SPREAD_P8HOIST:
//  - V110_BASE_P8HOIST: PRIMARY +0.00% BASELINE (= verbatim V106_SPREAD_P8HOIST, 13 LDS.128, 6 LDGSTS, folded_tile).
//  - V110_FAST_S3:      Warp-uniform no_d & no_e & no_tiny S3 fast path (-80 hot INT/ALU insts, PRMT=16)
//                       + Dp-free HOIST=2 (ap0+ap1 = 6 live regs instead of 8, 10 hot LDS.128).
//  - V110_SLIM_OVL:     9,216 B/side hot stride (5 LDGSTS, moving 1.07%-read PACK8 to __ldg L1/L2),
//                       S1[0]/S1[1] ping-pong inside unused enc[2..3] +32/+48 bytes (0 B extra SMEM, 3 CTAs/SM),
//                       cp.async(s+1) overlapped 100% behind j=3 a2_tri (2 BAR.SYNC), + SP25 25x1 snake (-57% DRAM).
//  - V110_TURBO:        Full fusion of V110_FAST_S3 + V110_SLIM_OVL.
//  - V110_AHEAD3CTA:    Retained 245 W iso-clock comparator (BF16 AHEAD, 0 fb).
//  - CTRL_319:          Immutable Step 1 correctness oracle only.
#pragma once
#include <cstdint>
#include "ada_v100_kernels.cuh"

namespace v110 {

constexpr size_t STRIDE_BASE = 11264u;  // V+U(4096) + W(2048) + E5M2+PACK8(4096) + S1(1024)
constexpr size_t STRIDE_SLIM =  9216u;  // V+U(4096) + W(2048) + E5M2_wr(2048) + S1(1024); PACK8 in separate flat [ROWS][4096]
constexpr size_t SMEM_BASE   = 24960u;  // enc(16640) + aux(8320); +1024 reserved -> 26,112 B x 3 = 78,336 B <= 102,400 B (3 CTAs/SM)

template<int V> struct JTag { static constexpr int value = V; };

enum Arm : int {
    ARM_BASE_P8HOIST = 0, // PRIMARY +0.00% BASELINE (= V106_SPREAD_P8HOIST)
    ARM_FAST_S3      = 1, // Warp-uniform FAST_S3 + Dp-free HOIST=2 (10 LDS.128)
    ARM_SLIM_OVL     = 2, // 9,216 B/side + PACK8 __ldg + S1[2] overlap + SP25
    ARM_TURBO        = 3, // FAST_S3 + HOIST=2 + SLIM_OVL + SP25
    ARM_AHEAD3CTA    = 4, // 245 W iso-clock comparator
    ARM_319          = 5  // immutable Step 1 oracle / legacy control
};

#if defined(__CUDACC__) && defined(ADA_V110_DEFINE_KERNELS)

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
        "@d0 bra V110D0;\n\t"
        "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
        "V110D0: @d1 bra V110D1;\n\t"
        "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
        "V110D1: \n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
        "@e0 bra V110H0;\n\t"
        "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
        "bra V110N0;\n\t"
        "V110H0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
        "V110N0: @e1 bra V110H1;\n\t"
        "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
        "bra V110N1;\n\t"
        "V110H1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
        "V110N1: \n\t"
        "mov.b32 %0,m0;\n\t"
        "mov.b32 %1,m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair),
          "r"(a.b[0]), "r"(a.b[1]), "r"(a.b[2]),
          "r"(b0.b[0]), "r"(b0.b[1]), "r"(b0.b[2]),
          "r"(b1.b[0]), "r"(b1.b[1]), "r"(b1.b[2]));
}

// Fast-path B5 classifier (warp_fast == 1: no_d & no_e & no_tiny):
// Only 7 inputs (apDp, b0.Dp, b1.Dp, tiny0, tiny1 dead -> 0 spill with HOIST=2, 8 hot insts!).
__device__ __forceinline__ void pending_pair_fast(
    uint32_t aN, uint32_t aY,
    uint32_t b0N, uint32_t b0Y, uint32_t b1N, uint32_t b1Y,
    uint32_t pair, uint32_t& mask0, uint32_t& mask1) {
    asm volatile(
        "{\n\t"
        ".reg .b32 mag, cut, m0, m1;\n\t"
        ".reg .pred c0, c1;\n\t"
        "abs.f16x2 mag,%2;\n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "and.b32 m0,%4,%6;\n\t"
        "and.b32 m1,%4,%8;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "lop3.b32 %0,%3,%5,m0,0xe8;\n\t"
        "lop3.b32 %1,%3,%7,m1,0xe8;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair), "r"(aN), "r"(aY), "r"(b0N), "r"(b0Y), "r"(b1N), "r"(b1Y));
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

__device__ __forceinline__ uint32_t tri_end_ctrl(int32_t low, int32_t high, int32_t neg_j, uint32_t clip) {
    int32_t nrc;
    asm volatile("mad.lo.s32 %0,%1,-256,-256;" : "=r"(nrc) : "r"(int32_t(clip)));
    const long long q = 3932160ll * high + 256ll * low + (long long)neg_j * nrc;
    const int32_t u = int32_t(q >> 32);
    const uint32_t v = uint32_t(q) & uint32_t(nrc);
    return __float_as_uint(__fmaf_rz(__uint2float_rn(v), 0x1p-32f, __int2float_rn(u)));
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

// Exact L1/L2 __ldg PACK8_V106 anchor fallback for SLIM_OVL (flat row-major [ROWS][4096]).
template<bool COUNT_FB>
__device__ __forceinline__ uint32_t pack8_fallback_d_glob(
    const uint8_t* __restrict__ p8_a_row, const uint8_t* __restrict__ p8_b_col, uint32_t* fb_count) {
    if constexpr (COUNT_FB) {
        if (fb_count) atomicAdd(fb_count, 1u);
    }
    int best_d = 0;
#pragma unroll 1
    for (unsigned k = 0u; k < 32u; ++k) {
        const uint32_t xa = __ldg(p8_a_row + k);
        const uint32_t xb = __ldg(p8_b_col + k);
        const int d = int(xa >> 4) + int(xb >> 4) - 19;
        if (d > best_d) best_d = d;
    }
    return uint32_t(best_d);
}

// Verbatim V106 single-site fallback (SMEM PACK8 for BASE/FAST_S3, __ldg PACK8 via CTA-uniform tc_base + cmem p8_a/p8_b for SLIM_OVL/TURBO).
template<bool SLIM_OVL, bool COUNT_FB>
__device__ __forceinline__ void patch_all_e5m2_tops_once(
    uint32_t da0, uint32_t db0, uint32_t tc_base,
    const uint8_t* __restrict__ p8_a, const uint8_t* __restrict__ p8_b, int s,
    uint32_t* fb_count,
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
                    uint32_t d_raw;
                    if constexpr (SLIM_OVL) {
                        uint32_t tid;
                        asm("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        const uint32_t r   = (tc_base & 0xfffu) + ((tid & 0xdcu) >> 2) + ((slot & 1) ? 8u : 0u);
                        const uint32_t col = (tc_base >> 12) + (tid & 0x20u) + ((tid & 3u) << 1) + unsigned(slot >> 1) * 8u + unsigned(c);
                        d_raw = pack8_fallback_d_glob<COUNT_FB>(
                            p8_a + ((size_t(r) << 12) + (unsigned(s) << 5)),
                            p8_b + ((size_t(col) << 12) + (unsigned(s) << 5)), fb_count);
                    } else {
                        const uint32_t a_base = da0 + ((slot & 1) ? 160u : 32u);
                        const uint32_t b_base = db0 + unsigned(slot >> 1) * 128u + 32u;
                        d_raw = pack8_fallback_d_smem<COUNT_FB>(
                            a_base, b_base + (c ? 1040u : 0u), fb_count);
                    }
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t;
    }
}

// =========================================================================
// Ultra-compact PACK8_V106 replay:
//  - SLIM_OVL == false: SMEM aux[... + 32] (29 insts, identical to V106).
//  - SLIM_OVL == true:  CTA-uniform tc_base (UR, 0 vector regs!) + raw cmem p8_a/p8_b (0 vector regs!) + S2R tid!
// =========================================================================
template<bool SLIM_OVL, bool XRAY, int ROW_OFF, int COL_OFF>
__device__ __forceinline__ void replay_pack8_v110(
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob, uint32_t tc_base,
    const uint8_t* __restrict__ p8_a, const uint8_t* __restrict__ p8_b, int s,
    uint32_t tiny0, uint32_t tiny1,
    uint32_t sa, uint32_t sb0, uint32_t sb1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, int32_t& lo0, int32_t& lo1,
    uint32_t (&xc)[6]) {
    if constexpr (!SLIM_OVL) {
        while (m0 | m1) {
            if constexpr (XRAY) ++xc[5];
            asm volatile(
                "{\n\t"
                ".reg .pred choose,tiny,neg;\n\t"
                ".reg .u32 clip,idx,clear,bit,aptr,bptr,xa,xb,ea,eb,ma,mb,sh,p,z,tm,sb;\n\t"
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
                "selp.b32 tm,%12,%11,choose;\n\t"
                "selp.b32 sb,%15,%14,choose;\n\t"
                "setp.eq.s32 tiny,0,0; lop3.and.b32 _|tiny,tm,bit,0,0xc0,tiny;\n\t"
                "setp.eq.s32 neg,0,0;  lop3.and.b32 _|neg,%13,sb,bit,0x28,neg;\n\t"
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
                  "r"(tiny0), "r"(tiny1), "r"(sa), "r"(sb0), "r"(sb1)
                : "memory");
        }
    } else {
        while (m0 | m1) {
            if constexpr (XRAY) ++xc[5];
            const bool choose = (m1 > m0);
            uint32_t idx;
            asm("bfind.u32 %0, %1;" : "=r"(idx) : "r"(m0 | m1));
            const uint32_t tid = threadIdx.x;
            const uint32_t r   = (tc_base & 0xfffu) + ((tid & 0xdcu) >> 2);
            const uint32_t col = (tc_base >> 12) + (tid & 0x20u) + ((tid & 3u) << 1) + (choose ? 1u : 0u);
            const uint32_t sk  = (unsigned(s) << 5) | idx;
            const uint32_t xa  = __ldg(p8_a + ((size_t(r) << 12) + sk + unsigned(ROW_OFF)));
            const uint32_t xb  = __ldg(p8_b + ((size_t(col) << 12) + sk + unsigned(COL_OFF)));
            asm volatile(
                "{\n\t"
                ".reg .pred ch,tiny,neg;\n\t"
                ".reg .u32 clip,clear,bit,ea,eb,ma,mb,sh,p,z,tm,sb;\n\t"
                "setp.ne.u32 ch,%14,0;\n\t"
                "selp.b32 clip,%7,%6,ch;\n\t"
                "bmsk.clamp.b32 clear,0,%8;\n\t"
                "add.u32 bit,clear,1;\n\t"
                "@ch and.b32 %1,%1,clear;\n\t"
                "@!ch and.b32 %0,%0,clear;\n\t"
                "selp.b32 tm,%10,%9,ch;\n\t"
                "selp.b32 sb,%13,%12,ch;\n\t"
                "setp.eq.s32 tiny,0,0; lop3.and.b32 _|tiny,tm,bit,0,0xc0,tiny;\n\t"
                "setp.eq.s32 neg,0,0;  lop3.and.b32 _|neg,%11,sb,bit,0x28,neg;\n\t"
                "shr.u32 ea,%4,4;\n\t"
                "shr.u32 eb,%5,4;\n\t"
                "and.b32 ma,%4,15;\n\t"
                "and.b32 mb,%5,15;\n\t"
                "add.u32 sh,ea,eb;\n\t"
                "mul.lo.u32 p,ma,mb;\n\t"
                "shl.b32 p,p,sh;\n\t"
                "lop3.b32 z,p,clip,0,0x30;\n\t"
                "@!tiny sub.u32 z,z,p;\n\t"
                "@neg neg.s32 z,z;\n\t"
                "@ch add.u32 %3,%3,z;\n\t"
                "@!ch add.u32 %2,%2,z;\n\t"
                "}"
                : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1)
                : "r"(xa), "r"(xb), "r"(clip0), "r"(clip1), "r"(idx),
                  "r"(tiny0), "r"(tiny1), "r"(sa), "r"(sb0), "r"(sb1),
                  "r"(choose ? 1u : 0u));
        }
    }
}

// Standard (BASE / SLIM_OVL / AHEAD3CTA) a2_tri
template<bool USE_E5M2, bool SLIM_OVL, bool XRAY, int ROW_OFF, int COL_OFF>
__device__ __forceinline__ void a2_tri_std(
    bool early_hi, uint32_t da, uint32_t db, uint32_t oa, uint32_t ob, uint32_t rc_pack,
    const uint8_t* __restrict__ p8_a, const uint8_t* __restrict__ p8_b, int s,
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
        replay_pack8_v110<SLIM_OVL, XRAY, ROW_OFF, COL_OFF>(
            da, db, oa, ob, rc_pack, p8_a, p8_b, s,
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

    p0 = tri_end_ctrl(lo0, hi0, pre0, clip0);
    p1 = tri_end_ctrl(lo1, hi1, pre1, clip1);
}

// =========================================================================
// FAST_S3 a2_tri: Warp-uniform no_d & no_e & no_tiny specialization + Dp-free HOIST=2 (10 LDS.128, 0 spill)!
// =========================================================================
template<bool SLIM_OVL, bool XRAY, int ROW_OFF, int COL_OFF>
__device__ __forceinline__ void a2_tri_fast_s3(
    bool warp_fast, bool early_hi,
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob, uint32_t ap_dp_addr, uint32_t rc_pack,
    const uint8_t* __restrict__ p8_a, const uint8_t* __restrict__ p8_b, int s,
    uint32_t apN, uint32_t apY, uint32_t apS,
    const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1,
    uint32_t (&xc)[6]) {
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    uint32_t e0, e1, mx;
    const uint32_t cut = (tops >> 3) + 0x3b003b00u;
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

    uint32_t m0, m1, tiny0 = 0u, tiny1 = 0u;
    if (__builtin_expect(warp_fast, 1)) {
        pending_pair_fast(apN, apY, bp0.b[0], bp0.b[2], bp1.b[0], bp1.b[2], pair, m0, m1);
    } else {
        uint32_t apDp;
        asm("ld.shared.u32 %0, [%1];" : "=r"(apDp) : "r"(ap_dp_addr) : "memory");
        ExpPlanes ap_full;
        ap_full.b[0] = apN; ap_full.b[1] = apDp; ap_full.b[2] = apY; ap_full.b[3] = apS; ap_full.nz = 0u;
        pending_pair_ctrl(ap_full, bp0, bp1, pair, m0, m1);
        const uint32_t ta = apY & ~apDp;
        tiny0 = ta | (bp0.b[2] & ~bp0.b[1]);
        tiny1 = ta | (bp1.b[2] & ~bp1.b[1]);
    }
    m0 = s1_peel(m0, tiny0, apS, bp0.b[3], clip0, lo0);
    m1 = s1_peel(m1, tiny1, apS, bp1.b[3], clip1, lo1);

    replay_pack8_v110<SLIM_OVL, XRAY, ROW_OFF, COL_OFF>(
        da, db, oa, ob, rc_pack, p8_a, p8_b, s,
        tiny0, tiny1, apS, bp0.b[3], bp1.b[3],
        clip0, clip1, m0, m1, lo0, lo1, xc);

    p0 = tri_end_ctrl(lo0, hi0, pre0, clip0);
    p1 = tri_end_ctrl(lo1, hi1, pre1, clip1);
}

template<bool USE_SP25>
__device__ __forceinline__ void v110_epilogue(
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
        const auto tile = USE_SP25 ? v100::single_pass_tile(out_cta) : v100::folded_tile(out_cta);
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
__device__ __forceinline__ void v110_flush_xray(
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
// V110 Unified 24,960 B 3-CTA SM89 Kernel:
//  - MODE=0, FAST_S3=0, SLIM_OVL=0: V110_BASE_P8HOIST (verbatim V106_SPREAD_P8HOIST)
//  - MODE=1, FAST_S3=1, SLIM_OVL=0: V110_FAST_S3      (warp-uniform FAST_S3 + Dp-free HOIST=2)
//  - MODE=1, FAST_S3=0, SLIM_OVL=1: V110_SLIM_OVL     (9,216 B/side + PACK8 __ldg + S1[2] overlap + SP25)
//  - MODE=1, FAST_S3=1, SLIM_OVL=1: V110_TURBO        (FAST_S3 + Dp-free HOIST=2 + SLIM_OVL + SP25)
//  - MODE=2, FAST_S3=0, SLIM_OVL=0: V110_AHEAD3CTA    (BF16 245 W comparator)
// =========================================================================
template<int MODE, bool FAST_S3, bool SLIM_OVL, bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 3) v110_scan_3cta(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint8_t* __restrict__ p8_a,
    const uint8_t* __restrict__ p8_b,
    const uint32_t* __restrict__ tiny_a,
    const uint32_t* __restrict__ tiny_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    __shared__ __align__(128) uint8_t enc[4][130][32];       // 16,640 B (0..1: V+U, 2..3: W + S1[0](+32) + S1[1](+48))
    __shared__ __align__(128) uint16_t aux[130][32];         //  8,320 B (E5M2+PACK8 or E5M2_wr; total 24,960 B -> 3 CTAs/SM)

    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t enc_base = smem_addr(enc);
    const uint32_t aux_base = smem_addr(aux);
    const uint32_t delta_s1 = enc_base + 8352u - aux_base;
    constexpr size_t PANEL_STRIDE = SLIM_OVL ? STRIDE_SLIM : STRIDE_BASE;

    uint32_t da0, db0, pc, pd, rc_pack = 0u;
    const uint32_t* tiny_a_base = nullptr;
    const uint32_t* tiny_b_base = nullptr;
    {
        const unsigned row0 = wr * 16u + g, col0 = 64u + wc * 32u + 2u * t;
        const unsigned rA = 16u * row0 + 1024u * (row0 & 3u) + aux_base + (SLIM_OVL ? delta_s1 : 0u);
        const unsigned rB = 16u * col0 + 1024u * (col0 & 3u) + aux_base + 3136u + (SLIM_OVL ? delta_s1 : 0u);
        asm volatile("mov.u32 %0,%1;" : "=r"(da0) : "r"(rA));
        asm volatile("mov.u32 %0,%1;" : "=r"(db0) : "r"(rB));
        const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
        const auto tc = SLIM_OVL ? v100::single_pass_tile(cta) : v100::folded_tile(cta);
        if constexpr (SLIM_OVL) {
            // 100% CTA-uniform -> Ada SM89 places tc_base in UR (0 vector R registers!)
            rc_pack = (tc.row * 64u) | ((tc.col * 64u) << 12);
        }
        if constexpr (FAST_S3) {
            tiny_a_base = tiny_a + size_t(tc.row) * 128u;
            tiny_b_base = tiny_b + size_t(tc.col) * 128u;
        }
        const unsigned tile = side ? tc.col : tc.row;
        const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
        const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);
        const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
        const unsigned ww = xy + 1024u * (tx & 2u);
        const unsigned src = tile * unsigned(128u * PANEL_STRIDE) + kline;
        const unsigned px = src | (side << 31);
        const unsigned py = (qa << 19) | (qb << 10) | ww;
        asm volatile("mov.u32 %0,%1;" : "=r"(pc) : "r"(px));
        asm volatile("mov.u32 %0,%1;" : "=r"(pd) : "r"(py));
    }

    auto issue_all = [&](int step, uint32_t s1_ping) {
        uint32_t pc_l = pc, pd_l = pd, s1_l = s1_ping;
        int st_l = step;
        if constexpr (SLIM_OVL) asm volatile("" : "+r"(pc_l), "+r"(pd_l), "+r"(st_l), "+r"(s1_l) :: "memory");
        const uint8_t* panel = (pc_l >> 31) ? pack_b : pack_a;
        const uint8_t* base = panel + (size_t(pc_l & 0x0fffffffu) + size_t(st_l) * PANEL_STRIDE);
        const unsigned ww = pd_l & 0x3fffu;
        const unsigned xy = ww - 64u * (pc_l & 32u);
        const unsigned ws = ww + 64u * (pc_l & 16u);
        const unsigned de = enc_base + xy;
        const unsigned dw = enc_base + 8320u;
        cp_async16(de, base);
        cp_async16(de + 2080u, base + 2048u);
        cp_async16(dw + ww, base + 4096u);
        if constexpr (SLIM_OVL) {
            // 5 LDGSTS total (-18.2% traffic): E5M2_wr (2048 B/side) -> aux+ww, S1 (1024 B/side) -> dw+ws+32+s1_l
            cp_async16(aux_base + ww, base + 6144u);
            if (!(pc_l & 1024u)) cp_async16(dw + ws + 32u + s1_l, base + 8192u);
        } else {
            const unsigned dt = aux_base + xy;
            cp_async16(dt, base + 6144u);
            cp_async16(dt + 2080u, base + 8192u);
            if (!(pc_l & 1024u)) cp_async16(dw + ws + 32u, base + 10240u);
        }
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

    // For SLIM_OVL: prime s=0 before loop (S1[0] at +32)
    if constexpr (SLIM_OVL) {
        uint32_t ck_t = 0; (void)ck_t;
        if constexpr (XRAY) ck_t = xclock();
        issue_all(0, 0u);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (XRAY) xc[0] += xclock() - ck_t;
    }

    for (int s = 0; s < 128; ++s) {
        uint32_t ck_iter = 0, ck_t = 0; (void)ck_iter; (void)ck_t;
        if constexpr (XRAY) ck_iter = xclock();

        const unsigned qa = (pd >> 19) & 0x1ff0u, qb = (pd >> 10) & 0xff0u;
        const unsigned aux_a = aux_base + qa, aux_b = aux_base + 4160u + qb;
        const unsigned av = enc_base + qa, bv = enc_base + 4160u + qb;
        const unsigned aw = enc_base + 8320u + qa, bw = enc_base + 12480u + qb;
        const uint32_t s1_off = SLIM_OVL ? ((unsigned(s) & 1u) << 4) : delta_s1;

        if constexpr (!SLIM_OVL) {
            if constexpr (XRAY) ck_t = xclock();
            issue_all(s, 0u);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if constexpr (XRAY) xc[0] += xclock() - ck_t;
        }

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
                patch_all_e5m2_tops_once<SLIM_OVL, COUNT_FB>(
                    da0, db0, rc_pack, p8_a, p8_b, s,
                    fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
            }
            if constexpr (XRAY) xc[1] += xclock() - ck_t;

            if constexpr (!FAST_S3) {
                const ExpPlanes ap0_h = a2p(da0 + s1_off);
                const uint32_t ta0_h = ap0_h.b[2] & ~ap0_h.b[1];

                auto step_std = [&](auto jtag) {
                    constexpr int j = decltype(jtag)::value;
                    constexpr int COL_OFF = j * 32768;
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

                    // For SLIM_OVL: right after j==3 IMMA, V/U/W/E5M2 are 100% dead ->
                    // branchless sync & launch cp.async(s_next) into V/U/W/E5M2 + S1[(s+1)&1]
                    // overlapped behind BOTH j==3 a2_tri(ap0) & a2_tri(ap1) (~1,000 cyc total)!
                    if constexpr (SLIM_OVL && j == 3) {
                        if constexpr (XRAY) ck_t = xclock();
                        const int s_next = (s < 127) ? (s + 1) : 127;
                        __syncthreads();
                        issue_all(s_next, (unsigned(s + 1) & 1u) << 4);
                        if constexpr (XRAY) xc[0] += xclock() - ck_t;
                    }

                    if constexpr (XRAY) ck_t = xclock();
                    const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : (j == 2 ? t4 : t6));
                    const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : (j == 2 ? t5 : t7));
                    const ExpPlanes bp0 = a2p(db0 + unsigned(j) * 128u + s1_off);
                    const ExpPlanes bp1 = a2p(db0 + unsigned(j) * 128u + 1040u + s1_off);
                    const uint32_t tb0 = bp0.b[2] & ~bp0.b[1];
                    const uint32_t tb1 = bp1.b[2] & ~bp1.b[1];
                    a2_tri_std<true, SLIM_OVL, XRAY, 0, COL_OFF>(false, da0, db0, 0u, unsigned(j) * 128u, rc_pack,
                        p8_a, p8_b, s,
                        ap0_h, bp0, bp1, ta0_h, tb0, tb1, pair0,
                        prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                    const ExpPlanes ap1 = a2p(da0 + 128u + s1_off);
                    a2_tri_std<true, SLIM_OVL, XRAY, 32768, COL_OFF>(j == 0, da0, db0, 128u, unsigned(j) * 128u, rc_pack,
                        p8_a, p8_b, s,
                        ap1, bp0, bp1, ap1.b[2] & ~ap1.b[1], tb0, tb1, pair1,
                        prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                    if constexpr (XRAY) xc[3] += xclock() - ck_t;
                };
                step_std(JTag<0>{});
                step_std(JTag<1>{});
                step_std(JTag<2>{});
                step_std(JTag<3>{});
            } else {
                // V110 FAST_S3 + Dp-free HOIST=2 (10 LDS.128, 0 spill):
                const ExpPlanes ap0_raw = a2p(da0 + s1_off);
                const ExpPlanes ap1_raw = a2p(da0 + 128u + s1_off);
                const uint32_t ap0N = ap0_raw.b[0], ap0Y = ap0_raw.b[2], ap0S = ap0_raw.b[3];
                const uint32_t ap1N = ap1_raw.b[0], ap1Y = ap1_raw.b[2], ap1S = ap1_raw.b[3];

                // 2 CTA-uniform LDGs (UR pointers -> 0 vector regs, 0 tile division in K32).
                const uint32_t ta_has = (__ldg(tiny_a_base + unsigned(s)) >> wr) & 1u;
                const uint32_t tb_bits = (__ldg(tiny_b_base + unsigned(s)) >> (wc * 4u)) & 0xfu;

                auto step_fast = [&](auto jtag) {
                    constexpr int j = decltype(jtag)::value;
                    constexpr int COL_OFF = j * 32768;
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

                    if constexpr (SLIM_OVL && j == 3) {
                        if constexpr (XRAY) ck_t = xclock();
                        const int s_next = (s < 127) ? (s + 1) : 127;
                        __syncthreads();
                        issue_all(s_next, (unsigned(s + 1) & 1u) << 4);
                        if constexpr (XRAY) xc[0] += xclock() - ck_t;
                    }

                    if constexpr (XRAY) ck_t = xclock();
                    const float m01 = fmaxf(fabsf(__uint_as_float(prev[j][0])), fabsf(__uint_as_float(prev[j][1])));
                    const float m23 = fmaxf(fabsf(__uint_as_float(prev[j][2])), fabsf(__uint_as_float(prev[j][3])));
                    const bool no_d_j = __all_sync(0xffffffffu, fmaxf(m01, m23) < 32768.0f);
                    const bool warp_fast = no_d_j && (ta_has == 0u) && (((tb_bits >> j) & 1u) == 0u);

                    const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : (j == 2 ? t4 : t6));
                    const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : (j == 2 ? t5 : t7));
                    const ExpPlanes bp0 = a2p(db0 + unsigned(j) * 128u + s1_off);
                    const ExpPlanes bp1 = a2p(db0 + unsigned(j) * 128u + 1040u + s1_off);

                    a2_tri_fast_s3<SLIM_OVL, XRAY, 0, COL_OFF>(warp_fast, false,
                        da0, db0, 0u, unsigned(j) * 128u, da0 + s1_off + 4u, rc_pack,
                        p8_a, p8_b, s,
                        ap0N, ap0Y, ap0S, bp0, bp1, pair0,
                        prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                    a2_tri_fast_s3<SLIM_OVL, XRAY, 32768, COL_OFF>(warp_fast, j == 0,
                        da0, db0, 128u, unsigned(j) * 128u, da0 + 128u + s1_off + 4u, rc_pack,
                        p8_a, p8_b, s,
                        ap1N, ap1Y, ap1S, bp0, bp1, pair1,
                        prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                    if constexpr (XRAY) xc[3] += xclock() - ck_t;
                };
                step_fast(JTag<0>{});
                step_fast(JTag<1>{});
                step_fast(JTag<2>{});
                step_fast(JTag<3>{});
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
                a2_tri_std<false, false, XRAY, 0, 0>(false, da0, db0, 0u, unsigned(j) * 128u, 0u,
                    nullptr, nullptr, 0,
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
                a2_tri_std<false, false, XRAY, 0, 0>(j == 0, da0, db0, 128u, unsigned(j) * 128u, 0u,
                    nullptr, nullptr, 0,
                    ap1, bp0, bp1, ap1.b[2] & ~ap1.b[1], tb0, tb1, cur.pair1,
                    prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;
                if (j < 3) cur = nxt;
            }
        }

        if constexpr (SLIM_OVL) {
            if constexpr (XRAY) ck_t = xclock();
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if constexpr (XRAY) xc[0] += xclock() - ck_t;
        } else {
            __syncthreads();
        }
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }

    v110_flush_xray<XRAY>(xc, lane, diag);
    v110_epilogue<SLIM_OVL>(prev, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// V110 Unified Packer:
//  - SLIM == false: STRIDE_BASE (11,264 B/side, E5M2+PACK8 interleaved) + optional tiny_flags
//  - SLIM == true:  STRIDE_SLIM ( 9,216 B/side, E5M2_wr only) + separate flat p8_out + tiny_flags
// =========================================================================
template<int ROWS, bool SLIM>
__global__ void __maxnreg__(36) v110_pack(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ p8_out,
    uint32_t* __restrict__ tiny_flags) {
    static_assert(ROWS == 1600 || ROWS == 10240);
    constexpr bool IS_A = (ROWS == 1600);
    constexpr unsigned stride = SLIM ? unsigned(STRIDE_SLIM) : unsigned(STRIDE_BASE);
    constexpr unsigned aux_off = 6144u;
    constexpr unsigned vmeta = SLIM ? 8192u : 10240u;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned local = (chunk >> 7) & 63u;
    const size_t panel_s = size_t(chunk >> 13) * 128u + (chunk & 127u);
    uint8_t* line = packed + panel_s * stride;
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
    if constexpr (SLIM) {
        // E5M2_wr (2048 B/side) matches V/W SMEM layout identically under cp_async16(aux_base + ww, base + 6144)!
        *reinterpret_cast<uint32_t*>(line + aux_off + 32u * wr + start) = vals[3];
        reinterpret_cast<uint32_t*>(p8_out)[tid] = p8_word;
    } else {
        *reinterpret_cast<uint32_t*>(line + aux_off + 64u * tr + start) = vals[3];
        *reinterpret_cast<uint32_t*>(line + aux_off + 64u * tr + 32u + start) = p8_word;
    }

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
        if (tiny_flags && tiny != 0u) {
            atomicOr(&tiny_flags[panel_s], 1u << (IS_A ? (local >> 4) : (local >> 3)));
        }
    }
}

#endif // __CUDACC__ && ADA_V110_DEFINE_KERNELS
} // namespace v110
