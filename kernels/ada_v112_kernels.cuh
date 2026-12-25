// SPDX-License-Identifier: ISC
// V112: Building on V111's verified RTX 4070 SUPER champions:
//  - V112_BASE_DB2:    NEW PRIMARY +0.00% BASELINE & default live arm (= verbatim V111_E5M2_DB2CTA,
//                      verified V111 175 W champion 6.8371 scan_TMAC/s, 2 CTAs/SM, 49,920 B dyn SMEM, 1 BAR.SYNC).
//  - V112_DB2_PIPE:    2 CTAs/SM, 49,920 B dyn SMEM: shared sh=(e<<23) (-32 hot insts/K32) + zero-cliff 128-reg
//                      software-pipelined IMMA(j+1) & bp(j+1) overlapped with S3 + cp.async.cg scheduled after S1.
//  - V112_DB2_CTRLEND: 2 CTAs/SM, 49,920 B dyn SMEM: exact ablation of V112_DB2_PIPE with tri_end_ctrl (isolates
//                      I32_END FMUL W/GHz under 175 W power wall).
//  - V112_B2X_STAG_DB: 2 CTAs/SM, 49,920 B dyn SMEM (4 x 12,480 B slabs {A0, B0, A1, B1}): 128x64 2x B-reuse
//                      staggered ping-pong DB (1.0 BAR/tile, 100% overlapped S0, full SPREAD + 1x VOTE, HOIST=2,
//                      IMMA(j+1)/bp(j+1) pipeline, shared e<<23, CTA-uniform zero-tail row-24 compute, -48% B DRAM).
//  - V112_I32_OPT:     3 CTAs/SM, 80 regs, 24,960 B static SMEM: upgraded V111_I32_END (245 W / iso-clock champion)
//                      with shared sh=(e<<23) (-32 hot insts/K32) + cp.async.cg.
//  - CTRL_319:         Immutable Step 1 correctness oracle only.
#pragma once
#include <cstdint>
#include "ada_v100_kernels.cuh"

namespace v112 {

constexpr size_t STRIDE    = 11264u; // V+U(4096) + W(2048) + E5M2+PACK8(4096) + S1(1024)
constexpr size_t SMEM_3CTA = 24960u; // enc(16640) + aux(8320); +1024 -> 26,112 x 3 = 78,336 <= 102,400 (3 CTAs/SM)
constexpr size_t SMEM_DB2  = 49920u; // 2 x 24,960 B = 4 x 12,480 B dynamic SMEM; +1024 -> 51,072 x 2 = 102,144 <= 102,400 (2 CTAs/SM)

template<int V> struct JTag { static constexpr int value = V; };

enum Arm : int {
    ARM_BASE_DB2     = 0, // NEW PRIMARY +0.00% BASELINE (= V111_E5M2_DB2CTA, 175 W champion)
    ARM_DB2_PIPE     = 1, // 2-CTA DB + shared e<<23 + IMMA(j+1)/bp(j+1) pipeline + cp.async.cg after S1
    ARM_DB2_CTRLEND  = 2, // 2-CTA DB_PIPE ablation with tri_end_ctrl
    ARM_B2X_STAG_DB  = 3, // 2-CTA 4-slab staggered ping-pong 128x64 + zero-tail row 24 + -48% B DRAM
    ARM_I32_OPT      = 4, // 3-CTA upgraded 245 W / iso-clock champion (shared e<<23 + cp.async.cg)
    ARM_319          = 5  // immutable Step 1 oracle / legacy control
};

#if defined(__CUDACC__) && defined(ADA_V112_DEFINE_KERNELS)

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_ca(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

__device__ __forceinline__ void cp_async16_cg(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

__device__ __forceinline__ BFrag bsingle(uint32_t addr) {
    BFrag b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.v[0]), "=r"(b.v[1]) : "r"(addr) : "memory");
    return b;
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
        "@d0 bra V112D0;\n\t"
        "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
        "V112D0: @d1 bra V112D1;\n\t"
        "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
        "V112D1: \n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
        "@e0 bra V112H0;\n\t"
        "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
        "bra V112N0;\n\t"
        "V112H0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
        "V112N0: @e1 bra V112H1;\n\t"
        "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
        "bra V112N1;\n\t"
        "V112H1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
        "V112N1: \n\t"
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

// Baseline CTRL_319 64-bit tri_end (used for V112_DB2_CTRLEND 175 W power ablation).
__device__ __forceinline__ uint32_t tri_end_ctrl(int32_t low, int32_t high, int32_t neg_j, uint32_t clip) {
    int32_t nrc;
    asm volatile("mad.lo.s32 %0,%1,-256,-256;" : "=r"(nrc) : "r"(int32_t(clip)));
    const long long q = 3932160ll * high + 256ll * low + (long long)neg_j * nrc;
    const int32_t u = int32_t(q >> 32);
    const uint32_t v = uint32_t(q) & uint32_t(nrc);
    return __float_as_uint(__fmaf_rz(__uint2float_rn(v), 0x1p-32f, __int2float_rn(u)));
}

// V111 verbatim 32-bit tri_end (for V112_BASE_DB2 verbatim control).
__device__ __forceinline__ uint32_t tri_end_i32_v111(int32_t low, int32_t high, int32_t neg_j, uint32_t e) {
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

// V112 optimized 32-bit tri_end sharing precomputed sh = (e << 23) from S3a:
// ((e - 25u) << 23) == (e << 23) - 0x0c800000u (exact mod 2^32; eliminates 16x SHF.L + 16x IADD3 per K32).
__device__ __forceinline__ uint32_t tri_end_i32_sh(int32_t low, int32_t high, int32_t neg_j, uint32_t e, uint32_t sh) {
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
    const float scale = __uint_as_float(sh - 0x0c800000u);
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

// Ultra-compact PACK8_V106 SMEM replay (29 insts, 0 SGXT, identical to V106/V111).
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

// END_MODE: 0 = tri_end_ctrl, 1 = tri_end_i32_v111 (verbatim V111), 2 = tri_end_i32_sh (shared sh = e<<23)
template<int END_MODE, bool XRAY>
__device__ __forceinline__ void a2_tri_v112(
    bool early_hi, uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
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
    uint32_t sh0 = 0u, sh1 = 0u;
    if constexpr (END_MODE == 2) {
        // Exact identities: mx[31]==0 (from abs.f16x2), mx[15]==0 -> e0<<23 and (mx & 0x7f800000u) == e1<<23!
        sh0 = e0 << 23;
        sh1 = mx & 0x7f800000u;
        asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
        asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - sh0 - 0x34000000u)));
        asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
        asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - sh1 - 0x34000000u)));
    } else {
        asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
        asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - ((e0 + 104u) << 23))));
        asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
        asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - ((e1 + 104u) << 23))));
    }

    uint32_t m0, m1;
    pending_pair_ctrl(ap, bp0, bp1, pair, m0, m1);
    const uint32_t tiny0 = ta | tb0;
    const uint32_t tiny1 = ta | tb1;
    m0 = s1_peel(m0, tiny0, ap.b[3], bp0.b[3], clip0, lo0);
    m1 = s1_peel(m1, tiny1, ap.b[3], bp1.b[3], clip1, lo1);

    replay_pack8_smem<XRAY>(
        da, db, oa, ob,
        tiny0, tiny1, ap.b[3], bp0.b[3], bp1.b[3],
        clip0, clip1, m0, m1, lo0, lo1, xc);

    if constexpr (END_MODE == 2) {
        p0 = tri_end_i32_sh(lo0, hi0, pre0, e0, sh0);
        p1 = tri_end_i32_sh(lo1, hi1, pre1, e1, sh1);
    } else if constexpr (END_MODE == 1) {
        p0 = tri_end_i32_v111(lo0, hi0, pre0, e0);
        p1 = tri_end_i32_v111(lo1, hi1, pre1, e1);
    } else {
        p0 = tri_end_ctrl(lo0, hi0, pre0, clip0);
        p1 = tri_end_ctrl(lo1, hi1, pre1, clip1);
    }
}

__device__ __forceinline__ void v112_epilogue_tile(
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
__device__ __forceinline__ void v112_flush_xray(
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
// KERNEL 1: 2-CTA 49,920 B Dynamic SMEM Double-Buffered E5M2 (1 BAR.SYNC/K32)
//  - DB_MODE=0: V112_BASE_DB2    (NEW PRIMARY +0.00% BASELINE = verbatim V111_E5M2_DB2CTA)
//  - DB_MODE=1: V112_DB2_PIPE    (shared e<<23 + IMMA(j+1)/bp(j+1) software pipeline + cp.async.cg after S1)
//  - DB_MODE=2: V112_DB2_CTRLEND (V112_DB2_PIPE ablation with tri_end_ctrl)
// =========================================================================
template<int DB_MODE, bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 2) v112_scan_db2cta(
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
    constexpr uint32_t DELTA_S1    = 8352u - AUX_OFF; // signed wrap: -8288
    constexpr bool USE_PIPE = (DB_MODE != 0);
    constexpr int  END_MODE = (DB_MODE == 0) ? 1 : (DB_MODE == 1 ? 2 : 0);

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
        if constexpr (USE_PIPE) {
            cp_async16_cg(de, base);
            cp_async16_cg(de + 2080u, base + 2048u);
            cp_async16_cg(dw + ww, base + 4096u);
            cp_async16_cg(dt, base + 6144u);
            cp_async16_cg(dt + 2080u, base + 8192u);
            if (load_s1) cp_async16_cg(dw + ws + 32u, base + 10240u);
        } else {
            cp_async16_ca(de, base);
            cp_async16_ca(de + 2080u, base + 2048u);
            cp_async16_ca(dw + ww, base + 4096u);
            cp_async16_ca(dt, base + 6144u);
            cp_async16_ca(dt + 2080u, base + 8192u);
            if (load_s1) cp_async16_ca(dw + ws + 32u, base + 10240u);
        }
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

        if constexpr (!USE_PIPE) {
            if (s + 1 < 128) {
                if constexpr (XRAY) ck_t = xclock();
                issue_stage(s + 1, nxt_off);
                if constexpr (XRAY) xc[0] += xclock() - ck_t;
            }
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

        if constexpr (USE_PIPE) {
            // Schedule cp.async.cg(s + 1) AFTER S1's 11x LDSM burst (no SMEM bank conflict with S1, full S3 overlap!)
            if (s + 1 < 128) {
                if constexpr (XRAY) ck_t = xclock();
                issue_stage(s + 1, nxt_off);
                if constexpr (XRAY) xc[0] += xclock() - ck_t;
            }

            // Software-pipelined IMMA(j+1) + bp(j+1) overlapped between row 0 and row 1 of S3!
            int vv_c[4], mm_c[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; mm_c[i] = mm0[i]; }
            ExpPlanes bp0_c = a2p_load(db0 + DELTA_S1);
            ExpPlanes bp1_c = a2p_load(db0 + 1040u + DELTA_S1);

            auto step_pipe = [&](auto jtag) {
                constexpr int j = decltype(jtag)::value;
                const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : (j == 2 ? t4 : t6));
                const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : (j == 2 ? t5 : t7));

                if constexpr (XRAY) ck_t = xclock();
                const uint32_t tb0 = bp0_c.b[2] & ~bp0_c.b[1];
                const uint32_t tb1 = bp1_c.b[2] & ~bp1_c.b[1];
                a2_tri_v112<END_MODE, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                    ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                    prev[j][0], prev[j][1], 64 * vv_c[0], mm_c[0], 64 * vv_c[1], mm_c[1], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;

                int vv_n[4] = {}, uu_n[4] = {}, mm_n[4] = {};
                ExpPlanes bp0_n{}, bp1_n{};
                if constexpr (j < 3) {
                    if constexpr (XRAY) ck_t = xclock();
                    adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j + 1)), vv_n);
                    adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j + 1)), uu_n);
#pragma unroll
                    for (int i = 0; i < 4; ++i) mm_n[i] = vv_n[i];
                    adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j + 1)), mm_n);
#pragma unroll
                    for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm_n[i]) : "r"(uu_n[i]));
                    bp0_n = a2p_load(db0 + unsigned(j + 1) * 128u + DELTA_S1);
                    bp1_n = a2p_load(db0 + unsigned(j + 1) * 128u + 1040u + DELTA_S1);
                    if constexpr (XRAY) xc[2] += xclock() - ck_t;
                }

                if constexpr (XRAY) ck_t = xclock();
                a2_tri_v112<END_MODE, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[j][2], prev[j][3], 64 * vv_c[2], mm_c[2], 64 * vv_c[3], mm_c[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;

                if constexpr (j < 3) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { vv_c[i] = vv_n[i]; mm_c[i] = mm_n[i]; }
                    bp0_c = bp0_n;
                    bp1_c = bp1_n;
                }
            };
            step_pipe(JTag<0>{});
            step_pipe(JTag<1>{});
            step_pipe(JTag<2>{});
            step_pipe(JTag<3>{});
        } else {
            // Verbatim V111_E5M2_DB2CTA control path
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
                a2_tri_v112<END_MODE, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                    ap0_h, bp0, bp1, ta0_h, tb0, tb1, pair0,
                    prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                a2_tri_v112<END_MODE, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    ap1_h, bp0, bp1, ta1_h, tb0, tb1, pair1,
                    prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;
            };
            step_j(JTag<0>{});
            step_j(JTag<1>{});
            step_j(JTag<2>{});
            step_j(JTag<3>{});
        }

        // SINGLE BAR.SYNC per K32
        if constexpr (XRAY) ck_t = xclock();
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (XRAY) xc[0] += xclock() - ck_t;
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }

    v112_flush_xray<XRAY>(xc, lane, 128ull, diag);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const auto out_tc = v100::folded_tile(out_cta);
    v112_epilogue_tile(prev, out_tc.row, out_tc.col, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// KERNEL 2: V112_B2X_STAG_DB (2 CTAs/SM, 49,920 B dyn SMEM = 4 x 12,480 B slabs, <=128 regs, <12 KiB L0HOT)
//  - 4-slab staggered ping-pong double buffering on 128x64 CTA (13x1 B-reuse snake, 2,080 CTAs):
//    * Slab 0: A0 (or A0_even on row 24), Slab 1: B_even, Slab 2: A1 (or A0_odd on row 24), Slab 3: B_odd.
//    * Full CTA (1,920 CTAs, has_a1=true):
//        ph=0: overlap cp.async.cg(A1[s] -> Slab2, 2.75 LDGSTS) behind A0[s] x B[cur] -> wait 0; BAR #1; swap prev
//        ph=1: overlap cp.async.cg(A0[s+1] -> Slab0, B[s+1] -> B[nxt]) behind A1[s] x B[cur] -> wait 0; BAR #2; swap prev
//    * Tail CTA (160 CTAs on row 24, has_a1=false):
//        CTA-uniform num_ph=1: standard 2-stage DB {Slab0,Slab1}<->{Slab2,Slab3}, 0.00% wasted tail compute!
//  - Cuts B GDDR6X reads -48% while keeping 1.0 BAR/tile, 100% overlapped S0, SPREAD 1x VOTE, HOIST=2,
//    software-pipelined IMMA(j+1)/bp(j+1), and shared sh=(e<<23)!
// =========================================================================
template<bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 2) v112_scan_b2x_stag_db(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    extern __shared__ __align__(128) uint8_t dyn_smem[]; // 4 x 12,480 B = 49,920 B -> 2 CTAs/SM

    const unsigned cta = blockIdx.x;
    if (cta >= 2080u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    constexpr uint32_t SLAB     = 12480u; // V+U(4160) + W+S1(4160) + aux(4160)
    constexpr uint32_t DELTA_S1 = 4192u - 8320u; // signed wrap: -4128 (valid for both A and B slabs!)

    const uint32_t slab0 = smem_addr(dyn_smem);
    const uint32_t slab1 = slab0 + SLAB;
    const uint32_t slab2 = slab0 + 2u * SLAB;
    const uint32_t slab3 = slab0 + 3u * SLAB;

    const unsigned col_panel = cta / 13u;
    const unsigned r_raw     = cta - col_panel * 13u;
    const unsigned pair_r    = (col_panel & 1u) ? (12u - r_raw) : r_raw;
    const unsigned row_panel0 = pair_r * 2u;
    const bool     has_a1     = (row_panel0 < 24u);
    const unsigned row_panel1 = has_a1 ? (row_panel0 + 1u) : 24u;

    const unsigned row0    = wr * 16u + g;
    const unsigned col_loc = wc * 32u + 2u * t;
    const uint32_t rA_off  = 16u * row0 + 1024u * (row0 & 3u);
    const uint32_t rB_off  = 16u * col_loc + 1024u * (col_loc & 3u);

    const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
    const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);

    const unsigned kline   = (tx & 127u) * 16u;
    const unsigned side    = tx >> 7;
    const unsigned line    = kline + ((kline & 1024u) >> 6);
    const unsigned ww_loc  = line + 1024u * (tx & 2u);
    const unsigned ws_loc  = ww_loc + 64u * (kline & 16u);
    const bool     load_s1 = !(kline & 1024u);

    const uint8_t* panel_a0 = pack_a + size_t(row_panel0) * (128u * STRIDE) + kline;
    const uint8_t* panel_a1 = pack_a + size_t(row_panel1) * (128u * STRIDE) + kline;
    const uint8_t* panel_b  = pack_b + size_t(col_panel)  * (128u * STRIDE) + kline;

    auto issue_one_side = [&](const uint8_t* base_ptr, uint32_t dst_slab) {
        cp_async16_cg(dst_slab + side * 2080u + line, base_ptr + side * 2048u);
        cp_async16_cg(dst_slab + 8320u + side * 2080u + line, base_ptr + 6144u + side * 2048u);
        if (side == 0u) cp_async16_cg(dst_slab + 4160u + ww_loc, base_ptr + 4096u);
        else if (load_s1) cp_async16_cg(dst_slab + 4160u + ws_loc + 32u, base_ptr + 10240u);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto issue_two_sides = [&](const uint8_t* base_a, uint32_t dst_a, const uint8_t* base_b, uint32_t dst_b) {
        const uint8_t* base = side ? base_b : base_a;
        const uint32_t dst  = side ? dst_b  : dst_a;
        cp_async16_cg(dst + line, base);
        cp_async16_cg(dst + 2080u + line, base + 2048u);
        cp_async16_cg(dst + 4160u + ww_loc, base + 4096u);
        cp_async16_cg(dst + 8320u + line, base + 6144u);
        cp_async16_cg(dst + 10400u + line, base + 8192u);
        if (load_s1) cp_async16_cg(dst + 4160u + ws_loc + 32u, base + 10240u);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev0[4][4] = {};
    uint32_t prev1[4][4] = {};
    uint32_t xc[6] = {};

    // Prime A0[0] -> slab0, B[0] -> slab1
    {
        uint32_t ck_t = 0; (void)ck_t;
        if constexpr (XRAY) ck_t = xclock();
        issue_two_sides(panel_a0, slab0, panel_b, slab1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (XRAY) xc[0] += xclock() - ck_t;
    }

    const int num_ph = has_a1 ? 2 : 1;

    for (int s = 0; s < 128; ++s) {
        const uint32_t b_cur = (s & 1) ? slab3 : slab1;
        const uint32_t b_nxt = (s & 1) ? slab1 : slab3;

#pragma unroll 1
        for (int ph = 0; ph < num_ph; ++ph) {
            uint32_t ck_iter = 0, ck_t = 0; (void)ck_iter; (void)ck_t;
            if constexpr (XRAY) ck_iter = xclock();

            const uint32_t a_cur = has_a1 ? (ph ? slab2 : slab0) : ((s & 1) ? slab2 : slab0);
            const uint32_t av = a_cur + qa,          bv = b_cur + qb;
            const uint32_t aw = a_cur + 4160u + qa,  bw = b_cur + 4160u + qb;
            const uint32_t aux_a = a_cur + 8320u + qa, aux_b_ptr = b_cur + 8320u + qb;
            const uint32_t da0 = a_cur + 8320u + rA_off;
            const uint32_t db0 = b_cur + 8320u + rB_off;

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

            // Cliff-free HOIST=2
            const ExpPlanes ap0_h = a2p_load(da0 + DELTA_S1);
            const uint32_t ta0_h = ap0_h.b[2] & ~ap0_h.b[1];
            const ExpPlanes ap1_h = a2p_load(da0 + 128u + DELTA_S1);
            const uint32_t ta1_h = ap1_h.b[2] & ~ap1_h.b[1];

            // Overlapped cp.async.cg AFTER S1's LDSM burst (100% race-free across all 4 slabs!)
            if (has_a1 && ph == 0) {
                if constexpr (XRAY) ck_t = xclock();
                issue_one_side(panel_a1 + size_t(s) * STRIDE, slab2);
                if constexpr (XRAY) xc[0] += xclock() - ck_t;
            } else if (s + 1 < 128) {
                if constexpr (XRAY) ck_t = xclock();
                const uint32_t a_nxt = has_a1 ? slab0 : ((s & 1) ? slab0 : slab2);
                const size_t nxt_off = size_t(s + 1) * STRIDE;
                issue_two_sides(panel_a0 + nxt_off, a_nxt, panel_b + nxt_off, b_nxt);
                if constexpr (XRAY) xc[0] += xclock() - ck_t;
            }

            // Software-pipelined IMMA(j+1) + bp(j+1) + shared sh=(e<<23)
            int vv_c[4], mm_c[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; mm_c[i] = mm0[i]; }
            ExpPlanes bp0_c = a2p_load(db0 + DELTA_S1);
            ExpPlanes bp1_c = a2p_load(db0 + 1040u + DELTA_S1);

            auto step_pipe = [&](auto jtag) {
                constexpr int j = decltype(jtag)::value;
                const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : (j == 2 ? t4 : t6));
                const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : (j == 2 ? t5 : t7));

                if constexpr (XRAY) ck_t = xclock();
                const uint32_t tb0 = bp0_c.b[2] & ~bp0_c.b[1];
                const uint32_t tb1 = bp1_c.b[2] & ~bp1_c.b[1];
                a2_tri_v112<2, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                    ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                    prev0[j][0], prev0[j][1], 64 * vv_c[0], mm_c[0], 64 * vv_c[1], mm_c[1], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;

                int vv_n[4] = {}, uu_n[4] = {}, mm_n[4] = {};
                ExpPlanes bp0_n{}, bp1_n{};
                if constexpr (j < 3) {
                    if constexpr (XRAY) ck_t = xclock();
                    adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j + 1)), vv_n);
                    adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j + 1)), uu_n);
#pragma unroll
                    for (int i = 0; i < 4; ++i) mm_n[i] = vv_n[i];
                    adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j + 1)), mm_n);
#pragma unroll
                    for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm_n[i]) : "r"(uu_n[i]));
                    bp0_n = a2p_load(db0 + unsigned(j + 1) * 128u + DELTA_S1);
                    bp1_n = a2p_load(db0 + unsigned(j + 1) * 128u + 1040u + DELTA_S1);
                    if constexpr (XRAY) xc[2] += xclock() - ck_t;
                }

                if constexpr (XRAY) ck_t = xclock();
                a2_tri_v112<2, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev0[j][2], prev0[j][3], 64 * vv_c[2], mm_c[2], 64 * vv_c[3], mm_c[3], xc);
                if constexpr (XRAY) xc[3] += xclock() - ck_t;

                if constexpr (j < 3) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { vv_c[i] = vv_n[i]; mm_c[i] = mm_n[i]; }
                    bp0_c = bp0_n;
                    bp1_c = bp1_n;
                }
            };
            step_pipe(JTag<0>{});
            step_pipe(JTag<1>{});
            step_pipe(JTag<2>{});
            step_pipe(JTag<3>{});

            // Swap prev0 <-> prev1 in-register (after ph=0 & ph=1, prev0 holds A0 and prev1 holds A1!)
            if (has_a1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t tmp = prev0[j][q];
                        prev0[j][q] = prev1[j][q];
                        prev1[j][q] = tmp;
                    }
                }
            }

            if constexpr (XRAY) ck_t = xclock();
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if constexpr (XRAY) xc[0] += xclock() - ck_t;
            if constexpr (XRAY) xc[4] += xclock() - ck_iter;
        }
    }

    // Exact 64x64 tile-slice count: 1920*256 + 160*128 = 512,000 * 8 warps = 4,096,000 samples (apples-to-apples!)
    v112_flush_xray<XRAY>(xc, lane, has_a1 ? 256ull : 128ull, diag);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const unsigned o_col = out_cta / 13u;
    const unsigned o_raw = out_cta - o_col * 13u;
    const unsigned o_pr  = (o_col & 1u) ? (12u - o_raw) : o_raw;
    const unsigned o_r0  = o_pr * 2u;
    v112_epilogue_tile(prev0, o_r0, o_col, t, lane, key, bound, count, hits, digests);
    if (o_r0 < 24u) {
        v112_epilogue_tile(prev1, o_r0 + 1u, o_col, t, lane, key, bound, count, hits, digests);
    }
}

// =========================================================================
// KERNEL 3: V112_I32_OPT (3 CTAs/SM, 80 regs, 24,960 B static SMEM)
//  - Upgraded V111_I32_END (245 W / iso-clock champion 7.3078 TMAC/s) with
//    shared sh=(e<<23) (-32 hot INT32/SHF insts/K32) + cp.async.cg.
// =========================================================================
template<bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 3) v112_scan_i32_opt(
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
            cp_async16_cg(de, base);
            cp_async16_cg(de + 2080u, base + 2048u);
            cp_async16_cg(dw + ww, base + 4096u);
            cp_async16_cg(dt, base + 6144u);
            cp_async16_cg(dt + 2080u, base + 8192u);
            if (!(pc & 1024u)) cp_async16_cg(dw + ws + 32u, base + 10240u);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        if constexpr (XRAY) xc[0] += xclock() - ck_t;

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
            a2_tri_v112<2, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                ap0_h, bp0, bp1, ta0_h, tb0, tb1, pair0,
                prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
            const ExpPlanes ap1 = a2p_load(da0 + 128u + delta_s1);
            a2_tri_v112<2, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                ap1, bp0, bp1, ap1.b[2] & ~ap1.b[1], tb0, tb1, pair1,
                prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
            if constexpr (XRAY) xc[3] += xclock() - ck_t;
        };
        step_j(JTag<0>{});
        step_j(JTag<1>{});
        step_j(JTag<2>{});
        step_j(JTag<3>{});

        __syncthreads();
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }

    v112_flush_xray<XRAY>(xc, lane, 128ull, diag);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const auto tc = v100::folded_tile(out_cta);
    v112_epilogue_tile(prev, tc.row, tc.col, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// V112 Unified Packer (verbatim V111 verified 11,264 B/side layout!)
// =========================================================================
template<int ROWS>
__global__ void __maxnreg__(36) v112_pack(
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
        *reinterpret_cast<uint4*>(line + 10240u + 16u * local) = make_uint4(N, Dp, Y, signs);
    }
}

#endif // defined(__CUDACC__) && defined(ADA_V112_DEFINE_KERNELS)
} // namespace v112
