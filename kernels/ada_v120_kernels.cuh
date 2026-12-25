// SPDX-License-Identifier: ISC
// V120: Zero-Extra-SMEM 5-Plane Dp (dw+48 Hole) + SC_TRI64 + EARLYBAR (SM89, CG=0, CALL=0, strict loop_L0 < 16 KiB):
//  - V120_BASE_TRI64:   PRIMARY FULL-POWER +0.00% BASELINE & default live arm (= verbatim V119_SC_TRI64 double champion,
//                       8.4577 ms / 7.9346 scan_TMAC/s full-power, 8.8221 ms / 7.6069 T / 0.04371 TMAC/W @ 175 W,
//                       INT=481, loop_L0=14.22 KiB, orig 11,264 B packer).
//  - V120_TRI64_EB:     V119_SC_TRI64 + EARLYBAR (orig 11,264 B packer, strict <16 KiB L0 isolation of EARLYBAR).
//  - V120_SMEM5P:       SMEM 5-plane Dp in proven-empty dw+48 hole via cp.async.ca 4B on idle !load_s1 threads
//                       (0 extra SMEM = 49,920 B, 0 L2 LDG, 0 CALL, 0 FMNMX, pre-peel exact iters=0.182,
//                       branched 3.77% per-pair SMEM LDS.U32 d0/e0 handler -> -42 hot INT32/ALU insts/K32!).
//  - V120_SMEM5P_EB:    SMEM_5PLANE + EARLYBAR (stacks -42 INT32 cut with post-barrier j=3 tri_end overlap).
//  - V120_SMEM5P_JMAX:  SMEM_5PLANE + EARLYBAR + per-j fused max.f16x2 + VOTE.ANY uniform skip (-8 MORE hot insts/K32!).
//  - CTRL_319:          Immutable Step 1 correctness oracle only.
#pragma once
#include <cstdint>
#include "ada_v100_kernels.cuh"

namespace v120 {

constexpr size_t STRIDE_ORIG = 11264u;
constexpr size_t STRIDE_5P   = 11520u; // 11264 + 256 B contiguous Dp[0..63] (128-byte aligned!)
constexpr size_t SMEM_DB2    = 49920u; // Unchanged: 2 x 24,960 B -> 2 CTAs/SM (Dp fits in free dw+48 hole!)

template<int V> struct JTag { static constexpr int value = V; };

enum Arm : int {
    ARM_BASE_TRI64  = 0, // PRIMARY FULL-POWER +0.00% BASELINE (= V119_SC_TRI64)
    ARM_TRI64_EB    = 1, // SC_TRI64 + EARLYBAR (orig packer)
    ARM_SMEM5P      = 2, // SMEM 5-plane Dp (dw+48) single-asm VOTE.ANY uniform skip
    ARM_SMEM5P_EB   = 3, // SMEM 5-plane Dp + EARLYBAR
    ARM_SMEM5P_JMAX = 4, // SMEM 5-plane Dp + EARLYBAR + per-j fused max.f16x2 VOTE.ANY
    ARM_319         = 5  // immutable Step 1 oracle / legacy control
};

inline bool arm_uses_5p(Arm arm) {
    return arm == ARM_SMEM5P || arm == ARM_SMEM5P_EB || arm == ARM_SMEM5P_JMAX;
}

#if defined(__CUDACC__) && defined(ADA_V120_DEFINE_KERNELS)

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

// Strict cp.async.ca ONLY (CG=0 enforced across all 20 kernels!).
__device__ __forceinline__ void cp_async16_ca(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

__device__ __forceinline__ void cp_async4_ca(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst_smem), "l"(src_glob) : "memory");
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

// P5_MODE=0: Original 13-inst B5 classifier (for BASE_TRI64 and TRI64_EB).
__device__ __forceinline__ void pending_pair_orig(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t& mask0, uint32_t& mask1) {
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1;\n\t"
        ".reg .pred c0,c1,d0,d1,e0,e1;\n\t"
        "abs.f16x2 mag,%2;\n\t"
        "mov.b32 cut,0x47004700; setp.ge.f16x2 d0|d1,mag,cut;\n\t"
        "and.b32 m0,%4,%7;\n\t"
        "and.b32 m1,%4,%10;\n\t"
        "@d0 bra V120OD0;\n\t"
        "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
        "V120OD0: @d1 bra V120OD1;\n\t"
        "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
        "V120OD1: \n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
        "@e0 bra V120OH0;\n\t"
        "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
        "bra V120ON0;\n\t"
        "V120OH0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
        "V120ON0: @e1 bra V120OH1;\n\t"
        "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
        "bra V120ON1;\n\t"
        "V120OH1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
        "V120ON1: \n\t"
        "mov.b32 %0,m0;\n\t"
        "mov.b32 %1,m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair),
          "r"(a.b[0]), "r"(a.b[1]), "r"(a.b[2]),
          "r"(b0.b[0]), "r"(b0.b[1]), "r"(b0.b[2]),
          "r"(b1.b[0]), "r"(b1.b[1]), "r"(b1.b[2]));
}

// P5_MODE=1: SMEM 5-plane Dp (dw+48 hole), single-asm VOTE.ANY uniform-skip cold handler (3.21% warps/pair!).
// Fast path (96.79% warps/pair): 10 ALU + 1 uniform BRA (ZERO BSSY/BSYNC, ZERO SEL d_any, ZERO hot LDS!).
// Cold path (3.21% warps/pair, 0.053% lanes): 3x unconditional valid SMEM LDS.U32 + 9 ALU (pre-peel exact iters=0.182!).
__device__ __forceinline__ void pending_pair_5p_bra(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& mask0, uint32_t& mask1) {
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t"
        ".reg .pred c0, c1, d0, d1, pd, pd_any, e0, e1;\n\t"
        "abs.f16x2 mag, %2;\n\t"
        "mov.b32 cut, 0x46004600; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "or.pred pd, d0, d1;\n\t"
        "vote.sync.any.pred pd_any, pd, 0xffffffff;\n\t"
        "and.b32 m0, %4, %6;\n\t"
        "and.b32 m1, %4, %8;\n\t"
        "@!c0 mov.b32 m0, 0;\n\t"
        "@!c1 mov.b32 m1, 0;\n\t"
        "lop3.b32 m0, %3, %5, m0, 0xe8;\n\t"
        "lop3.b32 m1, %3, %7, m1, 0xe8;\n\t"
        "@!pd_any bra V120P5_DONE;\n\t"
        "ld.shared.u32 adp, [%9];\n\t"
        "ld.shared.u32 bdp0, [%10];\n\t"
        "ld.shared.u32 bdp1, [%11];\n\t"
        "mov.b32 cut, 0x48804880; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
        "and.b32 t0, adp, bdp0;\n\t"
        "and.b32 t1, adp, bdp1;\n\t"
        "lop3.b32 r0, %3, %5, t0, 0xe8;\n\t"
        "@e0 lop3.b32 r0, %3, %5, t0, 0xfe;\n\t"
        "@d0 mov.b32 m0, r0;\n\t"
        "lop3.b32 r1, %3, %7, t1, 0xe8;\n\t"
        "@e1 lop3.b32 r1, %3, %7, t1, 0xfe;\n\t"
        "@d1 mov.b32 m1, r1;\n\t"
        "V120P5_DONE:\n\t"
        "mov.b32 %0, m0;\n\t"
        "mov.b32 %1, m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair),
          "r"(a.b[0]), "r"(a.b[1]),
          "r"(b0.b[0]), "r"(b0.b[1]),
          "r"(b1.b[0]), "r"(b1.b[1]),
          "r"(da_dp), "r"(db_dp0), "r"(db_dp1)
        : "memory");
}

// P5_MODE=2: SMEM 5-plane Dp (dw+48 hole), per-j fused max.f16x2 + VOTE.ANY uniform-skip (6.32% warps/j!).
// Shares 1x (HMNMX2 + HSETP2 + PLOP3 + VOTE.ANY) across both r=0 and r=1 of step j -> cuts 8 MORE hot insts/K32!
__device__ __forceinline__ void pending_pair_5p_jmax(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t d_any_j, uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& mask0, uint32_t& mask1) {
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t"
        ".reg .pred c0, c1, d0, d1, e0, e1, pd_any;\n\t"
        "abs.f16x2 mag, %2;\n\t"
        "mov.b32 cut, 0x46004600; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "setp.ne.u32 pd_any, %12, 0;\n\t"
        "and.b32 m0, %4, %6;\n\t"
        "and.b32 m1, %4, %8;\n\t"
        "@!c0 mov.b32 m0, 0;\n\t"
        "@!c1 mov.b32 m1, 0;\n\t"
        "lop3.b32 m0, %3, %5, m0, 0xe8;\n\t"
        "lop3.b32 m1, %3, %7, m1, 0xe8;\n\t"
        "@!pd_any bra V120P5J_DONE;\n\t"
        "ld.shared.u32 adp, [%9];\n\t"
        "ld.shared.u32 bdp0, [%10];\n\t"
        "ld.shared.u32 bdp1, [%11];\n\t"
        "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "mov.b32 cut, 0x48804880; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
        "and.b32 t0, adp, bdp0;\n\t"
        "and.b32 t1, adp, bdp1;\n\t"
        "lop3.b32 r0, %3, %5, t0, 0xe8;\n\t"
        "@e0 lop3.b32 r0, %3, %5, t0, 0xfe;\n\t"
        "@d0 mov.b32 m0, r0;\n\t"
        "lop3.b32 r1, %3, %7, t1, 0xe8;\n\t"
        "@e1 lop3.b32 r1, %3, %7, t1, 0xfe;\n\t"
        "@d1 mov.b32 m1, r1;\n\t"
        "V120P5J_DONE:\n\t"
        "mov.b32 %0, m0;\n\t"
        "mov.b32 %1, m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair),
          "r"(a.b[0]), "r"(a.b[1]),
          "r"(b0.b[0]), "r"(b0.b[1]),
          "r"(b1.b[0]), "r"(b1.b[1]),
          "r"(da_dp), "r"(db_dp0), "r"(db_dp1), "r"(d_any_j)
        : "memory");
}

__device__ __forceinline__ uint32_t s1_peel_opt(
    uint32_t m, uint32_t tiny, uint32_t sx, uint32_t clip, int32_t& low) {
    uint32_t out;
    asm("{ .reg .u32 t, n; .reg .pred p;\n\t"
        "sub.u32 t, 0, %2;\n\t"
        "lop3.b32 n, %2, t, %4, 0x80;\n\t"
        "setp.ne.u32 p, n, 0;\n\t"
        "@p add.s32 %1, %1, %5;\n\t"
        "lop3.b32 %0, %3, t, %2, 0xf2; }"
        : "=r"(out), "+r"(low)
        : "r"(m), "r"(tiny), "r"(sx), "r"(clip));
    return out;
}

// V119/V120 verified double-champion SCALECOMB + FUSED_TRI64 (2 insts: SHF.R.S32.HI + IMAD.WIDE).
__device__ __forceinline__ uint32_t tri_end_i32_v120(int32_t low, int32_t high, int32_t neg_j, uint32_t e, uint32_t sc) {
    const int64_t d = int64_t(high) * 15360LL + int64_t(low);
    const uint32_t d_lo = uint32_t(d);
    const uint32_t d_hi = uint32_t(uint64_t(d) >> 32);
    int32_t d_sh;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d_sh) : "r"(d_lo), "r"(d_hi), "r"(e));
    const int32_t s32 = d_sh - neg_j;
    float f;
    asm("cvt.rz.f32.s32 %0, %1;" : "=f"(f) : "r"(s32));
    return __float_as_uint(f * __uint_as_float(sc));
}

template<bool COUNT_FB>
__device__ __forceinline__ uint32_t pack8_fallback_d_smem(uint32_t a_ptr, uint32_t b_ptr, uint32_t* fb_count) {
    if constexpr (COUNT_FB) {
        if (fb_count) atomicAdd(fb_count, 1u);
    }
    int best_d = 0;
#pragma unroll 1
    for (unsigned k = 0u; k < 32u; ++k) {
        uint32_t xa, xb;
        asm("ld.shared.u8 %0, [%1];" : "=r"(xa) : "r"(a_ptr + k) : "memory");
        asm("ld.shared.u8 %0, [%1];" : "=r"(xb) : "r"(b_ptr + k) : "memory");
        if ((xa & 15u) && (xb & 15u)) {
            const int d = int(xa >> 4) + int(xb >> 4) + 1;
            if (d > best_d) best_d = d;
        }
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

template<bool XRAY>
__device__ __forceinline__ void replay_pack8_smem_opt(
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t tiny0, uint32_t tiny1,
    uint32_t sx0, uint32_t sx1,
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
            "selp.b32 clip,%13,%12,choose;\n\t"
            "bfind.u32 idx,%14;\n\t"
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
            "selp.b32 sb,%11,%10,choose;\n\t"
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
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1), "r"(m0 | m1)
            : "memory");
    }
}

struct TriPending {
    int32_t lo0, lo1, pre0, pre1;
    uint32_t e0, e1, sc0, sc1;
};

template<int P5_MODE, bool XRAY>
__device__ __forceinline__ TriPending a2_tri_pre_v120(
    bool early_hi,
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1, uint32_t d_any_j, uint32_t pre_pair,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t p0, uint32_t p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1,
    uint32_t (&xc)[6]) {
    uint32_t pair;
    if constexpr (P5_MODE == 2) {
        pair = pre_pair;
    } else {
        (void)pre_pair;
        asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    }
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

    uint32_t clip0, clip1, sc0, sc1;
    int32_t pre0, pre1;
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc0) : "r"(e0));
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc1) : "r"(e1));
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - sc0 - 0x40800000u)));
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - sc1 - 0x40800000u)));

    uint32_t m0, m1;
    if constexpr (P5_MODE == 0) {
        (void)da_dp; (void)db_dp0; (void)db_dp1; (void)d_any_j;
        pending_pair_orig(ap, bp0, bp1, pair, m0, m1);
    } else if constexpr (P5_MODE == 1) {
        (void)d_any_j;
        pending_pair_5p_bra(ap, bp0, bp1, pair, da_dp, db_dp0, db_dp1, m0, m1);
    } else {
        pending_pair_5p_jmax(ap, bp0, bp1, pair, d_any_j, da_dp, db_dp0, db_dp1, m0, m1);
    }
    const uint32_t tiny0 = ta | tb0;
    const uint32_t tiny1 = ta | tb1;
    const uint32_t sx0 = ap.b[3] ^ bp0.b[3];
    const uint32_t sx1 = ap.b[3] ^ bp1.b[3];
    uint32_t r0 = s1_peel_opt(m0, tiny0, sx0, clip0, lo0);
    uint32_t r1 = s1_peel_opt(m1, tiny1, sx1, clip1, lo1);

    replay_pack8_smem_opt<XRAY>(
        da, db, oa, ob,
        tiny0, tiny1, sx0, sx1,
        clip0, clip1, r0, r1, lo0, lo1, xc);

    return TriPending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

template<int P5_MODE, bool XRAY>
__device__ __forceinline__ void a2_tri_v120(
    bool early_hi,
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1, uint32_t d_any_j, uint32_t pre_pair,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1,
    uint32_t (&xc)[6]) {
    const TriPending tp = a2_tri_pre_v120<P5_MODE, XRAY>(
        early_hi, da, db, oa, ob, da_dp, db_dp0, db_dp1, d_any_j, pre_pair, ap, bp0, bp1, ta, tb0, tb1,
        tops, p0, p1, lo0, hi0, lo1, hi1, xc);
    p0 = tri_end_i32_v120(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = tri_end_i32_v120(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

__device__ __forceinline__ void v120_epilogue_tile(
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
__device__ __forceinline__ void v120_flush_xray(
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
// UNIFIED 2-CTA 49,920 B SP25 Peeled Double-Buffered E5M2 Kernel
// (100% cp.async.ca, CG=0, 0 inner CALL, strict loop_L0 < 16.0 KiB):
//  - <0, false>: V120_BASE_TRI64  (= verbatim V119_SC_TRI64 double champion)
//  - <0, true>:  V120_TRI64_EB    (SC_TRI64 + EARLYBAR)
//  - <1, false>: V120_SMEM5P      (SMEM 5-plane Dp dw+48, branched 3.77% SMEM LDS)
//  - <1, true>:  V120_SMEM5P_EB   (SMEM 5-plane Dp + EARLYBAR)
//  - <2, false>: V120_SMEM5P_PRED (SMEM 5-plane Dp, zero-branch predicated SMEM LDS)
// =========================================================================
template<int P5_MODE, bool EARLYBAR, bool COUNT_FB, bool XRAY>
__global__ void __launch_bounds__(256, 2) v120_scan_db2cta(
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

    constexpr size_t STRIDE      = (P5_MODE > 0) ? STRIDE_5P : STRIDE_ORIG;
    const uint32_t smem_base     = smem_addr(dyn_smem);
    constexpr uint32_t STAGE_BYTES = 24960u;
    constexpr uint32_t AUX_OFF     = 16640u;
    constexpr uint32_t DELTA_S1    = 8352u - AUX_OFF;

    const unsigned row0 = wr * 16u + g, col0 = 64u + wc * 32u + 2u * t;
    const uint32_t da0_base = 16u * row0 + 1024u * (row0 & 3u) + smem_base + AUX_OFF;
    const uint32_t db0_base = 16u * col0 + 1024u * (col0 & 3u) + smem_base + AUX_OFF + 3136u;

    const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
    const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);

    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = v100::single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
    const unsigned ww = xy + 1024u * (tx & 2u);
    const unsigned ws = ww + 64u * (kline & 16u);
    const bool load_s1 = !(kline & 1024u);
    // For P5_MODE > 0: idle !load_s1 threads (tx & 127 = 64..127 -> r = tx & 63) load 4B Dp[r]
    // directly into the proven-empty 16B hole right after S1[r] (dw + side*4160 + 16*r + 1024*(r&3) + 48).
    const unsigned r_dp = tx & 63u;
    const unsigned ws_dp = side * 4160u + 16u * r_dp + 1024u * (r_dp & 3u) + 48u;
    const unsigned dp_src_off = 10240u - 12u * r_dp; // base + dp_src_off == panel_start + 11264 + 4*r_dp!
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE) + kline;

    auto issue_stage_all = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t enc_b = smem_base + stage_off;
        const uint32_t aux_b = enc_b + AUX_OFF;
        const uint32_t de = enc_b + xy;
        const uint32_t dw = enc_b + 8320u;
        const uint32_t dt = aux_b + xy;
        cp_async16_ca(de, base);
        cp_async16_ca(de + 2080u, base + 2048u);
        cp_async16_ca(dw + ww, base + 4096u);
        cp_async16_ca(dt, base + 6144u);
        cp_async16_ca(dt + 2080u, base + 8192u);
        if (load_s1) {
            cp_async16_ca(dw + ws + 32u, base + 10240u);
        } else if constexpr (P5_MODE > 0) {
            cp_async4_ca(dw + ws_dp, base + dp_src_off);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto issue_p3_a = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t enc_b = smem_base + stage_off;
        const uint32_t de = enc_b + xy;
        cp_async16_ca(de, base);
        cp_async16_ca(de + 2080u, base + 2048u);
        cp_async16_ca(enc_b + 8320u + ww, base + 4096u);
    };
    auto issue_p3_b = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t enc_b = smem_base + stage_off;
        const uint32_t dt = enc_b + AUX_OFF + xy;
        cp_async16_ca(dt, base + 6144u);
        cp_async16_ca(dt + 2080u, base + 8192u);
        if (load_s1) {
            cp_async16_ca(enc_b + 8320u + ws + 32u, base + 10240u);
        } else if constexpr (P5_MODE > 0) {
            cp_async4_ca(enc_b + 8320u + ws_dp, base + dp_src_off);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[4][4] = {};
    uint32_t xc[6] = {};

    // Prime stage 0 before K32 loop
    {
        uint32_t ck_t = 0; (void)ck_t;
        if constexpr (XRAY) ck_t = xclock();
        issue_stage_all(panel_base, 0u);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (XRAY) xc[0] += xclock() - ck_t;
    }

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* nbase) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        uint32_t ck_iter = 0, ck_t = 0; (void)ck_iter; (void)ck_t;
        if constexpr (XRAY) ck_iter = xclock();

        const uint32_t cur_off = (s & 1) ? STAGE_BYTES : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES;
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
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_lo) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_hi) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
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
        for (int i = 0; i < 4; ++i) asm("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm0[i]) : "r"(uu0[i]));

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

        const ExpPlanes ap0_h = a2p_load(da0 + DELTA_S1);
        const ExpPlanes ap1_h = a2p_load(da0 + 128u + DELTA_S1);
        ExpPlanes bp0_c = a2p_load(db0 + DELTA_S1);
        ExpPlanes bp1_c = a2p_load(db0 + 1040u + DELTA_S1);
        const uint32_t ta0_h = (P5_MODE > 0) ? ap0_h.b[2] : (ap0_h.b[2] & ~ap0_h.b[1]);
        const uint32_t ta1_h = (P5_MODE > 0) ? ap1_h.b[2] : (ap1_h.b[2] & ~ap1_h.b[1]);

        if constexpr (STEP_MODE != 2) {
            if constexpr (XRAY) ck_t = xclock();
            issue_p3_a(nbase, nxt_off);
            if constexpr (XRAY) xc[0] += xclock() - ck_t;
        }

        int vv_c[4], mm_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; mm_c[i] = mm0[i]; }

        auto compute_d_any_j = [&](uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11,
                                   uint32_t& pa_out, uint32_t& pb_out) -> uint32_t {
            if constexpr (P5_MODE == 2) {
                uint32_t d_any_j;
                asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pa_out) : "r"(p00), "r"(p01));
                asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pb_out) : "r"(p10), "r"(p11));
                asm("{ .reg .b32 ma, mb, mx, cut; .reg .pred d0, d1, pd;\n\t"
                    "abs.f16x2 ma, %1;\n\t"
                    "abs.f16x2 mb, %2;\n\t"
                    "max.f16x2 mx, ma, mb;\n\t"
                    "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mx, cut;\n\t"
                    "or.pred pd, d0, d1;\n\t"
                    "vote.sync.any.pred pd, pd, 0xffffffff;\n\t"
                    "selp.u32 %0, 1, 0, pd; }"
                    : "=r"(d_any_j) : "r"(pa_out), "r"(pb_out));
                return d_any_j;
            }
            pa_out = 0u; pb_out = 0u;
            return 0u;
        };

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : (j == 2 ? t4 : t6));
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : (j == 2 ? t5 : t7));

            if constexpr (XRAY) ck_t = xclock();
            const uint32_t tb0 = (P5_MODE > 0) ? bp0_c.b[2] : (bp0_c.b[2] & ~bp0_c.b[1]);
            const uint32_t tb1 = (P5_MODE > 0) ? bp1_c.b[2] : (bp1_c.b[2] & ~bp1_c.b[1]);
            const uint32_t db_dp0 = db0 + unsigned(j) * 128u + DELTA_S1 + 16u;
            const uint32_t db_dp1 = db_dp0 + 1040u;
            uint32_t pa_j = 0u, pb_j = 0u;
            const uint32_t d_any_j = compute_d_any_j(prev[j][0], prev[j][1], prev[j][2], prev[j][3], pa_j, pb_j);
            a2_tri_v120<P5_MODE, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                da0 + DELTA_S1 + 16u, db_dp0, db_dp1, d_any_j, pa_j,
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
                for (int i = 0; i < 4; ++i) asm("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm_n[i]) : "r"(uu_n[i]));
                bp0_n = a2p_load(db0 + unsigned(j + 1) * 128u + DELTA_S1);
                bp1_n = a2p_load(db0 + unsigned(j + 1) * 128u + 1040u + DELTA_S1);
                if constexpr (XRAY) xc[2] += xclock() - ck_t;
            }

            if constexpr (XRAY) ck_t = xclock();
            a2_tri_v120<P5_MODE, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                da0 + 128u + DELTA_S1 + 16u, db_dp0, db_dp1, d_any_j, pb_j,
                ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                prev[j][2], prev[j][3], 64 * vv_c[2], mm_c[2], 64 * vv_c[3], mm_c[3], xc);
            if constexpr (XRAY) xc[3] += xclock() - ck_t;

            if constexpr (STEP_MODE != 2 && j == 0) {
                if constexpr (XRAY) ck_t = xclock();
                issue_p3_b(nbase, nxt_off);
                if constexpr (XRAY) xc[0] += xclock() - ck_t;
            }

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

        if constexpr (EARLYBAR) {
            if constexpr (XRAY) ck_t = xclock();
            const uint32_t tb0 = (P5_MODE > 0) ? bp0_c.b[2] : (bp0_c.b[2] & ~bp0_c.b[1]);
            const uint32_t tb1 = (P5_MODE > 0) ? bp1_c.b[2] : (bp1_c.b[2] & ~bp1_c.b[1]);
            const uint32_t db_dp0 = db0 + 384u + DELTA_S1 + 16u;
            const uint32_t db_dp1 = db_dp0 + 1040u;
            uint32_t pa_3 = 0u, pb_3 = 0u;
            const uint32_t d_any_3 = compute_d_any_j(prev[3][0], prev[3][1], prev[3][2], prev[3][3], pa_3, pb_3);
            const TriPending tp0 = a2_tri_pre_v120<P5_MODE, XRAY>(false, da0, db0, 0u, 384u,
                da0 + DELTA_S1 + 16u, db_dp0, db_dp1, d_any_3, pa_3,
                ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, t6,
                prev[3][0], prev[3][1], 64 * vv_c[0], mm_c[0], 64 * vv_c[1], mm_c[1], xc);
            const TriPending tp1 = a2_tri_pre_v120<P5_MODE, XRAY>(false, da0, db0, 128u, 384u,
                da0 + 128u + DELTA_S1 + 16u, db_dp0, db_dp1, d_any_3, pb_3,
                ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, t7,
                prev[3][2], prev[3][3], 64 * vv_c[2], mm_c[2], 64 * vv_c[3], mm_c[3], xc);
            if constexpr (XRAY) xc[3] += xclock() - ck_t;

            if constexpr (STEP_MODE != 2) {
                if constexpr (XRAY) ck_t = xclock();
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                if constexpr (XRAY) xc[0] += xclock() - ck_t;
            }

            if constexpr (XRAY) ck_t = xclock();
            prev[3][0] = tri_end_i32_v120(tp0.lo0, mm_c[0], tp0.pre0, tp0.e0, tp0.sc0);
            prev[3][1] = tri_end_i32_v120(tp0.lo1, mm_c[1], tp0.pre1, tp0.e1, tp0.sc1);
            prev[3][2] = tri_end_i32_v120(tp1.lo0, mm_c[2], tp1.pre0, tp1.e0, tp1.sc0);
            prev[3][3] = tri_end_i32_v120(tp1.lo1, mm_c[3], tp1.pre1, tp1.e1, tp1.sc1);
            if constexpr (XRAY) xc[3] += xclock() - ck_t;
        } else {
            step_pipe(JTag<3>{});
            if constexpr (STEP_MODE != 2) {
                if constexpr (XRAY) ck_t = xclock();
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                if constexpr (XRAY) xc[0] += xclock() - ck_t;
            }
        }

        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    };

    const uint8_t* next_ptr = panel_base + STRIDE;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_ptr);
        next_ptr += STRIDE;
    }
    run_step(JTag<2>{}, 127, next_ptr);

    v120_flush_xray<XRAY>(xc, lane, 128ull, diag);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const auto out_tc = v100::single_pass_tile(out_cta);
    v120_epilogue_tile(prev, out_tc.row, out_tc.col, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// V120 Packer:
//  - PACK_5P=false: 11,264 B/panel: (N, Dp, Y, signs) at +10240
//  - PACK_5P=true:  11,520 B/panel: (N, cross, tiny, signs) at +10240 + Dp[0..63] (256 B) at +11264
// =========================================================================
template<int ROWS, bool PACK_5P>
__global__ void __maxnreg__(36) v120_pack(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed) {
    static_assert(ROWS == 1600 || ROWS == 10240);
    constexpr bool IS_A = (ROWS == 1600);
    constexpr size_t STRIDE = PACK_5P ? STRIDE_5P : STRIDE_ORIG;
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
        const uint32_t tiny  = (a | b) & ~(c | d);
        const uint32_t cross = (c ^ d) & ((c | a) ^ b);
        const uint32_t N     = (c & ~d) | (d & ~(a | b | c));
        const uint32_t Dp    = (c | d) & ~(a & b & c & d);
        if constexpr (PACK_5P) {
            *reinterpret_cast<uint4*>(line + 10240u + 16u * local) = make_uint4(N, cross, tiny, signs);
            *reinterpret_cast<uint32_t*>(line + 11264u + 4u * local) = Dp;
        } else {
            const uint32_t Y = tiny | cross;
            *reinterpret_cast<uint4*>(line + 10240u + 16u * local) = make_uint4(N, Dp, Y, signs);
        }
    }
}

#endif // defined(__CUDACC__) && defined(ADA_V120_DEFINE_KERNELS)
} // namespace v120
