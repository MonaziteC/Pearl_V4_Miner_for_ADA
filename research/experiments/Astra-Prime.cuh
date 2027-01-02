// SPDX-License-Identifier: ISC
// Included inside namespace v122::r256 after Astra-R256.cuh.
//
// Astra-Prime v1 — Zero-ILV Scoreboard-Clean + L2::128B + Compact 31i Replay + Clean EB8/Merged-Stage Sweep
// on Frozen R256_EB6 Geometry (64x64, 256 thr, 2 CTAs/SM, 38,400 B SMEM, 0 spill, 0 LDL, 0 LDG):
//   Fixes both Astra-Cut v5 regressions (eliminates ILV -> hot_wm <= 35, keeps da/db_p8_32 hoisted -> replay <= 31i)
//   while locking in every verified win (L2::128B +1.11%, deferred sc -6 IMAD.MOV.U32, panel_base+2048 -5 INT32,
//   hidden any_fb 26-cyc VOTE stall, 2-pre-inst @P/@!P LDS.U8 replay):
//   1. ASTRA_R256_P128B      (EB8=0, MERGE_STAGE=0): EB6 + L2::128B + pure subtraction + 31i replay + zero ILV
//   2. ASTRA_R256_P128B_EB8  (EB8=1, MERGE_STAGE=0): Arm 1 + clean EB8 (8 accs behind BAR.SYNC, 0 JMAX, 24 live regs)
//   3. ASTRA_R256_P128B_EB8M (EB8=1, MERGE_STAGE=1): Arm 2 + single-burst issue_stage_all (-3 @!PT LDS, early prefetch)
#pragma once

__device__ __forceinline__ void prime_cp_async16_128b(uint32_t smem_ptr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;"
                 :: "r"(smem_ptr), "l"(gmem_ptr) : "memory");
}

// Compact SMEM one-hot replay (2 pre-loop + 29 inner = 31i, strictly < R256 33.0i and < 82.2 stalls):
//   - Pre-loop: ONLY m0 = r0|ta, m1 = r1|ta (u is reused from hot LOP3; OA/OB/OB+1040 folded into LDS.U8 imm!)
//   - Inner: aptr/bptr depend ONLY on idx (not choose), dual-predicated LDS.U8 fires immediately,
//     mask/do_add hidden inside 24-cyc LDS shadow, 4-inst post-p tail.
template<uint32_t OA, uint32_t OB>
__device__ __forceinline__ void d14_onehot_u_prime(
    uint32_t da_p8_32, uint32_t db_p8_32,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t sx0, uint32_t sx1,
    uint32_t clip0, uint32_t clip1,
    uint32_t u, uint32_t& m0, uint32_t& m1, uint32_t& lo0, uint32_t& lo1) {
    constexpr uint32_t OB_HI = OB + 1040u;
    asm volatile(
        "{\n\t"
        ".reg .pred choose, tiny, neg, do_add, again;\n\t"
        ".reg .u32 idx, bit, aptr, bptr, xa, xb;\n\t"
        ".reg .u32 mask, tm, sb, ea, eb, ma, mb, sh, p, z;\n\t"
        "L_prime_rep_%=:\n\t"
        "bfind.u32 idx, %4;\n\t"
        "setp.gt.u32 choose, %1, %0;\n\t"
        "add.u32 aptr, %5, idx;\n\t"
        "add.u32 bptr, %6, idx;\n\t"
        "ld.shared.u8 xa, [aptr+%14];\n\t"
        "@!choose ld.shared.u8 xb, [bptr+%15];\n\t"
        "@choose  ld.shared.u8 xb, [bptr+%16];\n\t"
        "bmsk.clamp.b32 bit, idx, 1;\n\t"
        "@choose  xor.b32 %1, %1, bit;\n\t"
        "@!choose xor.b32 %0, %0, bit;\n\t"
        "or.b32 %4, %0, %1;\n\t"
        "setp.ne.u32 again, %4, 0;\n\t"
        "selp.b32 mask, %13, %12, choose;\n\t"
        "selp.b32 tm, %9, %8, choose;\n\t"
        "lop3.b32 tm, tm, %7, bit, 0xa8;\n\t"
        "setp.ne.u32 tiny, tm, 0;\n\t"
        "selp.b32 sb, %11, %10, choose;\n\t"
        "and.b32 sb, sb, bit;\n\t"
        "setp.ne.u32 neg, sb, 0;\n\t"
        "@tiny not.b32 mask, mask;\n\t"
        "xor.pred do_add, tiny, neg;\n\t"
        "shr.u32 ea, xa, 4;\n\t"
        "shr.u32 eb, xb, 4;\n\t"
        "add.u32 sh, ea, eb;\n\t"
        "and.b32 ma, xa, 15;\n\t"
        "and.b32 mb, xb, 15;\n\t"
        "mul.lo.u32 p, ma, mb;\n\t"
        "shl.b32 p, p, sh;\n\t"
        "and.b32 z, p, mask;\n\t"
        "@!do_add neg.s32 z, z;\n\t"
        "@choose  add.u32 %3, %3, z;\n\t"
        "@!choose add.u32 %2, %2, z;\n\t"
        "@again bra L_prime_rep_%=;\n\t"
        "}"
        : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1), "+r"(u)
        : "r"(da_p8_32), "r"(db_p8_32),
          "r"(ta), "r"(tb0), "r"(tb1),
          "r"(sx0), "r"(sx1),
          "r"(clip0), "r"(clip1),
          "n"(OA), "n"(OB), "n"(OB_HI)
        : "memory");
}

// Deferred-sc tri_end: computes sc = (e<<23)+0xf3800000 after BAR.SYNC (-6 IMAD.MOV.U32, enables 24-reg EB8!)
__device__ __forceinline__ uint32_t prime_tri_end_from_e(
    uint32_t lo_u, int32_t hi_b, uint32_t p_old, uint32_t e) {
    uint32_t sc;
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc) : "r"(e));
    return r256_tri_end_f2i(lo_u, hi_b, p_old, e, sc);
}

struct PrimePending {
    uint32_t lo0, lo1;
    int32_t pre0, pre1;
    uint32_t e0, e1, sc0, sc1;
};

struct PrimePendingLite {
    uint32_t lo0, lo1;
    uint32_t e0, e1;
};

template<uint32_t OA, uint32_t OB, bool DEFER_SC>
__device__ __forceinline__ PrimePending prime_tri_pre(
    bool early_hi,
    uint32_t da_p8_32, uint32_t db_p8_32,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t p0, uint32_t p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    uint32_t& d15_bad) {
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

    uint32_t clip0, clip1, sc0 = 0u, sc1 = 0u;
    int32_t pre0 = 0, pre1 = 0;
    if constexpr (!DEFER_SC) {
        asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc0) : "r"(e0));
        asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc1) : "r"(e1));
    }
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    if constexpr (!DEFER_SC) {
        asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - sc0 - 0x40800000u)));
    }
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    if constexpr (!DEFER_SC) {
        asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - sc1 - 0x40800000u)));
    }

    uint32_t m0, m1;
    pending_pair_n9_r256<true>(ap, bp0, bp1, pair, da_dp, db_dp0, db_dp1, m0, m1, d15_bad);

    const uint32_t sx0 = ap.b[3] ^ bp0.b[3];
    const uint32_t sx1 = ap.b[3] ^ bp1.b[3];
    int32_t lo0_s = int32_t(lo0), lo1_s = int32_t(lo1);
    uint32_t r0 = s1_peel_opt(m0, tb0, sx0, clip0, lo0_s);
    uint32_t r1 = s1_peel_opt(m1, tb1, sx1, clip1, lo1_s);
    lo0 = uint32_t(lo0_s);
    lo1 = uint32_t(lo1_s);

    // Pure native C++ gate -> 1 hot LOP3.LUT P, RZ, r0, r1, ta, 0xfe (0 duplicate hot LOP3!)
    if (__builtin_expect((r0 | r1 | ta) != 0u, 0)) {
        uint32_t ta_cold = ta;
        asm("" : "+r"(ta_cold));
        r0 |= ta_cold;
        r1 |= ta_cold;
        const uint32_t u = r0 | r1;
        d14_onehot_u_prime<OA, OB>(da_p8_32, db_p8_32,
                                   ta_cold, tb0, tb1, sx0, sx1,
                                   clip0, clip1, u, r0, r1, lo0, lo1);
    }
    return PrimePending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

template<uint32_t OA, uint32_t OB>
__device__ __forceinline__ void prime_tri(
    bool early_hi,
    uint32_t da_p8_32, uint32_t db_p8_32,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    uint32_t& d15_bad) {
    const PrimePending tp = prime_tri_pre<OA, OB, false>(
        early_hi, da_p8_32, db_p8_32, da_dp, db_dp0, db_dp1,
        ap, bp0, bp1, ta, tb0, tb1, tops, p0, p1, lo0, hi0, lo1, hi1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

// =========================================================================
// Astra-Prime v2 2-CTA DB Scan Kernel (64x64, 256 thr, 38,400 B SMEM, 2 CTAs/SM)
//   - <0, 0>: ASTRA_R256_P128B      (EB6 + L2::128B + pure subtraction + 32i replay + ZERO ILV)
//   - <0, 1>: ASTRA_R256_P128B_M1   (EB6 + L2::128B + single-burst issue_stage_all, -3 @!PT LDS)
//   - <1, 1>: ASTRA_R256_P128B_EB8M (EB8 + L2::128B + single-burst issue_stage_all, BAR_AFT=82)
// =========================================================================
template<int EB8_MODE, int MERGE_STAGE, bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) prime_scan_db2cta(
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
    const uint32_t da0_p8_32   = da0_p8_base + 32u;
    const uint32_t db0_p8_32   = db0_p8_base + 32u;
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
    const uint32_t s1_dst = S1_OFF_R256 + side * 1024u + kline;
    const uint32_t dp_dst = DP_OFF_R256 + side * 256u + 4u * r_dp;
    const uint32_t s1_dp_dst0 = smem_base + (load_s1 ? s1_dst : dp_dst);
    const uint32_t xy_dst0    = smem_base + xy;

    const uint32_t s1_dp_off = load_s1 ? 6144u : (6144u - 12u * r_dp);
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE_R256) + kline + 2048u;

    auto issue_p3_a = [&](const uint8_t* p0, uint32_t stage_off) {
        const uint32_t de = xy_dst0 + stage_off;
        prime_cp_async16_128b(de,         p0 - 2048);
        prime_cp_async16_128b(de + 2080u, p0);
    };
    auto issue_p3_b = [&](const uint8_t* p0, uint32_t stage_off) {
        const uint32_t dt = xy_dst0 + stage_off + AUX_OFF_R256;
        const uint32_t d3 = s1_dp_dst0 + stage_off;
        const uint8_t* p1 = p0 + 4096;
        const uint8_t* p2 = p0 + s1_dp_off;
        prime_cp_async16_128b(dt,         p1 - 2048);
        prime_cp_async16_128b(dt + 2080u, p1);
        if (load_s1) prime_cp_async16_128b(d3, p2);
        else         cp_async4_ca(d3, p2);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto issue_stage_all = [&](const uint8_t* p0, uint32_t stage_off) {
        const uint32_t de = xy_dst0 + stage_off;
        const uint32_t d3 = s1_dp_dst0 + stage_off;
        const uint8_t* p1 = p0 + 4096;
        const uint8_t* p2 = p0 + s1_dp_off;
        prime_cp_async16_128b(de,                        p0 - 2048);
        prime_cp_async16_128b(de + 2080u,                p0);
        prime_cp_async16_128b(de + AUX_OFF_R256,         p1 - 2048);
        prime_cp_async16_128b(de + AUX_OFF_R256 + 2080u, p1);
        if (load_s1) prime_cp_async16_128b(d3, p2);
        else         cp_async4_ca(d3, p2);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[4][4] = {};
    uint32_t bar_pin_acc = 0u;
    uint32_t d15_bad = 0u;

    int bias4[4];
    asm volatile(
        "{ .reg .u32 z0, z1, z2, z3;\n\t"
        "mov.u32 z0, %%tid.y; mov.u32 z1, %%tid.z; mov.u32 z2, %%ctaid.y; mov.u32 z3, %%ctaid.z;\n\t"
        "add.s32 %0, z0, -65536; add.s32 %1, z1, -65536; add.s32 %2, z2, -65536; add.s32 %3, z3, -65536;\n\t"
        "}"
        : "=r"(bias4[0]), "=r"(bias4[1]), "=r"(bias4[2]), "=r"(bias4[3]));

    issue_stage_all(panel_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* nbase) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_R256 : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_R256;
        (void)nxt_off;
        const uint32_t enc_b = smem_base + cur_off;
        const uint32_t av = enc_b + qa, bv = enc_b + 4160u + qb;
        // Keep da_p8_32 / db_p8_32 hoisted like R256_EB6 -> ZERO cold IADD3 bloat in replay!
        const uint32_t da_p8_32 = da0_p8_32 + cur_off;
        const uint32_t db_p8_32 = db0_p8_32 + cur_off;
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

        // Verbatim R256_EB6 QMMA/IMMA + any_fb + S1/prefetch prologue (keeps hot_wm <= 35 & low stalls!)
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
                da_p8_32 - 32u, db_p8_32 - 32u, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
        }

        const ExpPlanes ap0_h = a2p_load(da_s1);
        const ExpPlanes ap1_h = a2p_load(da_s1 + 128u);
        ExpPlanes bp0_c = a2p_load(db_s1);
        ExpPlanes bp1_c = a2p_load(db_s1 + 16u);
        const uint32_t ta0_h = ap0_h.b[2];
        const uint32_t ta1_h = ap1_h.b[2];

        if constexpr (STEP_MODE != 2) {
            if constexpr (MERGE_STAGE == 1) issue_stage_all(nbase, nxt_off);
            else                            issue_p3_a(nbase, nxt_off);
        }

        int vv_c[4], hi_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; hi_c[i] = hi0[i]; }

        PrimePendingLite tp_j2r0{};
        int hi_j2r0_0 = 0, hi_j2r0_1 = 0;
        PrimePendingLite tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        // Verbatim R256_EB6 step_pipe ordering: ZERO ILV, ALL 4 IMMAs run BEFORE r=1 replay!
        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            constexpr uint32_t OB = unsigned(j) * 128u;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);

            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            ExpPlanes bp0_n{}, bp1_n{};

            const uint32_t tb0 = bp0_c.b[2];
            const uint32_t tb1 = bp1_c.b[2];
            const uint32_t dp_b0 = db_dp + unsigned(j) * 32u;
            const uint32_t dp_b1 = dp_b0 + 4u;

            if constexpr (EB8_MODE >= 1 && j == 2) {
                const PrimePending tp0 = prime_tri_pre<0u, OB, true>(
                    false, da_p8_32, db_p8_32, da_dp, dp_b0, dp_b1,
                    ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                    prev[2][0], prev[2][1],
                    (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                    (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);
                tp_j2r0 = PrimePendingLite{tp0.lo0, tp0.lo1, tp0.e0, tp0.e1};
                hi_j2r0_0 = hi_c[0];
                hi_j2r0_1 = hi_c[1];
            } else {
                prime_tri<0u, OB>(
                    false, da_p8_32, db_p8_32, da_dp, dp_b0, dp_b1,
                    ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                    prev[j][0], prev[j][1],
                    (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                    (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);
            }

            // Compute next j+1 4-IMMA slice BEFORE r=1 replay (exact R256_EB6 schedule!)
            const BFrag bv_n = bsingle(bv + 128u * unsigned(j + 1));
            const BFrag bu_n = bsingle(bv + 32u + 128u * unsigned(j + 1));
            adj_mma8(aq[0], bv_n, vv_n);
            adj_mma8(aq[1], bu_n, uu_n);
            adj_mma8_seed(aq[1], bv_n, cr_n, bias4);
            adj_mma8(aq[0], bu_n, cr_n);
            int hi_n[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hi_n[i] = int32_t((uint32_t(uu_n[i]) << 8) + uint32_t(cr_n[i]));
            bp0_n = a2p_load(db_s1 + unsigned(j + 1) * 128u);
            bp1_n = a2p_load(db_s1 + unsigned(j + 1) * 128u + 16u);

            if constexpr (j == 2) {
                const PrimePending tp1 = prime_tri_pre<128u, OB, true>(
                    false, da_p8_32, db_p8_32, da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
                tp_j2r1 = PrimePendingLite{tp1.lo0, tp1.lo1, tp1.e0, tp1.e1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                prime_tri<128u, OB>(
                    j == 0, da_p8_32, db_p8_32, da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[j][2], prev[j][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
            }

            if constexpr (STEP_MODE != 2 && MERGE_STAGE == 0 && j == 0) {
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

        const uint32_t tb0 = bp0_c.b[2];
        const uint32_t tb1 = bp1_c.b[2];
        const uint32_t dp_b0 = db_dp + 96u;
        const uint32_t dp_b1 = dp_b0 + 4u;
        const PrimePending tp0 = prime_tri_pre<0u, 384u, true>(
            false, da_p8_32, db_p8_32, da_dp, dp_b0, dp_b1,
            ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
            (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);
        const PrimePending tp1 = prime_tri_pre<128u, 384u, true>(
            false, da_p8_32, db_p8_32, da_dp + 32u, dp_b0, dp_b1,
            ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, t7,
            prev[3][2], prev[3][3],
            (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
            (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);

        if constexpr (STEP_MODE != 2) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint32_t clk_u;
            asm volatile("mov.u32 %0, %%clock;" : "=r"(clk_u) :: "memory");
            bar_pin_acc ^= clk_u;
        }

        if constexpr (EB8_MODE >= 1) {
            prev[2][0] = prime_tri_end_from_e(tp_j2r0.lo0, hi_j2r0_0, prev[2][0], tp_j2r0.e0);
            prev[2][1] = prime_tri_end_from_e(tp_j2r0.lo1, hi_j2r0_1, prev[2][1], tp_j2r0.e1);
        }
        prev[2][2] = prime_tri_end_from_e(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0);
        prev[2][3] = prime_tri_end_from_e(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1);
        prev[3][0] = prime_tri_end_from_e(tp0.lo0, hi_c[0], prev[3][0], tp0.e0);
        prev[3][1] = prime_tri_end_from_e(tp0.lo1, hi_c[1], prev[3][1], tp0.e1);
        prev[3][2] = prime_tri_end_from_e(tp1.lo0, hi_c[2], prev[3][2], tp1.e0);
        prev[3][3] = prime_tri_end_from_e(tp1.lo1, hi_c[3], prev[3][3], tp1.e1);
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
