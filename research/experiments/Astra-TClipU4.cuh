// SPDX-License-Identifier: ISC
// Included inside namespace v122::r256 after Astra-TClip.cuh.
//
// Astra-TClipU4 v1:
//   1. ASTRA_R256_RCP: R256_EB6 (38,400 B SMEM, 0 LDG, 34.7 MiB L2) + MUFU.RCP/FMUL carry scaling
//      (-16 hot IADD3 moved to 76%-idle XU + 98%-idle FP32!) + hoisted d14_onehot_u_fast.
//   2. ASTRA_TCLIP_U4: 4-IMMA.S8 + 2-IMMA.U4 (m16n8k32.u4 + m16n8k64.u4) ZERO-LDG ALL-SMEM {5,7}
//      Tensor Clip-Counter + MUFU.RCP/FMUL carry scaling!
//      - 4-bit U4 packs BOTH am_u4 (1,024 B) + a10_u4 (1,024 B) in 2,048 B total (half bytes, half regs, 2x Tensor!)
//      - S1 (N, z10, z11, sign = 1,024 B) + tiny (256 B) + p8 (2,048 B) ALL stay in SMEM -> ZERO LDG in loop!
//      - STRIDE_TCU4 = 11,520 B/side -> STAGE_BYTES_TCU4 = 23,040 B -> SMEM_TCU4 = 46,080 B (2 CTAs/SM, 36 KB L1)
//      - Working set A (35.2 MiB) + 5 active B tiles (7.0 MiB) = 42.2 MiB < 48 MiB L2 (zero L2 thrashing!)
#pragma once

constexpr size_t   STRIDE_TCU4      = 11520u;
constexpr size_t   TILE_BYTES_TCU4  = 128u * STRIDE_TCU4; // 1,474,560 B (== 128 * STRIDE_5P)
constexpr uint32_t STAGE_BYTES_TCU4 = 23040u;
constexpr size_t   SMEM_TCU4        = 46080u;

// Per-stage SMEM offsets for TClipU4:
//   [    0 ..  8191] v/u   : A_v(0), A_u(2048), B_v(4096), B_u(6144)
//   [ 8192 .. 12287] u4    : A_am(8192), A_a10(9216), B_am(10240), B_a10(11264)
//   [12288 .. 20479] e5/p8 : A_e5(12288), A_p8(14336), B_e5(16384), B_p8(18432)
//   [20480 .. 22527] S1    : A_S1(20480), B_S1(21504)
//   [22528 .. 23039] tiny  : A_tiny(22528), B_tiny(22784)
constexpr uint32_t TCU4_VU_B_OFF    = 4096u;
constexpr uint32_t TCU4_U4_A_OFF    = 8192u;
constexpr uint32_t TCU4_U4_B_OFF    = 10240u;
constexpr uint32_t TCU4_E5_A_OFF    = 12288u;
constexpr uint32_t TCU4_P8_A_OFF    = 14336u;
constexpr uint32_t TCU4_E5_B_OFF    = 16384u;
constexpr uint32_t TCU4_P8_B_OFF    = 18432u;
constexpr uint32_t TCU4_S1_A_OFF    = 20480u;
constexpr uint32_t TCU4_S1_B_OFF    = 21504u;
constexpr uint32_t TCU4_TINY_A_OFF  = 22528u;
constexpr uint32_t TCU4_TINY_B_OFF  = 22784u;

// Bit-exact power-of-2 carry scaling on XU + FP32 pipes (-16 hot INT32 IADD3/K32!):
// For sc_u = 2^(d - 24): (-p_u) * rcp.approx.f32(sc_u) == u2f(p_u - sc_u - 0x40800000u).
__device__ __forceinline__ int32_t rcp_f2i_carry(uint32_t p_u, uint32_t sc_u) {
    float inv_sc, neg_scaled;
    int32_t res;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv_sc) : "f"(__uint_as_float(sc_u)));
    asm("mul.f32 %0, %1, %2;" : "=f"(neg_scaled) : "f"(-__uint_as_float(p_u)), "f"(inv_sc));
    asm("cvt.rzi.s32.f32 %0, %1;" : "=r"(res) : "f"(neg_scaled));
    return res;
}

__device__ __forceinline__ uint32_t r256_tri_end_f2i_rcp(
    uint32_t lo_u, int32_t hi_b, uint32_t p_old, uint32_t e, uint32_t sc) {
    const int32_t neg_j = rcp_f2i_carry(p_old, sc);
    const int32_t s32 = r256_shift_combine(lo_u, hi_b, e, neg_j);
    float f;
    asm("cvt.rz.f32.s32 %0, %1;" : "=f"(f) : "r"(s32));
    return __float_as_uint(f * __uint_as_float(sc));
}

__device__ __forceinline__ uint2 ldsm_u4_x2(uint32_t addr) {
    uint2 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "r"(addr));
    return r;
}

__device__ __forceinline__ uint32_t ldsm_u4_x1(uint32_t addr) {
    uint32_t r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                 : "=r"(r) : "r"(addr));
    return r;
}

__device__ __forceinline__ void imma_u4_k32(uint2 a, uint32_t b, int (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.u4.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(b));
}

__device__ __forceinline__ void imma_u4_k64(
    uint2 a0, uint2 a1, uint32_t b0, uint32_t b1, int (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0.x), "r"(a0.y), "r"(a1.x), "r"(a1.y), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld_shared_u4(uint32_t addr) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr) : "memory");
    return r;
}

// =========================================================================
// 1. ASTRA_R256_RCP: R256_EB6 + MUFU.RCP/FMUL carry scaling + hoisted d14_onehot_u_fast
// =========================================================================
template<bool DEFER_F2I>
__device__ __forceinline__ R256Pending r256_rcp_tri_pre(
    bool early_hi,
    uint32_t da_p8, uint32_t db_p8,
    uint32_t oa, uint32_t ob,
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

    uint32_t clip0, clip1, sc0, sc1;
    int32_t pre0 = 0, pre1 = 0;
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc0) : "r"(e0));
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc1) : "r"(e1));
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    if constexpr (!DEFER_F2I) {
        pre0 = rcp_f2i_carry(p0, sc0);
    }
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    if constexpr (!DEFER_F2I) {
        pre1 = rcp_f2i_carry(p1, sc1);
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
    if (__builtin_expect((r0 | r1 | ta) != 0u, 0)) {
        uint32_t ta_cold = ta;
        asm("" : "+r"(ta_cold));
        r0 |= ta_cold;
        r1 |= ta_cold;
        d14_onehot_u_fast(da_p8, db_p8, oa, ob, ta_cold, tb0, tb1, sx0, sx1,
                          clip0, clip1, r0, r1, lo0, lo1);
    }
    return R256Pending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

__device__ __forceinline__ void r256_rcp_tri(
    bool early_hi,
    uint32_t da_p8, uint32_t db_p8,
    uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    uint32_t& d15_bad) {
    const R256Pending tp = r256_rcp_tri_pre<false>(
        early_hi, da_p8, db_p8, oa, ob, da_dp, db_dp0, db_dp1,
        ap, bp0, bp1, ta, tb0, tb1, tops, p0, p1, lo0, hi0, lo1, hi1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

template<bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) r256_rcp_scan_db2cta(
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
        if (load_s1) cp_async16_ca(enc_b + s1_dst, base + 8192u);
        else         cp_async4_ca(enc_b + dp_dst, base + dp_src_off);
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
        if (load_s1) cp_async16_ca(enc_b + s1_dst, base + 8192u);
        else         cp_async4_ca(enc_b + dp_dst, base + dp_src_off);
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

        const ExpPlanes ap0_h = load_planes_s1(da_s1);
        const ExpPlanes ap1_h = load_planes_s1(da_s1 + 128u);
        ExpPlanes bp0_c = load_planes_s1(db_s1);
        ExpPlanes bp1_c = load_planes_s1(db_s1 + 16u);
        int vv_c[4], hi_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; hi_c[i] = hi0[i]; }

        if constexpr (STEP_MODE != 2) issue_p3_a(nbase, nxt_off);

        R256PendingLite tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);
            const uint32_t ob_j  = unsigned(j) * 128u;
            const uint32_t dbi0  = db_dp + unsigned(j) * 32u;
            const uint32_t dbi1  = dbi0 + 4u;

            r256_rcp_tri(
                j > 0, da_p8, db_p8, 0u, ob_j, da_dp, dbi0, dbi1,
                ap0_h, bp0_c, bp1_c, ap0_h.b[2], bp0_c.b[2], bp1_c.b[2], pair0,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);

            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            const BFrag bv_n = bsingle(bv + 128u * unsigned(j + 1));
            const BFrag bu_n = bsingle(bv + 128u * unsigned(j + 1) + 32u);
            adj_mma8(aq[0], bv_n, vv_n);
            adj_mma8(aq[1], bu_n, uu_n);
            adj_mma8_seed(aq[1], bv_n, cr_n, bias4);
            adj_mma8(aq[0], bu_n, cr_n);
            int hi_n[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hi_n[i] = int32_t((uint32_t(uu_n[i]) << 8) + uint32_t(cr_n[i]));

            const ExpPlanes bp0_n = load_planes_s1(db_s1 + unsigned(j + 1) * 128u);
            const ExpPlanes bp1_n = load_planes_s1(db_s1 + unsigned(j + 1) * 128u + 16u);

            if constexpr (j == 2) {
                const R256Pending tp = r256_rcp_tri_pre<true>(
                    true, da_p8, db_p8, 128u, ob_j, da_dp + 32u, dbi0, dbi1,
                    ap1_h, bp0_c, bp1_c, ap1_h.b[2], bp0_c.b[2], bp1_c.b[2], pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
                tp_j2r1 = R256PendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                r256_rcp_tri(
                    true, da_p8, db_p8, 128u, ob_j, da_dp + 32u, dbi0, dbi1,
                    ap1_h, bp0_c, bp1_c, ap1_h.b[2], bp0_c.b[2], bp1_c.b[2], pair1,
                    prev[j][2], prev[j][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
            }

            if constexpr (STEP_MODE != 2 && j == 0) issue_p3_b(nbase, nxt_off);
#pragma unroll
            for (int i = 0; i < 4; ++i) { vv_c[i] = vv_n[i]; hi_c[i] = hi_n[i]; }
            bp0_c = bp0_n; bp1_c = bp1_n;
        };

        step_pipe(JTag<0>{});
        step_pipe(JTag<1>{});
        step_pipe(JTag<2>{});

        const uint32_t dbi0_3 = db_dp + 96u, dbi1_3 = dbi0_3 + 4u;
        const R256Pending tp0 = r256_rcp_tri_pre<true>(
            true, da_p8, db_p8, 0u, 384u, da_dp, dbi0_3, dbi1_3,
            ap0_h, bp0_c, bp1_c, ap0_h.b[2], bp0_c.b[2], bp1_c.b[2], t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
            (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);
        const R256Pending tp1 = r256_rcp_tri_pre<true>(
            true, da_p8, db_p8, 128u, 384u, da_dp + 32u, dbi0_3, dbi1_3,
            ap1_h, bp0_c, bp1_c, ap1_h.b[2], bp0_c.b[2], bp1_c.b[2], t7,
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

        prev[2][2] = r256_tri_end_f2i_rcp(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
        prev[2][3] = r256_tri_end_f2i_rcp(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        prev[3][0] = r256_tri_end_f2i_rcp(tp0.lo0, hi_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = r256_tri_end_f2i_rcp(tp0.lo1, hi_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = r256_tri_end_f2i_rcp(tp1.lo0, hi_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = r256_tri_end_f2i_rcp(tp1.lo1, hi_c[3], prev[3][3], tp1.e1, tp1.sc1);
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
// 2. ASTRA_TCLIP_U4: ZERO-LDG ALL-SMEM 4-IMMA.S8 + 2-IMMA.U4 + MUFU.RCP
// =========================================================================
__device__ __forceinline__ uint32_t tcu4_operand(
    const uint8_t* tile_base, unsigned k, unsigned row, unsigned lane) {
    const uint8_t* panel = tile_base + size_t(k) * STRIDE_TCU4;
    const unsigned p = panel[8192u + 32u * row + lane];
    const unsigned sign = *reinterpret_cast<const uint32_t*>(panel + 10240u + 16u * row + 12u);
    return p | (((sign >> lane) & 1u) << 8);
}

__device__ __forceinline__ void tcu4_repair_d15(
    uint32_t (&prev)[4][4],
    const uint8_t* a, const uint8_t* b,
    unsigned tile_a, unsigned tile_b,
    unsigned wr, unsigned wc, unsigned lane, uint32_t bad) {
    a += size_t(tile_a) * TILE_BYTES_TCU4;
    b += size_t(tile_b) * TILE_BYTES_TCU4;
#pragma unroll 1
    while (bad) {
        const unsigned src = __ffs(bad) - 1u;
        bad &= bad - 1u;
        const unsigned row = wr * 16u + (src >> 2);
#pragma unroll 1
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned col = wc * 32u + (src & 3u) * 2u + j * 8u;
            uint32_t v[4] = {};
#pragma unroll 1
            for (unsigned k = 0; k < 128u; ++k) {
                const uint32_t a0 = tcu4_operand(a, k, row, lane);
                const uint32_t a1 = tcu4_operand(a, k, row + 8u, lane);
                const uint32_t b0 = tcu4_operand(b, k, col, lane);
                const uint32_t b1 = tcu4_operand(b, k, col + 1u, lane);
                v[0] = r256_exact_step(a0, b0, v[0]);
                v[1] = r256_exact_step(a0, b1, v[1]);
                v[2] = r256_exact_step(a1, b0, v[2]);
                v[3] = r256_exact_step(a1, b1, v[3]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t word = __float_as_uint(__uint_as_float(v[i]) * 0x1p-6f);
#pragma unroll
                for (unsigned r = 0; r < 4u; ++r) {
                    if (src == lane && r == j) prev[r][i] = word;
                }
            }
        }
    }
}

// Cold handler reading S1 from SMEM (LDS.128, ZERO LDG!) and replaying on linear SMEM p8!
__device__ __forceinline__ void tcu4_cold_replay_smem(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    uint32_t s1_a_addr, uint32_t s1_b_addr,
    uint32_t pair, uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& lo0, uint32_t& lo1, uint32_t& d15_bad) {
    const uint4 sa  = ld_shared_u4(s1_a_addr);
    const uint4 sb0 = ld_shared_u4(s1_b_addr);
    const uint4 sb1 = ld_shared_u4(s1_b_addr + 16u);

    uint32_t m0 = 0u, m1 = 0u;
    asm("{\n\t"
        ".reg .b32 mag, cut, ae0, ae1, be0, be1, t0, t1;\n\t"
        ".reg .pred c0, c1, d0, d1, e0, e1, e_any;\n\t"
        "abs.f16x2 mag, %3;\n\t"
        "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "mov.b32 cut, 0x47804780; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
        "or.pred e_any, e0, e1;\n\t"
        "@e_any or.b32 %2, %2, 1;\n\t"
        "selp.b32 ae0, %5,  0, c0; @d0 or.b32 ae0, ae0, %6;\n\t"
        "selp.b32 be0, %8,  0, c0; @d0 or.b32 be0, be0, %9;\n\t"
        "lop3.b32 t0,  %4,  %7,  be0, 0xe0;\n\t"
        "lop3.b32 %0,  ae0, %7,  t0,  0xea;\n\t"
        "selp.b32 ae1, %5,  0, c1; @d1 or.b32 ae1, ae1, %6;\n\t"
        "selp.b32 be1, %11, 0, c1; @d1 or.b32 be1, be1, %12;\n\t"
        "lop3.b32 t1,  %4,  %10, be1, 0xe0;\n\t"
        "lop3.b32 %1,  ae1, %10, t1,  0xea;\n\t"
        "}"
        : "=r"(m0), "=r"(m1), "+r"(d15_bad)
        : "r"(pair),
          "r"(sa.x), "r"(sa.y), "r"(sa.z),
          "r"(sb0.x), "r"(sb0.y), "r"(sb0.z),
          "r"(sb1.x), "r"(sb1.y), "r"(sb1.z));

    const uint32_t sx0 = sa.w ^ sb0.w;
    const uint32_t sx1 = sa.w ^ sb1.w;
    uint32_t r0 = m0 | ta | tb0;
    uint32_t r1 = m1 | ta | tb1;
    if ((r0 | r1) != 0u) {
        tc7_onehot_linear_smem(
            a_p8_ptr, b_p8_ptr, ta, tb0, tb1, sx0, sx1,
            clip0, clip1, r0, r1, lo0, lo1);
    }
}

template<bool DEFER_F2I>
__device__ __forceinline__ R256Pending tcu4_tri_pre(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    uint32_t s1_a_addr, uint32_t s1_b_addr,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t p0, uint32_t p1,
    uint32_t lo0, uint32_t lo1,
    int32_t c12_0, int32_t c12_1, int32_t cx_0, int32_t cx_1,
    uint32_t& d15_bad) {

    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));

    uint32_t mx;
    const uint32_t cut = (tops >> 3) + 0x3b003b00u;
    asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx) : "r"(pair), "r"(cut));
    const uint32_t e0 = mx >> 7;
    const uint32_t e1 = mx >> 23;

    uint32_t clip0, clip1, sc0, sc1;
    int32_t pre0 = 0, pre1 = 0;
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc0) : "r"(e0));
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc1) : "r"(e1));
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    if constexpr (!DEFER_F2I) {
        pre0 = rcp_f2i_carry(p0, sc0);
    }
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    if constexpr (!DEFER_F2I) {
        pre1 = rcp_f2i_carry(p1, sc1);
    }

    uint32_t cold_flag;
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, t_any, m_max;\n\t"
        ".reg .pred c0, c1, d0, d1, d_any, f_any, g_any, n0, n1;\n\t"
        "abs.f16x2 mag, %3;\n\t"
        "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "or.pred d_any, d0, d1;\n\t"
        "mov.b32 m0, %4; mov.b32 m1, %5;\n\t"
        "@c0 add.u32 m0, m0, %6;\n\t"
        "@c1 add.u32 m1, m1, %7;\n\t"
        "lop3.b32 t_any, %8, %9, %10, 0xfe;\n\t"
        "setp.ne.or.u32 f_any, t_any, 0, d_any;\n\t"
        "max.u32 m_max, m0, m1;\n\t"
        "setp.gt.or.u32 g_any, m_max, 49, f_any;\n\t"
        "setp.eq.and.u32 n0, m0, 35, !g_any;\n\t"
        "setp.eq.and.u32 n1, m1, 35, !g_any;\n\t"
        "@n0 add.u32 %0, %0, %11;\n\t"
        "@n1 add.u32 %1, %1, %12;\n\t"
        "selp.u32 %2, 1, 0, g_any;\n\t"
        "}"
        : "+r"(lo0), "+r"(lo1), "=r"(cold_flag)
        : "r"(pair),
          "r"(uint32_t(c12_0)), "r"(uint32_t(c12_1)),
          "r"(uint32_t(cx_0)),  "r"(uint32_t(cx_1)),
          "r"(ta), "r"(tb0), "r"(tb1),
          "r"(clip0), "r"(clip1));

    if (__builtin_expect(cold_flag != 0u, 0)) {
        tcu4_cold_replay_smem(
            a_p8_ptr, b_p8_ptr, s1_a_addr, s1_b_addr,
            pair, ta, tb0, tb1, clip0, clip1,
            lo0, lo1, d15_bad);
    }

    return R256Pending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

__device__ __forceinline__ void tcu4_tri(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    uint32_t s1_a_addr, uint32_t s1_b_addr,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    int32_t c12_0, int32_t c12_1, int32_t cx_0, int32_t cx_1,
    uint32_t& d15_bad) {
    const R256Pending tp = tcu4_tri_pre<false>(
        a_p8_ptr, b_p8_ptr, s1_a_addr, s1_b_addr,
        ta, tb0, tb1, tops, p0, p1, lo0, lo1, c12_0, c12_1, cx_0, cx_1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

template<bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) tclip_u4_scan_db2cta(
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

    const uint32_t da0_p8_base   = smem_base + TCU4_P8_A_OFF   + 32u * row0;
    const uint32_t db0_p8_base   = smem_base + TCU4_P8_B_OFF   + 32u * col0;
    const uint32_t da0_s1_base   = smem_base + TCU4_S1_A_OFF   + 16u * row0;
    const uint32_t db0_s1_base   = smem_base + TCU4_S1_B_OFF   + 16u * col0;
    const uint32_t da0_tiny_base = smem_base + TCU4_TINY_A_OFF + 4u * row0;
    const uint32_t db0_tiny_base = smem_base + TCU4_TINY_B_OFF + 4u * col0;

    // XOR-swizzled 32 B/row LDSM.x4/x2 for v, u, e5 (0 bank conflicts, 0 padding)
    const unsigned row_a_x = wr * 16u + (lane & 15u);
    const unsigned qa_x = 32u * row_a_x + (((lane >> 4) << 4) ^ ((row_a_x & 4u) << 2));
    const unsigned col_b_x = wc * 32u + (lane & 7u);
    const unsigned qb_x = 32u * col_b_x + ((((lane >> 3) & 1u) << 4) ^ ((col_b_x & 4u) << 2));

    // Linear 16 B/row LDSM.x2/x1 for U4 am_u4 & a10_u4 (0 bank conflicts naturally!)
    const unsigned qa_u4 = 16u * row_a_x;
    const unsigned qb_u4 = 16u * col_b_x;

    // 6-LDGSTS coalesced loader (128 threads/side)
    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = v100::single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const bool load_s1 = ((tx & 64u) == 0u);
    const unsigned r_tiny = tx & 63u;
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * TILE_BYTES_TCU4;

    auto issue_stage_all = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + side * TCU4_VU_B_OFF + kline,         base + kline);
        cp_async16_ca(sb + side * TCU4_VU_B_OFF + 2048u + kline, base + 2048u + kline);
        cp_async16_ca(sb + TCU4_U4_A_OFF + side * 2048u + kline, base + 4096u + kline);
        cp_async16_ca(sb + TCU4_E5_A_OFF + side * 4096u + kline, base + 6144u + kline);
        cp_async16_ca(sb + TCU4_E5_A_OFF + side * 4096u + 2048u + kline, base + 8192u + kline);
        if (load_s1) {
            cp_async16_ca(sb + TCU4_S1_A_OFF + side * 1024u + kline, base + 10240u + kline);
        } else {
            cp_async4_ca(sb + TCU4_TINY_A_OFF + side * 256u + 4u * r_tiny, base + 11264u + 4u * r_tiny);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto issue_p3_a = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + side * TCU4_VU_B_OFF + kline,         base + kline);
        cp_async16_ca(sb + side * TCU4_VU_B_OFF + 2048u + kline, base + 2048u + kline);
        cp_async16_ca(sb + TCU4_U4_A_OFF + side * 2048u + kline, base + 4096u + kline);
    };
    auto issue_p3_b = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + TCU4_E5_A_OFF + side * 4096u + kline, base + 6144u + kline);
        cp_async16_ca(sb + TCU4_E5_A_OFF + side * 4096u + 2048u + kline, base + 8192u + kline);
        if (load_s1) {
            cp_async16_ca(sb + TCU4_S1_A_OFF + side * 1024u + kline, base + 10240u + kline);
        } else {
            cp_async4_ca(sb + TCU4_TINY_A_OFF + side * 256u + 4u * r_tiny, base + 11264u + 4u * r_tiny);
        }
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
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_TCU4 : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_TCU4;
        const uint32_t sb = smem_base + cur_off;

        const uint32_t av_p  = sb + qa_x;
        const uint32_t au_p  = sb + 2048u + qa_x;
        const uint32_t bv_p  = sb + TCU4_VU_B_OFF + qb_x;
        const uint32_t bu_p  = sb + TCU4_VU_B_OFF + 2048u + qb_x;
        const uint32_t am_p  = sb + TCU4_U4_A_OFF + qa_u4;
        const uint32_t a10_p = sb + TCU4_U4_A_OFF + 1024u + qa_u4;
        const uint32_t bm_p  = sb + TCU4_U4_B_OFF + qb_u4;
        const uint32_t b10_p = sb + TCU4_U4_B_OFF + 1024u + qb_u4;
        const uint32_t e5_a  = sb + TCU4_E5_A_OFF + qa_x;
        const uint32_t e5_b  = sb + TCU4_E5_B_OFF + qb_x;

        const uint32_t da_p8 = da0_p8_base + cur_off;
        const uint32_t db_p8 = db0_p8_base + cur_off;
        const uint32_t da_s1 = da0_s1_base + cur_off;
        const uint32_t db_s1 = db0_s1_base + cur_off;
        const uint32_t da_t  = da0_tiny_base + cur_off;
        const uint32_t db_t  = db0_tiny_base + cur_off;

        uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
        const AFrag a_e5 = v70_a_matrix<0>(e5_a);
        auto run_e5 = [&](int jj, uint32_t& p_lo, uint32_t& p_hi) {
            float a[4] = {};
            e5m2_qmma(a_e5, bsingle(e5_b + 256u * unsigned(jj)), a);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_lo) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_hi) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        };

        // Load A fragments ONCE: av(4), au(4), am_u4(2), a10_u4(2) = only 12 regs total!
        const AFrag av_f  = v70_a_matrix<0>(av_p);
        const AFrag au_f  = v70_a_matrix<0>(au_p);
        const uint2 am_f  = ldsm_u4_x2(am_p);
        const uint2 a10_f = ldsm_u4_x2(a10_p);

        int vv_c[4] = {}, uu0[4] = {}, cr0[4];
        int c12_c[4] = {}, cx_c[4] = {};

        // j=0: 4 E5M2 QMMA + 4 S8 IMMA + 2 U4 IMMA (k32 + k64)!
        const BFrag bv0    = bsingle(bv_p);
        const BFrag bu0    = bsingle(bu_p);
        const uint32_t bm0  = ldsm_u4_x1(bm_p);
        const uint32_t b100 = ldsm_u4_x1(b10_p);
        run_e5(0, t0, t1);
        adj_mma8(av_f, bv0, vv_c);
        imma_u4_k32(am_f, bm0, c12_c);
        run_e5(1, t2, t3);
        adj_mma8(au_f, bu0, uu0);
        imma_u4_k64(am_f, a10_f, b100, bm0, cx_c);
        run_e5(2, t4, t5);
        adj_mma8_seed(au_f, bv0, cr0, bias4);
        run_e5(3, t6, t7);
        adj_mma8(av_f, bu0, cr0);

        int hi_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) hi_c[i] = int32_t((uint32_t(uu0[i]) << 8) + uint32_t(cr0[i]));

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
            tc7_patch_e5m2_tops_linear_smem<COUNT_FB>(
                da_p8, db_p8, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
        }

        uint32_t ta0_h, ta1_h, tb0_c, tb1_c;
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(ta0_h) : "r"(da_t) : "memory");
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(ta1_h) : "r"(da_t + 32u) : "memory");
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb0_c) : "r"(db_t) : "memory");
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb1_c) : "r"(db_t + 4u) : "memory");

        if constexpr (STEP_MODE != 2) issue_p3_a(nbase, nxt_off);

        R256PendingLite tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);
            const uint32_t b_p8_j = db_p8 + unsigned(j) * 256u;
            const uint32_t s1_b_j = db_s1 + unsigned(j) * 128u;

            tcu4_tri(
                da_p8, b_p8_j, da_s1, s1_b_j,
                ta0_h, tb0_c, tb1_c, pair0,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1],
                c12_c[0], c12_c[1], cx_c[0], cx_c[1], d15_bad);

            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            int c12_n[4] = {}, cx_n[4] = {};
            const uint32_t joff_x  = 256u * unsigned(j + 1);
            const uint32_t joff_u4 = 128u * unsigned(j + 1);
            const BFrag bv_n    = bsingle(bv_p + joff_x);
            const BFrag bu_n    = bsingle(bu_p + joff_x);
            const uint32_t bm_n  = ldsm_u4_x1(bm_p + joff_u4);
            const uint32_t b10_n = ldsm_u4_x1(b10_p + joff_u4);
            adj_mma8(av_f, bv_n, vv_n);
            imma_u4_k32(am_f, bm_n, c12_n);
            adj_mma8(au_f, bu_n, uu_n);
            imma_u4_k64(am_f, a10_f, b10_n, bm_n, cx_n);
            adj_mma8_seed(au_f, bv_n, cr_n, bias4);
            adj_mma8(av_f, bu_n, cr_n);
            int hi_n[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hi_n[i] = int32_t((uint32_t(uu_n[i]) << 8) + uint32_t(cr_n[i]));

            uint32_t tb0_n, tb1_n;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb0_n) : "r"(db_t + unsigned(j + 1) * 32u) : "memory");
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb1_n) : "r"(db_t + unsigned(j + 1) * 32u + 4u) : "memory");

            if constexpr (j == 2) {
                const R256Pending tp = tcu4_tri_pre<true>(
                    da_p8 + 256u, b_p8_j, da_s1 + 128u, s1_b_j,
                    ta1_h, tb0_c, tb1_c, pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u,
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u,
                    c12_c[2], c12_c[3], cx_c[2], cx_c[3], d15_bad);
                tp_j2r1 = R256PendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                tcu4_tri(
                    da_p8 + 256u, b_p8_j, da_s1 + 128u, s1_b_j,
                    ta1_h, tb0_c, tb1_c, pair1,
                    prev[j][2], prev[j][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3],
                    c12_c[2], c12_c[3], cx_c[2], cx_c[3], d15_bad);
            }

            if constexpr (STEP_MODE != 2 && j == 0) issue_p3_b(nbase, nxt_off);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vv_c[i] = vv_n[i]; hi_c[i] = hi_n[i];
                c12_c[i] = c12_n[i]; cx_c[i] = cx_n[i];
            }
            tb0_c = tb0_n; tb1_c = tb1_n;
        };

        step_pipe(JTag<0>{});
        step_pipe(JTag<1>{});
        step_pipe(JTag<2>{});

        const R256Pending tp0 = tcu4_tri_pre<true>(
            da_p8, db_p8 + 768u, da_s1, db_s1 + 384u,
            ta0_h, tb0_c, tb1_c, t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u,
            (uint32_t(vv_c[1]) << 6) + 0x40000000u,
            c12_c[0], c12_c[1], cx_c[0], cx_c[1], d15_bad);
        const R256Pending tp1 = tcu4_tri_pre<true>(
            da_p8 + 256u, db_p8 + 768u, da_s1 + 128u, db_s1 + 384u,
            ta1_h, tb0_c, tb1_c, t7,
            prev[3][2], prev[3][3],
            (uint32_t(vv_c[2]) << 6) + 0x40000000u,
            (uint32_t(vv_c[3]) << 6) + 0x40000000u,
            c12_c[2], c12_c[3], cx_c[2], cx_c[3], d15_bad);

        if constexpr (STEP_MODE != 2) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint32_t clk_u;
            asm volatile("mov.u32 %0, %%clock;" : "=r"(clk_u) :: "memory");
            bar_pin_acc ^= clk_u;
        }

        prev[2][2] = r256_tri_end_f2i_rcp(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
        prev[2][3] = r256_tri_end_f2i_rcp(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        prev[3][0] = r256_tri_end_f2i_rcp(tp0.lo0, hi_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = r256_tri_end_f2i_rcp(tp0.lo1, hi_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = r256_tri_end_f2i_rcp(tp1.lo0, hi_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = r256_tri_end_f2i_rcp(tp1.lo1, hi_c[3], prev[3][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_ptr = panel_base + STRIDE_TCU4;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_ptr);
        next_ptr += STRIDE_TCU4;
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
        tcu4_repair_d15(prev, pack_a, pack_b, out_tc.row, out_tc.col,
                        out_tid >> 6, (out_tid >> 5) & 1u, out_tid & 31u, bad_d15);
    }
    v122_epilogue_tile(prev, out_tc.row, out_tc.col, out_tid & 3u, out_tid & 31u,
                       key, bound, count, hits, digests);
}

// =========================================================================
// Astra-TClipU4 Packer (11,520 B/panel: v, u, am_u4, a10_u4, e5, p8, S1, tiny)
// =========================================================================
template<int ROWS>
__global__ void __maxnreg__(36) tclip_u4_pack(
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
    const uint32_t val = v74::packed_valuation(word);

    uint32_t wv = 0u, wu = 0u, we5 = 0u, p8_word = 0u;
    uint16_t u4_am = 0u, u4_a10 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u;
        encode_r256(x, v, u);
        const unsigned z = (val >> (8 * i)) & 0xfu;
        const uint8_t w57 = (x & 128u) ? 5u : 7u;
        const uint8_t am  = (z >= 4u && z <= 9u) ? w57 : 0u;
        const uint8_t a10 = (z == 10u) ? w57 : 0u;
        const uint8_t e5  = v100::encode_e5m2_anchor(x, IS_A);
        const uint8_t exp = (x >> 3) & 0xfu;
        const uint8_t p8  = exp ? uint8_t(((exp - 1u) << 4) | 8u | (x & 7u)) : uint8_t(x & 7u);
        wv      |= uint32_t(uint8_t(v)) << (8 * i);
        wu      |= uint32_t(uint8_t(u)) << (8 * i);
        u4_am   |= uint16_t(am)         << (4 * i);
        u4_a10  |= uint16_t(a10)        << (4 * i);
        we5     |= uint32_t(e5)         << (8 * i);
        p8_word |= uint32_t(p8)         << (8 * i);
    }

    const unsigned start = 4u * part;
    const unsigned sw = start ^ ((local & 4u) << 2);
    uint8_t* const line = packed + size_t(tile_idx) * TILE_BYTES_TCU4 + size_t(k_idx) * STRIDE_TCU4;
    const unsigned xoff = 32u * local + sw;
    *reinterpret_cast<uint32_t*>(line +        xoff) = wv;
    *reinterpret_cast<uint32_t*>(line + 2048u + xoff) = wu;
    *reinterpret_cast<uint16_t*>(line + 4096u + 16u * local + 2u * part) = u4_am;
    *reinterpret_cast<uint16_t*>(line + 5120u + 16u * local + 2u * part) = u4_a10;
    *reinterpret_cast<uint32_t*>(line + 6144u + xoff) = we5;
    *reinterpret_cast<uint32_t*>(line + 8192u + 32u * local + start) = p8_word;

    uint32_t planes[4];
#pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        uint32_t bits = v74::local_plane(val, p, part);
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
        *reinterpret_cast<uint4*>(line + 10240u + 16u * local) = make_uint4(N, z10, z11, signs);
        *reinterpret_cast<uint32_t*>(line + 11264u + 4u * local) = tiny;
    }
}
