// SPDX-License-Identifier: ISC
// Included inside namespace v122::r256 after Astra-R256.cuh.
//
// Astra-Next v1 — Three Single-Variable-Isolated Arms vs Frozen Champion ASTRA_R256_EB6:
//   1. ASTRA_R256_ONESHOT:
//      Exact R256_EB6 hot path verbatim (9,472 B panel, 38,400 B SMEM, 2 CTAs/SM, 0 LDG);
//      ONLY upgrades sparse replay d14_onehot_u -> d14_onehot_oneshot:
//        - Bakes +32 p8 offset into prologue base pointers (-2 IADD3/cold entry).
//        - Schedules all independent bit-clear / tiny / neg / mask / predicate ops inside
//          the 28-cycle LDS.U8 latency shadow.
//        - Collapses 4-hop serial tail (lop3 -> sub -> neg -> add, 16 cyc) into 2-hop
//          (and -> predicated add/sub, 8 cyc) using mask = tiny ? ~clip : clip.
//   2. ASTRA_R256_FPMIX:
//      Exact R256_EB6 layout (9,472 B panel, 0 LDG, 2 CTAs/SM) + 512 B static SMEM LUT
//      (32 x uint4{sc, inv_sc, sh, clip}, SMEM_FPMIX = 38,912 B):
//        - Migrates 64 hot INT32 ops/K32 (16 IMAD sc, 16 BMSK clip, 16 IADD3 14-e,
//          16 IADD3 p0-sc-0x40800000) to LDS.128 LUT + 16 FMUL(p0, inv_sc) on the
//          97%-idle FP32 pipe (ZERO MUFU.RCP, ZERO I2FP!).
//        - Deferred post-barrier accs store only {lo0, lo1, d0, d1} (4 regs) to hold <=128 regs.
//   3. ASTRA_U4PEEL:
//      Pure IMMA.U4 Tensor Clip-Counter stripped of all TClipU4 confounders:
//        - {6, 7} 4-bit U4 encoding (0->0, 1 pos->36/49, 1 neg->42, >=2-> >=72 >= 64).
//        - Merged LDSM.x4 (am+a10) and LDSM.x2 (bm+b10) (-5 LDSM/K32), LDS.64 (tb0,tb1) (-4 LDS).
//        - 4 x m16n8k32.u4 + 4 x m16n8k64.u4 (48 cyc/warp on 352.69 T U4 Tensor Core).
//        - ZERO MUFU.RCP (exact R256_EB6 IADD3 carry scaling!), ZERO hot N9/sx/s1_peel,
//          ZERO LDG (11,520 B panel, SMEM_U4PEEL = 46,080 B, 2 CTAs/SM, 42.2 MiB < 48 MiB L2).
#pragma once

constexpr size_t   SMEM_FPMIX       = SMEM_R256 + 512u; // 38,912 B (2 CTAs/SM)
constexpr uint32_t FPMIX_LUT_OFF    = 38400u;           // 32 x uint4{sc, inv_sc, sh, clip}

constexpr size_t   STRIDE_U4P       = 11520u;
constexpr size_t   TILE_BYTES_U4P   = 128u * STRIDE_U4P; // 1,474,560 B (== 128 * STRIDE_5P)
constexpr uint32_t STAGE_BYTES_U4P  = 23040u;
constexpr size_t   SMEM_U4P         = 46080u;            // 2 CTAs/SM

// Per-stage SMEM offsets for ASTRA_U4PEEL (0 LDG, all-SMEM, 2 CTAs/SM):
//   [    0 ..  8191] v/u   : A_v(0), A_u(2048), B_v(4096), B_u(6144)
//   [ 8192 .. 12287] u4    : A_am(8192), A_a10(9216), B_am(10240), B_a10(11264)
//   [12288 .. 20479] e5/p8 : A_e5(12288), A_p8(14336), B_e5(16384), B_p8(18432)
//   [20480 .. 22527] S1    : A_S1(20480), B_S1(21504)
//   [22528 .. 23039] tiny  : A_tiny(22528), B_tiny(22784)
constexpr uint32_t U4P_VU_B_OFF     = 4096u;
constexpr uint32_t U4P_U4_A_OFF     = 8192u;
constexpr uint32_t U4P_U4_B_OFF     = 10240u;
constexpr uint32_t U4P_E5_A_OFF     = 12288u;
constexpr uint32_t U4P_P8_A_OFF     = 14336u;
constexpr uint32_t U4P_E5_B_OFF     = 16384u;
constexpr uint32_t U4P_P8_B_OFF     = 18432u;
constexpr uint32_t U4P_S1_A_OFF     = 20480u;
constexpr uint32_t U4P_S1_B_OFF     = 21504u;
constexpr uint32_t U4P_TINY_A_OFF   = 22528u;
constexpr uint32_t U4P_TINY_B_OFF   = 22784u;

__host__ __device__ __forceinline__ void u4p_z9_planes(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t& n, uint32_t& z10, uint32_t& z11) {
    n   = (c & ~d) | (d & ~(b | c));   // z in 4..9
    z10 = d & ~c & b & ~a;             // z == 10
    z11 = d & ~c & b & a;              // z == 11
}

__device__ __forceinline__ uint4 next_ld_shared_u4(uint32_t addr) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr) : "memory");
    return r;
}

__device__ __forceinline__ uint2 next_ld_shared_u2(uint32_t addr) {
    uint2 r;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "r"(addr) : "memory");
    return r;
}

__device__ __forceinline__ uint32_t next_ld_shared_u1(uint32_t addr) {
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1];"
                 : "=r"(r) : "r"(addr) : "memory");
    return r;
}

__device__ __forceinline__ uint4 next_ldsm_u4_x4(uint32_t addr) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
    return r;
}

__device__ __forceinline__ uint2 next_ldsm_u4_x2(uint32_t addr) {
    uint2 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "r"(addr));
    return r;
}

__device__ __forceinline__ void next_imma_u4_k32(uint32_t a0, uint32_t a1, uint32_t b0, int (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.u4.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void next_imma_u4_k64(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, int (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// =========================================================================
// 1. ASTRA_R256_ONESHOT: Latency-Hidden 2-Hop Sparse Replay (Isolated)
// =========================================================================
template<uint32_t COL1_STRIDE>
__device__ __forceinline__ void d14_onehot_oneshot(
    uint32_t a_base, uint32_t b_base,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t sx0, uint32_t sx1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, uint32_t& lo0, uint32_t& lo1) {
    uint32_t u = m0 | m1;
    do {
        asm volatile(
            "{\n\t"
            ".reg .pred choose, nchoose, tiny, neg, do_add, do_sub;\n\t"
            ".reg .pred p_add0, p_sub0, p_add1, p_sub1;\n\t"
            ".reg .u32 idx, bit, aptr, bptr, xa, xb, ea, eb, ma, mb, sh, p, z;\n\t"
            ".reg .u32 tm, sb, clip, nclip, mask;\n\t"
            "setp.gt.u32 choose, %1, %0;\n\t"
            "bfind.u32 idx, %4;\n\t"
            "add.u32 aptr, %5, idx;\n\t"
            "add.u32 bptr, %6, idx;\n\t"
            "@choose add.u32 bptr, bptr, %14;\n\t"
            "ld.shared.u8 xa, [aptr];\n\t"
            "ld.shared.u8 xb, [bptr];\n\t"
            "bmsk.clamp.b32 bit, idx, 1;\n\t"
            "@choose xor.b32 %1, %1, bit;\n\t"
            "@!choose xor.b32 %0, %0, bit;\n\t"
            "or.b32 %4, %0, %1;\n\t"
            "selp.b32 tm, %9, %8, choose;\n\t"
            "lop3.b32 tm, tm, %7, bit, 0xa8;\n\t"
            "setp.ne.u32 tiny, tm, 0;\n\t"
            "selp.b32 sb, %11, %10, choose;\n\t"
            "and.b32 sb, sb, bit;\n\t"
            "setp.ne.u32 neg, sb, 0;\n\t"
            "selp.b32 clip, %13, %12, choose;\n\t"
            "not.b32 nclip, clip;\n\t"
            "selp.b32 mask, nclip, clip, tiny;\n\t"
            "xor.pred do_add, tiny, neg;\n\t"
            "not.pred nchoose, choose;\n\t"
            "not.pred do_sub, do_add;\n\t"
            "and.pred p_add0, nchoose, do_add;\n\t"
            "and.pred p_sub0, nchoose, do_sub;\n\t"
            "and.pred p_add1, choose,  do_add;\n\t"
            "and.pred p_sub1, choose,  do_sub;\n\t"
            "shr.u32 ea, xa, 4;\n\t"
            "shr.u32 eb, xb, 4;\n\t"
            "add.u32 sh, ea, eb;\n\t"
            "and.b32 ma, xa, 15;\n\t"
            "and.b32 mb, xb, 15;\n\t"
            "mul.lo.u32 p, ma, mb;\n\t"
            "shl.b32 p, p, sh;\n\t"
            "and.b32 z, p, mask;\n\t"
            "@p_add0 add.u32 %2, %2, z;\n\t"
            "@p_sub0 sub.u32 %2, %2, z;\n\t"
            "@p_add1 add.u32 %3, %3, z;\n\t"
            "@p_sub1 sub.u32 %3, %3, z;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1), "+r"(u)
            : "r"(a_base), "r"(b_base),
              "r"(ta), "r"(tb0), "r"(tb1),
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1),
              "n"(COL1_STRIDE)
            : "memory");
    } while (u != 0u);
}

template<bool DEFER_F2I>
__device__ __forceinline__ R256Pending r256_oneshot_tri_pre(
    bool early_hi,
    uint32_t da_p8_32, uint32_t db_p8_32,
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
        asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - sc0 - 0x40800000u)));
    }
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    if constexpr (!DEFER_F2I) {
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
    if (__builtin_expect((r0 | r1 | ta) != 0u, 0)) {
        uint32_t ta_cold = ta;
        asm("" : "+r"(ta_cold));
        r0 |= ta_cold;
        r1 |= ta_cold;
        d14_onehot_oneshot<1040u>(da_p8_32 + oa, db_p8_32 + ob, ta_cold, tb0, tb1, sx0, sx1,
                                  clip0, clip1, r0, r1, lo0, lo1);
    }
    return R256Pending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

__device__ __forceinline__ void r256_oneshot_tri(
    bool early_hi,
    uint32_t da_p8_32, uint32_t db_p8_32,
    uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    uint32_t& d15_bad) {
    const R256Pending tp = r256_oneshot_tri_pre<false>(
        early_hi, da_p8_32, db_p8_32, oa, ob, da_dp, db_dp0, db_dp1,
        ap, bp0, bp1, ta, tb0, tb1, tops, p0, p1, lo0, hi0, lo1, hi1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

template<bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) r256_oneshot_scan_db2cta(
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

    // Bake +32 p8 offset into prologue bases (-2 IADD3/cold replay)
    const uint32_t da0_p8_32 = smem_base + AUX_OFF_R256 + 32u + 16u * row0 + 1024u * (row0 & 3u);
    const uint32_t db0_p8_32 = smem_base + AUX_OFF_R256 + 4160u + 32u + 16u * col0 + 1024u * (col0 & 3u);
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
        const uint32_t da_p8 = da0_p8_32 + cur_off;
        const uint32_t db_p8 = db0_p8_32 + cur_off;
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
                da_p8 - 32u, db_p8 - 32u, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
        }

        const ExpPlanes ap0_h = a2p_load(da_s1);
        const ExpPlanes ap1_h = a2p_load(da_s1 + 128u);
        ExpPlanes bp0_c = a2p_load(db_s1);
        ExpPlanes bp1_c = a2p_load(db_s1 + 16u);
        const uint32_t ta0_h = ap0_h.b[2];
        const uint32_t ta1_h = ap1_h.b[2];

        if constexpr (STEP_MODE != 2) issue_p3_a(nbase, nxt_off);

        int vv_c[4], hi_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; hi_c[i] = hi0[i]; }

        R256PendingLite tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);
            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            ExpPlanes bp0_n{}, bp1_n{};

            const uint32_t tb0 = bp0_c.b[2];
            const uint32_t tb1 = bp1_c.b[2];
            const uint32_t dp_b0 = db_dp + unsigned(j) * 32u;
            const uint32_t dp_b1 = dp_b0 + 4u;

            r256_oneshot_tri(
                false, da_p8, db_p8, 0u, unsigned(j) * 128u,
                da_dp, dp_b0, dp_b1,
                ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);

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
                const R256Pending tp = r256_oneshot_tri_pre<true>(
                    false, da_p8, db_p8, 128u, 256u,
                    da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
                tp_j2r1 = R256PendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                r256_oneshot_tri(
                    j == 0, da_p8, db_p8, 128u, unsigned(j) * 128u,
                    da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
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

        const uint32_t tb0 = bp0_c.b[2];
        const uint32_t tb1 = bp1_c.b[2];
        const uint32_t dp_b0 = db_dp + 96u;
        const uint32_t dp_b1 = dp_b0 + 4u;
        const R256Pending tp0 = r256_oneshot_tri_pre<true>(
            false, da_p8, db_p8, 0u, 384u,
            da_dp, dp_b0, dp_b1,
            ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
            (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);
        const R256Pending tp1 = r256_oneshot_tri_pre<true>(
            false, da_p8, db_p8, 128u, 384u,
            da_dp + 32u, dp_b0, dp_b1,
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

        prev[2][2] = r256_tri_end_f2i(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
        prev[2][3] = r256_tri_end_f2i(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        prev[3][0] = r256_tri_end_f2i(tp0.lo0, hi_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = r256_tri_end_f2i(tp0.lo1, hi_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = r256_tri_end_f2i(tp1.lo0, hi_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = r256_tri_end_f2i(tp1.lo1, hi_c[3], prev[3][3], tp1.e1, tp1.sc1);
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
// 2. ASTRA_R256_FPMIX: Zero-MUFU Zero-I2FP INT32->FP32+LSU Pipe Relief (Isolated)
// =========================================================================
struct FpmixDeferred {
    uint32_t lo0, lo1;
    uint32_t d0, d1;
};

__device__ __forceinline__ int32_t fpmix_carry_f2i(uint32_t p_old, uint32_t inv_sc_u) {
    float scaled;
    int32_t res;
    asm("mul.f32 %0, %1, %2;" : "=f"(scaled) : "f"(__uint_as_float(p_old)), "f"(__uint_as_float(inv_sc_u)));
    asm("cvt.rzi.s32.f32 %0, %1;" : "=r"(res) : "f"(scaled));
    return res;
}

__device__ __forceinline__ int32_t fpmix_shift_combine(
    uint32_t lo_u, int32_t hi_b, uint32_t d, uint32_t sh, int32_t neg_j) {
    int32_t s32;
    asm("{\n\t"
        ".reg .u32 hi_sh, lo_sh, sum;\n\t"
        "shf.l.wrap.b32 hi_sh, 0, %2, %4;\n\t"
        "shf.r.wrap.b32 lo_sh, %1, 0, %3;\n\t"
        "add.u32 sum, hi_sh, lo_sh;\n\t"
        "sub.s32 %0, sum, %5;\n\t"
        "}"
        : "=r"(s32)
        : "r"(lo_u), "r"(hi_b), "r"(d), "r"(sh), "r"(neg_j));
    return s32;
}

__device__ __forceinline__ uint32_t fpmix_tri_end_now(
    uint32_t lo_u, int32_t hi_b, int32_t neg_j, uint32_t d, uint32_t sh, uint32_t sc) {
    const int32_t s32 = fpmix_shift_combine(lo_u, hi_b, d, sh, neg_j);
    float f;
    asm("cvt.rz.f32.s32 %0, %1;" : "=f"(f) : "r"(s32));
    return __float_as_uint(f * __uint_as_float(sc));
}

__device__ __forceinline__ uint32_t fpmix_tri_end_defer(
    uint32_t lut_base, uint32_t lo_u, int32_t hi_b, uint32_t p_old, uint32_t d) {
    const uint4 L = next_ld_shared_u4(lut_base + (d << 4));
    const int32_t neg_j = fpmix_carry_f2i(p_old, L.y);
    const int32_t s32 = fpmix_shift_combine(lo_u, hi_b, d, L.z, neg_j);
    float f;
    asm("cvt.rz.f32.s32 %0, %1;" : "=f"(f) : "r"(s32));
    return __float_as_uint(f * __uint_as_float(L.x));
}

__device__ __forceinline__ void r256_fpmix_tri(
    bool early_hi, uint32_t lut_base,
    uint32_t da_p8, uint32_t db_p8,
    uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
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

    const uint32_t d0 = e0 & 31u;
    const uint32_t d1 = e1 & 31u;
    const uint4 L0 = next_ld_shared_u4(lut_base + (d0 << 4));
    const uint4 L1 = next_ld_shared_u4(lut_base + (d1 << 4));
    const int32_t pre0 = fpmix_carry_f2i(p0, L0.y);
    const int32_t pre1 = fpmix_carry_f2i(p1, L1.y);
    const uint32_t clip0 = L0.w;
    const uint32_t clip1 = L1.w;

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
        d14_onehot_u(da_p8, db_p8, oa, ob, ta_cold, tb0, tb1, sx0, sx1,
                     clip0, clip1, r0, r1, lo0, lo1);
    }

    p0 = fpmix_tri_end_now(lo0, hi0, pre0, d0, L0.z, L0.x);
    p1 = fpmix_tri_end_now(lo1, hi1, pre1, d1, L1.z, L1.x);
}

__device__ __forceinline__ FpmixDeferred r256_fpmix_tri_pre_defer(
    uint32_t lut_base,
    uint32_t da_p8, uint32_t db_p8,
    uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t p0, uint32_t p1,
    uint32_t lo0, uint32_t lo1,
    uint32_t& d15_bad) {
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    uint32_t mx;
    const uint32_t cut = (tops >> 3) + 0x3b003b00u;
    asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx) : "r"(pair), "r"(cut));
    const uint32_t d0 = (mx >> 7) & 31u;
    const uint32_t d1 = (mx >> 23) & 31u;
    const uint32_t clip0 = next_ld_shared_u1(lut_base + (d0 << 4) + 12u);
    const uint32_t clip1 = next_ld_shared_u1(lut_base + (d1 << 4) + 12u);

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
        d14_onehot_u(da_p8, db_p8, oa, ob, ta_cold, tb0, tb1, sx0, sx1,
                     clip0, clip1, r0, r1, lo0, lo1);
    }
    return FpmixDeferred{lo0, lo1, d0, d1};
}

template<bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) r256_fpmix_scan_db2cta(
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
    const uint32_t lut_base = smem_base + FPMIX_LUT_OFF;
    if (tx < 32u) {
        const uint32_t d = tx;
        const uint32_t sc     = (d + 103u) << 23;                 // 2^(d - 24)
        const uint32_t inv_sc = 0x80000000u | ((151u - d) << 23); // -2^(24 - d)
        const uint32_t sh     = (14u - d) & 31u;                  // 14 - d
        const uint32_t clip   = (1u << d) - 1u;                   // (1 << d) - 1
        reinterpret_cast<uint4*>(dyn_smem + FPMIX_LUT_OFF)[d] = make_uint4(sc, inv_sc, sh, clip);
    }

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

        const ExpPlanes ap0_h = a2p_load(da_s1);
        const ExpPlanes ap1_h = a2p_load(da_s1 + 128u);
        ExpPlanes bp0_c = a2p_load(db_s1);
        ExpPlanes bp1_c = a2p_load(db_s1 + 16u);
        const uint32_t ta0_h = ap0_h.b[2];
        const uint32_t ta1_h = ap1_h.b[2];

        if constexpr (STEP_MODE != 2) issue_p3_a(nbase, nxt_off);

        int vv_c[4], hi_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; hi_c[i] = hi0[i]; }

        FpmixDeferred tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);
            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            ExpPlanes bp0_n{}, bp1_n{};

            const uint32_t tb0 = bp0_c.b[2];
            const uint32_t tb1 = bp1_c.b[2];
            const uint32_t dp_b0 = db_dp + unsigned(j) * 32u;
            const uint32_t dp_b1 = dp_b0 + 4u;

            r256_fpmix_tri(
                false, lut_base, da_p8, db_p8, 0u, unsigned(j) * 128u,
                da_dp, dp_b0, dp_b1,
                ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);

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
                tp_j2r1 = r256_fpmix_tri_pre_defer(
                    lut_base, da_p8, db_p8, 128u, 256u,
                    da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u,
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, d15_bad);
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                r256_fpmix_tri(
                    j == 0, lut_base, da_p8, db_p8, 128u, unsigned(j) * 128u,
                    da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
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

        const uint32_t tb0 = bp0_c.b[2];
        const uint32_t tb1 = bp1_c.b[2];
        const uint32_t dp_b0 = db_dp + 96u;
        const uint32_t dp_b1 = dp_b0 + 4u;
        const FpmixDeferred tp0 = r256_fpmix_tri_pre_defer(
            lut_base, da_p8, db_p8, 0u, 384u,
            da_dp, dp_b0, dp_b1,
            ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u,
            (uint32_t(vv_c[1]) << 6) + 0x40000000u, d15_bad);
        const FpmixDeferred tp1 = r256_fpmix_tri_pre_defer(
            lut_base, da_p8, db_p8, 128u, 384u,
            da_dp + 32u, dp_b0, dp_b1,
            ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, t7,
            prev[3][2], prev[3][3],
            (uint32_t(vv_c[2]) << 6) + 0x40000000u,
            (uint32_t(vv_c[3]) << 6) + 0x40000000u, d15_bad);

        if constexpr (STEP_MODE != 2) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint32_t clk_u;
            asm volatile("mov.u32 %0, %%clock;" : "=r"(clk_u) :: "memory");
            bar_pin_acc ^= clk_u;
        }

        prev[2][2] = fpmix_tri_end_defer(lut_base, tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.d0);
        prev[2][3] = fpmix_tri_end_defer(lut_base, tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.d1);
        prev[3][0] = fpmix_tri_end_defer(lut_base, tp0.lo0, hi_c[0], prev[3][0], tp0.d0);
        prev[3][1] = fpmix_tri_end_defer(lut_base, tp0.lo1, hi_c[1], prev[3][1], tp0.d1);
        prev[3][2] = fpmix_tri_end_defer(lut_base, tp1.lo0, hi_c[2], prev[3][2], tp1.d0);
        prev[3][3] = fpmix_tri_end_defer(lut_base, tp1.lo1, hi_c[3], prev[3][3], tp1.d1);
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
// 3. ASTRA_U4PEEL: Clean {6,7} IMMA.U4 Tensor Peel (ZERO MUFU.RCP, Merged LDSM)
// =========================================================================
template<bool COUNT_FB>
__device__ __forceinline__ uint32_t u4p_fallback_d_linear_smem(
    uint32_t a_ptr, uint32_t b_ptr, uint32_t* fb_count) {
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
__device__ __forceinline__ void u4p_patch_e5m2_tops_linear_smem(
    uint32_t da_p8, uint32_t db_p8, uint32_t* fb_count,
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
                    const uint32_t a_base = da_p8 + ((slot & 1) ? 256u : 0u);
                    const uint32_t b_base = db_p8 + unsigned(slot >> 1) * 256u + (c ? 32u : 0u);
                    const uint32_t d_raw = u4p_fallback_d_linear_smem<COUNT_FB>(a_base, b_base, fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t;
    }
}

__device__ __forceinline__ uint32_t u4p_operand(
    const uint8_t* tile_base, unsigned k, unsigned row, unsigned lane) {
    const uint8_t* panel = tile_base + size_t(k) * STRIDE_U4P;
    const unsigned p = panel[8192u + 32u * row + lane];
    const unsigned sign = *reinterpret_cast<const uint32_t*>(panel + 10240u + 16u * row + 12u);
    return p | (((sign >> lane) & 1u) << 8);
}

__device__ __forceinline__ void u4p_repair_d15(
    uint32_t (&prev)[4][4],
    const uint8_t* a, const uint8_t* b,
    unsigned tile_a, unsigned tile_b,
    unsigned wr, unsigned wc, unsigned lane, uint32_t bad) {
    a += size_t(tile_a) * TILE_BYTES_U4P;
    b += size_t(tile_b) * TILE_BYTES_U4P;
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
                const uint32_t a0 = u4p_operand(a, k, row, lane);
                const uint32_t a1 = u4p_operand(a, k, row + 8u, lane);
                const uint32_t b0 = u4p_operand(b, k, col, lane);
                const uint32_t b1 = u4p_operand(b, k, col + 1u, lane);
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

__device__ __forceinline__ void u4p_cold_replay_smem(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    uint32_t s1_a_addr, uint32_t s1_b_addr,
    uint32_t pair, uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& lo0, uint32_t& lo1, uint32_t& d15_bad) {
    const uint4 sa  = next_ld_shared_u4(s1_a_addr);
    const uint4 sb0 = next_ld_shared_u4(s1_b_addr);
    const uint4 sb1 = next_ld_shared_u4(s1_b_addr + 16u);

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
        d14_onehot_oneshot<32u>(
            a_p8_ptr, b_p8_ptr, ta, tb0, tb1, sx0, sx1,
            clip0, clip1, r0, r1, lo0, lo1);
    }
}

template<bool DEFER_F2I>
__device__ __forceinline__ R256Pending u4p_tri_pre(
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
        asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - sc0 - 0x40800000u)));
    }
    asm("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    if constexpr (!DEFER_F2I) {
        asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - sc1 - 0x40800000u)));
    }

    // {6, 7} decode: 0->0, 1 pos->36/49, 1 neg->42, >=2-> >=72 (>= 64 -> bit-OR >= 64, 0 IMNMX!)
    uint32_t cold_flag;
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, t_any, m_or;\n\t"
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
        "or.b32 m_or, m0, m1;\n\t"
        "setp.ge.or.u32 g_any, m_or, 64, f_any;\n\t"
        "setp.eq.and.u32 n0, m0, 42, !g_any;\n\t"
        "setp.eq.and.u32 n1, m1, 42, !g_any;\n\t"
        "@n0 add.u32 %0, %0, %11;\n\t"
        "@n1 add.u32 %1, %1, %12;\n\t"
        "selp.u32 %2, 1, 0, g_any;\n\t"
        "}"
        : "+r"(lo0), "+r"(lo1), "=r"(cold_flag)
        : "r"(pair),
          "r"(c12_0), "r"(c12_1), "r"(cx_0), "r"(cx_1),
          "r"(ta), "r"(tb0), "r"(tb1),
          "r"(clip0), "r"(clip1));

    if (__builtin_expect(cold_flag != 0u, 0)) {
        u4p_cold_replay_smem(
            a_p8_ptr, b_p8_ptr, s1_a_addr, s1_b_addr,
            pair, ta, tb0, tb1, clip0, clip1, lo0, lo1, d15_bad);
    }
    return R256Pending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

__device__ __forceinline__ void u4p_tri(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    uint32_t s1_a_addr, uint32_t s1_b_addr,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    int32_t c12_0, int32_t c12_1, int32_t cx_0, int32_t cx_1,
    uint32_t& d15_bad) {
    const R256Pending tp = u4p_tri_pre<false>(
        a_p8_ptr, b_p8_ptr, s1_a_addr, s1_b_addr,
        ta, tb0, tb1, tops, p0, p1, lo0, lo1,
        c12_0, c12_1, cx_0, cx_1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

template<bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) u4peel_scan_db2cta(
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

    const uint32_t da0_p8_base   = smem_base + U4P_P8_A_OFF   + 32u * row0;
    const uint32_t db0_p8_base   = smem_base + U4P_P8_B_OFF   + 32u * col0;
    const uint32_t da0_s1_base   = smem_base + U4P_S1_A_OFF   + 16u * row0;
    const uint32_t db0_s1_base   = smem_base + U4P_S1_B_OFF   + 16u * col0;
    const uint32_t da0_tiny_base = smem_base + U4P_TINY_A_OFF + 4u * row0;
    const uint32_t db0_tiny_base = smem_base + U4P_TINY_B_OFF + 4u * col0;

    // XOR-swizzled 32 B/row LDSM.x4/x2 for v, u, e5 (0 bank conflicts, 0 padding)
    const unsigned row_a_x = wr * 16u + (lane & 15u);
    const unsigned qa_x = 32u * row_a_x + (((lane >> 4) << 4) ^ ((row_a_x & 4u) << 2));
    const unsigned col_b_x = wc * 32u + (lane & 7u);
    const unsigned qb_x = 32u * col_b_x + ((((lane >> 3) & 1u) << 4) ^ ((col_b_x & 4u) << 2));

    // Merged LDSM.x4 for A (lanes 0..15 -> am, lanes 16..31 -> a10 at +1024)
    // Merged LDSM.x2 for B (lanes 0..7 -> bm, lanes 8..15 -> b10 at +1024)
    const unsigned qa_u4 = 16u * row_a_x + ((lane >> 4) << 10);
    const unsigned qb_u4 = 16u * col_b_x + (((lane >> 3) & 1u) << 10);

    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = v100::single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const bool load_s1 = ((tx & 64u) == 0u);
    const unsigned r_tiny = tx & 63u;
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * TILE_BYTES_U4P;

    auto issue_stage_all = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + side * U4P_VU_B_OFF + kline,         base + kline);
        cp_async16_ca(sb + side * U4P_VU_B_OFF + 2048u + kline, base + 2048u + kline);
        cp_async16_ca(sb + U4P_U4_A_OFF + side * 2048u + kline, base + 4096u + kline);
        cp_async16_ca(sb + U4P_E5_A_OFF + side * 4096u + kline, base + 6144u + kline);
        cp_async16_ca(sb + U4P_E5_A_OFF + side * 4096u + 2048u + kline, base + 8192u + kline);
        if (load_s1) {
            cp_async16_ca(sb + U4P_S1_A_OFF + side * 1024u + kline, base + 10240u + kline);
        } else {
            cp_async4_ca(sb + U4P_TINY_A_OFF + side * 256u + 4u * r_tiny, base + 11264u + 4u * r_tiny);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto issue_p3_a = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + side * U4P_VU_B_OFF + kline,         base + kline);
        cp_async16_ca(sb + side * U4P_VU_B_OFF + 2048u + kline, base + 2048u + kline);
        cp_async16_ca(sb + U4P_U4_A_OFF + side * 2048u + kline, base + 4096u + kline);
    };
    auto issue_p3_b = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + U4P_E5_A_OFF + side * 4096u + kline, base + 6144u + kline);
        cp_async16_ca(sb + U4P_E5_A_OFF + side * 4096u + 2048u + kline, base + 8192u + kline);
        if (load_s1) {
            cp_async16_ca(sb + U4P_S1_A_OFF + side * 1024u + kline, base + 10240u + kline);
        } else {
            cp_async4_ca(sb + U4P_TINY_A_OFF + side * 256u + 4u * r_tiny, base + 11264u + 4u * r_tiny);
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
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_U4P : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_U4P;
        const uint32_t sb = smem_base + cur_off;

        const uint32_t av_p  = sb + qa_x;
        const uint32_t au_p  = sb + 2048u + qa_x;
        const uint32_t bv_p  = sb + U4P_VU_B_OFF + qb_x;
        const uint32_t bu_p  = sb + U4P_VU_B_OFF + 2048u + qb_x;
        const uint32_t au4_p = sb + U4P_U4_A_OFF + qa_u4;
        const uint32_t bu4_p = sb + U4P_U4_B_OFF + qb_u4;
        const uint32_t e5_a  = sb + U4P_E5_A_OFF + qa_x;
        const uint32_t e5_b  = sb + U4P_E5_B_OFF + qb_x;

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

        // Load A fragments ONCE: av(4), au(4), and merged u4 (am+a10 in 1 LDSM.x4!)
        const AFrag av_f = v70_a_matrix<0>(av_p);
        const AFrag au_f = v70_a_matrix<0>(au_p);
        const uint4 au4  = next_ldsm_u4_x4(au4_p);

        int vv_c[4] = {}, uu0[4] = {}, cr0[4];
        int c12_c[4] = {}, cx_c[4] = {};

        const BFrag bv0 = bsingle(bv_p);
        const BFrag bu0 = bsingle(bu_p);
        const uint2 bu4_0 = next_ldsm_u4_x2(bu4_p);
        run_e5(0, t0, t1);
        adj_mma8(av_f, bv0, vv_c);
        next_imma_u4_k32(au4.x, au4.y, bu4_0.x, c12_c);
        run_e5(1, t2, t3);
        adj_mma8(au_f, bu0, uu0);
        next_imma_u4_k64(au4.x, au4.y, au4.z, au4.w, bu4_0.y, bu4_0.x, cx_c);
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
            u4p_patch_e5m2_tops_linear_smem<COUNT_FB>(
                da_p8, db_p8, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
        }

        const uint32_t ta0_h = next_ld_shared_u1(da_t);
        const uint32_t ta1_h = next_ld_shared_u1(da_t + 32u);
        uint2 tb_c = next_ld_shared_u2(db_t);

        if constexpr (STEP_MODE != 2) issue_p3_a(nbase, nxt_off);

        R256PendingLite tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);
            const uint32_t b_p8_j = db_p8 + unsigned(j) * 256u;
            const uint32_t s1_b_j = db_s1 + unsigned(j) * 128u;

            u4p_tri(
                da_p8, b_p8_j, da_s1, s1_b_j,
                ta0_h, tb_c.x, tb_c.y, pair0,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1],
                c12_c[0], c12_c[1], cx_c[0], cx_c[1], d15_bad);

            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            int c12_n[4] = {}, cx_n[4] = {};
            const uint32_t joff_x  = 256u * unsigned(j + 1);
            const uint32_t joff_u4 = 128u * unsigned(j + 1);
            const BFrag bv_n  = bsingle(bv_p + joff_x);
            const BFrag bu_n  = bsingle(bu_p + joff_x);
            const uint2 bu4_n = next_ldsm_u4_x2(bu4_p + joff_u4);
            adj_mma8(av_f, bv_n, vv_n);
            next_imma_u4_k32(au4.x, au4.y, bu4_n.x, c12_n);
            adj_mma8(au_f, bu_n, uu_n);
            next_imma_u4_k64(au4.x, au4.y, au4.z, au4.w, bu4_n.y, bu4_n.x, cx_n);
            adj_mma8_seed(au_f, bv_n, cr_n, bias4);
            adj_mma8(av_f, bu_n, cr_n);
            int hi_n[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hi_n[i] = int32_t((uint32_t(uu_n[i]) << 8) + uint32_t(cr_n[i]));

            const uint2 tb_n = next_ld_shared_u2(db_t + unsigned(j + 1) * 32u);

            if constexpr (j == 2) {
                const R256Pending tp = u4p_tri_pre<true>(
                    da_p8 + 256u, b_p8_j, da_s1 + 128u, s1_b_j,
                    ta1_h, tb_c.x, tb_c.y, pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u,
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u,
                    c12_c[2], c12_c[3], cx_c[2], cx_c[3], d15_bad);
                tp_j2r1 = R256PendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                u4p_tri(
                    da_p8 + 256u, b_p8_j, da_s1 + 128u, s1_b_j,
                    ta1_h, tb_c.x, tb_c.y, pair1,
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
            tb_c = tb_n;
        };

        step_pipe(JTag<0>{});
        step_pipe(JTag<1>{});
        step_pipe(JTag<2>{});

        const R256Pending tp0 = u4p_tri_pre<true>(
            da_p8, db_p8 + 768u, da_s1, db_s1 + 384u,
            ta0_h, tb_c.x, tb_c.y, t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u,
            (uint32_t(vv_c[1]) << 6) + 0x40000000u,
            c12_c[0], c12_c[1], cx_c[0], cx_c[1], d15_bad);
        const R256Pending tp1 = u4p_tri_pre<true>(
            da_p8 + 256u, db_p8 + 768u, da_s1 + 128u, db_s1 + 384u,
            ta1_h, tb_c.x, tb_c.y, t7,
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

        prev[2][2] = r256_tri_end_f2i(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
        prev[2][3] = r256_tri_end_f2i(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        prev[3][0] = r256_tri_end_f2i(tp0.lo0, hi_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = r256_tri_end_f2i(tp0.lo1, hi_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = r256_tri_end_f2i(tp1.lo0, hi_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = r256_tri_end_f2i(tp1.lo1, hi_c[3], prev[3][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_ptr = panel_base + STRIDE_U4P;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_ptr);
        next_ptr += STRIDE_U4P;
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
        u4p_repair_d15(prev, pack_a, pack_b, out_tc.row, out_tc.col,
                       out_tid >> 6, (out_tid >> 5) & 1u, out_tid & 31u, bad_d15);
    }
    v122_epilogue_tile(prev, out_tc.row, out_tc.col, out_tid & 3u, out_tid & 31u,
                       key, bound, count, hits, digests);
}

// =========================================================================
// ASTRA_U4PEEL Packer ({6,7} U4 weights, 11,520 B/panel)
// =========================================================================
template<int ROWS>
__global__ void __maxnreg__(36) u4peel_pack(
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
        const uint8_t w67 = (x & 128u) ? 6u : 7u;
        const uint8_t am  = (z >= 4u && z <= 9u) ? w67 : 0u;
        const uint8_t a10 = (z == 10u) ? w67 : 0u;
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
    uint8_t* const line = packed + size_t(tile_idx) * TILE_BYTES_U4P + size_t(k_idx) * STRIDE_U4P;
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
        u4p_z9_planes(a, b, c, d, N, z10, z11);
        *reinterpret_cast<uint4*>(line + 10240u + 16u * local) = make_uint4(N, z10, z11, signs);
        *reinterpret_cast<uint32_t*>(line + 11264u + 4u * local) = tiny;
    }
}
