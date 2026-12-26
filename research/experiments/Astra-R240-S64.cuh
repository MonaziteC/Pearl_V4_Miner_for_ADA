// SPDX-License-Identifier: ISC
// Astra R240 S64. Offline specialization of the frozen EB6 staging schedule.
// The caller includes the pinned scan helpers and ada_v122_kernels.cuh first.
#pragma once

namespace astra_s64 {
using v122::a2p_load;
using v122::bsingle;
using v122::cp_async16_ca;
using v122::cp_async4_ca;
using v122::e5m2_qmma;
using v122::s1_peel_opt;
using v122::smem_addr;
using v122::STRIDE_5P;
using v122::TriPending;
using v122::TriPendingLite;
using v122::JTag;

constexpr unsigned Tiles = 32000;
constexpr int SeedU = 0x40008000;  // same register bits as the QMMA seed
constexpr int SeedV = -240 * 32768;
constexpr unsigned RangeMask = 0x3fff0000u;
constexpr unsigned OffGrid = 0x80000000u;
static_assert(unsigned(SeedU) * 240u + unsigned(SeedV) == 0u);

struct Ticket { unsigned tile, range, off_grid; };
struct Repairs {
    int4 init_u, init_v;                // immutable, outside the reset span
    unsigned size;
    Ticket work[Tiles];               // at most one ticket per warp
    uint32_t values[Tiles][16][32];   // only written/read for a flagged tile
};

// An immediate accumulator costs 32 MOVs per steady-state K32 in ptxas.
// Import two aligned fragments once, ahead of all 128 steps. Volatile PTX
// prevents rematerializing the constants at each MMA site.
__device__ __forceinline__ int4 load_seed(const int4* address) {
    int4 value;
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(address) : "memory");
    return value;
}

// Shifting the internal FP32 state down six exponents also shifts each
// packed carry threshold by 0x300. The original five planes are unchanged.
__device__ __forceinline__ void pending_pair_5p_bra(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& mask0, uint32_t& mask1) {
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t"
        ".reg .pred c0, c1, d0, d1, pd, pd_any, e0, e1;\n\t"
        "abs.f16x2 mag, %2;\n\t"
        "mov.b32 cut, 0x43004300; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x44004400; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "or.pred pd, d0, d1;\n\t"
        "vote.sync.any.pred pd_any, pd, 0xffffffff;\n\t"
        "and.b32 m0, %4, %6;\n\t"
        "and.b32 m1, %4, %8;\n\t"
        "@!c0 mov.b32 m0, 0;\n\t"
        "@!c1 mov.b32 m1, 0;\n\t"
        "lop3.b32 m0, %3, %5, m0, 0xe8;\n\t"
        "lop3.b32 m1, %3, %7, m1, 0xe8;\n\t"
        "@!pd_any bra S64P5_DONE;\n\t"
        "ld.shared.u32 adp, [%9];\n\t"
        "ld.shared.u32 bdp0, [%10];\n\t"
        "ld.shared.u32 bdp1, [%11];\n\t"
        "mov.b32 cut, 0x45804580; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
        "and.b32 t0, adp, bdp0;\n\t"
        "and.b32 t1, adp, bdp1;\n\t"
        "lop3.b32 r0, %3, %5, t0, 0xe8;\n\t"
        "@e0 lop3.b32 r0, %3, %5, t0, 0xfe;\n\t"
        "@d0 mov.b32 m0, r0;\n\t"
        "lop3.b32 r1, %3, %7, t1, 0xe8;\n\t"
        "@e1 lop3.b32 r1, %3, %7, t1, 0xfe;\n\t"
        "@d1 mov.b32 m1, r1;\n\t"
        "S64P5_DONE:\n\t"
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

__device__ __forceinline__ void accumulate_range(unsigned& sticky, const int (&u)[4]) {
    sticky |= unsigned(u[0]) | unsigned(u[1]);
    sticky |= unsigned(u[2]) | unsigned(u[3]);
}

// After the single signed peel, replay all other candidates. For non-tiny
// products only the discarded bits matter. Tiny products fit in 32 bits.
// A marker in bit 31 cannot be set by any biased UU in this finite domain.
__device__ __forceinline__ void replay(
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t sx0, uint32_t sx1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, int32_t& lo0, int32_t& lo1,
    uint32_t mx, uint32_t& sticky) {
    do {
        asm volatile(
            "{\n\t"
            ".reg .pred choose,tiny,neg,small,off;\n\t"
            ".reg .u32 clip,idx,clear,bit,aptr,bptr,xa,xb,ea,eb,ma,mb,sh,p,z,tm,sb;\n\t"
            "setp.gt.u32 choose,%1,%0;\n\t"
            "selp.b32 clip,%15,%14,choose;\n\t"
            "bfind.u32 idx,%16;\n\t"
            "bmsk.clamp.b32 clear,0,idx;\n\t"
            "add.u32 aptr,%5,32;\n\t"
            "add.u32 bptr,%6,32;\n\t"
            "add.u32 aptr,aptr,%7;\n\t"
            "add.u32 bptr,bptr,%8;\n\t"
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
            "shr.u32 tm,%17,16;\n\t"
            "and.b32 sb,%17,65535;\n\t"
            "selp.b32 tm,tm,sb,choose;\n\t"
            "setp.eq.u32 small,tm,0x4000;\n\t"
            "and.b32 sb,p,63;\n\t"
            "setp.ne.and.u32 off,sb,0,small;\n\t"
            "@off or.b32 %4,%4,0x80000000;\n\t"
            "shr.u32 p,p,6;\n\t"
            "shl.b32 bit,1,idx;\n\t"
            "selp.b32 tm,%11,%10,choose;\n\t"
            "lop3.b32 tm,tm,%9,bit,0xa8;\n\t"
            "setp.ne.u32 tiny,tm,0;\n\t"
            "selp.b32 sb,%13,%12,choose;\n\t"
            "and.b32 sb,sb,bit;\n\t"
            "setp.ne.u32 neg,sb,0;\n\t"
            "lop3.b32 z,p,clip,0,0x30;\n\t"
            "@!tiny sub.u32 z,z,p;\n\t"
            "@neg neg.s32 z,z;\n\t"
            "@choose add.u32 %3,%3,z;\n\t"
            "@!choose add.u32 %2,%2,z;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1), "+r"(sticky)
            : "r"(da), "r"(db), "r"(oa), "r"(ob),
              "r"(ta), "r"(tb0), "r"(tb1),
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1), "r"(m0 | m1), "r"(mx)
            : "memory");
    } while (m0 | m1);
}

__device__ __forceinline__ uint32_t finish(
    int32_t low, int32_t high, int32_t neg_j, uint32_t e, uint32_t sc) {
    // All intermediate arithmetic is modulo 2^32, even in a marked lane.
    // The sticky guard proves that an unmarked result fits signed int32.
    const uint32_t raw = 240u * uint32_t(high) + uint32_t(low);
    const int32_t shifted = int32_t(raw) >> (e & 31u);
    const int32_t result = int32_t(uint32_t(shifted) - uint32_t(neg_j));
    return __float_as_uint(__int2float_rz(result) * __uint_as_float(sc));
}

__device__ __forceinline__ uint32_t finish_deferred(
    int32_t low, int32_t high, uint32_t old, uint32_t e, uint32_t sc) {
    const int32_t neg = __float2int_rz(__uint_as_float(old - sc - 0x40800000u));
    return finish(low, high, neg, e, sc);
}

template<bool DEFER_F2I>
__device__ __forceinline__ TriPending prepare(
    bool early_hi,
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t p0, uint32_t p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1,
    uint32_t& sticky) {
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    uint32_t e0, e1, mx;
    const uint32_t cut = (tops >> 3) + 0x38003800u;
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
    pending_pair_5p_bra(ap, bp0, bp1, pair, da_dp, db_dp0, db_dp1, m0, m1);

    const uint32_t sx0 = ap.b[3] ^ bp0.b[3];
    const uint32_t sx1 = ap.b[3] ^ bp1.b[3];
    // Associative LOP3 fusion (-16 hot LOP3/K32): single 3-input LOP3 0xfe on hot path,
    // fold (tb|ta)&bit via lop3 0xa8 in cold replay (zero tiny0/tiny1 bloat!).
    uint32_t r0 = s1_peel_opt(m0, tb0, sx0, clip0, lo0);
    uint32_t r1 = s1_peel_opt(m1, tb1, sx1, clip1, lo1);
    if (__builtin_expect((r0 | r1 | ta) != 0u, 0)) {
        uint32_t ta_cold = ta;
        asm("" : "+r"(ta_cold));
        r0 |= ta_cold;
        r1 |= ta_cold;
        replay(
            da, db, oa, ob,
            ta_cold, tb0, tb1, sx0, sx1,
            clip0, clip1, r0, r1, lo0, lo1, mx, sticky);
    }

    return TriPending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

__device__ __forceinline__ void pair_step(
    bool early_hi,
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1,
    uint32_t& sticky) {
    const TriPending tp = prepare<false>(
        early_hi, da, db, oa, ob, da_dp, db_dp0, db_dp1, ap, bp0, bp1, ta, tb0, tb1,
        tops, p0, p1, lo0, hi0, lo1, hi1, sticky);
    p0 = finish(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = finish(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

// An accepted warp hands its values to the unchanged EB6 epilogue in
// units of actual/64. A flagged warp writes no result until repaired.
__global__ void __launch_bounds__(256, 2) astra_s64_scan(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    Repairs* __restrict__ pending) {

    extern __shared__ __align__(128) uint8_t dyn_smem[]; // 2 x 24,960 B = 49,920 B -> 2 CTAs/SM

    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t smem_base       = smem_addr(dyn_smem);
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
    const unsigned r_dp = tx & 63u;
    const unsigned ws_dp = side * 4160u + 16u * r_dp + 1024u * (r_dp & 3u) + 48u;
    const unsigned dp_src_off = 10240u - 12u * r_dp;
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE_5P) + kline;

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
        } else {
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
        } else {
            cp_async4_ca(enc_b + 8320u + ws_dp, base + dp_src_off);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[4][4] = {};
    unsigned sticky = 0;
    const int4 u = load_seed(&pending->init_u);
    const int4 v = load_seed(&pending->init_v);

    // Prime stage 0 before K32 loop
    {
        issue_stage_all(panel_base, 0u);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* nbase) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;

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
        int vv0[4] = {v.x, v.y, v.z, v.w};
        int uu0[4] = {u.x, u.y, u.z, u.w};
        int mm0[4];
        const AFrag a_e5 = v70_a_matrix<0>(aux_a);
        auto run_e5 = [&](int jj, uint32_t& p_lo, uint32_t& p_hi) {
            float a[4] = {__int_as_float(u.x), __int_as_float(u.y),
                          __int_as_float(u.z), __int_as_float(u.w)};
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
        accumulate_range(sticky, uu0);

        const ExpPlanes ap0_h = a2p_load(da0 + DELTA_S1);
        const ExpPlanes ap1_h = a2p_load(da0 + 128u + DELTA_S1);
        ExpPlanes bp0_c = a2p_load(db0 + DELTA_S1);
        ExpPlanes bp1_c = a2p_load(db0 + 1040u + DELTA_S1);
        const uint32_t ta0_h = ap0_h.b[2];
        const uint32_t ta1_h = ap1_h.b[2];

        if constexpr (STEP_MODE != 2) {
            issue_p3_a(nbase, nxt_off);
        }

        int vv_c[4], mm_c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vv_c[i] = vv0[i]; mm_c[i] = mm0[i]; }

        TriPendingLite tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);

            int vv_n[4] = {v.x, v.y, v.z, v.w};
            int uu_n[4] = {u.x, u.y, u.z, u.w};
            int mm_n[4];
            ExpPlanes bp0_n{}, bp1_n{};

            const uint32_t tb0 = bp0_c.b[2];
            const uint32_t tb1 = bp1_c.b[2];
            const uint32_t db_dp0 = db0 + unsigned(j) * 128u + DELTA_S1 + 16u;
            const uint32_t db_dp1 = db_dp0 + 1040u;
            pair_step(false, da0, db0, 0u, unsigned(j) * 128u,
                da0 + DELTA_S1 + 16u, db_dp0, db_dp1,
                ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                prev[j][0], prev[j][1], vv_c[0], mm_c[0], vv_c[1], mm_c[1], sticky);

            adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j + 1)), vv_n);
            adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j + 1)), uu_n);
#pragma unroll
            for (int i = 0; i < 4; ++i) mm_n[i] = vv_n[i];
            adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j + 1)), mm_n);
#pragma unroll
            for (int i = 0; i < 4; ++i) asm("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm_n[i]) : "r"(uu_n[i]));
            accumulate_range(sticky, uu_n);
            bp0_n = a2p_load(db0 + unsigned(j + 1) * 128u + DELTA_S1);
            bp1_n = a2p_load(db0 + unsigned(j + 1) * 128u + 1040u + DELTA_S1);
            if constexpr (j == 2) {
                const TriPending tp = prepare<true>(false, da0, db0, 128u, 256u,
                    da0 + 128u + DELTA_S1 + 16u, db_dp0, db_dp1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[2][2], prev[2][3], vv_c[2], mm_c[2], vv_c[3], mm_c[3], sticky);
                tp_j2r1 = TriPendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = mm_c[2];
                hi_j2r1_1 = mm_c[3];
            } else {
                pair_step(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    da0 + 128u + DELTA_S1 + 16u, db_dp0, db_dp1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[j][2], prev[j][3], vv_c[2], mm_c[2], vv_c[3], mm_c[3], sticky);
            }

            if constexpr (STEP_MODE != 2 && j == 0) {
                issue_p3_b(nbase, nxt_off);
            }

#pragma unroll
            for (int i = 0; i < 4; ++i) { vv_c[i] = vv_n[i]; mm_c[i] = mm_n[i]; }
            bp0_c = bp0_n;
            bp1_c = bp1_n;
        };

        step_pipe(JTag<0>{});
        step_pipe(JTag<1>{});
        step_pipe(JTag<2>{});

        // Keep the last six carry conversions behind the stage barrier.
        const uint32_t tb0 = bp0_c.b[2];
        const uint32_t tb1 = bp1_c.b[2];
        const uint32_t db_dp0 = db0 + 384u + DELTA_S1 + 16u;
        const uint32_t db_dp1 = db_dp0 + 1040u;
        const TriPending tp0 = prepare<true>(false, da0, db0, 0u, 384u,
            da0 + DELTA_S1 + 16u, db_dp0, db_dp1,
            ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, t6,
            prev[3][0], prev[3][1], vv_c[0], mm_c[0], vv_c[1], mm_c[1], sticky);
        const TriPending tp1 = prepare<true>(false, da0, db0, 128u, 384u,
            da0 + 128u + DELTA_S1 + 16u, db_dp0, db_dp1,
            ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, t7,
            prev[3][2], prev[3][3], vv_c[2], mm_c[2], vv_c[3], mm_c[3], sticky);

        if constexpr (STEP_MODE != 2) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            asm volatile("" ::: "memory");
        }
        prev[2][2] = finish_deferred(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
        prev[2][3] = finish_deferred(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        prev[3][0] = finish_deferred(tp0.lo0, mm_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = finish_deferred(tp0.lo1, mm_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = finish_deferred(tp1.lo0, mm_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = finish_deferred(tp1.lo1, mm_c[3], prev[3][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_ptr = panel_base + STRIDE_5P;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_ptr);
        next_ptr += STRIDE_5P;
    }
    run_step(JTag<2>{}, 127, next_ptr);
    uint32_t out_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    const auto out_tc = v100::single_pass_tile(out_cta);

    const unsigned overflow = __ballot_sync(0xffffffffu, (sticky & RangeMask) != 0);
    const unsigned small = __ballot_sync(0xffffffffu, (sticky & OffGrid) != 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            prev[j][q] = __float_as_uint(__uint_as_float(prev[j][q]) * 0x1p6f);
        }
    }
    if (__builtin_expect((overflow | small) != 0u, 0)) {
        const unsigned tile = (out_tc.row * 4 + wr) * 320 + out_tc.col * 2 + wc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                pending->values[tile][4*j+q][lane] = prev[j][q];
        }
        if (lane == 0) {
            const unsigned pos = atomicAdd(&pending->size, 1u);
            pending->work[pos] = Ticket{tile, overflow, small};
        }
        return;
    }
    v122::v122_epilogue_tile(prev, out_tc.row, out_tc.col, t, lane, key, bound, count, hits, digests);
}

// Each repair warp recomputes a whole dot in order, one lane per K32 term.
// Split signs so 32 maximal summands never overflow an unsigned reduction.
// The following scaling is a power of two, and all nonzero values are normal.
__device__ __forceinline__ uint32_t exact_dot(const uint8_t* a, const uint8_t* b) {
    unsigned state = 0;
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll 1
    for (int i = 0; i < 4096; i += 32) {
        const Term p = product(a[i + lane], b[i + lane]);
        const Term c = carry(state);
        const int top = __reduce_max_sync(0xffffffffu, p.sig ? p.exp : -139);
        const int anchor = max(top, c.sig ? c.exp : -139);
        const int shift = anchor - p.exp;
        const unsigned mag = p.sig && shift < 32 ? (p.sig << 2) >> shift : 0u;
        const unsigned plus = __reduce_add_sync(0xffffffffu, p.neg ? 0u : mag);
        const unsigned minus = __reduce_add_sync(0xffffffffu, p.neg ? mag : 0u);
        const int64_t acc = int64_t(plus) - int64_t(minus) + aligned(c, anchor);
        state = acc ? __float_as_uint(__ll2float_rz(acc) *
                      __uint_as_float(unsigned(anchor + 102) << 23)) : 0u;
    }
    return state;
}

// One CTA owns one queued tile until all marked lanes are recomputed.
// The original epilogue reads tid.x, so choose the tile's original warp.
__global__ void __launch_bounds__(512, 1) astra_s64_repair(
    const uint8_t* a, const uint8_t* b, Repairs* pending,
    const uint32_t* key, const uint32_t* bound, uint32_t* count,
    uint32_t* hits, uint32_t* digests) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned total = pending->size;
    for (unsigned ix = blockIdx.x; ix < total; ix += gridDim.x) {
        const Ticket ticket = pending->work[ix];
        const unsigned row = ticket.tile / 320u, col = ticket.tile % 320u;
        const unsigned owner = 2u * (row & 3u) + (col & 1u);
        for (unsigned m = ticket.range | ticket.off_grid; m; m &= m - 1u) {
            const unsigned bad = __ffs(m) - 1u;
#pragma unroll 1
            for (unsigned slot = warp; slot < 16; slot += blockDim.x / 32) {
                const unsigned r = row * 16 + (bad >> 2) + (slot & 2u) * 4;
                const unsigned c = col * 32 + 2 * (bad & 3u) + (slot >> 2) * 8 + (slot & 1u);
                const uint32_t value = exact_dot(a + r * 4096, b + c * 4096);
                if (lane == 0)
                    pending->values[ticket.tile][slot][bad] =
                        __float_as_uint(__uint_as_float(value) * 0x1p-6f);
            }
        }
        __syncthreads();
        if (warp == owner) {
            uint32_t prev[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    prev[j][q] = pending->values[ticket.tile][4*j+q][lane];
            }
            v122::v122_epilogue_tile(prev, row >> 2, col >> 1, lane & 3u, lane,
                                     key, bound, count, hits, digests);
        }
        __syncthreads();
    }
}

template<int ROWS>
__global__ void __maxnreg__(36) astra_s64_pack(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed) {
    static_assert(ROWS == 1600 || ROWS == 10240);
    constexpr bool IS_A = (ROWS == 1600);
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned local = (chunk >> 7) & 63u;
    const size_t panel_s = size_t(chunk >> 13) * 128u + (chunk & 127u);
    uint8_t* line = packed + panel_s * STRIDE_5P;
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    uint32_t vals[4] = {};
    uint32_t p8_word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u, w;
        v100::encode_r240(x, IS_A, v, u, w);
        const uint8_t anchor = v100::encode_e5m2_anchor(x, IS_A);
        const uint8_t e5 = anchor ? uint8_t(anchor + 4) : 0;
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
        *reinterpret_cast<uint4*>(line + 10240u + 16u * local) = make_uint4(N, cross, tiny, signs);
        *reinterpret_cast<uint32_t*>(line + 11264u + 4u * local) = Dp;
    }
}

} // namespace astra_s64
