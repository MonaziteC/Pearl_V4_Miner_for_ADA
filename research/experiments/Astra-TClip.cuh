// SPDX-License-Identifier: ISC
// Included inside namespace v122::r256 after Astra-ZR.cuh.
//
// Astra-TClip v1: Tensor-Core Algebraic Clip-Counter (7-IMMA, 0 hot N9F, 0 hot s1_peel_opt, 0 hot ExpPlanes!)
//   Encodes z in 4..9 -> {+7 (pos), +5 (neg), 0} (A_m, B_m) and z == 10 -> {+7, +5, 0} (A_10, B_10):
//     0 hits         -> M == 0
//     1 positive hit -> M == 25 (5*5) or 49 (7*7)   [<= 49 and != 35 -> no-op!]
//     1 negative hit -> M == 35 (5*7 or 7*5)        [== 35 -> lo += clip!]
//     >= 2 hits      -> M >= 50 (min 25+25)         [> 49  -> cold replay using SMEM linear p8 + L1 __ldg S1_cold!]
//
// Zero-padding XOR-swizzled SMEM layout (fits 2 CTAs/SM = 100,352 B <= 101,376 B!):
//   Per-side hot panel: STRIDE_TC7_HOT = 12,544 B
//     [    0 ..  2047] v   (XOR-swizzled 32 B/row)
//     [ 2048 ..  4095] u   (XOR-swizzled 32 B/row)
//     [ 4096 ..  6143] am  (XOR-swizzled 32 B/row, z in 4..9 -> 5/7)
//     [ 6144 ..  8191] a10 (XOR-swizzled 32 B/row, z == 10   -> 5/7)
//     [ 8192 .. 10239] e5  (XOR-swizzled 32 B/row)
//     [10240 .. 12287] p8  (LINEAR 32 B/row — stays in SMEM!)
//     [12288 .. 12543] tiny (64 x uint32_t)
//   Per-stage SMEM: STAGE_BYTES_TC7 = 25,088 B -> SMEM_TC7 = 50,176 B (49.000 KB, 2 CTAs/SM!)
//   Cold S1_cold (uint4{N, z10, z11, sign} = 1,024 B/step) stored contiguously per tile after 128 hot panels:
//     TILE_BYTES_TC7 = 128 * 12544 + 128 * 1024 = 128 * 13568 = 1,736,704 B
#pragma once

constexpr size_t   STRIDE_TC7_HOT   = 12544u;
constexpr size_t   TILE_BYTES_TC7   = 128u * 13568u;
constexpr size_t   COLD_OFF_TC7     = 128u * STRIDE_TC7_HOT;
constexpr uint32_t STAGE_BYTES_TC7  = 25088u;
constexpr size_t   SMEM_TC7         = 50176u;

// Per-stage SMEM offsets:
//   [    0 ..  8191] v/u   : A_v(0), A_u(2048), B_v(4096), B_u(6144)
//   [ 8192 .. 16383] am/a10: A_m(8192), A_10(10240), B_m(12288), B_10(14336)
//   [16384 .. 24575] e5/p8 : A_e5(16384), A_p8(18432), B_e5(20480), B_p8(22528)
//   [24576 .. 25087] tiny  : A_tiny(24576), B_tiny(24832)
constexpr uint32_t TC7_VU_B_OFF     = 4096u;
constexpr uint32_t TC7_AM_A_OFF     = 8192u;
constexpr uint32_t TC7_AM_B_OFF     = 12288u;
constexpr uint32_t TC7_E5_A_OFF     = 16384u;
constexpr uint32_t TC7_P8_A_OFF     = 18432u;
constexpr uint32_t TC7_E5_B_OFF     = 20480u;
constexpr uint32_t TC7_P8_B_OFF     = 22528u;
constexpr uint32_t TC7_TINY_A_OFF   = 24576u;
constexpr uint32_t TC7_TINY_B_OFF   = 24832u;

// Linear-SMEM p8 one-hot pair replay (no +32 offset, col1 stride = 32 B!).
__device__ __forceinline__ void tc7_onehot_linear_smem(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t sx0, uint32_t sx1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, uint32_t& lo0, uint32_t& lo1) {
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
            "@choose add.u32 bptr,bptr,32;\n\t"
            "ld.shared.u8 xa,[aptr];\n\t"
            "ld.shared.u8 xb,[bptr];\n\t"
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
            : "r"(a_p8_ptr), "r"(b_p8_ptr),
              "r"(ta), "r"(tb0), "r"(tb1),
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1)
            : "memory");
    } while (u != 0u);
}

// Cold E5M2 saturation fallback reading linear SMEM p8 (0.0001% on Pearl).
template<bool COUNT_FB>
__device__ __forceinline__ void tc7_patch_e5m2_tops_linear_smem(
    uint32_t da_p8_base, uint32_t db_p8_base, uint32_t* fb_count,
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
                    const uint32_t a_ptr = da_p8_base + ((slot & 1) ? 256u : 0u);
                    const uint32_t b_ptr = db_p8_base + unsigned(slot >> 1) * 256u + (c ? 32u : 0u);
                    const uint32_t d_raw = pack8_fallback_d_smem<COUNT_FB>(a_ptr, b_ptr, fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t;
    }
}

// Post-loop exact d>=15 repair for TC7 layout (0.000% on Pearl; stress-exact).
__device__ __forceinline__ uint32_t tc7_operand(
    const uint8_t* tile_base, unsigned k, unsigned row, unsigned lane) {
    const unsigned p = tile_base[size_t(k) * STRIDE_TC7_HOT + 10240u + 32u * row + lane];
    const uint4 s1 = *reinterpret_cast<const uint4*>(tile_base + COLD_OFF_TC7 + size_t(k) * 1024u + 16u * row);
    return p | (((s1.w >> lane) & 1u) << 8);
}

__device__ __forceinline__ void tc7_repair_d15(
    uint32_t (&prev)[4][4],
    const uint8_t* a, const uint8_t* b,
    unsigned tile_a, unsigned tile_b,
    unsigned wr, unsigned wc, unsigned lane, uint32_t bad) {
    a += size_t(tile_a) * TILE_BYTES_TC7;
    b += size_t(tile_b) * TILE_BYTES_TC7;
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
                const uint32_t a0 = tc7_operand(a, k, row, lane);
                const uint32_t a1 = tc7_operand(a, k, row + 8u, lane);
                const uint32_t b0 = tc7_operand(b, k, col, lane);
                const uint32_t b1 = tc7_operand(b, k, col + 1u, lane);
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

// Cold handler for lanes with M > 49 || d >= 14 || tiny != 0 (0.53% of accs on Pearl).
// Reads uint4{N, z10, z11, sign} from L1-cached __ldg S1_cold and replays on SMEM linear p8!
__device__ __forceinline__ void tc7_cold_replay_pair(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    const uint4* s1_a_ptr, const uint4* s1_b_ptr,
    uint32_t pair, uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t clip0, uint32_t clip1,
    bool need0, bool need1,
    uint32_t& lo0, uint32_t& lo1, uint32_t& d15_bad) {
    const uint4 sa  = __ldg(s1_a_ptr);
    const uint4 sb0 = __ldg(s1_b_ptr);
    const uint4 sb1 = __ldg(s1_b_ptr + 1);

    uint32_t m0 = 0u, m1 = 0u;
    asm("{\n\t"
        ".reg .b32 mag, cut, q0, q1;\n\t"
        ".reg .pred c0, c1, d0, d1, e0, e1, e_any;\n\t"
        "abs.f16x2 mag, %3;\n\t"
        "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "mov.b32 cut, 0x47804780; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
        "or.pred e_any, e0, e1;\n\t"
        "@e_any or.b32 %2, %2, 1;\n\t"
        "and.b32 q0, %4, %7;\n\t"
        "and.b32 q1, %4, %10;\n\t"
        "@c0 lop3.b32 q0, %4, %8,  q0, 0xea;\n\t"
        "@c0 lop3.b32 q0, %5, %7,  q0, 0xea;\n\t"
        "@c1 lop3.b32 q1, %4, %11, q1, 0xea;\n\t"
        "@c1 lop3.b32 q1, %5, %10, q1, 0xea;\n\t"
        "@d0 lop3.b32 q0, %4, %9,  q0, 0xea;\n\t"
        "@d0 lop3.b32 q0, %6, %7,  q0, 0xea;\n\t"
        "@d1 lop3.b32 q1, %4, %12, q1, 0xea;\n\t"
        "@d1 lop3.b32 q1, %6, %10, q1, 0xea;\n\t"
        "mov.b32 %0, q0; mov.b32 %1, q1;\n\t"
        "}"
        : "=r"(m0), "=r"(m1), "+r"(d15_bad)
        : "r"(pair),
          "r"(sa.x), "r"(sa.y), "r"(sa.z),
          "r"(sb0.x), "r"(sb0.y), "r"(sb0.z),
          "r"(sb1.x), "r"(sb1.y), "r"(sb1.z));

    const uint32_t sx0 = sa.w ^ sb0.w;
    const uint32_t sx1 = sa.w ^ sb1.w;
    uint32_t r0 = need0 ? (m0 | ta | tb0) : 0u;
    uint32_t r1 = need1 ? (m1 | ta | tb1) : 0u;
    if ((r0 | r1) != 0u) {
        tc7_onehot_linear_smem(
            a_p8_ptr, b_p8_ptr, ta, tb0, tb1, sx0, sx1,
            clip0, clip1, r0, r1, lo0, lo1);
    }
}

// Hot TClip7 pair processor: ZERO ExpPlanes, ZERO N9F, ZERO s1_peel_opt, ZERO d>=14 VOTE!
template<bool DEFER_F2I>
__device__ __forceinline__ R256Pending tc7_tri_pre(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    const uint4* s1_a_ptr, const uint4* s1_b_ptr,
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

    // 5/7 Tensor algebraic peel & cold-gate in 17 fused PTX instructions (for 2 accumulators!)
    uint32_t cold_bits;
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, t0, t1;\n\t"
        ".reg .pred c0, c1, d0, d1, f0, f1, n0, n1, g0, g1;\n\t"
        "abs.f16x2 mag, %3;\n\t"
        "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "mov.b32 m0, %4; mov.b32 m1, %5;\n\t"
        "@c0 add.u32 m0, m0, %6;\n\t"
        "@c1 add.u32 m1, m1, %7;\n\t"
        "or.b32 t0, %8, %9;\n\t"
        "or.b32 t1, %8, %10;\n\t"
        "setp.ne.or.u32 f0, t0, 0, d0;\n\t"
        "setp.ne.or.u32 f1, t1, 0, d1;\n\t"
        "setp.eq.and.u32 n0, m0, 35, !f0;\n\t"
        "setp.eq.and.u32 n1, m1, 35, !f1;\n\t"
        "@n0 add.u32 %0, %0, %11;\n\t"
        "@n1 add.u32 %1, %1, %12;\n\t"
        "setp.gt.or.u32 g0, m0, 49, f0;\n\t"
        "setp.gt.or.u32 g1, m1, 49, f1;\n\t"
        "selp.u32 %2, 1, 0, g0;\n\t"
        "@g1 or.b32 %2, %2, 2;\n\t"
        "}"
        : "+r"(lo0), "+r"(lo1), "=r"(cold_bits)
        : "r"(pair),
          "r"(uint32_t(c12_0)), "r"(uint32_t(c12_1)),
          "r"(uint32_t(cx_0)),  "r"(uint32_t(cx_1)),
          "r"(ta), "r"(tb0), "r"(tb1),
          "r"(clip0), "r"(clip1));

    if (__builtin_expect(cold_bits != 0u, 0)) {
        tc7_cold_replay_pair(
            a_p8_ptr, b_p8_ptr, s1_a_ptr, s1_b_ptr,
            pair, ta, tb0, tb1, clip0, clip1,
            (cold_bits & 1u) != 0u, (cold_bits & 2u) != 0u,
            lo0, lo1, d15_bad);
    }

    return R256Pending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

__device__ __forceinline__ void tc7_tri(
    uint32_t a_p8_ptr, uint32_t b_p8_ptr,
    const uint4* s1_a_ptr, const uint4* s1_b_ptr,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    int32_t c12_0, int32_t c12_1, int32_t cx_0, int32_t cx_1,
    uint32_t& d15_bad) {
    const R256Pending tp = tc7_tri_pre<false>(
        a_p8_ptr, b_p8_ptr, s1_a_ptr, s1_b_ptr,
        ta, tb0, tb1, tops, p0, p1, lo0, lo1, c12_0, c12_1, cx_0, cx_1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

// =========================================================================
// Astra-TClip v1 7-IMMA DB2 Scan Kernel (28 IMMA + 4 QMMA, 50,176 B SMEM, 2 CTAs/SM!)
//  - EB_MODE=1: ASTRA_TCLIP7     (EB6: 6 deferred tri_ends after BAR.SYNC)
//  - EB_MODE=0: ASTRA_TCLIP7_EB4 (EB4: 4 deferred tri_ends after BAR.SYNC)
// =========================================================================
template<int EB_MODE, bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) tclip7_scan_db2cta(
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

    // Linear SMEM p8 and tiny base addresses
    const uint32_t da0_p8_base   = smem_base + TC7_P8_A_OFF + 32u * row0;
    const uint32_t db0_p8_base   = smem_base + TC7_P8_B_OFF + 32u * col0;
    const uint32_t da0_tiny_base = smem_base + TC7_TINY_A_OFF + 4u * row0;
    const uint32_t db0_tiny_base = smem_base + TC7_TINY_B_OFF + 4u * col0;

    // Proven XOR-swizzled 32 B/row LDSM.x4 / LDSM.x2 offsets (0 bank conflicts, 0 padding!)
    const unsigned row_a_x = wr * 16u + (lane & 15u);
    const unsigned qa_x = 32u * row_a_x + (((lane >> 4) << 4) ^ ((row_a_x & 4u) << 2));
    const unsigned col_b_x = wc * 32u + (lane & 7u);
    const unsigned qb_x = 32u * col_b_x + ((((lane >> 3) & 1u) << 4) ^ ((col_b_x & 4u) << 2));

    // Coalesced cp.async loader (128 threads/side x 16 B = 2048 B per issue!)
    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = v100::single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const bool load_tiny = ((tx & 64u) == 0u);
    const unsigned tiny_off_side = 4u * (tx & 63u);
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * TILE_BYTES_TC7;

    // Cold S1_cold GMEM pointers (uint4{N, z10, z11, sign}, 64 x uint4 = 1024 B/step, L1-cached)
    const uint4* s1_a_cur = reinterpret_cast<const uint4*>(pack_a + size_t(tc.row) * TILE_BYTES_TC7 + COLD_OFF_TC7) + row0;
    const uint4* s1_b_cur = reinterpret_cast<const uint4*>(pack_b + size_t(tc.col) * TILE_BYTES_TC7 + COLD_OFF_TC7) + col0;

    auto issue_stage_all = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + side * TC7_VU_B_OFF + kline,               base + kline);
        cp_async16_ca(sb + side * TC7_VU_B_OFF + 2048u + kline,       base + 2048u + kline);
        cp_async16_ca(sb + TC7_AM_A_OFF + side * 4096u + kline,       base + 4096u + kline);
        cp_async16_ca(sb + TC7_AM_A_OFF + side * 4096u + 2048u + kline, base + 6144u + kline);
        cp_async16_ca(sb + TC7_E5_A_OFF + side * 4096u + kline,       base + 8192u + kline);
        cp_async16_ca(sb + TC7_E5_A_OFF + side * 4096u + 2048u + kline, base + 10240u + kline);
        if (load_tiny) {
            cp_async4_ca(sb + TC7_TINY_A_OFF + side * 256u + tiny_off_side, base + 12288u + tiny_off_side);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto issue_p3_a = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + side * TC7_VU_B_OFF + kline,               base + kline);
        cp_async16_ca(sb + side * TC7_VU_B_OFF + 2048u + kline,       base + 2048u + kline);
        cp_async16_ca(sb + TC7_AM_A_OFF + side * 4096u + kline,       base + 4096u + kline);
    };
    auto issue_p3_b = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + TC7_AM_A_OFF + side * 4096u + 2048u + kline, base + 6144u + kline);
        cp_async16_ca(sb + TC7_E5_A_OFF + side * 4096u + kline,       base + 8192u + kline);
        cp_async16_ca(sb + TC7_E5_A_OFF + side * 4096u + 2048u + kline, base + 10240u + kline);
        if (load_tiny) {
            cp_async4_ca(sb + TC7_TINY_A_OFF + side * 256u + tiny_off_side, base + 12288u + tiny_off_side);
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

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* nbase,
                        const uint4* cur_s1_a, const uint4* cur_s1_b) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_TC7 : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_TC7;
        const uint32_t sb = smem_base + cur_off;

        const uint32_t av_p  = sb + qa_x;
        const uint32_t au_p  = sb + 2048u + qa_x;
        const uint32_t bv_p  = sb + TC7_VU_B_OFF + qb_x;
        const uint32_t bu_p  = sb + TC7_VU_B_OFF + 2048u + qb_x;
        const uint32_t am_p  = sb + TC7_AM_A_OFF + qa_x;
        const uint32_t a10_p = sb + TC7_AM_A_OFF + 2048u + qa_x;
        const uint32_t bm_p  = sb + TC7_AM_B_OFF + qb_x;
        const uint32_t b10_p = sb + TC7_AM_B_OFF + 2048u + qb_x;
        const uint32_t e5_a  = sb + TC7_E5_A_OFF + qa_x;
        const uint32_t e5_b  = sb + TC7_E5_B_OFF + qb_x;

        const uint32_t da_p8 = da0_p8_base + cur_off;
        const uint32_t db_p8 = db0_p8_base + cur_off;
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

        // Load 4 A-fragments (av, au, am, a10) ONCE for all j=0..3!
        const AFrag av_f  = v70_a_matrix<0>(av_p);
        const AFrag au_f  = v70_a_matrix<0>(au_p);
        const AFrag am_f  = v70_a_matrix<0>(am_p);
        const AFrag a10_f = v70_a_matrix<0>(a10_p);

        int vv_c[4] = {}, uu0[4] = {}, cr0[4];
        int c12_c[4] = {}, cx_c[4] = {};

        // j=0: 4 E5M2 QMMA + 7 IMMA (4 value + 3 5/7 clip) interleaved!
        const BFrag bv0  = bsingle(bv_p);
        const BFrag bu0  = bsingle(bu_p);
        const BFrag bm0  = bsingle(bm_p);
        const BFrag b100 = bsingle(b10_p);
        run_e5(0, t0, t1);
        adj_mma8(av_f, bv0, vv_c);
        adj_mma8(am_f, bm0, c12_c);
        run_e5(1, t2, t3);
        adj_mma8(au_f, bu0, uu0);
        adj_mma8(am_f, b100, cx_c);
        run_e5(2, t4, t5);
        adj_mma8_seed(au_f, bv0, cr0, bias4);
        adj_mma8(a10_f, bm0, cx_c);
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

        // Load ONLY 2 uint32 tiny masks for A + 2 uint32 tiny masks for B (4 LDS.32 instead of 10 LDS.128!)
        uint32_t ta0_h, ta1_h, tb0_c, tb1_c;
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(ta0_h) : "r"(da_t) : "memory");
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(ta1_h) : "r"(da_t + 32u) : "memory");
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb0_c) : "r"(db_t) : "memory");
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb1_c) : "r"(db_t + 4u) : "memory");

        if constexpr (STEP_MODE != 2) {
            issue_p3_a(nbase, nxt_off);
        }

        R256PendingLite tp_j2r1{};
        int hi_j2r1_0 = 0, hi_j2r1_1 = 0;

        auto step_pipe = [&](auto jtag) {
            constexpr int j = decltype(jtag)::value;
            const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : t4);
            const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : t5);
            const uint32_t b_p8_j = db_p8 + unsigned(j) * 256u;
            const uint4* s1_b_j = cur_s1_b + unsigned(j) * 8u;

            tc7_tri(
                da_p8, b_p8_j, cur_s1_a, s1_b_j,
                ta0_h, tb0_c, tb1_c, pair0,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1],
                c12_c[0], c12_c[1], cx_c[0], cx_c[1], d15_bad);

            // Compute next j+1 7-IMMA slice (4 value + 3 5/7 clip) on idle Tensor Cores!
            int vv_n[4] = {}, uu_n[4] = {}, cr_n[4];
            int c12_n[4] = {}, cx_n[4] = {};
            const uint32_t joff = 256u * unsigned(j + 1);
            const BFrag bv_n  = bsingle(bv_p + joff);
            const BFrag bu_n  = bsingle(bu_p + joff);
            const BFrag bm_n  = bsingle(bm_p + joff);
            const BFrag b10_n = bsingle(b10_p + joff);
            adj_mma8(av_f, bv_n, vv_n);
            adj_mma8(am_f, bm_n, c12_n);
            adj_mma8(au_f, bu_n, uu_n);
            adj_mma8(am_f, b10_n, cx_n);
            adj_mma8_seed(au_f, bv_n, cr_n, bias4);
            adj_mma8(a10_f, bm_n, cx_n);
            adj_mma8(av_f, bu_n, cr_n);
            int hi_n[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hi_n[i] = int32_t((uint32_t(uu_n[i]) << 8) + uint32_t(cr_n[i]));

            uint32_t tb0_n, tb1_n;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb0_n) : "r"(db_t + unsigned(j + 1) * 32u) : "memory");
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tb1_n) : "r"(db_t + unsigned(j + 1) * 32u + 4u) : "memory");

            if constexpr (EB_MODE >= 1 && j == 2) {
                const R256Pending tp = tc7_tri_pre<true>(
                    da_p8 + 256u, b_p8_j, cur_s1_a + 8u, s1_b_j,
                    ta1_h, tb0_c, tb1_c, pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u,
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u,
                    c12_c[2], c12_c[3], cx_c[2], cx_c[3], d15_bad);
                tp_j2r1 = R256PendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                tc7_tri(
                    da_p8 + 256u, b_p8_j, cur_s1_a + 8u, s1_b_j,
                    ta1_h, tb0_c, tb1_c, pair1,
                    prev[j][2], prev[j][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3],
                    c12_c[2], c12_c[3], cx_c[2], cx_c[3], d15_bad);
            }

            if constexpr (STEP_MODE != 2 && j == 0) {
                issue_p3_b(nbase, nxt_off);
            }

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vv_c[i] = vv_n[i]; hi_c[i] = hi_n[i];
                c12_c[i] = c12_n[i]; cx_c[i] = cx_n[i];
            }
            tb0_c = tb0_n;
            tb1_c = tb1_n;
        };

        step_pipe(JTag<0>{});
        step_pipe(JTag<1>{});
        step_pipe(JTag<2>{});

        // j=3 pre + BAR.SYNC.DEFER_BLOCKING + deferred ShiftSplit F2I tri_ends
        const R256Pending tp0 = tc7_tri_pre<true>(
            da_p8, db_p8 + 768u, cur_s1_a, cur_s1_b + 24u,
            ta0_h, tb0_c, tb1_c, t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u,
            (uint32_t(vv_c[1]) << 6) + 0x40000000u,
            c12_c[0], c12_c[1], cx_c[0], cx_c[1], d15_bad);
        const R256Pending tp1 = tc7_tri_pre<true>(
            da_p8 + 256u, db_p8 + 768u, cur_s1_a + 8u, cur_s1_b + 24u,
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

        if constexpr (EB_MODE >= 1) {
            prev[2][2] = r256_tri_end_f2i(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
            prev[2][3] = r256_tri_end_f2i(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        }
        prev[3][0] = r256_tri_end_f2i(tp0.lo0, hi_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = r256_tri_end_f2i(tp0.lo1, hi_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = r256_tri_end_f2i(tp1.lo0, hi_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = r256_tri_end_f2i(tp1.lo1, hi_c[3], prev[3][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_ptr = panel_base + STRIDE_TC7_HOT;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_ptr, s1_a_cur, s1_b_cur);
        next_ptr += STRIDE_TC7_HOT;
        s1_a_cur += 64u;
        s1_b_cur += 64u;
    }
    run_step(JTag<2>{}, 127, next_ptr, s1_a_cur, s1_b_cur);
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
        tc7_repair_d15(prev, pack_a, pack_b, out_tc.row, out_tc.col,
                       out_tid >> 6, (out_tid >> 5) & 1u, out_tid & 31u, bad_d15);
    }
    v122_epilogue_tile(prev, out_tc.row, out_tc.col, out_tid & 3u, out_tid & 31u,
                       key, bound, count, hits, digests);
}

// =========================================================================
// Astra-TClip7 Packer (12,544 B/hot panel + 1,024 B cold S1_cold per K32)
// =========================================================================
template<int ROWS>
__global__ void __maxnreg__(36) tclip7_pack(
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

    uint32_t wv = 0u, wu = 0u, wam = 0u, wa10 = 0u, we5 = 0u, p8_word = 0u;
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
        wam     |= uint32_t(am)         << (8 * i);
        wa10    |= uint32_t(a10)        << (8 * i);
        we5     |= uint32_t(e5)         << (8 * i);
        p8_word |= uint32_t(p8)         << (8 * i);
    }

    const unsigned start = 4u * part;
    const unsigned sw = start ^ ((local & 4u) << 2);
    uint8_t* const tile_base = packed + size_t(tile_idx) * TILE_BYTES_TC7;
    uint8_t* const line = tile_base + size_t(k_idx) * STRIDE_TC7_HOT;
    const unsigned xoff = 32u * local + sw;
    *reinterpret_cast<uint32_t*>(line +         xoff) = wv;
    *reinterpret_cast<uint32_t*>(line +  2048u + xoff) = wu;
    *reinterpret_cast<uint32_t*>(line +  4096u + xoff) = wam;
    *reinterpret_cast<uint32_t*>(line +  6144u + xoff) = wa10;
    *reinterpret_cast<uint32_t*>(line +  8192u + xoff) = we5;
    *reinterpret_cast<uint32_t*>(line + 10240u + 32u * local + start) = p8_word;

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
        *reinterpret_cast<uint32_t*>(line + 12288u + 4u * local) = tiny;
        *reinterpret_cast<uint4*>(tile_base + COLD_OFF_TC7 + size_t(k_idx) * 1024u + 16u * local) =
            make_uint4(N, z10, z11, signs);
    }
}
