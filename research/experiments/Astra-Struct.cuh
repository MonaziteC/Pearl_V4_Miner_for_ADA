// SPDX-License-Identifier: ISC
// Included inside namespace v122::r256 after Astra-R256.cuh.
//
// Astra-Struct v1 — Structural Tile-Geometry & Occupancy Breakthrough vs Frozen R256_EB6:
//   Common Zero-Padding XOR-Swizzled Layout + Linear SMEM p8:
//     - A  (64 rows/tile, 25 tiles):  STRIDE_XSWZ_A   = 9,472 B/panel (v, u, e5 XOR-swizzled + p8 linear + S1 + Dp)
//     - B32 (32 cols/tile, 320 tiles): STRIDE_XSWZ_B32 = 4,736 B/panel (exact same 194 MiB total B size!)
//   Three Structural Candidate Arms:
//     1. ASTRA_R256_XSWZ   (64x64,  8 warps = 256 thr, 16 acc/w, 37,888 B SMEM, 2 CTAs/SM = 16 warps/SM)
//        Zero-padding XOR-swizzle + linear p8 + K32-unified FP32 FMNMX d>=14 guard (VOTE: 9 -> 2).
//     2. ASTRA_64X32_3CTA  (64x32,  8 warps = 256 thr,  8 acc/w, 28,416 B SMEM, 3 CTAs/SM = 24 warps/SM [+50% occ!])
//        Breaks the 16-warp/SM ceiling (<=80 regs, 0 spill, ~7.5 KiB loop, 0% extra B DRAM reads, A 100% L2!).
//     3. ASTRA_64X32_W32   (64x32, 16 warps = 512 thr,  4 acc/w, 28,416 B SMEM, 2 CTAs/SM = 32 warps/SM [2.0x occ!])
//        Double warp concurrency (<=64 regs, 0 spill, 45.6 KB L1, ~4.0 KiB loop, 2 cp.async/thread, 0% extra B reads!).
#pragma once

constexpr size_t   STRIDE_XSWZ_A    = 9472u;
constexpr size_t   STRIDE_XSWZ_B32  = 4736u;
constexpr size_t   TILE_BYTES_XA    = 128u * STRIDE_XSWZ_A;
constexpr size_t   TILE_BYTES_XB32  = 128u * STRIDE_XSWZ_B32;

constexpr uint32_t STAGE_BYTES_64X32  = 14208u; // 9,472 A + 4,736 B32 (111 * 128 B, 0 padding!)
constexpr size_t   SMEM_64X32         = 28416u; // 2 * 14,208 B -> fits 3 CTAs/SM (85.2 KB) or 2 CTAs/SM (45.6 KB L1)!
constexpr uint32_t STAGE_BYTES_XSWZ64 = 18944u; // 9,472 A + 4,736 B_lo + 4,736 B_hi (148 * 128 B)
constexpr size_t   SMEM_XSWZ64        = 37888u; // 2 * 18,944 B -> 2 CTAs/SM

// A stage layout [0 .. 9471]:
//   v(0), u(2048), e5(4096), p8(6144), S1(8192), Dp(9216)
// B32 stage layout [B_OFF + 0 .. B_OFF + 4735]:
//   v(0), u(1024), e5(2048), p8(3072), S1(4096), Dp(4608)
constexpr uint32_t XA_V_OFF    = 0u;
constexpr uint32_t XA_U_OFF    = 2048u;
constexpr uint32_t XA_E5_OFF   = 4096u;
constexpr uint32_t XA_P8_OFF   = 6144u;
constexpr uint32_t XA_S1_OFF   = 8192u;
constexpr uint32_t XA_DP_OFF   = 9216u;

constexpr uint32_t XB_BASE_OFF = 9472u;
constexpr uint32_t XB_V_OFF    = 0u;
constexpr uint32_t XB_U_OFF    = 1024u;
constexpr uint32_t XB_E5_OFF   = 2048u;
constexpr uint32_t XB_P8_OFF   = 3072u;
constexpr uint32_t XB_S1_OFF   = 4096u;
constexpr uint32_t XB_DP_OFF   = 4608u;

__device__ __forceinline__ void cp_async8_ca(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

// Linear-SMEM one-hot replay (0 +32 base offset, col1 stride = 32 B!)
__device__ __forceinline__ void xswz_onehot_linear(
    uint32_t a_base, uint32_t b_base,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t sx0, uint32_t sx1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, uint32_t& lo0, uint32_t& lo1) {
    uint32_t u = m0 | m1;
    do {
        asm volatile(
            "{\n\t"
            ".reg .pred choose, tiny, neg;\n\t"
            ".reg .u32 clip, idx, bit, aptr, bptr, xa, xb, ea, eb, ma, mb, sh, p, z, tm, sb;\n\t"
            "setp.gt.u32 choose, %1, %0;\n\t"
            "selp.b32 clip, %13, %12, choose;\n\t"
            "bfind.u32 idx, %4;\n\t"
            "bmsk.clamp.b32 bit, idx, 1;\n\t"
            "add.u32 aptr, %5, idx;\n\t"
            "add.u32 bptr, %6, idx;\n\t"
            "@choose add.u32 bptr, bptr, 32;\n\t"
            "ld.shared.u8 xa, [aptr];\n\t"
            "ld.shared.u8 xb, [bptr];\n\t"
            "@choose xor.b32 %1, %1, bit;\n\t"
            "@!choose xor.b32 %0, %0, bit;\n\t"
            "shr.u32 ea, xa, 4;\n\t"
            "shr.u32 eb, xb, 4;\n\t"
            "add.u32 sh, ea, eb;\n\t"
            "and.b32 ma, xa, 15;\n\t"
            "and.b32 mb, xb, 15;\n\t"
            "mul.lo.u32 p, ma, mb;\n\t"
            "shl.b32 p, p, sh;\n\t"
            "selp.b32 tm, %9, %8, choose;\n\t"
            "lop3.b32 tm, tm, %7, bit, 0xa8;\n\t"
            "setp.ne.u32 tiny, tm, 0;\n\t"
            "selp.b32 sb, %11, %10, choose;\n\t"
            "and.b32 sb, sb, bit;\n\t"
            "setp.ne.u32 neg, sb, 0;\n\t"
            "lop3.b32 z, p, clip, 0, 0x30;\n\t"
            "@!tiny sub.u32 z, z, p;\n\t"
            "@neg neg.s32 z, z;\n\t"
            "@choose add.u32 %3, %3, z;\n\t"
            "@!choose add.u32 %2, %2, z;\n\t"
            "or.b32 %4, %0, %1;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1), "+r"(u)
            : "r"(a_base), "r"(b_base),
              "r"(ta), "r"(tb0), "r"(tb1),
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1)
            : "memory");
    } while (u != 0u);
}

// K32-unified N9 mask using warp_d14 from FP32 FMNMX tree (ZERO per-pair VOTE.ANY / HSETP2>=7.0 / PLOP3!)
__device__ __forceinline__ void pending_pair_n9_u14(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t warp_d14,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& mask0, uint32_t& mask1, uint32_t& d15_bad) {
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1;\n\t"
        ".reg .pred c0, c1;\n\t"
        "abs.f16x2 mag, %2;\n\t"
        "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "and.b32 m0, %3, %5;\n\t"
        "and.b32 m1, %3, %7;\n\t"
        "@c0 lop3.b32 m0, %4, %6, m0, 0xea;\n\t"
        "@c1 lop3.b32 m1, %4, %8, m1, 0xea;\n\t"
        "mov.b32 %0, m0; mov.b32 %1, m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair), "r"(a.b[0]), "r"(a.b[1]), "r"(b0.b[0]), "r"(b0.b[1]),
          "r"(b1.b[0]), "r"(b1.b[1]));
    if (__builtin_expect(warp_d14 != 0u, 0)) {
        asm("{\n\t"
            ".reg .b32 mag, cut, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t"
            ".reg .pred d0, d1, e0, e1, e_any;\n\t"
            "abs.f16x2 mag, %3;\n\t"
            "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
            "mov.b32 cut, 0x47804780; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
            "or.pred e_any, e0, e1;\n\t"
            "@e_any or.b32 %2, %2, 1;\n\t"
            "ld.shared.u32 adp, [%7];\n\t"
            "ld.shared.u32 bdp0, [%8];\n\t"
            "ld.shared.u32 bdp1, [%9];\n\t"
            "and.b32 t0, adp, bdp0;\n\t"
            "and.b32 t1, adp, bdp1;\n\t"
            "lop3.b32 r0, %4, %5, t0, 0xe8;\n\t"
            "@d0 mov.b32 %0, r0;\n\t"
            "lop3.b32 r1, %4, %6, t1, 0xe8;\n\t"
            "@d1 mov.b32 %1, r1;\n\t"
            "}"
            : "+r"(mask0), "+r"(mask1), "+r"(d15_bad)
            : "r"(pair), "r"(a.b[0]), "r"(b0.b[0]), "r"(b1.b[0]),
              "r"(da_dp), "r"(db_dp0), "r"(db_dp1)
            : "memory");
    }
}

template<bool COUNT_FB>
__device__ __forceinline__ uint32_t xswz_fallback_d_smem(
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
__device__ __forceinline__ void xswz_patch_all_tops8(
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
                    const uint32_t d_raw = xswz_fallback_d_smem<COUNT_FB>(a_base, b_base, fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t;
    }
}

template<bool COUNT_FB>
__device__ __forceinline__ void xswz_patch_all_tops4(
    uint32_t da_p8, uint32_t db_p8, uint32_t* fb_count,
    uint32_t& t0, uint32_t& t1, uint32_t& t2, uint32_t& t3) {
#pragma unroll 1
    for (int slot = 0; slot < 4; ++slot) {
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
                    const uint32_t d_raw = xswz_fallback_d_smem<COUNT_FB>(a_base, b_base, fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t;
    }
}

template<bool COUNT_FB>
__device__ __forceinline__ void xswz_patch_all_tops2(
    uint32_t da_p8, uint32_t db_p8, uint32_t* fb_count,
    uint32_t& t0, uint32_t& t1) {
#pragma unroll 1
    for (int slot = 0; slot < 2; ++slot) {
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
                    const uint32_t b_base = db_p8 + (c ? 32u : 0u);
                    const uint32_t d_raw = xswz_fallback_d_smem<COUNT_FB>(a_base, b_base, fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t;
    }
}

__device__ __forceinline__ uint32_t xswz_op_a(
    const uint8_t* tile_a_base, unsigned k, unsigned row, unsigned lane) {
    const uint8_t* panel = tile_a_base + size_t(k) * STRIDE_XSWZ_A;
    const unsigned p = panel[XA_P8_OFF + 32u * row + lane];
    const unsigned sign = *reinterpret_cast<const uint32_t*>(panel + XA_S1_OFF + 16u * row + 12u);
    return p | (((sign >> lane) & 1u) << 8);
}

__device__ __forceinline__ uint32_t xswz_op_b32(
    const uint8_t* tile_b32_base, unsigned k, unsigned col32, unsigned lane) {
    const uint8_t* panel = tile_b32_base + size_t(k) * STRIDE_XSWZ_B32;
    const unsigned p = panel[XB_P8_OFF + 32u * col32 + lane];
    const unsigned sign = *reinterpret_cast<const uint32_t*>(panel + XB_S1_OFF + 16u * col32 + 12u);
    return p | (((sign >> lane) & 1u) << 8);
}

template<int NJ>
__device__ __forceinline__ void xswz_repair_d15(
    uint32_t (&prev)[NJ][4],
    const uint8_t* pack_a, const uint8_t* pack_b32,
    unsigned tile_a, unsigned tile_b32,
    unsigned wr, unsigned col_off, unsigned lane, uint32_t bad) {
    const uint8_t* a = pack_a   + size_t(tile_a)   * TILE_BYTES_XA;
    const uint8_t* b = pack_b32 + size_t(tile_b32) * TILE_BYTES_XB32;
#pragma unroll 1
    while (bad) {
        const unsigned src = __ffs(bad) - 1u;
        bad &= bad - 1u;
        const unsigned row = wr * 16u + (src >> 2);
#pragma unroll 1
        for (unsigned j = 0; j < unsigned(NJ); ++j) {
            const unsigned col = col_off + (src & 3u) * 2u + j * 8u;
            uint32_t v[4] = {};
#pragma unroll 1
            for (unsigned k = 0; k < 128u; ++k) {
                const uint32_t a0 = xswz_op_a(a, k, row, lane);
                const uint32_t a1 = xswz_op_a(a, k, row + 8u, lane);
                const uint32_t b0 = xswz_op_b32(b, k, col, lane);
                const uint32_t b1 = xswz_op_b32(b, k, col + 1u, lane);
                v[0] = r256_exact_step(a0, b0, v[0]);
                v[1] = r256_exact_step(a0, b1, v[1]);
                v[2] = r256_exact_step(a1, b0, v[2]);
                v[3] = r256_exact_step(a1, b1, v[3]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t word = __float_as_uint(__uint_as_float(v[i]) * 0x1p-6f);
#pragma unroll
                for (unsigned r = 0; r < unsigned(NJ); ++r) {
                    if (src == lane && r == j) prev[r][i] = word;
                }
            }
        }
    }
}

__device__ __forceinline__ void v122_epilogue_tile_rc(
    uint32_t (&prev)[4][4], int out_r, int out_c,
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

template<bool DEFER_F2I>
__device__ __forceinline__ R256Pending xswz_tri_pre(
    uint32_t a_p8, uint32_t b_p8,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t warp_d14,
    uint32_t p0, uint32_t p1,
    uint32_t lo0, uint32_t lo1,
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

    uint32_t m0, m1;
    pending_pair_n9_u14(ap, bp0, bp1, pair, warp_d14, da_dp, db_dp0, db_dp1, m0, m1, d15_bad);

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
        xswz_onehot_linear(a_p8, b_p8, ta_cold, tb0, tb1, sx0, sx1,
                           clip0, clip1, r0, r1, lo0, lo1);
    }
    return R256Pending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

__device__ __forceinline__ void xswz_tri(
    uint32_t a_p8, uint32_t b_p8,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t warp_d14,
    uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    uint32_t& d15_bad) {
    const R256Pending tp = xswz_tri_pre<false>(
        a_p8, b_p8, da_dp, db_dp0, db_dp1, ap, bp0, bp1, ta, tb0, tb1,
        tops, warp_d14, p0, p1, lo0, lo1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

// =========================================================================
// ARM 1: ASTRA_R256_XSWZ (64x64, 8 warps, 16 acc/w, 37,888 B, 2 CTAs/SM)
//        Zero-padding XOR-swizzle + linear p8 + FP32 FMNMX 1-VOTE d>=14!
// =========================================================================
template<bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) xswz_64x64_scan(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b32,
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
    const unsigned col0 = 2u * t; // inside warp's own 32-col B half (B_lo for wc=0, B_hi for wc=1)

    const uint32_t b_half_off  = XB_BASE_OFF + wc * 4736u;
    const uint32_t da0_p8_base = smem_base + XA_P8_OFF + 32u * row0;
    const uint32_t db0_p8_base = smem_base + b_half_off + XB_P8_OFF + 32u * col0;
    const uint32_t da0_s1_base = smem_base + XA_S1_OFF + 16u * row0;
    const uint32_t db0_s1_base = smem_base + b_half_off + XB_S1_OFF + 16u * col0;
    const uint32_t da0_dp_base = smem_base + XA_DP_OFF + 4u * row0;
    const uint32_t db0_dp_base = smem_base + b_half_off + XB_DP_OFF + 4u * col0;

    const unsigned row_a_x = wr * 16u + (lane & 15u);
    const uint32_t qa_x0 = smem_base + 32u * row_a_x + (((lane >> 4) << 4) ^ ((row_a_x & 4u) << 2));
    const unsigned col_b_x = lane & 7u;
    const uint32_t qb_x0 = smem_base + b_half_off + 32u * col_b_x + ((((lane >> 3) & 1u) << 4) ^ ((col_b_x & 4u) << 2));

    // Unified contiguous 16B-only cp.async loader:
    //   warps 0..3 (128 thr): A    (592x16B = 4*128 + 80, step=2048B)
    //   warps 4..5 ( 64 thr): B_lo (296x16B = 4*64  + 40, step=1024B)
    //   warps 6..7 ( 64 thr): B_hi (296x16B = 4*64  + 40, step=1024B)
    const auto tc = v100::single_pass_tile(cta);
    const bool is_b = (tx >= 128u);
    const unsigned b_half = (tx >> 6) & 1u;
    const unsigned t_ld = is_b ? (tx & 63u) : tx;
    const uint32_t c_step = is_b ? 1024u : 2048u;
    const size_t g_stride = is_b ? STRIDE_XSWZ_B32 : STRIDE_XSWZ_A;
    const bool has_tail = is_b ? (t_ld < 40u) : (t_ld < 80u);
    const uint8_t* g_base = is_b
        ? (pack_b32 + size_t(tc.col * 2u + b_half) * TILE_BYTES_XB32 + 16u * t_ld)
        : (pack_a   + size_t(tc.row) * TILE_BYTES_XA + 16u * t_ld);
    const uint32_t s_base = smem_base + (is_b ? (XB_BASE_OFF + b_half * 4736u) : 0u) + 16u * t_ld;

    auto issue_p3_a = [&](const uint8_t* gp, uint32_t stage_off) {
        const uint32_t s0 = s_base + stage_off;
        cp_async16_ca(s0,          gp);
        cp_async16_ca(s0 + c_step, gp + c_step);
    };
    auto issue_p3_b = [&](const uint8_t* gp, uint32_t stage_off) {
        const uint32_t s0 = s_base + stage_off;
        cp_async16_ca(s0 + 2u * c_step, gp + 2u * c_step);
        cp_async16_ca(s0 + 3u * c_step, gp + 3u * c_step);
        if (has_tail) cp_async16_ca(s0 + 4u * c_step, gp + 4u * c_step);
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

    issue_p3_a(g_base, 0u);
    issue_p3_b(g_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* ng) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_XSWZ64 : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_XSWZ64;
        (void)nxt_off;

        const uint32_t qa = qa_x0 + cur_off;
        const uint32_t qb = qb_x0 + cur_off;
        const uint32_t av_p = qa + XA_V_OFF;
        const uint32_t au_p = qa + XA_U_OFF;
        const uint32_t bv_p = qb + XB_V_OFF;
        const uint32_t bu_p = qb + XB_U_OFF;
        const uint32_t e5_a = qa + XA_E5_OFF;
        const uint32_t e5_b = qb + XB_E5_OFF;

        const uint32_t da_p8 = da0_p8_base + cur_off;
        const uint32_t db_p8 = db0_p8_base + cur_off;
        const uint32_t da_s1 = da0_s1_base + cur_off;
        const uint32_t db_s1 = db0_s1_base + cur_off;
        const uint32_t da_dp = da0_dp_base + cur_off;
        const uint32_t db_dp = db0_dp_base + cur_off;

        // K32-unified FP32 FMNMX d>=14 warp guard (15 idle FP32 FMNMX + 1 VOTE instead of 8x VOTE!)
        const float mj0 = fmaxf(fmaxf(fabsf(__uint_as_float(prev[0][0])), fabsf(__uint_as_float(prev[0][1]))),
                                fmaxf(fabsf(__uint_as_float(prev[0][2])), fabsf(__uint_as_float(prev[0][3]))));
        const float mj1 = fmaxf(fmaxf(fabsf(__uint_as_float(prev[1][0])), fabsf(__uint_as_float(prev[1][1]))),
                                fmaxf(fabsf(__uint_as_float(prev[1][2])), fabsf(__uint_as_float(prev[1][3]))));
        const float mj2 = fmaxf(fmaxf(fabsf(__uint_as_float(prev[2][0])), fabsf(__uint_as_float(prev[2][1]))),
                                fmaxf(fabsf(__uint_as_float(prev[2][2])), fabsf(__uint_as_float(prev[2][3]))));
        const float mj3 = fmaxf(fmaxf(fabsf(__uint_as_float(prev[3][0])), fabsf(__uint_as_float(prev[3][1]))),
                                fmaxf(fabsf(__uint_as_float(prev[3][2])), fabsf(__uint_as_float(prev[3][3]))));
        const uint32_t warp_d14 = __any_sync(0xffffffffu, fmaxf(fmaxf(mj0, mj1), fmaxf(mj2, mj3)) >= 32768.0f);

        uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
        AFrag aq[2];
        int vv0[4] = {}, uu0[4] = {}, cr0[4];

        const AFrag a_e5 = v70_a_matrix<0>(e5_a);
        auto run_e5 = [&](int jj, uint32_t& p_lo, uint32_t& p_hi) {
            float a[4] = {};
            e5m2_qmma(a_e5, bsingle(e5_b + 256u * unsigned(jj)), a);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_lo) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_hi) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        };

        aq[0] = v70_a_matrix<0>(av_p);
        const BFrag bv0 = bsingle(bv_p);
        run_e5(0, t0, t1);
        adj_mma8(aq[0], bv0, vv0);
        aq[1] = v70_a_matrix<0>(au_p);
        const BFrag bu0 = bsingle(bu_p);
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
            xswz_patch_all_tops8<COUNT_FB>(da_p8, db_p8, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
        }

        const ExpPlanes ap0_h = a2p_load(da_s1);
        const ExpPlanes ap1_h = a2p_load(da_s1 + 128u);
        ExpPlanes bp0_c = a2p_load(db_s1);
        ExpPlanes bp1_c = a2p_load(db_s1 + 16u);
        const uint32_t ta0_h = ap0_h.b[2];
        const uint32_t ta1_h = ap1_h.b[2];

        if constexpr (STEP_MODE != 2) issue_p3_a(ng, nxt_off);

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
            const uint32_t b_p8_j = db_p8 + unsigned(j) * 256u;

            xswz_tri(
                da_p8, b_p8_j, da_dp, dp_b0, dp_b1,
                ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0, warp_d14,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);

            const BFrag bv_n = bsingle(bv_p + 256u * unsigned(j + 1));
            const BFrag bu_n = bsingle(bu_p + 256u * unsigned(j + 1));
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
                const R256Pending tp = xswz_tri_pre<true>(
                    da_p8 + 256u, b_p8_j, da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1, warp_d14,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u,
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, d15_bad);
                tp_j2r1 = R256PendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                xswz_tri(
                    da_p8 + 256u, b_p8_j, da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1, warp_d14,
                    prev[j][2], prev[j][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
            }

            if constexpr (STEP_MODE != 2 && j == 0) issue_p3_b(ng, nxt_off);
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
        const R256Pending tp0 = xswz_tri_pre<true>(
            da_p8, db_p8 + 768u, da_dp, dp_b0, dp_b1,
            ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, t6, warp_d14,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u,
            (uint32_t(vv_c[1]) << 6) + 0x40000000u, d15_bad);
        const R256Pending tp1 = xswz_tri_pre<true>(
            da_p8 + 256u, db_p8 + 768u, da_dp + 32u, dp_b0, dp_b1,
            ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, t7, warp_d14,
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

        prev[2][2] = r256_tri_end_f2i(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
        prev[2][3] = r256_tri_end_f2i(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        prev[3][0] = r256_tri_end_f2i(tp0.lo0, hi_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = r256_tri_end_f2i(tp0.lo1, hi_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = r256_tri_end_f2i(tp1.lo0, hi_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = r256_tri_end_f2i(tp1.lo1, hi_c[3], prev[3][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_g = g_base + g_stride;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_g);
        next_g += g_stride;
    }
    run_step(JTag<2>{}, 127, next_g);
    bar_pin_acc ^= uint32_t(bias4[0] ^ bias4[1] ^ bias4[2] ^ bias4[3]);
    if (__builtin_expect(diag != nullptr, 0) && lane == 0u) {
        diag[0] = static_cast<unsigned long long>(bar_pin_acc);
    }

    uint32_t out_cta, out_tid;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(out_tid) :: "memory");
    const auto out_tc = v100::single_pass_tile(out_cta);
    const unsigned out_wc = (out_tid >> 5) & 1u;
    const uint32_t bad_d15 = __ballot_sync(0xffffffffu, d15_bad != 0u);
    if (__builtin_expect(bad_d15 != 0u, 0)) {
        xswz_repair_d15<4>(prev, pack_a, pack_b32, out_tc.row, out_tc.col * 2u + out_wc,
                           out_tid >> 6, 0u, out_tid & 31u, bad_d15);
    }
    v122_epilogue_tile(prev, out_tc.row, out_tc.col, out_tid & 3u, out_tid & 31u,
                       key, bound, count, hits, digests);
}

// =========================================================================
// ARM 2: ASTRA_64X32_3CTA (64x32, 8 warps = 256 thr, 8 acc/w, 28,416 B SMEM)
//        __launch_bounds__(256, 3) -> <=80 regs, 0 spill, 3 CTAs/SM = 24 warps/SM (+50% occ!)
// =========================================================================
template<bool COUNT_FB>
__global__ void __launch_bounds__(256, 3) xswz_64x32_3cta_scan(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b32,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    const unsigned cta = blockIdx.x;
    if (cta >= 8000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t smem_base = smem_addr(dyn_smem);
    const unsigned row0 = wr * 16u + g;
    const unsigned col0 = wc * 16u + 2u * t; // 0..31 inside 32-col B32 tile

    const uint32_t da0_p8_base = smem_base + XA_P8_OFF + 32u * row0;
    const uint32_t db0_p8_base = smem_base + XB_BASE_OFF + XB_P8_OFF + 32u * col0;
    const uint32_t da0_s1_base = smem_base + XA_S1_OFF + 16u * row0;
    const uint32_t db0_s1_base = smem_base + XB_BASE_OFF + XB_S1_OFF + 16u * col0;
    const uint32_t da0_dp_base = smem_base + XA_DP_OFF + 4u * row0;
    const uint32_t db0_dp_base = smem_base + XB_BASE_OFF + XB_DP_OFF + 4u * col0;

    const unsigned row_a_x = wr * 16u + (lane & 15u);
    const uint32_t qa_x0 = smem_base + 32u * row_a_x + (((lane >> 4) << 4) ^ ((row_a_x & 4u) << 2));
    const unsigned col_b_x = wc * 16u + (lane & 7u);
    const uint32_t qb_x0 = smem_base + XB_BASE_OFF + 32u * col_b_x + ((((lane >> 3) & 1u) << 4) ^ ((col_b_x & 4u) << 2));

    // Pair consecutive CTAs (cta>>1, cta&1) so adjacent waves share exact same L2-resident A tile!
    // Unified contiguous 16B-only cp.async loader (ONLY 4 LDGSTS.E.128, 1 g_ptr/thread, 0 branches!):
    //   warps 0..4 (160 thr): A (592x16B = 3*160 + 112, step=2560B)
    //   warps 5..7 ( 96 thr): B (296x16B = 3*96  +   8, step=1536B)
    const auto tc = v100::single_pass_tile(cta >> 1);
    const unsigned tile_b32 = tc.col * 2u + (cta & 1u);
    const bool is_b = (tx >= 160u);
    const unsigned t_ld = is_b ? (tx - 160u) : tx;
    const uint32_t c_step = is_b ? 1536u : 2560u;
    const size_t g_stride = is_b ? STRIDE_XSWZ_B32 : STRIDE_XSWZ_A;
    const bool has_tail = is_b ? (t_ld < 8u) : (t_ld < 112u);
    const uint8_t* g_base = is_b
        ? (pack_b32 + size_t(tile_b32) * TILE_BYTES_XB32 + 16u * t_ld)
        : (pack_a   + size_t(tc.row)   * TILE_BYTES_XA   + 16u * t_ld);
    const uint32_t s_base = smem_base + (is_b ? XB_BASE_OFF : 0u) + 16u * t_ld;

    auto issue_p3_a = [&](const uint8_t* gp, uint32_t stage_off) {
        const uint32_t s0 = s_base + stage_off;
        cp_async16_ca(s0,          gp);
        cp_async16_ca(s0 + c_step, gp + c_step);
    };
    auto issue_p3_b = [&](const uint8_t* gp, uint32_t stage_off) {
        const uint32_t s0 = s_base + stage_off;
        cp_async16_ca(s0 + 2u * c_step, gp + 2u * c_step);
        if (has_tail) cp_async16_ca(s0 + 3u * c_step, gp + 3u * c_step);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[2][4] = {};
    uint32_t bar_pin_acc = 0u;
    uint32_t d15_bad = 0u;

    int bias4[4];
    asm volatile(
        "{ .reg .u32 z0, z1, z2, z3;\n\t"
        "mov.u32 z0, %%tid.y; mov.u32 z1, %%tid.z; mov.u32 z2, %%ctaid.y; mov.u32 z3, %%ctaid.z;\n\t"
        "add.s32 %0, z0, -65536; add.s32 %1, z1, -65536; add.s32 %2, z2, -65536; add.s32 %3, z3, -65536;\n\t"
        "}"
        : "=r"(bias4[0]), "=r"(bias4[1]), "=r"(bias4[2]), "=r"(bias4[3]));

    issue_p3_a(g_base, 0u);
    issue_p3_b(g_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* ng) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_64X32 : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_64X32;
        (void)nxt_off;

        const uint32_t qa = qa_x0 + cur_off;
        const uint32_t qb = qb_x0 + cur_off;
        const uint32_t av_p = qa + XA_V_OFF;
        const uint32_t au_p = qa + XA_U_OFF;
        const uint32_t bv_p = qb + XB_V_OFF;
        const uint32_t bu_p = qb + XB_U_OFF;
        const uint32_t e5_a = qa + XA_E5_OFF;
        const uint32_t e5_b = qb + XB_E5_OFF;

        const uint32_t da_p8 = da0_p8_base + cur_off;
        const uint32_t db_p8 = db0_p8_base + cur_off;
        const uint32_t da_s1 = da0_s1_base + cur_off;
        const uint32_t db_s1 = db0_s1_base + cur_off;
        const uint32_t da_dp = da0_dp_base + cur_off;
        const uint32_t db_dp = db0_dp_base + cur_off;

        // K32-unified FP32 FMNMX d>=14 warp guard (7 FP32 FMNMX + 1 VOTE!)
        const float m0 = fmaxf(fmaxf(fabsf(__uint_as_float(prev[0][0])), fabsf(__uint_as_float(prev[0][1]))),
                               fmaxf(fabsf(__uint_as_float(prev[0][2])), fabsf(__uint_as_float(prev[0][3]))));
        const float m1 = fmaxf(fmaxf(fabsf(__uint_as_float(prev[1][0])), fabsf(__uint_as_float(prev[1][1]))),
                               fmaxf(fabsf(__uint_as_float(prev[1][2])), fabsf(__uint_as_float(prev[1][3]))));
        const uint32_t warp_d14 = __any_sync(0xffffffffu, fmaxf(m0, m1) >= 32768.0f);

        uint32_t t0, t1, t2, t3;
        const AFrag a_e5 = v70_a_matrix<0>(e5_a);
        {
            float a[4] = {};
            e5m2_qmma(a_e5, bsingle(e5_b), a);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t0) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t1) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        }
        {
            float a[4] = {};
            e5m2_qmma(a_e5, bsingle(e5_b + 256u), a);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t2) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t3) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        }

        const uint32_t m_tops = min_f16x2(min_f16x2(t0, t1), min_f16x2(t2, t3));
        uint32_t any_fb;
        asm("{ .reg .pred f0,f1,f; .reg .b32 th;\n\t"
            "mov.b32 th,0x3c003c00;\n\t"
            "setp.lt.f16x2 f0|f1,%1,th;\n\t"
            "or.pred f,f0,f1;\n\t"
            "vote.sync.any.pred f,f,0xffffffff;\n\t"
            "selp.u32 %0,1,0,f; }"
            : "=r"(any_fb) : "r"(m_tops));
        if (__builtin_expect(any_fb != 0u, 0)) {
            xswz_patch_all_tops4<COUNT_FB>(da_p8, db_p8, fb_count, t0, t1, t2, t3);
        }

        if constexpr (STEP_MODE != 2) issue_p3_a(ng, nxt_off);

        // Sequential j=0 then j=1 keeps live registers strictly <= 80 (ZERO spills at 3 CTAs/SM!)
        const AFrag aq0 = v70_a_matrix<0>(av_p);
        const AFrag aq1 = v70_a_matrix<0>(au_p);

        // --- j = 0 ---
        {
            int vv[4] = {}, uu[4] = {}, cr[4];
            const BFrag bv = bsingle(bv_p);
            const BFrag bu = bsingle(bu_p);
            adj_mma8(aq0, bv, vv);
            adj_mma8(aq1, bu, uu);
            adj_mma8_seed(aq1, bv, cr, bias4);
            adj_mma8(aq0, bu, cr);
            int hi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hi[i] = int32_t((uint32_t(uu[i]) << 8) + uint32_t(cr[i]));

            const ExpPlanes bp0 = a2p_load(db_s1);
            const ExpPlanes bp1 = a2p_load(db_s1 + 16u);
            const uint32_t tb0 = bp0.b[2], tb1 = bp1.b[2];
            {
                const ExpPlanes ap0 = a2p_load(da_s1);
                xswz_tri(da_p8, db_p8, da_dp, db_dp, db_dp + 4u,
                         ap0, bp0, bp1, ap0.b[2], tb0, tb1, t0, warp_d14,
                         prev[0][0], prev[0][1],
                         (uint32_t(vv[0]) << 6) + 0x40000000u, hi[0],
                         (uint32_t(vv[1]) << 6) + 0x40000000u, hi[1], d15_bad);
            }
            if constexpr (STEP_MODE != 2) issue_p3_b(ng, nxt_off);
            {
                const ExpPlanes ap1 = a2p_load(da_s1 + 128u);
                xswz_tri(da_p8 + 256u, db_p8, da_dp + 32u, db_dp, db_dp + 4u,
                         ap1, bp0, bp1, ap1.b[2], tb0, tb1, t1, warp_d14,
                         prev[0][2], prev[0][3],
                         (uint32_t(vv[2]) << 6) + 0x40000000u, hi[2],
                         (uint32_t(vv[3]) << 6) + 0x40000000u, hi[3], d15_bad);
            }
        }

        // --- j = 1 (aq0/aq1 die immediately after 4 IMMA; defer 4 accs behind BAR.SYNC!) ---
        int vv[4] = {}, uu[4] = {}, cr[4];
        {
            const BFrag bv = bsingle(bv_p + 256u);
            const BFrag bu = bsingle(bu_p + 256u);
            adj_mma8(aq0, bv, vv);
            adj_mma8(aq1, bu, uu);
            adj_mma8_seed(aq1, bv, cr, bias4);
            adj_mma8(aq0, bu, cr);
        }
        int hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) hi[i] = int32_t((uint32_t(uu[i]) << 8) + uint32_t(cr[i]));

        R256Pending tp0, tp1;
        {
            const ExpPlanes bp0 = a2p_load(db_s1 + 128u);
            const ExpPlanes bp1 = a2p_load(db_s1 + 144u);
            const uint32_t tb0 = bp0.b[2], tb1 = bp1.b[2];
            {
                const ExpPlanes ap0 = a2p_load(da_s1);
                tp0 = xswz_tri_pre<true>(da_p8, db_p8 + 256u, da_dp, db_dp + 32u, db_dp + 36u,
                                         ap0, bp0, bp1, ap0.b[2], tb0, tb1, t2, warp_d14,
                                         prev[1][0], prev[1][1],
                                         (uint32_t(vv[0]) << 6) + 0x40000000u,
                                         (uint32_t(vv[1]) << 6) + 0x40000000u, d15_bad);
            }
            {
                const ExpPlanes ap1 = a2p_load(da_s1 + 128u);
                tp1 = xswz_tri_pre<true>(da_p8 + 256u, db_p8 + 256u, da_dp + 32u, db_dp + 32u, db_dp + 36u,
                                         ap1, bp0, bp1, ap1.b[2], tb0, tb1, t3, warp_d14,
                                         prev[1][2], prev[1][3],
                                         (uint32_t(vv[2]) << 6) + 0x40000000u,
                                         (uint32_t(vv[3]) << 6) + 0x40000000u, d15_bad);
            }
        }

        if constexpr (STEP_MODE != 2) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint32_t clk_u;
            asm volatile("mov.u32 %0, %%clock;" : "=r"(clk_u) :: "memory");
            bar_pin_acc ^= clk_u;
        }

        prev[1][0] = r256_tri_end_f2i(tp0.lo0, hi[0], prev[1][0], tp0.e0, tp0.sc0);
        prev[1][1] = r256_tri_end_f2i(tp0.lo1, hi[1], prev[1][1], tp0.e1, tp0.sc1);
        prev[1][2] = r256_tri_end_f2i(tp1.lo0, hi[2], prev[1][2], tp1.e0, tp1.sc0);
        prev[1][3] = r256_tri_end_f2i(tp1.lo1, hi[3], prev[1][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_g = g_base + g_stride;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_g);
        next_g += g_stride;
    }
    run_step(JTag<2>{}, 127, next_g);
    bar_pin_acc ^= uint32_t(bias4[0] ^ bias4[1] ^ bias4[2] ^ bias4[3]);
    if (__builtin_expect(diag != nullptr, 0) && lane == 0u) {
        diag[0] = static_cast<unsigned long long>(bar_pin_acc);
    }

    uint32_t out_cta, out_tid;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(out_tid) :: "memory");
    const auto out_tc = v100::single_pass_tile(out_cta >> 1);
    const unsigned out_b32 = out_tc.col * 2u + (out_cta & 1u);
    const unsigned out_wr = out_tid >> 6;
    const unsigned out_wc = (out_tid >> 5) & 1u;
    const unsigned out_lane = out_tid & 31u;
    const uint32_t bad_d15 = __ballot_sync(0xffffffffu, d15_bad != 0u);
    if (__builtin_expect(bad_d15 != 0u, 0)) {
        xswz_repair_d15<2>(prev, pack_a, pack_b32, out_tc.row, out_b32,
                           out_wr, out_wc * 16u, out_lane, bad_d15);
    }

    // Merge wc=1 (j=2..3) into wc=0 via free dyn_smem (once per 128 K32 steps)
    __syncthreads();
    uint32_t* ep = reinterpret_cast<uint32_t*>(dyn_smem);
    if (out_wc == 1u) {
        const unsigned base = (out_wr * 32u + out_lane) * 8u;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) ep[base + unsigned(j * 4 + q)] = prev[j][q];
        }
    }
    __syncthreads();
    if (out_wc == 0u) {
        uint32_t full_prev[4][4];
        const unsigned base = (out_wr * 32u + out_lane) * 8u;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                full_prev[j][q]     = prev[j][q];
                full_prev[j + 2][q] = ep[base + unsigned(j * 4 + q)];
            }
        }
        v122_epilogue_tile_rc(full_prev, int(out_tc.row) * 4 + int(out_wr), int(out_b32),
                              out_lane & 3u, out_lane, key, bound, count, hits, digests);
    }
}

// =========================================================================
// ARM 3: ASTRA_64X32_W32 (64x32, 16 warps = 512 thr, 4 acc/w, 28,416 B SMEM)
//        __launch_bounds__(512, 2) -> <=64 regs, 0 spill, 2 CTAs/SM = 32 warps/SM (2x occ!)
//        45.6 KB L1 cache, ~4.0 KiB loop, only 2 cp.async/thread!
// =========================================================================
template<bool COUNT_FB>
__global__ void __launch_bounds__(512, 2) xswz_64x32_w32_scan(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b32,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    const unsigned cta = blockIdx.x;
    if (cta >= 8000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 2, wc = warp & 3u; // 4x4 warp grid (wr in 0..3, wc in 0..3)
    const unsigned g = lane >> 2, t = lane & 3u;

    const uint32_t smem_base = smem_addr(dyn_smem);
    const unsigned row0 = wr * 16u + g;
    const unsigned col0 = wc * 8u + 2u * t;

    const uint32_t da0_p8_base = smem_base + XA_P8_OFF + 32u * row0;
    const uint32_t db0_p8_base = smem_base + XB_BASE_OFF + XB_P8_OFF + 32u * col0;
    const uint32_t da0_s1_base = smem_base + XA_S1_OFF + 16u * row0;
    const uint32_t db0_s1_base = smem_base + XB_BASE_OFF + XB_S1_OFF + 16u * col0;
    const uint32_t da0_dp_base = smem_base + XA_DP_OFF + 4u * row0;
    const uint32_t db0_dp_base = smem_base + XB_BASE_OFF + XB_DP_OFF + 4u * col0;

    const unsigned row_a_x = wr * 16u + (lane & 15u);
    const uint32_t qa_x0 = smem_base + 32u * row_a_x + (((lane >> 4) << 4) ^ ((row_a_x & 4u) << 2));
    const unsigned col_b_x = wc * 8u + (lane & 7u);
    const uint32_t qb_x0 = smem_base + XB_BASE_OFF + 32u * col_b_x + ((((lane >> 3) & 1u) << 4) ^ ((col_b_x & 4u) << 2));

    // Unified contiguous 16B-only cp.async loader (ONLY 2 LDGSTS.E.128, 1 g_ptr/thread, 0 branches!):
    //   warps  0.. 9 (320 thr): A (592x16B = 1*320 + 272, step=5120B)
    //   warps 10..15 (192 thr): B (296x16B = 1*192 + 104, step=3072B)
    const auto tc = v100::single_pass_tile(cta >> 1);
    const unsigned tile_b32 = tc.col * 2u + (cta & 1u);
    const bool is_b = (tx >= 320u);
    const unsigned t_ld = is_b ? (tx - 320u) : tx;
    const uint32_t c_step = is_b ? 3072u : 5120u;
    const size_t g_stride = is_b ? STRIDE_XSWZ_B32 : STRIDE_XSWZ_A;
    const bool has_tail = is_b ? (t_ld < 104u) : (t_ld < 272u);
    const uint8_t* g_base = is_b
        ? (pack_b32 + size_t(tile_b32) * TILE_BYTES_XB32 + 16u * t_ld)
        : (pack_a   + size_t(tc.row)   * TILE_BYTES_XA   + 16u * t_ld);
    const uint32_t s_base = smem_base + (is_b ? XB_BASE_OFF : 0u) + 16u * t_ld;

    auto issue_stage = [&](const uint8_t* gp, uint32_t stage_off) {
        const uint32_t s0 = s_base + stage_off;
        cp_async16_ca(s0, gp);
        if (has_tail) cp_async16_ca(s0 + c_step, gp + c_step);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[1][4] = {};
    uint32_t bar_pin_acc = 0u;
    uint32_t d15_bad = 0u;

    int bias4[4];
    asm volatile(
        "{ .reg .u32 z0, z1, z2, z3;\n\t"
        "mov.u32 z0, %%tid.y; mov.u32 z1, %%tid.z; mov.u32 z2, %%ctaid.y; mov.u32 z3, %%ctaid.z;\n\t"
        "add.s32 %0, z0, -65536; add.s32 %1, z1, -65536; add.s32 %2, z2, -65536; add.s32 %3, z3, -65536;\n\t"
        "}"
        : "=r"(bias4[0]), "=r"(bias4[1]), "=r"(bias4[2]), "=r"(bias4[3]));

    issue_stage(g_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* ng) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES_64X32 : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES_64X32;
        (void)nxt_off;

        const uint32_t qa = qa_x0 + cur_off;
        const uint32_t qb = qb_x0 + cur_off;
        const uint32_t da_p8 = da0_p8_base + cur_off;
        const uint32_t db_p8 = db0_p8_base + cur_off;
        const uint32_t da_s1 = da0_s1_base + cur_off;
        const uint32_t db_s1 = db0_s1_base + cur_off;
        const uint32_t da_dp = da0_dp_base + cur_off;
        const uint32_t db_dp = db0_dp_base + cur_off;

        // Only 3 FP32 FMNMX + 1 VOTE for d>=14!
        const float mp = fmaxf(fmaxf(fabsf(__uint_as_float(prev[0][0])), fabsf(__uint_as_float(prev[0][1]))),
                               fmaxf(fabsf(__uint_as_float(prev[0][2])), fabsf(__uint_as_float(prev[0][3]))));
        const uint32_t warp_d14 = __any_sync(0xffffffffu, mp >= 32768.0f);

        uint32_t t0, t1;
        {
            float a[4] = {};
            const AFrag a_e5 = v70_a_matrix<0>(qa + XA_E5_OFF);
            e5m2_qmma(a_e5, bsingle(qb + XB_E5_OFF), a);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t0) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t1) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        }

        const uint32_t m_tops = min_f16x2(t0, t1);
        uint32_t any_fb;
        asm("{ .reg .pred f0,f1,f; .reg .b32 th;\n\t"
            "mov.b32 th,0x3c003c00;\n\t"
            "setp.lt.f16x2 f0|f1,%1,th;\n\t"
            "or.pred f,f0,f1;\n\t"
            "vote.sync.any.pred f,f,0xffffffff;\n\t"
            "selp.u32 %0,1,0,f; }"
            : "=r"(any_fb) : "r"(m_tops));
        if (__builtin_expect(any_fb != 0u, 0)) {
            xswz_patch_all_tops2<COUNT_FB>(da_p8, db_p8, fb_count, t0, t1);
        }

        // Issue next stage prefetch early (only 2 cp.async/thread!)
        if constexpr (STEP_MODE != 2) issue_stage(ng, nxt_off);

        int vv[4] = {}, uu[4] = {}, cr[4];
        {
            const AFrag aq0 = v70_a_matrix<0>(qa + XA_V_OFF);
            const BFrag bv  = bsingle(qb + XB_V_OFF);
            adj_mma8(aq0, bv, vv);
            const AFrag aq1 = v70_a_matrix<0>(qa + XA_U_OFF);
            const BFrag bu  = bsingle(qb + XB_U_OFF);
            adj_mma8(aq1, bu, uu);
            adj_mma8_seed(aq1, bv, cr, bias4);
            adj_mma8(aq0, bu, cr);
        }
        int hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) hi[i] = int32_t((uint32_t(uu[i]) << 8) + uint32_t(cr[i]));

        R256Pending tp1;
        {
            const ExpPlanes bp0 = a2p_load(db_s1);
            const ExpPlanes bp1 = a2p_load(db_s1 + 16u);
            const uint32_t tb0 = bp0.b[2], tb1 = bp1.b[2];
            {
                const ExpPlanes ap0 = a2p_load(da_s1);
                xswz_tri(da_p8, db_p8, da_dp, db_dp, db_dp + 4u,
                         ap0, bp0, bp1, ap0.b[2], tb0, tb1, t0, warp_d14,
                         prev[0][0], prev[0][1],
                         (uint32_t(vv[0]) << 6) + 0x40000000u, hi[0],
                         (uint32_t(vv[1]) << 6) + 0x40000000u, hi[1], d15_bad);
            }
            {
                const ExpPlanes ap1 = a2p_load(da_s1 + 128u);
                tp1 = xswz_tri_pre<true>(da_p8 + 256u, db_p8, da_dp + 32u, db_dp, db_dp + 4u,
                                         ap1, bp0, bp1, ap1.b[2], tb0, tb1, t1, warp_d14,
                                         prev[0][2], prev[0][3],
                                         (uint32_t(vv[2]) << 6) + 0x40000000u,
                                         (uint32_t(vv[3]) << 6) + 0x40000000u, d15_bad);
            }
        }

        if constexpr (STEP_MODE != 2) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint32_t clk_u;
            asm volatile("mov.u32 %0, %%clock;" : "=r"(clk_u) :: "memory");
            bar_pin_acc ^= clk_u;
        }

        prev[0][2] = r256_tri_end_f2i(tp1.lo0, hi[2], prev[0][2], tp1.e0, tp1.sc0);
        prev[0][3] = r256_tri_end_f2i(tp1.lo1, hi[3], prev[0][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_g = g_base + g_stride;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_g);
        next_g += g_stride;
    }
    run_step(JTag<2>{}, 127, next_g);
    bar_pin_acc ^= uint32_t(bias4[0] ^ bias4[1] ^ bias4[2] ^ bias4[3]);
    if (__builtin_expect(diag != nullptr, 0) && lane == 0u) {
        diag[0] = static_cast<unsigned long long>(bar_pin_acc);
    }

    uint32_t out_cta, out_tid;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(out_cta) :: "memory");
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(out_tid) :: "memory");
    const auto out_tc = v100::single_pass_tile(out_cta >> 1);
    const unsigned out_b32 = out_tc.col * 2u + (out_cta & 1u);
    const unsigned out_warp = out_tid >> 5;
    const unsigned out_wr = out_warp >> 2;
    const unsigned out_wc = out_warp & 3u;
    const unsigned out_lane = out_tid & 31u;
    const uint32_t bad_d15 = __ballot_sync(0xffffffffu, d15_bad != 0u);
    if (__builtin_expect(bad_d15 != 0u, 0)) {
        xswz_repair_d15<1>(prev, pack_a, pack_b32, out_tc.row, out_b32,
                           out_wr, out_wc * 8u, out_lane, bad_d15);
    }

    // Merge wc=1,2,3 into wc=0 via free dyn_smem (6,144 B << 28,416 B, once per 128 K32 steps)
    __syncthreads();
    uint32_t* ep = reinterpret_cast<uint32_t*>(dyn_smem);
    if (out_wc != 0u) {
        const unsigned base = ((out_wr * 3u + (out_wc - 1u)) * 32u + out_lane) * 4u;
#pragma unroll
        for (int q = 0; q < 4; ++q) ep[base + unsigned(q)] = prev[0][q];
    }
    __syncthreads();
    if (out_wc == 0u) {
        uint32_t full_prev[4][4];
#pragma unroll
        for (int q = 0; q < 4; ++q) full_prev[0][q] = prev[0][q];
#pragma unroll
        for (unsigned c = 1u; c < 4u; ++c) {
            const unsigned base = ((out_wr * 3u + (c - 1u)) * 32u + out_lane) * 4u;
#pragma unroll
            for (int q = 0; q < 4; ++q) full_prev[c][q] = ep[base + unsigned(q)];
        }
        v122_epilogue_tile_rc(full_prev, int(out_tc.row) * 4 + int(out_wr), int(out_b32),
                              out_lane & 3u, out_lane, key, bound, count, hits, digests);
    }
}

// =========================================================================
// Shared Zero-Padding XOR-Swizzled Packers (serves ALL 3 new structural arms!)
//   - xswz_pack_a<1600>:    25 tiles x 64 rows x 9,472 B/panel
//   - xswz_pack_b32<10240>: 320 tiles x 32 cols x 4,736 B/panel (exact 194 MiB!)
// =========================================================================
template<int ROWS, int TILE_R>
__global__ void __maxnreg__(36) xswz_pack(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed) {
    static_assert((ROWS == 1600 && TILE_R == 64) || (ROWS == 10240 && TILE_R == 32));
    constexpr bool IS_A = (ROWS == 1600);
    constexpr size_t STRIDE = IS_A ? STRIDE_XSWZ_A : STRIDE_XSWZ_B32;
    constexpr uint32_t PLANE_B = IS_A ? 2048u : 1024u;
    constexpr uint32_t S1_OFF  = IS_A ? XA_S1_OFF : XB_S1_OFF;
    constexpr uint32_t DP_OFF  = IS_A ? XA_DP_OFF : XB_DP_OFF;

    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned row_global = chunk >> 7;
    const unsigned tile_idx   = row_global / unsigned(TILE_R);
    const unsigned local      = row_global % unsigned(TILE_R);
    const unsigned k_idx      = chunk & 127u;

    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    uint32_t wv = 0u, wu = 0u, we5 = 0u, p8_word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u;
        encode_r256(x, v, u);
        const uint8_t e5 = v100::encode_e5m2_anchor(x, IS_A);
        const uint8_t exp = (x >> 3) & 0xfu;
        const uint8_t p8 = exp ? uint8_t(((exp - 1u) << 4) | 8u | (x & 7u)) : uint8_t(x & 7u);
        wv      |= uint32_t(uint8_t(v)) << (8 * i);
        wu      |= uint32_t(uint8_t(u)) << (8 * i);
        we5     |= uint32_t(e5)         << (8 * i);
        p8_word |= uint32_t(p8)         << (8 * i);
    }

    const unsigned start = 4u * part;
    const unsigned sw = start ^ ((local & 4u) << 2);
    uint8_t* const line = packed + size_t(tile_idx) * (128u * STRIDE) + size_t(k_idx) * STRIDE;
    const unsigned xoff = 32u * local + sw;
    *reinterpret_cast<uint32_t*>(line +               xoff) = wv;
    *reinterpret_cast<uint32_t*>(line +     PLANE_B + xoff) = wu;
    *reinterpret_cast<uint32_t*>(line + 2u * PLANE_B + xoff) = we5;
    *reinterpret_cast<uint32_t*>(line + 3u * PLANE_B + 32u * local + start) = p8_word;

    const uint32_t val = v74::packed_valuation(word);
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
        uint32_t N, cross, Dp;
        n9_planes(a, b, c, d, N, cross, Dp);
        *reinterpret_cast<uint4*>(line + S1_OFF + 16u * local) = make_uint4(N, cross, tiny, signs);
        *reinterpret_cast<uint32_t*>(line + DP_OFF + 4u * local) = Dp;
    }
}
