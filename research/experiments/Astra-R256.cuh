// SPDX-License-Identifier: ISC
// Included inside namespace v122::r256 after N9/D14 definitions in ada_v122_kernels.cuh.
// Compact 2-limb Radix-256 layouts (NO W matrix!):
//   Classic R256 (NOP8_MODE=0):
//     STRIDE_R256      = 9,472 B  (4096 v/u + 4096 e5/p8 + 1024 S1 + 256 Dp)   [-17.8% vs N9FR]
//     STAGE_BYTES_R256 = 19,200 B -> SMEM_R256 = 38,400 B (2 CTAs/SM, 51.2 KB L1)
//   Split-Cold-P8 R256_NOP8 (NOP8_MODE=1):
//     STRIDE_NOP8      = 7,424 B  (4096 v/u + 2048 e5-XOR + 1024 S1 + 256 Dp)  [-21.6% vs R256, -35.6% vs N9FR]
//     STAGE_BYTES_NOP8 = 14,976 B -> SMEM_NOP8 = 29,952 B (2 CTAs/SM <= 64 KB -> 68.1 KB L1 carveout!)
//     Cold p8 (2,048 B/step) stored contiguously per tile after the 128 hot panels (zero ABI/buffer change)
//     and loaded via __ldg ONLY on cold d14_onehot_u replay / 0.0001% E5M2 fallback.
#pragma once

constexpr size_t   STRIDE_R256      = 9472u;
constexpr uint32_t STAGE_BYTES_R256 = 19200u;
constexpr size_t   SMEM_R256        = 38400u;
constexpr uint32_t AUX_OFF_R256     = 8320u;
constexpr uint32_t S1_OFF_R256      = 16640u;
constexpr uint32_t DP_OFF_R256      = 18688u;

constexpr size_t   STRIDE_NOP8      = 7424u;
constexpr uint32_t STAGE_BYTES_NOP8 = 14976u;
constexpr size_t   SMEM_NOP8        = 29952u;
constexpr uint32_t E5_OFF_NOP8      = 8320u;
constexpr uint32_t S1_OFF_NOP8      = 12416u;
constexpr uint32_t DP_OFF_NOP8      = 14464u;

__device__ __forceinline__ void encode_r256(uint8_t x, int8_t& out_v, int8_t& out_u) {
    const int exp = (x >> 3) & 15;
    const int sh = (exp > 1 ? exp : 1) - 1;
    const int m = (x & 7) + (exp ? 8 : 0);
    const int sign = (x & 128) ? -1 : 1;
    const int mag = m << sh;
    const bool tiny = (mag & 7) != 0;
    const int y = tiny ? 0 : sign * (mag >> 3);
    const int u = (y + 128) >> 8;
    const int v = y - u * 256;
    out_u = static_cast<int8_t>(u);
    out_v = static_cast<int8_t>(v);
}

// Non-destructive IMMA: D = A*B + C with early-clobber "=&r" so ptxas NEVER aliases D onto C (bias4).
__device__ __forceinline__ void adj_mma8_seed(
    const AFrag& a, const BFrag& b, int (&d)[4], const int (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=&r"(d[0]), "=&r"(d[1]), "=&r"(d[2]), "=&r"(d[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(b.v[0]), "r"(b.v[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// Exact Bias-Cancelled Mod-2^32 ShiftSplit (0 IMAD.WIDE, 0 SHF.R.S32.HI, 0 64-bit pairs):
//   lo_u = (vv << 6) + 2^30 + peel_clip + replay_z  (strictly positive in [0x20000000, 0x60000000])
//   hi_b = (uu << 8) + (uv + vu - 2^16)
//   For 0 <= d <= 14 (100.00% of Pearl): ((hi<<14) + lo) >> d == (hi_b << (14-d)) + (lo_u >>_u d) (mod 2^32)
__device__ __forceinline__ int32_t r256_shift_combine(
    uint32_t lo_u, int32_t hi_b, uint32_t e, int32_t neg_j) {
    int32_t s32;
    asm("{\n\t"
        ".reg .u32 sh, hi_sh, lo_sh, sum;\n\t"
        "sub.u32 sh, 14, %3;\n\t"
        "shf.l.wrap.b32 hi_sh, 0, %2, sh;\n\t"
        "shf.r.wrap.b32 lo_sh, %1, 0, %3;\n\t"
        "add.u32 sum, hi_sh, lo_sh;\n\t"
        "sub.s32 %0, sum, %4;\n\t"
        "}"
        : "=r"(s32)
        : "r"(lo_u), "r"(hi_b), "r"(e), "r"(neg_j));
    return s32;
}

// Reference LEA64 helper kept for GPU PTX probe verification.
__device__ __forceinline__ int32_t r256_lea64_combine(
    uint32_t lo_u, int32_t hi_pos_s, uint32_t e, int32_t neg_j) {
    const uint32_t hi_pos = uint32_t(hi_pos_s);
    int32_t s32;
    asm("{\n\t"
        ".reg .u32 hlo, hhi, slo, shi, sh;\n\t"
        "shl.b32 hlo, %2, 14;\n\t"
        "shr.u32 hhi, %2, 18;\n\t"
        "add.cc.u32 slo, hlo, %1;\n\t"
        "addc.u32 shi, hhi, 0xfffffe00;\n\t"
        "shf.r.wrap.b32 sh, slo, shi, %3;\n\t"
        "sub.s32 %0, sh, %4;\n\t"
        "}"
        : "=r"(s32)
        : "r"(lo_u), "r"(hi_pos), "r"(e), "r"(neg_j));
    return s32;
}

__device__ __forceinline__ uint32_t r256_tri_end_i32(
    uint32_t lo_u, int32_t hi_b, int32_t neg_j, uint32_t e, uint32_t sc) {
    const int32_t s32 = r256_shift_combine(lo_u, hi_b, e, neg_j);
    float f;
    asm("cvt.rz.f32.s32 %0, %1;" : "=f"(f) : "r"(s32));
    return __float_as_uint(f * __uint_as_float(sc));
}

// Deferred F2I + ShiftSplit tri_end (non-volatile asm keeps BAR.SYNC.DEFER_BLOCKING early).
__device__ __forceinline__ uint32_t r256_tri_end_f2i(
    uint32_t lo_u, int32_t hi_b, uint32_t p_old, uint32_t e, uint32_t sc) {
    int32_t neg_j;
    asm("cvt.rzi.s32.f32 %0, %1;"
        : "=r"(neg_j) : "f"(__uint_as_float(p_old - sc - 0x40800000u)));
    const int32_t s32 = r256_shift_combine(lo_u, hi_b, e, neg_j);
    float f;
    asm("cvt.rz.f32.s32 %0, %1;" : "=f"(f) : "r"(s32));
    return __float_as_uint(f * __uint_as_float(sc));
}

// SMEM one-hot replay (28 insts/iter) for classic R256 (NOP8_MODE==0).
__device__ __forceinline__ void d14_onehot_u(
    uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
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
            "selp.b32 clip,%15,%14,choose;\n\t"
            "bfind.u32 idx,%4;\n\t"
            "bmsk.clamp.b32 bit,idx,1;\n\t"
            "add.u32 aptr,%5,32;\n\t"
            "add.u32 bptr,%6,32;\n\t"
            "add.u32 aptr,aptr,%7;\n\t"
            "add.u32 bptr,bptr,%8;\n\t"
            "@choose add.u32 bptr,bptr,1040;\n\t"
            "add.u32 aptr,aptr,idx; ld.shared.u8 xa,[aptr];\n\t"
            "add.u32 bptr,bptr,idx; ld.shared.u8 xb,[bptr];\n\t"
            "@choose xor.b32 %1,%1,bit;\n\t"
            "@!choose xor.b32 %0,%0,bit;\n\t"
            "shr.u32 ea,xa,4;\n\t"
            "shr.u32 eb,xb,4;\n\t"
            "add.u32 sh,ea,eb;\n\t"
            "and.b32 ma,xa,15;\n\t"
            "and.b32 mb,xb,15;\n\t"
            "mul.lo.u32 p,ma,mb;\n\t"
            "shl.b32 p,p,sh;\n\t"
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
            "or.b32 %4,%0,%1;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1), "+r"(u)
            : "r"(da), "r"(db), "r"(oa), "r"(ob),
              "r"(ta), "r"(tb0), "r"(tb1),
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1)
            : "memory");
    } while (u != 0u);
}

// L1/L2 read-only cached one-hot replay (cold __ldg p8) for R256_NOP8 (NOP8_MODE==1).
__device__ __forceinline__ void d14_onehot_u_gmem(
    const uint8_t* p8_a, const uint8_t* p8_b, uint32_t oa, uint32_t ob,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t sx0, uint32_t sx1,
    uint32_t clip0, uint32_t clip1,
    uint32_t& m0, uint32_t& m1, uint32_t& lo0, uint32_t& lo1) {
    uint32_t u = m0 | m1;
    do {
        asm volatile(
            "{\n\t"
            ".reg .pred choose,tiny,neg;\n\t"
            ".reg .u32 clip,idx,bit,aoff,boff,xa,xb,ea,eb,ma,mb,sh,p,z,tm,sb;\n\t"
            ".reg .u64 aptr,bptr,i64,b64;\n\t"
            "setp.gt.u32 choose,%1,%0;\n\t"
            "selp.b32 clip,%15,%14,choose;\n\t"
            "bfind.u32 idx,%4;\n\t"
            "bmsk.clamp.b32 bit,idx,1;\n\t"
            "add.u32 aoff,idx,%7;\n\t"
            "add.u32 boff,idx,%8;\n\t"
            "@choose add.u32 boff,boff,32;\n\t"
            "cvt.u64.u32 i64,aoff;\n\t"
            "cvt.u64.u32 b64,boff;\n\t"
            "add.u64 aptr,%5,i64;\n\t"
            "add.u64 bptr,%6,b64;\n\t"
            "ld.global.nc.u8 xa,[aptr];\n\t"
            "ld.global.nc.u8 xb,[bptr];\n\t"
            "@choose xor.b32 %1,%1,bit;\n\t"
            "@!choose xor.b32 %0,%0,bit;\n\t"
            "shr.u32 ea,xa,4;\n\t"
            "shr.u32 eb,xb,4;\n\t"
            "add.u32 sh,ea,eb;\n\t"
            "and.b32 ma,xa,15;\n\t"
            "and.b32 mb,xb,15;\n\t"
            "mul.lo.u32 p,ma,mb;\n\t"
            "shl.b32 p,p,sh;\n\t"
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
            "or.b32 %4,%0,%1;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1), "+r"(u)
            : "l"(p8_a), "l"(p8_b), "r"(oa), "r"(ob),
              "r"(ta), "r"(tb0), "r"(tb1),
              "r"(sx0), "r"(sx1),
              "r"(clip0), "r"(clip1)
            : "memory");
    } while (u != 0u);
}

// Cold E5M2 saturation fallback reading linear p8 via __ldg (0.0001% on Pearl).
template<bool COUNT_FB>
__device__ __forceinline__ uint32_t pack8_fallback_d_gmem(
    const uint8_t* a_ptr, const uint8_t* b_ptr, uint32_t* fb_count) {
    if constexpr (COUNT_FB) {
        if (fb_count) atomicAdd(fb_count, 1u);
    }
    int best_d = 0;
#pragma unroll 1
    for (unsigned k = 0u; k < 32u; ++k) {
        const uint32_t xa = __ldg(a_ptr + k);
        const uint32_t xb = __ldg(b_ptr + k);
        const int d = int(xa >> 4) + int(xb >> 4) - 19;
        if (d > best_d) best_d = d;
    }
    return uint32_t(best_d);
}

template<bool COUNT_FB>
__device__ __forceinline__ void patch_all_e5m2_tops_once_gmem(
    const uint8_t* p8_a, const uint8_t* p8_b, uint32_t* fb_count,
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
                    const uint8_t* a_base = p8_a + ((slot & 1) ? 256u : 0u);
                    const uint8_t* b_base = p8_b + unsigned(slot >> 1) * 256u + (c ? 32u : 0u);
                    const uint32_t d_raw = pack8_fallback_d_gmem<COUNT_FB>(a_base, b_base, fb_count);
                    const uint32_t patched = 0x2800u + (d_raw << 10);
                    if (c) new_hi = patched; else new_lo = patched;
                }
            }
            t = new_lo | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t;
    }
}

// N9F mask with 1-bit d>=15 sticky flag inside existing 3.04% cold d>=14 branch (0 hot insts).
template<bool TRACK_D15>
__device__ __forceinline__ void pending_pair_n9_r256(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& mask0, uint32_t& mask1, uint32_t& d15_bad) {
    if constexpr (TRACK_D15) {
        asm("{\n\t"
            ".reg .b32 mag, cut, m0, m1, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t"
            ".reg .pred c0, c1, d0, d1, pd, pd_any, e0, e1, e_any;\n\t"
            "abs.f16x2 mag, %3;\n\t"
            "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
            "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
            "or.pred pd, d0, d1;\n\t"
            "vote.sync.any.pred pd_any, pd, 0xffffffff;\n\t"
            "and.b32 m0, %4, %6;\n\t"
            "and.b32 m1, %4, %8;\n\t"
            "@!c0 bra R256N_S0;\n\t"
            "lop3.b32 m0, %5, %7, m0, 0xea;\n\t"
            "R256N_S0:\n\t"
            "@!c1 bra R256N_S1;\n\t"
            "lop3.b32 m1, %5, %9, m1, 0xea;\n\t"
            "R256N_S1:\n\t"
            "@!pd_any bra R256N_DONE;\n\t"
            "ld.shared.u32 adp, [%10];\n\t"
            "ld.shared.u32 bdp0, [%11];\n\t"
            "ld.shared.u32 bdp1, [%12];\n\t"
            "mov.b32 cut, 0x47804780; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
            "or.pred e_any, e0, e1;\n\t"
            "@e_any or.b32 %2, %2, 1;\n\t"
            "and.b32 t0, adp, bdp0;\n\t"
            "and.b32 t1, adp, bdp1;\n\t"
            "lop3.b32 r0, %4, %6, t0, 0xe8;\n\t"
            "@d0 mov.b32 m0, r0;\n\t"
            "lop3.b32 r1, %4, %8, t1, 0xe8;\n\t"
            "@d1 mov.b32 m1, r1;\n\t"
            "R256N_DONE:\n\t"
            "mov.b32 %0, m0; mov.b32 %1, m1;\n\t"
            "}"
            : "=r"(mask0), "=r"(mask1), "+r"(d15_bad)
            : "r"(pair), "r"(a.b[0]), "r"(a.b[1]), "r"(b0.b[0]), "r"(b0.b[1]),
              "r"(b1.b[0]), "r"(b1.b[1]), "r"(da_dp), "r"(db_dp0), "r"(db_dp1)
            : "memory");
    } else {
        (void)d15_bad;
        asm("{\n\t"
            ".reg .b32 mag, cut, m0, m1, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t"
            ".reg .pred c0, c1, d0, d1, pd, pd_any;\n\t"
            "abs.f16x2 mag, %2;\n\t"
            "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
            "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
            "or.pred pd, d0, d1;\n\t"
            "vote.sync.any.pred pd_any, pd, 0xffffffff;\n\t"
            "and.b32 m0, %3, %5;\n\t"
            "and.b32 m1, %3, %7;\n\t"
            "@!c0 bra R256L_S0;\n\t"
            "lop3.b32 m0, %4, %6, m0, 0xea;\n\t"
            "R256L_S0:\n\t"
            "@!c1 bra R256L_S1;\n\t"
            "lop3.b32 m1, %4, %8, m1, 0xea;\n\t"
            "R256L_S1:\n\t"
            "@!pd_any bra R256L_DONE;\n\t"
            "ld.shared.u32 adp, [%9];\n\t"
            "ld.shared.u32 bdp0, [%10];\n\t"
            "ld.shared.u32 bdp1, [%11];\n\t"
            "and.b32 t0, adp, bdp0;\n\t"
            "and.b32 t1, adp, bdp1;\n\t"
            "lop3.b32 r0, %3, %5, t0, 0xe8;\n\t"
            "@d0 mov.b32 m0, r0;\n\t"
            "lop3.b32 r1, %3, %7, t1, 0xe8;\n\t"
            "@d1 mov.b32 m1, r1;\n\t"
            "R256L_DONE:\n\t"
            "mov.b32 %0, m0; mov.b32 %1, m1;\n\t"
            "}"
            : "=r"(mask0), "=r"(mask1)
            : "r"(pair), "r"(a.b[0]), "r"(a.b[1]), "r"(b0.b[0]), "r"(b0.b[1]),
              "r"(b1.b[0]), "r"(b1.b[1]), "r"(da_dp), "r"(db_dp0), "r"(db_dp1)
            : "memory");
    }
}

// Post-loop exact in-warp P8 scalar recompute for lanes that hit d>=15 (0.000% on Pearl; stress-exact).
template<bool NOP8>
__device__ __forceinline__ uint32_t r256_operand(
    const uint8_t* tile_base, unsigned k, unsigned row, unsigned lane) {
    if constexpr (NOP8) {
        const unsigned p = tile_base[128u * STRIDE_NOP8 + k * 2048u + 32u * row + lane];
        const unsigned sign = *reinterpret_cast<const uint32_t*>(
            tile_base + k * STRIDE_NOP8 + 6144u + 16u * row + 12u);
        return p | (((sign >> lane) & 1u) << 8);
    } else {
        const uint8_t* panel = tile_base + k * STRIDE_R256;
        const unsigned tr = (row >> 2) | ((row & 3u) << 4);
        const unsigned p = panel[4096u + 64u * tr + 32u + lane];
        const unsigned sign = *reinterpret_cast<const uint32_t*>(panel + 8192u + 16u * row + 12u);
        return p | (((sign >> lane) & 1u) << 8);
    }
}

__device__ __forceinline__ uint32_t r256_exact_step(uint32_t a, uint32_t b, uint32_t state) {
    constexpr unsigned all = 0xffffffffu;
    const unsigned m = (a & 15u) * (b & 15u);
    const int ep = int((a >> 4) & 15u) + int((b >> 4) & 15u) - 12;
    const int ec = int((state >> 23) & 255u) - 127;
    const int top = __reduce_max_sync(all, m ? ep : -139);
    const int anchor = max(top, state ? ec : -139);
    const unsigned v = (m << 19) >> min(31, max(0, anchor - ep));
    const bool minus = ((a ^ b) & 256u) != 0u;
    const unsigned plus = __reduce_add_sync(all, minus ? 0u : v);
    const unsigned sub  = __reduce_add_sync(all, minus ? v : 0u);
    const unsigned carry = state ? (((state & 0x7fffffu) | 0x800000u) << 2) >> min(31, anchor - ec) : 0u;
    const int64_t sum = int64_t(plus) - int64_t(sub) + ((state >> 31) ? -int64_t(carry) : int64_t(carry));
    return sum ? __float_as_uint(__ll2float_rz(sum) * __uint_as_float(uint32_t(anchor + 102) << 23)) : 0u;
}

template<bool NOP8>
__device__ __forceinline__ void r256_repair_d15(
    uint32_t (&prev)[4][4],
    const uint8_t* a, const uint8_t* b,
    unsigned tile_a, unsigned tile_b,
    unsigned wr, unsigned wc, unsigned lane, uint32_t bad) {
    a += size_t(tile_a) * 128u * STRIDE_R256;
    b += size_t(tile_b) * 128u * STRIDE_R256;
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
                const uint32_t a0 = r256_operand<NOP8>(a, k, row, lane);
                const uint32_t a1 = r256_operand<NOP8>(a, k, row + 8u, lane);
                const uint32_t b0 = r256_operand<NOP8>(b, k, col, lane);
                const uint32_t b1 = r256_operand<NOP8>(b, k, col + 1u, lane);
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

struct R256Pending {
    uint32_t lo0, lo1;
    int32_t pre0, pre1;
    uint32_t e0, e1, sc0, sc1;
};

struct R256PendingLite {
    uint32_t lo0, lo1;
    uint32_t e0, e1, sc0, sc1;
};

template<int NOP8_MODE, bool DEFER_F2I>
__device__ __forceinline__ R256Pending r256_tri_pre(
    bool early_hi,
    uint32_t da_p8, uint32_t db_p8,
    const uint8_t* p8_a, const uint8_t* p8_b,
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
        if constexpr (NOP8_MODE == 1) {
            d14_onehot_u_gmem(p8_a, p8_b, oa, ob, ta_cold, tb0, tb1, sx0, sx1,
                              clip0, clip1, r0, r1, lo0, lo1);
        } else {
            (void)p8_a; (void)p8_b;
            d14_onehot_u(da_p8, db_p8, oa, ob, ta_cold, tb0, tb1, sx0, sx1,
                         clip0, clip1, r0, r1, lo0, lo1);
        }
    }

    return R256Pending{lo0, lo1, pre0, pre1, e0, e1, sc0, sc1};
}

template<int NOP8_MODE>
__device__ __forceinline__ void r256_tri(
    bool early_hi,
    uint32_t da_p8, uint32_t db_p8,
    const uint8_t* p8_a, const uint8_t* p8_b,
    uint32_t oa, uint32_t ob,
    uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t ta, uint32_t tb0, uint32_t tb1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    uint32_t lo0, int32_t hi0, uint32_t lo1, int32_t hi1,
    uint32_t& d15_bad) {
    const R256Pending tp = r256_tri_pre<NOP8_MODE, false>(
        early_hi, da_p8, db_p8, p8_a, p8_b, oa, ob, da_dp, db_dp0, db_dp1,
        ap, bp0, bp1, ta, tb0, tb1, tops, p0, p1, lo0, hi0, lo1, hi1, d15_bad);
    p0 = r256_tri_end_i32(tp.lo0, hi0, tp.pre0, tp.e0, tp.sc0);
    p1 = r256_tri_end_i32(tp.lo1, hi1, tp.pre1, tp.e1, tp.sc1);
}

// =========================================================================
// Astra-R256 v3 2-CTA DB Scan Kernel (16 IMMA + 4 QMMA, 0 IMAD.WIDE)
//  - <0, 1>: R256_EB6      (9,472 B panel, 38,400 B SMEM, EB6 BAR_AFT=58 — 9.03 T champ!)
//  - <0, 0>: R256_EB4      (9,472 B panel, 38,400 B SMEM, EB4 BAR_AFT~42)
//  - <1, 1>: R256_NOP8_EB6 (7,424 B panel, 29,952 B SMEM -> 68 KB L1, 4 LDGSTS, cold __ldg p8, EB6)
//  - <1, 0>: R256_NOP8_EB4 (7,424 B panel, 29,952 B SMEM -> 68 KB L1, 4 LDGSTS, cold __ldg p8, EB4)
// =========================================================================
template<int NOP8_MODE, int EB_MODE, bool COUNT_FB>
__global__ void __launch_bounds__(256, 2) r256_scan_db2cta(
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
    constexpr bool NOP8 = (NOP8_MODE == 1);
    constexpr size_t   PANEL_STRIDE = NOP8 ? STRIDE_NOP8      : STRIDE_R256;
    constexpr uint32_t STAGE_BYTES  = NOP8 ? STAGE_BYTES_NOP8 : STAGE_BYTES_R256;
    constexpr uint32_t S1_OFF       = NOP8 ? S1_OFF_NOP8      : S1_OFF_R256;
    constexpr uint32_t DP_OFF       = NOP8 ? DP_OFF_NOP8      : DP_OFF_R256;
    constexpr uint32_t OA_R1        = NOP8 ? 256u : 128u;
    constexpr uint32_t OB_J_STEP    = NOP8 ? 256u : 128u;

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
    const uint32_t da0_s1_base = smem_base + S1_OFF + 16u * row0;
    const uint32_t db0_s1_base = smem_base + S1_OFF + 1024u + 16u * col0;
    const uint32_t da0_dp_base = smem_base + DP_OFF + 4u * row0;
    const uint32_t db0_dp_base = smem_base + DP_OFF + 256u + 4u * col0;

    const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
    const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);

    const unsigned row_a_e5 = wr * 16u + (lane & 15u);
    const unsigned qa_e5 = 32u * row_a_e5 + (((lane >> 4) << 4) ^ ((row_a_e5 & 4u) << 2));
    const unsigned col_b_e5 = wc * 32u + (lane & 7u);
    const unsigned qb_e5 = 32u * col_b_e5 + ((((lane >> 3) & 1u) << 4) ^ ((col_b_e5 & 4u) << 2));

    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = v100::single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
    const bool load_s1 = !(kline & 1024u);
    const unsigned r_dp = tx & 63u;
    const unsigned s1_dst = S1_OFF + side * 1024u + kline;
    const unsigned dp_dst = DP_OFF + side * 256u + 4u * r_dp;
    const unsigned s1_src_off = NOP8 ? 6144u : 8192u;
    const unsigned dp_src_off = s1_src_off - 12u * r_dp;
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE_R256) + kline;

    const uint8_t* p8_a_cur = pack_a + size_t(tc.row) * (128u * STRIDE_R256) + 128u * STRIDE_NOP8 + 32u * row0;
    const uint8_t* p8_b_cur = pack_b + size_t(tc.col) * (128u * STRIDE_R256) + 128u * STRIDE_NOP8 + 32u * col0;

    auto issue_stage_all = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t enc_b = smem_base + stage_off;
        const uint32_t de = enc_b + xy;
        cp_async16_ca(de, base);
        cp_async16_ca(de + 2080u, base + 2048u);
        if constexpr (NOP8) {
            cp_async16_ca(enc_b + E5_OFF_NOP8 + side * 2048u + kline, base + 4096u);
        } else {
            const uint32_t dt = enc_b + AUX_OFF_R256 + xy;
            cp_async16_ca(dt, base + 4096u);
            cp_async16_ca(dt + 2080u, base + 6144u);
        }
        if (load_s1) {
            cp_async16_ca(enc_b + s1_dst, base + s1_src_off);
        } else {
            cp_async4_ca(enc_b + dp_dst, base + dp_src_off);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto issue_p3_a = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t de = smem_base + stage_off + xy;
        cp_async16_ca(de, base);
        cp_async16_ca(de + 2080u, base + 2048u);
    };
    auto issue_p3_b = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t enc_b = smem_base + stage_off;
        if constexpr (NOP8) {
            cp_async16_ca(enc_b + E5_OFF_NOP8 + side * 2048u + kline, base + 4096u);
        } else {
            const uint32_t dt = enc_b + AUX_OFF_R256 + xy;
            cp_async16_ca(dt, base + 4096u);
            cp_async16_ca(dt + 2080u, base + 6144u);
        }
        if (load_s1) {
            cp_async16_ca(enc_b + s1_dst, base + s1_src_off);
        } else {
            cp_async4_ca(enc_b + dp_dst, base + dp_src_off);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t prev[4][4] = {};
    uint32_t bar_pin_acc = 0u;
    uint32_t d15_bad = 0u;

    // Opaque distinct prologue constant quad {-65536,...} using 4 zero 1D-launch special regs:
    // blocks both constant-folding and CSE so IMMA reuses one 4-aligned quad (0 hot IMAD.MOV)!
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

    // Prime stage 0 before K32 loop
    issue_stage_all(panel_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto run_step = [&](auto step_mode_tag, int s, const uint8_t* nbase,
                        const uint8_t* cur_p8_a, const uint8_t* cur_p8_b) {
        constexpr int STEP_MODE = decltype(step_mode_tag)::value;
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES;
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

        const uint32_t aux_a = NOP8 ? (enc_b + E5_OFF_NOP8 + qa_e5) : (enc_b + AUX_OFF_R256 + qa);
        const uint32_t aux_b_ptr = NOP8 ? (enc_b + E5_OFF_NOP8 + 2048u + qb_e5) : (enc_b + AUX_OFF_R256 + 4160u + qb);
        constexpr uint32_t E5_B_STEP = NOP8 ? 256u : 128u;

        const AFrag a_e5 = v70_a_matrix<0>(aux_a);
        auto run_e5 = [&](int jj, uint32_t& p_lo, uint32_t& p_hi) {
            float a[4] = {};
            e5m2_qmma(a_e5, bsingle(aux_b_ptr + E5_B_STEP * unsigned(jj)), a);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_lo) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p_hi) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        };

        // Load only 2 A-fragments (v, u) + 2 B-fragments (v, u) for j=0, interleaved with 4 E5M2 QMMAs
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
            if constexpr (NOP8) {
                patch_all_e5m2_tops_once_gmem<COUNT_FB>(
                    cur_p8_a, cur_p8_b, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
            } else {
                patch_all_e5m2_tops_once<COUNT_FB>(
                    da_p8, db_p8, fb_count, t0, t1, t2, t3, t4, t5, t6, t7);
            }
        }

        const ExpPlanes ap0_h = a2p_load(da_s1);
        const ExpPlanes ap1_h = a2p_load(da_s1 + 128u);
        ExpPlanes bp0_c = a2p_load(db_s1);
        ExpPlanes bp1_c = a2p_load(db_s1 + 16u);
        const uint32_t ta0_h = ap0_h.b[2];
        const uint32_t ta1_h = ap1_h.b[2];

        if constexpr (STEP_MODE != 2) {
            issue_p3_a(nbase, nxt_off);
        }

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

            r256_tri<NOP8_MODE>(
                false, da_p8, db_p8, cur_p8_a, cur_p8_b, 0u, unsigned(j) * OB_J_STEP,
                da_dp, dp_b0, dp_b1,
                ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, pair0,
                prev[j][0], prev[j][1],
                (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
                (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);

            // Compute next j+1 4-IMMA slice (reusing aq[0..1] and only 2 LDSM.x2!)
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

            if constexpr (EB_MODE >= 1 && j == 2) {
                const R256Pending tp = r256_tri_pre<NOP8_MODE, true>(
                    false, da_p8, db_p8, cur_p8_a, cur_p8_b, OA_R1, 2u * OB_J_STEP,
                    da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[2][2], prev[2][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
                tp_j2r1 = R256PendingLite{tp.lo0, tp.lo1, tp.e0, tp.e1, tp.sc0, tp.sc1};
                hi_j2r1_0 = hi_c[2];
                hi_j2r1_1 = hi_c[3];
            } else {
                r256_tri<NOP8_MODE>(
                    j == 0, da_p8, db_p8, cur_p8_a, cur_p8_b, OA_R1, unsigned(j) * OB_J_STEP,
                    da_dp + 32u, dp_b0, dp_b1,
                    ap1_h, bp0_c, bp1_c, ta1_h, tb0, tb1, pair1,
                    prev[j][2], prev[j][3],
                    (uint32_t(vv_c[2]) << 6) + 0x40000000u, hi_c[2],
                    (uint32_t(vv_c[3]) << 6) + 0x40000000u, hi_c[3], d15_bad);
            }

            if constexpr (STEP_MODE != 2 && j == 0) {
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

        // j=3 pre + BAR.SYNC.DEFER_BLOCKING + deferred ShiftSplit F2I tri_end (4 or 6 accs)
        const uint32_t tb0 = bp0_c.b[2];
        const uint32_t tb1 = bp1_c.b[2];
        const uint32_t dp_b0 = db_dp + 96u;
        const uint32_t dp_b1 = dp_b0 + 4u;
        const R256Pending tp0 = r256_tri_pre<NOP8_MODE, true>(
            false, da_p8, db_p8, cur_p8_a, cur_p8_b, 0u, 3u * OB_J_STEP,
            da_dp, dp_b0, dp_b1,
            ap0_h, bp0_c, bp1_c, ta0_h, tb0, tb1, t6,
            prev[3][0], prev[3][1],
            (uint32_t(vv_c[0]) << 6) + 0x40000000u, hi_c[0],
            (uint32_t(vv_c[1]) << 6) + 0x40000000u, hi_c[1], d15_bad);
        const R256Pending tp1 = r256_tri_pre<NOP8_MODE, true>(
            false, da_p8, db_p8, cur_p8_a, cur_p8_b, OA_R1, 3u * OB_J_STEP,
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

        if constexpr (EB_MODE >= 1) {
            prev[2][2] = r256_tri_end_f2i(tp_j2r1.lo0, hi_j2r1_0, prev[2][2], tp_j2r1.e0, tp_j2r1.sc0);
            prev[2][3] = r256_tri_end_f2i(tp_j2r1.lo1, hi_j2r1_1, prev[2][3], tp_j2r1.e1, tp_j2r1.sc1);
        }
        prev[3][0] = r256_tri_end_f2i(tp0.lo0, hi_c[0], prev[3][0], tp0.e0, tp0.sc0);
        prev[3][1] = r256_tri_end_f2i(tp0.lo1, hi_c[1], prev[3][1], tp0.e1, tp0.sc1);
        prev[3][2] = r256_tri_end_f2i(tp1.lo0, hi_c[2], prev[3][2], tp1.e0, tp1.sc0);
        prev[3][3] = r256_tri_end_f2i(tp1.lo1, hi_c[3], prev[3][3], tp1.e1, tp1.sc1);
    };

    const uint8_t* next_ptr = panel_base + PANEL_STRIDE;
#pragma unroll 1
    for (int s = 0; s < 127; ++s) {
        run_step(JTag<1>{}, s, next_ptr, p8_a_cur, p8_b_cur);
        next_ptr += PANEL_STRIDE;
        if constexpr (NOP8) {
            p8_a_cur += 2048u;
            p8_b_cur += 2048u;
        }
    }
    run_step(JTag<2>{}, 127, next_ptr, p8_a_cur, p8_b_cur);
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
        r256_repair_d15<NOP8>(prev, pack_a, pack_b, out_tc.row, out_tc.col,
                              out_tid >> 6, (out_tid >> 5) & 1u, out_tid & 31u, bad_d15);
    }
    v122_epilogue_tile(prev, out_tc.row, out_tc.col, out_tid & 3u, out_tid & 31u,
                       key, bound, count, hits, digests);
}

// =========================================================================
// Astra-R256 Compact Packer (NOP8=false: 9,472 B/panel; NOP8=true: 7,424 B hot + 2,048 B cold p8)
// =========================================================================
template<int ROWS, bool NOP8 = false>
__global__ void __maxnreg__(36) r256_pack(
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
    uint32_t wv = 0u, wu = 0u, we5 = 0u, p8_word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u;
        encode_r256(x, v, u);
        const uint8_t e5 = v100::encode_e5m2_anchor(x, IS_A);
        const uint8_t exp = (x >> 3) & 0xfu;
        const uint8_t p8 = exp ? uint8_t(((exp - 1u) << 4) | 8u | (x & 7u)) : uint8_t(x & 7u);
        wv |= uint32_t(uint8_t(v)) << (8 * i);
        wu |= uint32_t(uint8_t(u)) << (8 * i);
        we5 |= uint32_t(e5) << (8 * i);
        p8_word |= uint32_t(p8) << (8 * i);
    }
    const unsigned start = 4u * part;
    const unsigned tr = (local >> 2) | ((local & 3u) << 4);
    uint8_t* const tile_base = packed + size_t(tile_idx) * (128u * STRIDE_R256);
    uint8_t* const line = tile_base + size_t(k_idx) * (NOP8 ? STRIDE_NOP8 : STRIDE_R256);
    *reinterpret_cast<uint32_t*>(line + 64u * tr + start) = wv;
    *reinterpret_cast<uint32_t*>(line + 64u * tr + 32u + start) = wu;
    if constexpr (NOP8) {
        // XOR-swizzled 32 B/row e5 (0 bank conflicts for LDSM.x4/x2, 0 SMEM padding!)
        *reinterpret_cast<uint32_t*>(line + 4096u + 32u * local + (start ^ ((local & 4u) << 2))) = we5;
        // Linear 32 B/row cold p8 packed contiguously after tile's 128 hot panels
        *reinterpret_cast<uint32_t*>(tile_base + 128u * STRIDE_NOP8 + size_t(k_idx) * 2048u + 32u * local + start) = p8_word;
    } else {
        *reinterpret_cast<uint32_t*>(line + 4096u + 64u * tr + start) = we5;
        *reinterpret_cast<uint32_t*>(line + 4096u + 64u * tr + 32u + start) = p8_word;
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
        uint32_t N, cross, Dp;
        n9_planes(a, b, c, d, N, cross, Dp);
        constexpr uint32_t S1_GLOB = NOP8 ? 6144u : 8192u;
        constexpr uint32_t DP_GLOB = NOP8 ? 7168u : 9216u;
        *reinterpret_cast<uint4*>(line + S1_GLOB + 16u * local) = make_uint4(N, cross, tiny, signs);
        *reinterpret_cast<uint32_t*>(line + DP_GLOB + 4u * local) = Dp;
    }
}
