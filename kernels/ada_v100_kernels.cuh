// SPDX-License-Identifier: ISC
// V100: Native SM89 E5M2 QMMA spacing-8 anchor (P1), optional SWAR W=U-V (P1-WF),
// Zero-HMMA pure-integer carry-dominated bitmask anchor (P2), Tagless (u,v) replay,
// 2-stage 3-CTA cp.async double buffering, and Single-Pass-25R + Branchless-S1 (P3).
// Register-tight zero-spill design (<=80 regs, 0 stack/spill, 3 CTAs/SM on Ada SM89).
#pragma once
#include <cstdint>
#include "ada_v70_matrix.h"
#include "ada_v74_valuation.h"

#if defined(__CUDACC__)
#define V100_HD __host__ __device__ __forceinline__
#else
#define V100_HD inline
#endif

namespace v100 {

constexpr int M_PROD = 1600;
constexpr int N_PROD = 10240;
constexpr int K_PROD = 4096;
constexpr int NG = K_PROD / 32; // 128
constexpr int NR_PANELS = M_PROD / 64; // 25
constexpr int NC_PANELS = N_PROD / 64; // 160
constexpr int BLOCKS = NR_PANELS * NC_PANELS; // 4000
constexpr int TILES = (M_PROD / 16) * (N_PROD / 32); // 32000

// Per-side packed panel strides (excluding separate L1-cached S1 sidecar = 1024 B/side):
constexpr size_t S1_STRIDE = 1024u;     // 64 rows * 16 B (N, D', Y, S)
constexpr size_t P1_STRIDE = 8192u;     // V(2048) + U(2048) + W(2048) + E5M2(2048)
constexpr size_t P1WF_STRIDE = 6144u;   // V(2048) + U(2048) + E5M2(2048)
constexpr size_t P2_STRIDE = 7168u;     // V(2048) + U(2048) + W(2048) + ETop(1024)

enum Arm : int {
    ARM_319 = 0,
    ARM_P1 = 1,        // E5M2-Tagless-DB + folded_tile (isolates P1)
    ARM_P1_P3 = 2,     // P1 + Single-Pass-25R + Branchless-S1
    ARM_P1_WF_P3 = 3,  // P1 + W-Free SWAR + Single-Pass-25R + Branchless-S1
    ARM_P2_P3 = 4      // Zero-HMMA Bitmask-Anchor + Tagless-DB + P3
};

struct TileCoord { unsigned row, col; };

// Original 319 folded_tile (13 forward + 12 backward)
V100_HD TileCoord folded_tile(unsigned id) {
    if (id < 13u * 160u) {
        const unsigned c = id / 13u;
        return {id - 13u * c, c};
    }
    const unsigned rev = 3999u - id, c = rev / 12u;
    return {24u - (rev - 12u * c), c};
}

// P3 Single-Pass-25R L2 schedule: all 25 A panels fit in 48 MiB L2 (22-28 MiB);
// scan all 25 A rows per B column so B is read from DRAM once per job.
V100_HD TileCoord single_pass_tile(unsigned id) {
    const unsigned c = id / 25u;
    const unsigned r = id - 25u * c;
    return {(c & 1u) ? (24u - r) : r, c};
}

// Exact E4M3 decode to radix-240 Karatsuba (v, u, w)
V100_HD void encode_r240(uint8_t x, bool is_a, int8_t& out_v, int8_t& out_u, int8_t& out_w) {
    const int exp = (x >> 3) & 15;
    const int sh = (exp > 1 ? exp : 1) - 1;
    const int m = (x & 7) + (exp ? 8 : 0);
    const int sign = (x & 128) ? -1 : 1;
    const int mag = m << sh;
    const bool tiny = (mag & 7) != 0;
    const int y = tiny ? 0 : sign * (mag >> 3);
    const int u = int((unsigned(tiny ? 0 : (mag >> 3)) + 120u) / 240u) * sign;
    const int v = y - 240 * u;
    const int w = is_a ? (u - v) : (v - u);
    out_v = int8_t(v);
    out_u = int8_t(u);
    out_w = int8_t(w);
}

// Asymmetric normal-only E5M2 spacing-8 anchor encoding:
// A: e in {12,13,14,15} -> E5M2 biased {3,11,19,27} = 2^{-12,-4,+4,+12} (0x0c,0x2c,0x4c,0x6c)
// B: e in {12,13,14,15} -> E5M2 biased {4,12,20,28} = 2^{-11,-3,+5,+13} (0x10,0x30,0x50,0x70)
// e <= 11 or zero -> 0x00.
V100_HD uint8_t encode_e5m2_anchor(uint8_t x, bool is_a) {
    if ((x & 127u) == 0u) return 0u;
    const unsigned e = (x >> 3) & 15u;
    if (e < 12u) return 0u;
    const unsigned biased = (is_a ? 3u : 4u) + 8u * (e - 12u);
    return uint8_t(biased << 2);
}

// Exact 5-op SWAR 4-way bytewise (a - b) mod 256, zero cross-byte borrow.
V100_HD uint32_t swar_sub4(uint32_t a, uint32_t b) {
    const uint32_t d = (a | 0x80808080u) - (b & 0x7f7f7f7fu);
#ifdef __CUDA_ARCH__
    uint32_t m;
    asm("lop3.b32 %0, %1, %2, %3, 0x82;" : "=r"(m) : "r"(a), "r"(b), "r"(0x80808080u));
    return d ^ m;
#else
    return d ^ ((~(a ^ b)) & 0x80808080u);
#endif
}

V100_HD uint32_t e4m3_mag(uint8_t x) {
    const uint32_t e = (x >> 3) & 15u;
    const uint32_t m = (x & 7u) + (e ? 8u : 0u);
    return m << (e ? (e - 1u) : 0u);
}

V100_HD int e4m3_eff_exp(uint8_t x) {
    if ((x & 127u) == 0u) return -100;
    const int e = int((x >> 3) & 15u);
    return e ? e : 1;
}

V100_HD int scalar_pmax_32(const uint8_t* ar, const uint8_t* br) {
    int pmax = -139;
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int i = 0; i < 32; ++i) {
#ifdef __CUDA_ARCH__
        const uint8_t xa = __ldg(ar + i);
        const uint8_t xb = __ldg(br + i);
#else
        const uint8_t xa = ar[i];
        const uint8_t xb = br[i];
#endif
        if ((xa & 127u) && (xb & 127u)) {
            const int ea = ((xa >> 3) & 15) ? int((xa >> 3) & 15) : 1;
            const int eb = ((xb >> 3) & 15) ? int((xb >> 3) & 15) : 1;
            const int pe = ea + eb - 14;
            if (pe > pmax) pmax = pe;
        }
    }
    return pmax;
}

V100_HD uint32_t zanchor_e_for_cell(uint32_t p_u32,
    uint32_t a15, uint32_t a14, uint32_t a13, uint32_t a12,
    uint32_t b15, uint32_t b14, uint32_t b13, uint32_t b12,
    const uint8_t* raw_a, const uint8_t* raw_b, uint32_t* fb_counter) {
    const uint32_t abs_p = p_u32 & 0x7fffffffu;
    const int carry_exp = abs_p ? (int(abs_p >> 23) - 121) : -139;
    const int ea_max = a15 ? 15 : (a14 ? 14 : (a13 ? 13 : (a12 ? 12 : 11)));
    const int eb_max = b15 ? 15 : (b14 ? 14 : (b13 ? 13 : (b12 ? 12 : 11)));
    const int ub = ea_max + eb_max - 14;
    int anchor = carry_exp;
    if (carry_exp < ub) {
        int pmax = -139;
        if (a15 & b15) pmax = 16;
        else if ((a15 & b14) | (a14 & b15)) pmax = 15;
        else if ((a15 & b13) | (a14 & b14) | (a13 & b15)) pmax = 14;
        else if ((a15 & b12) | (a14 & b13) | (a13 & b14) | (a12 & b15)) pmax = 13;
        else if ((a14 & b12) | (a13 & b13) | (a12 & b14)) pmax = 12;
        else if ((a13 & b12) | (a12 & b13)) pmax = 11;
        else if (a12 & b12) pmax = 10;
        if (pmax > anchor) anchor = pmax;
        const int max_missed = (ea_max > eb_max ? ea_max : eb_max) - 3;
        if (anchor < max_missed) {
            if (fb_counter) {
#ifdef __CUDA_ARCH__
                atomicAdd(fb_counter, 1u);
#else
                ++(*fb_counter);
#endif
            }
            const int sp = scalar_pmax_32(raw_a, raw_b);
            if (sp > anchor) anchor = sp;
        }
    }
    const int d = anchor > 7 ? (anchor - 7) : 0;
    return uint32_t(128 + d);
}

#if defined(__CUDACC__) && defined(ADA_V100_DEFINE_KERNELS)

// =========================================================================
// SM89 Device Helpers (zero-spill, all forceinline, no ABI stack frames!)
// =========================================================================

__device__ __forceinline__ void cp_async16(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

__device__ __forceinline__ void e5m2_qmma(const AFrag& a, const BFrag& b, float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}

__device__ __forceinline__ BFrag bsingle(uint32_t addr) {
    BFrag b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.v[0]), "=r"(b.v[1]) : "r"(addr) : "memory");
    return b;
}

template<bool BRANCHLESS>
__device__ __forceinline__ void classify_s1_pair(
    const uint4& a, const uint4& b0, const uint4& b1,
    uint32_t pair, uint32_t& mask0, uint32_t& mask1) {
    if constexpr (BRANCHLESS) {
        uint32_t m0, m1, hi;
        asm(
            "{\n\t"
            ".reg .b32 mag, cut;\n\t"
            ".reg .pred c0,c1,d0,d1,e0,e1;\n\t"
            "abs.f16x2 mag,%3;\n\t"
            "mov.b32 cut,0x47004700; setp.ge.f16x2 d0|d1,mag,cut;\n\t"
            "and.b32 %0,%5,%8;\n\t"
            "and.b32 %1,%5,%11;\n\t"
            "@!d0 lop3.b32 %0,%6,%9,%0,0x80;\n\t"
            "@!d1 lop3.b32 %1,%6,%12,%1,0x80;\n\t"
            "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
            "@!c0 mov.b32 %0,0;\n\t"
            "@!c1 mov.b32 %1,0;\n\t"
            "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
            "selp.u32 %2,1,0,e0;\n\t"
            "@e1 or.b32 %2,%2,2;\n\t"
            "}"
            : "=r"(m0), "=r"(m1), "=r"(hi)
            : "r"(pair),
              "r"(a.x), "r"(a.y), "r"(a.z),
              "r"(b0.x), "r"(b0.y), "r"(b0.z),
              "r"(b1.x), "r"(b1.y), "r"(b1.z));
        if (__any_sync(0xffffffffu, hi != 0u)) {
            uint32_t r0, r1;
            if (hi & 1u) asm("lop3.b32 %0,%1,%2,%3,0xfe;" : "=r"(r0) : "r"(a.x), "r"(b0.x), "r"(m0));
            else         asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(r0) : "r"(a.x), "r"(b0.x), "r"(m0));
            if (hi & 2u) asm("lop3.b32 %0,%1,%2,%3,0xfe;" : "=r"(r1) : "r"(a.x), "r"(b1.x), "r"(m1));
            else         asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(r1) : "r"(a.x), "r"(b1.x), "r"(m1));
            mask0 = r0; mask1 = r1;
        } else {
            asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(mask0) : "r"(a.x), "r"(b0.x), "r"(m0));
            asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(mask1) : "r"(a.x), "r"(b1.x), "r"(m1));
        }
    } else {
        asm volatile(
            "{\n\t"
            ".reg .b32 mag, cut, m0, m1;\n\t"
            ".reg .pred c0,c1,d0,d1,e0,e1;\n\t"
            "abs.f16x2 mag,%2;\n\t"
            "mov.b32 cut,0x47004700; setp.ge.f16x2 d0|d1,mag,cut;\n\t"
            "and.b32 m0,%4,%7;\n\t"
            "and.b32 m1,%4,%10;\n\t"
            "@d0 bra V100D0;\n\t"
            "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
            "V100D0: @d1 bra V100D1;\n\t"
            "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
            "V100D1: \n\t"
            "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
            "@!c0 mov.b32 m0,0;\n\t"
            "@!c1 mov.b32 m1,0;\n\t"
            "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
            "@e0 bra V100H0;\n\t"
            "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
            "bra V100N0;\n\t"
            "V100H0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
            "V100N0: @e1 bra V100H1;\n\t"
            "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
            "bra V100N1;\n\t"
            "V100H1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
            "V100N1: \n\t"
            "mov.b32 %0,m0;\n\t"
            "mov.b32 %1,m1;\n\t"
            "}"
            : "=r"(mask0), "=r"(mask1)
            : "r"(pair),
              "r"(a.x), "r"(a.y), "r"(a.z),
              "r"(b0.x), "r"(b0.y), "r"(b0.z),
              "r"(b1.x), "r"(b1.y), "r"(b1.z));
    }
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

__device__ __forceinline__ uint32_t tri_end(int32_t low, int32_t high, int32_t neg_j, uint32_t clip) {
    int32_t nrc;
    asm volatile("mad.lo.s32 %0,%1,-256,-256;" : "=r"(nrc) : "r"(int32_t(clip)));
    const long long q = 3932160ll * high + 256ll * low + (long long)neg_j * nrc;
    const int32_t u = int32_t(q >> 32);
    const uint32_t v = uint32_t(q) & uint32_t(nrc);
    return __float_as_uint(__fmaf_rz(__uint2float_rn(v), 0x1p-32f, __int2float_rn(u)));
}

// Inline cold helpers (zero ABI stack frame!): reconstruct row_g/col_g from tile_rc + threadIdx.x!
__device__ __forceinline__ int32_t tiny_replay_term(
    const uint8_t* raw_a, const uint8_t* raw_b,
    unsigned tile_row, unsigned tile_col,
    unsigned s, unsigned q_off, unsigned j_strip, bool choose, unsigned idx, uint32_t clip) {
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned row_g = tile_row * 64u + (warp >> 1) * 16u + (lane >> 2) + q_off;
    const unsigned col_g = tile_col * 64u + (warp & 1u) * 32u + j_strip * 8u + 2u * (lane & 3u) + unsigned(choose);
    const uint8_t xa = __ldg(raw_a + size_t(row_g) * size_t(K_PROD) + size_t(s) * 32u + idx);
    const uint8_t xb = __ldg(raw_b + size_t(col_g) * size_t(K_PROD) + size_t(s) * 32u + idx);
    const uint32_t p = e4m3_mag(xa) * e4m3_mag(xb);
    const uint32_t cz = p & ~clip;
    return ((xa ^ xb) & 128u) ? -int32_t(cz) : int32_t(cz);
}

__device__ __forceinline__ uint32_t fallback_e_for_cell(
    const uint8_t* raw_a, const uint8_t* raw_b,
    unsigned tile_row, unsigned tile_col,
    unsigned s, unsigned q_off, unsigned j_strip, unsigned col_off,
    uint32_t p_u32, uint32_t* fb_count) {
    if (fb_count) atomicAdd(fb_count, 1u);
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned row_g = tile_row * 64u + (warp >> 1) * 16u + (lane >> 2) + q_off;
    const unsigned col_g = tile_col * 64u + (warp & 1u) * 32u + j_strip * 8u + 2u * (lane & 3u) + col_off;
    const uint8_t* ra = raw_a + size_t(row_g) * size_t(K_PROD) + size_t(s) * 32u;
    const uint8_t* rb = raw_b + size_t(col_g) * size_t(K_PROD) + size_t(s) * 32u;
    const uint32_t ap = p_u32 & 0x7fffffffu;
    const int ce = ap ? (int(ap >> 23) - 121) : -139;
    const int sp = scalar_pmax_32(ra, rb);
    const int anc = sp > ce ? sp : ce;
    return uint32_t(128 + (anc > 7 ? anc - 7 : 0));
}

// Tagless (u,v) replay loop (compact register footprint)
__device__ __forceinline__ void tagless_replay_loop(
    uint32_t m0, uint32_t m1, uint32_t tiny0, uint32_t tiny1,
    uint32_t clip0, uint32_t clip1,
    uint32_t smem_va, uint32_t smem_vb, uint32_t swz_a, uint32_t swz_b,
    const uint8_t* raw_a, const uint8_t* raw_b,
    unsigned tile_row, unsigned tile_col,
    unsigned s, unsigned q_off, unsigned j_strip,
    int32_t& lo0, int32_t& lo1) {
    while (m0 | m1) {
        const bool choose = (m1 > m0);
        const uint32_t both = m0 | m1;
        uint32_t idx;
        asm("bfind.u32 %0, %1;" : "=r"(idx) : "r"(both));
        const uint32_t bit = 1u << idx;
        if (choose) m1 &= ~bit; else m0 &= ~bit;
        const uint32_t clip = choose ? clip1 : clip0;
        const uint32_t tmask = choose ? tiny1 : tiny0;
        int32_t z;
        if (__builtin_expect((tmask & bit) != 0u, 0)) {
            z = tiny_replay_term(raw_a, raw_b, tile_row, tile_col, s, q_off, j_strip, choose, idx, clip);
        } else {
            const uint32_t pa = smem_va + (idx ^ swz_a);
            const uint32_t pb = smem_vb + (choose ? 32u : 0u) + (idx ^ swz_b);
            int32_t va, ua, vb, ub;
            asm("ld.shared.s8 %0, [%1];" : "=r"(va) : "r"(pa));
            asm("ld.shared.s8 %0, [%1+4096];" : "=r"(ua) : "r"(pa));
            asm("ld.shared.s8 %0, [%1];" : "=r"(vb) : "r"(pb));
            asm("ld.shared.s8 %0, [%1+4096];" : "=r"(ub) : "r"(pb));
            const int32_t ya = 240 * ua + va;
            const int32_t yb = 240 * ub + vb;
            const int32_t prod = ya * yb;
            const uint32_t abs_p = uint32_t(prod < 0 ? -prod : prod) << 6;
            const uint32_t rem = abs_p & clip;
            z = (prod < 0) ? int32_t(rem) : -int32_t(rem);
        }
        if (choose) lo1 += z; else lo0 += z;
    }
}

// =========================================================================
// V100 Packers (<= 36 regs, 0 local/spill, 0 smem)
// =========================================================================

template<int ROWS, int MODE>
__global__ void __maxnreg__(36) v100_pack(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed,
    uint4* __restrict__ s1_out) {
    static_assert(ROWS == M_PROD || ROWS == N_PROD);
    constexpr bool IS_A = (ROWS == M_PROD);
    constexpr size_t STRIDE = (MODE == 1) ? P1_STRIDE : (MODE == 2 ? P1WF_STRIDE : P2_STRIDE);

    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned s = chunk & 127u;
    const unsigned row_global = chunk >> 7;
    const unsigned panel = row_global >> 6;
    const unsigned local = row_global & 63u;

    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    uint32_t wv = 0, wu = 0, ww = 0, we5 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t cv, cu, cw;
        encode_r240(x, IS_A, cv, cu, cw);
        wv |= uint32_t(uint8_t(cv)) << (8 * i);
        wu |= uint32_t(uint8_t(cu)) << (8 * i);
        if constexpr (MODE != 2) ww |= uint32_t(uint8_t(cw)) << (8 * i);
        if constexpr (MODE != 3) we5 |= uint32_t(encode_e5m2_anchor(x, IS_A)) << (8 * i);
    }

    uint8_t* line = packed + (size_t(panel) * 128u + s) * STRIDE;
    const unsigned sw_byte = 4u * unsigned(v70::stored_word(int(local), int(part)));
    const unsigned off = local * 32u + sw_byte;
    *reinterpret_cast<uint32_t*>(line + off) = wv;
    *reinterpret_cast<uint32_t*>(line + 2048u + off) = wu;
    if constexpr (MODE == 1) {
        *reinterpret_cast<uint32_t*>(line + 4096u + off) = ww;
        *reinterpret_cast<uint32_t*>(line + 6144u + off) = we5;
    } else if constexpr (MODE == 2) {
        *reinterpret_cast<uint32_t*>(line + 4096u + off) = we5;
    } else {
        *reinterpret_cast<uint32_t*>(line + 4096u + off) = ww;
        uint32_t m15 = 0, m14 = 0, m13 = 0, m12 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t x = uint8_t(word >> (8 * i));
            if (x & 127u) {
                const unsigned e = (x >> 3) & 15u;
                const uint32_t b = 1u << (4u * part + unsigned(i));
                if (e == 15u) m15 |= b;
                else if (e == 14u) m14 |= b;
                else if (e == 13u) m13 |= b;
                else if (e == 12u) m12 |= b;
            }
        }
        auto red8 = [](uint32_t v) {
            v |= __shfl_xor_sync(0xffffffffu, v, 4, 8);
            v |= __shfl_xor_sync(0xffffffffu, v, 2, 8);
            v |= __shfl_xor_sync(0xffffffffu, v, 1, 8);
            return v;
        };
        m15 = red8(m15); m14 = red8(m14); m13 = red8(m13); m12 = red8(m12);
        if (!part) {
            *reinterpret_cast<uint4*>(line + 6144u + 16u * local) = make_uint4(m15, m14, m13, m12);
        }
    }

    const uint32_t val = v74::packed_valuation(word);
    uint32_t pl[4];
#pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        uint32_t bits = v74::local_plane(val, p, part);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 4, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 2, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 1, 8);
        pl[p] = bits;
    }
    uint32_t signs = v74::local_plane(word, 7u, part);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 4, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 2, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 1, 8);
    if (!part) {
        const uint32_t a = pl[0], b = pl[1], c = pl[2], d = pl[3];
        const uint32_t tiny = (a | b) & ~(c | d);
        const uint32_t cross = (c ^ d) & ((c | a) ^ b);
        const uint32_t N = (c & ~d) | (d & ~(a | b | c));
        const uint32_t Dp = (c | d) & ~(a & b & c & d);
        const uint32_t Y = tiny | cross;
        s1_out[(size_t(panel) * 128u + s) * 64u + local] = make_uint4(N, Dp, Y, signs);
    }
}

// =========================================================================
// V100 Main Scan Kernels (Race-Free 2-Stage Double Buffered, 256t, 3 CTAs/SM, 0 spill)
// =========================================================================

// P1 & P1-P3 & P1-WF-P3 kernel (E5M2 spacing-8 QMMA anchor + Tagless (u,v) replay)
template<bool SINGLE_PASS, bool BRANCHLESS_S1, bool W_FREE>
__global__ __launch_bounds__(256, 3) void v100_scan_p1(
    const uint8_t* __restrict__ raw_a,
    const uint8_t* __restrict__ raw_b,
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint4* __restrict__ s1_a,
    const uint4* __restrict__ s1_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count) {

    constexpr unsigned STAGE_PLANES = W_FREE ? 3u : 4u;
    constexpr unsigned STAGE_BYTES = STAGE_PLANES * 4096u; // 12288 (W_FREE) or 16384 (P1)
    constexpr size_t SIDE_STRIDE = W_FREE ? P1WF_STRIDE : P1_STRIDE;

    __shared__ __align__(128) uint8_t smem[2][STAGE_PLANES][128][32];

    const unsigned cta = blockIdx.x;
    if (cta >= unsigned(BLOCKS)) return;
    const TileCoord tile = SINGLE_PASS ? single_pass_tile(cta) : folded_tile(cta);

    // Pack persistent CTA/lane descriptors into minimal 32-bit registers (preventing pointer hoisting!)
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned side = tx >> 7;
    const unsigned kline = (tx & 127u) * 16u;
    const unsigned row0_local = wr * 16u + g;
    const unsigned col0_local = wc * 32u + 2u * t;
    const unsigned a_ldm_off = unsigned(wr * 16u + v70::a_row(int(lane))) * 32u
                             + unsigned(v70::stored_half(int(wr * 16u + v70::a_row(int(lane))), v70::a_half(int(lane))));
    const unsigned b_row_base = 64u + wc * 32u + (lane & 7u);
    const unsigned b_ldm_off = b_row_base * 32u + unsigned(v70::stored_half(int(b_row_base), int((lane >> 3) & 1u)));

    // Pack tile.row (bits 0..7), tile.col (bits 8..15), row0_local (bits 16..23), col0_local (bits 24..31)
    uint32_t packed_rc;
    asm volatile("mov.u32 %0, %1;" : "=r"(packed_rc)
        : "r"(tile.row | (tile.col << 8) | (row0_local << 16) | (col0_local << 24)));
    // Pack a_ldm_off (bits 0..15) and b_ldm_off (bits 16..31)
    uint32_t packed_ldm;
    asm volatile("mov.u32 %0, %1;" : "=r"(packed_ldm) : "r"(a_ldm_off | (b_ldm_off << 16)));
    // Pack copy_off (bits 0..15) and side_tile_byte_off_div16 (high)
    const uint32_t copy_off = side * 2048u + kline;
    const uint32_t smem_base0 = uint32_t(__cvta_generic_to_shared(&smem[0][0][0][0]));

    auto issue_stage = [&](int stage, int s) {
        const unsigned tr = packed_rc & 0xffu;
        const unsigned tc = (packed_rc >> 8) & 0xffu;
        const uint8_t* src = (side ? pack_b : pack_a)
            + (size_t(side ? tc : tr) * 128u + size_t(s)) * SIDE_STRIDE + kline;
        const uint32_t dst = smem_base0 + unsigned(stage) * STAGE_BYTES + copy_off;
        cp_async16(dst, src);                 // V
        cp_async16(dst + 4096u, src + 2048u); // U
        if constexpr (W_FREE) {
            cp_async16(dst + 8192u, src + 4096u); // E5M2
        } else {
            cp_async16(dst + 8192u, src + 4096u);  // W
            cp_async16(dst + 12288u, src + 6144u); // E5M2
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Race-free 2-stage prologue
    issue_stage(0, 0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    uint32_t prev[4][4] = {};

#pragma unroll 1
    for (int s = 0; s < NG; ++s) {
        const int cur = s & 1;
        if (s + 1 < NG) {
            issue_stage(cur ^ 1, s + 1);
        }

        const uint32_t st_base = smem_base0 + unsigned(cur) * STAGE_BYTES;
        const uint32_t a_base = st_base + (packed_ldm & 0xffffu);
        const uint32_t b_base = st_base + (packed_ldm >> 16);
        const unsigned tr = packed_rc & 0xffu;
        const unsigned tc = (packed_rc >> 8) & 0xffu;
        const unsigned r0_loc = (packed_rc >> 16) & 0xffu;
        const unsigned c0_loc = (packed_rc >> 24) & 0xffu;
        const unsigned swz_a = (r0_loc & 4u) << 2;
        const unsigned swz_b = (c0_loc & 4u) << 2;

        // Keep j loop unrolled 1 or 4? Unroll 1 saves massive register pressure & instruction cache!
        // Wait: prev[j][0..3] needs compile-time constant j so prev stays in registers (NOT local memory!).
        // With #pragma unroll, prev[j] is register-indexed and we reuse AFrag/BFrag sequentially per plane!
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bj = b_base + unsigned(j) * 256u;

            // Step A: E5M2 QMMA anchor -> immediately pack 4 floats into 2 uint32 cut words!
            uint32_t cut01, cut23;
            {
                float anc[4] = {};
                const AFrag ae = v70_a_matrix<W_FREE ? 8192 : 12288>(a_base);
                const BFrag be = bsingle(bj + (W_FREE ? 8192u : 12288u));
                e5m2_qmma(ae, be, anc);
                uint32_t t01, t23;
                asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t01) : "r"(__float_as_uint(anc[0])), "r"(__float_as_uint(anc[1])));
                asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(t23) : "r"(__float_as_uint(anc[2])), "r"(__float_as_uint(anc[3])));
                cut01 = (t01 >> 3) + 0x3b003b00u;
                cut23 = (t23 >> 3) + 0x3b003b00u;
            }

            // Step B: 3 INT8 IMMA planes with minimal live fragment registers!
            int vv[4] = {}, mm[4] = {};
            if constexpr (W_FREE) {
                int uu[4] = {};
                const AFrag av = v70_a_matrix<0>(a_base);
                BFrag bv = bsingle(bj);
                adj_mma8(av, bv, vv);
#pragma unroll
                for (int i = 0; i < 4; ++i) mm[i] = vv[i];
                AFrag au = v70_a_matrix<4096>(a_base);
                const BFrag bu = bsingle(bj + 4096u);
                adj_mma8(au, bu, uu);
#pragma unroll
                for (int r = 0; r < 4; ++r) au.v[r] = swar_sub4(au.v[r], av.v[r]);
                bv.v[0] = swar_sub4(bv.v[0], bu.v[0]);
                bv.v[1] = swar_sub4(bv.v[1], bu.v[1]);
                adj_mma8(au, bv, mm);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
                }
            } else {
                {
                    const AFrag av = v70_a_matrix<0>(a_base);
                    const BFrag bv = bsingle(bj);
                    adj_mma8(av, bv, vv);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) mm[i] = vv[i];
                {
                    const AFrag aw = v70_a_matrix<8192>(a_base);
                    const BFrag bw = bsingle(bj + 8192u);
                    adj_mma8(aw, bw, mm);
                }
                {
                    int uu[4] = {};
                    const AFrag au = v70_a_matrix<4096>(a_base);
                    const BFrag bu = bsingle(bj + 4096u);
                    adj_mma8(au, bu, uu);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
                    }
                }
            }

            // Step C: S1 classify + peel + Tagless (u,v) replay for q=0,2
            const uint4* s1b_ptr = s1_b + (size_t(tc) * 128u + size_t(s)) * 64u + c0_loc + unsigned(j) * 8u;
            const uint4 bp0 = __ldg(s1b_ptr);
            const uint4 bp1 = __ldg(s1b_ptr + 1u);
            const uint32_t smem_vb = st_base + (64u + c0_loc + unsigned(j) * 8u) * 32u;

#pragma unroll
            for (int q = 0; q < 4; q += 2) {
                uint32_t& p0 = prev[j][q];
                uint32_t& p1 = prev[j][q + 1];
                uint32_t pair, mx;
                asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
                const uint32_t cut = (q == 0) ? cut01 : cut23;
                asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}"
                    : "=r"(mx) : "r"(pair), "r"(cut));
                uint32_t e0 = mx >> 7;
                uint32_t e1 = mx >> 23;

                uint32_t fb_flags;
                asm("{ .reg .b32 th; .reg .pred f0,f1;\n\t"
                    "  mov.b32 th, 0x42804280;\n\t"
                    "  setp.lt.f16x2 f0|f1, %1, th;\n\t"
                    "  selp.u32 %0, 1, 0, f0;\n\t"
                    "  @f1 or.b32 %0, %0, 2; }"
                    : "=r"(fb_flags) : "r"(mx));
                if (__builtin_expect(__any_sync(0xffffffffu, fb_flags != 0u), 0)) {
                    if (fb_flags & 1u) e0 = fallback_e_for_cell(raw_a, raw_b, tr, tc, unsigned(s), q ? 8u : 0u, unsigned(j), 0u, p0, fb_count);
                    if (fb_flags & 2u) e1 = fallback_e_for_cell(raw_a, raw_b, tr, tc, unsigned(s), q ? 8u : 0u, unsigned(j), 1u, p1, fb_count);
                }

                uint32_t clip0, clip1;
                int32_t pre0, pre1;
                asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
                asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - ((e0 + 104u) << 23))));
                asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
                asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - ((e1 + 104u) << 23))));

                const uint4 s1a = __ldg(s1_a + (size_t(tr) * 128u + size_t(s)) * 64u + r0_loc + (q ? 8u : 0u));
                uint32_t m0, m1;
                classify_s1_pair<BRANCHLESS_S1>(s1a, bp0, bp1, pair, m0, m1);

                int32_t lo0 = 64 * vv[q];
                int32_t lo1 = 64 * vv[q + 1];
                const uint32_t ta = s1a.z & ~s1a.y;
                const uint32_t tiny0 = ta | (bp0.z & ~bp0.y);
                const uint32_t tiny1 = ta | (bp1.z & ~bp1.y);
                m0 = s1_peel(m0, tiny0, s1a.w, bp0.w, clip0, lo0);
                m1 = s1_peel(m1, tiny1, s1a.w, bp1.w, clip1, lo1);

                if (m0 | m1) {
                    tagless_replay_loop(
                        m0, m1, tiny0, tiny1, clip0, clip1,
                        st_base + (r0_loc + (q ? 8u : 0u)) * 32u, smem_vb, swz_a, swz_b,
                        raw_a, raw_b, tr, tc, unsigned(s), q ? 8u : 0u, unsigned(j),
                        lo0, lo1);
                }
                p0 = tri_end(lo0, mm[q], pre0, clip0);
                p1 = tri_end(lo1, mm[q + 1], pre1, clip1);
            }
        }

        if (s + 1 < NG) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            prev[j][q] = __float_as_uint(__uint_as_float(prev[j][q]) * 0x1p6f);
        }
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
        const int out_r = int(packed_rc & 0xffu) * 4 + int(wr);
        const int out_c = int((packed_rc >> 8) & 0xffu) * 2 + int(wc);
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
            if (x < uint32_t(TILES)) hits[x] = (uint32_t(out_r) << 16) | uint32_t(out_c);
        }
    }
}

// =========================================================================
// P2-P3 Kernel: Zero-HMMA Pure-Integer Bitmask Anchor + Tagless-DB + P3
// (etop loaded ONLY inside cold 6.3% branch -> 0 regs / 0 LDS on 93.7% fast path!)
// =========================================================================
template<bool SINGLE_PASS, bool BRANCHLESS_S1>
__global__ __launch_bounds__(256, 3) void v100_scan_p2(
    const uint8_t* __restrict__ raw_a,
    const uint8_t* __restrict__ raw_b,
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint4* __restrict__ s1_a,
    const uint4* __restrict__ s1_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count) {

    struct StageP2 {
        uint8_t v[128][32];   // 4096 B
        uint8_t u[128][32];   // 4096 B
        uint8_t w[128][32];   // 4096 B
        uint4 etop[128];      // 2048 B (0..63 A, 64..127 B)
    };
    static_assert(sizeof(StageP2) == 14336u);
    __shared__ __align__(128) StageP2 smem[2];

    const unsigned cta = blockIdx.x;
    if (cta >= unsigned(BLOCKS)) return;
    const TileCoord tile = SINGLE_PASS ? single_pass_tile(cta) : folded_tile(cta);

    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned side = tx >> 7;
    const unsigned t128 = tx & 127u;
    const unsigned kline = t128 * 16u;
    const unsigned row0_local = wr * 16u + g;
    const unsigned col0_local = wc * 32u + 2u * t;
    const unsigned a_ldm_off = unsigned(wr * 16u + v70::a_row(int(lane))) * 32u
                             + unsigned(v70::stored_half(int(wr * 16u + v70::a_row(int(lane))), v70::a_half(int(lane))));
    const unsigned b_row_base = 64u + wc * 32u + (lane & 7u);
    const unsigned b_ldm_off = b_row_base * 32u + unsigned(v70::stored_half(int(b_row_base), int((lane >> 3) & 1u)));

    uint32_t packed_rc;
    asm volatile("mov.u32 %0, %1;" : "=r"(packed_rc)
        : "r"(tile.row | (tile.col << 8) | (row0_local << 16) | (col0_local << 24)));
    uint32_t packed_ldm;
    asm volatile("mov.u32 %0, %1;" : "=r"(packed_ldm) : "r"(a_ldm_off | (b_ldm_off << 16)));

    const uint32_t smem_base0 = uint32_t(__cvta_generic_to_shared(&smem[0]));
    const uint32_t copy_off = side * 2048u + kline;
    const uint32_t etop_dst_off = 12288u + side * 1024u + kline;

    auto issue_stage = [&](int stage, int s) {
        const unsigned tr = packed_rc & 0xffu;
        const unsigned tc = (packed_rc >> 8) & 0xffu;
        const uint8_t* src = (side ? pack_b : pack_a)
            + (size_t(side ? tc : tr) * 128u + size_t(s)) * P2_STRIDE + kline;
        const uint32_t dst = smem_base0 + unsigned(stage) * sizeof(StageP2);
        cp_async16(dst + copy_off, src);
        cp_async16(dst + 4096u + copy_off, src + 2048u);
        cp_async16(dst + 8192u + copy_off, src + 4096u);
        if (t128 < 64u) {
            cp_async16(dst + etop_dst_off, src + 6144u);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue_stage(0, 0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    uint32_t prev[4][4] = {};

#pragma unroll 1
    for (int s = 0; s < NG; ++s) {
        const int cur = s & 1;
        if (s + 1 < NG) {
            issue_stage(cur ^ 1, s + 1);
        }

        const uint32_t st_base = smem_base0 + unsigned(cur) * sizeof(StageP2);
        const uint32_t a_base = st_base + (packed_ldm & 0xffffu);
        const uint32_t b_base = st_base + (packed_ldm >> 16);
        const unsigned tr = packed_rc & 0xffu;
        const unsigned tc = (packed_rc >> 8) & 0xffu;
        const unsigned r0_loc = (packed_rc >> 16) & 0xffu;
        const unsigned c0_loc = (packed_rc >> 24) & 0xffu;
        const unsigned swz_a = (r0_loc & 4u) << 2;
        const unsigned swz_b = (c0_loc & 4u) << 2;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bj = b_base + unsigned(j) * 256u;
            int vv[4] = {}, mm[4] = {};
            {
                const AFrag av = v70_a_matrix<0>(a_base);
                const BFrag bv = bsingle(bj);
                adj_mma8(av, bv, vv);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) mm[i] = vv[i];
            {
                const AFrag aw = v70_a_matrix<8192>(a_base);
                const BFrag bw = bsingle(bj + 8192u);
                adj_mma8(aw, bw, mm);
            }
            {
                int uu[4] = {};
                const AFrag au = v70_a_matrix<4096>(a_base);
                const BFrag bu = bsingle(bj + 4096u);
                adj_mma8(au, bu, uu);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
                }
            }

            const uint4* s1b_ptr = s1_b + (size_t(tc) * 128u + size_t(s)) * 64u + c0_loc + unsigned(j) * 8u;
            const unsigned b_idx = 64u + c0_loc + unsigned(j) * 8u;
            const uint32_t smem_vb = st_base + b_idx * 32u;

#pragma unroll
            for (int q = 0; q < 4; q += 2) {
                uint32_t& p0 = prev[j][q];
                uint32_t& p1 = prev[j][q + 1];
                uint32_t pair;
                asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));

                // Fast carry-dominance check: |P| >= 2^10 (0x4480) => carry_exp >= 16 ALWAYS dominates!
                uint32_t need_flags;
                asm("{ .reg .b32 mag, th; .reg .pred n0,n1;\n\t"
                    "  abs.f16x2 mag, %1;\n\t"
                    "  mov.b32 th, 0x44804480;\n\t"
                    "  setp.lt.f16x2 n0|n1, mag, th;\n\t"
                    "  selp.u32 %0, 1, 0, n0;\n\t"
                    "  @n1 or.b32 %0, %0, 2; }"
                    : "=r"(need_flags) : "r"(pair));
                uint32_t e0 = (p0 & 0x7fffffffu) >> 23;
                uint32_t e1 = (p1 & 0x7fffffffu) >> 23;
                if (__builtin_expect(__any_sync(0xffffffffu, need_flags != 0u), 0)) {
                    const uint4 ea = smem[cur].etop[r0_loc + (q ? 8u : 0u)];
                    const int ea_max = ea.x ? 15 : (ea.y ? 14 : (ea.z ? 13 : (ea.w ? 12 : 11)));
#pragma unroll 1
                    for (unsigned col_off = 0u; col_off < 2u; ++col_off) {
                        if (need_flags & (1u << col_off)) {
                            const uint32_t p_u32 = col_off ? p1 : p0;
                            const uint4 eb = smem[cur].etop[b_idx + col_off];
                            const uint32_t ap = p_u32 & 0x7fffffffu;
                            const int carry_exp = ap ? (int(ap >> 23) - 121) : -139;
                            const int eb_max = eb.x ? 15 : (eb.y ? 14 : (eb.z ? 13 : (eb.w ? 12 : 11)));
                            int anchor = carry_exp;
                            uint32_t res = 0u;
                            bool did_fb = false;
                            if (carry_exp < ea_max + eb_max - 14) {
                                int pmax = -139;
                                if (ea.x & eb.x) pmax = 16;
                                else if ((ea.x & eb.y) | (ea.y & eb.x)) pmax = 15;
                                else if ((ea.x & eb.z) | (ea.y & eb.y) | (ea.z & eb.x)) pmax = 14;
                                else if ((ea.x & eb.w) | (ea.y & eb.z) | (ea.z & eb.y) | (ea.w & eb.x)) pmax = 13;
                                else if ((ea.y & eb.w) | (ea.z & eb.z) | (ea.w & eb.y)) pmax = 12;
                                else if ((ea.z & eb.w) | (ea.w & eb.z)) pmax = 11;
                                else if (ea.w & eb.w) pmax = 10;
                                if (pmax > anchor) anchor = pmax;
                                const int max_missed = (ea_max > eb_max ? ea_max : eb_max) - 3;
                                if (__builtin_expect(anchor < max_missed, 0)) {
                                    res = fallback_e_for_cell(raw_a, raw_b, tr, tc, unsigned(s), q ? 8u : 0u, unsigned(j), col_off, p_u32, fb_count);
                                    did_fb = true;
                                }
                            }
                            if (!did_fb) res = uint32_t(128 + (anchor > 7 ? anchor - 7 : 0));
                            if (col_off) e1 = res; else e0 = res;
                        }
                    }
                }

                uint32_t clip0, clip1;
                int32_t pre0, pre1;
                asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
                asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - ((e0 + 104u) << 23))));
                asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
                asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - ((e1 + 104u) << 23))));

                const uint4 bp0 = __ldg(s1b_ptr);
                const uint4 bp1 = __ldg(s1b_ptr + 1u);
                const uint4 s1a = __ldg(s1_a + (size_t(tr) * 128u + size_t(s)) * 64u + r0_loc + (q ? 8u : 0u));
                uint32_t m0, m1;
                classify_s1_pair<BRANCHLESS_S1>(s1a, bp0, bp1, pair, m0, m1);

                int32_t lo0 = 64 * vv[q];
                int32_t lo1 = 64 * vv[q + 1];
                const uint32_t ta = s1a.z & ~s1a.y;
                const uint32_t tiny0 = ta | (bp0.z & ~bp0.y);
                const uint32_t tiny1 = ta | (bp1.z & ~bp1.y);
                m0 = s1_peel(m0, tiny0, s1a.w, bp0.w, clip0, lo0);
                m1 = s1_peel(m1, tiny1, s1a.w, bp1.w, clip1, lo1);

                if (m0 | m1) {
                    tagless_replay_loop(
                        m0, m1, tiny0, tiny1, clip0, clip1,
                        st_base + (r0_loc + (q ? 8u : 0u)) * 32u, smem_vb, swz_a, swz_b,
                        raw_a, raw_b, tr, tc, unsigned(s), q ? 8u : 0u, unsigned(j),
                        lo0, lo1);
                }
                p0 = tri_end(lo0, mm[q], pre0, clip0);
                p1 = tri_end(lo1, mm[q + 1], pre1, clip1);
            }
        }

        if (s + 1 < NG) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            prev[j][q] = __float_as_uint(__uint_as_float(prev[j][q]) * 0x1p6f);
        }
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
        const int out_r = int(packed_rc & 0xffu) * 4 + int(wr);
        const int out_c = int((packed_rc >> 8) & 0xffu) * 2 + int(wc);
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
            if (x < uint32_t(TILES)) hits[x] = (uint32_t(out_r) << 16) | uint32_t(out_c);
        }
    }
}

// =========================================================================
// Step 1 On-Device Hardware Probe for Native SM89 E5M2 QMMA Spacing-8 Theorem
// =========================================================================
__global__ void v100_e5m2_hw_probe(
    const uint8_t* __restrict__ a_e5,
    const uint8_t* __restrict__ b_e5,
    uint32_t* __restrict__ out_f32,
    int num_blocks) {
    const int blk = int(blockIdx.x);
    if (blk >= num_blocks) return;
    __shared__ __align__(128) uint8_t sa[16][32];
    __shared__ __align__(128) uint8_t sb[8][32];
    const int lane = int(threadIdx.x);
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        const int r = idx >> 3, part = idx & 7;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(a_e5 + (size_t(blk) * 16 + r) * 32 + 4 * part);
        *reinterpret_cast<uint32_t*>(&sa[r][4 * v70::stored_word(r, part)]) = w;
    }
    for (int idx = lane; idx < 8 * 8; idx += 32) {
        const int r = idx >> 3, part = idx & 7;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(b_e5 + (size_t(blk) * 8 + r) * 32 + 4 * part);
        *reinterpret_cast<uint32_t*>(&sb[r][4 * v70::stored_word(r, part)]) = w;
    }
    __syncwarp();
    const uint32_t a_addr = uint32_t(__cvta_generic_to_shared(&sa[v70::a_row(lane)][v70::stored_half(v70::a_row(lane), v70::a_half(lane))]));
    const int br = lane & 7;
    const uint32_t b_addr = uint32_t(__cvta_generic_to_shared(&sb[br][v70::stored_half(br, (lane >> 3) & 1)]));
    const AFrag af = v70_a_matrix<0>(a_addr);
    const BFrag bf = bsingle(b_addr);
    float d[4] = {};
    e5m2_qmma(af, bf, d);
    const int g = lane >> 2, t = lane & 3;
    uint32_t* o = out_f32 + size_t(blk) * 128;
    o[g * 8 + 2 * t] = __float_as_uint(d[0]);
    o[g * 8 + 2 * t + 1] = __float_as_uint(d[1]);
    o[(g + 8) * 8 + 2 * t] = __float_as_uint(d[2]);
    o[(g + 8) * 8 + 2 * t + 1] = __float_as_uint(d[3]);
}

#endif // __CUDACC__ && ADA_V100_DEFINE_KERNELS
} // namespace v100

#undef V100_HD
