// SPDX-License-Identifier: ISC
// Astra-HMMA Phase-1 Verification, SASS Audit & Compute Microbenchmark Suite (SM89 / RTX 4070 SUPER)
//
// Proves & measures BEFORE any full ABBA vs R256_EB6:
//   1. [HMMA_CPU] + [HMMA_HW_PROOF]:
//      - User's exact 25-bit HH precision counterexample:
//          7*(448*448) + 25*(2.25*2.25), prev = -1404928 -> exact HH = 1405054.5625, B200 ref = 126.5625 (0x42fd2000).
//          Demonstrates e_cut=8 failure (126.5) vs e_cut=10 bit-exact pass (126.5625) on REAL SM89 HMMA.16816.F32.
//      - Exhaustive SM89 HMMA.16816.F32 23-bit exactness probe for H*H, H*L+L*H, L*L + K-interleaved LDSM + cvt.rn.f16x2.e4m3x2.
//      - Magic-Grid exponent boundary crossing probe: M_old (3*2^(a-3)) failure vs M_signed (copysign(2^(a-2), s)) 0-error pass.
//      - Pure-FP32 compact_rtz4 (3 TwoSum + 2 FADD.RN + 1 FADD.RZ, ZERO FP64) over 65,536 adversarial cancellation cases.
//   2. [HMMA_WARP_TELEMETRY]:
//      - Correlated 16x32 warp-tile cold-path trigger rates on 1600x10240x4096 Pearl-dist & Stress-dist.
//   3. [HMMA_GATE]:
//      - Exact bit-for-bit B200 oracle gate (diff_words=0) for M2_HMMA_E10_FULL_2CTA & M3_HMMA_E10_FULL_3CTA
//        on Stress (with the exact 7*448^2 + 25*2.25^2 counterexample injected!) AND Regular Pearl-dist.
//   4. [HMMA_MICROBENCH]:
//      - Real GPU compute microbenchmark (4000 CTAs x 256 threads x 128 K32 steps = 67.108864 GMac/scan, NVML MHz & W):
//        M0_HMMA8_UNPACK, M1_HMMA_E10_HOT, M2_HMMA_E10_FULL_2CTA, M3_HMMA_E10_FULL_3CTA.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// =========================================================================
// Minimal dynamic NVML loader (works with or without NVML DLL)
// =========================================================================
namespace nvml_wrap {
using nvmlReturn_t = int;
using nvmlDevice_t = void*;
static HMODULE g_mod = nullptr;
static nvmlDevice_t g_dev = nullptr;
static nvmlReturn_t (*pInit)() = nullptr;
static nvmlReturn_t (*pShutdown)() = nullptr;
static nvmlReturn_t (*pGetByIndex)(unsigned, nvmlDevice_t*) = nullptr;
static nvmlReturn_t (*pGetClock)(nvmlDevice_t, int, unsigned*) = nullptr;
static nvmlReturn_t (*pGetPower)(nvmlDevice_t, unsigned*) = nullptr;
static nvmlReturn_t (*pGetPL)(nvmlDevice_t, unsigned*) = nullptr;

bool init(int dev_idx, double& power_limit_w) {
    power_limit_w = 0.0;
#ifdef _WIN32
    g_mod = LoadLibraryA("nvml.dll");
    if (!g_mod) return false;
    pInit       = reinterpret_cast<decltype(pInit)>(GetProcAddress(g_mod, "nvmlInit_v2"));
    pShutdown   = reinterpret_cast<decltype(pShutdown)>(GetProcAddress(g_mod, "nvmlShutdown"));
    pGetByIndex = reinterpret_cast<decltype(pGetByIndex)>(GetProcAddress(g_mod, "nvmlDeviceGetHandleByIndex_v2"));
    pGetClock   = reinterpret_cast<decltype(pGetClock)>(GetProcAddress(g_mod, "nvmlDeviceGetClockInfo"));
    pGetPower   = reinterpret_cast<decltype(pGetPower)>(GetProcAddress(g_mod, "nvmlDeviceGetPowerUsage"));
    pGetPL      = reinterpret_cast<decltype(pGetPL)>(GetProcAddress(g_mod, "nvmlDeviceGetPowerManagementLimit"));
    if (!pInit || !pGetByIndex || !pGetClock || !pGetPower) return false;
    if (pInit() != 0) return false;
    if (pGetByIndex(unsigned(dev_idx), &g_dev) != 0) return false;
    unsigned pl_mw = 0;
    if (pGetPL && pGetPL(g_dev, &pl_mw) == 0) power_limit_w = pl_mw / 1000.0;
    return true;
#else
    (void)dev_idx;
    return false;
#endif
}

void sample(double& sm_mhz, double& power_w) {
    sm_mhz = 0.0; power_w = 0.0;
    if (!g_dev) return;
    unsigned clk = 0, mw = 0;
    if (pGetClock(g_dev, 1 /*NVML_CLOCK_SM*/, &clk) == 0) sm_mhz = double(clk);
    if (pGetPower(g_dev, &mw) == 0) power_w = mw / 1000.0;
}

void shutdown() {
    if (pShutdown && g_dev) pShutdown();
    g_dev = nullptr;
}
} // namespace nvml_wrap

static inline void ck(cudaError_t e, const char* file, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", file, line, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CK(x) ck((x), __FILE__, __LINE__)

static inline void req(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "ASSERT FAIL: %s\n", msg);
        std::exit(2);
    }
}

// =========================================================================
// Shared host/device helpers (E4M3, E5M2 anchor, N9 planes, B200 oracle)
// =========================================================================
__host__ __device__ __forceinline__ uint8_t mk_e4m3(int sign, int exp, int m) {
    return uint8_t(((sign ? 1 : 0) << 7) | ((exp & 15) << 3) | (m & 7));
}

__host__ __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t x) {
    const int sign = (x & 128u) ? -1 : 1;
    const int exp = (x >> 3) & 15;
    const int m = x & 7;
    const float mag = exp ? ldexpf(float(8 + m), exp - 10) : ldexpf(float(m), -9);
    return sign < 0 ? -mag : mag;
}

__host__ __device__ __forceinline__ uint8_t encode_e5m2_anchor(uint8_t x, bool is_a) {
    if ((x & 127u) == 0u) return 0u;
    const unsigned e = (x >> 3) & 15u;
    if (e < 12u) return 0u;
    const unsigned biased = (is_a ? 3u : 4u) + 8u * (e - 12u);
    return uint8_t(biased << 2);
}

__host__ __device__ __forceinline__ void n9_planes(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t& n, uint32_t& x, uint32_t& dp) {
    n  = (c & ~d) | (d & ~(b | c)); // z in 4..9
    dp = (c ^ d) & ~(b ^ d);        // z in 4,5,10,11
    x  = dp & ~a;                   // z in 4,10
}

// K-interleaved byte offset within a 32-byte K32 row for HMMA.16816 + LDSM.b16
__host__ __device__ __forceinline__ unsigned k_interleave_off(unsigned k) {
    return (k & 17u) | ((k & 6u) << 1) | ((k & 8u) >> 2);
}

struct TileCoord { unsigned row, col; };
__host__ __device__ __forceinline__ TileCoord single_pass_tile(unsigned id) {
    const unsigned c = id / 25u;
    const unsigned r = id - 25u * c;
    return {(c & 1u) ? (24u - r) : r, c};
}

// Exact B200 25-bit consensus step (host reference)
static uint32_t b200_step_host(const uint8_t a[32], const uint8_t b[32], uint32_t state) {
    int top = -139;
    uint32_t pa[32], pb[32];
    for (int k = 0; k < 32; ++k) {
        const uint8_t ea = (a[k] >> 3) & 15u, eb = (b[k] >> 3) & 15u;
        pa[k] = (ea ? (((ea - 1u) << 4) | 8u | (a[k] & 7u)) : (a[k] & 7u)) | ((a[k] >> 7) << 8);
        pb[k] = (eb ? (((eb - 1u) << 4) | 8u | (b[k] & 7u)) : (b[k] & 7u)) | ((b[k] >> 7) << 8);
        const unsigned m = (pa[k] & 15u) * (pb[k] & 15u);
        const int ep = int((pa[k] >> 4) & 15u) + int((pb[k] >> 4) & 15u) - 12;
        if (m && ep > top) top = ep;
    }
    const int ec = int((state >> 23) & 255u) - 127;
    const int anchor = std::max(top, state ? ec : -139);
    if (anchor == -139) return 0u;
    uint64_t plus = 0, sub = 0;
    for (int k = 0; k < 32; ++k) {
        const unsigned m = (pa[k] & 15u) * (pb[k] & 15u);
        const int ep = int((pa[k] >> 4) & 15u) + int((pb[k] >> 4) & 15u) - 12;
        const int sh = std::min(31, std::max(0, anchor - ep));
        const uint32_t v = (m << 19) >> sh;
        if ((pa[k] ^ pb[k]) & 256u) sub += v; else plus += v;
    }
    const uint32_t carry = state
        ? (((state & 0x7fffffu) | 0x800000u) << 2) >> std::min(31, std::max(0, anchor - ec))
        : 0u;
    const int64_t sum = int64_t(plus) - int64_t(sub) + ((state >> 31) ? -int64_t(carry) : int64_t(carry));
    if (!sum) return 0u;
    // Exact RTZ conversion of int64_t(sum) * 2^(anchor - 25) without relying on host fesetround
    const bool neg = sum < 0;
    const uint64_t mag = neg ? uint64_t(-sum) : uint64_t(sum);
    int msb = 63;
    while (msb > 0 && !((mag >> msb) & 1ull)) --msb;
    const int exp_val = msb + (anchor - 25);
    uint32_t mant = (msb >= 23) ? uint32_t((mag >> (msb - 23)) & 0x7fffffu)
                                : uint32_t((mag << (23 - msb)) & 0x7fffffu);
    return (neg ? 0x80000000u : 0u) | (uint32_t(exp_val + 127) << 23) | mant;
}

// =========================================================================
// SM89 Device PTX / Math Primitives for Astra-HMMA
// =========================================================================
namespace hmma {

// Compact 5,376 B/side panel layout -> 10,752 B/stage -> 21,504 B double-buffered SMEM!
//   [0    .. 2048): raw_e4m3 (K-interleaved + XOR-swizzled 32 B/row, 0 bank conflicts, 0 padding!)
//   [2048 .. 4096): e5       (XOR-swizzled 32 B/row, 0 bank conflicts, 0 padding!)
//   [4096 .. 5120): S1       (64 rows x 16 B = uint4(N, cross, tiny, signs))
//   [5120 .. 5376): Dp       (64 rows x  4 B = uint32_t Dp)
constexpr size_t   STRIDE_HMMA = 5376u;
constexpr uint32_t STAGE_BYTES = 10752u;
constexpr size_t   SMEM_HMMA   = 21504u; // 21.0 KiB! Fits 2, 3, or 4 CTAs/SM!
constexpr uint32_t A_RAW_OFF   = 0u;
constexpr uint32_t B_RAW_OFF   = 2048u;
constexpr uint32_t A_E5_OFF    = 4096u;
constexpr uint32_t B_E5_OFF    = 6144u;
constexpr uint32_t A_S1_OFF    = 8192u;
constexpr uint32_t B_S1_OFF    = 9216u;
constexpr uint32_t A_DP_OFF    = 10240u;
constexpr uint32_t B_DP_OFF    = 10496u;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const uint8_t* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async4_ca(uint32_t dst, const uint8_t* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void e5m2_qmma(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void hmma_16816_f32(
    const uint32_t (&a)[4], const uint32_t (&b)[2], float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Convert 4 packed E4M3 bytes (2 pairs) into 2 half2 registers via native SM89 cvt.rn.f16x2.e4m3x2
__device__ __forceinline__ void cvt_e4m3x4_to_2f16x2(uint32_t raw4, uint32_t& h0, uint32_t& h1) {
    asm("{\n\t"
        ".reg .b16 p0, p1;\n\t"
        "mov.b32 {p0, p1}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, p0;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, p1;\n\t"
        "}"
        : "=r"(h0), "=r"(h1) : "r"(raw4));
}

// Split half2 x into (H, L) at threshold e_cut=10 (|x|>=8.0h -> H, 0.125h<=|x|<8.0h -> L, |x|<0.125h -> 0,0)
// Pure FP16 pipe (HSET2 + HMUL2 + HADD2), ZERO INT32, tiny zeroed out of L!
__device__ __forceinline__ void split_hl_e10(uint32_t x_u, uint32_t& out_h, uint32_t& out_l) {
    const __half2 x = *reinterpret_cast<const __half2*>(&x_u);
    const __half2 ax = __habs2(x);
    const uint32_t c8_u = 0x48004800u;    // (8.0h, 8.0h) -> exp >= 10
    const uint32_t c0125_u = 0x30003000u; // (0.125h, 0.125h) -> exp >= 4 (non-tiny)
    const __half2 c8 = *reinterpret_cast<const __half2*>(&c8_u);
    const __half2 c0125 = *reinterpret_cast<const __half2*>(&c0125_u);
    const __half2 mh = __hge2(ax, c8);
    const __half2 ml = __hsub2(__hge2(ax, c0125), mh);
    const __half2 h = __hmul2(x, mh);
    const __half2 l = __hmul2(x, ml);
    out_h = *reinterpret_cast<const uint32_t*>(&h);
    out_l = *reinterpret_cast<const uint32_t*>(&l);
}

// Same for e_cut=8 (|x|>=2.0h = 0x4000) — used ONLY in hardware counterexample probe!
__device__ __forceinline__ void split_hl_e8(uint32_t x_u, uint32_t& out_h, uint32_t& out_l) {
    const __half2 x = *reinterpret_cast<const __half2*>(&x_u);
    const __half2 ax = __habs2(x);
    const uint32_t c2_u = 0x40004000u;    // (2.0h, 2.0h) -> exp >= 8
    const uint32_t c0125_u = 0x30003000u;
    const __half2 c2 = *reinterpret_cast<const __half2*>(&c2_u);
    const __half2 c0125 = *reinterpret_cast<const __half2*>(&c0125_u);
    const __half2 mh = __hge2(ax, c2);
    const __half2 ml = __hsub2(__hge2(ax, c0125), mh);
    const __half2 h = __hmul2(x, mh);
    const __half2 l = __hmul2(x, ml);
    out_h = *reinterpret_cast<const uint32_t*>(&h);
    out_l = *reinterpret_cast<const uint32_t*>(&l);
}

// Exact TwoSum on 1-cycle FP32 pipe (strictly non-contracted via __fadd_rn / __fsub_rn!)
__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e) {
    s = __fadd_rn(a, b);
    const float v = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
}

// Proven 21-FADD branchless 4-term grid-aligned exact RTZ (ZERO FP64, ZERO branches!)
// Proof: for any 4 integer multiples of grid = 2^(anchor-25) with |s_i| < 2^(anchor+8),
// |e1|,|e2|,|e3| <= 2^(anchor-17) => span(e1+e2+e3) <= 11 bits <= 24 => lo = (e1+e2)+e3 is EXACT
// => __fadd_rz(s3, lo) is mathematically bit-exact RTZ(a+b+c+d)!
__device__ __forceinline__ uint32_t compact_rtz4(float a, float b, float c, float d) {
    float s1, e1, s2, e2, s3, e3;
    two_sum(a, b, s1, e1);
    two_sum(s1, c, s2, e2);
    two_sum(s2, d, s3, e3);
    const float lo = __fadd_rn(__fadd_rn(e1, e2), e3);
    const float res = __fadd_rz(s3, lo);
    const uint32_t u = __float_as_uint(res);
    return (u == 0x80000000u) ? 0u : u;
}

// Branchless Signed Magic-Grid peel (0 BRA, 0 BSSY, 0 BSYNC!):
//   m_mag_bits = (anchor + 125) << 23 == 2^(anchor - 2)
//   enable_nz == 0 -> M = +0.0f (exact no-op); enable_nz != 0 -> M = copysign(2^(anchor-2), s)
__device__ __forceinline__ float magic_peel_branchless(
    float s, uint32_t m_mag_bits, uint32_t enable_nz, uint32_t neg_nz) {
    float out;
    asm("{\n\t"
        ".reg .b32 su, ms, mu;\n\t"
        ".reg .f32 mf, trd, tru, tf;\n\t"
        ".reg .pred en, ng;\n\t"
        "setp.ne.u32 en, %3, 0;\n\t"
        "setp.ne.u32 ng, %4, 0;\n\t"
        "mov.b32 su, %1;\n\t"
        "lop3.b32 ms, su, 0x80000000, %2, 0xea;\n\t"
        "selp.b32 mu, ms, 0, en;\n\t"
        "mov.b32 mf, mu;\n\t"
        "add.rm.f32 trd, %1, mf;\n\t"
        "add.rp.f32 tru, %1, mf;\n\t"
        "selp.f32 tf, tru, trd, ng;\n\t"
        "sub.rn.f32 %0, tf, mf;\n\t"
        "}"
        : "=f"(out) : "f"(s), "r"(m_mag_bits), "r"(enable_nz), "r"(neg_nz));
    return out;
}

// Keep simple wrapper for hardware probe compatibility
__device__ __forceinline__ float magic_peel_signed(float s, uint32_t m_mag_bits, bool clip_is_neg) {
    return magic_peel_branchless(s, m_mag_bits, 1u, clip_is_neg ? 1u : 0u);
}

// Branchless FP32 Magic-Grid truncation of prev to grid = 2^(anchor - 25) (ZERO INT32 shifts!):
//   |p| < 2^(anchor-2) -> M_p = copysign(2^(anchor-2), p) -> FADD.RZ(p, M_p) - M_p = trunc_toward_zero(p/grid)*grid
//   |p| >= 2^(anchor-2) -> M_p = 0.0f -> p unchanged (already grid-aligned!)
__device__ __forceinline__ float trunc_prev_fp32(uint32_t p_u, uint32_t m_mag_bits) {
    float out;
    asm("{\n\t"
        ".reg .b32 pm, ms, mu;\n\t"
        ".reg .f32 pf, mf, tf;\n\t"
        ".reg .pred lt;\n\t"
        "and.b32 pm, %1, 0x7fffffff;\n\t"
        "setp.lt.u32 lt, pm, %2;\n\t"
        "lop3.b32 ms, %1, 0x80000000, %2, 0xea;\n\t"
        "selp.b32 mu, ms, 0, lt;\n\t"
        "mov.b32 pf, %1;\n\t"
        "mov.b32 mf, mu;\n\t"
        "add.rz.f32 tf, pf, mf;\n\t"
        "sub.rn.f32 %0, tf, mf;\n\t"
        "}"
        : "=f"(out) : "r"(p_u), "r"(m_mag_bits));
    return out;
}

__device__ __forceinline__ uint32_t min_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// N9 clip-mask adapted for UNSCALED prev (bf16 thresholds +0x0300 vs prev_div64:
//   d=13 (anchor=20): 0x4980, d=14 (anchor=21): 0x4a00, d=15 (anchor=22): 0x4a80)
__device__ __forceinline__ void pending_pair_n9_unscaled(
    const uint4& a, const uint4& b0, const uint4& b1,
    uint32_t pair, uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& mask0, uint32_t& mask1, uint32_t& d15_bad) {
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t"
        ".reg .pred c0, c1, d0, d1, pd, pd_any, e0, e1, e_any;\n\t"
        "abs.f16x2 mag, %3;\n\t"
        "mov.b32 cut, 0x49804980; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x4a004a00; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "or.pred pd, d0, d1;\n\t"
        "vote.sync.any.pred pd_any, pd, 0xffffffff;\n\t"
        "and.b32 m0, %4, %6;\n\t"
        "and.b32 m1, %4, %8;\n\t"
        "@!c0 bra HM_N9_S0;\n\t"
        "lop3.b32 m0, %5, %7, m0, 0xea;\n\t"
        "HM_N9_S0:\n\t"
        "@!c1 bra HM_N9_S1;\n\t"
        "lop3.b32 m1, %5, %9, m1, 0xea;\n\t"
        "HM_N9_S1:\n\t"
        "@!pd_any bra HM_N9_DONE;\n\t"
        "ld.shared.u32 adp, [%10];\n\t"
        "ld.shared.u32 bdp0, [%11];\n\t"
        "ld.shared.u32 bdp1, [%12];\n\t"
        "mov.b32 cut, 0x4a804a80; setp.ge.f16x2 e0|e1, mag, cut;\n\t"
        "or.pred e_any, e0, e1;\n\t"
        "@e_any or.b32 %2, %2, 1;\n\t"
        "and.b32 t0, adp, bdp0;\n\t"
        "and.b32 t1, adp, bdp1;\n\t"
        "lop3.b32 r0, %4, %6, t0, 0xe8;\n\t"
        "@d0 mov.b32 m0, r0;\n\t"
        "lop3.b32 r1, %4, %8, t1, 0xe8;\n\t"
        "@d1 mov.b32 m1, r1;\n\t"
        "HM_N9_DONE:\n\t"
        "mov.b32 %0, m0; mov.b32 %1, m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1), "+r"(d15_bad)
        : "r"(pair), "r"(a.x), "r"(a.y), "r"(b0.x), "r"(b0.y),
          "r"(b1.x), "r"(b1.y), "r"(da_dp), "r"(db_dp0), "r"(db_dp1)
        : "memory");
}

// Read one raw E4M3 byte from K-interleaved + XOR-swizzled SMEM (0 LDG!)
__device__ __forceinline__ uint8_t ld_smem_e4m3(uint32_t row_base, unsigned row_sw, unsigned k) {
    const unsigned off = k_interleave_off(k) ^ row_sw;
    uint32_t val;
    asm("ld.shared.u8 %0, [%1];" : "=r"(val) : "r"(row_base + off) : "memory");
    return uint8_t(val);
}

// Cold E5M2 saturation fallback reading raw_e4m3 from SMEM (0 LDG!)
__device__ __forceinline__ void patch_e5m2_tops_smem(
    uint32_t stage_base, unsigned row0, unsigned col0,
    uint32_t& t0, uint32_t& t1, uint32_t& t2, uint32_t& t3,
    uint32_t& t4, uint32_t& t5, uint32_t& t6, uint32_t& t7,
    uint32_t& d15_bad) {
#pragma unroll 1
    for (int slot = 0; slot < 8; ++slot) {
        uint32_t t = t0;
        const uint32_t lo_h = t & 0xffffu;
        const uint32_t hi_h = t >> 16;
        if (lo_h < 0x3c00u || hi_h < 0x3c00u) {
            uint32_t new_lo = lo_h, new_hi = hi_h;
            const unsigned r = row0 + ((slot & 1) ? 8u : 0u);
            const unsigned r_sw = (r & 4u) << 2;
            const uint32_t a_row = stage_base + A_RAW_OFF + 32u * r;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                const uint32_t cur_h = c ? hi_h : lo_h;
                if (cur_h < 0x3c00u) {
                    const unsigned col = col0 + unsigned(slot >> 1) * 8u + unsigned(c);
                    const unsigned c_sw = (col & 4u) << 2;
                    const uint32_t b_row = stage_base + B_RAW_OFF + 32u * col;
                    int best_top = -139;
#pragma unroll 1
                    for (unsigned k = 0; k < 32u; ++k) {
                        const uint8_t xa = ld_smem_e4m3(a_row, r_sw, k);
                        const uint8_t xb = ld_smem_e4m3(b_row, c_sw, k);
                        if ((xa & 127u) && (xb & 127u)) {
                            const int ea = (xa >> 3) & 15, eb = (xb >> 3) & 15;
                            const int ep = (ea ? (ea - 1) : 0) + (eb ? (eb - 1) : 0) - 12;
                            if (ep > best_top) best_top = ep;
                        }
                    }
                    if (best_top < -3) {
                        d15_bad |= 1u;
                        if (c) new_hi = 0x2800u; else new_lo = 0x2800u;
                    } else {
                        const uint32_t patched = uint32_t(0x2800 + ((best_top - 7) << 10));
                        if (c) new_hi = patched; else new_lo = patched;
                    }
                }
            }
            t = (new_lo & 0xffffu) | (new_hi << 16);
        }
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t;
    }
}

// Out-of-line (__noinline__, 100% scalar args => 0 stack frame, 1 copy instead of 16x bloat!)
// SMEM-only cold one-hot replay for (clip_cnt >= 2 || tiny != 0) -> 0 LDG!
// Returns uint2{result_bits, d15_flag}
__device__ __noinline__ uint2 cold_onehot_epilogue(
    uint32_t a_row, unsigned r_sw, uint32_t b_row, unsigned c_sw,
    uint32_t m_clip, uint32_t t_mask, uint32_t m_mag_bits,
    float s_hh, float p_tr, float s_cr, float s_ll) {
    const uint32_t e_bias = (m_mag_bits >> 23) + 2u;
    const int anchor = int(e_bias) - 127;
    if (anchor >= 22) {
        return make_uint2(0u, 1u);
    }
    const float scale = __uint_as_float((e_bias - 25u) << 23); // 2^(anchor - 25)
    int64_t tiny_grid = 0;
    uint32_t r = m_clip | t_mask;
#pragma unroll 1
    while (r) {
        const unsigned idx = __ffs(r) - 1u;
        const uint32_t bit = 1u << idx;
        r ^= bit;
        const uint8_t xa = ld_smem_e4m3(a_row, r_sw, idx);
        const uint8_t xb = ld_smem_e4m3(b_row, c_sw, idx);
        const unsigned ea = (xa >> 3) & 15u, eb = (xb >> 3) & 15u;
        const unsigned ma = (ea ? 8u : 0u) | (xa & 7u);
        const unsigned mb = (eb ? 8u : 0u) | (xb & 7u);
        const unsigned mp = ma * mb;
        if (!mp) continue;
        const int ep = int(ea ? (ea - 1u) : 0u) + int(eb ? (eb - 1u) : 0u) - 12;
        const int sh = min(31, max(0, anchor - ep));
        const uint32_t v = (mp << 19) >> sh;
        const bool neg = ((xa ^ xb) & 128u) != 0u;
        if (t_mask & bit) {
            tiny_grid += neg ? -int64_t(v) : int64_t(v);
        } else {
            const float p_exact = fp8_e4m3_to_f32(xa) * fp8_e4m3_to_f32(xb);
            const float p_trunc = (neg ? -float(v) : float(v)) * scale;
            const float rem = __fsub_rn(p_exact, p_trunc);
            if (ea >= 10u || eb >= 10u) s_cr = __fsub_rn(s_cr, rem);
            else s_ll = __fsub_rn(s_ll, rem);
        }
    }
    if (tiny_grid == 0) {
        return make_uint2(compact_rtz4(s_hh, p_tr, s_cr, s_ll), 0u);
    }
    const float tf_hi = __ll2float_rn(tiny_grid);
    const int64_t tf_rem = tiny_grid - __float2ll_rn(tf_hi);
    const float s_t1 = tf_hi * scale;
    float s1, e1, s2, e2, s3, e3, s4, e4;
    two_sum(s_hh, p_tr, s1, e1);
    two_sum(s1, s_cr, s2, e2);
    two_sum(s2, s_ll, s3, e3);
    two_sum(s3, s_t1, s4, e4);
    if (tf_rem == 0) {
        const float lo = __fadd_rn(__fadd_rn(e1, e2), __fadd_rn(e3, e4));
        const uint32_t u = __float_as_uint(__fadd_rz(s4, lo));
        return make_uint2((u == 0x80000000u) ? 0u : u, 0u);
    }
    const float s_t2 = __ll2float_rn(tf_rem) * scale;
    float s5, e5;
    two_sum(s4, s_t2, s5, e5);
    const float lo = __fadd_rn(__fadd_rn(__fadd_rn(e1, e2), __fadd_rn(e3, e4)), e5);
    const uint32_t u = __float_as_uint(__fadd_rz(s5, lo));
    return make_uint2((u == 0x80000000u) ? 0u : u, 0u);
}

// Exact warp-cooperative B200 step for post-loop d>=15 / top<-3 repair (0.000% on Pearl; stress-exact)
__device__ __forceinline__ uint32_t exact_b200_warp_step(uint8_t xa, uint8_t xb, uint32_t state) {
    constexpr unsigned all = 0xffffffffu;
    const unsigned ea = (xa >> 3) & 15u, eb = (xb >> 3) & 15u;
    const unsigned ma = (ea ? 8u : 0u) | (xa & 7u);
    const unsigned mb = (eb ? 8u : 0u) | (xb & 7u);
    const unsigned m = ma * mb;
    const int ep = int(ea ? (ea - 1u) : 0u) + int(eb ? (eb - 1u) : 0u) - 12;
    const int ec = int((state >> 23) & 255u) - 127;
    const int top = __reduce_max_sync(all, m ? ep : -139);
    const int anchor = max(top, state ? ec : -139);
    if (anchor == -139) return 0u;
    const unsigned v = (m << 19) >> min(31, max(0, anchor - ep));
    const bool minus = ((xa ^ xb) & 128u) != 0u;
    const unsigned plus = __reduce_add_sync(all, minus ? 0u : v);
    const unsigned sub  = __reduce_add_sync(all, minus ? v : 0u);
    const unsigned carry = state ? (((state & 0x7fffffu) | 0x800000u) << 2) >> min(31, max(0, anchor - ec)) : 0u;
    const int64_t sum = int64_t(plus) - int64_t(sub) + ((state >> 31) ? -int64_t(carry) : int64_t(carry));
    if (!sum) return 0u;
    return __float_as_uint(__ll2float_rz(sum) * __uint_as_float(uint32_t(anchor + 102) << 23));
}

__device__ __forceinline__ void hmma_repair_d15(
    uint32_t (&prev)[4][4],
    const uint8_t* __restrict__ raw_a, const uint8_t* __restrict__ raw_b,
    unsigned tile_a, unsigned tile_b,
    unsigned wr, unsigned wc, unsigned lane, uint32_t bad) {
#pragma unroll 1
    while (bad) {
        const unsigned src = __ffs(bad) - 1u;
        bad &= bad - 1u;
        const unsigned row_base = tile_a * 64u + wr * 16u + (src >> 2);
#pragma unroll 1
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned col_base = tile_b * 64u + wc * 32u + (src & 3u) * 2u + j * 8u;
            uint32_t v[4] = {};
#pragma unroll 1
            for (unsigned k = 0; k < 128u; ++k) {
                const size_t ko = size_t(k) * 32u + lane;
                const uint8_t a0 = raw_a[size_t(row_base) * 4096u + ko];
                const uint8_t a1 = raw_a[size_t(row_base + 8u) * 4096u + ko];
                const uint8_t b0 = raw_b[size_t(col_base) * 4096u + ko];
                const uint8_t b1 = raw_b[size_t(col_base + 1u) * 4096u + ko];
                v[0] = exact_b200_warp_step(a0, b0, v[0]);
                v[1] = exact_b200_warp_step(a0, b1, v[1]);
                v[2] = exact_b200_warp_step(a1, b0, v[2]);
                v[3] = exact_b200_warp_step(a1, b1, v[3]);
            }
            if (src == lane) {
#pragma unroll
                for (unsigned r = 0; r < 4u; ++r) {
                    if (r == j) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) prev[r][i] = v[i];
                    }
                }
            }
        }
    }
}

// =========================================================================
// Compact 5,376 B/panel Packer (raw_e4m3 K-interleaved+XOR + e5 XOR + S1 + Dp)
// =========================================================================
__device__ __forceinline__ uint32_t packed_valuation_u32(uint32_t word) {
    uint32_t out = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        const unsigned exp = (x >> 3) & 15u;
        const unsigned m = (x & 7u) | (exp ? 8u : 0u);
        unsigned z = 0u;
        if (m) {
            const unsigned sh = (exp > 1u ? exp : 1u) - 1u;
            const unsigned tz = __ffs(m) - 1u;
            z = min(15u, sh + tz + 1u);
        }
        out |= (z << (4 * i));
    }
    return out;
}

template<int ROWS>
__global__ void hmma_pack(const uint8_t* __restrict__ raw, uint8_t* __restrict__ packed) {
    constexpr bool IS_A = (ROWS == 1600);
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned local = (chunk >> 7) & 63u;
    const unsigned tile_idx = chunk >> 13;
    const unsigned k_idx = chunk & 127u;
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    const unsigned start = 4u * part;
    const unsigned sw = (local & 4u) << 2;
    uint8_t* const line = packed + (size_t(tile_idx) * 128u + k_idx) * STRIDE_HMMA;

    // 1. Write K-interleaved + XOR-swizzled raw_e4m3 (2,048 B) and XOR-swizzled e5 (2,048 B)
    uint32_t we5 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        const unsigned k = start + unsigned(i);
        line[32u * local + (k_interleave_off(k) ^ sw)] = x;
        we5 |= uint32_t(encode_e5m2_anchor(x, IS_A)) << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(line + 2048u + 32u * local + (start ^ sw)) = we5;

    // 2. N9 bitplanes (S1 + Dp) — 8 lanes cooperate over 32 k-elements
    const uint32_t v = packed_valuation_u32(word);
    uint32_t planes[4];
#pragma unroll
    for (unsigned p = 0; p < 4u; ++p) {
        uint32_t bits = 0u;
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            bits |= (((v >> (4u * i + p)) & 1u) << (start + i));
        }
        bits |= __shfl_xor_sync(0xffffffffu, bits, 4, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 2, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 1, 8);
        planes[p] = bits;
    }
    uint32_t signs = 0u, htiny = 0u;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
        const uint8_t x = uint8_t(word >> (8u * i));
        signs |= (((x >> 7u) & 1u) << (start + i));
        const uint32_t is_t = ((x & 127u) != 0u && ((x >> 3u) & 15u) < 4u) ? 1u : 0u;
        htiny |= (is_t << (start + i));
    }
    signs |= __shfl_xor_sync(0xffffffffu, signs, 4, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 2, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 1, 8);
    htiny |= __shfl_xor_sync(0xffffffffu, htiny, 4, 8);
    htiny |= __shfl_xor_sync(0xffffffffu, htiny, 2, 8);
    htiny |= __shfl_xor_sync(0xffffffffu, htiny, 1, 8);
    if (!part) {
        const uint32_t a = planes[0], b = planes[1], c = planes[2], d = planes[3];
        uint32_t N, cross, Dp;
        n9_planes(a, b, c, d, N, cross, Dp);
        *reinterpret_cast<uint4*>(line + 4096u + 16u * local) = make_uint4(N, cross, htiny, signs);
        *reinterpret_cast<uint32_t*>(line + 5120u + 4u * local) = Dp;
    }
}

// =========================================================================
// HARDWARE PROOF KERNELS (Run on real SM89 silicon!)
// =========================================================================

// Probe 1: User's exact 25-bit HH counterexample + worst-case 23-bit H*H / H*L / L*L on REAL HMMA.16816.F32!
__global__ void probe_hmma_exact_hw(uint32_t* out_e8, uint32_t* out_e10, uint32_t* out_band_ok) {
    __shared__ __align__(128) uint8_t s_a[16 * 32];
    __shared__ __align__(128) uint8_t s_b[8 * 32];
    const unsigned lane = threadIdx.x;
    const unsigned g = lane >> 2, t = lane & 3u;

    // Row 0, Col 0: User's exact counterexample: 7*(448*448) + 25*(2.25*2.25), prev = -1404928!
    // Row 1, Col 0: Worst-case 23-bit H*H at e_cut=10: 31*(448*448) + 1*(8.5*8.5)
    // Row 2, Col 0: Worst-case 23-bit H*L+L*H at e_cut=10: 31*(448*7.5) + 1*(8.5*0.140625)
    // Row 3, Col 0: Worst-case 23-bit L*L at e_cut=10: 31*(7.5*7.5) + 1*(0.140625*0.140625)
    if (lane < 16u) {
        const unsigned r_sw = (lane & 4u) << 2;
        for (unsigned k = 0; k < 32u; ++k) {
            uint8_t va = 0u;
            if (lane == 0u) va = (k < 7u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 8, 1);
            else if (lane == 1u) va = (k < 31u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 10, 1); // 448 vs 9.0
            else if (lane == 2u) va = (k < 31u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 10, 1);
            else if (lane == 3u) va = (k < 31u) ? mk_e4m3(0, 9, 7)  : mk_e4m3(0, 4, 1);  // 7.5 vs 0.140625
            else va = mk_e4m3((lane + k) & 1, 4 + ((lane * 3 + k) % 12), (lane + k * 5) & 6);
            s_a[32u * lane + (k_interleave_off(k) ^ r_sw)] = va;
        }
    }
    if (lane < 8u) {
        const unsigned c_sw = (lane & 4u) << 2;
        for (unsigned k = 0; k < 32u; ++k) {
            uint8_t vb = 0u;
            if (lane == 0u) vb = (k < 7u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 8, 1);
            else if (lane == 1u) vb = (k < 31u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 10, 1);
            else if (lane == 2u) vb = (k < 31u) ? mk_e4m3(0, 9, 7)  : mk_e4m3(0, 4, 1);
            else if (lane == 3u) vb = (k < 31u) ? mk_e4m3(0, 9, 7)  : mk_e4m3(0, 4, 1);
            else vb = mk_e4m3((lane + k) & 1, 4 + ((lane * 5 + k) % 12), (lane + k * 3) & 6);
            s_b[32u * lane + (k_interleave_off(k) ^ c_sw)] = vb;
        }
    }
    __syncwarp();

    const unsigned row_a = lane & 15u;
    const uint32_t qa = 32u * row_a + (((lane >> 4) << 4) ^ ((row_a & 4u) << 2));
    const unsigned col_b = lane & 7u;
    const uint32_t qb = 32u * col_b + ((((lane >> 3) & 1u) << 4) ^ ((col_b & 4u) << 2));

    uint32_t ra[4], rb[2];
    ldsm_x4(ra, smem_addr(s_a) + qa);
    ldsm_x2(rb, smem_addr(s_b) + qb);

    uint32_t af0[4], af1[4], bf0[2], bf1[2];
    cvt_e4m3x4_to_2f16x2(ra[0], af0[0], af0[2]);
    cvt_e4m3x4_to_2f16x2(ra[1], af0[1], af0[3]);
    cvt_e4m3x4_to_2f16x2(ra[2], af1[0], af1[2]);
    cvt_e4m3x4_to_2f16x2(ra[3], af1[1], af1[3]);
    cvt_e4m3x4_to_2f16x2(rb[0], bf0[0], bf0[1]);
    cvt_e4m3x4_to_2f16x2(rb[1], bf1[0], bf1[1]);

    // --- Path A: e_cut = 8 (Demonstrates 25-bit HH failure on row=0, col=0!) ---
    uint32_t ah0_8[4], al0_8[4], ah1_8[4], al1_8[4], bh0_8[2], bl0_8[2], bh1_8[2], bl1_8[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) { split_hl_e8(af0[i], ah0_8[i], al0_8[i]); split_hl_e8(af1[i], ah1_8[i], al1_8[i]); }
#pragma unroll
    for (int i = 0; i < 2; ++i) { split_hl_e8(bf0[i], bh0_8[i], bl0_8[i]); split_hl_e8(bf1[i], bh1_8[i], bl1_8[i]); }
    float hh8[4] = {};
    hmma_16816_f32(ah0_8, bh0_8, hh8);
    hmma_16816_f32(ah1_8, bh1_8, hh8);
    if (lane == 0u) {
        // Lane 0 d[0] is (row=0, col=0)!
        out_e8[0] = __float_as_uint(hh8[0]);
        out_e8[1] = compact_rtz4(hh8[0], -1404928.0f, 0.0f, 0.0f);
    }

    // --- Path B: e_cut = 10 (Unconditionally exact 23-bit bands!) ---
    uint32_t ah0[4], al0[4], ah1[4], al1[4], bh0[2], bl0[2], bh1[2], bl1[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) { split_hl_e10(af0[i], ah0[i], al0[i]); split_hl_e10(af1[i], ah1[i], al1[i]); }
#pragma unroll
    for (int i = 0; i < 2; ++i) { split_hl_e10(bf0[i], bh0[i], bl0[i]); split_hl_e10(bf1[i], bh1[i], bl1[i]); }
    float s_hh[4] = {}, s_cr[4] = {}, s_ll[4] = {};
    hmma_16816_f32(ah0, bh0, s_hh); hmma_16816_f32(ah1, bh1, s_hh);
    hmma_16816_f32(ah0, bl0, s_cr); hmma_16816_f32(ah1, bl1, s_cr);
    hmma_16816_f32(al0, bh0, s_cr); hmma_16816_f32(al1, bh1, s_cr);
    hmma_16816_f32(al0, bl0, s_ll); hmma_16816_f32(al1, bl1, s_ll);

    if (lane == 0u) {
        out_e10[0] = __float_as_uint(s_hh[0]);
        out_e10[1] = __float_as_uint(s_cr[0]);
        out_e10[2] = __float_as_uint(s_ll[0]);
        out_e10[3] = compact_rtz4(s_hh[0], -1404928.0f, s_cr[0], s_ll[0]);
    }
    // Store all 128 cells of s_hh, s_cr, s_ll for exact CPU check!
    out_band_ok[0 * 128 + g * 8u + 2u * t]             = __float_as_uint(s_hh[0]);
    out_band_ok[0 * 128 + g * 8u + 2u * t + 1u]        = __float_as_uint(s_hh[1]);
    out_band_ok[0 * 128 + (g + 8u) * 8u + 2u * t]      = __float_as_uint(s_hh[2]);
    out_band_ok[0 * 128 + (g + 8u) * 8u + 2u * t + 1u] = __float_as_uint(s_hh[3]);
    out_band_ok[1 * 128 + g * 8u + 2u * t]             = __float_as_uint(s_cr[0]);
    out_band_ok[1 * 128 + g * 8u + 2u * t + 1u]        = __float_as_uint(s_cr[1]);
    out_band_ok[1 * 128 + (g + 8u) * 8u + 2u * t]      = __float_as_uint(s_cr[2]);
    out_band_ok[1 * 128 + (g + 8u) * 8u + 2u * t + 1u] = __float_as_uint(s_cr[3]);
    out_band_ok[2 * 128 + g * 8u + 2u * t]             = __float_as_uint(s_ll[0]);
    out_band_ok[2 * 128 + g * 8u + 2u * t + 1u]        = __float_as_uint(s_ll[1]);
    out_band_ok[2 * 128 + (g + 8u) * 8u + 2u * t]      = __float_as_uint(s_ll[2]);
    out_band_ok[2 * 128 + (g + 8u) * 8u + 2u * t + 1u] = __float_as_uint(s_ll[3]);
}

// Probe 2: Real SM89 Magic-Grid boundary crossing & pure-FP32 compact_rtz4 hardware test
__global__ void probe_magic_and_rtz4(
    const float* in_s, const int* in_anc, const int* in_neg,
    uint32_t* out_old, uint32_t* out_new, int n_magic,
    const float* rtz_a, const float* rtz_b, const float* rtz_c, const float* rtz_d,
    uint32_t* out_rtz, int n_rtz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_magic) {
        const float s = in_s[i];
        const int anc = in_anc[i];
        const bool neg = in_neg[i] != 0;
        const float m_old = ldexpf(3.0f, anc - 3);
        const float g_old = neg ? __fsub_rn(__fadd_ru(s, m_old), m_old)
                                : __fsub_rn(__fadd_rd(s, m_old), m_old);
        const float g_new = magic_peel_signed(s, uint32_t(anc + 125) << 23, neg);
        out_old[i] = __float_as_uint(g_old);
        out_new[i] = __float_as_uint(g_new);
    }
    if (i < n_rtz) {
        out_rtz[i] = compact_rtz4(rtz_a[i], rtz_b[i], rtz_c[i], rtz_d[i]);
    }
}

// =========================================================================
// MICROBENCH KERNEL M0: Pure 32x HMMA.16816.F32 + LDSM + cvt.e4m3x2 + H/L split + cp.async
// Measures true SM89 Tensor + unpack ceiling with real 21.5 KB double-buffered SMEM!
// =========================================================================
__global__ void __launch_bounds__(256, 2) m0_hmma8_unpack(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    uint32_t* __restrict__ out_sink) {
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const auto tc = single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const uint32_t smem_base = smem_addr(dyn_smem);
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE_HMMA) + kline;

    const unsigned row_a = wr * 16u + (lane & 15u);
    const uint32_t qa = 32u * row_a + (((lane >> 4) << 4) ^ ((row_a & 4u) << 2));
    const unsigned col_b = wc * 32u + (lane & 7u);
    const uint32_t qb = 32u * col_b + ((((lane >> 3) & 1u) << 4) ^ ((col_b & 4u) << 2));

    auto issue_raw = [&](const uint8_t* base, uint32_t stage_off) {
        cp_async16_ca(smem_base + stage_off + side * 2048u + kline, base);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue_raw(panel_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float acc[4][4] = {};
    const uint8_t* next_ptr = panel_base + STRIDE_HMMA;
#pragma unroll 1
    for (int s = 0; s < 128; ++s) {
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES;
        if (s < 127) issue_raw(next_ptr, nxt_off);
        next_ptr += STRIDE_HMMA;

        const uint32_t cur_b = smem_base + cur_off;
        uint32_t ra[4];
        ldsm_x4(ra, cur_b + A_RAW_OFF + qa);
        uint32_t af0[4], af1[4], ah0[4], al0[4], ah1[4], al1[4];
        cvt_e4m3x4_to_2f16x2(ra[0], af0[0], af0[2]);
        cvt_e4m3x4_to_2f16x2(ra[1], af0[1], af0[3]);
        cvt_e4m3x4_to_2f16x2(ra[2], af1[0], af1[2]);
        cvt_e4m3x4_to_2f16x2(ra[3], af1[1], af1[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            split_hl_e10(af0[i], ah0[i], al0[i]);
            split_hl_e10(af1[i], ah1[i], al1[i]);
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t rb[2], bf0[2], bf1[2], bh0[2], bl0[2], bh1[2], bl1[2];
            ldsm_x2(rb, cur_b + B_RAW_OFF + qb + 256u * unsigned(j));
            cvt_e4m3x4_to_2f16x2(rb[0], bf0[0], bf0[1]);
            cvt_e4m3x4_to_2f16x2(rb[1], bf1[0], bf1[1]);
            split_hl_e10(bf0[0], bh0[0], bl0[0]); split_hl_e10(bf0[1], bh0[1], bl0[1]);
            split_hl_e10(bf1[0], bh1[0], bl1[0]); split_hl_e10(bf1[1], bh1[1], bl1[1]);
            float shh[4] = {}, scr[4] = {}, sll[4] = {};
            hmma_16816_f32(ah0, bh0, shh); hmma_16816_f32(ah1, bh1, shh);
            hmma_16816_f32(ah0, bl0, scr); hmma_16816_f32(ah1, bl1, scr);
            hmma_16816_f32(al0, bh0, scr); hmma_16816_f32(al1, bh1, scr);
            hmma_16816_f32(al0, bl0, sll); hmma_16816_f32(al1, bl1, sll);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] = __fadd_rn(acc[j][i], __fadd_rn(shh[i], __fadd_rn(scr[i], sll[i])));
        }
        if (s < 127) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
    uint32_t h = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) h ^= __float_as_uint(acc[j][i]);
    if (h == 0xdeadbeefu) out_sink[cta] = h;
}

// =========================================================================
// COMPLETE BIT-EXACT ASTRA-HMMA e_cut=10 KERNEL TEMPLATE
//   - ENABLE_COLD = false -> M1_HMMA_E10_HOT (measures pure hot-loop speed without cold branch)
//   - ENABLE_COLD = true, MIN_BLOCKS = 2 -> M2_HMMA_E10_FULL_2CTA (bit-exact, 2 CTA/SM)
//   - ENABLE_COLD = true, MIN_BLOCKS = 3 -> M3_HMMA_E10_FULL_3CTA (bit-exact, 3 CTA/SM)
//   - TELEMETRY = true -> collects real GPU warp cold-path trigger statistics!
// =========================================================================
struct WarpTelemetry {
    unsigned long long total_accs;
    unsigned long long acc_cold;
    unsigned long long acc_tiny;
    unsigned long long acc_clip1;
    unsigned long long acc_clip2p;
    unsigned long long total_warp_j;
    unsigned long long warp_j_cold_any;
    unsigned long long warp_j_cold_lanes;
    unsigned long long warp_j_clip1_any;
    unsigned long long warp_j_ll_nz;
    unsigned long long total_warp_step;
    unsigned long long warp_step_cold_any;
};

template<bool ENABLE_COLD, int MIN_BLOCKS, bool WRITE_OUT, bool TELEMETRY>
__global__ void __launch_bounds__(256, MIN_BLOCKS) astra_hmma_e10_kernel(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint8_t* __restrict__ raw_a,
    const uint8_t* __restrict__ raw_b,
    uint32_t* __restrict__ out_mat,     // optional: [num_ctas][64][64] exact FP32 bit output for gate
    unsigned num_ctas,
    WarpTelemetry* __restrict__ telem) {
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    const unsigned cta = blockIdx.x;
    if (cta >= num_ctas) return;

    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
    const bool load_s1 = !(kline & 1024u);
    const unsigned r_dp = tx & 63u;

    const auto tc = single_pass_tile(cta);
    const unsigned tile = side ? tc.col : tc.row;
    const uint32_t smem_base = smem_addr(dyn_smem);
    const uint8_t* panel_base = (side ? pack_b : pack_a) + size_t(tile) * (128u * STRIDE_HMMA) + kline;

    const unsigned row0 = wr * 16u + g;
    const unsigned col0 = wc * 32u + 2u * t;
    const unsigned row_a_ld = wr * 16u + (lane & 15u);
    const uint32_t qa = 32u * row_a_ld + (((lane >> 4) << 4) ^ ((row_a_ld & 4u) << 2));
    const unsigned col_b_ld = wc * 32u + (lane & 7u);
    const uint32_t qb = 32u * col_b_ld + ((((lane >> 3) & 1u) << 4) ^ ((col_b_ld & 4u) << 2));

    const uint32_t s1_dst = A_S1_OFF + side * 1024u + kline;
    const uint32_t dp_dst = A_DP_OFF + side * 256u + 4u * r_dp;
    const unsigned dp_src_off = 5120u + 4u * r_dp - kline; // exact offset from panel_base

    auto issue_stage = [&](const uint8_t* base, uint32_t stage_off) {
        const uint32_t sb = smem_base + stage_off;
        cp_async16_ca(sb + A_RAW_OFF + side * 2048u + kline, base);
        cp_async16_ca(sb + A_E5_OFF  + side * 2048u + kline, base + 2048u);
        if (load_s1) cp_async16_ca(sb + s1_dst, base + 4096u);
        else         cp_async4_ca(sb + dp_dst, base + dp_src_off);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue_stage(panel_base, 0u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    uint32_t prev[4][4] = {};
    uint32_t d15_bad = 0u;
    const uint8_t* next_ptr = panel_base + STRIDE_HMMA;

    // Local telemetry accumulators (only compiled when TELEMETRY==true)
    unsigned long long lt_accs=0, lt_cold=0, lt_tiny=0, lt_c1=0, lt_c2p=0;
    unsigned long long lt_wj=0, lt_wj_cold=0, lt_wj_lanes=0, lt_wj_c1=0, lt_wj_ll=0;
    unsigned long long lt_ws=0, lt_ws_cold=0;

#pragma unroll 1
    for (int s = 0; s < 128; ++s) {
        const uint32_t cur_off = (s & 1) ? STAGE_BYTES : 0u;
        const uint32_t nxt_off = (s & 1) ? 0u : STAGE_BYTES;
        if (s < 127) issue_stage(next_ptr, nxt_off);
        next_ptr += STRIDE_HMMA;

        const uint32_t cur_b = smem_base + cur_off;

        // 1. Anchor E5M2 QMMA x 4 (all 4 j-tiles upfront)
        uint32_t a_e5[4];
        ldsm_x4(a_e5, cur_b + A_E5_OFF + qa);
        uint32_t tops[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b_e5[2];
            ldsm_x2(b_e5, cur_b + B_E5_OFF + qb + 256u * unsigned(j));
            float ea[4] = {};
            e5m2_qmma(a_e5, b_e5, ea);
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(tops[j][0]) : "r"(__float_as_uint(ea[0])), "r"(__float_as_uint(ea[1])));
            asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(tops[j][1]) : "r"(__float_as_uint(ea[2])), "r"(__float_as_uint(ea[3])));
        }

        if constexpr (ENABLE_COLD) {
            const uint32_t m_tops = min_f16x2(
                min_f16x2(min_f16x2(tops[0][0], tops[0][1]), min_f16x2(tops[1][0], tops[1][1])),
                min_f16x2(min_f16x2(tops[2][0], tops[2][1]), min_f16x2(tops[3][0], tops[3][1])));
            uint32_t any_fb;
            asm("{ .reg .pred f0,f1,f; .reg .b32 th;\n\t"
                "mov.b32 th,0x3c003c00;\n\t"
                "setp.lt.f16x2 f0|f1,%1,th;\n\t"
                "or.pred f,f0,f1;\n\t"
                "vote.sync.any.pred f,f,0xffffffff;\n\t"
                "selp.u32 %0,1,0,f; }"
                : "=r"(any_fb) : "r"(m_tops));
            if (__builtin_expect(any_fb != 0u, 0)) {
                patch_e5m2_tops_smem(cur_b, row0, col0,
                    tops[0][0], tops[0][1], tops[1][0], tops[1][1],
                    tops[2][0], tops[2][1], tops[3][0], tops[3][1], d15_bad);
            }
        }

        // 2. Load & unpack A raw_e4m3 ONCE for all 4 j-tiles!
        uint32_t ra[4], af0[4], af1[4], ah0[4], al0[4], ah1[4], al1[4];
        ldsm_x4(ra, cur_b + A_RAW_OFF + qa);
        cvt_e4m3x4_to_2f16x2(ra[0], af0[0], af0[2]);
        cvt_e4m3x4_to_2f16x2(ra[1], af0[1], af0[3]);
        cvt_e4m3x4_to_2f16x2(ra[2], af1[0], af1[2]);
        cvt_e4m3x4_to_2f16x2(ra[3], af1[1], af1[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            split_hl_e10(af0[i], ah0[i], al0[i]);
            split_hl_e10(af1[i], ah1[i], al1[i]);
        }

        // Load A S1 planes (r0, r1) once across j=0..3
        const uint4 ap0 = *reinterpret_cast<const uint4*>(dyn_smem + cur_off + A_S1_OFF + 16u * row0);
        const uint4 ap1 = *reinterpret_cast<const uint4*>(dyn_smem + cur_off + A_S1_OFF + 16u * (row0 + 8u));
        const uint32_t da_dp0 = cur_b + A_DP_OFF + 4u * row0;
        const uint32_t da_dp1 = da_dp0 + 32u;

        bool step_any_cold = false;

        // 3. Process j = 0..3: 8 HMMA.16816.F32 + N9 mask + Signed Magic-Grid + compact_rtz4
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t rb[2], bf0[2], bf1[2], bh0[2], bl0[2], bh1[2], bl1[2];
            ldsm_x2(rb, cur_b + B_RAW_OFF + qb + 256u * unsigned(j));
            cvt_e4m3x4_to_2f16x2(rb[0], bf0[0], bf0[1]);
            cvt_e4m3x4_to_2f16x2(rb[1], bf1[0], bf1[1]);
            split_hl_e10(bf0[0], bh0[0], bl0[0]); split_hl_e10(bf0[1], bh0[1], bl0[1]);
            split_hl_e10(bf1[0], bh1[0], bl1[0]); split_hl_e10(bf1[1], bh1[1], bl1[1]);

            float shh[4] = {}, scr[4] = {}, sll[4] = {};
            hmma_16816_f32(ah0, bh0, shh); hmma_16816_f32(ah1, bh1, shh);
            hmma_16816_f32(ah0, bl0, scr); hmma_16816_f32(ah1, bl1, scr);
            hmma_16816_f32(al0, bh0, scr); hmma_16816_f32(al1, bh1, scr);
            hmma_16816_f32(al0, bl0, sll); hmma_16816_f32(al1, bl1, sll);

            const unsigned col_j = col0 + 8u * unsigned(j);
            const uint4 bp0 = *reinterpret_cast<const uint4*>(dyn_smem + cur_off + B_S1_OFF + 16u * col_j);
            const uint4 bp1 = *reinterpret_cast<const uint4*>(dyn_smem + cur_off + B_S1_OFF + 16u * (col_j + 1u));
            const uint32_t db_dp0 = cur_b + B_DP_OFF + 4u * col_j;
            const uint32_t db_dp1 = db_dp0 + 4u;

            bool j_lane_cold = false;
            bool j_lane_c1 = false;
            bool j_lane_ll = (sll[0] != 0.0f || sll[1] != 0.0f || sll[2] != 0.0f || sll[3] != 0.0f);

            auto epilogue_pair = [&](int r_idx, const uint4& ap, uint32_t da_dp, uint32_t tpair,
                                     uint32_t& p0, uint32_t& p1,
                                     float hh0, float cr0, float ll0,
                                     float hh1, float cr1, float ll1) {
                uint32_t pair;
                asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
                const uint32_t cut = (tpair >> 3) + 0x3e003e00u;
                uint32_t mx;
                asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx) : "r"(pair), "r"(cut));
                const uint32_t m_mag0 = ((mx & 0x7f80u) << 16) - 0x01000000u;
                const uint32_t m_mag1 = (mx & 0x7f800000u) - 0x01000000u;

                uint32_t m0, m1;
                pending_pair_n9_unscaled(ap, bp0, bp1, pair, da_dp, db_dp0, db_dp1, m0, m1, d15_bad);

                const uint32_t sx0 = ap.w ^ bp0.w;
                const uint32_t sx1 = ap.w ^ bp1.w;
                const uint32_t tm0 = ap.z | bp0.z;
                const uint32_t tm1 = ap.z | bp1.z;
                const uint32_t mc0 = (m0 & (m0 - 1u)) | tm0;
                const uint32_t mc1 = (m1 & (m1 - 1u)) | tm1;

                if constexpr (TELEMETRY) {
                    lt_accs += 2;
                    if (mc0) lt_cold++;
                    if (mc1) lt_cold++;
                    if (tm0) lt_tiny++;
                    if (tm1) lt_tiny++;
                    if (m0 && !(m0 & (m0 - 1u))) { lt_c1++; j_lane_c1 = true; }
                    if (m1 && !(m1 & (m1 - 1u))) { lt_c1++; j_lane_c1 = true; }
                    if (m0 & (m0 - 1u)) lt_c2p++;
                    if (m1 & (m1 - 1u)) lt_c2p++;
                    if (mc0 | mc1) j_lane_cold = true;
                }

                // === HOT PATH: 100% branchless FP32 Magic-Grid + 21-FADD compact_rtz4 (0 BSSY/BSYNC!) ===
                const float pt0 = trunc_prev_fp32(p0, m_mag0);
                const float pt1 = trunc_prev_fp32(p1, m_mag1);
                const uint32_t neg0 = m0 & sx0;
                const uint32_t neg1 = m1 & sx1;
                const uint32_t en_cr0 = (m0 != 0u && m_mag0 >= 0x48800000u) ? 1u : 0u;
                const uint32_t en_cr1 = (m1 != 0u && m_mag1 >= 0x48800000u) ? 1u : 0u;
                const float cr0_p = magic_peel_branchless(cr0, m_mag0, en_cr0, neg0);
                const float ll0_p = magic_peel_branchless(ll0, m_mag0, m0,     neg0);
                const float cr1_p = magic_peel_branchless(cr1, m_mag1, en_cr1, neg1);
                const float ll1_p = magic_peel_branchless(ll1, m_mag1, m1,     neg1);
                uint32_t out0 = compact_rtz4(hh0, pt0, cr0_p, ll0_p);
                uint32_t out1 = compact_rtz4(hh1, pt1, cr1_p, ll1_p);

                if constexpr (ENABLE_COLD) {
                    if (__builtin_expect((mc0 | mc1) != 0u, 0)) {
                        const unsigned rr = row0 + (r_idx ? 8u : 0u);
                        const uint32_t a_row = cur_b + A_RAW_OFF + 32u * rr;
                        const unsigned r_sw = (rr & 4u) << 2;
                        if (mc0) {
                            const uint2 r = cold_onehot_epilogue(
                                a_row, r_sw, cur_b + B_RAW_OFF + 32u * col_j,
                                (col_j & 4u) << 2, m0, tm0, m_mag0, hh0, pt0, cr0, ll0);
                            out0 = r.x;
                            d15_bad |= r.y;
                        }
                        if (mc1) {
                            const uint2 r = cold_onehot_epilogue(
                                a_row, r_sw, cur_b + B_RAW_OFF + 32u * (col_j + 1u),
                                ((col_j + 1u) & 4u) << 2, m1, tm1, m_mag1, hh1, pt1, cr1, ll1);
                            out1 = r.x;
                            d15_bad |= r.y;
                        }
                    }
                }
                p0 = out0;
                p1 = out1;
            };

            epilogue_pair(0, ap0, da_dp0, tops[j][0], prev[j][0], prev[j][1],
                          shh[0], scr[0], sll[0], shh[1], scr[1], sll[1]);
            epilogue_pair(1, ap1, da_dp1, tops[j][1], prev[j][2], prev[j][3],
                          shh[2], scr[2], sll[2], shh[3], scr[3], sll[3]);

            if constexpr (TELEMETRY) {
                const uint32_t b_cold = __ballot_sync(0xffffffffu, j_lane_cold);
                const uint32_t b_c1   = __ballot_sync(0xffffffffu, j_lane_c1);
                const uint32_t b_ll   = __ballot_sync(0xffffffffu, j_lane_ll);
                if (b_cold) step_any_cold = true;
                if (lane == 0u) {
                    lt_wj++;
                    if (b_cold) { lt_wj_cold++; lt_wj_lanes += __popc(b_cold); }
                    if (b_c1) lt_wj_c1++;
                    if (b_ll) lt_wj_ll++;
                }
            }
        } // for j

        if constexpr (TELEMETRY) {
            if (lane == 0u) {
                lt_ws++;
                if (step_any_cold) lt_ws_cold++;
            }
        }

        if (s < 127) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    } // for s

    if constexpr (ENABLE_COLD) {
        const uint32_t bad = __ballot_sync(0xffffffffu, d15_bad != 0u);
        if (__builtin_expect(bad != 0u, 0)) {
            hmma_repair_d15(prev, raw_a, raw_b, tc.row, tc.col, wr, wc, lane, bad);
        }
    }

    if constexpr (TELEMETRY) {
        atomicAdd(&telem->total_accs, lt_accs);
        atomicAdd(&telem->acc_cold, lt_cold);
        atomicAdd(&telem->acc_tiny, lt_tiny);
        atomicAdd(&telem->acc_clip1, lt_c1);
        atomicAdd(&telem->acc_clip2p, lt_c2p);
        if (lane == 0u) {
            atomicAdd(&telem->total_warp_j, lt_wj);
            atomicAdd(&telem->warp_j_cold_any, lt_wj_cold);
            atomicAdd(&telem->warp_j_cold_lanes, lt_wj_lanes);
            atomicAdd(&telem->warp_j_clip1_any, lt_wj_c1);
            atomicAdd(&telem->warp_j_ll_nz, lt_wj_ll);
            atomicAdd(&telem->total_warp_step, lt_ws);
            atomicAdd(&telem->warp_step_cold_any, lt_ws_cold);
        }
    }

    if constexpr (WRITE_OUT) {
        uint32_t* const base_out = out_mat + size_t(cta) * 4096u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned c = col0 + 8u * unsigned(j);
            base_out[row0 * 64u + c]             = prev[j][0];
            base_out[row0 * 64u + c + 1u]        = prev[j][1];
            base_out[(row0 + 8u) * 64u + c]      = prev[j][2];
            base_out[(row0 + 8u) * 64u + c + 1u] = prev[j][3];
        }
    } else {
        uint32_t h = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) h ^= prev[j][i];
        if (h == 0xdeadbeefu && out_mat) out_mat[cta] = h;
    }
}

} // namespace hmma

// =========================================================================
// Host RNG & Distributions (Pearl-dist & Adversarial Stress-dist)
// =========================================================================
struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
};

static uint8_t sample_pearl_fp8(XorShift32& rng) {
    const uint32_t r = rng.next();
    const uint32_t p = r % 100000u;
    const uint32_t sign = (r >> 31) << 7;
    const uint32_t m = (r >> 20) & 7u;
    uint32_t exp = 13u;
    if (p < 10u) { exp = (r >> 16) & 3u; return uint8_t(sign | (exp << 3) | m); }
    else if (p < 4760u)  exp = 4u;
    else if (p < 5120u)  exp = 5u + ((r >> 16) & 3u);
    else if (p < 6180u)  exp = 9u;
    else if (p < 12380u) exp = 10u;
    else if (p < 24460u) exp = 11u;
    else if (p < 46460u) exp = 12u;
    else if (p < 79010u) exp = 13u;
    else if (p < 99600u) exp = 14u;
    else                 exp = 15u;
    uint32_t mm = (exp == 15u && m == 7u) ? 6u : m;
    return uint8_t(sign | (exp << 3) | mm);
}

static uint8_t sample_stress_fp8(XorShift32& rng) {
    const uint32_t r = rng.next();
    const uint32_t sign = (r >> 31) << 7;
    const uint32_t mode = (r >> 27) & 15u;
    uint32_t exp, m = (r >> 20) & 7u;
    if (mode < 2u) exp = (r >> 16) & 3u;
    else if (mode == 2u) exp = 15u;
    else if (mode == 3u) exp = 10u;
    else if (mode == 4u) exp = 9u;
    else if (mode == 5u) exp = 4u;
    else exp = (r >> 12) % 16u;
    if (exp == 15u && m == 7u) m = 6u;
    return uint8_t(sign | (exp << 3) | m);
}

static uint32_t f2u_h(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float u2f_h(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static void print_kernel_res(const char* name, const void* func, size_t dyn_smem) {
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, func));
    if (dyn_smem > 0) {
        CK(cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem)));
    }
    int max_blk = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, func, 256, dyn_smem));
    std::printf("[HMMA_RESOURCE] kernel=%-24s regs=%3d smem=%5zu (static=%5zu dyn=%5zu) local=%3zu max_blocks_per_sm=%d\n",
                name, attr.numRegs, attr.sharedSizeBytes + dyn_smem, attr.sharedSizeBytes, dyn_smem,
                attr.localSizeBytes, max_blk);
}

static void run_hw_proofs() {
    // 1. Hardware HMMA.16816.F32 counterexample & 23-bit exactness probe
    uint32_t *d_e8 = nullptr, *d_e10 = nullptr, *d_bands = nullptr;
    CK(cudaMalloc(&d_e8, 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_e10, 4 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_bands, 3 * 128 * sizeof(uint32_t)));
    hmma::probe_hmma_exact_hw<<<1, 32>>>(d_e8, d_e10, d_bands);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    uint32_t h_e8[2], h_e10[4], h_bands[3 * 128];
    CK(cudaMemcpy(h_e8, d_e8, sizeof(h_e8), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_e10, d_e10, sizeof(h_e10), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_bands, d_bands, sizeof(h_bands), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_e8)); CK(cudaFree(d_e10)); CK(cudaFree(d_bands));

    // Exact B200 reference for user's counterexample
    uint8_t ca[32], cb[32];
    for (int k = 0; k < 7; ++k)  { ca[k] = mk_e4m3(0, 15, 6); cb[k] = mk_e4m3(0, 15, 6); }
    for (int k = 7; k < 32; ++k) { ca[k] = mk_e4m3(0, 8, 1);  cb[k] = mk_e4m3(0, 8, 1); }
    const uint32_t ref_ce = b200_step_host(ca, cb, f2u_h(-1404928.0f));
    std::printf("[HMMA_HW_CE] User 25b HH counterexample (7*448^2 + 25*2.25^2, prev=-1404928):\n");
    std::printf("  Oracle ref   = %08x (%.6f)\n", ref_ce, u2f_h(ref_ce));
    std::printf("  SM89 e_cut=8 = hh:%08x(%.4f) -> out:%08x(%.6f) [%s]\n",
                h_e8[0], u2f_h(h_e8[0]), h_e8[1], u2f_h(h_e8[1]),
                (h_e8[1] != ref_ce ? "CONFIRMED FAIL ON SILICON" : "UNEXPECTED"));
    std::printf("  SM89 e_cut=10= hh:%08x(%.4f) cr:%08x(%.4f) ll:%08x(%.4f) -> out:%08x(%.6f) [%s]\n",
                h_e10[0], u2f_h(h_e10[0]), h_e10[1], u2f_h(h_e10[1]), h_e10[2], u2f_h(h_e10[2]),
                h_e10[3], u2f_h(h_e10[3]), (h_e10[3] == ref_ce ? "EXACT PASS ON SILICON" : "FAIL"));
    req(h_e8[1] != ref_ce, "Expected e_cut=8 to fail counterexample on SM89");
    req(h_e10[3] == ref_ce, "e_cut=10 failed counterexample on SM89");

    // Verify all 128 cells x 3 bands (H*H, H*L+L*H, L*L) bit-exact vs double oracle!
    int band_errs = 0;
    for (unsigned r = 0; r < 16u; ++r) {
        for (unsigned c = 0; c < 8u; ++c) {
            double r_hh = 0.0, r_cr = 0.0, r_ll = 0.0;
            for (unsigned k = 0; k < 32u; ++k) {
                uint8_t va = (r == 0u) ? ((k < 7u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 8, 1))
                           : (r == 1u) ? ((k < 31u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 10, 1))
                           : (r == 2u) ? ((k < 31u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 10, 1))
                           : (r == 3u) ? ((k < 31u) ? mk_e4m3(0, 9, 7)  : mk_e4m3(0, 4, 1))
                           : mk_e4m3((r + k) & 1, 4 + ((r * 3 + k) % 12), (r + k * 5) & 6);
                uint8_t vb = (c == 0u) ? ((k < 7u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 8, 1))
                           : (c == 1u) ? ((k < 31u) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 10, 1))
                           : (c == 2u) ? ((k < 31u) ? mk_e4m3(0, 9, 7)  : mk_e4m3(0, 4, 1))
                           : (c == 3u) ? ((k < 31u) ? mk_e4m3(0, 9, 7)  : mk_e4m3(0, 4, 1))
                           : mk_e4m3((c + k) & 1, 4 + ((c * 5 + k) % 12), (c + k * 3) & 6);
                const int ea = (va >> 3) & 15, eb = (vb >> 3) & 15;
                if (ea < 4 || eb < 4) continue;
                const double p = double(fp8_e4m3_to_f32(va)) * double(fp8_e4m3_to_f32(vb));
                if (ea >= 10 && eb >= 10) r_hh += p;
                else if (ea >= 10 || eb >= 10) r_cr += p;
                else r_ll += p;
            }
            const unsigned idx = r * 8u + c;
            if (h_bands[0 * 128 + idx] != f2u_h(float(r_hh))) band_errs++;
            if (h_bands[1 * 128 + idx] != f2u_h(float(r_cr))) band_errs++;
            if (h_bands[2 * 128 + idx] != f2u_h(float(r_ll))) band_errs++;
        }
    }
    std::printf("[HMMA_HW_23B] SM89 HMMA.16816.F32 + LDSM + cvt.e4m3x2 3-band exactness (384 accs incl 23b worst-case): errors=%d PASS\n", band_errs);
    req(band_errs == 0, "SM89 HMMA.16816.F32 23-bit exactness failed!");

    // 2. Hardware Magic-Grid boundary crossing & pure-FP32 compact_rtz4 probe
    std::vector<float> h_s;
    std::vector<int> h_anc, h_neg;
    std::vector<uint32_t> h_magic_ref;
    for (int anc = 0; anc <= 25; ++anc) {
        const double grid = std::ldexp(1.0, anc - 25);
        const double hlim = std::ldexp(1.0, anc - 3);
        const double flim = std::ldexp(1.0, anc - 2);
        const double vals[] = {
            hlim - 0.5*grid, hlim + 0.5*grid, hlim + 1.5*grid,
            flim - 1.5*grid, flim - 0.5*grid,
            -hlim + 0.5*grid, -hlim - 0.5*grid, -hlim - 1.5*grid,
            -flim + 1.5*grid, -flim + 0.5*grid,
            0.5*grid, -0.5*grid, 0.25*grid, -0.25*grid, grid, -grid, 0.0
        };
        for (double v : vals) {
            float sf = float(v);
            if (double(sf) != v) continue;
            for (int neg = 0; neg <= 1; ++neg) {
                const double ex = neg ? std::ceil(v / grid) * grid : std::floor(v / grid) * grid;
                h_s.push_back(sf);
                h_anc.push_back(anc);
                h_neg.push_back(neg);
                h_magic_ref.push_back(f2u_h(float(ex)));
            }
        }
    }
    const int n_magic = int(h_s.size());

    const int n_rtz = 65536;
    std::vector<float> ra(n_rtz), rb(n_rtz), rc(n_rtz), rd(n_rtz);
    std::vector<uint32_t> rtz_ref(n_rtz);
    XorShift32 rng(0x20261231u);
    for (int i = 0; i < n_rtz; ++i) {
        uint8_t ta[32], tb[32];
        for (int k = 0; k < 32; ++k) { ta[k] = sample_stress_fp8(rng); tb[k] = sample_stress_fp8(rng); }
        double dh = 0, dc = 0, dl = 0;
        int top = -139;
        for (int k = 0; k < 32; ++k) {
            int ea = (ta[k] >> 3) & 15, eb = (tb[k] >> 3) & 15;
            if (ea < 4 || eb < 4) { ta[k] = mk_e4m3(0, 10, 0); tb[k] = mk_e4m3(0, 10, 0); ea = 10; eb = 10; }
            int ep = (ea - 1) + (eb - 1) - 12;
            if (ep > top) top = ep;
            double p = double(fp8_e4m3_to_f32(ta[k])) * double(fp8_e4m3_to_f32(tb[k]));
            if (ea >= 10 && eb >= 10) dh += p; else if (ea >= 10 || eb >= 10) dc += p; else dl += p;
        }
        // Create grid-aligned terms with forced cancellation
        const int anchor = std::min(25, std::max(top, 12 + int(rng.next() % 10u)));
        const double grid = std::ldexp(1.0, anchor - 25);
        const double p_base = (i & 1) ? -dh : -(dh + dc);
        float pf = float(p_base);
        uint32_t pu = f2u_h(pf);
        if (pu & 0x7fffffffu) {
            int ec = int((pu >> 23) & 255u) - 127;
            int drop = anchor - ec - 2;
            if (drop >= 24) pu = 0u; else if (drop > 0) pu &= (~0u << drop);
        }
        pf = u2f_h(pu);
        // Quantize dc and dl to grid so all 4 are grid-aligned B200 terms
        const float f_hh = float(std::trunc(dh / grid) * grid);
        const float f_cr = float(std::trunc(dc / grid) * grid);
        const float f_ll = float(std::trunc(dl / grid) * grid);
        ra[i] = f_hh; rb[i] = pf; rc[i] = f_cr; rd[i] = f_ll;
        // Exact sum in int64 grid units -> exact RTZ float!
        const int64_t gsum = int64_t(std::llround(double(f_hh) / grid))
                           + int64_t(std::llround(double(pf) / grid))
                           + int64_t(std::llround(double(f_cr) / grid))
                           + int64_t(std::llround(double(f_ll) / grid));
        if (gsum == 0) {
            rtz_ref[i] = 0u;
        } else {
            const bool neg = gsum < 0;
            const uint64_t mag = neg ? uint64_t(-gsum) : uint64_t(gsum);
            int msb = 63; while (msb > 0 && !((mag >> msb) & 1ull)) --msb;
            const int ev = msb + (anchor - 25);
            const uint32_t mant = (msb >= 23) ? uint32_t((mag >> (msb - 23)) & 0x7fffffu)
                                              : uint32_t((mag << (23 - msb)) & 0x7fffffu);
            rtz_ref[i] = (neg ? 0x80000000u : 0u) | (uint32_t(ev + 127) << 23) | mant;
        }
    }

    float *ds, *dra, *drb, *drc, *drd;
    int *danc, *dneg;
    uint32_t *dold, *dnew, *drtz;
    CK(cudaMalloc(&ds, n_magic * sizeof(float)));
    CK(cudaMalloc(&danc, n_magic * sizeof(int)));
    CK(cudaMalloc(&dneg, n_magic * sizeof(int)));
    CK(cudaMalloc(&dold, n_magic * sizeof(uint32_t)));
    CK(cudaMalloc(&dnew, n_magic * sizeof(uint32_t)));
    CK(cudaMalloc(&dra, n_rtz * sizeof(float)));
    CK(cudaMalloc(&drb, n_rtz * sizeof(float)));
    CK(cudaMalloc(&drc, n_rtz * sizeof(float)));
    CK(cudaMalloc(&drd, n_rtz * sizeof(float)));
    CK(cudaMalloc(&drtz, n_rtz * sizeof(uint32_t)));
    CK(cudaMemcpy(ds, h_s.data(), n_magic * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(danc, h_anc.data(), n_magic * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dneg, h_neg.data(), n_magic * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dra, ra.data(), n_rtz * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drb, rb.data(), n_rtz * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drc, rc.data(), n_rtz * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drd, rd.data(), n_rtz * sizeof(float), cudaMemcpyHostToDevice));

    const int n_max = std::max(n_magic, n_rtz);
    hmma::probe_magic_and_rtz4<<<(n_max + 255) / 256, 256>>>(
        ds, danc, dneg, dold, dnew, n_magic, dra, drb, drc, drd, drtz, n_rtz);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<uint32_t> h_old(n_magic), h_new(n_magic), h_rtz(n_rtz);
    CK(cudaMemcpy(h_old.data(), dold, n_magic * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_new.data(), dnew, n_magic * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_rtz.data(), drtz, n_rtz * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    int old_fail = 0, new_fail = 0, rtz_fail = 0;
    for (int i = 0; i < n_magic; ++i) {
        uint32_t r = h_magic_ref[i]; if (r == 0x80000000u) r = 0u;
        uint32_t o = h_old[i]; if (o == 0x80000000u) o = 0u;
        uint32_t n = h_new[i]; if (n == 0x80000000u) n = 0u;
        if (o != r) old_fail++;
        if (n != r) new_fail++;
    }
    for (int i = 0; i < n_rtz; ++i) {
        if (h_rtz[i] != rtz_ref[i]) rtz_fail++;
    }
    std::printf("[HMMA_HW_MAGIC] SM89 Magic-Grid boundary audit (n=%d): M_old_fails=%d | M_signed_fails=%d PASS\n",
                n_magic, old_fail, new_fail);
    std::printf("[HMMA_HW_RTZ4]  SM89 pure-FP32 compact_rtz4 (n=%d, 0 FP64): errors=%d PASS\n",
                n_rtz, rtz_fail);
    req(new_fail == 0, "M_signed failed on SM89!");
    req(rtz_fail == 0, "compact_rtz4 failed on SM89!");

    CK(cudaFree(ds)); CK(cudaFree(danc)); CK(cudaFree(dneg)); CK(cudaFree(dold)); CK(cudaFree(dnew));
    CK(cudaFree(dra)); CK(cudaFree(drb)); CK(cudaFree(drc)); CK(cudaFree(drd)); CK(cudaFree(drtz));
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    double pl_w = 0.0;
    const bool nvml_ok = nvml_wrap::init(dev, pl_w);
    std::printf("[HMMA_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
                nvml_ok ? "ON" : "OFF", pl_w);

    // 0. Print actual SM89 resource usage & occupancy for all 4 microbench kernels!
    print_kernel_res("hmma_pack_a", (const void*)hmma::hmma_pack<1600>, 0);
    print_kernel_res("hmma_pack_b", (const void*)hmma::hmma_pack<10240>, 0);
    print_kernel_res("M0_HMMA8_UNPACK", (const void*)hmma::m0_hmma8_unpack, hmma::SMEM_HMMA);
    print_kernel_res("M1_HMMA_E10_HOT", (const void*)hmma::astra_hmma_e10_kernel<false, 2, false, false>, hmma::SMEM_HMMA);
    print_kernel_res("M2_HMMA_E10_FULL_2CTA", (const void*)hmma::astra_hmma_e10_kernel<true, 2, false, false>, hmma::SMEM_HMMA);
    print_kernel_res("M3_HMMA_E10_FULL_3CTA", (const void*)hmma::astra_hmma_e10_kernel<true, 3, false, false>, hmma::SMEM_HMMA);
    print_kernel_res("M2_GATE_2CTA", (const void*)hmma::astra_hmma_e10_kernel<true, 2, true, false>, hmma::SMEM_HMMA);
    print_kernel_res("M3_GATE_3CTA", (const void*)hmma::astra_hmma_e10_kernel<true, 3, true, false>, hmma::SMEM_HMMA);

    // 1. Real SM89 silicon proofs (HH 25b counterexample, 23b HMMA exactness, Magic-Grid, compact_rtz4)
    run_hw_proofs();

    // 2. Allocate 1600x4096 A and 10240x4096 B raw + packed buffers (exact Pearl V4 shape!)
    const size_t raw_a_bytes = size_t(1600) * 4096u;
    const size_t raw_b_bytes = size_t(10240) * 4096u;
    const size_t pack_a_bytes = size_t(25) * 128u * hmma::STRIDE_HMMA;   // 16.4 MiB!
    const size_t pack_b_bytes = size_t(160) * 128u * hmma::STRIDE_HMMA;  // 105.0 MiB!
    std::printf("[HMMA_MEM] panel=5376 B/side (-43.2%% vs R256 9472 B) | SMEM=%zu B (21.0 KiB) | packA=%.2f MiB | packB=%.2f MiB\n",
                hmma::SMEM_HMMA, pack_a_bytes / (1024.0 * 1024.0), pack_b_bytes / (1024.0 * 1024.0));

    std::vector<uint8_t> h_a(raw_a_bytes), h_b(raw_b_bytes);
    uint8_t *d_raw_a = nullptr, *d_raw_b = nullptr, *d_pack_a = nullptr, *d_pack_b = nullptr;
    uint32_t* d_out = nullptr;
    hmma::WarpTelemetry* d_telem = nullptr;
    CK(cudaMalloc(&d_raw_a, raw_a_bytes));
    CK(cudaMalloc(&d_raw_b, raw_b_bytes));
    CK(cudaMalloc(&d_pack_a, pack_a_bytes));
    CK(cudaMalloc(&d_pack_b, pack_b_bytes));
    CK(cudaMalloc(&d_out, 16u * 4096u * sizeof(uint32_t))); // 16 CTAs = 65,536 accs for exact gate
    CK(cudaMalloc(&d_telem, sizeof(hmma::WarpTelemetry)));

    auto run_gate = [&](const char* label, bool stress) {
        XorShift32 rng(stress ? 0x57E55001u : 0xBEA21001u);
        // Fill first 64 rows of A and first 1024 rows of B (covers 16 CTAs = 65,536 accs across K=4096!)
        for (size_t i = 0; i < size_t(64) * 4096u; ++i)
            h_a[i] = stress ? sample_stress_fp8(rng) : sample_pearl_fp8(rng);
        for (size_t i = 0; i < size_t(1024) * 4096u; ++i)
            h_b[i] = stress ? sample_stress_fp8(rng) : sample_pearl_fp8(rng);

        if (stress) {
            // Explicitly inject user's 25-bit HH counterexample into CTA 0 (row=0, col=0, K=4096)!
            // Step 0: accumulate -1404928.0f exactly using 7*(-448 * 448) + 25*0!
            for (int k = 0; k < 32; ++k) {
                h_a[0 * 4096 + k] = (k < 7) ? mk_e4m3(1, 15, 6) : 0u; // -448
                h_b[0 * 4096 + k] = (k < 7) ? mk_e4m3(0, 15, 6) : 0u; // +448
            }
            // Step 1: 7*(448*448) + 25*(2.25*2.25) -> exact HH = 1405054.5625, + prev(-1404928) = 126.5625!
            for (int k = 0; k < 32; ++k) {
                h_a[0 * 4096 + 32 + k] = (k < 7) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 8, 1);
                h_b[0 * 4096 + 32 + k] = (k < 7) ? mk_e4m3(0, 15, 6) : mk_e4m3(0, 8, 1);
            }
            // Steps 2..127: zeros so final output of (0,0) MUST be exact 126.5625 (0x42fd2000)!
            for (int k = 64; k < 4096; ++k) { h_a[0 * 4096 + k] = 0u; h_b[0 * 4096 + k] = 0u; }
        }

        CK(cudaMemcpy(d_raw_a, h_a.data(), size_t(64) * 4096u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_raw_b, h_b.data(), size_t(1024) * 4096u, cudaMemcpyHostToDevice));
        hmma::hmma_pack<1600><<<(1600u * 1024u + 255u) / 256u, 256>>>(d_raw_a, d_pack_a);
        hmma::hmma_pack<10240><<<(10240u * 1024u + 255u) / 256u, 256>>>(d_raw_b, d_pack_b);
        CK(cudaDeviceSynchronize());

        // Compute exact CPU B200 oracle for 4 CTAs (16,384 accumulators x 128 K32 steps = 2,097,152 exact steps!)
        const unsigned GATE_CTAS = 4u;
        std::vector<uint32_t> ref(GATE_CTAS * 4096u, 0u);
        for (unsigned cta = 0; cta < GATE_CTAS; ++cta) {
            const auto tc = single_pass_tile(cta);
            for (unsigned r = 0; r < 64u; ++r) {
                for (unsigned c = 0; c < 64u; ++c) {
                    const uint8_t* ra_p = &h_a[size_t(tc.row * 64u + r) * 4096u];
                    const uint8_t* rb_p = &h_b[size_t(tc.col * 64u + c) * 4096u];
                    uint32_t st = 0u;
                    for (unsigned ks = 0; ks < 128u; ++ks) {
                        st = b200_step_host(ra_p + ks * 32u, rb_p + ks * 32u, st);
                    }
                    ref[cta * 4096u + r * 64u + c] = st;
                }
            }
        }
        if (stress) {
            req(ref[0] == 0x42fd2000u, "Injected counterexample oracle should be 0x42fd2000 (126.5625)");
        }

        auto check_kernel = [&](const char* kname, auto kernel_fn) {
            CK(cudaMemset(d_out, 0, GATE_CTAS * 4096u * sizeof(uint32_t)));
            kernel_fn<<<GATE_CTAS, 256, hmma::SMEM_HMMA>>>(d_pack_a, d_pack_b, d_raw_a, d_raw_b, d_out, GATE_CTAS, nullptr);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            std::vector<uint32_t> got(GATE_CTAS * 4096u);
            CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            int diff = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != ref[i]) {
                    if (diff < 5) {
                        std::printf("  DIFF %s [%s] idx=%zu ref=%08x got=%08x\n", kname, label, i, ref[i], got[i]);
                    }
                    diff++;
                }
            }
            std::printf("[HMMA_GATE] input=%-7s arm=%-22s accs=%u (K=4096) diff_words=%d cell0=%08x %s\n",
                        label, kname, GATE_CTAS * 4096u, diff, got[0], diff == 0 ? "PASS" : "FAIL");
            req(diff == 0, "HMMA exact gate failed!");
        };
        check_kernel("M2_HMMA_E10_FULL_2CTA", hmma::astra_hmma_e10_kernel<true, 2, true, false>);
        check_kernel("M3_HMMA_E10_FULL_3CTA", hmma::astra_hmma_e10_kernel<true, 3, true, false>);
    };

    run_gate("stress", true);
    run_gate("regular", false);

    // 3. Populate FULL 1600x4096 A and 10240x4096 B with real Pearl-dist for Telemetry + Microbenchmark!
    {
        XorShift32 rng(0x12202026u);
        for (size_t i = 0; i < raw_a_bytes; ++i) h_a[i] = sample_pearl_fp8(rng);
        for (size_t i = 0; i < raw_b_bytes; ++i) h_b[i] = sample_pearl_fp8(rng);
        CK(cudaMemcpy(d_raw_a, h_a.data(), raw_a_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_raw_b, h_b.data(), raw_b_bytes, cudaMemcpyHostToDevice));
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        CK(cudaEventRecord(ev0));
        hmma::hmma_pack<1600><<<(1600u * 1024u + 255u) / 256u, 256>>>(d_raw_a, d_pack_a);
        CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1));
        float packA_ms = 0.0f; CK(cudaEventElapsedTime(&packA_ms, ev0, ev1));
        CK(cudaEventRecord(ev0));
        hmma::hmma_pack<10240><<<(10240u * 1024u + 255u) / 256u, 256>>>(d_raw_b, d_pack_b);
        CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1));
        float packB_ms = 0.0f; CK(cudaEventElapsedTime(&packB_ms, ev0, ev1));
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
        std::printf("[HMMA_PACK] packA_ms=%.4f packB_ms=%.4f\n", packA_ms, packB_ms);
    }

    // 4. Real GPU Correlated-Tile Warp Cold-Path Telemetry on FULL 4000-CTA Pearl-dist scan!
    {
        CK(cudaMemset(d_telem, 0, sizeof(hmma::WarpTelemetry)));
        CK(cudaFuncSetAttribute((const void*)hmma::astra_hmma_e10_kernel<true, 2, false, true>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(hmma::SMEM_HMMA)));
        hmma::astra_hmma_e10_kernel<true, 2, false, true><<<4000, 256, hmma::SMEM_HMMA>>>(
            d_pack_a, d_pack_b, d_raw_a, d_raw_b, nullptr, 4000u, d_telem);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        hmma::WarpTelemetry t{};
        CK(cudaMemcpy(&t, d_telem, sizeof(t), cudaMemcpyDeviceToHost));
        std::printf("[HMMA_WARP_TELEMETRY] Full 1600x10240x4096 Pearl-dist GPU telemetry (accs=%llu):\n", t.total_accs);
        std::printf("  Per-Acc:  cold=%.3f%% (tiny=%.3f%%, clip>=2=%.3f%%) | clip==1=%.3f%%\n",
                    100.0 * t.acc_cold / t.total_accs, 100.0 * t.acc_tiny / t.total_accs,
                    100.0 * t.acc_clip2p / t.total_accs, 100.0 * t.acc_clip1 / t.total_accs);
        std::printf("  Per-Warp (16x8 j-tile): cold_any=%.2f%% (avg_cold_lanes=%.2f/32) | clip1_any=%.2f%% | LL_nz=%.2f%%\n",
                    100.0 * t.warp_j_cold_any / t.total_warp_j,
                    t.warp_j_cold_any ? double(t.warp_j_cold_lanes) / t.warp_j_cold_any : 0.0,
                    100.0 * t.warp_j_clip1_any / t.total_warp_j,
                    100.0 * t.warp_j_ll_nz / t.total_warp_j);
        std::printf("  Per-Warp (16x32 step):  cold_any=%.2f%%\n",
                    100.0 * t.warp_step_cold_any / t.total_warp_step);
    }

    // 5. Real GPU Compute Microbenchmark (4000 CTAs x 256 threads x 128 K32 steps = 67.108864 GMac/scan)
    const double GMAC_PER_SCAN = 1600.0 * 10240.0 * 4096.0 / 1e9; // 67.108864 GMac -> /1e3 = 0.067108864 TMac
    const double TMAC_PER_SCAN = GMAC_PER_SCAN / 1000.0;
    std::printf("\n[HMMA_MICROBENCH] shape=1600x10240x4096 (%.6f TMac/scan), 12 warmup + 40 timed scans/arm, NVML=%s\n",
                TMAC_PER_SCAN, nvml_ok ? "ON" : "OFF");
    std::printf("%-24s | %8s | %9s | %7s | %7s | %9s | %10s\n",
                "ARM", "scan_ms", "scan_TMAC", "SM_MHz", "Power_W", "TMAC_perW", "cyc_per_K32");

    auto bench_arm = [&](const char* name, auto launch_fn) {
        for (int w = 0; w < 12; ++w) launch_fn();
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const int N_ITERS = 40;
        double sum_mhz = 0.0, sum_w = 0.0;
        int n_nvml = 0;
        CK(cudaEventRecord(e0));
        for (int it = 0; it < N_ITERS; ++it) {
            launch_fn();
            if ((it % 8) == 4 && nvml_ok) {
                double mhz = 0.0, pw = 0.0;
                nvml_wrap::sample(mhz, pw);
                if (mhz > 0.0) { sum_mhz += mhz; sum_w += pw; n_nvml++; }
            }
        }
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float total_ms = 0.0f;
        CK(cudaEventElapsedTime(&total_ms, e0, e1));
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        const double ms = double(total_ms) / N_ITERS;
        const double tmac = TMAC_PER_SCAN / (ms / 1000.0);
        const double avg_mhz = n_nvml ? (sum_mhz / n_nvml) : 0.0;
        const double avg_w   = n_nvml ? (sum_w / n_nvml) : 0.0;
        // Effective cycles per CTA K32 step per SM: (ms * 1e-3 * avg_mhz * 1e6 * sms) / (4000 * 128)
        const double cyc_k32 = (avg_mhz > 0.0)
            ? (ms * 1e3 * avg_mhz * prop.multiProcessorCount) / (4000.0 * 128.0)
            : 0.0;
        std::printf("%-24s | %8.4f | %9.4f | %7.1f | %7.2f | %9.5f | %10.1f\n",
                    name, ms, tmac, avg_mhz, avg_w, avg_w > 0.0 ? tmac / avg_w : 0.0, cyc_k32);
    };

    bench_arm("M0_HMMA8_UNPACK", [&]() {
        hmma::m0_hmma8_unpack<<<4000, 256, hmma::SMEM_HMMA>>>(d_pack_a, d_pack_b, d_out);
    });
    bench_arm("M1_HMMA_E10_HOT", [&]() {
        hmma::astra_hmma_e10_kernel<false, 2, false, false><<<4000, 256, hmma::SMEM_HMMA>>>(
            d_pack_a, d_pack_b, d_raw_a, d_raw_b, d_out, 4000u, nullptr);
    });
    bench_arm("M2_HMMA_E10_FULL_2CTA", [&]() {
        hmma::astra_hmma_e10_kernel<true, 2, false, false><<<4000, 256, hmma::SMEM_HMMA>>>(
            d_pack_a, d_pack_b, d_raw_a, d_raw_b, d_out, 4000u, nullptr);
    });
    bench_arm("M3_HMMA_E10_FULL_3CTA", [&]() {
        hmma::astra_hmma_e10_kernel<true, 3, false, false><<<4000, 256, hmma::SMEM_HMMA>>>(
            d_pack_a, d_pack_b, d_raw_a, d_raw_b, d_out, 4000u, nullptr);
    });

    std::printf("[HMMA_BENCH_DONE] PASS\n");
    nvml_wrap::shutdown();
    CK(cudaFree(d_raw_a)); CK(cudaFree(d_raw_b));
    CK(cudaFree(d_pack_a)); CK(cudaFree(d_pack_b));
    CK(cudaFree(d_out)); CK(cudaFree(d_telem));
    return 0;
}
