// SPDX-License-Identifier: ISC
// Included inside namespace v122.  z=0 is zero, otherwise z=ctz(|raw|)+1,
// saturated to 15 by v74. Preserve tiny and signs in the existing layout.
#pragma once
#ifdef __CUDACC__
__host__ __device__
#endif
inline void n9_planes(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                      uint32_t& n, uint32_t& x, uint32_t& dp) {
    n = (c & ~d) | (d & ~(b | c));   // 4..9
    dp = (c ^ d) & ~(b ^ d);         // 4,5,10,11
    x = dp & ~a;                     // 4,10
}

#if defined(__CUDACC__) && defined(ADA_V122_DEFINE_KERNELS)
// The previous sum is stored divided by 64. Compare the top 16 bits
// exactly at d=13/14/15. Current-group exponents alone give d <= 9.
// Keep the original EB6 warp-uniform shared-memory guard at d=14.
template<bool Fused>
__device__ __forceinline__ void pending_pair_n9(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t da_dp, uint32_t db_dp0, uint32_t db_dp1,
    uint32_t& mask0, uint32_t& mask1) {
#define N9_PREFIX \
    "{\n\t" \
    ".reg .b32 mag, cut, m0, m1, adp, bdp0, bdp1, t0, t1, r0, r1;\n\t" \
    ".reg .pred c0, c1, d0, d1, pd, pd_any, e0, e1;\n\t" \
    "abs.f16x2 mag, %2;\n\t" \
    "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t" \
    "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t" \
    "or.pred pd, d0, d1;\n\t" \
    "vote.sync.any.pred pd_any, pd, 0xffffffff;\n\t"
#define N9_SUFFIX \
    "@!pd_any bra N9_DONE;\n\t" \
    "ld.shared.u32 adp, [%9];\n\t" \
    "ld.shared.u32 bdp0, [%10];\n\t" \
    "ld.shared.u32 bdp1, [%11];\n\t" \
    "mov.b32 cut, 0x47804780; setp.ge.f16x2 e0|e1, mag, cut;\n\t" \
    "and.b32 t0, adp, bdp0;\n\t" \
    "and.b32 t1, adp, bdp1;\n\t" \
    "lop3.b32 r0, %3, %5, t0, 0xe8;\n\t" \
    "@e0 lop3.b32 r0, %12, %13, 0, 0x03;\n\t" \
    "@d0 mov.b32 m0, r0;\n\t" \
    "lop3.b32 r1, %3, %7, t1, 0xe8;\n\t" \
    "@e1 lop3.b32 r1, %12, %14, 0, 0x03;\n\t" \
    "@d1 mov.b32 m1, r1;\n\t" \
    "N9_DONE:\n\t" \
    "mov.b32 %0, m0; mov.b32 %1, m1;\n\t" \
    "}"
#define N9_OPERANDS \
    : "=r"(mask0), "=r"(mask1) \
    : "r"(pair), "r"(a.b[0]), "r"(a.b[1]), "r"(b0.b[0]), "r"(b0.b[1]), \
      "r"(b1.b[0]), "r"(b1.b[1]), "r"(da_dp), "r"(db_dp0), "r"(db_dp1), \
      "r"(a.b[2]), "r"(b0.b[2]), "r"(b1.b[2]) : "memory"
    if constexpr (Fused) {
        // (Xa & Xb) | m. The extra 10*10 pair at d=13 is exactly aligned.
        asm(N9_PREFIX
            "and.b32 m0, %3, %5;\n\t"
            "and.b32 m1, %3, %7;\n\t"
            "@c0 lop3.b32 m0, %4, %6, m0, 0xea;\n\t"
            "@c1 lop3.b32 m1, %4, %8, m1, 0xea;\n\t"
            N9_SUFFIX N9_OPERANDS);
    } else {
        asm(N9_PREFIX
            "and.b32 m0, %4, %6;\n\t"
            "and.b32 m1, %4, %8;\n\t"
            "@!c0 mov.b32 m0, 0;\n\t"
            "@!c1 mov.b32 m1, 0;\n\t"
            "lop3.b32 m0, %3, %5, m0, 0xe8;\n\t"
            "lop3.b32 m1, %3, %7, m1, 0xe8;\n\t"
            N9_SUFFIX N9_OPERANDS);
    }
#undef N9_PREFIX
#undef N9_SUFFIX
#undef N9_OPERANDS
}
#endif
