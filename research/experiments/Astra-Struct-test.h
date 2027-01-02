// SPDX-License-Identifier: ISC
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace struct_test {

inline void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline void run() {
    uint32_t rng = 0x20270103u;
    auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    // 1. Verify FP32 fabsf(p) >= 32768.0f is bit-identical to ((p & 0x7fff0000u) >= 0x47000000u)
    //    (used by K32-unified FP32 FMNMX d>=14 warp guard replacing 8x per-pair VOTE.ANY)
    uint64_t fp_cases = 0;
    const uint32_t edges[] = {
        0x00000000u, 0x80000000u,
        0x46ffffffu, 0xc6ffffffu, // just below 32768.0f
        0x47000000u, 0xc7000000u, // exact +/- 32768.0f
        0x47000001u, 0xc7000001u, // just above 32768.0f
        0x477fffffu, 0x47800000u, // d=15 boundary (65536.0f)
    };
    for (uint32_t u : edges) {
        const bool ref = ((u & 0x7fff0000u) >= 0x47000000u);
        const bool got = (std::fabs(u2f(u)) >= 32768.0f);
        check(ref == got, "FMNMX d>=14 edge mismatch");
        ++fp_cases;
    }
    for (int t = 0; t < 100000; ++t) {
        uint32_t u = nxt();
        // Exclude NaN/Inf (exp == 255)
        if (((u >> 23) & 0xffu) == 0xffu) u &= ~0x00800000u;
        const bool ref = ((u & 0x7fff0000u) >= 0x47000000u);
        const bool got = (std::fabs(u2f(u)) >= 32768.0f);
        check(ref == got, "FMNMX d>=14 random mismatch");
        ++fp_cases;
    }

    // 2. Verify 64x32 CTA mapping covers all 32,000 16x32 digest tiles bijectively
    uint8_t seen[32000] = {};
    for (unsigned cta = 0; cta < 8000u; ++cta) {
        const unsigned base_cta = cta >> 1;
        const unsigned col_half = cta & 1u;
        // Pair-equivalent mapping: base_cta in [0..3999] -> (row in 0..24, col in 0..159)
        const unsigned tile_r = base_cta / 160u;
        const unsigned tile_c = base_cta % 160u;
        for (unsigned wr = 0; wr < 4u; ++wr) {
            const unsigned out_r = tile_r * 4u + wr;
            const unsigned out_c = tile_c * 2u + col_half;
            const unsigned id = out_r * 320u + out_c;
            check(id < 32000u && seen[id] == 0u, "64x32 digest tile bijection mismatch");
            seen[id] = 1u;
        }
    }
    for (int i = 0; i < 32000; ++i) check(seen[i] == 1u, "64x32 missing digest tile");

    std::printf("[STRUCT_CPU] PASS fmnmx_d14=%llu geom_64x32_tiles=32000\n",
                (unsigned long long)fp_cases);
}

} // namespace struct_test
