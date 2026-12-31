// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace tcu4_test {

inline void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[TCU4_CPU] FAIL: %s\n", msg);
        std::exit(1);
    }
}

inline int z_val_cpu(uint8_t x) {
    const int exp = (x >> 3) & 15;
    const int m = (x & 7) + (exp ? 8 : 0);
    if (!m) return 0;
    const int sh = (exp > 1 ? exp : 1) - 1;
    const int mag = m << sh;
    int ctz = 0;
    while (((mag >> ctz) & 1) == 0) ++ctz;
    return std::min(15, ctz + 1);
}

inline void run() {
    // 1. Verify U4 nibble packing of {0, 5, 7} for m16n8k32.u4 and m16n8k64.u4
    uint64_t rng = 0xfeedface12345678ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(rng >> 32);
    };
    int u4_groups = 0;
    for (int t = 0; t < 32768; ++t) {
        uint8_t am_pk[16] = {}, a10_pk[16] = {}, bm_pk[16] = {}, b10_pk[16] = {};
        int ref_c12 = 0, ref_cx = 0;
        for (int k = 0; k < 32; ++k) {
            const uint32_t r = next_u32();
            const uint8_t xa = uint8_t(r & 0xffu);
            const uint8_t xb = uint8_t((r >> 8) & 0xffu);
            const int za = z_val_cpu(xa), zb = z_val_cpu(xb);
            const uint8_t wa = (xa & 128u) ? 5u : 7u;
            const uint8_t wb = (xb & 128u) ? 5u : 7u;
            const uint8_t am  = (za >= 4 && za <= 9) ? wa : 0u;
            const uint8_t a10 = (za == 10) ? wa : 0u;
            const uint8_t bm  = (zb >= 4 && zb <= 9) ? wb : 0u;
            const uint8_t b10 = (zb == 10) ? wb : 0u;
            ref_c12 += int(am) * int(bm);
            ref_cx  += int(am) * int(b10) + int(a10) * int(bm);
            const int sh = (k & 1) * 4;
            am_pk[k >> 1]  |= uint8_t(am  << sh);
            a10_pk[k >> 1] |= uint8_t(a10 << sh);
            bm_pk[k >> 1]  |= uint8_t(bm  << sh);
            b10_pk[k >> 1] |= uint8_t(b10 << sh);
        }
        // Unpack 4-bit nibbles exactly as m16n8k32.u4 / m16n8k64.u4 hardware consumes them
        int got_c12 = 0, got_cx = 0;
        for (int k = 0; k < 32; ++k) {
            const int sh = (k & 1) * 4;
            const int am  = (am_pk[k >> 1]  >> sh) & 0xf;
            const int a10 = (a10_pk[k >> 1] >> sh) & 0xf;
            const int bm  = (bm_pk[k >> 1]  >> sh) & 0xf;
            const int b10 = (b10_pk[k >> 1] >> sh) & 0xf;
            got_c12 += am * bm;
            got_cx  += am * b10 + a10 * bm;
        }
        require(got_c12 == ref_c12 && got_cx == ref_cx, "U4 nibble pack/dot mismatch");
        ++u4_groups;
    }

    // 2. Verify (-p0) * (1.0f / sc0) exactness vs int32 (p0 - sc0 - 0x40800000u) across d=0..22
    int rcp_cases = 0;
    for (int d = 0; d <= 22; ++d) {
        const uint32_t e0 = 128u + uint32_t(d);
        const uint32_t sc0 = e0 * 0x00800000u + 0xf3800000u;
        float sc0_f;
        std::memcpy(&sc0_f, &sc0, 4);
        const float inv_sc0 = 1.0f / sc0_f;
        // Test +0.0f and representative exact values across [2^(d-24) .. 2^(d+2)]
        const float zero_f = 0.0f;
        const int32_t z_got = int32_t((-zero_f) * inv_sc0);
        require(z_got == 0, "RCP carry zero mismatch");
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            for (int k = d - 24; k <= d + 1; ++k) {
                for (int mant_idx = 0; mant_idx < 4; ++mant_idx) {
                    const uint32_t mant = uint32_t(mant_idx) * 0x249249u;
                    const uint32_t p0 = (sgn < 0 ? 0x80000000u : 0u) | (uint32_t(k + 127) << 23) | mant;
                    float p0_f;
                    std::memcpy(&p0_f, &p0, 4);
                    const uint32_t ref_u = p0 - sc0 - 0x40800000u;
                    float ref_f;
                    std::memcpy(&ref_f, &ref_u, 4);
                    const int32_t ref_i = int32_t(std::trunc(ref_f));
                    const float got_f = (-p0_f) * inv_sc0;
                    const int32_t got_i = int32_t(std::trunc(got_f));
                    require(got_i == ref_i, "RCP carry scaling mismatch vs integer exponent sub");
                    ++rcp_cases;
                }
            }
        }
    }
    std::printf("[TCU4_CPU] PASS u4_groups=%d rcp_carry_cases=%d\n", u4_groups, rcp_cases);
}

} // namespace tcu4_test
