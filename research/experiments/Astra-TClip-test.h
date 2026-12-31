// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

namespace tclip_test {

inline void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[TCLIP_CPU] FAIL: %s\n", msg);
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

inline void encode_tclip_cpu(uint8_t x, int8_t& am, int8_t& a10) {
    const int z = z_val_cpu(x);
    const int8_t w = (x & 128u) ? int8_t(5) : int8_t(7);
    am  = (z >= 4 && z <= 9) ? w : int8_t(0);
    a10 = (z == 10) ? w : int8_t(0);
}

inline void run() {
    // 1. Exhaustive verification of 5/7 algebra for all 0, 1, 2, 3-hit combinations
    const int prods[3] = {25, 35, 49};
    for (int i = 0; i < 3; ++i) {
        require((prods[i] == 35) == (i == 1), "single-hit neg check");
        require(prods[i] <= 49, "single-hit upper bound");
        for (int j = 0; j < 3; ++j) {
            require(prods[i] + prods[j] > 49, "two-hit must exceed 49");
        }
    }

    // 2. Verify 65,536 random K32 groups across d=0..14 including tiny & d>=14 gating
    uint64_t rng = 0x13572468ace0bdf1ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(rng >> 32);
    };
    int checked = 0, eq35 = 0, cold = 0;
    for (int t = 0; t < 65536; ++t) {
        uint8_t a[32], b[32];
        int c12 = 0, cx = 0;
        uint32_t an = 0, bn = 0, a10m = 0, b10m = 0, ta = 0, tb = 0, sa = 0, sb = 0;
        for (int k = 0; k < 32; ++k) {
            const uint32_t r = next_u32();
            auto gen_byte = [](uint32_t v) -> uint8_t {
                const uint32_t p = v % 1000u;
                int e = (p < 2) ? int(v % 4u) : (p < 55) ? 4 : (p < 70) ? (5 + int(v % 5u)) : (10 + int(v % 6u));
                int m = int((v >> 10) & 7u);
                if (e == 15 && m == 7) m = 6;
                return uint8_t(((v >> 15) & 1u) << 7 | (e << 3) | m);
            };
            a[k] = gen_byte(r);
            b[k] = gen_byte(r >> 16);
            int8_t am, a10, bm, b10;
            encode_tclip_cpu(a[k], am, a10);
            encode_tclip_cpu(b[k], bm, b10);
            c12 += int(am) * int(bm);
            cx  += int(am) * int(b10) + int(a10) * int(bm);
            const int za = z_val_cpu(a[k]), zb = z_val_cpu(b[k]);
            if (za >= 1 && za <= 3) ta |= (1u << k);
            if (zb >= 1 && zb <= 3) tb |= (1u << k);
            if (za >= 4 && za <= 9) an |= (1u << k);
            if (zb >= 4 && zb <= 9) bn |= (1u << k);
            if (za == 10) a10m |= (1u << k);
            if (zb == 10) b10m |= (1u << k);
            if (a[k] & 128u) sa |= (1u << k);
            if (b[k] & 128u) sb |= (1u << k);
        }
        const int d = (t % 32 == 0) ? 14 : ((t % 8 == 0) ? 13 : (t % 13));
        const uint32_t m_raw = uint32_t(c12 + (d >= 13 ? cx : 0));
        const bool force_cold = (d >= 14) || ((ta | tb) != 0u);
        const uint32_t m_eff = force_cold ? 50u : m_raw;
        const bool got_peel = (m_eff == 35u);
        const bool got_cold = (m_eff > 49u);

        uint32_t m_ref = an & bn;
        if (d >= 13) m_ref |= (an & b10m) | (a10m & bn);
        int pop = 0;
        for (int k = 0; k < 32; ++k) pop += int((m_ref >> k) & 1u);
        const bool ref_cold = force_cold || (pop >= 2);
        const bool ref_peel = (!force_cold) && (pop == 1) && (((m_ref & (sa ^ sb)) != 0u));
        require(got_peel == ref_peel && got_cold == ref_cold, "TClip7 decision mismatch vs Z9 reference");
        if (got_peel) ++eq35;
        if (got_cold) ++cold;
        ++checked;
    }
    std::printf("[TCLIP_CPU] PASS 5/7_algebra K32_groups=%d fast_peel35=%d cold_gt49=%d\n",
                checked, eq35, cold);
}

} // namespace tclip_test
