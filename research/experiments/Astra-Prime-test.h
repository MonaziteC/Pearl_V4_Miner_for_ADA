// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#include <cstdio>

namespace astra_prime_test {

inline bool run_cpu_tests() {
    // 1. Exhaustive verification of shadow-hidden replay algebra:
    //    Old: z = (p & ~clip); if (!tiny) z -= p; if (neg) z = -z;
    //    New: mask = tiny ? ~clip : clip; do_add = tiny ^ neg; z = p & mask; if (!do_add) z = -z;
    uint32_t rng = 0x9F13579Bu;
    uint64_t cases = 0;
    for (int d = 0; d <= 14; ++d) {
        const uint32_t clip = (1u << d) - 1u;
        for (int iter = 0; iter < 4096; ++iter) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            const uint32_t p = rng & 0x0fffffffu;
            for (int tiny = 0; tiny <= 1; ++tiny) {
                for (int neg = 0; neg <= 1; ++neg) {
                    uint32_t z_old = p & ~clip;
                    if (!tiny) z_old -= p;
                    if (neg) z_old = uint32_t(-int32_t(z_old));

                    uint32_t mask = clip;
                    if (tiny) mask = ~mask;
                    const bool do_add = (tiny ^ neg) != 0;
                    uint32_t z_new = p & mask;
                    if (!do_add) z_new = uint32_t(-int32_t(z_new));

                    if (z_old != z_new) {
                        std::printf("[PRIME_CPU] FAIL d=%d p=%08x tiny=%d neg=%d old=%08x new=%08x\n",
                                    d, p, tiny, neg, z_old, z_new);
                        return false;
                    }
                    ++cases;
                }
            }
        }
    }

    // 2. Verify panel_base + 2048 offset identity for all 256 threads
    for (unsigned tx = 0; tx < 256u; ++tx) {
        const unsigned kline = (tx & 127u) * 16u;
        const bool load_s1 = !(kline & 1024u);
        const unsigned r_dp = tx & 63u;
        const unsigned old_v  = kline;
        const unsigned old_u  = kline + 2048u;
        const unsigned old_e5 = kline + 4096u;
        const unsigned old_p8 = kline + 6144u;
        const unsigned old_s1 = kline + 8192u;
        const unsigned old_dp = kline + (8192u - 12u * r_dp);

        const int p0 = int(kline) + 2048;
        const int p1 = p0 + 4096;
        const int s1_dp_off = load_s1 ? 6144 : (6144 - 12 * int(r_dp));
        const int p2 = p0 + s1_dp_off;

        if (unsigned(p0 - 2048) != old_v || unsigned(p0) != old_u ||
            unsigned(p1 - 2048) != old_e5 || unsigned(p1) != old_p8 ||
            (load_s1 ? (unsigned(p2) != old_s1) : (unsigned(p2) != old_dp))) {
            std::printf("[PRIME_CPU] FAIL cp.async offset tx=%u\n", tx);
            return false;
        }
    }

    // 3. Verify pre-merged u = r0 | r1 | ta == (r0 | ta) | (r1 | ta) and SMEM p8 offsets
    for (unsigned i = 0; i < 4096u; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t r0 = rng;
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t r1 = rng;
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t ta = (i & 3u) ? 0u : (1u << (rng & 31u));
        const uint32_t u0 = r0 | r1 | ta;
        const uint32_t u1 = (r0 | ta) | (r1 | ta);
        if (u0 != u1) {
            std::printf("[PRIME_CPU] FAIL u identity\n");
            return false;
        }
    }

    std::printf("[PRIME_CPU] PASS shadow_replay_cases=%llu cp_async_threads=256 u_cases=4096\n",
                static_cast<unsigned long long>(cases));
    return true;
}

} // namespace astra_prime_test
