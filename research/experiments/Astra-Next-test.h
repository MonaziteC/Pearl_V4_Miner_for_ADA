// SPDX-License-Identifier: ISC
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace next_test {

inline void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline void run() {
    uint32_t rng = 0x20270102u;
    auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    // 1. ONESHOT 2-hop replay equivalence: (mask = tiny ? ~clip : clip, do_add = tiny != neg)
    uint64_t os_cases = 0;
    for (int t = 0; t < 32768; ++t) {
        const uint32_t p = nxt() & 0x0fffffffu;
        const uint32_t d = nxt() % 15u;
        const uint32_t clip = (1u << d) - 1u;
        const uint32_t lo0 = nxt();
        for (int tiny = 0; tiny < 2; ++tiny) {
            for (int neg = 0; neg < 2; ++neg) {
                uint32_t z_ref = p & ~clip;
                if (!tiny) z_ref -= p;
                if (neg) z_ref = uint32_t(-int32_t(z_ref));
                const uint32_t lo_ref = lo0 + z_ref;

                const uint32_t mask = tiny ? ~clip : clip;
                const uint32_t z_new = p & mask;
                const uint32_t lo_new = (tiny != neg) ? (lo0 + z_new) : (lo0 - z_new);
                check(lo_ref == lo_new, "ONESHOT 2-hop replay mismatch");
                ++os_cases;
            }
        }
    }

    // 2. FPMIX carry scaling equivalence: trunc(u2f(p0) * (-2^(24 - d))) == trunc(u2f(p0 - sc - 0x40800000u))
    uint64_t fp_cases = 0;
    for (int d = 0; d <= 14; ++d) {
        const uint32_t e0 = 128u + uint32_t(d);
        const uint32_t sc = e0 * 0x00800000u + 0xf3800000u;
        const float inv_sc = u2f(0x80000000u | (uint32_t(151 - d) << 23));
        const uint32_t edges[4] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u};
        for (uint32_t p0 : edges) {
            const int32_t ref = int32_t(std::trunc(u2f(p0 - sc - 0x40800000u)));
            const int32_t got = int32_t(std::trunc(u2f(p0) * inv_sc));
            check(ref == got, "FPMIX carry edge mismatch");
            ++fp_cases;
        }
        for (int t = 0; t < 4096; ++t) {
            const uint32_t r = nxt();
            const uint32_t sign = r & 0x80000000u;
            const int exp_i = (d + 100) + int(r % 33u);
            const uint32_t p0 = sign | (uint32_t(exp_i) << 23) | ((r >> 8) & 0x7fffffu);
            const int32_t ref = int32_t(std::trunc(u2f(p0 - sc - 0x40800000u)));
            const int32_t got = int32_t(std::trunc(u2f(p0) * inv_sc));
            check(ref == got, "FPMIX carry random mismatch");
            ++fp_cases;
        }
    }

    // 3. U4PEEL {6, 7} algebraic clip-counter: 0->0, 1 pos->36/49, 1 neg->42, >=2-> >=72 (>=64)
    uint64_t u4_groups = 0, u4_peel42 = 0, u4_cold64 = 0;
    for (int t = 0; t < 65536; ++t) {
        const bool is_d13 = (t & 1) != 0;
        int c12 = 0, cx = 0, hits = 0, neg_hits = 0;
        for (int k = 0; k < 32; ++k) {
            const uint32_t r = nxt();
            const bool a_n = (r % 24u) == 0u;
            const bool a_10 = !a_n && ((r >> 5) % 16u) == 0u;
            const bool b_n = ((r >> 10) % 24u) == 0u;
            const bool b_10 = !b_n && ((r >> 15) % 16u) == 0u;
            const int sa = int((r >> 20) & 1u), sb = int((r >> 21) & 1u);
            const int am = a_n ? (sa ? 6 : 7) : 0;
            const int a10 = a_10 ? (sa ? 6 : 7) : 0;
            const int bm = b_n ? (sb ? 6 : 7) : 0;
            const int b10 = b_10 ? (sb ? 6 : 7) : 0;
            c12 += am * bm;
            cx  += am * b10 + a10 * bm;
            const bool h = (a_n && b_n) || (is_d13 && ((a_n && b_10) || (a_10 && b_n)));
            if (h) { ++hits; if (sa ^ sb) ++neg_hits; }
        }
        const int m = c12 + (is_d13 ? cx : 0);
        const bool got_cold = (m >= 64);
        const bool ref_cold = (hits >= 2);
        const bool got_peel = (!got_cold && m == 42);
        const bool ref_peel = (hits == 1 && neg_hits == 1);
        check(got_cold == ref_cold && got_peel == ref_peel, "U4PEEL {6,7} algebra mismatch");
        if (got_peel) ++u4_peel42;
        if (got_cold) ++u4_cold64;
        ++u4_groups;
    }

    std::printf("[NEXT_CPU] PASS oneshot=%llu fpmix=%llu u4peel67=%llu (peel42=%llu cold64=%llu)\n",
                (unsigned long long)os_cases, (unsigned long long)fp_cases,
                (unsigned long long)u4_groups, (unsigned long long)u4_peel42, (unsigned long long)u4_cold64);
}

} // namespace next_test
