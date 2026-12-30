// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace zr_test {

struct Z9Item {
    bool tiny;
    bool n;    // z in 4..9
    bool z10;  // z == 10
    bool z11;  // z == 11
};

inline Z9Item make_z9(unsigned z) {
    const unsigned a = z & 1u, b = (z >> 1) & 1u, c = (z >> 2) & 1u, d = (z >> 3) & 1u;
    Z9Item it{};
    it.tiny = ((a | b) & ~(c | d)) != 0u;
    it.n    = ((c & ~d) | (d & ~(b | c))) != 0u;
    it.z10  = (d & ~c & b & ~a) != 0u;
    it.z11  = (d & ~c & b & a) != 0u;
    return it;
}

inline bool z9_select(const Z9Item& a, const Z9Item& b, int d) {
    bool m = (a.n && b.n);
    if (d >= 13) m = m || (a.n && b.z10) || (a.z10 && b.n);
    if (d >= 14) m = m || (a.n && b.z11) || (a.z11 && b.n);
    return m;
}

inline void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[ZR_CPU] FAIL: %s\n", msg);
        std::exit(1);
    }
}

inline void run() {
    // 1. Exhaustive Z9 plane verification over all (za, zb, d) in 0..15 x 0..15 x 0..14
    int pairs = 0, z10_saved = 0;
    for (int d = 0; d <= 14; ++d) {
        for (unsigned za = 0; za <= 15u; ++za) {
            const Z9Item a = make_z9(za);
            for (unsigned zb = 0; zb <= 15u; ++zb) {
                const Z9Item b = make_z9(zb);
                const bool need = (za >= 4u && zb >= 4u && int(za + zb) <= d + 1);
                const bool got = z9_select(a, b, d);
                if (need) require(got, "Z9 missed required clipped pair");
                if (d == 13 && za == 10u && zb == 10u) {
                    require(!got, "Z9 must NOT trigger on 10x10 at d=13");
                    z10_saved++;
                }
                if (d == 14 && za == 11u && zb == 11u) {
                    require(!got, "Z9 must NOT trigger on 11x11 at d=14");
                }
                pairs++;
            }
        }
    }

    // 2. Verify 4-acc Quad Coalesced Replay MSB-selection termination & exactness
    uint64_t rng = 0x5a5a12349876fedcULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(rng >> 32);
    };
    int quad_steps = 0;
    for (int trial = 0; trial < 32768; ++trial) {
        uint32_t r[4];
        if (trial < 16) {
            // Exhaustive non-empty subsets with identical MSB ties!
            for (int q = 0; q < 4; ++q) r[q] = ((trial >> q) & 1) ? 0x80010005u : 0u;
        } else {
            // Sparse & dense mixes
            const uint32_t mask = (trial & 1) ? 0x00030007u : 0xffffffffu;
            for (int q = 0; q < 4; ++q) r[q] = next_u32() & next_u32() & mask;
        }
        uint32_t ref_bits[4] = {r[0], r[1], r[2], r[3]};
        uint32_t seen[4] = {0u, 0u, 0u, 0u};
        uint32_t u0 = r[0] | r[1], u1 = r[2] | r[3], u = u0 | u1;
        int iters = 0;
        while (u != 0u) {
            const bool choose_r = (u1 > u0);
            const uint32_t rm0 = choose_r ? r[2] : r[0];
            const uint32_t rm1 = choose_r ? r[3] : r[1];
            const bool choose_c = (rm1 > rm0);
            unsigned idx = 31u;
            while (((u >> idx) & 1u) == 0u) --idx;
            const uint32_t bit = 1u << idx;
            const int sel = (choose_r ? 2 : 0) + (choose_c ? 1 : 0);
            require((r[sel] & bit) != 0u, "Quad4 selected bit not set in chosen mask");
            require((seen[sel] & bit) == 0u, "Quad4 visited bit twice");
            seen[sel] |= bit;
            r[sel] ^= bit;
            u0 = r[0] | r[1];
            u1 = r[2] | r[3];
            u = u0 | u1;
            iters++;
            quad_steps++;
            require(iters <= 128, "Quad4 loop failed to terminate");
        }
        for (int q = 0; q < 4; ++q) {
            require(r[q] == 0u && seen[q] == ref_bits[q], "Quad4 final visited set mismatch");
        }
    }
    std::printf("[ZR_CPU] PASS Z9_pairs=%d z10_saved=%d quad4_trials=32768 quad4_steps=%d\n",
                pairs, z10_saved, quad_steps);
}

} // namespace zr_test
