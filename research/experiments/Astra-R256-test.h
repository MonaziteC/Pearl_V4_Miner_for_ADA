// SPDX-License-Identifier: ISC
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "Astra-R240-N9-test.h"

namespace r256_test {
using n9_test::Item;
using n9_test::require;

inline void encode_r256(uint8_t x, int8_t& out_v, int8_t& out_u) {
    const int exp = (x >> 3) & 15;
    const int sh = (exp > 1 ? exp : 1) - 1;
    const int m = (x & 7) + (exp ? 8 : 0);
    const int sign = (x & 128) ? -1 : 1;
    const int mag = m << sh;
    const bool tiny = (mag & 7) != 0;
    const int y = tiny ? 0 : sign * (mag >> 3);
    // Floor division (y + 128) >> 8 maps y into 256*u + v with u in [-112,112], v in [-128,120].
    const int u = (y + 128) >> 8;
    const int v = y - u * 256;
    out_u = static_cast<int8_t>(u);
    out_v = static_cast<int8_t>(v);
}

inline uint32_t shf_l_wrap(uint32_t a, uint32_t b, uint32_t c) {
    const unsigned n = c & 31u;
    const uint64_t comb = (uint64_t(b) << 32) | uint64_t(a);
    return uint32_t((comb << n) >> 32);
}

inline uint32_t shf_r_wrap(uint32_t a, uint32_t b, uint32_t c) {
    const unsigned n = c & 31u;
    const uint64_t comb = (uint64_t(b) << 32) | uint64_t(a);
    return uint32_t(comb >> n);
}

inline uint32_t r256_group_ref_step(
    const uint8_t (&a)[32], const uint8_t (&b)[32],
    const Item (&tab)[256], const int8_t (&ut)[256], const int8_t (&vt)[256],
    uint32_t prev_div64) {
    int ep = prev_div64 ? int((prev_div64 >> 23) & 255u) - 127 : -139;
    int anchor_d = prev_div64 ? std::max(0, ep - 1) : 0;
    int d_cur = 0;
    int32_t uu = 0, vv = 0, cr = -65536;
    uint32_t ta = 0, tb = 0, sx = 0, m = 0;
    for (int k = 0; k < 32; ++k) {
        const Item& ia = tab[a[k]];
        const Item& ib = tab[b[k]];
        if (ia.tiny) ta |= (1u << k);
        if (ib.tiny) tb |= (1u << k);
        if ((a[k] ^ b[k]) & 128u) sx |= (1u << k);
        if (ia.raw && ib.raw) {
            const int ea = (a[k] >> 3) & 15;
            const int eb = (b[k] >> 3) & 15;
            const int ea_eff = ea ? ea : 1;
            const int eb_eff = eb ? eb : 1;
            const int dk = std::max(0, ea_eff + eb_eff - 21);
            if (dk > d_cur) d_cur = dk;
        }
        uu += int32_t(ut[a[k]]) * int32_t(ut[b[k]]);
        vv += int32_t(vt[a[k]]) * int32_t(vt[b[k]]);
        cr += int32_t(ut[a[k]]) * int32_t(vt[b[k]]) + int32_t(vt[a[k]]) * int32_t(ut[b[k]]);
        if (n9_test::select(ia, ib, anchor_d, true)) m |= (1u << k);
    }
    const int d = std::max(anchor_d, d_cur);
    uint32_t e = 128u + uint32_t(d);
    const uint32_t sc = (e << 23) + 0xf3800000u;
    const uint32_t clip = (d < 32) ? ((1u << d) - 1u) : 0xffffffffu;

    int32_t hi_b = int32_t((uint32_t(uu) << 8) + uint32_t(cr));
    uint32_t lo_u = (uint32_t(vv) << 6) + 0x40000000u;
    require(lo_u > 0u && lo_u < 0x80000000u, "R256 initial lo_u out of positive range");

    // s1_peel
    uint32_t neg_lsb = (0u - m);
    if ((m & neg_lsb & sx) != 0u) lo_u += clip;
    uint32_t r = tb | (m & ~neg_lsb);

    if (d >= 15) {
        require((r | ta) != 0u, "R256 d>=15 invariant (r|ta)!=0 violated");
    }

    if ((r | ta) != 0u) {
        r |= ta;
        while (r) {
            unsigned idx = 31u;
            while (!((r >> idx) & 1u)) --idx;
            const uint32_t bit = 1u << idx;
            r ^= bit;
            const Item& ia = tab[a[idx]];
            const Item& ib = tab[b[idx]];
            const uint32_t p = uint32_t(int64_t(std::abs(ia.raw)) * int64_t(std::abs(ib.raw)));
            const bool is_tiny = ((ta | tb) & bit) != 0u;
            uint32_t z = p & ~clip;
            if (!is_tiny) z -= p;
            if ((sx & bit) != 0u) z = 0u - z;
            lo_u += z;
        }
        require(lo_u >= 0x10000000u && lo_u <= 0x70000000u, "R256 post-replay lo_u drift");
        if ((e & 255u) >= 143u) {
            const int32_t d_sh_cold = (hi_b + int32_t(lo_u >> 14)) >> ((e & 255u) - 142u);
            lo_u = uint32_t(d_sh_cold) + 0x40000000u;
            hi_b = -65536;
            e = 128u;
        }
    }

    // Hot Bias-Cancelled ShiftSplit
    const uint32_t sh = 14u - e;
    const uint32_t hi_sh = shf_l_wrap(0u, uint32_t(hi_b), sh);
    const uint32_t lo_sh = shf_r_wrap(lo_u, 0u, e);
    const int32_t d_sh = int32_t(hi_sh + lo_sh);

    // Exact RTZ previous accumulation (matching V122 /64 scale)
    int32_t neg_j = 0;
    if (prev_div64 != 0u) {
        const uint32_t f_bits = prev_div64 - sc - 0x40800000u;
        float f_val;
        std::memcpy(&f_val, &f_bits, 4);
        neg_j = static_cast<int32_t>(f_val);
    }
    const int32_t s32 = d_sh - neg_j;
    // RTZ float(s32) * sc
    if (s32 == 0) return 0u;
    const uint32_t sgn = (s32 < 0) ? 0x80000000u : 0u;
    uint32_t mag = (s32 < 0) ? (0u - uint32_t(s32)) : uint32_t(s32);
    unsigned bl = 31u;
    while (!((mag >> bl) & 1u)) --bl;
    uint32_t mant = (bl > 23u) ? (mag >> (bl - 23u)) : (mag << (23u - bl));
    const uint32_t exp_bits = (127u + bl) << 23;
    const uint32_t f_u = sgn | exp_bits | (mant & 0x7fffffu);
    float f_s, f_sc;
    std::memcpy(&f_s, &f_u, 4);
    std::memcpy(&f_sc, &sc, 4);
    float out_f = f_s * f_sc;
    uint32_t out_u;
    std::memcpy(&out_u, &out_f, 4);
    return out_u;
}

inline uint32_t scalar_group_ref(
    const uint8_t (&a)[32], const uint8_t (&b)[32],
    const Item (&tab)[256], uint32_t prev_div64) {
    int ep = prev_div64 ? int((prev_div64 >> 23) & 255u) - 127 : -139;
    int d = prev_div64 ? std::max(0, ep - 1) : 0;
    for (int k = 0; k < 32; ++k) {
        const Item& ia = tab[a[k]];
        const Item& ib = tab[b[k]];
        if (ia.raw && ib.raw) {
            const int ea = (a[k] >> 3) & 15;
            const int eb = (b[k] >> 3) & 15;
            const int ea_eff = ea ? ea : 1;
            const int eb_eff = eb ? eb : 1;
            d = std::max(d, std::max(0, ea_eff + eb_eff - 21));
        }
    }
    int64_t sum = 0;
    for (int k = 0; k < 32; ++k) {
        const int64_t prod = int64_t(tab[a[k]].raw) * int64_t(tab[b[k]].raw);
        const int64_t mag = prod < 0 ? -prod : prod;
        const int64_t q = mag >> d;
        sum += (prod < 0) ? -q : q;
    }
    const uint32_t sc = ((128u + uint32_t(d)) << 23) + 0xf3800000u;
    int32_t neg_j = 0;
    if (prev_div64 != 0u) {
        const uint32_t f_bits = prev_div64 - sc - 0x40800000u;
        float f_val;
        std::memcpy(&f_val, &f_bits, 4);
        neg_j = static_cast<int32_t>(f_val);
    }
    const int64_t s64 = sum - int64_t(neg_j);
    if (s64 == 0) return 0u;
    const uint32_t sgn = (s64 < 0) ? 0x80000000u : 0u;
    uint64_t mag = (s64 < 0) ? uint64_t(-s64) : uint64_t(s64);
    unsigned bl = 63u;
    while (!((mag >> bl) & 1ull)) --bl;
    uint32_t mant = uint32_t((bl > 23u) ? (mag >> (bl - 23u)) : (mag << (23u - bl)));
    const uint32_t f_u = sgn | ((127u + bl) << 23) | (mant & 0x7fffffu);
    float f_s, f_sc;
    std::memcpy(&f_s, &f_u, 4);
    std::memcpy(&f_sc, &sc, 4);
    float out_f = f_s * f_sc;
    uint32_t out_u;
    std::memcpy(&out_u, &out_f, 4);
    return out_u;
}

inline void run() {
    Item tab[256] = {};
    int8_t ut[256] = {}, vt[256] = {};
    int min_u = 0, max_u = 0, min_v = 0, max_v = 0;
    for (int x = 0; x < 256; ++x) {
        if ((x & 127) == 127) continue;
        tab[x] = n9_test::item(uint8_t(x));
        encode_r256(uint8_t(x), vt[x], ut[x]);
        min_u = std::min(min_u, int(ut[x]));
        max_u = std::max(max_u, int(ut[x]));
        min_v = std::min(min_v, int(vt[x]));
        max_v = std::max(max_v, int(vt[x]));
        const int y = tab[x].tiny ? 0 : (tab[x].raw / 8);
        require(256 * int(ut[x]) + int(vt[x]) == y, "R256 single-value encode mismatch");
    }
    require(min_u == -112 && max_u == 112 && min_v == -128 && max_v == 120,
            "R256 limb bounds unexpected");

    // Exhaustive 64,516 finite pairs check
    unsigned pairs = 0;
    for (int xa = 0; xa < 256; ++xa) if ((xa & 127) != 127)
    for (int xb = 0; xb < 256; ++xb) if ((xb & 127) != 127) {
        ++pairs;
        if (tab[xa].tiny || tab[xb].tiny) continue;
        const int64_t exact = int64_t(tab[xa].raw) * int64_t(tab[xb].raw);
        const int64_t uu = int64_t(ut[xa]) * int64_t(ut[xb]);
        const int64_t vv = int64_t(vt[xa]) * int64_t(vt[xb]);
        const int64_t cr = int64_t(ut[xa]) * int64_t(vt[xb]) + int64_t(vt[xa]) * int64_t(ut[xb]);
        const int64_t recon = (uu * 256 + cr) * 16384 + vv * 64;
        require(recon == exact, "R256 pair reconstruction mismatch");
    }
    require(pairs == 64516u, "R256 pair count");

    // Test 65,536 K32 groups across all d=0..22 + chained K4096 runs + adversarial extremes
    uint32_t st = 0x20261230u;
    auto next = [&]() -> uint32_t {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return st;
    };
    auto finite = [&]() -> uint8_t {
        uint32_t r = next();
        return uint8_t((r & 127u) == 127u ? r - 1u : r);
    };

    unsigned d15_hits = 0, tested = 0;
    uint32_t prev = 0;
    for (int r = 0; r < 65536; ++r) {
        if (r < 32768) {
            const unsigned d_prev = unsigned(r % 23);
            prev = (r % 29 == 0) ? 0u : ((uint32_t(128u + d_prev) << 23) | ((r & 1) ? 0x7fffffu : 0u) | ((r & 2) ? 0x80000000u : 0u));
            if (d_prev >= 15u) ++d15_hits;
        } else if ((r & 127) == 0) {
            prev = 0u;
        }
        uint8_t a[32], b[32];
        for (int k = 0; k < 32; ++k) {
            if (r == 0) { a[k] = 0u; b[k] = 0u; }
            else if (r == 1) { a[k] = 1u; b[k] = 0x7eu; }
            else if (r == 2) { a[k] = 0x81u; b[k] = 0x7eu; }
            else if (r == 3) { a[k] = 0x40u; b[k] = 0xc0u; }
            else { a[k] = finite(); b[k] = finite(); }
        }
        // Keep total sum within int32_t domain matching N9FR
        const uint32_t got = r256_group_ref_step(a, b, tab, ut, vt, prev);
        const uint32_t ref = scalar_group_ref(a, b, tab, prev);
        require(got == ref, "R256 K32 group mismatch vs scalar reference");
        if (r >= 32768) prev = got;
        ++tested;
    }

    // Verify d14_onehot_u loop-carried u = r0 | r1 over 65,536 mask pairs
    unsigned sets = 0;
    for (unsigned k = 0; k < 65536u; ++k) {
        uint32_t m0 = next(), m1 = (k % 4u == 0u) ? m0 : next();
        if (k % 8u == 1u) m1 = 0u;
        if (k % 8u == 2u) m0 = 0u;
        uint32_t a0 = m0, a1 = m1, b0 = m0, b1 = m1;
        uint32_t u = b0 | b1;
        if (u) {
            do {
                const bool ch = (b1 > b0);
                unsigned idx = 31u;
                while (!((u >> idx) & 1u)) --idx;
                const uint32_t bit = 1u << idx;
                if (ch) b1 ^= bit; else b0 ^= bit;
                u = b0 | b1;
                // Compare step-by-step with reference
                const bool ch_ref = (a1 > a0);
                unsigned idx_ref = 31u;
                const uint32_t u_ref = a0 | a1;
                while (!((u_ref >> idx_ref) & 1u)) --idx_ref;
                require(ch == ch_ref && idx == idx_ref, "d14_onehot_u step mismatch");
                if (ch_ref) a1 ^= (1u << idx_ref); else a0 ^= (1u << idx_ref);
                ++sets;
            } while (u);
        }
        require(a0 == 0u && a1 == 0u && b0 == 0u && b1 == 0u, "d14_onehot_u residue");
    }

    std::printf("[R256_CPU] PASS pairs=%u k32_groups=%u d15_cases=%u onehot_u_steps=%u\n",
                pairs, tested, d15_hits, sets);
}
} // namespace r256_test
