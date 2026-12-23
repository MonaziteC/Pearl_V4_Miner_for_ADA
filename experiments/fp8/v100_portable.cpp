// SPDX-License-Identifier: ISC
// Host-side C++20 bit-exact portable test for V100 algorithms:
//   1. Exhaustive 256x256 SWAR swar_sub4 verification
//   2. Exhaustive 64,516-pair Tagless (u,v) + radix-240 Karatsuba + SWAR W=U-V verification
//   3. Exact tile schedule bijections (folded_tile & single_pass_tile over 4000 blocks)
//   4. End-to-end K=4096 simulation of P1 (E5M2 spacing-8 + 0x3b00 + 0x4280 guard + Tagless + W-Free)
//      and P2 (Zero-HMMA carry-dom + 4-bitmask anchor + Tagless) vs independent exact scalar dot() on:
//      - Real testdata/fp8/{a,b}.bin (if present)
//      - Synthetic Pearl distribution + adversarial chains (zero, all-tiny, e=11*15, +-448 cancel, uniform)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "../../kernels/ada_v100_kernels.cuh"

namespace {

// Independent verbatim exact reference dot() from experiments/fp8/probe.cu
struct Term { uint32_t sig; int exp; bool neg; };
inline Term ref_product(uint8_t a, uint8_t b) {
    const int ea = (a >> 3) & 15, eb = (b >> 3) & 15;
    const uint32_t sa = (a & 7) + (ea ? 8 : 0), sb = (b & 7) + (eb ? 8 : 0);
    if (!sa || !sb) return {0, -139, false};
    return {(sa * sb) << 17, (ea ? ea : 1) + (eb ? eb : 1) - 14, bool((a ^ b) & 128)};
}
inline Term ref_carry(uint32_t u) {
    const int e = (u >> 23) & 255;
    return {(u & 0x7fffffu) | (e ? 0x800000u : 0u), (e ? e : 1) - 127, bool(u >> 31)};
}
inline int ref_bits(uint32_t x) {
    int n = 0; while (x) { ++n; x >>= 1; } return n;
}
inline int64_t ref_aligned(Term t, int anchor) {
    const int d = anchor - t.exp;
    if (!t.sig || d >= 32) return 0;
    const uint32_t s = (t.sig << 2) >> d;
    return t.neg ? -int64_t(s) : int64_t(s);
}
inline uint32_t ref_group(const uint8_t* a, const uint8_t* b, uint32_t prev) {
    const Term c = ref_carry(prev);
    int anchor = c.sig ? c.exp : -139;
    for (int i = 0; i < 32; ++i) {
        const Term p = ref_product(a[i], b[i]);
        if (p.sig && p.exp > anchor) anchor = p.exp;
    }
    int64_t sum = ref_aligned(c, anchor);
    for (int i = 0; i < 32; ++i) sum += ref_aligned(ref_product(a[i], b[i]), anchor);
    if (!sum) return 0;
    const uint32_t sign = sum < 0 ? 0x80000000u : 0u;
    uint32_t s = uint32_t(sum < 0 ? -sum : sum);
    const int w = ref_bits(s);
    int e = anchor + w - 26;
    s = w > 26 ? s >> (w - 26) : s << (26 - w);
    if (e < -126) { const int d = -126 - e; s = d >= 32 ? 0 : s >> d; e = -126; }
    s >>= 2;
    if (!s) return sign;
    const unsigned ef = unsigned(e + 127 - ((s & 0x800000u) ? 0 : 1));
    return sign | ((ef & 255u) << 23) | (s & 0x7fffffu);
}
inline uint32_t ref_dot(const uint8_t* a, const uint8_t* b, int k) {
    uint32_t c = 0;
    for (int s = 0; s < k; s += 32) c = ref_group(a + s, b + s, c);
    return (c & 0x7fffffffu) ? c : 0u;
}

inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// Simulate SM89 E5M2 QMMA (K16 split + FP32 truncation)
float sim_e5m2_qmma(const uint8_t a32[32], const uint8_t b32[32]) {
    auto decode_e5m2 = [](uint8_t x) -> double {
        if (x == 0u) return 0.0;
        const int e = int((x >> 2) & 31u);
        return std::ldexp(1.0, e - 15);
    };
    double s_lo = 0.0, s_hi = 0.0;
    for (int k = 0; k < 16; ++k) s_lo += decode_e5m2(a32[k]) * decode_e5m2(b32[k]);
    for (int k = 16; k < 32; ++k) s_hi += decode_e5m2(a32[k]) * decode_e5m2(b32[k]);
    return float(float(s_lo) + float(s_hi));
}

struct S1Row { uint32_t N, Dp, Y, S; };
S1Row pack_s1_row(const uint8_t row[32]) {
    uint32_t pl[4] = {};
    uint32_t signs = 0;
    for (unsigned part = 0; part < 8; ++part) {
        uint32_t word = 0;
        for (int i = 0; i < 4; ++i) word |= uint32_t(row[4 * part + i]) << (8 * i);
        const uint32_t val = v74::packed_valuation(word);
        for (unsigned p = 0; p < 4; ++p) pl[p] |= v74::local_plane(val, p, part);
        signs |= v74::local_plane(word, 7u, part);
    }
    const uint32_t a = pl[0], b = pl[1], c = pl[2], d = pl[3];
    const uint32_t tiny = (a | b) & ~(c | d);
    const uint32_t cross = (c ^ d) & ((c | a) ^ b);
    const uint32_t N = (c & ~d) | (d & ~(a | b | c));
    const uint32_t Dp = (c | d) & ~(a & b & c & d);
    const uint32_t Y = tiny | cross;
    return {N, Dp, Y, signs};
}

void host_classify_s1(const S1Row& a, const S1Row& b, uint32_t p_u32, uint32_t& mask_out) {
    const uint16_t mag = uint16_t((p_u32 >> 16) & 0x7fffu);
    uint32_t m = a.Dp & b.Dp;
    if (mag < 0x4700u) m &= (a.Y & b.Y);
    if (mag < 0x4600u) m = 0u;
    if (mag >= 0x4880u) {
        mask_out = a.N | b.N | m;
    } else {
        mask_out = (a.N & b.N) | (a.N & m) | (b.N & m);
    }
}

uint32_t host_s1_peel(uint32_t m, uint32_t tiny, uint32_t sa, uint32_t sb, uint32_t clip, int32_t& low) {
    const uint32_t t = 0u - m;
    const uint32_t s = t & (sa ^ sb);
    const uint32_t neg = s & m;
    if (neg != 0u) low += int32_t(clip);
    return tiny | (m & ~t);
}

uint32_t host_tri_end(int32_t low, int32_t high, int32_t neg_j, uint32_t clip) {
    const int32_t nrc = int32_t(clip) * (-256) - 256;
    const long long q = 3932160ll * high + 256ll * low + (long long)neg_j * nrc;
    const int32_t u = int32_t(q >> 32);
    const uint32_t v = uint32_t(q) & uint32_t(nrc);
    const double val = double(u) + std::ldexp(double(v), -32);
    if (val == 0.0) return 0u;
    const bool neg = val < 0.0;
    const double aval = neg ? -val : val;
    int exp = 0;
    const double mant = std::frexp(aval, &exp);
    const uint32_t sig24 = uint32_t(std::floor(std::ldexp(mant, 24)));
    const int biased = (exp - 1) + 127;
    return (neg ? 0x80000000u : 0u) | (uint32_t(biased) << 23) | (sig24 & 0x7fffffu);
}

uint32_t sim_v100_cell(const uint8_t* row_a, const uint8_t* row_b, int K, bool use_p2, bool w_free, uint32_t& fb_cnt) {
    uint32_t p = 0u;
    for (int s = 0; s < K / 32; ++s) {
        const uint8_t* ar = row_a + s * 32;
        const uint8_t* br = row_b + s * 32;
        int8_t va[32], ua[32], wa[32], vb[32], ub[32], wb[32];
        uint8_t e5a[32], e5b[32];
        uint32_t a15 = 0, a14 = 0, a13 = 0, a12 = 0;
        uint32_t b15 = 0, b14 = 0, b13 = 0, b12 = 0;

        for (int k = 0; k < 32; ++k) {
            v100::encode_r240(ar[k], true, va[k], ua[k], wa[k]);
            v100::encode_r240(br[k], false, vb[k], ub[k], wb[k]);
            if (w_free) {
                wa[k] = int8_t(uint8_t(v100::swar_sub4(uint8_t(ua[k]), uint8_t(va[k])) & 0xffu));
                wb[k] = int8_t(uint8_t(v100::swar_sub4(uint8_t(vb[k]), uint8_t(ub[k])) & 0xffu));
            }
            e5a[k] = v100::encode_e5m2_anchor(ar[k], true);
            e5b[k] = v100::encode_e5m2_anchor(br[k], false);
            if (ar[k] & 127u) {
                const unsigned e = (ar[k] >> 3) & 15u;
                if (e == 15u) a15 |= (1u << k);
                else if (e == 14u) a14 |= (1u << k);
                else if (e == 13u) a13 |= (1u << k);
                else if (e == 12u) a12 |= (1u << k);
            }
            if (br[k] & 127u) {
                const unsigned e = (br[k] >> 3) & 15u;
                if (e == 15u) b15 |= (1u << k);
                else if (e == 14u) b14 |= (1u << k);
                else if (e == 13u) b13 |= (1u << k);
                else if (e == 12u) b12 |= (1u << k);
            }
        }

        int32_t vv = 0, uu = 0, ww = 0;
        for (int k = 0; k < 32; ++k) {
            vv += int32_t(va[k]) * int32_t(vb[k]);
            uu += int32_t(ua[k]) * int32_t(ub[k]);
            ww += int32_t(wa[k]) * int32_t(wb[k]);
        }
        const int32_t mm = vv + ww + 241 * uu;

        uint32_t e = 0;
        if (!use_p2) {
            const float anc = sim_e5m2_qmma(e5a, e5b);
            const uint32_t byte3 = (f2u(anc) >> 24) & 0xffu;
            const uint32_t cut_half = ((byte3 << 8) >> 3) + 0x3b00u;
            const uint32_t mag_half = (p >> 16) & 0x7fffu;
            const uint32_t mx_half = std::max(mag_half, cut_half);
            if (mx_half < 0x4280u) {
                ++fb_cnt;
                const uint32_t ap = p & 0x7fffffffu;
                const int ce = ap ? (int(ap >> 23) - 121) : -139;
                const int sp = v100::scalar_pmax_32(ar, br);
                const int best = std::max(sp, ce);
                e = uint32_t(128 + (best > 7 ? best - 7 : 0));
            } else {
                e = mx_half >> 7;
            }
        } else {
            const uint32_t mag_half = (p >> 16) & 0x7fffu;
            if (mag_half >= 0x4480u) {
                e = (p & 0x7fffffffu) >> 23;
            } else {
                e = v100::zanchor_e_for_cell(p, a15, a14, a13, a12, b15, b14, b13, b12, ar, br, &fb_cnt);
            }
        }

        const uint32_t d = e & 31u;
        const uint32_t clip = (d == 0u) ? 0u : ((1u << d) - 1u);
        const float pre_f = u2f(p - ((e + 104u) << 23));
        const int32_t pre = int32_t(std::trunc(pre_f));

        const S1Row s1a = pack_s1_row(ar);
        const S1Row s1b = pack_s1_row(br);
        uint32_t m = 0;
        host_classify_s1(s1a, s1b, p, m);

        int32_t lo = 64 * vv;
        const uint32_t tiny = (s1a.Y & ~s1a.Dp) | (s1b.Y & ~s1b.Dp);
        m = host_s1_peel(m, tiny, s1a.S, s1b.S, clip, lo);

        while (m) {
            const unsigned idx = 31u - unsigned(__builtin_clz(m));
            const uint32_t bit = 1u << idx;
            m &= ~bit;
            int32_t z = 0;
            if (tiny & bit) {
                const uint32_t pr = v100::e4m3_mag(ar[idx]) * v100::e4m3_mag(br[idx]);
                const uint32_t cz = pr & ~clip;
                z = ((ar[idx] ^ br[idx]) & 128u) ? -int32_t(cz) : int32_t(cz);
            } else {
                const int32_t ya = 240 * int32_t(ua[idx]) + int32_t(va[idx]);
                const int32_t yb = 240 * int32_t(ub[idx]) + int32_t(vb[idx]);
                const int32_t prod = ya * yb;
                const uint32_t abs_p = uint32_t(prod < 0 ? -prod : prod) << 6;
                const uint32_t rem = abs_p & clip;
                z = (prod < 0) ? int32_t(rem) : -int32_t(rem);
            }
            lo += z;
        }
        p = host_tri_end(lo, mm, pre, clip);
    }
    return f2u(u2f(p) * 64.0f);
}

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed ? seed : 0x12345678u) {}
    uint32_t next() {
        uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return s = x;
    }
};

uint8_t sample_pearl(XorShift32& rng) {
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

} // namespace

int main() {
    // 1. Exhaustive SWAR swar_sub4 test (all 65,536 byte pairs, packed 4-wide)
    for (uint32_t a = 0; a < 256; ++a) {
        for (uint32_t b = 0; b < 256; ++b) {
            const uint32_t pa = a | (((a + 37) & 255) << 8) | (((a ^ 0x5a) & 255) << 16) | (((255 - a) & 255) << 24);
            const uint32_t pb = b | (((b + 91) & 255) << 8) | (((b ^ 0xa5) & 255) << 16) | (((b * 3) & 255) << 24);
            const uint32_t got = v100::swar_sub4(pa, pb);
            for (int i = 0; i < 4; ++i) {
                const uint8_t ba = uint8_t(pa >> (8 * i));
                const uint8_t bb = uint8_t(pb >> (8 * i));
                const uint8_t exp = uint8_t(ba - bb);
                const uint8_t act = uint8_t(got >> (8 * i));
                if (exp != act) {
                    std::fprintf(stderr, "FAIL swar_sub4 a=%u b=%u lane=%d exp=%u act=%u\n", ba, bb, i, exp, act);
                    return 1;
                }
            }
        }
    }
    std::printf("[PASS] Gate 1: swar_sub4 exhaustive 65,536 x 4 lanes = 0 errors\n");

    // 2. Exhaustive 64,516 finite E4M3 pairs: Tagless (u,v) + radix-240 Karatsuba + SWAR W
    size_t pair_cnt = 0;
    for (int xa = 0; xa < 256; ++xa) {
        if ((xa & 127) == 127) continue;
        int8_t va, ua, wa;
        v100::encode_r240(uint8_t(xa), true, va, ua, wa);
        const int8_t wa_swar = int8_t(uint8_t(v100::swar_sub4(uint8_t(ua), uint8_t(va)) & 0xffu));
        if (wa != wa_swar) { std::fprintf(stderr, "FAIL W-Free A xa=%d\n", xa); return 1; }
        for (int xb = 0; xb < 256; ++xb) {
            if ((xb & 127) == 127) continue;
            int8_t vb, ub, wb;
            v100::encode_r240(uint8_t(xb), false, vb, ub, wb);
            const int8_t wb_swar = int8_t(uint8_t(v100::swar_sub4(uint8_t(vb), uint8_t(ub)) & 0xffu));
            if (wb != wb_swar) { std::fprintf(stderr, "FAIL W-Free B xb=%d\n", xb); return 1; }
            const int64_t exact_mag = int64_t(v100::e4m3_mag(uint8_t(xa))) * int64_t(v100::e4m3_mag(uint8_t(xb)));
            const int64_t exact_signed = ((xa ^ xb) & 128) ? -exact_mag : exact_mag;
            const bool tiny_a = (v100::e4m3_mag(uint8_t(xa)) & 7u) != 0u;
            const bool tiny_b = (v100::e4m3_mag(uint8_t(xb)) & 7u) != 0u;
            const int64_t vv = int64_t(va) * vb;
            const int64_t uu = int64_t(ua) * ub;
            const int64_t ww = int64_t(wa) * wb;
            const int64_t karatsuba = 64ll * vv + 15360ll * (241ll * uu + vv + ww);
            const int64_t tagless = 64ll * int64_t(240 * int32_t(ua) + int32_t(va)) * int64_t(240 * int32_t(ub) + int32_t(vb));
            if (karatsuba != tagless) { std::fprintf(stderr, "FAIL karatsuba!=tagless %d %d\n", xa, xb); return 1; }
            if (!tiny_a && !tiny_b && tagless != exact_signed) {
                std::fprintf(stderr, "FAIL tagless!=exact %d %d: %lld vs %lld\n", xa, xb, (long long)tagless, (long long)exact_signed);
                return 1;
            }
            ++pair_cnt;
        }
    }
    std::printf("[PASS] Gate 2: Exhaustive %zu finite E4M3 pairs Tagless+Karatsuba+SWAR-W = 0 errors\n", pair_cnt);

    // 3. Tile schedule bijections (folded_tile & single_pass_tile)
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<uint8_t> seen(4000, 0);
        for (unsigned id = 0; id < 4000; ++id) {
            const auto tc = mode ? v100::single_pass_tile(id) : v100::folded_tile(id);
            if (tc.row >= 25u || tc.col >= 160u) { std::fprintf(stderr, "FAIL tile bounds\n"); return 1; }
            const unsigned idx = tc.row * 160u + tc.col;
            if (seen[idx]) { std::fprintf(stderr, "FAIL tile duplicate\n"); return 1; }
            seen[idx] = 1;
        }
    }
    std::printf("[PASS] Gate 3: folded_tile & single_pass_tile 4000-block bijections = 0 errors\n");

    // 4. End-to-end K=4096 exactness on real testdata/fp8 + synthetic Pearl + adversarial chains
    constexpr int K = 4096;
    std::vector<uint8_t> ra(K), rb(K);
    XorShift32 rng(0x20261223u);
    uint32_t fb_p1_real = 0, fb_p2_real = 0, fb_p1_stress = 0, fb_p2_stress = 0;

    {
        std::ifstream fa("testdata/fp8/a.bin", std::ios::binary);
        std::ifstream fb("testdata/fp8/b.bin", std::ios::binary);
        if (fa && fb) {
            std::vector<uint8_t> buf_a(32 * K), buf_b(32 * K);
            fa.read(reinterpret_cast<char*>(buf_a.data()), buf_a.size());
            fb.read(reinterpret_cast<char*>(buf_b.data()), buf_b.size());
            if (fa.gcount() == (std::streamsize)buf_a.size() && fb.gcount() == (std::streamsize)buf_b.size()) {
                int checked = 0;
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        const uint8_t* ar = buf_a.data() + size_t(r) * K;
                        const uint8_t* br = buf_b.data() + size_t(c) * K;
                        const uint32_t ref = ref_dot(ar, br, K);
                        const uint32_t g_p1 = sim_v100_cell(ar, br, K, false, false, fb_p1_real);
                        const uint32_t g_wf = sim_v100_cell(ar, br, K, false, true, fb_p1_real);
                        const uint32_t g_p2 = sim_v100_cell(ar, br, K, true, false, fb_p2_real);
                        if (g_p1 != ref || g_wf != ref || g_p2 != ref) {
                            std::fprintf(stderr, "FAIL real testdata r=%d c=%d ref=0x%08x p1=0x%08x wf=0x%08x p2=0x%08x\n",
                                r, c, ref, g_p1, g_wf, g_p2);
                            return 1;
                        }
                        ++checked;
                    }
                }
                std::printf("[PASS] Gate 4a: Real testdata/fp8 %d K=4096 cells bit-exact (p1_fb=%u p2_fb=%u)\n",
                    checked, fb_p1_real, fb_p2_real);
            }
        }
    }

    uint32_t fb_p1_pearl = 0, fb_p2_pearl = 0;
    for (int t = 0; t < 192; ++t) {
        if (t < 128) {
            for (int k = 0; k < K; ++k) { ra[k] = sample_pearl(rng); rb[k] = sample_pearl(rng); }
        } else {
            const int kind = (t - 128) % 8;
            for (int k = 0; k < K; ++k) {
                if (kind == 0) { ra[k] = 0u; rb[k] = sample_pearl(rng); }
                else if (kind == 1) { ra[k] = uint8_t(((k & 1) ? 0x80 : 0) | ((k & 3) << 3) | ((k & 6) + 1)); rb[k] = sample_pearl(rng); }
                else if (kind == 2) { ra[k] = uint8_t(((k & 1) ? 0x80 : 0) | (11u << 3) | (k & 7)); rb[k] = uint8_t((15u << 3) | (k % 7)); }
                else if (kind == 3) { ra[k] = uint8_t(((k & 1) ? 0x80 : 0) | 0x7eu); rb[k] = 0x7eu; }
                else if (kind == 4) { ra[k] = uint8_t(((k & 1) ? 0x80 : 0) | (12u << 3) | (k & 7)); rb[k] = uint8_t((12u << 3) | (k & 7)); }
                else if (kind == 5) { ra[k] = (k % 32 == 15) ? 0x7eu : 0u; rb[k] = (k % 32 == 15) ? 0x7eu : 0u; }
                else if (kind == 6) { ra[k] = uint8_t(((k & 1) ? 0x80 : 0) | (4u << 3) | (k & 7)); rb[k] = uint8_t((14u << 3) | (k & 7)); }
                else {
                    uint8_t x = uint8_t(rng.next() & 255u), y = uint8_t(rng.next() & 255u);
                    if ((x & 127) == 127) x ^= 1;
                    if ((y & 127) == 127) y ^= 1;
                    ra[k] = x; rb[k] = y;
                }
            }
        }
        const uint32_t ref = ref_dot(ra.data(), rb.data(), K);
        uint32_t& fp1 = (t < 128) ? fb_p1_pearl : fb_p1_stress;
        uint32_t& fp2 = (t < 128) ? fb_p2_pearl : fb_p2_stress;
        const uint32_t g_p1 = sim_v100_cell(ra.data(), rb.data(), K, false, false, fp1);
        const uint32_t g_wf = sim_v100_cell(ra.data(), rb.data(), K, false, true, fp1);
        const uint32_t g_p2 = sim_v100_cell(ra.data(), rb.data(), K, true, false, fp2);
        if (g_p1 != ref || g_wf != ref || g_p2 != ref) {
            std::fprintf(stderr, "FAIL synth t=%d ref=0x%08x p1=0x%08x wf=0x%08x p2=0x%08x\n",
                t, ref, g_p1, g_wf, g_p2);
            return 1;
        }
    }
    std::printf("[PASS] Gate 4b: 128 Pearl + 64 adversarial K=4096 cells bit-exact (pearl_fb: p1=%u p2=%u; stress_fb: p1=%u p2=%u)\n",
        fb_p1_pearl, fb_p2_pearl, fb_p1_stress, fb_p2_stress);
    return 0;
}
