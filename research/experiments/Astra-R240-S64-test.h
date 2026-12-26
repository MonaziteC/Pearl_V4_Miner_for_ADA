// SPDX-License-Identifier: ISC
// Run on the host without creating a CUDA context. Uses the frozen scalar
// group() oracle, not the scan kernel, for every reference update.
#pragma once
namespace s64_test {
inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
inline uint32_t word(float x) {
    uint32_t r;
    std::memcpy(&r, &x, 4);
    return r;
}
inline float real(uint32_t r) {
    float x;
    std::memcpy(&x, &r, 4);
    return x;
}
struct Sample {
    int raw, u, v, w, e;
    bool tiny, low_val, cross, dp;
};
inline Sample decode(uint8_t x) {
    int8_t v, u, w;
    v100::encode_r240(x, true, v, u, w);
    int e = (x >> 3) & 15;
    const int raw = ((x & 7) + (e ? 8 : 0)) << (e > 1 ? e-1 : 0);
    const unsigned z = v74::packed_valuation(x) & 15u;
    const unsigned a = z & 1, b = z >> 1 & 1, c = z >> 2 & 1, d = z >> 3;
    return {x & 128 ? -raw : raw, u, v, w, e,
        bool((a|b) & !(c|d)), bool((c & !d) | (d & !(a|b|c))),
        bool((c^d) & ((c|a)^b)), bool((c|d) & !(a&b&c&d))};
}
struct Counts { unsigned direct = 0, high = 0, low = 0; };
inline uint32_t step(const uint8_t* a, const uint8_t* b, uint32_t prev,
                     const Sample* table, Counts& cnt) {
    const uint32_t expected = group(a, b, prev);
    const uint32_t internal = prev ? prev - 0x06000000u : 0u;
    const unsigned pm = internal >> 16 & 0x7fff;
    int uu = 0, vv = 0, ww = 0;
    uint64_t qm = uint64_t(257) << 14; // seed in units of 2^-21
    uint32_t todo = 0, tiny = 0, minus = 0, mag[32];
    for (int i = 0; i < 32; ++i) {
        Sample x = table[a[i]], y = table[b[i]];
        uu += x.u*y.u;
        vv += x.v*y.v;
        ww -= x.w*y.w;
        if (x.e >= 12 && y.e >= 12) qm += uint64_t(1) << (8*(x.e+y.e-24));
        bool aux = pm >= 0x4400 ? (x.dp && y.dp) : (pm >= 0x4300 && x.cross && y.cross);
        bool m = pm >= 0x4580 ? (x.low_val || y.low_val || aux) : int(x.low_val)+int(y.low_val)+int(aux) >= 2;
        todo |= unsigned(m) << i;
        tiny |= unsigned(x.tiny || y.tiny) << i;
        minus |= unsigned((a[i]^b[i]) >> 7) << i;
        mag[i] = unsigned(std::abs(x.raw)) * unsigned(std::abs(y.raw));
    }
    const unsigned cut = 0x3800u + ((word(float(qm) * 0x1p-21f) >> 24) << 5);
    const unsigned mx = std::max(pm, cut), e = mx >> 7, shift = e & 31;
    const unsigned clip = (1u << shift) - 1, scale = e*0x800000u + 0xf3800000u;
    const unsigned u = unsigned(uu) + astra_s64::SeedU;
    const unsigned v = unsigned(vv) + unsigned(astra_s64::SeedV);
    unsigned lo = v + ((todo & (0u-todo) & minus) ? clip : 0u);
    const unsigned hi = 241u*u + v + ww;
    bool small = false;
    todo = (todo & (todo-1u)) | tiny;
    for (unsigned i = 0; i < 32; ++i) {
        unsigned bit = 1u << i;
        if (!(todo & bit)) continue;
        small |= mx == 0x4000u && (mag[i] & 63u);
        unsigned r = mag[i] >> 6;
        unsigned delta = (r & ~clip) - ((tiny & bit) ? 0u : r);
        lo += (minus & bit) ? (0u-delta) : delta;
    }
    if (u & astra_s64::RangeMask) { ++cnt.high; return expected; }
    if (small) { ++cnt.low; return expected; }
    int64_t sum = (int32_t(240u*hi + lo) >> shift) -
                  int64_t(real(internal - scale - 0x40800000u));
    require(sum >= -2147483648LL && sum <= 2147483647LL, "signed result overflow");
    uint32_t bits32 = word(float(sum));
    if (std::abs(double(real(bits32))) > std::abs(double(sum))) --bits32;
    uint32_t got = word(real(bits32) * real(scale) * 0x1p12f);
    require(got == expected, "unmarked arithmetic mismatch");
    ++cnt.direct;
    return got;
}
inline void run() {
    Sample table[256]{};
    for (int x=0; x<256; ++x) if ((x&127)!=127) table[x] = decode(uint8_t(x));
    int pairs=0;
    for (int i=0; i<256; ++i) for (int j=0; j<256; ++j) {
        if ((i&127)==127 || (j&127)==127) continue;
        auto x = table[i], y = table[j];
        const int64_t raw = int64_t(x.raw)*y.raw;
        int64_t t = 240LL*(x.v*y.v-x.w*y.w+241*x.u*y.u) + x.v*y.v;
        require(x.tiny || y.tiny ? t == 0 : t*64 == raw, "R240 identity");
        require(std::abs(t-57600LL*x.u*y.u) <= (x.e+y.e <= 27 ? 3413760 : 6409984),
                "reconstruction bound");
        ++pairs;
    }
    bool mapped[16][32] = {};
    for (int slot=0; slot<16; ++slot) for (int lane=0; lane<32; ++lane) {
        int r = (lane>>2) + 4*(slot&2), c = 2*(lane&3) + 8*(slot>>2) + (slot&1);
        require(r<16 && c<32 && !mapped[r][c], "repair slot map");
        mapped[r][c] = true;
    }
    for (int u=-453152; u<=453152; ++u)
        require((((unsigned(u) + astra_s64::SeedU) & astra_s64::RangeMask) != 0u)
                == (u < -32768 || u >= 32768), "range detector");
    Counts cnt;
    uint8_t a[32], b[32];
    std::memset(a, 0x7e, 32);
    std::memset(b, 0x7e, 32);
    require(step(a,b,0,table,cnt) == word(6422528.f) && cnt.high==1, "all-max guard");
    std::memset(a, 1, 32);
    std::memset(b, 1, 32);
    require(step(a,b,0,table,cnt) == word(0x1p-13f) && cnt.low==1, "all-tiny guard");
    XorShift32 rng(0x12200001);
    for (int seq=0; seq<2048; ++seq) {
        uint32_t prev=0;
        for (int s=0; s<128; ++s) {
            for (int i=0;i<32;++i) {
                if (seq < 1024) {
                    a[i]=sample_pearl_fp8(rng);
                    b[i]=sample_pearl_fp8(rng);
                } else {
                    uint32_t x=rng.next(), y=rng.next();
                    a[i]=uint8_t((x&128) | (x%127));
                    b[i]=uint8_t((y&128) | (y%127));
                }
            }
            unsigned old=cnt.high+cnt.low;
            prev=step(a,b,prev,table,cnt);
            // No coarse state is consumed after an exception in a real lane.
            if (cnt.high+cnt.low!=old) prev=0;
        }
    }
    require(pairs==64516 && cnt.direct>131000, "CPU coverage");
    std::printf("S64 CPU PASS finite_pairs=%d direct=%u guarded_range=%u guarded_grid=%u\n",
                pairs,cnt.direct,cnt.high,cnt.low);
}
} // namespace s64_test
