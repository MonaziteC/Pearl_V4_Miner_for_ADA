// SPDX-License-Identifier: ISC
// V102 compilation unit: CTRL_319 self-contained control, single-I2FP fast_tri_end,
// 1-strip PackedTops AHEAD HMMA lookahead, 9,216 B/side tagless-SMEM E5M2-319, and S3 sub-stage X-ray.
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V102_DEFINE_KERNELS 1
#include "ada_v102_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

const void* scan_lookup_v102(const char* name) {
    if (!std::strcmp(name, "v102_pack_a"))     return reinterpret_cast<const void*>(v102::v102_pack<1600>);
    if (!std::strcmp(name, "v102_pack_b"))     return reinterpret_cast<const void*>(v102::v102_pack<10240>);
    if (!std::strcmp(name, "v102_self319"))    return reinterpret_cast<const void*>(v102::v102_scan_319<false, false, false>);
    if (!std::strcmp(name, "v102_end"))        return reinterpret_cast<const void*>(v102::v102_scan_319<true, false, false>);
    if (!std::strcmp(name, "v102_ahead"))      return reinterpret_cast<const void*>(v102::v102_scan_319<true, true, false>);
    if (!std::strcmp(name, "v102_xray_319"))   return reinterpret_cast<const void*>(v102::v102_scan_319<false, false, true>);
    if (!std::strcmp(name, "v102_xray_ahead")) return reinterpret_cast<const void*>(v102::v102_scan_319<true, true, true>);
    if (!std::strcmp(name, "v102_slim"))       return reinterpret_cast<const void*>(v102::v102_scan_slim<false, false>);
    if (!std::strcmp(name, "v102_slim_fb"))    return reinterpret_cast<const void*>(v102::v102_scan_slim<true, false>);
    if (!std::strcmp(name, "v102_xray_slim"))  return reinterpret_cast<const void*>(v102::v102_scan_slim<false, true>);
    return nullptr;
}

v102::Arm v102_selected_arm() {
    const char* env = std::getenv("ADA_V102_ARM");
    if (!env || !*env) return v102::ARM_SLIM;
    const std::string s(env);
    if (s == "319" || s == "ctrl319") return v102::ARM_319;
    if (s == "self319") return v102::ARM_SELF319;
    if (s == "end") return v102::ARM_END;
    if (s == "ahead") return v102::ARM_AHEAD;
    if (s == "slim") return v102::ARM_SLIM;
    throw std::runtime_error("ADA_V102_ARM must be one of: 319, self319, end, ahead, slim (got: " + s + ")");
}

const char* v102_arm_name(v102::Arm arm) {
    switch (arm) {
        case v102::ARM_319:     return "CTRL_319";
        case v102::ARM_SELF319: return "V102_SELF319";
        case v102::ARM_END:     return "V102_END";
        case v102::ARM_AHEAD:   return "V102_AHEAD";
        case v102::ARM_SLIM:    return "V102_SLIM";
    }
    return "UNKNOWN";
}

void v102_check_resource(const void* fn, const char* label, bool require_3cta, bool is_diag = false, int carveout = 100) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0));
    std::printf("[V102_RESOURCE] kernel=%-16s sm=%d regs=%2d smem=%5zu local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, a.sharedSizeBytes, a.localSizeBytes, occ);
    if (a.binaryVersion != 89 || (!is_diag && a.localSizeBytes != 0)) {
        throw std::runtime_error(std::string("V102 resource gate failed (sm/local) for ") + label);
    }
    if (require_3cta && occ < 3) {
        std::printf("[V102_WARN] kernel=%s occ=%d (<3 CTAs/SM)\n", label, occ);
    }
}

namespace {

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed ? seed : 0x12345678u) {}
    uint32_t next() { uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return s = x; }
};

uint8_t sample_pearl_fp8(XorShift32& rng) {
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

template<class... T>
void v102_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... a) {
        void* ptrs[] = {static_cast<void*>(&a)...};
        ck(cudaLaunchKernel(fn, grid, block, ptrs, 0, stream));
    }, v);
}

} // namespace

int v102_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    std::printf("[V102_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor);
    if (prop.major != 8 || prop.minor != 9) {
        throw std::runtime_error("V102 benchmark requires Ada SM89 (RTX 4070 SUPER)");
    }

    const void* fn_arm319     = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a      = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b      = scan_lookup_32("tri_z0_pack_b");
    const void* fn_pack_a     = scan_lookup_v102("v102_pack_a");
    const void* fn_pack_b     = scan_lookup_v102("v102_pack_b");
    const void* fn_self319    = scan_lookup_v102("v102_self319");
    const void* fn_end        = scan_lookup_v102("v102_end");
    const void* fn_ahead      = scan_lookup_v102("v102_ahead");
    const void* fn_slim       = scan_lookup_v102("v102_slim");
    const void* fn_slim_fb    = scan_lookup_v102("v102_slim_fb");
    const void* fn_xray_319   = scan_lookup_v102("v102_xray_319");
    const void* fn_xray_ahead = scan_lookup_v102("v102_xray_ahead");
    const void* fn_xray_slim  = scan_lookup_v102("v102_xray_slim");

    v102_check_resource(fn_arm319,     "CTRL_319",        true,  false, 100);
    v102_check_resource(fn_self319,    "V102_SELF319",    true,  false, 100);
    v102_check_resource(fn_end,        "V102_END",        true,  false, 100);
    v102_check_resource(fn_ahead,      "V102_AHEAD",      true,  false, 100);
    v102_check_resource(fn_slim,       "V102_SLIM",       true,  false, 65);
    v102_check_resource(fn_slim_fb,    "V102_SLIM_fb",    true,  false, 65);
    v102_check_resource(fn_pack_a,     "v102_pack_a",     false, false, 65);
    v102_check_resource(fn_pack_b,     "v102_pack_b",     false, false, 65);
    v102_check_resource(fn_xray_319,   "v102_xray_319",   false, true,  100);
    v102_check_resource(fn_xray_ahead, "v102_xray_ahead", false, true,  100);
    v102_check_resource(fn_xray_slim,  "v102_xray_slim",  false, true,  65);

    // =========================================================================
    // STEP 1: Full 32,000-Tile Production + Adversarial Exactness Gate
    // =========================================================================
    constexpr int M = 1600, N = 10240, K = 4096, TILES = 32000;
    constexpr size_t ASIZE = size_t(M) * K, BSIZE = size_t(N) * K;
    std::vector<uint8_t> ha(ASIZE), hb(BSIZE);
    XorShift32 rng(0x20261223u);
    for (size_t i = 0; i < ASIZE; ++i) ha[i] = sample_pearl_fp8(rng);
    for (size_t i = 0; i < BSIZE; ++i) hb[i] = sample_pearl_fp8(rng);

    std::vector<uint8_t> ha_stress = ha;
    for (int r = 1568; r < 1600; ++r) {
        const int kind = r - 1568;
        for (int k = 0; k < K; ++k) {
            if (kind < 4) ha_stress[size_t(r) * K + k] = 0u;
            else if (kind < 8) ha_stress[size_t(r) * K + k] = uint8_t(((k & 1) ? 0x80u : 0u) | ((k & 3) << 3) | ((k & 6) + 1));
            else if (kind < 16) ha_stress[size_t(r) * K + k] = uint8_t(((k & 1) ? 0x80u : 0u) | (11u << 3) | (k & 7));
            else if (kind < 24) ha_stress[size_t(r) * K + k] = uint8_t(((k & 1) ? 0x80u : 0u) | 0x7eu);
            else {
                uint8_t x = uint8_t(rng.next() & 255u);
                if ((x & 127u) == 127u) x ^= 1u;
                ha_stress[size_t(r) * K + k] = x;
            }
        }
    }

    uint32_t hkey[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint32_t hbound[8] = {0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0x00ffffffu};

    Buffer<uint8_t> da(ASIZE), db(BSIZE);
    Buffer<uint32_t> dkey(8), dbound(8), dcount(1), dhits(TILES), ddig(size_t(TILES) * 8), dfb(1);
    ck(cudaMemcpy(da.p, ha_stress.data(), ASIZE, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb.data(), BSIZE, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dkey.p, hkey, 32, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dbound.p, hbound, 32, cudaMemcpyHostToDevice));

    Buffer<uint8_t> tri_a(25u * 128u * v102::STRIDE_319), tri_b(160u * 128u * v102::STRIDE_319);
    Buffer<uint8_t> p102_a(25u * 128u * v102::STRIDE), p102_b(160u * 128u * v102::STRIDE);

    const int cpu_tiles[16] = {0, 1, 17, 319, 1024, 5000, 12345, 20000, 31360, 31361, 31680, 31681, 31700, 31990, 31998, 31999};
    uint32_t cpu_dig[16][8];
    for (int ti = 0; ti < 16; ++ti) {
        const int id = cpu_tiles[ti], r0 = (id / 320) * 16, c0 = (id % 320) * 32;
        uint32_t msg[16] = {};
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 32; ++c)
                msg[r] = scan_fold21(msg[r], dot(ha_stress.data() + size_t(r0 + r) * K, hb.data() + size_t(c0 + c) * K, K));
        blake3_keyed64(hkey, msg, cpu_dig[ti]);
    }

    // Run CTRL_319 reference
    v102_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v102_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaMemset(dcount.p, 0, 4));
    ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
    {
        const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
        WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v102_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
            da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
            dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, nuls, nulp);
    }
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> ref_dig(size_t(TILES) * 8);
    ck(cudaMemcpy(ref_dig.data(), ddig.p, ref_dig.size() * 4, cudaMemcpyDeviceToHost));
    uint32_t ref_cnt = 0;
    ck(cudaMemcpy(&ref_cnt, dcount.p, 4, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> ref_hits(ref_cnt);
    if (ref_cnt) ck(cudaMemcpy(ref_hits.data(), dhits.p, ref_cnt * 4, cudaMemcpyDeviceToHost));
    std::sort(ref_hits.begin(), ref_hits.end());

    for (int ti = 0; ti < 16; ++ti)
        for (int w = 0; w < 8; ++w)
            if (ref_dig[size_t(cpu_tiles[ti]) * 8 + w] != cpu_dig[ti][w])
                throw std::runtime_error("CTRL_319 disagreed with CPU scalar oracle!");
    std::printf("[V102_STEP1_REF] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%u PASS\n", ref_cnt);

    // Pack V102_SLIM stress panels once
    v102_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, p102_a.p);
    v102_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p102_b.p);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());

    uint32_t* nul32 = nullptr;
    unsigned long long* nul64 = nullptr;
    auto verify_v102 = [&](const char* name, const void* fn_fb, const void* fn_prod,
                           const uint8_t* pa_p, const uint8_t* pb_p) {
        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
        v102_launch(fn_fb, dim3(4000), dim3(256), nullptr,
            pa_p, pb_p, da.p, db.p, dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, dfb.p, nul64);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());

        std::vector<uint32_t> dig(size_t(TILES) * 8);
        ck(cudaMemcpy(dig.data(), ddig.p, dig.size() * 4, cudaMemcpyDeviceToHost));
        uint32_t cnt = 0, fb = 0;
        ck(cudaMemcpy(&cnt, dcount.p, 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(&fb, dfb.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits(cnt);
        if (cnt) ck(cudaMemcpy(hits.data(), dhits.p, cnt * 4, cudaMemcpyDeviceToHost));
        std::sort(hits.begin(), hits.end());

        size_t diff_words = 0, first_diff = 0;
        for (size_t i = 0; i < dig.size(); ++i) {
            if (dig[i] != ref_dig[i]) {
                if (!diff_words) first_diff = i / 8;
                ++diff_words;
            }
        }
        ck(cudaMemset(dcount.p, 0, 4));
        v102_launch(fn_prod, dim3(4000), dim3(256), nullptr,
            pa_p, pb_p, da.p, db.p, dkey.p, dbound.p, dcount.p, dhits.p, nul32, nul32, nul64);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt_nd = 0;
        ck(cudaMemcpy(&cnt_nd, dcount.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits_nd(cnt_nd);
        if (cnt_nd) ck(cudaMemcpy(hits_nd.data(), dhits.p, cnt_nd * 4, cudaMemcpyDeviceToHost));
        std::sort(hits_nd.begin(), hits_nd.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits_nd == ref_hits);
        std::printf("[V102_STEP1_GATE] arm=%-14s all_tiles=32000 diff_words=%zu hits=%u/%u nodig_hits=%u stress_fb=%u %s\n",
            name, diff_words, cnt, ref_cnt, cnt_nd, fb, ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("[V102_STEP1_FAIL] arm=%s first_diff_tile=%zu\n", name, first_diff);
            throw std::runtime_error(std::string("V102 Step 1 gate FAILED for ") + name);
        }
    };
    verify_v102("V102_SELF319", fn_self319, fn_self319, tri_a.p,  tri_b.p);
    verify_v102("V102_END",     fn_end,     fn_end,     tri_a.p,  tri_b.p);
    verify_v102("V102_AHEAD",   fn_ahead,   fn_ahead,   tri_a.p,  tri_b.p);
    verify_v102("V102_SLIM",    fn_slim_fb, fn_slim,    p102_a.p, p102_b.p);

    // =========================================================================
    // STEP 2: Pure Pearl-Distribution 6-Round Rotated Warm ABBA Benchmark
    // =========================================================================
    // CRITICAL: restore clean ha so V102_SLIM's cold raw tiny path reads clean A!
    ck(cudaMemcpy(da.p, ha.data(), ASIZE, cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    struct Timing { std::vector<double> pack_a, pack_b, scan, full; uint32_t real_fb = 0; };
    const v102::Arm arms[5] = {
        v102::ARM_319, v102::ARM_SELF319, v102::ARM_END, v102::ARM_AHEAD, v102::ARM_SLIM
    };
    Timing stats[5];
    Timer t0, t1, t2;

    auto run_timed = [&](int ai, bool record, bool count_fb) {
        const v102::Arm arm = arms[ai];
        const bool is_slim = (arm == v102::ARM_SLIM);
        ck(cudaEventRecord(t0.a));
        if (is_slim) v102_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p102_b.p);
        else         v102_launch(fn_tri_b,  dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
        ck(cudaEventRecord(t0.b));

        ck(cudaMemsetAsync(dcount.p, 0, 4));
        if (count_fb && is_slim) ck(cudaMemsetAsync(dfb.p, 0, 4));
        ck(cudaEventRecord(t1.a));
        if (is_slim) v102_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, p102_a.p);
        else         v102_launch(fn_tri_a,  dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
        ck(cudaEventRecord(t1.b));
        ck(cudaEventRecord(t2.a));
        if (arm == v102::ARM_319) {
            const uint8_t* nul8 = nullptr; const uint64_t* nul64_l = nullptr;
            WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
            const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
            const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
            v102_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
                da.p, db.p, nul8, nul8, ma, mb, nul64_l, M, N, K,
                dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, nuls, nulp);
        } else if (is_slim) {
            const void* fn = count_fb ? fn_slim_fb : fn_slim;
            uint32_t* fb_ptr = count_fb ? dfb.p : nullptr;
            v102_launch(fn, dim3(4000), dim3(256), nullptr,
                p102_a.p, p102_b.p, da.p, db.p, dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, fb_ptr, nul64);
        } else {
            const void* fn = (arm == v102::ARM_SELF319) ? fn_self319 : (arm == v102::ARM_END ? fn_end : fn_ahead);
            v102_launch(fn, dim3(4000), dim3(256), nullptr,
                tri_a.p, tri_b.p, da.p, db.p, dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, nul32, nul64);
        }
        ck(cudaEventRecord(t2.b));
        ck(cudaEventSynchronize(t2.b));
        if (count_fb && is_slim) ck(cudaMemcpy(&stats[ai].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
        if (record) {
            float pb = 0, pa = 0, sc = 0, fu = 0;
            ck(cudaEventElapsedTime(&pb, t0.a, t0.b));
            ck(cudaEventElapsedTime(&pa, t1.a, t1.b));
            ck(cudaEventElapsedTime(&sc, t2.a, t2.b));
            ck(cudaEventElapsedTime(&fu, t1.a, t2.b));
            stats[ai].pack_b.push_back(pb);
            stats[ai].pack_a.push_back(pa);
            stats[ai].scan.push_back(sc);
            stats[ai].full.push_back(fu);
        }
    };

    for (int w = 0; w < 2; ++w)
        for (int ai = 0; ai < 5; ++ai) run_timed(ai, false, w == 0);

    constexpr int ROUNDS = 6;
    for (int r = 0; r < ROUNDS; ++r) {
        for (int k = 0; k < 5; ++k) run_timed((r + k) % 5, true, false);
        for (int k = 4; k >= 0; --k) run_timed((r + k) % 5, true, false);
    }

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    const double total_macs = double(M) * double(N) * double(K);
    const double ctrl_full = median(stats[0].full);
    const double ctrl_scan = median(stats[0].scan);

    std::printf("\n[V102_STEP2_ABBA] rounds=%d samples_per_arm=%zu shape=%dx%dx%d (Pearl-dist warm same-clock)\n",
        ROUNDS, stats[0].full.size(), M, N, K);
    std::printf("%-14s | %8s | %8s | %8s | %8s | %9s | %9s | %8s | %8s | %7s\n",
        "ARM", "packA_ms", "packB_ms", "scan_ms", "full_ms", "scan_TMAC", "full_TMAC", "scan_vs", "full_vs", "real_fb");
    for (int ai = 0; ai < 5; ++ai) {
        const double pa = median(stats[ai].pack_a), pb = median(stats[ai].pack_b);
        const double sc = median(stats[ai].scan), fu = median(stats[ai].full);
        const double sc_t = total_macs / (sc * 1e9), fu_t = total_macs / (fu * 1e9);
        const double spct = 100.0 * (ctrl_scan / sc - 1.0);
        const double fpct = 100.0 * (ctrl_full / fu - 1.0);
        std::printf("%-14s | %8.4f | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %+7.2f%% | %7u\n",
            v102_arm_name(arms[ai]), pa, pb, sc, fu, sc_t, fu_t, spct, fpct, stats[ai].real_fb);
    }

    // =========================================================================
    // STEP 3: V102_S3_XRAY (4 S3 sub-stages + total K32 + replay iters)
    // =========================================================================
    v102_launch(fn_tri_a,  dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, tri_a.p);
    v102_launch(fn_tri_b,  dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    v102_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, p102_a.p);
    v102_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p102_b.p);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());

    Buffer<unsigned long long> ddiag(7);
    auto run_xray = [&](const char* label, const void* fn, const uint8_t* pa_p, const uint8_t* pb_p, double out[8]) {
        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 7 * sizeof(unsigned long long)));
        v102_launch(fn, dim3(4000), dim3(256), nullptr,
            pa_p, pb_p, da.p, db.p, dkey.p, dbound.p, dcount.p, dhits.p, nul32, nul32, ddiag.p);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        unsigned long long h[7] = {};
        ck(cudaMemcpy(h, ddiag.p, sizeof(h), cudaMemcpyDeviceToHost));
        const double n = double(h[6] ? h[6] : 1ull);
        out[0] = double(h[0]) / n;  // S3a_AncF2I
        out[1] = double(h[1]) / n;  // S3b_B5Peel
        out[2] = double(h[2]) / n;  // S3c_Replay
        out[3] = double(h[3]) / n;  // S3d_End
        out[4] = out[0] + out[1] + out[2] + out[3];  // S3_SUM
        out[5] = double(h[4]) / n;  // K32_TOT
        out[6] = out[5] - out[4];   // NON_S3
        out[7] = double(h[5]) / n;  // ITERS
        std::printf("[V102_STEP3_XRAY] %-12s samples=%llu | S3a_AncF2I=%6.1f | S3b_B5Peel=%6.1f | S3c_Replay=%6.1f | S3d_End=%6.1f | S3_SUM=%6.1f | NON_S3=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[4], out[6], out[5], out[7]);
    };
    std::printf("\n");
    double xself[8] = {}, xahead[8] = {}, xslim[8] = {};
    run_xray("V102_SELF319", fn_xray_319,   tri_a.p,  tri_b.p,  xself);
    run_xray("V102_AHEAD",   fn_xray_ahead, tri_a.p,  tri_b.p,  xahead);
    run_xray("V102_SLIM",    fn_xray_slim,  p102_a.p, p102_b.p, xslim);
    std::printf("[V102_XRAY_DELTA] AHEAD-SELF319 | S3a=%+6.1f | S3b=%+6.1f | S3c=%+6.1f | S3d=%+6.1f | S3_SUM=%+6.1f | NON_S3=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
        xahead[0] - xself[0], xahead[1] - xself[1], xahead[2] - xself[2], xahead[3] - xself[3],
        xahead[4] - xself[4], xahead[6] - xself[6], xahead[5] - xself[5], xahead[7] - xself[7]);
    std::printf("[V102_XRAY_DELTA] SLIM-SELF319  | S3a=%+6.1f | S3b=%+6.1f | S3c=%+6.1f | S3d=%+6.1f | S3_SUM=%+6.1f | NON_S3=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
        xslim[0] - xself[0], xslim[1] - xself[1], xslim[2] - xself[2], xslim[3] - xself[3],
        xslim[4] - xself[4], xslim[6] - xself[6], xslim[5] - xself[5], xslim[7] - xself[7]);

    std::printf("[V102_BENCH_DONE] ctrl319_full_ms=%.4f ctrl319_scan_ms=%.4f PASS\n", ctrl_full, ctrl_scan);
    return 0;
}
