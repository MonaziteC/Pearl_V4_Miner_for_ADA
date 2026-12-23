// SPDX-License-Identifier: ISC
// V101 compilation unit: surgical 4x E5M2 QMMA graft onto CTRL_319's exact SMEM body
// (V101_A, V101_A_AHEAD, V101_B) + V101_C 5-stage clock64() X-ray profiler.
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v73_anchor.cuh"
#include "ada_v74_valuation.h"
#include "ada_v75_pack.cuh"
#include "ada_v79_mode.h"
#include "ada_v79_pairs.cuh"
#define ADA_V101_DEFINE_KERNELS 1
#include "ada_v101_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

const void* scan_lookup_v101(const char* name) {
    if (!std::strcmp(name, "v101_pack_a"))       return reinterpret_cast<const void*>(v101::v101_pack<1600>);
    if (!std::strcmp(name, "v101_pack_b"))       return reinterpret_cast<const void*>(v101::v101_pack<10240>);
    if (!std::strcmp(name, "v101_a"))            return reinterpret_cast<const void*>(v101::v101_scan<false, false, false>);
    if (!std::strcmp(name, "v101_a_fb"))         return reinterpret_cast<const void*>(v101::v101_scan<false, false, true>);
    if (!std::strcmp(name, "v101_a_ahead"))      return reinterpret_cast<const void*>(v101::v101_scan<false, true, false>);
    if (!std::strcmp(name, "v101_a_ahead_fb"))   return reinterpret_cast<const void*>(v101::v101_scan<false, true, true>);
    if (!std::strcmp(name, "v101_b"))            return reinterpret_cast<const void*>(v101::v101_scan<true, false, false>);
    if (!std::strcmp(name, "v101_b_fb"))         return reinterpret_cast<const void*>(v101::v101_scan<true, false, true>);
    if (!std::strcmp(name, "v101_xray_319"))     return reinterpret_cast<const void*>(v101::v101_xray<false>);
    if (!std::strcmp(name, "v101_xray_e5m2"))    return reinterpret_cast<const void*>(v101::v101_xray<true>);
    return nullptr;
}

v101::Arm v101_selected_arm() {
    const char* env = std::getenv("ADA_V101_ARM");
    if (!env || !*env) return v101::ARM_V101_A;
    const std::string s(env);
    if (s == "319" || s == "ctrl319") return v101::ARM_319;
    if (s == "v101a" || s == "a") return v101::ARM_V101_A;
    if (s == "v101ahead" || s == "ahead") return v101::ARM_V101_A_AHEAD;
    if (s == "v101b" || s == "b" || s == "sp25") return v101::ARM_V101_B;
    throw std::runtime_error("ADA_V101_ARM must be one of: 319, v101a, v101ahead, v101b (got: " + s + ")");
}

const char* v101_arm_name(v101::Arm arm) {
    switch (arm) {
        case v101::ARM_319:          return "CTRL_319";
        case v101::ARM_V101_A:       return "V101_A";
        case v101::ARM_V101_A_AHEAD: return "V101_A_AHEAD";
        case v101::ARM_V101_B:       return "V101_B_SP25";
    }
    return "UNKNOWN";
}

void v101_check_resource(const void* fn, const char* label, bool require_3cta, bool is_diag = false) {
    // 27,008 B SMEM * 3 = 81,024 B <= 100 KiB: request 100 KiB SMEM carveout so 3 CTAs/SM always fits!
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0));
    std::printf("[V101_RESOURCE] kernel=%-16s sm=%d regs=%2d smem=%5zu local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, a.sharedSizeBytes, a.localSizeBytes, occ);
    if (a.binaryVersion != 89 || (!is_diag && a.localSizeBytes != 0)) {
        throw std::runtime_error(std::string("V101 resource gate failed (sm/local) for ") + label);
    }
    if (require_3cta && occ < 3) {
        std::printf("[V101_WARN] kernel=%s occ=%d (<3 CTAs/SM)\n", label, occ);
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
void v101_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... a) {
        void* ptrs[] = {static_cast<void*>(&a)...};
        ck(cudaLaunchKernel(fn, grid, block, ptrs, 0, stream));
    }, v);
}

} // namespace

int v101_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    std::printf("[V101_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor);
    if (prop.major != 8 || prop.minor != 9) {
        throw std::runtime_error("V101 benchmark requires Ada SM89 (RTX 4070 SUPER)");
    }

    const void* fn_arm319    = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a     = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b     = scan_lookup_32("tri_z0_pack_b");
    const void* fn_pack_a    = scan_lookup_v101("v101_pack_a");
    const void* fn_pack_b    = scan_lookup_v101("v101_pack_b");
    const void* fn_v101a     = scan_lookup_v101("v101_a");
    const void* fn_v101a_fb  = scan_lookup_v101("v101_a_fb");
    const void* fn_v101ah    = scan_lookup_v101("v101_a_ahead");
    const void* fn_v101ah_fb = scan_lookup_v101("v101_a_ahead_fb");
    const void* fn_v101b     = scan_lookup_v101("v101_b");
    const void* fn_v101b_fb  = scan_lookup_v101("v101_b_fb");
    const void* fn_xray_319  = scan_lookup_v101("v101_xray_319");
    const void* fn_xray_e5   = scan_lookup_v101("v101_xray_e5m2");

    v101_check_resource(fn_arm319,   "CTRL_319",     true);
    v101_check_resource(fn_v101a,    "V101_A",       true);
    v101_check_resource(fn_v101ah,   "V101_A_AHEAD", true);
    v101_check_resource(fn_v101b,    "V101_B_SP25",  true);
    v101_check_resource(fn_pack_a,   "v101_pack_a",  false);
    v101_check_resource(fn_pack_b,   "v101_pack_b",  false);
    v101_check_resource(fn_xray_319, "v101_xray_319", false, true);
    v101_check_resource(fn_xray_e5,  "v101_xray_e5",  false, true);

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

    Buffer<uint8_t> tri_a(25u * 128u * 11264u), tri_b(160u * 128u * 11264u);
    Buffer<uint8_t> p101_a(25u * 128u * v101::STRIDE), p101_b(160u * 128u * v101::STRIDE);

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
    v101_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v101_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaMemset(dcount.p, 0, 4));
    ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
    {
        const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
        WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v101_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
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
    std::printf("[V101_STEP1_REF] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%u PASS\n", ref_cnt);

    // Pack V101 stress data once, verify all 3 V101 arms (digest + hits + nodig hits + stress_fb)!
    v101_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, p101_a.p);
    v101_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p101_b.p);
    auto verify_v101 = [&](const char* name, const void* fn_fb, const void* fn_prod) {
        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
        v101_launch(fn_fb, dim3(4000), dim3(256), nullptr,
            p101_a.p, p101_b.p, dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, dfb.p);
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
        // Also verify production no-fb-counter kernel with digest=nullptr
        ck(cudaMemset(dcount.p, 0, 4));
        uint32_t* nul32 = nullptr;
        v101_launch(fn_prod, dim3(4000), dim3(256), nullptr,
            p101_a.p, p101_b.p, dkey.p, dbound.p, dcount.p, dhits.p, nul32, nul32);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt_nd = 0;
        ck(cudaMemcpy(&cnt_nd, dcount.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits_nd(cnt_nd);
        if (cnt_nd) ck(cudaMemcpy(hits_nd.data(), dhits.p, cnt_nd * 4, cudaMemcpyDeviceToHost));
        std::sort(hits_nd.begin(), hits_nd.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits_nd == ref_hits);
        std::printf("[V101_STEP1_GATE] arm=%-14s all_tiles=32000 diff_words=%zu hits=%u/%u nodig_hits=%u stress_fb=%u %s\n",
            name, diff_words, cnt, ref_cnt, cnt_nd, fb, ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("[V101_STEP1_FAIL] arm=%s first_diff_tile=%zu\n", name, first_diff);
            throw std::runtime_error(std::string("V101 Step 1 gate FAILED for ") + name);
        }
    };
    verify_v101("V101_A",       fn_v101a_fb,  fn_v101a);
    verify_v101("V101_A_AHEAD", fn_v101ah_fb, fn_v101ah);
    verify_v101("V101_B_SP25",  fn_v101b_fb,  fn_v101b);

    // =========================================================================
    // STEP 2: Pure Pearl-Distribution 6-Round Rotated Warm ABBA Benchmark
    // =========================================================================
    ck(cudaMemcpy(da.p, ha.data(), ASIZE, cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    struct Timing { std::vector<double> pack_a, pack_b, scan, full; uint32_t real_fb = 0; };
    const v101::Arm arms[4] = {v101::ARM_319, v101::ARM_V101_A, v101::ARM_V101_A_AHEAD, v101::ARM_V101_B};
    Timing stats[4];
    Timer t0, t1, t2;

    auto run_timed = [&](int ai, bool record, bool count_fb) {
        const v101::Arm arm = arms[ai];
        ck(cudaEventRecord(t0.a));
        if (arm == v101::ARM_319) v101_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
        else                      v101_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p101_b.p);
        ck(cudaEventRecord(t0.b));

        ck(cudaMemsetAsync(dcount.p, 0, 4));
        if (count_fb) ck(cudaMemsetAsync(dfb.p, 0, 4));
        ck(cudaEventRecord(t1.a));
        if (arm == v101::ARM_319) v101_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
        else                      v101_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, p101_a.p);
        ck(cudaEventRecord(t1.b));
        ck(cudaEventRecord(t2.a));
        if (arm == v101::ARM_319) {
            const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
            WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
            const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
            const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
            v101_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
                da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
                dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, nuls, nulp);
        } else {
            const void* fn = count_fb
                ? (arm == v101::ARM_V101_A ? fn_v101a_fb : (arm == v101::ARM_V101_A_AHEAD ? fn_v101ah_fb : fn_v101b_fb))
                : (arm == v101::ARM_V101_A ? fn_v101a    : (arm == v101::ARM_V101_A_AHEAD ? fn_v101ah    : fn_v101b));
            uint32_t* fb_ptr = count_fb ? dfb.p : nullptr;
            v101_launch(fn, dim3(4000), dim3(256), nullptr,
                p101_a.p, p101_b.p, dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, fb_ptr);
        }
        ck(cudaEventRecord(t2.b));
        ck(cudaEventSynchronize(t2.b));
        if (count_fb && arm != v101::ARM_319) ck(cudaMemcpy(&stats[ai].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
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
        for (int ai = 0; ai < 4; ++ai) run_timed(ai, false, w == 0);

    constexpr int ROUNDS = 6;
    for (int r = 0; r < ROUNDS; ++r) {
        for (int k = 0; k < 4; ++k) run_timed((r + k) % 4, true, false);
        for (int k = 3; k >= 0; --k) run_timed((r + k) % 4, true, false);
    }

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    const double total_macs = double(M) * double(N) * double(K);
    const double ctrl_full = median(stats[0].full);
    const double ctrl_scan = median(stats[0].scan);

    std::printf("\n[V101_STEP2_ABBA] rounds=%d samples_per_arm=%zu shape=%dx%dx%d (Pearl-dist warm same-clock)\n",
        ROUNDS, stats[0].full.size(), M, N, K);
    std::printf("%-14s | %8s | %8s | %8s | %8s | %9s | %9s | %8s | %8s | %7s\n",
        "ARM", "packA_ms", "packB_ms", "scan_ms", "full_ms", "scan_TMAC", "full_TMAC", "scan_vs", "full_vs", "real_fb");
    for (int ai = 0; ai < 4; ++ai) {
        const double pa = median(stats[ai].pack_a), pb = median(stats[ai].pack_b);
        const double sc = median(stats[ai].scan), fu = median(stats[ai].full);
        const double sc_t = total_macs / (sc * 1e9), fu_t = total_macs / (fu * 1e9);
        const double spct = 100.0 * (ctrl_scan / sc - 1.0);
        const double fpct = 100.0 * (ctrl_full / fu - 1.0);
        std::printf("%-14s | %8.4f | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %+7.2f%% | %7u\n",
            v101_arm_name(arms[ai]), pa, pb, sc, fu, sc_t, fu_t, spct, fpct, stats[ai].real_fb);
    }

    // =========================================================================
    // STEP 3: V101_C 5-Stage clock64() Cycle X-Ray (CTRL_319 vs V101_A)
    // =========================================================================
    Buffer<unsigned long long> ddiag(6);
    Buffer<uint32_t> dsink(1);
    auto run_xray = [&](const char* label, const void* fn, const uint8_t* pa_p, const uint8_t* pb_p, double out_cyc[6]) {
        ck(cudaMemset(ddiag.p, 0, 6 * sizeof(unsigned long long)));
        v101_launch(fn, dim3(4000), dim3(256), nullptr, pa_p, pb_p, ddiag.p, dsink.p);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        unsigned long long h[6] = {};
        ck(cudaMemcpy(h, ddiag.p, sizeof(h), cudaMemcpyDeviceToHost));
        const double n = double(h[5] ? h[5] : 1ull);
        double tot = 0.0;
        for (int i = 0; i < 5; ++i) { out_cyc[i] = double(h[i]) / n; tot += out_cyc[i]; }
        out_cyc[5] = tot;
        std::printf("[V101_STEP3_XRAY] %-10s samples=%llu | S0_StageBAR1=%6.1f (%4.1f%%) | S1_AnchorMMA=%6.1f (%4.1f%%) | S2_IMMA_R240=%6.1f (%4.1f%%) | S3_a2_tri=%6.1f (%4.1f%%) | S4_EndBAR2=%6.1f (%4.1f%%) | SUM=%7.1f cyc/K32\n",
            label, h[5],
            out_cyc[0], 100.0 * out_cyc[0] / tot,
            out_cyc[1], 100.0 * out_cyc[1] / tot,
            out_cyc[2], 100.0 * out_cyc[2] / tot,
            out_cyc[3], 100.0 * out_cyc[3] / tot,
            out_cyc[4], 100.0 * out_cyc[4] / tot,
            tot);
    };
    std::printf("\n");
    double x319[6] = {}, x101[6] = {};
    run_xray("CTRL_319", fn_xray_319, tri_a.p, tri_b.p, x319);
    run_xray("V101_A",   fn_xray_e5,  p101_a.p, p101_b.p, x101);
    std::printf("[V101_XRAY_DELTA] V101_A-319 | S0=%+6.1f | S1_Anchor=%+6.1f | S2_IMMA=%+6.1f | S3_a2_tri=%+6.1f | S4_BAR2=%+6.1f | SUM=%+7.1f cyc\n",
        x101[0] - x319[0], x101[1] - x319[1], x101[2] - x319[2], x101[3] - x319[3], x101[4] - x319[4], x101[5] - x319[5]);

    std::printf("[V101_BENCH_DONE] ctrl319_full_ms=%.4f ctrl319_scan_ms=%.4f PASS\n", ctrl_full, ctrl_scan);
    return 0;
}
