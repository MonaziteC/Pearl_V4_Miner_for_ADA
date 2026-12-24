// SPDX-License-Identifier: ISC
// V105 compilation unit:
//  - V105_AHEAD3CTA:   retained V104_AHEAD3CTA champion control (24,960 B, 3 CTAs/SM, 0 fb)
//  - V105_AHEAD_HOIST: BF16 AHEAD + hoisted ap0/ta0 (-3x LDS.128, -3x LOP3, 0 fb)
//  - V105_E5M2_MX:     E5M2 + PACK8 + exact mx<0x4280 single-site gate (real_fb~4) + hoisted ap0
//  - V105_E5M2_SPREAD: E5M2 interleaved with V/U/W LDSM & IMMA(0) + PACK8 + mx<0x4280 + hoisted ap0
//  - V105_NVML_METER:  dynamic nvml.dll steady-state SM_MHz, Power_W, and TMAC/W per arm
//  - V105_XRAY:        5-stage clock() breakdown (S0_Stage, S1_Anchor, S2_IMMA, S3_a2_tri, K32_TOT, iters)
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V105_DEFINE_KERNELS 1
#include "ada_v105_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

const void* scan_lookup_v105(const char* name) {
    if (!std::strcmp(name, "v105_pack_a"))          return reinterpret_cast<const void*>(v105::v105_pack<1600>);
    if (!std::strcmp(name, "v105_pack_b"))          return reinterpret_cast<const void*>(v105::v105_pack<10240>);
    if (!std::strcmp(name, "v105_ahead3cta"))       return reinterpret_cast<const void*>(v105::v105_scan_3cta<false, false, false, false, false>);
    if (!std::strcmp(name, "v105_ahead_hoist"))     return reinterpret_cast<const void*>(v105::v105_scan_3cta<false, true,  false, false, false>);
    if (!std::strcmp(name, "v105_e5m2_mx"))         return reinterpret_cast<const void*>(v105::v105_scan_3cta<true,  true,  false, false, false>);
    if (!std::strcmp(name, "v105_e5m2_mx_fb"))      return reinterpret_cast<const void*>(v105::v105_scan_3cta<true,  true,  false, true,  false>);
    if (!std::strcmp(name, "v105_e5m2_spread"))     return reinterpret_cast<const void*>(v105::v105_scan_3cta<true,  true,  true,  false, false>);
    if (!std::strcmp(name, "v105_e5m2_spread_fb"))  return reinterpret_cast<const void*>(v105::v105_scan_3cta<true,  true,  true,  true,  false>);
    if (!std::strcmp(name, "v105_xray_ahead3cta"))  return reinterpret_cast<const void*>(v105::v105_scan_3cta<false, false, false, false, true>);
    if (!std::strcmp(name, "v105_xray_ahead_hoist"))return reinterpret_cast<const void*>(v105::v105_scan_3cta<false, true,  false, false, true>);
    if (!std::strcmp(name, "v105_xray_e5m2_mx"))    return reinterpret_cast<const void*>(v105::v105_scan_3cta<true,  true,  false, false, true>);
    if (!std::strcmp(name, "v105_xray_e5m2_spread"))return reinterpret_cast<const void*>(v105::v105_scan_3cta<true,  true,  true,  false, true>);
    return nullptr;
}

v105::Arm v105_selected_arm() {
    const char* env = std::getenv("ADA_V105_ARM");
    if (!env || !*env) return v105::ARM_AHEAD_HOIST;
    const std::string s(env);
    if (s == "319" || s == "ctrl319") return v105::ARM_319;
    if (s == "ahead3cta" || s == "ahead") return v105::ARM_AHEAD3CTA;
    if (s == "ahead_hoist" || s == "hoist") return v105::ARM_AHEAD_HOIST;
    if (s == "e5m2_mx" || s == "mx") return v105::ARM_E5M2_MX;
    if (s == "e5m2_spread" || s == "spread") return v105::ARM_E5M2_SPREAD;
    throw std::runtime_error("ADA_V105_ARM must be one of: 319, ahead3cta, ahead_hoist, e5m2_mx, e5m2_spread (got: " + s + ")");
}

const char* v105_arm_name(v105::Arm arm) {
    switch (arm) {
        case v105::ARM_319:         return "CTRL_319";
        case v105::ARM_AHEAD3CTA:   return "V105_AHEAD3CTA";
        case v105::ARM_AHEAD_HOIST: return "V105_AHEAD_HOIST";
        case v105::ARM_E5M2_MX:     return "V105_E5M2_MX";
        case v105::ARM_E5M2_SPREAD: return "V105_E5M2_SPREAD";
    }
    return "UNKNOWN";
}

void v105_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0));
    std::printf("[V105_RESOURCE] kernel=%-22s sm=%d regs=%3d smem=%5zu local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, a.sharedSizeBytes, a.localSizeBytes, occ);
    if (a.binaryVersion != 89 || (!is_diag && a.localSizeBytes != 0)) {
        throw std::runtime_error(std::string("V105 resource gate failed (sm/local) for ") + label);
    }
    if (min_cta > 0 && occ < min_cta) {
        throw std::runtime_error(std::string("V105 occupancy gate failed for ") + label + " (got " + std::to_string(occ) + ", need " + std::to_string(min_cta) + ")");
    }
}

void v105_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag) {
    void* args[] = {
        &pa, &pb, &key, &bound, &count, &hits, &digests, &fb_count, &diag
    };
    ck(cudaLaunchKernel(fn, dim3(grid_x), dim3(256), args, 0, stream));
}

namespace {

// Lightweight dynamic NVML loader (zero link dependency; graceful no-op if nvml.dll unavailable).
struct NvmlMeter {
    bool ok = false;
    double pl_w = 0.0;
#ifdef _WIN32
    HMODULE mod = nullptr;
    void* dev_handle = nullptr;
    using fn_init_t = int (*)(void);
    using fn_shut_t = int (*)(void);
    using fn_by_pci_t = int (*)(const char*, void**);
    using fn_clk_t = int (*)(void*, unsigned int, unsigned int*);
    using fn_pwr_t = int (*)(void*, unsigned int*);
    fn_shut_t p_shut = nullptr;
    fn_clk_t p_clk = nullptr;
    fn_pwr_t p_pwr = nullptr;
#endif
    explicit NvmlMeter(int cuda_dev) {
#ifdef _WIN32
        mod = LoadLibraryA("nvml.dll");
        if (!mod) mod = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        if (!mod) return;
        auto p_init = reinterpret_cast<fn_init_t>(GetProcAddress(mod, "nvmlInit_v2"));
        p_shut = reinterpret_cast<fn_shut_t>(GetProcAddress(mod, "nvmlShutdown"));
        auto p_by_pci = reinterpret_cast<fn_by_pci_t>(GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId_v2"));
        p_clk = reinterpret_cast<fn_clk_t>(GetProcAddress(mod, "nvmlDeviceGetClockInfo"));
        p_pwr = reinterpret_cast<fn_pwr_t>(GetProcAddress(mod, "nvmlDeviceGetPowerUsage"));
        auto p_pl = reinterpret_cast<fn_pwr_t>(GetProcAddress(mod, "nvmlDeviceGetEnforcedPowerLimit"));
        if (!p_init || !p_shut || !p_by_pci || !p_clk || !p_pwr) return;
        if (p_init() != 0) return;
        char bus_id[64] = {};
        if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), cuda_dev) != cudaSuccess) return;
        if (p_by_pci(bus_id, &dev_handle) != 0 || !dev_handle) return;
        if (p_pl) {
            unsigned int mw = 0;
            if (p_pl(dev_handle, &mw) == 0) pl_w = double(mw) / 1000.0;
        }
        ok = true;
#else
        (void)cuda_dev;
#endif
    }
    ~NvmlMeter() {
#ifdef _WIN32
        if (ok && p_shut) p_shut();
        if (mod) FreeLibrary(mod);
#endif
    }
    bool sample(double& sm_mhz, double& power_w) const {
#ifdef _WIN32
        if (!ok) return false;
        unsigned int mhz = 0, mw = 0;
        if (p_clk(dev_handle, 1u /*NVML_CLOCK_SM*/, &mhz) != 0) return false;
        if (p_pwr(dev_handle, &mw) != 0) return false;
        sm_mhz = double(mhz);
        power_w = double(mw) / 1000.0;
        return true;
#else
        (void)sm_mhz; (void)power_w;
        return false;
#endif
    }
};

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
void v105_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... a) {
        void* ptrs[] = {static_cast<void*>(&a)...};
        ck(cudaLaunchKernel(fn, grid, block, ptrs, 0, stream));
    }, v);
}

} // namespace

int v105_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    NvmlMeter nvml(dev);
    std::printf("[V105_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
        nvml.ok ? "ON" : "OFF", nvml.pl_w);
    if (prop.major != 8 || prop.minor != 9) {
        throw std::runtime_error("V105 benchmark requires Ada SM89 (RTX 4070 SUPER)");
    }

    const void* fn_arm319        = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a         = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b         = scan_lookup_32("tri_z0_pack_b");
    const void* fn_pack_a        = scan_lookup_v105("v105_pack_a");
    const void* fn_pack_b        = scan_lookup_v105("v105_pack_b");
    const void* fn_ahead3cta     = scan_lookup_v105("v105_ahead3cta");
    const void* fn_ahead_hoist   = scan_lookup_v105("v105_ahead_hoist");
    const void* fn_e5m2_mx       = scan_lookup_v105("v105_e5m2_mx");
    const void* fn_e5m2_mx_fb    = scan_lookup_v105("v105_e5m2_mx_fb");
    const void* fn_e5m2_spr      = scan_lookup_v105("v105_e5m2_spread");
    const void* fn_e5m2_spr_fb   = scan_lookup_v105("v105_e5m2_spread_fb");
    const void* fn_xray_ahead    = scan_lookup_v105("v105_xray_ahead3cta");
    const void* fn_xray_hoist    = scan_lookup_v105("v105_xray_ahead_hoist");
    const void* fn_xray_mx       = scan_lookup_v105("v105_xray_e5m2_mx");
    const void* fn_xray_spr      = scan_lookup_v105("v105_xray_e5m2_spread");

    v105_check_resource(fn_arm319,      "CTRL_319",             3, false);
    v105_check_resource(fn_ahead3cta,   "V105_AHEAD3CTA",       3, false);
    v105_check_resource(fn_ahead_hoist, "V105_AHEAD_HOIST",     3, false);
    v105_check_resource(fn_e5m2_mx,     "V105_E5M2_MX",         3, false);
    v105_check_resource(fn_e5m2_mx_fb,  "V105_E5M2_MX_fb",      3, false);
    v105_check_resource(fn_e5m2_spr,    "V105_E5M2_SPREAD",     3, false);
    v105_check_resource(fn_e5m2_spr_fb, "V105_E5M2_SPREAD_fb",  3, false);
    v105_check_resource(fn_pack_a,      "v105_pack_a",          0, false);
    v105_check_resource(fn_pack_b,      "v105_pack_b",          0, false);
    v105_check_resource(fn_xray_ahead,  "v105_xray_ahead3cta",  0, true);
    v105_check_resource(fn_xray_hoist,  "v105_xray_ahead_hoist",0, true);
    v105_check_resource(fn_xray_mx,     "v105_xray_e5m2_mx",    0, true);
    v105_check_resource(fn_xray_spr,    "v105_xray_e5m2_spread",0, true);

    // =========================================================================
    // STEP 1: Full 32,000-Tile Production + Adversarial Exactness Gate
    // =========================================================================
    constexpr int M = 1600, N = 10240, K = 4096, TILES = 32000;
    constexpr size_t ASIZE = size_t(M) * K, BSIZE = size_t(N) * K;
    std::vector<uint8_t> ha(ASIZE), hb(BSIZE);
    XorShift32 rng(0x20261225u);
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

    Buffer<uint8_t> tri_a(25u * 128u * v105::STRIDE), tri_b(160u * 128u * v105::STRIDE);
    Buffer<uint8_t> p105_a(25u * 128u * v105::STRIDE), p105_b(160u * 128u * v105::STRIDE);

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
    v105_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v105_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaMemset(dcount.p, 0, 4));
    ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
    {
        const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
        WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v105_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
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
    std::printf("[V105_STEP1_REF] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%u PASS\n", ref_cnt);

    // Pack V105 E5M2+PACK8 stress panels once
    v105_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, p105_a.p);
    v105_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p105_b.p);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());

    uint32_t* nul32 = nullptr;
    unsigned long long* nul64 = nullptr;
    auto verify_v105 = [&](const char* name, const void* fn_fb, const void* fn_prod,
                           const uint8_t* pa_p, const uint8_t* pb_p) {
        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
        v105_launch_scan_on(fn_fb, 4000u, nullptr,
            pa_p, pb_p, dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, dfb.p, nul64);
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
        v105_launch_scan_on(fn_prod, 4000u, nullptr,
            pa_p, pb_p, dkey.p, dbound.p, dcount.p, dhits.p, nul32, nul32, nul64);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt_nd = 0;
        ck(cudaMemcpy(&cnt_nd, dcount.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits_nd(cnt_nd);
        if (cnt_nd) ck(cudaMemcpy(hits_nd.data(), dhits.p, cnt_nd * 4, cudaMemcpyDeviceToHost));
        std::sort(hits_nd.begin(), hits_nd.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits_nd == ref_hits);
        std::printf("[V105_STEP1_GATE] arm=%-18s all_tiles=32000 diff_words=%zu hits=%u/%u nodig_hits=%u stress_fb=%u %s\n",
            name, diff_words, cnt, ref_cnt, cnt_nd, fb, ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("[V105_STEP1_FAIL] arm=%s first_diff_tile=%zu\n", name, first_diff);
            throw std::runtime_error(std::string("V105 Step 1 gate FAILED for ") + name);
        }
    };
    verify_v105("V105_AHEAD3CTA",   fn_ahead3cta,   fn_ahead3cta,   tri_a.p,  tri_b.p);
    verify_v105("V105_AHEAD_HOIST", fn_ahead_hoist, fn_ahead_hoist, tri_a.p,  tri_b.p);
    verify_v105("V105_E5M2_MX",     fn_e5m2_mx_fb,  fn_e5m2_mx,     p105_a.p, p105_b.p);
    verify_v105("V105_E5M2_SPREAD", fn_e5m2_spr_fb, fn_e5m2_spr,    p105_a.p, p105_b.p);

    // =========================================================================
    // STEP 2: Pure Pearl-Distribution 6-Round Rotated Warm ABBA Benchmark
    // =========================================================================
    ck(cudaMemcpy(da.p, ha.data(), ASIZE, cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    struct Timing { std::vector<double> pack_a, pack_b, scan, full; uint32_t real_fb = 0; };
    const v105::Arm arms[5] = {
        v105::ARM_319, v105::ARM_AHEAD3CTA, v105::ARM_AHEAD_HOIST, v105::ARM_E5M2_MX, v105::ARM_E5M2_SPREAD
    };
    Timing stats[5];
    Timer t0, t1, t2;

    auto launch_arm_scan = [&](v105::Arm arm, bool count_fb, uint32_t* dig_dst) {
        const bool is_e5m2 = (arm == v105::ARM_E5M2_MX || arm == v105::ARM_E5M2_SPREAD);
        if (arm == v105::ARM_319) {
            const uint8_t* nul8 = nullptr; const uint64_t* nul64_l = nullptr;
            WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
            const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
            const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
            v105_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
                da.p, db.p, nul8, nul8, ma, mb, nul64_l, M, N, K,
                dkey.p, dbound.p, dcount.p, dhits.p, dig_dst, nuls, nulp);
        } else {
            const void* fn = nullptr;
            if (arm == v105::ARM_AHEAD3CTA)        fn = fn_ahead3cta;
            else if (arm == v105::ARM_AHEAD_HOIST) fn = fn_ahead_hoist;
            else if (arm == v105::ARM_E5M2_MX)     fn = count_fb ? fn_e5m2_mx_fb  : fn_e5m2_mx;
            else                                   fn = count_fb ? fn_e5m2_spr_fb : fn_e5m2_spr;
            uint32_t* fb_ptr = (count_fb && is_e5m2) ? dfb.p : nullptr;
            v105_launch_scan_on(fn, 4000u, nullptr,
                is_e5m2 ? p105_a.p : tri_a.p, is_e5m2 ? p105_b.p : tri_b.p,
                dkey.p, dbound.p, dcount.p, dhits.p, dig_dst, fb_ptr, nul64);
        }
    };

    auto run_timed = [&](int ai, bool record, bool count_fb) {
        const v105::Arm arm = arms[ai];
        const bool is_e5m2 = (arm == v105::ARM_E5M2_MX || arm == v105::ARM_E5M2_SPREAD);

        ck(cudaEventRecord(t0.a));
        if (is_e5m2) v105_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p105_b.p);
        else         v105_launch(fn_tri_b,  dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
        ck(cudaEventRecord(t0.b));

        ck(cudaMemsetAsync(dcount.p, 0, 4));
        if (count_fb && is_e5m2) ck(cudaMemsetAsync(dfb.p, 0, 4));
        ck(cudaEventRecord(t1.a));
        if (is_e5m2) v105_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, p105_a.p);
        else         v105_launch(fn_tri_a,  dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
        ck(cudaEventRecord(t1.b));
        ck(cudaEventRecord(t2.a));
        launch_arm_scan(arm, count_fb, ddig.p);
        ck(cudaEventRecord(t2.b));
        ck(cudaEventSynchronize(t2.b));
        if (count_fb && is_e5m2) ck(cudaMemcpy(&stats[ai].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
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

    std::printf("\n[V105_STEP2_ABBA] rounds=%d samples_per_arm=%zu shape=%dx%dx%d (Pearl-dist warm same-clock)\n",
        ROUNDS, stats[0].full.size(), M, N, K);
    std::printf("%-18s | %8s | %8s | %8s | %8s | %9s | %9s | %8s | %8s | %7s\n",
        "ARM", "packA_ms", "packB_ms", "scan_ms", "full_ms", "scan_TMAC", "full_TMAC", "scan_vs", "full_vs", "real_fb");
    for (int ai = 0; ai < 5; ++ai) {
        const double pa = median(stats[ai].pack_a), pb = median(stats[ai].pack_b);
        const double sc = median(stats[ai].scan), fu = median(stats[ai].full);
        const double sc_t = total_macs / (sc * 1e9), fu_t = total_macs / (fu * 1e9);
        const double spct = 100.0 * (ctrl_scan / sc - 1.0);
        const double fpct = 100.0 * (ctrl_full / fu - 1.0);
        std::printf("%-18s | %8.4f | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %+7.2f%% | %7u\n",
            v105_arm_name(arms[ai]), pa, pb, sc, fu, sc_t, fu_t, spct, fpct, stats[ai].real_fb);
    }

    // =========================================================================
    // STEP 2B: Unblended Steady-State SM_MHz & Power_W Telemetry (80 scans/arm)
    // =========================================================================
    v105_launch(fn_tri_a,  dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, tri_a.p);
    v105_launch(fn_tri_b,  dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    v105_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, p105_a.p);
    v105_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p105_b.p);
    ck(cudaDeviceSynchronize());

    std::printf("\n[V105_STEP2B_POWER] steady-state 80-scan burst per arm (last 60 timed, NVML=%s, PL=%.1fW)\n",
        nvml.ok ? "ON" : "OFF", nvml.pl_w);
    std::printf("%-18s | %8s | %9s | %7s | %7s | %9s\n",
        "ARM", "scan_ms", "scan_TMAC", "SM_MHz", "Power_W", "TMAC_perW");
    for (int ai = 0; ai < 5; ++ai) {
        const v105::Arm arm = arms[ai];
        // 20 warm scans to let NVML ~100ms power window settle onto this arm alone
        for (int it = 0; it < 20; ++it) {
            ck(cudaMemsetAsync(dcount.p, 0, 4));
            launch_arm_scan(arm, false, nul32);
        }
        ck(cudaDeviceSynchronize());

        double sum_mhz = 0.0, sum_w = 0.0;
        int n_nvml = 0;
        ck(cudaEventRecord(t2.a));
        for (int it = 0; it < 60; ++it) {
            ck(cudaMemsetAsync(dcount.p, 0, 4));
            launch_arm_scan(arm, false, nul32);
            if ((it & 3) == 3) {
                ck(cudaDeviceSynchronize());
                double mhz = 0.0, pw = 0.0;
                if (nvml.sample(mhz, pw)) { sum_mhz += mhz; sum_w += pw; ++n_nvml; }
            }
        }
        ck(cudaEventRecord(t2.b));
        ck(cudaEventSynchronize(t2.b));
        float total_ms = 0.0f;
        ck(cudaEventElapsedTime(&total_ms, t2.a, t2.b));
        const double sc = double(total_ms) / 60.0;
        const double sc_t = total_macs / (sc * 1e9);
        const double avg_mhz = n_nvml ? (sum_mhz / n_nvml) : 0.0;
        const double avg_w   = n_nvml ? (sum_w / n_nvml) : 0.0;
        const double t_per_w = (avg_w > 1.0) ? (sc_t / avg_w) : 0.0;
        std::printf("%-18s | %8.4f | %9.4f | %7.1f | %7.2f | %9.5f\n",
            v105_arm_name(arm), sc, sc_t, avg_mhz, avg_w, t_per_w);
    }

    // =========================================================================
    // STEP 3: V105 5-Stage X-Ray (S0_Stage, S1_Anchor, S2_IMMA, S3_a2_tri, K32_TOT)
    // =========================================================================
    Buffer<unsigned long long> ddiag(7);
    auto run_xray = [&](const char* label, const void* fn, const uint8_t* pa_p, const uint8_t* pb_p, double out[6]) {
        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 7 * sizeof(unsigned long long)));
        v105_launch_scan_on(fn, 4000u, nullptr,
            pa_p, pb_p, dkey.p, dbound.p, dcount.p, dhits.p, nul32, nul32, ddiag.p);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        unsigned long long h[7] = {};
        ck(cudaMemcpy(h, ddiag.p, sizeof(h), cudaMemcpyDeviceToHost));
        const double n = double(h[6] ? h[6] : 1ull);
        for (int i = 0; i < 6; ++i) out[i] = double(h[i]) / n;
        std::printf("[V105_STEP3_XRAY] %-18s samples=%llu | S0_Stage=%6.1f | S1_Anchor=%6.1f | S2_IMMA=%6.1f | S3_a2_tri=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[4], out[5]);
    };
    std::printf("\n");
    double xa[6] = {}, xh[6] = {}, xmx[6] = {}, xsp[6] = {};
    run_xray("V105_AHEAD3CTA",   fn_xray_ahead, tri_a.p,  tri_b.p,  xa);
    run_xray("V105_AHEAD_HOIST", fn_xray_hoist, tri_a.p,  tri_b.p,  xh);
    run_xray("V105_E5M2_MX",     fn_xray_mx,    p105_a.p, p105_b.p, xmx);
    run_xray("V105_E5M2_SPREAD", fn_xray_spr,   p105_a.p, p105_b.p, xsp);
    auto print_delta = [&](const char* tag, const double (&b)[6]) {
        std::printf("[V105_XRAY_DELTA] %-24s | S0=%+6.1f | S1=%+6.1f | S2=%+6.1f | S3=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
            tag, b[0]-xa[0], b[1]-xa[1], b[2]-xa[2], b[3]-xa[3], b[4]-xa[4], b[5]-xa[5]);
    };
    print_delta("AHEAD_HOIST-AHEAD3CTA", xh);
    print_delta("E5M2_MX-AHEAD3CTA",     xmx);
    print_delta("E5M2_SPREAD-AHEAD3CTA", xsp);

    std::printf("[V105_BENCH_DONE] ctrl319_full_ms=%.4f ctrl319_scan_ms=%.4f PASS\n", ctrl_full, ctrl_scan);
    return 0;
}
