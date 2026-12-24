// SPDX-License-Identifier: ISC
// V106 compilation unit:
//  - NEW PRIMARY +0.00% BASELINE: V106_BASE_SPREAD (= verbatim V105_E5M2_SPREAD, 175 W champion)
//  - V106_SPREAD_LEAN:    hot/cold split gate + HOIST_AP=false
//  - V106_SPREAD_P8FAST:  SPREAD_LEAN + PACK8_V106=(ea<<4)|ma single-shift + clear+1 tiny/sign reuse
//  - V106_SPREAD_P8HOIST: SPREAD_P8FAST + HOIST_AP=true (A/B isolation)
//  - V106_AHEAD3CTA:      retained 245 W iso-clock comparator
//  - CTRL_319:            immutable Step 1 arithmetic oracle (not primary performance denominator)
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V106_DEFINE_KERNELS 1
#include "ada_v106_kernels.cuh"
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

const void* scan_lookup_v106(const char* name) {
    if (!std::strcmp(name, "v106_pack_a_v105"))       return reinterpret_cast<const void*>(v106::v106_pack<1600,  false>);
    if (!std::strcmp(name, "v106_pack_b_v105"))       return reinterpret_cast<const void*>(v106::v106_pack<10240, false>);
    if (!std::strcmp(name, "v106_pack_a_v106"))       return reinterpret_cast<const void*>(v106::v106_pack<1600,  true>);
    if (!std::strcmp(name, "v106_pack_b_v106"))       return reinterpret_cast<const void*>(v106::v106_pack<10240, true>);
    if (!std::strcmp(name, "v106_base_spread"))       return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  true,  false, false, false, false>);
    if (!std::strcmp(name, "v106_base_spread_fb"))    return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  true,  false, false, true,  false>);
    if (!std::strcmp(name, "v106_spread_lean"))       return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  false, true,  false, false, false>);
    if (!std::strcmp(name, "v106_spread_lean_fb"))    return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  false, true,  false, true,  false>);
    if (!std::strcmp(name, "v106_spread_p8fast"))     return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  false, true,  true,  false, false>);
    if (!std::strcmp(name, "v106_spread_p8fast_fb"))  return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  false, true,  true,  true,  false>);
    if (!std::strcmp(name, "v106_spread_p8hoist"))    return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  true,  true,  true,  false, false>);
    if (!std::strcmp(name, "v106_spread_p8hoist_fb")) return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  true,  true,  true,  true,  false>);
    if (!std::strcmp(name, "v106_ahead3cta"))         return reinterpret_cast<const void*>(v106::v106_scan_3cta<false, false, false, false, false, false>);
    if (!std::strcmp(name, "v106_xray_base_spread"))  return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  true,  false, false, false, true>);
    if (!std::strcmp(name, "v106_xray_spread_lean"))  return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  false, true,  false, false, true>);
    if (!std::strcmp(name, "v106_xray_spread_p8fast"))return reinterpret_cast<const void*>(v106::v106_scan_3cta<true,  false, true,  true,  false, true>);
    if (!std::strcmp(name, "v106_xray_spread_p8hoist"))return reinterpret_cast<const void*>(v106::v106_scan_3cta<true, true,  true,  true,  false, true>);
    if (!std::strcmp(name, "v106_xray_ahead3cta"))    return reinterpret_cast<const void*>(v106::v106_scan_3cta<false, false, false, false, false, true>);
    return nullptr;
}

v106::Arm v106_selected_arm() {
    const char* env = std::getenv("ADA_V106_ARM");
    if (!env || !*env) return v106::ARM_SPREAD_P8FAST;
    const std::string s(env);
    if (s == "base_spread" || s == "base" || s == "e5m2_spread") return v106::ARM_BASE_SPREAD;
    if (s == "spread_lean" || s == "lean")                       return v106::ARM_SPREAD_LEAN;
    if (s == "spread_p8fast" || s == "p8fast")                   return v106::ARM_SPREAD_P8FAST;
    if (s == "spread_p8hoist" || s == "p8hoist")                 return v106::ARM_SPREAD_P8HOIST;
    if (s == "ahead3cta" || s == "ahead")                        return v106::ARM_AHEAD3CTA;
    if (s == "319" || s == "ctrl319")                            return v106::ARM_319;
    throw std::runtime_error("ADA_V106_ARM must be one of: base_spread, spread_lean, spread_p8fast, spread_p8hoist, ahead3cta, 319 (got: " + s + ")");
}

const char* v106_arm_name(v106::Arm arm) {
    switch (arm) {
        case v106::ARM_BASE_SPREAD:    return "V106_BASE_SPREAD";
        case v106::ARM_SPREAD_LEAN:    return "V106_SPREAD_LEAN";
        case v106::ARM_SPREAD_P8FAST:  return "V106_SPREAD_P8FAST";
        case v106::ARM_SPREAD_P8HOIST: return "V106_SPREAD_P8HOIST";
        case v106::ARM_AHEAD3CTA:      return "V106_AHEAD3CTA";
        case v106::ARM_319:            return "CTRL_319";
    }
    return "UNKNOWN";
}

void v106_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0));
    std::printf("[V106_RESOURCE] kernel=%-24s sm=%d regs=%3d smem=%5zu local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, a.sharedSizeBytes, a.localSizeBytes, occ);
    if (a.binaryVersion != 89 || (!is_diag && a.localSizeBytes != 0)) {
        throw std::runtime_error(std::string("V106 resource gate failed (sm/local) for ") + label);
    }
    if (min_cta > 0 && occ < min_cta) {
        throw std::runtime_error(std::string("V106 occupancy gate failed for ") + label + " (got " + std::to_string(occ) + ", need " + std::to_string(min_cta) + ")");
    }
}

void v106_launch_scan_on(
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
void v106_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... a) {
        void* ptrs[] = {static_cast<void*>(&a)...};
        ck(cudaLaunchKernel(fn, grid, block, ptrs, 0, stream));
    }, v);
}

} // namespace

int v106_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    NvmlMeter nvml(dev);
    std::printf("[V106_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f primary_baseline=V106_BASE_SPREAD\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
        nvml.ok ? "ON" : "OFF", nvml.pl_w);
    if (prop.major != 8 || prop.minor != 9) {
        throw std::runtime_error("V106 benchmark requires Ada SM89 (RTX 4070 SUPER)");
    }

    const void* fn_arm319       = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a        = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b        = scan_lookup_32("tri_z0_pack_b");
    const void* fn_p105_a       = scan_lookup_v106("v106_pack_a_v105");
    const void* fn_p105_b       = scan_lookup_v106("v106_pack_b_v105");
    const void* fn_p106_a       = scan_lookup_v106("v106_pack_a_v106");
    const void* fn_p106_b       = scan_lookup_v106("v106_pack_b_v106");
    const void* fn_base         = scan_lookup_v106("v106_base_spread");
    const void* fn_base_fb      = scan_lookup_v106("v106_base_spread_fb");
    const void* fn_lean         = scan_lookup_v106("v106_spread_lean");
    const void* fn_lean_fb      = scan_lookup_v106("v106_spread_lean_fb");
    const void* fn_p8fast       = scan_lookup_v106("v106_spread_p8fast");
    const void* fn_p8fast_fb    = scan_lookup_v106("v106_spread_p8fast_fb");
    const void* fn_p8hoist      = scan_lookup_v106("v106_spread_p8hoist");
    const void* fn_p8hoist_fb   = scan_lookup_v106("v106_spread_p8hoist_fb");
    const void* fn_ahead        = scan_lookup_v106("v106_ahead3cta");
    const void* fn_xray_base    = scan_lookup_v106("v106_xray_base_spread");
    const void* fn_xray_lean    = scan_lookup_v106("v106_xray_spread_lean");
    const void* fn_xray_p8fast  = scan_lookup_v106("v106_xray_spread_p8fast");
    const void* fn_xray_p8hoist = scan_lookup_v106("v106_xray_spread_p8hoist");
    const void* fn_xray_ahead   = scan_lookup_v106("v106_xray_ahead3cta");

    v106_check_resource(fn_base,        "V106_BASE_SPREAD",       3, false);
    v106_check_resource(fn_base_fb,     "V106_BASE_SPREAD_fb",    3, false);
    v106_check_resource(fn_lean,        "V106_SPREAD_LEAN",       3, false);
    v106_check_resource(fn_lean_fb,     "V106_SPREAD_LEAN_fb",    3, false);
    v106_check_resource(fn_p8fast,      "V106_SPREAD_P8FAST",     3, false);
    v106_check_resource(fn_p8fast_fb,   "V106_SPREAD_P8FAST_fb",  3, false);
    v106_check_resource(fn_p8hoist,     "V106_SPREAD_P8HOIST",    3, false);
    v106_check_resource(fn_p8hoist_fb,  "V106_SPREAD_P8HOIST_fb", 3, false);
    v106_check_resource(fn_ahead,       "V106_AHEAD3CTA",         3, false);
    v106_check_resource(fn_p105_a,      "v106_pack_a_v105",       0, false);
    v106_check_resource(fn_p105_b,      "v106_pack_b_v105",       0, false);
    v106_check_resource(fn_p106_a,      "v106_pack_a_v106",       0, false);
    v106_check_resource(fn_p106_b,      "v106_pack_b_v106",       0, false);
    v106_check_resource(fn_xray_base,   "v106_xray_base_spread",  0, true);
    v106_check_resource(fn_xray_lean,   "v106_xray_spread_lean",  0, true);
    v106_check_resource(fn_xray_p8fast, "v106_xray_spread_p8fast",0, true);
    v106_check_resource(fn_xray_p8hoist,"v106_xray_spread_p8hoist",0, true);
    v106_check_resource(fn_xray_ahead,  "v106_xray_ahead3cta",    0, true);

    // =========================================================================
    // STEP 1: Full 32,000-Tile Production + Adversarial Exactness Gate (CTRL_319 Oracle)
    // =========================================================================
    constexpr int M = 1600, N = 10240, K = 4096, TILES = 32000;
    constexpr size_t ASIZE = size_t(M) * K, BSIZE = size_t(N) * K;
    std::vector<uint8_t> ha(ASIZE), hb(BSIZE);
    XorShift32 rng(0x20261226u);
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

    Buffer<uint8_t> tri_a(25u * 128u * v106::STRIDE),  tri_b(160u * 128u * v106::STRIDE);
    Buffer<uint8_t> p105_a(25u * 128u * v106::STRIDE), p105_b(160u * 128u * v106::STRIDE);
    Buffer<uint8_t> p106_a(25u * 128u * v106::STRIDE), p106_b(160u * 128u * v106::STRIDE);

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

    // Run CTRL_319 arithmetic oracle
    v106_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v106_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaMemset(dcount.p, 0, 4));
    ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
    {
        const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
        WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v106_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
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
                throw std::runtime_error("CTRL_319 oracle disagreed with CPU scalar oracle!");
    std::printf("[V106_STEP1_ORACLE] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%u PASS\n", ref_cnt);

    // Pack V105 and V106 stress panels once
    v106_launch(fn_p105_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, p105_a.p);
    v106_launch(fn_p105_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p105_b.p);
    v106_launch(fn_p106_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, p106_a.p);
    v106_launch(fn_p106_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p106_b.p);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());

    uint32_t* nul32 = nullptr;
    unsigned long long* nul64 = nullptr;
    auto verify_v106 = [&](const char* name, const void* fn_fb, const void* fn_prod,
                           const uint8_t* pa_p, const uint8_t* pb_p) {
        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
        v106_launch_scan_on(fn_fb, 4000u, nullptr,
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
        v106_launch_scan_on(fn_prod, 4000u, nullptr,
            pa_p, pb_p, dkey.p, dbound.p, dcount.p, dhits.p, nul32, nul32, nul64);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt_nd = 0;
        ck(cudaMemcpy(&cnt_nd, dcount.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits_nd(cnt_nd);
        if (cnt_nd) ck(cudaMemcpy(hits_nd.data(), dhits.p, cnt_nd * 4, cudaMemcpyDeviceToHost));
        std::sort(hits_nd.begin(), hits_nd.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits_nd == ref_hits);
        std::printf("[V106_STEP1_GATE] arm=%-20s all_tiles=32000 diff_words=%zu hits=%u/%u nodig_hits=%u stress_fb=%u %s\n",
            name, diff_words, cnt, ref_cnt, cnt_nd, fb, ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("[V106_STEP1_FAIL] arm=%s first_diff_tile=%zu\n", name, first_diff);
            throw std::runtime_error(std::string("V106 Step 1 gate FAILED for ") + name);
        }
    };
    verify_v106("V106_BASE_SPREAD",    fn_base_fb,    fn_base,    p105_a.p, p105_b.p);
    verify_v106("V106_SPREAD_LEAN",    fn_lean_fb,    fn_lean,    p105_a.p, p105_b.p);
    verify_v106("V106_SPREAD_P8FAST",  fn_p8fast_fb,  fn_p8fast,  p106_a.p, p106_b.p);
    verify_v106("V106_SPREAD_P8HOIST", fn_p8hoist_fb, fn_p8hoist, p106_a.p, p106_b.p);
    verify_v106("V106_AHEAD3CTA",      fn_ahead,      fn_ahead,   tri_a.p,  tri_b.p);

    // =========================================================================
    // STEP 2: Pure Pearl-Distribution 6-Round Rotated Warm ABBA (vs V106_BASE_SPREAD)
    // =========================================================================
    ck(cudaMemcpy(da.p, ha.data(), ASIZE, cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    struct Timing { std::vector<double> pack_a, pack_b, scan, full; uint32_t real_fb = 0; };
    const v106::Arm arms[5] = {
        v106::ARM_BASE_SPREAD, v106::ARM_SPREAD_LEAN, v106::ARM_SPREAD_P8FAST,
        v106::ARM_SPREAD_P8HOIST, v106::ARM_AHEAD3CTA
    };
    Timing stats[5];
    Timer t0, t1, t2;

    auto pack_for = [&](v106::Arm arm, bool is_a) {
        if (arm == v106::ARM_AHEAD3CTA) {
            if (is_a) v106_launch(fn_tri_a,  dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, tri_a.p);
            else      v106_launch(fn_tri_b,  dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
        } else if (arm == v106::ARM_SPREAD_P8FAST || arm == v106::ARM_SPREAD_P8HOIST) {
            if (is_a) v106_launch(fn_p106_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, p106_a.p);
            else      v106_launch(fn_p106_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p106_b.p);
        } else {
            if (is_a) v106_launch(fn_p105_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, p105_a.p);
            else      v106_launch(fn_p105_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, p105_b.p);
        }
    };

    auto launch_arm_scan = [&](v106::Arm arm, bool count_fb, uint32_t* dig_dst) {
        const void* fn = nullptr;
        const uint8_t* pa_p = p105_a.p;
        const uint8_t* pb_p = p105_b.p;
        const bool has_fb = (arm != v106::ARM_AHEAD3CTA);
        if (arm == v106::ARM_BASE_SPREAD) {
            fn = count_fb ? fn_base_fb : fn_base;
        } else if (arm == v106::ARM_SPREAD_LEAN) {
            fn = count_fb ? fn_lean_fb : fn_lean;
        } else if (arm == v106::ARM_SPREAD_P8FAST) {
            fn = count_fb ? fn_p8fast_fb : fn_p8fast;
            pa_p = p106_a.p; pb_p = p106_b.p;
        } else if (arm == v106::ARM_SPREAD_P8HOIST) {
            fn = count_fb ? fn_p8hoist_fb : fn_p8hoist;
            pa_p = p106_a.p; pb_p = p106_b.p;
        } else {
            fn = fn_ahead;
            pa_p = tri_a.p; pb_p = tri_b.p;
        }
        uint32_t* fb_ptr = (count_fb && has_fb) ? dfb.p : nullptr;
        v106_launch_scan_on(fn, 4000u, nullptr,
            pa_p, pb_p, dkey.p, dbound.p, dcount.p, dhits.p, dig_dst, fb_ptr, nul64);
    };

    auto run_timed = [&](int ai, bool record, bool count_fb) {
        const v106::Arm arm = arms[ai];
        const bool has_fb = (arm != v106::ARM_AHEAD3CTA);

        ck(cudaEventRecord(t0.a));
        pack_for(arm, false);
        ck(cudaEventRecord(t0.b));

        ck(cudaMemsetAsync(dcount.p, 0, 4));
        if (count_fb && has_fb) ck(cudaMemsetAsync(dfb.p, 0, 4));
        ck(cudaEventRecord(t1.a));
        pack_for(arm, true);
        ck(cudaEventRecord(t1.b));
        ck(cudaEventRecord(t2.a));
        launch_arm_scan(arm, count_fb, ddig.p);
        ck(cudaEventRecord(t2.b));
        ck(cudaEventSynchronize(t2.b));
        if (count_fb && has_fb) ck(cudaMemcpy(&stats[ai].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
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
    const double base_full = median(stats[0].full);
    const double base_scan = median(stats[0].scan);

    std::printf("\n[V106_STEP2_ABBA] rounds=%d samples=%zu shape=%dx%dx%d (iso-clock vs NEW BASELINE V106_BASE_SPREAD)\n",
        ROUNDS, stats[0].full.size(), M, N, K);
    std::printf("%-20s | %8s | %8s | %8s | %8s | %9s | %9s | %8s | %8s | %7s\n",
        "ARM", "packA_ms", "packB_ms", "scan_ms", "full_ms", "scan_TMAC", "full_TMAC", "vs_BASE", "full_vs", "real_fb");
    for (int ai = 0; ai < 5; ++ai) {
        const double pa = median(stats[ai].pack_a), pb = median(stats[ai].pack_b);
        const double sc = median(stats[ai].scan), fu = median(stats[ai].full);
        const double sc_t = total_macs / (sc * 1e9), fu_t = total_macs / (fu * 1e9);
        const double spct = 100.0 * (base_scan / sc - 1.0);
        const double fpct = 100.0 * (base_full / fu - 1.0);
        std::printf("%-20s | %8.4f | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %+7.2f%% | %7u\n",
            v106_arm_name(arms[ai]), pa, pb, sc, fu, sc_t, fu_t, spct, fpct, stats[ai].real_fb);
    }

    // =========================================================================
    // STEP 2B: Unblended Steady-State SM_MHz & Power_W (PRIMARY METRIC vs V106_BASE_SPREAD)
    // =========================================================================
    pack_for(v106::ARM_BASE_SPREAD,   true);  pack_for(v106::ARM_BASE_SPREAD,   false);
    pack_for(v106::ARM_SPREAD_P8FAST, true);  pack_for(v106::ARM_SPREAD_P8FAST, false);
    pack_for(v106::ARM_AHEAD3CTA,     true);  pack_for(v106::ARM_AHEAD3CTA,     false);
    ck(cudaDeviceSynchronize());

    std::printf("\n[V106_STEP2B_POWER] steady-state 80-scan burst per arm (last 60 timed, NVML=%s, PL=%.1fW, vs V106_BASE_SPREAD)\n",
        nvml.ok ? "ON" : "OFF", nvml.pl_w);
    std::printf("%-20s | %8s | %9s | %8s | %7s | %7s | %9s\n",
        "ARM", "scan_ms", "scan_TMAC", "vs_BASE", "SM_MHz", "Power_W", "TMAC_perW");
    double pwr_base_sc = 0.0;
    for (int ai = 0; ai < 5; ++ai) {
        const v106::Arm arm = arms[ai];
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
        if (ai == 0) pwr_base_sc = sc;
        const double sc_t = total_macs / (sc * 1e9);
        const double vs_base = 100.0 * (pwr_base_sc / sc - 1.0);
        const double avg_mhz = n_nvml ? (sum_mhz / n_nvml) : 0.0;
        const double avg_w   = n_nvml ? (sum_w / n_nvml) : 0.0;
        const double t_per_w = (avg_w > 1.0) ? (sc_t / avg_w) : 0.0;
        std::printf("%-20s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.2f | %9.5f\n",
            v106_arm_name(arm), sc, sc_t, vs_base, avg_mhz, avg_w, t_per_w);
    }

    // =========================================================================
    // STEP 3: V106 5-Stage X-Ray (Deltas Directly vs V106_BASE_SPREAD)
    // =========================================================================
    Buffer<unsigned long long> ddiag(7);
    auto run_xray = [&](const char* label, const void* fn, const uint8_t* pa_p, const uint8_t* pb_p, double out[6]) {
        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 7 * sizeof(unsigned long long)));
        v106_launch_scan_on(fn, 4000u, nullptr,
            pa_p, pb_p, dkey.p, dbound.p, dcount.p, dhits.p, nul32, nul32, ddiag.p);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        unsigned long long h[7] = {};
        ck(cudaMemcpy(h, ddiag.p, sizeof(h), cudaMemcpyDeviceToHost));
        const double n = double(h[6] ? h[6] : 1ull);
        for (int i = 0; i < 6; ++i) out[i] = double(h[i]) / n;
        std::printf("[V106_STEP3_XRAY] %-20s samples=%llu | S0_Stage=%6.1f | S1_AncGt=%6.1f | S2_IMMA=%6.1f | S3_a2_tri=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[4], out[5]);
    };
    std::printf("\n");
    double xb[6] = {}, xl[6] = {}, xf[6] = {}, xh[6] = {}, xa[6] = {};
    run_xray("V106_BASE_SPREAD",    fn_xray_base,    p105_a.p, p105_b.p, xb);
    run_xray("V106_SPREAD_LEAN",    fn_xray_lean,    p105_a.p, p105_b.p, xl);
    run_xray("V106_SPREAD_P8FAST",  fn_xray_p8fast,  p106_a.p, p106_b.p, xf);
    run_xray("V106_SPREAD_P8HOIST", fn_xray_p8hoist, p106_a.p, p106_b.p, xh);
    run_xray("V106_AHEAD3CTA",      fn_xray_ahead,   tri_a.p,  tri_b.p,  xa);
    auto print_delta = [&](const char* tag, const double (&b)[6]) {
        std::printf("[V106_XRAY_DELTA] %-24s | S0=%+6.1f | S1=%+6.1f | S2=%+6.1f | S3=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
            tag, b[0]-xb[0], b[1]-xb[1], b[2]-xb[2], b[3]-xb[3], b[4]-xb[4], b[5]-xb[5]);
    };
    print_delta("SPREAD_LEAN-BASE",    xl);
    print_delta("SPREAD_P8FAST-BASE",  xf);
    print_delta("SPREAD_P8HOIST-BASE", xh);
    print_delta("AHEAD3CTA-BASE",      xa);

    std::printf("[V106_BENCH_DONE] base_spread_abba_scan_ms=%.4f base_spread_pwr_scan_ms=%.4f PASS\n", base_scan, pwr_base_sc);
    return 0;
}
