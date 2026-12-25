// SPDX-License-Identifier: ISC
// V114 compilation unit & benchmark harness (100% pure cp.async.ca, CG=0, full-power primary baseline):
//  - PRIMARY +0.00% BASELINE & default live arm: V114_BASE_PMID (= verbatim V113_DB2_PIPE_MID,
//    verified all-time full-power champion 8.9994 ms / 7.4570 scan_TMAC/s, 2 CTAs/SM, 49,920 B dyn SMEM)
//  - V114_PMID_SP25:       1-variable ablation vs BASE_PMID: single_pass_tile (25x1 B-snake, 440 -> 220 MiB B DRAM)
//  - V114_PMID_DEFER:      1-variable ablation vs BASE_PMID (folded_tile): independent 3x IMMA(j+1) + deferred mad.lo.s32 + early bp LDS.128
//  - V114_PMID_PACED:      Paced 2+2+2 cp.async.ca (S1 / j=0 / j=1) + DEFER_MAD on folded_tile
//  - V114_PMID_PACED_SP25: Full combo: SP25 + Paced 2+2+2 cp.async.ca + DEFER_MAD
//  - CTRL_319:             Immutable Step 1 arithmetic oracle only
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V114_DEFINE_KERNELS 1
#include "ada_v114_kernels.cuh"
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

const void* scan_lookup_v114(const char* name) {
    if (!std::strcmp(name, "v114_pack_a"))             return reinterpret_cast<const void*>(v114::v114_pack<1600>);
    if (!std::strcmp(name, "v114_pack_b"))             return reinterpret_cast<const void*>(v114::v114_pack<10240>);
    if (!std::strcmp(name, "v114_base_pmid"))          return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, false, false, false, false>);
    if (!std::strcmp(name, "v114_base_pmid_fb"))       return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, false, false, true,  false>);
    if (!std::strcmp(name, "v114_pmid_sp25"))          return reinterpret_cast<const void*>(v114::v114_scan_db2cta<true,  false, false, false, false>);
    if (!std::strcmp(name, "v114_pmid_sp25_fb"))       return reinterpret_cast<const void*>(v114::v114_scan_db2cta<true,  false, false, true,  false>);
    if (!std::strcmp(name, "v114_pmid_defer"))         return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, false, true,  false, false>);
    if (!std::strcmp(name, "v114_pmid_defer_fb"))      return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, false, true,  true,  false>);
    if (!std::strcmp(name, "v114_pmid_paced"))         return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, true,  true,  false, false>);
    if (!std::strcmp(name, "v114_pmid_paced_fb"))      return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, true,  true,  true,  false>);
    if (!std::strcmp(name, "v114_pmid_paced_sp25"))    return reinterpret_cast<const void*>(v114::v114_scan_db2cta<true,  true,  true,  false, false>);
    if (!std::strcmp(name, "v114_pmid_paced_sp25_fb")) return reinterpret_cast<const void*>(v114::v114_scan_db2cta<true,  true,  true,  true,  false>);
    if (!std::strcmp(name, "v114_xray_base_pmid"))     return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, false, false, false, true>);
    if (!std::strcmp(name, "v114_xray_pmid_sp25"))     return reinterpret_cast<const void*>(v114::v114_scan_db2cta<true,  false, false, false, true>);
    if (!std::strcmp(name, "v114_xray_pmid_defer"))    return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, false, true,  false, true>);
    if (!std::strcmp(name, "v114_xray_pmid_paced"))    return reinterpret_cast<const void*>(v114::v114_scan_db2cta<false, true,  true,  false, true>);
    if (!std::strcmp(name, "v114_xray_paced_sp25"))    return reinterpret_cast<const void*>(v114::v114_scan_db2cta<true,  true,  true,  false, true>);
    return nullptr;
}

v114::Arm v114_selected_arm() {
    const char* env = std::getenv("ADA_V114_ARM");
    if (!env || !*env) return v114::ARM_BASE_PMID;
    const std::string s(env);
    if (s == "base_pmid" || s == "base" || s == "pmid")           return v114::ARM_BASE_PMID;
    if (s == "pmid_sp25" || s == "sp25")                          return v114::ARM_PMID_SP25;
    if (s == "pmid_defer" || s == "defer")                        return v114::ARM_PMID_DEFER;
    if (s == "pmid_paced" || s == "paced")                        return v114::ARM_PMID_PACED;
    if (s == "pmid_paced_sp25" || s == "paced_sp25" || s == "ps") return v114::ARM_PMID_PACED_SP25;
    if (s == "319" || s == "ctrl319")                             return v114::ARM_319;
    throw std::runtime_error("ADA_V114_ARM must be one of: base_pmid, pmid_sp25, pmid_defer, pmid_paced, pmid_paced_sp25, 319 (got: " + s + ")");
}

const char* v114_arm_name(v114::Arm arm) {
    switch (arm) {
        case v114::ARM_BASE_PMID:       return "V114_BASE_PMID";
        case v114::ARM_PMID_SP25:       return "V114_PMID_SP25";
        case v114::ARM_PMID_DEFER:      return "V114_PMID_DEFER";
        case v114::ARM_PMID_PACED:      return "V114_PMID_PACED";
        case v114::ARM_PMID_PACED_SP25: return "V114_PMID_PACED_SP25";
        case v114::ARM_319:             return "CTRL_319";
    }
    return "UNKNOWN";
}

unsigned v114_grid_x(v114::Arm arm) {
    (void)arm;
    return 4000u;
}

size_t v114_dyn_smem(v114::Arm arm) {
    return (arm == v114::ARM_319) ? 0u : v114::SMEM_DB2;
}

int v114_min_cta(v114::Arm arm) {
    return (arm == v114::ARM_319) ? 3 : 2;
}

void v114_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false) {
    if (dyn_smem > 0u) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem)));
    }
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, dyn_smem));
    const size_t total_smem = a.sharedSizeBytes + dyn_smem;
    std::printf("[V114_RESOURCE] kernel=%-24s sm=%d regs=%3d smem=%5zu (static=%5zu dyn=%5zu) local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, total_smem, a.sharedSizeBytes, dyn_smem, a.localSizeBytes, occ);
    if (a.binaryVersion != 89 || (!is_diag && a.localSizeBytes != 0)) {
        throw std::runtime_error(std::string("V114 resource gate failed (sm/local) for ") + label);
    }
    if (min_cta > 0 && occ < min_cta) {
        throw std::runtime_error(std::string("V114 occupancy gate failed for ") + label + " (got " + std::to_string(occ) + ", need " + std::to_string(min_cta) + ")");
    }
}

void v114_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag) {
    void* args[] = {
        &pa, &pb, &key, &bound, &count, &hits, &digests, &fb_count, &diag
    };
    ck(cudaLaunchKernel(fn, dim3(grid_x), dim3(256), args, dyn_smem, stream));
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
        if (p_clk(dev_handle, 1u, &mhz) != 0) return false;
        if (p_pwr(dev_handle, &mw) != 0) return false;
        sm_mhz = double(mhz);
        power_w = double(mw) / 1000.0;
        return true;
#else
        (void)sm_mhz; (void)power_w; return false;
#endif
    }
};

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() { uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; s = x; return x; }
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
void v114_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... a) {
        void* ptrs[] = {static_cast<void*>(&a)...};
        ck(cudaLaunchKernel(fn, grid, block, ptrs, 0, stream));
    }, v);
}

} // namespace

int v114_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    NvmlMeter nvml(dev);
    std::printf("[V114_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f primary_baseline=V114_BASE_PMID (full-power)\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
        nvml.ok ? "ON" : "OFF", nvml.pl_w);

    const void* fn_arm319       = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a        = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b        = scan_lookup_32("tri_z0_pack_b");
    const void* fn_pack_a       = scan_lookup_v114("v114_pack_a");
    const void* fn_pack_b       = scan_lookup_v114("v114_pack_b");
    const void* fn_base         = scan_lookup_v114("v114_base_pmid");
    const void* fn_base_fb      = scan_lookup_v114("v114_base_pmid_fb");
    const void* fn_sp25         = scan_lookup_v114("v114_pmid_sp25");
    const void* fn_sp25_fb      = scan_lookup_v114("v114_pmid_sp25_fb");
    const void* fn_defer        = scan_lookup_v114("v114_pmid_defer");
    const void* fn_defer_fb     = scan_lookup_v114("v114_pmid_defer_fb");
    const void* fn_paced        = scan_lookup_v114("v114_pmid_paced");
    const void* fn_paced_fb     = scan_lookup_v114("v114_pmid_paced_fb");
    const void* fn_psp25        = scan_lookup_v114("v114_pmid_paced_sp25");
    const void* fn_psp25_fb     = scan_lookup_v114("v114_pmid_paced_sp25_fb");
    const void* fn_xray_base    = scan_lookup_v114("v114_xray_base_pmid");
    const void* fn_xray_sp25    = scan_lookup_v114("v114_xray_pmid_sp25");
    const void* fn_xray_defer   = scan_lookup_v114("v114_xray_pmid_defer");
    const void* fn_xray_paced   = scan_lookup_v114("v114_xray_pmid_paced");
    const void* fn_xray_psp25   = scan_lookup_v114("v114_xray_paced_sp25");

    v114_check_resource(fn_base,       "V114_BASE_PMID",          2, v114::SMEM_DB2, false);
    v114_check_resource(fn_base_fb,    "V114_BASE_PMID_fb",       2, v114::SMEM_DB2, false);
    v114_check_resource(fn_sp25,       "V114_PMID_SP25",          2, v114::SMEM_DB2, false);
    v114_check_resource(fn_sp25_fb,    "V114_PMID_SP25_fb",       2, v114::SMEM_DB2, false);
    v114_check_resource(fn_defer,      "V114_PMID_DEFER",         2, v114::SMEM_DB2, false);
    v114_check_resource(fn_defer_fb,   "V114_PMID_DEFER_fb",      2, v114::SMEM_DB2, false);
    v114_check_resource(fn_paced,      "V114_PMID_PACED",         2, v114::SMEM_DB2, false);
    v114_check_resource(fn_paced_fb,   "V114_PMID_PACED_fb",      2, v114::SMEM_DB2, false);
    v114_check_resource(fn_psp25,      "V114_PMID_PACED_SP25",    2, v114::SMEM_DB2, false);
    v114_check_resource(fn_psp25_fb,   "V114_PMID_PACED_SP25_fb", 2, v114::SMEM_DB2, false);
    v114_check_resource(fn_pack_a,     "v114_pack_a",             0, 0u,             false);
    v114_check_resource(fn_pack_b,     "v114_pack_b",             0, 0u,             false);
    v114_check_resource(fn_xray_base,  "v114_xray_base_pmid",     0, v114::SMEM_DB2, true);
    v114_check_resource(fn_xray_sp25,  "v114_xray_pmid_sp25",     0, v114::SMEM_DB2, true);
    v114_check_resource(fn_xray_defer, "v114_xray_pmid_defer",    0, v114::SMEM_DB2, true);
    v114_check_resource(fn_xray_paced, "v114_xray_pmid_paced",    0, v114::SMEM_DB2, true);
    v114_check_resource(fn_xray_psp25, "v114_xray_paced_sp25",    0, v114::SMEM_DB2, true);

    constexpr int M = 1600, N = 10240, K = 4096;
    constexpr size_t TILES = size_t(M / 16) * size_t(N / 32); // 32,000

    std::vector<uint8_t> ha_real(size_t(M) * K), hb_real(size_t(N) * K);
    {
        XorShift32 rng(0x11400001u);
        for (size_t i = 0; i < ha_real.size(); ++i) ha_real[i] = sample_pearl_fp8(rng);
        for (size_t i = 0; i < hb_real.size(); ++i) hb_real[i] = sample_pearl_fp8(rng);
    }
    std::vector<uint8_t> ha_stress = ha_real, hb_stress = hb_real;
    {
        XorShift32 sr(0x1140FEEDu);
        for (int r = 0; r < 64; ++r) {
            for (int k = 0; k < K; ++k) {
                const uint32_t v = sr.next();
                ha_stress[size_t(r) * K + k] = (r < 4) ? uint8_t(((v >> 31) << 7) | 0x7eu)
                    : uint8_t(((v >> 31) << 7) | (((v >> 4) & 3u) << 3) | (v & 7u));
                ha_stress[size_t(1536 + r) * K + k] = (r < 4) ? uint8_t(((v >> 31) << 7) | 0x7eu)
                    : uint8_t(((v >> 31) << 7) | (((v >> 4) & 3u) << 3) | (v & 7u));
            }
        }
        for (int r = 0; r < 64; ++r) {
            for (int k = 0; k < K; ++k) {
                const uint32_t v = sr.next();
                hb_stress[size_t(r) * K + k] = (r < 4) ? uint8_t(((v >> 31) << 7) | 0x7eu)
                    : uint8_t(((v >> 31) << 7) | (((v >> 4) & 3u) << 3) | (v & 7u));
            }
        }
    }

    uint32_t hkey[8] = {
        0x11400001u, 0x22334455u, 0x66778899u, 0xaabbccddu,
        0xdeadbeefu, 0x13579bdfu, 0x2468ace0u, 0x0fedcba9u
    };
    uint32_t hbound[8] = {
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0x01000000u
    };

    Buffer<uint8_t> da(ha_real.size()), db(hb_real.size());
    Buffer<uint8_t> tri_a(25u * 128u * v114::STRIDE), tri_b(160u * 128u * v114::STRIDE);
    Buffer<uint8_t> pa(25u * 128u * v114::STRIDE),    pb(160u * 128u * v114::STRIDE);
    Buffer<uint32_t> dkey(8), dbound(8), dcnt(1), dhits(TILES), ddig(TILES * 8), dfb(1);
    Buffer<unsigned long long> ddiag(8);
    ck(cudaMemcpy(dkey.p,   hkey,   sizeof(hkey),   cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dbound.p, hbound, sizeof(hbound), cudaMemcpyHostToDevice));

    // =========================================================================
    // STEP 1: 32,000-TILE EXACTNESS GATE (STRESS + TAIL + 16/16 CPU ORACLE)
    // =========================================================================
    ck(cudaMemcpy(da.p, ha_stress.data(), ha_stress.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb_stress.data(), hb_stress.size(), cudaMemcpyHostToDevice));

    const int cpu_tiles[16] = {0, 1, 17, 319, 1024, 5000, 12345, 20000, 31360, 31361, 31680, 31681, 31700, 31990, 31998, 31999};
    uint32_t cpu_dig[16][8];
    for (int ti = 0; ti < 16; ++ti) {
        const int id = cpu_tiles[ti], r0 = (id / 320) * 16, c0 = (id % 320) * 32;
        uint32_t msg[16] = {};
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 32; ++c)
                msg[r] = scan_fold21(msg[r], dot(ha_stress.data() + size_t(r0 + r) * K, hb_stress.data() + size_t(c0 + c) * K, K));
        blake3_keyed64(hkey, msg, cpu_dig[ti]);
    }

    v114_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v114_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> ref_dig(TILES * 8);
    std::vector<uint32_t> ref_hits;
    {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
        WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v114_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
            da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
            dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, nuls, nulp);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt = 0;
        ck(cudaMemcpy(&cnt, dcnt.p, 4, cudaMemcpyDeviceToHost));
        ref_hits.resize(cnt);
        if (cnt) ck(cudaMemcpy(ref_hits.data(), dhits.p, cnt * 4, cudaMemcpyDeviceToHost));
        std::sort(ref_hits.begin(), ref_hits.end());
        ck(cudaMemcpy(ref_dig.data(), ddig.p, ref_dig.size() * 4, cudaMemcpyDeviceToHost));
    }

    for (int ti = 0; ti < 16; ++ti) {
        for (int w = 0; w < 8; ++w) {
            if (ref_dig[size_t(cpu_tiles[ti]) * 8u + unsigned(w)] != cpu_dig[ti][w]) {
                std::fprintf(stderr, "[ERROR] CTRL_319 vs CPU oracle mismatch at tile %d w=%d\n", cpu_tiles[ti], w);
                return 2;
            }
        }
    }
    std::printf("[V114_STEP1_ORACLE] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%zu PASS\n", ref_hits.size());

    v114_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa.p);
    v114_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb.p);
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> cand_dig(TILES * 8);
    auto verify_v114 = [&](const char* name, v114::Arm arm, const void* fn_fb, const void* fn_prod) -> bool {
        const unsigned gx = v114_grid_x(arm);
        const size_t dsm = v114_dyn_smem(arm);
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        ck(cudaMemset(dfb.p, 0, 4));
        v114_launch_scan_on(fn_fb, gx, dsm, nullptr,
            pa.p, pb.p, dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, dfb.p, nullptr);
        ck(cudaDeviceSynchronize());
        uint32_t cnt = 0, fb = 0;
        ck(cudaMemcpy(&cnt, dcnt.p, 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(&fb,  dfb.p,  4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits(cnt);
        if (cnt) ck(cudaMemcpy(hits.data(), dhits.p, cnt * 4, cudaMemcpyDeviceToHost));
        std::sort(hits.begin(), hits.end());
        ck(cudaMemcpy(cand_dig.data(), ddig.p, cand_dig.size() * 4, cudaMemcpyDeviceToHost));
        size_t diff_words = 0;
        int first_diff_tile = -1;
        for (size_t i = 0; i < ref_dig.size(); ++i) {
            if (cand_dig[i] != ref_dig[i]) {
                if (first_diff_tile < 0) first_diff_tile = int(i / 8);
                ++diff_words;
            }
        }
        ck(cudaMemset(dcnt.p, 0, 4));
        v114_launch_scan_on(fn_prod, gx, dsm, nullptr,
            pa.p, pb.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, nullptr);
        ck(cudaDeviceSynchronize());
        uint32_t cnt2 = 0;
        ck(cudaMemcpy(&cnt2, dcnt.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits2(cnt2);
        if (cnt2) ck(cudaMemcpy(hits2.data(), dhits.p, cnt2 * 4, cudaMemcpyDeviceToHost));
        std::sort(hits2.begin(), hits2.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits2 == ref_hits);
        std::printf("[V114_STEP1_GATE] arm=%-20s all_tiles=%zu diff_words=%zu hits=%zu/%zu nodig_hits=%zu stress_fb=%u %s\n",
            name, TILES, diff_words, hits.size(), ref_hits.size(), hits2.size(), fb, ok ? "PASS" : "FAIL");
        if (!ok && first_diff_tile >= 0) {
            std::printf("[V114_STEP1_FAIL] arm=%s first_diff_tile=%d\n", name, first_diff_tile);
        }
        return ok;
    };

    if (!verify_v114("V114_BASE_PMID",       v114::ARM_BASE_PMID,       fn_base_fb,  fn_base))  return 3;
    if (!verify_v114("V114_PMID_SP25",       v114::ARM_PMID_SP25,       fn_sp25_fb,  fn_sp25))  return 3;
    if (!verify_v114("V114_PMID_DEFER",      v114::ARM_PMID_DEFER,      fn_defer_fb, fn_defer)) return 3;
    if (!verify_v114("V114_PMID_PACED",      v114::ARM_PMID_PACED,      fn_paced_fb, fn_paced)) return 3;
    if (!verify_v114("V114_PMID_PACED_SP25", v114::ARM_PMID_PACED_SP25, fn_psp25_fb, fn_psp25)) return 3;

    // =========================================================================
    // STEP 2: PRIMARY FULL-POWER / ISO-CLOCK ABBA BENCHMARK vs V114_BASE_PMID
    // =========================================================================
    ck(cudaMemcpy(da.p, ha_real.data(), ha_real.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb_real.data(), hb_real.size(), cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    const v114::Arm arms[5] = {
        v114::ARM_BASE_PMID, v114::ARM_PMID_SP25, v114::ARM_PMID_DEFER, v114::ARM_PMID_PACED, v114::ARM_PMID_PACED_SP25
    };
    struct ArmStats { std::vector<float> pa, pb, sc, fu; uint32_t real_fb = 0; };
    ArmStats stats[5];

    auto pack_ab = [&](bool is_a) {
        if (is_a) v114_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa.p);
        else      v114_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb.p);
    };

    auto launch_arm_scan = [&](v114::Arm arm, bool count_fb, uint32_t* dig_dst) {
        const void* fn = nullptr;
        if (arm == v114::ARM_BASE_PMID)          fn = count_fb ? fn_base_fb  : fn_base;
        else if (arm == v114::ARM_PMID_SP25)     fn = count_fb ? fn_sp25_fb  : fn_sp25;
        else if (arm == v114::ARM_PMID_DEFER)    fn = count_fb ? fn_defer_fb : fn_defer;
        else if (arm == v114::ARM_PMID_PACED)    fn = count_fb ? fn_paced_fb : fn_paced;
        else                                     fn = count_fb ? fn_psp25_fb : fn_psp25;
        v114_launch_scan_on(fn, v114_grid_x(arm), v114_dyn_smem(arm), nullptr,
            pa.p, pb.p, dkey.p, dbound.p, dcnt.p, dhits.p, dig_dst, count_fb ? dfb.p : nullptr, nullptr);
    };

    pack_ab(true); pack_ab(false);
    ck(cudaDeviceSynchronize());
    for (int ai = 0; ai < 5; ++ai) {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        launch_arm_scan(arms[ai], true, nullptr);
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(&stats[ai].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
    }

    cudaEvent_t ev0, ev1, ev2, ev3;
    ck(cudaEventCreate(&ev0)); ck(cudaEventCreate(&ev1));
    ck(cudaEventCreate(&ev2)); ck(cudaEventCreate(&ev3));

    for (int w = 0; w < 2; ++w) {
        for (int ai = 0; ai < 5; ++ai) {
            pack_ab(true); pack_ab(false);
            ck(cudaMemsetAsync(dcnt.p, 0, 4));
            launch_arm_scan(arms[ai], false, nullptr);
        }
    }
    ck(cudaDeviceSynchronize());

    constexpr int ROUNDS = 6;
    for (int r = 0; r < ROUNDS; ++r) {
        int order[10] = {0, 1, 2, 3, 4, 4, 3, 2, 1, 0};
        for (int oi = 0; oi < 10; ++oi) {
            const int ai = order[oi];
            ck(cudaEventRecord(ev0));
            pack_ab(false);
            ck(cudaEventRecord(ev1));
            pack_ab(true);
            ck(cudaEventRecord(ev2));
            ck(cudaMemsetAsync(dcnt.p, 0, 4));
            launch_arm_scan(arms[ai], false, nullptr);
            ck(cudaEventRecord(ev3));
            ck(cudaEventSynchronize(ev3));
            float ms_pb = 0, ms_pa = 0, ms_sc = 0, ms_fu = 0;
            ck(cudaEventElapsedTime(&ms_pb, ev0, ev1));
            ck(cudaEventElapsedTime(&ms_pa, ev1, ev2));
            ck(cudaEventElapsedTime(&ms_sc, ev2, ev3));
            ck(cudaEventElapsedTime(&ms_fu, ev1, ev3));
            stats[ai].pb.push_back(ms_pb);
            stats[ai].pa.push_back(ms_pa);
            stats[ai].sc.push_back(ms_sc);
            stats[ai].fu.push_back(ms_fu);
        }
    }

    auto median_of = [](std::vector<float> v) -> double {
        std::sort(v.begin(), v.end());
        return (v.size() & 1) ? double(v[v.size() / 2]) : 0.5 * (double(v[v.size() / 2 - 1]) + double(v[v.size() / 2]));
    };
    const double total_tmac = double(M) * double(N) * double(K) / 1e12;
    const double base_sc = median_of(stats[0].sc);
    const double base_fu = median_of(stats[0].fu);

    std::printf("\n[V114_STEP2_ABBA] rounds=%d samples=%d shape=%dx%dx%d (PRIMARY FULL-POWER vs V114_BASE_PMID)\n",
        ROUNDS, ROUNDS * 2, M, N, K);
    std::printf("ARM                  | packA_ms | packB_ms |  scan_ms |  full_ms | scan_TMAC | full_TMAC |  vs_BASE |  full_vs | real_fb\n");
    for (int ai = 0; ai < 5; ++ai) {
        const double pa_m = median_of(stats[ai].pa);
        const double pb_m = median_of(stats[ai].pb);
        const double sc = median_of(stats[ai].sc);
        const double fu = median_of(stats[ai].fu);
        const double sc_t = total_tmac / (sc * 1e-3);
        const double fu_t = total_tmac / (fu * 1e-3);
        const double spct = (base_sc / sc - 1.0) * 100.0;
        const double fpct = (base_fu / fu - 1.0) * 100.0;
        std::printf("%-20s | %8.4f | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %+7.2f%% | %7u\n",
            v114_arm_name(arms[ai]), pa_m, pb_m, sc, fu, sc_t, fu_t, spct, fpct, stats[ai].real_fb);
    }

    // =========================================================================
    // STEP 2B: STEADY-STATE 80-SCAN SUSTAINED BURST (30-SCAN PRE-WARMUP + NVML TELEMETRY)
    // =========================================================================
    pack_ab(true); pack_ab(false);
    ck(cudaDeviceSynchronize());
    for (int pw = 0; pw < 30; ++pw) {
        ck(cudaMemsetAsync(dcnt.p, 0, 4));
        launch_arm_scan(v114::ARM_BASE_PMID, false, nullptr);
    }
    ck(cudaDeviceSynchronize());

    std::printf("\n[V114_STEP2B_BURST] steady-state 80-scan burst per arm (30-scan pre-warmup, last 60 timed, NVML=%s, PL=%.1fW, vs V114_BASE_PMID)\n",
        nvml.ok ? "ON" : "OFF", nvml.pl_w);
    std::printf("ARM                  |  scan_ms | scan_TMAC |  vs_BASE |  SM_MHz | Power_W | TMAC_perW\n");
    double pwr_base_sc = 0.0;
    for (int ai = 0; ai < 5; ++ai) {
        const v114::Arm arm = arms[ai];
        for (int i = 0; i < 20; ++i) {
            ck(cudaMemsetAsync(dcnt.p, 0, 4));
            launch_arm_scan(arm, false, nullptr);
        }
        ck(cudaDeviceSynchronize());

        double sum_mhz = 0.0, sum_w = 0.0;
        int n_samp = 0;
        ck(cudaEventRecord(ev0));
        for (int i = 0; i < 60; ++i) {
            ck(cudaMemsetAsync(dcnt.p, 0, 4));
            launch_arm_scan(arm, false, nullptr);
            if ((i % 10) == 5) {
                double mhz = 0.0, w = 0.0;
                if (nvml.sample(mhz, w)) { sum_mhz += mhz; sum_w += w; ++n_samp; }
            }
        }
        ck(cudaEventRecord(ev1));
        ck(cudaEventSynchronize(ev1));
        float burst_ms = 0.0f;
        ck(cudaEventElapsedTime(&burst_ms, ev0, ev1));
        const double sc = double(burst_ms) / 60.0;
        const double sc_t = total_tmac / (sc * 1e-3);
        if (ai == 0) pwr_base_sc = sc;
        const double vs_base = (pwr_base_sc / sc - 1.0) * 100.0;
        const double avg_mhz = n_samp ? (sum_mhz / double(n_samp)) : 0.0;
        const double avg_w   = n_samp ? (sum_w   / double(n_samp)) : 0.0;
        const double t_per_w = (avg_w > 1.0) ? (sc_t / avg_w) : 0.0;
        std::printf("%-20s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.2f | %9.5f\n",
            v114_arm_name(arm), sc, sc_t, vs_base, avg_mhz, avg_w, t_per_w);
    }

    // =========================================================================
    // STEP 3: 5-STAGE + GAP X-RAY (cycles per 64x64 tile-K32)
    // =========================================================================
    auto run_xray = [&](const char* label, v114::Arm arm, const void* fn, double (&out)[7]) {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 8 * sizeof(unsigned long long)));
        v114_launch_scan_on(fn, v114_grid_x(arm), v114_dyn_smem(arm), nullptr,
            pa.p, pb.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, ddiag.p);
        ck(cudaDeviceSynchronize());
        unsigned long long h[8] = {};
        ck(cudaMemcpy(h, ddiag.p, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        const double inv = h[6] ? (1.0 / double(h[6])) : 0.0;
        for (int i = 0; i < 6; ++i) out[i] = double(h[i]) * inv;
        out[6] = out[4] - (out[0] + out[1] + out[2] + out[3]);
        std::printf("[V114_STEP3_XRAY] %-20s samples=%llu | S0=%6.1f | S1=%6.1f | S2=%6.1f | S3=%6.1f | GAP=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[6], out[4], out[5]);
    };

    std::printf("\n");
    double x0[7], x1[7], x2[7], x3[7], x4[7];
    run_xray("V114_BASE_PMID",       v114::ARM_BASE_PMID,       fn_xray_base,  x0);
    run_xray("V114_PMID_SP25",       v114::ARM_PMID_SP25,       fn_xray_sp25,  x1);
    run_xray("V114_PMID_DEFER",      v114::ARM_PMID_DEFER,      fn_xray_defer, x2);
    run_xray("V114_PMID_PACED",      v114::ARM_PMID_PACED,      fn_xray_paced, x3);
    run_xray("V114_PMID_PACED_SP25", v114::ARM_PMID_PACED_SP25, fn_xray_psp25, x4);
    auto print_delta = [&](const char* tag, const double (&a)[7], const double (&b)[7]) {
        std::printf("[V114_XRAY_DELTA] %-22s | S0=%+6.1f | S1=%+6.1f | S2=%+6.1f | S3=%+6.1f | GAP=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
            tag, a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[6] - b[6], a[4] - b[4], a[5] - b[5]);
    };
    print_delta("PMID_SP25-BASE",       x1, x0);
    print_delta("PMID_DEFER-BASE",      x2, x0);
    print_delta("PMID_PACED-BASE",      x3, x0);
    print_delta("PMID_PACED_SP25-BASE", x4, x0);

    ck(cudaEventDestroy(ev0)); ck(cudaEventDestroy(ev1));
    ck(cudaEventDestroy(ev2)); ck(cudaEventDestroy(ev3));
    std::printf("[V114_BENCH_DONE] base_pmid_abba_scan_ms=%.4f base_pmid_burst_scan_ms=%.4f PASS\n", base_sc, pwr_base_sc);
    return 0;
}
