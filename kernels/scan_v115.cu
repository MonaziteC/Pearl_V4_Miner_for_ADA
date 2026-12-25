// SPDX-License-Identifier: ISC
// V115 compilation unit & benchmark harness (100% pure cp.async.ca, CG=0, full-power primary baseline):
//  - PRIMARY +0.00% BASELINE & default live arm: V115_BASE_PACED_SP25 (= verbatim V114_PMID_PACED_SP25,
//    verified V114 full-power champion 9.0752 ms / 7.3948 scan_TMAC/s, +2.32% over V113 DB2_PIPE_MID)
//  - V115_PACED_CLEAN_SP25:  Strips DEFER_MAD (+621 cyc dead weight) + hoists next_ptr (clean 2+2+2 SP25)
//  - V115_PACED3_CLEAN_SP25: Clean 3+3 paced cp.async.ca (S1 + j=0, 50% longer hide window) + SP25
//  - V115_PACED_EARLY_SP25:  Clean Early 2+2+2 paced cp.async.ca (TOP + S1 + j=0) + SP25
//  - V115_PACED_SP25_S3OPT:  Clean 2+2+2 SP25 + S3OPT (fused branchless s1_peel + reused sa^sb + non-volatile math)
//  - CTRL_319:               Immutable Step 1 arithmetic oracle only
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V115_DEFINE_KERNELS 1
#include "ada_v115_kernels.cuh"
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

const void* scan_lookup_v115(const char* name) {
    if (!std::strcmp(name, "v115_pack_a"))                return reinterpret_cast<const void*>(v115::v115_pack<1600>);
    if (!std::strcmp(name, "v115_pack_b"))                return reinterpret_cast<const void*>(v115::v115_pack<10240>);
    if (!std::strcmp(name, "v115_base_paced_sp25"))       return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, true,  false, false, false>);
    if (!std::strcmp(name, "v115_base_paced_sp25_fb"))    return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, true,  false, true,  false>);
    if (!std::strcmp(name, "v115_paced_clean_sp25"))      return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, false, false, false, false>);
    if (!std::strcmp(name, "v115_paced_clean_sp25_fb"))   return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, false, false, true,  false>);
    if (!std::strcmp(name, "v115_paced3_clean_sp25"))     return reinterpret_cast<const void*>(v115::v115_scan_db2cta<1, false, false, false, false>);
    if (!std::strcmp(name, "v115_paced3_clean_sp25_fb"))  return reinterpret_cast<const void*>(v115::v115_scan_db2cta<1, false, false, true,  false>);
    if (!std::strcmp(name, "v115_paced_early_sp25"))      return reinterpret_cast<const void*>(v115::v115_scan_db2cta<2, false, false, false, false>);
    if (!std::strcmp(name, "v115_paced_early_sp25_fb"))   return reinterpret_cast<const void*>(v115::v115_scan_db2cta<2, false, false, true,  false>);
    if (!std::strcmp(name, "v115_paced_sp25_s3opt"))      return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, false, true,  false, false>);
    if (!std::strcmp(name, "v115_paced_sp25_s3opt_fb"))   return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, false, true,  true,  false>);
    if (!std::strcmp(name, "v115_xray_base"))             return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, true,  false, false, true>);
    if (!std::strcmp(name, "v115_xray_clean"))            return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, false, false, false, true>);
    if (!std::strcmp(name, "v115_xray_paced3"))           return reinterpret_cast<const void*>(v115::v115_scan_db2cta<1, false, false, false, true>);
    if (!std::strcmp(name, "v115_xray_early"))            return reinterpret_cast<const void*>(v115::v115_scan_db2cta<2, false, false, false, true>);
    if (!std::strcmp(name, "v115_xray_s3opt"))            return reinterpret_cast<const void*>(v115::v115_scan_db2cta<0, false, true,  false, true>);
    return nullptr;
}

v115::Arm v115_selected_arm() {
    const char* env = std::getenv("ADA_V115_ARM");
    if (!env || !*env) return v115::ARM_BASE_PACED_SP25;
    const std::string s(env);
    if (s == "base_paced_sp25" || s == "base")                  return v115::ARM_BASE_PACED_SP25;
    if (s == "paced_clean_sp25" || s == "clean")                return v115::ARM_PACED_CLEAN_SP25;
    if (s == "paced3_clean_sp25" || s == "paced3" || s == "p3") return v115::ARM_PACED3_CLEAN_SP25;
    if (s == "paced_early_sp25" || s == "early")                return v115::ARM_PACED_EARLY_SP25;
    if (s == "paced_sp25_s3opt" || s == "s3opt")                return v115::ARM_PACED_SP25_S3OPT;
    if (s == "319" || s == "ctrl319")                           return v115::ARM_319;
    throw std::runtime_error("ADA_V115_ARM must be one of: base_paced_sp25, paced_clean_sp25, paced3_clean_sp25, paced_early_sp25, paced_sp25_s3opt, 319 (got: " + s + ")");
}

const char* v115_arm_name(v115::Arm arm) {
    switch (arm) {
        case v115::ARM_BASE_PACED_SP25:   return "V115_BASE_PACED_SP25";
        case v115::ARM_PACED_CLEAN_SP25:  return "V115_PACED_CLEAN_SP25";
        case v115::ARM_PACED3_CLEAN_SP25: return "V115_PACED3_CLEAN_SP25";
        case v115::ARM_PACED_EARLY_SP25:  return "V115_PACED_EARLY_SP25";
        case v115::ARM_PACED_SP25_S3OPT:  return "V115_PACED_SP25_S3OPT";
        case v115::ARM_319:               return "CTRL_319";
    }
    return "UNKNOWN";
}

unsigned v115_grid_x(v115::Arm arm) {
    (void)arm;
    return 4000u;
}

size_t v115_dyn_smem(v115::Arm arm) {
    return (arm == v115::ARM_319) ? 0u : v115::SMEM_DB2;
}

int v115_min_cta(v115::Arm arm) {
    return (arm == v115::ARM_319) ? 3 : 2;
}

void v115_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false) {
    if (dyn_smem > 0u) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem)));
    }
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, dyn_smem));
    const size_t total_smem = a.sharedSizeBytes + dyn_smem;
    std::printf("[V115_RESOURCE] kernel=%-26s sm=%d regs=%3d smem=%5zu (static=%5zu dyn=%5zu) local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, total_smem, a.sharedSizeBytes, dyn_smem, a.localSizeBytes, occ);
    if (a.binaryVersion != 89 || (!is_diag && a.localSizeBytes != 0)) {
        throw std::runtime_error(std::string("V115 resource gate failed (sm/local) for ") + label);
    }
    if (min_cta > 0 && occ < min_cta) {
        throw std::runtime_error(std::string("V115 occupancy gate failed for ") + label + " (got " + std::to_string(occ) + ", need " + std::to_string(min_cta) + ")");
    }
}

void v115_launch_scan_on(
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
void v115_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... a) {
        void* ptrs[] = {static_cast<void*>(&a)...};
        ck(cudaLaunchKernel(fn, grid, block, ptrs, 0, stream));
    }, v);
}

} // namespace

int v115_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    NvmlMeter nvml(dev);
    std::printf("[V115_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f primary_baseline=V115_BASE_PACED_SP25 (full-power)\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
        nvml.ok ? "ON" : "OFF", nvml.pl_w);

    const void* fn_arm319       = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a        = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b        = scan_lookup_32("tri_z0_pack_b");
    const void* fn_pack_a       = scan_lookup_v115("v115_pack_a");
    const void* fn_pack_b       = scan_lookup_v115("v115_pack_b");
    const void* fn_base         = scan_lookup_v115("v115_base_paced_sp25");
    const void* fn_base_fb      = scan_lookup_v115("v115_base_paced_sp25_fb");
    const void* fn_clean        = scan_lookup_v115("v115_paced_clean_sp25");
    const void* fn_clean_fb     = scan_lookup_v115("v115_paced_clean_sp25_fb");
    const void* fn_p3           = scan_lookup_v115("v115_paced3_clean_sp25");
    const void* fn_p3_fb        = scan_lookup_v115("v115_paced3_clean_sp25_fb");
    const void* fn_early        = scan_lookup_v115("v115_paced_early_sp25");
    const void* fn_early_fb     = scan_lookup_v115("v115_paced_early_sp25_fb");
    const void* fn_s3opt        = scan_lookup_v115("v115_paced_sp25_s3opt");
    const void* fn_s3opt_fb     = scan_lookup_v115("v115_paced_sp25_s3opt_fb");
    const void* fn_xray_base    = scan_lookup_v115("v115_xray_base");
    const void* fn_xray_clean   = scan_lookup_v115("v115_xray_clean");
    const void* fn_xray_p3      = scan_lookup_v115("v115_xray_paced3");
    const void* fn_xray_early   = scan_lookup_v115("v115_xray_early");
    const void* fn_xray_s3opt   = scan_lookup_v115("v115_xray_s3opt");

    v115_check_resource(fn_base,       "V115_BASE_PACED_SP25",      2, v115::SMEM_DB2, false);
    v115_check_resource(fn_base_fb,    "V115_BASE_PACED_SP25_fb",   2, v115::SMEM_DB2, false);
    v115_check_resource(fn_clean,      "V115_PACED_CLEAN_SP25",     2, v115::SMEM_DB2, false);
    v115_check_resource(fn_clean_fb,   "V115_PACED_CLEAN_SP25_fb",  2, v115::SMEM_DB2, false);
    v115_check_resource(fn_p3,         "V115_PACED3_CLEAN_SP25",    2, v115::SMEM_DB2, false);
    v115_check_resource(fn_p3_fb,      "V115_PACED3_CLEAN_SP25_fb", 2, v115::SMEM_DB2, false);
    v115_check_resource(fn_early,      "V115_PACED_EARLY_SP25",     2, v115::SMEM_DB2, false);
    v115_check_resource(fn_early_fb,   "V115_PACED_EARLY_SP25_fb",  2, v115::SMEM_DB2, false);
    v115_check_resource(fn_s3opt,      "V115_PACED_SP25_S3OPT",     2, v115::SMEM_DB2, false);
    v115_check_resource(fn_s3opt_fb,   "V115_PACED_SP25_S3OPT_fb",  2, v115::SMEM_DB2, false);
    v115_check_resource(fn_pack_a,     "v115_pack_a",               0, 0u,             false);
    v115_check_resource(fn_pack_b,     "v115_pack_b",               0, 0u,             false);
    v115_check_resource(fn_xray_base,  "v115_xray_base",            0, v115::SMEM_DB2, true);
    v115_check_resource(fn_xray_clean, "v115_xray_clean",           0, v115::SMEM_DB2, true);
    v115_check_resource(fn_xray_p3,    "v115_xray_paced3",          0, v115::SMEM_DB2, true);
    v115_check_resource(fn_xray_early, "v115_xray_early",           0, v115::SMEM_DB2, true);
    v115_check_resource(fn_xray_s3opt, "v115_xray_s3opt",           0, v115::SMEM_DB2, true);

    constexpr int M = 1600, N = 10240, K = 4096;
    constexpr size_t TILES = size_t(M / 16) * size_t(N / 32); // 32,000

    std::vector<uint8_t> ha_real(size_t(M) * K), hb_real(size_t(N) * K);
    {
        XorShift32 rng(0x11500001u);
        for (size_t i = 0; i < ha_real.size(); ++i) ha_real[i] = sample_pearl_fp8(rng);
        for (size_t i = 0; i < hb_real.size(); ++i) hb_real[i] = sample_pearl_fp8(rng);
    }
    std::vector<uint8_t> ha_stress = ha_real, hb_stress = hb_real;
    {
        XorShift32 sr(0x1150FEEDu);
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
        0x11500001u, 0x22334455u, 0x66778899u, 0xaabbccddu,
        0xdeadbeefu, 0x13579bdfu, 0x2468ace0u, 0x0fedcba9u
    };
    uint32_t hbound[8] = {
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0x01000000u
    };

    Buffer<uint8_t> da(ha_real.size()), db(hb_real.size());
    Buffer<uint8_t> tri_a(25u * 128u * v115::STRIDE), tri_b(160u * 128u * v115::STRIDE);
    Buffer<uint8_t> pa(25u * 128u * v115::STRIDE),    pb(160u * 128u * v115::STRIDE);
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

    v115_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v115_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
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
        v115_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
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
    std::printf("[V115_STEP1_ORACLE] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%zu PASS\n", ref_hits.size());

    v115_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa.p);
    v115_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb.p);
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> cand_dig(TILES * 8);
    auto verify_v115 = [&](const char* name, v115::Arm arm, const void* fn_fb, const void* fn_prod) -> bool {
        const unsigned gx = v115_grid_x(arm);
        const size_t dsm = v115_dyn_smem(arm);
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        ck(cudaMemset(dfb.p, 0, 4));
        v115_launch_scan_on(fn_fb, gx, dsm, nullptr,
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
        v115_launch_scan_on(fn_prod, gx, dsm, nullptr,
            pa.p, pb.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, nullptr);
        ck(cudaDeviceSynchronize());
        uint32_t cnt2 = 0;
        ck(cudaMemcpy(&cnt2, dcnt.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits2(cnt2);
        if (cnt2) ck(cudaMemcpy(hits2.data(), dhits.p, cnt2 * 4, cudaMemcpyDeviceToHost));
        std::sort(hits2.begin(), hits2.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits2 == ref_hits);
        std::printf("[V115_STEP1_GATE] arm=%-22s all_tiles=%zu diff_words=%zu hits=%zu/%zu nodig_hits=%zu stress_fb=%u %s\n",
            name, TILES, diff_words, hits.size(), ref_hits.size(), hits2.size(), fb, ok ? "PASS" : "FAIL");
        if (!ok && first_diff_tile >= 0) {
            std::printf("[V115_STEP1_FAIL] arm=%s first_diff_tile=%d\n", name, first_diff_tile);
        }
        return ok;
    };

    if (!verify_v115("V115_BASE_PACED_SP25",   v115::ARM_BASE_PACED_SP25,   fn_base_fb,  fn_base))  return 3;
    if (!verify_v115("V115_PACED_CLEAN_SP25",  v115::ARM_PACED_CLEAN_SP25,  fn_clean_fb, fn_clean)) return 3;
    if (!verify_v115("V115_PACED3_CLEAN_SP25", v115::ARM_PACED3_CLEAN_SP25, fn_p3_fb,    fn_p3))    return 3;
    if (!verify_v115("V115_PACED_EARLY_SP25",  v115::ARM_PACED_EARLY_SP25,  fn_early_fb, fn_early)) return 3;
    if (!verify_v115("V115_PACED_SP25_S3OPT",  v115::ARM_PACED_SP25_S3OPT,  fn_s3opt_fb, fn_s3opt)) return 3;

    // =========================================================================
    // STEP 2: PRIMARY FULL-POWER / EPOCH-RESIDENT ABBA vs V115_BASE_PACED_SP25
    //  - pack_b runs once per epoch (timed separately) so L2 isn't artificially flushed between jobs
    // =========================================================================
    ck(cudaMemcpy(da.p, ha_real.data(), ha_real.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb_real.data(), hb_real.size(), cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    const v115::Arm arms[5] = {
        v115::ARM_BASE_PACED_SP25, v115::ARM_PACED_CLEAN_SP25, v115::ARM_PACED3_CLEAN_SP25,
        v115::ARM_PACED_EARLY_SP25, v115::ARM_PACED_SP25_S3OPT
    };
    struct ArmStats { std::vector<float> pa, sc, fu; uint32_t real_fb = 0; };
    ArmStats stats[5];

    auto pack_ab = [&](bool is_a) {
        if (is_a) v115_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa.p);
        else      v115_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb.p);
    };

    auto launch_arm_scan = [&](v115::Arm arm, bool count_fb, uint32_t* dig_dst) {
        const void* fn = nullptr;
        if (arm == v115::ARM_BASE_PACED_SP25)        fn = count_fb ? fn_base_fb  : fn_base;
        else if (arm == v115::ARM_PACED_CLEAN_SP25)  fn = count_fb ? fn_clean_fb : fn_clean;
        else if (arm == v115::ARM_PACED3_CLEAN_SP25) fn = count_fb ? fn_p3_fb    : fn_p3;
        else if (arm == v115::ARM_PACED_EARLY_SP25)  fn = count_fb ? fn_early_fb : fn_early;
        else                                         fn = count_fb ? fn_s3opt_fb : fn_s3opt;
        v115_launch_scan_on(fn, v115_grid_x(arm), v115_dyn_smem(arm), nullptr,
            pa.p, pb.p, dkey.p, dbound.p, dcnt.p, dhits.p, dig_dst, count_fb ? dfb.p : nullptr, nullptr);
    };

    cudaEvent_t ev0, ev1, ev2;
    ck(cudaEventCreate(&ev0)); ck(cudaEventCreate(&ev1)); ck(cudaEventCreate(&ev2));

    // Time packB once (median of 5 runs), then keep B resident across epoch jobs
    std::vector<float> pb_times;
    for (int i = 0; i < 5; ++i) {
        ck(cudaEventRecord(ev0));
        pack_ab(false);
        ck(cudaEventRecord(ev1));
        ck(cudaEventSynchronize(ev1));
        float ms_pb = 0.0f;
        ck(cudaEventElapsedTime(&ms_pb, ev0, ev1));
        pb_times.push_back(ms_pb);
    }
    pack_ab(true);
    ck(cudaDeviceSynchronize());

    for (int ai = 0; ai < 5; ++ai) {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        launch_arm_scan(arms[ai], true, nullptr);
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(&stats[ai].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
    }

    for (int w = 0; w < 2; ++w) {
        for (int ai = 0; ai < 5; ++ai) {
            pack_ab(true);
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
            pack_ab(true);
            ck(cudaEventRecord(ev1));
            ck(cudaMemsetAsync(dcnt.p, 0, 4));
            launch_arm_scan(arms[ai], false, nullptr);
            ck(cudaEventRecord(ev2));
            ck(cudaEventSynchronize(ev2));
            float ms_pa = 0, ms_sc = 0, ms_fu = 0;
            ck(cudaEventElapsedTime(&ms_pa, ev0, ev1));
            ck(cudaEventElapsedTime(&ms_sc, ev1, ev2));
            ck(cudaEventElapsedTime(&ms_fu, ev0, ev2));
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
    const double pb_med = median_of(pb_times);
    const double base_sc = median_of(stats[0].sc);
    const double base_fu = median_of(stats[0].fu);

    std::printf("\n[V115_STEP2_ABBA] rounds=%d samples=%d shape=%dx%dx%d epoch_packB_ms=%.4f (PRIMARY FULL-POWER vs V115_BASE_PACED_SP25)\n",
        ROUNDS, ROUNDS * 2, M, N, K, pb_med);
    std::printf("ARM                    | packA_ms |  scan_ms |  full_ms | scan_TMAC | full_TMAC |  vs_BASE |  full_vs | real_fb\n");
    for (int ai = 0; ai < 5; ++ai) {
        const double pa_m = median_of(stats[ai].pa);
        const double sc = median_of(stats[ai].sc);
        const double fu = median_of(stats[ai].fu);
        const double sc_t = total_tmac / (sc * 1e-3);
        const double fu_t = total_tmac / (fu * 1e-3);
        const double spct = (base_sc / sc - 1.0) * 100.0;
        const double fpct = (base_fu / fu - 1.0) * 100.0;
        std::printf("%-22s | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %+7.2f%% | %7u\n",
            v115_arm_name(arms[ai]), pa_m, sc, fu, sc_t, fu_t, spct, fpct, stats[ai].real_fb);
    }

    // =========================================================================
    // STEP 2B: STEADY-STATE 80-SCAN CONTINUOUS BURST (30-SCAN PRE-WARMUP + NVML TELEMETRY)
    // =========================================================================
    pack_ab(true);
    ck(cudaDeviceSynchronize());
    for (int pw = 0; pw < 30; ++pw) {
        ck(cudaMemsetAsync(dcnt.p, 0, 4));
        launch_arm_scan(v115::ARM_BASE_PACED_SP25, false, nullptr);
    }
    ck(cudaDeviceSynchronize());

    std::printf("\n[V115_STEP2B_BURST] steady-state 80-scan burst per arm (30-scan pre-warmup, last 60 timed, NVML=%s, PL=%.1fW, vs V115_BASE_PACED_SP25)\n",
        nvml.ok ? "ON" : "OFF", nvml.pl_w);
    std::printf("ARM                    |  scan_ms | scan_TMAC |  vs_BASE |  SM_MHz | Power_W | TMAC_perW\n");
    double pwr_base_sc = 0.0;
    for (int ai = 0; ai < 5; ++ai) {
        const v115::Arm arm = arms[ai];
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
        std::printf("%-22s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.2f | %9.5f\n",
            v115_arm_name(arm), sc, sc_t, vs_base, avg_mhz, avg_w, t_per_w);
    }

    // =========================================================================
    // STEP 3: 5-STAGE + GAP X-RAY (cycles per 64x64 tile-K32)
    // =========================================================================
    auto run_xray = [&](const char* label, v115::Arm arm, const void* fn, double (&out)[7]) {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 8 * sizeof(unsigned long long)));
        v115_launch_scan_on(fn, v115_grid_x(arm), v115_dyn_smem(arm), nullptr,
            pa.p, pb.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, ddiag.p);
        ck(cudaDeviceSynchronize());
        unsigned long long h[8] = {};
        ck(cudaMemcpy(h, ddiag.p, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        const double inv = h[6] ? (1.0 / double(h[6])) : 0.0;
        for (int i = 0; i < 6; ++i) out[i] = double(h[i]) * inv;
        out[6] = out[4] - (out[0] + out[1] + out[2] + out[3]);
        std::printf("[V115_STEP3_XRAY] %-22s samples=%llu | S0=%6.1f | S1=%6.1f | S2=%6.1f | S3=%6.1f | GAP=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[6], out[4], out[5]);
    };

    std::printf("\n");
    double x0[7], x1[7], x2[7], x3[7], x4[7];
    run_xray("V115_BASE_PACED_SP25",   v115::ARM_BASE_PACED_SP25,   fn_xray_base,  x0);
    run_xray("V115_PACED_CLEAN_SP25",  v115::ARM_PACED_CLEAN_SP25,  fn_xray_clean, x1);
    run_xray("V115_PACED3_CLEAN_SP25", v115::ARM_PACED3_CLEAN_SP25, fn_xray_p3,    x2);
    run_xray("V115_PACED_EARLY_SP25",  v115::ARM_PACED_EARLY_SP25,  fn_xray_early, x3);
    run_xray("V115_PACED_SP25_S3OPT",  v115::ARM_PACED_SP25_S3OPT,  fn_xray_s3opt, x4);
    auto print_delta = [&](const char* tag, const double (&a)[7], const double (&b)[7]) {
        std::printf("[V115_XRAY_DELTA] %-22s | S0=%+6.1f | S1=%+6.1f | S2=%+6.1f | S3=%+6.1f | GAP=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
            tag, a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[6] - b[6], a[4] - b[4], a[5] - b[5]);
    };
    print_delta("PACED_CLEAN-BASE",  x1, x0);
    print_delta("PACED3_CLEAN-BASE", x2, x0);
    print_delta("PACED_EARLY-BASE",  x3, x0);
    print_delta("PACED_S3OPT-BASE",  x4, x0);

    ck(cudaEventDestroy(ev0)); ck(cudaEventDestroy(ev1)); ck(cudaEventDestroy(ev2));
    std::printf("[V115_BENCH_DONE] base_paced_sp25_abba_scan_ms=%.4f base_paced_sp25_burst_scan_ms=%.4f PASS\n", base_sc, pwr_base_sc);
    return 0;
}
