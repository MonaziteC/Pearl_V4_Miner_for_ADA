// SPDX-License-Identifier: ISC
// V119 Benchmark, Resource Admission, and Kernel Registry:
//  - Primary FULL-POWER +0.00% baseline & default live arm: V119_BASE_PEEL (= verbatim V116_PACED3_S3OPT2_PEEL)
//  - V119_SC_TRI64:      SCALECOMB (-16) + FUSED_TRI64 (-16) = -32 hot INT32 (100% branchless)
//  - V119_SC_TRI64_NOE0: + NO_E0 (-24, 23.4-sigma, 0.000% real-Pearl trigger) = -56 hot INT32/ALU
//  - V119_NOE0_EB:       + EARLYBAR (S1HOIST=false)
//  - V119_L2DP_CB5:      + inline L2-resident Dp COMPACT_B5 (0 CALL, 0 PACK8 loop) = -89 hot INT32/ALU
//  - CTRL_319:           Immutable Step 1 correctness oracle only.
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V119_DEFINE_KERNELS 1
#include "ada_v119_kernels.cuh"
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

const void* scan_lookup_32(const char*);

const void* scan_lookup_v119(const char* name) {
    if (!std::strcmp(name, "v119_pack_orig_a"))     return reinterpret_cast<const void*>(v119::v119_pack<1600,  false>);
    if (!std::strcmp(name, "v119_pack_orig_b"))     return reinterpret_cast<const void*>(v119::v119_pack<10240, false>);
    if (!std::strcmp(name, "v119_pack_cb5_a"))      return reinterpret_cast<const void*>(v119::v119_pack<1600,  true>);
    if (!std::strcmp(name, "v119_pack_cb5_b"))      return reinterpret_cast<const void*>(v119::v119_pack<10240, true>);
    if (!std::strcmp(name, "v119_base_peel"))       return reinterpret_cast<const void*>(v119::v119_scan_db2cta<false, false, false, 0, false, false>);
    if (!std::strcmp(name, "v119_base_peel_fb"))    return reinterpret_cast<const void*>(v119::v119_scan_db2cta<false, false, false, 0, true,  false>);
    if (!std::strcmp(name, "v119_sc_tri64"))        return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 0, false, false>);
    if (!std::strcmp(name, "v119_sc_tri64_fb"))     return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 0, true,  false>);
    if (!std::strcmp(name, "v119_sc_tri64_noe0"))   return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 1, false, false>);
    if (!std::strcmp(name, "v119_sc_tri64_noe0_fb"))return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 1, true,  false>);
    if (!std::strcmp(name, "v119_noe0_eb"))         return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  true,  1, false, false>);
    if (!std::strcmp(name, "v119_noe0_eb_fb"))      return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  true,  1, true,  false>);
    if (!std::strcmp(name, "v119_l2dp_cb5"))        return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 2, false, false>);
    if (!std::strcmp(name, "v119_l2dp_cb5_fb"))     return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 2, true,  false>);
    if (!std::strcmp(name, "v119_xray_base"))       return reinterpret_cast<const void*>(v119::v119_scan_db2cta<false, false, false, 0, false, true>);
    if (!std::strcmp(name, "v119_xray_sc_tri64"))   return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 0, false, true>);
    if (!std::strcmp(name, "v119_xray_noe0"))       return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 1, false, true>);
    if (!std::strcmp(name, "v119_xray_noe0_eb"))    return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  true,  1, false, true>);
    if (!std::strcmp(name, "v119_xray_l2dp_cb5"))   return reinterpret_cast<const void*>(v119::v119_scan_db2cta<true,  true,  false, 2, false, true>);
    return nullptr;
}

v119::Arm v119_selected_arm() {
    const char* env = std::getenv("ADA_V119_ARM");
    if (!env || !*env) return v119::ARM_BASE_PEEL;
    const std::string s(env);
    if (s == "base_peel" || s == "base")                  return v119::ARM_BASE_PEEL;
    if (s == "sc_tri64" || s == "tri64")                  return v119::ARM_SC_TRI64;
    if (s == "sc_tri64_noe0" || s == "noe0")              return v119::ARM_SC_TRI64_NOE0;
    if (s == "noe0_eb" || s == "eb")                      return v119::ARM_NOE0_EB;
    if (s == "l2dp_cb5" || s == "cb5" || s == "l2dp")     return v119::ARM_L2DP_CB5;
    if (s == "319" || s == "ctrl319")                     return v119::ARM_319;
    throw std::runtime_error("ADA_V119_ARM must be one of: base_peel, sc_tri64, sc_tri64_noe0, noe0_eb, l2dp_cb5, 319 (got: " + s + ")");
}

const char* v119_arm_name(v119::Arm arm) {
    switch (arm) {
        case v119::ARM_BASE_PEEL:     return "V119_BASE_PEEL";
        case v119::ARM_SC_TRI64:      return "V119_SC_TRI64";
        case v119::ARM_SC_TRI64_NOE0: return "V119_SC_TRI64_NOE0";
        case v119::ARM_NOE0_EB:       return "V119_NOE0_EB";
        case v119::ARM_L2DP_CB5:      return "V119_L2DP_CB5";
        case v119::ARM_319:           return "CTRL_319";
    }
    return "UNKNOWN";
}

unsigned v119_grid_x(v119::Arm arm) { (void)arm; return 4000u; }
size_t   v119_dyn_smem(v119::Arm arm) { return (arm == v119::ARM_319) ? 0u : v119::SMEM_DB2; }
int      v119_min_cta(v119::Arm arm)  { return (arm == v119::ARM_319) ? 3 : 2; }

void v119_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false) {
    if (dyn_smem > 0u) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem)));
    }
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, dyn_smem));
    const size_t total_smem = a.sharedSizeBytes + dyn_smem;
    std::printf("[V119_RESOURCE] kernel=%-24s sm=%d regs=%3d smem=%5zu (static=%5zu dyn=%5zu) local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, total_smem, a.sharedSizeBytes, dyn_smem, a.localSizeBytes, occ);
    if (a.binaryVersion != 89)
        throw std::runtime_error(std::string(label) + ": binaryVersion != 89");
    if (!is_diag && a.localSizeBytes != 0)
        throw std::runtime_error(std::string(label) + ": non-zero local/spill bytes");
    if (min_cta > 0 && occ < min_cta)
        throw std::runtime_error(std::string(label) + ": max_blocks_per_sm < required (" + std::to_string(occ) + " < " + std::to_string(min_cta) + ")");
}

void v119_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* dpa, const uint32_t* dpb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag) {
    void* args[] = { &pa, &pb, &dpa, &dpb, &key, &bound, &count, &hits, &digests, &fb_count, &diag };
    ck(cudaLaunchKernel(fn, dim3(grid_x), dim3(256), args, dyn_smem, stream));
}

namespace {

struct NvmlMeter {
    bool ok = false;
    double pl_w = 0.0;
#ifdef _WIN32
    HMODULE dll = nullptr;
    void* dev = nullptr;
    using fn_init_t = int (*)(void);
    using fn_shut_t = int (*)(void);
    using fn_by_pci_t = int (*)(const char*, void**);
    using fn_by_idx_t = int (*)(unsigned, void**);
    using fn_clk_t = int (*)(void*, int, unsigned*);
    using fn_pwr_t = int (*)(void*, unsigned*);
    using fn_pl_t  = int (*)(void*, unsigned*);
    fn_shut_t shut = nullptr;
    fn_clk_t  get_clk = nullptr;
    fn_pwr_t  get_pwr = nullptr;
    explicit NvmlMeter(int cuda_dev) {
        dll = LoadLibraryA("nvml.dll");
        if (!dll) return;
        auto init = reinterpret_cast<fn_init_t>(GetProcAddress(dll, "nvmlInit_v2"));
        shut      = reinterpret_cast<fn_shut_t>(GetProcAddress(dll, "nvmlShutdown"));
        auto by_pci = reinterpret_cast<fn_by_pci_t>(GetProcAddress(dll, "nvmlDeviceGetHandleByPciBusId_v2"));
        auto by_idx = reinterpret_cast<fn_by_idx_t>(GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2"));
        get_clk   = reinterpret_cast<fn_clk_t>(GetProcAddress(dll, "nvmlDeviceGetClockInfo"));
        get_pwr   = reinterpret_cast<fn_pwr_t>(GetProcAddress(dll, "nvmlDeviceGetPowerUsage"));
        auto get_pl = reinterpret_cast<fn_pl_t>(GetProcAddress(dll, "nvmlDeviceGetEnforcedPowerLimit"));
        if (!init || !get_clk || !get_pwr || init() != 0) return;
        char pci[32] = {};
        if (by_pci && cudaDeviceGetPCIBusId(pci, sizeof(pci), cuda_dev) == cudaSuccess) {
            if (by_pci(pci, &dev) != 0) dev = nullptr;
        }
        if (!dev && by_idx) {
            if (by_idx(unsigned(cuda_dev), &dev) != 0) dev = nullptr;
        }
        if (!dev) return;
        unsigned pl_mw = 0;
        if (get_pl && get_pl(dev, &pl_mw) == 0) pl_w = double(pl_mw) * 1e-3;
        ok = true;
    }
    ~NvmlMeter() {
        if (ok && shut) shut();
        if (dll) FreeLibrary(dll);
    }
    bool sample(double& sm_mhz, double& power_w) {
        if (!ok) return false;
        unsigned clk = 0, mw = 0;
        if (get_clk(dev, 1, &clk) != 0 || get_pwr(dev, &mw) != 0) return false;
        sm_mhz = double(clk);
        power_w = double(mw) * 1e-3;
        return true;
    }
#else
    explicit NvmlMeter(int) {}
    bool sample(double&, double&) { return false; }
#endif
};

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() { uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return s = x; }
};

// VERBATIM V116 real Pearl V4 FP8 distribution (iters ~ 0.185)!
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

template<typename... T>
void v119_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... x) {
        void* p[] = { &x... };
        ck(cudaLaunchKernel(fn, grid, block, p, 0, stream));
    }, v);
}

} // namespace

int v119_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    NvmlMeter nvml(dev);
    std::printf("[V119_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f primary_baseline=V119_BASE_PEEL (full-power, real-Pearl dist)\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
        nvml.ok ? "ON" : "OFF", nvml.pl_w);

    const void* fn_arm319       = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a        = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b        = scan_lookup_32("tri_z0_pack_b");
    const void* fn_pack_orig_a  = scan_lookup_v119("v119_pack_orig_a");
    const void* fn_pack_orig_b  = scan_lookup_v119("v119_pack_orig_b");
    const void* fn_pack_cb5_a   = scan_lookup_v119("v119_pack_cb5_a");
    const void* fn_pack_cb5_b   = scan_lookup_v119("v119_pack_cb5_b");
    const void* fn_base         = scan_lookup_v119("v119_base_peel");
    const void* fn_base_fb      = scan_lookup_v119("v119_base_peel_fb");
    const void* fn_tri64        = scan_lookup_v119("v119_sc_tri64");
    const void* fn_tri64_fb     = scan_lookup_v119("v119_sc_tri64_fb");
    const void* fn_noe0         = scan_lookup_v119("v119_sc_tri64_noe0");
    const void* fn_noe0_fb      = scan_lookup_v119("v119_sc_tri64_noe0_fb");
    const void* fn_eb           = scan_lookup_v119("v119_noe0_eb");
    const void* fn_eb_fb        = scan_lookup_v119("v119_noe0_eb_fb");
    const void* fn_l2dp         = scan_lookup_v119("v119_l2dp_cb5");
    const void* fn_l2dp_fb      = scan_lookup_v119("v119_l2dp_cb5_fb");
    const void* fn_xray_base    = scan_lookup_v119("v119_xray_base");
    const void* fn_xray_tri64   = scan_lookup_v119("v119_xray_sc_tri64");
    const void* fn_xray_noe0    = scan_lookup_v119("v119_xray_noe0");
    const void* fn_xray_eb      = scan_lookup_v119("v119_xray_noe0_eb");
    const void* fn_xray_l2dp    = scan_lookup_v119("v119_xray_l2dp_cb5");

    v119_check_resource(fn_base,        "V119_BASE_PEEL",        2, v119::SMEM_DB2, false);
    v119_check_resource(fn_base_fb,     "V119_BASE_PEEL_fb",     2, v119::SMEM_DB2, false);
    v119_check_resource(fn_tri64,       "V119_SC_TRI64",         2, v119::SMEM_DB2, false);
    v119_check_resource(fn_tri64_fb,    "V119_SC_TRI64_fb",      2, v119::SMEM_DB2, false);
    v119_check_resource(fn_noe0,        "V119_SC_TRI64_NOE0",    2, v119::SMEM_DB2, false);
    v119_check_resource(fn_noe0_fb,     "V119_SC_TRI64_NOE0_fb", 2, v119::SMEM_DB2, false);
    v119_check_resource(fn_eb,          "V119_NOE0_EB",          2, v119::SMEM_DB2, false);
    v119_check_resource(fn_eb_fb,       "V119_NOE0_EB_fb",       2, v119::SMEM_DB2, false);
    v119_check_resource(fn_l2dp,        "V119_L2DP_CB5",         2, v119::SMEM_DB2, false);
    v119_check_resource(fn_l2dp_fb,     "V119_L2DP_CB5_fb",      2, v119::SMEM_DB2, false);
    v119_check_resource(fn_pack_orig_a, "v119_pack_orig_a",      0, 0u,             false);
    v119_check_resource(fn_pack_orig_b, "v119_pack_orig_b",      0, 0u,             false);
    v119_check_resource(fn_pack_cb5_a,  "v119_pack_cb5_a",       0, 0u,             false);
    v119_check_resource(fn_pack_cb5_b,  "v119_pack_cb5_b",       0, 0u,             false);
    v119_check_resource(fn_xray_base,   "v119_xray_base",        0, v119::SMEM_DB2, true);
    v119_check_resource(fn_xray_tri64,  "v119_xray_sc_tri64",    0, v119::SMEM_DB2, true);
    v119_check_resource(fn_xray_noe0,   "v119_xray_noe0",        0, v119::SMEM_DB2, true);
    v119_check_resource(fn_xray_eb,     "v119_xray_noe0_eb",     0, v119::SMEM_DB2, true);
    v119_check_resource(fn_xray_l2dp,   "v119_xray_l2dp_cb5",    0, v119::SMEM_DB2, true);

    constexpr int M = 1600, N = 10240, K = 4096;
    constexpr size_t TILES = size_t(M / 16) * size_t(N / 32); // 32,000

    std::vector<uint8_t> ha_real(size_t(M) * K), hb_real(size_t(N) * K);
    {
        XorShift32 rng(0x11900001u);
        for (size_t i = 0; i < ha_real.size(); ++i) ha_real[i] = sample_pearl_fp8(rng);
        for (size_t i = 0; i < hb_real.size(); ++i) hb_real[i] = sample_pearl_fp8(rng);
    }
    std::vector<uint8_t> ha_stress = ha_real, hb_stress = hb_real;
    {
        XorShift32 sr(0x1190FEEDu);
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
        0x11900001u, 0x22334455u, 0x66778899u, 0xaabbccddu,
        0xdeadbeefu, 0x13579bdfu, 0x2468ace0u, 0x0fedcba9u
    };
    uint32_t hbound[8] = {
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0x01000000u
    };

    Buffer<uint8_t>  da(ha_real.size()), db(hb_real.size());
    Buffer<uint8_t>  tri_a(25u * 128u * v119::STRIDE),   tri_b(160u * 128u * v119::STRIDE);
    Buffer<uint8_t>  pa_orig(25u * 128u * v119::STRIDE), pb_orig(160u * 128u * v119::STRIDE);
    Buffer<uint8_t>  pa_cb5(25u * 128u * v119::STRIDE),  pb_cb5(160u * 128u * v119::STRIDE);
    Buffer<uint32_t> dp_a(v119::DP_A_U32), dp_b(v119::DP_B_U32);
    Buffer<uint32_t> dkey(8), dbound(8), dcnt(1), dhits(TILES), ddig(TILES * 8), dfb(1);
    Buffer<unsigned long long> ddiag(8);
    ck(cudaMemcpy(dkey.p,   hkey,   sizeof(hkey),   cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dbound.p, hbound, sizeof(hbound), cudaMemcpyHostToDevice));

    // =========================================================================
    // STEP 1: 32,000-TILE EXACTNESS GATE (STRESS WITH d0/e0 + TAIL + 16/16 CPU ORACLE)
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

    v119_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v119_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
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
        v119_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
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
    std::printf("[V119_STEP1_ORACLE] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%zu PASS\n", ref_hits.size());

    uint32_t* nul32 = nullptr;
    v119_launch(fn_pack_orig_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa_orig.p, nul32);
    v119_launch(fn_pack_orig_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_orig.p, nul32);
    v119_launch(fn_pack_cb5_a,  dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa_cb5.p,  dp_a.p);
    v119_launch(fn_pack_cb5_b,  dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_cb5.p,  dp_b.p);
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> cand_dig(TILES * 8);
    auto verify_v119 = [&](const char* name, v119::Arm arm, const void* fn_fb, const void* fn_prod) -> bool {
        const unsigned gx = v119_grid_x(arm);
        const size_t dsm = v119_dyn_smem(arm);
        const bool cb5 = v119::arm_uses_cb5(arm);
        const uint8_t* pa_p = cb5 ? pa_cb5.p : pa_orig.p;
        const uint8_t* pb_p = cb5 ? pb_cb5.p : pb_orig.p;
        const uint32_t* dpa_p = cb5 ? dp_a.p : nullptr;
        const uint32_t* dpb_p = cb5 ? dp_b.p : nullptr;
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        ck(cudaMemset(dfb.p, 0, 4));
        v119_launch_scan_on(fn_fb, gx, dsm, nullptr,
            pa_p, pb_p, dpa_p, dpb_p, dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, dfb.p, nullptr);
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
        v119_launch_scan_on(fn_prod, gx, dsm, nullptr,
            pa_p, pb_p, dpa_p, dpb_p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, nullptr);
        ck(cudaDeviceSynchronize());
        uint32_t cnt2 = 0;
        ck(cudaMemcpy(&cnt2, dcnt.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits2(cnt2);
        if (cnt2) ck(cudaMemcpy(hits2.data(), dhits.p, cnt2 * 4, cudaMemcpyDeviceToHost));
        std::sort(hits2.begin(), hits2.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits2 == ref_hits);
        std::printf("[V119_STEP1_GATE] arm=%-22s all_tiles=%zu diff_words=%zu hits=%zu/%zu nodig_hits=%zu stress_fb=%u %s\n",
            name, TILES, diff_words, hits.size(), ref_hits.size(), hits2.size(), fb, ok ? "PASS" : "FAIL");
        if (!ok && first_diff_tile >= 0) {
            std::printf("[V119_STEP1_FAIL] arm=%s first_diff_tile=%d\n", name, first_diff_tile);
        }
        return ok;
    };

    if (!verify_v119("V119_BASE_PEEL",     v119::ARM_BASE_PEEL,     fn_base_fb,  fn_base))  return 3;
    if (!verify_v119("V119_SC_TRI64",      v119::ARM_SC_TRI64,      fn_tri64_fb, fn_tri64)) return 3;
    if (!verify_v119("V119_SC_TRI64_NOE0", v119::ARM_SC_TRI64_NOE0, fn_noe0_fb,  fn_noe0))  return 3;
    if (!verify_v119("V119_NOE0_EB",       v119::ARM_NOE0_EB,       fn_eb_fb,    fn_eb))    return 3;
    if (!verify_v119("V119_L2DP_CB5",      v119::ARM_L2DP_CB5,      fn_l2dp_fb,  fn_l2dp))  return 3;

    // =========================================================================
    // STEP 2: PRIMARY FULL-POWER / EPOCH-RESIDENT ABBA vs V119_BASE_PEEL (REAL PEARL DIST)
    // =========================================================================
    ck(cudaMemcpy(da.p, ha_real.data(), ha_real.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb_real.data(), hb_real.size(), cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    const v119::Arm arms[5] = {
        v119::ARM_BASE_PEEL, v119::ARM_SC_TRI64, v119::ARM_SC_TRI64_NOE0,
        v119::ARM_NOE0_EB, v119::ARM_L2DP_CB5
    };
    struct ArmStats { std::vector<float> pa, sc, fu; uint32_t real_fb = 0; };
    ArmStats stats[5];

    auto pack_a_for = [&](v119::Arm arm) {
        if (v119::arm_uses_cb5(arm)) v119_launch(fn_pack_cb5_a,  dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, pa_cb5.p,  dp_a.p);
        else                         v119_launch(fn_pack_orig_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, pa_orig.p, nul32);
    };

    auto launch_arm_scan = [&](v119::Arm arm, bool count_fb, uint32_t* dig_dst) {
        const void* fn = nullptr;
        if (arm == v119::ARM_BASE_PEEL)          fn = count_fb ? fn_base_fb  : fn_base;
        else if (arm == v119::ARM_SC_TRI64)      fn = count_fb ? fn_tri64_fb : fn_tri64;
        else if (arm == v119::ARM_SC_TRI64_NOE0) fn = count_fb ? fn_noe0_fb  : fn_noe0;
        else if (arm == v119::ARM_NOE0_EB)       fn = count_fb ? fn_eb_fb    : fn_eb;
        else                                     fn = count_fb ? fn_l2dp_fb  : fn_l2dp;
        const bool cb5 = v119::arm_uses_cb5(arm);
        v119_launch_scan_on(fn, v119_grid_x(arm), v119_dyn_smem(arm), nullptr,
            cb5 ? pa_cb5.p : pa_orig.p, cb5 ? pb_cb5.p : pb_orig.p,
            cb5 ? dp_a.p : nullptr, cb5 ? dp_b.p : nullptr,
            dkey.p, dbound.p, dcnt.p, dhits.p, dig_dst, count_fb ? dfb.p : nullptr, nullptr);
    };

    cudaEvent_t ev0, ev1, ev2;
    ck(cudaEventCreate(&ev0)); ck(cudaEventCreate(&ev1)); ck(cudaEventCreate(&ev2));

    std::vector<float> pb_times;
    for (int i = 0; i < 5; ++i) {
        ck(cudaEventRecord(ev0));
        v119_launch(fn_pack_cb5_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_cb5.p, dp_b.p);
        ck(cudaEventRecord(ev1));
        ck(cudaEventSynchronize(ev1));
        float ms_pb = 0.0f;
        ck(cudaEventElapsedTime(&ms_pb, ev0, ev1));
        pb_times.push_back(ms_pb);
    }
    v119_launch(fn_pack_orig_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_orig.p, nul32);
    v119_launch(fn_pack_orig_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa_orig.p, nul32);
    v119_launch(fn_pack_cb5_a,  dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa_cb5.p,  dp_a.p);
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
            pack_a_for(arms[ai]);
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
            pack_a_for(arms[ai]);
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

    std::printf("\n[V119_STEP2_ABBA] rounds=%d samples=%d shape=%dx%dx%d epoch_packB_ms=%.4f (PRIMARY FULL-POWER vs V119_BASE_PEEL)\n",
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
            v119_arm_name(arms[ai]), pa_m, sc, fu, sc_t, fu_t, spct, fpct, stats[ai].real_fb);
    }

    // =========================================================================
    // STEP 2B: STEADY-STATE 80-SCAN CONTINUOUS BURST (30-SCAN PRE-WARMUP + NVML TELEMETRY)
    // =========================================================================
    for (int pw = 0; pw < 30; ++pw) {
        ck(cudaMemsetAsync(dcnt.p, 0, 4));
        launch_arm_scan(v119::ARM_BASE_PEEL, false, nullptr);
    }
    ck(cudaDeviceSynchronize());

    std::printf("\n[V119_STEP2B_BURST] steady-state 80-scan burst per arm (30-scan pre-warmup, last 60 timed, NVML=%s, PL=%.1fW, vs V119_BASE_PEEL)\n",
        nvml.ok ? "ON" : "OFF", nvml.pl_w);
    std::printf("ARM                    |  scan_ms | scan_TMAC |  vs_BASE |  SM_MHz | Power_W | TMAC_perW\n");
    double pwr_base_sc = 0.0;
    for (int ai = 0; ai < 5; ++ai) {
        const v119::Arm arm = arms[ai];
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
            v119_arm_name(arm), sc, sc_t, vs_base, avg_mhz, avg_w, t_per_w);
    }

    // =========================================================================
    // STEP 3: 5-STAGE + GAP X-RAY (cycles per 64x64 tile-K32)
    // =========================================================================
    auto run_xray = [&](const char* label, v119::Arm arm, const void* fn, double (&out)[7]) {
        const bool cb5 = v119::arm_uses_cb5(arm);
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 8 * sizeof(unsigned long long)));
        v119_launch_scan_on(fn, v119_grid_x(arm), v119_dyn_smem(arm), nullptr,
            cb5 ? pa_cb5.p : pa_orig.p, cb5 ? pb_cb5.p : pb_orig.p,
            cb5 ? dp_a.p : nullptr, cb5 ? dp_b.p : nullptr,
            dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, ddiag.p);
        ck(cudaDeviceSynchronize());
        unsigned long long h[8] = {};
        ck(cudaMemcpy(h, ddiag.p, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        const double inv = h[6] ? (1.0 / double(h[6])) : 0.0;
        for (int i = 0; i < 6; ++i) out[i] = double(h[i]) * inv;
        out[6] = out[4] - (out[0] + out[1] + out[2] + out[3]);
        std::printf("[V119_STEP3_XRAY] %-22s samples=%llu | S0=%6.1f | S1=%6.1f | S2=%6.1f | S3=%6.1f | GAP=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[6], out[4], out[5]);
    };

    std::printf("\n");
    double x0[7], x1[7], x2[7], x3[7], x4[7];
    run_xray("V119_BASE_PEEL",     v119::ARM_BASE_PEEL,     fn_xray_base,  x0);
    run_xray("V119_SC_TRI64",      v119::ARM_SC_TRI64,      fn_xray_tri64, x1);
    run_xray("V119_SC_TRI64_NOE0", v119::ARM_SC_TRI64_NOE0, fn_xray_noe0,  x2);
    run_xray("V119_NOE0_EB",       v119::ARM_NOE0_EB,       fn_xray_eb,    x3);
    run_xray("V119_L2DP_CB5",      v119::ARM_L2DP_CB5,      fn_xray_l2dp,  x4);
    auto print_delta = [&](const char* tag, const double (&a)[7], const double (&b)[7]) {
        std::printf("[V119_XRAY_DELTA] %-20s | S0=%+6.1f | S1=%+6.1f | S2=%+6.1f | S3=%+6.1f | GAP=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
            tag, a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[6] - b[6], a[4] - b[4], a[5] - b[5]);
    };
    print_delta("SC_TRI64-BASE",      x1, x0);
    print_delta("SC_TRI64_NOE0-BASE", x2, x0);
    print_delta("NOE0_EB-BASE",       x3, x0);
    print_delta("L2DP_CB5-BASE",      x4, x0);

    ck(cudaEventDestroy(ev0)); ck(cudaEventDestroy(ev1)); ck(cudaEventDestroy(ev2));
    std::printf("[V119_BENCH_DONE] base_peel_abba_scan_ms=%.4f base_peel_burst_scan_ms=%.4f PASS\n", base_sc, pwr_base_sc);
    return 0;
}
