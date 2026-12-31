// SPDX-License-Identifier: ISC
// Astra V124, V122 compatible dispatch and verifier.
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V122_DEFINE_KERNELS 1
#include "ada_v122_kernels.cuh"
#include <algorithm>
#include <chrono>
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

const void* scan_lookup_v122(const char* name) {
    if (!name) return nullptr;
    if (!std::strcmp(name, "v122_pack_a"))             return reinterpret_cast<const void*>(v122::v122_pack<1600>);
    if (!std::strcmp(name, "v122_pack_b"))             return reinterpret_cast<const void*>(v122::v122_pack<10240>);
    if (!std::strcmp(name, "v122_base_smem5p"))        return reinterpret_cast<const void*>(v122::v122_scan_db2cta<1, 1, 0, false, false>);
    if (!std::strcmp(name, "v122_base_smem5p_fb"))     return reinterpret_cast<const void*>(v122::v122_scan_db2cta<1, 1, 0, true,  false>);
    if (!std::strcmp(name, "v122_lazy_tiny"))          return reinterpret_cast<const void*>(v122::v122_scan_db2cta<3, 1, 0, false, false>);
    if (!std::strcmp(name, "v122_lazy_tiny_fb"))       return reinterpret_cast<const void*>(v122::v122_scan_db2cta<3, 1, 0, true,  false>);
    if (!std::strcmp(name, "v122_lt_eb6f2i"))          return reinterpret_cast<const void*>(v122::v122_scan_db2cta<4, 1, 0, false, false>);
    if (!std::strcmp(name, "v122_lt_eb6f2i_fb"))       return reinterpret_cast<const void*>(v122::v122_scan_db2cta<4, 1, 0, true,  false>);
    if (!std::strcmp(name, "v122_lt_eb8f2i"))          return reinterpret_cast<const void*>(v122::v122_scan_db2cta<5, 1, 0, false, false>);
    if (!std::strcmp(name, "v122_lt_eb8f2i_fb"))       return reinterpret_cast<const void*>(v122::v122_scan_db2cta<5, 1, 0, true,  false>);
    if (!std::strcmp(name, "v122_lt_eb6f2i_jmax"))     return reinterpret_cast<const void*>(v122::v122_scan_db2cta<6, 1, 0, false, false>);
    if (!std::strcmp(name, "v122_lt_eb6f2i_jmax_fb"))  return reinterpret_cast<const void*>(v122::v122_scan_db2cta<6, 1, 0, true,  false>);
    if (!std::strcmp(name, "v122_xray_base"))          return reinterpret_cast<const void*>(v122::v122_scan_db2cta<1, 1, 0, false, true>);
    if (!std::strcmp(name, "v122_xray_lazy_tiny"))     return reinterpret_cast<const void*>(v122::v122_scan_db2cta<3, 1, 0, false, true>);
    if (!std::strcmp(name, "v122_xray_eb6f2i"))        return reinterpret_cast<const void*>(v122::v122_scan_db2cta<4, 1, 0, false, true>);
    if (!std::strcmp(name, "v122_xray_eb8f2i"))        return reinterpret_cast<const void*>(v122::v122_scan_db2cta<5, 1, 0, false, true>);
    if (!std::strcmp(name, "v122_xray_eb6f2i_jmax"))   return reinterpret_cast<const void*>(v122::v122_scan_db2cta<6, 1, 0, false, true>);
    return nullptr;
}

v122::Arm v122_selected_arm() {
    const char* env = std::getenv("ADA_ASTRA_ARM");
    const std::string s(env ? env : "");
    if(s.empty() || s=="control") return v122::ARM_BASE_SMEM5P_EB;
    if(s=="lane") return v122::ARM_LAZY_TINY;
    if(s=="xor") return v122::ARM_LT_EB6F2I;
    if(s=="both") return v122::ARM_LT_EB8F2I;
    if(s=="tail") return v122::ARM_LT_EB6F2I_JMAX;
    if(s=="319") return v122::ARM_319;
    throw std::runtime_error("Unknown ADA_ASTRA_ARM");
}

const char* v122_arm_name(v122::Arm arm) {
    switch (arm) {
        case v122::ARM_BASE_SMEM5P_EB: return "CTRL_V122_EB6";
        case v122::ARM_LAZY_TINY:      return "A124_LANE";
        case v122::ARM_LT_EB6F2I:      return "A124_XOR";
        case v122::ARM_LT_EB8F2I:      return "A124_BOTH";
        case v122::ARM_LT_EB6F2I_JMAX: return "A124_TAIL";
        case v122::ARM_319:            return "CTRL_319";
    }
    return "UNKNOWN";
}

unsigned v122_grid_x(v122::Arm arm)   { (void)arm; return 4000u; }
size_t   v122_dyn_smem(v122::Arm arm) { return (arm == v122::ARM_319) ? 0u : v122::SMEM_DB2; }
int      v122_min_cta(v122::Arm arm)  { return (arm == v122::ARM_319) ? 3 : 2; }

void v122_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false) {
    if (dyn_smem > 0u) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem)));
    }
    cudaFuncAttributes attr{};
    ck(cudaFuncGetAttributes(&attr, fn));
    int blocks = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, dyn_smem));
    const size_t tot_smem = attr.sharedSizeBytes + dyn_smem;
    std::printf("[ASTRA124_RESOURCE] kernel=%-22s sm=89 regs=%3d smem=%5zu (static=%5zu dyn=%5zu) local=%zu max_blocks_per_sm=%d\n",
        label, attr.numRegs, tot_smem, attr.sharedSizeBytes, dyn_smem, attr.localSizeBytes, blocks);
    if (!is_diag && attr.localSizeBytes != 0u) {
        throw std::runtime_error(std::string("V122 resource gate FAILED (local spill): ") + label);
    }
    if (min_cta > 0 && blocks < min_cta) {
        throw std::runtime_error(std::string("V122 resource gate FAILED (occupancy): ") + label);
    }
}

template<typename... Args>
static void v122_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t s, Args... args) {
    auto t = std::make_tuple(args...);
    void* p[sizeof...(Args)];
    size_t i = 0;
    std::apply([&](auto&... a) { ((p[i++] = &a), ...); }, t);
    ck(cudaLaunchKernel(fn, grid, block, p, 0, s));
}

void v122_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t s,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* cnt, uint32_t* hits, uint32_t* dig, uint32_t* fb, unsigned long long* diag) {
    void* p[] = {
        const_cast<const uint8_t**>(&pa),
        const_cast<const uint8_t**>(&pb),
        const_cast<const uint32_t**>(&key),
        const_cast<const uint32_t**>(&bound),
        &cnt, &hits, &dig, &fb, &diag
    };
    ck(cudaLaunchKernel(fn, dim3(grid_x), dim3(256), p, dyn_smem, s));
}

namespace {

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return s = x;
    }
};

// VERBATIM V116/V118/V119/V120/V121 real-Pearl E4M3 distribution (iters ~ 0.183, ~480-540 real_fb/scan).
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

struct NvmlHandle {
#ifdef _WIN32
    HMODULE lib = nullptr;
    typedef int (*fn_init_t)();
    typedef int (*fn_shutdown_t)();
    typedef int (*fn_get_by_pci_t)(const char*, void**);
    typedef int (*fn_get_power_t)(void*, unsigned int*);
    typedef int (*fn_get_clock_t)(void*, int, unsigned int*);
    typedef int (*fn_get_pl_t)(void*, unsigned int*);
    void* dev = nullptr;
    fn_shutdown_t fn_shutdown = nullptr;
    fn_get_power_t fn_power = nullptr;
    fn_get_clock_t fn_clock = nullptr;
    fn_get_pl_t fn_pl = nullptr;
    bool ok = false;

    void init(const char* pci_bus_id) {
        lib = LoadLibraryA("nvml.dll");
        if (!lib) lib = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        if (!lib) return;
        auto fn_init = reinterpret_cast<fn_init_t>(GetProcAddress(lib, "nvmlInit_v2"));
        fn_shutdown  = reinterpret_cast<fn_shutdown_t>(GetProcAddress(lib, "nvmlShutdown"));
        auto fn_pci  = reinterpret_cast<fn_get_by_pci_t>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        fn_power     = reinterpret_cast<fn_get_power_t>(GetProcAddress(lib, "nvmlDeviceGetPowerUsage"));
        fn_clock     = reinterpret_cast<fn_get_clock_t>(GetProcAddress(lib, "nvmlDeviceGetClockInfo"));
        fn_pl        = reinterpret_cast<fn_get_pl_t>(GetProcAddress(lib, "nvmlDeviceGetEnforcedPowerLimit"));
        if (!fn_init || !fn_pci || !fn_power || !fn_clock) return;
        if (fn_init() != 0) return;
        if (fn_pci(pci_bus_id, &dev) != 0) return;
        ok = true;
    }
    double power_w() const {
        if (!ok) return 0.0;
        unsigned int mw = 0;
        return (fn_power(dev, &mw) == 0) ? (double(mw) * 1e-3) : 0.0;
    }
    double sm_mhz() const {
        if (!ok) return 0.0;
        unsigned int mhz = 0;
        return (fn_clock(dev, 1, &mhz) == 0) ? double(mhz) : 0.0;
    }
    double power_limit_w() const {
        if (!ok || !fn_pl) return 0.0;
        unsigned int mw = 0;
        return (fn_pl(dev, &mw) == 0) ? (double(mw) * 1e-3) : 0.0;
    }
    ~NvmlHandle() {
        if (ok && fn_shutdown) fn_shutdown();
        if (lib) FreeLibrary(lib);
    }
#else
    bool ok = false;
    void init(const char*) {}
    double power_w() const { return 0.0; }
    double sm_mhz() const { return 0.0; }
    double power_limit_w() const { return 0.0; }
#endif
};

float median_of(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

double median_d(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

} // namespace

int v122_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    char pci_id[32] = {};
    ck(cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), dev));
    NvmlHandle nvml;
    nvml.init(pci_id);

    std::printf("[ASTRA124_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f primary_baseline=CTRL_V122_EB6 (full-power, real-Pearl dist)\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w());

    const void* fn_arm319       = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a        = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b        = scan_lookup_32("tri_z0_pack_b");
    const void* fn_pack_a       = scan_lookup_v122("v122_pack_a");
    const void* fn_pack_b       = scan_lookup_v122("v122_pack_b");
    const void* fn_base         = scan_lookup_v122("v122_base_smem5p");
    const void* fn_base_fb      = scan_lookup_v122("v122_base_smem5p_fb");
    const void* fn_lt           = scan_lookup_v122("v122_lazy_tiny");
    const void* fn_lt_fb        = scan_lookup_v122("v122_lazy_tiny_fb");
    const void* fn_eb6          = scan_lookup_v122("v122_lt_eb6f2i");
    const void* fn_eb6_fb       = scan_lookup_v122("v122_lt_eb6f2i_fb");
    const void* fn_eb8          = scan_lookup_v122("v122_lt_eb8f2i");
    const void* fn_eb8_fb       = scan_lookup_v122("v122_lt_eb8f2i_fb");
    const void* fn_eb6_jmax     = scan_lookup_v122("v122_lt_eb6f2i_jmax");
    const void* fn_eb6_jmax_fb  = scan_lookup_v122("v122_lt_eb6f2i_jmax_fb");
    const void* fn_xray_base    = scan_lookup_v122("v122_xray_base");
    const void* fn_xray_lt      = scan_lookup_v122("v122_xray_lazy_tiny");
    const void* fn_xray_eb6     = scan_lookup_v122("v122_xray_eb6f2i");
    const void* fn_xray_eb8     = scan_lookup_v122("v122_xray_eb8f2i");
    const void* fn_xray_jmax    = scan_lookup_v122("v122_xray_eb6f2i_jmax");
    if (!fn_arm319 || !fn_tri_a || !fn_tri_b) {
        throw std::runtime_error("V122 failed to resolve CTRL_319 or tri_z0_pack_a/b");
    }

    v122_check_resource(fn_base,        "CTRL_V122_EB6",   2, v122::SMEM_DB2, false);
    v122_check_resource(fn_base_fb,     "CTRL_V122_EB6_fb",   2, v122::SMEM_DB2, false);
    v122_check_resource(fn_lt,          "A124_LANE",        2, v122::SMEM_DB2, false);
    v122_check_resource(fn_lt_fb,       "A124_LANE_fb",     2, v122::SMEM_DB2, false);
    v122_check_resource(fn_eb6,         "A124_XOR",        2, v122::SMEM_DB2, false);
    v122_check_resource(fn_eb6_fb,      "A124_XOR_fb",     2, v122::SMEM_DB2, false);
    v122_check_resource(fn_eb8,         "A124_BOTH",        2, v122::SMEM_DB2, false);
    v122_check_resource(fn_eb8_fb,      "A124_BOTH_fb",     2, v122::SMEM_DB2, false);
    v122_check_resource(fn_eb6_jmax,    "A124_TAIL",   2, v122::SMEM_DB2, false);
    v122_check_resource(fn_eb6_jmax_fb, "A124_TAIL_fb",2, v122::SMEM_DB2, false);
    v122_check_resource(fn_pack_a,      "v122_pack_a",           0, 0u,             false);
    v122_check_resource(fn_pack_b,      "v122_pack_b",           0, 0u,             false);
    v122_check_resource(fn_xray_base,   "v122_xray_base",        0, v122::SMEM_DB2, true);
    v122_check_resource(fn_xray_lt,     "v122_xray_lazy_tiny",   0, v122::SMEM_DB2, true);
    v122_check_resource(fn_xray_eb6,    "v122_xray_eb6f2i",      0, v122::SMEM_DB2, true);
    v122_check_resource(fn_xray_eb8,    "v122_xray_eb8f2i",      0, v122::SMEM_DB2, true);
    v122_check_resource(fn_xray_jmax,   "v122_xray_eb6f2i_jmax", 0, v122::SMEM_DB2, true);

    constexpr int M = 1600, N = 10240, K = 4096;
    constexpr size_t TILES = size_t(M / 16) * size_t(N / 32); // 32,000

    std::vector<uint8_t> ha_real(size_t(M) * K), hb_real(size_t(N) * K);
    {
        XorShift32 rng(0x12200001u);
        for (size_t i = 0; i < ha_real.size(); ++i) ha_real[i] = sample_pearl_fp8(rng);
        for (size_t i = 0; i < hb_real.size(); ++i) hb_real[i] = sample_pearl_fp8(rng);
    }

    // Stress dataset for Step 1: verbatim V120/V121 stress pattern exercising d0/e0, subnormals/tiny, fallback, tail tiles.
    std::vector<uint8_t> ha_stress = ha_real, hb_stress = hb_real;
    {
        XorShift32 sr(0x1220FEEDu);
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
        0x12200001u, 0x22334455u, 0x66778899u, 0xaabbccddu,
        0xdeadbeefu, 0x13579bdfu, 0x2468ace0u, 0x0fedcba9u
    };
    uint32_t hbound[8] = {
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0x01000000u
    };

    Buffer<uint8_t>  da(ha_real.size()), db(hb_real.size());
    Buffer<uint8_t>  tri_a(25u * 128u * v122::STRIDE_ORIG), tri_b(160u * 128u * v122::STRIDE_ORIG);
    Buffer<uint8_t>  pa_5p(25u * 128u * v122::STRIDE_5P),   pb_5p(160u * 128u * v122::STRIDE_5P);
    Buffer<uint32_t> dkey(8), dbound(8), dcnt(1), dhits(TILES), ddig(TILES * 8), dfb(1);
    Buffer<unsigned long long> ddiag(8);

    ck(cudaMemcpy(dkey.p, hkey, 32, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dbound.p, hbound, 32, cudaMemcpyHostToDevice));

    // =========================================================================
    // STEP 1: IMMUTABLE CTRL_319 + CANONICAL 16-TILE CPU ORACLE + 32,000-TILE GATE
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

    v122_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v122_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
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
        v122_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
            da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
            dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, nuls, nulp);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt = 0;
        ck(cudaMemcpy(&cnt, dcnt.p, 4, cudaMemcpyDeviceToHost));
        ref_hits.resize(cnt);
        if (cnt) ck(cudaMemcpy(ref_hits.data(), dhits.p, cnt * 4, cudaMemcpyDeviceToHost));
        std::sort(ref_hits.begin(), ref_hits.end());
        ck(cudaMemcpy(ref_dig.data(), ddig.p, TILES * 8 * 4, cudaMemcpyDeviceToHost));
    }

    for (int ti = 0; ti < 16; ++ti) {
        for (int w = 0; w < 8; ++w) {
            if (ref_dig[size_t(cpu_tiles[ti]) * 8u + unsigned(w)] != cpu_dig[ti][w]) {
                std::fprintf(stderr, "[ERROR] CTRL_319 mismatch vs CPU oracle at tile %d word %d\n", cpu_tiles[ti], w);
                return 2;
            }
        }
    }
    std::printf("[ASTRA124_STEP1_ORACLE] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%zu PASS\n", ref_hits.size());

    v122_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa_5p.p);
    v122_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_5p.p);
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> cand_dig(TILES * 8);
    auto verify_v122 = [&](const char* name, v122::Arm arm, const void* fn_fb, const void* fn_prod) -> bool {
        const unsigned gx = v122_grid_x(arm);
        const size_t dsm = v122_dyn_smem(arm);
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        ck(cudaMemset(dfb.p, 0, 4));
        v122_launch_scan_on(fn_fb, gx, dsm, nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, dfb.p, nullptr);
        ck(cudaDeviceSynchronize());
        uint32_t cnt = 0, fb = 0;
        ck(cudaMemcpy(&cnt, dcnt.p, 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(&fb, dfb.p, 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(cand_dig.data(), ddig.p, TILES * 8 * 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits(cnt);
        if (cnt) ck(cudaMemcpy(hits.data(), dhits.p, cnt * 4, cudaMemcpyDeviceToHost));
        std::sort(hits.begin(), hits.end());

        size_t diff_words = 0;
        int first_diff_tile = -1;
        for (size_t i = 0; i < TILES * 8; ++i) {
            if (cand_dig[i] != ref_dig[i]) {
                if (first_diff_tile < 0) first_diff_tile = int(i / 8);
                ++diff_words;
            }
        }
        ck(cudaMemset(dcnt.p, 0, 4));
        v122_launch_scan_on(fn_prod, gx, dsm, nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, nullptr);
        ck(cudaDeviceSynchronize());
        uint32_t cnt2 = 0;
        ck(cudaMemcpy(&cnt2, dcnt.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits2(cnt2);
        if (cnt2) ck(cudaMemcpy(hits2.data(), dhits.p, cnt2 * 4, cudaMemcpyDeviceToHost));
        std::sort(hits2.begin(), hits2.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits2 == ref_hits);
        std::printf("[ASTRA124_STEP1_GATE] arm=%-20s all_tiles=%zu diff_words=%zu hits=%zu/%zu nodig_hits=%zu stress_fb=%u %s\n",
            name, TILES, diff_words, hits.size(), ref_hits.size(), hits2.size(), fb, ok ? "PASS" : "FAIL");
        if (!ok && first_diff_tile >= 0) {
            std::printf("[ASTRA124_STEP1_FAIL] arm=%s first_diff_tile=%d\n", name, first_diff_tile);
        }
        return ok;
    };

    if (!verify_v122("CTRL_V122_EB6", v122::ARM_BASE_SMEM5P_EB, fn_base_fb,     fn_base))     return 3;
    if (!verify_v122("A124_LANE",      v122::ARM_LAZY_TINY,      fn_lt_fb,       fn_lt))       return 3;
    if (!verify_v122("A124_XOR",      v122::ARM_LT_EB6F2I,      fn_eb6_fb,      fn_eb6))      return 3;
    if (!verify_v122("A124_BOTH",      v122::ARM_LT_EB8F2I,      fn_eb8_fb,      fn_eb8))      return 3;
    if (!verify_v122("A124_TAIL", v122::ARM_LT_EB6F2I_JMAX, fn_eb6_jmax_fb, fn_eb6_jmax)) return 3;

    // =========================================================================
    // STEP 2: PRIMARY FULL-POWER / EPOCH-RESIDENT ABBA vs CTRL_V122_EB6
    // =========================================================================
    ck(cudaMemcpy(da.p, ha_real.data(), ha_real.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb_real.data(), hb_real.size(), cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    const v122::Arm arms[5] = {
        v122::ARM_BASE_SMEM5P_EB, v122::ARM_LAZY_TINY, v122::ARM_LT_EB6F2I,
        v122::ARM_LT_EB8F2I, v122::ARM_LT_EB6F2I_JMAX
    };
    struct ArmStats { std::vector<float> pa, sc, fu; uint32_t real_fb = 0; };
    ArmStats stats[5];

    auto pack_a_now = [&]() {
        v122_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, pa_5p.p);
    };

    auto launch_arm_scan = [&](v122::Arm arm, bool count_fb, uint32_t* dig_dst) {
        const void* fn = nullptr;
        if (arm == v122::ARM_BASE_SMEM5P_EB)  fn = count_fb ? fn_base_fb     : fn_base;
        else if (arm == v122::ARM_LAZY_TINY)  fn = count_fb ? fn_lt_fb       : fn_lt;
        else if (arm == v122::ARM_LT_EB6F2I)  fn = count_fb ? fn_eb6_fb      : fn_eb6;
        else if (arm == v122::ARM_LT_EB8F2I)  fn = count_fb ? fn_eb8_fb      : fn_eb8;
        else                                  fn = count_fb ? fn_eb6_jmax_fb : fn_eb6_jmax;
        v122_launch_scan_on(fn, v122_grid_x(arm), v122_dyn_smem(arm), nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, dig_dst, count_fb ? dfb.p : nullptr, nullptr);
    };

    cudaEvent_t ev0, ev1, ev2;
    ck(cudaEventCreate(&ev0)); ck(cudaEventCreate(&ev1)); ck(cudaEventCreate(&ev2));

    ck(cudaEventRecord(ev0));
    v122_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_5p.p);
    ck(cudaEventRecord(ev1));
    ck(cudaEventSynchronize(ev1));
    float packB_ms = 0.0f;
    ck(cudaEventElapsedTime(&packB_ms, ev0, ev1));

    for (int a = 0; a < 5; ++a) {
        pack_a_now();
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        launch_arm_scan(arms[a], true, nullptr);
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(&stats[a].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
        for (int w = 0; w < 3; ++w) {
            ck(cudaMemset(dcnt.p, 0, 4));
            launch_arm_scan(arms[a], false, nullptr);
        }
        ck(cudaDeviceSynchronize());
    }

    auto measure_one = [&](int a) {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaEventRecord(ev0));
        pack_a_now();
        ck(cudaEventRecord(ev1));
        launch_arm_scan(arms[a], false, nullptr);
        ck(cudaEventRecord(ev2));
        ck(cudaEventSynchronize(ev2));
        float pa_ms = 0.0f, sc_ms = 0.0f, fu_ms = 0.0f;
        ck(cudaEventElapsedTime(&pa_ms, ev0, ev1));
        ck(cudaEventElapsedTime(&sc_ms, ev1, ev2));
        ck(cudaEventElapsedTime(&fu_ms, ev0, ev2));
        stats[a].pa.push_back(pa_ms);
        stats[a].sc.push_back(sc_ms);
        stats[a].fu.push_back(fu_ms);
    };

    if (std::getenv("ASTRA124_HOT")) {
        using Clock = std::chrono::steady_clock;
        for(int k=0;k<10;k++){
            int a=k<5?k:9-k;
            auto warm=Clock::now();
            do { measure_one(a); } while(std::chrono::duration<double>(Clock::now()-warm).count()<(k==0?60.:5.));
            double pa=0,sc=0,fu=0,mhz=0,pwr=0,elapsed=0;
            int n=0,samples=0;
            auto start=Clock::now();
            do {
                measure_one(a);
                pa+=stats[a].pa.back(); sc+=stats[a].sc.back(); fu+=stats[a].fu.back();
                if(n++%32==0 && nvml.ok){mhz+=nvml.sm_mhz(); pwr+=nvml.power_w(); ++samples;}
                elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            } while(elapsed<30.);
            double work=double(M)*N*K*n*1e-12;
            std::printf("[HOT124] window=%d arm=%s n=%d pack_ms=%.5f scan_ms=%.5f Full=%.5f wall=%.5f MHz=%.1f W=%.2f fb=%u\n",
                k+1,v122_arm_name(arms[a]),n,pa/n,sc/n,work*1000/fu,work/elapsed,samples?mhz/samples:-1.,samples?pwr/samples:-1.,stats[a].real_fb);
            std::fflush(stdout);
            stats[a].pa.clear(); stats[a].sc.clear(); stats[a].fu.clear();
        }
    }
    constexpr int ROUNDS = 6;
    for (int r = 0; r < ROUNDS; ++r) {
        for (int a = 0; a < 5; ++a) measure_one(a);
        for (int a = 4; a >= 0; --a) measure_one(a);
    }

    const double macs = double(M) * double(N) * double(K);
    const float base_sc = median_of(stats[0].sc);
    const float base_fu = median_of(stats[0].fu);

    std::printf("\n[ASTRA124_STEP2_ABBA] rounds=%d samples=%zu shape=%dx%dx%d epoch_packB_ms=%.4f (PRIMARY FULL-POWER vs CTRL_V122_EB6)\n",
        ROUNDS, stats[0].sc.size(), M, N, K, packB_ms);
    std::printf("%-20s | %8s | %8s | %8s | %9s | %9s | %8s | %8s | %7s\n",
        "ARM", "packA_ms", "scan_ms", "full_ms", "scan_TMAC", "full_TMAC", "vs_BASE", "full_vs", "real_fb");
    for (int a = 0; a < 5; ++a) {
        const float pa = median_of(stats[a].pa);
        const float sc = median_of(stats[a].sc);
        const float fu = median_of(stats[a].fu);
        const double stmac = (macs / (double(sc) * 1e-3)) * 1e-12;
        const double ftmac = (macs / (double(fu) * 1e-3)) * 1e-12;
        const double vs_sc = (double(base_sc) / double(sc) - 1.0) * 100.0;
        const double vs_fu = (double(base_fu) / double(fu) - 1.0) * 100.0;
        std::printf("%-20s | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %+7.2f%% | %7u\n",
            v122_arm_name(arms[a]), pa, sc, fu, stmac, ftmac, vs_sc, vs_fu, stats[a].real_fb);
    }

    // =========================================================================
    // STEP 2B: STEADY-STATE 80-SCAN BURST (175 W / TELEMETRY REFERENCE)
    // =========================================================================
    pack_a_now();
    for (int w = 0; w < 30; ++w) {
        ck(cudaMemset(dcnt.p, 0, 4));
        launch_arm_scan(arms[0], false, nullptr);
    }
    ck(cudaDeviceSynchronize());

    std::printf("\n[ASTRA124_STEP2B_BURST] steady-state 80-scan burst per arm (30-scan pre-warmup, last 60 timed, NVML=%s, PL=%.1fW, vs CTRL_V122_EB6)\n",
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w());
    std::printf("%-20s | %8s | %9s | %8s | %7s | %7s | %9s\n",
        "ARM", "scan_ms", "scan_TMAC", "vs_BASE", "SM_MHz", "Power_W", "TMAC_perW");
    float pwr_base_sc = 0.0f;
    for (int a = 0; a < 5; ++a) {
        std::vector<double> mhz_s, pwr_s;
        for (int i = 0; i < 20; ++i) {
            ck(cudaMemset(dcnt.p, 0, 4));
            launch_arm_scan(arms[a], false, nullptr);
        }
        ck(cudaDeviceSynchronize());
        ck(cudaEventRecord(ev0));
        for (int i = 0; i < 60; ++i) {
            ck(cudaMemset(dcnt.p, 0, 4));
            launch_arm_scan(arms[a], false, nullptr);
            if ((i % 6) == 5 && nvml.ok) {
                ck(cudaDeviceSynchronize());
                mhz_s.push_back(nvml.sm_mhz());
                pwr_s.push_back(nvml.power_w());
            }
        }
        ck(cudaEventRecord(ev1));
        ck(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        ck(cudaEventElapsedTime(&total_ms, ev0, ev1));
        const float avg_sc = total_ms / 60.0f;
        if (a == 0) pwr_base_sc = avg_sc;
        const double stmac = (macs / (double(avg_sc) * 1e-3)) * 1e-12;
        const double vs = (double(pwr_base_sc) / double(avg_sc) - 1.0) * 100.0;
        const double mhz = median_d(mhz_s);
        const double pw  = median_d(pwr_s);
        const double tpw = (pw > 1.0) ? (stmac / pw) : 0.0;
        std::printf("%-20s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.2f | %9.5f\n",
            v122_arm_name(arms[a]), avg_sc, stmac, vs, mhz, pw, tpw);
    }

    // =========================================================================
    // STEP 3: CYCLE-LEVEL X-RAY (real Pearl dist; warm 1 dummy pass first)
    // =========================================================================
    auto run_xray = [&](const char* label, v122::Arm arm, const void* fn_xr, double (&out)[7]) {
        // 1 dummy warm pass so X-ray clocks/L2 are identical across all 5 arms
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 8 * sizeof(unsigned long long)));
        v122_launch_scan_on(fn_xr, v122_grid_x(arm), v122_dyn_smem(arm), nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, ddiag.p);
        ck(cudaDeviceSynchronize());

        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 8 * sizeof(unsigned long long)));
        v122_launch_scan_on(fn_xr, v122_grid_x(arm), v122_dyn_smem(arm), nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, ddiag.p);
        ck(cudaDeviceSynchronize());
        unsigned long long h[8] = {};
        ck(cudaMemcpy(h, ddiag.p, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        const double samp = double(h[6] ? h[6] : 1ull);
        for (int i = 0; i < 6; ++i) out[i] = double(h[i]) / samp;
        out[6] = out[4] - (out[0] + out[1] + out[2] + out[3]);
        std::printf("[ASTRA124_STEP3_XRAY] %-20s samples=%llu | S0=%6.1f | S1=%6.1f | S2=%6.1f | S3=%6.1f | GAP=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[6], out[4], out[5]);
    };

    std::printf("\n");
    double x0[7], x1[7], x2[7], x3[7], x4[7];
    run_xray("CTRL_V122_EB6", v122::ARM_BASE_SMEM5P_EB, fn_xray_base, x0);
    run_xray("A124_LANE",      v122::ARM_LAZY_TINY,      fn_xray_lt,   x1);
    run_xray("A124_XOR",      v122::ARM_LT_EB6F2I,      fn_xray_eb6,  x2);
    run_xray("A124_BOTH",      v122::ARM_LT_EB8F2I,      fn_xray_eb8,  x3);
    run_xray("A124_TAIL", v122::ARM_LT_EB6F2I_JMAX, fn_xray_jmax, x4);
    auto print_delta = [&](const char* tag, const double (&a)[7], const double (&b)[7]) {
        std::printf("[ASTRA124_XRAY_DELTA] %-20s | S0=%+6.1f | S1=%+6.1f | S2=%+6.1f | S3=%+6.1f | GAP=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
            tag, a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[6] - b[6], a[4] - b[4], a[5] - b[5]);
    };
    print_delta("A124_LANE-CTRL",      x1, x0);
    print_delta("A124_XOR-CTRL",      x2, x0);
    print_delta("A124_BOTH-CTRL",      x3, x0);
    print_delta("A124_TAIL-CTRL", x4, x0);

    ck(cudaEventDestroy(ev0)); ck(cudaEventDestroy(ev1)); ck(cudaEventDestroy(ev2));
    v122_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v122_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaDeviceSynchronize());

    {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
        WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v122_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
            da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
            dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, nuls, nulp);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt = 0;
        ck(cudaMemcpy(&cnt, dcnt.p, 4, cudaMemcpyDeviceToHost));
        ref_hits.resize(cnt);
        if (cnt) ck(cudaMemcpy(ref_hits.data(), dhits.p, cnt * 4, cudaMemcpyDeviceToHost));
        std::sort(ref_hits.begin(), ref_hits.end());
        ck(cudaMemcpy(ref_dig.data(), ddig.p, TILES * 8 * 4, cudaMemcpyDeviceToHost));
    }
    pack_a_now();
    std::printf("[ASTRA124] Post-run Regular oracle check\n");
    if (!verify_v122("CTRL_V122_EB6", v122::ARM_BASE_SMEM5P_EB, fn_base_fb,     fn_base))     return 3;
    if (!verify_v122("A124_LANE",      v122::ARM_LAZY_TINY,      fn_lt_fb,       fn_lt))       return 3;
    if (!verify_v122("A124_XOR",      v122::ARM_LT_EB6F2I,      fn_eb6_fb,      fn_eb6))      return 3;
    if (!verify_v122("A124_BOTH",      v122::ARM_LT_EB8F2I,      fn_eb8_fb,      fn_eb8))      return 3;
    if (!verify_v122("A124_TAIL", v122::ARM_LT_EB6F2I_JMAX, fn_eb6_jmax_fb, fn_eb6_jmax)) return 3;
    std::printf("[ASTRA124_BENCH_DONE] ctrl_eb6_abba_scan_ms=%.4f ctrl_eb6_burst_scan_ms=%.4f PASS\n", base_sc, pwr_base_sc);
    return 0;
}
