// SPDX-License-Identifier: ISC
// V121 Benchmark, Resource Admission, and Kernel Registry:
//  - Primary FULL-POWER +0.00% baseline & default live arm: V121_BASE_SMEM5P_EB (= verbatim V120_SMEM5P_EB champion)
//  - V121_SMEM5P_EB2:   6-acc extended BAR.SYNC.DEFER_BLOCKING (j=2 r=1 + j=3 r=0,1 deferred, dead aq[0..2] reuse)
//  - V121_K32VOTE:      1x VOTE.ANY/K32 in pinned BAR.SYNC.DEFER_BLOCKING shadow (15x FMNMX idle FP32 pipe, 0 VOTE in S3) + EARLYBAR
//  - V121_K32VOTE_EB2:  Full stack: K32VOTE (pinned BAR.SYNC shadow 1x VOTE.ANY/K32) + 6-acc EB2
//  - V121_JMAX_SKIP:    Zero-skew 2-level JMAX (4x VOTE/K32 + inner per-pair d0|d1 VOTE.ANY skip -> 3.21% exact LDS) + EARLYBAR
//  - CTRL_319:          Immutable Step 1 correctness oracle only.
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v74_valuation.h"
#include "ada_v79_mode.h"
#define ADA_V121_DEFINE_KERNELS 1
#include "ada_v121_kernels.cuh"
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

const void* scan_lookup_v121(const char* name) {
    if (!name) return nullptr;
    if (!std::strcmp(name, "v121_pack_a"))        return reinterpret_cast<const void*>(v121::v121_pack<1600>);
    if (!std::strcmp(name, "v121_pack_b"))        return reinterpret_cast<const void*>(v121::v121_pack<10240>);
    if (!std::strcmp(name, "v121_base_smem5p"))   return reinterpret_cast<const void*>(v121::v121_scan_db2cta<0, 1, false, false>);
    if (!std::strcmp(name, "v121_base_smem5p_fb"))return reinterpret_cast<const void*>(v121::v121_scan_db2cta<0, 1, true,  false>);
    if (!std::strcmp(name, "v121_eb2"))           return reinterpret_cast<const void*>(v121::v121_scan_db2cta<0, 2, false, false>);
    if (!std::strcmp(name, "v121_eb2_fb"))        return reinterpret_cast<const void*>(v121::v121_scan_db2cta<0, 2, true,  false>);
    if (!std::strcmp(name, "v121_k32vote"))       return reinterpret_cast<const void*>(v121::v121_scan_db2cta<1, 1, false, false>);
    if (!std::strcmp(name, "v121_k32vote_fb"))    return reinterpret_cast<const void*>(v121::v121_scan_db2cta<1, 1, true,  false>);
    if (!std::strcmp(name, "v121_k32vote_eb2"))   return reinterpret_cast<const void*>(v121::v121_scan_db2cta<1, 2, false, false>);
    if (!std::strcmp(name, "v121_k32vote_eb2_fb"))return reinterpret_cast<const void*>(v121::v121_scan_db2cta<1, 2, true,  false>);
    if (!std::strcmp(name, "v121_jmax_skip"))     return reinterpret_cast<const void*>(v121::v121_scan_db2cta<2, 1, false, false>);
    if (!std::strcmp(name, "v121_jmax_skip_fb"))  return reinterpret_cast<const void*>(v121::v121_scan_db2cta<2, 1, true,  false>);
    if (!std::strcmp(name, "v121_xray_base"))     return reinterpret_cast<const void*>(v121::v121_scan_db2cta<0, 1, false, true>);
    if (!std::strcmp(name, "v121_xray_eb2"))      return reinterpret_cast<const void*>(v121::v121_scan_db2cta<0, 2, false, true>);
    if (!std::strcmp(name, "v121_xray_k32vote"))  return reinterpret_cast<const void*>(v121::v121_scan_db2cta<1, 1, false, true>);
    if (!std::strcmp(name, "v121_xray_k32_eb2"))  return reinterpret_cast<const void*>(v121::v121_scan_db2cta<1, 2, false, true>);
    if (!std::strcmp(name, "v121_xray_jmax_skip"))return reinterpret_cast<const void*>(v121::v121_scan_db2cta<2, 1, false, true>);
    return nullptr;
}

v121::Arm v121_selected_arm() {
    const char* env = std::getenv("ADA_V121_ARM");
    if (!env || !*env) return v121::ARM_BASE_SMEM5P_EB;
    const std::string s(env);
    if (s == "base" || s == "base_smem5p_eb" || s == "smem5p_eb") return v121::ARM_BASE_SMEM5P_EB;
    if (s == "eb2" || s == "smem5p_eb2")                          return v121::ARM_SMEM5P_EB2;
    if (s == "k32vote" || s == "k32")                             return v121::ARM_K32VOTE;
    if (s == "k32vote_eb2" || s == "k32_eb2")                     return v121::ARM_K32VOTE_EB2;
    if (s == "jmax_skip" || s == "jmax")                          return v121::ARM_JMAX_SKIP;
    if (s == "319" || s == "ctrl319")                             return v121::ARM_319;
    throw std::runtime_error("ADA_V121_ARM must be one of: base_smem5p_eb, smem5p_eb2, k32vote, k32vote_eb2, jmax_skip, 319 (got: " + s + ")");
}

const char* v121_arm_name(v121::Arm arm) {
    switch (arm) {
        case v121::ARM_BASE_SMEM5P_EB: return "V121_BASE_SMEM5P_EB";
        case v121::ARM_SMEM5P_EB2:     return "V121_SMEM5P_EB2";
        case v121::ARM_K32VOTE:        return "V121_K32VOTE";
        case v121::ARM_K32VOTE_EB2:    return "V121_K32VOTE_EB2";
        case v121::ARM_JMAX_SKIP:      return "V121_JMAX_SKIP";
        case v121::ARM_319:            return "CTRL_319";
    }
    return "UNKNOWN";
}

unsigned v121_grid_x(v121::Arm arm)   { (void)arm; return 4000u; }
size_t   v121_dyn_smem(v121::Arm arm) { return (arm == v121::ARM_319) ? 0u : v121::SMEM_DB2; }
int      v121_min_cta(v121::Arm arm)  { return (arm == v121::ARM_319) ? 3 : 2; }

void v121_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false) {
    if (dyn_smem > 0u) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem)));
    }
    cudaFuncAttributes attr{};
    ck(cudaFuncGetAttributes(&attr, fn));
    int blocks = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, dyn_smem));
    const size_t tot_smem = attr.sharedSizeBytes + dyn_smem;
    std::printf("[V121_RESOURCE] kernel=%-22s sm=89 regs=%3d smem=%5zu (static=%5zu dyn=%5zu) local=%zu max_blocks_per_sm=%d\n",
        label, attr.numRegs, tot_smem, attr.sharedSizeBytes, dyn_smem, attr.localSizeBytes, blocks);
    if (!is_diag && attr.localSizeBytes != 0u) {
        throw std::runtime_error(std::string("V121 resource gate FAILED (local spill): ") + label);
    }
    if (min_cta > 0 && blocks < min_cta) {
        throw std::runtime_error(std::string("V121 resource gate FAILED (occupancy): ") + label);
    }
}

template<typename... Args>
static void v121_launch(const void* fn, dim3 grid, dim3 block, cudaStream_t s, Args... args) {
    auto t = std::make_tuple(args...);
    void* p[sizeof...(Args)];
    size_t i = 0;
    std::apply([&](auto&... a) { ((p[i++] = &a), ...); }, t);
    ck(cudaLaunchKernel(fn, grid, block, p, 0, s));
}

void v121_launch_scan_on(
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

// VERBATIM V116/V118/V119/V120 real-Pearl E4M3 distribution (iters ~ 0.184, ~480-540 real_fb/scan).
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

static uint32_t host_e4m3_to_f32_bits(uint8_t x) {
    const uint32_t s = uint32_t(x & 0x80u) << 24;
    const uint32_t e = (x >> 3) & 0xfu;
    const uint32_t m = x & 7u;
    if (e == 0u) {
        if (m == 0u) return s;
        float v = float(m) * (1.0f / 512.0f);
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        return bits | s;
    }
    return s | ((e + 120u) << 23) | (m << 20);
}

static float host_bits_to_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t host_f32_to_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static uint32_t host_fold21(uint32_t acc, uint32_t w) {
    acc ^= w;
    acc = (acc << 13) | (acc >> 19);
    return acc * 5u + 0xe6546b64u;
}

static void host_blake3_g(uint32_t v[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    v[a] += v[b] + mx; v[d] = rotr(v[d] ^ v[a], 16);
    v[c] += v[d];      v[b] = rotr(v[b] ^ v[c], 12);
    v[a] += v[b] + my; v[d] = rotr(v[d] ^ v[a], 8);
    v[c] += v[d];      v[b] = rotr(v[b] ^ v[c], 7);
}

static void host_blake3_keyed64(const uint32_t key[8], const uint32_t words[16], uint32_t out[8]) {
    static const uint32_t iv[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    static const int perm[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
    uint32_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = words[i];
    uint32_t v[16] = {
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        iv[0], iv[1], iv[2], iv[3], 0u, 0u, 64u, 27u
    };
    for (int r = 0; r < 7; ++r) {
        host_blake3_g(v, 0, 4, 8, 12, m[0], m[1]);
        host_blake3_g(v, 1, 5, 9, 13, m[2], m[3]);
        host_blake3_g(v, 2, 6, 10, 14, m[4], m[5]);
        host_blake3_g(v, 3, 7, 11, 15, m[6], m[7]);
        host_blake3_g(v, 0, 5, 10, 15, m[8], m[9]);
        host_blake3_g(v, 1, 6, 11, 12, m[10], m[11]);
        host_blake3_g(v, 2, 7, 8, 13, m[12], m[13]);
        host_blake3_g(v, 3, 4, 9, 14, m[14], m[15]);
        if (r != 6) {
            uint32_t tmp[16];
            for (int i = 0; i < 16; ++i) tmp[i] = m[perm[i]];
            for (int i = 0; i < 16; ++i) m[i] = tmp[i];
        }
    }
    for (int i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

static void host_scalar_tile_digest(
    const uint8_t* ha, const uint8_t* hb, const uint32_t key[8],
    int tile_r, int tile_c, int K, uint32_t out_dig[8]) {
    uint32_t words[16] = {};
    for (int r = 0; r < 16; ++r) {
        const uint8_t* arow = ha + size_t(tile_r * 16 + r) * size_t(K);
        uint32_t acc_fold = 0u;
        for (int c = 0; c < 32; ++c) {
            const uint8_t* bcol = hb + size_t(tile_c * 32 + c) * size_t(K);
            double prev = 0.0;
            for (int ks = 0; ks < K; ks += 32) {
                int max_exp = -1000;
                double prods[32];
                for (int k = 0; k < 32; ++k) {
                    const float fa = host_bits_to_f32(host_e4m3_to_f32_bits(arow[ks + k]));
                    const float fb = host_bits_to_f32(host_e4m3_to_f32_bits(bcol[ks + k]));
                    const double p = double(fa) * double(fb);
                    prods[k] = p;
                    if (p != 0.0) {
                        int e = 0;
                        std::frexp(std::fabs(p), &e);
                        if (e - 1 > max_exp) max_exp = e - 1;
                    }
                }
                int prev_exp = -1000;
                if (prev != 0.0) {
                    int e = 0;
                    std::frexp(std::fabs(prev), &e);
                    prev_exp = e - 1;
                }
                int anchor = std::max(max_exp, prev_exp);
                if (anchor > -1000) {
                    const double step = std::ldexp(1.0, anchor - 25);
                    long long isum = static_cast<long long>(std::trunc(prev / step));
                    for (int k = 0; k < 32; ++k) {
                        isum += static_cast<long long>(std::trunc(prods[k] / step));
                    }
                    double fval = double(isum) * step;
                    uint32_t bits = 0u;
                    if (fval != 0.0) {
                        const bool neg = fval < 0.0;
                        double mag = std::fabs(fval);
                        int e = 0;
                        double m = std::frexp(mag, &e);
                        int fe = e - 1 + 127;
                        uint32_t mant = static_cast<uint32_t>(std::floor(m * 16777216.0)) & 0x7fffffu;
                        bits = (neg ? 0x80000000u : 0u) | (uint32_t(fe) << 23) | mant;
                    }
                    prev = double(host_bits_to_f32(bits));
                }
            }
            acc_fold = host_fold21(acc_fold, host_f32_to_bits(float(prev)));
        }
        words[r] = acc_fold;
    }
    host_blake3_keyed64(key, words, out_dig);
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

int v121_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    char pci_id[32] = {};
    ck(cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), dev));
    NvmlHandle nvml;
    nvml.init(pci_id);

    std::printf("[V121_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu nvml=%s power_limit_w=%.1f primary_baseline=V121_BASE_SMEM5P_EB (full-power, real-Pearl dist)\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor,
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w());

    const void* fn_arm319       = scan_lookup_32("arm63");
    const void* fn_tri_a        = scan_lookup_32("v82_pack_a_tri");
    const void* fn_tri_b        = scan_lookup_32("v82_pack_b_tri");
    const void* fn_pack_a       = scan_lookup_v121("v121_pack_a");
    const void* fn_pack_b       = scan_lookup_v121("v121_pack_b");
    const void* fn_base         = scan_lookup_v121("v121_base_smem5p");
    const void* fn_base_fb      = scan_lookup_v121("v121_base_smem5p_fb");
    const void* fn_eb2          = scan_lookup_v121("v121_eb2");
    const void* fn_eb2_fb       = scan_lookup_v121("v121_eb2_fb");
    const void* fn_k32          = scan_lookup_v121("v121_k32vote");
    const void* fn_k32_fb       = scan_lookup_v121("v121_k32vote_fb");
    const void* fn_k32_eb2      = scan_lookup_v121("v121_k32vote_eb2");
    const void* fn_k32_eb2_fb   = scan_lookup_v121("v121_k32vote_eb2_fb");
    const void* fn_jmax         = scan_lookup_v121("v121_jmax_skip");
    const void* fn_jmax_fb      = scan_lookup_v121("v121_jmax_skip_fb");
    const void* fn_xray_base    = scan_lookup_v121("v121_xray_base");
    const void* fn_xray_eb2     = scan_lookup_v121("v121_xray_eb2");
    const void* fn_xray_k32     = scan_lookup_v121("v121_xray_k32vote");
    const void* fn_xray_k32_eb2 = scan_lookup_v121("v121_xray_k32_eb2");
    const void* fn_xray_jmax    = scan_lookup_v121("v121_xray_jmax_skip");

    v121_check_resource(fn_base,        "V121_BASE_SMEM5P_EB",  2, v121::SMEM_DB2, false);
    v121_check_resource(fn_base_fb,     "V121_BASE_SMEM5P_fb",  2, v121::SMEM_DB2, false);
    v121_check_resource(fn_eb2,         "V121_SMEM5P_EB2",      2, v121::SMEM_DB2, false);
    v121_check_resource(fn_eb2_fb,      "V121_SMEM5P_EB2_fb",   2, v121::SMEM_DB2, false);
    v121_check_resource(fn_k32,         "V121_K32VOTE",         2, v121::SMEM_DB2, false);
    v121_check_resource(fn_k32_fb,      "V121_K32VOTE_fb",      2, v121::SMEM_DB2, false);
    v121_check_resource(fn_k32_eb2,     "V121_K32VOTE_EB2",     2, v121::SMEM_DB2, false);
    v121_check_resource(fn_k32_eb2_fb,  "V121_K32VOTE_EB2_fb",  2, v121::SMEM_DB2, false);
    v121_check_resource(fn_jmax,        "V121_JMAX_SKIP",       2, v121::SMEM_DB2, false);
    v121_check_resource(fn_jmax_fb,     "V121_JMAX_SKIP_fb",    2, v121::SMEM_DB2, false);
    v121_check_resource(fn_pack_a,      "v121_pack_a",          0, 0u,             false);
    v121_check_resource(fn_pack_b,      "v121_pack_b",          0, 0u,             false);
    v121_check_resource(fn_xray_base,   "v121_xray_base",       0, v121::SMEM_DB2, true);
    v121_check_resource(fn_xray_eb2,    "v121_xray_eb2",        0, v121::SMEM_DB2, true);
    v121_check_resource(fn_xray_k32,    "v121_xray_k32vote",    0, v121::SMEM_DB2, true);
    v121_check_resource(fn_xray_k32_eb2,"v121_xray_k32_eb2",    0, v121::SMEM_DB2, true);
    v121_check_resource(fn_xray_jmax,   "v121_xray_jmax_skip",  0, v121::SMEM_DB2, true);

    constexpr int M = 1600, N = 10240, K = 4096;
    constexpr size_t TILES = size_t(M / 16) * size_t(N / 32); // 32,000

    std::vector<uint8_t> ha_real(size_t(M) * K), hb_real(size_t(N) * K);
    {
        XorShift32 rng(0x12100001u);
        for (size_t i = 0; i < ha_real.size(); ++i) ha_real[i] = sample_pearl_fp8(rng);
        for (size_t i = 0; i < hb_real.size(); ++i) hb_real[i] = sample_pearl_fp8(rng);
    }

    // Stress dataset for Step 1: exercises fallback, high-magnitude d0/e0, and replay corners.
    std::vector<uint8_t> ha_stress = ha_real, hb_stress = hb_real;
    {
        XorShift32 sr(0x1210FEEDu);
        for (int r = 0; r < 64; ++r) {
            for (int k = 0; k < K; ++k) {
                const uint32_t v = sr.next();
                if ((v & 7u) == 0u) ha_stress[size_t(r) * K + k] = uint8_t(((v >> 3) & 1u ? 0x80u : 0u) | ((v >> 4) & 0x1fu));
                else if ((v & 15u) == 1u) ha_stress[size_t(r) * K + k] = uint8_t(0x76u);
            }
        }
        for (int c = 0; c < 128; ++c) {
            for (int k = 0; k < K; ++k) {
                const uint32_t v = sr.next();
                if ((v & 7u) == 0u) hb_stress[size_t(c) * K + k] = uint8_t(((v >> 3) & 1u ? 0x80u : 0u) | ((v >> 4) & 0x1fu));
                else if ((v & 15u) == 1u) hb_stress[size_t(c) * K + k] = uint8_t(0x76u);
            }
        }
        // Explicitly force high-magnitude |prev| >= 32768 & >= 262144 on tile (0,0) and (2,3)
        for (int r = 0; r < 32; ++r) {
            for (int k = 0; k < K; ++k) ha_stress[size_t(r) * K + k] = (k & 3) ? 0x76u : 0x05u;
        }
        for (int c = 0; c < 64; ++c) {
            for (int k = 0; k < K; ++k) hb_stress[size_t(c) * K + k] = (k & 3) ? 0x76u : 0x05u;
        }
    }

    uint32_t hkey[8] = {
        0x12100001u, 0x22334455u, 0x66778899u, 0xaabbccddu,
        0xdeadbeefu, 0x13579bdfu, 0x2468ace0u, 0x0fedcba9u
    };
    uint32_t hbound[8] = {
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0x01000000u
    };

    Buffer<uint8_t>  da(ha_real.size()), db(hb_real.size());
    Buffer<uint8_t>  tri_a(25u * 128u * v121::STRIDE_ORIG), tri_b(160u * 128u * v121::STRIDE_ORIG);
    Buffer<uint8_t>  pa_5p(25u * 128u * v121::STRIDE_5P),   pb_5p(160u * 128u * v121::STRIDE_5P);
    Buffer<uint32_t> dkey(8), dbound(8), dcnt(1), dhits(TILES), ddig(TILES * 8), dfb(1);
    Buffer<unsigned long long> ddiag(8);

    ck(cudaMemcpy(dkey.p, hkey, 32, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dbound.p, hbound, 32, cudaMemcpyHostToDevice));

    // =========================================================================
    // STEP 1: IMMUTABLE CTRL_319 + SCALAR CPU ORACLE + 32,000-TILE EXACT GATE
    // =========================================================================
    ck(cudaMemcpy(da.p, ha_stress.data(), ha_stress.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb_stress.data(), hb_stress.size(), cudaMemcpyHostToDevice));
    ck(cudaMemset(dcnt.p, 0, 4));
    ck(cudaMemset(ddig.p, 0, TILES * 8 * 4));

    v121_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v121_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> ref_dig(TILES * 8);
    std::vector<uint32_t> ref_hits;
    {
        const uint8_t* nul8 = nullptr;
        const uint64_t* nul64 = nullptr;
        unsigned long long* nuls = nullptr;
        unsigned long long* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v121_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
            da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
            dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, nuls, nulp);
        ck(cudaDeviceSynchronize());
        uint32_t cnt = 0;
        ck(cudaMemcpy(&cnt, dcnt.p, 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(ref_dig.data(), ddig.p, TILES * 8 * 4, cudaMemcpyDeviceToHost));
        ref_hits.resize(cnt);
        if (cnt) ck(cudaMemcpy(ref_hits.data(), dhits.p, cnt * 4, cudaMemcpyDeviceToHost));
        std::sort(ref_hits.begin(), ref_hits.end());
    }

    for (int i = 0; i < 16; ++i) {
        const int tr = (i * 7) % 100;
        const int tc = (i * 19) % 320;
        uint32_t cpu_d[8];
        host_scalar_tile_digest(ha_stress.data(), hb_stress.data(), hkey, tr, tc, K, cpu_d);
        const size_t tid = size_t(tr) * 320u + size_t(tc);
        for (int w = 0; w < 8; ++w) {
            if (cpu_d[w] != ref_dig[tid * 8 + w]) {
                std::fprintf(stderr, "[ERROR] CTRL_319 mismatch vs CPU oracle at tile (%d,%d) word %d\n", tr, tc, w);
                return 2;
            }
        }
    }
    std::printf("[V121_STEP1_ORACLE] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%zu PASS\n", ref_hits.size());

    v121_launch(fn_pack_a, dim3(1600 * 128 / 32),  dim3(256), nullptr, da.p, pa_5p.p);
    v121_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_5p.p);
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> cand_dig(TILES * 8);
    auto verify_v121 = [&](const char* name, v121::Arm arm, const void* fn_fb, const void* fn_prod) -> bool {
        const unsigned gx = v121_grid_x(arm);
        const size_t dsm = v121_dyn_smem(arm);
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        ck(cudaMemset(dfb.p, 0, 4));
        v121_launch_scan_on(fn_fb, gx, dsm, nullptr,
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
        v121_launch_scan_on(fn_prod, gx, dsm, nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, nullptr);
        ck(cudaDeviceSynchronize());
        uint32_t cnt2 = 0;
        ck(cudaMemcpy(&cnt2, dcnt.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits2(cnt2);
        if (cnt2) ck(cudaMemcpy(hits2.data(), dhits.p, cnt2 * 4, cudaMemcpyDeviceToHost));
        std::sort(hits2.begin(), hits2.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits2 == ref_hits);
        std::printf("[V121_STEP1_GATE] arm=%-20s all_tiles=%zu diff_words=%zu hits=%zu/%zu nodig_hits=%zu stress_fb=%u %s\n",
            name, TILES, diff_words, hits.size(), ref_hits.size(), hits2.size(), fb, ok ? "PASS" : "FAIL");
        if (!ok && first_diff_tile >= 0) {
            std::printf("[V121_STEP1_FAIL] arm=%s first_diff_tile=%d\n", name, first_diff_tile);
        }
        return ok;
    };

    if (!verify_v121("V121_BASE_SMEM5P_EB", v121::ARM_BASE_SMEM5P_EB, fn_base_fb,    fn_base))    return 3;
    if (!verify_v121("V121_SMEM5P_EB2",     v121::ARM_SMEM5P_EB2,     fn_eb2_fb,     fn_eb2))     return 3;
    if (!verify_v121("V121_K32VOTE",        v121::ARM_K32VOTE,        fn_k32_fb,     fn_k32))     return 3;
    if (!verify_v121("V121_K32VOTE_EB2",    v121::ARM_K32VOTE_EB2,    fn_k32_eb2_fb, fn_k32_eb2)) return 3;
    if (!verify_v121("V121_JMAX_SKIP",      v121::ARM_JMAX_SKIP,      fn_jmax_fb,    fn_jmax))    return 3;

    // =========================================================================
    // STEP 2: PRIMARY FULL-POWER / EPOCH-RESIDENT ABBA vs V121_BASE_SMEM5P_EB
    // =========================================================================
    ck(cudaMemcpy(da.p, ha_real.data(), ha_real.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb_real.data(), hb_real.size(), cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    const v121::Arm arms[5] = {
        v121::ARM_BASE_SMEM5P_EB, v121::ARM_SMEM5P_EB2, v121::ARM_K32VOTE,
        v121::ARM_K32VOTE_EB2, v121::ARM_JMAX_SKIP
    };
    struct ArmStats { std::vector<float> pa, sc, fu; uint32_t real_fb = 0; };
    ArmStats stats[5];

    auto pack_a_now = [&]() {
        v121_launch(fn_pack_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, pa_5p.p);
    };

    auto launch_arm_scan = [&](v121::Arm arm, bool count_fb, uint32_t* dig_dst) {
        const void* fn = nullptr;
        if (arm == v121::ARM_BASE_SMEM5P_EB)  fn = count_fb ? fn_base_fb    : fn_base;
        else if (arm == v121::ARM_SMEM5P_EB2) fn = count_fb ? fn_eb2_fb     : fn_eb2;
        else if (arm == v121::ARM_K32VOTE)    fn = count_fb ? fn_k32_fb     : fn_k32;
        else if (arm == v121::ARM_K32VOTE_EB2)fn = count_fb ? fn_k32_eb2_fb : fn_k32_eb2;
        else                                  fn = count_fb ? fn_jmax_fb    : fn_jmax;
        v121_launch_scan_on(fn, v121_grid_x(arm), v121_dyn_smem(arm), nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, dig_dst, count_fb ? dfb.p : nullptr, nullptr);
    };

    cudaEvent_t ev0, ev1, ev2;
    ck(cudaEventCreate(&ev0)); ck(cudaEventCreate(&ev1)); ck(cudaEventCreate(&ev2));

    // Epoch pack_b once + report packB time
    ck(cudaEventRecord(ev0));
    v121_launch(fn_pack_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_5p.p);
    ck(cudaEventRecord(ev1));
    ck(cudaEventSynchronize(ev1));
    float packB_ms = 0.0f;
    ck(cudaEventElapsedTime(&packB_ms, ev0, ev1));

    // Warmup & real_fb count per arm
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

    constexpr int ROUNDS = 6;
    for (int r = 0; r < ROUNDS; ++r) {
        for (int a = 0; a < 5; ++a) measure_one(a);
        for (int a = 4; a >= 0; --a) measure_one(a);
    }

    const double macs = double(M) * double(N) * double(K);
    const float base_sc = median_of(stats[0].sc);
    const float base_fu = median_of(stats[0].fu);

    std::printf("\n[V121_STEP2_ABBA] rounds=%d samples=%zu shape=%dx%dx%d epoch_packB_ms=%.4f (PRIMARY FULL-POWER vs V121_BASE_SMEM5P_EB)\n",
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
            v121_arm_name(arms[a]), pa, sc, fu, stmac, ftmac, vs_sc, vs_fu, stats[a].real_fb);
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

    std::printf("\n[V121_STEP2B_BURST] steady-state 80-scan burst per arm (30-scan pre-warmup, last 60 timed, NVML=%s, PL=%.1fW, vs V121_BASE_SMEM5P_EB)\n",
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
            v121_arm_name(arms[a]), avg_sc, stmac, vs, mhz, pw, tpw);
    }

    // =========================================================================
    // STEP 3: CYCLE-LEVEL X-RAY (real Pearl dist)
    // =========================================================================
    auto run_xray = [&](const char* label, v121::Arm arm, const void* fn_xr, double (&out)[7]) {
        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddiag.p, 0, 8 * sizeof(unsigned long long)));
        v121_launch_scan_on(fn_xr, v121_grid_x(arm), v121_dyn_smem(arm), nullptr,
            pa_5p.p, pb_5p.p, dkey.p, dbound.p, dcnt.p, dhits.p, nullptr, nullptr, ddiag.p);
        ck(cudaDeviceSynchronize());
        unsigned long long h[8] = {};
        ck(cudaMemcpy(h, ddiag.p, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        const double samp = double(h[6] ? h[6] : 1ull);
        for (int i = 0; i < 6; ++i) out[i] = double(h[i]) / samp;
        out[6] = out[4] - (out[0] + out[1] + out[2] + out[3]);
        std::printf("[V121_STEP3_XRAY] %-20s samples=%llu | S0=%6.1f | S1=%6.1f | S2=%6.1f | S3=%6.1f | GAP=%6.1f | K32_TOT=%6.1f | iters=%.3f\n",
            label, h[6], out[0], out[1], out[2], out[3], out[6], out[4], out[5]);
    };

    std::printf("\n");
    double x0[7], x1[7], x2[7], x3[7], x4[7];
    run_xray("V121_BASE_SMEM5P_EB", v121::ARM_BASE_SMEM5P_EB, fn_xray_base,    x0);
    run_xray("V121_SMEM5P_EB2",     v121::ARM_SMEM5P_EB2,     fn_xray_eb2,     x1);
    run_xray("V121_K32VOTE",        v121::ARM_K32VOTE,        fn_xray_k32,     x2);
    run_xray("V121_K32VOTE_EB2",    v121::ARM_K32VOTE_EB2,    fn_xray_k32_eb2, x3);
    run_xray("V121_JMAX_SKIP",      v121::ARM_JMAX_SKIP,      fn_xray_jmax,    x4);
    auto print_delta = [&](const char* tag, const double (&a)[7], const double (&b)[7]) {
        std::printf("[V121_XRAY_DELTA] %-20s | S0=%+6.1f | S1=%+6.1f | S2=%+6.1f | S3=%+6.1f | GAP=%+6.1f | K32_TOT=%+6.1f | iters=%+.3f\n",
            tag, a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[6] - b[6], a[4] - b[4], a[5] - b[5]);
    };
    print_delta("SMEM5P_EB2-BASE",  x1, x0);
    print_delta("K32VOTE-BASE",     x2, x0);
    print_delta("K32VOTE_EB2-BASE", x3, x0);
    print_delta("JMAX_SKIP-BASE",   x4, x0);

    ck(cudaEventDestroy(ev0)); ck(cudaEventDestroy(ev1)); ck(cudaEventDestroy(ev2));
    std::printf("[V121_BENCH_DONE] base_smem5p_eb_abba_scan_ms=%.4f base_smem5p_eb_burst_scan_ms=%.4f PASS\n", base_sc, pwr_base_sc);
    return 0;
}
