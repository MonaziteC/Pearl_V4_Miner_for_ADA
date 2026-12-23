// SPDX-License-Identifier: ISC
// V100 compilation unit: instantiates P1/P1-P3/P1-WF-P3/P2-P3 kernels,
// Step-1 E5M2 hardware boundary probe, and the 3-step RTX 4070 SUPER benchmark.
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_abi.cuh"
#include "scan_shared_ops.cuh"
#include "ada_v70_matrix.cuh"
#include "ada_v79_mode.h"
#define ADA_V100_DEFINE_KERNELS 1
#include "ada_v100_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

const void* scan_lookup_v100(const char* name) {
    if (!std::strcmp(name, "v100_pack_p1_a"))   return reinterpret_cast<const void*>(v100::v100_pack<v100::M_PROD, 1>);
    if (!std::strcmp(name, "v100_pack_p1_b"))   return reinterpret_cast<const void*>(v100::v100_pack<v100::N_PROD, 1>);
    if (!std::strcmp(name, "v100_pack_p1wf_a")) return reinterpret_cast<const void*>(v100::v100_pack<v100::M_PROD, 2>);
    if (!std::strcmp(name, "v100_pack_p1wf_b")) return reinterpret_cast<const void*>(v100::v100_pack<v100::N_PROD, 2>);
    if (!std::strcmp(name, "v100_pack_p2_a"))   return reinterpret_cast<const void*>(v100::v100_pack<v100::M_PROD, 3>);
    if (!std::strcmp(name, "v100_pack_p2_b"))   return reinterpret_cast<const void*>(v100::v100_pack<v100::N_PROD, 3>);
    if (!std::strcmp(name, "v100_scan_p1"))     return reinterpret_cast<const void*>(v100::v100_scan_p1<false, false, false>);
    if (!std::strcmp(name, "v100_scan_p1_p3"))  return reinterpret_cast<const void*>(v100::v100_scan_p1<true, true, false>);
    if (!std::strcmp(name, "v100_scan_p1_wf_p3")) return reinterpret_cast<const void*>(v100::v100_scan_p1<true, true, true>);
    if (!std::strcmp(name, "v100_scan_p2_p3"))  return reinterpret_cast<const void*>(v100::v100_scan_p2<true, true>);
    if (!std::strcmp(name, "v100_e5m2_hw_probe")) return reinterpret_cast<const void*>(v100::v100_e5m2_hw_probe);
    return nullptr;
}

v100::Arm v100_selected_arm() {
    const char* env = std::getenv("ADA_V100_ARM");
    if (!env || !*env) return v100::ARM_P1_P3;
    const std::string s(env);
    if (s == "319" || s == "ctrl319") return v100::ARM_319;
    if (s == "p1") return v100::ARM_P1;
    if (s == "p1p3") return v100::ARM_P1_P3;
    if (s == "p1wf" || s == "p1wfp3") return v100::ARM_P1_WF_P3;
    if (s == "p2" || s == "p2p3") return v100::ARM_P2_P3;
    throw std::runtime_error("ADA_V100_ARM must be one of: 319, p1, p1p3, p1wf, p2p3 (got: " + s + ")");
}

const char* v100_arm_name(v100::Arm arm) {
    switch (arm) {
        case v100::ARM_319:      return "CTRL_319";
        case v100::ARM_P1:       return "V100_P1";
        case v100::ARM_P1_P3:    return "V100_P1_P3";
        case v100::ARM_P1_WF_P3: return "V100_P1_WF_P3";
        case v100::ARM_P2_P3:    return "V100_P2_P3";
    }
    return "UNKNOWN";
}

void v100_configure_carveout(const void* fn, const char* label, bool require_3cta) {
    // Request 100% SMEM carveout (100 KiB SMEM on Ada SM89) so 32 KiB 2-stage kernels hit 3 CTAs/SM!
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a, fn));
    int occ = 0;
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0));
    std::printf("[V100_RESOURCE] kernel=%-18s sm=%d regs=%2d smem=%5zu local=%zu max_blocks_per_sm=%d\n",
        label, a.binaryVersion, a.numRegs, a.sharedSizeBytes, a.localSizeBytes, occ);
    if (a.binaryVersion != 89 || a.localSizeBytes != 0) {
        throw std::runtime_error(std::string("V100 resource gate failed (sm/local) for ") + label);
    }
    if (require_3cta && occ < 3) {
        std::printf("[V100_WARN] kernel=%s achieved occ=%d (<3 CTAs/SM); regs=%d smem=%zu\n",
            label, occ, a.numRegs, a.sharedSizeBytes);
    }
}

namespace {

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed ? seed : 0x12345678u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        return s = x;
    }
};

// Empirical Pearl V4 E4M3 exponent distribution measured from testdata/fp8/{a,b}.bin:
// exp=0..3: 0.01%, exp=4: 4.75%, exp=5..8: 0.36%, exp=9: 1.06%, exp=10: 6.20%,
// exp=11: 12.08%, exp=12: 22.00%, exp=13: 32.55%, exp=14: 20.60%, exp=15: 0.40%.
uint8_t sample_pearl_fp8(XorShift32& rng) {
    const uint32_t r = rng.next();
    const uint32_t p = r % 100000u;
    const uint32_t sign = (r >> 31) << 7;
    const uint32_t m = (r >> 20) & 7u;
    uint32_t exp = 13u;
    if (p < 10u) {
        // 0.01% tiny / zero (exp 0..3)
        exp = (r >> 16) & 3u;
        return uint8_t(sign | (exp << 3) | m);
    }
    else if (p < 4760u)  exp = 4u;
    else if (p < 5120u)  exp = 5u + ((r >> 16) & 3u);
    else if (p < 6180u)  exp = 9u;
    else if (p < 12380u) exp = 10u;
    else if (p < 24460u) exp = 11u;
    else if (p < 46460u) exp = 12u;
    else if (p < 79010u) exp = 13u;
    else if (p < 99600u) exp = 14u;
    else                 exp = 15u;
    uint32_t mm = (exp == 15u && m == 7u) ? 6u : m; // exclude NaN (0x7f/0xff)
    return uint8_t(sign | (exp << 3) | mm);
}

// Step 1: On-device SM89 hardware verification of native E5M2 QMMA spacing-8 separation theorem!
void run_step1_e5m2_hw_probe() {
    constexpr int NBLK = 256; // 256 * 128 = 32,768 cells!
    std::vector<uint8_t> raw_a(NBLK * 16 * 32, 0), raw_b(NBLK * 8 * 32, 0);
    std::vector<uint8_t> e5_a(NBLK * 16 * 32, 0), e5_b(NBLK * 8 * 32, 0);
    XorShift32 rng(0x51a9e52du);

    auto set_cell_pair = [&](int blk, int r, int c_start, int ea, int eb, int cnt, int low_e) {
        for (int k = 0; k < 32; ++k) {
            const uint8_t xa = (k < cnt) ? uint8_t((ea << 3) | (k & 5)) : uint8_t((low_e << 3) | (k & 5));
            const uint8_t xb = (k < cnt) ? uint8_t((eb << 3) | (k & 5)) : uint8_t((low_e << 3) | (k & 5));
            raw_a[(blk * 16 + r) * 32 + k] = xa;
            if (c_start >= 0) raw_b[(blk * 8 + c_start) * 32 + k] = xb;
        }
    };

    // Blocks 0..31: Exhaustive deterministic extreme boundary patterns!
    // Every (ea, eb) in {12..15}x{12..15}, counts 1, 2, 15, 16, 17, 31, 32, plus e=11*15, e=0, subnormal!
    int blk = 0;
    const int counts[8] = {1, 2, 4, 15, 16, 17, 31, 32};
    for (int low_e : {0, 4, 11, 12}) {
        for (int ci = 0; ci < 8; ++ci) {
            const int cnt = counts[ci];
            for (int r = 0; r < 16; ++r) {
                const int ea = 12 + (r & 3);
                const int mode = (r >> 2);
                for (int k = 0; k < 32; ++k) {
                    int e_use = (k < cnt) ? ea : low_e;
                    if (mode == 1) e_use = (k == 31) ? ea : low_e; // 1 high at last lane + 31 low
                    else if (mode == 2) e_use = (k == 15 || k == 16) ? ea : low_e; // K16 seam!
                    else if (mode == 3) e_use = (k < cnt) ? 11 : low_e; // strictly below threshold
                    raw_a[(blk * 16 + r) * 32 + k] = uint8_t((e_use << 3) | ((k + r) & 5));
                }
            }
            for (int c = 0; c < 8; ++c) {
                const int eb = (c < 4) ? (12 + c) : (12 + (c - 4));
                for (int k = 0; k < 32; ++k) {
                    int e_use = (c < 4) ? ((k < cnt) ? eb : low_e) : eb;
                    raw_b[(blk * 8 + c) * 32 + k] = uint8_t((e_use << 3) | ((k + c) & 5));
                }
            }
            ++blk;
        }
    }
    (void)set_cell_pair;

    // Blocks 32..159: Real Pearl distribution!
    for (; blk < 160; ++blk) {
        for (int i = 0; i < 16 * 32; ++i) raw_a[blk * 16 * 32 + i] = sample_pearl_fp8(rng);
        for (int i = 0; i < 8 * 32; ++i)  raw_b[blk * 8 * 32 + i] = sample_pearl_fp8(rng);
    }
    // Blocks 160..255: Uniform finite E4M3 stress (triggers fallback heavily, tests 0x4280 boundary!)
    for (; blk < NBLK; ++blk) {
        for (int i = 0; i < 16 * 32; ++i) {
            uint8_t x = uint8_t(rng.next() & 255u);
            if ((x & 127u) == 127u) x ^= 1u;
            raw_a[blk * 16 * 32 + i] = x;
        }
        for (int i = 0; i < 8 * 32; ++i) {
            uint8_t x = uint8_t(rng.next() & 255u);
            if ((x & 127u) == 127u) x ^= 1u;
            raw_b[blk * 8 * 32 + i] = x;
        }
    }

    for (size_t i = 0; i < raw_a.size(); ++i) e5_a[i] = v100::encode_e5m2_anchor(raw_a[i], true);
    for (size_t i = 0; i < raw_b.size(); ++i) e5_b[i] = v100::encode_e5m2_anchor(raw_b[i], false);

    Buffer<uint8_t> da(e5_a.size()), db(e5_b.size());
    Buffer<uint32_t> dout(NBLK * 128);
    ck(cudaMemcpy(da.p, e5_a.data(), e5_a.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, e5_b.data(), e5_b.size(), cudaMemcpyHostToDevice));
    v100::v100_e5m2_hw_probe<<<NBLK, 32>>>(da.p, db.p, dout.p, NBLK);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());

    std::vector<uint32_t> got(NBLK * 128);
    ck(cudaMemcpy(got.data(), dout.p, got.size() * 4, cudaMemcpyDeviceToHost));

    int errors = 0, passed_fast = 0, fb_boundary = 0, fb_pearl = 0, fb_uniform = 0;
    int min_exp_by_d[10], max_exp_by_d[10];
    for (int d = 0; d < 10; ++d) { min_exp_by_d[d] = 999; max_exp_by_d[d] = -1; }

    for (int b = 0; b < NBLK; ++b) {
        for (int r = 0; r < 16; ++r) {
            const uint8_t* ar = &raw_a[(b * 16 + r) * 32];
            for (int c = 0; c < 8; ++c) {
                const uint8_t* br = &raw_b[(b * 8 + c) * 32];
                const int true_pmax = v100::scalar_pmax_32(ar, br);
                const int true_d = true_pmax > 7 ? (true_pmax - 7) : 0;
                const uint32_t u = got[b * 128 + r * 8 + c];
                const uint32_t byte3 = (u >> 24) & 0xffu;
                const uint32_t cut_half = ((byte3 << 8) >> 3) + 0x3b00u;
                const bool fast_ok = (cut_half >= 0x4280u);
                if (fast_ok) {
                    ++passed_fast;
                    const int got_d = int(cut_half >> 7) - 128;
                    const int fexp = int((u >> 23) & 0xffu);
                    if (true_d >= 5 && true_d <= 9) {
                        if (fexp < min_exp_by_d[true_d]) min_exp_by_d[true_d] = fexp;
                        if (fexp > max_exp_by_d[true_d]) max_exp_by_d[true_d] = fexp;
                    }
                    if (got_d != true_d) {
                        ++errors;
                        if (errors <= 10) {
                            std::printf("[V100_STEP1_FAIL] blk=%d r=%d c=%d u=0x%08x cut=0x%04x got_d=%d true_d=%d\n",
                                b, r, c, u, cut_half, got_d, true_d);
                        }
                    }
                } else {
                    if (b < 32) ++fb_boundary;
                    else if (b < 160) ++fb_pearl;
                    else ++fb_uniform;
                    // Verify that whenever fast_ok is false, no e>=12 pair had eA+eB >= 26!
                    int high_pmax = -139;
                    for (int k = 0; k < 32; ++k) {
                        const int ea = v100::e4m3_eff_exp(ar[k]);
                        const int eb = v100::e4m3_eff_exp(br[k]);
                        if (ea >= 12 && eb >= 12 && ea + eb - 14 > high_pmax) high_pmax = ea + eb - 14;
                    }
                    if (high_pmax >= 12) {
                        ++errors;
                        if (errors <= 10) {
                            std::printf("[V100_STEP1_MISSED_FAST] blk=%d r=%d c=%d u=0x%08x high_pmax=%d\n",
                                b, r, c, u, high_pmax);
                        }
                    }
                }
            }
        }
    }
    std::printf("[V100_STEP1_E5M2_HW] cells=%d fast_exact=%d fb_boundary=%d fb_pearl=%d/16384 fb_uniform=%d/12288 errors=%d %s\n",
        NBLK * 128, passed_fast, fb_boundary, fb_pearl, fb_uniform, errors, errors == 0 ? "PASS" : "FAIL");
    for (int d = 5; d <= 9; ++d) {
        if (max_exp_by_d[d] >= 0) {
            std::printf("[V100_STEP1_BAND] d=%d observed_fp32_exp=[%d..%d] expected=[%d..%d] ok=%d\n",
                d, min_exp_by_d[d], max_exp_by_d[d], 120 + 8 * (d - 5), 125 + 8 * (d - 5),
                int(min_exp_by_d[d] >= 120 + 8 * (d - 5) && max_exp_by_d[d] <= 125 + 8 * (d - 5)));
        }
    }
    if (errors != 0) throw std::runtime_error("V100 Step 1 E5M2 SM89 hardware probe FAILED!");
}

} // namespace

// Helper to launch arm319/arm63 via scan_lookup_32
template<class... T>
static void v100_launch_fn(const void* fn, dim3 grid, dim3 block, cudaStream_t stream, T... args) {
    auto v = std::make_tuple(args...);
    std::apply([&](auto&... a) {
        void* ptrs[] = {static_cast<void*>(&a)...};
        ck(cudaLaunchKernel(fn, grid, block, ptrs, 0, stream));
    }, v);
}

int v100_run_bench(int dev) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    std::printf("[V100_BENCH_BEGIN] device=%d name=%s sm=%d%d sms=%d l2_mb=%.2f smem_per_sm=%zu\n",
        dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        double(prop.l2CacheSize) / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor);
    if (prop.major != 8 || prop.minor != 9) {
        throw std::runtime_error("V100 benchmark requires Ada SM89 (RTX 4070 SUPER)");
    }

    const void* fn_arm63    = scan_lookup_32("A3_RTZ_V82_REFERENCE");
    const void* fn_arm319   = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a    = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b    = scan_lookup_32("tri_z0_pack_b");
    const void* fn_p1       = scan_lookup_v100("v100_scan_p1");
    const void* fn_p1_p3    = scan_lookup_v100("v100_scan_p1_p3");
    const void* fn_p1_wf_p3 = scan_lookup_v100("v100_scan_p1_wf_p3");
    const void* fn_p2_p3    = scan_lookup_v100("v100_scan_p2_p3");

    v100_configure_carveout(fn_arm63,    "arm63_oracle",    false);
    v100_configure_carveout(fn_arm319,   "CTRL_319",        true);
    v100_configure_carveout(fn_p1,       "V100_P1",         true);
    v100_configure_carveout(fn_p1_p3,    "V100_P1_P3",      true);
    v100_configure_carveout(fn_p1_wf_p3, "V100_P1_WF_P3",   true);
    v100_configure_carveout(fn_p2_p3,    "V100_P2_P3",      true);
    v100_configure_carveout(scan_lookup_v100("v100_pack_p1_a"),   "v100_pack_p1_a",   false);
    v100_configure_carveout(scan_lookup_v100("v100_pack_p1wf_a"), "v100_pack_p1wf_a", false);
    v100_configure_carveout(scan_lookup_v100("v100_pack_p2_a"),   "v100_pack_p2_a",   false);

    // =========================================================================
    // STEP 1: Native SM89 E5M2 QMMA Hardware Boundary Probe
    // =========================================================================
    run_step1_e5m2_hw_probe();

    // =========================================================================
    // STEP 2: Full 32,000-Tile Production-Shape Correctness Gate (1600x10240x4096)
    // =========================================================================
    constexpr int M = v100::M_PROD, N = v100::N_PROD, K = v100::K_PROD, TILES = v100::TILES;
    constexpr size_t ASIZE = size_t(M) * K, BSIZE = size_t(N) * K;

    std::vector<uint8_t> ha(ASIZE), hb(BSIZE);
    XorShift32 rng(0x20261223u);
    for (size_t i = 0; i < ASIZE; ++i) ha[i] = sample_pearl_fp8(rng);
    for (size_t i = 0; i < BSIZE; ++i) hb[i] = sample_pearl_fp8(rng);

    // Inject 32 adversarial rows (rows 1568..1599) for Step 2 stress:
    // tiny/subnormal, all-zero, e=11*15 boundary, high cancellation, max finite!
    std::vector<uint8_t> ha_stress = ha;
    for (int r = 1568; r < 1600; ++r) {
        const int kind = r - 1568;
        for (int k = 0; k < K; ++k) {
            if (kind < 4) ha_stress[size_t(r) * K + k] = 0u; // all zero
            else if (kind < 8) ha_stress[size_t(r) * K + k] = uint8_t(((k & 1) ? 0x80u : 0x00u) | ((k & 3) << 3) | ((k & 6) + 1)); // all tiny
            else if (kind < 16) ha_stress[size_t(r) * K + k] = uint8_t(((k & 1) ? 0x80u : 0x00u) | (11u << 3) | (k & 7)); // e=11 boundary
            else if (kind < 24) ha_stress[size_t(r) * K + k] = uint8_t(((k & 1) ? 0x80u : 0x00u) | 0x7eu); // +-448 cancellation
            else {
                uint8_t x = uint8_t(rng.next() & 255u);
                if ((x & 127u) == 127u) x ^= 1u;
                ha_stress[size_t(r) * K + k] = x;
            }
        }
    }

    uint32_t hkey[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    // Bound giving ~50-150 hits out of 32000 tiles to thoroughly test hit-set parity!
    uint32_t hbound[8] = {0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0x00ffffffu};

    Buffer<uint8_t> da(ASIZE), db(BSIZE);
    Buffer<uint32_t> dkey(8), dbound(8), dcount(1), dhits(TILES), ddig(size_t(TILES) * 8), dfb(1);
    ck(cudaMemcpy(da.p, ha_stress.data(), ASIZE, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p, hb.data(), BSIZE, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dkey.p, hkey, 32, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dbound.p, hbound, 32, cudaMemcpyHostToDevice));

    // Allocate buffers for CTRL_319 and V100 arms
    constexpr size_t TRI_A = 25u * 128u * 11264u, TRI_B = 160u * 128u * 11264u;
    Buffer<uint8_t> tri_a(TRI_A), tri_b(TRI_B);
    Buffer<uint8_t> v100_pa(25u * 128u * v100::P1_STRIDE), v100_pb(160u * 128u * v100::P1_STRIDE);
    Buffer<uint4>   v100_s1a(25u * 128u * 64u), v100_s1b(160u * 128u * 64u);

    // 1. Run independent CPU scalar oracle on 16 tiles (including adversarial rows 98, 99!)
    const int cpu_tiles[16] = {0, 1, 17, 319, 1024, 5000, 12345, 20000, 31360, 31361, 31680, 31681, 31700, 31990, 31998, 31999};
    uint32_t cpu_dig[16][8];
    for (int ti = 0; ti < 16; ++ti) {
        const int id = cpu_tiles[ti];
        const int r0 = (id / 320) * 16, c0 = (id % 320) * 32;
        uint32_t msg[16] = {};
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 32; ++c)
                msg[r] = scan_fold21(msg[r], dot(ha_stress.data() + size_t(r0 + r) * K, hb.data() + size_t(c0 + c) * K, K));
        blake3_keyed64(hkey, msg, cpu_dig[ti]);
    }
    std::printf("[V100_STEP2_CPU] scalar_oracle_tiles=16 (including adversarial rows 1568..1599) READY\n");

    // 2. Run independent CTRL_319 on stress dataset and cross-check all 16 CPU tiles
    v100_launch_fn(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
    v100_launch_fn(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
    ck(cudaMemset(dcount.p, 0, 4));
    ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
    {
        const uint8_t* nul8 = nullptr;
        const uint64_t* nul64 = nullptr;
        WarpStats32* nuls = nullptr;
        uint32_t* nulp = nullptr;
        const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
        const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
        v100_launch_fn(fn_arm319, dim3(4000), dim3(256), nullptr,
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

    for (int ti = 0; ti < 16; ++ti) {
        for (int w = 0; w < 8; ++w) {
            if (ref_dig[size_t(cpu_tiles[ti]) * 8 + w] != cpu_dig[ti][w]) {
                throw std::runtime_error("CTRL_319 disagreed with scalar CPU oracle!");
            }
        }
    }
    std::printf("[V100_STEP2_REF] CTRL_319 matched 16/16 scalar CPU oracle tiles hits=%u PASS\n", ref_cnt);

    // 3. Verify EVERY V100 arm against CTRL_319 (256,000 digest words + hit set + digest-disabled hit set!)
    auto verify_arm = [&](v100::Arm arm) {
        const char* name = v100_arm_name(arm);
        const void* pack_a_fn = nullptr;
        const void* pack_b_fn = nullptr;
        const void* scan_fn = nullptr;
        if (arm == v100::ARM_P1 || arm == v100::ARM_P1_P3) {
            pack_a_fn = scan_lookup_v100("v100_pack_p1_a");
            pack_b_fn = scan_lookup_v100("v100_pack_p1_b");
            scan_fn = (arm == v100::ARM_P1) ? fn_p1 : fn_p1_p3;
        } else if (arm == v100::ARM_P1_WF_P3) {
            pack_a_fn = scan_lookup_v100("v100_pack_p1wf_a");
            pack_b_fn = scan_lookup_v100("v100_pack_p1wf_b");
            scan_fn = fn_p1_wf_p3;
        } else {
            pack_a_fn = scan_lookup_v100("v100_pack_p2_a");
            pack_b_fn = scan_lookup_v100("v100_pack_p2_b");
            scan_fn = fn_p2_p3;
        }
        v100_launch_fn(pack_a_fn, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, v100_pa.p, v100_s1a.p);
        v100_launch_fn(pack_b_fn, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, v100_pb.p, v100_s1b.p);

        ck(cudaMemset(dcount.p, 0, 4));
        ck(cudaMemset(dfb.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, size_t(TILES) * 32));
        v100_launch_fn(scan_fn, dim3(4000), dim3(256), nullptr,
            da.p, db.p, v100_pa.p, v100_pb.p, v100_s1a.p, v100_s1b.p,
            dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, dfb.p);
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

        size_t diff_words = 0, first_diff_tile = 0;
        for (size_t i = 0; i < dig.size(); ++i) {
            if (dig[i] != ref_dig[i]) {
                if (!diff_words) first_diff_tile = i / 8;
                ++diff_words;
            }
        }
        // Also check digest-disabled hit set!
        ck(cudaMemset(dcount.p, 0, 4));
        uint32_t* nul_dig = nullptr;
        uint32_t* nul_fb = nullptr;
        v100_launch_fn(scan_fn, dim3(4000), dim3(256), nullptr,
            da.p, db.p, v100_pa.p, v100_pb.p, v100_s1a.p, v100_s1b.p,
            dkey.p, dbound.p, dcount.p, dhits.p, nul_dig, nul_fb);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        uint32_t cnt_nodig = 0;
        ck(cudaMemcpy(&cnt_nodig, dcount.p, 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hits_nodig(cnt_nodig);
        if (cnt_nodig) ck(cudaMemcpy(hits_nodig.data(), dhits.p, cnt_nodig * 4, cudaMemcpyDeviceToHost));
        std::sort(hits_nodig.begin(), hits_nodig.end());

        const bool ok = (diff_words == 0 && hits == ref_hits && hits_nodig == ref_hits);
        std::printf("[V100_STEP2_GATE] arm=%-14s all_tiles=32000 digest_words=256000 diff_words=%zu hits=%u/%u nodig_hits=%u stress_fb=%u %s\n",
            name, diff_words, cnt, ref_cnt, cnt_nodig, fb, ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("[V100_STEP2_FAIL_DETAIL] arm=%s first_diff_tile=%zu (row_tile=%zu col_tile=%zu)\n",
                name, first_diff_tile, first_diff_tile / 320, first_diff_tile % 320);
            throw std::runtime_error(std::string("V100 Step 2 correctness gate FAILED for ") + name);
        }
    };

    verify_arm(v100::ARM_P1);
    verify_arm(v100::ARM_P1_P3);
    verify_arm(v100::ARM_P1_WF_P3);
    verify_arm(v100::ARM_P2_P3);

    // =========================================================================
    // STEP 3: Pure Pearl-Distribution Rotated Warm ABBA Benchmark (1600x10240x4096)
    // =========================================================================
    ck(cudaMemcpy(da.p, ha.data(), ASIZE, cudaMemcpyHostToDevice));
    ck(cudaDeviceSynchronize());

    struct Timing {
        std::vector<double> pack_a, pack_b, scan, full;
        uint32_t real_fb = 0;
    };
    const v100::Arm arms[5] = {v100::ARM_319, v100::ARM_P1, v100::ARM_P1_P3, v100::ARM_P1_WF_P3, v100::ARM_P2_P3};
    Timing stats[5];
    Timer t0, t1, t2;

    auto run_timed = [&](int ai, bool record, bool count_fb) {
        const v100::Arm arm = arms[ai];
        // Pre-pack B once (and measure cold B pack time)
        ck(cudaEventRecord(t0.a));
        if (arm == v100::ARM_319) {
            v100_launch_fn(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
        } else if (arm == v100::ARM_P1 || arm == v100::ARM_P1_P3) {
            v100_launch_fn(scan_lookup_v100("v100_pack_p1_b"), dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, v100_pb.p, v100_s1b.p);
        } else if (arm == v100::ARM_P1_WF_P3) {
            v100_launch_fn(scan_lookup_v100("v100_pack_p1wf_b"), dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, v100_pb.p, v100_s1b.p);
        } else {
            v100_launch_fn(scan_lookup_v100("v100_pack_p2_b"), dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, v100_pb.p, v100_s1b.p);
        }
        ck(cudaEventRecord(t0.b));

        // Now measure fresh A pack + full digest-enabled scan (exact online production path!)
        ck(cudaMemsetAsync(dcount.p, 0, 4));
        if (count_fb) ck(cudaMemsetAsync(dfb.p, 0, 4));
        ck(cudaEventRecord(t1.a));
        if (arm == v100::ARM_319) {
            v100_launch_fn(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
        } else if (arm == v100::ARM_P1 || arm == v100::ARM_P1_P3) {
            v100_launch_fn(scan_lookup_v100("v100_pack_p1_a"), dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, v100_pa.p, v100_s1a.p);
        } else if (arm == v100::ARM_P1_WF_P3) {
            v100_launch_fn(scan_lookup_v100("v100_pack_p1wf_a"), dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, v100_pa.p, v100_s1a.p);
        } else {
            v100_launch_fn(scan_lookup_v100("v100_pack_p2_a"), dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, v100_pa.p, v100_s1a.p);
        }
        ck(cudaEventRecord(t1.b));
        ck(cudaEventRecord(t2.a));
        if (arm == v100::ARM_319) {
            const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
            WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
            const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
            const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
            v100_launch_fn(fn_arm319, dim3(4000), dim3(256), nullptr,
                da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
                dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, nuls, nulp);
        } else {
            const void* scan_fn = (arm == v100::ARM_P1) ? fn_p1 :
                                  (arm == v100::ARM_P1_P3) ? fn_p1_p3 :
                                  (arm == v100::ARM_P1_WF_P3) ? fn_p1_wf_p3 : fn_p2_p3;
            uint32_t* fb_ptr = count_fb ? dfb.p : nullptr;
            v100_launch_fn(scan_fn, dim3(4000), dim3(256), nullptr,
                da.p, db.p, v100_pa.p, v100_pb.p, v100_s1a.p, v100_s1b.p,
                dkey.p, dbound.p, dcount.p, dhits.p, ddig.p, fb_ptr);
        }
        ck(cudaEventRecord(t2.b));
        ck(cudaEventSynchronize(t2.b));
        if (count_fb && arm != v100::ARM_319) {
            ck(cudaMemcpy(&stats[ai].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));
        }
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

    // 2 warm-up sweeps (not recorded; first sweep counts real Pearl fallbacks)
    for (int w = 0; w < 2; ++w) {
        for (int ai = 0; ai < 5; ++ai) run_timed(ai, false, w == 0);
    }

    // 6 rotated ABBA rounds (forward + reverse per pair = 12 samples/arm!)
    constexpr int ROUNDS = 6;
    for (int r = 0; r < ROUNDS; ++r) {
        for (int k = 0; k < 5; ++k) {
            const int ai = (r + k) % 5;
            run_timed(ai, true, false);
        }
        for (int k = 4; k >= 0; --k) {
            const int ai = (r + k) % 5;
            run_timed(ai, true, false);
        }
    }

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    const double total_macs = double(M) * double(N) * double(K);
    const double ctrl_full = median(stats[0].full);
    const double ctrl_scan = median(stats[0].scan);

    std::printf("\n[V100_STEP3_ABBA] rounds=%d samples_per_arm=%zu shape=%dx%dx%d (Pearl-dist warm same-clock)\n",
        ROUNDS, stats[0].full.size(), M, N, K);
    std::printf("%-14s | %8s | %8s | %8s | %8s | %9s | %9s | %8s | %7s\n",
        "ARM", "packA_ms", "packB_ms", "scan_ms", "full_ms", "scan_TMAC", "full_TMAC", "vs_319", "real_fb");
    for (int ai = 0; ai < 5; ++ai) {
        const double pa = median(stats[ai].pack_a);
        const double pb = median(stats[ai].pack_b);
        const double sc = median(stats[ai].scan);
        const double fu = median(stats[ai].full);
        const double sc_t = total_macs / (sc * 1e9);
        const double fu_t = total_macs / (fu * 1e9);
        const double pct = 100.0 * (ctrl_full / fu - 1.0);
        std::printf("%-14s | %8.4f | %8.4f | %8.4f | %8.4f | %9.4f | %9.4f | %+7.2f%% | %7u\n",
            v100_arm_name(arms[ai]), pa, pb, sc, fu, sc_t, fu_t, pct, stats[ai].real_fb);
    }
    std::printf("[V100_BENCH_DONE] ctrl319_full_ms=%.4f ctrl319_scan_ms=%.4f PASS\n", ctrl_full, ctrl_scan);
    return 0;
}
