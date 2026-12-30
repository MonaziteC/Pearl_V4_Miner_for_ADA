// SPDX-License-Identifier: ISC
#include "Astra-R256-test.h"

int astra_r256_selftest() {
    n9_test::run();
    d14_test::run();
    r256_test::run();
    return 0;
}

namespace v122 {
__global__ void r256_probe(uint4* dst) {
    __shared__ uint32_t fifth[3][32];
    const unsigned lane = threadIdx.x, id = blockIdx.x * 32u + lane;
    const unsigned za = id & 15u, zb = (id >> 4) & 15u, d = id >> 8;
    const unsigned d1 = (d + 1u + lane % 7u) % 23u;
    uint32_t dp[3];
    const auto a = probe_input(za, dp[0]);
    const auto b = probe_input(zb, dp[1]);
    const auto c = probe_input(15u - zb, dp[2]);
    for (int j = 0; j < 3; ++j) fifth[j][lane] = dp[j];
    __syncwarp();
    const uint32_t mag0 = 0x4000u + (d << 7) + ((lane & 1u) ? 0x7fu : 0u);
    const uint32_t mag1 = 0x4000u + (d1 << 7) + ((lane & 2u) ? 0x7fu : 0u);
    const uint32_t pair = mag0 | (mag1 << 16) | ((lane & 4u) ? 0x80000000u : 0x8000u);
    uint4 out{};
    uint32_t d15_s = 0u, d15_l = 0u, l0 = 0u, l1 = 0u;
    r256::pending_pair_n9_r256<true>(
        a, b, c, pair,
        smem_addr(fifth[0] + lane), smem_addr(fifth[1] + lane), smem_addr(fifth[2] + lane),
        out.x, out.y, d15_s);
    r256::pending_pair_n9_r256<false>(
        a, b, c, pair,
        smem_addr(fifth[0] + lane), smem_addr(fifth[1] + lane), smem_addr(fifth[2] + lane),
        l0, l1, d15_l);
    // Verify ShiftSplit (d<=14), LEA64 (ALL d=0..22!), and exact_step on GPU PTX!
    const unsigned d_clamped = (d <= 14u) ? d : 14u;
    const int32_t hi_raw = (int32_t(id & 255u) - 128) * 100;
    const int32_t hi_b = hi_raw - 65536;
    const int32_t hi_pos = hi_raw + 0x07ff0000;
    const uint32_t lo_u = uint32_t((int32_t(lane) - 16) * 12345) + 0x40000000u;
    const int32_t neg_j = int32_t(lane) - 16;
    const int32_t sh_val = r256::r256_shift_combine(lo_u, hi_b, 128u + d_clamped, neg_j);
    const int32_t lea_val = r256::r256_lea64_combine(lo_u, hi_pos, 128u + d, neg_j);
    const int32_t lea_clamped = r256::r256_lea64_combine(lo_u, hi_pos, 128u + d_clamped, neg_j);
    const uint32_t step_hi = r256::r256_exact_step(0xeeu, 0xeeu, 0u);
    const uint32_t step_lo = r256::r256_exact_step(1u, 257u, 0u);
    const uint32_t ok_flags = ((out.x == l0) ? 1u : 0u) | ((out.y == l1) ? 2u : 0u) |
                              ((d15_s & 1u) << 2) | ((sh_val == lea_clamped) ? 8u : 0u) |
                              ((step_hi == __float_as_uint(6422528.0f)) ? 16u : 0u) |
                              ((step_lo == __float_as_uint(-0x1p-13f)) ? 32u : 0u);
    out.z = ok_flags;
    out.w = uint32_t(lea_val);
    dst[id] = out;
}
} // namespace v122

namespace {
void r256_check_gpu() {
    constexpr unsigned n = 23u * 16u * 16u;
    Buffer<uint4> buf(n);
    v122::r256_probe<<<n / 32u, 32u>>>(buf.p);
    ck(cudaGetLastError());
    std::vector<uint4> out(n);
    ck(cudaMemcpy(out.data(), buf.p, n * sizeof(uint4), cudaMemcpyDeviceToHost));
    auto sample = [](unsigned z) {
        n9_test::Item x{};
        x.tiny = (z > 0u && z < 4u);
        x.n = (z >= 4u && z <= 9u);
        x.x = (z == 4u || z == 10u);
        x.dp = (x.x || z == 5u || z == 11u);
        return x;
    };
    for (unsigned i = 0; i < n; ++i) {
        const unsigned lane = i & 31u;
        const unsigned za = i & 15u, zb = (i >> 4) & 15u, d = i >> 8;
        const unsigned d1 = (d + 1u + lane % 7u) % 23u;
        const auto a = sample(za), b = sample(zb), c = sample(15u - zb);
        const auto& r = out[i];
        const unsigned exp_d15 = (d >= 15u || d1 >= 15u) ? 1u : 0u;
        require((r.z & 3u) == 3u, "R256 ShiftSplit vs LEA64 mask mismatch");
        require(((r.z >> 2) & 1u) == exp_d15, "R256 d15 sticky flag mismatch");
        require((r.z & 8u) == 8u, "R256 ShiftSplit vs LEA64 d<=14 mismatch");
        require((r.z & 48u) == 48u, "R256 exact_step GPU reduction mismatch");
        if (d <= 14u) {
            require(r.x == (0u - unsigned(n9_test::select(a, b, int(d), true))), "R256 mask0 mismatch");
        }
        if (d1 <= 14u) {
            require(r.y == (0u - unsigned(n9_test::select(a, c, int(d1), true))), "R256 mask1 mismatch");
        }
        const int64_t hi = int64_t(int32_t(i & 255u) - 128) * 100LL;
        const int64_t lo = int64_t(int32_t(lane) - 16) * 12345LL;
        const int32_t ref_w = int32_t(((hi << 14) + lo) >> d) - (int32_t(lane) - 16);
        require(int32_t(r.w) == ref_w, "R256 GPU LEA64 d=0..22 mismatch");
    }
    std::puts("[R256_GPU] PASS N9/LEA64 masks, d>=15 sticky flag, ShiftSplit & LEA64(d=0..22) PTX=11776");
}
} // namespace
