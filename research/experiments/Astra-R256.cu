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
    uint32_t pa_out = 0u, pb_out = 0u;
    const bool d14_any = r256::compute_d14_any_j(
        pair << 16, pair & 0xffff0000u, pair << 16, pair & 0xffff0000u, pa_out, pb_out);
    uint4 out{};
    uint32_t d15_j = 0u, d15_n = 0u, n0 = 0u, n1 = 0u;
    r256::pending_pair_n9_jmax(
        a, b, c, pair, d14_any,
        smem_addr(fifth[0] + lane), smem_addr(fifth[1] + lane), smem_addr(fifth[2] + lane),
        out.x, out.y, d15_j);
    r256::pending_pair_n9_r256(
        a, b, c, pair,
        smem_addr(fifth[0] + lane), smem_addr(fifth[1] + lane), smem_addr(fifth[2] + lane),
        n0, n1, d15_n);
    // Verify ShiftSplit on d <= 14 and exact warp reduction on GPU PTX!
    const unsigned d_clamped = (d <= 14u) ? d : 14u;
    const int32_t hi_b = (int32_t(id & 255u) - 128) * 100 - 65536;
    const uint32_t lo_u = uint32_t((int32_t(lane) - 16) * 12345) + 0x40000000u;
    const uint32_t sh_val = uint32_t(r256::r256_shift_combine(lo_u, hi_b, 128u + d_clamped, int32_t(lane) - 16));
    const uint32_t step_hi = r256::r256_exact_step(0xeeu, 0xeeu, 0u);
    const uint32_t step_lo = r256::r256_exact_step(1u, 257u, 0u);
    // Pack flags & cross-check n9 vs jmax equality in out.z, ShiftSplit / exact_step in out.w
    const uint32_t ok_flags = ((out.x == n0) ? 1u : 0u) | ((out.y == n1) ? 2u : 0u) |
                              ((d15_j & 1u) << 2) | ((d15_n & 1u) << 3) |
                              ((step_hi == __float_as_uint(6422528.0f)) ? 16u : 0u) |
                              ((step_lo == __float_as_uint(-0x1p-13f)) ? 32u : 0u);
    out.z = ok_flags;
    out.w = sh_val;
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
        require((r.z & 3u) == 3u, "R256 JMAX vs N9 mask mismatch");
        require(((r.z >> 2) & 1u) == exp_d15 && ((r.z >> 3) & 1u) == exp_d15, "R256 d15 sticky flag mismatch");
        require((r.z & 48u) == 48u, "R256 exact_step GPU reduction mismatch");
        if (d <= 14u) {
            require(r.x == (0u - unsigned(n9_test::select(a, b, int(d), true))), "R256 mask0 mismatch");
        }
        if (d1 <= 14u) {
            require(r.y == (0u - unsigned(n9_test::select(a, c, int(d1), true))), "R256 mask1 mismatch");
        }
        const unsigned d_clamped = (d <= 14u) ? d : 14u;
        const int64_t hi = int64_t(int32_t(i & 255u) - 128) * 100LL;
        const int64_t lo = int64_t(int32_t(lane) - 16) * 12345LL;
        const int32_t ref_w = int32_t(((hi << 14) + lo) >> d_clamped) - (int32_t(lane) - 16);
        require(int32_t(r.w) == ref_w, "R256 GPU ShiftSplit mismatch");
    }
    std::puts("[R256_GPU] PASS JMAX/N9 masks, d>=15 sticky flag, ShiftSplit & exact_step PTX=11776");
}
} // namespace
