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
    r256::pending_pair_n9_jmax(
        a, b, c, pair, d14_any,
        smem_addr(fifth[0] + lane), smem_addr(fifth[1] + lane), smem_addr(fifth[2] + lane),
        out.x, out.y);
    // Also exercise Bias-Cancelled ShiftSplit + d>=15 cold fold on GPU PTX!
    const uint32_t e_in = 128u + d;
    uint32_t e_eff = e_in;
    int32_t hi_b = (int32_t(id & 255u) - 128) * 100 - 65536;
    uint32_t lo_u = uint32_t((int32_t(lane) - 16) * 12345) + 0x40000000u;
    if (d >= 15u) r256::r256_d15_cold_fold(lo_u, hi_b, e_eff);
    out.z = uint32_t(r256::r256_shift_combine(lo_u, hi_b, e_eff, 0));
    out.w = uint32_t(r256::r256_shift_combine(lo_u, hi_b, e_eff, int32_t(lane) - 16));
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
        require(r.x == (0u - unsigned(n9_test::select(a, b, int(d), true))) &&
                r.y == (0u - unsigned(n9_test::select(a, c, int(d1), true))),
                "R256 JMAX PTX mask mismatch");
        const int64_t hi = int64_t(int32_t(i & 255u) - 128) * 100LL;
        const int64_t lo = int64_t(int32_t(lane) - 16) * 12345LL;
        const int32_t ref_dsh = int32_t(((hi << 14) + lo) >> d);
        require(int32_t(r.z) == ref_dsh && int32_t(r.w) == ref_dsh - (int32_t(lane) - 16),
                "R256 GPU ShiftSplit / d>=15 fold mismatch");
    }
    std::puts("[R256_GPU] PASS paired JMAX masks & ShiftSplit/d>=15 PTX=11776");
}
} // namespace
