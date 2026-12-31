// SPDX-License-Identifier: ISC
#include "Astra-TClip-test.h"

int astra_tclip_selftest() {
    n9_test::run();
    d14_test::run();
    r256_test::run();
    zr_test::run();
    tclip_test::run();
    return 0;
}

namespace v122 {

__global__ void tclip_ptx_probe(uint4* dst) {
    const unsigned id = blockIdx.x * 32u + threadIdx.x;
    // Exercise 5/7 fused PTX predicate block across all d=0..15, tiny flags, and hit sums c12/cx
    const unsigned d   = id & 15u;
    const unsigned ta  = ((id >> 4) & 1u) ? 0x00000004u : 0u;
    const unsigned tb0 = ((id >> 5) & 1u) ? 0x00000008u : 0u;
    const unsigned tb1 = ((id >> 6) & 1u) ? 0x00000010u : 0u;
    const unsigned c12_idx = (id >> 7) & 7u;
    const unsigned cx_idx  = (id >> 10) & 3u;
    constexpr uint32_t c12_lut[8] = {0u, 25u, 35u, 49u, 50u, 60u, 70u, 98u};
    constexpr uint32_t cx_lut[4]  = {0u, 25u, 35u, 49u};
    const uint32_t c12_0 = c12_lut[c12_idx];
    const uint32_t c12_1 = c12_lut[(c12_idx + 3u) & 7u];
    const uint32_t cx_0  = cx_lut[cx_idx];
    const uint32_t cx_1  = cx_lut[(cx_idx + 1u) & 3u];
    const uint32_t d1    = (d + 3u) & 15u;
    const uint32_t pair  = (0x4000u + (d << 7)) | ((0x4000u + (d1 << 7)) << 16);
    const uint32_t clip0 = (1u << d) - 1u;
    const uint32_t clip1 = (1u << d1) - 1u;

    uint32_t lo0 = 0x40000000u, lo1 = 0x40000000u, cold_bits = 0u;
    asm("{\n\t"
        ".reg .b32 mag, cut, m0, m1, t0, t1;\n\t"
        ".reg .pred c0, c1, d0, d1, f0, f1, n0, n1, g0, g1;\n\t"
        "abs.f16x2 mag, %3;\n\t"
        "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"
        "mov.b32 cut, 0x47004700; setp.ge.f16x2 d0|d1, mag, cut;\n\t"
        "mov.b32 m0, %4; mov.b32 m1, %5;\n\t"
        "@c0 add.u32 m0, m0, %6;\n\t"
        "@c1 add.u32 m1, m1, %7;\n\t"
        "or.b32 t0, %8, %9;\n\t"
        "or.b32 t1, %8, %10;\n\t"
        "setp.ne.or.u32 f0, t0, 0, d0;\n\t"
        "setp.ne.or.u32 f1, t1, 0, d1;\n\t"
        "setp.eq.and.u32 n0, m0, 35, !f0;\n\t"
        "setp.eq.and.u32 n1, m1, 35, !f1;\n\t"
        "@n0 add.u32 %0, %0, %11;\n\t"
        "@n1 add.u32 %1, %1, %12;\n\t"
        "setp.gt.or.u32 g0, m0, 49, f0;\n\t"
        "setp.gt.or.u32 g1, m1, 49, f1;\n\t"
        "selp.u32 %2, 1, 0, g0;\n\t"
        "@g1 or.b32 %2, %2, 2;\n\t"
        "}"
        : "+r"(lo0), "+r"(lo1), "=r"(cold_bits)
        : "r"(pair),
          "r"(c12_0), "r"(c12_1), "r"(cx_0), "r"(cx_1),
          "r"(ta), "r"(tb0), "r"(tb1), "r"(clip0), "r"(clip1));

    dst[id] = make_uint4(lo0 - 0x40000000u, lo1 - 0x40000000u, cold_bits, 0u);
}

} // namespace v122

namespace {

void tclip_check_gpu() {
    constexpr unsigned n = 4096u;
    Buffer<uint4> buf(n);
    v122::tclip_ptx_probe<<<n / 32u, 32u>>>(buf.p);
    ck(cudaGetLastError());
    std::vector<uint4> out(n);
    ck(cudaMemcpy(out.data(), buf.p, n * sizeof(uint4), cudaMemcpyDeviceToHost));
    constexpr uint32_t c12_lut[8] = {0u, 25u, 35u, 49u, 50u, 60u, 70u, 98u};
    constexpr uint32_t cx_lut[4]  = {0u, 25u, 35u, 49u};
    for (unsigned id = 0; id < n; ++id) {
        const unsigned d   = id & 15u;
        const unsigned d1  = (d + 3u) & 15u;
        const unsigned ta  = ((id >> 4) & 1u) ? 4u : 0u;
        const unsigned tb0 = ((id >> 5) & 1u) ? 8u : 0u;
        const unsigned tb1 = ((id >> 6) & 1u) ? 16u : 0u;
        const uint32_t c12_0 = c12_lut[(id >> 7) & 7u];
        const uint32_t c12_1 = c12_lut[(((id >> 7) & 7u) + 3u) & 7u];
        const uint32_t cx_0  = cx_lut[(id >> 10) & 3u];
        const uint32_t cx_1  = cx_lut[(((id >> 10) & 3u) + 1u) & 3u];
        const uint32_t clip0 = (1u << d) - 1u;
        const uint32_t clip1 = (1u << d1) - 1u;

        const uint32_t m0 = c12_0 + ((d >= 13u) ? cx_0 : 0u);
        const uint32_t m1 = c12_1 + ((d1 >= 13u) ? cx_1 : 0u);
        const bool f0 = (d >= 14u) || ((ta | tb0) != 0u);
        const bool f1 = (d1 >= 14u) || ((ta | tb1) != 0u);
        const uint32_t exp_lo0 = (!f0 && m0 == 35u) ? clip0 : 0u;
        const uint32_t exp_lo1 = (!f1 && m1 == 35u) ? clip1 : 0u;
        const uint32_t exp_cold = ((f0 || m0 > 49u) ? 1u : 0u) | ((f1 || m1 > 49u) ? 2u : 0u);

        require(out[id].x == exp_lo0, "TClip7 PTX lo0 peel mismatch");
        require(out[id].y == exp_lo1, "TClip7 PTX lo1 peel mismatch");
        require(out[id].z == exp_cold, "TClip7 PTX cold_bits mismatch");
    }
    std::puts("[TCLIP_GPU] PASS 5/7 fused PTX peel & cold-gate cases=4096");
}

} // namespace
