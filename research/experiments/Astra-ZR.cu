// SPDX-License-Identifier: ISC
#include "Astra-ZR-test.h"

int astra_zr_selftest() {
    n9_test::run();
    d14_test::run();
    r256_test::run();
    zr_test::run();
    return 0;
}

namespace v122 {

// =========================================================================
// [SM89_UNLOCK_PROBE] Pure Tensor Core Hardware Peak Micro-Probes (0.1s total)
// Directly verifies whether nv unlock enabled 1:1 (2x) HMMA.16816.F32 & QMMA.F32.
// =========================================================================
__global__ void probe_imma_s8_peak(uint32_t* sink, int iters) {
    uint32_t a0 = 0x01010101u + threadIdx.x, a1 = 0x02020202u, a2 = 0x03030303u, a3 = 0x04040404u;
    uint32_t b0 = 0x01020304u, b1 = 0x05060708u;
    int d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%16,%17,%18,%19},{%20,%21},{%0,%1,%2,%3};\n\t"
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%4,%5,%6,%7},{%16,%17,%18,%19},{%20,%21},{%4,%5,%6,%7};\n\t"
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%8,%9,%10,%11},{%16,%17,%18,%19},{%20,%21},{%8,%9,%10,%11};\n\t"
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%12,%13,%14,%15},{%16,%17,%18,%19},{%20,%21},{%12,%13,%14,%15};\n\t"
            : "+r"(d0[0]), "+r"(d0[1]), "+r"(d0[2]), "+r"(d0[3]),
              "+r"(d1[0]), "+r"(d1[1]), "+r"(d1[2]), "+r"(d1[3]),
              "+r"(d2[0]), "+r"(d2[1]), "+r"(d2[2]), "+r"(d2[3]),
              "+r"(d3[0]), "+r"(d3[1]), "+r"(d3[2]), "+r"(d3[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        sink[0] = uint32_t(d0[0] ^ d1[0] ^ d2[0] ^ d3[0]);
    }
}

__global__ void probe_qmma_f32_peak(uint32_t* sink, int iters) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%16,%17,%18,%19},{%20,%21},{%0,%1,%2,%3};\n\t"
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7},{%16,%17,%18,%19},{%20,%21},{%4,%5,%6,%7};\n\t"
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%8,%9,%10,%11},{%16,%17,%18,%19},{%20,%21},{%8,%9,%10,%11};\n\t"
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%12,%13,%14,%15},{%16,%17,%18,%19},{%20,%21},{%12,%13,%14,%15};\n\t"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
              "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]),
              "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        sink[1] = __float_as_uint(d0[0] + d1[0] + d2[0] + d3[0]);
    }
}

__global__ void probe_hmma_f32_peak(uint32_t* sink, int iters) {
    uint32_t a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
    uint32_t b0 = 0x3c003c00u, b1 = 0x3c003c00u;
    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%16,%17,%18,%19},{%20,%21},{%0,%1,%2,%3};\n\t"
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7},{%16,%17,%18,%19},{%20,%21},{%4,%5,%6,%7};\n\t"
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%8,%9,%10,%11},{%16,%17,%18,%19},{%20,%21},{%8,%9,%10,%11};\n\t"
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%12,%13,%14,%15},{%16,%17,%18,%19},{%20,%21},{%12,%13,%14,%15};\n\t"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
              "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]),
              "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        sink[2] = __float_as_uint(d0[0] + d1[0] + d2[0] + d3[0]);
    }
}

__global__ void probe_hmma_f16_peak(uint32_t* sink, int iters) {
    uint32_t a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
    uint32_t b0 = 0x3c003c00u, b1 = 0x3c003c00u;
    uint32_t d0[2] = {}, d1[2] = {}, d2[2] = {}, d3[2] = {};
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%8,%9,%10,%11},{%12,%13},{%0,%1};\n\t"
            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%2,%3},{%8,%9,%10,%11},{%12,%13},{%2,%3};\n\t"
            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%4,%5},{%8,%9,%10,%11},{%12,%13},{%4,%5};\n\t"
            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%6,%7},{%8,%9,%10,%11},{%12,%13},{%6,%7};\n\t"
            : "+r"(d0[0]), "+r"(d0[1]), "+r"(d1[0]), "+r"(d1[1]),
              "+r"(d2[0]), "+r"(d2[1]), "+r"(d3[0]), "+r"(d3[1])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        sink[3] = d0[0] ^ d1[0] ^ d2[0] ^ d3[0];
    }
}

__device__ __forceinline__ ExpPlanes zr_probe_z9_input(unsigned z, uint32_t& dp_out) {
    const uint32_t a = (z & 1u) ? 0xffffffffu : 0u;
    const uint32_t b = (z & 2u) ? 0xffffffffu : 0u;
    const uint32_t c = (z & 4u) ? 0xffffffffu : 0u;
    const uint32_t d = (z & 8u) ? 0xffffffffu : 0u;
    ExpPlanes ep{};
    r256::z9_planes(a, b, c, d, ep.b[0], ep.b[1], dp_out);
    ep.b[2] = (a | b) & ~(c | d);
    ep.b[3] = 0u;
    return ep;
}

__global__ void zr_ptx_probe(uint4* dst) {
    __shared__ uint32_t dp_n9[4][32];
    __shared__ uint32_t dp_z9[4][32];
    const unsigned lane = threadIdx.x, id = blockIdx.x * 32u + lane;
    const unsigned za = id & 15u, zb = (id >> 4) & 15u, d = id >> 8;
    const unsigned d1 = (d + 1u + lane % 7u) % 23u;
    const unsigned d2 = (d + 2u + lane % 5u) % 23u;
    const unsigned d3 = (d + 3u + lane % 3u) % 23u;
    uint32_t dpn[4], dpz[4];
    const auto a0n = probe_input(za, dpn[0]);
    const auto a1n = probe_input(15u - za, dpn[1]);
    const auto b0n = probe_input(zb, dpn[2]);
    const auto b1n = probe_input(15u - zb, dpn[3]);
    const auto a0z = zr_probe_z9_input(za, dpz[0]);
    const auto a1z = zr_probe_z9_input(15u - za, dpz[1]);
    const auto b0z = zr_probe_z9_input(zb, dpz[2]);
    const auto b1z = zr_probe_z9_input(15u - zb, dpz[3]);
    for (int j = 0; j < 4; ++j) {
        dp_n9[j][lane] = dpn[j];
        dp_z9[j][lane] = dpz[j];
    }
    __syncwarp();
    const uint32_t pair0 = (0x4000u + (d << 7)) | ((0x4000u + (d1 << 7)) << 16);
    const uint32_t pair1 = (0x4000u + (d2 << 7)) | ((0x4000u + (d3 << 7)) << 16);
    uint32_t n00, n01, n10, n11, d15_n = 0u;
    r256::pending_quad_r256<0>(
        a0n, a1n, b0n, b1n, pair0, pair1,
        smem_addr(dp_n9[0] + lane), smem_addr(dp_n9[1] + lane),
        smem_addr(dp_n9[2] + lane), smem_addr(dp_n9[3] + lane),
        n00, n01, n10, n11, d15_n);
    uint32_t z00, z01, z10, z11, d15_z = 0u;
    r256::pending_quad_r256<1>(
        a0z, a1z, b0z, b1z, pair0, pair1,
        smem_addr(dp_z9[0] + lane), smem_addr(dp_z9[1] + lane),
        smem_addr(dp_z9[2] + lane), smem_addr(dp_z9[3] + lane),
        z00, z01, z10, z11, d15_z);
    dst[id] = make_uint4(
        (n00 & 1u) | ((n01 & 1u) << 1) | ((n10 & 1u) << 2) | ((n11 & 1u) << 3) | ((d15_n & 1u) << 4),
        (z00 & 1u) | ((z01 & 1u) << 1) | ((z10 & 1u) << 2) | ((z11 & 1u) << 3) | ((d15_z & 1u) << 4),
        0u, 0u);
}

} // namespace v122

namespace {

void sm89_unlock_probe() {
    int dev = 0;
    ck(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    const int sms = prop.multiProcessorCount;
    const int blocks = sms * 4;
    const int threads = 256;
    const int warps = blocks * (threads / 32);
    const int iters = 2048;
    Buffer<uint32_t> sink(4);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0));
    ck(cudaEventCreate(&e1));

    auto run_probe = [&](void (*kernel)(uint32_t*, int), double macs_per_mma) -> double {
        kernel<<<blocks, threads>>>(sink.p, 64); // warmup
        ck(cudaDeviceSynchronize());
        ck(cudaEventRecord(e0));
        kernel<<<blocks, threads>>>(sink.p, iters);
        ck(cudaEventRecord(e1));
        ck(cudaEventSynchronize(e1));
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1));
        const double total_macs = double(warps) * double(iters) * 4.0 * macs_per_mma;
        return (total_macs / (double(ms) * 1e-3)) * 1e-12;
    };

    const double imma_t = run_probe(v122::probe_imma_s8_peak, 4096.0);
    const double qmma_t = run_probe(v122::probe_qmma_f32_peak, 4096.0);
    const double h32_t  = run_probe(v122::probe_hmma_f32_peak, 2048.0);
    const double h16_t  = run_probe(v122::probe_hmma_f16_peak, 2048.0);
    const double ratio  = (h16_t > 1.0) ? (h32_t / h16_t) : 0.0;
    std::printf("[SM89_UNLOCK_PROBE] sms=%d | IMMA.S8=%.2f TMAC/s (%.2f TOPS) | QMMA.F32.E4=%.2f TMAC/s (%.2f TFLOPS)\n",
                sms, imma_t, imma_t * 2.0, qmma_t, qmma_t * 2.0);
    std::printf("[SM89_UNLOCK_PROBE] HMMA.16816.F32=%.2f TMAC/s (%.2f TFLOPS) | HMMA.16816.F16=%.2f TMAC/s (%.2f TFLOPS) | F32/F16_ratio=%.3f (%s)\n",
                h32_t, h32_t * 2.0, h16_t, h16_t * 2.0, ratio,
                (ratio >= 0.75) ? "UNLOCKED_1:1" : "LOCKED_1:2");
    ck(cudaEventDestroy(e0));
    ck(cudaEventDestroy(e1));
}

void zr_check_gpu() {
    constexpr unsigned n = 23u * 16u * 16u;
    Buffer<uint4> buf(n);
    v122::zr_ptx_probe<<<n / 32u, 32u>>>(buf.p);
    ck(cudaGetLastError());
    std::vector<uint4> out(n);
    ck(cudaMemcpy(out.data(), buf.p, n * sizeof(uint4), cudaMemcpyDeviceToHost));
    auto sn9 = [](unsigned z) {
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
        const unsigned d2 = (d + 2u + lane % 5u) % 23u;
        const unsigned d3 = (d + 3u + lane % 3u) % 23u;
        const unsigned exp_d15 = (d >= 15u || d1 >= 15u || d2 >= 15u || d3 >= 15u) ? 1u : 0u;
        const auto a0n = sn9(za), a1n = sn9(15u - za), b0n = sn9(zb), b1n = sn9(15u - zb);
        const auto a0z = zr_test::make_z9(za), a1z = zr_test::make_z9(15u - za);
        const auto b0z = zr_test::make_z9(zb), b1z = zr_test::make_z9(15u - zb);
        const uint32_t vn = out[i].x, vz = out[i].y;
        require(((vn >> 4) & 1u) == exp_d15, "ZR N9 quad d15 sticky mismatch");
        require(((vz >> 4) & 1u) == exp_d15, "ZR Z9 quad d15 sticky mismatch");
        if (d  <= 14u) { require((vn & 1u) == unsigned(n9_test::select(a0n, b0n, int(d),  true)), "ZR N9 m00"); require((vz & 1u) == unsigned(zr_test::z9_select(a0z, b0z, int(d))),  "ZR Z9 m00"); }
        if (d1 <= 14u) { require(((vn>>1)&1u) == unsigned(n9_test::select(a0n, b1n, int(d1), true)), "ZR N9 m01"); require(((vz>>1)&1u) == unsigned(zr_test::z9_select(a0z, b1z, int(d1))), "ZR Z9 m01"); }
        if (d2 <= 14u) { require(((vn>>2)&1u) == unsigned(n9_test::select(a1n, b0n, int(d2), true)), "ZR N9 m10"); require(((vz>>2)&1u) == unsigned(zr_test::z9_select(a1z, b0z, int(d2))), "ZR Z9 m10"); }
        if (d3 <= 14u) { require(((vn>>3)&1u) == unsigned(n9_test::select(a1n, b1n, int(d3), true)), "ZR N9 m11"); require(((vz>>3)&1u) == unsigned(zr_test::z9_select(a1z, b1z, int(d3))), "ZR Z9 m11"); }
    }
    std::puts("[ZR_GPU] PASS per-j single-VOTE N9 & Z9 quad masks + d>=15 sticky PTX=23552");
}

} // namespace
