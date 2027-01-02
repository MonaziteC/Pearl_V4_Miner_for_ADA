// SPDX-License-Identifier: ISC
#include "Astra-Prime-test.h"

int astra_prime_selftest() {
    n9_test::run();
    d14_test::run();
    r256_test::run();
    if (!astra_prime_test::run_cpu_tests()) {
        std::puts("[PRIME_CPU] FAILED");
        return 1;
    }
    return 0;
}

namespace v122 {

// SM89 GPU hardware probe: verifies d14_onehot_u_prime PTX matches d14_onehot_u bit-for-bit across OA/OB offsets.
__global__ void prime_ptx_probe(int32_t* out_ok) {
    __shared__ __align__(128) uint8_t sm[4096];
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < 4096u; i += blockDim.x) {
        const unsigned e = ((i * 7u + 3u) % 14u);
        const unsigned m = 8u + ((i * 5u + 1u) & 7u);
        sm[i] = uint8_t((e << 4) | m);
    }
    __syncthreads();

    const uint32_t base = smem_addr(sm);
    const uint32_t da = base;             // da + 32 = base + 32; OA=128 -> +160
    const uint32_t db = base + 512u;      // db + 32 = base + 544; OB=384, +1040 -> +1968
    uint32_t rng = 0x9e3779b9u ^ (tid * 0x85ebca6bu);
    int ok = 1;
    for (int it = 0; it < 128; ++it) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t m0_init = (rng & 0x00070007u) | ((rng >> 20) & 3u);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t m1_init = (rng & 0x00030005u) | ((rng >> 24) & 3u);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t ta  = (it & 7) == 0 ? (1u << (rng & 31u)) : 0u;
        const uint32_t tb0 = (it & 15) == 1 ? (1u << ((rng >> 5) & 31u)) : 0u;
        const uint32_t tb1 = (it & 15) == 2 ? (1u << ((rng >> 10) & 31u)) : 0u;
        const uint32_t sx0 = rng;
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t sx1 = rng;
        const uint32_t d0 = (rng & 7u) + 6u;
        const uint32_t d1 = ((rng >> 3) & 7u) + 6u;
        const uint32_t clip0 = (1u << d0) - 1u;
        const uint32_t clip1 = (1u << d1) - 1u;

        // Test both (OA=0, OB=0) and (OA=128, OB=384)
        const bool hi_off = (it & 1) != 0;
        uint32_t r0a = m0_init | ta, r1a = m1_init | ta;
        uint32_t lo0a = 0x40000000u, lo1a = 0x40000000u;
        if (r0a | r1a) {
            v122::r256::d14_onehot_u(da, db, hi_off ? 128u : 0u, hi_off ? 384u : 0u,
                                     ta, tb0, tb1, sx0, sx1,
                                     clip0, clip1, r0a, r1a, lo0a, lo1a);
        }

        uint32_t r0b = m0_init, r1b = m1_init;
        uint32_t lo0b = 0x40000000u, lo1b = 0x40000000u;
        const uint32_t u = r0b | r1b | ta;
        if (u) {
            r0b |= ta;
            r1b |= ta;
            if (hi_off) {
                v122::r256::d14_onehot_u_prime<128u, 384u>(da + 32u, db + 32u, ta, tb0, tb1, sx0, sx1,
                                                           clip0, clip1, u, r0b, r1b, lo0b, lo1b);
            } else {
                v122::r256::d14_onehot_u_prime<0u, 0u>(da + 32u, db + 32u, ta, tb0, tb1, sx0, sx1,
                                                       clip0, clip1, u, r0b, r1b, lo0b, lo1b);
            }
        }
        if (lo0a != lo0b || lo1a != lo1b || r0a != r0b || r1a != r1b) ok = 0;
    }
    out_ok[tid] = ok;
}

} // namespace v122

namespace {

void prime_check_gpu() {
    Buffer<int32_t> dok(32);
    v122::prime_ptx_probe<<<1, 32>>>(dok.p);
    ck(cudaGetLastError());
    std::vector<int32_t> hok(32);
    ck(cudaMemcpy(hok.data(), dok.p, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) require(hok[i] == 1, "PRIME GPU d14_onehot_u_prime PTX mismatch");
    std::puts("[PRIME_GPU] PASS d14_onehot_u_prime bit-exact vs d14_onehot_u cases=4096");
}

} // namespace
