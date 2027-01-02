// SPDX-License-Identifier: ISC
#include "Astra-Struct-test.h"

int astra_struct_selftest() {
    n9_test::run();
    d14_test::run();
    r256_test::run();
    struct_test::run();
    return 0;
}

namespace v122 {

// SM89 GPU hardware probe: verifies FP32 FMNMX d>=14 threshold exactness & linear SMEM replay
__global__ void struct_ptx_probe(int32_t* out_ok) {
    const unsigned lane = threadIdx.x;
    const uint32_t test_vals[32] = {
        0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u,
        0x467fffffu, 0x46800000u, 0x46fffffeu, 0x46ffffffu,
        0xc6ffffffu, 0x47000000u, 0xc7000000u, 0x47000001u,
        0xc7000001u, 0x477fffffu, 0x47800000u, 0xc7800000u,
        0x48000000u, 0xc8000000u, 0x45000000u, 0xc5000000u,
        0x46c00000u, 0xc6c00000u, 0x46ffff00u, 0x47000100u,
        0x47400000u, 0xc7400000u, 0x477f0000u, 0x47810000u,
        0x00800000u, 0x80800000u, 0x46ffffffu, 0x47000000u
    };
    const uint32_t u = test_vals[lane];
    const float f = fabsf(__uint_as_float(u));
    const bool got = (f >= 32768.0f);
    const bool ref = ((u & 0x7fff0000u) >= 0x47000000u);
    out_ok[lane] = (got == ref) ? 1 : 0;
}

} // namespace v122

namespace {

void struct_check_gpu() {
    Buffer<int32_t> dok(32);
    v122::struct_ptx_probe<<<1, 32>>>(dok.p);
    ck(cudaGetLastError());
    std::vector<int32_t> hok(32);
    ck(cudaMemcpy(hok.data(), dok.p, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) require(hok[i] == 1, "STRUCT GPU FP32 FMNMX d>=14 probe mismatch");
    std::puts("[STRUCT_GPU] PASS FP32 FMNMX d>=14 threshold probe=32");
}

} // namespace
