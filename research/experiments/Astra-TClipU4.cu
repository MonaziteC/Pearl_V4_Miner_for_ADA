// SPDX-License-Identifier: ISC
#include "Astra-TClipU4-test.h"

int astra_tcu4_selftest() {
    n9_test::run();
    d14_test::run();
    r256_test::run();
    zr_test::run();
    tclip_test::run();
    tcu4_test::run();
    return 0;
}

namespace v122 {

// GPU hardware probe: verifies m16n8k32.u4, m16n8k64.u4, ldmatrix.x2/x1 linear 16B/row, AND rcp.approx.f32!
__global__ void tcu4_ptx_probe(int32_t* out_c12, int32_t* out_cx, int32_t* out_rcp) {
    __shared__ __align__(128) uint8_t s_am[16 * 16];
    __shared__ __align__(128) uint8_t s_a10[16 * 16];
    __shared__ __align__(128) uint8_t s_bm[8 * 16];
    __shared__ __align__(128) uint8_t s_b10[8 * 16];

    const unsigned lane = threadIdx.x;
    // Fill deterministic 4-bit {0, 5, 7} patterns
    for (unsigned idx = lane; idx < 256u; idx += 32u) {
        const unsigned r = idx >> 4, b = idx & 15u;
        const unsigned k0 = 2u * b, k1 = k0 + 1u;
        auto val_a = [](unsigned rr, unsigned kk, unsigned mod) -> uint8_t {
            const unsigned h = (rr * 13u + kk * 7u + mod * 3u) % 11u;
            return (h == 0u) ? 7u : ((h == 1u) ? 5u : 0u);
        };
        s_am[idx]  = uint8_t(val_a(r, k0, 0u) | (val_a(r, k1, 0u) << 4));
        s_a10[idx] = uint8_t(val_a(r, k0, 1u) | (val_a(r, k1, 1u) << 4));
    }
    for (unsigned idx = lane; idx < 128u; idx += 32u) {
        const unsigned c = idx >> 4, b = idx & 15u;
        const unsigned k0 = 2u * b, k1 = k0 + 1u;
        auto val_b = [](unsigned cc, unsigned kk, unsigned mod) -> uint8_t {
            const unsigned h = (cc * 17u + kk * 5u + mod * 5u) % 9u;
            return (h == 0u) ? 7u : ((h == 1u) ? 5u : 0u);
        };
        s_bm[idx]  = uint8_t(val_b(c, k0, 0u) | (val_b(c, k1, 0u) << 4));
        s_b10[idx] = uint8_t(val_b(c, k0, 1u) | (val_b(c, k1, 1u) << 4));
    }
    __syncwarp();

    const uint2 am_f  = r256::ldsm_u4_x2(smem_addr(s_am)  + 16u * (lane & 15u));
    const uint2 a10_f = r256::ldsm_u4_x2(smem_addr(s_a10) + 16u * (lane & 15u));
    const uint32_t bm_f  = r256::ldsm_u4_x1(smem_addr(s_bm)  + 16u * (lane & 7u));
    const uint32_t b10_f = r256::ldsm_u4_x1(smem_addr(s_b10) + 16u * (lane & 7u));

    int c12[4] = {}, cx[4] = {};
    r256::imma_u4_k32(am_f, bm_f, c12);
    r256::imma_u4_k64(am_f, a10_f, b10_f, bm_f, cx);

    const unsigned g = lane >> 2, t = lane & 3u;
    out_c12[g * 8u + 2u * t]          = c12[0];
    out_c12[g * 8u + 2u * t + 1u]     = c12[1];
    out_c12[(g + 8u) * 8u + 2u * t]   = c12[2];
    out_c12[(g + 8u) * 8u + 2u * t + 1u] = c12[3];

    out_cx[g * 8u + 2u * t]          = cx[0];
    out_cx[g * 8u + 2u * t + 1u]     = cx[1];
    out_cx[(g + 8u) * 8u + 2u * t]   = cx[2];
    out_cx[(g + 8u) * 8u + 2u * t + 1u] = cx[3];

    // Also test rcp_f2i_carry on SM89 hardware across d=0..22
    const unsigned d = lane % 23u;
    const uint32_t e0 = 128u + d;
    uint32_t sc0;
    asm("mad.lo.u32 %0, %1, 0x00800000, 0xf3800000;" : "=r"(sc0) : "r"(e0));
    const float val = ((lane & 1u) ? -1.0f : 1.0f) * ldexpf(1.375f, int(d) - 5);
    const uint32_t p0 = __float_as_uint(val);
    int32_t ref_i;
    asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(ref_i) : "f"(__uint_as_float(p0 - sc0 - 0x40800000u)));
    const int32_t got_i = r256::rcp_f2i_carry(p0, sc0);
    out_rcp[lane] = (got_i == ref_i) ? 1 : 0;
}

} // namespace v122

namespace {

void tcu4_check_gpu() {
    Buffer<int32_t> dc12(128), dcx(128), drcp(32);
    v122::tcu4_ptx_probe<<<1, 32>>>(dc12.p, dcx.p, drcp.p);
    ck(cudaGetLastError());
    std::vector<int32_t> hc12(128), hcx(128), hrcp(32);
    ck(cudaMemcpy(hc12.data(), dc12.p, 128 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(hcx.data(),  dcx.p,  128 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(hrcp.data(), drcp.p, 32  * sizeof(int32_t), cudaMemcpyDeviceToHost));

    auto val_a = [](unsigned rr, unsigned kk, unsigned mod) -> int {
        const unsigned h = (rr * 13u + kk * 7u + mod * 3u) % 11u;
        return (h == 0u) ? 7 : ((h == 1u) ? 5 : 0);
    };
    auto val_b = [](unsigned cc, unsigned kk, unsigned mod) -> int {
        const unsigned h = (cc * 17u + kk * 5u + mod * 5u) % 9u;
        return (h == 0u) ? 7 : ((h == 1u) ? 5 : 0);
    };
    for (unsigned r = 0; r < 16u; ++r) {
        for (unsigned c = 0; c < 8u; ++c) {
            int ref12 = 0, refx = 0;
            for (unsigned k = 0; k < 32u; ++k) {
                const int am = val_a(r, k, 0u), a10 = val_a(r, k, 1u);
                const int bm = val_b(c, k, 0u), b10 = val_b(c, k, 1u);
                ref12 += am * bm;
                refx  += am * b10 + a10 * bm;
            }
            require(hc12[r * 8u + c] == ref12, "TCU4 GPU m16n8k32.u4 mismatch");
            require(hcx[r * 8u + c]  == refx,  "TCU4 GPU m16n8k64.u4 mismatch");
        }
    }
    for (int i = 0; i < 32; ++i) require(hrcp[i] == 1, "TCU4 GPU MUFU.RCP carry scaling mismatch");
    std::puts("[TCU4_GPU] PASS m16n8k32.u4 + m16n8k64.u4 + LDSM.x2/x1 + MUFU.RCP carry probe");
}

} // namespace
