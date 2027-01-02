// SPDX-License-Identifier: ISC
#include "Astra-Next-test.h"

int astra_next_selftest() {
    n9_test::run();
    d14_test::run();
    r256_test::run();
    next_test::run();
    return 0;
}

namespace v122 {

// SM89 GPU hardware probe: verifies
//   1) Merged LDSM.x4 (am+a10) + LDSM.x2 (bm+b10) + {6,7} m16n8k32.u4 & m16n8k64.u4
//   2) FPMIX 32-entry SMEM LUT + FMUL(-2^(24-d)) -> F2I bit-exactness vs p0-sc-0x40800000
//   3) ONESHOT 2-hop latency-hidden SMEM replay bit-exactness
__global__ void next_ptx_probe(int32_t* out_c12, int32_t* out_cx, int32_t* out_ok) {
    __shared__ __align__(128) uint8_t s_a[512];  // [0..255]=am, [256..511]=a10
    __shared__ __align__(128) uint8_t s_b[256];  // [0..127]=bm, [128..255]=b10
    __shared__ __align__(128) uint4   s_lut[32];
    __shared__ __align__(128) uint8_t s_p8a[32];
    __shared__ __align__(128) uint8_t s_p8b[64];

    const unsigned lane = threadIdx.x;
    for (unsigned idx = lane; idx < 256u; idx += 32u) {
        const unsigned r = idx >> 4, b = idx & 15u;
        const unsigned k0 = 2u * b, k1 = k0 + 1u;
        auto val_a = [](unsigned rr, unsigned kk, unsigned mod) -> uint8_t {
            const unsigned h = (rr * 13u + kk * 7u + mod * 3u) % 11u;
            return (h == 0u) ? 7u : ((h == 1u) ? 6u : 0u);
        };
        s_a[idx]        = uint8_t(val_a(r, k0, 0u) | (val_a(r, k1, 0u) << 4));
        s_a[256u + idx] = uint8_t(val_a(r, k0, 1u) | (val_a(r, k1, 1u) << 4));
    }
    for (unsigned idx = lane; idx < 128u; idx += 32u) {
        const unsigned c = idx >> 4, b = idx & 15u;
        const unsigned k0 = 2u * b, k1 = k0 + 1u;
        auto val_b = [](unsigned cc, unsigned kk, unsigned mod) -> uint8_t {
            const unsigned h = (cc * 17u + kk * 5u + mod * 5u) % 9u;
            return (h == 0u) ? 7u : ((h == 1u) ? 6u : 0u);
        };
        s_b[idx]        = uint8_t(val_b(c, k0, 0u) | (val_b(c, k1, 0u) << 4));
        s_b[128u + idx] = uint8_t(val_b(c, k0, 1u) | (val_b(c, k1, 1u) << 4));
    }
    {
        const uint32_t d = lane;
        const uint32_t sc     = (d + 103u) << 23;
        const uint32_t inv_sc = 0x80000000u | ((151u - d) << 23);
        const uint32_t sh     = (14u - d) & 31u;
        const uint32_t clip   = (1u << d) - 1u;
        s_lut[d] = make_uint4(sc, inv_sc, sh, clip);
    }
    s_p8a[lane]      = uint8_t(((lane % 10u) << 4) | (8u + (lane & 7u)));
    s_p8b[lane]      = uint8_t((((lane * 3u) % 9u) << 4) | (8u + ((lane * 5u) & 7u)));
    s_p8b[32u + lane]= uint8_t((((lane * 7u) % 9u) << 4) | (8u + ((lane * 3u) & 7u)));
    __syncwarp();

    // 1. Merged LDSM.x4 / LDSM.x2 + {6,7} U4 MMA
    const uint4 au4 = r256::next_ldsm_u4_x4(smem_addr(s_a) + 16u * (lane & 15u) + ((lane >> 4) << 8));
    const uint2 bu4 = r256::next_ldsm_u4_x2(smem_addr(s_b) + 16u * (lane & 7u) + (((lane >> 3) & 1u) << 7));
    int c12[4] = {}, cx[4] = {};
    r256::next_imma_u4_k32(au4.x, au4.y, bu4.x, c12);
    r256::next_imma_u4_k64(au4.x, au4.y, au4.z, au4.w, bu4.y, bu4.x, cx);

    const unsigned g = lane >> 2, t = lane & 3u;
    out_c12[g * 8u + 2u * t]             = c12[0];
    out_c12[g * 8u + 2u * t + 1u]        = c12[1];
    out_c12[(g + 8u) * 8u + 2u * t]      = c12[2];
    out_c12[(g + 8u) * 8u + 2u * t + 1u] = c12[3];
    out_cx[g * 8u + 2u * t]              = cx[0];
    out_cx[g * 8u + 2u * t + 1u]         = cx[1];
    out_cx[(g + 8u) * 8u + 2u * t]       = cx[2];
    out_cx[(g + 8u) * 8u + 2u * t + 1u]  = cx[3];

    // 2. FPMIX carry probe across d = 0..14
    const uint32_t d = lane % 15u;
    const uint4 L = r256::next_ld_shared_u4(smem_addr(s_lut) + (d << 4));
    const float val = ((lane & 1u) ? -1.0f : 1.0f) * ldexpf(1.375f, int(d) - 5);
    const uint32_t p0 = (lane == 0u) ? 0u : __float_as_uint(val);
    int32_t ref_i;
    asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(ref_i) : "f"(__uint_as_float(p0 - L.x - 0x40800000u)));
    const int32_t got_i = r256::fpmix_carry_f2i(p0, L.y);

    // 3. ONESHOT 2-hop replay probe vs exact scalar loop
    uint32_t m0 = (1u << (lane & 31u)) | (1u << ((lane + 7u) & 31u));
    uint32_t m1 = (1u << ((lane + 13u) & 31u));
    const uint32_t ta = (1u << ((lane + 7u) & 31u));
    const uint32_t tb0 = (lane & 2u) ? (1u << (lane & 31u)) : 0u;
    const uint32_t tb1 = (lane & 4u) ? (1u << ((lane + 13u) & 31u)) : 0u;
    const uint32_t sx0 = 0x55aau * (lane + 1u);
    const uint32_t sx1 = 0xaa55u * (lane + 3u);
    const uint32_t clip0 = (1u << d) - 1u;
    const uint32_t clip1 = (1u << ((d + 3u) % 15u)) - 1u;
    uint32_t lo0 = 0x40000000u, lo1 = 0x40000000u;
    uint32_t ref0 = lo0, ref1 = lo1;
    for (unsigned k = 0u; k < 32u; ++k) {
        const uint32_t bit = 1u << k;
        if (m0 & bit) {
            const uint32_t xa = s_p8a[k], xb = s_p8b[k];
            const uint32_t p = ((xa & 15u) * (xb & 15u)) << ((xa >> 4) + (xb >> 4));
            const bool tiny = ((ta | tb0) & bit) != 0u;
            const bool neg = (sx0 & bit) != 0u;
            uint32_t z = p & ~clip0;
            if (!tiny) z -= p;
            if (neg) z = uint32_t(-int32_t(z));
            ref0 += z;
        }
        if (m1 & bit) {
            const uint32_t xa = s_p8a[k], xb = s_p8b[32u + k];
            const uint32_t p = ((xa & 15u) * (xb & 15u)) << ((xa >> 4) + (xb >> 4));
            const bool tiny = ((ta | tb1) & bit) != 0u;
            const bool neg = (sx1 & bit) != 0u;
            uint32_t z = p & ~clip1;
            if (!tiny) z -= p;
            if (neg) z = uint32_t(-int32_t(z));
            ref1 += z;
        }
    }
    r256::d14_onehot_oneshot<32u>(
        smem_addr(s_p8a), smem_addr(s_p8b), ta, tb0, tb1, sx0, sx1,
        clip0, clip1, m0, m1, lo0, lo1);

    out_ok[lane] = (got_i == ref_i && lo0 == ref0 && lo1 == ref1 && m0 == 0u && m1 == 0u) ? 1 : 0;
}

} // namespace v122

namespace {

void next_check_gpu() {
    Buffer<int32_t> dc12(128), dcx(128), dok(32);
    v122::next_ptx_probe<<<1, 32>>>(dc12.p, dcx.p, dok.p);
    ck(cudaGetLastError());
    std::vector<int32_t> hc12(128), hcx(128), hok(32);
    ck(cudaMemcpy(hc12.data(), dc12.p, 128 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(hcx.data(),  dcx.p,  128 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(hok.data(),  dok.p,  32  * sizeof(int32_t), cudaMemcpyDeviceToHost));

    auto val_a = [](unsigned rr, unsigned kk, unsigned mod) -> int {
        const unsigned h = (rr * 13u + kk * 7u + mod * 3u) % 11u;
        return (h == 0u) ? 7 : ((h == 1u) ? 6 : 0);
    };
    auto val_b = [](unsigned cc, unsigned kk, unsigned mod) -> int {
        const unsigned h = (cc * 17u + kk * 5u + mod * 5u) % 9u;
        return (h == 0u) ? 7 : ((h == 1u) ? 6 : 0);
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
            require(hc12[r * 8u + c] == ref12, "NEXT GPU merged LDSM.x4/x2 m16n8k32.u4 mismatch");
            require(hcx[r * 8u + c]  == refx,  "NEXT GPU merged LDSM.x4/x2 m16n8k64.u4 mismatch");
        }
    }
    for (int i = 0; i < 32; ++i) require(hok[i] == 1, "NEXT GPU FPMIX / ONESHOT probe mismatch");
    std::puts("[NEXT_GPU] PASS merged LDSM.x4/x2 {6,7} U4 K32/K64 + FPMIX SMEM LUT + ONESHOT 2-hop probe");
}

} // namespace
