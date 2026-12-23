// SPDX-License-Identifier: ISC
// V102: attacks the measured CTRL_319 bottleneck (S3_a2_tri 54.5% + S0_StageBAR1 19.2%).
//  - V102_SELF319: self-contained re-statement of the CTRL_319 K32 body on the original
//    11,264 B/side tri_pack panels (control for compiler/re-statement effects).
//  - V102_END:  SELF319 + single-I2FP.RZ fast_tri_end (exact; replaces 2xI2FP+FFMA.RZ+IMAD.WIDE).
//  - V102_AHEAD: V102_END + 1-strip PackedTops AHEAD HMMA lookahead on 11,264 B/side panels.
//  - V102_SLIM: 9,216 B/side tagless panels (V+U, W+E5M2, S1), 18,688 B SMEM, 4x E5M2 QMMA
//    with 1-strip lookahead, replay from V+U in SMEM, cold raw-FP8 tiny path, fast end.
//  - XRAY template arms: 4 S3 sub-stage clock breakdown (anchor+F2I, B5+peel, replay, end).
#pragma once
#include <cstdint>
#include "ada_v100_kernels.cuh"

namespace v102 {

constexpr size_t STRIDE_319 = 11264u;  // original tri_pack layout
constexpr size_t STRIDE = 9216u;       // V+U(4096) + W+E5M2(4096) + S1(1024)

enum Arm : int {
    ARM_319 = 0,      // real CTRL_319 (registered ADA_V79_FN)
    ARM_SELF319 = 1,  // self-contained 319 body
    ARM_END = 2,      // + fast_tri_end
    ARM_AHEAD = 3,    // + 1-strip PackedTops AHEAD HMMA lookahead
    ARM_SLIM = 4      // tagless 9,216 B/side E5M2
};

#if defined(__CUDACC__) && defined(ADA_V102_DEFINE_KERNELS)

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst_smem, const uint8_t* src_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

__device__ __forceinline__ BFrag bsingle(uint32_t addr) {
    BFrag b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.v[0]), "=r"(b.v[1]) : "r"(addr) : "memory");
    return b;
}

__device__ __forceinline__ void hmma_bf16(const AFrag& a, const BFrag& b, float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}

__device__ __forceinline__ void e5m2_qmma(const AFrag& a, const BFrag& b, float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}

__device__ __forceinline__ uint32_t xclock() {
    uint32_t c;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(c) :: "memory");
    return c;
}

// -------------------------------------------------------------------------
// B5 classifier: verbatim CTRL_319 branchy form, and the branch-free form.
// Exhaustively equal over all 8 magnitude bands x 64 plane-bit patterns.
// -------------------------------------------------------------------------
__device__ __forceinline__ void pending_pair_ctrl(
    const ExpPlanes& a, const ExpPlanes& b0, const ExpPlanes& b1,
    uint32_t pair, uint32_t& mask0, uint32_t& mask1) {
    asm volatile(
        "{\n\t"
        ".reg .b32 mag, cut, m0, m1;\n\t"
        ".reg .pred c0,c1,d0,d1,e0,e1;\n\t"
        "abs.f16x2 mag,%2;\n\t"
        "mov.b32 cut,0x47004700; setp.ge.f16x2 d0|d1,mag,cut;\n\t"
        "and.b32 m0,%4,%7;\n\t"
        "and.b32 m1,%4,%10;\n\t"
        "@d0 bra V102D0;\n\t"
        "lop3.b32 m0,%5,%8,m0,0x80;\n\t"
        "V102D0: @d1 bra V102D1;\n\t"
        "lop3.b32 m1,%5,%11,m1,0x80;\n\t"
        "V102D1: \n\t"
        "mov.b32 cut,0x46004600; setp.ge.f16x2 c0|c1,mag,cut;\n\t"
        "@!c0 mov.b32 m0,0;\n\t"
        "@!c1 mov.b32 m1,0;\n\t"
        "mov.b32 cut,0x48804880; setp.ge.f16x2 e0|e1,mag,cut;\n\t"
        "@e0 bra V102H0;\n\t"
        "lop3.b32 m0,%3,%6,m0,0xe8;\n\t"
        "bra V102N0;\n\t"
        "V102H0: lop3.b32 m0,%3,%6,m0,0xfe;\n\t"
        "V102N0: @e1 bra V102H1;\n\t"
        "lop3.b32 m1,%3,%9,m1,0xe8;\n\t"
        "bra V102N1;\n\t"
        "V102H1: lop3.b32 m1,%3,%9,m1,0xfe;\n\t"
        "V102N1: \n\t"
        "mov.b32 %0,m0;\n\t"
        "mov.b32 %1,m1;\n\t"
        "}"
        : "=r"(mask0), "=r"(mask1)
        : "r"(pair),
          "r"(a.b[0]), "r"(a.b[1]), "r"(a.b[2]),
          "r"(b0.b[0]), "r"(b0.b[1]), "r"(b0.b[2]),
          "r"(b1.b[0]), "r"(b1.b[1]), "r"(b1.b[2]));
}

__device__ __forceinline__ uint32_t s1_peel(
    uint32_t m, uint32_t tiny, uint32_t sa, uint32_t sb, uint32_t clip, int32_t& low) {
    uint32_t out, neg;
    asm("{ .reg .u32 t,s,n;\n\t"
        "sub.u32 t,0,%2;\n\t"
        "lop3.b32 s,t,%4,%5,0x60;\n\t"
        "and.b32 n,s,%2;\n\t"
        "lop3.b32 %0,%3,t,%2,0xf2;\n\t"
        "mov.b32 %1,n; }"
        : "=r"(out), "=r"(neg) : "r"(m), "r"(tiny), "r"(sa), "r"(sb));
    if (neg != 0u) low += int32_t(clip);
    return out;
}

// Verbatim CTRL_319 a2_tri_end.
__device__ __forceinline__ uint32_t tri_end_ctrl(int32_t low, int32_t high, int32_t neg_j, uint32_t clip) {
    int32_t nrc;
    asm volatile("mad.lo.s32 %0,%1,-256,-256;" : "=r"(nrc) : "r"(int32_t(clip)));
    const long long q = 3932160ll * high + 256ll * low + (long long)neg_j * nrc;
    const int32_t u = int32_t(q >> 32);
    const uint32_t v = uint32_t(q) & uint32_t(nrc);
    return __float_as_uint(__fmaf_rz(__uint2float_rn(v), 0x1p-32f, __int2float_rn(u)));
}

// Exact single-I2FP replacement. With d=e&31 in 0..22 (clip=2^d-1) the original value is
// RZ_fp32(((15360*high+low)>>d) - neg_j) * 2^(d-24). Because |res|<=3.84e9<2^32,
// res_hi is guaranteed to be 0 or 0xffffffff, so res_hi IS neg_mask directly.
__device__ __forceinline__ uint32_t fast_tri_end(int32_t low, int32_t high, int32_t neg_j, uint32_t d) {
    uint32_t out;
    asm volatile(
        "{\n\t"
        ".reg .s64 qraw;\n\t"
        ".reg .s32 shi, qhi, rhi, njhi;\n\t"
        ".reg .u32 lo, qlo, rlo, mag, f, sc;\n\t"
        ".reg .f32 ff;\n\t"
        ".reg .pred nz;\n\t"
        "cvt.s64.s32 qraw, %1;\n\t"
        "mad.wide.s32 qraw, %2, 15360, qraw;\n\t"
        "mov.b64 {lo, shi}, qraw;\n\t"
        "shf.r.wrap.b32 qlo, lo, shi, %4;\n\t"
        "shr.s32 qhi, shi, %4;\n\t"
        "shr.s32 njhi, %3, 31;\n\t"
        "sub.cc.u32 rlo, qlo, %3;\n\t"
        "subc.s32 rhi, qhi, njhi;\n\t"
        "xor.b32 mag, rlo, rhi;\n\t"
        "sub.u32 mag, mag, rhi;\n\t"
        "cvt.rz.f32.u32 ff, mag;\n\t"
        "mov.b32 f, ff;\n\t"
        "sub.u32 sc, %4, 24;\n\t"
        "shl.b32 sc, sc, 23;\n\t"
        "add.u32 f, f, sc;\n\t"
        "lop3.b32 f, f, rhi, 0x80000000, 0xf8;\n\t"
        "setp.ne.u32 nz, mag, 0;\n\t"
        "selp.b32 %0, f, 0, nz;\n\t"
        "}"
        : "=r"(out)
        : "r"(low), "r"(high), "r"(neg_j), "r"(d)
        : "memory");
    return out;
}

// -------------------------------------------------------------------------
// CTRL_319 a2_tri (tag replay) with optional fast end / packed tops AHEAD.
// xc[0]=S3a anchor+clip+F2I, xc[1]=S3b B5+peel, xc[2]=S3c replay, xc[3]=S3d end, xc[5]=iters
// -------------------------------------------------------------------------
template<bool FAST_END, bool PACKED_TOPS, bool XRAY>
__device__ __forceinline__ void a2_tri_319(
    bool raw, bool early_hi, uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t x0, uint32_t x1, uint32_t& p0, uint32_t& p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1, uint32_t (&xc)[6]) {
    if constexpr (FAST_END && !XRAY) __syncwarp();
    uint32_t ck0 = 0; (void)ck0;
    if constexpr (XRAY) ck0 = xclock();
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    uint32_t e0, e1;
    if (raw || PACKED_TOPS) {
        uint32_t tops, mx;
        if constexpr (PACKED_TOPS) tops = x0;
        else asm("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(tops) : "r"(x0), "r"(x1));
        const uint32_t cut = (tops >> 3) + 0x40004000u;
        asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx) : "r"(pair), "r"(cut));
        if (early_hi) {
            asm volatile("shf.r.clamp.b32 %0,%1,%2,7;" : "=r"(e0) : "r"(mx), "r"(uint32_t(hi0)));
            asm volatile("shf.r.clamp.b32 %0,%1,%2,23;" : "=r"(e1) : "r"(mx), "r"(uint32_t(hi1)));
        } else {
            e0 = mx >> 7;
            e1 = mx >> 23;
        }
    } else {
        e0 = __float_as_uint(fmaxf(fabsf(__uint_as_float(p0)), __uint_as_float(x0))) >> 23;
        e1 = __float_as_uint(fmaxf(fabsf(__uint_as_float(p1)), __uint_as_float(x1))) >> 23;
    }
    uint32_t clip0, clip1, d01 = 0;
    int32_t pre0, pre1;
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - ((e0 + 104u) << 23))));
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - ((e1 + 104u) << 23))));
    if constexpr (FAST_END) d01 = (e0 & 31u) | ((e1 & 31u) << 8);
    uint32_t ck1 = 0; (void)ck1;
    if constexpr (XRAY) { ck1 = xclock(); xc[0] += ck1 - ck0; }

    uint32_t m0, m1;
    pending_pair_ctrl(ap, bp0, bp1, pair, m0, m1);
    const uint32_t ta = ap.b[2] & ~ap.b[1];
    m0 = s1_peel(m0, ta | (bp0.b[2] & ~bp0.b[1]), ap.b[3], bp0.b[3], clip0, lo0);
    m1 = s1_peel(m1, ta | (bp1.b[2] & ~bp1.b[1]), ap.b[3], bp1.b[3], clip1, lo1);
    uint32_t ck2 = 0; (void)ck2;
    if constexpr (XRAY) { ck2 = xclock(); xc[1] += ck2 - ck1; }

    while (m0 | m1) {
        if constexpr (XRAY) ++xc[5];
        asm volatile(
            "{\n\t"
            ".reg .pred choose,neg,tiny;\n\t"
            ".reg .u32 clip,idx,aptr,bptr,at,bt,sh,z,clear,aa,bb,p;\n\t"
            "setp.gt.u32 choose,%1,%0;\n\t"
            "selp.b32 clip,%7,%6,choose;\n\t"
            "bfind.u32 idx,%8;\n\t"
            "bmsk.clamp.b32 clear,0,idx;\n\t"
            "mad.lo.u32 aptr,idx,2,%4;\n\t"
            "mad.lo.u32 bptr,idx,2,%5;\n\t"
            "@choose add.u32 bptr,bptr,1040;\n\t"
            "add.u32 aptr,aptr,%9;ld.shared.u16 at,[aptr];\n\t"
            "add.u32 bptr,bptr,%10;ld.shared.u16 bt,[bptr];\n\t"
            "@choose and.b32 %1,%1,clear;\n\t"
            "@!choose and.b32 %0,%0,clear;\n\t"
            "add.u32 sh,at,bt;\n\t"
            "add.u32 sh,sh,-1024;\n\t"
            "shr.u32 sh,sh,10;\n\t"
            "setp.eq.s32 neg,0,0; lop3.and.b32 _|neg,at,bt,64,0x28,neg;\n\t"
            "and.b32 aa,at,63;\n\t"
            "and.b32 bb,bt,63;\n\t"
            "mul.lo.s32 p,aa,bb;\n\t"
            "setp.eq.s32 tiny,0,0; lop3.and.b32 _|tiny,at,bt,128,0xa8,tiny;\n\t"
            "shl.b32 p,p,sh;\n\t"
            "lop3.b32 z,p,clip,0,0x30;\n\t"
            "@!tiny sub.u32 z,z,p;\n\t"
            "@neg neg.s32 z,z;\n\t"
            "@choose add.u32 %3,%3,z;\n\t"
            "@!choose add.u32 %2,%2,z;\n\t"
            "}"
            : "+r"(m0), "+r"(m1), "+r"(lo0), "+r"(lo1)
            : "r"(da), "r"(db), "r"(clip0), "r"(clip1), "r"(m0 | m1), "r"(oa), "r"(ob)
            : "memory");
    }
    uint32_t ck3 = 0; (void)ck3;
    if constexpr (XRAY) { ck3 = xclock(); xc[2] += ck3 - ck2; }
    if constexpr (FAST_END) {
        p0 = fast_tri_end(lo0, hi0, pre0, d01 & 31u);
        p1 = fast_tri_end(lo1, hi1, pre1, d01 >> 8);
        if constexpr (!XRAY) __syncwarp();
    } else {
        p0 = tri_end_ctrl(lo0, hi0, pre0, clip0);
        p1 = tri_end_ctrl(lo1, hi1, pre1, clip1);
    }
    if constexpr (XRAY) {
        asm volatile("" :: "r"(p0), "r"(p1));
        xc[3] += xclock() - ck3;
    }
}

// Shared epilogue (verbatim 319 fold, BLAKE3 keyed digest, bound compare).
__device__ __forceinline__ void v102_epilogue(
    uint32_t (&prev)[4][4], unsigned t, unsigned lane,
    const uint32_t* __restrict__ key, const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count, uint32_t* __restrict__ hits, uint32_t* __restrict__ digests) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) prev[j][q] = __float_as_uint(__uint_as_float(prev[j][q]) * 0x1p6f);
    }
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            if (t == unsigned(v)) {
                lo = scan_fold21(scan_fold21(lo, prev[j][0]), prev[j][1]);
                hi = scan_fold21(scan_fold21(hi, prev[j][2]), prev[j][3]);
            }
            lo = __shfl_sync(0xffffffffu, lo, v, 4);
            hi = __shfl_sync(0xffffffffu, hi, v, 4);
        }
    }
    uint32_t words[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        words[i] = __shfl_sync(0xffffffffu, lo, 4 * i);
        words[8 + i] = __shfl_sync(0xffffffffu, hi, 4 * i);
    }
    if (lane == 0u) {
        uint32_t d[8], kk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kk[i] = key[i];
        blake3_keyed64(kk, words, d);
        uint32_t out_cta, out_tid;
        asm volatile("mov.u32 %0, %%ctaid.x; mov.u32 %1, %%tid.x;" : "=r"(out_cta), "=r"(out_tid) :: "memory");
        const auto tile = v100::folded_tile(out_cta);
        const int out_r = int(tile.row) * 4 + int(out_tid / 64u);
        const int out_c = int(tile.col) * 2 + int((out_tid / 32u) & 1u);
        const size_t id = size_t(out_r) * 320u + size_t(out_c);
        if (digests) {
#pragma unroll
            for (int i = 0; i < 8; ++i) digests[id * 8u + unsigned(i)] = d[i];
        }
        bool ok = true;
#pragma unroll
        for (int i = 7; i >= 0; --i) {
            if (d[i] > bound[i]) { ok = false; break; }
            if (d[i] < bound[i]) break;
        }
        if (ok) {
            const uint32_t x = atomicAdd(count, 1u);
            if (x < 32000u) hits[x] = (uint32_t(out_r) << 16) | uint32_t(out_c);
        }
    }
}

template<bool XRAY>
__device__ __forceinline__ void v102_flush_xray(const uint32_t (&xc)[6], unsigned lane,
                                                unsigned long long* __restrict__ diag) {
    if constexpr (XRAY) {
        if (lane == 0u && diag) {
#pragma unroll
            for (int i = 0; i < 6; ++i) atomicAdd(&diag[i], static_cast<unsigned long long>(xc[i]));
            atomicAdd(&diag[6], 128ull);
        }
    }
}

// =========================================================================
// 319-body scan on the original 11,264 B/side tri_pack panels.
// Signature shared with V102_SLIM: raw_a/raw_b/fb_count unused here.
// =========================================================================
template<bool FAST_END, bool AHEAD, bool XRAY>
__global__ __launch_bounds__(256, 3) void v102_scan_319(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint8_t* __restrict__ raw_a,
    const uint8_t* __restrict__ raw_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {
    (void)raw_a; (void)raw_b; (void)fb_count;
    __shared__ __align__(128) uint8_t enc[4][130][32];  // 16,640 B
    __shared__ __align__(128) uint16_t tags[130][32];   //  8,320 B  (total 24,960 B as CTRL_319)

    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    uint32_t da0, db0, pc, pd;
    {
        const unsigned row0 = wr * 16u + g, col0 = 64u + wc * 32u + 2u * t;
        const unsigned rA = 16u * row0 + 1024u * (row0 & 3u) + smem_addr(tags);
        const unsigned rB = 16u * col0 + 1024u * (col0 & 3u) + smem_addr(tags) + 3136u;
        asm volatile("mov.u32 %0,%1;" : "=r"(da0) : "r"(rA));
        asm volatile("mov.u32 %0,%1;" : "=r"(db0) : "r"(rB));
        const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
        const auto tc = v100::folded_tile(cta);
        const unsigned tile = side ? tc.col : tc.row;
        const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
        const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);
        const unsigned line = kline + ((kline & 1024u) >> 6), xy = line + side * 4160u;
        const unsigned ww = xy + 1024u * (tx & 2u);
        const unsigned src = tile * (128u * 11264u) + kline;
        const unsigned px = src | (side << 31);
        const unsigned py = (qa << 19) | (qb << 10) | ww;
        asm volatile("mov.u32 %0,%1;" : "=r"(pc) : "r"(px));
        asm volatile("mov.u32 %0,%1;" : "=r"(pd) : "r"(py));
    }

    uint32_t prev[4][4] = {};
    uint32_t xc[6] = {};

    for (int s = 0; s < 128; ++s) {
        uint32_t ck_iter = 0; (void)ck_iter;
        if constexpr (XRAY) ck_iter = xclock();
        {
            const uint8_t* panel = (pc >> 31) ? pack_b : pack_a;
            const uint8_t* base = panel + (size_t(pc & 0x0fffffffu) + size_t(s) * 11264u);
            const unsigned ww = pd & 0x3fffu;
            const unsigned xy = ww - 64u * (pc & 32u);
            const unsigned ws = ww + 64u * (pc & 16u);
            const unsigned de = smem_addr(enc) + xy, dt = smem_addr(tags) + xy;
            const unsigned dw = smem_addr(enc) + 8320u;
            cp_async16(de, base);
            cp_async16(de + 2080u, base + 2048u);
            cp_async16(dw + ww, base + 4096u);
            cp_async16(dt, base + 6144u);
            cp_async16(dt + 2080u, base + 8192u);
            if (!(pc & 1024u)) cp_async16(dw + ws + 32u, base + 10240u);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const unsigned qa = (pd >> 19) & 0x1ff0u, qb = (pd >> 10) & 0xff0u;
        const unsigned tag_a = smem_addr(tags) + qa, tag_b = smem_addr(tags) + 4160u + qb;
        const unsigned av = smem_addr(enc) + qa, bv = smem_addr(enc) + 4160u + qb;
        const unsigned aw = smem_addr(enc) + 8320u + qa, bw = smem_addr(enc) + 12480u + qb;
        const unsigned delta = smem_addr(enc) + 8352u - smem_addr(tags);
        auto a2p = [](uint32_t addr) {
            ExpPlanes meta;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(meta.b[0]), "=r"(meta.b[1]), "=r"(meta.b[2]), "=r"(meta.b[3]) : "r"(addr) : "memory");
            meta.nz = 0;
            return meta;
        };

        AFrag aq[5];
        if constexpr (AHEAD) {
            struct AnchorTops { uint32_t pair0, pair1; };
            aq[3] = v70_a_matrix<0>(tag_a);
            if constexpr (!FAST_END) aq[4] = v70_a_matrix<32>(tag_a);
            auto pack_anchor_tops = [&](int jj) {
                float a[4] = {};
                hmma_bf16(aq[3], bsingle(tag_b + 128u * unsigned(jj)), a);
                if constexpr (FAST_END) {
                    hmma_bf16(v70_a_matrix<32>(tag_a), bsingle(tag_b + 128u * unsigned(jj) + 32u), a);
                } else {
                    hmma_bf16(aq[4], bsingle(tag_b + 128u * unsigned(jj) + 32u), a);
                }
                AnchorTops out;
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;"
                    : "=r"(out.pair0) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;"
                    : "=r"(out.pair1) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
                return out;
            };
            AnchorTops cur = pack_anchor_tops(0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int vv[4] = {}, uu[4] = {}, mm[4] = {};
                if (j == 0) aq[0] = v70_a_matrix<0>(av);
                adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j)), vv);
                if (j == 0) aq[1] = v70_a_matrix<32>(av);
                adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j)), uu);
#pragma unroll
                for (int i = 0; i < 4; ++i) mm[i] = vv[i];
                if (j == 0) aq[2] = v70_a_matrix<0>(aw);
                adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j)), mm);
#pragma unroll
                for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));

                const ExpPlanes bp0 = a2p(db0 + unsigned(j) * 128u + delta);
                const ExpPlanes bp1 = a2p(db0 + unsigned(j) * 128u + 1040u + delta);
                a2_tri_319<FAST_END, true, XRAY>(true, false, da0, db0, 0u, unsigned(j) * 128u,
                    a2p(da0 + delta), bp0, bp1, cur.pair0, 0u,
                    prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1], xc);
                AnchorTops nxt{};
                if (j < 3) nxt = pack_anchor_tops(j + 1);
                a2_tri_319<FAST_END, true, XRAY>(true, j == 0, da0, db0, 128u, unsigned(j) * 128u,
                    a2p(da0 + 128u + delta), bp0, bp1, cur.pair1, 0u,
                    prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3], xc);
                if (j < 3) cur = nxt;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float anchors[4] = {};
                int vv[4] = {}, uu[4] = {}, mm[4] = {};
                if (j == 0) aq[3] = v70_a_matrix<0>(tag_a);
                hmma_bf16(aq[3], bsingle(tag_b + 128u * unsigned(j)), anchors);
                if constexpr (FAST_END) {
                    hmma_bf16(v70_a_matrix<32>(tag_a), bsingle(tag_b + 128u * unsigned(j) + 32u), anchors);
                } else {
                    if (j == 0) aq[4] = v70_a_matrix<32>(tag_a);
                    hmma_bf16(aq[4], bsingle(tag_b + 128u * unsigned(j) + 32u), anchors);
                }

                if (j == 0) aq[0] = v70_a_matrix<0>(av);
                adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j)), vv);
                if (j == 0) aq[1] = v70_a_matrix<32>(av);
                adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j)), uu);
#pragma unroll
                for (int i = 0; i < 4; ++i) mm[i] = vv[i];
                if (j == 0) aq[2] = v70_a_matrix<0>(aw);
                adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j)), mm);
#pragma unroll
                for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));

                const ExpPlanes bp0 = a2p(db0 + unsigned(j) * 128u + delta);
                const ExpPlanes bp1 = a2p(db0 + unsigned(j) * 128u + 1040u + delta);
#pragma unroll
                for (int q = 0; q < 4; q += 2) {
                    const bool use_xh = (j == 3 || q == 2);
                    const uint32_t x0 = use_xh ? __float_as_uint(anchors[q]) : (__float_as_uint(anchors[q]) >> 3) | (1u << 30);
                    const uint32_t x1 = use_xh ? __float_as_uint(anchors[q + 1]) : (__float_as_uint(anchors[q + 1]) >> 3) | (1u << 30);
                    a2_tri_319<FAST_END, false, XRAY>(use_xh, j == 0 && q == 2, da0, db0, unsigned(q) * 64u, unsigned(j) * 128u,
                        a2p(da0 + unsigned(q) * 64u + delta), bp0, bp1, x0, x1,
                        prev[j][q], prev[j][q + 1], 64 * vv[q], mm[q], 64 * vv[q + 1], mm[q + 1], xc);
                }
            }
        }
        __syncthreads();
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }
    v102_flush_xray<XRAY>(xc, lane, diag);
    v102_epilogue(prev, t, lane, key, bound, count, hits, digests);
}

// =========================================================================
// V102_SLIM packer: 9,216 B/side/K32 = V+U(4096) | W+E5M2(4096) | S1(1024)
// =========================================================================
template<int ROWS>
__global__ void __maxnreg__(36) v102_pack(const uint8_t* __restrict__ raw, uint8_t* __restrict__ packed) {
    static_assert(ROWS == 1600 || ROWS == 10240);
    constexpr bool IS_A = (ROWS == 1600);
    constexpr unsigned stride = 9216u, w_e5 = 4096u, s1_off = 8192u;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunk = tid >> 3, part = tid & 7u;
    if (chunk >= unsigned(ROWS) * 128u) return;
    const unsigned local = (chunk >> 7) & 63u;
    uint8_t* line = packed + (size_t(chunk >> 13) * 128u + (chunk & 127u)) * stride;
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(raw) + tid);
    uint32_t vals[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t x = uint8_t(word >> (8 * i));
        int8_t v, u, w;
        v100::encode_r240(x, IS_A, v, u, w);
        const uint8_t e5 = v100::encode_e5m2_anchor(x, IS_A);
        vals[0] |= uint32_t(uint8_t(v)) << (8 * i);
        vals[1] |= uint32_t(uint8_t(u)) << (8 * i);
        vals[2] |= uint32_t(uint8_t(w)) << (8 * i);
        vals[3] |= uint32_t(e5) << (8 * i);
    }
    const unsigned start = 4u * part;
    const unsigned tr = (local >> 2) | ((local & 3u) << 4);
    *reinterpret_cast<uint32_t*>(line + 64u * tr + start) = vals[0];
    *reinterpret_cast<uint32_t*>(line + 64u * tr + 32u + start) = vals[1];
    *reinterpret_cast<uint32_t*>(line + w_e5 + 64u * tr + start) = vals[2];
    *reinterpret_cast<uint32_t*>(line + w_e5 + 64u * tr + 32u + start) = vals[3];

    const uint32_t v = v74::packed_valuation(word);
    uint32_t planes[4];
#pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        uint32_t bits = v74::local_plane(v, p, part);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 4, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 2, 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 1, 8);
        planes[p] = bits;
    }
    uint32_t signs = v74::local_plane(word, 7u, part);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 4, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 2, 8);
    signs |= __shfl_xor_sync(0xffffffffu, signs, 1, 8);
    if (!part) {
        const uint32_t a = planes[0], b = planes[1], c = planes[2], d = planes[3];
        const uint32_t tiny = (a | b) & ~(c | d);
        const uint32_t cross = (c ^ d) & ((c | a) ^ b);
        const uint32_t N = (c & ~d) | (d & ~(a | b | c));
        const uint32_t Dp = (c | d) & ~(a & b & c & d);
        const uint32_t Y = tiny | cross;
        *reinterpret_cast<uint4*>(line + s1_off + 16u * local) = make_uint4(N, Dp, Y, signs);
    }
}

// Exact anchor fallback from V+U in SMEM (fires ~7.6e-9 of Pearl cells).
// Equal to the tag form d=max(0,(at>>10)+(bt>>10)-15) over all 64,516 finite pairs:
// for nonzero y=v+240u, (tag>>10) = max(floor(log2|y|)-2, 0); tiny/zero have y=0.
template<bool COUNT_FB>
__device__ __forceinline__ uint32_t slim_fallback_e(uint32_t a_ptr, uint32_t b_ptr, uint32_t p_u32, uint32_t* fb_count) {
    if constexpr (COUNT_FB) {
        if (fb_count) atomicAdd(fb_count, 1u);
    }
    const uint32_t ap = p_u32 & 0x7fffffffu;
    int best_d = ap ? (int(ap >> 23) - 128) : 0;
    if (best_d < 0) best_d = 0;
#pragma unroll 1
    for (unsigned k = 0u; k < 32u; ++k) {
        int32_t va, ua, vb, ub;
        asm volatile("ld.shared.s8 %0, [%1];" : "=r"(va) : "r"(a_ptr + k) : "memory");
        asm volatile("ld.shared.s8 %0, [%1];" : "=r"(ua) : "r"(a_ptr + 32u + k) : "memory");
        asm volatile("ld.shared.s8 %0, [%1];" : "=r"(vb) : "r"(b_ptr + k) : "memory");
        asm volatile("ld.shared.s8 %0, [%1];" : "=r"(ub) : "r"(b_ptr + 32u + k) : "memory");
        const int32_t ya = va + 240 * ua, yb = vb + 240 * ub;
        if (ya && yb) {
            const uint32_t aya = uint32_t(ya < 0 ? -ya : ya);
            const uint32_t ayb = uint32_t(yb < 0 ? -yb : yb);
            const int la = 31 - __clz(aya), lb = 31 - __clz(ayb);
            const int da_s = la > 2 ? (la - 2) : 0;
            const int db_s = lb > 2 ? (lb - 2) : 0;
            const int d = da_s + db_s - 15;
            if (d > best_d) best_d = d;
        }
    }
    return uint32_t(128 + best_d);
}

__device__ __forceinline__ uint32_t e4m3_mag_dev(uint32_t x) {
    const uint32_t e = (x >> 3) & 15u;
    const uint32_t m = (x & 7u) + (e ? 8u : 0u);
    return m << (e ? (e - 1u) : 0u);
}

// Cold tiny replay term (either operand tiny): reload both raw FP8 bytes.
// Original: p=(aa*bb)<<sh = magA*magB (mod 2^32), z=p&~clip, negated if signs differ.
__device__ __forceinline__ uint32_t slim_tiny_z_raw(
    const uint8_t* __restrict__ raw_a, const uint8_t* __restrict__ raw_b,
    unsigned s, unsigned oa, unsigned ob, unsigned choose, unsigned idx, uint32_t clip) {
    uint32_t cta, tid;
    asm volatile("mov.u32 %0, %%ctaid.x; mov.u32 %1, %%tid.x;" : "=r"(cta), "=r"(tid) :: "memory");
    const auto tile = v100::folded_tile(cta);
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned row = tile.row * 64u + (warp >> 1) * 16u + (lane >> 2) + (oa >> 4);
    const unsigned col = tile.col * 64u + (warp & 1u) * 32u + 2u * (lane & 3u) + (ob >> 4) + choose;
    const unsigned k = s * 32u + idx;
    const uint32_t xa = __ldg(raw_a + size_t(row) * 4096u + k);
    const uint32_t xb = __ldg(raw_b + size_t(col) * 4096u + k);
    const uint32_t p = e4m3_mag_dev(xa) * e4m3_mag_dev(xb);
    uint32_t z = p & ~clip;
    if ((xa ^ xb) & 128u) z = 0u - z;
    return z;
}

// =========================================================================
// V102_SLIM a2_tri: E5M2 packed-tops anchor, vote gated fallback, predicated
// B5+peel, tagless V+U replay with cold tiny raw path, fast single-I2F end.
// =========================================================================
template<bool COUNT_FB, bool XRAY>
__device__ __forceinline__ void a2_tri_slim(
    bool early_hi, uint32_t da, uint32_t db, uint32_t oa, uint32_t ob,
    const ExpPlanes& ap, const ExpPlanes& bp0, const ExpPlanes& bp1,
    uint32_t tops, uint32_t& p0, uint32_t& p1,
    int32_t lo0, int32_t hi0, int32_t lo1, int32_t hi1,
    const uint8_t* __restrict__ raw_a, const uint8_t* __restrict__ raw_b, unsigned s,
    uint32_t* fb_count, uint32_t (&xc)[6]) {
    uint32_t ck0 = 0; (void)ck0;
    if constexpr (XRAY) ck0 = xclock();
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;" : "=r"(pair) : "r"(p0), "r"(p1));
    uint32_t e0, e1, mx;
    const uint32_t cut = (tops >> 3) + 0x3b003b00u;
    asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}" : "=r"(mx) : "r"(pair), "r"(cut));
    if (early_hi) {
        asm volatile("shf.r.clamp.b32 %0,%1,%2,7;" : "=r"(e0) : "r"(mx), "r"(uint32_t(hi0)));
        asm volatile("shf.r.clamp.b32 %0,%1,%2,23;" : "=r"(e1) : "r"(mx), "r"(uint32_t(hi1)));
    } else {
        e0 = mx >> 7;
        e1 = mx >> 23;
    }
    uint32_t any_fb;
    asm("{ .reg .pred f0,f1,f; .reg .b32 th;\n\t"
        "mov.b32 th,0x42804280;\n\t"
        "setp.lt.f16x2 f0|f1,%1,th;\n\t"
        "or.pred f,f0,f1;\n\t"
        "vote.sync.any.pred f,f,0xffffffff;\n\t"
        "selp.u32 %0,1,0,f; }"
        : "=r"(any_fb) : "r"(mx));
    if (__builtin_expect(any_fb != 0u, 0)) {
#pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            const uint32_t h = c ? (mx >> 16) : (mx & 0xffffu);
            if (h < 0x4280u) {
                const uint32_t ec = slim_fallback_e<COUNT_FB>(
                    da + oa, db + ob + (c ? 1040u : 0u), c ? p1 : p0, fb_count);
                if (c) e1 = ec; else e0 = ec;
            }
        }
    }
    uint32_t clip0, clip1;
    int32_t pre0, pre1;
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0 - ((e0 + 104u) << 23))));
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1 - ((e1 + 104u) << 23))));
    const uint32_t d01 = (e0 & 31u) | ((e1 & 31u) << 8);
    uint32_t ck1 = 0; (void)ck1;
    if constexpr (XRAY) { ck1 = xclock(); xc[0] += ck1 - ck0; }

    uint32_t m0, m1;
    pending_pair_ctrl(ap, bp0, bp1, pair, m0, m1);
    const uint32_t ta = ap.b[2] & ~ap.b[1];
    const uint32_t tn0 = ta | (bp0.b[2] & ~bp0.b[1]);
    const uint32_t tn1 = ta | (bp1.b[2] & ~bp1.b[1]);
    m0 = s1_peel(m0, tn0, ap.b[3], bp0.b[3], clip0, lo0);
    m1 = s1_peel(m1, tn1, ap.b[3], bp1.b[3], clip1, lo1);
    uint32_t ck2 = 0; (void)ck2;
    if constexpr (XRAY) { ck2 = xclock(); xc[1] += ck2 - ck1; }

    while (m0 | m1) {
        if constexpr (XRAY) ++xc[5];
        const uint32_t mm = m0 | m1;
        const bool choose = m1 > m0;
        const uint32_t clip = choose ? clip1 : clip0;
        const uint32_t tn = choose ? tn1 : tn0;
        uint32_t idx, clear;
        asm("bfind.u32 %0,%1;" : "=r"(idx) : "r"(mm));
        asm("bmsk.clamp.b32 %0,0,%1;" : "=r"(clear) : "r"(idx));
        const uint32_t aptr = da + oa + idx;
        const uint32_t bptr = db + ob + (choose ? 1040u : 0u) + idx;
        if (choose) m1 &= clear; else m0 &= clear;
        uint32_t z;
        if (__builtin_expect(((tn >> idx) & 1u) != 0u, 0)) {
            z = slim_tiny_z_raw(raw_a, raw_b, s, oa, ob, choose ? 1u : 0u, idx, clip);
        } else {
            int32_t va, ua, vb, ub;
            asm volatile("ld.shared.s8 %0, [%1];" : "=r"(va) : "r"(aptr) : "memory");
            asm volatile("ld.shared.s8 %0, [%1];" : "=r"(ua) : "r"(aptr + 32u) : "memory");
            asm volatile("ld.shared.s8 %0, [%1];" : "=r"(vb) : "r"(bptr) : "memory");
            asm volatile("ld.shared.s8 %0, [%1];" : "=r"(ub) : "r"(bptr + 32u) : "memory");
            const int32_t prod = (va + 240 * ua) * (vb + 240 * ub);  // |prod| < 2^30
            const uint32_t u = (uint32_t(prod < 0 ? -prod : prod) << 6) & clip;
            z = (prod < 0) ? u : (0u - u);
        }
        if (choose) lo1 += int32_t(z); else lo0 += int32_t(z);
    }
    uint32_t ck3 = 0; (void)ck3;
    if constexpr (XRAY) { ck3 = xclock(); xc[2] += ck3 - ck2; }
    p0 = fast_tri_end(lo0, hi0, pre0, d01 & 31u);
    p1 = fast_tri_end(lo1, hi1, pre1, d01 >> 8);
    if constexpr (XRAY) {
        asm volatile("" :: "r"(p0), "r"(p1));
        xc[3] += xclock() - ck3;
    }
}

// =========================================================================
// V102_SLIM scan: 18,688 B SMEM (64 KiB L1 left at 3 CTAs/SM), 5 LDGSTS/thread,
// 4x E5M2 QMMA (1-strip lookahead) + 12x IMMA, S1 in SMEM, 0 hot-path global LDG.
// =========================================================================
template<bool COUNT_FB, bool XRAY>
__global__ __launch_bounds__(256, 3) void v102_scan_slim(
    const uint8_t* __restrict__ pack_a,
    const uint8_t* __restrict__ pack_b,
    const uint8_t* __restrict__ raw_a,
    const uint8_t* __restrict__ raw_b,
    const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ bound,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ hits,
    uint32_t* __restrict__ digests,
    uint32_t* __restrict__ fb_count,
    unsigned long long* __restrict__ diag) {
    __shared__ __align__(128) uint8_t enc[4][130][32];  // 16,640 B (0..1: V+U, 2..3: W+E5M2)
    __shared__ __align__(128) uint4 s1_smem[128];       //  2,048 B (0..63 A, 64..127 B)

    const unsigned cta = blockIdx.x;
    if (cta >= 4000u) return;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u, warp = tx >> 5;
    const unsigned wr = warp >> 1, wc = warp & 1u;
    const unsigned g = lane >> 2, t = lane & 3u;

    uint32_t da0, db0, pc, pd;
    {
        const unsigned row0 = wr * 16u + g, col0 = 64u + wc * 32u + 2u * t;
        const unsigned rA = 16u * row0 + 1024u * (row0 & 3u) + smem_addr(enc);
        const unsigned rB = 16u * col0 + 1024u * (col0 & 3u) + smem_addr(enc) + 3136u;
        asm volatile("mov.u32 %0,%1;" : "=r"(da0) : "r"(rA));
        asm volatile("mov.u32 %0,%1;" : "=r"(db0) : "r"(rB));
        const unsigned kline = (tx & 127u) * 16u, side = tx >> 7;
        const auto tc = v100::folded_tile(cta);
        const unsigned tile = side ? tc.col : tc.row;
        const unsigned qa = 16u * ((tx >> 6) * 16u + v70::a_row(int(lane))) + 1024u * (lane & 3u) + 16u * v70::a_half(int(lane));
        const unsigned qb = 16u * (wc * 32u + (lane & 7u)) + 1024u * (lane & 3u) + 16u * ((lane >> 3) & 1u);
        const unsigned line = kline + ((kline & 1024u) >> 6);
        const unsigned xy = line + side * 4160u;
        // 128*9216 = 1,179,648 (multiple of 2048); max tile 159 => 187.6M < 2^31.
        const unsigned src = tile * (128u * 9216u) + kline;
        const unsigned px = src | (side << 31);
        const unsigned py = (qa << 19) | (qb << 10) | xy;
        asm volatile("mov.u32 %0,%1;" : "=r"(pc) : "r"(px));
        asm volatile("mov.u32 %0,%1;" : "=r"(pd) : "r"(py));
    }

    uint32_t prev[4][4] = {};
    uint32_t xc[6] = {};

    for (int s = 0; s < 128; ++s) {
        uint32_t ck_iter = 0; (void)ck_iter;
        if constexpr (XRAY) ck_iter = xclock();
        {
            const uint8_t* panel = (pc >> 31) ? pack_b : pack_a;
            const uint8_t* base = panel + (size_t(pc & 0x7fffffffu) + size_t(s) * 9216u);
            const unsigned de = smem_addr(enc) + (pd & 0x1fffu);
            cp_async16(de, base);
            cp_async16(de + 2080u, base + 2048u);
            cp_async16(de + 8320u, base + 4096u);
            cp_async16(de + 10400u, base + 6144u);
            if (!(pc & 1024u)) {
                cp_async16(smem_addr(s1_smem) + ((pc >> 31) << 10) + (pc & 1023u), base + 8192u);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const unsigned qa = (pd >> 19) & 0x1ff0u, qb = (pd >> 10) & 0xff0u;
        const unsigned av = smem_addr(enc) + qa, bv = smem_addr(enc) + 4160u + qb;
        const unsigned aw = smem_addr(enc) + 8320u + qa, bw = smem_addr(enc) + 12480u + qb;

        uint32_t cur_tid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(cur_tid) :: "memory");
        const unsigned cur_lane = cur_tid & 31u, cur_warp = cur_tid >> 5;
        const unsigned s1_r0 = (cur_warp >> 1) * 16u + (cur_lane >> 2);
        const unsigned s1_c0 = 64u + (cur_warp & 1u) * 32u + 2u * (cur_lane & 3u);
        auto load_s1 = [&](unsigned idx) {
            ExpPlanes meta;
            const uint4 v = s1_smem[idx];
            meta.b[0] = v.x; meta.b[1] = v.y; meta.b[2] = v.z; meta.b[3] = v.w;
            meta.nz = 0;
            return meta;
        };

        // aq[0]=V, aq[1]=U, aq[2]=W, aq[3]=E5M2 (4 A fragments across j=0..3).
        AFrag aq[4];
        struct AnchorTops { uint32_t pair0, pair1; };
        AnchorTops cur{};
        aq[3] = v70_a_matrix<32>(aw);
        {
            float a[4] = {};
            e5m2_qmma(aq[3], bsingle(bw + 32u), a);
            asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(cur.pair0) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
            asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(cur.pair1) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int vv[4] = {}, uu[4] = {}, mm[4] = {};
            if (j == 0) aq[0] = v70_a_matrix<0>(av);
            adj_mma8(aq[0], bsingle(bv + 128u * unsigned(j)), vv);
            if (j == 0) aq[1] = v70_a_matrix<32>(av);
            adj_mma8(aq[1], bsingle(bv + 32u + 128u * unsigned(j)), uu);
#pragma unroll
            for (int i = 0; i < 4; ++i) mm[i] = vv[i];
            if (j == 0) aq[2] = v70_a_matrix<0>(aw);
            adj_mma8(aq[2], bsingle(bw + 128u * unsigned(j)), mm);
#pragma unroll
            for (int i = 0; i < 4; ++i) asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));

            const ExpPlanes bp0 = load_s1(s1_c0 + unsigned(j) * 8u);
            const ExpPlanes bp1 = load_s1(s1_c0 + unsigned(j) * 8u + 1u);
            a2_tri_slim<COUNT_FB, XRAY>(false, da0, db0, 0u, unsigned(j) * 128u,
                load_s1(s1_r0), bp0, bp1, cur.pair0,
                prev[j][0], prev[j][1], 64 * vv[0], mm[0], 64 * vv[1], mm[1],
                raw_a, raw_b, unsigned(s), fb_count, xc);
            AnchorTops nxt{};
            if (j < 3) {
                float a[4] = {};
                e5m2_qmma(aq[3], bsingle(bw + 32u + 128u * unsigned(j + 1)), a);
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(nxt.pair0) : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])));
                asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(nxt.pair1) : "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])));
            }
            a2_tri_slim<COUNT_FB, XRAY>(j == 0, da0, db0, 128u, unsigned(j) * 128u,
                load_s1(s1_r0 + 8u), bp0, bp1, cur.pair1,
                prev[j][2], prev[j][3], 64 * vv[2], mm[2], 64 * vv[3], mm[3],
                raw_a, raw_b, unsigned(s), fb_count, xc);
            if (j < 3) cur = nxt;
        }
        __syncthreads();
        if constexpr (XRAY) xc[4] += xclock() - ck_iter;
    }
    v102_flush_xray<XRAY>(xc, lane, diag);
    v102_epilogue(prev, t, lane, key, bound, count, hits, digests);
}

#endif // __CUDACC__ && ADA_V102_DEFINE_KERNELS
} // namespace v102
