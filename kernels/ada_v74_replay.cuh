// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v74_valuation.h"

// Compare two four-plane words directly with the per-output threshold; no
// five-plane result of A+B is materialized. Two-output actual arithmetic still
// uses the exact signed V73 tagged residue and ordered V71 radix15 carry.
template<bool CS> HD inline uint32_t v74_sparse_mask(const ExpPlanes& ap,const ExpPlanes& bp,unsigned threshold){
    uint32_t lt;
    if constexpr(CS){
        const unsigned n=32u-threshold;
        const uint32_t packed=v72_spread5(n);
        const uint32_t z0=v72_flag_byte<0>(packed),z1=v72_flag_byte<1>(packed);
        const uint32_t z2=v72_flag_byte<2>(packed),z3=v72_flag_byte<3>(packed);
        const uint32_t z4=v72_flag_high(n);
        const uint32_t c0=maj32(ap.b[0],bp.b[0],z0), c1=maj32(ap.b[1],bp.b[1],z1);
        const uint32_t c2=maj32(ap.b[2],bp.b[2],z2), c3=maj32(ap.b[3],bp.b[3],z3);
        const uint32_t s1=xor32(ap.b[1],bp.b[1],z1), s2=xor32(ap.b[2],bp.b[2],z2);
        const uint32_t s3=xor32(ap.b[3],bp.b[3],z3);
        // No second carry from bit0: the carry-save row starts at bit1.
        const uint32_t c=(c0&s1);
        lt=~maj32(z4,c3,maj32(s3,c2,maj32(s2,c1,c)));
    }else{
        uint32_t pp[5],cb=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
        for(int j=0;j<4;++j){const uint32_t x=ap.b[j],y=bp.b[j];pp[j]=xor32(x,y,cb);cb=maj32(x,y,cb);}
        pp[4]=cb;
        const uint32_t w=v72_spread5(threshold);
        lt=v72_flag_byte<0>(w)&~pp[0];
        lt=maj32(lt,~pp[1],v72_flag_byte<1>(w));
        lt=maj32(lt,~pp[2],v72_flag_byte<2>(w));
        lt=maj32(lt,~pp[3],v72_flag_byte<3>(w));
        lt=maj32(lt,~pp[4],v72_flag_high(threshold));
    }
    return lt&v73_nonzero(ap)&v73_nonzero(bp);
}
template<bool CS=true> HD inline uint32_t v74_replay(const uint16_t* a,const uint16_t* b,unsigned ai,unsigned bi,
 const ExpPlanes& ap,const ExpPlanes& bp,unsigned mx,uint32_t prev,int32_t low,int32_t high) {
    if(!mx)return prev;
    const V71Term ct=v71_normal_or_zero(prev);
    const int p=int(mx)-14;
    const int h=p>=ct.exp?p:ct.exp;
    const int sh=h-7;
    int32_t res=0;
    if(sh>0){
        uint32_t mask=v74_sparse_mask<CS>(ap,bp,unsigned(h-5));
        const uint32_t lmask=(1u<<sh)-1u;
        while(mask){
            const unsigned i=unsigned(first32(mask));mask&=mask-1;
            res+=v73::residue(a[i^ai],b[i^bi],lmask);
        }
    }
    const uint32_t cmag=v71_aligned_magnitude(ct,h);
    return v71_finish_split<15>(low,high,res,h,cmag,ct.neg);
}
#if defined(__CUDACC__)
// Same four little-endian 32-bit planes/row and same tile/window stride as
// V73, but different type identity. No consumer in V74 uses the legacy NZ
// region, so omit that fifth pass, store and wave reduction entirely.
__global__ void xplane74_pack(const uint8_t* raw,uint32_t* out,int rows,int windows) {
    const int lane=threadIdx.x&31,part=lane&7;
    const int chunk=(blockIdx.x*blockDim.x+threadIdx.x)>>3;
    if(chunk>=rows*windows)return;
    const int s=chunk%windows,row=chunk/windows;
    const uint32_t value=v74::packed_valuation(factor_load4(raw+size_t(chunk)*32+4*part));
#pragma unroll
    for(int p=0;p<4;++p){
        uint32_t bits=v74::local_plane(value,unsigned(p),unsigned(part));
        bits|=__shfl_xor_sync(0xffffffffu,bits,4,8);
        bits|=__shfl_xor_sync(0xffffffffu,bits,2,8);
        bits|=__shfl_xor_sync(0xffffffffu,bits,1,8);
        if(!part)out[v68_record_word(row/64,windows,s,row%64,p)]=bits;
    }
}
#endif
