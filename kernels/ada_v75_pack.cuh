// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v75_pack.h"
#if defined(__CUDACC__)
// Written exactly once for a fresh A: canonical signed Toom coefficients,
// positive exact BF16 tagged mantissa and clipped valuation. All other
// quantized-input/proof owners retain the original authenticated bytes.
__global__ void xplane75_pack_a(const uint8_t* raw,uint8_t* encoded,uint32_t* planes,const uint64_t* lut) {
    const int lane=threadIdx.x&31,part=lane&7;
    const int chunk=(blockIdx.x*blockDim.x+threadIdx.x)>>3;
    if(chunk>=int(v75::rows*v75::windows))return;
    const int s=chunk&127,row=chunk>>7,local=row&63;
    const uint32_t word=factor_load4(raw+size_t(chunk)*32+4*part);
    uint64_t p[4];
#pragma unroll
    for(int j=0;j<4;++j)p[j]=__ldg(lut+uint8_t(word>>(8*j)));
    uint8_t* line=encoded+v75::index(row>>6,s);
#pragma unroll
    for(int j=0;j<5;++j){
        uint32_t packed=0;
#pragma unroll
        for(int i=0;i<4;++i)packed|=uint32_t(uint8_t(p[i]>>(8*j)))<<(8*i);
        *reinterpret_cast<uint32_t*>(line+v75::coef(local,j,v70::stored_word(local,part)))=packed;
    }
    uint64_t tags=0;
#pragma unroll
    for(int i=0;i<4;++i)tags|=uint64_t(uint16_t(p[i]>>48))<<(16*i);
    *reinterpret_cast<uint64_t*>(line+v75::tag(local,v73::index(local,4u*unsigned(part))))=tags;
    const uint32_t value=v74::packed_valuation(word);
#pragma unroll
    for(int p=0;p<4;++p){
        uint32_t bits=v74::local_plane(value,unsigned(p),unsigned(part));
        bits|=__shfl_xor_sync(0xffffffffu,bits,4,8);
        bits|=__shfl_xor_sync(0xffffffffu,bits,2,8);
        bits|=__shfl_xor_sync(0xffffffffu,bits,1,8);
        if(!part)planes[v68_record_word(row/64,v75::windows,s,local,p)]=bits;
    }
}
__device__ __forceinline__ uint32_t v75_shared(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void v75_copy(uint32_t dst,const uint8_t* raw) {
    // A read-only groups may reuse lines in L1 as well as L2. Cache hints
    // don't affect the existing per-thread copy/wait or CTA publication.
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst),"l"(raw):"memory");
}
template<int STRIDE> __device__ __forceinline__ void v75_stage_a(uint8_t* coeff,uint16_t* tags,const uint8_t* packed,
    unsigned rb,int s){
    const unsigned t=threadIdx.x,h=t>>7,i=(t&127u)*16u;
    const uint8_t* src=packed+v75::index(rb,unsigned(s))+i;
    const uint32_t d=v75_shared(coeff+i);
    const uint32_t td=v75_shared(tags)+i;
    v75_copy(d+h*STRIDE,src+h*v75::plane_bytes);
    v75_copy(d+(h+2)*STRIDE,src+(h+2)*v75::plane_bytes);
    v75_copy(h?td:d+4*STRIDE,src+(h+4)*v75::plane_bytes);
    if(!h)v75_copy(td+v75::plane_bytes,src+6*v75::plane_bytes);
}
__device__ __forceinline__ void v75_stage_meta(uint32_t* dst,const uint8_t* a,const uint8_t* b,
    unsigned rb,unsigned cb,int s){
    const unsigned row=threadIdx.x;
    if(row<128){
        const bool ar=row<64;
        const uint32_t* src=reinterpret_cast<const uint32_t*>(ar?a:b);
        const size_t i=v68_record_word(ar?rb:cb,v75::windows,s,row&63,0);
        const uint32_t sd=v75_shared(dst+4*row);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(sd),"l"(src+i):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
#endif
