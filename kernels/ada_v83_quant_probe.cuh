// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v83_quant_route.h"
#if defined(ADA_V83_QUANT_PROBE)
__device__ __forceinline__ void v83_quant_pair(
    unsigned row,unsigned col,unsigned lane,const uint8_t* raw,const uint32_t* meta,
    uint32_t noise0,uint32_t noise1,uint8_t* output) {
    const size_t i=size_t(row)*v83q::cols+col;
    const uint32_t md=meta[3u*row+2u];
    const float a=__uint_as_float(meta[3u*row]),b=__uint_as_float(meta[3u*row+1u]);
    const uint32_t z0=__float_as_uint(__fmaf_rn(b,__uint_as_float(noise0),__fmul_rn(a,float(int8_t(raw[i])))));
    const uint32_t z1=__float_as_uint(__fmaf_rn(b,__uint_as_float(noise1),__fmul_rn(a,float(int8_t(raw[i+1])))));
    const uint32_t first=__shfl_sync(0xffffffffu,z0,lane&~1u);
    const bool coin=v83q::coin(first);
    const auto q0=v83q::select(encode_fp8_host26(z0),md,coin),q1=v83q::select(encode_fp8_host26(z1),md,coin);
    *reinterpret_cast<uint16_t*>(output+i)=uint16_t(uint16_t(q0)|(uint16_t(q1)<<8));
}
// Private probe, not selected or launched by production. Only the existing
// 1600x4096 A quant command is in scope, not B or native CUDA paths.
__global__ void noise38_quant83(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
    const Meta15* am,const Meta15* bm,const uint8_t* input,const uint32_t* row_meta,uint8_t* output) {
    const unsigned lane=threadIdx.x&31u,g=lane>>2,t=lane&3u,tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=v83q::warp_tiles)return; // Uniform warp mask at both shuffles below.
    constexpr int m=v83q::a_rows,n=v83q::cols;
    const unsigned r=tile/(n/8)*16,c=tile%(n/8)*8;
    int64_t raw[4]={};
#pragma unroll
    for(int p=0;p<5;++p){
        auto af=adj_a8(ad+index15<5,2,16>(p,r+g,0,m,1)+4*t,32);
        auto bf=adj_b8(bd+index15<5,2,8>(p,c+g,0,n,1)+4*t);
        int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
        for(int q=0;q<4;++q){int64_t z;int w=toom_weight14<64>(p);
            asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(z):"r"(d[q]),"r"(w),"l"(raw[q]));raw[q]=z;}
    }
#pragma unroll
    for(unsigned half=0;half<2;++half) {
        const auto pair=v83q::pair(tile,lane,half);
        const auto row=pair.row,col=pair.col;
        uint32_t v0=bounded15(a+size_t(row)*32,b+size_t(col)*32,am[row],bm[col],0,raw[2*half]);
        uint32_t v1=bounded15(a+size_t(row)*32,b+size_t(col+1)*32,am[row],bm[col+1],0,raw[2*half+1]);
        v0=(v0&0x7fffffffu)?v0:0;
        v1=(v1&0x7fffffffu)?v1:0;
        v83_quant_pair(row,col,lane,input,row_meta,v0,v1,output);
    }
}
#endif
