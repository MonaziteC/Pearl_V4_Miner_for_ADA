// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v71_carry.h"
template<int R,bool NORMAL> HD inline uint32_t v71_replay(const uint8_t* a,const uint8_t* b,
 const ExpPlanes& ap,const ExpPlanes& bp,uint32_t prev,int32_t low,int32_t high) {
    const uint32_t active=ap.nz&bp.nz;
    if(!active)return prev;
    uint32_t pp[5],cb=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int j=0;j<4;++j){const uint32_t x=ap.b[j],y=bp.b[j];pp[j]=xor32(x,y,cb);cb=maj32(x,y,cb);}
    pp[4]=cb;
    uint32_t top=active;
    int mx=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int j=4;j>=0;--j){const uint32_t z=top&pp[j];const bool take=z!=0;top=take?z:top;mx|=int(take)<<j;}
    V71Term ct;
    if constexpr(NORMAL)ct=v71_normal_or_zero(prev);
    else {const Term old=carry(prev);ct={old.sig,old.exp,old.neg};}
    int anchor=mx-14;
    if constexpr(NORMAL)anchor=anchor>=ct.exp?anchor:ct.exp;
    else if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    const int sh=anchor-7;
    int32_t res=0;
    if(sh>0){
        const int threshold=anchor-5;
        uint32_t mask=0;
        if(threshold>30)mask=active;
        else if(threshold>2){
            uint32_t lt=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
            for(int j=0;j<5;++j)lt=maj32(lt,~pp[j],0u-uint32_t((threshold>>j)&1));
            mask=lt&active;
        }
        const uint32_t low_mask=(1u<<sh)-1;
        while(mask){
            const int i=first32(mask);mask&=mask-1;
            res+=residue46(a[i],b[i],low_mask);
        }
    }
    uint32_t cmag;
    if constexpr(NORMAL)cmag=v71_aligned_magnitude(ct,anchor);
    else{const int d=anchor-ct.exp;cmag=(!ct.sig||d>=32)?0u:(ct.sig<<2)>>d;}
    return v71_finish_split<R>(low,high,res,anchor,cmag,ct.neg);
}
#if defined(__CUDACC__)
__device__ __forceinline__ uint64_t v71_fold_b_signs(uint64_t p){
    uint32_t x;
    asm("prmt.b32 %0, %1, %2, 0x3650;" : "=r"(x) : "r"(uint32_t(p)),"r"(uint32_t(p>>32)));
    return (p&0xffffffff00000000ull)|x;
}
#endif
