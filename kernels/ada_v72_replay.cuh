// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v71_carry.h"

template<bool PACKED,bool QPAIR,bool PRMT=true> HD inline uint32_t v72_replay(const uint8_t* a,const uint8_t* b,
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
    const V71Term ct=v71_normal_or_zero(prev);
    const int anchor=mx-14>=ct.exp?mx-14:ct.exp;
    const int sh=anchor-7;
    int32_t res=0;
    if(sh>0){
        const int threshold=anchor-5;
        uint32_t mask=0;
        if constexpr(PACKED&&PRMT){
            // Product Anchor <=16 and reachable carry Anchor <=29, so
            // T<=24. sh>0 implies T>=3. In the real domain the two
            // previous threshold range branches are unreachable.
            const uint32_t t=uint32_t(threshold);
            const uint32_t w=v72_spread5(t);
            uint32_t lt=v72_flag_byte<0>(w)&~pp[0];
            lt=maj32(lt,~pp[1],v72_flag_byte<1>(w));
            lt=maj32(lt,~pp[2],v72_flag_byte<2>(w));
            lt=maj32(lt,~pp[3],v72_flag_byte<3>(w));
            lt=maj32(lt,~pp[4],v72_flag_high(t));
            mask=lt&active;
        }else if constexpr(PACKED){
            // Private attribution only: identical domain reduction without
            // packing the threshold flags. It is not a selectable backend.
            uint32_t lt=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
            for(int j=0;j<5;++j)lt=maj32(lt,~pp[j],0u-uint32_t((threshold>>j)&1));
            mask=lt&active;
        }else{
            if(threshold>30)mask=active;
            else if(threshold>2){
                uint32_t lt=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
                for(int j=0;j<5;++j)lt=maj32(lt,~pp[j],0u-uint32_t((threshold>>j)&1));
                mask=lt&active;
            }
        }
        const uint32_t low_mask=(1u<<sh)-1;
        while(mask){
            const int i=first32(mask);mask&=mask-1;
            res+=residue46(a[i],b[i],low_mask);
        }
    }
    const uint32_t cmag=v71_aligned_magnitude(ct,anchor);
    return v71_finish_split<15,QPAIR>(low,high,res,anchor,cmag,ct.neg);
}
