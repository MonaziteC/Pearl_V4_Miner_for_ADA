// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v73_anchor.h"

template<class M> HD inline uint32_t v73_nonzero(const M& p) {
    return p.b[0]|p.b[1]|p.b[2]|p.b[3];
}
HD inline uint32_t v73_replay(const uint16_t* a,const uint16_t* b,unsigned ai,unsigned bi,
 const ExpPlanes& ap,const ExpPlanes& bp,unsigned mx,uint32_t prev,int32_t low,int32_t high) {
    if(!mx)return prev;
    const V71Term ct=v71_normal_or_zero(prev);
    const int product_anchor=int(mx)-14;
    const int h=product_anchor>=ct.exp?product_anchor:ct.exp;
    const int sh=h-7;
    int32_t res=0;
    if(sh>0){
        uint32_t pp[5],cb=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
        for(int j=0;j<4;++j){const uint32_t x=ap.b[j],y=bp.b[j];pp[j]=xor32(x,y,cb);cb=maj32(x,y,cb);}
        pp[4]=cb;
        const uint32_t t=uint32_t(h-5);
        const uint32_t w=v72_spread5(t);
        uint32_t lt=v72_flag_byte<0>(w)&~pp[0];
        lt=maj32(lt,~pp[1],v72_flag_byte<1>(w));
        lt=maj32(lt,~pp[2],v72_flag_byte<2>(w));
        lt=maj32(lt,~pp[3],v72_flag_byte<3>(w));
        lt=maj32(lt,~pp[4],v72_flag_high(t));
        uint32_t mask=lt&v73_nonzero(ap)&v73_nonzero(bp);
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
// V70's matrix carrier instructions are raw b16 and are also appropriate for
// actual BF16 elements. Changing the row stride requires a new bank swizzle.
__device__ __forceinline__ uint32_t v73_a_addr(const uint16_t (*base)[32],int lane) {
    const int row=v70::a_row(lane);
    return uint32_t(__cvta_generic_to_shared(base[row]+v73::index(row,8u*v70::a_half(lane))));
}
__device__ __forceinline__ uint32_t v73_b_addr(const uint16_t (*base)[32],int lane) {
    const int row=v70::bp_row(lane);
    return uint32_t(__cvta_generic_to_shared(base[row]+v73::index(row,8u*v70::bp_half(lane))));
}
// For K16 #1 add 16 in logical K -- xor byte address bit 5, which is
// independent of row stride and any 16B-aligned shared base.
__device__ __forceinline__ void v73_hmma(const AFrag& a,const BFrag& b,float (&d)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
__device__ __forceinline__ uint32_t v73_bsingle_addr(const uint16_t (*base)[32],int lane) {
    const int row=lane&7;
    return uint32_t(__cvta_generic_to_shared(base[row]+v73::index(row,8u*((lane>>3)&1))));
}
__device__ __forceinline__ BFrag v73_bsingle(uint32_t addr) {
    BFrag b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.v[0]),"=r"(b.v[1]) : "r"(addr) : "memory");
    return b;
}
__device__ __forceinline__ void v73_anchor_one(uint32_t a,uint32_t b,uint32_t (&h)[4]) {
    float d[4]={};
#pragma unroll
    for(int k16=0;k16<2;++k16){
        const auto af=v70_a_matrix<0>(a^(uint32_t(k16)<<5));
        const auto bf=v73_bsingle(b^(uint32_t(k16)<<5));
        v73_hmma(af,bf,d);
    }
#pragma unroll
    for(int q=0;q<4;++q)h[q]=v73::max_exp_sum(__float_as_uint(d[q]));
}
__device__ __forceinline__ ExpPlanes v73_planes(const uint32_t* src,int row){
    ExpPlanes meta;
    const uint32_t sd=uint32_t(__cvta_generic_to_shared(src+4*row));
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(meta.b[0]),"=r"(meta.b[1]),"=r"(meta.b[2]),"=r"(meta.b[3]) : "r"(sd) : "memory");
    meta.nz=0; // v73_replay reconstructs NZ from the effective exponents.
    return meta;
}
__device__ __forceinline__ void v73_stage_planes(uint32_t* dst,const uint8_t* a,const uint8_t* b,int s){
    uint32_t ti,cta;
    asm volatile("mov.u32 %0, %%tid.x;mov.u32 %1, %%ctaid.x;" : "=r"(ti),"=r"(cta) :: "memory");
    const int row=int(ti);
    if(row<128){
        const bool ar=row<64;
        const uint32_t* src=reinterpret_cast<const uint32_t*>(ar?a:b);
        const size_t i=v68_record_word(ar?cta%25u:cta/25u,128,s,row&63,0);
        const uint32_t sd=uint32_t(__cvta_generic_to_shared(dst+4*row));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd),"l"(src+i):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
#endif
