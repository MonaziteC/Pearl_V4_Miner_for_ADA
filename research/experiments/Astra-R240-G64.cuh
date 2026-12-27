// SPDX-License-Identifier: ISC
// Included inside v122::g64. The A/B panels are identical to N9FR.
// 257/512 in fp32, also the biased zero for the narrow UU dot.
constexpr int SeedU=0x3f008000;
constexpr int SeedV=-0x10780000;
constexpr unsigned RangeMask=0x00ff0000u;
static_assert(240u*unsigned(SeedU)+unsigned(SeedV)==0u);
// The first panel has 16 padding bytes per 1024 data bytes.
// Shared seeds are broadcast from this immutable padding. Their live
// ranges now end before the last pairs instead of spanning the back edge.
template<int Wide>
__device__ __forceinline__ void init_seeds(unsigned base,unsigned tx){
    if(tx==0){
        constexpr int u=Wide?32768:SeedU, v=Wide?-7864320:SeedV;
        asm volatile("st.shared.v4.s32 [%0+1024],{%1,%1,%1,%1};\n\t"
                     "st.shared.v4.s32 [%0+2064],{%2,%2,%2,%2};\n\t"
                     "st.shared.v4.s32 [%0+3104],{%3,%3,%3,%3};"
                     :: "r"(base),"r"(u),"r"(v),"r"(SeedU) : "memory");
    }
}
__device__ __forceinline__ int4 seed(unsigned offset){
    int4 s;
    asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3},[%4];"
        : "=r"(s.x),"=r"(s.y),"=r"(s.z),"=r"(s.w) : "r"(offset) : "memory");
    return s;
}
__device__ __forceinline__ unsigned fixed_address(unsigned value, unsigned lane){
    unsigned out;
    asm volatile("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;"
        : "=r"(out) : "r"(value), "r"(lane));
    return out;
}
__device__ __forceinline__ void check_range(unsigned& flag,const int(&u)[4]){
    asm volatile("lop3.b32 %0,%0,%1,%2,0xfe;\n\t"
                 "lop3.b32 %0,%0,%3,%4,0xfe;"
        : "+r"(flag) : "r"(u[0]),"r"(u[1]),"r"(u[2]),"r"(u[3]));
}

template<bool Wide>
__device__ __forceinline__ unsigned finish(int low,int high,int neg,unsigned e,unsigned sc){
    int shifted;
    if constexpr(Wide){
        const int64_t val=int64_t(high)*240LL + int64_t(low);
        asm("shf.r.wrap.b32 %0,%1,%2,%3;" : "=r"(shifted)
            : "r"(unsigned(val)),"r"(unsigned(uint64_t(val)>>32)),"r"(e));
    } else {
        // The mask test is applied to the whole lane before any output.
        const unsigned val=240u*unsigned(high)+unsigned(low);
        shifted=int(val)>>(e&31u);
    }
    float f;
    int s=int(unsigned(shifted)-unsigned(neg));
    asm("cvt.rz.f32.s32 %0,%1;" : "=f"(f) : "r"(s));
    return __float_as_uint(f*__uint_as_float(sc));
}

template<bool Wide>
__device__ __forceinline__ unsigned deferred(int low,int high,unsigned old,unsigned e,unsigned sc){
    int neg;
    asm("cvt.rzi.s32.f32 %0,%1;" : "=r"(neg)
        : "f"(__uint_as_float(old-sc-0x40800000u)));
    return finish<Wide>(low,high,neg,e,sc);
}

// One warp replays four exact dots, one K position per lane. P8 stores
// (effective_exponent-1, mantissa). Signs live in the fourth metadata word.
__device__ __forceinline__ unsigned operand(const uint8_t* panel,unsigned row,unsigned lane){
    unsigned tr=(row>>2)|((row&3u)<<4);
    unsigned p=panel[6144u+64u*tr+32u+lane];
    unsigned sign=*reinterpret_cast<const unsigned*>(panel+10240u+16u*row+12u);
    return p|(((sign>>lane)&1u)<<8);
}

__device__ __forceinline__ unsigned step(unsigned a,unsigned b,unsigned state){
    constexpr unsigned all=0xffffffffu;
    unsigned m=(a&15u)*(b&15u);
    int ep=int((a>>4)&15u)+int((b>>4)&15u)-12;
    int ec=int((state>>23)&255u)-127;
    int top=__reduce_max_sync(all,m?ep:-139);
    int anchor=max(top,state?ec:-139);
    // No product contributes if its shift is >=32. Each positive or negative
    // sum is bounded by 32*225*2^19 < 2^32. Combine them in signed 64 bits.
    unsigned v=(m<<19)>>min(31,max(0,anchor-ep));
    bool minus=((a^b)&256u)!=0;
    unsigned plus=__reduce_add_sync(all,minus?0u:v);
    unsigned sub=__reduce_add_sync(all,minus?v:0u);
    unsigned carry=state?(((state&0x7fffffu)|0x800000u)<<2)>>min(31,anchor-ec):0u;
    int64_t sum=int64_t(plus)-int64_t(sub)+((state>>31)?-int64_t(carry):int64_t(carry));
    return sum?__float_as_uint(__ll2float_rz(sum)*__uint_as_float(unsigned(anchor+102)<<23)):0;
}

template<bool Count>
__device__ __forceinline__ void finalize(unsigned (&prev)[4][4],
    const uint8_t* a,const uint8_t* b,unsigned tile_a,unsigned tile_b,
    unsigned wr,unsigned wc,unsigned lane,unsigned range,unsigned grid,unsigned* count){
    constexpr unsigned all=0xffffffffu;
    unsigned bad=__ballot_sync(all,((range&RangeMask)|(grid&63u))!=0);
    if constexpr(Count) if(!lane && bad && count) atomicAdd(count,unsigned(__popc(bad)));
#pragma unroll
    for(int j=0;j<4;++j)
#pragma unroll
        for(int i=0;i<4;++i)
            prev[j][i]=__float_as_uint(__uint_as_float(prev[j][i])*0x1p6f);
    if(__builtin_expect(bad!=0u,0)){
        a+=size_t(tile_a)*128u*STRIDE_5P;
        b+=size_t(tile_b)*128u*STRIDE_5P;
#pragma unroll 1
        while(bad){
            const unsigned src=__ffs(bad)-1;
            bad&=bad-1;
            unsigned row=wr*16+(src>>2);
#pragma unroll 1
            for(unsigned j=0;j<4;++j){
                unsigned col=wc*32+(src&3)*2+j*8;
                unsigned v[4]={};
#pragma unroll 1
                for(unsigned k=0;k<128;++k){
                    const uint8_t* x=a+k*STRIDE_5P;
                    const uint8_t* y=b+k*STRIDE_5P;
                    unsigned a0=operand(x,row,lane),a1=operand(x,row+8,lane);
                    unsigned b0=operand(y,col,lane),b1=operand(y,col+1,lane);
                    v[0]=step(a0,b0,v[0]); v[1]=step(a0,b1,v[1]);
                    v[2]=step(a1,b0,v[2]); v[3]=step(a1,b1,v[3]);
                }
                // v is full-scale. The shared epilogue expects the /64 state.
#pragma unroll
                for(int i=0;i<4;++i){
                    unsigned word=__float_as_uint(__uint_as_float(v[i])*0x1p-6f);
#pragma unroll
                    for(unsigned r=0;r<4;++r)
                        if(src==lane && r==j) prev[r][i]=word;
                }
            }
        }
    }
}
