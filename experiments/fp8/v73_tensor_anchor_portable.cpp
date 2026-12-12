// SPDX-License-Identifier: ISC
// V73 correctness only, with V72's independent official-arithmetic oracle.
#define ADA_V72_PORTABLE_HELPERS_ONLY
#include "v72_replay_portable.cpp"
#undef ADA_V72_PORTABLE_HELPERS_ONLY
#include <cfenv>
#include <cmath>
#include <cstring>
#include "../../kernels/ada_v70_matrix.h"
#define HD
#include "../../kernels/ada_v73_anchor.cuh"
#undef HD

static float helper_bf16(uint16_t x) {
    uint32_t w=uint32_t(x)<<16;
    float f;
    std::memcpy(&f,&w,4);
    return f;
}
static uint32_t helper_f32(float f) {
    uint32_t w;
    std::memcpy(&w,&f,4);
    return w;
}
static unsigned honest_max(const Row& a,const Row& b) {
    unsigned want=0;
    for(int i=0;i<32;++i)if(mantissa(a[i])&&mantissa(b[i]))
        want=std::max(want,unsigned(effective(a[i])+effective(b[i])));
    return want;
}
using Tagged=std::array<uint16_t,32>;
static void encode(Tagged& x,const Row& c,int r) {
    for(unsigned i=0;i<32;++i)x[v73::index(r,i)]=v73::tag(c[i]);
}
static float dot_positive(const Tagged& a,const Tagged& b,int r,int c,bool reverse) {
    float x=0;
    for(unsigned s=0;s<2;++s)for(unsigned j=0;j<16;++j){
        unsigned i=16*s+j;
        if(reverse)i=31-i;
        x=std::fma(helper_bf16(a[v73::index(r,i)]),helper_bf16(b[v73::index(c,i)]),x);
    }
    return x;
}
static uint32_t actual_step(const Row& a,const Row& b,uint32_t prev,int r,int c,const std::array<Coeff,256>& lut) {
    Tagged x,y;
    encode(x,a,r);encode(y,b,c);
    const unsigned p=honest_max(a,b);
    const unsigned px=v73::max_exp_sum(helper_f32(dot_positive(x,y,r,c,false)));
    assert(p==px);
    assert(p==v73::max_exp_sum(helper_f32(dot_positive(x,y,r,c,true))));
    int32_t d[5]={};
    for(int i=0;i<32;++i)for(int j=0;j<5;++j)d[j]+=lut[a[i]][j]*lut[b[i]][j];
    const int n[5]={d[0],d[0]-d[1],-d[2],d[3]-d[2],d[4]};
    int64_t l=0;
    int32_t h=0;
    for(int p=0;p<5;++p){l+=int64_t(n[p])*v71_r15_lo(p);h+=n[p]*v71_r15_hi(p);}
    assert(l>=INT32_MIN&&l<=INT32_MAX);
    auto ap=make_planes(a),bp=make_planes(b);
    const uint32_t old=v72_replay<true,false>(a.data(),b.data(),ap,bp,prev,int(l),h);
    assert(ap.nz==v73_nonzero(ap)&&bp.nz==v73_nonzero(bp));
    ap.nz=bp.nz=0;
    const uint32_t out=v73_replay(x.data(),y.data(),v73::swizzle(r),v73::swizzle(c),ap,bp,p,prev,int(l),h);
    assert(old==out);
    return out;
}
#ifndef ADA_V73_PORTABLE_HELPERS_ONLY
int main() {
    unsigned pairs=0,residues=0,bank_rows=0;
    for(unsigned a=0;a<256;++a)for(unsigned b=0;b<256;++b){
        if((a&127u)==127u||(b&127u)==127u)continue;
        const uint16_t at=v73::tag(uint8_t(a)),bt=v73::tag(uint8_t(b));
        const float v=helper_bf16(at)*helper_bf16(bt);
        assert((at!=0)==bool(a&127u));assert((bt!=0)==bool(b&127u));
        const unsigned p=at&&bt?unsigned(effective(a)+effective(b)):0u;
        assert(v73::max_exp_sum(helper_f32(v))==p);
        for(int s=1;s<=22&&p;++s){
            const uint32_t m=(1u<<s)-1u;
            const int32_t exact=int32_t((int64_t(fixed(a))*fixed(b))%int64_t(1u<<s));
            assert(v73::residue(at,bt,m)==exact);++residues;
        }
        ++pairs;
    }
    for(int row=0;row<128;row+=8)for(unsigned i=0;i<32;i+=8){
        unsigned groups=0;
        for(int j=0;j<8;++j){
            unsigned ix=v73::index(row+j,i);
            assert(ix%8u==0);
            const unsigned group=(((row+j)*64+2u*ix)/16u)&7u;
            assert(!(groups&(1u<<group)));groups|=1u<<group;
            for(unsigned b=0;b<8;++b){
                assert(v73::index(row+j,i+b)==ix+b);
                assert(((64u*(row+j)+2u*(ix+b))^32u)==64u*(row+j)+2u*v73::index(row+j,(i+b)^16u));
            }
            ++bank_rows;
        }
        assert(groups==255u);
    }
    for(int lane=0;lane<32;++lane)for(int b=0;b<2;++b){
        // The four LDSM A carriers are (rows 0..7/8..15)×(K 0..7/8..15);
        // the B pair carriers are (column 0..7/8..15)×both K quads.
        assert(v70::a_row(lane)==(lane%8)+((lane/8)%2)*8);
        assert(8*v70::a_half(lane)+16*b==8*(lane/16)+16*b);
        assert(v70::bp_row(lane)==(lane%8)+(lane/16)*8);
        assert(8*v70::bp_half(lane)+16*b==8*((lane/8)%2)+16*b);
    }
    const auto lut=codebook();
    for(unsigned i=0;i<256;++i)if((i&127u)!=127u){
        uint64_t lit=0;
        for(int p=0;p<5;++p)lit|=uint64_t(uint8_t(lut[i][p]))<<(8*p);
        const uint64_t old=v71_pack_b_signs(lit);
        const uint64_t both=(old&0x0000ffffffffffffull)|(uint64_t(v73::tag(uint8_t(i)))<<48);
        assert(uint16_t(both>>48)==v73::tag(uint8_t(i)));
        assert((both&0xffffffffffull)==lit);
        const uint64_t regen=(both&0x0000ffffffffffffull)|((uint64_t(0u-uint32_t(uint8_t(both>>16)))&255u)<<48);
        assert(old==regen);
    }
    unsigned prefixes=0,zeros=0,mixed=0;
    for(int rounding:{FE_TONEAREST,FE_TOWARDZERO,FE_UPWARD,FE_DOWNWARD}){
        assert(std::fesetround(rounding)==0);
        for(unsigned family=0;family<11;++family)for(unsigned chain=0;chain<128;++chain){
            uint32_t prev=0;
            for(unsigned s=0;s<128;++s){
                Row a{},b{};
                for(unsigned i=0;i<32;++i){
                    unsigned x=next(),y=next();
                    if(family==1){x=126;y=126;}
                    if(family==2){x=254;y=126;}
                    if(family==3){x=(x&128)|(x&7);y=(y&128)|(y&15);}
                    if(family==4&&s%2){x=0;y=128;}
                    if(family==5){x=i&1?126:254;y=126;}
                    if(family==6){x=s%4?((x&128)|(x&7)):126;y=s%4?uint8_t(i+1):126;}
                    if(family==7){x=s%8?((x&128)|(x&7)):126;y=s%8?uint8_t(i+1):254;}
                    if(family==8){x=(i==2||i==19)?126:(x&31);y=(i==2||i==19)?(i==2?126:254):(y&31);}
                    if(family==9){x=(i&1)?126:0;y=(i&1)?0:126;} // disjoint live support
                    if(family==10){x=i==s%32?1:128;y=i==s%32?1:0;} // single lowest product in any lane
                    a[i]=finite(x);b[i]=finite(y);
                }
                const uint32_t ref=oracle(a,b,prev);
                const auto got=actual_step(a,b,prev,int(chain%64),int(s%64)+64,lut);
                assert(got==ref);
                prev=ref;
                ++prefixes;
                zeros+=honest_max(a,b)==0;
                mixed+=family==3||family==6||family==7;
            }
        }
    }
    assert(pairs==64516&&zeros&&mixed&&bank_rows==512);
    std::printf("V73_PORTABLE finite_pairs=%u exact_residues=%u bank_rows=%u K32_prefixes=%u zero=%u mixed_high=%u rounding_modes=4 PASS\n",pairs,residues,bank_rows,prefixes,zeros,mixed);
}

#endif
