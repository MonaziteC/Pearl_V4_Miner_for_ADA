// SPDX-License-Identifier: ISC
// Independent math fixture for actual V72 mask and unified-shift paths plus ordered group prefixes.
#include "../../kernels/ada_v71_carry.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
using Row=std::array<uint8_t,32>;
using Coeff=std::array<int,5>;
static constexpr int WT[5]={126945,-128960,-41664,43680,16248960};
static constexpr int H12[5]={31,-31,-10,11,3967};

static int fixed(uint8_t code) {
    const int e=(code>>3)&15;
    const int m=(code&7)+(e?8:0);
    const int s=m<<(e?e-1:0);
    return (code&128)?-s:s;
}
static auto codebook(){
    std::array<Coeff,256> table{};
    for(unsigned i=0;i<127;++i){
        const int x=fixed(uint8_t(i)),h0=x/4096;
        int best=128,sum_best=100000;
        for(int h=h0-3;h<=h0+3;++h){
            const int m0=(x-h*4096)/64;
            for(int m=m0-3;m<=m0+3;++m){
                const int l=x-m*64-h*4096;
                Coeff c={l,l+m+h,l-m+h,l+2*m+4*h,h};
                int max=0,sum=0;
                for(int w:c){const int a=std::abs(w);max=std::max(max,a);sum+=a;}
                if(max<best||(max==best&&sum<sum_best)){best=max;sum_best=sum;table[i]=c;}
            }
        }
        assert(best<=86);
        for(int i2=0;i2<5;++i2)table[i+128][i2]=-table[i][i2];
    }
    return table;
}
static uint32_t prev_sig(uint32_t prev) {
    return (prev&0x7fffffu)|(((prev>>23)&255u)?0x800000u:0u);
}
static uint32_t direct_word(int64_t total,int h) {
    if(!total)return 0;
    const bool neg=total<0;
    uint64_t m=neg?uint64_t(-total):uint64_t(total);
    int width=0;
    for(uint64_t x=m;x;x>>=1)++width;
    assert(width<=32 && h+width-26>=-18);
    if(width>=24)m>>=(width-24);else m<<=(24-width);
    return (neg?0x80000000u:0u)|(uint32_t(h+width-26+127)<<23)|(uint32_t(m)&0x7fffffu);
}
static int effective(uint8_t x){const int e=(x>>3)&15;return e?e:1;}
static int mantissa(uint8_t x){const int e=(x>>3)&15;return (x&7)+(e?8:0);}
static int64_t align_oracle(int m,int d) {
    assert(d>=0);
    const int64_t mag=m<0?-int64_t(m):int64_t(m);
    const int64_t v=d>=32?0:mag>>d;
    return m<0?-v:v;
}
static uint32_t oracle(const Row& a,const Row& b,uint32_t prev) {
    const int ce=int((prev>>23)&255u)-127;
    int h=prev_sig(prev)?ce:-139;
    for(int i=0;i<32;++i)if(mantissa(a[i])&&mantissa(b[i]))
        h=std::max(h,effective(a[i])+effective(b[i])-14);
    if(h==-139)return 0;
    const int c=int(prev_sig(prev)<<2);
    int64_t out=c?align_oracle((prev>>31)?-c:c,h-ce):0;
    for(int i=0;i<32;++i){
        const int m=mantissa(a[i])*mantissa(b[i]);
        if(m)out+=align_oracle(((a[i]^b[i])&128)?-(m<<19):m<<19,h-effective(a[i])-effective(b[i])+14);
    }
    return direct_word(out,h);
}
// Translate the trusted input types/primitives for host execution of the
// *actual* new replay function. The independent oracle above is unchanged.
struct ExpPlanes{ uint32_t b[4],nz; };
struct Term{ uint32_t sig;int exp;bool neg; };
static inline Term carry(uint32_t x){
    int e=int((x>>23)&255u);
    return {prev_sig(x),(e?e:1)-127,bool(x>>31)};
}
static inline uint32_t maj32(uint32_t a,uint32_t b,uint32_t c){return (a&b)|(a&c)|(b&c);}
static inline uint32_t xor32(uint32_t a,uint32_t b,uint32_t c){return a^b^c;}
static inline int first32(uint32_t a){int n=0;while((a&1u)==0u){a>>=1;++n;}return n;}
static inline int32_t residue46(uint8_t a,uint8_t b,uint32_t low){
    const auto m=int64_t(fixed(a))*fixed(b);
    const int32_t r=int32_t((m<0?-m:m)&low);
    return m<0?-r:r;
}
static inline ExpPlanes make_planes(const Row& a){
    ExpPlanes r{};
    for(int i=0;i<32;++i)if(fixed(a[i])){
        const uint32_t m=1u<<i;
        r.nz|=m;
        for(int b=0;b<4;++b)if((effective(a[i])>>b)&1)r.b[b]|=m;
    }
    return r;
}
#define HD
#include "../../kernels/ada_v71_replay.cuh"
#include "../../kernels/ada_v72_replay.cuh"
#undef HD

static uint32_t step(const Row& a,const Row& b,uint32_t prev,const std::array<Coeff,256>& table,unsigned variant,
                    unsigned& wide,unsigned& long_shift){
    constexpr bool r15=true,normal=true;
    int32_t d[5]={};
    V71Term c=normal?v71_normal_or_zero(prev):V71Term{prev_sig(prev),int((prev>>23)&255u)-127,bool(prev>>31)};
    int h=c.sig?c.exp:-139;
    bool active=false;
    for(int i=0;i<32;++i){
        for(int p=0;p<5;++p)d[p]+=table[a[i]][p]*table[b[i]][p];
        if(fixed(a[i])&&fixed(b[i])){
            h=std::max(h,effective(a[i])+effective(b[i])-14);
            active=true;
        }
    }
    if(!active){
        const auto ap=make_planes(a),bp=make_planes(b);
        assert((v72_replay<true,false>(a.data(),b.data(),ap,bp,prev,0,0)==prev));
        assert((v72_replay<true,false,false>(a.data(),b.data(),ap,bp,prev,0,0)==prev));
        assert((v72_replay<false,true>(a.data(),b.data(),ap,bp,prev,0,0)==prev));
        assert((v72_replay<true,true>(a.data(),b.data(),ap,bp,prev,0,0)==prev));
        return prev;
    }
    assert(h>=-12&&h<=29);
    const int sh=h-7;
    int32_t residue=0;
    if(sh>0){
        const int mod=1<<sh;
        for(int i=0;i<32;++i)residue+=int32_t((int64_t(fixed(a[i]))*fixed(b[i]))%mod);
    }
    int32_t lo=0,hi=0;
    if(r15){
        const int n[5]={d[0],d[0]-d[1],-d[2],d[3]-d[2],d[4]};
        uint32_t l=0;
        int64_t proven=0;
        for(int p=0;p<5;++p){
            l+=uint32_t(n[p])*uint32_t(v71_r15_lo(p));
            hi+=n[p]*v71_r15_hi(p);
            proven+=int64_t(n[p])*v71_r15_lo(p);
        }
        assert(proven>=INT32_MIN&&proven<=INT32_MAX);
        assert(proven-residue>=INT32_MIN&&proven-residue<=INT32_MAX);
        lo=int32_t(l);
        assert(lo==proven);
    }else{
        for(int p=0;p<5;++p){
            lo+=d[p]*(WT[p]-4096*H12[p]);
            hi+=d[p]*H12[p];
        }
    }
    const uint32_t vmag=v71_aligned_magnitude(c,h);
    const int64_t raw=int64_t(lo)+int64_t(hi)*(r15?32768:4096)-residue;
    const int64_t shifted=sh<0?raw*(1ll<<(-sh)):raw/(1ll<<sh);
    const int64_t sum=shifted+(c.neg?-int64_t(vmag):int64_t(vmag));
    if(sum>INT32_MAX||sum<INT32_MIN)++wide;
    if(h-c.exp>=32)++long_shift;
    const auto ap=make_planes(a),bp=make_planes(b);
    const uint32_t isolated=r15?v71_finish_split<15>(lo,hi,residue,h,vmag,c.neg)
                               :v71_finish_split<12>(lo,hi,residue,h,vmag,c.neg);
    const uint32_t actual=variant==0?v72_replay<true,false>(a.data(),b.data(),ap,bp,prev,lo,hi)
        :variant==1?v72_replay<false,true>(a.data(),b.data(),ap,bp,prev,lo,hi)
        :variant==2?v72_replay<true,true>(a.data(),b.data(),ap,bp,prev,lo,hi)
                   :v72_replay<true,false,false>(a.data(),b.data(),ap,bp,prev,lo,hi);
    assert((actual==v71_replay<15,true>(a.data(),b.data(),ap,bp,prev,lo,hi)));
    assert(actual==isolated);
    return actual;
}
static uint32_t rng=0x4fa3d71fu;
static unsigned next(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static uint8_t finite(unsigned n){unsigned u=n&255u;if((u&127u)==127u)u^=1u;return uint8_t(u);}
#ifndef ADA_V72_PORTABLE_HELPERS_ONLY
int main(){
    for(uint32_t t=0;t<32;++t){
        const uint32_t f[5]={v72_flag_byte<0>(v72_spread5(t)),v72_flag_byte<1>(v72_spread5(t)),
                             v72_flag_byte<2>(v72_spread5(t)),v72_flag_byte<3>(v72_spread5(t)),v72_flag_high(t)};
        for(int b=0;b<5;++b)assert(f[b]==(0u-((t>>b)&1u)));
        for(uint32_t p=0;p<32;++p){
            uint32_t b=0;
            for(int j=0;j<5;++j)b=maj32(b,0u-uint32_t(((p>>j)&1)==0),f[j]);
            assert(b==(0u-uint32_t(p<t)));
        }
    }
    unsigned shifts=0;
    for(int sh=-19;sh<=22;++sh)for(int i=0;i<4096;++i){
        const uint32_t l=next(),u=next();
        const uint32_t e=sh<0?l<<(-sh):uint32_t(((uint64_t(u)<<32)|l)>>sh);
        assert(v72_qpair(l,u,sh)==e);++shifts;
    }
    std::array<bool,32000> visited{};
    for(int cta=0;cta<25*160;++cta)for(int warp=0;warp<8;++warp){
        const int r=cta%25*4+warp/2,c=cta/25*2+(warp&1);
        const int tid=32*warp;
        const int rr=(cta%25)*4+tid/64,rc=(cta/25)*2+((tid/32)&1);
        const int id=rr*320+rc;
        assert(r==rr&&c==rc&&id>=0&&id<32000&&!visited[id]);visited[id]=true;
    }
    for(const auto seen:visited)assert(seen);
    const auto t=codebook();
    uint32_t codes=0,pairs=0;
    int64_t max_l=0,max_h=0;
    for(unsigned a=0;a<256;++a)if((a&127u)!=127u){
        uint64_t x=0;
        for(int p=0;p<5;++p)x|=uint64_t(uint8_t(t[a][p]))<<(8*p);
        const uint64_t p=v71_pack_b_signs(x);
        uint32_t b=0;
        for(int j=0;j<4;++j)b|=uint32_t(uint8_t(p>>(8*((0x3650>>(4*j))&15))))<<(8*j);
        for(int j=0;j<4;++j)assert(uint8_t(b>>(8*j))==uint8_t(j==1||j==2?-t[a][j]:t[a][j]));
        assert((p&0xffffffffffull)==x);
        assert(uint8_t(p>>40)==uint8_t(-t[a][1])&&uint8_t(p>>48)==uint8_t(-t[a][2]));
        ++codes;
        for(unsigned b0=0;b0<256;++b0)if((b0&127u)!=127u){
            int d[5];for(int j=0;j<5;++j)d[j]=t[a][j]*t[b0][j];
            const int n[5]={d[0],d[0]-d[1],-d[2],d[3]-d[2],d[4]};
            int64_t l=0,h=0;
            for(int j=0;j<5;++j){l+=int64_t(n[j])*v71_r15_lo(j);h+=int64_t(n[j])*v71_r15_hi(j);}
            assert((h*32768+l)==int64_t(fixed(uint8_t(a)))*fixed(uint8_t(b0)));
            max_l=std::max(max_l,int64_t(std::llabs(l)));max_h=std::max(max_h,int64_t(std::llabs(h)));++pairs;
        }
    }
    assert(codes==254&&pairs==64516&&max_l==58195968&&max_h==1606596);
    assert(max_l*32+32*((1<<22)-1)<=INT32_MAX);
    unsigned checked=0,wide=0,long_shift=0,empty=0;
    for(unsigned family=0;family<9;++family)for(unsigned chain=0;chain<128;++chain){
        uint32_t prev=0;
        for(int s=0;s<128;++s){
            Row a{},b{};
            for(int i=0;i<32;++i){
                unsigned x=next(),y=next();
                if(family==0){}
                if(family==1){x=126;y=126;}
                if(family==2){x=254;y=126;}
                if(family==3){x=(x&128)|(x&7);y=(y&128)|(y&15);}
                if(family==4&&s%2){x=0;y=0;}
                if(family==5){x=i&1?126:254;y=126;}
                if(family==6){x=s%4?((x&128)|(x&7)):126;y=s%4?uint8_t(i+1):126;}
                if(family==7){x=s%8?((x&128)|(x&7)):126;y=s%8?uint8_t(i+1):254;}
                if(family==8){x=(i==2||i==19)?126:(x&31);y=(i==2||i==19)?(i==2?126:254):(y&31);}
                a[i]=finite(x);b[i]=finite(y);
            }
            if(family==4&&s%2)++empty;
            const uint32_t ref=oracle(a,b,prev);
            assert(step(a,b,prev,t,0,wide,long_shift)==ref);
            assert(step(a,b,prev,t,1,wide,long_shift)==ref);
            assert(step(a,b,prev,t,2,wide,long_shift)==ref);
            assert(step(a,b,prev,t,3,wide,long_shift)==ref);
            prev=ref;++checked;
        }
    }
    assert(wide&&long_shift&&empty);
    std::printf("V72_PORTABLE mask_pairs=1024 quotient_cases=%u output_tiles=32000 finite_pairs=%u K32=%u each mask/qpair/both/proof-only, wide_checks=%u long_carry_shift_checks=%u empty_windows=%u max_low_term=%lld max_hi_term=%lld PASS\n",
                shifts,pairs,checked,wide,long_shift,empty,(long long)max_l,(long long)max_h);
}

#endif
