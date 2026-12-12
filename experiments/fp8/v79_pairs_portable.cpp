// SPDX-License-Identifier: ISC
// Exact math and layout differential, no timing and no device.
#define ADA_V74_PORTABLE_HELPERS_ONLY
#include "v74_valuation_portable.cpp"
#undef ADA_V74_PORTABLE_HELPERS_ONLY
#define HD
#include "../../kernels/ada_v79_pairs.cuh"
#undef HD
#include "../../kernels/ada_v75_pack.h"

static void raw_split(const Row& a,const Row& b,const std::array<Coeff,256>& lut,
  int32_t& lo,int32_t& hi) {
    int32_t d[5]{};
    for(int k=0;k<32;++k)for(int j=0;j<5;++j)d[j]+=lut[a[k]][j]*lut[b[k]][j];
    const int32_t trans[5]={d[0],d[0]-d[1],-d[2],d[3]-d[2],d[4]};
    int64_t l=0;hi=0;
    for(int j=0;j<5;++j){ l+=int64_t(trans[j])*v71_r15_lo(j);hi+=trans[j]*v71_r15_hi(j); }
    assert(l>=INT32_MIN&&l<=INT32_MAX);lo=int32_t(l);
}
#ifndef ADA_V79_PORTABLE_HELPERS_ONLY
static unsigned asrc(unsigned lane,unsigned group,unsigned step) {
    // Original x2 address-provider lane numbers repeat modulo sixteen.
    const unsigned row=(lane&7u)+8u*group,k=16u*step+8u*((lane>>3)&1u);
    return row*32u+v73::index(row,k);
}
static unsigned bsrc(unsigned lane,unsigned step) {
    const auto a=v79::addr(lane);
    const unsigned row=a.row,k=a.k+16*step;
    return row*32u+v73::index(row,k);
}
int main(){
    unsigned addr_rows=0, all_words=0;
    for(unsigned cta=0;cta<v75::blocks;++cta)for(unsigned w=0;w<8;++w){
        const unsigned start=(64+(w&1)*32)*32;
        const auto tile=v75::tile(cta);
        assert(tile.row<25&&tile.col<160);
        for(unsigned j=0;j<4;j+=2)for(unsigned s=0;s<2;++s)for(unsigned l=0;l<32;++l){
            const unsigned b=start+j*8*32+bsrc(l,s);
            const unsigned a=start+j*8*32+asrc(l,l>>4,s);
            assert(b==a&&(b%8)==0&&b>=64*32&&b<128*32);++addr_rows;
            for(unsigned z=0;z<8;++z){assert(b+z==a+z);++all_words;}
        }
    }
    const auto lut=codebook();
    unsigned prefixes=0,opposite=0,empty=0,hcarry=0;
    for(unsigned family=0;family<12;++family)for(unsigned trial=0;trial<128;++trial){
        uint32_t p0=0,p1=0;
        const int ar=int(trial%64),br=int(64+2*(trial%32));
        assert(v73::swizzle(br)==v73::swizzle(br+1));
        for(unsigned s=0;s<128;++s){
            Row a{},b0{},b1{};
            for(unsigned i=0;i<32;++i){
                a[i]=finite(next());b0[i]=finite(next());b1[i]=finite(next());
                if(family==1){a[i]=126;b0[i]=126;b1[i]=254;}
                if(family==2){a[i]=0;b0[i]=128;b1[i]=126;}
                if(family==3){a[i]&=0x8f;b0[i]&=0x9f;b1[i]&=0x9f;}
                if(family==4){b0[i]=i&1?126:0;b1[i]=i&1?0:254;}
                if(family==5){b0[i]=b1[i]=b0[i];b1[i]^=128;}
                if(family==6&&s&1)b1[i]=0;
                if(family==7&&s&1)b0[i]=0;
                if(family==8){a[i]=(i==0||i==31)?126:1;b0[i]=i==0?126:1;b1[i]=i==31?254:129;}
                if(family==9){a[i]=s<48?126:0;b1[i]=s<64?254:0;}
                if(family==10){a[i]=s<24?126:9;b0[i]=s<48?126:7;b1[i]=s<64?254:1;}
                if(family==11){a[i]=i<s%32?1:0;b0[i]=i&1?1:0;b1[i]=i&1?128:129;}
            }
            Tagged at,c0,c1;
            encode(at,a,ar);encode(c0,b0,br);encode(c1,b1,br+1);
            uint16_t bt[2][32];
            std::copy(c0.begin(),c0.end(),bt[0]);std::copy(c1.begin(),c1.end(),bt[1]);
            for(unsigned i=0;i<32;++i){
                assert(v79::b_index(v73::swizzle(br),i,false)==v73::index(br,i));
                assert(v79::b_index(v73::swizzle(br),i,true)==32+v73::index(br+1,i));
            }
            const unsigned x0=honest_max(a,b0),x1=honest_max(a,b1);
            int32_t lo0,hi0,lo1,hi1;raw_split(a,b0,lut,lo0,hi0);raw_split(a,b1,lut,lo1,hi1);
            const auto ap=coded_planes(a),bp0=coded_planes(b0),bp1=coded_planes(b1);
            const auto ref0=oracle(a,b0,p0),ref1=oracle(a,b1,p1);
            assert(ref0==v74_replay<true>(at.data(),bt[0],v73::swizzle(ar),v73::swizzle(br),ap,bp0,x0,p0,lo0,hi0));
            assert(ref1==v74_replay<true>(at.data(),bt[1],v73::swizzle(ar),v73::swizzle(br),ap,bp1,x1,p1,lo1,hi1));
            hcarry+=v71_normal_or_zero(p0).exp>int(x0)-14;
            hcarry+=v71_normal_or_zero(p1).exp>int(x1)-14;
            v79_replay_pair(at.data(),bt,v73::swizzle(ar),v73::swizzle(br),ap,bp0,bp1,x0,x1,p0,p1,lo0,hi0,lo1,hi1);
            assert(p0==ref0&&p1==ref1);
            empty+=(x0==0)+(x1==0);opposite+=bool((p0^p1)>>31);
            prefixes+=2;
        }
    }
    // Test the native PTX bias-before-shift arithmetic independently of
    // the retained CPU reference and every legal finite tag/shift.
    unsigned residue_cases=0;
    for(unsigned a=0;a<256;++a)for(unsigned b=0;b<256;++b){
        if((a&127u)==127u||(b&127u)==127u)continue;
        const unsigned at=v73::tag(uint8_t(a)),bt=v73::tag(uint8_t(b));
        if(!at||!bt)continue;
        const unsigned shift=(at+bt-18432u)>>10;
        assert(shift<=28u);
        for(unsigned sh=1;sh<=22;++sh){
            const uint32_t clip=(1u<<sh)-1u;
            const int32_t mag=int32_t((((at&15u)*(bt&15u))<<shift)&clip);
            const int32_t got=((at^bt)&16u)?-mag:mag;
            assert(got==v73::residue(uint16_t(at),uint16_t(bt),clip));++residue_cases;
        }
    }
    assert(residue_cases==1397088);
    // Simulate the exact PRMT BytePerm selectors used in packed CUDA.
    auto byte_perm=[](uint32_t a,uint32_t b,unsigned sel){
        const uint64_t ab=(uint64_t(b)<<32)|a;
        uint32_t out=0;
        for(unsigned i=0;i<4;++i)out|=uint32_t((ab>>(((sel>>(4*i))&7u)*8))&255u)<<(i*8);
        return out;
    };
    for(unsigned q=0;q<65536;++q){
        const uint32_t f[4]={next(),next(),next(),next()};
        const auto a=byte_perm(f[0],f[1],0x0073u),b=byte_perm(f[2],f[3],0x0073u);
        const uint32_t pack=(byte_perm(a,b,0x5410u)>>2)&0x3f3f3f3fu;
        for(unsigned i=0;i<4;++i)assert(((pack>>(i*8))&63u)==v73::max_exp_sum(f[i]));
    }
    std::printf("V79_NATIVE_MATH residue_cases=%u packed_anchors=262144 PASS\n",residue_cases);
    assert(opposite&&empty&&hcarry&&prefixes==393216);
    std::printf("V79_PORTABLE ordered_prefixes=%u empty=%u opposite=%u carry_anchor=%u ldmatrix_rows=%u ldmatrix_words=%u PASS\n",
        prefixes,empty,opposite,hcarry,addr_rows,all_words);
}

#endif
