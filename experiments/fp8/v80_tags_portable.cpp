// SPDX-License-Identifier: ISC
// Independent official comparator + production portable lane/matrix helpers.
#define ADA_V79_PORTABLE_HELPERS_ONLY
#include "v79_pairs_portable.cpp"
#undef ADA_V79_PORTABLE_HELPERS_ONLY
#include <cfenv>

static void v80_encode(Tagged& out,const Row& in,int r){
    for(unsigned k=0;k<32;++k)out[v73::index(r,k)]=v80::tag(in[k]);
}

#ifdef ADA_V81_PORTABLE
static void descending_addr_and_schedule(){
    for(unsigned base=0;base<65536;base+=64)for(unsigned row=0;row<64;++row)
        for(unsigned high=0;high<32;++high) {
            const unsigned ax=v73::swizzle(int(row));
            const unsigned d=(31u^ax)<<1;
            const unsigned i=(31u-high)<<1;
            assert((i^(base|d))==base+((high^ax)<<1));
            assert((i^((base+64u)|d))==base+64u+((high^ax)<<1));
            if((base&127u)==0)
                for(unsigned side:{0u,64u})
                    assert((i^((base|d)^side))==base+side+((high^ax)<<1));
            const uint32_t bit=1u<<high,below=bit-1u;
            const uint32_t mixed=bit|(below*0x35ebdba3u&below);
            assert((mixed&(0x7fffffffu>>(31u-high)))==(mixed^bit));
        }
}
#endif
#if defined(ADA_V82_PORTABLE)
static uint32_t v82_perm32(uint32_t a,uint32_t b,unsigned sel) {
    const uint64_t x=(uint64_t(b)<<32)|a;
    uint32_t out=0;
    for(unsigned i=0;i<4;++i)out|=uint32_t((x>>(8*((sel>>(4*i))&7u)))&255u)<<(8*i);
    return out;
}
static void b_lut_equivalence() {
    const auto lut=codebook();
    std::array<uint64_t,256> old{};
    for(unsigned u=0;u<256;++u){
        uint64_t low=0;
        for(unsigned j=0;j<5;++j)low|=uint64_t(uint8_t(lut[u][j]))<<(8*j);
        const auto canonical=v71_pack_b_signs(low);
        const uint64_t before=(canonical&0x0000ffffffffffffull)|(uint64_t(v80::tag(uint8_t(u)))<<48);
        const uint64_t src=(before&0x0000ffffffffffffull)|
            (uint64_t(uint8_t(-int(lut[u][2])))<<48);
        uint32_t folded=0;
        for(unsigned j=0;j<4;++j)
            folded|=uint32_t((src>>(8*((0x3650u>>(4*j))&7u)))&255u)<<(8*j);
        old[u]=(before&0xffffffff00000000ull)|folded;
        assert(old[u]==v80::b_lut_word(canonical,uint8_t(u)));
    }
    unsigned positions=0;
    for(unsigned seed=0;seed<256;++seed)for(unsigned row=64;row<128;++row)
        for(unsigned part=0;part<8;++part){
            uint32_t old_co[5]{},new_co[5]{};
            uint64_t old_tag=0,new_tag=0;
#ifdef ADA_V82_PACK_PORTABLE
            uint32_t low[4]{},high[4]{};
#endif
            for(unsigned j=0;j<4;++j){
                const unsigned u=(seed+741u*row+27u*part+67u*j)&255u;
                uint64_t canonical=0;
                for(unsigned z=0;z<5;++z)canonical|=uint64_t(uint8_t(lut[u][z]))<<(8*z);
                canonical=v71_pack_b_signs(canonical);
                const uint64_t new_word=v80::b_lut_word(canonical,uint8_t(u));
#ifdef ADA_V82_PACK_PORTABLE
                low[j]=uint32_t(new_word);high[j]=uint32_t(new_word>>32);
#endif
                for(unsigned z=0;z<5;++z){
                    old_co[z]|=uint32_t(uint8_t(old[u]>>(8*z)))<<(8*j);
                    new_co[z]|=uint32_t(uint8_t(new_word>>(8*z)))<<(8*j);
                }
                old_tag|=(old[u]>>48)<<(16*j);
                new_tag|=(new_word>>48)<<(16*j);
                ++positions;
            }
            for(unsigned k=0;k<5;++k)assert(old_co[k]==new_co[k]);
            assert(old_tag==new_tag);
#ifdef ADA_V82_PACK_PORTABLE
            const uint32_t ta=v82_perm32(high[0],high[1],0x7632u),tb=v82_perm32(high[2],high[3],0x7632u);
            const uint32_t lo0=v82_perm32(low[0],low[1],0x5410u),lo1=v82_perm32(low[2],low[3],0x5410u);
            const uint32_t hi0=v82_perm32(low[0],low[1],0x7632u),hi1=v82_perm32(low[2],low[3],0x7632u);
            assert((uint64_t(ta)|(uint64_t(tb)<<32))==old_tag);
            assert(v82_perm32(lo0,lo1,0x6420u)==old_co[0]);
            assert(v82_perm32(lo0,lo1,0x7531u)==old_co[1]);
            assert(v82_perm32(hi0,hi1,0x6420u)==old_co[2]);
            assert(v82_perm32(hi0,hi1,0x7531u)==old_co[3]);
            assert(v82_perm32(v82_perm32(high[0],high[1],0x0040u),v82_perm32(high[2],high[3],0x0040u),0x5410u)==old_co[4]);
#endif
        }
    assert(positions==524288);
    std::printf("V82_B_LUT_CORRECT all_codes=256 stage_positions=%u A_unchanged=1 PASS\n",positions);
}
#endif
int main(){
#if defined(ADA_V82_PORTABLE)
    b_lut_equivalence();
#endif
#ifdef ADA_V81_PORTABLE
    descending_addr_and_schedule();
#endif
    unsigned terms=0,remainders=0,negative_exact_zero=0,negative_residue=0;
    const double floor=(241.0/256)*(241.0/256);
    const double upper=32.0*(143.0/128)*(143.0/128);
    assert(floor>0.88&&upper<40);
    for(unsigned a=0;a<256;++a)for(unsigned b=0;b<256;++b){
        if((a&127u)==127u||(b&127u)==127u)continue;
        const unsigned at=v80::tag(uint8_t(a)),bt=v80::tag(uint8_t(b));
        assert((at!=0)==bool(a&127u)&&(bt!=0)==bool(b&127u));
        const unsigned bucket=at&&bt?unsigned(effective(a)+effective(b)):0;
        assert(v73::max_exp_sum(helper_f32(helper_bf16(uint16_t(at))*helper_bf16(uint16_t(bt))))==bucket);
        // DP4A routes low signed bytes only (three high B lanes exactly zero).
        const int p=v80::sbyte(at)*v80::sbyte(bt);
        assert(p==((a&128u)?-1:1)*((b&128u)?-1:1)*mantissa(a)*mantissa(b));
        if(at&&bt){
            const unsigned shift=(at+bt-v80::unbias)>>10;
            assert(shift==bucket-2&&shift<=28u);
            assert(int64_t(p)*(int64_t(1)<<shift)==int64_t(fixed(a))*fixed(b));
            for(unsigned h=1;h<=22;++h){
                const uint32_t mod=1u<<h,neg_mod=0u-mod;
                const uint32_t s=(uint32_t(p)<<shift)&~neg_mod;
                const uint32_t got=p<0&&s?s+neg_mod:s;
                const int32_t ref=int32_t((int64_t(fixed(a))*fixed(b))%int64_t(mod));
                const uint32_t sign=0u-uint32_t(p<0);
                const uint32_t x=(uint32_t(p)<<shift)+sign;
                const uint32_t lp=((x&~neg_mod)|(sign&neg_mod))-sign;
                assert(int32_t(got)==ref&&int32_t(lp)==ref&&v80::residue(uint16_t(at),uint16_t(bt),mod-1)==ref);
                negative_exact_zero+=p<0&&s==0;negative_residue+=ref<0;++remainders;
            }
        }
        ++terms;
    }
    assert(terms==64516&&remainders==1397088&&negative_exact_zero&&negative_residue);
    const auto lut=codebook();
    unsigned pairs=0,empty=0,carry_hi=0,flip=0;
    for(int rounding:{FE_TONEAREST,FE_TOWARDZERO,FE_UPWARD,FE_DOWNWARD}){
        assert(std::fesetround(rounding)==0);
        for(unsigned family=0;family<10;++family)for(unsigned chain=0;chain<64;++chain) {
            uint32_t prev[2]={};
            const int r=int(chain%64),c=int(64+2*(chain%32));
            for(unsigned s=0;s<128;++s){
                Row a{},b[2]{};
                for(unsigned j=0;j<32;++j){
                    a[j]=finite(next());b[0][j]=finite(next());b[1][j]=finite(next());
                    if(family==1){a[j]=254;b[0][j]=254;b[1][j]=126;}
                    if(family==2){a[j]=15;b[0][j]=143;b[1][j]=15;}
                    if(family==3){a[j]=j==s%32?143:0;b[0][j]=254;b[1][j]=255;}
                    if(family==4){a[j]=s<64?126:1;b[0][j]=s<64?126:1;b[1][j]=s<64?254:1;}
                    if(family==5){b[0][j]=0;b[1][j]=j&1?128:126;}
                    if(family==6){b[1][j]=0;}
                    if(family==7){a[j]=j&1?126:0;b[0][j]=j&1?0:254;b[1][j]=j&1?254:1;}
                    if(family==8){a[j]=s&1?uint8_t(j%7):uint8_t(126);b[0][j]=s&1?1:126;b[1][j]=s&1?129:254;}
                    if(family==9){a[j]=j==0?254:143;b[0][j]=j==s%32?126:1;b[1][j]=j==(s+12)%32?254:129;}
                    b[1][j]=finite(unsigned(b[1][j]));
                }
                Tagged at,bt0,bt1;
                v80_encode(at,a,r);v80_encode(bt0,b[0],c);v80_encode(bt1,b[1],c+1);
                uint16_t tags[2][32];
                std::copy(bt0.begin(),bt0.end(),tags[0]);std::copy(bt1.begin(),bt1.end(),tags[1]);
                const unsigned want0=honest_max(a,b[0]),want1=honest_max(a,b[1]);
                const unsigned x0=v73::max_exp_sum(helper_f32(dot_positive(at,bt0,r,c,false)));
                const unsigned x1=v73::max_exp_sum(helper_f32(dot_positive(at,bt1,r,c+1,true)));
                assert(x0==want0&&x1==want1);
                int32_t lo0,hi0,lo1,hi1;
                raw_split(a,b[0],lut,lo0,hi0);raw_split(a,b[1],lut,lo1,hi1);
                const auto ap=coded_planes(a),bp0=coded_planes(b[0]),bp1=coded_planes(b[1]);
                const uint32_t ref0=oracle(a,b[0],prev[0]),ref1=oracle(a,b[1],prev[1]);
                carry_hi+=(v71_normal_or_zero(prev[0]).exp>int(x0)-14)+(v71_normal_or_zero(prev[1]).exp>int(x1)-14);
#ifdef ADA_V81_PORTABLE
                uint32_t descending[2]={prev[0],prev[1]};
                v79_replay_pair<true,true>(at.data(),tags,v73::swizzle(r),v73::swizzle(c),ap,bp0,bp1,x0,x1,
                    descending[0],descending[1],lo0,hi0,lo1,hi1);
                assert(descending[0]==ref0&&descending[1]==ref1);
#endif
                v79_replay_pair<true>(at.data(),tags,v73::swizzle(r),v73::swizzle(c),ap,bp0,bp1,x0,x1,
                    prev[0],prev[1],lo0,hi0,lo1,hi1);
                assert(prev[0]==ref0&&prev[1]==ref1);
                flip+=bool((ref0^ref1)>>31);empty+=(x0==0)+(x1==0);pairs+=2;
            }
        }
    }
    assert(pairs==655360&&flip&&empty&&carry_hi);
#ifdef ADA_V81_PORTABLE
    std::printf("V81_DESC_PORTABLE address_mask_cases=2097152 paired_128B_xor_cases=2097152 independent_two_order_prefixes=%u PASS\n",pairs);
#endif
    std::printf("V80_PORTABLE finite_pairs=%u exact_RTZ_terms=%u negative_divisible=%u negative_RTZ=%u anchor_prefixes=%u empty=%u carry_high=%u opposing=%u rounding=4 PASS\n",
        terms,remainders,negative_exact_zero,negative_residue,pairs,empty,carry_hi,flip);
    return 0;
}
