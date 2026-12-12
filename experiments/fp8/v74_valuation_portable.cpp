// SPDX-License-Identifier: ISC
#define ADA_V73_PORTABLE_HELPERS_ONLY
#include "v73_tensor_anchor_portable.cpp"
#undef ADA_V73_PORTABLE_HELPERS_ONLY
#define HD
#include "../../kernels/ada_v74_replay.cuh"
#undef HD

static unsigned expected_val(uint8_t x) {
    const int m=mantissa(x);
    if(!m)return 0;
    int v=m,t=0;
    while(!(v&1)){v/=2;++t;}
    return unsigned(std::min(15,effective(x)+t));
}
static ExpPlanes coded_planes(const Row& a) {
    ExpPlanes z{};
    for(int part=0;part<8;++part){
        uint32_t w=0;
        for(int j=0;j<4;++j)w|=uint32_t(a[4*part+j])<<(8*j);
        w=v74::packed_valuation(w);
        for(unsigned p=0;p<4;++p)z.b[p]|=v74::local_plane(w,p,unsigned(part));
    }
    for(int i=0;i<32;++i){
        const uint32_t b=1u<<i;
        const unsigned v=expected_val(a[i]);
        for(unsigned p=0;p<4;++p)assert(bool(z.b[p]&b)==bool((v>>p)&1u));
        if(v)z.nz|=b;
    }
    assert(v73_nonzero(z)==z.nz);
    return z;
}
static uint32_t real_v74(const Row& a,const Row& b,uint32_t carry,int r,int c,const std::array<Coeff,256>& table) {
    Tagged x,y;
    encode(x,a,r);encode(y,b,c);
    const unsigned h=v73::max_exp_sum(helper_f32(dot_positive(x,y,r,c,false)));
    assert(h==honest_max(a,b));
    const auto ae=make_planes(a),be=make_planes(b),av=coded_planes(a),bv=coded_planes(b);
    int32_t d[5]{};
    for(int i=0;i<32;++i)for(int j=0;j<5;++j)d[j]+=table[a[i]][j]*table[b[i]][j];
    const int32_t transformed[5]={d[0],d[0]-d[1],-d[2],d[3]-d[2],d[4]};
    int64_t lo=0;
    int32_t hi=0;
    for(int p=0;p<5;++p){lo+=int64_t(transformed[p])*v71_r15_lo(p);hi+=transformed[p]*v71_r15_hi(p);}
    assert(lo>=INT32_MIN&&lo<=INT32_MAX);
    const auto old=v73_replay(x.data(),y.data(),v73::swizzle(r),v73::swizzle(c),ae,be,h,carry,int(lo),hi);
    const auto cut=v74_replay<false>(x.data(),y.data(),v73::swizzle(r),v73::swizzle(c),av,bv,h,carry,int(lo),hi);
    const auto out=v74_replay<true>(x.data(),y.data(),v73::swizzle(r),v73::swizzle(c),av,bv,h,carry,int(lo),hi);
    assert(out==old&&out==cut);
    return out;
}
#ifndef ADA_V74_PORTABLE_HELPERS_ONLY
int main(){
    unsigned packed=0,codes=0,comparisons=0,removed=0,false_positive=0,negative=0;
    for(unsigned k=0;k<65536u;++k){
        const uint32_t word=k|uint32_t((k^0xa581u)<<16);
        const uint32_t enc=v74::packed_valuation(word);
        for(unsigned b=0;b<4;++b)assert(((enc>>(8*b))&255u)==expected_val(uint8_t(word>>(8*b))));
        ++packed;
    }
    for(unsigned a=0;a<256;++a)for(unsigned b=0;b<256;++b){
        if((a&127u)==127u||(b&127u)==127u)continue;
        const uint8_t x=uint8_t(a),y=uint8_t(b);
        const int64_t term=int64_t(fixed(x))*fixed(y);
        const auto u=expected_val(x),v=expected_val(y);
        Row ra{},rb{};
        const unsigned i=(a+3*b)&31u;
        ra[i]=x;rb[i]=y;
        const auto p=coded_planes(ra),q=coded_planes(rb);
        for(unsigned sh=1;sh<=22;++sh){
            const auto a32=uint32_t(1)<<i;
            const uint32_t m=v74_sparse_mask<true>(p,q,sh+2u);
            assert(m==v74_sparse_mask<false>(p,q,sh+2u));
            assert(m==(u&&v&&u+v<sh+2u?a32:0u));
            const bool old=(term!=0&&effective(x)+effective(y)<int(sh+2u));
            const bool exact=(term%int64_t(1u<<sh))!=0;
            assert((!m||old)&&(!exact||m));
            removed+=old&&!m;
            false_positive+=m&&!exact;
            negative+=term<0&&exact;
            ++comparisons;
        }
        ++codes;
    }
    for(unsigned t=1;t<32;++t)for(unsigned j=0;j<1024;++j){
        Row a{},b{};
        for(int i=0;i<32;++i){a[i]=finite(next());b[i]=finite(next());}
        const auto ap=coded_planes(a),bp=coded_planes(b);
        const auto m=v74_sparse_mask<true>(ap,bp,t);
        assert(m==v74_sparse_mask<false>(ap,bp,t));
        for(int i=0;i<32;++i){
            const auto v=expected_val(a[i]),w=expected_val(b[i]);
            const auto expected=v&&w&&v+w<t;
            assert(bool((m>>i)&1u)==expected);
        }
    }
    unsigned prefixes=0,empty=0;
    const auto lut=codebook();
    for(unsigned family=0;family<12;++family)for(int trial=0;trial<128;++trial){
        uint32_t prev=0;
        for(int s=0;s<128;++s){
            Row a{},b{};
            for(int i=0;i<32;++i){
                unsigned x=next(),y=next();
                if(family==1){x=126;y=126;}
                if(family==2){x=254;y=126;}
                if(family==3){x=(x&128)|(x&7);y=(y&128)|(y&15);}
                if(family==4&&s&1){x=0;y=128;}
                if(family==5){x=i&1?126:254;y=126;}
                if(family==6){x=s%4?((x&128)|(x&7)):126;y=s%4?uint8_t(i+1):126;}
                if(family==7){x=s%8?((x&128)|(x&7)):126;y=s%8?uint8_t(i+1):254;}
                if(family==8){x=(i==2||i==19)?126:(x&31);y=(i==2||i==19)?(i==2?126:254):(y&31);}
                if(family==9){x=i&1?126:0;y=i&1?0:126;}
                if(family==10){x=i==s%32?1:128;y=i==s%32?1:0;}
                if(family==11){x=s<48?126:120;y=s<48?126:uint8_t((y&1)?1:129);}
                a[i]=finite(x);b[i]=finite(y);
            }
            const uint32_t ref=oracle(a,b,prev);
            const uint32_t got=real_v74(a,b,prev,trial%64,64+s%64,lut);
            assert(got==ref);
            prev=ref;++prefixes;empty+=honest_max(a,b)==0;
        }
    }
    assert(codes==64516&&comparisons==1419352&&removed&&false_positive&&negative&&empty);
    std::printf("V74_PORTABLE packed_byte_words=%u finite_pairs=%u pair_shifts=%u mixed_mask_lanes=%u K32_prefixes=%u empty=%u covered_high_clipping=1 subset_and_no_missing=PASS\n",packed,codes,comparisons,31*1024*32,prefixes,empty);
}

#endif
