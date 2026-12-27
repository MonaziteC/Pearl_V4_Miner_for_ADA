// SPDX-License-Identifier: ISC
#pragma once
// N9's checked FP8 decoder plus an independent, bit-exact group() reference.
namespace d14_test {
using n9_test::Item;
using n9_test::require;
inline bool prefix(const Item& a,const Item& b,int d) {
    return (a.n && b.n) || (d>=13 && a.x && b.x);
}
inline bool expand(const Item& a,const Item& b,int d) {
    return (d>=15 || (d==14 && a.dp && b.dp && (a.n || b.n))) && !prefix(a,b,d);
}
inline void run() {
    Item t[256]={};
    for(int x=0;x<256;++x) if((x&127)!=127) t[x]=n9_test::item(uint8_t(x));
    unsigned pairs=0;
    for(int i=0;i<256;++i) if((i&127)!=127)
    for(int j=0;j<256;++j) if((j&127)!=127)
    for(int d=0;d<=22;++d) {
        const auto& a=t[i]; const auto& b=t[j];
        const bool m=prefix(a,b,d), e=expand(a,b,d), tiny=a.tiny||b.tiny;
        require(!(m&&(e||tiny)),"D14 duplicated first bit");
        const int64_t prod=int64_t(a.raw)*b.raw;
        require(m||e||tiny||!(prod&((int64_t(1)<<d)-1)),"D14 omitted a residue");
        ++pairs;
    }
    uint32_t state=0xc3211aa9u;
    auto next=[&]() -> uint32_t {
        state^=state<<13; state^=state>>17; state^=state<<5;
        return state;
    };
    auto finite=[&]() -> uint8_t {
        uint32_t x=next();
        return uint8_t((x&127)==127?x-1:x);
    };
    unsigned sets=0;
    for(unsigned k=0;k<65536;++k) {
        uint32_t u=next(), v=(k%4==0)?u:next();
        if(k%8==1) v=0;
        if(k%8==2) u=0;
        if(k<32) u=v=1u<<k;
        while(u|v) {
            const uint32_t both=u|v;
            uint32_t bit=1;
            for(uint32_t x=both;x>>=1;) bit<<=1;
            uint32_t& pick=(v>u)?v:u;
            require((pick&bit)!=0 && (pick^bit)==(pick&(bit-1)),"D14R one-hot removal");
            pick^=bit;
            ++sets;
        }
    }
    // Accumulate at every upper exponent boundary and across whole K4096 chains.
    unsigned scalar=0,extra_only=0;
    uint8_t a[32],b[32];
    uint32_t prev=0;
    for(int r=0;r<65536;++r) {
        if(r<32768) {
            prev=uint32_t(134+r%23)<<23 | (r&1?0x7fffffu:0u) | (r&2?0x80000000u:0u);
        } else if(!(r%128)) prev=0;
        uint32_t m=0,extra=0,tiny=0;
        const int ep=prev?int((prev>>23)&255)-127:-139;
        int anchor=ep;
        int64_t base=0,p[32];
        for(int i=0;i<32;++i) {
            a[i]=finite(); b[i]=finite();
            if(r<32768 && r%5==0) {
                // Only the d=14 extension contributes, or no work at all.
                a[i]=uint8_t((i==31?33:112)|(a[i]&128));
                b[i]=uint8_t((i==31?89:112)|(b[i]&128));
            }
            const auto& x=t[a[i]]; const auto& y=t[b[i]];
            p[i]=int64_t(x.raw)*y.raw;
            if(p[i]) anchor=std::max(anchor,x.e+y.e-14);
            const int vv=x.v*y.v;
            base+=int64_t(vv)*64+int64_t(vv+241*x.u*y.u-x.w*y.w)*15360;
            m|=uint32_t(prefix(x,y,ep-7))<<i;
            extra|=uint32_t(expand(x,y,ep-7))<<i;
            tiny|=uint32_t(x.tiny||y.tiny)<<i;
        }
        int d=std::max(0,anchor-7);
        require(d<=22,"D14 K4096 bound");
        int64_t clip=(int64_t(1)<<d)-1;
        uint32_t first=m&(0u-m);
        uint32_t rest=(m^first)|extra|tiny;
        extra_only+=!m && extra && !tiny;
        require(!(rest&first),"D14 overlap");
        for(int i=0;i<32;++i) {
            const uint32_t bit=1u<<i;
            const int64_t mag=p[i]<0?-p[i]:p[i];
            if(first&bit) base+=p[i]<0?clip:0;
            if(rest&bit) {
                const int64_t corr=(tiny&bit)?(mag&~clip):-(mag&clip);
                base+=p[i]<0?-corr:corr;
            }
        }
        int64_t sum=base<0?-((-base+clip)>>d):base>>d;
        if(prev) {
            int64_t c=int64_t(((prev&0x7fffffu)|0x800000u)<<2)>>std::min(31,d+7-ep);
            sum+=(prev>>31)?-c:c;
        }
        uint64_t mag=uint64_t(sum<0?-sum:sum);
        uint32_t result=0;
        if(mag) {
            int n=0;
            for(auto x=mag;x;x>>=1) ++n;
            uint32_t sig=uint32_t(n>24 ? mag>>(n-24) : mag<<(24-n));
            result=(sum<0?0x80000000u:0u)|(uint32_t(n-1+d-18+127)<<23)|(sig&0x7fffffu);
        }
        prev=group(a,b,prev);
        require(result==prev,"D14 scalar K32 mismatch");
        ++scalar;
    }
    require(pairs==1483868 && extra_only && sets,"incomplete D14 checks");
    std::printf("[D14_CPU] PASS pairs=%u K32=%u extra_only=%u clears=%u\n",
                pairs,scalar,extra_only,sets);
}
}
