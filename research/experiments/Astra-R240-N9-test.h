// SPDX-License-Identifier: ISC
#pragma once
// Host-only reference model. group() comes from the pinned independent oracle.
namespace n9_test {
inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct Item {
    int raw, e, u, v, w;
    bool n, x, dp, tiny;
};
inline Item item(unsigned char b) {
    int e = (b >> 3) & 15;
    int mag = ((b & 7) + (e ? 8 : 0)) << (e > 1 ? e-1 : 0);
    int8_t v,u,w;
    v100::encode_r240(b,true,v,u,w);
    unsigned z = v74::packed_valuation(b) & 15u;
    uint32_t n,x,dp;
    v122::n9_planes(z&1,(z>>1)&1,(z>>2)&1,z>>3,n,x,dp);
    require(n==(z>=4 && z<=9) && x==(z==4 || z==10) &&
            dp==(z==4 || z==5 || z==10 || z==11),"N9 plane encoding");
    require((z>0 && z<4)==bool(mag&7),"tiny encoding");
    return {b&128 ? -mag : mag, e ? e : 1, u, v, w, bool(n),bool(x),bool(dp),bool(mag&7)};
}
inline bool select(const Item& a, const Item& b, int d, bool fused) {
    if (d >= 15) return !(a.tiny || b.tiny);
    const bool both = a.n && b.n;
    if (d < 13) return both;
    if (d == 13 && fused) return both || (a.x && b.x);
    const bool cross = d == 13 ? a.x && b.x : a.dp && b.dp;
    return both || (cross && (a.n || b.n));
}
inline uint32_t step(const Item* table, const uint8_t* a, const uint8_t* b, uint32_t prev) {
    const int ep = prev ? int((prev>>23)&255)-127 : -139;
    int anchor = ep;
    int64_t base = 0, product[32];
    uint32_t tiny = 0, mask[2] = {};
    for (int i=0; i<32; ++i) {
        const Item& x=table[a[i]];
        const Item& y=table[b[i]];
        product[i]=int64_t(x.raw)*y.raw;
        if (product[i]) anchor=std::max(anchor,x.e+y.e-14);
        const int vv=x.v*y.v;
        base+=int64_t(vv)*64+int64_t(vv+241*x.u*y.u-x.w*y.w)*15360;
        tiny|=uint32_t(x.tiny||y.tiny)<<i;
        for (int f=0;f<2;++f) mask[f]|=uint32_t(select(x,y,ep-7,f!=0))<<i;
    }
    const int d=std::max(0,anchor-7);
    require(d<=22,"K4096 shift bound");
    const int64_t clip=(int64_t(1)<<d)-1;
    const uint32_t ref=group(a,b,prev);
    for (auto m : mask) {
        int64_t sum=base;
        const uint32_t first=m&(0u-m);
        for(int i=0;i<32;++i) {
            const uint32_t bit=1u<<i;
            const int64_t p=product[i], mag=p<0?-p:p;
            if(tiny&bit) sum+=p<0 ? -(mag&~clip) : mag&~clip;
            else if(first&bit) sum+=p<0?clip:0;
            else if(m&bit) sum+=p<0 ? (mag&clip) : -(mag&clip);
        }
        sum = sum<0 ? -((-sum+clip)>>d) : sum>>d;
        if(prev) {
            const int64_t c=int64_t(((prev&0x7fffffu)|0x800000u)<<2)>>std::min(31,d+7-ep);
            sum+=(prev>>31)?-c:c;
        }
        uint64_t mag=uint64_t(sum<0?-sum:sum);
        uint32_t result=0;
        if(mag) {
            int bits=0;
            for(auto q=mag;q;q>>=1) ++bits;
            const uint32_t sig=uint32_t(bits>24 ? mag>>(bits-24) : mag<<(24-bits));
            result=(sum<0?0x80000000u:0u)|(uint32_t(bits-1+d-18+127)<<23)|(sig&0x7fffffu);
        }
        require(ref==result,"N9/N9F K32 mismatch against scalar group()");
    }
    return ref;
}
inline void run() {
    Item lut[256]={};
    for(int i=0;i<256;++i) if((i&127)!=127) lut[i]=item(uint8_t(i));
    unsigned count=0;
    for(int i=0;i<256;++i) if((i&127)!=127)
    for(int j=0;j<256;++j) if((j&127)!=127) {
        const auto& x=lut[i]; const auto& y=lut[j];
        const int64_t p=int64_t(x.raw)*y.raw;
        const bool tiny=x.tiny || y.tiny;
        for(int d=0;d<=22;++d) {
            for(int f=0;f<2;++f) {
                const bool cand=select(x,y,d,f!=0);
                require(!(cand && tiny),"tiny selected twice");
                require(tiny || cand || !(p&((int64_t(1)<<d)-1)),"omitted residue");
            }
            ++count;
        }
    }
    uint8_t a[32],b[32];
    uint32_t seed=0x71096451u;
    auto finite=[&]() -> uint8_t {
        seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
        return uint8_t((seed&127)==127 ? seed-1 : seed);
    };
    for(int r=0;r<256;++r) {
        uint32_t prev=0;
        for(int k=0;k<128;++k) {
            for(int i=0;i<32;++i) {
                a[i]=r<4 ? 126 : finite();
                b[i]=r==0 ? 126 : r==1 ? 254 : r==2 ? (i&1 ? 126 : 254) : finite();
                if(r>=4 && r<32 && i<8) a[i]=uint8_t(a[i]&0x9f);
            }
            prev=step(lut,a,b,prev);
        }
    }
    require(count==1483868,"incomplete N9 mask domain");
    std::printf("[N9_CPU] N9 + N9F PASS pair_shifts=%u scalar_K32=32768\n",count);
}
} // namespace n9_test
