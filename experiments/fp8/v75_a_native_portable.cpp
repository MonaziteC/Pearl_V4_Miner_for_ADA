// SPDX-License-Identifier: ISC
#define ADA_V74_PORTABLE_HELPERS_ONLY
#include "v74_valuation_portable.cpp"
#undef ADA_V74_PORTABLE_HELPERS_ONLY
#include "../../kernels/ada_v75_pack.h"

static void put16(uint8_t* p,uint16_t x){p[0]=uint8_t(x);p[1]=uint8_t(x>>8);}
static uint16_t get16(const uint8_t* p){return uint16_t(p[0])|uint16_t(p[1])<<8;}
static unsigned other_coef_index(int row,int k,int plane){
    const unsigned ph=unsigned(k>>4)^unsigned((row>>2)&1);
    return unsigned(plane)*2048+unsigned(row)*32+ph*16+unsigned(k&15);
}
static unsigned other_tag_index(int row,int k){
    const unsigned ph=unsigned(k>>3)^unsigned((row>>1)&3);
    return unsigned(row)*64+ph*16+unsigned(k&7)*2u;
}
static uint8_t raw_from_tag(uint16_t t){
    if(!t)return 0; // Both raw zeros intentionally have the same legal tag.
    const unsigned mant=t&15u;
    const unsigned exp=mant<8?0u:(unsigned(t>>10)-9u+1u);
    const unsigned sign=(t&16u)<<3;
    return uint8_t(sign|(exp<<3)|(mant&7u));
}
int main(){
    static_assert(v75::record_bytes==14336&&v75::allocation==45875200&&v75::blocks==4000);
    std::array<uint8_t,32000> receipt{};
    std::array<uint16_t,25*160> tiles{};
    for(unsigned b=0;b<v75::blocks;++b){
        const auto c=v75::tile(b);
        assert(c.row<25&&c.col<160);
        ++tiles[c.row*160+c.col];
        for(unsigned w=0;w<8;++w){
            const unsigned tr=c.row*4+w/2,tc=c.col*2+w%2;
            const unsigned id=tr*320+tc;
            assert(id<receipt.size()&&!receipt[id]);
            receipt[id]=1;
        }
    }
    for(auto v:receipt)assert(v==1);
    for(auto v:tiles)assert(v==1);
    const auto lut=codebook();
    unsigned offsets=0,bank_coverage=0,byte_checks=0;
    for(unsigned r=0;r<25;++r)for(unsigned s=0;s<128;++s){
        const unsigned off=v75::index(r,s);
        assert(off==size_t(r*128+s)*14336&&off%16==0&&off+14336<=v75::allocation);
        ++offsets;
    }
    for(int w=0;w<256;++w){
        const unsigned h=unsigned(w)/128,i=(w&127u)*16u;
        const unsigned planes[4]={h,h+2,h+4,6};
        for(unsigned j=0;j<3+unsigned(!h);++j){
            assert(planes[j]<7&&i%16==0&&planes[j]*2048+i+16<=14336);
            const unsigned p=unsigned(w&127)+128*planes[j];
            assert(p<896);
            ++bank_coverage;
        }
    }
    assert(bank_coverage==896);
    std::array<bool,896> visited{};
    for(int w=0;w<256;++w){
        const unsigned t=unsigned(w)&127u,h=unsigned(w)>>7;
        const unsigned plane[4]={h,h+2,h+4,6};
        for(unsigned j=0;j<3+unsigned(!h);++j){
            const unsigned pos=128*plane[j]+t;
            assert(!visited[pos]);visited[pos]=true;
        }
    }
    for(auto v:visited)assert(v);
    for(unsigned sample=0;sample<256;++sample){
        std::array<uint8_t,14336> packed{};
        std::array<uint8_t,20480> enc{};
        std::array<uint8_t,8192> tags{};
        std::array<Row,64> raw{};
        enc.fill(0x53);tags.fill(0xc6);
        for(int row=0;row<64;++row)for(int i=0;i<32;++i){
            const unsigned value=(unsigned(row*32+i)+sample)%256;
            raw[row][i]=finite(value);
            const auto x=raw[row][i];
            const unsigned off=unsigned(v70::stored_word(row,i/4))*4u+unsigned(i&3);
            for(int p=0;p<5;++p)packed[v75::coef(row,p,off/4)+(off&3)]=uint8_t(lut[x][p]);
            put16(packed.data()+v75::tag(row,v73::index(row,unsigned(i))),v73::tag(x));
        }
        for(unsigned i=0;i<896;++i){
            const unsigned plane=i/128, pos=(i&127)*16;
            uint8_t* dst=plane<5?enc.data()+plane*4096+pos:tags.data()+(plane-5)*2048+pos;
            std::memcpy(dst,packed.data()+16*i,16);
        }
        for(int row=0;row<128;++row)for(int i=0;i<32;++i){
            for(int p=0;p<5;++p){
                const uint8_t read=enc[other_coef_index(row,i,p)+unsigned(p)*2048];
                assert(read==(row<64?uint8_t(lut[raw[row][i]][p]):0x53u));
                ++byte_checks;
            }
            const uint16_t read=get16(tags.data()+other_tag_index(row,i));
            if(row<64){
                const auto expected=raw[row][i];
                const auto reconstructed=raw_from_tag(read);
                assert(expected==reconstructed||((expected&127u)==0&&!reconstructed));
                assert(read==v73::tag(expected));
            }else assert(read==0xc6c6u);
            byte_checks+=2;
        }
    }
    unsigned prefixes=0;
    for(unsigned family=0;family<4;++family)for(int j=0;j<128;++j){
        uint32_t prev=0;
        for(int s=0;s<128;++s){
            Row a{},b{};
            for(unsigned i=0;i<32;++i){
                unsigned x=next(),y=next();
                if(family==1){x=126;y=126;}
                if(family==2&&s%2){x=(x&128)|(x&7);y=(y&128)|(y&15);}
                if(family==3){x=(i&1)?126:0;y=(i&1)?0:126;}
                a[i]=finite(x);b[i]=finite(y);
            }
            const auto want=oracle(a,b,prev);
            Row reconstructed{};
            for(unsigned i=0;i<32;++i)reconstructed[i]=raw_from_tag(v73::tag(a[i]));
            const auto got=real_v74(reconstructed,b,prev,j%64,64+s%64,lut);
            assert(got==want);
            prev=want;++prefixes;
        }
    }
    assert(offsets==3200&&prefixes==65536);
    std::printf("V75_PORTABLE native_A_bytes=%u fixed_global_records=%u async_16B_slots=%u tile_owners=32000 K32_prefixes=%u B_workspace_untouched=PASS\n",byte_checks,offsets,bank_coverage,prefixes);
}
