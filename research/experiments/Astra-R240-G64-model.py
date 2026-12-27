#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Run from a pinned V122 checkout with g++ and OpenMP. No GPU or network.
Count marked lanes and dots over the fixed fixture, not cycles or throughput.
"""
import hashlib
from pathlib import Path
import runpy
import platform
import subprocess
import tempfile

p=Path(__file__).with_name('Astra-R240-N9.py')
blobs=runpy.run_path(str(p))['BLOBS']
def pinned(path):
    b=Path(path).read_bytes()
    if hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()!=blobs[path]:
        raise ValueError('Input changed: '+path)
    return b.decode()

# Check permanent broadcast words against every cp.async destination.
used=set()
for tx in range(256):
    k=(tx&127)*16
    xy=k+((k&1024)>>6)+(tx>>7)*4160
    ww=xy+1024*(tx&2)
    ws=ww+64*(k&16)
    r=tx&63
    dp=(tx>>7)*4160+16*r+1024*(r&3)+48
    for a,n in [(xy,16),(xy+2080,16),(8320+ww,16),(16640+xy,16),(18720+xy,16),
                (8320+dp,4) if k&1024 else (8352+ws,16)]:
        assert not set(range(a,a+n))&used
        used.update(range(a,a+n))
assert len(used)==23040 and max(used)<24960
assert all(x not in used for i in (1024,2064) for x in range(i,i+16))
# Check the A fragment loads as well, with the frozen v70 lane equations.
read=set()
for tx in range(256):
    lane=tx&31
    a=16*((tx>>6)*16+(lane&15))+1024*(lane&3)+16*(lane>>4)
    for base in (a,a+32):
        read.update(range(base,base+16))
assert len(read)==4096 and read.issubset(used)
encoder=pinned('kernels/ada_v100_kernels.cuh')
probe=pinned('experiments/fp8/probe.cu')
scan=pinned('kernels/scan_v122.cu')
valuation=pinned('kernels/ada_v74_valuation.h')
def part(s,begin,end):
    a=s.index(begin)
    return s[a:s.index(end,a)]

cpp=r'''#include <cstdint>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cassert>
#include <omp.h>
#include <cmath>
#include <stdexcept>
#include <cstring>
#include "ada_v74_valuation.h"
#include "g64-model.h"
using namespace std;
using U=uint32_t;
struct alignas(64) Segment{
    int e[32],sm[32],u[32],mod[32]; U n,x,d,t;
};
vector<Segment> convert(vector<uint8_t>& data){
    vector<Segment> out(data.size()/32);
    for(size_t i=0;i<data.size();i++){
        auto& a=out[i/32];
        unsigned bit=1u<<(i%32),v=data[i],e=v>>3&15,z=v74::packed_valuation(v)&15;
        a.e[i%32]=(v&127)?(e?e:1):-100;
        a.sm[i%32]=((v&7)+(e?8:0))*(v&128?-1:1);
        int mag=abs(a.sm[i%32])<<(max(1u,e)-1);
        a.u[i%32]=(mag%8?0:(mag/8+120)/240)*(v&128?-1:1);
        a.mod[i%32]=mag&63;
        if(z>=4&&z<=9)a.n|=bit;
        if(z==4||z==10)a.x|=bit;
        if(z==4||z==5||z==10||z==11)a.d|=bit;
        if(z>0&&z<4)a.t|=bit;
    }
    return out;
}
inline U dotstep(const Segment& a,const Segment& b,U prev){
    int ep=prev?int((prev>>23)&255)-127:-139, anchor=ep;
#pragma omp simd reduction(max:anchor)
    for(int i=0;i<32;i++) anchor=max(anchor,a.e[i]+b.e[i]-14);
    U carry_sig=((prev&0x7fffff)|0x800000u)<<2;
    int c=prev && anchor-ep<32 ? int(carry_sig>>(anchor-ep)):0;
    int64_t sum=(prev>>31)?-c:c;
#pragma omp simd reduction(+:sum)
    for(int i=0;i<32;i++){
        int p=a.sm[i]*b.sm[i];
        int cutoff=anchor-a.e[i]-b.e[i]+14;
        U val=(U(abs(p))<<19)>>min(31,cutoff);
        sum+=p<0?-int(val):int(val);
    }
    if(!sum)return 0;
    U mag=abs(sum);
    int w=32-__builtin_clz(mag);
    U sig=w>24 ? mag>>(w-24):mag<<(24-w);
    return (sum<0?0x80000000u:0u)|(U(anchor+w-26+127)<<23)|(sig&0x7fffffu);
}
void count(vector<uint8_t>& aa,vector<uint8_t>& bb,int expected) {
    auto a=convert(aa),b=convert(bb);
    long long low=0,coarse=0,hi=0,both=0,any=0,assigned=0,locks=0;
#pragma omp parallel for schedule(dynamic,32) reduction(+:low,coarse,hi,both,any,assigned,locks)
    for(int tile=0;tile<32000;tile++){
        int col=(tile%320)*32, row=tile/320*16;
        bool badtile=false;
        for(int p=0;p<32;++p){
            unsigned l=0,h=0,early=0;
            for(int slot=0;slot<16;++slot){
                int r=row+(p>>2)+4*(slot&2), c=col+2*(p&3)+8*(slot>>2)+(slot&1);
                U prev=0;
                for(int s=0;s<128;++s){
                    const auto &x=a[r*128+s],&y=b[c*128+s];
                    int uu=0,m=0,grid=0;
#pragma omp simd reduction(+:uu) reduction(max:m) reduction(|:grid)
                    for(int k=0;k<32;k++){
                        uu+=x.u[k]*y.u[k];m=max(m,x.e[k]+y.e[k]);
                        grid|=x.mod[k]*y.mod[k];
                    }
                    if (uu< -32768 || uu>=32768)h|=1u<<slot;
                    if((grid&63)&&m<=27&&(prev&0x7fffffff)<(141u<<23))early|=1u<<slot;
                    if((grid&63)&&m<27&&(prev&0x7fffffff)<((140u<<23)+65536u))l|=1u<<slot;
                    prev=dotstep(x,y,prev);
                }
            }
            low+=!!l;coarse+=!!early;hi+=!!h;both+=(l&&h);any+=!!(l|h);
            assigned+=__builtin_popcount(l|h);
            badtile|=(l|h)!=0;
        }
        locks+=badtile;
    }
    assert(any==expected);
    printf("low=%lld coarse=%lld high=%lld both=%lld union=%lld bad_dots=%lld tiles=%lld\n",low,coarse,hi,both,any,assigned,locks);fflush(stdout);
}
// Cross-check the packing and signed reduction logic against group() on
// a separate full-length dot from every tile of each input distribution.
#include "encoder.h"
#include "Astra-R240-G64-test.h"
using namespace g64_test;
unsigned p8(uint8_t b){
    int e=b>>3&15;
    return (e?unsigned(((e-1)<<4) | 8 | (b&7)):unsigned(b&7))|((b&128)<<1);
}
unsigned repair(const uint8_t* x,const uint8_t* y,unsigned state) {
    unsigned a[32],b[32]; int ep[32];
    int ec=int((state>>23)&255u)-127;
    int anchor=state?ec:-139;
    for(int j=0;j<32;++j) {
        a[j]=p8(x[j]); b[j]=p8(y[j]);
        ep[j]=int((a[j]>>4)&15u)+int((b[j]>>4)&15u)-12;
        if((a[j]&15u)&&(b[j]&15u)) anchor=std::max(anchor,ep[j]);
    }
    unsigned plus=0,sub=0;
    for(int j=0;j<32;++j) {
        unsigned m=(a[j]&15u)*(b[j]&15u);
        unsigned v=(m<<19)>>std::min(31,std::max(0,anchor-ep[j]));
        if((a[j]^b[j])&256u) sub+=v; else plus+=v;
    }
    unsigned carry=state?(((state&0x7fffffu)|0x800000u)<<2)>>std::min(31,anchor-ec):0u;
    int64_t sum=int64_t(plus)-int64_t(sub)+((state>>31)?-int64_t(carry):int64_t(carry));
    if(!sum) return 0;
    uint32_t fp=word(float(sum));
    if(std::abs(double(real(fp)))>std::abs(double(sum))) --fp;
    return word(real(fp)*real(unsigned(anchor+102)<<23));
}

void boundary_tests(){
 Sample table[256]{};
 for(int v=0;v<256;v++) if((v&127)!=127) table[v]=decode(uint8_t(v));
 uint8_t x[32],y[32];
 Counts cnt; unsigned long long n=0;
 for(int a=0;a<256;++a) if((a&127)!=127)
 for(int b=0;b<256;++b) if((b&127)!=127)
 for(unsigned t=0;t<5;t++) {
    for(int j=0;j<32;j++) {
       x[j]=a; y[j]=b;
       if(t==1 && j) y[j]=0;
       if(t==2 && (j&1)) x[j]^=128;
       if(t==3 && (j%3==0)) x[j]^=128;
       if(t==4 && j>0) {
          x[j]=(j==1?0x7e:1);y[j]=(j==1?0x7e:1); if(j&1) y[j]^=128;
       }
    }
    for (int e : {-19,0,12,13,14,19,20,21,22,29}){
       for (unsigned sign=0;sign<2;++sign) {
          // The fast state is always an exact multiple of 2^-12 before the first exception.
          unsigned prev=e< -12 ? 0u : (sign<<31)|(unsigned(e+127)<<23);
          if(t==3 && e>=13) prev--;
          auto value=step(x,y,prev,table,cnt);
          assert(repair(x,y,prev)==value);
          ++n;
       }
    }
 }
 printf("K32 structure tests n=%llu direct=%u high=%u grid=%u PASS\n",n,cnt.direct,cnt.high,cnt.low);
}
int main(){
    boundary_tests();
#include "g64-fill.h"
    Sample table[256]{};
    for (int x=0; x<256; ++x) if ((x&127)!=127) table[x] = decode(uint8_t(x));
    for(int i=0;i<2;++i){
       auto &aa=i?ha_stress:ha_real, &bb=i?hb_stress:hb_real;
       unsigned nk=0,checked=0,fail=0,ng=0;
#pragma omp parallel for reduction(+:nk,checked,fail,ng) schedule(dynamic,32)
       for (int tile=0;tile<(int)TILES;++tile) {
          Counts cnt;
          unsigned p=(tile*79+tile/32*47)%512;
          auto* a=aa.data()+(tile/320*16+p/32)*K;
          auto* b=bb.data()+(tile%320*32+p%32)*K;
          unsigned prev=0;
          for(int k=0;k<K;k+=32){
              // Once marked, the narrow lane is discarded for the entire remaining K.
              unsigned h=(cnt.high+cnt.low) ? group(a+k,b+k,prev) : step(a+k,b+k,prev,table,cnt);
              unsigned r=repair(a+k,b+k,prev);
              fail+=r!=h;
              prev=r;
              ++nk;
          }
          checked+=cnt.direct;
          ng+=cnt.high+cnt.low;
       }
       printf("stress=%d tiles=%zu k32=%u marked_steps=%u direct_exact=%u repair_mismatches=%u\n",i,TILES,nk,ng,checked,fail);
       if(fail)return 1;
    }

    fflush(stdout);
    printf("regular ");count(ha_real,hb_real,35);
    printf("stress ");count(ha_stress,hb_stress,87841);
}'''
with tempfile.TemporaryDirectory() as tmp:
    td=Path(tmp)
    (td/'ada_v74_valuation.h').write_text(valuation)
    (td/'g64-model.h').write_text('#define HD\n'+part(probe,'struct Term {','HD inline uint32_t dot(')
                                 +part(scan,'struct XorShift32 {','struct NvmlHandle {'))
    (td/'g64-fill.h').write_text(part(scan,'    constexpr int M = 1600, N = 10240, K = 4096;',
                                        '    uint32_t hkey[8]'))
    (td/'encoder.h').write_text('#define V100_HD\nnamespace v100 {\n'+
         part(encoder,'V100_HD void encode_r240','// Asymmetric normal-only')+'}\n')
    name='Astra-R240-G64-test.h'
    (td/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (td/'count.cpp').write_text(cpp)
    simd=['-mprefer-vector-width=512'] if platform.machine()=='x86_64' else []
    subprocess.run(['g++','-O3','-march=native',*simd,'-std=c++17','-fopenmp','count.cpp','-o','count'],cwd=td,check=True)
    subprocess.run([str(td/'count')],cwd=td,check=True)
