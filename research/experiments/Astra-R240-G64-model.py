#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Run from a pinned V122 checkout with g++ and OpenMP. No GPU or network.
Count marked lanes and dots over the fixed fixture, not cycles or throughput.
"""
import hashlib
from pathlib import Path
import runpy
import subprocess
import tempfile

p=Path(__file__).with_name('Astra-R240-N9.py')
blobs=runpy.run_path(str(p))['BLOBS']
def pinned(path):
    b=Path(path).read_bytes()
    if hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()!=blobs[path]:
        raise ValueError('Input changed: '+path)
    return b.decode()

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
void count(vector<uint8_t>& aa,vector<uint8_t>& bb) {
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
    printf("low=%lld coarse=%lld high=%lld both=%lld union=%lld bad_dots=%lld tiles=%lld\n",low,coarse,hi,both,any,assigned,locks);fflush(stdout);
}
int main(){
#include "g64-fill.h"
    printf("regular ");count(ha_real,hb_real);
    printf("stress ");count(ha_stress,hb_stress);
}'''
with tempfile.TemporaryDirectory() as tmp:
    td=Path(tmp)
    (td/'ada_v74_valuation.h').write_text(valuation)
    (td/'g64-model.h').write_text('#define HD\n'+part(probe,'struct Term {','HD inline uint32_t dot(')
                                 +part(scan,'struct XorShift32 {','struct NvmlHandle {'))
    (td/'g64-fill.h').write_text(part(scan,'    constexpr int M = 1600, N = 10240, K = 4096;',
                                        '    uint32_t hkey[8]'))
    (td/'count.cpp').write_text(cpp)
    subprocess.run(['g++','-O3','-march=native','-mprefer-vector-width=512','-std=c++17','-fopenmp','count.cpp','-o','count'],cwd=td,check=True)
    subprocess.run([str(td/'count')],cwd=td,check=True)
