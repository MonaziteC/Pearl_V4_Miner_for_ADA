#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Run from a pinned V122 checkout with g++ and OpenMP. No GPU or network.
Count warp replay iterations over the fixed fixture, not cycles or throughput.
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
#include "d14-model.h"
using namespace std;
using U=uint32_t;
struct alignas(64) Segment{
    int e[32],sm[32]; U n,x,d,t;
};
vector<Segment> convert(vector<uint8_t>& data){
    vector<Segment> out(data.size()/32);
    for(size_t i=0;i<data.size();i++){
        auto& a=out[i/32];
        unsigned bit=1u<<(i%32),v=data[i],e=v>>3&15,z=v74::packed_valuation(v)&15;
        a.e[i%32]=(v&127)?(e?e:1):-100;
        a.sm[i%32]=((v&7)+(e?8:0))*(v&128?-1:1);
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
    int sum=(prev>>31)?-c:c;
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
    long long old=0, fresh=0, oldgates=0,newgates=0, high=0, empty=0, rows=0, ext=0;
    const double start=omp_get_wtime();
    // One pair instruction covers 8 rows, each with 4 adjacent column pairs.
#pragma omp parallel for schedule(dynamic,16) reduction(+:old,fresh,oldgates,newgates,high,empty,rows,ext)
    for(int tile=0;tile<256000;tile++){
        int col=(tile%1280)*8, row=tile/1280*8;
        U p[64]={};
        for(int s=0;s<128;++s) {
            int n=0,f=0;
            bool hi=false;
            for(int g=0;g<8;++g) {
                auto& x=a[(row+g)*128+s];
                for(int t=0;t<8;t+=2) {
                    int n2=0,f2=0;
                    for(int j=0;j<2;j++){
                        auto& y=b[(col+t+j)*128+s];
                        U& prev=p[8*g+t+j];
                        int d=int((prev>>23)&255)-134;
                        hi|=d>=14;
                        U m=(x.n&y.n)|(d>=13?x.x&y.x:0);
                        U prevmask=d>=15?~(x.t|y.t):(d==14?(x.n&y.n)|((x.d&y.d)&(x.n|y.n)):m);
                        U extra=d>=15?~m:d==14?(x.d&y.d&(x.n|y.n)&~m):0;
                        U r=(prevmask&(prevmask-1))|x.t|y.t;
                        U q=(m&(m-1))|x.t|y.t|extra;
                        n2+=__builtin_popcount(r); f2+=__builtin_popcount(q);
                        ext+=d==14&&!m&&extra;
                        const auto z=dotstep(x,y,prev);
                        if(tile%257==0 && g==0 && t==0 && j==0)
                            assert(z==group(&aa[(row+g)*4096+32*s],&bb[(col+t+j)*4096+32*s],prev));
                        prev=z;
                    }
                    n=max(n,n2); f=max(f,f2);
                }
            }
            old+=n;fresh+=f; oldgates+=n>0;newgates+=(f>0||hi);
            high+=hi;empty+=(hi&&f==0);rows++;
        }
    }
    printf("warp_steps=%lld old=%lld fresh=%lld entry_old=%lld entry_new=%lld hi=%lld empty=%lld d14only=%lld elapsed=%.1fs\n",rows,old,fresh,oldgates,newgates,high,empty,ext,omp_get_wtime()-start);fflush(stdout);
}
int main(){
#include "d14-fill.h"
    printf("regular ");count(ha_real,hb_real);
    printf("stress ");count(ha_stress,hb_stress);
}'''
with tempfile.TemporaryDirectory() as tmp:
    td=Path(tmp)
    (td/'ada_v74_valuation.h').write_text(valuation)
    (td/'d14-model.h').write_text('#define HD\n'+part(probe,'struct Term {','HD inline uint32_t dot(')
                                 +part(scan,'struct XorShift32 {','struct NvmlHandle {'))
    (td/'d14-fill.h').write_text(part(scan,'    constexpr int M = 1600, N = 10240, K = 4096;',
                                        '    uint32_t hkey[8]'))
    (td/'count.cpp').write_text(cpp)
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','count.cpp','-o','count'],cwd=td,check=True)
    subprocess.run([str(td/'count')],cwd=td,check=True)
