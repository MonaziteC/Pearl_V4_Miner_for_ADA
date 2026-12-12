// SPDX-License-Identifier: ISC
#include "../../kernels/ada_v83_quant_route.h"
#include <cassert>
#include <cstdio>
#include <vector>
int main() {
    constexpr unsigned cells=v83q::a_rows*v83q::cols;
    std::vector<unsigned char> hits(cells,0);
    unsigned n=0, coins=0, tests=0;
    for(unsigned tile=0;tile<v83q::warp_tiles;++tile)for(unsigned h=0;h<2;++h)for(unsigned lane=0;lane<32;++lane) {
        const auto p=v83q::pair(tile,lane,h), owner=v83q::pair(tile,p.owner,h);
        assert(p.row<v83q::a_rows && p.col+1<v83q::cols && !(p.col&1u));
        assert(owner.row==p.row && owner.col==(p.col&~3u));
        assert(p.owner==lane-(lane%2) && (p.owner/4)==lane/4);
        const size_t pos=size_t(p.row)*v83q::cols+p.col;
        assert(hits[pos]++==0 && hits[pos+1]++==0); n+=2;
    }
    assert(n==cells);
    for(unsigned c=0;c<128;++c)for(unsigned low=0;low<256;++low) {
        assert(v83q::coin((c<<8)|low)==(c<112)); ++coins;
    }
    for(unsigned q=0;q<256;++q)for(unsigned gate=0;gate<256;++gate)for(unsigned exp=0;exp<16;++exp)
        for(unsigned choice=0;choice<2;++choice) {
            const auto legacy=(choice&&(q&127)<gate)?uint8_t((q&128)|(exp<<3)|(q&7)|1):uint8_t(q);
            assert(v83q::select(uint8_t(q),gate|(exp<<8),choice)==legacy); ++tests;
        }
    std::printf("V83_QUANT_ROUTE cells=%u coin=%u exact_byte_gate=%u PASS\n",n,coins,tests);
}
