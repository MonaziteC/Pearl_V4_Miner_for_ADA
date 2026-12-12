// SPDX-License-Identifier: ISC
// Exact NVIDIA-PTX warp fragment lane/address mapping, not a GPU emulation/timer.
#include "../../kernels/ada_v70_matrix.h"
#include <cassert>
#include <cstdio>

int main() {
    unsigned stage_count=0, registers=0, phase_count=0, bank_legacy_two_way=0;
    uint32_t original[5][128][8], stored[5][128][8];
    for (int p=0; p<5; ++p) for(int r=0;r<128;++r) {
        unsigned seen=0;
        for(int t=0;t<8;++t) {
            const int addr=v70::stored_word(r,t);
            assert(!(seen&(1u<<addr)));
            seen|=1u<<addr;
            original[p][r][t]=uint32_t((p<<16)|(r<<8)|t);
            stored[p][r][addr]=original[p][r][t];++stage_count;
        }
        assert(seen==255u);
    }
    for (int type=0;type<2;++type)
    for (int p=0;p<5;++p) for(int base=type?64:0;base<(type?128:64);base+=16) {
        for(int j=0;j<4;++j) {
            unsigned banks=0,oldbanks[32]={};
            for(int g=0;g<8;++g) {
                const int provider=8*j+g;
                const int r=type?v70::bp_row(provider):v70::a_row(provider);
                const int h=type?v70::bp_half(provider):v70::a_half(provider);
                assert(r>=0&&r<16&&h>=0&&h<2);
                const int shifted=v70::stored_half(r,h);
                assert((shifted==0||shifted==16)&&!(shifted&15));
                for(int t=0;t<4;++t) {
                    // PTX ldmatrix: register j for lane 4*g+t is one 32-bit
                    // word from provider 8*j+g's 16-byte row address.
                    const int gotword=shifted/4+t;
                    const int rr=type?8*(j/2)+g:8*(j%2)+g;
                    const int wp=4*(type?(j%2):(j/2))+t;
                    assert(stored[p][base+r][gotword]==original[p][base+rr][wp]);
                    const auto newbank=uint32_t(((base+r)*8+gotword)&31);
                    assert(!(banks&(1u<<newbank)));banks|=1u<<newbank;
                    const int oldbank=((base+rr)*8+wp)&31;
                    ++oldbanks[oldbank];
                    ++registers;
                }
            }
            assert(banks==0xffffffffu);
            unsigned two=0;
            for(auto n:oldbanks){assert(n==0||n==2);two+=n==2;}
            assert(two==16);
            ++phase_count; ++bank_legacy_two_way;
        }
    }
    assert(stage_count==5120&&registers==5120&&phase_count==160);
    std::printf("V70_MATRIX_PORTABLE coeff_bytes=%u fragment_u32=%u exact_matrix_bank_phases=%u legacy_two_way=%u PASS\n",
                stage_count*4,registers,phase_count,bank_legacy_two_way);
}
