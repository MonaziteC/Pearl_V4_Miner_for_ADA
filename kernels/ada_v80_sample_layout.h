// SPDX-License-Identifier: ISC
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
namespace v80_readback {
constexpr unsigned m=1600,n=10240,k=4096,tile_cols=n/32,tiles=(m/16)*tile_cols;
constexpr std::size_t a_bytes=16u*k,b_bytes=32u*k,one=a_bytes+b_bytes,all=2u*one;
constexpr unsigned max_slots=8;
struct Span { std::size_t from,to,size;bool from_b; };
constexpr bool valid(uint32_t first,uint32_t second) {return first<tiles&&second<tiles;}
constexpr std::array<Span,4> spans(uint32_t first,uint32_t second) {
    return {{
        {std::size_t(first/tile_cols)*a_bytes,0,a_bytes,false},
        {std::size_t(first%tile_cols)*b_bytes,a_bytes,b_bytes,true},
        {std::size_t(second/tile_cols)*a_bytes,one,a_bytes,false},
        {std::size_t(second%tile_cols)*b_bytes,one+a_bytes,b_bytes,true}
    }};
}
}
