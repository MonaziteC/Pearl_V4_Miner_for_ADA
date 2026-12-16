// V60 diagnostics: retain MODE18 and profile the exact packed K8 warp-uniform grid.
#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
#include "ada_v72_mode.h"
#include "ada_v73_mode.h"
#include "ada_v74_mode.h"
#include "ada_v75_mode.h"
#ifdef ADA_V79_LOCAL
#include "ada_v79_mode.h"
#endif
#if defined(ADA_V79_LOCAL) && defined(ADA_V82_B_PACK) && defined(ADA_A3_RTZ_LOWACC)
#include "ada_v74_valuation.h"
template<int rows,bool Band> __global__ void __maxnreg__(36) tri_pack(const uint8_t* raw,uint8_t* packed) {
    static_assert((rows==1600 || rows==10240) && Band);
    constexpr unsigned stride=11264, tags=6144, vmeta=10240;
    static_assert(vmeta+64*16==stride);
    // Launch exactly 256 threads * 6400 blocks A or 40960 blocks B.
    const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned chunk=tid>>3, part=tid&7;
    if(chunk>=rows*128u)return;
    const unsigned local=(chunk>>7)&63u;
    uint8_t* line=packed+((chunk>>13)*128u+(chunk&127u))*stride;
    const uint32_t word=__ldg(reinterpret_cast<const uint32_t*>(raw)+tid);
    uint64_t t=0;
    uint32_t vals[3]={};
#pragma unroll
    for(int i=0;i<4;++i){
        const uint8_t x=uint8_t(word>>(8*i));
        const int exp=(x>>3)&15, sh=max(exp,1)-1;
        const int m=(x&7)+(exp?8:0), sign=x&128?-1:1;
        // X is the positive magnitude in 2^-9 units. If not on
        // the 8-lattice, keep the original tag and replay it from zero.
        const int mag=m<<sh;
        const bool tiny=bool(mag&7);
        const int y=tiny?0:sign*(mag>>3);
        // Round to the nearest 240, ties away from zero. For finite
        // E4M3, |u|<=119, |v|<=120, |u-v|<=127. In particular above
        // 3840 the three positive bands of Y are 512*[8..15],
        // 1024*[8..15], 2048*[8..14]; their max |u-v| is 122/124/127.
        // B stores the negative so the third dot can start from VV.
        const int u=int((unsigned(tiny?0:mag>>3)+120u)/240u)*sign;
        const int v=y-240*u,w=rows==1600?u-v:v-u;
        // k'=max(sh,2), m'=m*2^min(sh,2); m' fits six bits and
        // m'*2^(k'-2) is still mag. BF16 biased exponent is
        // 8*k'-12+tiny. tiny implies k'=2, so it cannot set a
        // nonzero anchor band. Sign is payload bit 6, tiny bit 7.
        const int m2=m<<min(sh,2);
        const int tag=m?(max(sh-2,0)*1024+512+m2+(x&128?64:0)+(tiny?128:0)):0;
        t|=uint64_t(tag)<<(16*i);
        int d[3]={v,u,w};
#pragma unroll
        for(int p=0;p<3;++p) vals[p]|=uint32_t(uint8_t(d[p]))<<(8*i);
    }
    // Block-resident format, 11264 bytes per side per K32. The first
    // 4096 bytes are 64 complete V/U records, then 2048 bytes of W,
    // 4096 bytes of original BF16/replay tags and 1024 bytes of masks.
    // V/U and tags use the same four 16-row slabs; W uses two 32-row
    // slabs so every producer still stores an entire 32-byte sector.
    const unsigned start=4*part;
    const unsigned tr=(local>>2)|((local&3u)<<4);
    const unsigned wr=(local>>1)|((local&1u)<<5);
    *reinterpret_cast<uint32_t*>(line+64*tr+start)=vals[0];
    *reinterpret_cast<uint32_t*>(line+64*tr+32+start)=vals[1];
    *reinterpret_cast<uint32_t*>(line+4096+32*wr+start)=vals[2];
    *reinterpret_cast<uint64_t*>(line+tags+64*tr+2*start)=t;
    const uint32_t v=v74::packed_valuation(word);
    uint32_t planes[4];
#pragma unroll
    for(unsigned p=0;p<4;++p){
        uint32_t bits=v74::local_plane(v,p,part);
        bits|=__shfl_xor_sync(0xffffffffu,bits,4,8);
        bits|=__shfl_xor_sync(0xffffffffu,bits,2,8);
        bits|=__shfl_xor_sync(0xffffffffu,bits,1,8);
        planes[p]=bits;
    }
    // S1 sign plane: same 8-lane K32 order as the valuation planes.
    // All lanes participate, including before the part==0 writer.
    uint32_t signs=v74::local_plane(word,7u,part);
    signs|=__shfl_xor_sync(0xffffffffu,signs,4,8);
    signs|=__shfl_xor_sync(0xffffffffu,signs,2,8);
    signs|=__shfl_xor_sync(0xffffffffu,signs,1,8);
    if(!part){
        if constexpr(Band){
            const uint32_t a=planes[0],b=planes[1],c=planes[2],d=planes[3];
            // v74 stores min(ctz(X)+1,15) with 0 for either zero.
            const uint32_t tiny=(a|b)&~(c|d); // codes 1..3
            const uint32_t cross=(c^d)&((c|a)^b); // 4,5,9,10
            planes[0]=(c&~d)|(d&~(a|b|c)); // N: 4..8
            planes[1]=(c|d)&~(a&b&c&d);    // D': 4..14
            planes[2]=tiny|cross;           // Y
            planes[3]=signs;                // S, irrelevant at either zero
        }
#pragma unroll
        for(unsigned p=0;p<4;++p)*reinterpret_cast<uint32_t*>(line+vmeta+16*local+4*p)=planes[p];
    }
}
#endif
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,22,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,22,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,2>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,2>);
    if(!std::strcmp(name,"ada_scan32<4,2,22,false,6,false,-1,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,22,false,6,false,-1,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true,true,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true,true,true>);
    if(!std::strcmp(name,ADA_V72_FN))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,false,true>);
    if(!std::strcmp(name,ADA_V73_FN))
        return reinterpret_cast<const void*>(ada_scan32_v73<4,2,18,false,6,false,-1,false,true,true,false,false,true,true>);
    if(!std::strcmp(name,ADA_V74_FN))
        return reinterpret_cast<const void*>(ada_scan32_v74<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true>);
    if(!std::strcmp(name,"v74_valuation_pack"))return reinterpret_cast<const void*>(xplane74_pack);
#ifdef ADA_V79_LOCAL
#if defined(ADA_V82_B_PACK) && defined(ADA_A3_RTZ_LOWACC)
    if(!std::strcmp(name,"tri_z0_pack_a"))return reinterpret_cast<const void*>(tri_pack<1600,true>);
    if(!std::strcmp(name,"tri_z0_pack_b"))return reinterpret_cast<const void*>(tri_pack<10240,true>);
#if defined(ADA_A1_W96)
    if(!std::strcmp(name,"ADA_A1_W96_319"))
        return reinterpret_cast<const void*>(ada_scan32_v79_w96<6,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,319>);
#endif
#if defined(ADA_A1_W96_PHASE)
    if(!std::strcmp(name,"ADA_A1_W96_PHASE_319"))
        return reinterpret_cast<const void*>(ada_scan32_v79_w96_phase<6,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,319>);
#endif
    if(!std::strcmp(name,"A3_RTZ_V82_REFERENCE"))
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,63>);
#endif
    if(!std::strcmp(name,ADA_V79_FN)){
#if defined(ADA_V82_B_PACK)
#ifdef ADA_A3_RTZ_LOWACC
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,319>);
#else
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,63>);
#endif
#elif defined(ADA_V82_B_LUT)
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,31>);
#elif defined(ADA_V81_DESCENDING)
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,15>);
#elif defined(ADA_V80_SIGNED)
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,7>);
#else
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,3>);
#endif
    }
#endif
    if(!std::strcmp(name,ADA_V75_FN))
        return reinterpret_cast<const void*>(ada_scan32_v75<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true>);
    if(!std::strcmp(name,"v75_native_pack_a"))return reinterpret_cast<const void*>(xplane75_pack_a);
#ifdef ADA_V74_ABLATIONS
    if(!std::strcmp(name,"V74_NATIVE_VALUATION_ONLY"))
        return reinterpret_cast<const void*>(ada_scan32_v74<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,false>);
#endif
#ifdef ADA_V72_ABLATIONS
    if(!std::strcmp(name,"V72_NATIVE_PROOF_ONLY"))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,false,false>);
    if(!std::strcmp(name,"V72_NATIVE_QPAIR_ONLY"))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,false,true,false>);
    if(!std::strcmp(name,"V72_NATIVE_BOTH"))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,true,true>);
    if(!std::strcmp(name,"V71_NATIVE_BASELINE"))
        return reinterpret_cast<const void*>(ada_scan32_v71<4,2,18,false,6,false,-1,false,true,true,false,false,true,true>);
#endif
    if(!std::strcmp(name,"v71_exact_row_pack"))return reinterpret_cast<const void*>(xplane68_pack);
    if(!std::strcmp(name,"xplane64_pack"))return reinterpret_cast<const void*>(xplane64_pack);
    return nullptr;
}
