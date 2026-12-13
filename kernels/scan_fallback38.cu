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

#if defined(ADA_A2_C3P831)
// Isolated 4x3 launch. The original 319 and 63 entries above/below retain
// their original source, ABI and launch dimensions. Same two tri_pack inputs.
// Exact NR+TN a2_tri: the only payload change is the B tag pitch for
// an even->odd row in the 24-row B window (400, not 1040).
#ifdef __CUDACC__
__device__ __forceinline__ void a2_c3p_pair(bool raw,bool early_hi,uint32_t da,uint32_t db,uint32_t oa,uint32_t ob,
    const ExpPlanes& ap,const ExpPlanes& bp0,const ExpPlanes& bp1,
    uint32_t x0,uint32_t x1,uint32_t& p0,uint32_t& p1,
    int32_t lo0,int32_t hi0,int32_t lo1,int32_t hi1) {
#ifdef __CUDA_ARCH__
    // The positive anchor exponent is 128+max(0,beta-19).
    // abs(prev/64) has exponent 121+floor(log2(abs(prev))) for a
    // nonzero official prefix prev. MAX yields E=128+d; BMSK.WRAP
    // takes E mod 32=d in [0,22] directly, including the zero-width case.
    // The full HMMA results are nonnegative. PRMT selects byte 3 and
    // byte 7 into the upper byte of each half; their sign extensions
    // supply two zero bytes. Shifting right by 3 cannot leak across
    // halves. Bits 26..30 supply the exact original anchor exponent.
    // Finite positive upper words sort as f16 in the same order as
    // unsigned codes. The lower e0 only needs 9 low bits: its bit 8
    // before adding 104 is the cleared sign of the lower half.
    // All higher bits vanish under <<23 or the BMSK.WRAP width mask.
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;":"=r"(pair):"r"(p0),"r"(p1));
    uint32_t e0,e1;
    if(raw){
        uint32_t tops,mx;
        asm("prmt.b32 %0,%1,%2,0x7f3b;":"=r"(tops):"r"(x0),"r"(x1));
        const uint32_t cut=(tops>>3)+0x40004000u;
        asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}"
            :"=r"(mx):"r"(pair),"r"(cut));
        if(early_hi){
            // ZH, j=0 q=2 only: finish both H4 high words before replay.
            // SHF.R inserts hi0/hi1 from bit 25/9 respectively. BMSK.WRAP
            // reads only bits 0..4; (e+104u)<<23 uses only bits 0..8.
            // The upper source never participates in a comparison or address.
            asm volatile("shf.r.clamp.b32 %0,%1,%2,7;"
                : "=r"(e0) : "r"(mx),"r"(uint32_t(hi0)));
            asm volatile("shf.r.clamp.b32 %0,%1,%2,23;"
                : "=r"(e1) : "r"(mx),"r"(uint32_t(hi1)));
        } else {
            e0=mx>>7;
            e1=mx>>23;
        }
    } else {
        e0=__float_as_uint(fmaxf(fabsf(__uint_as_float(p0)),__uint_as_float(x0)))>>23;
        e1=__float_as_uint(fmaxf(fabsf(__uint_as_float(p1)),__uint_as_float(x1)))>>23;
    }
    // S1-C2: keep only the converted prefix and clip per column across
    // replay. Compared to (E-152u)<<23, (E+104u)<<23 differs by
    // 0x80000000 modulo 2^32. Subtraction thus flips only the sign
    // of the adjusted FP32 operand. Its magnitude is below 2^26,
    // so signed truncation gives -j, including zero for either input zero.
    uint32_t clip0,clip1;
    int32_t pre0,pre1;
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip0) : "r"(e0));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre0) : "f"(__uint_as_float(p0-((e0+104u)<<23))));
    asm volatile("bmsk.wrap.b32 %0,0,%1;" : "=r"(clip1) : "r"(e1));
    asm volatile("cvt.rzi.s32.f32 %0,%1;" : "=r"(pre1) : "f"(__uint_as_float(p1-((e1+104u)<<23))));
    uint32_t m0,m1;
    a2_tri_pending_pair(ap,bp0,bp1,pair,m0,m1);
    // T = Y & ~D'. Non-tiny bits already contain the full product
    // in the three projections. Peel one per column where possible;
    // the original replay still handles all remaining bits, including T.
    const uint32_t ta=ap.b[2]&~ap.b[1];
    m0=a2_s1_peel(m0,ta|(bp0.b[2]&~bp0.b[1]),ap.b[3],bp0.b[3],clip0,lo0);
    m1=a2_s1_peel(m1,ta|(bp1.b[2]&~bp1.b[1]),ap.b[3],bp1.b[3],clip1,lo1);
    // Each tag uses 512 + 1024*s plus a payload <=252. Two payloads
    // add without a carry. For zero tags m' is zero; the PTX shift is
    // defined even when the unsigned exponent subtraction wraps.
    // Tiny operands have zero projection, so add the exact clipped product;
    // all other operands only need the (negative) discarded residue.
    // The most significant bit of m0|m1 occurs in max(m0,m1).
    // Each column still clears its own top set bit in descending order.
    while(m0|m1){
        asm volatile(
          "{\n\t"
          ".reg .pred choose,neg,tiny;\n\t"
          ".reg .u32 clip,idx,aptr,bptr,at,bt,sh,z,clear,tmp,aa,bb,p,q,sgn,rr;\n\t"
          "setp.gt.u32 choose,%1,%0;\n\t"
          "selp.b32 clip,%7,%6,choose;\n\t"
          "bfind.u32 idx,%8;\n\t"
          "bmsk.clamp.b32 clear,0,idx;\n\t"
          "mad.lo.u32 aptr,idx,2,%4;\n\t"
          "mad.lo.u32 bptr,idx,2,%5;\n\t"
          "@choose add.u32 bptr,bptr,400;\n\t"
          "add.u32 aptr,aptr,%9;ld.shared.u16 at,[aptr];\n\t"
          "add.u32 bptr,bptr,%10;ld.shared.u16 bt,[bptr];\n\t"
          "@choose and.b32 %1,%1,clear;\n\t"
          "@!choose and.b32 %0,%0,clear;\n\t"

          "add.u32 sh,at,bt;\n\t"
          "add.u32 sh,sh,-1024;\n\t"
          "shr.u32 sh,sh,10;\n\t"
          "setp.eq.s32 neg,0,0; lop3.and.b32 _|neg,at,bt,64,0x28,neg;\n\t"
          "and.b32 aa,at,63;\n\t"
          "and.b32 bb,bt,63;\n\t"
          "mul.lo.s32 p,aa,bb;\n\t"
          "setp.eq.s32 tiny,0,0; lop3.and.b32 _|tiny,at,bt,128,0xa8,tiny;\n\t"
          "shl.b32 p,p,sh;\n\t"
          "lop3.b32 z,p,clip,0,0x30;\n\t"
          "@!tiny sub.u32 z,z,p;\n\t"
          "@neg neg.s32 z,z;\n\t"
          "@choose add.u32 %3,%3,z;\n\t"
          "@!choose add.u32 %2,%2,z;\n\t"
          "}"
          : "+r"(m0),"+r"(m1),"+r"(lo0),"+r"(lo1)
          : "r"(da),"r"(db),"r"(clip0),"r"(clip1),"r"(m0|m1),"r"(oa),"r"(ob)
          : "memory");
    }
    p0=a2_tri_end(lo0,hi0,pre0,clip0);
    p1=a2_tri_end(lo1,hi1,pre1,clip1);
#endif
}
#endif

namespace c3p831 {
// R2: Zi = Di together with the shared middle [4224,6144).
// D0 and D1 are disjoint 4224-byte B slots. F always holds strip 0.
constexpr unsigned Z0=0, Z1=4224, D0=0, D1=6144, F=10368;
constexpr unsigned P0=14592, P1=19776, Bytes=24960;
static_assert(D0==Z0 && Z1==D0+4224 && D1==Z0+6144 &&
              F==Z1+6144 && F==D1+4224 && P0-F==4224 &&
              P1-P0==5184 && Bytes-P1==5184);
struct Panel { unsigned row,col; };
__device__ __forceinline__ Panel panel(unsigned id) {
    if(id<1391u)return {id%13u,id/13u};
    const unsigned rev=2674u-id;
    return {24u-rev%12u,rev/12u};
}
__device__ __forceinline__ unsigned tr(unsigned r){return (r>>2)+16*(r&3);}
__device__ __forceinline__ unsigned wr(unsigned r){return (r>>1)+32*(r&1);}
__device__ __forceinline__ unsigned tag_a(unsigned r){return 16*r+1024*(r&3);}
__device__ __forceinline__ unsigned tag_b(unsigned r){return 16*r+384*(r&3);}
__device__ __forceinline__ unsigned mask_b(unsigned r){
    // The first three records occupy the holes in the 24-row tag image.
    return 16*r+384*(r<3u?r+1u:4u);
}
template<unsigned H>
__device__ __forceinline__ unsigned proj(unsigned r,unsigned h){
    return 32*((r>>1)+(H/2)*(r&1))+16*(h^(r&1));
}
__device__ __forceinline__ unsigned pack_word(unsigned v){
    unsigned w;
    asm volatile("mov.u32 %0,%1;" : "=r"(w) : "r"(v));
    return w;
}
__device__ __forceinline__ unsigned b_copy(unsigned tx,unsigned col){
    if(tx>=264u)return 0x80000000u;
    // The source for each j is the same packed record plus 128*j.
    unsigned r,h=0,p=0,dst;
    if(tx<144u){
        p=tx/48u;
        const unsigned z=(tx%48u)>>1;
        r=2*(z%12u)+z/12u;
        h=tx&1;
        dst=1920u+768*p+proj<24>(r,h);
    }else if(tx<240u){
        const unsigned z=(tx-144u)>>2;
        r=4*(z%6u)+z/6u;
        h=tx&3;
        dst=tag_b(r)+16*h;
    }else{
        r=tx-240u;
        dst=mask_b(r);
    }
    // Last panel: keep all 12 warps active. Slice 320 aliases slice 319
    // here only; the unaliased output coordinate is checked after Fold.
    const unsigned c=3*col+(r>>3),slice=c<320u?c:319u;
    const unsigned row=32*(slice&1)+(r&7);
    const unsigned src=tx<144u?(p==2?4096u+32*wr(row)+16*h:64*tr(row)+32*p+16*h):
                       tx<240u?6144u+64*tr(row)+16*h:10240u+16*row;
    return pack_word(((11u*(slice>>1))<<20)|((src>>4)<<10)|(dst>>4));
}
__device__ __forceinline__ unsigned matrix_word(unsigned warp,unsigned vl){
    const unsigned ra=16*(warp/3)+(vl&15),rb=8*(warp%3)+(vl&7);
    const unsigned ha=vl>>4,hb=(vl>>3)&1;
    const unsigned q=proj<64>(ra,ha),qb=proj<24>(rb,hb);
    // V has an extra row bit at bit 11, U flips bit 5, W discards bit 11.
    const unsigned qa=q+((q&32u)<<6);
    const unsigned ta=tag_a(ra)+16*ha,tb=tag_b(rb)+16*hb;
    return pack_word(((qa>>4)<<22)|((qb>>4)<<16)|((ta>>4)<<7)|(tb>>4));
}
__device__ __forceinline__ unsigned replay_word(unsigned warp,unsigned vl){
    const unsigned ra=16*(warp/3)+(vl>>2),rb=8*(warp%3)+2*(vl&3);
    return pack_word(((tag_a(ra)>>4)<<21)|((tag_b(rb)>>4)<<14)|
                     ((mask_b(rb)>>4)<<7)|(mask_b(rb+1)>>4));
}
__device__ __forceinline__ void copy_a(unsigned z,unsigned p,const uint8_t* a,unsigned s){
    // Read the two launch indices at the only A producer boundary.
    // No per-lane A descriptor or decoded A address has to cross j0..2.
    unsigned tx,cta;
    asm volatile("mov.u32 %0, %%tid.x;mov.u32 %1, %%ctaid.x;"
        :"=r"(tx),"=r"(cta)::"memory");
    const unsigned t=tx>>6;
    const unsigned src=(panel(cta).row*128u+s)*11264u+16u*tx;
    // V/U: tx=4*tr+2*plane+half, t=row%4. W: tx=256+2*wr+half.
    // Tags: tx=4*tr+quarter. M: tx=256+row, t=4.
    v75_copy(z+16u*(tx^(t&3u)),a+src);
    if(tx<320u)v75_copy(p+16u*(tx+t),a+(src+6144u));
}
template<unsigned J>
__device__ __forceinline__ void copy_b(unsigned bank,const uint8_t* b,unsigned desc,unsigned s){
    const unsigned src=((desc>>20)<<17)+((desc>>6)&0x3ff0u);
    if(!(desc>>31))v75_copy(bank+16*(desc&511u),b+(src+11264u*s+128u*J));
}
__device__ __forceinline__ void publish(){
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
}
__device__ __forceinline__ void commit(){
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ ExpPlanes mask(unsigned addr){
    ExpPlanes meta;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(meta.b[0]),"=r"(meta.b[1]),"=r"(meta.b[2]),"=r"(meta.b[3])
        : "r"(addr) : "memory");
    meta.nz=0;
    return meta;
}
} // namespace c3p831

template<int ARM>
__global__ __launch_bounds__(384,2) void ada_scan32_c3p(
    const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,
    const Meta15* am,const Meta15* bm,const uint64_t*,int m,int n,int k,
    const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,
    uint32_t* digests,WarpStats32*,uint32_t*) {
    using namespace c3p831;
    static_assert(ARM==831);
    if(m!=1600||n!=10240||k!=4096||blockDim.x!=384||gridDim.x!=2675||
       blockDim.y!=1||blockDim.z!=1||gridDim.y!=1||gridDim.z!=1)return;
    __shared__ __align__(128) uint8_t shared_bank[Bytes];
    const unsigned bank=v75_shared(shared_bank);
    const unsigned tx=threadIdx.x,lane=tx&31,warp=tx>>5;
    const auto tile=panel(blockIdx.x);
    const auto* a=reinterpret_cast<const uint8_t*>(am);
    const auto* b=reinterpret_cast<const uint8_t*>(bm);
    const unsigned cb=b_copy(tx,tile.col);
    const unsigned mat=matrix_word(warp,lane),rp=replay_word(warp,lane);
    uint32_t prev[4][4]={};

    // Prime exactly one A and B strip 0. Every commit and publication
    // is CTA-uniform, including the all-predicated-off copy groups.
    copy_a(bank+Z0,bank+P0,a,0);
    copy_b<0>(bank+F,b,cb,0);
    commit();
#pragma unroll 1
    for(unsigned s=0;s<128u;++s){
        const unsigned p=bank+((s&1)?P1:P0),np=bank+((s&1)?P0:P1);
        const unsigned nd=bank+((s&1)?D0:D1);
        // S0: Zi contains A.Q; F contains B0. j3 released D!i and P!i.
        publish();
        copy_b<1>(nd,b,cb,s);
        copy_b<2>(np,b,cb,s);
        commit();
        AFrag aq[5];
        unsigned a_tag=0;
#pragma unroll
        for(int j=0;j<4;++j){
            if(j==1){
                // S1: j0 has captured the five A fragments and released Di/F.
                publish();
                copy_b<3>(bank+((s&1)?D1:D0),b,cb,s);
                if(s<127u)copy_b<0>(bank+F,b,cb,s+1);
                commit();
            }
            if(j==3){
                // S2: B1 and B2 are dead, including both replay queues.
                publish();
                if(s<127u){
                    // Z!i reclaims D!i plus the idle middle. Di still holds B3.
                    copy_a(bank+((s&1)?Z0:Z1),np,a,s+1);
                    commit();
                }
            }
            const unsigned y=j==0?bank+F:j==1?nd:j==2?np:bank+((s&1)?D1:D0);
            float anchors[4]={};
            int vv[4]={},uu[4]={},mm[4]={};
            auto project=[&](auto plane,int (&d)[4]){
                constexpr unsigned z=decltype(plane)::value;
                if(j==0){
                    // R3: Zi and bank are 64B aligned. V duplicates bit 5
                    // in bit 11; remove it from this window's V address.
                    const unsigned va=bank+((s&1)?Z1:Z0)+((mat>>18)&0xff0u);
                    if constexpr(z==2){
                        unsigned wa;
                        asm volatile("{ .reg .b32 d; and.b32 d,%1,32; mad.lo.s32 %0,d,-64,%1; }"
                            : "=r"(wa) : "r"(va));
                        aq[z]=v70_a_matrix<4096>(wa);
                    }else aq[z]=v70_a_matrix<0>(va^(32u*z));
                }
                const BFrag f=v73_bsingle(y+1920+768*z+((mat>>12)&0x3f0u));
                adj_mma8(aq[z],f,d);
            };
            auto anchor=[&](auto level){
                constexpr unsigned z=decltype(level)::value;
                if(j==0)aq[z+3]=v70_a_matrix<32*z>(p+((mat>>3)&0x1ff0u));
                const BFrag f=v73_bsingle(y+16*(mat&127u)+32*z);
                v73_hmma(aq[z+3],f,anchors);
            };
            anchor(V70Plane<0>{});anchor(V70Plane<1>{});
            project(V70Plane<0>{},vv);project(V70Plane<1>{},uu);
#pragma unroll
            for(int i=0;i<4;i++)mm[i]=vv[i];
            project(V70Plane<2>{},mm);
#pragma unroll
            for(int i=0;i<4;++i)
                asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
            const auto bp0=c3p831::mask(y+((rp>>3)&0x7f0u));
            const auto bp1=c3p831::mask(y+16*(rp&127u));
            const unsigned mp=p+((rp>>17)&0x3f0u),rb=(rp>>10)&0x7f0u;
            if(j==0){
                // Pi is 64B aligned. Recreate the tag's 1024*(row&3)
                // from the current mask-row address once per K32.
                asm volatile("{ .reg .b32 d; and.b32 d,%1,48; mad.lo.s32 %0,d,64,%1; }"
                    : "=r"(a_tag) : "r"(mp));
            }
#pragma unroll
            for(int q=0;q<4;q+=2){
                const bool use_xh=(j==3||q==2);
                uint32_t x0=use_xh?__float_as_uint(anchors[q]):(__float_as_uint(anchors[q])>>3)|(1u<<30);
                uint32_t x1=use_xh?__float_as_uint(anchors[q+1]):(__float_as_uint(anchors[q+1])>>3)|(1u<<30);
                a2_c3p_pair(use_xh,j==0&&q==2,a_tag,y+rb,q*64u,0u,
                    c3p831::mask(mp+4160+q*64u),bp0,bp1,x0,x1,
                    prev[j][q],prev[j][q+1],64*vv[q],mm[q],64*vv[q+1],mm[q+1]);
            }
        }
    }
    // End of the last j3. No later use of shared storage; no commit is pending.
#pragma unroll
    for(int j=0;j<4;++j){
#pragma unroll
        for(int q=0;q<4;++q)prev[j][q]=__float_as_uint(__uint_as_float(prev[j][q])*0x1p6f);
    }
    const int t=int(lane&3);
    uint32_t lo=0,hi=0;
#pragma unroll
    for(int j=0;j<4;++j)for(int v=0;v<4;++v){
        if(t==v){lo=scan_fold21(scan_fold21(lo,prev[j][0]),prev[j][1]);hi=scan_fold21(scan_fold21(hi,prev[j][2]),prev[j][3]);}
        lo=__shfl_sync(0xffffffffu,lo,v,4);hi=__shfl_sync(0xffffffffu,hi,v,4);
    }
    uint32_t words[16];
#pragma unroll
    for(int i=0;i<8;++i){words[i]=__shfl_sync(0xffffffffu,lo,4*i);words[8+i]=__shfl_sync(0xffffffffu,hi,4*i);}
    if(lane==0){
        unsigned cta,tid;
        asm volatile("mov.u32 %0, %%ctaid.x;mov.u32 %1, %%tid.x;"
            :"=r"(cta),"=r"(tid)::"memory");
        const auto out=panel(cta);
        const unsigned out_r=4*out.row+(tid/32u)/3u,out_c=3*out.col+(tid/32u)%3u;
        if(out_c<320u){
            uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
            const size_t id=size_t(out_r)*320u+out_c;
            if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
            bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
            if(ok){uint32_t i=atomicAdd(count,1u);if(i<32000u)hits[i]=(out_r<<16)|out_c;}
        }
    }
}
#endif // ADA_A2_C3P831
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
#ifdef ADA_A2_C3P831
    if(!std::strcmp(name,"A2_C3P_831"))
        return reinterpret_cast<const void*>(ada_scan32_c3p<831>);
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
