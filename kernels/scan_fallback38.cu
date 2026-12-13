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
#if defined(ADA_A2_S2Z2)
// 832 is opt-in. Never replace or redirect the 319 / 63 entry points.
namespace s2z832 {
static_assert(v75::nr==25 && v75::nc==160 && v75::blocks==4000);
constexpr unsigned Bytes=24960, Line=11264;
static_assert(Bytes==6*4160 && Line==64*(32*3+64+16));

__device__ __forceinline__ v75::Tile panel(unsigned id){
    if(id<2080u)return v75::Tile{id%13u,id/13u};
    const unsigned rev=3999u-id;
    return v75::Tile{24u-rev%12u,rev/12u};
}
__device__ __forceinline__ unsigned keep(unsigned v){
    unsigned w;
    asm volatile("mov.u32 %0,%1;" : "=r"(w) : "r"(v));
    return w;
}
__device__ __forceinline__ unsigned row_offset(unsigned r){
    return 16u*r+1024u*(r&3u);
}
// Two descriptors, all fields unsigned; src and dst are aligned to 16.
// p4: [0:10] dst/16, [11:19] src/16, [20:27] col, 31 inactive.
// B VU (tx 0..127) and W (128..191): skip the high 16 of
// every 32 packed records. For X, add 256 to BOTH src and dst.
__device__ __forceinline__ unsigned desc4(unsigned tx,unsigned col){
    const unsigned u=16u*tx,src=u+(u&0xf00u);
    const unsigned dst=4160u+src+16u*((src>>10)&3u)
                      +(tx>=128u?4224u+1024u*(tx&2u):0u);
    return keep((dst>>4)|(src<<7)|(col<<20)|(tx>=192u?0x80000000u:0u));
}
// p5: [0:10] dst/16, [11:20] src/16, [21:25] row, [30:31] tx/64.
// 128 A.W, 64 A.M, 64 B.M. Only B.M uses the B source.
__device__ __forceinline__ unsigned desc5(unsigned tx,unsigned row){
    const unsigned u=16u*tx,r=tx&63u;
    const unsigned src=tx<128u?4096u+u:10240u+16u*r;
    const unsigned dst=8320u+(tx<128u?u+16u*(tx>>6)+1024u*(tx&2u)
                          :row_offset(r)+32u+(tx>=192u?4160u:0u));
    return keep((dst>>4)|(src<<7)|(row<<21)|((tx>>6)<<30));
}
__device__ __forceinline__ void issue_y(unsigned bank,const uint8_t* a,const uint8_t* b,
                                       unsigned s,unsigned p4,unsigned p5){
    // Localize the Y decode: a single descriptor instead of row/src/dst/u/d.
    // src >= 4096, so unsigned p5 >= 0x80000 > every issued s (0..127).
    unsigned late;
    asm volatile("max.u32 %0,%1,%2;" : "=r"(late) : "r"(p5),"r"(s));
    const uint8_t* ap=a+(((late>>21)&31u)*128u+s)*Line;
    const uint8_t* bp=b+(((p4>>20)&255u)*128u+s)*Line;
    // Both W and M have src mod 1024 = 16*(tx%64).
    const unsigned k=late>>30,src=(late>>7)&0x3ff0u,lo=src&0x3f0u;
    const unsigned u=1024u*k+lo,d=bank+1040u*k+lo;
    v75_copy(d,ap+u);
    v75_copy(d+16640u,ap+6144u+u);
    v75_copy(d+20800u,bp+6144u+u);
    if(!(p4>>31))v75_copy(bank+16u*(p4&2047u),bp+((p4>>7)&0x1ff0u));
    v75_copy(bank+16u*(late&2047u),((p4>>31)?bp:ap)+src);
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ void issue_x(unsigned bank,const uint8_t* b,unsigned s,unsigned p4){
    if(!(p4>>31)){
        const uint8_t* bp=b+(((p4>>20)&255u)*128u+s)*Line;
        v75_copy(bank+256u+16u*(p4&2047u),bp+256u+((p4>>7)&0x1ff0u));
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ void publish(){
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
}
__device__ __forceinline__ ExpPlanes planes(unsigned addr){
    ExpPlanes meta;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(meta.b[0]),"=r"(meta.b[1]),"=r"(meta.b[2]),"=r"(meta.b[3])
        : "r"(addr) : "memory");
    meta.nz=0;
    return meta;
}

// For j2/3 only: split a2_tri immediately before a2_tri_end. No
// early_hi in either strip. Start low at 0; supply 64*VV after X.
struct Held { int32_t corr,pre; uint32_t clip; };
static_assert(sizeof(Held)==12);
__device__ __forceinline__ void defer_pair(bool raw,uint32_t da,uint32_t db,uint32_t oa,uint32_t ob,
    const ExpPlanes& ap,const ExpPlanes& bp0,const ExpPlanes& bp1,
    uint32_t x0,uint32_t x1,uint32_t p0,uint32_t p1,Held& left,Held& right){
#ifdef __CUDA_ARCH__
    int32_t lo0=0,lo1=0;
    uint32_t pair;
    asm("prmt.b32 %0,%1,%2,0x7632;":"=r"(pair):"r"(p0),"r"(p1));
    uint32_t e0,e1;
    if(raw){
        uint32_t tops,mx;
        asm("prmt.b32 %0,%1,%2,0x7f3b;":"=r"(tops):"r"(x0),"r"(x1));
        const uint32_t cut=(tops>>3)+0x40004000u;
        asm("{.reg .b32 mag; abs.f16x2 mag,%1; max.f16x2 %0,mag,%2;}"
            :"=r"(mx):"r"(pair),"r"(cut));
        e0=mx>>7;
        e1=mx>>23;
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
          "@choose add.u32 bptr,bptr,1040;\n\t"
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
    left=Held{lo0,pre0,clip0};
    right=Held{lo1,pre1,clip1};
#endif
}
__device__ __forceinline__ uint32_t finish(int vv,int high,const Held& h){
#ifdef __CUDA_ARCH__
    // |corr|<=32*60*229376+(2^22-1); |64*VV+corr|<=474087423.
    return a2_tri_end(64*vv+h.corr,high,h.pre,h.clip);
#else
    return 0;
#endif
}
} // namespace s2z832

template<int ARM>
__global__ __launch_bounds__(256,3) void ada_scan32_s2z(
    const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,
    const Meta15* am,const Meta15* bm,const uint64_t*,int m,int n,int k,
    const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,
    uint32_t* digests,WarpStats32*,uint32_t*) {
    static_assert(ARM==832);
    if(m!=1600||n!=10240||k!=4096||blockDim.x!=256||gridDim.x!=4000||
       blockDim.y!=1||blockDim.z!=1||gridDim.y!=1||gridDim.z!=1)return;
    __shared__ __align__(128) uint8_t shared_bank[s2z832::Bytes];
    const unsigned bank=v75_shared(shared_bank);
    const auto* a=reinterpret_cast<const uint8_t*>(am);
    const auto* b=reinterpret_cast<const uint8_t*>(bm);
    const unsigned tx=threadIdx.x,lane=tx&31u,wr=tx>>6,wc=(tx>>5)&1u;
    const auto tile=s2z832::panel(blockIdx.x);
    const unsigned p4=s2z832::desc4(tx,tile.col),p5=s2z832::desc5(tx,tile.row);
    const unsigned qa0=16u*(16u*wr+v70::a_row(lane)+v70::a_half(lane))+1024u*(lane&3u);
    const unsigned qb0=16u*(32u*wc+(lane&7u)+((lane>>3)&1u))+1024u*(lane&3u);
    const unsigned mat=s2z832::keep((qa0<<19)|(qb0<<10));
    const unsigned da0=s2z832::keep(bank+16640u+s2z832::row_offset(16u*wr+(lane>>2)));
    const unsigned db0=s2z832::keep(bank+20800u+s2z832::row_offset(32u*wc+2u*(lane&3u)));
    uint32_t prev[4][4]={};

    // Y: all A, all B tags/masks and B V/U/W for j0/1 (1216 records).
    // X: just B V/U/W for j2/3 (192 records). No double-buffered tile.
    s2z832::issue_y(bank,a,b,0,p4,p5);
#pragma unroll 1
    for(unsigned s=0;s<128u;++s){
        s2z832::publish(); // Y(s) ready, all readers of X(s-1) retired.
        s2z832::issue_x(bank,b,s,p4);
        const unsigned qa=(mat>>19)&0x1ff0u,qb=(mat>>10)&0xff0u;
        const unsigned av=bank+qa,bv=bank+4160u+qb;
        const unsigned aw=bank+8320u+qa,bw=bank+12480u+qb;
        const unsigned tag_a=bank+16640u+qa,tag_b=bank+20800u+qb;
        constexpr unsigned delta=8352u-16640u;
        AFrag aq[5];
        s2z832::Held held[2][4];
        auto projections=[&](auto strip,int (&vv)[4],int (&mm)[4]){
            constexpr int j=decltype(strip)::value;
            int uu[4]={};
            auto project=[&](auto plane,int (&d)[4]){
                constexpr int z=decltype(plane)::value;
                if constexpr(j==0)aq[z]=v70_a_matrix<z==2?0:32*z>(z==2?aw:av);
                const BFrag f=v73_bsingle((z==2?bw:bv+32*z)+128*j);
                adj_mma8(aq[z],f,d);
            };
            project(V70Plane<0>{},vv);project(V70Plane<1>{},uu);
#pragma unroll
            for(int i=0;i<4;++i)mm[i]=vv[i];
            project(V70Plane<2>{},mm);
#pragma unroll
            for(int i=0;i<4;++i)
                asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
        };
        auto on_y=[&](auto strip){
            constexpr int j=decltype(strip)::value;
            float anchors[4]={};
            auto anchor=[&](auto level){
                constexpr int z=decltype(level)::value;
                if constexpr(j==0)aq[z+3]=v70_a_matrix<32*z>(tag_a);
                const BFrag f=v73_bsingle(tag_b+128*j+32*z);
                v73_hmma(aq[z+3],f,anchors);
            };
            anchor(V70Plane<0>{});anchor(V70Plane<1>{});
            int vv[4]={},mm[4]={};
            if constexpr(j<2)projections(strip,vv,mm);
            const auto bp0=s2z832::planes(db0+j*128u+delta);
            const auto bp1=s2z832::planes(db0+j*128u+1040u+delta);
#pragma unroll
            for(int q=0;q<4;q+=2){
                const bool use_xh=(j==3||q==2);
                uint32_t x0=use_xh?__float_as_uint(anchors[q]):(__float_as_uint(anchors[q])>>3)|(1u<<30);
                uint32_t x1=use_xh?__float_as_uint(anchors[q+1]):(__float_as_uint(anchors[q+1])>>3)|(1u<<30);
                const auto ap=s2z832::planes(da0+q*64u+delta);
                if constexpr(j<2){
                    a2_tri(use_xh,j==0&&q==2,da0,db0,q*64u,j*128u,ap,bp0,bp1,x0,x1,
                           prev[j][q],prev[j][q+1],64*vv[q],mm[q],64*vv[q+1],mm[q+1]);
                }else{
                    s2z832::defer_pair(use_xh,da0,db0,q*64u,j*128u,ap,bp0,bp1,x0,x1,
                        prev[j][q],prev[j][q+1],held[j-2][q],held[j-2][q+1]);
                }
            }
        };
        on_y(V70Plane<0>{});on_y(V70Plane<1>{});
        on_y(V70Plane<2>{});on_y(V70Plane<3>{});
        s2z832::publish(); // X(s) ready; all Y reads, even sparse tag loads, retired.
        if(s<127u)s2z832::issue_y(bank,a,b,s+1u,p4,p5);
        // Only register A fragments from j0 and this window's X are used.
        auto on_x=[&](auto strip){
            constexpr int j=decltype(strip)::value;
            int vv[4]={},mm[4]={};
            projections(strip,vv,mm);
#pragma unroll
            for(int i=0;i<4;++i)prev[j][i]=s2z832::finish(vv[i],mm[i],held[j-2][i]);
        };
        on_x(V70Plane<2>{});on_x(V70Plane<3>{});
    }
    // X(127) has been published and consumed. Y(128) is never issued.
#pragma unroll
    for(int j=0;j<4;++j){
#pragma unroll
      for(int q=0;q<4;++q) prev[j][q]=__float_as_uint(__uint_as_float(prev[j][q])*0x1p6f);
    }
    const int t=int(lane&3u);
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
        uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
        unsigned cta,tid;
        asm volatile("mov.u32 %0, %%ctaid.x;mov.u32 %1, %%tid.x;"
            :"=r"(cta),"=r"(tid)::"memory");
        const auto out=s2z832::panel(cta);
        const unsigned out_r=4*out.row+tid/64u,out_c=2*out.col+((tid/32u)&1u);
        const size_t id=size_t(out_r)*320u+out_c;
        if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
        bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
        if(ok){uint32_t x=atomicAdd(count,1u);if(x<32000u)hits[x]=(out_r<<16)|out_c;}
    }
}
#endif // ADA_A2_S2Z2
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
    if(!std::strcmp(name,"A3_RTZ_V82_REFERENCE"))
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,63>);
#if defined(ADA_A2_S2Z2)
    if(!std::strcmp(name,"ADA_A2_S2Z2_832"))
        return reinterpret_cast<const void*>(ada_scan32_s2z<832>);
#endif // ADA_A2_S2Z2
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
