// SPDX-License-Identifier: ISC
// Same exact body; include separately so only V69 has a register launch bound.
template<int R,int C,int MODE,bool PROFILE=false,int CONFIG=-1,bool PIPELINE_DIAG=false,int REPLAY_DIAG_STAGE=-1,bool GRID_DIAG=false,bool SPLIT33=false,bool XPLANE64=false,bool V66_PREFETCH=false,bool V69_B_DMA=false
#if defined(ADA_SCAN32_V71_BODY)
,bool V71_R15=true,bool V71_NORMAL=true
#endif
#if defined(ADA_SCAN32_V72_BODY)
,bool V72_PACK=true,bool V72_QPAIR=false,bool V72_PRMT=true
#endif
#if defined(ADA_SCAN32_V74_BODY)
,bool V74_DIRECT=true
#endif
#if defined(ADA_SCAN32_V79_BODY)
,int V79_ARM=3
#endif
>
__global__ ADA_SCAN32_ATTRIBUTE void ADA_SCAN32_NAME(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,const uint64_t* lut,int m,int n,int k,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests,WarpStats32* stats,uint32_t* pipeline_diag){
    constexpr int B=64;
#ifdef ADA_SCAN32_W96_BODY
    static_assert(R==6 && C==2 && V79_ARM==319);
    constexpr bool W96=true;
#else
    constexpr bool W96=false;
#endif
#if defined(ADA_SCAN32_MATRIX_BODY)
    static_assert((R==4||W96)&&C==2&&MODE==18&&CONFIG==6&&SPLIT33&&XPLANE64
        && !PROFILE&&!PIPELINE_DIAG&&REPLAY_DIAG_STAGE<0&&!GRID_DIAG&&!V66_PREFETCH&&!V69_B_DMA,
        "V70 changes only the exact XPlane Toom fragment storage/loads");
#endif
    static_assert(!V66_PREFETCH||XPLANE64,"Prefetch admission requires the exact XPlane shape");
    static_assert(!V69_B_DMA||(XPLANE64&&!V66_PREFETCH),"V69 requires the exact original XPlane layout and both asynchronous B copies");
    static_assert(!XPLANE64||(SPLIT33&&(R==4||W96)&&C==2),"V64 layout requires 64-row tiles and Split33");
    static_assert(!SPLIT33||(MODE==18&&!PROFILE&&CONFIG==6&&!PIPELINE_DIAG&&REPLAY_DIAG_STAGE<0&&!GRID_DIAG),
        "V62 is the production MODE18 dataflow with a separate exact split carry");
    constexpr int RESOURCE_CONFIG=(CONFIG<0)?(MODE>=16?1:6):CONFIG;
    static_assert(RESOURCE_CONFIG>=0&&RESOURCE_CONFIG<=7,"invalid SCAN32 resource config");
    static_assert(!PIPELINE_DIAG||(R==4&&C==2&&MODE==18&&!PROFILE&&RESOURCE_CONFIG==6),
        "pipeline diagnostics are restricted to V55 MODE18 4x2 CONFIG6");
    static_assert(REPLAY_DIAG_STAGE<0||(REPLAY_DIAG_STAGE<4&&R==4&&C==2&&MODE==18&&!PROFILE&&RESOURCE_CONFIG==6),
        "isolated Replay46 diagnostics are restricted to V56 MODE18 4x2 CONFIG6");
    static_assert(!GRID_DIAG||(R==4&&C==2&&MODE==22&&!PROFILE&&RESOURCE_CONFIG==6),
        "V60 grid diagnostics are restricted to MODE22 4x2 CONFIG6");
    constexpr bool FUSED=true,COMPACT_META=(RESOURCE_CONFIG&1)!=0,RAW=(RESOURCE_CONFIG&2)!=0,
        SHARED_LUT=(RESOURCE_CONFIG&4)!=0,BOUNDS=false,GRID59=(MODE==22),
        MAD=(MODE==9||MODE==10||MODE==13||MODE==14||MODE==15||MODE==16||MODE==17||MODE==18||MODE==19||MODE==21||MODE==22),
        HYBRID=false,SPLIT32=(MODE==11||MODE==12||MODE==18||MODE==21||MODE==22);
    WarpStats32 local_stats{};
    uint32_t diag_cycles[13]={},diag_clock=0;
    uint32_t replay_diag_cycles[2]={};
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=W96?128:AR+BR;
    static_assert(W<=8 || W96,"CTA warp count");
#if defined(ADA_SCAN32_V79_BODY)
    __shared__ __align__(16) uint8_t enc[(V79_ARM==319)?4:5][ROWS+(V79_ARM==319?2:0)][32];
#else
    __shared__ __align__(16) uint8_t enc[5][ROWS][32];
#endif
#if defined(ADA_SCAN32_V73_BODY)
#if defined(ADA_SCAN32_V79_BODY)
    static_assert(!(V79_ARM&8)||((AR%2)==0),"V81 B pairs begin in even tag rows");
#if defined(ADA_V82_B_LUT)
    static_assert(!(V79_ARM&16)||((V79_ARM&12)==12 && XPLANE64),"V82 shared B LUT requires staged A and V81 signed tags");
#endif
    alignas((V79_ARM&8)?128:64) __shared__ uint16_t tags[(V79_ARM==319?ROWS+2:ROWS)][32];
#else
    __shared__ __align__(64) uint16_t tags[ROWS][32];
#endif
#ifdef ADA_SCAN32_W96_PHASE_BODY
    // Phase-major shared layout: each phase has [A64, B64, A32]
    // in identical 4160-byte swizzles. W also houses existing M at +32.
    constexpr unsigned phase_side=4160u, phase_extra=2u*phase_side;
    constexpr unsigned phase_w=3u*phase_side, phase_tag=6u*phase_side;
    __shared__ __align__(128) uint8_t phase_arena[9u*phase_side];
    const unsigned phase_home=v75_shared(phase_arena);
#elif defined(ADA_SCAN32_W96_BODY)
    __shared__ __align__(128) uint8_t ext_enc[8320];
    __shared__ __align__(128) uint8_t ext_tag[4160];
#endif
    __shared__ __align__(16) uint8_t src[1][32]; // ignored by the V73 leaf
#else
    __shared__ __align__(16) uint8_t src[RAW?ROWS:1][32];
#endif
    __shared__ __align__(16) uint8_t prior[V66_PREFETCH?v66::rows:1][32];
    __shared__ SharedMeta32<COMPACT_META> meta[XPLANE64?1:ROWS];
#if defined(ADA_SCAN32_V73_BODY)
    __shared__ __align__(16) uint32_t xplanes[512];
#else
    __shared__ __align__(16) uint32_t xplanes[XPLANE64?640:1];
#endif
    __shared__ uint64_t table[SHARED_LUT?256:1];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
#if defined(ADA_SCAN32_V71_BODY)
    constexpr bool FIXED_OUTPUT=true;
#else
    constexpr bool FIXED_OUTPUT=V69_B_DMA;
#endif
    if constexpr(FIXED_OUTPUT)if(m!=1600||n!=10240||k!=4096)return;
#if defined(ADA_SCAN32_V75_BODY)
    if(blockIdx.x>=(W96?2720u:v75::blocks))return;
    constexpr int rb=0,cb=0,nc=v75::nc; // fixed-shape dead generic paths only
#if defined(ADA_SCAN32_V79_BODY)
    // arm319 only: first 13 A panels traverse B forward; last 12
    // traverse B backward, touching the same B panel at the seam.
    // Independent CTAs: no correctness assumption about issue order.
    auto folded_tile=[](unsigned id) {
        static_assert(v75::nr==25 && v75::nc==160 && v75::blocks==4000,
                      "fixed folded panel geometry");
        if(id<13u*160u){
            const unsigned c=id/13u;
            return v75::Tile{id-13u*c,c};
        }
        const unsigned rev=3999u-id,c=rev/12u;
        return v75::Tile{24u-(rev-12u*c),c};
    };
#endif
#ifdef ADA_SCAN32_W96_BODY
    auto w96_tile=[](unsigned cta) {
        if(cta<1440u)return v75::Tile{(cta%9u)*96u,cta/9u};
        const unsigned rev=2719u-cta;
        return v75::Tile{832u+(7u-rev%8u)*96u,rev/8u};
    };
    const bool w96_tail=w96_tile(blockIdx.x).row==768u;
#endif
    static_assert((AR==64&&BR==64&&W==8)||W96,"V75 prepacked A and grouped output sizes");
#else
    int nr=FIXED_OUTPUT?25:m/AR,nc=FIXED_OUTPUT?160:n/BR;
    int rb=blockIdx.x%nr,cb=blockIdx.x/nr;
#endif
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C;
    int tr=r0/16+wr,tc=c0/32+wc,r=16*tr,c=32*tc;
    int ng=k/32;
    if(cb>=nc)return;
    if constexpr(V66_PREFETCH)v66_copy_a(src[0],a,r0,k,0);
    if constexpr(PIPELINE_DIAG)diag_clock=uint32_t(clock64());
#if defined(ADA_SCAN32_V79_BODY)
    if constexpr(V79_ARM!=319)
#endif
    if constexpr(SHARED_LUT){
        for(int i=threadIdx.x;i<256;i+=W*32){
#if defined(ADA_SCAN32_V73_BODY)
#if defined(ADA_SCAN32_V79_BODY)
#if defined(ADA_V82_B_LUT)
            if constexpr(V79_ARM&16)
                table[i]=v80::b_lut_word(lut[i],uint8_t(i));
            else
#endif
            if constexpr(V79_ARM&4)
                table[i]=(lut[i]&0x0000ffffffffffffull)|(uint64_t(v80::tag(uint8_t(i)))<<48);
            else
#endif
            {
            table[i]=(lut[i]&0x0000ffffffffffffull)|(uint64_t(v73::tag(uint8_t(i)))<<48);
            }
#else
            table[i]=lut[i];
#endif
        }
        if constexpr(V66_PREFETCH)v66_wait_a();
        __syncthreads();
    }
    if constexpr(PIPELINE_DIAG)diag_cycles[0]=uint32_t(clock64())-diag_clock;
    uint32_t prev[4][4]={};
#if defined(ADA_SCAN32_MATRIX_BODY) && !defined(ADA_SCAN32_V71_BODY)
    const uint32_t matrix_a=v70_a_addr(&enc[0][wr*16],lane);
    const uint32_t matrix_b=v70_b_addr(&enc[0][AR+wc*32],lane);
#endif
#if defined(ADA_SCAN32_V79_BODY)
    // Persistent row/column bases for each lane. A row +8 is +128,
    // B column +8 is +128, and an even column's neighbour is +1040.
    uint32_t da0=0, db0=0, pc319=0, pd319=0;
    if constexpr(V79_ARM==319){
#ifdef ADA_SCAN32_W96_BODY
        const unsigned row0=(wr&3)*16+g,col0=64+wc*32+2*t;
#ifdef ADA_SCAN32_W96_PHASE_BODY
        const unsigned a_tag_home=phase_home+phase_tag+(wr>=4?phase_extra:0u);
#else
        const unsigned a_tag_home=wr>=4?v75_shared(ext_tag):v75_shared(tags);
#endif
        const unsigned rA=16u*row0+1024u*(row0&3u)+a_tag_home;
#else
        const unsigned row0=wr*16+g,col0=64+wc*32+2*t;
        const unsigned rA=16u*row0+1024u*(row0&3u)+v75_shared(tags);
#endif
#ifdef ADA_SCAN32_W96_PHASE_BODY
        const unsigned rB=16u*col0+1024u*(col0&3u)+phase_home+phase_tag+3136u;
#else
        const unsigned rB=16u*col0+1024u*(col0&3u)+v75_shared(tags)+3136u;
#endif
        asm volatile("mov.u32 %0,%1;" : "=r"(da0):"r"(rA));
        asm volatile("mov.u32 %0,%1;" : "=r"(db0):"r"(rB));
          // Three-plane integer projection and fused tags: 11264 B/side/window. Each half CTA owns one entire side.
#ifdef ADA_SCAN32_W96_BODY
          const auto tile=w96_tile(blockIdx.x);
          const unsigned tx=threadIdx.x,slot=tx>>6,part=tx&63u;
          const bool side=slot>=3u;
          const unsigned half=(tile.row>>5)+slot;
          // q bit 5 selects the A half in V/U, W, tags and metadata.
          const unsigned q=side?tx-192u:((part&31u)|((part&32u)<<1));
          const unsigned srcq=q|(!side?((half&1u)<<5):0u);
          const unsigned dstq=q|(!side?((slot&1u)<<5):0u);
          const unsigned panel=slot==5u?0u:(side?tile.col:(half>>1));
          const unsigned src=panel*128u*11264u+16u*srcq;
          const unsigned kline=16u*dstq;
          const unsigned line=kline+((kline&1024u)>>6);
#ifdef ADA_SCAN32_W96_PHASE_BODY
          // Move the producer side selection out of the K32 body. The
          // same side offset is reused by V/U, W/M and tag destinations.
          const unsigned xy=line+(slot==2u?phase_extra:unsigned(side)*phase_side);
#else
          const unsigned xy=line+unsigned(side)*4160u;
#endif
          const unsigned ww=xy+1024u*(dstq&2u);
          const unsigned qa=16u*(((tx>>6)&3u)*16u+v70::a_row(tx&31u))+1024u*(tx&3u)+16u*v70::a_half(tx&31u);
          const unsigned qb=16u*(wc*32+(tx&7u))+1024u*(tx&3u)+16u*((tx>>3)&1u);
          const unsigned stage=slot<5u&&!(slot==2u&&w96_tail);
#ifdef ADA_SCAN32_W96_PHASE_BODY
          const unsigned px=src|(unsigned(side)<<31)|(stage<<29);
#else
          const unsigned px=src|(unsigned(side)<<31)|(unsigned(slot==2u)<<30)|(stage<<29);
#endif
#else
          const unsigned tx=threadIdx.x,kline=(tx&127u)*16u,side=(tx>>7);
          unsigned ct=blockIdx.x;
          const auto tc=folded_tile(ct);
          const unsigned tile=side?tc.col:tc.row;
            const unsigned vl=threadIdx.x&31;
            const unsigned qa=16u*((threadIdx.x>>6)*16+v70::a_row(vl))+1024u*(vl&3u)+16u*v70::a_half(vl);
            const unsigned qb=16u*(wc*32+(vl&7u))+1024u*(vl&3u)+16u*((vl>>3)&1u);

          const unsigned line=kline+((kline&1024u)>>6),xy=line+side*4160u;
          const unsigned ww=xy+1024u*(tx&2u);
          const unsigned src=tile*(128u*11264u)+kline;
          const unsigned px=src|(side<<31);
#endif
          const unsigned py=(qa<<19)|(qb<<10)|ww;
          asm volatile("mov.u32 %0,%1;" : "=r"(pc319): "r"(px));
          asm volatile("mov.u32 %0,%1;" : "=r"(pd319): "r"(py));
    }
#endif
    for(int s=0;s<ng;++s){
        uint8_t (*a_home)[32]=src;
        if constexpr(V66_PREFETCH)if(v66::bank(s))a_home=prior;
        bool diag_sample=(s&15)==0;
        uint32_t grid_meta_cycles_local=0;
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
#if defined(ADA_SCAN32_V79_BODY)
        if constexpr(V79_ARM==319){

          const auto panel=reinterpret_cast<const uint8_t*>((pc319>>31)?bm:am);
          const uint8_t* base=panel+((pc319&0x0fffffffu)+s*11264u);
          const unsigned ww=pd319&0x3fffu;
          const unsigned xy=ww-64u*(pc319&32u);
          const unsigned ws=ww+64u*(pc319&16u);
#ifdef ADA_SCAN32_W96_BODY
          if(pc319&0x20000000u){
#ifdef ADA_SCAN32_W96_PHASE_BODY
              const unsigned de=phase_home+xy,dt=de+phase_tag;
              const unsigned dw=phase_home+phase_w;
#else
              const bool ext=(pc319&0x40000000u)!=0u;
              const unsigned home=ext?v75_shared(ext_enc):v75_shared(enc);
              const unsigned tag_home=ext?v75_shared(ext_tag):v75_shared(tags);
              const unsigned de=home+xy,dt=tag_home+xy;
              const unsigned dw=home+(ext?4160u:8320u);
#endif
#else
          const unsigned de=v75_shared(enc)+xy,dt=v75_shared(tags)+xy;
          const unsigned dw=v75_shared(enc)+8320u;
#endif
          v75_copy(de,base);v75_copy(de+2080u,base+2048u);
          v75_copy(dw+ww,base+4096u);
          v75_copy(dt,base+6144u);v75_copy(dt+2080u,base+8192u);
          if(!(pc319&1024u)) v75_copy(dw+ws+32u,base+10240u);
#ifdef ADA_SCAN32_W96_BODY
          }
#endif
          asm volatile("cp.async.commit_group;":::"memory");
        }else {
#endif
        if constexpr(V69_B_DMA){
            // For this specialization bm is the immutable B Toom image (the
            // XPlane path has no legacy Meta15 input). The original raw B is
            // unchanged and staged separately for exact residual loads.
            xplane68_stage<false>(xplanes,ad,bd,rb,cb,ng,s);
            xplane69_b_stage<AR,ROWS>(enc,src,reinterpret_cast<const uint8_t*>(bm),b,cb,k,ng,s);
        }
#if defined(ADA_SCAN32_V75_BODY)
        else if constexpr(XPLANE64){
            uint32_t stage_cta;
            asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(stage_cta) :: "memory");
            const auto st=v75::tile(stage_cta);
            v75_stage_a<ROWS*32>(&enc[0][0][0],&tags[0][0],reinterpret_cast<const uint8_t*>(am),st.row,s);
            v75_stage_meta(xplanes,ad,bd,st.row,st.col,s);
        }
#elif defined(ADA_SCAN32_V73_BODY)
        else if constexpr(XPLANE64)v73_stage_planes(xplanes,ad,bd,s);
#elif defined(ADA_SCAN32_MATRIX_BODY)
        else if constexpr(XPLANE64)xplane68_stage(xplanes,ad,bd,rb,cb,ng,s);
#else
        else if constexpr(XPLANE64)xplane64_stage(reinterpret_cast<uint32_t (*)[128]>(xplanes),ad,bd,rb,cb,ng,s);
#endif
        if (FUSED){
            // Vector loads + packed exponent bitplanes (V20 proven operation).
#if defined(ADA_SCAN32_V75_BODY)
            uint32_t io_tid,io_cta;
            asm volatile("mov.u32 %0, %%tid.x;mov.u32 %1, %%ctaid.x;" : "=r"(io_tid),"=r"(io_cta) :: "memory");
            const int part=int(io_tid&7u),sub=int((io_tid&31u)>>3),
                first=AR+int(io_tid>>5)*4+sub;
            const int pc=int(v75::tile(io_cta).col)*64;
#elif defined(ADA_SCAN32_V73_BODY)
            uint32_t io_tid,io_cta;
            asm volatile("mov.u32 %0, %%tid.x;mov.u32 %1, %%ctaid.x;" : "=r"(io_tid),"=r"(io_cta) :: "memory");
            const int part=int(io_tid&7u),sub=int((io_tid&31u)>>3),
                first=int(io_tid>>5)*4+sub;
            const int pr=int(io_cta%25u)*64, pc=int(io_cta/25u)*64;
#else
            const int part=lane&7,sub=lane>>3,first=warp*4+sub,pr=r0,pc=c0;
#endif
#if ADA_SCAN32_BDMA_BODY
#pragma unroll 1
#endif
            for(int row=first;row<(V69_B_DMA?AR:ROWS);row+=W*4){
#if defined(ADA_SCAN32_V75_BODY)
                constexpr bool arow=false;
                const int idx=pc+row-AR;
#else
                bool arow=row<AR;int idx=arow?pr+row:pc+row-AR;
#endif
                uint32_t x;
                if constexpr(V66_PREFETCH){
                    if(row<v66::rows)x=factor_load4(&a_home[row][4*part]);
                    else x=factor_load4((arow?a:b)+size_t(idx)*k+s*32+4*part);
                }else x=factor_load4((arow?a:b)+size_t(idx)*k+s*32+4*part);
                // B side packed once per authenticated B generation. AR is a
                // multiple of 16: all 4 row subgroups in a warp take same branch.
                if constexpr(HYBRID){
                    if(!arow){
                        for(int p=0;p<5;++p)*reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=factor_load4(bd+((size_t(s)*5+p)*n+idx)*32+4*part);
                        if(!part)meta[row]=bm[size_t(s)*n+idx];
                        if constexpr(RAW)if(!V66_PREFETCH||row>=v66::rows)*reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
                        continue;
                    }
                }
                uint64_t v[4];
#pragma unroll
                for(int i=0;i<4;++i){
                    if constexpr(SHARED_LUT)v[i]=table[uint8_t(x>>(8*i))];
                    else v[i]=__ldg(lut+uint8_t(x>>(8*i)));
                }
#if defined(ADA_SCAN32_V79_BODY) && defined(ADA_V82_B_PACK)
                if constexpr(V79_ARM&32){
                    static_assert((V79_ARM&16)!=0 && XPLANE64,"B transpose needs the pre-twisted B table");
                    const uint32_t u0=uint32_t(v[0]>>32),u1=uint32_t(v[1]>>32);
                    const uint32_t u2=uint32_t(v[2]>>32),u3=uint32_t(v[3]>>32);
                    const uint32_t ta=__byte_perm(u0,u1,0x7632u),tb=__byte_perm(u2,u3,0x7632u);
                    *reinterpret_cast<uint64_t*>(&tags[row][v73::index(row,4u*unsigned(part))])=
                        uint64_t(ta)|(uint64_t(tb)<<32);
                    const unsigned sw=4*v70::stored_word(row,part);
                    *reinterpret_cast<uint32_t*>(&enc[4][row][sw])=
                        __byte_perm(__byte_perm(u0,u1,0x0040u),__byte_perm(u2,u3,0x0040u),0x5410u);
                    const uint32_t q0=uint32_t(v[0]),q1=uint32_t(v[1]),q2=uint32_t(v[2]),q3=uint32_t(v[3]);
                    const uint32_t l0=__byte_perm(q0,q1,0x5410u),l1=__byte_perm(q2,q3,0x5410u);
                    *reinterpret_cast<uint32_t*>(&enc[0][row][sw])=__byte_perm(l0,l1,0x6420u);
                    *reinterpret_cast<uint32_t*>(&enc[1][row][sw])=__byte_perm(l0,l1,0x7531u);
                    const uint32_t h0=__byte_perm(q0,q1,0x7632u),h1=__byte_perm(q2,q3,0x7632u);
                    *reinterpret_cast<uint32_t*>(&enc[2][row][sw])=__byte_perm(h0,h1,0x6420u);
                    *reinterpret_cast<uint32_t*>(&enc[3][row][sw])=__byte_perm(h0,h1,0x7531u);
                }else
#endif
                {
#if defined(ADA_SCAN32_V73_BODY)
                uint64_t packed_tag=0;
#pragma unroll
                for(int i=0;i<4;++i)packed_tag|=uint64_t(uint16_t(v[i]>>48))<<(16*i);
                *reinterpret_cast<uint64_t*>(&tags[row][v73::index(row,4u*unsigned(part))])=packed_tag;
                // As in V72, recompute the B-side odd-plane signs from
                // canonical low bytes; the high 16 bits are no longer read.
#endif
#if defined(ADA_SCAN32_V71_BODY)
#if defined(ADA_SCAN32_V79_BODY) && defined(ADA_V82_B_LUT)
                constexpr bool b_needs_odd_signs=!(V79_ARM&16);
#else
                constexpr bool b_needs_odd_signs=true;
#endif
                if constexpr(V71_R15&&b_needs_odd_signs)if(!arow){
#pragma unroll
                    for(int i=0;i<4;++i){
#if defined(ADA_SCAN32_V73_BODY)
                        // The descriptor replaced byte 6, but not its
                        // neg1 neighbor. Regen neg2 after the descriptor store.
                        const uint32_t neg2=(0u-uint32_t(uint8_t(v[i]>>16)))&255u;
                        v[i]=v71_fold_b_signs((v[i]&0x0000ffffffffffffull)|(uint64_t(neg2)<<48));
#else
                        v[i]=v71_fold_b_signs(v[i]);
#endif
                    }
                }
#endif
                uint32_t nz=0,ex=0;
                if constexpr(!XPLANE64){
                    nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
                    ex=(x>>3)&0x0f0f0f0fu;
                    uint32_t en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;
                    ex|=(~en)&nz;
                }
#pragma unroll
                for(int p=0;p<5;++p){
                    uint32_t q=0;
#pragma unroll
                    for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
#if defined(ADA_SCAN32_MATRIX_BODY)
                    *reinterpret_cast<uint32_t*>(&enc[p][row][4*v70::stored_word(row,part)])=q;
#else
                    *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=q;
#endif
                    if constexpr(!XPLANE64){
                    uint32_t mask=p==4?nz:((ex>>p)&nz&0x01010101u);
                    mask=((mask*0x01020408u)>>24)<<(4*part);
                    if constexpr(MODE==14||MODE==15){
                        // Each eight-lane subgroup owns one complete K32 row.
                        // The four disjoint member masks reduce independently.
                        mask=__reduce_or_sync(0xffu<<(8*sub),mask);
                    }else{
                        mask|=__shfl_xor_sync(0xffffffffu,mask,4,8);
                        mask|=__shfl_xor_sync(0xffffffffu,mask,2,8);
                        mask|=__shfl_xor_sync(0xffffffffu,mask,1,8);
                    }
                    if(!part){if(p==4)meta[row].p.nz=mask;else meta[row].p.b[p]=mask;}
                    }
                }
                }
                if constexpr(GRID59){
                    static_assert(!COMPACT_META,"V59 uses the existing lo metadata word");
                    uint32_t grid_meta_start=0;
                    if constexpr(GRID_DIAG)if(diag_sample)grid_meta_start=uint32_t(clock64());
                    // The same 64-bit Toom LUT loads also carry |fixed_fp8| in bits 40..63.
                    uint32_t z=uint32_t((v[0]|v[1]|v[2]|v[3])>>40);
                    z|=__shfl_xor_sync(0xffffffffu,z,1,8);
                    const unsigned mask8=0xffu<<(8*sub);
                    const uint32_t all=__reduce_or_sync(mask8,z)|8u;
                    uint32_t lo=uint32_t(__ffs(z|0x8000u)-1)<<(6*(part>>1));
                    lo=__reduce_or_sync(mask8,lo);
                    if(!part)meta[row].lo=int(lo|(uint32_t(29-__clz(all))<<24));
                    if constexpr(GRID_DIAG)if(diag_sample)grid_meta_cycles_local+=uint32_t(clock64())-grid_meta_start;
                }
                if constexpr(BOUNDS){
                    if(!part){
                        auto ep=meta[row].p;
                        uint32_t lo=ep.nz,hi=ep.nz;int mn=0,mx=0;
#pragma unroll
                        for(int bit=3;bit>=0;--bit){
                            uint32_t z=lo&~ep.b[bit];if(z)lo=z;else{mn|=1<<bit;lo&=ep.b[bit];}
                            z=hi&ep.b[bit];if(z){mx|=1<<bit;hi=z;}
                        }
                        if constexpr(!COMPACT_META){meta[row].lo=ep.nz?mn:16;meta[row].hi=mx;}
                    }
                }
#if !defined(ADA_SCAN32_V73_BODY)
                if constexpr(RAW){if(!V66_PREFETCH||row>=v66::rows)*reinterpret_cast<uint32_t*>(&src[row][4*part])=x;}
#endif
            }
        }else{
            // Group-major slab encoding. Coalesced dword copy of the
            // five planes; optional original bytes cached for sparse replay.
            for(int i=threadIdx.x;i<5*ROWS*8;i+=W*32){
                int p=i/(ROWS*8),row=i/8%ROWS,part=i%8;
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR,rows=ar?m:n;
                const uint8_t* in=ar?ad:bd;
                uint32_t x=factor_load4(in+((size_t(s)*5+p)*rows+idx)*32+4*part);
                *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=x;
            }
            for(int row=threadIdx.x;row<ROWS;row+=W*32){
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                meta[row].p=(ar?am:bm)[size_t(s)*(ar?m:n)+idx].p;
                if constexpr(!COMPACT_META){
                    meta[row].lo=(ar?am:bm)[size_t(s)*(ar?m:n)+idx].lo;
                    meta[row].hi=(ar?am:bm)[size_t(s)*(ar?m:n)+idx].hi;
                }
            }
            if constexpr(RAW){for(int i=threadIdx.x;i<ROWS*8;i+=W*32){
                int row=i/8,part=i%8;bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                *reinterpret_cast<uint32_t*>(&src[row][4*part])=factor_load4((ar?a:b)+size_t(idx)*k+32*s+4*part);
            }}
        }
#if defined(ADA_SCAN32_V79_BODY)
        }
#endif
        if constexpr(XPLANE64)xplane64_wait();
        __syncthreads();
#if defined(ADA_SCAN32_V71_BODY)
        // Materialize the immutable lane addresses at the consumer boundary,
        // not in the producer. Their old lifetimes crossed every LUT pack.
        uint32_t tensor_tid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tensor_tid) :: "memory");
        const uint32_t matrix_a=v70_a_addr(&enc[0][(tensor_tid>>6)*16],tensor_tid&31);
        const uint32_t matrix_b=v70_b_addr(&enc[0][AR+((tensor_tid>>5)&1)*32],tensor_tid&31);
#endif
        if constexpr(V66_PREFETCH){
            // Inactive raw bank is disjoint from this window's A and all B.
            if(v66::next(s,ng))v66_copy_a(v66::bank(s)?src[0]:prior[0],a,r0,k,s+1);
        }
        if constexpr(GRID_DIAG)if(diag_sample){
            const uint32_t meta_max=__reduce_max_sync(0xffffffffu,grid_meta_cycles_local);
            if(lane==0){++local_stats.grid_meta_samples;local_stats.grid_meta_cycles+=meta_max;}
        }
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[1]+=uint32_t(clock64())-diag_clock;
#if defined(ADA_SCAN32_V79_BODY)
        if constexpr(V79_ARM==319){
            // One logical 16x32 warp, four natural 16x8 strips; same
            // ordered K32 prefix and warp-held state, no scratch matrix.
            const unsigned qa=(pd319>>19)&0x1ff0u,qb=(pd319>>10)&4080u;
#ifdef ADA_SCAN32_W96_BODY
            if(!w96_tail||wr<4){
#ifdef ADA_SCAN32_W96_PHASE_BODY
            const unsigned av=phase_home+(wr>=4?phase_extra:0u)+qa;
            const unsigned bv=phase_home+phase_side+qb;
            const unsigned tag_a=av+phase_tag,tag_b=bv+phase_tag;
            const unsigned aw=av+phase_w,bw=bv+phase_w;
#else
            const bool use_ext=wr>=4;
            const unsigned a_enc=use_ext?v75_shared(ext_enc):v75_shared(enc);
            const unsigned a_tags=use_ext?v75_shared(ext_tag):v75_shared(tags);
            const unsigned a_w=a_enc+(use_ext?4160u:8320u);
            const unsigned tag_a=a_tags+qa,tag_b=v75_shared(tags)+4160u+qb;
            const unsigned av=a_enc+qa,bv=v75_shared(enc)+4160u+qb;
            const unsigned aw=a_w+qa,bw=v75_shared(enc)+12480u+qb;
            const unsigned delta_a=a_w+32u-a_tags;
#endif
#else
            const unsigned tag_a=v75_shared(tags)+qa, tag_b=v75_shared(tags)+4160u+qb;
            const unsigned av=v75_shared(enc)+qa,bv=v75_shared(enc)+4160u+qb;
            const unsigned aw=v75_shared(enc)+8320u+qa,bw=v75_shared(enc)+12480u+qb;
#endif

            auto a2p=[](uint32_t addr){
                ExpPlanes meta;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(meta.b[0]),"=r"(meta.b[1]),"=r"(meta.b[2]),"=r"(meta.b[3]) : "r"(addr) : "memory");
                meta.nz=0;return meta;
            };
#ifdef ADA_SCAN32_W96_PHASE_BODY
            constexpr unsigned delta=phase_w+32u-phase_tag;
            constexpr unsigned delta_a=delta;
#else
            const unsigned delta=v75_shared(enc)+8352u-v75_shared(tags);
#ifndef ADA_SCAN32_W96_BODY
            const unsigned delta_a=delta;
#endif
#endif
            // Keep each of the five A fragments once across j=0..3.
            // The low and high B masks below stay live for both q pairs.
            // HMMA K16+K16, VV, UU, VV-WW and both correction queues
            // keep their original arithmetic, grouping and prefix order.
            AFrag aq[5];
#pragma unroll
            for (int j=0;j<4;j++){
                float anchors[4]={};
                int vv[4]={},uu[4]={},mm[4]={};
                auto project = [&](auto plane, int (&d)[4]){
                    constexpr int p=decltype(plane)::value;
                    if(j==0) aq[p]=v70_a_matrix<p==2?0:32*p>(p==2?aw:av);
                    const BFrag f=v73_bsingle((p==2?bw:bv+32*p)+128*j);
                    adj_mma8(aq[p],f,d);
                };
                auto anchor = [&](auto level){
                    constexpr int k=decltype(level)::value;
                    if(j==0) aq[k+3]=v70_a_matrix<32*k>(tag_a);
                    const BFrag f=v73_bsingle(tag_b+128*j+32*k);
                    v73_hmma(aq[k+3],f,anchors);
                };
                anchor(V70Plane<0>{});anchor(V70Plane<1>{});
                project(V70Plane<0>{},vv);project(V70Plane<1>{},uu);
                for (int i=0;i<4;i++)mm[i]=vv[i];
                project(V70Plane<2>{},mm);
                // H4: finish both pairs' high words before the first replay.
                // No later consumer needs uu or the old mm for this strip.
#pragma unroll
                for(int i=0;i<4;++i){
                    asm volatile("mad.lo.s32 %0,%1,241,%0;" : "+r"(mm[i]) : "r"(uu[i]));
                }
                const auto bp0=a2p(db0+j*128u+delta);
                const auto bp1=a2p(db0+j*128u+1040u+delta);
#pragma unroll
                for(int q=0;q<4;q+=2){
                    const bool use_xh=(j==3||q==2);
                    uint32_t x0=use_xh?__float_as_uint(anchors[q]):(__float_as_uint(anchors[q])>>3)|(1u<<30);
                    uint32_t x1=use_xh?__float_as_uint(anchors[q+1]):(__float_as_uint(anchors[q+1])>>3)|(1u<<30);
                    a2_tri(use_xh,j==0&&q==2,da0,db0,q*64u,j*128u,
                           a2p(da0+q*64u+delta_a),bp0,bp1,x0,x1,
                           prev[j][q],prev[j][q+1],64*vv[q],mm[q],64*vv[q+1],mm[q+1]);
                }
            }
#ifdef ADA_SCAN32_W96_BODY
            }
#endif
        }else
#endif

        if constexpr(MODE==2||MODE==3||MODE==4||MODE==5||MODE==6||MODE==7||MODE==8||MODE==9||MODE==10||MODE==11||MODE==12||MODE==13||MODE==14||MODE==15||MODE==16||MODE==17||MODE==18||MODE==19||MODE==21||MODE==22){
            if constexpr(MODE==4||MODE==5||MODE==6||MODE==8||MODE==9||MODE==10||MODE==11||MODE==12||MODE==13||MODE==14||MODE==15||MODE==18||MODE==19||MODE==21||MODE==22){
#pragma unroll
                for(int j=0;j<4;j+=2){
#if defined(ADA_SCAN32_V79_BODY)
                    uint32_t both_anchors[2],xanchor[2][4];
                    if constexpr(V79_ARM==319){
                        uint32_t lane_id=threadIdx.x;
                        const unsigned tl=lane_id&31u;
                        const auto tbc=v79::addr(tl);
                        const uint32_t tag_a=v75_shared(tags)+16u*((lane_id>>6)*16+v70::a_row(tl))+1024u*(tl&3u)+16u*v70::a_half(tl);
                        const uint32_t tag_b=v75_shared(tags)+4160u+16u*(((lane_id>>5)&1)*32+j*8+tbc.row)+1024u*(tl&3u)+2u*tbc.k;
                        // beta=max(kA+kB) on nonzero products. If the
                        // adjusted sum k'A+k'B is >=19, both k>=5 and
                        // the top BF16 product has scale 2^(8*beta-278).
                        // 32*(252/128)^2=124.03125<128, keeping the sum
                        // in the same 8-exponent band. Below 19, even
                        // subnormal flush gives the correct zero band.
                        // Thus bits 31:26 yield max(beta-19,0). Shift
                        // by 3 and set bit 30 to create a finite positive
                        // FP32 marker with biased exponent 128+that band.
                        float left[4]={},right[4]={};
#pragma unroll
                        for(unsigned step=0;step<2;++step){
                            const auto af=v70_a_matrix<0>(tag_a+(step<<5));
                            BFrag b0,b1;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(b0.v[0]),"=r"(b0.v[1]),"=r"(b1.v[0]),"=r"(b1.v[1])
                                : "r"(tag_b+(step<<5)) : "memory");
                            v73_hmma(af,b0,left);v73_hmma(af,b1,right);
                        }
#pragma unroll
                        for(int u=0;u<4;++u){
                            xanchor[0][u]=(__float_as_uint(left[u]) >>3)|(1u<<30);
                            xanchor[1][u]=(__float_as_uint(right[u]) >>3)|(1u<<30);
                        }
                    }else if constexpr(V79_ARM&2){
                        uint32_t lane_id;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lane_id) :: "memory");
                        const uint32_t tag_a=v73_a_addr(&tags[(lane_id>>6)*16],lane_id&31);
                        const uint32_t tag_b=v79_anchor_b_addr(&tags[AR+((lane_id>>5)&1)*32+j*8],lane_id&31);
                        v79_anchor_two(tag_a,tag_b,both_anchors);
                    }
#endif
                    int64_t raw[2][4]={},raw_odd[2][4]={};
                    int32_t low[2][4]={},high[2][4]={};
#if defined(ADA_SCAN32_MATRIX_BODY)
                    const uint32_t pair_b=matrix_b+uint32_t(j*8*32);
#if defined(ADA_SCAN32_V71_BODY)
#if defined(ADA_SCAN32_V79_BODY)
                    if constexpr (V79_ARM==319) {
                        // For Y=240u+v, w=u-v, the B side stores -w. The last
                        // MMA uses VV as C to yield VV-WW. The full signed
                        // dot is 64*VV + 15360*(241*UU + VV-WW).
                        int vv[2][4]={},uu[2][4]={},mm[2][4]={};
                        auto emit=[&](auto plane, int (&d)[2][4]){
                            constexpr int p=decltype(plane)::value;
                            const auto a_matrix=v70_a_matrix<p*ROWS*32>(matrix_a);
                            const auto b_matrix=v70_b_matrix_pair<p*ROWS*32>(pair_b);
                            adj_mma8(a_matrix,b_matrix.lo,d[0]);
                            adj_mma8(a_matrix,b_matrix.hi,d[1]);
                        };
                        emit(V70Plane<0>{},vv);emit(V70Plane<1>{},uu);
#pragma unroll
                        for(int sd=0;sd<2;++sd){
#pragma unroll
                          for(int q=0;q<4;++q)mm[sd][q]=vv[sd][q];
                        }
                        emit(V70Plane<2>{},mm);
#pragma unroll
                        for(int sd=0;sd<2;++sd){
#pragma unroll
                          for(int q=0;q<4;++q){
                            low[sd][q]=vv[sd][q]*64;
                            int vwm;
                            asm volatile("mad.lo.s32 %0,%1,241,%2;" : "=r"(vwm) : "r"(uu[sd][q]),"r"(mm[sd][q]));
                            high[sd][q]=vwm;
                          }
                        }
                    } else
#endif
                    if constexpr(V71_R15){
                        int d0[4]={},d1[4]={};
                        auto emit_r15=[&](auto plane) {
                            constexpr int p=decltype(plane)::value;
                            if constexpr(p==2||p==4){
#pragma unroll
                                for(int q=0;q<4;++q){d0[q]=0;d1[q]=0;}
                            }
                            const auto a_matrix=v70_a_matrix<p*ROWS*32>(matrix_a);
                            const auto b_matrix=v70_b_matrix_pair<p*ROWS*32>(pair_b);
                            // p1/p2 B coefficients came from the sign-twisted LUT.
                            // C across p0/p1 and p2/p3 forms the exact differences.
                            adj_mma8(a_matrix,b_matrix.lo,d0);adj_mma8(a_matrix,b_matrix.hi,d1);
#pragma unroll
                            for(int q=0;q<4;++q){
                                low[0][q]=int32_t(uint32_t(low[0][q])+uint32_t(d0[q])*uint32_t(v71_r15_lo(p)));
                                low[1][q]=int32_t(uint32_t(low[1][q])+uint32_t(d1[q])*uint32_t(v71_r15_lo(p)));
                                if constexpr(v71_r15_hi(p)!=0){
                                    high[0][q]+=v71_r15_hi(p)*d0[q];
                                    high[1][q]+=v71_r15_hi(p)*d1[q];
                                }
                            }
                        };
                        emit_r15(V70Plane<0>{});emit_r15(V70Plane<1>{});emit_r15(V70Plane<2>{});
                        emit_r15(V70Plane<3>{});emit_r15(V70Plane<4>{});
                    }else{
#endif
                    auto emit_coeff=[&](auto plane) {
                        constexpr int p=decltype(plane)::value;
#else
#pragma unroll
                    for(int p=0;p<5;++p){
#endif
                        // A fragment is invariant across adjacent output columns.
                        // Load it once, then issue both B-side MMA operations.
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
#if defined(ADA_SCAN32_MATRIX_BODY)
                        // All lanes participate; A and each B pair start at a row
                        // multiple of 16, so row bit 2 is local to the fragment.
                        auto af=v70_a_matrix<p*ROWS*32>(matrix_a);
                        const auto pair=v70_b_matrix_pair<p*ROWS*32>(pair_b);
                        const auto bf0=pair.lo,bf1=pair.hi;
#else
                        auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
                        auto bf0=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);
                        auto bf1=adj_b8(&enc[p][AR+wc*32+(j+1)*8+g][4*t]);
#endif
                        int d0[4]={},d1[4]={};adj_mma8(af,bf0,d0);adj_mma8(af,bf1,d1);
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[2]+=uint32_t(clock64())-diag_clock;
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
#pragma unroll
                        for(int q=0;q<4;++q){
                            if constexpr(SPLIT32){
                                // Exact radix-4096 split: w[p] = lo[p] + 4096*hi[p].
                                // The exhaustive finite-FP8 weight gate proves both
                                // signed accumulators remain inside int32.
                                int wl=weight_lo28<64>(p),wh=weight_hi28<64>(p);
                                int32_t l0,l1,h0,h1;
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(l0):"r"(d0[q]),"r"(wl),"r"(low[0][q]));
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(h0):"r"(d0[q]),"r"(wh),"r"(high[0][q]));
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(l1):"r"(d1[q]),"r"(wl),"r"(low[1][q]));
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(h1):"r"(d1[q]),"r"(wh),"r"(high[1][q]));
                                low[0][q]=l0;high[0][q]=h0;low[1][q]=l1;high[1][q]=h1;
                            }else if constexpr(MODE==19){
                                // V50: split five Toom planes into independent even/odd MAD.WIDE chains.
                                int w=toom_weight14<64>(p);int64_t v0,v1;
                                if(p&1){
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v0):"r"(d0[q]),"r"(w),"l"(raw_odd[0][q]));
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v1):"r"(d1[q]),"r"(w),"l"(raw_odd[1][q]));
                                    raw_odd[0][q]=v0;raw_odd[1][q]=v1;
                                }else{
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v0):"r"(d0[q]),"r"(w),"l"(raw[0][q]));
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v1):"r"(d1[q]),"r"(w),"l"(raw[1][q]));
                                    raw[0][q]=v0;raw[1][q]=v1;
                                }
                            }else if constexpr(MAD){
                                int w=toom_weight14<64>(p);
                                int64_t v0,v1;
                                asm("mad.wide.s32 %0,%1,%2,%3;"
                                    :"=l"(v0):"r"(d0[q]),"r"(w),"l"(raw[0][q]));
                                asm("mad.wide.s32 %0,%1,%2,%3;"
                                    :"=l"(v1):"r"(d1[q]),"r"(w),"l"(raw[1][q]));
                                raw[0][q]=v0;raw[1][q]=v1;
                            }else{
                                int w=toom_weight14<64>(p);
                                raw[0][q]+=int64_t(d0[q])*w;
                                raw[1][q]+=int64_t(d1[q])*w;
                            }
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[3]+=uint32_t(clock64())-diag_clock;
#if defined(ADA_SCAN32_MATRIX_BODY)
                    };
                    // Fixed immediate offsets preserve the common lane address
                    // across all five planes and ordered K32 iterations.
                    emit_coeff(V70Plane<0>{});emit_coeff(V70Plane<1>{});emit_coeff(V70Plane<2>{});
                    emit_coeff(V70Plane<3>{});emit_coeff(V70Plane<4>{});
#if defined(ADA_SCAN32_V71_BODY)
                    }
#endif
#else
                    }
#endif
#if defined(ADA_SCAN32_V73_BODY)
#pragma unroll
                    for(int side=0;side<2;++side){
                        uint32_t core_tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(core_tid) :: "memory");
                        uint32_t max_exponents[4];
#if defined(ADA_SCAN32_V79_BODY)
                        if constexpr(V79_ARM==319){
#pragma unroll
                            for(int q=0;q<4;++q)max_exponents[q]=xanchor[side][q];
                        }else if constexpr(V79_ARM&2){
#pragma unroll
                            for(int q=0;q<4;++q)max_exponents[q]=(both_anchors[side]>>(8*q))&63u;
                        }else
#endif
                        {
                            const uint32_t tag_a=v73_a_addr(&tags[(core_tid>>6)*16],core_tid&31);
                            const uint32_t tag_b=v73_bsingle_addr(&tags[AR+((core_tid>>5)&1)*32+(j+side)*8],core_tid&31);
                            v73_anchor_one(tag_a,tag_b,max_exponents);
                        }
#if defined(ADA_SCAN32_V79_BODY)
                        if constexpr(V79_ARM&1){
#pragma unroll
                            for(int q=0;q<4;q+=2){
                                const int row=wr*16+g+(q>=2?8:0);
                                const int col=AR+wc*32+(j+side)*8+2*t;
                                if constexpr(V79_ARM==319)
                                    // S(r) = 16*r + 1024*(r&3). col includes AR=64,
                                    // so the B-side adjustment is 4160 - 16*64 = 3136.
                                    a2_tri(false,false,16u*row+1024u*(row&3u)+v75_shared(tags),16u*col+1024u*(col&3u)+v75_shared(tags)+3136u,0u,0u,
                                    v73_planes(xplanes,row),v73_planes(xplanes,col),v73_planes(xplanes,col+1),
                                    max_exponents[q],max_exponents[q+1],prev[j+side][q],prev[j+side][q+1],
                                    low[side][q],high[side][q],low[side][q+1],high[side][q+1]);
                                else v79_replay_pair<(V79_ARM&4)!=0,(V79_ARM&8)!=0,(V79_ARM==319)>(tags[row],&tags[col],v73::swizzle(row),v73::swizzle(col),
                                    v73_planes(xplanes,row),v73_planes(xplanes,col),v73_planes(xplanes,col+1),
                                    max_exponents[q],max_exponents[q+1],prev[j+side][q],prev[j+side][q+1],
                                    low[side][q],high[side][q],low[side][q+1],high[side][q+1]);
                            }
                        }else{
#endif
#pragma unroll
                        for(int q=0;q<4;++q){
                            int row=wr*16+g+(q>=2?8:0);
                            int col=AR+wc*32+(j+side)*8+2*t+(q&1);
#if defined(ADA_SCAN32_V74_BODY)
                            prev[j+side][q]=v74_replay<V74_DIRECT>(tags[row],tags[col],v73::swizzle(row),v73::swizzle(col),
                                v73_planes(xplanes,row),v73_planes(xplanes,col),max_exponents[q],prev[j+side][q],low[side][q],high[side][q]);
#else
                            prev[j+side][q]=v73_replay(tags[row],tags[col],v73::swizzle(row),v73::swizzle(col),
                                v73_planes(xplanes,row),v73_planes(xplanes,col),max_exponents[q],prev[j+side][q],low[side][q],high[side][q]);
#endif
                        }
#if defined(ADA_SCAN32_V79_BODY)
                        }
#endif
                    }
#else
#pragma unroll
                    for(int q=0;q<4;++q){
                        int row=wr*16+g+(q>=2?8:0);
                        int col0=AR+wc*32+j*8+2*t+(q&1);
                        int col1=AR+wc*32+(j+1)*8+2*t+(q&1);
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
                        int64_t value0,value1;
                        if constexpr(SPLIT33){
                            // Never reconstruct 64-bit X on this specialization.
                            value0=0;value1=0;
                        }else if constexpr(SPLIT32){
                            value0=int64_t(low[0][q])+int64_t(high[0][q])*4096ll;
                            value1=int64_t(low[1][q])+int64_t(high[1][q])*4096ll;
                        }else if constexpr(MODE==19){
                            value0=raw[0][q]+raw_odd[0][q];
                            value1=raw[1][q]+raw_odd[1][q];
                        }else{
                            value0=raw[0][q];value1=raw[1][q];
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[3]+=uint32_t(clock64())-diag_clock;
                        const uint8_t *ar,*br0,*br1;
                        if constexpr(RAW){
                            if constexpr(V66_PREFETCH)ar=(wr<2?a_home:src)[row];
                            else ar=src[row];
                            br0=src[col0];br1=src[col1];
                        }else{
                            ar=a+size_t(r0+row)*k+32*s;
                            br0=b+size_t(c0+col0-AR)*k+32*s;
                            br1=b+size_t(c0+col1-AR)*k+32*s;
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
                        if constexpr(GRID59){
                            const uint32_t ga=uint32_t(meta[row].lo);
                            prev[j][q]=replay59<GRID_DIAG>(ar,br0,meta[row].p,meta[col0].p,ga,uint32_t(meta[col0].lo),prev[j][q],value0,&local_stats,diag_sample);
                            prev[j+1][q]=replay59<GRID_DIAG>(ar,br1,meta[row].p,meta[col1].p,ga,uint32_t(meta[col1].lo),prev[j+1][q],value1,&local_stats,diag_sample);
                        }else if constexpr(V69_B_DMA){
                            const uint32_t* xp=xplanes;
                            const auto ma=xplane68_get(xp,row);
                            prev[j][q]=replay46<false,-1,false,false,true>(ar,br0,ma,xplane68_get(xp,col0),prev[j][q],0,nullptr,low[0][q],high[0][q]);
                            prev[j+1][q]=replay46<false,-1,false,false,true>(ar,br1,ma,xplane68_get(xp,col1),prev[j+1][q],0,nullptr,low[1][q],high[1][q]);
#if defined(ADA_SCAN32_MATRIX_BODY)
                        }else if constexpr(XPLANE64){
                            const uint32_t* xp=xplanes;
                            const auto ma=xplane68_get(xp,row);
#if defined(ADA_SCAN32_V71_BODY)
#if defined(ADA_SCAN32_V72_BODY)
                            static_assert(V71_R15&&V71_NORMAL,"V72 inherits the admitted arithmetic domain");
                            prev[j][q]=v72_replay<V72_PACK,V72_QPAIR,V72_PRMT>(ar,br0,ma,xplane68_get(xp,col0),prev[j][q],low[0][q],high[0][q]);
                            prev[j+1][q]=v72_replay<V72_PACK,V72_QPAIR,V72_PRMT>(ar,br1,ma,xplane68_get(xp,col1),prev[j+1][q],low[1][q],high[1][q]);
#else
                            constexpr int split_radix=V71_R15?15:12;
                            prev[j][q]=v71_replay<split_radix,V71_NORMAL>(ar,br0,ma,xplane68_get(xp,col0),prev[j][q],low[0][q],high[0][q]);
                            prev[j+1][q]=v71_replay<split_radix,V71_NORMAL>(ar,br1,ma,xplane68_get(xp,col1),prev[j+1][q],low[1][q],high[1][q]);
#endif
#else
                            prev[j][q]=replay46<false,-1,false,false,true>(ar,br0,ma,xplane68_get(xp,col0),prev[j][q],0,nullptr,low[0][q],high[0][q]);
                            prev[j+1][q]=replay46<false,-1,false,false,true>(ar,br1,ma,xplane68_get(xp,col1),prev[j+1][q],0,nullptr,low[1][q],high[1][q]);
#endif
#endif
                        }else if constexpr(XPLANE64){
                            auto xp=reinterpret_cast<const uint32_t (*)[128]>(xplanes);
                            const auto ma=xplane64_get(xp,row);
                            prev[j][q]=replay46<false,-1,false,false,true>(ar,br0,ma,xplane64_get(xp,col0),prev[j][q],0,nullptr,low[0][q],high[0][q]);
                            prev[j+1][q]=replay46<false,-1,false,false,true>(ar,br1,ma,xplane64_get(xp,col1),prev[j+1][q],0,nullptr,low[1][q],high[1][q]);
                        }else if constexpr(SPLIT33){
                            prev[j][q]=replay46<false,-1,false,false,true>(ar,br0,meta[row].p,meta[col0].p,prev[j][q],0,nullptr,low[0][q],high[0][q]);
                            prev[j+1][q]=replay46<false,-1,false,false,true>(ar,br1,meta[row].p,meta[col1].p,prev[j+1][q],0,nullptr,low[1][q],high[1][q]);
                        }else{
                        prev[j][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br0,meta[row].p,meta[col0].p,prev[j][q],value0,local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
                        prev[j+1][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br1,meta[row].p,meta[col1].p,prev[j+1][q],value1,local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[4]+=uint32_t(clock64())-diag_clock;
                    }
#endif
                }
            }else{
#pragma unroll
                for(int j=0;j<4;++j){
                    int64_t raw[4]={};
#pragma unroll
                    for(int p=0;p<5;++p){
                        auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
                        auto bf=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                        for(int q=0;q<4;++q){
                            int w=toom_weight14<64>(p);
                            if constexpr(MAD){
                                int64_t v;
                                asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(w),"l"(raw[q]));
                                raw[q]=v;
                            }else raw[q]+=int64_t(d[q])*w;
                        }
                    }
#pragma unroll
                    for(int q=0;q<4;++q){
                        int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+j*8+2*t+(q&1);
                        const uint8_t *ar,*br;
                        if constexpr(RAW){ar=src[row];br=src[col];}
                        else{ar=a+size_t(r0+row)*k+32*s;br=b+size_t(c0+col-AR)*k+32*s;}
                        prev[j][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br,meta[row].p,meta[col].p,prev[j][q],raw[q],local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
                    }
                }
            }
        }else{
        int64_t raw[4][4]={};int low28[4][4]={},high28[4][4]={};
#pragma unroll
        for(int p=0;p<5;++p){
            auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bf=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q){
                    int weight=toom_weight14<B>(p);
                    if(SPLIT32){low28[j][q]+=d[q]*weight_lo28<B>(p);high28[j][q]+=d[q]*weight_hi28<B>(p);}
                    else if (MAD){int64_t v;asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(weight),"l"(raw[j][q]));raw[j][q]=v;}
                    else raw[j][q]+=int64_t(d[q])*weight;
                }
            }
        }
#pragma unroll
        for(int j=0;j<4;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=j*8+2*t+(q&1);
            const uint8_t* ar=a+size_t(r+row)*k+32*s;
            const uint8_t* br=b+size_t(c+col)*k+32*s;
            if (RAW){ar=src[wr*16+row];br=src[AR+wc*32+col];}
            const Meta15& aa=meta[wr*16+row];const Meta15& bb=meta[AR+wc*32+col];
            int64_t value=SPLIT32?int64_t(low28[j][q])+4096ll*high28[j][q]:raw[j][q];
            prev[j][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br,aa.p,bb.p,prev[j][q],value,local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
        }
        }
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
        if constexpr(V66_PREFETCH)if(v66::next(s,ng))v66_wait_a();
        // The existing end barrier makes other lanes' copies visible before reuse.
        __syncthreads();
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[5]+=uint32_t(clock64())-diag_clock;
    }
        if constexpr(PROFILE)if(lane==0&&stats){
            atomicAdd(&stats->calls,local_stats.calls);atomicAdd(&stats->all_clear,local_stats.all_clear);
            atomicAdd(&stats->mixed,local_stats.mixed);atomicAdd(&stats->all_residue,local_stats.all_residue);
            atomicAdd(&stats->lanes_residue,local_stats.lanes_residue);atomicAdd(&stats->loop_max_sum,local_stats.loop_max_sum);
            atomicAdd(&stats->carry_all,local_stats.carry_all);atomicAdd(&stats->carry_lanes,local_stats.carry_lanes);
        }
        if constexpr(GRID_DIAG)if(lane==0&&stats){
            atomicAdd(&stats->grid_calls,local_stats.grid_calls);
            atomicAdd(&stats->grid_fast_warps,local_stats.grid_fast_warps);
            atomicAdd(&stats->grid_fallback_warps,local_stats.grid_fallback_warps);
            atomicAdd(&stats->grid_ok_lanes,local_stats.grid_ok_lanes);
            atomicAdd(&stats->grid_vote_cycles,local_stats.grid_vote_cycles);
            atomicAdd(&stats->grid_fast_cycles,local_stats.grid_fast_cycles);
            atomicAdd(&stats->grid_fallback_cycles,local_stats.grid_fallback_cycles);
            atomicAdd(&stats->grid_total_cycles,local_stats.grid_total_cycles);
            atomicAdd(&stats->grid_meta_samples,local_stats.grid_meta_samples);
            atomicAdd(&stats->grid_meta_cycles,local_stats.grid_meta_cycles);
        }
#if defined(ADA_SCAN32_V79_BODY)
        if constexpr(V79_ARM==319) {
          // K32 keeps the FP32 state divided by 64. Undo it exactly once
          // before any Fold/digest/hit (including no-digest mode).
#pragma unroll
          for(int j=0;j<4;++j){
#pragma unroll
            for(int q=0;q<4;++q) prev[j][q]=__float_as_uint(__uint_as_float(prev[j][q])*0x1p6f);
          }
        }
#endif
        // Row fold across four lanes in precisely the official column order.
        if constexpr(PIPELINE_DIAG)diag_clock=uint32_t(clock64());
        uint32_t lo=0,hi=0;
#pragma unroll
        for(int j=0;j<4;++j)for(int v=0;v<4;++v){
            if(t==v){lo=scan_fold21(scan_fold21(lo,prev[j][0]),prev[j][1]);hi=scan_fold21(scan_fold21(hi,prev[j][2]),prev[j][3]);}
            lo=__shfl_sync(0xffffffffu,lo,v,4);hi=__shfl_sync(0xffffffffu,hi,v,4);
        }
        uint32_t words[16];
#pragma unroll
        for(int i=0;i<8;++i){words[i]=__shfl_sync(0xffffffffu,lo,4*i);words[8+i]=__shfl_sync(0xffffffffu,hi,4*i);}
        if constexpr(PIPELINE_DIAG){diag_cycles[6]=uint32_t(clock64())-diag_clock;diag_clock=uint32_t(clock64());}
        if(lane==0){
            uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
            int out_r=tr,out_c=tc;
            if constexpr(FIXED_OUTPUT){
                // No coordinate carried across K32; uniform special registers
                // are reread after all K windows for the final proof output.
                uint32_t cta,tid;
                asm volatile("mov.u32 %0, %%ctaid.x;mov.u32 %1, %%tid.x;"
                    :"=r"(cta),"=r"(tid)::"memory");
#if defined(ADA_SCAN32_V75_BODY)
#if defined(ADA_SCAN32_V79_BODY)
                if constexpr(V79_ARM==319){
                    // Do not carry the panel coordinates across the hot loop.
#ifdef ADA_SCAN32_W96_BODY
                    const auto tile=w96_tile(cta);
                    if(tile.row==768u && tid>=256u)return;
                    out_r=int(tile.row)/16+int(tid/64u);
#else
                    const auto tile=folded_tile(cta);
                    out_r=int(tile.row)*4+int(tid/64u);
#endif
                    out_c=int(tile.col)*2+int((tid/32u)&1u);
                } else
#endif
                {
                const auto nt=v75::tile(cta);
                out_r=int(nt.row)*4+int(tid/64u);
                out_c=int(nt.col)*2+int((tid/32u)&1u);
                }
#else
                out_r=int(cta%25u)*4+int(tid/64u);
                out_c=int(cta/25u)*2+int((tid/32u)&1u);
#endif
            }
            size_t id=size_t(out_r)*(FIXED_OUTPUT?320:(n/32))+out_c;
            if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
            bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
            if(ok){uint32_t x=atomicAdd(count,1u);if(x<uint32_t(FIXED_OUTPUT?32000:(m/16)*(n/32)))hits[x]=(uint32_t(out_r)<<16)|uint32_t(out_c);}
        }
        if constexpr(PIPELINE_DIAG){
            diag_cycles[7]=lane==0?uint32_t(clock64())-diag_clock:0u;
            size_t base=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)*13;
            for(int i=0;i<13;++i)pipeline_diag[base+i]=diag_cycles[i];
        }
        if constexpr(REPLAY_DIAG_STAGE>=0){
            size_t base=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)*2;
            pipeline_diag[base]=replay_diag_cycles[0];
            pipeline_diag[base+1]=replay_diag_cycles[1];
        }
}
