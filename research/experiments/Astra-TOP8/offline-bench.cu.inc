// SPDX-License-Identifier: ISC
// ASTRA-TOP8 offline trial. This executable accepts only deterministic local
// synthetic matrices; there is no job input, wallet, pool, host adapter or network client.
#include <chrono>
#include <limits>

static uint32_t cpu_prmt(uint32_t a, uint32_t b, unsigned sel) {
    uint32_t out=0;
    for (unsigned i=0;i<4;++i) {
        unsigned c=(sel>>(4*i))&15u, j=c&7u;
        unsigned byte=(((j<4)?a:b)>>(8*(j&3u)))&255u;
        if(c&8u) byte=(byte&128u)?255u:0u;
        out|=byte<<(8*i);
    }
    return out;
}
static void cpu_selftest() {
    unsigned cases=0;
    for(unsigned a=0;a<128;++a) for(unsigned b=0;b<128;++b) {
        // Finite nonnegative FP32 patterns with every possible top byte.
        uint32_t p0=cpu_prmt(a<<24,b<<24,0x7f3b);
        uint32_t p1=cpu_prmt((127u-a)<<24,(127u-b)<<24,0x7f3b);
        uint32_t q=cpu_prmt(p0,p1,0x7531);
        if ((p0&0x00ff00ffu)||(p1&0x00ff00ffu)
            || cpu_prmt(q,0,0x1404)!=p0 || cpu_prmt(q,0,0x3424)!=p1)
            throw std::runtime_error("TOP8 CPU PRMT model mismatch");
        cases+=2;
    }
    for(unsigned a=0;a<=5;++a) for(unsigned b=0;b<=5;++b) {
        uint32_t lo=0x2800u+(a<<10), hi=0x2800u+(b<<10);
        uint32_t p0=lo|(hi<<16), p1=hi|(lo<<16), q=cpu_prmt(p0,p1,0x7531);
        if(cpu_prmt(q,0,0x1404)!=p0||cpu_prmt(q,0,0x3424)!=p1)
            throw std::runtime_error("TOP8 CPU fallback mismatch");
        cases+=2;
    }
    for(unsigned x=0;x<256;++x) {
        if((x&127u)==127u) continue; // E4M3FN NaNs outside contract
        for(bool is_a:{false,true}) {
            unsigned e=(x>>3)&15u, enc=v100::encode_e5m2_anchor(uint8_t(x),is_a);
            unsigned expected=e<12?0u:((is_a?3u:4u)+8u*(e-12u))*4u;
            if(enc!=expected || enc&128u) throw std::runtime_error("anchor sign/domain contract failed");
        }
    }
    std::printf("[ASTRA_TOP8_CPU] representation_roundtrips=%u errors=0 finite_encodings=254 PASS\n",cases);
}

__global__ void astra_top8_prmt_test(unsigned* errors) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=16384u+36u) return;
    uint32_t p0,p1;
    if(id<16384u) {
        unsigned a=id>>7,b=id&127u;
        asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p0) : "r"(a<<24), "r"(b<<24));
        asm volatile("prmt.b32 %0,%1,%2,0x7f3b;" : "=r"(p1) : "r"((127u-a)<<24), "r"((127u-b)<<24));
    } else {
        id-=16384u;
        unsigned lo=0x2800u+((id/6u)<<10), hi=0x2800u+((id%6u)<<10);
        p0=lo|(hi<<16); p1=hi|(lo<<16);
    }
    uint32_t q=v106::astra_top8_pack(p0,p1);
    if((p0&0x00ff00ffu)||(p1&0x00ff00ffu)
       ||v106::astra_top8_unpack<0>(q)!=p0||v106::astra_top8_unpack<1>(q)!=p1)
        atomicAdd(errors,1u);
}

static int offline_run(int dev, int seconds) {
    cpu_selftest();
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop,dev));
    if(prop.major!=8||prop.minor!=9) throw std::runtime_error("this trial requires SM89");
    NvmlMeter nvml(dev);
    std::printf("[ASTRA_TOP8_GPU] %s SM%d%d, driver power_limit=%.2fW, NVML=%s; synthetic OFFLINE ONLY\n",
        prop.name,prop.major,prop.minor,nvml.pl_w,nvml.ok?"ON":"OFF");

    Buffer<unsigned> errors(1); ck(cudaMemset(errors.p,0,4));
    astra_top8_prmt_test<<<(16384u+36u+255u)/256u,256>>>(errors.p);
    ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
    unsigned gerr=0;ck(cudaMemcpy(&gerr,errors.p,4,cudaMemcpyDeviceToHost));
    if(gerr) throw std::runtime_error("GPU PRMT roundtrip mismatch");
    std::printf("[ASTRA_TOP8_GPU_PRMT] tested=16420 errors=0 PASS\n");

    const void* base=scan_lookup_v106("v106_spread_p8hoist");
    const void* base_fb=scan_lookup_v106("v106_spread_p8hoist_fb");
    const void* base_x=scan_lookup_v106("v106_xray_spread_p8hoist");
    const void* top=reinterpret_cast<const void*>(v106::astra_top8_scan_3cta<true,true,true,true,false,false>);
    const void* top_fb=reinterpret_cast<const void*>(v106::astra_top8_scan_3cta<true,true,true,true,true,false>);
    const void* top_x=reinterpret_cast<const void*>(v106::astra_top8_scan_3cta<true,true,true,true,false,true>);
    const void* oracle=scan_lookup_32(ADA_V79_FN);
    const void* tri_pa=scan_lookup_32("tri_z0_pack_a");
    const void* tri_pb=scan_lookup_32("tri_z0_pack_b");
    const void* pack_a=scan_lookup_v106("v106_pack_a_v106");
    const void* pack_b=scan_lookup_v106("v106_pack_b_v106");
    if(!base||!base_fb||!base_x||!top||!top_fb||!top_x||!oracle||!tri_pa||!tri_pb||!pack_a||!pack_b)
        throw std::runtime_error("missing offline benchmark function");
    v106_check_resource(base,"FROZEN_V106",3,false);
    v106_check_resource(base_fb,"FROZEN_V106_FB",3,false);
    v106_check_resource(top,"ASTRA_TOP8",3,false);
    v106_check_resource(top_fb,"ASTRA_TOP8_FB",3,false);
    v106_check_resource(base_x,"FROZEN_V106_XRAY",0,true);
    v106_check_resource(top_x,"ASTRA_TOP8_XRAY",0,true);
    v106_check_resource(oracle,"CTRL319",3,false);
    v106_check_resource(pack_a,"SAME_PACK_A",0,false);
    v106_check_resource(pack_b,"SAME_PACK_B",0,false);

    constexpr int M=1600,N=10240,K=4096,TILES=32000;
    constexpr double MACS=double(M)*N*K;
    constexpr size_t ASIZE=size_t(M)*K,BSIZE=size_t(N)*K;
    std::vector<uint8_t> a(ASIZE),b(BSIZE);
    XorShift32 rng(0x20261226u);
    for(auto& x:a)x=sample_pearl_fp8(rng);
    for(auto& x:b)x=sample_pearl_fp8(rng);
    uint32_t hkey[8]={0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint32_t hbound[8]={0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0x00ffffffu};

    Buffer<uint8_t> da(ASIZE),db(BSIZE);
    Buffer<uint8_t> ta(25u*128u*v106::STRIDE),tb(160u*128u*v106::STRIDE);
    Buffer<uint8_t> pa(25u*128u*v106::STRIDE),pb(160u*128u*v106::STRIDE);
    Buffer<uint32_t> key(8),bound(8),count(1),hits(TILES),dig(size_t(TILES)*8),fb(1);
    Buffer<unsigned long long> diag(7);
    ck(cudaMemcpy(key.p,hkey,32,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(bound.p,hbound,32,cudaMemcpyHostToDevice));
    uint32_t* n32=nullptr; unsigned long long* n64=nullptr;

    auto upload=[&](const std::vector<uint8_t>& av,const std::vector<uint8_t>& bv) {
        ck(cudaMemcpy(da.p,av.data(),ASIZE,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(db.p,bv.data(),BSIZE,cudaMemcpyHostToDevice));
    };
    auto prep_a=[&]() {v106_launch(pack_a,dim3(M*128/32),dim3(256),nullptr,da.p,pa.p);};
    auto prep_b=[&]() {v106_launch(pack_b,dim3(N*128/32),dim3(256),nullptr,db.p,pb.p);};
    auto launch=[&](const void* fn,uint32_t* out,uint32_t* fbp,unsigned long long* xp) {
        v106_launch_scan_on(fn,4000u,nullptr,pa.p,pb.p,key.p,bound.p,count.p,hits.p,out,fbp,xp);
    };
    auto reset=[&]() {
        ck(cudaMemset(count.p,0,4));
        ck(cudaMemset(fb.p,0,4));
        ck(cudaMemset(dig.p,0xff,size_t(TILES)*32));
    };
    auto digest=[&]() {
        std::vector<uint32_t> d(size_t(TILES)*8);
        ck(cudaMemcpy(d.data(),dig.p,d.size()*4,cudaMemcpyDeviceToHost));
        return d;
    };
    auto sorted_hits=[&]() {
        uint32_t n=0;ck(cudaMemcpy(&n,count.p,4,cudaMemcpyDeviceToHost));
        if(n>TILES) throw std::runtime_error("hit count outside test buffer");
        std::vector<uint32_t> v(n);
        if(n)ck(cudaMemcpy(v.data(),hits.p,n*4,cudaMemcpyDeviceToHost));
        std::sort(v.begin(),v.end());return v;
    };

    // Two complete 32,000-tile datasets, 16 independent CPU scalar tiles each.
    // Compare *both* production and count-fallback specializations, full digest and hits.
    auto exactness=[&](const char* name,const std::vector<uint8_t>& av,const std::vector<uint8_t>& bv,bool stress) {
        upload(av,bv);
        v106_launch(tri_pa,dim3(M*128/32),dim3(256),nullptr,da.p,ta.p);
        v106_launch(tri_pb,dim3(N*128/32),dim3(256),nullptr,db.p,tb.p);
        reset();
        const uint8_t* nu8=nullptr; const uint64_t* nu64=nullptr;
        WarpStats32* nuls=nullptr;uint32_t* nulp=nullptr;
        const Meta15* ma=reinterpret_cast<const Meta15*>(ta.p);
        const Meta15* mb=reinterpret_cast<const Meta15*>(tb.p);
        v106_launch(oracle,dim3(4000),dim3(256),nullptr,
            da.p,db.p,nu8,nu8,ma,mb,nu64,M,N,K,key.p,bound.p,count.p,hits.p,dig.p,nuls,nulp);
        ck(cudaGetLastError());ck(cudaDeviceSynchronize());
        const auto ref=digest(),rh=sorted_hits();
        const int ids[16]={0,1,17,319,1024,5000,12345,20000,31360,31361,31680,31681,31700,31990,31998,31999};
        for(int id:ids) {
            int r0=(id/320)*16,c0=(id%320)*32;
            uint32_t msg[16]={},expected[8];
            for(int r=0;r<16;++r)for(int c=0;c<32;++c)
                msg[r]=scan_fold21(msg[r],dot(av.data()+size_t(r0+r)*K,bv.data()+size_t(c0+c)*K,K));
            blake3_keyed64(hkey,msg,expected);
            for(int w=0;w<8;++w)if(expected[w]!=ref[size_t(id)*8+w])
                throw std::runtime_error("CTRL319 independent CPU scalar mismatch");
        }
        prep_a();prep_b();ck(cudaDeviceSynchronize());
        uint32_t base_count=0,top_count=0;
        for(int arm=0;arm<4;++arm) {
            const void* fn=(arm==0?base:arm==1?top:arm==2?base_fb:top_fb);
            reset();launch(fn,dig.p,arm>=2?fb.p:n32,n64);
            ck(cudaGetLastError());ck(cudaDeviceSynchronize());
            const auto d=digest(),h=sorted_hits();
            uint32_t f=0;ck(cudaMemcpy(&f,fb.p,4,cudaMemcpyDeviceToHost));
            size_t diff=0;for(size_t i=0;i<d.size();++i)diff+=(d[i]!=ref[i]);
            bool ok=(diff==0&&h==rh);
            if(arm==2)base_count=f;if(arm==3)top_count=f;
            std::printf("[ASTRA_TOP8_EXACT] dataset=%s arm=%s%s cpu_tiles=16 tiles=32000 diff_words=%zu hits=%zu/%zu fallback=%u %s\n",
                name,(arm&1)?"TOP8":"FROZEN",arm>=2?"_FB":"",diff,h.size(),rh.size(),f,ok?"PASS":"FAIL");
            if(!ok)throw std::runtime_error("full exactness mismatch");
        }
        if(base_count!=top_count || (stress&&!base_count)) throw std::runtime_error("fallback count contract mismatch");
    };
    auto astress=a,bstress=b;
    auto stress_tail=[&](std::vector<uint8_t>& mat,int rows) {
        for(int r=rows-32;r<rows;++r)for(int k=0;k<K;++k){
            int kind=r-(rows-32);
            unsigned sign=(k&1)?128u:0u,x=0;
            if(kind<4)x=0u;
            else if(kind<8)x=sign|unsigned((k&3)<<3)|unsigned((k&6)+1);
            else if(kind<16)x=sign|(11u<<3)|unsigned(k&7);
            else if(kind<24)x=sign|0x7eu;
            else {x=rng.next()&255u;if((x&127u)==127u)x^=1u;}
            mat[size_t(r)*K+k]=uint8_t(x);
        }
    };
    stress_tail(astress,M);stress_tail(bstress,N);
    exactness("adversarial",astress,bstress,true);
    exactness("synthetic_reference",a,b,false);
    std::puts("[ASTRA_TOP8_EXACT_GATE] all production and counted digests PASS");

    // Same pack and same inputs. B pack is amortized per fixture, but reported.
    upload(a,b);
    Timer tbpack,tscan,tfull;
    ck(cudaEventRecord(tbpack.a));prep_b();ck(cudaEventRecord(tbpack.b));
    ck(cudaEventSynchronize(tbpack.b));float b_ms=0;ck(cudaEventElapsedTime(&b_ms,tbpack.a,tbpack.b));
    prep_a();ck(cudaDeviceSynchronize());
    std::printf("[ASTRA_TOP8_BPACK] ms=%.4f B amortized once per fixture\n",b_ms);
    using Clock=std::chrono::steady_clock;
    auto secs=[](Clock::time_point a0,Clock::time_point b0){return std::chrono::duration<double>(b0-a0).count();};
    struct Stats{double scan=0,full=0,wall=0,mhz=0,w=0;int n=0,samples=0;};
    auto timed=[&](const void* fn,const char* label) {
        auto warm=Clock::now();
        do {prep_a();ck(cudaMemsetAsync(count.p,0,4));launch(fn,n32,n32,n64);ck(cudaDeviceSynchronize());} while(secs(warm,Clock::now())<5.0);
        Stats st;double sc=0,fu=0,sm=0,pw=0;
        auto wall=Clock::now(),last_nvml=wall;
        do {
            ck(cudaEventRecord(tfull.a));prep_a();ck(cudaMemsetAsync(count.p,0,4));
            ck(cudaEventRecord(tscan.a));launch(fn,n32,n32,n64);ck(cudaEventRecord(tscan.b));
            ck(cudaEventRecord(tfull.b));ck(cudaEventSynchronize(tfull.b));
            float ms=0,full=0;ck(cudaEventElapsedTime(&ms,tscan.a,tscan.b));ck(cudaEventElapsedTime(&full,tfull.a,tfull.b));
            sc+=ms;fu+=full;++st.n;
            auto now=Clock::now();
            if(secs(last_nvml,now)>=0.25){double mhz=0,w=0;if(nvml.sample(mhz,w)){sm+=mhz;pw+=w;++st.samples;}last_nvml=now;}
        }while(secs(wall,Clock::now())<seconds);
        st.wall=secs(wall,Clock::now());st.scan=MACS*st.n/(sc*1e9);st.full=MACS*st.n/(fu*1e9);
        if(st.samples){st.mhz=sm/st.samples;st.w=pw/st.samples;}
        std::printf("[ASTRA_TOP8_WINDOW] %s duration=%.2fs scans=%d scan_TMAC=%.5f full_TMAC=%.5f wall_TMAC=%.5f SM_MHz=%.1f W=%.2f TMAC_perW=%.6f\n",
            label,st.wall,st.n,st.scan,st.full,MACS*st.n/(st.wall*1e12),st.mhz,st.w,st.w?st.full/st.w:0.0);
        std::fflush(stdout);return st;
    };
    const Stats b0=timed(base,"BASE_ABBA_1"),t0=timed(top,"TOP8_ABBA_1"),
                t1=timed(top,"TOP8_ABBA_2"),b1=timed(base,"BASE_ABBA_2");
    double g0=100.0*(t0.full/b0.full-1),g1=100.0*(t1.full/b1.full-1);
    double s0=100.0*(t0.scan/b0.scan-1),s1=100.0*(t1.scan/b1.scan-1);
    bool power_known=nvml.ok&&b0.w>0&&b1.w>0&&t0.w>0&&t1.w>0;
    bool energy=power_known&&t0.full/t0.w>b0.full/b0.w&&t1.full/t1.w>b1.full/b1.w;
    const bool candidate=g0>=1&&g1>=1&&s0>0&&s1>0&&energy;
    std::printf("[ASTRA_TOP8_PERF] paired_full_gain=%+.3f%%,%+.3f%% paired_scan_gain=%+.3f%%,%+.3f%% energy_improved=%s candidate=%s (not statistical certification)\n",
        g0,g1,s0,s1,energy?"yes":"no/unavailable",candidate?"KEEP_FOR_REPEAT":"PARK_OR_RETEST");

    auto xray=[&](const void* fn,const char* label) {
        ck(cudaMemset(count.p,0,4));ck(cudaMemset(diag.p,0,7*sizeof(unsigned long long)));
        launch(fn,n32,n32,diag.p);ck(cudaDeviceSynchronize());
        unsigned long long h[7]={};ck(cudaMemcpy(h,diag.p,sizeof h,cudaMemcpyDeviceToHost));
        if(!h[6])throw std::runtime_error("empty X-ray");
        std::printf("[ASTRA_TOP8_XRAY] %s samples=%llu S0=%.1f S1=%.1f S2=%.1f S3=%.1f K32_total=%.1f iterations=%.4f\n",
            label,h[6],double(h[0])/h[6],double(h[1])/h[6],double(h[2])/h[6],double(h[3])/h[6],double(h[4])/h[6],double(h[5])/h[6]);
    };
    xray(base_x,"FROZEN");xray(top_x,"TOP8");
    std::puts("[ASTRA_TOP8_DONE] offline; repeat ABBA before production promotion");
    return candidate?0:2;
}
int main(int argc,char** argv) {
    try {
        if(argc==2&&!std::strcmp(argv[1],"--selftest")){cpu_selftest();return 0;}
        if(argc==2&&!std::strcmp(argv[1],"--version")){std::puts("Astra-TOP8 trial; frozen V106 f3e95f79; offline-only");return 0;}
        if(argc<2||std::strcmp(argv[1],"--run")||argc>4){
            std::puts("Usage: Astra-TOP8.exe --selftest | --version | --run [device=0] [seconds=60]");
            return argc==1?0:1;
        }
        int dev=argc>=3?std::stoi(argv[2]):0, seconds=argc>=4?std::stoi(argv[3]):60;
        if(dev<0||seconds<10||seconds>120)throw std::runtime_error("device >=0 and seconds in [10,120] required");
        return offline_run(dev,seconds);
    }catch(const std::exception& e){std::fprintf(stderr,"[ASTRA_TOP8_FAIL] %s\n",e.what());return 1;}
}
