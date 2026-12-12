// V64 retains the authenticated pipe v1 and only adds one GPU selection.
static constexpr const char* ADA_V64_BACKEND="SCAN32_4x2_V64_XPLANE";
static constexpr const char* ADA_V64_FN="ada_scan32<4,2,18,false,6,false,-1,false,true,true>";
#include "ada_v72_mode.h"
#include "ada_v73_mode.h"
#include "ada_v74_mode.h"
#include "ada_v75_mode.h"
#ifdef ADA_V79_LOCAL
#include "ada_v79_mode.h"
#ifdef ADA_V80_SIGNED
#include "ada_v80_tags.h"
#endif
#endif
#include "ada_v75_pack.h"
#include "ada_v73_anchor.h"
#include "ada_v71_carry.h"
struct XPlane64Buffers{
    int device;
    const bool valuation;
    Buffer<uint32_t> a{size_t(1600)*128*5},b{size_t(10240)*128*5};
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    std::unique_ptr<Buffer<uint8_t>> native_a;
    bool b_records=false;
    explicit XPlane64Buffers(int dev,bool val):device(dev),valuation(val){}
    const char* pack(bool records) const {
        if(valuation&&!records)throw std::runtime_error("V74 valuation requires record layout");
        return valuation?"v74_valuation_pack":records?"v71_exact_row_pack":"xplane64_pack";
    }
};
static std::unique_ptr<XPlane64Buffers>& xplane64_slot(bool valuation){
    // Separate encoding identity and B generation during fair warm ABBA.
    // The rejected buffer is released after the final event is synchronized.
    static std::unique_ptr<XPlane64Buffers> slots[2];
    return slots[int(valuation)];
}
static XPlane64Buffers& xplane64_buffers(int dev,bool valuation=false){
    auto& slot=xplane64_slot(valuation);
    if(!slot)slot=std::make_unique<XPlane64Buffers>(dev,valuation);
    if(slot->device!=dev)throw std::runtime_error("XPlane sidecar ownership changed GPU");
    return *slot;
}
static void xplane64_a(XPlane64Buffers& z,const uint8_t* a,bool records=false){
    scan_launch32(scan_ref32(z.pack(records)),1600*128/32,256,a,z.a.p,1600,128);
    ck(cudaGetLastError());
}
static const Meta15* xplane75_a(XPlane64Buffers& z,const uint8_t* raw,const uint64_t* lut) {
    if(!z.valuation||!z.native_a||!lut)throw std::runtime_error("V75 encoded A owner was not admitted");
    scan_launch32(scan_ref32("v75_native_pack_a"),v75::rows*v75::windows/32,256,
        raw,z.native_a->p,z.a.p,lut);
    ck(cudaGetLastError());
    return reinterpret_cast<const Meta15*>(z.native_a->p);
}
static bool xplane64_b(XPlane64Buffers& z,const std::shared_ptr<Buffer<uint8_t>>& b,bool records=false,bool refresh=false){
    if(!b)throw std::runtime_error("XPlane missing quantized B identity");
    if(z.owner_b==b&&z.b_records==records&&!refresh)return false;
    scan_launch32(scan_ref32(z.pack(records)),10240*128/32,256,b->p,z.b.p,10240,128);
    ck(cudaGetLastError());
    // B is immutable while the reference lives; every consumer is ordered
    // after this launch on the original default stream.
    z.owner_b=b;z.b_records=records;
    return true;
}
// Preserve the five signed Toom coefficients in the low 40 bits.
static std::vector<uint64_t> pack59_lut(){
    auto p=v4_pack18(toom_table14<64>());
    for(unsigned i=0;i<256;++i){
        if((i&127u)==127u)continue;
        int x=fixed_fp8(uint8_t(i));
        p[i]|=uint64_t(x<0?-x:x)<<40;
    }
    return p;
}
struct ScanBuffers25{
    Buffer<uint8_t> da,db,ad,bd;
    Buffer<Meta15> am,bm;Buffer<uint32_t> dk,dt,count,hits,dig;
    Buffer<uint64_t> p64;Timer timer,split_timer;
    std::unique_ptr<Buffer<uint64_t>> p71,p75;
#ifdef ADA_V80_SIGNED
    std::unique_ptr<Buffer<uint64_t>> p80;
#endif
    const uint64_t* prepared_a_lut(bool signed_tags=false){
#ifdef ADA_V80_SIGNED
        auto& slot=signed_tags?p80:p75;
#else
        if(signed_tags)throw std::runtime_error("signed A tag table is unavailable");
        auto& slot=p75;
#endif
        if(!slot){
            auto lut=v4_pack18(toom_table14<64>());
            for(unsigned i=0;i<256;++i){
                const auto tag=
#ifdef ADA_V80_SIGNED
                    signed_tags?v80::tag(uint8_t(i)):
#endif
                    v73::tag(uint8_t(i));
                lut[i]=(lut[i]&0xffffffffffull)|(uint64_t(tag)<<48);
            }
            auto tmp=std::make_unique<Buffer<uint64_t>>(lut.size());
            ck(cudaMemcpy(tmp->p,lut.data(),lut.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
            slot=std::move(tmp);
        }
        return slot->p;
    }
    const uint64_t* r15_lut(){
        if(!p71){
            auto lut=v4_pack18(toom_table14<64>());
            for(auto& x:lut)x=v71_pack_b_signs(x);
            auto tmp=std::make_unique<Buffer<uint64_t>>(lut.size());
            ck(cudaMemcpy(tmp->p,lut.data(),lut.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
            p71=std::move(tmp);
        }
        return p71->p;
    }
    std::unique_ptr<Buffer<uint32_t>> pa41,pb41;
    Buffer<uint32_t> fallback41{1};
    void ensure41(size_t a,size_t b){if(!pa41)pa41=std::make_unique<Buffer<uint32_t>>(a/32*29);if(!pb41)pb41=std::make_unique<Buffer<uint32_t>>(b/32*29);}
    std::vector<uint8_t> last_b;std::shared_ptr<Buffer<uint8_t>> last_b27;std::string packed_mode;
    ScanBuffers25(size_t a,size_t b,int tiles,bool sm120,int m,int n,int k):
      da(a),db(b),ad(sm120?a:1),bd(sm120?b:1),am(1),bm(1),
      dk(8),dt(8),count(1),hits(tiles),dig(size_t(tiles)*8),p64(256){}
};

static void pack41(const uint8_t* src,uint32_t* dst,size_t bytes){int groups=int(bytes/32);scan_launch32(scan_ref32("prepack41"),(groups*8+255)/256,256,src,dst,groups);ck(cudaGetLastError());}

static bool v75_native_layout(const std::string& mode){
#ifdef ADA_V79_LOCAL
    if(mode==ADA_V79_BACKEND)return true;
#endif
    return mode==ADA_V75_BACKEND;
}
static bool production_signed_a_tags(const std::string& mode){
#ifdef ADA_V79_LOCAL
    return ADA_PAIR_SIGNED_TAGS&&mode==ADA_V79_BACKEND;
#else
    (void)mode;
    return false;
#endif
}
static const char* v75_native_fn(const std::string& mode){
#ifdef ADA_V79_LOCAL
    if(mode==ADA_V79_BACKEND)return ADA_V79_FN;
#endif
    return ADA_V75_FN;
}

#ifdef ADA_V79_LOCAL
static bool qualify_v79(int dev,const ResidentJob27& job,ScanBuffers25& z,int m,int n,int k,
    const uint32_t* dk,const uint32_t* dt,uint32_t* count,uint32_t* hits,uint32_t* digest,
    const std::vector<uint32_t>& reference,const std::vector<uint32_t>& expected,float& best) {
    const void* ctrl=scan_ref32(ADA_V75_FN);
    const void* cand=scan_ref32(ADA_V79_FN);
    for(const void* fn : {ctrl,cand}){
        cudaFuncAttributes p{};int occupancy=0;
        cudaError_t err=cudaFuncGetAttributes(&p,fn);
        if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,fn,256,0);
        const bool pass=err==cudaSuccess&&p.binaryVersion==89&&p.numRegs<=80&&p.localSizeBytes==0
            &&p.sharedSizeBytes==32768u&&occupancy>=3;
        std::printf("[ADA_" ADA_PAIR_REVISION "_RESOURCE] arm=%s regs=%d shared=%zu local=%zu cta=%d eligible=%d\n",
            fn==ctrl?"V75":ADA_PAIR_REVISION,p.numRegs,p.sharedSizeBytes,p.localSizeBytes,occupancy,int(pass));
        if(err!=cudaSuccess)(void)cudaGetLastError();
        if(!pass)return false;
    }
    // Both arms use exactly the same A pack, resident immutable B, prep,
    // dimensions and CUDA stream. Only the verified native search kernel differs.
    auto& xp=xplane64_buffers(dev,true);
    const auto* r15=z.r15_lut();
    const auto* a_lut=z.prepared_a_lut();
    const auto* paired_lut=z.prepared_a_lut(ADA_PAIR_SIGNED_TAGS);
    const size_t tiles=size_t(m/16)*(n/32);
    if(!job.a||!job.b||!xp.native_a||!xp.b_records||xp.owner_b!=job.b||reference.size()!=tiles*8)
        throw std::runtime_error("paired startup owner or reference mismatch");
    Timer whole, stages;
    std::vector<uint32_t> got(reference.size());
    auto trial=[&](bool test,bool cold,bool check,const char* label,float& t)->bool {
        ck(cudaMemsetAsync(count,0,4));
        if(check)ck(cudaMemsetAsync(digest,0xff,reference.size()*4));
        ck(cudaEventRecord(whole.a));
        const auto* encode=xplane75_a(xp,job.a->p,test?paired_lut:a_lut);
        ck(cudaEventRecord(stages.a));
        if(cold)(void)xplane64_b(xp,job.b,true,true);
        else if(xp.owner_b!=job.b||!xp.b_records)return false;
        ck(cudaEventRecord(stages.b));
        scan_launch32(test?cand:ctrl,(m/64)*(n/64),256,job.a->p,job.b->p,
            reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
            encode,z.bm.p,r15,m,n,k,dk,dt,count,hits,check?digest:nullptr,nullptr,nullptr);
        ck(cudaGetLastError());ck(cudaEventRecord(whole.b));ck(cudaEventSynchronize(whole.b));
        ck(cudaEventElapsedTime(&t,whole.a,whole.b));
        uint32_t size=0;ck(cudaMemcpy(&size,count,4,cudaMemcpyDeviceToHost));
        if(size>tiles||size!=expected.size()||!std::isfinite(t)||t<=0)return false;
        std::vector<uint32_t> actual(size);
        if(size)ck(cudaMemcpy(actual.data(),hits,4*size,cudaMemcpyDeviceToHost));
        std::sort(actual.begin(),actual.end());
        if(actual!=expected)return false;
        if(check){
            ck(cudaMemcpy(got.data(),digest,got.size()*4,cudaMemcpyDeviceToHost));
            if(got!=reference)return false;
            float a_ms=0,b_ms=0,scan_ms=0;
            ck(cudaEventElapsedTime(&a_ms,whole.a,stages.a));ck(cudaEventElapsedTime(&b_ms,stages.a,stages.b));
            ck(cudaEventElapsedTime(&scan_ms,stages.b,whole.b));
            std::printf("[ADA_" ADA_PAIR_REVISION "_PREP_ABBA] arm=%s run=%s cold_B=%d A_ms=%.6f B_ms=%.6f scan_ms=%.6f total_ms=%.6f\n",
                test?ADA_PAIR_REVISION:"V75",label,int(cold),a_ms,b_ms,scan_ms,t);
        }
        return true;
    };
    float cold0=0,cold1=0,a1=0,b1=0,b2=0,a2=0,ignored=0;
    auto warm=[&](bool test,const char* label,float& t){return trial(test,false,false,"plain_prewarm",ignored)&&trial(test,false,true,label,t);};
    auto checked_control=[](bool pass){
        if(!pass)throw std::runtime_error("paired gate: admitted V75 control no longer matches");
        return true;
    };
    const bool exact=checked_control(trial(false,true,true,"cold",cold0))&&trial(true,true,true,"cold",cold1)
        &&checked_control(warm(false,"A1",a1))&&warm(true,"B1",b1)&&warm(true,"B2",b2)
        &&checked_control(warm(false,"A2",a2));
    if(!exact){
        std::fprintf(stderr,"[ADA_" ADA_PAIR_REVISION "_ADMISSION] exact_gate=FAIL credit=0 retain=V75\n");
        return false; // existing independently qualified result remains intact.
    }
    constexpr float guard=1.842f;
    const float am=(a1+a2)*0.5f,bm=(b1+b2)*0.5f;
    const float saved=am-bm,pct=100.f*(am/bm-1.f);
    const bool select=b1<a1&&b2<a2&&cold1<cold0&&saved>=guard;
    std::printf("[ADA_" ADA_PAIR_REVISION "_ABBA] real_job=1 credit=0 scope=pack_scan_only all_tiles=%zu "
        "A1_ms=%.6f B1_ms=%.6f B2_ms=%.6f A2_ms=%.6f cold_A_ms=%.6f cold_B_ms=%.6f "
        "saved_ms=%.6f gain_gpu_pct=%.4f gate_min_ms=%.3f digest_exact=1 plain_hit_set_exact=1 selected=%s\n",
        tiles,a1,b1,b2,a2,cold0,cold1,saved,pct,guard,select?ADA_V79_BACKEND:ADA_V75_BACKEND);
    if(select)best=bm;
    return select;
}
#endif

int production_scan21(const std::string& dir,bool cpu,const std::string& results,int selected,const std::string& mode,const ResidentJob27* job){
    auto params=read(dir+"/params.bin",84);
    if(std::memcmp(params.data(),"PRLSCN01",8))throw std::runtime_error("bad production bundle");
    int m=int(le(params.data()+8)),n=int(le(params.data()+12)),k=int(le(params.data()+16));
    if(m!=1600||(n!=2560&&n!=10240)||k!=4096)throw std::runtime_error("unexpected production shape");
    int tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    bool live=job!=nullptr;
    const bool online=mode=="ADA_ONLINE18_ADMIT";
    bool calibration=mode=="AUTO"||online;
    if(online&&(!live||selected<0||n!=10240))throw std::runtime_error("invalid Ada online admission shape");
    std::vector<uint8_t> a,b;
    size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(!live||calibration){a=read(dir+"/a.bin",asize);b=read(dir+"/b.bin",bsize);}
    if(live&&(!job->a||!job->b))throw std::runtime_error("resident job missing operand");
    std::ifstream sf(dir+"/samples.bin",std::ios::binary|std::ios::ate);auto sz=sf.tellg();if(sz!=72&&sz!=576)throw std::runtime_error("bad sample length");sf.close();
    int ns=int(sz)/36;auto samples=read(dir+"/samples.bin",size_t(ns)*36);
    bool deferred=selected>=0&&mode!="AUTO"&&ns==2&&std::ifstream(dir+"/deferred26.flag").good();
    for(auto* v:{&a,&b})for(uint8_t x:*v)if((x&127)==127)throw std::runtime_error("nonfinite FP8");
    uint32_t key[8],bound[8];for(int i=0;i<8;++i){key[i]=le(params.data()+20+4*i);bound[i]=le(params.data()+52+4*i);}
    auto reference=[&](uint32_t id,uint32_t* d){
        int r=int(id/(n/32))*16,c=int(id%(n/32))*32;uint32_t msg[16]={};
        for(int i=0;i<16;++i)for(int j=0;j<32;++j)msg[i]=scan_fold21(msg[i],dot(a.data()+size_t(r+i)*k,b.data()+size_t(c+j)*k,k));
        blake3_keyed64(key,msg,d);
    };
    int bad=0;int cpu_samples=(selected>=0&&!calibration)?0:ns;for(int i=0;i<cpu_samples;++i){auto z=samples.data()+36*i;uint32_t d[8];reference(le(z),d);for(int j=0;j<8;++j)bad+=d[j]!=le(z+4+4*j);}
    std::printf("[SCAN_CPU_GATE] M=%d N=%d K=%d tiles=%d samples=%d word_bad=%d %s\n",m,n,k,tiles,cpu_samples,bad,cpu_samples?(bad?"FAIL":"PASS"):"SKIP_REDUNDANT_CPU_GPU_GATE_RETAINED");
    if(bad)return 4;
    if(cpu)return cpu_gate32(a,b,m,n,k)&&weight_gate28<64>(toom_table14<64>())?0:4;
    if(calibration&&!online){
        std::printf("[V60_RELEASE] exact=MODE4;MODE18;MODE22_GRID_BORROW24 diagnostic_only=1 native_control=V42_2x2 all_tile_digest=1 v53_lab_payload=removed\n");
    }
    int dc=0,tested=0;ck(cudaGetDeviceCount(&dc));bool fail=false;bool single=selected>=0&&!calibration;
    std::vector<uint32_t> cross;
    static const auto pk64=pack59_lut();
    for(int dev=0;dev<dc;++dev){
        if(selected>=0&&dev!=selected)continue;
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(online&&(prop.major!=8||prop.minor!=9))return 4;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
        if(!native&&calibration&&(!cpu_gate32(a,b,m,n,k)||!weight_gate28<64>(toom_table14<64>())))return 4;
        ++tested;ck(cudaSetDevice(dev));
        static std::unique_ptr<ScanBuffers25> resident;
        std::unique_ptr<ScanBuffers25> transient;
        bool fresh=selected<0||!resident;
        if(selected<0)transient=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        else if(!resident)resident=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        auto& z=selected<0?*transient:*resident;
        auto &da=z.da,&db=z.db,&ad=z.ad,&bd=z.bd;
        auto &am=z.am,&bm=z.bm;auto &dk=z.dk,&dt=z.dt,&count=z.count,&hits=z.hits,&dig=z.dig;
        auto &p64=z.p64;
        bool same_b=selected>=0&&(live?z.last_b27==job->b:z.last_b==b);
        bool reuse_b=single&&same_b&&z.packed_mode==mode;
        if(fresh)ck(cudaMemcpy(p64.p,pk64.data(),pk64.size()*8,cudaMemcpyHostToDevice));
        if(live){
            ck(cudaMemcpyAsync(da.p,job->a->p,asize,cudaMemcpyDeviceToDevice));
            if(!same_b){ck(cudaMemcpyAsync(db.p,job->b->p,bsize,cudaMemcpyDeviceToDevice));z.last_b27=job->b;z.packed_mode.clear();}
        }else{
            ck(cudaMemcpy(da.p,a.data(),asize,cudaMemcpyHostToDevice));
            if(!same_b){ck(cudaMemcpy(db.p,b.data(),bsize,cudaMemcpyHostToDevice));z.last_b=b;z.packed_mode.clear();}
        }
        ck(cudaMemcpy(dk.p,key,32,cudaMemcpyHostToDevice));ck(cudaMemcpy(dt.p,bound,32,cudaMemcpyHostToDevice));
        std::printf("[GPU_CACHE27] device=%d resident=%d reused_B_upload=%d reused_B_pack=%d device_inputs=%d\n",dev,int(!fresh),int(same_b),int(reuse_b),int(live));
        std::vector<uint32_t> got(size_t(tiles)*8),bestdig,besthits;
        float best=1e30f;const char* bestname="";
        float v50_full=0.0f,v59_full=0.0f;
        auto &timer=z.timer,&split_timer=z.split_timer;
        auto measure=[&](auto&& f){
            f();ck(cudaDeviceSynchronize());
            float times[3];
            for(int i=0;i<3;++i){ck(cudaEventRecord(timer.a));f();ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));ck(cudaEventElapsedTime(times+i,timer.a,timer.b));}
            std::sort(times,times+3);return times[1];
        };

        auto eligible=[&](const char* name,auto fn,int threads){
            if(single&&mode!=name)return false;
            cudaFuncAttributes at{};int occ=0;
            cudaError_t err=cudaFuncGetAttributes(&at,fn);
            if(err==cudaSuccess&&threads<=at.maxThreadsPerBlock)
                err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,threads,0);
            if(err!=cudaSuccess||threads>at.maxThreadsPerBlock||occ<1){
                std::printf("[SCAN_SKIP24] device=%d backend=%s threads=%d max_threads=%d regs=%d shared=%zu local=%zu active_cta=%d reason=%s\n",dev,name,threads,at.maxThreadsPerBlock,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ,err==cudaSuccess?"resource_limit":cudaGetErrorString(err));
                cudaGetLastError();if(single)fail=true;return false;
            }
            std::printf("[SCAN_RESOURCE24] device=%d backend=%s threads=%d regs=%d shared=%zu local=%zu active_cta=%d\n",dev,name,threads,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ);
            return true;
        };
        auto test=[&](const char* name,auto&& prep,auto&& scan,bool fused=false){
            if(single&&mode!=name)return;
            const std::string candidate_name(name);
            bool scan32_candidate=candidate_name=="SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR"||candidate_name=="SCAN32_4x2_V59_GRID_BORROW24";
            bool native_control=candidate_name=="SCAN42_FP8_H_CRT3_PREPACK_2x2";
            bool experimental=scan32_candidate||native_control;
            try{
            auto run=[&](bool validation){ck(cudaMemsetAsync(count.p,0,4));scan(validation?dig.p:nullptr);ck(cudaGetLastError());};
            ck(cudaMemsetAsync(dig.p,0xff,size_t(tiles)*8*sizeof(uint32_t)));
            ck(cudaEventRecord(timer.a));prep();ck(cudaEventRecord(split_timer.a));run(true);ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
            float once=0,once_pack=0,once_scan=0;
            ck(cudaEventElapsedTime(&once,timer.a,timer.b));ck(cudaEventElapsedTime(&once_pack,timer.a,split_timer.a));ck(cudaEventElapsedTime(&once_scan,split_timer.a,timer.b));
            ck(cudaMemcpy(got.data(),dig.p,got.size()*4,cudaMemcpyDeviceToHost));
            uint32_t c=0;ck(cudaMemcpy(&c,count.p,4,cudaMemcpyDeviceToHost));
            if(c>uint32_t(tiles))throw std::runtime_error("hit overflow");
            std::vector<uint32_t> hh(c);if(c)ck(cudaMemcpy(hh.data(),hits.p,4*c,cudaMemcpyDeviceToHost));
            std::vector<uint32_t> expected;
            int errors=0;
            for(int i=0;i<ns;++i){auto z=samples.data()+36*i;auto id=le(z);if(id>=uint32_t(tiles))throw std::runtime_error("bad sample id");if(!deferred)for(int j=0;j<8;++j)errors+=got[size_t(id)*8+j]!=le(z+4+4*j);}
            for(int id=0;id<tiles;++id){bool ok=true;for(int j=7;j>=0;--j){auto v=got[size_t(id)*8+j];if(v>bound[j]){ok=false;break;}if(v<bound[j])break;}if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));}
            std::sort(hh.begin(),hh.end());std::sort(expected.begin(),expected.end());
            if(hh!=expected)++errors;
            if(!bestdig.empty()&&got!=bestdig)++errors;
            if(!cross.empty()&&got!=cross)++errors;
            std::printf("[SCAN_GATE] device=%d backend=%s digest_samples=%d deferred_samples=%d all_tiles=%d hits=%u mismatch=%d %s\n",dev,name,deferred?0:ns,deferred?ns:0,tiles,c,errors,errors?"FAIL":"PASS");
            if(native_control){uint32_t fb=0;ck(cudaMemcpy(&fb,z.fallback41.p,4,cudaMemcpyDeviceToHost));std::printf("[V53_NATIVE_CONTROL] fallback=%u total_groups=%llu\n",fb,(unsigned long long)m*n*(k/32));}
            if(experimental&&!bestdig.empty()){
                unsigned mismatch_tiles=0,mismatch_words=0;
                for(int id=0;id<tiles;++id){
                    unsigned badwords=0;for(int j=0;j<8;++j)badwords+=got[size_t(id)*8+j]!=bestdig[size_t(id)*8+j];
                    mismatch_tiles+=badwords!=0;mismatch_words+=badwords;
                }
                const char* tag=scan32_candidate?"SCAN32_CANDIDATE_DIGEST":"V53_NATIVE_CONTROL_DIGEST";
                std::printf("[%s] backend=%s checked_tiles=%d bad_tiles=%u bad_words=%u\n",tag,name,tiles,mismatch_tiles,mismatch_words);
            }
            if(online&&(errors||(experimental&&bestdig.empty()))){fail=true;return;}
            if(!online&&experimental&&(errors||(calibration&&bestdig.empty()))){
                float gp=measure([&](){run(true);});
                const char* tag=scan32_candidate?"SCAN32_CANDIDATE_DIAGNOSTIC":"V53_NATIVE_CONTROL_DIAGNOSTIC";
                std::printf("[%s] device=%d backend=%s scan_ms=%.6f raw_TMAC_s=%.6f digest_errors=%d eligible=0 NOT_MINING\n",tag,dev,name,gp,double(m)*n*k/(gp*1e9),errors);
                if(single)fail=true;return;
            }
            if(errors){fail=true;return;}
            float ep=fused?0:once_pack,gp=once_scan,full=once;
            if(online){run(false);ck(cudaDeviceSynchronize());} // Real-job equality gate, not a timing arm.
            else if(!single){ep=fused?0.0f:measure(prep);gp=measure([&](){run(true);});full=measure([&](){prep();run(true);});run(false);ck(cudaDeviceSynchronize());}
            std::printf("[SCAN_FRESH24] device=%d backend=%s pack_ms=%.6f scan_digest_ms=%.6f full_ms=%.6f\n",dev,name,once_pack,once_scan,once);
            // Re-read production-mode hits to ensure digest-disabled scan has same decisions.
            uint32_t c2=0;ck(cudaMemcpy(&c2,count.p,4,cudaMemcpyDeviceToHost));
            if(c2!=c){if(!single&&experimental&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_count\n",name);return;}fail=true;return;}
            std::vector<uint32_t> hh2(c2);if(c2)ck(cudaMemcpy(hh2.data(),hits.p,4*c2,cudaMemcpyDeviceToHost));std::sort(hh2.begin(),hh2.end());
            if(hh2!=hh){if(!single&&experimental&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_set\n",name);return;}fail=true;return;}
            std::printf("[SCAN_STAGE] device=%d backend=%s M=%d N=%d K=%d pack_ms=%.6f scan_ms=%.6f full_ms=%.6f scan_TMAC_s=%.6f full_TMAC_s=%.6f tiles_s=%.3f fused=%d\n",dev,name,m,n,k,ep,gp,full,gp>0?double(m)*n*k/(gp*1e9):0.0,double(m)*n*k/(full*1e9),1000.0*tiles/full,int(fused));
            if(candidate_name=="SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR")v50_full=full;
            if(candidate_name=="SCAN32_4x2_V59_GRID_BORROW24")v59_full=full;
            // V59 remains measurable, but AUTO must never promote it to mining.
            if(online||(full<best&&(!native_control||single)&&(candidate_name!="SCAN32_4x2_V59_GRID_BORROW24"||single))){best=full;bestname=name;bestdig=got;besthits=hh;}
            }catch(const std::runtime_error& ex){
                std::string why=ex.what();
                if(why.find("too many resources requested for launch")==std::string::npos)throw;
                cudaGetLastError();ck(cudaDeviceSynchronize());
                std::printf("[SCAN_SKIP24] device=%d backend=%s reason=launch_resource_limit\n",dev,name);
                if(single||native)fail=true;
            }
        };
        if(native){
            test("F780_NATIVE", [&](){ck(cudaError_t(pm_f780_pack(da.p,ad.p,m,k,0,nullptr)));if(!reuse_b)ck(cudaError_t(pm_f780_pack(db.p,bd.p,n,k,1,nullptr)));},
              [&](uint32_t* d){ck(cudaError_t(pm_f780_launch(ad.p,bd.p,m,n,k,dk.p,dt.p,count.p,hits.p,tiles,d,0,nullptr,nullptr)));});
        }else{
            if(eligible("SCAN32_4x2_CHUNK2",scan_ref32("ada_scan32<4,2,4,false>"),256))test("SCAN32_4x2_CHUNK2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,4,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR",scan_ref32("ada_scan32<4,2,18,false,6>"),256))
                test("SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,18,false,6>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr,nullptr);ck(cudaGetLastError());},true);
            if(!online&&eligible("SCAN32_4x2_V59_GRID_BORROW24",scan_ref32("ada_scan32<4,2,22,false,6>"),256))
                test("SCAN32_4x2_V59_GRID_BORROW24",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,22,false,6>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr,nullptr);ck(cudaGetLastError());},true);
            if(!online&&eligible("SCAN42_FP8_H_CRT3_PREPACK_2x2",scan_ref32("ada_scan42_h<2,2>"),128)){
                z.ensure41(asize,bsize);
                test("SCAN42_FP8_H_CRT3_PREPACK_2x2",[&](){pack41(da.p,z.pa41->p,asize);if(!reuse_b)pack41(db.p,z.pb41->p,bsize);},
                    [&](uint32_t* d){ck(cudaMemsetAsync(z.fallback41.p,0,4));scan_launch32(scan_ref32("ada_scan42_h<2,2>"),(m/32)*(n/64),128,da.p,db.p,z.pa41->p,z.pb41->p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.fallback41.p);ck(cudaGetLastError());});
            }
        }
        // V60 diagnostic-only pass: same resident SM89 job, exact MODE18 and MODE22 digests.
        // These instrumented kernels are never timed for AUTO selection and never promoted to mining.
        if(calibration&&!online&&!native&&!bestdig.empty()){
            const int grid_blocks=(m/64)*(n/64);
            const size_t total_threads=size_t(grid_blocks)*256;
            const double sampled_calls_per_thread=double((k/32+15)/16)*16.0;
            Buffer<uint32_t> replay_diag(total_threads*2);
            Buffer<WarpStats32> grid_stats(1);
            std::vector<uint32_t> diag_words(size_t(tiles)*8);
            auto diag_gate=[&](const char* name,auto&& launch){
                ck(cudaMemsetAsync(count.p,0,4));
                ck(cudaMemsetAsync(dig.p,0xff,size_t(tiles)*8*sizeof(uint32_t)));
                launch();
                ck(cudaGetLastError());ck(cudaDeviceSynchronize());
                ck(cudaMemcpy(diag_words.data(),dig.p,diag_words.size()*4,cudaMemcpyDeviceToHost));
                uint32_t dc=0;ck(cudaMemcpy(&dc,count.p,4,cudaMemcpyDeviceToHost));
                if(dc>uint32_t(tiles))throw std::runtime_error("V60 diagnostic hit overflow");
                std::vector<uint32_t> dh(dc);if(dc)ck(cudaMemcpy(dh.data(),hits.p,4*dc,cudaMemcpyDeviceToHost));
                std::sort(dh.begin(),dh.end());
                int bad_words=0;
                if(diag_words.size()!=bestdig.size())bad_words=int(diag_words.size()+bestdig.size());
                else for(size_t i=0;i<diag_words.size();++i)bad_words+=diag_words[i]!=bestdig[i];
                const bool hit_bad=dh!=besthits;
                const bool pass=bad_words==0&&!hit_bad;
                std::printf("[V60_DIAG_GATE] backend=%s tiles=%d digest_bad_words=%d hit_bad=%d hits=%u %s\n",name,tiles,bad_words,int(hit_bad),dc,pass?"PASS":"FAIL");
                if(!pass)fail=true;
                return pass;
            };
            auto v60_eligible=[&](const char* name,const void* fn){
                cudaFuncAttributes at{};int occ=0;
                cudaError_t err=cudaFuncGetAttributes(&at,fn);
                if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,256,0);
                std::printf("[V60_DIAG_RESOURCE] backend=%s threads=256 regs=%d shared=%zu local=%zu active_cta=%d status=%s\n",
                    name,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ,err==cudaSuccess&&occ>0?"PASS":"FAIL");
                if(err!=cudaSuccess)cudaGetLastError();
                return err==cudaSuccess&&occ>0;
            };
            const char* replay_name="ada_scan32<4,2,18,false,6,false,2>";
            const void* replay_fn=scan_ref32(replay_name);
            double mode18_parent_avg=0.0;
            if(v60_eligible("V60_MODE18_REPLAY46_STAGE2",replay_fn)){
                ck(cudaMemsetAsync(replay_diag.p,0,total_threads*2*sizeof(uint32_t)));
                diag_gate("MODE18_REPLAY46_STAGE2",[&](){
                    scan_launch32(replay_fn,grid_blocks,256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,dig.p,nullptr,replay_diag.p);
                });
                std::vector<uint32_t> rd(total_threads*2);
                ck(cudaMemcpy(rd.data(),replay_diag.p,rd.size()*4,cudaMemcpyDeviceToHost));
                unsigned long long parent_cycles=0,residue_cycles=0;
                for(size_t i=0;i<total_threads;++i){parent_cycles+=rd[2*i];residue_cycles+=rd[2*i+1];}
                const double denom=double(total_threads)*sampled_calls_per_thread;
                mode18_parent_avg=denom?double(parent_cycles)/denom:0.0;
                const double residue_avg=denom?double(residue_cycles)/denom:0.0;
                std::printf("[V60_MODE18_REPLAY] sample_stride=16 calls_per_thread=%.0f parent_cycles_per_call=%.2f candidate_enum_residue_cycles_per_call=%.2f\n",sampled_calls_per_thread,mode18_parent_avg,residue_avg);
            }else fail=true;
            const char* grid_name="ada_scan32<4,2,22,false,6,false,-1,true>";
            const void* grid_fn=scan_ref32(grid_name);
            if(v60_eligible("V60_MODE22_GRID_PROFILE",grid_fn)){
                ck(cudaMemsetAsync(grid_stats.p,0,sizeof(WarpStats32)));
                diag_gate("MODE22_GRID_PROFILE",[&](){
                    scan_launch32(grid_fn,grid_blocks,256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,dig.p,grid_stats.p,nullptr);
                });
                WarpStats32 gs{};ck(cudaMemcpy(&gs,grid_stats.p,sizeof(gs),cudaMemcpyDeviceToHost));
                const double calls=double(gs.grid_calls);
                const double fast_pct=calls?100.0*double(gs.grid_fast_warps)/calls:0.0;
                const double lane_pct=calls?100.0*double(gs.grid_ok_lanes)/(calls*32.0):0.0;
                const double vote_avg=calls?double(gs.grid_vote_cycles)/calls:0.0;
                const double fast_avg=gs.grid_fast_warps?double(gs.grid_fast_cycles)/double(gs.grid_fast_warps):0.0;
                const double fallback_avg=gs.grid_fallback_warps?double(gs.grid_fallback_cycles)/double(gs.grid_fallback_warps):0.0;
                const double total_avg=calls?double(gs.grid_total_cycles)/calls:0.0;
                const double meta_avg=gs.grid_meta_samples?double(gs.grid_meta_cycles)/double(gs.grid_meta_samples):0.0;
                std::printf("[V60_GRID_PROFILE] sample_stride=16 warp_calls=%llu fast_warps=%llu fallback_warps=%llu fast_warp_pct=%.3f lane_ok_pct=%.3f vote_cycles_avg=%.2f fast_path_cycles_avg=%.2f fallback_path_cycles_avg=%.2f replay_total_cycles_avg=%.2f meta_samples=%llu meta_cycles_per_K32_avg=%.2f\n",
                    (unsigned long long)gs.grid_calls,(unsigned long long)gs.grid_fast_warps,(unsigned long long)gs.grid_fallback_warps,fast_pct,lane_pct,vote_avg,fast_avg,fallback_avg,total_avg,(unsigned long long)gs.grid_meta_samples,meta_avg);
                if(mode18_parent_avg>0.0&&gs.grid_calls&&gs.grid_meta_samples){
                    const double meta_per_replay=meta_avg/16.0;
                    const double estimated_saved=mode18_parent_avg-total_avg-meta_per_replay;
                    std::printf("[V60_COST_ESTIMATE] MODE18_replay46_cycles=%.2f MODE22_replay_cycles=%.2f grid_meta_cycles_per_replay=%.2f estimated_net_saved_cycles=%+.2f note=diagnostic_clock_and_ballot_overhead_included\n",
                        mode18_parent_avg,total_avg,meta_per_replay,estimated_saved);
                }
                if(!gs.grid_calls||!gs.grid_meta_samples)fail=true;
            }else fail=true;
            if(v50_full>0.0f&&v59_full>0.0f){
                const double throughput_delta=(double(v50_full)/double(v59_full)-1.0)*100.0;
                const char* verdict=throughput_delta>=1.0?"KEEP_FOR_3_RUN_REPLICATION":"REJECT_UGER_GRID_BORROW24";
                std::printf("[V60_VERDICT] V50_full_ms=%.6f V59_full_ms=%.6f V59_vs_V50_throughput_pct=%+.3f decision=%s auto_promotion=DISABLED\n",v50_full,v59_full,throughput_delta,verdict);
            }else std::printf("[V60_VERDICT] decision=INSUFFICIENT_SAME_RUN_BASELINE_DATA\n");
        }
        if(online){
            if(fail||std::strcmp(bestname,"SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR")||ns!=16||cpu_samples!=16)return 4;
            // The captured live job is still resident and MODE4->MODE18 has already
            // passed all old gates. Any numerical mismatch keeps the admitted MODE18.
            const void* control=scan_ref32("ada_scan32<4,2,18,false,6>");
            const void* candidate=scan_ref32(ADA_V64_FN);
            cudaFuncAttributes props{};int residency=0;
            cudaError_t re=cudaFuncGetAttributes(&props,candidate);
            if(re==cudaSuccess)
                re=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&residency,candidate,256,0);
            const bool resources=re==cudaSuccess&&props.maxThreadsPerBlock>=256&&props.numRegs<=80&&
                props.localSizeBytes==0&&props.sharedSizeBytes<=30208&&residency>=3;
            std::printf("[ADA_V64_RESOURCE] device=%d regs=%d shared=%zu local=%zu cta=%d candidate_ready=%d\n",
                dev,props.numRegs,props.sharedSizeBytes,props.localSizeBytes,residency,int(resources));
            if(re!=cudaSuccess)(void)cudaGetLastError();
            if(resources){
                auto& xp=xplane64_buffers(dev);
                auto paired=[&](const void* fn,bool digest,float& ms,float* parts=nullptr){
                    const bool candidate_arm=fn==candidate;
                    ck(cudaMemsetAsync(count.p,0,4));
                    if(digest)ck(cudaMemsetAsync(dig.p,0xff,size_t(tiles)*8*sizeof(uint32_t)));
                    ck(cudaEventRecord(timer.a));
                    if(candidate_arm){
                        xplane64_a(xp,da.p);ck(cudaEventRecord(split_timer.a));
                        (void)xplane64_b(xp,job->b);ck(cudaEventRecord(split_timer.b));
                    }
                    const uint8_t* ax=candidate_arm?reinterpret_cast<const uint8_t*>(xp.a.p):ad.p;
                    const uint8_t* bx=candidate_arm?reinterpret_cast<const uint8_t*>(xp.b.p):bd.p;
                    scan_launch32(fn,(m/64)*(n/64),256,da.p,db.p,ax,bx,am.p,bm.p,p64.p,
                        m,n,k,dk.p,dt.p,count.p,hits.p,digest?dig.p:nullptr,nullptr,nullptr);
                    ck(cudaGetLastError());
                    ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
                    ck(cudaEventElapsedTime(&ms,timer.a,timer.b));
                    if(candidate_arm&&parts){
                        ck(cudaEventElapsedTime(parts,timer.a,split_timer.a));
                        ck(cudaEventElapsedTime(parts+1,split_timer.a,split_timer.b));
                        ck(cudaEventElapsedTime(parts+2,split_timer.b,timer.b));
                    }
                    uint32_t count_out=0;ck(cudaMemcpy(&count_out,count.p,4,cudaMemcpyDeviceToHost));
                    if(count_out>uint32_t(tiles))return false;
                    std::vector<uint32_t> got_hits(count_out);
                    if(count_out)ck(cudaMemcpy(got_hits.data(),hits.p,4*count_out,cudaMemcpyDeviceToHost));
                    std::sort(got_hits.begin(),got_hits.end());
                    if(got_hits!=besthits)return false;
                    if(digest){
                        ck(cudaMemcpy(got.data(),dig.p,got.size()*4,cudaMemcpyDeviceToHost));
                        if(got!=bestdig)return false;
                    }
                    return std::isfinite(ms)&&ms>0.0f;
                };
                float a1=0,b1=0,b2=0,a2=0,untimed=0;
                if(!paired(control,true,a1))return 4;
                float parts1[3]{},parts2[3]{};
                const bool good1=paired(candidate,true,b1,parts1);
                const bool good2=paired(candidate,true,b2,parts2);
                if(!paired(control,true,a2))return 4;
                const bool plain_hits=paired(candidate,false,untimed);
                const bool exact=good1&&good2&&plain_hits;
                const float saved=((a1+a2)-(b1+b2))*0.5f;
                const bool select=exact&&saved>=4.75f&&b1<a1&&b2<a2;
                std::printf("[ADA_V64_ABBA] real_job=1 credited=0 all_tiles=%d A1_ms=%.6f B1_ms=%.6f B2_ms=%.6f A2_ms=%.6f saved_ms=%.6f gate_min_ms=4.750 digest_exact=%d plain_hit_set_exact=%d selected=%s\n",
                    tiles,a1,b1,b2,a2,saved,int(good1&&good2),int(plain_hits),select?ADA_V64_BACKEND:bestname);
                std::printf("[ADA_V64_PREP_ABBA] candidate_A1_ms=%.6f candidate_B_cold_ms=%.6f candidate_scan1_ms=%.6f candidate_A2_ms=%.6f candidate_B_reuse_ms=%.6f candidate_scan2_ms=%.6f bytes_A=4096000 bytes_B=26214400\n",
                    parts1[0],parts1[1],parts1[2],parts2[0],parts2[1],parts2[2]);
                if(select){bestname=ADA_V64_BACKEND;best=(b1+b2)*0.5f;}
            }
            // The only scored baseline is the frozen, live-selected V73.
            // Retain the earlier reference only for independent validation.
            const void* v73=scan_ref32(ADA_V73_FN);
            const void* v75fn=scan_ref32(ADA_V75_FN);
            auto resource_ok=[&](const void* fn,const char* name){
                cudaFuncAttributes prop{};int occ=0;
                cudaError_t err=fn?cudaFuncGetAttributes(&prop,fn):cudaErrorInvalidDeviceFunction;
                if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,256,0);
                const bool safe=err==cudaSuccess&&prop.maxThreadsPerBlock>=256&&prop.numRegs<=80
                    &&prop.localSizeBytes==0&&prop.sharedSizeBytes<=32768u&&occ>=3;
                std::printf("[ADA_V75_RESOURCE] arm=%s regs=%d shared=%zu local=%zu cta=%d eligible=%d\n",
                    name,prop.numRegs,prop.sharedSizeBytes,prop.localSizeBytes,occ,int(safe));
                if(err!=cudaSuccess)(void)cudaGetLastError();
                return safe;
            };
            if(!resource_ok(v73,"V73")){
                std::printf("[ADA_V75_ABBA] attempted=0 reason=control_resource_gate credit=0 selected=%s\n",bestname);
            }else{
                bool candidate_ok=resource_ok(v75fn,"V75");
                if(candidate_ok){
                    size_t available=0,total=0;
                    ck(cudaMemGetInfo(&available,&total));
                    // The new representation's retained A plus transient
                    // matching A/B sidecars must not exhaust device memory.
                    constexpr size_t need=v75::allocation+size_t(1600+10240)*128*5*4+2048;
                    constexpr size_t slack=32u*1024u*1024u;
                    candidate_ok=available>=need+slack;
                    if(!candidate_ok)
                        std::printf("[ADA_V75_MEMORY_GATE] available=%zu needed=%zu eligible=0\n",available,need+slack);
                }
                const uint64_t* signed_r15_lut=z.r15_lut();
                const uint64_t* prepared_lut=nullptr;
                if(candidate_ok){
                    auto& fresh=xplane64_buffers(dev,true);
                    fresh.native_a=std::make_unique<Buffer<uint8_t>>(v75::allocation);
                    prepared_lut=z.prepared_a_lut();
                }
                std::printf("[ADA_V75_PREP_POLICY] encoded_A_bytes=%u b_tile_group=%u fresh_A_every_trial=1 credit=0\n",
                    v75::allocation,v75::b_group);
                Timer stage;
                auto trial=[&](bool val,bool digest,bool cold,const char* label,float& elapsed)->bool{
                    auto& xp=xplane64_buffers(dev,val);
                    ck(cudaMemsetAsync(count.p,0,4));
                    if(digest)ck(cudaMemsetAsync(dig.p,0xff,size_t(tiles)*8*sizeof(uint32_t)));
                    if(!cold&&(xp.owner_b!=job->b||!xp.b_records))return false;
                    ck(cudaEventRecord(timer.a));
                    const Meta15* arg_a=am.p;
                    if(val)arg_a=xplane75_a(xp,da.p,prepared_lut);
                    else xplane64_a(xp,da.p,true);
                    ck(cudaEventRecord(stage.a));
                    if(cold)(void)xplane64_b(xp,job->b,true,true);
                    ck(cudaEventRecord(stage.b));
                    scan_launch32(val?v75fn:v73,(m/64)*(n/64),256,da.p,db.p,
                        reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
                        arg_a,bm.p,signed_r15_lut,m,n,k,dk.p,dt.p,count.p,hits.p,digest?dig.p:nullptr,nullptr,nullptr);
                    ck(cudaGetLastError());ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
                    ck(cudaEventElapsedTime(&elapsed,timer.a,timer.b));
                    if(!std::isfinite(elapsed)||elapsed<=0)return false;
                    uint32_t nout=0;ck(cudaMemcpy(&nout,count.p,4,cudaMemcpyDeviceToHost));
                    if(nout>uint32_t(tiles))return false;
                    std::vector<uint32_t> exact(nout);
                    if(nout)ck(cudaMemcpy(exact.data(),hits.p,4*nout,cudaMemcpyDeviceToHost));
                    std::sort(exact.begin(),exact.end());
                    if(exact!=besthits)return false;
                    if(digest){
                        ck(cudaMemcpy(got.data(),dig.p,got.size()*4,cudaMemcpyDeviceToHost));
                        if(got!=bestdig)return false;
                        float ams=0,bms=0,scan=0;
                        ck(cudaEventElapsedTime(&ams,timer.a,stage.a));
                        ck(cudaEventElapsedTime(&bms,stage.a,stage.b));
                        ck(cudaEventElapsedTime(&scan,stage.b,timer.b));
                        std::printf("[ADA_V75_PREP_ABBA] arm=%s run=%s cold_B=%d A_ms=%.6f B_ms=%.6f scan_ms=%.6f total_ms=%.6f\n",
                            val?"V75":"V73",label,int(cold),ams,bms,scan,elapsed);
                    }
                    return true;
                };
                float cold_a=0,cold_b=0,a1=0,b1=0,b2=0,a2=0,plain_a=0,plain_b=0;
                if(!trial(false,true,true,"cold",cold_a)||!trial(false,false,false,"plain",plain_a)){
                    std::fprintf(stderr,"[ADA_V75_ADMISSION] arm=V73 credit=0 full_digest_or_hit_set_mismatch FAIL\n");
                    return 4;
                }
                bestname=ADA_V73_BACKEND;best=cold_a;
                if(!candidate_ok){
                    std::printf("[ADA_V75_ABBA] attempted=0 reason=candidate_resource_gate credit=0 selected=%s\n",bestname);
                }else{
                    const bool cb=trial(true,true,true,"cold",cold_b);
                    // Because the two warm B representations are distinct
                    // allocations, switching arms alone can perturb L2. Both
                    // arms run an identical uncredited same-arm prewarm
                    // immediately before their measured trial.
                    auto warm_trial=[&](bool val,const char* label,float& elapsed){
                        float ignored=0;
                        return trial(val,false,false,"warmup",ignored)&&trial(val,true,false,label,elapsed);
                    };
                    const bool wa=warm_trial(false,"A1",a1),wb=warm_trial(true,"B1",b1),
                               wc=warm_trial(true,"B2",b2),wd=warm_trial(false,"A2",a2);
                    const bool pb=trial(true,false,false,"plain",plain_b);
                    if(!(cb&&wa&&wb&&wc&&wd&&pb)){
                        std::fprintf(stderr,"[ADA_V75_ADMISSION] real_job=1 credit=0 full_digest_or_hit_set_mismatch FAIL\n");
                        return 4;
                    }
                    const float saved=0.5f*((a1+a2)-(b1+b2));
                    constexpr float guard=1.842f;
                    const bool wins=b1<a1&&b2<a2&&saved>=guard&&cold_b<cold_a;
                    bestname=wins?ADA_V75_BACKEND:ADA_V73_BACKEND;
                    best=wins?0.5f*(b1+b2):0.5f*(a1+a2);
                    // Release the unselected representation. If admitted,
                    // the single V75 encoded A and its own B remain resident.
                    xplane64_slot(!wins).reset();
                    std::printf("[ADA_V75_ABBA] attempted=1 real_job=1 credit=0 all_tiles=%d "
                        "A1_ms=%.6f B1_ms=%.6f B2_ms=%.6f A2_ms=%.6f cold_A_ms=%.6f cold_B_ms=%.6f "
                        "saved_ms=%.6f gate_min_ms=%.3f digest_exact=1 plain_hit_set_exact=1 selected=%s\n",
                        tiles,a1,b1,b2,a2,cold_a,cold_b,saved,guard,bestname);
                }
            }
#ifdef ADA_V79_LOCAL
            if(std::strcmp(bestname,ADA_V75_BACKEND)==0){
                if(qualify_v79(dev,*job,z,m,n,k,dk.p,dt.p,count.p,hits.p,dig.p,bestdig,besthits,best))
                    bestname=ADA_V79_BACKEND;
            }else std::printf("[ADA_" ADA_PAIR_REVISION "_ABBA] attempted=0 reason=V75_not_admitted credit=0\n");
#endif
            std::printf("[ADA_CUDA_ADMISSION] device=%d sm=89 modes=4,18 all_tiles=%d official_samples=%d exact_hit_sets=1 digest_disabled_hits=1 PASS\n",dev,tiles,ns);
        }
        if(bestdig.empty()){fail=true;continue;}
        if(single)z.packed_mode=mode;else z.packed_mode.clear();
        if(selected>=0){std::ofstream stats(results+"/worker-stats.txt");stats.precision(10);stats<<bestname<<" "<<best<<"\n";if(!stats)throw std::runtime_error("write worker stats failed");}
        if(cross.empty())cross=bestdig;
        std::string file=results+"/gpu-"+std::to_string(dev)+".bin";std::ofstream o(file,std::ios::binary);
        auto put=[&](uint32_t v){char q[4];for(int j=0;j<4;++j)q[j]=char(v>>(8*j));o.write(q,4);};
        for(uint32_t v:besthits){uint32_t id=(v>>16)*(n/32)+(v&65535u);put(id);for(int i=0;i<8;++i)put(bestdig[size_t(id)*8+i]);}
        o.close();if(!o)throw std::runtime_error("write hits failed");
        if(deferred){
            std::ofstream sampleout(results+"/gpu-samples.bin",std::ios::binary);
            auto wr=[&](uint32_t v){char b[4];for(int j=0;j<4;++j)b[j]=char(v>>(8*j));sampleout.write(b,4);};
            for(int i=0;i<ns;++i){auto id=le(samples.data()+36*i);wr(id);for(int j=0;j<8;++j)wr(bestdig[size_t(id)*8+j]);}
            sampleout.close();if(!sampleout)throw std::runtime_error("sample write failed");
            if(live){
                std::ofstream strips(results+"/gpu-strips.bin",std::ios::binary);
                std::vector<uint8_t> tmp(size_t(32)*k);
                for(int i=0;i<ns;++i){
                    auto id=le(samples.data()+36*i);int tr=id/(n/32),tc=id%(n/32);
                    ck(cudaMemcpy(tmp.data(),job->a->p+size_t(tr)*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));
                    strips.write(reinterpret_cast<char*>(tmp.data()),size_t(16)*k);
                    ck(cudaMemcpy(tmp.data(),job->b->p+size_t(tc)*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));
                    strips.write(reinterpret_cast<char*>(tmp.data()),size_t(32)*k);
                }
                strips.close();if(!strips)throw std::runtime_error("sample strips write failed");
            }
        }
        std::printf("[SCAN_BEST] device=%d name=%s backend=%s full_ms=%.6f full_TMAC_s=%.6f hits=%zu scope=preloaded_shared_job_pack_and_scan result=%s\n",dev,prop.name,bestname,best,double(m)*n*k/(best*1e9),besthits.size(),file.c_str());
    }
    if(tested==2&&!fail)std::printf("[SCAN_CROSS] all_tile_digests=%d PASS\n",tiles);
    return fail||!tested?3:0;
}


// Queue independent jobs with separate output buffers. The same default
// stream orders reused scratch encoding and kernels, without a host wait
// between jobs. Input ownership remains alive until the final fence.
struct Params28{uint32_t key[8],bound[8];};
__global__ void params28(Params28 x,uint32_t* key,uint32_t* bound,uint32_t* count){
    int i=threadIdx.x;if(i<8){key[i]=x.key[i];bound[i]=x.bound[i];}if(!i)*count=0;
}
struct BatchSlot28{
    bool xplane_b_rebuilt=false;
    Timer xplane_a;
    Buffer<uint32_t> key,bound,count,hits,dig;
    Timer time,split;
    std::vector<uint8_t> samples;
    std::string dir;Params28 params{};
    BatchSlot28(int tiles):key(8),bound(8),count(1),hits(tiles),dig(size_t(tiles)*8){}
};
#ifdef ADA_V80_SAMPLE_D2H
#include "ada_v80_sample_readback.cuh"
#if ADA_V80_SAMPLE_D2H==2
#include "ada_v80_sample_abba.h"
#endif
#endif
int queue_batch28(const std::vector<std::pair<unsigned,std::string>>& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode
#if defined(ADA_V83_QUANT_ONLINE)
    , uint32_t* v83_bound
#endif
){
    constexpr int m=1600,n=10240,k=4096,tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    constexpr size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(batch.empty()||batch.size()>8||mode=="AUTO")throw std::runtime_error("bad queued batch");
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    bool native=prop.major==12;
    static std::unique_ptr<ScanBuffers25> cache;
    static std::vector<std::unique_ptr<BatchSlot28>> slots;
    if(!cache){
        cache=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        auto p64=pack59_lut();ck(cudaMemcpy(cache->p64.p,p64.data(),p64.size()*8,cudaMemcpyHostToDevice));
        for(int i=0;i<8;++i)slots.push_back(std::make_unique<BatchSlot28>(tiles));
    }
    auto& z=*cache;
#ifdef ADA_V80_SAMPLE_D2H
    static_assert(m==v80_readback::m&&n==v80_readback::n&&k==v80_readback::k,"sample prefetch geometry");
    static V80SampleReadback readback(dev,ADA_V80_SAMPLE_D2H!=0,prop.asyncEngineCount>0);
    if(readback.device!=dev)throw std::runtime_error("sample prefetch changed GPU owner");
    V80SampleDrain drain{readback};
    bool prefetch=readback.enabled();
    auto now=[](){return std::chrono::steady_clock::now();};
    auto ms_since=[](auto t){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();};
#endif
    auto started=std::chrono::steady_clock::now();
    // Read all metadata before enqueuing, so no filesystem or console work
    // occurs between kernel submissions.
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];slot.dir=batch[i].second;
        auto p=read(slot.dir+"/params.bin",84);slot.samples=read(slot.dir+"/samples.bin",72);
        if(std::memcmp(p.data(),"PRLSCN01",8)||le(p.data()+8)!=m||le(p.data()+12)!=n||le(p.data()+16)!=k||!std::ifstream(slot.dir+"/deferred26.flag").good())throw std::runtime_error("bad queued job metadata");
        for(int j=0;j<8;++j){slot.params.key[j]=le(p.data()+20+4*j);slot.params.bound[j]=le(p.data()+52+4*j);}
        for(int j=0;j<2;++j)if(le(slot.samples.data()+36*j)>=tiles)throw std::runtime_error("queued sample out of range");
    }
#if defined(ADA_V83_QUANT_ONLINE)
    if(v83_bound&&batch.size()==1)std::copy_n(slots[0]->params.bound,8,v83_bound);
#endif
#if defined(ADA_V80_SAMPLE_D2H) && ADA_V80_SAMPLE_D2H==2
    static v80_readback::Window abba;
    static std::weak_ptr<Buffer<uint8_t>> prior_b;
    static std::array<uint32_t,8> prior_bound{};
    static std::string prior_mode;
    v80_readback::SlotChoice arm{};
    const bool selected=(mode==ADA_V75_BACKEND
#ifdef ADA_V79_LOCAL
        ||mode==ADA_V79_BACKEND
#endif
    );
    if(batch.size()==1){
        const auto& job=jobs.at(batch[0].first);
        const auto* bound_now=slots[0]->params.bound;
        const auto previous_b=prior_b.lock();
        const bool same_b=previous_b&&previous_b==job.b;
        const bool same_bound=std::equal(prior_bound.begin(),prior_bound.end(),bound_now);
        const bool same_mode=prior_mode==mode;
        arm=abba.reserve(batch[0].first,same_b&&same_bound&&same_mode,prefetch&&selected&&job.a&&job.b);
        if(arm.invalidated)std::printf("[ADA_SAMPLE_ABBA_INVALID] attempt=%u seq=%u "
            "same_B=%d same_target=%d same_backend=%d partial_discarded=1\n",
            arm.discarded,batch[0].first,int(same_b),int(same_bound),int(same_mode));
        if(arm.began)std::printf("[ADA_SAMPLE_ABBA_BEGIN] attempt=%u seq=%u backend=%s "
                        "startup_sync_groups=%u warm_groups=%u phase_groups=%u host_epoch_check_required=1\n",
            arm.attempt,batch[0].first,mode.c_str(),v80_readback::startup_sync_groups,
            v80_readback::warm_groups,v80_readback::phase_groups);
        prior_b=job.b;std::copy(bound_now,bound_now+8,prior_bound.begin());prior_mode=mode;
        prefetch=prefetch&&arm.measured&&arm.async;
    }else{
        if(abba.active)std::printf("[ADA_SAMPLE_ABBA_INVALID] attempt=%u seq=%u "
            "reason=multi_job_packet partial_discarded=1\n",abba.attempt,batch[0].first);
        abba.skip_non_single();prefetch=false;
    }
#endif
    Timer total;
    ck(cudaEventRecord(total.a));
    unsigned b_reuse=0;
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);if(!job.a||!job.b)throw std::runtime_error("missing resident operands");
        auto ap=job.a->p,bp=job.b->p;
#ifdef ADA_V80_SAMPLE_D2H
        if(prefetch)readback.submit(i,job,le(slot.samples.data()),le(slot.samples.data()+36));
#endif
        bool reuse_b=z.last_b27==job.b&&z.packed_mode==mode;b_reuse+=reuse_b;
        ck(cudaEventRecord(slot.time.a));
        params28<<<1,32>>>(slot.params,slot.key.p,slot.bound.p,slot.count.p);ck(cudaGetLastError());
        // Flat dispatch avoids MSVC C1061 after CUDA host-stub expansion.
        do {
        if(mode=="F780_NATIVE"){
            ck(cudaError_t(pm_f780_pack(ap,z.ad.p,m,k,0,nullptr)));
            if(!reuse_b)ck(cudaError_t(pm_f780_pack(bp,z.bd.p,n,k,1,nullptr)));
            ck(cudaEventRecord(slot.split.a));
            ck(cudaError_t(pm_f780_launch(z.ad.p,z.bd.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,tiles,slot.dig.p,0,nullptr,nullptr)));
            break;
        }
        if(mode=="SCAN32_4x2_CHUNK2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,4,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,18,false,6>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr,nullptr);ck(cudaGetLastError());break;}
        if(mode==ADA_V64_BACKEND||mode==ADA_V72_BACKEND||mode==ADA_V73_BACKEND||mode==ADA_V74_BACKEND||v75_native_layout(mode)){
            auto& xp=xplane64_buffers(dev,mode==ADA_V74_BACKEND||v75_native_layout(mode));
            ck(cudaEventRecord(slot.xplane_a.a));
            const bool matrix=mode!=ADA_V64_BACKEND;
            const uint64_t* live_lut=matrix?z.r15_lut():z.p64.p;
            const Meta15* arg_a=z.am.p;
            if(v75_native_layout(mode))arg_a=xplane75_a(xp,ap,z.prepared_a_lut(production_signed_a_tags(mode)));
            else xplane64_a(xp,ap,matrix);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt=xplane64_b(xp,job.b,matrix);
            ck(cudaEventRecord(slot.split.a));
            scan_launch32(scan_ref32(v75_native_layout(mode)?v75_native_fn(mode):mode==ADA_V74_BACKEND?ADA_V74_FN:mode==ADA_V73_BACKEND?ADA_V73_FN:mode==ADA_V72_BACKEND?ADA_V72_FN:ADA_V64_FN),(m/64)*(n/64),256,ap,bp,
                reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a,z.bm.p,live_lut,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr,nullptr);
            ck(cudaGetLastError());break;
        }
        if(mode=="SCAN32_4x2_V59_GRID_BORROW24"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,22,false,6>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr,nullptr);ck(cudaGetLastError());break;}
        throw std::runtime_error("unmapped calibrated backend: "+mode);
        } while(false);
        ck(cudaEventRecord(slot.time.b));z.last_b27=job.b;z.packed_mode=mode;
    }
    ck(cudaEventRecord(total.b));ck(cudaEventSynchronize(total.b));
    float total_ms=0;ck(cudaEventElapsedTime(&total_ms,total.a,total.b));
    auto submitted=std::chrono::steady_clock::now();
    std::vector<uint32_t> digest(size_t(tiles)*8);
    std::vector<uint8_t> strip(size_t(32)*k);
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);
        float ms=0,scan=0,pack=0;ck(cudaEventElapsedTime(&ms,slot.time.a,slot.time.b));ck(cudaEventElapsedTime(&scan,slot.split.a,slot.time.b));ck(cudaEventElapsedTime(&pack,slot.time.a,slot.split.a));
#ifdef ADA_V80_SAMPLE_D2H
        auto digest_at=now();
#endif
        ck(cudaMemcpy(digest.data(),slot.dig.p,digest.size()*4,cudaMemcpyDeviceToHost));
        uint32_t cnt=0;ck(cudaMemcpy(&cnt,slot.count.p,4,cudaMemcpyDeviceToHost));if(cnt>tiles)throw std::runtime_error("queued hit overflow");
        std::vector<uint32_t> hits(cnt),expected;
        if(cnt)ck(cudaMemcpy(hits.data(),slot.hits.p,4*cnt,cudaMemcpyDeviceToHost));
#ifdef ADA_V80_SAMPLE_D2H
        const double digest_ms=ms_since(digest_at);
        auto compare_at=now();
#endif
        for(int id=0;id<tiles;++id){
            bool ok=true;for(int j=7;j>=0;--j){uint32_t x=digest[size_t(id)*8+j];if(x>slot.params.bound[j]){ok=false;break;}if(x<slot.params.bound[j])break;}
            if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));
        }
        std::sort(hits.begin(),hits.end());std::sort(expected.begin(),expected.end());
        if(hits!=expected)throw std::runtime_error("queued digest/hit mismatch");
#ifdef ADA_V80_SAMPLE_D2H
        const double compare_ms=ms_since(compare_at);
        V80SampleReadback::Result pre{};
        if(prefetch)pre=readback.finish(i,total.a,slot.split.a,slot.time.b);
        double blocking_sample_ms=0;
        auto write_at=now();
#endif
        auto write32=[](std::ofstream& f,uint32_t x){char b[4];for(int j=0;j<4;++j)b[j]=char(x>>(8*j));f.write(b,4);};
        std::ofstream o(slot.dir+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary),sample(slot.dir+"/gpu-samples.bin",std::ios::binary),strips(slot.dir+"/gpu-strips.bin",std::ios::binary);
        for(uint32_t h:hits){uint32_t id=(h>>16)*(n/32)+(h&65535);write32(o,id);for(int j=0;j<8;++j)write32(o,digest[size_t(id)*8+j]);}
        for(int j=0;j<2;++j){
            uint32_t id=le(slot.samples.data()+36*j);write32(sample,id);for(int z=0;z<8;++z)write32(sample,digest[size_t(id)*8+z]);
#ifdef ADA_V80_SAMPLE_D2H
            if(prefetch){
                const auto* bytes=pre.bytes+size_t(j)*v80_readback::one;
                strips.write(reinterpret_cast<const char*>(bytes),16*k);
                strips.write(reinterpret_cast<const char*>(bytes+16*k),32*k);
            }else
#endif
            {
#ifdef ADA_V80_SAMPLE_D2H
                auto block_at=now();
#endif
                ck(cudaMemcpy(strip.data(),job.a->p+size_t(id/(n/32))*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));
#ifdef ADA_V80_SAMPLE_D2H
                blocking_sample_ms+=ms_since(block_at);
#endif
                strips.write(reinterpret_cast<char*>(strip.data()),16*k);
#ifdef ADA_V80_SAMPLE_D2H
                block_at=now();
#endif
                ck(cudaMemcpy(strip.data(),job.b->p+size_t(id%(n/32))*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));
#ifdef ADA_V80_SAMPLE_D2H
                blocking_sample_ms+=ms_since(block_at);
#endif
                strips.write(reinterpret_cast<char*>(strip.data()),32*k);
            }
        }
        o.close();sample.close();strips.close();if(!o||!sample||!strips)throw std::runtime_error("queued output write failed");
#ifdef ADA_V80_SAMPLE_D2H
        const double write_ms=std::max(0.0,ms_since(write_at)-blocking_sample_ms);
        std::printf("[ADA_SAMPLE_D2H] seq=%u async=%d sample_bytes=%zu digest_read_ms=%.6f "
            "digest_decisions_ms=%.6f sample_block_copy_ms=%.6f sample_wait_ms=%.6f sample_event_span_ms=%.6f "
            "sample_scan_event_intersection_ms=%.6f result_file_write_ms=%.6f gpu_scan_ms=%.6f\n",
            batch[i].first,int(prefetch),v80_readback::all,digest_ms,compare_ms,blocking_sample_ms,pre.wait_ms,
            pre.dma_ms,pre.overlap_ms,write_ms,scan);
#endif
        std::ofstream stats(slot.dir+"/worker-stats.txt");stats.precision(10);stats<<mode<<" "<<ms<<"\n";stats.close();if(!stats)throw std::runtime_error("queued stats write failed");
        if(mode==ADA_V64_BACKEND||mode==ADA_V72_BACKEND||mode==ADA_V73_BACKEND||mode==ADA_V74_BACKEND||v75_native_layout(mode)){
            float a_ms=0,b_ms=0;
            ck(cudaEventElapsedTime(&a_ms,slot.xplane_a.a,slot.xplane_a.b));
            ck(cudaEventElapsedTime(&b_ms,slot.xplane_a.b,slot.split.a));
            std::printf("[ADA_V64_PREP] seq=%u A_ms=%.6f B_ms=%.6f B_rebuilt=%d scan_ms=%.6f bytes_A=4096000 bytes_B=26214400\n",
                batch[i].first,a_ms,b_ms,int(slot.xplane_b_rebuilt),scan);
        }
        std::printf("[SCAN_QUEUE28] device=%d seq=%u backend=%s pack_ms=%.6f scan_ms=%.6f full_ms=%.6f full_TMAC_s=%.6f hits=%u all_digest_decisions=PASS deferred_samples=2\n",dev,batch[i].first,mode.c_str(),pack,scan,ms,double(m)*n*k/(ms*1e9),cnt);
#if defined(ADA_V80_SAMPLE_D2H) && ADA_V80_SAMPLE_D2H==2
        if(arm.measured){
            std::printf("[ADA_SAMPLE_ABBA_ROW] attempt=%u phase=%u index=%u seq=%u backend=%s "
                "async=%d phase_groups=%u scan_ms=%.6f gpu_ms=%.6f engine_ok=1 "
                "host_epoch_and_credit_pending=1\n",
                arm.attempt,arm.phase,arm.index,batch[i].first,mode.c_str(),int(prefetch),
                v80_readback::phase_groups,scan,ms);
            if(abba.complete(arm))std::printf("[ADA_SAMPLE_ABBA_END] attempt=%u seq=%u "
                "local_complete=1 kept_mode=sync host_epoch_and_credit_pending=1\n",
                arm.attempt,batch[i].first);
        }
#endif
    }
    double collect=std::chrono::duration<double>(std::chrono::steady_clock::now()-submitted).count();
    double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::printf("[QUEUE_BATCH28] device=%d jobs=%zu B_pack_reuse=%u gpu_span_ms=%.6f collect_s=%.6f wall_s=%.6f\n",dev,batch.size(),b_reuse,total_ms,collect,wall);
    return 0;
}

// Production B-1 receipt for the explicit V65 experimental arm; same pipe,
// filenames, threshold decision, sample bytes and credit rules as queue28.
