// V91B pure keeps the authenticated pipe v1 and the original V82 numerical path.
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

// V91B pure: one numerical admission on the only production backend. No timing arms.
static constexpr int pure_m=1600,pure_n=10240,pure_k=4096;
static constexpr int pure_tiles=(pure_m/16)*(pure_n/32);
static_assert(pure_tiles==32000 && ADA_PAIR_SIGNED_TAGS);
#if !defined(ADA_V82_B_LUT) || !defined(ADA_V82_B_PACK) || !defined(ADA_V80_SIGNED) || !defined(ADA_V91_SCAN_WAIT) || ADA_V91_SCAN_WAIT!=1 || defined(ADA_V80_SAMPLE_D2H)
#error Pure production DLL requires signed V82 SM89 with V91 blocking and no sample trial.
#endif

static void pure_v82_resource(const void* fn,bool scan){
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a,fn));
    if(a.binaryVersion!=89||a.maxThreadsPerBlock<256)
        throw std::runtime_error("V82 pure requires the registered SM89 kernel and 256 threads");
    if(scan){
        int occupancy=0;
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,fn,256,0));
        if(a.numRegs>80||a.localSizeBytes||a.sharedSizeBytes!=32768u||occupancy<3)
            throw std::runtime_error("V82 pure SM89 resource gate failed");
    }
}

int production_scan21(const std::string& dir,bool cpu,const std::string& results,int dev,const std::string& mode,const ResidentJob27* job){
    if(cpu||mode!="ADA_ONLINE18_ADMIT"||dev<0||!job||!job->a||!job->b)
        throw std::runtime_error("V82 pure admission requires an online resident job");
    constexpr int m=pure_m,n=pure_n,k=pure_k,tiles=pure_tiles;
    constexpr size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    auto params=read(dir+"/params.bin",84);
    if(std::memcmp(params.data(),"PRLSCN01",8)||le(params.data()+8)!=m||le(params.data()+12)!=n||le(params.data()+16)!=k)
        throw std::runtime_error("V82 pure admission requires 1600x10240x4096");
    const auto a=read(dir+"/a.bin",asize),b=read(dir+"/b.bin",bsize);
    for(auto* operand:{&a,&b})for(uint8_t x:*operand)
        if((x&127)==127)throw std::runtime_error("V82 pure admission nonfinite input");
    const auto samples=read(dir+"/samples.bin",16u*36);
    uint32_t key[8],bound[8];
    for(int i=0;i<8;++i){key[i]=le(params.data()+20+4*i);bound[i]=le(params.data()+52+4*i);}

    for(int i=0;i<16;++i){
        const auto* sample=samples.data()+36*i;
        const uint32_t id=le(sample);
        if(id>=uint32_t(tiles))throw std::runtime_error("V82 pure admission sample ID out of range");
        for(int j=0;j<i;++j)if(id==le(samples.data()+36*j))
            throw std::runtime_error("V82 pure admission duplicate sample ID");
        const int row=int(id/(n/32))*16,col=int(id%(n/32))*32;
        uint32_t msg[16]={},d[8];
        for(int r=0;r<16;++r)for(int c=0;c<32;++c)
            msg[r]=scan_fold21(msg[r],dot(a.data()+size_t(row+r)*k,b.data()+size_t(col+c)*k,k));
        blake3_keyed64(key,msg,d);
        for(int j=0;j<8;++j)if(d[j]!=le(sample+4+4*j))
            throw std::runtime_error("V82 pure independent official CPU digest mismatch");
    }
    if(!cpu_gate32(a,b,m,n,k)||!weight_gate28<64>(toom_table14<64>()))
        throw std::runtime_error("V82 pure exact finite arithmetic gate failed");

    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    if(prop.major!=8||prop.minor!=9)throw std::runtime_error("V82 pure requires Ada SM89");
    const void* fn=scan_ref32(ADA_V79_FN);
    pure_v82_resource(fn,true);
    pure_v82_resource(scan_ref32("v75_native_pack_a"),false);
    pure_v82_resource(scan_ref32("v74_valuation_pack"),false);

    ScanBuffers25 z(asize,bsize,tiles,false,m,n,k);
    ck(cudaMemcpy(z.dk.p,key,32,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(z.dt.p,bound,32,cudaMemcpyHostToDevice));
    auto& xp=xplane64_buffers(dev,true);
    if(!xp.native_a)xp.native_a=std::make_unique<Buffer<uint8_t>>(v75::allocation);
    const auto* ar=xplane75_a(xp,job->a->p,z.prepared_a_lut(true));
    xplane64_b(xp,job->b,true);
    const auto* lut=z.r15_lut();
    auto run=[&](uint32_t* digest){
        ck(cudaMemsetAsync(z.count.p,0,4));
        scan_launch32(fn,(m/64)*(n/64),256,job->a->p,job->b->p,
            reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
            ar,z.bm.p,lut,m,n,k,z.dk.p,z.dt.p,z.count.p,z.hits.p,digest,nullptr,nullptr);
        ck(cudaGetLastError());ck(cudaDeviceSynchronize());
        uint32_t count=0;ck(cudaMemcpy(&count,z.count.p,4,cudaMemcpyDeviceToHost));
        if(count>uint32_t(tiles))throw std::runtime_error("V82 pure admission hit overflow");
        std::vector<uint32_t> ids(count);
        if(count)ck(cudaMemcpy(ids.data(),z.hits.p,ids.size()*4,cudaMemcpyDeviceToHost));
        std::sort(ids.begin(),ids.end());return ids;
    };
    ck(cudaMemsetAsync(z.dig.p,0xff,size_t(tiles)*8*4));
    const auto hits=run(z.dig.p);
    std::vector<uint32_t> dig(size_t(tiles)*8),expected;
    ck(cudaMemcpy(dig.data(),z.dig.p,dig.size()*4,cudaMemcpyDeviceToHost));
    for(int i=0;i<16;++i){
        const auto* sample=samples.data()+36*i;
        for(int j=0;j<8;++j)if(dig[size_t(le(sample))*8+j]!=le(sample+4+4*j))
            throw std::runtime_error("V82 pure GPU digest differs from official sample");
    }
    for(int id=0;id<tiles;++id){
        bool ok=true;
        for(int j=7;j>=0;--j){
            uint32_t x=dig[size_t(id)*8+j];
            if(x>bound[j]){ok=false;break;}
            if(x<bound[j])break;
        }
        if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));
    }
    if(hits!=expected||run(nullptr)!=expected)
        throw std::runtime_error("V82 pure admission digest/plain hit set mismatch");
    std::ofstream out(results+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary);
    auto put=[&](uint32_t x){char q[4];for(int j=0;j<4;++j)q[j]=char(x>>(8*j));out.write(q,4);};
    for(uint32_t h:hits){
        const uint32_t id=(h>>16)*(n/32)+(h&65535u);
        put(id);for(int j=0;j<8;++j)put(dig[size_t(id)*8+j]);
    }
    out.close();if(!out)throw std::runtime_error("V82 pure admission output write failed");
    std::printf("[ADA_CUDA_ADMISSION] device=%d sm=89 backend=%s all_tiles=%d official_samples=16 exact_hit_sets=1 digest_disabled_hits=1 PASS\n",
        dev,ADA_V79_BACKEND,tiles);
    return 0;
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
#if defined(ADA_V91_SCAN_WAIT)
#include "ada_v91_scan_wait.cuh"
#endif
int queue_batch28(const std::vector<std::pair<unsigned,std::string>>& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode
){
    constexpr int m=1600,n=10240,k=4096,tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    constexpr size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(batch.size()!=1||mode!=ADA_V79_BACKEND)throw std::runtime_error("V82 pure requires one admitted production group");
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    if(prop.major!=8||prop.minor!=9)throw std::runtime_error("V82 pure queued device not SM89");
    static std::unique_ptr<ScanBuffers25> cache;
    static std::vector<std::unique_ptr<BatchSlot28>> slots;
    if(!cache){
        cache=std::make_unique<ScanBuffers25>(asize,bsize,tiles,false,m,n,k);
        auto p64=pack59_lut();ck(cudaMemcpy(cache->p64.p,p64.data(),p64.size()*8,cudaMemcpyHostToDevice));
        for(int i=0;i<8;++i)slots.push_back(std::make_unique<BatchSlot28>(tiles));
    }
    auto& z=*cache;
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
    #if defined(ADA_V91_SCAN_WAIT)
    ada_v91_wait::QueueTimer total(ada_v91_wait::eligible(prop.major,prop.minor,batch.size(),
        mode=="SCAN32_4x2_V82_B_LUT_TRANSPOSE"));
    #else
    Timer total;
    #endif
    ck(cudaEventRecord(total.a));
    unsigned b_reuse=0;
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);if(!job.a||!job.b)throw std::runtime_error("missing resident operands");
        auto ap=job.a->p,bp=job.b->p;
        bool reuse_b=z.last_b27==job.b&&z.packed_mode==mode;b_reuse+=reuse_b;
        ck(cudaEventRecord(slot.time.a));
        params28<<<1,32>>>(slot.params,slot.key.p,slot.bound.p,slot.count.p);ck(cudaGetLastError());
        auto& xp=xplane64_buffers(dev,true);
        ck(cudaEventRecord(slot.xplane_a.a));
        const uint64_t* live_lut=z.r15_lut();
        const Meta15* arg_a=xplane75_a(xp,ap,z.prepared_a_lut(true));
        ck(cudaEventRecord(slot.xplane_a.b));
        slot.xplane_b_rebuilt=xplane64_b(xp,job.b,true);
        ck(cudaEventRecord(slot.split.a));
        scan_launch32(scan_ref32(ADA_V79_FN),(m/64)*(n/64),256,ap,bp,
            reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
            arg_a,z.bm.p,live_lut,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr,nullptr);
        ck(cudaGetLastError());
        ck(cudaEventRecord(slot.time.b));z.last_b27=job.b;z.packed_mode=mode;
    }
    ck(cudaEventRecord(total.b));
    #if defined(ADA_V91_SCAN_WAIT)
    total.synchronize(batch.front().first);
    #else
    ck(cudaEventSynchronize(total.b));
    #endif
    float total_ms=0;ck(cudaEventElapsedTime(&total_ms,total.a,total.b));
    auto submitted=std::chrono::steady_clock::now();
    std::vector<uint32_t> digest(size_t(tiles)*8);
    std::vector<uint8_t> strip(size_t(32)*k);
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);
        float ms=0,scan=0,pack=0;ck(cudaEventElapsedTime(&ms,slot.time.a,slot.time.b));ck(cudaEventElapsedTime(&scan,slot.split.a,slot.time.b));ck(cudaEventElapsedTime(&pack,slot.time.a,slot.split.a));
        ck(cudaMemcpy(digest.data(),slot.dig.p,digest.size()*4,cudaMemcpyDeviceToHost));
        uint32_t cnt=0;ck(cudaMemcpy(&cnt,slot.count.p,4,cudaMemcpyDeviceToHost));if(cnt>tiles)throw std::runtime_error("queued hit overflow");
        std::vector<uint32_t> hits(cnt),expected;
        if(cnt)ck(cudaMemcpy(hits.data(),slot.hits.p,4*cnt,cudaMemcpyDeviceToHost));
        for(int id=0;id<tiles;++id){
            bool ok=true;for(int j=7;j>=0;--j){uint32_t x=digest[size_t(id)*8+j];if(x>slot.params.bound[j]){ok=false;break;}if(x<slot.params.bound[j])break;}
            if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));
        }
        std::sort(hits.begin(),hits.end());std::sort(expected.begin(),expected.end());
        if(hits!=expected)throw std::runtime_error("queued digest/hit mismatch");
        auto write32=[](std::ofstream& f,uint32_t x){char b[4];for(int j=0;j<4;++j)b[j]=char(x>>(8*j));f.write(b,4);};
        std::ofstream o(slot.dir+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary),sample(slot.dir+"/gpu-samples.bin",std::ios::binary),strips(slot.dir+"/gpu-strips.bin",std::ios::binary);
        for(uint32_t h:hits){uint32_t id=(h>>16)*(n/32)+(h&65535);write32(o,id);for(int j=0;j<8;++j)write32(o,digest[size_t(id)*8+j]);}
        for(int j=0;j<2;++j){
            uint32_t id=le(slot.samples.data()+36*j);write32(sample,id);for(int z=0;z<8;++z)write32(sample,digest[size_t(id)*8+z]);
            {
                ck(cudaMemcpy(strip.data(),job.a->p+size_t(id/(n/32))*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));
                strips.write(reinterpret_cast<char*>(strip.data()),16*k);
                ck(cudaMemcpy(strip.data(),job.b->p+size_t(id%(n/32))*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));
                strips.write(reinterpret_cast<char*>(strip.data()),32*k);
            }
        }
        o.close();sample.close();strips.close();if(!o||!sample||!strips)throw std::runtime_error("queued output write failed");
        std::ofstream stats(slot.dir+"/worker-stats.txt");stats.precision(10);stats<<mode<<" "<<ms<<"\n";stats.close();if(!stats)throw std::runtime_error("queued stats write failed");
        {
            float a_ms=0,b_ms=0;
            ck(cudaEventElapsedTime(&a_ms,slot.xplane_a.a,slot.xplane_a.b));
            ck(cudaEventElapsedTime(&b_ms,slot.xplane_a.b,slot.split.a));
            std::printf("[ADA_V64_PREP] seq=%u A_ms=%.6f B_ms=%.6f B_rebuilt=%d scan_ms=%.6f bytes_A=4096000 bytes_B=26214400\n",
                batch[i].first,a_ms,b_ms,int(slot.xplane_b_rebuilt),scan);
        }
        std::printf("[SCAN_QUEUE28] device=%d seq=%u backend=%s pack_ms=%.6f scan_ms=%.6f full_ms=%.6f full_TMAC_s=%.6f hits=%u all_digest_decisions=PASS deferred_samples=2\n",dev,batch[i].first,mode.c_str(),pack,scan,ms,double(m)*n*k/(ms*1e9),cnt);
    }
    double collect=std::chrono::duration<double>(std::chrono::steady_clock::now()-submitted).count();
    double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::printf("[QUEUE_BATCH28] device=%d jobs=%zu B_pack_reuse=%u gpu_span_ms=%.6f collect_s=%.6f wall_s=%.6f\n",dev,batch.size(),b_reuse,total_ms,collect,wall);
    return 0;
}

