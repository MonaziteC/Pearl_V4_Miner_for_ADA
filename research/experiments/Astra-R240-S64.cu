// SPDX-License-Identifier: ISC
// Included at the end of the pinned scan_v122.cu. One DLL, one S64 scan
// and repair path for the benchmark, online admission and live jobs.
#include "Astra-R240-S64-test.h"
#include <chrono>
#include <cstddef>

namespace {
using s64_test::require;
using namespace astra_s64;

struct S64Workspace {
    Buffer<Repairs> queue{1};
    int dev = -1;
    int repair_blocks = 0;
    S64Workspace() {
        ck(cudaGetDevice(&dev));
        int sms=0, active=0;
        ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, astra_s64_repair, 512, 0));
        require(sms > 0 && active > 0, "S64 repair launch not supported");
        repair_blocks = 2*sms;
        static_assert(offsetof(Repairs, size)==2*sizeof(int4));
        const int4 seeds[2] = {make_int4(SeedU,SeedU,SeedU,SeedU),
                               make_int4(SeedV,SeedV,SeedV,SeedV)};
        ck(cudaMemcpy(queue.p, seeds, sizeof(seeds), cudaMemcpyHostToDevice));
    }
    void launch(cudaStream_t stream, const uint8_t* pa, const uint8_t* pb,
                const uint8_t* a, const uint8_t* b, const uint32_t* key,
                const uint32_t* bound, uint32_t* count, uint32_t* hits,
                uint32_t* dig, cudaEvent_t before_fix=nullptr) {
        // The two seeds persist. The caller owns the hit count reset.
        ck(cudaMemsetAsync(&queue.p->size, 0, sizeof(unsigned), stream));
        astra_s64_scan<<<4000,256,v122::SMEM_DB2,stream>>>(pa,pb,key,bound,count,hits,dig,queue.p);
        ck(cudaGetLastError());
        if (before_fix) ck(cudaEventRecord(before_fix,stream));
        astra_s64_repair<<<repair_blocks,512,0,stream>>>(a,b,queue.p,key,bound,count,hits,dig);
        ck(cudaGetLastError());
    }
};
} // namespace

void astra_s64_launch_live(cudaStream_t stream, const uint8_t* pa, const uint8_t* pb,
    const uint8_t* a, const uint8_t* b, const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* dig) {
    // Same lifetime as the pinned packed operands. Admission synchronizes
    // before returning and queue_batch28 admits one group per invocation.
    static S64Workspace live;
    live.launch(stream,pa,pb,a,b,key,bound,count,hits,dig);
}

extern "C" __declspec(dllexport) const char* pm_payload_selected_arm() {
    try { return v122_arm_name(v122_selected_arm()); }
    catch (...) { return "INVALID_ARM"; }
}

namespace {
constexpr double work = 67.108864;  // GMAC per scan
constexpr const char* names[] = {"EB6", "Astra-R240-S64"};

__global__ void edge_dots(const uint8_t* a, const uint8_t* b, uint32_t* out) {
    const unsigned offset = 4096u*blockIdx.x;
    const uint32_t value = exact_dot(a+offset,b+offset);
    if (!threadIdx.x) out[blockIdx.x] = value;
}

void edge_test() {
    constexpr unsigned rows = 12, length = 4096;
    std::vector<uint8_t> a(rows*length), b(rows*length);
    std::vector<uint32_t> got(rows);
    XorShift32 rng(0x51c4d9u);
    for (unsigned r=0; r<rows; ++r) for (unsigned k=0; k<length; ++k) {
        unsigned i=r*length+k;
        a[i] = uint8_t(rng.next()%127);
        b[i] = uint8_t((rng.next()%127) | (rng.next()&128));
        if (r<4) {
            a[i]=0x7e;
            b[i]=r==0 ? 0x7e : r==1 ? 0xfe : r==2 ? ((k&1) ? 0xfe : 0x7e) : (k<32 ? 0x7e : 0);
        } else if (r==4) a[i]=b[i]=1;
        else if (r==5) a[i]=0;
        else if (r==6) a[i]=b[i]=0x80;
    }
    Buffer<uint8_t> x(a.size()), y(b.size());
    Buffer<uint32_t> z(rows);
    ck(cudaMemcpy(x.p,a.data(),a.size(),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(y.p,b.data(),b.size(),cudaMemcpyHostToDevice));
    edge_dots<<<rows,32>>>(x.p,y.p,z.p);
    ck(cudaGetLastError());
    ck(cudaMemcpy(got.data(),z.p,rows*4,cudaMemcpyDeviceToHost));
    for (unsigned i=0; i<rows; ++i)
        require(got[i]==dot(a.data()+i*length,b.data()+i*length,length),"GPU repair dot mismatch");
    std::puts("GPU repair edge cases PASS");
}

struct Stats {
    std::vector<float> pack, scan, fix, full;
    std::vector<double> wall;
};

int run_s64_bench(int dev, int seconds) {
    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev));
    char pci_id[32] = {};
    ck(cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), dev));
    NvmlHandle nvml;
    nvml.init(pci_id);
    require(prop.major==8 && prop.minor==9,"SM89 required");
    int driver=0;
    ck(cudaDriverGetVersion(&driver));
    std::printf("GPU %s cuda_driver=%d sms=%d power_limit_w=%.1f window_s=%d\n",
                prop.name,driver,prop.multiProcessorCount,nvml.power_limit_w(),seconds);
    std::puts("[Bench] GPU edge cases, then normal and stress comparisons against CTRL319");
    edge_test();
    const void* fn_arm319       = scan_lookup_32(ADA_V79_FN);
    const void* fn_tri_a        = scan_lookup_32("tri_z0_pack_a");
    const void* fn_tri_b        = scan_lookup_32("tri_z0_pack_b");
    require(fn_arm319 && fn_tri_a && fn_tri_b,"CTRL319 unavailable");
    const void* eb6 = reinterpret_cast<const void*>(v122::v122_scan_db2cta<1,1,0,false,false>);
    const void* trial = reinterpret_cast<const void*>(astra_s64_scan);
    v122_check_resource(fn_arm319, "CTRL_319", 3);
    v122_check_resource(eb6, names[0], 2, v122::SMEM_DB2);
    v122_check_resource(trial, names[1], 2, v122::SMEM_DB2);
    const void* packA[2] = {reinterpret_cast<const void*>(v122::v122_pack<1600>),
                            reinterpret_cast<const void*>(astra_s64_pack<1600>)};
    const void* packB[2] = {reinterpret_cast<const void*>(v122::v122_pack<10240>),
                            reinterpret_cast<const void*>(astra_s64_pack<10240>)};
    constexpr int M = 1600, N = 10240, K = 4096;
    constexpr size_t TILES = size_t(M / 16) * size_t(N / 32); // 32,000

    std::vector<uint8_t> ha_real(size_t(M) * K), hb_real(size_t(N) * K);
    {
        XorShift32 rng(0x12200001u);
        for (size_t i = 0; i < ha_real.size(); ++i) ha_real[i] = sample_pearl_fp8(rng);
        for (size_t i = 0; i < hb_real.size(); ++i) hb_real[i] = sample_pearl_fp8(rng);
    }

    // Stress dataset for Step 1: verbatim V120/V121 stress pattern exercising d0/e0, subnormals/tiny, fallback, tail tiles.
    std::vector<uint8_t> ha_stress = ha_real, hb_stress = hb_real;
    {
        XorShift32 sr(0x1220FEEDu);
        for (int r = 0; r < 64; ++r) {
            for (int k = 0; k < K; ++k) {
                const uint32_t v = sr.next();
                ha_stress[size_t(r) * K + k] = (r < 4) ? uint8_t(((v >> 31) << 7) | 0x7eu)
                    : uint8_t(((v >> 31) << 7) | (((v >> 4) & 3u) << 3) | (v & 7u));
                ha_stress[size_t(1536 + r) * K + k] = (r < 4) ? uint8_t(((v >> 31) << 7) | 0x7eu)
                    : uint8_t(((v >> 31) << 7) | (((v >> 4) & 3u) << 3) | (v & 7u));
            }
        }
        for (int r = 0; r < 64; ++r) {
            for (int k = 0; k < K; ++k) {
                const uint32_t v = sr.next();
                hb_stress[size_t(r) * K + k] = (r < 4) ? uint8_t(((v >> 31) << 7) | 0x7eu)
                    : uint8_t(((v >> 31) << 7) | (((v >> 4) & 3u) << 3) | (v & 7u));
            }
        }
    }

    uint32_t hkey[8] = {
        0x12200001u, 0x22334455u, 0x66778899u, 0xaabbccddu,
        0xdeadbeefu, 0x13579bdfu, 0x2468ace0u, 0x0fedcba9u
    };
    uint32_t hbound[8] = {
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0x01000000u
    };

    Buffer<uint8_t>  da(ha_real.size()), db(hb_real.size());
    Buffer<uint8_t>  tri_a(25u * 128u * v122::STRIDE_ORIG), tri_b(160u * 128u * v122::STRIDE_ORIG);
    Buffer<uint8_t>  pa_5p(25u * 128u * v122::STRIDE_5P),   pb_5p(160u * 128u * v122::STRIDE_5P);
    Buffer<uint32_t> dkey(8), dbound(8), dcnt(1), dhits(TILES), ddig(TILES * 8);
    ck(cudaMemcpy(dkey.p, hkey, 32, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dbound.p, hbound, 32, cudaMemcpyHostToDevice));
    S64Workspace bench;
    auto& queue = bench.queue;
    static_assert(TILES==Tiles);
    auto pack_a = [&](int arm) {
        v122_launch(packA[arm],dim3(M*128/32),dim3(256),nullptr,da.p,pa_5p.p);
    };
    auto pack_b = [&](int arm) {
        v122_launch(packB[arm],dim3(N*128/32),dim3(256),nullptr,db.p,pb_5p.p);
    };
    auto scan = [&](int arm, uint32_t* dig, cudaEvent_t before_fix) {
        if (!arm) {
            v122_launch_scan_on(eb6,4000,v122::SMEM_DB2,nullptr,pa_5p.p,pb_5p.p,
                dkey.p,dbound.p,dcnt.p,dhits.p,dig,nullptr,nullptr);
        } else {
            bench.launch(nullptr,pa_5p.p,pb_5p.p,da.p,db.p,dkey.p,dbound.p,
                         dcnt.p,dhits.p,dig,before_fix);
        }
        ck(cudaGetLastError());
    };
    auto hits = [&]() {
        uint32_t n=0;
        ck(cudaMemcpy(&n,dcnt.p,4,cudaMemcpyDeviceToHost));
        require(n<=Tiles,"too many results");
        std::vector<uint32_t> v(n);
        if (n) ck(cudaMemcpy(v.data(),dhits.p,n*4,cudaMemcpyDeviceToHost));
        std::sort(v.begin(),v.end());
        require(std::adjacent_find(v.begin(),v.end())==v.end(),"duplicate hit");
        return v;
    };
    auto report = [&](bool stress) {
        unsigned n=0, ranges=0, small=0, lanes=0;
        ck(cudaMemcpy(&n,&queue.p->size,4,cudaMemcpyDeviceToHost));
        require(n<=Tiles,"repair overflow");
        std::vector<Ticket> jobs(n);
        if (n) ck(cudaMemcpy(jobs.data(),queue.p->work,n*sizeof(Ticket),cudaMemcpyDeviceToHost));
        std::vector<bool> seen(Tiles);
        auto pop=[](unsigned x) { unsigned r=0; while(x){++r;x&=x-1;} return r; };
        for (auto job:jobs) {
            require(job.tile<Tiles && !seen[job.tile] && (job.range|job.off_grid),"invalid repair ticket");
            seen[job.tile]=true;
            ranges+=pop(job.range); small+=pop(job.off_grid);
            lanes+=pop(job.range|job.off_grid);
        }
        std::printf("S64 %s repair_tiles=%u lanes=%u range=%u off_grid=%u dots=%u\n",
                    stress?"stress":"normal",n,lanes,ranges,small,16u*lanes);
        if (!stress) require(ranges==17 && small==18 && lanes==35 && n==35,
                             "fixed-seed repair counts differ from CPU model");
    };

    auto verify = [&](bool stress){
        const auto& aa=stress?ha_stress:ha_real;
        const auto& bb=stress?hb_stress:hb_real;
        ck(cudaMemcpy(da.p,aa.data(),aa.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(db.p,bb.data(),bb.size(),cudaMemcpyHostToDevice));
        const int cpu_tiles[16] = {0, 1, 17, 319, 1024, 5000, 12345, 20000, 31360, 31361, 31680, 31681, 31700, 31990, 31998, 31999};
        uint32_t cpu_dig[16][8];
        for (int ti = 0; ti < 16; ++ti) {
            const int id = cpu_tiles[ti], r0 = (id / 320) * 16, c0 = (id % 320) * 32;
            uint32_t msg[16] = {};
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 32; ++c)
                    msg[r] = scan_fold21(msg[r], dot(aa.data() + size_t(r0 + r) * K, bb.data() + size_t(c0 + c) * K, K));
            blake3_keyed64(hkey, msg, cpu_dig[ti]);
        }

        v122_launch(fn_tri_a, dim3(1600 * 128 / 32), dim3(256), nullptr, da.p, tri_a.p);
        v122_launch(fn_tri_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, tri_b.p);
        ck(cudaDeviceSynchronize());

        std::vector<uint32_t> ref_dig(TILES * 8);
        {
            ck(cudaMemset(dcnt.p, 0, 4));
            ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
            const uint8_t* nul8 = nullptr; const uint64_t* nul64 = nullptr;
            WarpStats32* nuls = nullptr; uint32_t* nulp = nullptr;
            const Meta15* ma = reinterpret_cast<const Meta15*>(tri_a.p);
            const Meta15* mb = reinterpret_cast<const Meta15*>(tri_b.p);
            v122_launch(fn_arm319, dim3(4000), dim3(256), nullptr,
                da.p, db.p, nul8, nul8, ma, mb, nul64, M, N, K,
                dkey.p, dbound.p, dcnt.p, dhits.p, ddig.p, nuls, nulp);
            ck(cudaGetLastError());
            ck(cudaDeviceSynchronize());
        }
        const auto ref_hits = hits();
        ck(cudaMemcpy(ref_dig.data(),ddig.p,ref_dig.size()*4,cudaMemcpyDeviceToHost));
        for(int ti=0;ti<16;++ti)
            require(std::equal(cpu_dig[ti],cpu_dig[ti]+8,ref_dig.data()+8*cpu_tiles[ti]),
                    "CTRL319 vs CPU mismatch");
        for (int arm=0;arm<2;++arm) {
            pack_a(arm); pack_b(arm);
            for(int write=1;write>=0;--write){
                ck(cudaMemset(dcnt.p,0,4));
                ck(cudaMemset(ddig.p,0xa5,ref_dig.size()*4));
                scan(arm,write?ddig.p:nullptr,nullptr);
                ck(cudaDeviceSynchronize());
                require(hits()==ref_hits,"hit-set mismatch");
                if(write) {
                    std::vector<uint32_t> actual(ref_dig.size());
                    ck(cudaMemcpy(actual.data(),ddig.p,actual.size()*4,cudaMemcpyDeviceToHost));
                    auto diff=std::mismatch(actual.begin(),actual.end(),ref_dig.begin());
                    if(diff.first!=actual.end()) {
                        std::fprintf(stderr,"arm=%s stress=%d first_bad_word=%zu\n",
                                     names[arm],int(stress),size_t(diff.first-actual.begin()));
                        throw std::runtime_error("digest mismatch");
                    }
                    if(arm) report(stress);
                }
            }
            std::printf("PASS %s stress=%d CPU=16/16 tiles=32000 diff_words=0 hits=%zu with/without digest\n",
                        names[arm],int(stress),ref_hits.size());
        }
    };
    verify(true);
    verify(false);
    if (!seconds) return 0;

    Stats stats[2];
    cudaEvent_t start, packed, compute, end;
    ck(cudaEventCreate(&start)); ck(cudaEventCreate(&packed));
    ck(cudaEventCreate(&compute)); ck(cudaEventCreate(&end));
    auto elapsed=[](cudaEvent_t a,cudaEvent_t b){float ms=0;ck(cudaEventElapsedTime(&ms,a,b));return ms;};
    using Clock=std::chrono::steady_clock;
    const int order[] = {1,0,0,1};
    std::printf("[Bench] %d s timed in total | S64 / EB6 / EB6 / S64 | 1 s updates\n",4*seconds);
    for (int pass=0; pass<4; ++pass) {
        const int arm=order[pass];
        std::printf("[Bench %d/4] %s | preparing B and warming up\n", pass+1, names[arm]);
        ck(cudaEventRecord(start)); pack_b(arm); ck(cudaEventRecord(end)); ck(cudaEventSynchronize(end));
        const float b_ms=elapsed(start,end);
        for(int w=0;w<12;++w){
            ck(cudaMemset(dcnt.p,0,4)); pack_a(arm); scan(arm,nullptr,nullptr);
        }
        ck(cudaDeviceSynchronize());
        auto& st=stats[arm];
        const auto first=Clock::now();
        std::vector<float> full;
        const double mhz0=nvml.sm_mhz();
        double last=0.;
        size_t last_n=0;
        int next=1;
        double dt=0;
        do {
            ck(cudaMemset(dcnt.p,0,4));
            ck(cudaEventRecord(start)); pack_a(arm); ck(cudaEventRecord(packed));
            scan(arm,nullptr,compute);
            ck(cudaEventRecord(end)); ck(cudaEventSynchronize(end));
            st.pack.push_back(elapsed(start,packed));
            st.scan.push_back(elapsed(packed,end));
            st.fix.push_back(arm ? elapsed(compute,end) : 0.f);
            full.push_back(elapsed(start,end)); st.full.push_back(full.back());
            dt=std::chrono::duration<double>(Clock::now()-first).count();
            if (dt>=next || dt>=seconds) {
                const double rate=work*(full.size()-last_n)/(1000.*(dt-last));
                const int shown=dt>=seconds ? seconds : int(dt);
                std::printf("[Bench %d/4] %-14s %2d/%ds | elapsed %2d/%ds | %.3f TMAC/s wall | %.0f MHz | %.1f W\n",
                    pass+1,names[arm],shown,seconds,pass*seconds+shown,4*seconds,rate,
                    nvml.sm_mhz(),nvml.power_w());
                std::fflush(stdout);
                last=dt; last_n=full.size(); next=int(dt)+1;
            }
        } while(dt<seconds);
        st.wall.push_back(work*full.size()/(1000.*dt));
        std::printf("window %s n=%zu B_ms=%.4f Full_ms=%.4f Full_T=%.4f wall_T=%.4f SM_MHz=%.0f/%.0f W_end=%.1f\n",
            names[arm],full.size(),b_ms,median_of(full),work/median_of(full),st.wall.back(),
            mhz0,nvml.sm_mhz(),nvml.power_w());
        std::fflush(stdout);
    }
    for(auto ev:{start,packed,compute,end}) ck(cudaEventDestroy(ev));
    for(int i=0;i<2;++i){
        auto& st=stats[i];
        std::printf("%s A_ms=%.4f Scan_incl_repair_ms=%.4f repair_ms=%.4f Full_ms=%.4f Scan_T=%.4f Full_T=%.4f wall_T=%.4f\n",
            names[i],median_of(st.pack),median_of(st.scan),median_of(st.fix),median_of(st.full),
            work/median_of(st.scan),work/median_of(st.full),median_d(st.wall));
    }
    const double a=work/median_of(stats[0].full), b=work/median_of(stats[1].full);
    std::printf("S64 vs EB6 delta=%+.3f%% target=8.2T %s\n",100.*(b/a-1.),
                b>=8.2 && b>a ? "met in this run" : "missed");
    std::puts("[ASTRA_S64_BENCH_DONE] 60 s timed. Bench only. No pool connection.");
    return 0; // Throughput is a measurement. Only correctness/runtime failures are errors.
}
} // namespace

int astra_s64_selftest() {
    s64_test::run();
    return 0;
}

int v122_run_bench(int dev) {
    std::puts("[Astra-R240-S64] Bench | checking CPU reference and CUDA device");
    s64_test::run();
    return run_s64_bench(dev,15);
}
