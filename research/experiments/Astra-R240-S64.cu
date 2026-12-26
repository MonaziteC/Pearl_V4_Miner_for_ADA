// SPDX-License-Identifier: ISC
// Included before v122_run_bench in the pinned scan_v122.cu. One DLL, one S64 scan
// and repair path for the benchmark, online admission and live jobs.
#include "Astra-R240-S64-test.h"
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

// Extension for the original V122 benchmark. The original code still owns
// its fixtures, CTRL319, warmups, sample loop, events and median table.
// The S64 anchor differs on BOTH sides. Never feed EB6 data to S64.
struct S64Bench {
    S64Workspace engine;
    Buffer<uint8_t> pb{160u * 128u * STRIDE_5P};
    const uint8_t *a, *b;
    uint8_t* pa;   // safe to reuse: the harness repacks A before each sample
    const uint32_t *key, *bound;
    uint32_t *count, *hits, *dig;
    const void* fn_a = scan_lookup_v122("astra_s64_pack_a");
    const void* fn_b = scan_lookup_v122("astra_s64_pack_b");
    float repair_ms = 0, pack_b_ms = 0;

    S64Bench(const uint8_t* da, const uint8_t* db, uint8_t* packed_a,
             const uint32_t* k, const uint32_t* t, uint32_t* c, uint32_t* h, uint32_t* d)
        : a(da), b(db), pa(packed_a), key(k), bound(t), count(c), hits(h), dig(d) {
        require(fn_a && fn_b, "S64 pack kernels unavailable");
        v122_check_resource(scan_lookup_v122("astra_s64_scan"), "ASTRA_R240_S64", 2, v122::SMEM_DB2);
    }
    void pack_b() {
        v122_launch(fn_b,dim3(10240*128/32),dim3(256),nullptr,b,pb.p);
        ck(cudaGetLastError());
    }
    void prepare_epoch(cudaEvent_t start, cudaEvent_t end) {
        ck(cudaEventRecord(start));
        pack_b();
        ck(cudaEventRecord(end));
        ck(cudaEventSynchronize(end));
        ck(cudaEventElapsedTime(&pack_b_ms,start,end));
    }
    void scan(uint32_t* dst, bool diagnostic=false) {
        if (!diagnostic) {
            engine.launch(nullptr,pa,pb.p,a,b,key,bound,count,hits,dst);
            return;
        }
        // Only V122's unmeasured fallback-count pass marks the repair boundary.
        // No extra event between scan and repair in the 12 timed Full samples.
        cudaEvent_t before, after;
        ck(cudaEventCreate(&before)); ck(cudaEventCreate(&after));
        engine.launch(nullptr,pa,pb.p,a,b,key,bound,count,hits,dst,before);
        ck(cudaEventRecord(after));
        ck(cudaEventSynchronize(after));
        ck(cudaEventElapsedTime(&repair_ms,before,after));
        ck(cudaEventDestroy(before)); ck(cudaEventDestroy(after));
    }
    std::vector<uint32_t> results() const {
        uint32_t n=0;
        ck(cudaMemcpy(&n,count,4,cudaMemcpyDeviceToHost));
        require(n<=Tiles,"too many results");
        std::vector<uint32_t> v(n);
        if (n) ck(cudaMemcpy(v.data(),hits,n*4,cudaMemcpyDeviceToHost));
        std::sort(v.begin(),v.end());
        require(std::adjacent_find(v.begin(),v.end())==v.end(),"duplicate hit");
        return v;
    }
    void report(bool stress) const {
        unsigned n=0, ranges=0, small=0, lanes=0;
        ck(cudaMemcpy(&n,&engine.queue.p->size,4,cudaMemcpyDeviceToHost));
        require(n<=Tiles,"repair overflow");
        std::vector<Ticket> jobs(n);
        if (n) ck(cudaMemcpy(jobs.data(),engine.queue.p->work,n*sizeof(Ticket),cudaMemcpyDeviceToHost));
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
    }
    void check(bool stress, const std::vector<uint32_t>& ref_dig,
               const std::vector<uint32_t>& ref_hits) {
        pack_b();
        v122_launch(fn_a,dim3(1600*128/32),dim3(256),nullptr,a,pa);
        ck(cudaGetLastError());
        for (int write=1; write>=0; --write) {
            ck(cudaMemset(count,0,4));
            ck(cudaMemset(dig,0xa5,ref_dig.size()*4));
            scan(write ? dig : nullptr);
            ck(cudaDeviceSynchronize());
            require(results()==ref_hits,"S64 vs CTRL319 hit-set mismatch");
            if (!write) continue;
            std::vector<uint32_t> got(ref_dig.size());
            ck(cudaMemcpy(got.data(),dig,got.size()*4,cudaMemcpyDeviceToHost));
            auto diff=std::mismatch(got.begin(),got.end(),ref_dig.begin());
            if (diff.first!=got.end()) {
                std::fprintf(stderr,"S64 stress=%d first_bad_word=%zu\n",int(stress),
                             size_t(diff.first-got.begin()));
                throw std::runtime_error("S64 vs CTRL319 digest mismatch");
            }
            report(stress);
        }
        std::printf("[V122_STEP1_GATE] arm=ASTRA_R240_S64 all_tiles=%u diff_words=0 hits=%zu/%zu nodig_hits=%zu PASS\n",
                    Tiles,ref_hits.size(),ref_hits.size(),ref_hits.size());
    }
};
} // namespace

int astra_s64_selftest() {
    s64_test::run();
    return 0;
}
