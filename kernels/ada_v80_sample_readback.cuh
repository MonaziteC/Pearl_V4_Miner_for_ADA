// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v80_sample_layout.h"
#include <array>

// Only a qualified resident job reaches here. Handover is one GPU owner;
// copy records and buffers never travel to CPU verifier or new-job queues.
class V80SampleReadback {
    struct Slot {
        cudaEvent_t ready=nullptr,begin=nullptr,end=nullptr;
        std::shared_ptr<Buffer<uint8_t>> a,b;
        bool busy=false;
    };
    std::array<Slot,v80_readback::max_slots> slots_{};
    cudaStream_t stream_=nullptr;
    uint8_t* pinned_=nullptr;
    bool eligible_=false,poisoned_=false;
public:
    const int device;
    V80SampleReadback(int d,bool requested,bool copy_engine):device(d){
        if(!requested||!copy_engine){
            std::printf("[ADA_SAMPLE_D2H_INIT] async=0 reason=%s pinned=0\n",requested?"no_copy_engine":"control");
            return;
        }
        cudaError_t err=cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking);
        if(err==cudaSuccess)err=cudaHostAlloc(reinterpret_cast<void**>(&pinned_),
            v80_readback::all*v80_readback::max_slots,cudaHostAllocDefault);
        for(auto& s:slots_)if(err==cudaSuccess){
            err=cudaEventCreateWithFlags(&s.ready,cudaEventDisableTiming);
            if(err==cudaSuccess)err=cudaEventCreate(&s.begin);
            if(err==cudaSuccess)err=cudaEventCreate(&s.end);
        }
        if(err==cudaSuccess){
            eligible_=true;
            std::printf("[ADA_SAMPLE_D2H_INIT] async=1 slots=%u pinned=%zu nonblocking=1\n",
                v80_readback::max_slots,v80_readback::all*v80_readback::max_slots);
        }else{
            std::fprintf(stderr,"[ADA_SAMPLE_D2H_INIT] async=0 reason=cuda_setup code=%d pinned=0\n",int(err));
            (void)cudaGetLastError();release_idle();
        }
    }
    V80SampleReadback(const V80SampleReadback&)=delete;
    V80SampleReadback& operator=(const V80SampleReadback&)=delete;
    ~V80SampleReadback(){
        drain_on_unwind();
        // On device loss do not free a page or release a CUDA handle whose
        // DMA did not report completion. The worker is already failing closed
        // and its OS/CUDA teardown owns the remaining resources.
        if(!poisoned_)release_idle();
    }
    bool enabled() const {return eligible_&&!poisoned_;}
    void submit(size_t index,const ResidentJob27& job,uint32_t id0,uint32_t id1){
        if(!enabled()||index>=slots_.size()||!v80_readback::valid(id0,id1)||!job.a||!job.b)
            throw std::runtime_error("sample prefetch owner or geometry mismatch");
        auto& s=slots_[index];
        if(s.busy)throw std::runtime_error("sample prefetch slot was not released");
        s.a=job.a;s.b=job.b;s.busy=true;
        // The producer has single ownership on the default stream. Even
        // if a future dispatch changes its sync policy, this fence snapshots
        // everything queued before using the leases. No buffer is modified.
        ck(cudaEventRecord(s.ready));
        ck(cudaStreamWaitEvent(stream_,s.ready,0));
        ck(cudaEventRecord(s.begin,stream_));
        auto* dst=pinned_+index*v80_readback::all;
        for(const auto span:v80_readback::spans(id0,id1)){
            const auto* src=span.from_b?s.b->p:s.a->p;
            ck(cudaMemcpyAsync(dst+span.to,src+span.from,span.size,cudaMemcpyDeviceToHost,stream_));
        }
        ck(cudaEventRecord(s.end,stream_));
    }
    struct Result {
        const uint8_t* bytes;
        float dma_ms,overlap_ms;
        double wait_ms;
    };
    Result finish(size_t index,cudaEvent_t origin,cudaEvent_t scan_a,cudaEvent_t scan_b){
        if(index>=slots_.size()||!slots_[index].busy||poisoned_)
            throw std::runtime_error("sample prefetch completion has no owner");
        auto& s=slots_[index];
        const auto t=std::chrono::steady_clock::now();
        ck(cudaEventSynchronize(s.end));
        const double wait=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        float ab=0,ae=0,sb=0,se=0;
        ck(cudaEventElapsedTime(&ab,origin,s.begin));ck(cudaEventElapsedTime(&ae,origin,s.end));
        ck(cudaEventElapsedTime(&sb,origin,scan_a));ck(cudaEventElapsedTime(&se,origin,scan_b));
        s.busy=false;s.a.reset();s.b.reset();
        // These are intervals on the observed device event timeline, not a
        // copy-engine utilization measure or causally removable wall time.
        return {pinned_+index*v80_readback::all,std::max(0.f,ae-ab),
                std::max(0.f,std::min(ae,se)-std::max(ab,sb)),wait};
    }
    void drain_on_unwind() noexcept {
        bool live=false;
        for(const auto& s:slots_)live|=s.busy;
        if(!live)return;
        if(cudaStreamSynchronize(stream_)!=cudaSuccess){
            poisoned_=true;
            std::fprintf(stderr,"[ADA_SAMPLE_D2H_FAIL] drain_failed=1 payload_cannot_continue=1\n");
            return;
        }
        for(auto& s:slots_){s.busy=false;s.a.reset();s.b.reset();}
    }
private:
    void release_idle() noexcept {
        for(auto& s:slots_){
            if(s.ready)(void)cudaEventDestroy(s.ready);
            if(s.begin)(void)cudaEventDestroy(s.begin);
            if(s.end)(void)cudaEventDestroy(s.end);
            s.ready=s.begin=s.end=nullptr;
        }
        if(stream_)(void)cudaStreamDestroy(stream_);
        if(pinned_)(void)cudaFreeHost(pinned_);
        stream_=nullptr;pinned_=nullptr;
    }
};
struct V80SampleDrain {
    V80SampleReadback& pool;
    ~V80SampleDrain(){pool.drain_on_unwind();}
};
