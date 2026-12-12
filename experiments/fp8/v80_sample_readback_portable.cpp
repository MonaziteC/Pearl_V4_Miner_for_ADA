// SPDX-License-Identifier: ISC
// Not a simulation of CUDA timing or throughput. Give the actual host
// lifecycle code a deterministic deferred-copy API, including failure.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
#include "../../kernels/ada_v80_sample_layout.h"
template<class T> struct Buffer {
    std::vector<T> data;
    T* p;
    explicit Buffer(size_t n):data(n),p(data.data()){}
};
struct ResidentJob27 {std::shared_ptr<Buffer<uint8_t>> a,b;};
struct Q {std::vector<std::function<void()>> work;size_t done=0;bool wait=false;};
struct E {Q* owner=nullptr;size_t at=0;bool recorded=false;float tick=0;};
using cudaEvent_t=E*;
using cudaStream_t=Q*;
using cudaError_t=int;
enum {cudaSuccess=0,cudaStreamNonBlocking=1,cudaEventDisableTiming=2,
      cudaHostAllocDefault=3,cudaMemcpyDeviceToHost=4};
static unsigned copies=0,copy_completed=0,reject_on=0,syncs=0,streams=0,pinned_count=0;static bool pinned_fail=false;
static float ticks=0;
static void ck(int rc){if(rc)throw std::runtime_error("fake CUDA error");}
static int cudaStreamCreateWithFlags(Q** q,int flags){assert(flags==cudaStreamNonBlocking);*q=new Q;++streams;return 0;}
static int cudaHostAlloc(void** p,size_t n,int flags){
    assert(flags==cudaHostAllocDefault&&n==3u*1024u*1024u);
    if(pinned_fail)return 1;
    *p=new uint8_t[n];++pinned_count;return 0;
}
static int cudaEventCreateWithFlags(E** e,int flags){assert(flags==cudaEventDisableTiming);*e=new E;return 0;}
static int cudaEventCreate(E** e){*e=new E;return 0;}
static int cudaEventRecord(E* e,Q* s=nullptr){e->owner=s;e->at=s?s->work.size():0;e->recorded=true;e->tick=++ticks;return 0;}
static int cudaStreamWaitEvent(Q* s,E* e,unsigned f){assert(e->recorded&&e->owner==nullptr&&!f);s->wait=true;return 0;}
static int cudaMemcpyAsync(void* d,const void* s,size_t n,int dir,Q* q){
    assert(dir==cudaMemcpyDeviceToHost&&q->wait);++copies;
    if(reject_on==copies)return 1;
    q->work.emplace_back([=]{std::memcpy(d,s,n);++copy_completed;});
    return 0;
}
static int cudaEventSynchronize(E* e){
    assert(e->recorded&&e->owner);
    while(e->owner->done<e->at)e->owner->work[e->owner->done++]();
    return 0;
}
static int cudaEventElapsedTime(float* out,E* a,E* b){assert(a->recorded&&b->recorded);*out=b->tick-a->tick;return 0;}
static int cudaStreamSynchronize(Q* q){++syncs;while(q->done<q->work.size())q->work[q->done++]();return 0;}
static int cudaGetLastError(){return 0;}
static int cudaEventDestroy(E* e){delete e;return 0;}
static int cudaStreamDestroy(Q* q){assert(q->done==q->work.size());delete q;--streams;return 0;}
static int cudaFreeHost(void* p){delete[] static_cast<uint8_t*>(p);--pinned_count;return 0;}
#include "../../kernels/ada_v80_sample_readback.cuh"

int main(){
    using namespace v80_readback;
    for(uint32_t id=0;id<tiles;++id){
        const uint32_t next=tiles-1-id;
        const auto v=spans(id,next);
        assert(valid(id,next)&&v[0].from==(id/320)*65536u&&v[1].from==(id%320)*131072u);
        assert(v[2].from==(next/320)*65536u&&v[3].from==(next%320)*131072u);
        assert(v[0].to==0&&v[1].to==65536u&&v[2].to==196608u&&v[3].to==262144u);
        for(const auto i:v)assert(i.from+i.size<=(i.from_b?n:m)*k&&i.to+i.size<=all);
    }
    assert(!valid(tiles,0)&&!valid(0,0xffffffffu));
    E origin,begin,end;ck(cudaEventRecord(&origin));ck(cudaEventRecord(&begin));ck(cudaEventRecord(&end));
    auto make=[](){
        ResidentJob27 j{std::make_shared<Buffer<uint8_t>>(a_bytes*2),std::make_shared<Buffer<uint8_t>>(b_bytes*2)};
        std::fill(j.a->data.begin(),j.a->data.begin()+a_bytes,11u);
        std::fill(j.a->data.begin()+a_bytes,j.a->data.end(),22u);
        std::fill(j.b->data.begin(),j.b->data.begin()+b_bytes,33u);
        std::fill(j.b->data.begin()+b_bytes,j.b->data.end(),44u);
        return j;
    };
    {
        V80SampleReadback p(0,true,true);assert(p.enabled()&&pinned_count==1);V80SampleDrain guard{p};
        auto job=make();
        std::weak_ptr<Buffer<uint8_t>> a=job.a,b=job.b;
        p.submit(0,job,0,321);p.submit(1,job,321,0);
        assert(copies==8&&copy_completed==0);
        job.a.reset();job.b.reset();
        assert(!a.expired()&&!b.expired());
        auto x=p.finish(0,&origin,&begin,&end);assert(copy_completed==4&&!a.expired());
        auto y=p.finish(1,&origin,&begin,&end);assert(copy_completed==8&&a.expired()&&b.expired());
        assert(x.bytes!=y.bytes);
        auto check=[](const uint8_t* p,uint8_t a0,uint8_t b0,uint8_t a1,uint8_t b1){
            const uint8_t values[4]={a0,b0,a1,b1};
            const auto v=spans(0,321);
            for(unsigned i=0;i<4;++i)for(size_t j=0;j<v[i].size;++j)assert(p[v[i].to+j]==values[i]);
        };
        check(x.bytes,11,33,22,44);check(y.bytes,22,44,11,33);
    }
    {
        V80SampleReadback p(0,true,true);auto job=make();
        const unsigned old=syncs,old_copied=copy_completed;reject_on=copies+3;
        try{
            V80SampleDrain guard{p};p.submit(0,job,0,321);assert(false);
        }catch(const std::runtime_error&){
            assert(syncs==old+1&&copy_completed==old_copied+2&&job.a.use_count()==1&&job.b.use_count()==1);
        }
        reject_on=0;
        try{p.submit(0,job,tiles,0);assert(false);}catch(const std::runtime_error&){}
        assert(job.a.use_count()==1&&job.b.use_count()==1);
    }
    {
        V80SampleReadback control(0,false,true);V80SampleReadback no_engine(0,true,false);
        pinned_fail=true;V80SampleReadback no_pinned(0,true,true);pinned_fail=false;
        assert(!control.enabled()&&!no_engine.enabled()&&!no_pinned.enabled()&&streams==0&&pinned_count==0);
    }
    std::printf("V80_SAMPLE_PORTABLE exact_layout_tiles=%u two_slots_byte_exact=1 retained_source_lifetime=1 abort_drained=1 unsupported_fallback=1 MODEL_ONLY PASS\n",tiles);
}
