#include <cstdlib>
#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_host_api.cuh"
#ifdef ADA_V79_LOCAL
#include "ada_v79_mode.h"
#endif
#include <iostream>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
// NEXT-A only. This independent small-CTA decomposition is admissible
// solely after checking every E/F byte, not merely the 64 output samples.
// E4M3 exponent 5..14 gives X=512*x=16*Y, |Y|<=7680, anchor<=14,
// d<=7. ALL products have the low eight X*X bits zero. The K32
// reduction is exact before the one official toward-zero conversion.
static bool next_rank_range(const uint8_t* bytes,size_t length){
    unsigned outside=0;
    for(size_t i=0;i<length;++i){
        const unsigned mag=bytes[i]&127u;
        outside|=unsigned((mag-40u)>=80u);
    }
    return outside==0;
}
namespace next_rank {
constexpr int rows=1600,cols=4096,ea_len=rows*32,fb_len=cols*32,stride=ea_len+fb_len;
__global__ void pack(const uint8_t* e,const uint8_t* f,uint8_t* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=stride)return;
    // Private NEXT-A scratch only. i is the destination byte, with
    // natural register order: E [16 rows][lane][4 words][4 bytes],
    // F [8 columns][lane][2 words][4 bytes]. Source E/F stay unmodified.
    static_assert(ea_len%512==0 && fb_len%256==0 && stride%512==0);
    // e_src: [g:3,t:2,k16:1,r8:1,byte:2] -> [r8,g,k16,t,byte].
    // f_src: [t:2,k16:1,byte:2] -> [k16,t,byte] within each F row.
    const int e_src=(i&~511)|((i&448)>>1)|((i&48)>>2)|((i&8)<<1)|((i&4)<<6)|(i&3);
    const int f_src=(i&~31)|((i&24)>>1)|((i&4)<<2)|(i&3);
    const uint8_t c=i<ea_len?e[e_src]:f[f_src-ea_len];
    int y=(8+int(c&7))<<(((c>>3)&15)-5);
    if(c&128)y=-y;
    int u=(y+64)>>7,v=y-128*u,w=u+v;
    dst[i]=uint8_t(u);
    dst[i+stride]=uint8_t(w);
    dst[i+stride*2]=uint8_t(v);
}
// Exact RNE on the original binary32 value, including negative zero.
// Below 2^-6, adding 2^14 rounds to a multiple of 2^-9 (ties to even);
// otherwise round the retained mantissa directly with ties to even,
// shift the exponent bias 127->7 and apply the original finite clamp.
__device__ __forceinline__ uint32_t encoded(uint32_t bits,uint32_t meta,bool coin){
    unsigned x=bits&0x7fffffffu;
    unsigned tiny=__float_as_uint(__fadd_rn(__uint_as_float(x),0x1p14f))-0x46800000u;
    unsigned normal=((x+0x7ffffu+((x>>20)&1u))>>20)-960u;
    unsigned q=x<0x3c800000u?tiny:min(normal,126u);
    unsigned mag=coin&&q<(meta&255u)?((meta>>8)<<3)|(q&7u)|1u:q;
    return ((bits>>24)&128u)|mag;
}
// Prepacked E words are exactly {p,p+256,p+16,p+272} of adj_a8;
// F words are {p,p+16} of adj_b8. Each row tile and plane has
// natural 16/8-byte alignment; no shared or extra global allocation.
__device__ __forceinline__ AFrag lane_e(const uint8_t* p){
    AFrag x;
    asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(x.v[0]),"=r"(x.v[1]),"=r"(x.v[2]),"=r"(x.v[3])
        : "l"(__cvta_generic_to_global(p)));
    return x;
}
__device__ __forceinline__ BFrag lane_f(const uint8_t* p){
    BFrag x;
    asm("ld.global.v2.u32 {%0,%1}, [%2];"
        : "=r"(x.v[0]),"=r"(x.v[1]) : "l"(__cvta_generic_to_global(p)));
    return x;
}
// 64 threads: two independent 16x8 warps. No shared state or barrier.
// Balanced u,v,w=u+v fit signed bytes (absolute limits 60,64,124).
// 128*(127*UU+WW)-127*VV = (128u+v)(128u'+v').
// Every intermediate magnitude <= 128*(127*32*60^2+32*124^2)
// +127*32*64^2 < 2^31. Y*Y' is in 2^-10 units.
// The sole caller uses four distinct live cudaMalloc allocations:
// ad, raw, rows and the retained next-A buffer, in both narrow paths.
__global__ void __maxnreg__(32) quant32(const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ raw,const uint32_t* __restrict__ rowmeta,uint8_t* __restrict__ out){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int r=(blockIdx.x>>8)*16,c=(blockIdx.x&255)*16+(threadIdx.x>>5)*8;
    const auto* a=packed+r*32+16*lane;
    const auto* b=packed+ea_len+c*32+8*lane;
    int mix[4]={},v[4]={};
    adj_mma8(lane_e(a),lane_f(b),mix);
#pragma unroll
    for(int j=0;j<4;++j)mix[j]*=127;
    adj_mma8(lane_e(a+stride),lane_f(b+stride),mix);
    adj_mma8(lane_e(a+2*stride),lane_f(b+2*stride),v);
#pragma unroll
    for(int s=0;s<2;++s){
        int row=r+g+8*s, col=c+2*t;
        int at=row*cols+col;
        float ra=__uint_as_float(rowmeta[3*row]);
        float rb=__uint_as_float(rowmeta[3*row+1]);
        unsigned meta=rowmeta[3*row+2];
        // Both bases are cudaMalloc allocations. Row stride, warp offset
        // and lane column are all even; each access is 2-byte aligned.
        const uchar2 raw_pair=reinterpret_cast<const uchar2*>(raw)[at/2];
        unsigned z[2];
#pragma unroll
        for(int j=0;j<2;++j){
            int q=s*2+j;
            int sum=128*mix[q]-127*v[q];
            float n=__fmul_rn(__int2float_rz(sum),0x1p-10f);
            float base=__fmul_rn(ra,float(int8_t(j?raw_pair.y:raw_pair.x)));
            z[j]=__float_as_uint(__fmaf_rn(rb,n,base));
        }
        // Each even lane starts the original four-cell coin interval.
        // All 32 lanes participate, including odd lanes consuming that coin.
        unsigned first=__shfl_sync(0xffffffffu,z[0],lane&~1);
        bool coin=((first>>8)&127u)<112u;
        reinterpret_cast<uchar2*>(out)[at/2]=make_uchar2(
            uint8_t(encoded(z[0],meta,coin)),uint8_t(encoded(z[1],meta,coin)));
    }
}
} // namespace next_rank
__global__ void noise38_exact(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,uint32_t* out,int m,int n){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;int r=tile/(n/8)*16,c=tile%(n/8)*8;
    int64_t raw[4]={};
#pragma unroll
    for(int p=0;p<5;++p){
        auto af=adj_a8(ad+index15<5,2,16>(p,r+g,0,m,1)+4*t,32);
        auto bf=adj_b8(bd+index15<5,2,8>(p,c+g,0,n,1)+4*t);
        int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
        for(int q=0;q<4;++q){int64_t z;int w=toom_weight14<64>(p);
            asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(z):"r"(d[q]),"r"(w),"l"(raw[q]));raw[q]=z;}
    }
#pragma unroll
    for(int q=0;q<4;++q){
        int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
        uint32_t v=bounded15(a+size_t(row)*32,b+size_t(col)*32,am[row],bm[col],0,raw[q]);
        out[size_t(row)*n+col]=(v&0x7fffffffu)?v:0u;
    }
}
__host__ __device__ inline uint8_t encode_fp8_host26(uint32_t u){
    uint32_t bits=u&0x7fffffffu,sign=(u>>24)&128;int e=int(bits>>23)-127;uint32_t mag;
    if(e< -6){
#ifdef __CUDA_ARCH__
        mag=__float2uint_rn(__uint_as_float(bits)*512.0f);
#else
        float v;std::memcpy(&v,&bits,4);mag=uint32_t(std::nearbyint(v*512.0f));
#endif
    }else{
        uint32_t exp=e+7,mant=(bits&0x7fffff)>>20,rem=bits&0xfffff;
        if(rem>0x80000u||(rem==0x80000u&&(mant&1))){if(++mant==8){mant=0;++exp;}}
        mag=(exp>15||(exp==15&&mant>=7))?126:((exp<<3)|mant);
    }return uint8_t(sign|mag);
}
__global__ void quant26(const uint8_t* raw,const uint32_t* row,const uint32_t* noise,uint8_t* out,int m,int n){
    size_t g=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(g>=size_t(m)*n/4)return;
    size_t i=g*4,r=i/n;float a=__uint_as_float(row[r*3]),b=__uint_as_float(row[r*3+1]);uint32_t meta=row[r*3+2];
    float z[4];uint8_t q[4];
#pragma unroll
    for(int j=0;j<4;++j){z[j]=__fmaf_rn(b,__uint_as_float(noise[i+j]),__fmul_rn(a,float(int8_t(raw[i+j]))));q[j]=encode_fp8_host26(__float_as_uint(z[j]));}
    bool coin=((__float_as_uint(z[0])>>8)&127)<112;
#pragma unroll
    for(int j=0;j<4;++j)out[i+j]=(coin&&(q[j]&127)<(meta&255))?uint8_t((q[j]&128)|((meta>>8)<<3)|(q[j]&7)|1):q[j];
}
__global__ void quant_samples27(const uint8_t* q,uint8_t* samples,size_t cells){
    int i=threadIdx.x;if(i<64){size_t at=(size_t(i/4)*(cells/4-1)/15)*4+i%4;samples[i]=q[at];}
}
// Fixed-A only. F's lifetime and the B resident identity are still owned by
// the old protocol. Ring storage is lent only when there is no outstanding
// shared owner; all default-stream users have synchronized before Q returns.
struct EarlyAProducer {
    static constexpr size_t cells=1600u*4096u;
    // Tail slots are disjoint from the upload stream's raw and row ranges.
    static constexpr size_t e_offset=cells+1600u*12u;
    static constexpr size_t check_offset=e_offset+next_rank::ea_len;
    static_assert(e_offset%64==0 && check_offset%64==0);
    uint8_t* host=nullptr;
    cudaStream_t upload{}; cudaEvent_t uploaded{},sampled{};
    bool default_pending=false;
    std::shared_ptr<Buffer<uint8_t>> reserve,alternate;
    cudaStream_t scan{};
    void ensure_pair(){
        if(!alternate)alternate=std::make_shared<Buffer<uint8_t>>(cells);
        if(!scan)ck(cudaStreamCreateWithFlags(&scan,cudaStreamNonBlocking));
    }
    EarlyAProducer() {
        ck(cudaStreamCreateWithFlags(&upload,cudaStreamNonBlocking));
        try {
            ck(cudaEventCreateWithFlags(&uploaded,cudaEventDisableTiming));
            ck(cudaEventCreateWithFlags(&sampled,cudaEventBlockingSync|cudaEventDisableTiming));
            ck(cudaHostAlloc(reinterpret_cast<void**>(&host),check_offset+64u,cudaHostAllocDefault));
            reserve=std::make_shared<Buffer<uint8_t>>(cells);
        } catch(...) {
            if(host)cudaFreeHost(host);
            if(sampled)cudaEventDestroy(sampled);
            if(uploaded)cudaEventDestroy(uploaded);
            cudaStreamDestroy(upload); throw;
        }
    }
    ~EarlyAProducer(){
        if(scan){(void)cudaStreamSynchronize(scan); (void)cudaStreamDestroy(scan);}
        const cudaError_t drained=cudaStreamSynchronize(upload);
        cudaEventDestroy(sampled); cudaEventDestroy(uploaded); cudaStreamDestroy(upload);
        // On fatal CUDA failure never recycle a page with indeterminate DMA.
        if(drained==cudaSuccess&&!default_pending)cudaFreeHost(host);
    }
    std::shared_ptr<Buffer<uint8_t>> take() const {
        if(reserve.use_count()==1) return reserve;
        if(alternate){
            if(alternate.use_count()==1) return alternate;
            throw std::runtime_error("both A owners occupied");
        }
        return std::make_shared<Buffer<uint8_t>>(cells);
    }
    uint32_t* row() const { return reinterpret_cast<uint32_t*>(host+cells); }
};

// Q64: command-thread diagnostics only, no device event, protocol or credit.
// One continuous window is (P0 for first-1, P0 for last], where each of
// 64 K parents i accepted a hot i+1 Q. P0 means the original transport
// response was flushed; only the host knows epoch, verification and credit.
// Wall nanoseconds and CPU cycles are separate (never convert cycles to time).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <realtimeapiset.h>
#include <chrono>
#include <memory>
namespace {
// Reuse-F only, one in-flight Q on the command thread. The callback
// never sees a CUDA buffer, an owner or any protocol state.
class SampleWake final {
    struct Ticket {
        HANDLE event=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        volatile LONG status=-1;
        ~Ticket(){if(event)CloseHandle(event);}
    };
    std::unique_ptr<Ticket> idle;
    unsigned confirmed=0;
    bool announced=false;
    static void CUDART_CB notify(cudaStream_t,cudaError_t status,void* data) noexcept {
        Ticket* t=static_cast<Ticket*>(data);
        const HANDLE ready=t->event;
        InterlockedExchange(&t->status,static_cast<LONG>(status));
        (void)SetEvent(ready); // Last action. Failure leads to a bounded timeout.
    }
public:
    void wait(cudaEvent_t sampled,unsigned seq){
        if(!idle){
            // Keep even a late callback's code alive until child exit. The
            // production loader already keeps this module for the whole run.
            static wchar_t anchor;
            HMODULE module=nullptr;
            if(!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|
                                   GET_MODULE_HANDLE_EX_FLAG_PIN,&anchor,&module))
                throw std::runtime_error("QWake module pin failed");
            idle=std::make_unique<Ticket>();
            if(!idle->event)throw std::runtime_error("QWake event creation failed");
        }
        // No stack pointer crosses the call. From registration through the
        // final check, failure is fatal and deliberately strands this one
        // ticket/handle until process exit: registration can report earlier
        // asynchronous errors, and an outstanding callback may still run.
        Ticket* t=idle.release();
        InterlockedExchange(&t->status,-1);
        ck(cudaStreamAddCallback(nullptr,notify,t,0));
        const DWORD result=WaitForSingleObject(t->event,10000u);
        if(result!=WAIT_OBJECT_0)
            throw std::runtime_error(result==WAIT_TIMEOUT?"QWake timed out":"QWake wait failed");
        const LONG status=InterlockedCompareExchange(&t->status,-1,-1);
        if(status<0)throw std::runtime_error("QWake missing callback status");
        ck(static_cast<cudaError_t>(status));
        // Never use a wake alone as memory readiness. NotReady is fatal too.
        ck(cudaEventQuery(sampled));
        idle.reset(t);
        confirmed=seq;
    }
    void p0(unsigned parent,unsigned next) noexcept {
        if(!announced&&confirmed&&confirmed==next){
            announced=true;
            std::fprintf(stderr,"[ADA_QWAKE] parent=%u next=%u callback=1 sampled=1 p0_tx=1\n",parent,next);
        }
        confirmed=0;
    }
};
struct Q64 final {
    using C=std::chrono::steady_clock;
    using U=unsigned long long;
    struct Mark { C::time_point t{}; U owner=0,process=0; };
    struct Whole { Mark m{}; U pu=0,pk=0,tu=0,tk=0; };
    static bool stamp(Mark& a,bool process) noexcept {
        if(process&&!QueryProcessCycleTime(GetCurrentProcess(),&a.process))return false;
        if(!QueryThreadCycleTime(GetCurrentThread(),&a.owner))return false;
        a.t=C::now();
        return true;
    }
    static bool whole(Whole& a) noexcept {
        FILETIME ct{},et{},pk{},pu{},tk{},tu{};
        if(!GetProcessTimes(GetCurrentProcess(),&ct,&et,&pk,&pu)||
           !GetThreadTimes(GetCurrentThread(),&ct,&et,&tk,&tu))return false;
        const auto ticks=[](FILETIME f)->U{return (U(f.dwHighDateTime)<<32)|f.dwLowDateTime;};
        a.pu=ticks(pu);a.pk=ticks(pk);a.tu=ticks(tu);a.tk=ticks(tk);
        return stamp(a.m,true);
    }
    static bool adjacent(unsigned a,unsigned b) noexcept {return a&&b&&b==a+1u;}
    Whole start{};
    Mark point[8]{};
    unsigned first=0,expected=0,selected=0,used=0,count=0;
    U wall[7]{},cycles[7]{},qproc=0,wproc=0;
    void reset() noexcept {*this=Q64{};}
    void mark(unsigned i) noexcept {
        if(!selected)return;
        if(i!=used||i>=8||!stamp(point[i],i==0||i>=5)){reset();return;}
        ++used;
    }
    void begin(unsigned parent,unsigned next) noexcept {
        if(parent!=expected||selected||!adjacent(parent,next)){reset();return;}
        selected=next;
        mark(0);
    }
    bool valid() const noexcept {
        if(used!=8||point[5].process<point[0].process||
           point[6].process<point[5].process||point[7].process<point[6].process)return false;
        for(unsigned i=0;i<7;++i)
            if(point[i+1].t<point[i].t||point[i+1].owner<point[i].owner)return false;
        return true;
    }
    void report(unsigned last,const Whole& end) const noexcept {
        if(end.m.t<=start.m.t||end.m.process<start.m.process||end.m.owner<start.m.owner||
           end.pu<start.pu||end.pk<start.pk||end.tu<start.tu||end.tk<start.tk)return;
        const U us=U(std::chrono::duration_cast<std::chrono::microseconds>(end.m.t-start.m.t).count());
        // user,kernel in 100ns; pc/tc whole process/owner cycles, qp/wp
        // process cycles in Q/event. Each phase pair = ns,owner cycles.
        std::fprintf(stderr,"[ADA_Q64] first=%u last=%u n=64 p0_tx=1 wall_us=%llu"
            " p100=%llu,%llu t100=%llu,%llu pc=%llu tc=%llu qp=%llu wp=%llu"
            " ns_owner_cy ef=%llu,%llu raw=%llu,%llu h2d=%llu,%llu meta=%llu,%llu"
            " submit=%llu,%llu wait=%llu,%llu tail=%llu,%llu\n",
            first,last,us,end.pu-start.pu,end.pk-start.pk,end.tu-start.tu,end.tk-start.tk,
            end.m.process-start.m.process,end.m.owner-start.m.owner,qproc,wproc,
            wall[0],cycles[0],wall[1],cycles[1],wall[2],cycles[2],wall[3],cycles[3],
            wall[4],cycles[4],wall[5],cycles[5],wall[6],cycles[6]);
    }
    void p0(unsigned parent,unsigned next) noexcept {
        if(!adjacent(parent,next)){reset();return;}
        // Stage and commit are separate: no contribution at ACK1 or DONE.
        if(expected!=parent||selected!=next||!valid()){reset();}
        else {
            for(unsigned i=0;i<7;++i){
                wall[i]+=U(std::chrono::duration_cast<std::chrono::nanoseconds>(point[i+1].t-point[i].t).count());
                cycles[i]+=point[i+1].owner-point[i].owner;
            }
            qproc+=point[7].process-point[0].process;
            wproc+=point[6].process-point[5].process;
            if(++count==64){
                Whole end{};
                if(whole(end))report(parent,end);
                reset();
            }
        }
        // Seed only at a real successful P0 with an eligible successor.
        if(!count){
            if(!whole(start))return;
            first=next;
        }
        expected=next;
        selected=used=0;
    }
};
}
#else
namespace {
struct Q64 final {
    void reset() noexcept {}
    void mark(unsigned) noexcept {}
    void begin(unsigned,unsigned) noexcept {}
    void p0(unsigned,unsigned) noexcept {}
};
}
#endif

#ifdef ADA_V122_BUILD
static constexpr unsigned payload_algorithm_version=122u;
int v122_run_bench(int dev);
#elif defined(ADA_V121_BUILD)
static constexpr unsigned payload_algorithm_version=121u;
int v121_run_bench(int dev);
#elif defined(ADA_V120_BUILD)
static constexpr unsigned payload_algorithm_version=120u;
int v120_run_bench(int dev);
#elif defined(ADA_V119_BUILD)
static constexpr unsigned payload_algorithm_version=119u;
int v119_run_bench(int dev);
#elif defined(ADA_V118_BUILD)
static constexpr unsigned payload_algorithm_version=118u;
int v118_run_bench(int dev);
#elif defined(ADA_V117_BUILD)
static constexpr unsigned payload_algorithm_version=117u;
int v117_run_bench(int dev);
#elif defined(ADA_V116_BUILD)
static constexpr unsigned payload_algorithm_version=116u;
int v116_run_bench(int dev);
#elif defined(ADA_V115_BUILD)
static constexpr unsigned payload_algorithm_version=115u;
int v115_run_bench(int dev);
#elif defined(ADA_V114_BUILD)
static constexpr unsigned payload_algorithm_version=114u;
int v114_run_bench(int dev);
#elif defined(ADA_V113_BUILD)
static constexpr unsigned payload_algorithm_version=113u;
int v113_run_bench(int dev);
#elif defined(ADA_V112_BUILD)
static constexpr unsigned payload_algorithm_version=112u;
int v112_run_bench(int dev);
#elif defined(ADA_V111_BUILD)
static constexpr unsigned payload_algorithm_version=111u;
int v111_run_bench(int dev);
#elif defined(ADA_V110_BUILD)
static constexpr unsigned payload_algorithm_version=110u;
int v110_run_bench(int dev);
#elif defined(ADA_V109_BUILD)
static constexpr unsigned payload_algorithm_version=109u;
int v109_run_bench(int dev);
#elif defined(ADA_V108_BUILD)
static constexpr unsigned payload_algorithm_version=108u;
int v108_run_bench(int dev);
#elif defined(ADA_V107_BUILD)
static constexpr unsigned payload_algorithm_version=107u;
int v107_run_bench(int dev);
#elif defined(ADA_V106_BUILD)
static constexpr unsigned payload_algorithm_version=106u;
int v106_run_bench(int dev);
#elif defined(ADA_V105_BUILD)
static constexpr unsigned payload_algorithm_version=105u;
int v105_run_bench(int dev);
#elif defined(ADA_V104_BUILD)
static constexpr unsigned payload_algorithm_version=104u;
int v104_run_bench(int dev);
#elif defined(ADA_V103_BUILD)
static constexpr unsigned payload_algorithm_version=103u;
int v103_run_bench(int dev);
#elif defined(ADA_V102_BUILD)
static constexpr unsigned payload_algorithm_version=102u;
int v102_run_bench(int dev);
#elif defined(ADA_V101_BUILD)
static constexpr unsigned payload_algorithm_version=101u;
int v101_run_bench(int dev);
#elif defined(ADA_V100_BUILD)
static constexpr unsigned payload_algorithm_version=100u;
int v100_run_bench(int dev);
#else
static constexpr unsigned payload_algorithm_version=83u;
#endif
// CUDA 12.8 allows updating the selected primary context after cudaSetDevice.
// Explicit event waits keep their own policy. Only the online child opts in.
static void configure_context_wait(const char* mode){
    if(!mode || !*mode || std::string(mode)=="0")return;
    if(std::string(mode)!="1")
        throw std::runtime_error("ADA_CONTEXT_BLOCKING must be 0 or 1");
    unsigned before=0,after=0;
    ck(cudaGetDeviceFlags(&before));
    const unsigned desired=(before & ~unsigned(cudaDeviceScheduleMask)) |
                           cudaDeviceScheduleBlockingSync;
    ck(cudaSetDeviceFlags(desired));
    ck(cudaGetDeviceFlags(&after));
    if((after & cudaDeviceScheduleMask)!=cudaDeviceScheduleBlockingSync)
        throw std::runtime_error("CUDA blocking schedule not applied");
    std::fprintf(stderr,"[ADA_CONTEXT_BLOCKING] flags=%u->%u\n",before,after);
}
static int gpu_loop26(int dev){
#ifdef _WIN32
    if(_setmode(_fileno(stdin),_O_BINARY)==-1 || _setmode(_fileno(stdout),_O_BINARY)==-1)
        throw std::runtime_error("CUDA child requires binary pipes");
#endif
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    if(prop.major!=8||prop.minor!=9)throw std::runtime_error("V82 pure requires Ada SM89");
    configure_context_wait(std::getenv("ADA_CONTEXT_BLOCKING"));
    const int maxm=10240,n=4096;
    static_assert(next_rank::stride*3<=maxm*32*5);
    Buffer<uint8_t> a(maxm*32),b(n*32),ad(maxm*32*5),bd(n*32*5),lut(256*5);
    Buffer<uint8_t> raw(size_t(maxm)*n),quant(size_t(maxm)*n);Buffer<uint32_t> rows(size_t(maxm)*3);
    Buffer<Meta15> am(maxm),bm(n);Buffer<uint32_t> out(size_t(maxm)*n);
    auto table=toom_table14<64>();ck(cudaMemcpy(lut.p,table.data(),table.size(),cudaMemcpyHostToDevice));
    std::vector<uint8_t> ea(maxm*32),fb(n*32),last_f;
    std::vector<uint8_t> hr(size_t(maxm)*n),hq(size_t(maxm)*n);std::vector<uint32_t> meta(size_t(maxm)*3);
    std::string mode="ADA_ONLINE18_ADMIT";char cmd[32768];
    std::map<unsigned,ResidentJob27> jobs;
    std::shared_ptr<Buffer<uint8_t>> current_b;
    Buffer<uint8_t> qsample(64);
    EarlyAProducer early;
    std::fprintf(stderr,"[GPU_CONTEXT26] device=%d single_context=1\n",dev);
    bool first_compact_checked=false, quoted=false, require_p0=false;
    unsigned last_k2=0;
    bool may_refresh_b=false;
    // Validate a fresh A sequence before passing any K command to the
    // existing scanf-based Q parser. Reject signs, overflow and aliases.
    auto exact_a=[](const std::string& q,unsigned after){
        if(q.size()<10||q.size()>19||q.compare(0,7,"Q 1600 ")||
           q[7]=='0'||q.compare(q.size()-2,2," 0"))return false;
        uint64_t seq=0;
        for(size_t i=7;i<q.size()-2;++i){
            if(q[i]<'0'||q[i]>'9')return false;
            seq=10u*seq+unsigned(q[i]-'0');
        }
        return seq>after&&seq<=0xffffffffu;
    };
    // K2-only, single-use owner chain. ad belongs exclusively to this loop.
    // No pointer key or hash substitutes for the full F comparison.
    // pending_f is never readable by a Q until the parent completed DONE/P0.
    unsigned ready_f=0,pending_f=0;
    Q64 q64;
#ifdef _WIN32
    SampleWake wake;
#endif
    auto quant_command=[&](const std::string& line,bool nested,bool nested_k2){
        const unsigned previous_f=ready_f;
        ready_f=pending_f=0; // consume before any ordinary Q can overwrite ad
        unsigned m=0,seq=0,cal=0;
        if(std::sscanf(line.c_str(),"Q %u %u %u",&m,&seq,&cal)!=3)throw std::runtime_error("bad GPU27 command");
        if(nested && (m!=1600||cal||jobs.size()!=1||seq<=jobs.begin()->first||
            line!=std::string("Q 1600 ")+std::to_string(seq)+" 0"))
            throw std::runtime_error("invalid nested quant command");
        size_t cells=size_t(m)*n;
        if(!m||m>uint32_t(maxm)||m%16)throw std::runtime_error("noise shape");
        // F and both range gates are not known until after reading E.
        // Only a post-oracle nested K can be eligible for the pinned path.
        const bool stage_e=nested_k2&&nested&&first_compact_checked&&m==next_rank::rows&&
            previous_f!=0&&previous_f==jobs.begin()->first;
        if(stage_e)q64.begin(jobs.begin()->first,seq);else q64.reset();
        uint8_t* e_host=stage_e?early.host+EarlyAProducer::e_offset:ea.data();
        if(std::fread(e_host,1,m*32,stdin)!=m*32||std::fread(fb.data(),1,n*32,stdin)!=n*32)throw std::runtime_error("noise input truncated");
        // E and F have arrived; the authenticated noise tensor depends only on
        // E/F and their metadata, never on the raw plane or quantization scales.
        bool cached=last_f==fb;
        const bool narrow=nested&&cached&&m==next_rank::rows&&n==next_rank::cols&&
            next_rank_range(e_host,next_rank::ea_len)&&next_rank_range(fb.data(),next_rank::fb_len);
        // The host only offers a successor of the same epoch, generation,
        // Job and resident B. Require the prior exact successor as current
        // parent, plus current full F equality and both byte-range scans.
        const bool retain_f=nested_k2&&nested&&narrow&&first_compact_checked;
        const bool reuse_f=retain_f&&previous_f!=0&&previous_f==jobs.begin()->first;
        if(stage_e&&!reuse_f){
            std::memcpy(ea.data(),e_host,m*32);
            e_host=ea.data(); // Cold or out-of-range: original synchronous path.
        }
        auto produce_noise=[&](){
            if(reuse_f){
                early.default_pending=true;
                ck(cudaMemcpyAsync(a.p,e_host,m*32,cudaMemcpyHostToDevice,nullptr));
            }else ck(cudaMemcpy(a.p,e_host,m*32,cudaMemcpyHostToDevice));
            if(narrow&&first_compact_checked){
                // In each plane E is the prefix. On a hit keep only the
                // already packed F suffix; the full stride does not change.
                static_assert(next_rank::ea_len%128==0);
                const int bytes=reuse_f?next_rank::ea_len:next_rank::stride;
                next_rank::pack<<<(bytes+127)/128,128>>>(a.p,b.p,ad.p);
                ck(cudaGetLastError());
                return;
            }
            if(!cached){ck(cudaMemcpy(b.p,fb.data(),n*32,cudaMemcpyHostToDevice));last_f=fb;}
            scan_encode15<5,2,16><<<(m*32+127)/128,128>>>(a.p,lut.p,ad.p,am.p,m,32);
            if(!cached)scan_encode15<5,2,8><<<(n*32+127)/128,128>>>(b.p,lut.p,bd.p,bm.p,n,32);
            noise38_exact<<<((m/16)*(n/8)+3)/4,128>>>(a.p,b.p,ad.p,bd.p,am.p,bm.p,out.p,m,n);
            ck(cudaGetLastError());
        };
        const bool fastA=(m==1600); // also exercise production path during the original admission
        uint8_t* raw_host=fastA ? early.host : hr.data();
        auto* meta_host=fastA ? early.row() : meta.data();
        // Only L: enqueue the entire raw upload before the potentially
        // blocking E/F cudaMemcpy. This never uses the prior scan's input.
        if(fastA&&!nested)produce_noise();
        if(reuse_f)q64.mark(1);
        if(std::fread(raw_host,1,cells,stdin)!=cells)throw std::runtime_error("quant raw truncated");
        if(reuse_f)q64.mark(2);
        if(fastA)ck(cudaMemcpyAsync(raw.p,raw_host,cells,cudaMemcpyHostToDevice,early.upload));
        if(reuse_f)q64.mark(3);
        if(std::fread(meta_host,4,m*3,stdin)!=m*3)throw std::runtime_error("quant metadata truncated");
        if(reuse_f)q64.mark(4);
        std::shared_ptr<Buffer<uint8_t>> store;
        if(fastA) {
            ck(cudaMemcpyAsync(rows.p,meta_host,m*12,cudaMemcpyHostToDevice,early.upload));
            ck(cudaEventRecord(early.uploaded,early.upload));
            if(nested)produce_noise();
            ck(cudaStreamWaitEvent(nullptr,early.uploaded,0));
            store=early.take();
            if(narrow){
                if(!first_compact_checked){
                    // One live group only: produce_noise left the regular
                    // narrow-eligible E,F in a/b and regular noise in out.
                    // Preserve the reference Q in existing non-A scratch;
                    // no extra ticket/request, no timing or mode selection.
                    quant26<<<(cells/4+255)/256,256>>>(raw.p,rows.p,out.p,quant.p,m,n);
                    ck(cudaGetLastError());
                    next_rank::pack<<<(next_rank::stride+127)/128,128>>>(a.p,b.p,ad.p);
                    ck(cudaGetLastError());
                }
                next_rank::quant32<<<(next_rank::rows/16)*(next_rank::cols/16),64>>>(ad.p,raw.p,rows.p,store->p);
            }else{
                // Regular quant26 retains a single thread per four cells.
                const unsigned threads=nested?128u:256u;
                quant26<<<(cells/4+threads-1)/threads,threads>>>(raw.p,rows.p,out.p,store->p,m,n);
            }
            ck(cudaGetLastError());
        } else {
            ck(cudaMemcpy(raw.p,raw_host,cells,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(rows.p,meta_host,m*12,cudaMemcpyHostToDevice));
            produce_noise();
            quant26<<<(cells/4+255)/256,256>>>(raw.p,rows.p,out.p,quant.p,m,n);ck(cudaGetLastError());
            store=std::make_shared<Buffer<uint8_t>>(cells);
            ck(cudaMemcpyAsync(store->p,quant.p,cells,cudaMemcpyDeviceToDevice));
        }
        quant_samples27<<<1,64>>>(store->p,qsample.p,cells);ck(cudaGetLastError());
        uint8_t local_check[64];
        uint8_t* check=reuse_f?early.host+EarlyAProducer::check_offset:local_check;
        if(reuse_f){
            // Same default stream as E, pack, the upload wait, quant and samples.
            // This event is not the scan fence. Never request the digest here.
            ck(cudaMemcpyAsync(check,qsample.p,64,cudaMemcpyDeviceToHost,nullptr));
            ck(cudaEventRecord(early.sampled,nullptr));
            q64.mark(5);
#ifdef _WIN32
            wake.wait(early.sampled,seq);
#else
            ck(cudaEventSynchronize(early.sampled));
#endif
            early.default_pending=false;
            q64.mark(6);
        }else ck(cudaMemcpy(check,qsample.p,64,cudaMemcpyDeviceToHost));
        if(cal)ck(cudaMemcpy(hq.data(),store->p,cells,cudaMemcpyDeviceToHost));
        if(fastA && cal)std::fprintf(stderr,"[ADA_A5_EARLY_Q] first_live_A=1 rows=1600 retained=1 direct_quant=1 legacy_B=1\n");
        if(m==1600){if(jobs.count(seq))throw std::runtime_error("duplicate A");jobs[seq].a=store;}
        else if(m==10240){current_b=store;}
        else throw std::runtime_error("unexpected operand size");
        // Check 64 cells against independent scalar exact noise and host FP8 rounding.
        for(int z=0;z<16;++z){
            size_t i=(size_t(z)*(cells/4-1)/15)*4,r=i/n;float av,bv;std::memcpy(&av,&meta_host[r*3],4);std::memcpy(&bv,&meta_host[r*3+1],4);
            float f[4];for(int j=0;j<4;++j){uint32_t u=dot(e_host+r*32,fb.data()+((i+j)%n)*32,32);float v;std::memcpy(&v,&u,4);f[j]=std::fma(bv,v,av*float(int8_t(raw_host[i+j])));}
            uint32_t cb;std::memcpy(&cb,&f[0],4);bool coin=((cb>>8)&127)<112;
            for(int j=0;j<4;++j){uint32_t u;std::memcpy(&u,&f[j],4);uint8_t q=encode_fp8_host26(u);uint32_t mt=meta_host[r*3+2];
                uint8_t want=(coin&&(q&127)<(mt&255))?uint8_t((q&128)|((mt>>8)<<3)|(q&7)|1):q;
                if(want!=check[z*4+j])throw std::runtime_error("GPU quant26 exact sample mismatch");}
        }
        if(narrow&&!first_compact_checked){
            // Both vectors are idle here: a fast A uses early.host and
            // calibration is forbidden inside L. A byte mismatch aborts
            // before 0xa7, ACK1, DONE, verify or credit on either lease.
            ck(cudaMemcpy(hr.data(),quant.p,cells,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(hq.data(),store->p,cells,cudaMemcpyDeviceToHost));
            if(std::memcmp(hr.data(),hq.data(),cells))
                throw std::runtime_error("next A rank32 full quantization mismatch");
            first_compact_checked=true;
            std::fprintf(stderr,"[ADA_L_RANK_GATE] seq=%u bytes=%zu live=1 exact=1\n",seq,cells);
        }
        if(cal){if(std::fwrite(hq.data(),1,cells,stdout)!=cells)throw std::runtime_error("quant calibration output failed");}else if(std::fputc(0xa7,stdout)==EOF)throw std::runtime_error("quant ack failed");if(std::fflush(stdout))throw std::runtime_error("quant flush failed");
        std::fprintf(stderr,"[QUANT26_GPU] device=%d rows=%u cols=%d cached_F=%d exact_cells=64 PASS\n",dev,m,n,int(cached));
        if(nested)std::fprintf(stderr,"[ADA_L_RANK_Q2_EXACT] seq=%u compact=%d full_ef=%d\n",seq,int(narrow),int(narrow));
        // Prior default-stream work is complete (D2H finished); 64
        // checks and the Q ack passed. Never publish the first oracle.
        if(retain_f)pending_f=seq;
        if(reuse_f)q64.mark(7);
    };
    while(std::fgets(cmd,sizeof(cmd),stdin)){
        std::string line(cmd);while(!line.empty()&&(line.back()=='\n'||line.back()=='\r'))line.pop_back();
        if(require_p0&&std::strcmp(cmd,"P 0\n")!=0)
            throw std::runtime_error("missing framed post-scan P0");
        // Once the host explicitly enters K, do not let a third Q or
        // a B refresh replace a nested owner. After DONE/P0 its only
        // transitions are F(same), then D(same) or K/C(same). Fresh
        // (not nested) A also allows exactly one ordinary Q for B.
        if(last_k2&&!require_p0){
            const std::string exact(cmd);
            if(jobs.empty()){
                if(exact!="STOP\n"&&exact!="P 0\n"&&
                   (exact!=line+"\n"||!exact_a(line,last_k2)))
                    throw std::runtime_error("expected fresh K2 A");
            }else{
                const unsigned seq=jobs.begin()->first;
                const auto& owner=jobs.begin()->second;
                const auto id=std::to_string(seq);
                if(jobs.size()!=1||!owner.a||!current_b||seq<=last_k2)
                    throw std::runtime_error("invalid K2 owner");
                if(!owner.b){
                    if(exact!="F "+id+"\n"&&
                       !(may_refresh_b&&exact=="Q 10240 "+id+" 0\n"))
                        throw std::runtime_error("expected K2 bind");
                }else if(owner.b!=current_b||(exact!="D "+id+"\n"&&exact!="K 1\n")){
                    throw std::runtime_error("expected K2 scan or release");
                }
            }
        }
        if(line=="STOP")return 0;
        if(line=="P 0"){
            const unsigned fields[]={1,payload_algorithm_version,1600,10240,4096,16,32,0x70000007u};
            // Only the required quote after a K DONE, and only once its
            // exact P 0 command has been read. Keep initial and J quotes.
            const bool post_k=require_p0&&last_k2!=0;
            if(post_k){
                if(pending_f&&(jobs.size()!=1||jobs.begin()->first!=pending_f||
                   !jobs.begin()->second.a||jobs.begin()->second.b||pending_f<=last_k2))
                    throw std::runtime_error("invalid compact F successor");
                static_assert(sizeof(fields)==32);
                unsigned char receipt[40];
                std::memcpy(receipt,"ADAPONL1",8);
                unsigned idx=8;
                for(unsigned value:fields)for(unsigned j=0;j<4;++j)
                    receipt[idx++]=static_cast<unsigned char>((value>>(8*j))&255);
                if(std::fwrite(receipt,1,sizeof(receipt),stdout)!=sizeof(receipt))
                    throw std::runtime_error("online K2 capability handshake write failed");
            }else{
                if(std::fwrite("ADAPONL1",1,8,stdout)!=8)throw std::runtime_error("online capability handshake write failed");
                for(unsigned value:fields)for(unsigned j=0;j<4;++j)
                    if(std::fputc((value>>(8*j))&255,stdout)==EOF)throw std::runtime_error("online capability handshake write failed");
            }
            if(std::fflush(stdout)||(post_k&&std::ferror(stdout)))
                throw std::runtime_error("online capability handshake flush failed");
            // After the original scan, digest, nested ACK1, DONE and
            // successful pinned P0 response. N has no pending owner.
            ready_f=post_k?pending_f:0;pending_f=0;
            quoted=true;require_p0=false;
            if(post_k)q64.p0(last_k2,ready_f);else q64.reset();
#ifdef _WIN32
            if(post_k)wake.p0(last_k2,ready_f);
#endif
            continue;
        }
        if(line.rfind("D ",0)==0){
            q64.reset();
            ready_f=pending_f=0;
            const auto seq=std::stoul(line.substr(2));
            if(jobs.erase(seq)!=1)throw std::runtime_error("stale resident sequence missing");
            if(last_k2)last_k2=unsigned(seq);
            if(std::fputc(0xa7,stdout)==EOF||std::fflush(stdout))throw std::runtime_error("D ack failed");
            continue;
        }
        if(line.rfind("F ",0)==0){
            unsigned seq=std::stoul(line.substr(2));auto& j=jobs.at(seq);
            if(!j.a||!current_b)throw std::runtime_error("job operands missing");
            j.b=current_b;
            may_refresh_b=false;
            if(std::fputc(0xa7,stdout)==EOF||std::fflush(stdout))throw std::runtime_error("F ack failed");
            continue;
        }
        // K2 phase A changes only the transport. No A pack, launch or
        // additional descriptor can be submitted in the nested Q window.
        const bool k2=line=="K 1";
        const bool direct_samples=k2||line=="J 1";
        if(direct_samples&&(!quoted||std::strcmp(cmd,k2?"K 1\n":"J 1\n")!=0))
            throw std::runtime_error("unnegotiated or malformed sample command");
        const bool window=line=="L 1"||direct_samples;
        if(window && (mode!=ADA_V79_BACKEND || jobs.size()!=1))
            throw std::runtime_error("window requires one admitted job");
        if(window||line.rfind("B ",0)==0){
            if(last_k2&&!k2)throw std::runtime_error("K2 transport changed");
            unsigned count=std::stoul(line.substr(2));if(!count||count>8)throw std::runtime_error("bad batch count");
            Batch28 batch;
            for(unsigned i=0;i<count;++i){
                if(!std::fgets(cmd,sizeof(cmd),stdin))throw std::runtime_error("truncated scan batch");
                if(k2){
                    const unsigned seq=jobs.begin()->first;
                    const auto& job=jobs.begin()->second;
                    if(!seq||seq<=last_k2||!current_b||!job.a||job.b!=current_b||
                       std::string(cmd)!="C "+std::to_string(seq)+" 157\n")
                        throw std::runtime_error("invalid K2 binding");
                    InlineScanK2 in{};
                    if(std::fread(in.bytes,1,sizeof(in.bytes),stdin)!=sizeof(in.bytes))
                        throw std::runtime_error("incomplete K2 descriptor");
                    batch.emplace_back(seq,in);
                    continue;
                }
                std::string arg(cmd);
                if(direct_samples&&(arg.empty()||arg.back()!='\n'||arg.find('\r')!=std::string::npos))
                    throw std::runtime_error("truncated or malformed J parent");
                while(!arg.empty()&&(arg.back()=='\n'||arg.back()=='\r'))arg.pop_back();
                auto sep=arg.find(' ');if(sep==std::string::npos)throw std::runtime_error("batch frame");
                if(direct_samples&&(arg.substr(0,sep)!=std::to_string(jobs.begin()->first)||
                    sep+1==arg.size()))throw std::runtime_error("wrong J parent");
                batch.emplace_back(std::stoul(arg.substr(0,sep)),arg.substr(sep+1));
            }
            if(std::printf("[GPU_BATCH28] device=%d independent_jobs=%u\n",dev,count)<0)
                throw std::runtime_error("batch receipt write failed");
            if(mode=="ADA_ONLINE18_ADMIT"){
                if(batch.size()!=1)throw std::runtime_error("V82 pure admission requires one group");
                const auto& item=batch[0];
                const auto& dir=std::get<std::string>(item.second);
                const int rc=production_scan21(dir,false,dir,dev,mode,&jobs.at(item.first));
                if(rc)return rc;
                mode=ADA_V79_BACKEND;
            }else{
                if(!window){
                    const int rc=queue_batch28(batch,jobs,dev,mode);
                    if(rc)return rc;
                }else{
                    unsigned parent=batch.at(0).first;
                    // F already bound this immutable B. No replacement of
                    // current_b is permitted until this L command retires.
                    if(jobs.at(parent).b!=current_b||!current_b)
                        throw std::runtime_error("L resident B changed");
                    early.ensure_pair();
                    auto accept_one=[&](){
                        using Clock=std::chrono::steady_clock;
                        const auto t0=Clock::now();
                        if(std::printf("[ADA_NEXT_A1] %u\n",parent)<0||std::fflush(stdout))
                            throw std::runtime_error("next A invitation");
                        char text[64];
                        if(!std::fgets(text,sizeof(text),stdin))
                            throw std::runtime_error("missing next A reply");
                        std::string incoming(text);
                        if(incoming.empty() || incoming.back()!='\n')
                            throw std::runtime_error("truncated next A reply");
                        incoming.pop_back();
                        unsigned nested=0;
                        const auto t1=Clock::now();
                        if(incoming!=std::string("N ")+std::to_string(parent)){
                            if(k2&&!exact_a(incoming,parent))
                                throw std::runtime_error("invalid K2 next A command");
                            quant_command(incoming,true,k2);
                            nested=jobs.rbegin()->first;
                            if(jobs.size()!=2 || jobs.at(parent).a==jobs.at(nested).a || jobs.at(nested).b)
                                throw std::runtime_error("nested A owner mismatch");
                        }
                        const auto t2=Clock::now();
                        const auto us=[](auto a,auto b){return std::chrono::duration<double,std::micro>(b-a).count();};
                        std::fprintf(stderr,"[ADA_L_COMM] seq=%u next=%u invite_us=%.3f next_q_us=%.3f\n",
                            parent,nested,us(t0,t1),us(t1,t2));
                        if(std::printf("[ADA_NEXT_ACK1] %u %u\n",parent,nested)<0||std::fflush(stdout))
                            throw std::runtime_error("next A receipt");
                    };
                    try{
                        const int rc=queue_batch28(batch,jobs,dev,mode,early.scan,accept_one,direct_samples);
                        if(rc)return rc;
                    }catch(...){
                        (void)cudaStreamSynchronize(early.scan);
                        (void)cudaStreamSynchronize(early.upload);
                        if(cudaStreamSynchronize(nullptr)==cudaSuccess)early.default_pending=false;
                        throw;
                    }
                }
            }
            for(auto& item:batch)if(jobs.erase(item.first)!=1)
                throw std::runtime_error("resident owner disappeared");
            if(k2){last_k2=batch.front().first;may_refresh_b=false;}
            if(std::printf("[ADA_DONE_V1] %s\n",mode.c_str())<0||std::fflush(stdout))
                throw std::runtime_error("completion receipt write failed");
            require_p0=direct_samples;
            continue;
        }
        if(last_k2)may_refresh_b=jobs.empty();
        quant_command(line,false,false);
    }
    if(last_k2&&!jobs.empty())throw std::runtime_error("unresolved K2 owner at EOF");
    if(require_p0)throw std::runtime_error("missing framed post-scan P0 at EOF");
    return 0;
}

extern "C" __declspec(dllexport) unsigned int pm_payload_abi_version(void){return 1u;}
extern "C" __declspec(dllexport) unsigned int pm_payload_algorithm_version(void){return payload_algorithm_version;}
extern "C" __declspec(dllexport) int pm_payload_run(int argc,char** argv){
 std::setvbuf(stdout,nullptr,_IONBF,0);std::setvbuf(stderr,nullptr,_IONBF,0);
 try{
    if(argc==3&&std::string(argv[1])=="--gpu-loop-online89")return gpu_loop26(std::stoi(argv[2]));
#ifdef ADA_V122_BUILD
    if(argc==3&&std::string(argv[1])=="--v122-bench")return v122_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v122-bench")return v122_run_bench(0);
#endif
#ifdef ADA_V121_BUILD
    if(argc==3&&std::string(argv[1])=="--v121-bench")return v121_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v121-bench")return v121_run_bench(0);
#endif
#ifdef ADA_V120_BUILD
    if(argc==3&&std::string(argv[1])=="--v120-bench")return v120_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v120-bench")return v120_run_bench(0);
#endif
#ifdef ADA_V119_BUILD
    if(argc==3&&std::string(argv[1])=="--v119-bench")return v119_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v119-bench")return v119_run_bench(0);
#elif defined(ADA_V118_BUILD)
    if(argc==3&&std::string(argv[1])=="--v118-bench")return v118_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v118-bench")return v118_run_bench(0);
#elif defined(ADA_V117_BUILD)
    if(argc==3&&std::string(argv[1])=="--v117-bench")return v117_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v117-bench")return v117_run_bench(0);
#elif defined(ADA_V116_BUILD)
    if(argc==3&&std::string(argv[1])=="--v116-bench")return v116_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v116-bench")return v116_run_bench(0);
#elif defined(ADA_V115_BUILD)
    if(argc==3&&std::string(argv[1])=="--v115-bench")return v115_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v115-bench")return v115_run_bench(0);
#elif defined(ADA_V114_BUILD)
    if(argc==3&&std::string(argv[1])=="--v114-bench")return v114_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v114-bench")return v114_run_bench(0);
#elif defined(ADA_V113_BUILD)
    if(argc==3&&std::string(argv[1])=="--v113-bench")return v113_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v113-bench")return v113_run_bench(0);
#elif defined(ADA_V112_BUILD)
    if(argc==3&&std::string(argv[1])=="--v112-bench")return v112_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v112-bench")return v112_run_bench(0);
#elif defined(ADA_V111_BUILD)
    if(argc==3&&std::string(argv[1])=="--v111-bench")return v111_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v111-bench")return v111_run_bench(0);
#elif defined(ADA_V110_BUILD)
    if(argc==3&&std::string(argv[1])=="--v110-bench")return v110_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v110-bench")return v110_run_bench(0);
#elif defined(ADA_V109_BUILD)
    if(argc==3&&std::string(argv[1])=="--v109-bench")return v109_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v109-bench")return v109_run_bench(0);
#elif defined(ADA_V108_BUILD)
    if(argc==3&&std::string(argv[1])=="--v108-bench")return v108_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v108-bench")return v108_run_bench(0);
#elif defined(ADA_V107_BUILD)
    if(argc==3&&std::string(argv[1])=="--v107-bench")return v107_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v107-bench")return v107_run_bench(0);
#elif defined(ADA_V106_BUILD)
    if(argc==3&&std::string(argv[1])=="--v106-bench")return v106_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v106-bench")return v106_run_bench(0);
#elif defined(ADA_V105_BUILD)
    if(argc==3&&std::string(argv[1])=="--v105-bench")return v105_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v105-bench")return v105_run_bench(0);
#elif defined(ADA_V104_BUILD)
    if(argc==3&&std::string(argv[1])=="--v104-bench")return v104_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v104-bench")return v104_run_bench(0);
#elif defined(ADA_V103_BUILD)
    if(argc==3&&std::string(argv[1])=="--v103-bench")return v103_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v103-bench")return v103_run_bench(0);
#elif defined(ADA_V102_BUILD)
    if(argc==3&&std::string(argv[1])=="--v102-bench")return v102_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v102-bench")return v102_run_bench(0);
#elif defined(ADA_V101_BUILD)
    if(argc==3&&std::string(argv[1])=="--v101-bench")return v101_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v101-bench")return v101_run_bench(0);
#elif defined(ADA_V100_BUILD)
    if(argc==3&&std::string(argv[1])=="--v100-bench")return v100_run_bench(std::stoi(argv[2]));
    if(argc==2&&std::string(argv[1])=="--v100-bench")return v100_run_bench(0);
#endif
    if(argc==2&&std::string(argv[1])=="--list-gpus"){
        int dc=0;ck(cudaGetDeviceCount(&dc));
        for(int i=0;i<dc;++i){cudaDeviceProp d{};ck(cudaGetDeviceProperties(&d,i));
            if(d.major==8&&d.minor==9)std::printf("GPU23 ordinal=%d name=%s sm=%d%d\n",i,d.name,d.major,d.minor);}
        return 0;
    }
    throw std::runtime_error("V82 pure supports only --list-gpus and --gpu-loop-online89");
 }catch(const std::exception& e){std::fprintf(stderr,"[ERROR] %s\n",e.what());return 1;}
}
