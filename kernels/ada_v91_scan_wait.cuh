#pragma once

// Private wait-only A/B. Both builds use the original queue and score exactly
// the same receipts. An undefined flag leaves the original code path intact.
#include <chrono>
#include <cstdint>
#include <cstdio>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static_assert(ADA_V91_SCAN_WAIT == 0 || ADA_V91_SCAN_WAIT == 1,
              "V91 wait experiment must be 0 (spin) or 1 (blocking)");

namespace ada_v91_wait {
struct ThreadClock {
    std::uint64_t user{}, kernel{};
    bool valid=false;
};
inline ThreadClock thread_clock() noexcept {
#if defined(_WIN32)
    FILETIME created{},exited{},kernel{},user{};
    if(!GetThreadTimes(GetCurrentThread(),&created,&exited,&kernel,&user))return {};
    const auto ticks=[](FILETIME t){
        return (std::uint64_t(t.dwHighDateTime)<<32)|t.dwLowDateTime;
    };
    return {ticks(user),ticks(kernel),true};
#else
    return {};
#endif
}

inline bool eligible(int major,int minor,std::size_t batches,bool selected_v82) noexcept {
    return major==8&&minor==9&&batches==1&&selected_v82;
}

struct Stats {
    unsigned first{},last{},count{},valid{};
    std::uint64_t wall_us{},user_100ns{},kernel_100ns{};
    bool push(unsigned seq,std::uint64_t us,ThreadClock before,ThreadClock after) noexcept {
        // Guard this stream's continuity only; host logs must separately prove
        // the same epoch/target and a credited settled interval.
        if(count&&(last==UINT32_MAX||seq!=last+1))*this={};
        if(!count)first=seq;
        last=seq;
        ++count;
        wall_us+=us;
        if(before.valid&&after.valid&&after.user>=before.user&&after.kernel>=before.kernel) {
            ++valid;
            user_100ns+=after.user-before.user;
            kernel_100ns+=after.kernel-before.kernel;
        }
        return count==64;
    }
};

class QueueTimer final {
    const bool measure;
public:
    cudaEvent_t a{},b{};
    explicit QueueTimer(bool enabled):measure(enabled) {
        ck(cudaEventCreate(&a));
        const cudaError_t rc=measure&&ADA_V91_SCAN_WAIT
            ?cudaEventCreateWithFlags(&b,cudaEventBlockingSync)
            :cudaEventCreate(&b);
        if(rc!=cudaSuccess){
            (void)cudaEventDestroy(a);
            ck(rc);
        }
    }
    QueueTimer(const QueueTimer&)=delete;
    QueueTimer& operator=(const QueueTimer&)=delete;
    ~QueueTimer(){(void)cudaEventDestroy(a);(void)cudaEventDestroy(b);}
    void synchronize(unsigned seq) const {
        if(!measure){ck(cudaEventSynchronize(b));return;}
        const auto cpu_begin=thread_clock();
        const auto begin=std::chrono::steady_clock::now();
        ck(cudaEventSynchronize(b));
        const auto end=std::chrono::steady_clock::now();
        const auto cpu_end=thread_clock();
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(end-begin).count();
        static thread_local Stats stats;
        if(stats.push(seq,static_cast<std::uint64_t>(us),cpu_begin,cpu_end)){
            std::fprintf(stderr,"[ADA_V91_SCAN_WAIT] arm=%s first_seq=%u last_seq=%u count=%u cpu_valid=%u wall_us=%llu engine_wait_thread_user_100ns=%llu engine_wait_thread_kernel_100ns=%llu\n",
                ADA_V91_SCAN_WAIT?"block":"spin",stats.first,stats.last,stats.count,stats.valid,
                static_cast<unsigned long long>(stats.wall_us),static_cast<unsigned long long>(stats.user_100ns),
                static_cast<unsigned long long>(stats.kernel_100ns));
            stats={};
        }
    }
};
} // namespace ada_v91_wait
