// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>

// Local identity and sequencing fences only. The DLL has no Stratum epoch or
// credited-settlement input; the log checker must enforce those independently.
namespace v80_readback {
// Known V67 startup test is four groups of (6 warm + 32 measured).
// The log parser still requires its actual completion before this trial.
constexpr unsigned startup_sync_groups=160,phase_groups=16,warm_groups=4,max_attempts=3;
struct SlotChoice {
    bool measured=false,async=false,invalidated=false,began=false;
    unsigned attempt=0,discarded=0,phase=0,index=0;
};
struct Window {
    bool active=false,done=false,have_seq=false;
    unsigned attempt=0,warm=0,groups=0,startup=0;
    uint32_t last_seq=0;
    SlotChoice reserve(uint32_t seq,bool same_local_job,bool eligible) {
        SlotChoice result{};
        if(done)return result;
        if(startup<startup_sync_groups){++startup;return result;}
        const bool continuous=have_seq&&last_seq!=UINT32_MAX&&seq==last_seq+1u;
        if(active&&(!same_local_job||!eligible||!continuous)){
            result.invalidated=true;result.discarded=attempt;
            active=false;warm=groups=0;
            if(attempt>=max_attempts)done=true;
        }
        have_seq=true;last_seq=seq;
        if(done||!eligible)return result;
        if(!active){
            if(attempt>=max_attempts){done=true;return result;}
            ++attempt;active=true;warm=groups=0;result.began=true;
        }
        result.attempt=attempt;
        if(warm<warm_groups){++warm;return result;}
        result.phase=groups/phase_groups;
        result.index=groups%phase_groups;
        result.measured=true;
        result.async=result.phase==1u||result.phase==2u;
        return result;
    }
    bool complete(const SlotChoice& s) {
        if(!active||done||!s.measured||s.attempt!=attempt||s.phase!=groups/phase_groups||s.index!=groups%phase_groups)
            return false;
        if(++groups==4u*phase_groups){done=true;active=false;return true;}
        return false;
    }
    void skip_non_single(){
        if(active){
            active=false;warm=groups=0;
            if(attempt>=max_attempts)done=true;
        }
        have_seq=false;
    }
};
}
