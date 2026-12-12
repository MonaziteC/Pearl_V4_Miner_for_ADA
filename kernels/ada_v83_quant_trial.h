// SPDX-License-Identifier: ISC
#pragma once
#include <cstdint>
namespace v83q {
constexpr unsigned warm_receipts=192;
constexpr unsigned groups_per_phase=33; // 32 settle-to-settle intervals.
constexpr unsigned total=4*groups_per_phase;
enum class Choice : unsigned { fallback, check, control, fused };
struct Receipt {
    bool measured=false, complete=false, invalid=false;
    unsigned phase=0,index=0;
    Choice arm=Choice::fallback;
};
struct Trial {
    unsigned previous=0, warm=0, n=0, pending_seq=0;
    Choice pending=Choice::fallback;
    bool attempted=false, eligible=false, done=false;
    Choice choose(unsigned seq) {
        if(done||!seq)return Choice::fallback;
        if(pending!=Choice::fallback){cancel();return Choice::fallback;}
        if(previous==0||uint64_t(previous)+1!=seq) {
            if(eligible){cancel();return Choice::fallback;}
            warm=0;return Choice::fallback;
        }
        Choice ans=Choice::fallback;
        if(eligible){
            const unsigned phase=n/groups_per_phase;
            ans=(phase==1||phase==2)?Choice::fused:Choice::control;
        }else if(!attempted&&warm>=warm_receipts){attempted=true;ans=Choice::check;}
        if(ans!=Choice::fallback){pending=ans;pending_seq=seq;}
        return ans;
    }
    void decision(bool ok){
        if(pending!=Choice::check){cancel();return;}
        eligible=ok;
        if(!ok)done=true;
    }
    bool cancel(){
        const bool invalid=eligible||pending!=Choice::fallback;
        if(invalid||attempted)done=true;
        eligible=false;pending=Choice::fallback;pending_seq=0;previous=0;warm=0;
        return invalid;
    }
    Receipt complete(unsigned seq,bool unchanged) {
        const bool linked=previous!=0&&uint64_t(previous)+1==seq&&unchanged;
        if(pending!=Choice::fallback&&(pending_seq!=seq||!linked)){
            const bool invalid=cancel();return {false,false,invalid};
        }
        previous=seq;
        if(linked){if(warm<warm_receipts)++warm;}
        else warm=1;
        Receipt r{};
        if(pending==Choice::control||pending==Choice::fused){
            r={true,false,false,n/groups_per_phase,n%groups_per_phase,pending};
            if(++n==total){done=true;r.complete=true;eligible=false;}
        }
        pending=Choice::fallback;pending_seq=0;
        return r;
    }
};
}
