// SPDX-License-Identifier: ISC
#include <cassert>
#include <cstdio>
#include "../../kernels/ada_v80_sample_abba.h"

int main(){
    using namespace v80_readback;
    Window p;
    uint32_t seq=2;
    for(unsigned i=0;i<startup_sync_groups;++i){
        auto c=p.reserve(seq++,true,true);
        assert(!c.measured&&!c.began&&!c.async);
    }
    for(unsigned i=0;i<warm_groups;++i){
        auto c=p.reserve(seq++,i!=0,true);
        assert(!c.measured&&!c.async&&c.began==(i==0));
    }
    unsigned sync=0,async=0;
    for(unsigned i=0;i<4*phase_groups;++i){
        auto c=p.reserve(seq++,true,true);
        const unsigned phase=i/phase_groups;
        assert(c.measured&&c.attempt==1&&c.phase==phase&&c.index==i%phase_groups);
        assert(c.async==(phase==1||phase==2));
        sync+=!c.async;async+=c.async;
        const bool end=p.complete(c);
        assert(end==(i+1==4*phase_groups));
    }
    assert(sync==32&&async==32&&p.done);
    for(unsigned i=0;i<128;++i)assert(!p.reserve(seq++,false,true).async);
    Window q;
    q.startup=startup_sync_groups;
    auto first=q.reserve(10,true,true);
    assert(first.began&&first.attempt==1);
    auto skipped=q.reserve(12,true,true);
    assert(skipped.invalidated&&skipped.discarded==1&&skipped.attempt==2&&!skipped.async);
    auto changed=q.reserve(13,false,true);
    assert(changed.invalidated&&changed.discarded==2&&changed.attempt==3&&!changed.async);
    q.skip_non_single();
    assert(!q.reserve(14,true,true).measured&&q.done);
    Window r;
    r.startup=startup_sync_groups;
    assert(!r.reserve(15,true,false).began&&!r.active);
    assert(r.reserve(16,true,true).began&&r.active);
    assert(r.reserve(17,true,false).invalidated&&!r.active);
    std::printf("V80_AUTO_SAMPLE_CONTROL startup_sync=%u equal_sa_as=%u completion_sync=1 seq_gap_discard=1 new_job_discard=1 bounded_attempts=%u MODEL_ONLY PASS\n",
        startup_sync_groups,phase_groups,max_attempts);
}
