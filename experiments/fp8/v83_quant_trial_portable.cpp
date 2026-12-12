// SPDX-License-Identifier: ISC
#include "../../kernels/ada_v83_quant_trial.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>
using namespace v83q;
static Trial ready(){
    Trial t;
    for(unsigned i=1;i<=warm_receipts;++i){assert(t.choose(i)==Choice::fallback);assert(!t.complete(i,i>1).measured);}
    return t;
}
int main() {
    auto t=ready();unsigned seq=warm_receipts+1;
    assert(t.choose(seq)==Choice::check);t.decision(true);
    assert(!t.complete(seq++,true).measured);
    for(unsigned k=0;k<total;++k,++seq){
        const unsigned p=k/groups_per_phase,i=k%groups_per_phase;
        const auto arm=p==1||p==2?Choice::fused:Choice::control;
        assert(t.choose(seq)==arm);
        auto r=t.complete(seq,true);
        assert(r.measured&&r.phase==p&&r.index==i&&r.arm==arm&&r.complete==(k+1==total)&&!r.invalid);
    }
    assert(t.done&&t.choose(seq)==Choice::fallback);
    t=ready();seq=warm_receipts+1;assert(t.choose(seq)==Choice::check);
    t.decision(false);assert(!t.complete(seq++,true).measured&&t.choose(seq)==Choice::fallback);
    for(unsigned k=0;k<total;++k)for(bool change:{false,true}){
        t=ready();seq=warm_receipts+1;
        assert(t.choose(seq)==Choice::check);t.decision(true);t.complete(seq++,true);
        for(unsigned j=0;j<k;++j,++seq){t.choose(seq);assert(t.complete(seq,true).measured);}
        t.choose(seq);
        if(change)assert(t.complete(seq,false).invalid);else assert(t.cancel());
        assert(t.done&&t.choose(++seq)==Choice::fallback);
    }
    t=ready();seq=warm_receipts+1;assert(t.choose(seq)==Choice::check);
    t.decision(true);t.complete(seq++,true);
    assert(t.choose(seq+1)==Choice::fallback&&t.done);
    std::puts("V83_QUANT_TRIAL window=132 control=66 fused=66 aborts=264 fallback=V82 PASS");
}
