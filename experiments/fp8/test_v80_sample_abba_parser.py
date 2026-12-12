#!/usr/bin/env python3
"""Model-only negative cases for V67 log correlation, not rate evidence."""
from analyze_v80_sample_abba import analyze

MODE="SCAN32_4x2_V75_A_NATIVE_ONCE"
JOB="0123456789abcdef0123456789abcdef"
TARGET="1b00ffff"
def small():
    yield f"[ADA_JOB] epoch=2 cert=4 share_nbits={TARGET} match_id={JOB} reason=notify"
    yield f"[ADA_BACKEND] revision=80 name={MODE}"
    yield "[ADA_HOST_ABBA_START] attempt=1"
    yield "[ADA_HOST_ABBA] comparable=1 selected=control"
    yield f"[ADA_SAMPLE_ABBA_BEGIN] attempt=1 seq=200 backend={MODE} startup_sync_groups=160 warm_groups=4 phase_groups=16 host_epoch_check_required=1"
    settle=1_000_000
    for i in range(64):
        phase,idx=divmod(i,16);seq=204+i
        a=int(phase in (1,2))
        settle+=27_000 if a else 30_000
        yield f"[ADA_SAMPLE_D2H] seq={seq} async={a} sample_bytes=393216"
        yield f"[ADA_SAMPLE_ABBA_ROW] attempt=1 phase={phase} index={idx} seq={seq} backend={MODE} async={a} phase_groups=16 scan_ms={19.0 if a else 20.0} gpu_ms=22.0 engine_ok=1"
        if i==63:
            yield f"[ADA_SAMPLE_ABBA_END] attempt=1 seq={seq} local_complete=1 kept_mode=sync host_epoch_and_credit_pending=1"
        yield f"[ADA_PIPELINE_TIMELINE] epoch=2 seq={seq} scan_begin_us={settle-30000} gpu_done_us={settle-7500} settle_done_us={settle} credited=1 timebase=host_session ahead=0"

def check_bad(log,pattern):
    ok,bad=analyze(log)
    assert not ok and any(pattern in rs for _,rs in bad),(pattern,ok,bad)

def replace_row(log,tag,seq,a,b):
    key=f"seq={seq} "
    return [r.replace(a,b) if tag in r and key in r else r for r in log]

if __name__=="__main__":
    base=list(small())
    ok,bad=analyze(base)
    assert not bad and len(ok)==1 and ok[0]["phase_seq"]==[(204,219),(220,235),(236,251),(252,267)]
    assert ok[0]["intervals_per_phase"]==12 and ok[0]["both_plus5"]
    assert ok[0]["matched_interior"]==[(206,218),(222,234),(238,250),(254,266)]
    assert abs(ok[0]["settlement_gain_pct"]-11.111111)<0.00001
    check_bad([r for r in base if "[ADA_SAMPLE_ABBA_END]" not in r],"local_end")
    check_bad([r for r in base if not ("seq=221 " in r and "[ADA_PIPELINE" in r)],"host_settlement")
    sample=next(r for r in base if "seq=225 " in r and "[ADA_SAMPLE_ABBA_ROW]" in r)
    check_bad(base+[sample],"duplicate_measured")
    check_bad(replace_row(base,"[ADA_SAMPLE_D2H]",235,"async=1","async=0"),"copy_arm")
    check_bad(replace_row(base,"[ADA_PIPELINE",228,"credited=1","credited=0"),"stale_or_uncredited")
    check_bad(replace_row(base,"[ADA_PIPELINE",238,"ahead=0","ahead=1"),"host_policy")
    check_bad(replace_row(base,"[ADA_SAMPLE_ABBA_ROW]",228,MODE,"BAD"),"mixed_backend")
    change=list(base)
    pos=next(i for i,r in enumerate(change) if "seq=248 " in r and "[ADA_PIPELINE" in r)
    change[pos]=change[pos].replace("epoch=2","epoch=3")
    change.insert(pos,f"[ADA_JOB] epoch=3 cert=4 share_nbits={TARGET} match_id={JOB} reason=notify")
    check_bad(change,"epoch_job_or_target")
    late=[r for r in base if "[ADA_HOST_ABBA]" not in r]+["[ADA_HOST_ABBA] comparable=1 selected=control"]
    check_bad(late,"host_abba_not_yet_fixed")
    act=list(base);act.insert(pos,"[ADA_HOST_ABBA_ARM] stage=2 next=ahead previous_completed=1")
    check_bad(act,"host_abba_overlapped")
    drift=list(base)
    for seq in range(252,268):drift=replace_row(drift,"[ADA_SAMPLE_ABBA_ROW]",seq,"scan_ms=20.0","scan_ms=21.0")
    check_bad(drift,"thermal_proxy")
    print("V80_SAMPLE_LOG_CORRELATION ordered_equal_seq=64 intervals_per_arm=12 rejects=11 MODEL_ONLY PASS")
