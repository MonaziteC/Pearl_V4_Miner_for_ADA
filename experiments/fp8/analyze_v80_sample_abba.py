#!/usr/bin/env python3
"""Adjudicate one V67 log without returning private job identifiers/targets."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import argparse
import math
import re

MACS = 1600*10240*4096
PHASES = ("S1","A1","A2","S2")
N = 16
THERMAL_DRIFT_LIMIT = 0.03

def fields(row):
    out = {}
    for k,v in re.findall(r"([a-zA-Z0-9_]+)=([^\s]+)",row):
        if k in out:
            return {}
        out[k]=v
    return out

def fail(why):
    raise ValueError(why)

def pos(x, name):
    try:
        f=float(x)
    except (TypeError,ValueError):
        fail(name)
    if not math.isfinite(f) or f<=0:
        fail(name)
    return f

def unique(m,key,why):
    rows=m.get(key,[])
    if len(rows)!=1:
        fail(why)
    return rows[0]

def compare(start,records,ends,invalid,host,host_arms,jobs,timeline,stale,dma,backends):
    a_line,begin=start
    attempt=int(begin["attempt"])
    initial_seq=int(begin["seq"])
    if int(begin["phase_groups"])!=N or int(begin["warm_groups"])!=4 or int(begin["startup_sync_groups"])<160:
        fail("unexpected_window_geometry")
    end_line,end=unique(ends,attempt,"missing_or_duplicate_local_end")
    if (end_line<=a_line or end.get("local_complete")!="1" or end.get("kept_mode")!="sync"
        or any(a_line<x<end_line for x in invalid.get(attempt,[]))):
        fail("discarded_or_unsafely_retained")
    selected=begin["backend"]
    if selected!= "SCAN32_4x2_V75_A_NATIVE_ONCE" and not selected.startswith("SCAN32_4x2_V80_"):
        fail("unexpected_backend")
    entries=records.get(attempt,[])
    if len(entries)!=4*N:
        fail("missing_or_duplicate_dll_rows")
    if not entries or not a_line<entries[0][0]<=entries[-1][0]<end_line:
        fail("unordered_dll_rows")
    firstseq=initial_seq+4
    if int(end["seq"])!=firstseq+4*N-1:
        fail("wrong_local_end_sequence")
    # The host policy must have completed before the first timed DLL row.
    # Check latest transition, not only an old completion before a retry.
    before=[q for q in host_arms+host if q[0]<entries[0][0]]
    if not before:
        fail("host_abba_selection_missing")
    _,state,decision=max(before)
    if state!="selected" or decision not in ("ahead","control"):
        fail("host_abba_not_yet_fixed")
    expected_ahead="1" if decision=="ahead" else "0"
    bp=[(i,f) for i,f in backends if i<entries[0][0]]
    if not bp or bp[-1][1]["name"]!=selected:
        fail("actual_backend_receipt_missing_or_changed")
    seen_epochs=set()
    phases=[[] for _ in PHASES]
    last_settle=0
    last_timeline_line=0
    for j,(line,row) in enumerate(entries):
        phase,index=divmod(j,N)
        seq=firstseq+j
        async_flag="1" if phase in (1,2) else "0"
        if (row.get("backend")!=selected or int(row["seq"])!=seq or int(row["phase"])!=phase
            or int(row["index"])!=index or int(row["phase_groups"])!=N):
            fail("nonconsecutive_or_mixed_backend")
        if row.get("async")!=async_flag or row.get("engine_ok")!="1":
            fail("unexpected_fallback_or_engine_fault")
        qline,dm=unique(dma,seq,"missing_or_duplicate_copy_event_record")
        if qline>line or dm.get("async")!=async_flag or dm.get("sample_bytes")!="393216":
            fail("copy_arm_changed")
        tline,t=unique(timeline,seq,"missing_or_duplicate_host_settlement")
        if seq in stale or t.get("credited")!="1":
            fail("stale_or_uncredited")
        if tline<=line or tline<=last_timeline_line or t.get("timebase")!="host_session":
            fail("host_timebase_order_missing")
        last_timeline_line=tline
        if t.get("ahead")!=expected_ahead:
            fail("host_policy_changed_or_missing")
        epoch=int(t["epoch"])
        jline,job=unique(jobs,epoch,"missing_or_ambiguous_pool_job")
        if jline>=tline or not re.fullmatch("[0-9A-Fa-f]{32}",job.get("match_id","")):
            fail("unverified_job_fingerprint")
        if not re.fullmatch("[0-9A-Fa-f]{8}",job.get("share_nbits","")) or job.get("cert")!="4":
            fail("unverified_target")
        seen_epochs.add((epoch,job["match_id"],job["share_nbits"]))
        settle=int(t["settle_done_us"]);scan_start=int(t["scan_begin_us"]);gpu_done=int(t["gpu_done_us"])
        if not last_settle<settle or not 0<scan_start<gpu_done<=settle:
            fail("nonmonotonic_or_incomplete_host_timing")
        last_settle=settle
        event_scan=pos(row["scan_ms"],"invalid_cuda_event_time")
        event_ms=pos(row["gpu_ms"],"invalid_cuda_event_time")
        if event_scan>event_ms:
            fail("invalid_cuda_event_range")
        phases[phase].append((seq,settle,event_scan,event_ms,(gpu_done-scan_start)/1000.0))
    if len(seen_epochs)!=1:
        fail("pool_epoch_job_or_target_changed")
    if any(entries[0][0]<=line<=last_timeline_line for line,_,_ in host_arms+host):
        fail("host_abba_overlapped_test")
    if any(entries[0][0]<=line<=last_timeline_line and f["name"]!=selected for line,f in backends):
        fail("backend_changed_during_settlement")
    # Remove the leading two settlements (the V67 pipeline has two leases)
    # and one trailing settlement from every phase's timing. Still require
    # every original row, credit and target to pass, including the trims.
    kept=[q[2:-1] for q in phases]
    scan=[median(x[2] for x in q) for q in kept]
    gpu=[median(x[3] for x in q) for q in kept]
    drift=abs(scan[0]-scan[3])/min(scan[0],scan[3])
    if drift>THERMAL_DRIFT_LIMIT:
        fail("bracket_scan_drift_gt_3pct_thermal_proxy")
    # The first credit of each phase is a left boundary, not an extra
    # completed interval. No cross-arm edge, startup or partial tail.
    span=[q[-1][1]-q[0][1] for q in kept]
    if any(x<=0 for x in span):
        fail("incomplete_settlement_span")
    interval_count=N-4
    tmac=[MACS*interval_count/(x*1.0e6) for x in span]
    owner=[median(x[4] for x in q) for q in kept]
    both_gpu=(scan[1]<=scan[0] and scan[2]<=scan[3] and gpu[1]<=gpu[0] and gpu[2]<=gpu[3])
    both_end=(span[1]<span[0] and span[2]<span[3])
    gain=((span[0]+span[3])/(span[1]+span[2])-1)*100.0
    return {"attempt":attempt,"backend":selected,"ahead":expected_ahead,"phase_groups":N,
        "intervals_per_phase":interval_count,
        "phase_seq":[(q[0][0],q[-1][0]) for q in phases],
        "matched_interior":[(q[0][0],q[-1][0]) for q in kept],
        "settled_tmac":tmac,"scan_median_ms":scan,"gpu_event_median_ms":gpu,"owner_median_ms":owner,"settlement_gain_pct":gain,
        "settlement_both_win":both_end,"cuda_scan_both_no_regress":both_gpu,
        "both_plus5":both_end and both_gpu and gain>5.0,"sync_scan_drift_pct":drift*100.0}

def analyze(lines):
    start=defaultdict(list);end=defaultdict(list);records=defaultdict(list);invalid=defaultdict(list)
    timeline=defaultdict(list);jobs=defaultdict(list);dma=defaultdict(list);stale=set();backends=[]
    host=[];host_arms=[];rows_per_seq=Counter()
    for line,text in enumerate(lines,1):
        match=re.search(r"\[(ADA_(?:SAMPLE_.*?|PIPELINE_TIMELINE|JOB|STALE|BACKEND|HOST_ABBA(?:_START|_ARM)?))\]\s+([^\r\n]*)",text)
        if not match:continue
        lab,f=match[1],fields(match[2])
        try:
            if lab=="ADA_SAMPLE_ABBA_BEGIN":start[int(f["attempt"])].append((line,f))
            if lab=="ADA_SAMPLE_ABBA_END":end[int(f["attempt"])].append((line,f))
            if lab=="ADA_SAMPLE_ABBA_INVALID":invalid[int(f["attempt"])].append(line)
            if lab=="ADA_SAMPLE_ABBA_ROW":
                records[int(f["attempt"])].append((line,f));rows_per_seq[int(f["seq"])]+=1
            if lab=="ADA_SAMPLE_D2H":dma[int(f["seq"])].append((line,f))
            if lab=="ADA_PIPELINE_TIMELINE":timeline[int(f["seq"])].append((line,f))
            if lab=="ADA_JOB":jobs[int(f["epoch"])].append((line,f))
            if lab=="ADA_STALE":stale.add(int(f["seq"]))
            if lab=="ADA_BACKEND":backends.append((line,f))
            if lab=="ADA_HOST_ABBA":host.append((line,"selected",f.get("selected","")))
            if lab in ("ADA_HOST_ABBA_START","ADA_HOST_ABBA_ARM"):host_arms.append((line,"pending",""))
        except (KeyError,ValueError):
            # Malformed relevant telemetry never qualifies by omission.
            return [],[("log","malformed_record")]
    ok=[];bad=[]
    for a,st in sorted(start.items()):
        try:
            if len(st)!=1:fail("ambiguous_attempt_restarted")
            if any(rows_per_seq[int(r["seq"])]!=1 for _,r in records.get(a,[])):fail("duplicate_measured_sequence")
            ok.append(compare(st[0],records,end,invalid,host,host_arms,jobs,timeline,stale,dma,backends))
        except (KeyError,TypeError,ValueError) as e:
            bad.append((a,str(e)))
    return ok,bad

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",type=Path)
    opts=p.parse_args()
    ok,bad=analyze(opts.log.read_text(encoding="utf-8-sig",errors="strict").splitlines())
    for attempt,reason in bad:
        print(f"V80_SAMPLE_ABBA attempt={attempt} comparable=0 reason={reason} retained=sync")
    if not ok:
        print("V80_SAMPLE_ABBA comparable=0 keep=sync no_matched_valid_settlement_claim=1")
        return 2
    for q in ok:
        print(f"V80_SAMPLE_ABBA attempt={q['attempt']} comparable=1 backend={q['backend']} "
              f"ahead={q['ahead']} per_phase_intervals={q['intervals_per_phase']} "
              f"sync_scan_drift_pct={q['sync_scan_drift_pct']:.3f} thermal_source=sync_scan_proxy physical_temperature=NOT_VALIDATED "
              f"native_scan_and_full_gpu_no_regress_both={int(q['cuda_scan_both_no_regress'])} "
              f"settlement_gain_pct={q['settlement_gain_pct']:.6f} settlement_both_win={int(q['settlement_both_win'])} "
              f"d2h_settlement_over5_pct={int(q['both_plus5'])} runtime_kept=sync gpu_prep_gate_unchanged=1")
        for i,name in enumerate(PHASES):
            lo,hi=q["phase_seq"][i]
            kept_lo,kept_hi=q["matched_interior"][i]
            print(f"V80_SAMPLE_PHASE arm={name} seq={lo}:{hi} settle_boundary_seq={kept_lo}:{kept_hi} "
                  f"settled_TMAC_s={q['settled_tmac'][i]:.6f} cuda_scan_median_ms={q['scan_median_ms'][i]:.6f} "
                  f"cuda_full_median_ms={q['gpu_event_median_ms'][i]:.6f} gpu_owner_median_ms={q['owner_median_ms'][i]:.6f}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
