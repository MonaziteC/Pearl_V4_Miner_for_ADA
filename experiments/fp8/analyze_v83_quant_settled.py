#!/usr/bin/env python3
"""Strict same-epoch settlement from unchanged V67 log + V83 DLL markers.
No output field contains work IDs, targets, configuration, or raw lines.
"""
import argparse
import math
import re
import statistics
from pathlib import Path

PER_PHASE = 33
WORK = 67_108_864_000
REQUIRED_RATE = 2.50
TOK = re.compile(r'\b(\w+)=([^\s]+)')
WANTED = ('ADA_V83_Q_ABBA', 'ADA_V83_Q_WINDOW', 'ADA_V83_Q_WINDOW_END',
          'ADA_V83_Q_WINDOW_INVALID', 'ADA_PIPELINE_TIMELINE', 'ADA_PIPELINE_GROUP',
          'ADA_GROUP', 'ADA_HOST_ABBA', 'ADA_V82_ABBA')

def record(lines):
    out = {k: [] for k in WANTED}
    for pos, line in enumerate(lines, 1):
        for k in WANTED:
            tag = f'[{k}]'
            if tag in line:
                out[k].append((pos, dict(TOK.findall(line.split(tag, 1)[1]))))
                break
    return out

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def val(a, key):
    v = a.get(key, '')
    require(v.isdigit(), 'missing_or_invalid_integer_' + key)
    return int(v)

def div(n, d):
    require(d > 0, 'nonpositive_duration')
    return n/d

def phase_p95(values):
    return sorted(values)[math.ceil(len(values)*.95)-1]

def join(kind, entries, lo, hi):
    out = {}
    for _, d in entries:
        s = val(d, 'seq')
        if lo <= s <= hi:
            require(s not in out, 'duplicate_' + kind)
            out[s] = d
    require(set(out) == set(range(lo, hi+1)), 'incomplete_' + kind)
    return out

def summarize(lines):
    d = record(lines)
    q = d['ADA_V83_Q_ABBA']
    require(len(q) == 1, 'quant_gate_missing_or_multiple')
    q_pos, qg = q[0]
    require(qg.get('exact') == '1' and val(qg, 'bytes') == 6_553_600
            and qg.get('eligible') == '1' and qg.get('include_old_d2d') == '1',
            'quant_gate_not_passed')
    try:
        g = [float(qg[k]) for k in ('A1','B1','B2','A2','saved_ms')]
    except (KeyError, ValueError) as exc:
        raise ValueError('invalid_quant_ABBA_fields') from exc
    require(all(math.isfinite(x) and x > 0 for x in g) and g[0]>g[1] and g[3]>g[2]
            and g[4]>=.100 and abs(g[4]-(g[0]+g[3]-g[1]-g[2])/2)<.0001, 'invalid_quant_ABBA')
    w = d['ADA_V83_Q_WINDOW']; ends = d['ADA_V83_Q_WINDOW_END']
    require(len(w)==4*PER_PHASE and len(ends)==1 and not d['ADA_V83_Q_WINDOW_INVALID'], 'window_incomplete_or_invalid')
    epos, end = ends[0]; tpos, start = w[0]
    lo=val(start,'seq');hi=val(end,'seq')
    require(q_pos<tpos and val(qg,'seq')+1==lo and lo>0 and hi==lo+len(w)-1
            and val(end,'groups')==len(w) and end.get('selected')=='V82'
            and end.get('settled_receipt')=='external' and w[-1][0]<epos,'window_sequence_bad')
    kv = [x for pos,x in d['ADA_V82_ABBA'] if pos < tpos]
    saved82=float(kv[0].get('saved_ms','-inf')) if len(kv)==1 else -math.inf
    require(len(kv)==1 and kv[0].get('selected','')=='SCAN32_4x2_V82_B_LUT_TRANSPOSE'
            and val(kv[0],'all_tiles') == 32_000 and kv[0].get('digest_exact')=='1'
            and kv[0].get('plain_hit_set_exact')=='1'
            and math.isfinite(saved82) and saved82>=1.842, 'wrong_or_nonadmitted_GPU_base')
    hosts = [x for pos,x in d['ADA_HOST_ABBA'] if pos<tpos]
    require(len(hosts)==1 and hosts[0].get('comparable')=='1'
            and hosts[0].get('selected') in ('control','ahead')
            and val(hosts[0],'original_official_samples')==2
            and (hosts[0].get('selected')=='control' or hosts[0].get('verify_tail_ok')=='1')
            and all(pos<tpos for pos,_ in d['ADA_HOST_ABBA']), 'host_admission_not_fixed_or_bad')
    ahead = int(hosts[0]['selected']=='ahead')
    tm=join('settle',d['ADA_PIPELINE_TIMELINE'],lo,hi)
    off=join('both_official',d['ADA_PIPELINE_GROUP'],lo,hi)
    work=join('credited_work',d['ADA_GROUP'],lo,hi)
    epoch=val(tm[lo],'epoch')
    masks=('V82','fused','fused','V82')
    ms=[[] for _ in range(4)]
    for i,(pos,mark) in enumerate(w):
        sn=lo+i; phase=i//PER_PHASE
        require(val(mark,'seq')==sn and val(mark,'phase')==phase and val(mark,'index')==i%PER_PHASE
                and mark.get('arm')==masks[phase] and mark.get('same_B_target')=='1'
                and val(mark,'official_samples')==2, 'window_bad_marker')
        t=tm[sn]; o=off[sn]; v=work[sn]
        require(val(t,'epoch')==val(o,'epoch')==val(v,'epoch')==epoch and val(t,'credited')==1
                and val(v,'macs')==WORK and val(t,'ahead')==ahead
                and val(o,'verify0_us')>0 and val(o,'verify1_us')>0, 'mixed_epoch_or_uncredited_or_missing_samples')
        start_gpu=val(t,'gpu_begin_us'); quant_done=val(t,'quant_done_us'); done_gpu=val(t,'gpu_done_us')
        vb=val(t,'verify_begin_us'); ve=val(t,'verify_done_us'); settle=val(t,'settle_done_us')
        require(start_gpu<quant_done<=done_gpu<=vb<ve<=settle,'invalid_phase_clock')
        if i:
            require(settle>val(tm[sn-1],'settle_done_us'),'nonmonotonic_settle')
        ms[phase].append((settle,ve-vb,quant_done-start_gpu,done_gpu-start_gpu))
    phases=[]
    for j,x in enumerate(ms):
        total_us=x[-1][0]-x[0][0] # first group is a settle anchor, not scored.
        rate=div((PER_PHASE-1)*WORK,total_us)*1e-6
        phases.append({'us':total_us,'rate':rate,'verify_p95':phase_p95([a[1] for a in x[1:]]),
                       'quant_median':statistics.median(a[2] for a in x[1:]),
                       'gpu_median':statistics.median(a[3] for a in x[1:])})
    old=phases[0]['us']+phases[3]['us']; new=phases[1]['us']+phases[2]['us']
    # This is a deliberately conservative additional measurement rule; it
    # never overrides the firmware's V82 gate or V67's independent tail gate.
    tails=phases[1]['verify_p95']<=phases[0]['verify_p95'] and phases[2]['verify_p95']<=phases[3]['verify_p95']
    net=div(2*(PER_PHASE-1)*WORK,new)*1e-6
    return phases, old/new-1, net, (phases[1]['us']<phases[0]['us'] and
        phases[2]['us']<phases[3]['us'] and tails and net>=REQUIRED_RATE), tails

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    x=p.parse_args()
    try:
        phases,gain,rate,met,tails=summarize(x.input.read_text(errors='replace').splitlines())
    except (ValueError,KeyError,TypeError) as exc:
        reason=str(exc)
        reason=reason if re.fullmatch(r'[a-z0-9_]+',reason) else 'invalid_input'
        print(f'V83_SETTLED usable=0 result=NO_PROMOTION runtime_default=V82 reason={reason}')
        return 2
    for i,p in enumerate(phases):
        print('V83_SETTLED_PHASE phase={} groups=32 elapsed_us={} TMAC_s={:.6f} verify_p95_us={} quant_median_us={} gpu_owner_median_us={}'.format(
            i,p['us'],p['rate'],p['verify_p95'],p['quant_median'],p['gpu_median']))
    print(f'V83_SETTLED usable=1 fused_rate={rate:.6f} relative_gain_pct={100*gain:.6f} verify_tail_pair_pass={int(tails)} '
          f'goal_met={int(met)} runtime_default=V82; no automatic release')
    return 0
if __name__=='__main__':
    raise SystemExit(main())
