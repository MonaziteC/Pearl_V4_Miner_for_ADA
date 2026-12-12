"""Summarize K2 credit times without copying addresses or raw jobs to reports."""
import argparse
import bisect
import re
from pathlib import Path

def summary(lines):
    shape = None
    rows = []
    for line in lines:
        if line.startswith('[ADA_PAYLOAD]'):
            if shape is not None:
                raise ValueError('Use one session per input')
            m = re.search(r'geometry=(\d+)x(\d+)x(\d+)',line)
            if not m:
                raise ValueError('Missing payload geometry')
            shape = tuple(map(int,m.groups()))
        elif line.startswith('[KC2] '):
            fields=line.split()
            rows.append((int(fields[3]),int(fields[4])))
    if shape != (1600,10240,4096) or len(rows)<2:
        raise ValueError('Expected QEarly F geometry and at least two K2 credits')
    if any(b!=a+1 or tb<ta for (a,ta),(b,tb) in zip(rows,rows[1:])):
        raise ValueError('Missing credits or mixed sessions')
    idx,t=rows[-1]
    times=[x[1] for x in rows]
    for sec in (5,10,20):
        start=t-sec*1_000_000
        if times[0]>start:
            continue
        i=bisect.bisect_left(times,start)
        j,at=rows[i]
        if t==at:
            continue
        m,n,k=shape
        yield sec,idx-j,(t-at)/1e6,(idx-j)*m*n*k/((t-at)*1e6)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    with p.parse_args().log.open(encoding='utf-8-sig',errors='replace') as f:
        windows=list(summary(f))
    if not windows:
        raise SystemExit('No complete five-second window')
    for sec,groups,elapsed,rate in windows:
        print(f'last_{sec}s groups={groups} elapsed_s={elapsed:.6f} credit_TMAC_s={rate:.6f}')
