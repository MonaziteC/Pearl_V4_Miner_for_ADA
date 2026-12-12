"""Read-only checks by default. Restore only missing branches, never rewind a ref."""
from pathlib import Path
from subprocess import check_output
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'refs/tags/archive/2026-12-13/'
MAP = ROOT/'research/archive/heads.tsv'
TIPS = {n:s for s,n in (line.split() for line in MAP.read_text().splitlines())}
def git(*args):
    return check_output(['git',*args], cwd=ROOT, text=True).strip()
def verify(remote):
    refs = {r:s for s,r in (l.split() for l in git('ls-remote','--refs',remote).splitlines())}
    if len(TIPS)!=115:
        sys.exit('Invalid snapshot size')
    for name,sha in TIPS.items():
        if refs.get(PREFIX+name)!=sha:
            sys.exit('Archive tag missing or changed: '+name)
    print('115/115 tags match the original tips')
    return refs

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--remote',default='origin')
    ap.add_argument('--restore',metavar='HISTORICAL_NAME')
    opt=ap.parse_args()
    refs=verify(opt.remote)
    if opt.restore:
        name=opt.restore
        dst='refs/heads/'+name
        if name not in TIPS or dst in refs or name=='main':
            sys.exit('Unknown or already present branch')
        git('fetch','--no-tags',opt.remote,PREFIX+name)
        if git('rev-parse','FETCH_HEAD')!=TIPS[name]:
            sys.exit('Tag changed while fetching')
        git('push','--force-with-lease='+dst+':',opt.remote,TIPS[name]+':'+dst)
        print('Restored',name,TIPS[name])
