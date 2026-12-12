"""Run offline preflight from any directory. No GPU, network or pool access."""
from pathlib import Path
import argparse, json, subprocess, sys, tempfile, shutil
ROOT=Path(__file__).resolve().parents[1]
def run(*args):
    subprocess.run(args,cwd=ROOT,check=True)
def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def verify():
    r=json.loads((ROOT/'research/baseline.json').read_text())
    for path,expected in r['source_trees'].items():
        actual=git('rev-parse','HEAD:'+path)
        if actual!=expected or git('status','--porcelain','--',path):
            sys.exit('Not clean reference source: '+path)
    print('QEarly F reference trees match',flush=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',action='store_true',help='Require unchanged reference sources')
    ap.add_argument('--portable',action='store_true',help='Build/run all portable C++ checks with g++')
    args=ap.parse_args()
    print(git('rev-parse','--abbrev-ref','HEAD'),git('rev-parse','HEAD'),flush=True)
    if args.baseline: verify()
    run(sys.executable,'experiments/fp8/gen_scan_common32.py')
    run(sys.executable,'-m','unittest','discover','-s','experiments/fp8','-p','test_v8*.py')
    if args.portable:
        files=sorted(ROOT.glob('experiments/fp8/v*portable.cpp'))
        if len(files)<12 or not shutil.which('g++'):
            sys.exit('Missing compiler or portable checks')
        with tempfile.TemporaryDirectory() as tmp:
            for file in files:
                exe=Path(tmp)/(file.stem+'.exe')
                run('g++','-std=c++20','-O2','-Ikernels',str(file),'-o',str(exe))
                run(str(exe))
            print(len(files),'portable tests passed')
if __name__=='__main__':
    main()
