#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Audit actual normal V106 Windows payload routing and linked TOP8 code, not a bench."""
import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys

def run(cmd,env=None):
    return subprocess.run(cmd,check=True,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=300,env=env).stdout
def blocks(s):
    out,key={},None
    for line in s.splitlines():
        m=re.search(r"Function\s*:\s*(\S+)",line)
        if m:key=m.group(1);out[key]=[]
        elif key:out[key].append(line)
    return out
def canonical(seq):
    out=[]
    for line in seq:
        m=re.match(r"^\s*/\*[0-9a-fA-F]+\*/\s+(.*?)\s*;",line)
        if m:out.append(" ".join(m.group(1).split()))
    return out
def one(keys,token):
    xs=[k for k in keys if token in k and "Lb1ELb1ELb1ELb1ELb0ELb0E" in k]
    if len(xs)!=1:raise RuntimeError(f"ambiguous production kernel {token}: {xs}")
    return xs[0]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dll",required=True);p.add_argument("--frozen-obj",required=True)
    p.add_argument("--frozen-ptxas",required=True);p.add_argument("--live-ptxas",required=True)
    p.add_argument("--out",required=True);a=p.parse_args()
    dll=pathlib.Path(a.dll).resolve();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location("v106audit",pathlib.Path("scripts/audit_v106_dll.py"))
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    read=lambda p:pathlib.Path(p).read_text(encoding="utf-8",errors="replace")
    fpt=old.parse_ptxas(read(a.frozen_ptxas));lpt=old.parse_ptxas(read(a.live_ptxas))
    fs=run(["cuobjdump","--dump-sass",a.frozen_obj]);ls=run(["cuobjdump","--dump-sass",str(dll)])
    fb,lb=blocks(fs),blocks(ls)
    f=one(fpt,"v106_scan_3cta");b=one(lpt,"v106_scan_3cta");t=one(lpt,"astra_top8_scan_3cta")
    assert f==b and fpt[f]==lpt[b],"frozen control resource drift"
    assert canonical(fb[f]) and canonical(fb[f])==canonical(lb[b]),"frozen control SASS drift"
    arch=sorted(set(re.findall(r"sm_[0-9]+",run(["cuobjdump","--list-elf",str(dll)]))))
    assert arch==["sm_89"],arch
    counts=old.parse_sass_by_func(ls);summary={}
    for label,fn in (("FROZEN_V106",b),("ASTRA_TOP8",t)):
        pt=lpt[fn];s=counts[fn];ins=canonical(lb[fn])
        regs,mem=pt["regs"],pt["smem"];cta=old.max_cta_sm89(regs,mem)
        spill=pt["stack"]+pt["spill_stores"]+pt["spill_loads"]
        lds128=sum(bool(re.search(r"\bLDS\.128\b",x)) for x in ins)
        prmt=sum(bool(re.search(r"\bPRMT\b",x)) for x in ins)
        assert regs<=80 and mem==24960 and cta>=3 and spill==0 and s["LDL_STL"]==0 and s["SGXT"]==0,label
        assert all(s[k]==v for k,v in {"QMMA":4,"IMMA":12,"HMMA":0,"LDSM":20,"VOTE":1}.items()) and lds128==13,label
        assert 0<s["k32_loop_insts"]<1024,label
        d={"ptxas":pt,"sass":s,"CTA":cta,"LDS128":lds128,"PRMT":prmt,"KiB":s["k32_loop_insts"]/64}
        summary[label]=d
        print(f"{label} regs={regs} SMEM={mem} CTA={cta} spill={spill} K32={s['k32_loop_insts']} KiB={d['KiB']:.3f} LDGSTS={s['LDGSTS']} LDSM={s['LDSM']} LDS128={lds128} QMMA={s['QMMA']} IMMA={s['IMMA']} VOTE={s['VOTE']} PRMT={prmt}")
    bsc=summary["FROZEN_V106"]["sass"];tsc=summary["ASTRA_TOP8"]["sass"]
    assert bsc["k32_loop_insts"]==925,"historical V106 baseline drift"
    assert tsc["k32_loop_insts"]<=970,"TOP8 exceeds static trial budget"
    for k in ("LDGSTS","LDSM","LDG","BAR"):assert bsc[k]==tsc[k],"data movement drift: "+k
    # Call only no-GPU informational selector exports in clean subprocesses.
    code=("import ctypes,sys; d=ctypes.CDLL(sys.argv[1]); "
          "f=d.pm_payload_selected_arm; f.restype=ctypes.c_char_p; f.argtypes=[]; print(f().decode())")
    selector={}
    for name,value,expected in (("default",None,"ASTRA_TOP8"),("explicit_top8","top8","ASTRA_TOP8"),
                                 ("control","spread_p8hoist","V106_SPREAD_P8HOIST")):
        env=os.environ.copy();env.pop("ADA_V106_ARM",None)
        if value is not None:env["ADA_V106_ARM"]=value
        result=run([sys.executable,"-c",code,str(dll)],env=env).strip()
        assert result==expected,(name,result,expected)
        selector[name]=result;print("[TOP8_SELECTOR]",name,result)
    data=dll.read_bytes()
    for marker in (b"ASTRA_TOP8",b"[ADA_V106_ADMISSION]",b"V106 admission differs from independent V82 arm63 full digest/hit set",
                   b"V106 admission digest-disabled hit set mismatch"):
        assert marker in data,("missing compiled admission marker",marker)
    report={"dll_sha256":hashlib.sha256(data).hexdigest(),"architectures":arch,
            "payload_abi":"1 / algorithm=106 compatibility","selector":selector,"kernels":summary,
            "existing_admission":"source preserved and linked markers present; GPU admission execution pending",
            "runtime":"NO external mining; GPU correctness and throughput UNTESTED"}
    (out/"miner-top8-audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (out/"miner-top8-selected-sass.txt").write_text("\n".join(["Function: "+b,*lb[b],"Function: "+t,*lb[t]]),encoding="utf-8")
    print("[TOP8_MINER_STATIC_PASS] actual DLL default routes ASTRA_TOP8; original control and startup admission retained; no GPU performance claim.")
if __name__=="__main__":
    main()
