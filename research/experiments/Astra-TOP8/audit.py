#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Static audit of linked, offline SM89 executable. Never marks runtime as verified."""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess

def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300).stdout

def blocks(s):
    out, key = {}, None
    for line in s.splitlines():
        m = re.search(r"Function\s*:\s*(\S+)", line)
        if m:
            key = m.group(1)
            out[key] = []
        elif key:
            out[key].append(line)
    return out

def canonical(seq):
    # Keep instruction mnemonic, predicates, registers, immediates and branch
    # addresses; remove only disassembly annotations and encodings.
    out = []
    for line in seq:
        m = re.match(r"^\s*/\*[0-9a-fA-F]+\*/\s+(.*?)\s*;", line)
        if m:
            out.append(" ".join(m.group(1).split()))
    return out

def only_name(keys, token, spec):
    matches = [name for name in keys if token in name and spec in name]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {token}/{spec}, got {matches}")
    return matches[0]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--exe", required=True)
    p.add_argument("--frozen-obj", required=True)
    p.add_argument("--frozen-ptxas", required=True)
    p.add_argument("--trial-ptxas", required=True)
    p.add_argument("--oracle-ptxas", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    root=pathlib.Path(a.root)
    spec=importlib.util.spec_from_file_location("v106_audit",root/"scripts/audit_v106_dll.py")
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    exe=pathlib.Path(a.exe)
    read=lambda path:pathlib.Path(path).read_text(encoding="utf-8",errors="replace")
    orig_p=old.parse_ptxas(read(a.frozen_ptxas))
    trial_p=old.parse_ptxas(read(a.trial_ptxas))
    oracle_p=old.parse_ptxas(read(a.oracle_ptxas))
    fr=run(["cuobjdump","--dump-sass",a.frozen_obj])
    tr=run(["cuobjdump","--dump-sass",a.exe])
    fb,tb=blocks(fr),blocks(tr)
    frcnt=old.parse_sass_by_func(fr)
    trcnt=old.parse_sass_by_func(tr)
    arch=sorted(set(re.findall(r"sm_[0-9]+",run(["cuobjdump","--list-elf",a.exe]))))
    failures=[]
    labels={}
    special={"prod":"Lb1ELb1ELb1ELb1ELb0ELb0E",
             "fb":"Lb1ELb1ELb1ELb1ELb1ELb0E",
             "xray":"Lb1ELb1ELb1ELb1ELb0ELb1E"}
    if arch!=["sm_89"]:failures.append(f"architectures {arch}")
    selections=[]
    for kind,template in special.items():
        frozen=only_name(orig_p,"v106_scan_3cta",template)
        base=only_name(trial_p,"v106_scan_3cta",template)
        top=only_name(trial_p,"astra_top8_scan_3cta",template)
        if frozen!=base or orig_p[frozen]!=trial_p[base]:
            failures.append("frozen PTXAS resource or name drift: "+kind)
        oldseq=canonical(fb.get(frozen,[]))
        newseq=canonical(tb.get(base,[]))
        if not oldseq or oldseq!=newseq:
            failures.append("frozen SASS drift: "+kind)
        for label,fn in (("FROZEN_"+kind,base),("TOP8_"+kind,top)):
            pt=trial_p[fn];s=trcnt.get(fn)
            if not s or not canonical(tb.get(fn,[])):
                failures.append("missing linked SASS "+label);continue
            seq=canonical(tb[fn])
            regs,mem=pt["regs"],pt["smem"]
            cta=old.max_cta_sm89(regs,mem)
            spill=pt["stack"]+pt["spill_stores"]+pt["spill_loads"]
            lds128=sum(bool(re.search(r"\bLDS\.128\b",ins)) for ins in seq)
            prmt=sum(bool(re.search(r"\bPRMT\b",ins)) for ins in seq)
            d={"symbol":fn,"ptxas":pt,"sass":s,"LDS128":lds128,"PRMT":prmt,
               "cta":cta,"loop_kib":s["k32_loop_insts"]/64}
            labels[label]=d
            selections.append("Function: "+fn+"\n"+"\n".join(tb[fn]))
            print(f"{label:14s} regs={regs} smem={mem} CTA={cta} spill={spill} "
                  f"K32={s['k32_loop_insts']} KiB={d['loop_kib']:.3f} "
                  f"LDGSTS={s['LDGSTS']} LDSM={s['LDSM']} LDS128={lds128} "
                  f"QMMA={s['QMMA']} IMMA={s['IMMA']} VOTE={s['VOTE']} PRMT={prmt}")
            if kind!="xray":
                if regs>80 or mem!=24960 or cta<3 or spill or s["LDL_STL"] or s["SGXT"]:
                    failures.append("resource/spill/occupancy "+label)
                want={"QMMA":4,"IMMA":12,"HMMA":0,"LDSM":20,"VOTE":1}
                if any(s[k]!=v for k,v in want.items()) or lds128!=13:
                    failures.append("tensor/memory/gate count "+label)
                if s["k32_loop_insts"]<=0 or s["k32_loop_insts"]>=1024:
                    failures.append("instruction cache budget "+label)
    if "FROZEN_prod" not in labels or "TOP8_prod" not in labels:
        failures.append("missing production candidate or control")
    else:
        b,c=labels["FROZEN_prod"],labels["TOP8_prod"]
        if b["sass"]["k32_loop_insts"]!=925:
            failures.append("historical V106 925-instruction control drift")
        if c["sass"]["k32_loop_insts"]>970:
            failures.append("TOP8 exceeds 970-instruction trial budget")
        for metric in ("LDGSTS","LDSM","LDG","BAR"):
            if c["sass"][metric]!=b["sass"][metric]:
                failures.append("changed data movement/barriers: "+metric)
        print("TOP8 static instruction delta",c["sass"]["k32_loop_insts"]-b["sass"]["k32_loop_insts"])
    # The immutable CTRL319 specialization must be present in the linked binary.
    oracles=[name for name in oracle_p if old.classify_v106_name(name)=="CTRL_319"]
    if len(oracles)!=1 or oracles[0] not in tb:
        failures.append("CTRL319 oracle missing or ambiguous")
    else:
        fn=oracles[0];pt=oracle_p[fn]
        labels["CTRL319"]={"symbol":fn,"ptxas":pt,"sass":trcnt[fn]}
        selections.append("Function: "+fn+"\n"+"\n".join(tb[fn]))
    report={"baseline":"f3e95f7904472d1c49500b69a480e32c26056886",
            "exe_sha256":hashlib.sha256(exe.read_bytes()).hexdigest(),
            "architectures":arch,"kernels":labels,"failures":failures,
            "runtime":"UNTESTED: requires physical SM89 offline --run",
            "promotion":"NOT APPROVED; static gates bound experiment cost, not speed"}
    (out/"static-audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (out/"selected-sass.txt").write_text("\n\n".join(selections),encoding="utf-8")
    if failures:
        for f in failures:print("[TOP8_STATIC_FAIL]",f)
        raise SystemExit(1)
    print("[TOP8_STATIC_PASS] Frozen control SASS exact; trial resource/instruction constraints satisfied. GPU correctness/performance pending.")
if __name__=="__main__":
    main()
