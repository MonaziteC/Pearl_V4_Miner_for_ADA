#!/usr/bin/env python3
"""Audit SM89 SASS, registers, spills, and instruction mix for Astra-HMMA Phase-1 microbench."""
import os
import re
import subprocess
import sys
from collections import Counter

EXE_PATH = sys.argv[1] if len(sys.argv) > 1 else "build/dist/Astra-HMMA-bench.exe"
AUDIT_DIR = sys.argv[2] if len(sys.argv) > 2 else "build/audit"

os.makedirs(AUDIT_DIR, exist_ok=True)

# 1. Dump full SASS via cuobjdump
cmd = ["cuobjdump", "--dump-sass", "-arch", "sm_89", EXE_PATH]
proc = subprocess.run(cmd, capture_output=True, text=True)
if proc.returncode != 0:
    print("cuobjdump stdout:", proc.stdout, file=sys.stderr)
    print("cuobjdump stderr:", proc.stderr, file=sys.stderr)
    sys.exit(proc.returncode)
sass_text = proc.stdout
with open(os.path.join(AUDIT_DIR, "hmma-sm89-full.sass"), "w", encoding="utf-8") as f:
    f.write(sass_text)

# 2. Split by Function : <name>
func_blocks = re.split(r"(?=\tFunction : )", sass_text)

targets = [
    ("M0_HMMA8_UNPACK", "m0_hmma8_unpack"),
    ("M1_HMMA_E10_HOT", "astra_hmma_e10_kernelILb0ELi2ELb0ELb0"),
    ("M2_HMMA_E10_FULL_2CTA", "astra_hmma_e10_kernelILb1ELi2ELb0ELb0"),
    ("M3_HMMA_E10_FULL_3CTA", "astra_hmma_e10_kernelILb1ELi3ELb0ELb0"),
    ("hmma_pack_a", "hmma_packILi1600"),
    ("hmma_pack_b", "hmma_packILi10240"),
]

# Also match MSVC/nvcc mangling patterns flexibly
def match_target(func_name):
    for label, pat in targets:
        if pat in func_name:
            return label
    # MSVC mangling fallback for templates: e.g. astra_hmma_e10_kernel<0,2,0,0>
    if "m0_hmma8_unpack" in func_name:
        return "M0_HMMA8_UNPACK"
    if "astra_hmma_e10_kernel" in func_name:
        if "Lb0ELi2ELb0ELb0" in func_name or "$0A@$01$0A@$0A@" in func_name:
            return "M1_HMMA_E10_HOT"
        if "Lb1ELi2ELb0ELb0" in func_name or "$00$01$0A@$0A@" in func_name:
            return "M2_HMMA_E10_FULL_2CTA"
        if "Lb1ELi3ELb0ELb0" in func_name or "$00$02$0A@$0A@" in func_name:
            return "M3_HMMA_E10_FULL_3CTA"
    if "hmma_pack" in func_name:
        if "1600" in func_name or "$0GEA@" in func_name:
            return "hmma_pack_a"
        if "10240" in func_name or "$0CIAA@" in func_name:
            return "hmma_pack_b"
    return None

inst_re = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]+)")

summary_lines = []
summary_lines.append("=== Astra-HMMA SM89 Final SASS Audit ===")

found = {}
for blk in func_blocks:
    m = re.search(r"Function : (\S+)", blk)
    if not m:
        continue
    fname = m.group(1)
    label = match_target(fname)
    if not label:
        continue
    found[label] = fname
    # Save individual kernel SASS
    with open(os.path.join(AUDIT_DIR, f"{label}.sass"), "w", encoding="utf-8") as f:
        f.write(blk)

    ops = Counter()
    addrs = []
    loop_bytes = 0
    for line in blk.splitlines():
        im = inst_re.match(line)
        if not im:
            continue
        addr = int(im.group(1), 16)
        op = im.group(2)
        addrs.append(addr)
        base = op.split(".")[0]
        ops[base] += 1
        if base == "BRA":
            tm = re.search(r"0x([0-9a-fA-F]+)", line[im.end():])
            if tm:
                tgt = int(tm.group(1), 16)
                if tgt < addr and (addr - tgt + 16) > loop_bytes:
                    loop_bytes = addr - tgt + 16
        # Track FP32 rounding variants specifically
        if base == "FADD":
            if ".RM" in op:
                ops["FADD.RM"] += 1
            elif ".RP" in op:
                ops["FADD.RP"] += 1
            elif ".RZ" in op:
                ops["FADD.RZ"] += 1
        if base in ("DADD", "DMUL", "DFMA"):
            ops["FP64_ANY"] += 1
        if base in ("LDL", "STL"):
            ops["LOCAL_SPILL_MEM"] += 1

    code_bytes = (max(addrs) - min(addrs) + 16) if addrs else 0
    total_inst = len(addrs)
    hmma_n = ops["HMMA"]
    qmma_n = ops["QMMA"]
    imma_n = ops["IMMA"]
    fadd_n = ops["FADD"]
    ffma_n = ops["FFMA"] + ops["FMUL"]
    fp16_n = ops["HSET2"] + ops["HMUL2"] + ops["HADD2"] + ops["HFMA2"] + ops["HMN2"] + ops["HMX2"]
    cvt_n = ops["F2FP"] + ops["I2FP"] + ops["F2I"] + ops["HF2F"] + ops["CVT"] + ops["F2F"]
    int32_n = ops["IMAD"] + ops["IADD3"] + ops["LOP3"] + ops["SHF"] + ops["BMSK"] + ops["PRMT"] + ops["SEL"] + ops["ISETP"] + ops["FLO"] + ops["POPC"]
    ldsm_n = ops["LDSM"]
    lds_n = ops["LDS"]
    ldgsts_n = ops["LDGSTS"]
    ldg_n = ops["LDG"]
    vote_n = ops["VOTE"]
    bar_n = ops["BAR"]
    fp64_n = ops["FP64_ANY"]
    spill_n = ops["LOCAL_SPILL_MEM"]

    line_out = (
        f"[{label:22s}] inst={total_inst:4d} bytes={code_bytes:5d} ({code_bytes/1024.0:5.2f} KB, loop={loop_bytes/1024.0:5.2f} KB) | "
        f"HMMA={hmma_n:2d} QMMA={qmma_n:2d} | "
        f"FADD={fadd_n:3d} (RM={ops['FADD.RM']:2d} RP={ops['FADD.RP']:2d} RZ={ops['FADD.RZ']:2d}) FP16={fp16_n:3d} F2FP={cvt_n:2d} | "
        f"INT32={int32_n:3d} (IMAD={ops['IMAD']:2d} IADD3={ops['IADD3']:2d} LOP3={ops['LOP3']:2d} SHF={ops['SHF']:2d} ISETP={ops['ISETP']:2d}) | "
        f"BSSY={ops['BSSY']:2d} BRA={ops['BRA']:2d} CALL={ops['CALL']:2d} LDSM={ldsm_n:2d} LDS={lds_n:2d} LDGSTS={ldgsts_n:2d} LDG={ldg_n:2d} VOTE={vote_n:2d} BAR={bar_n:2d} | "
        f"FP64={fp64_n} SPILL_MEM={spill_n}"
    )
    summary_lines.append(line_out)

# Also parse ptxas-v log if present
ptxas_log = os.path.join(AUDIT_DIR, "hmma-ptxas.txt")
if os.path.exists(ptxas_log):
    summary_lines.append("\n=== ptxas -v Resource Summary ===")
    with open(ptxas_log, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if any(k in ln for k in ("Compiling entry function", "Used ", "stack frame", "spill")):
                summary_lines.append("  " + ln.strip())

report = "\n".join(summary_lines) + "\n"
print(report)
with open(os.path.join(AUDIT_DIR, "hmma-sass-summary.txt"), "w", encoding="utf-8") as f:
    f.write(report)

# Hard invariant checks on M1/M2/M3
for req_lbl in ("M0_HMMA8_UNPACK", "M1_HMMA_E10_HOT", "M2_HMMA_E10_FULL_2CTA", "M3_HMMA_E10_FULL_3CTA"):
    if req_lbl not in found:
        print(f"ERROR: missing target kernel {req_lbl} in SASS dump! Found: {list(found.keys())}", file=sys.stderr)
        # Dump all function names for debugging
        for blk in func_blocks:
            m = re.search(r"Function : (\S+)", blk)
            if m:
                print("  seen:", m.group(1), file=sys.stderr)
        sys.exit(1)

print("SASS audit completed cleanly.")
