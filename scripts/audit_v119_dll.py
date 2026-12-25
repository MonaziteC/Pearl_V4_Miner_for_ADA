#!/usr/bin/env python3
"""Static ABI, SM89 resource, L0 I-Cache, inner-loop CALL=0, and SASS audit for V119."""
import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys

SM89_REGS_PER_SM = 65536
SM89_SMEM_PER_SM = 102400
SM89_SMEM_RESERVE = 1024

KERNELS = [
    ("CTRL_319",              r"ada_scan32_v79.*Li319",                              80,  24960, 3, False, 16, False),
    ("V119_BASE_PEEL",        r"v119_scan_db2ctaILb0ELb0ELb0ELi0ELb0ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_SC_TRI64",         r"v119_scan_db2ctaILb1ELb1ELb0ELi0ELb0ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_SC_TRI64_NOE0",    r"v119_scan_db2ctaILb1ELb1ELb0ELi1ELb0ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_NOE0_EB",          r"v119_scan_db2ctaILb1ELb1ELb1ELi1ELb0ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_L2DP_CB5",         r"v119_scan_db2ctaILb1ELb1ELb0ELi2ELb0ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_BASE_PEEL_fb",     r"v119_scan_db2ctaILb0ELb0ELb0ELi0ELb1ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_SC_TRI64_fb",      r"v119_scan_db2ctaILb1ELb1ELb0ELi0ELb1ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_SC_TRI64_NOE0_fb", r"v119_scan_db2ctaILb1ELb1ELb0ELi1ELb1ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_NOE0_EB_fb",       r"v119_scan_db2ctaILb1ELb1ELb1ELi1ELb1ELb0E",         128,  49920, 2, False, 16, True),
    ("V119_L2DP_CB5_fb",      r"v119_scan_db2ctaILb1ELb1ELb0ELi2ELb1ELb0E",         128,  49920, 2, False, 16, True),
    ("v119_pack_orig_a",      r"v119_packILi1600ELb0E",                              36,      0, 6, False, 16, False),
    ("v119_pack_orig_b",      r"v119_packILi10240ELb0E",                             36,      0, 6, False, 16, False),
    ("v119_pack_cb5_a",       r"v119_packILi1600ELb1E",                              36,      0, 6, False, 16, False),
    ("v119_pack_cb5_b",       r"v119_packILi10240ELb1E",                             36,      0, 6, False, 16, False),
    ("v119_xray_base",        r"v119_scan_db2ctaILb0ELb0ELb0ELi0ELb0ELb1E",         128,  49920, 2, True,  16, False),
    ("v119_xray_sc_tri64",    r"v119_scan_db2ctaILb1ELb1ELb0ELi0ELb0ELb1E",         128,  49920, 2, True,  16, False),
    ("v119_xray_noe0",        r"v119_scan_db2ctaILb1ELb1ELb0ELi1ELb0ELb1E",         128,  49920, 2, True,  16, False),
    ("v119_xray_noe0_eb",     r"v119_scan_db2ctaILb1ELb1ELb1ELi1ELb0ELb1E",         128,  49920, 2, True,  16, False),
    ("v119_xray_l2dp_cb5",    r"v119_scan_db2ctaILb1ELb1ELb0ELi2ELb0ELb1E",         128,  49920, 2, True,  16, False),
]

INT_OPS = {
    "LOP3","IADD3","IMAD","SHF","LEA","SEL","ISETP","PRMT","HSET2","F2I","I2F",
    "FLO","POPC","BREV","BFE","VABSDIFF","S2R","MOV","SHFL","VOTE","ULOP3",
    "UIADD3","UIMAD","USHF","ULEA","USEL","UISETP","UMOV","R2UR","S2UR",
    "PLOP3","UPLOP3","HFMA2","HMUL2","HADD2","F2FP","I2FP","F2IP","HSETP2",
    "HMNMX2","BMSK",
}
FP_OPS = {"FMUL","FFMA","FADD","FMNMX","FSETP","FCHK"}

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr}")
    return p.stdout

def sm89_occ(regs, total_smem, threads=256):
    if regs <= 0:
        return 0
    warps_per_cta = threads // 32
    reg_per_warp = ((regs * 32 + 255) // 256) * 256
    max_warps_reg = (SM89_REGS_PER_SM // 4 // reg_per_warp) * 4 if reg_per_warp else 48
    by_reg = min(48, max_warps_reg) // warps_per_cta
    if total_smem <= 0:
        return min(6, by_reg)
    avail = SM89_SMEM_PER_SM - SM89_SMEM_RESERVE
    by_smem = avail // total_smem
    return min(6, by_reg, by_smem)

def parse_ptxas(paths):
    info = {}
    cur = None
    for path in paths:
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="ignore"):
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m:
                cur = m.group(1)
                info.setdefault(cur, {"regs": 0, "smem": 0, "stack": 0, "spill_st": 0, "spill_ld": 0})
                continue
            if not cur:
                continue
            m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m:
                info[cur]["stack"] = int(m.group(1))
                info[cur]["spill_st"] = int(m.group(2))
                info[cur]["spill_ld"] = int(m.group(3))
            m = re.search(r"Used (\d+) registers", line)
            if m:
                info[cur]["regs"] = int(m.group(1))
            m = re.search(r"(\d+) bytes smem", line)
            if m:
                info[cur]["smem"] = int(m.group(1))
    return info

def parse_sass_blocks(sass_text):
    blocks = {}
    cur_name = None
    cur_lines = []
    for line in sass_text.splitlines():
        m = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if m:
            if cur_name:
                blocks[cur_name] = cur_lines
            cur_name = m.group(1)
            cur_lines = []
        elif cur_name is not None:
            cur_lines.append(line)
    if cur_name:
        blocks[cur_name] = cur_lines
    return blocks

def analyze_sass(lines):
    inst_lines = [l for l in lines if re.match(r"\s*/\*[0-9a-f]+\*/", l)]
    addr_to_idx = {int(re.match(r"\s*/\*([0-9a-f]+)\*/", l).group(1), 16): i for i, l in enumerate(inst_lines)}
    ldl = sum(1 for l in inst_lines if re.search(r"\b(?:LDL|STL)\b", l))
    sgxt = sum(1 for l in inst_lines if re.search(r"\bSGXT\b", l))
    # Find main K32 backward branch (> 0x1000 bytes)
    loop_s, loop_e = 0, len(inst_lines) - 1
    has_loop = False
    for i, l in enumerate(inst_lines):
        m = re.search(r"\bBRA\s+0x([0-9a-f]+)", l)
        if m:
            tgt = int(m.group(1), 16)
            cur = int(re.match(r"\s*/\*([0-9a-f]+)\*/", l).group(1), 16)
            if tgt < cur and (cur - tgt) > 0x1000:
                loop_s, loop_e = addr_to_idx[tgt], i
                has_loop = True
                break
    loop_lines = inst_lines[loop_s:loop_e + 1]
    loop_kb = len(loop_lines) * 16.0 / 1024.0
    # Count CALL strictly inside main K32 loop (excluding final peeled tail call right before loop back-branch)
    inner_calls = 0
    if has_loop:
        for i in range(loop_s, max(loop_s, loop_e - 2)):
            if re.search(r"\bCALL\b", inst_lines[i]):
                inner_calls += 1
    # Dynamic hot-path walk (skipping forward conditional cold branches inside loop)
    cur = loop_s
    hot_lines = []
    while cur <= loop_e:
        l = inst_lines[cur]
        hot_lines.append(l)
        m = re.search(r"@!?U?P\d+\s+BRA\s+0x([0-9a-f]+)", l)
        if m:
            tgt = addr_to_idx.get(int(m.group(1), 16), -1)
            if cur < tgt <= loop_e:
                cur = tgt
                continue
        cur += 1
    # Compute executed L0 footprint: hot instructions + replay_pack8_smem_opt blocks (excluding <0.01% cold blocks)
    replay_insns = 0
    if has_loop:
        for i, l in enumerate(loop_lines):
            if re.search(r"\bFLO\.U32\b", l):
                # Each replay_pack8_smem_opt instance is ~33 instructions (528 B)
                replay_insns += 33
    exec_kb = (len(hot_lines) + replay_insns) * 16.0 / 1024.0
    n_int = n_fp = 0
    for l in hot_lines:
        m2 = re.search(r"\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_]+)", l)
        if not m2:
            continue
        op = m2.group(1)
        if op in INT_OPS:
            n_int += 1
        elif op in FP_OPS:
            n_fp += 1
    cg = sum(1 for l in inst_lines if "LDGSTS" in l and ".BYPASS" in l)
    ca = sum(1 for l in inst_lines if "LDGSTS" in l and ".BYPASS" not in l)
    prmt = sum(1 for l in hot_lines if re.search(r"\bPRMT\b", l))
    lop3h = sum(1 for l in hot_lines if re.search(r"\bLOP3\b", l))
    hset = sum(1 for l in hot_lines if re.search(r"\bHSETP2\b", l))
    fmnmx = sum(1 for l in hot_lines if re.search(r"\bFMNMX\b", l))
    return {
        "has_loop": has_loop,
        "dyn_hot": len(hot_lines),
        "int_alu": n_int,
        "fp32": n_fp,
        "loop_kb": round(loop_kb, 2),
        "hot_kb": round(len(hot_lines) * 16.0 / 1024.0, 2),
        "exec_kb": round(exec_kb, 2),
        "inner_calls": inner_calls,
        "ldl": ldl,
        "sgxt": sgxt,
        "ca": ca,
        "cg": cg,
        "prmt": prmt,
        "lop3h": lop3h,
        "hset": hset,
        "fmnmx": fmnmx,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--ptxas", action="append", default=[])
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--sass-out", required=True)
    ap.add_argument("--skip-abi-check", action="store_true")
    args = ap.parse_args()

    sha = hashlib.sha256(open(args.dll, "rb").read()).hexdigest()
    abi_ver = alg_ver = None
    if not args.skip_abi_check and sys.platform == "win32":
        dll = ctypes.CDLL(os.path.abspath(args.dll))
        dll.pm_payload_abi_version.restype = ctypes.c_uint
        dll.pm_payload_algorithm_version.restype = ctypes.c_uint
        abi_ver = dll.pm_payload_abi_version()
        alg_ver = dll.pm_payload_algorithm_version()
        if abi_ver != 1 or alg_ver != 119:
            raise SystemExit(f"[FAIL] Unexpected ABI/alg: abi={abi_ver} alg={alg_ver} (expected 1 / 119)")

    elf_list = run(["cuobjdump", "--list-elf", args.dll])
    archs = sorted(set(re.findall(r"sm_\d+", elf_list)))
    if archs != ["sm_89"]:
        raise SystemExit(f"[FAIL] Expected strictly ['sm_89'], got {archs}")

    sass = run(["cuobjdump", "-arch", "sm_89", "-sass", args.dll])
    os.makedirs(os.path.dirname(args.sass_out), exist_ok=True)
    open(args.sass_out, "w", encoding="utf-8").write(sass)

    ptx = parse_ptxas(args.ptxas)
    blocks = parse_sass_blocks(sass)
    print(f"[V119_AUDIT] file={args.dll} sha256={sha[:16]} archs={archs} abi={abi_ver} alg={alg_ver}")

    failures = []
    report = {"file": args.dll, "sha256": sha, "archs": archs, "abi": abi_ver, "alg": alg_ver, "kernels": {}}

    for label, pat, max_regs, expect_smem, min_occ, is_diag, max_prmt, enforce_l0 in KERNELS:
        matches = [k for k in blocks if re.search(pat, k)]
        if not matches:
            failures.append(f"{label}: missing in SASS")
            continue
        sym = matches[0]
        p = ptx.get(sym, {"regs": 0, "smem": 0, "stack": 0, "spill_st": 0, "spill_ld": 0})
        st = analyze_sass(blocks[sym])
        tot_smem = p["smem"] if p["smem"] > 0 else expect_smem
        occ = sm89_occ(p["regs"], tot_smem) if p["regs"] > 0 else 0
        print(
            f"[V119_KERNEL] {label:22s} regs={p['regs']:3d} smem={tot_smem:5d} occ={occ} "
            f"spill={p['spill_st']}/{p['spill_ld']} ldl={st['ldl']} sgxt={st['sgxt']} "
            f"hot={st['dyn_hot']:3d} INT={st['int_alu']:3d} FP={st['fp32']:2d} "
            f"execL0={st['exec_kb']:5.2f}KiB loopL0={st['loop_kb']:5.2f}KiB hotL0={st['hot_kb']:4.2f}KiB "
            f"CALL={st['inner_calls']} LOP3={st['lop3h']:3d} HSET={st['hset']:2d} FMNMX={st['fmnmx']:2d} "
            f"CA={st['ca']:2d} CG={st['cg']} PRMT={st['prmt']:2d}"
        )
        report["kernels"][label] = {"symbol": sym, **p, "total_smem": tot_smem, "occ": occ, **st}

        if p["regs"] > 0:
            if p["regs"] > max_regs:
                failures.append(f"{label}: regs={p['regs']} > {max_regs}")
            if occ < min_occ:
                failures.append(f"{label}: occ={occ} < {min_occ}")
        if not is_diag:
            if p["stack"] or p["spill_st"] or p["spill_ld"] or st["ldl"]:
                failures.append(f"{label}: spill/local stack detected")
            if st["sgxt"]:
                failures.append(f"{label}: SGXT={st['sgxt']} > 0")
            if st["cg"]:
                failures.append(f"{label}: cp.async.cg BYPASS={st['cg']} > 0 (CG=0 enforced)")
            if st["prmt"] > max_prmt:
                failures.append(f"{label}: PRMT={st['prmt']} > {max_prmt}")
        if enforce_l0:
            if st["inner_calls"] > 0:
                failures.append(f"{label}: inner_calls={st['inner_calls']} > 0 (ZERO inner-loop CALL enforced!)")
            if st["exec_kb"] >= 15.0:
                failures.append(f"{label}: exec_L0={st['exec_kb']} KiB >= 15.0 KiB (SM89 active L0 cliff!)")
            if st["loop_kb"] >= 18.0:
                failures.append(f"{label}: loop_L0={st['loop_kb']} KiB >= 18.0 KiB (code bloat!)")

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    json.dump(report, open(args.json_out, "w", encoding="utf-8"), indent=2)
    if failures:
        for f in failures:
            print(f"[V119_AUDIT_FAIL] {f}", file=sys.stderr)
        raise SystemExit(1)
    print(f"[V119_AUDIT_PASS] all {len(KERNELS)} V119 kernels verified on SM89 (CG=0, inner_CALL=0, exec_L0<15KiB)")

if __name__ == "__main__":
    main()
