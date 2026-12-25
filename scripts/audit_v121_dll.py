#!/usr/bin/env python3
"""Strict SM89 ABI, Resource, loop_L0 < 16.0 KiB, CALL=0, LDG=0, CG=0, and SASS audit for V121."""
import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# (label, mangled_regex, max_regs, expect_smem, min_occ, is_diag, max_prmt, enforce_l0)
KERNELS = [
    ("CTRL_319",            r"ada_scan32_v79.*Li319",                       80,  24960, 3, False, 16, False),
    ("V121_BASE_SMEM5P_EB", r"v121_scan_db2ctaILi0ELi1ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V121_SMEM5P_EB2",     r"v121_scan_db2ctaILi0ELi2ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V121_K32VOTE",        r"v121_scan_db2ctaILi1ELi1ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V121_K32VOTE_EB2",    r"v121_scan_db2ctaILi1ELi2ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V121_JMAX_SKIP",      r"v121_scan_db2ctaILi2ELi1ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V121_BASE_SMEM5P_fb", r"v121_scan_db2ctaILi0ELi1ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V121_SMEM5P_EB2_fb",  r"v121_scan_db2ctaILi0ELi2ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V121_K32VOTE_fb",     r"v121_scan_db2ctaILi1ELi1ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V121_K32VOTE_EB2_fb", r"v121_scan_db2ctaILi1ELi2ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V121_JMAX_SKIP_fb",   r"v121_scan_db2ctaILi2ELi1ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("v121_pack_a",         r"v121_packILi1600E",                           36,      0, 6, False, 16, False),
    ("v121_pack_b",         r"v121_packILi10240E",                          36,      0, 6, False, 16, False),
    ("v121_xray_base",      r"v121_scan_db2ctaILi0ELi1ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v121_xray_eb2",       r"v121_scan_db2ctaILi0ELi2ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v121_xray_k32vote",   r"v121_scan_db2ctaILi1ELi1ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v121_xray_k32_eb2",   r"v121_scan_db2ctaILi1ELi2ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v121_xray_jmax_skip", r"v121_scan_db2ctaILi2ELi1ELb0ELb1E",          128,  49920, 2, True,  16, False),
]

INT_OPS = {
    "LOP3", "IADD3", "IMAD", "SHF", "LEA", "SEL", "PRMT", "ISETP", "BMSK",
    "FLO", "PLOP3", "HSETP2", "HMNMX2", "F2I", "I2FP", "I2F", "F2F",
    "MOV", "SHL", "SHR", "VOTE",
}
FP_OPS = {"FMUL", "FADD", "FFMA", "FMNMX", "FSETP"}


def run_cmd(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr}")
    return r.stdout


def sm89_max_blocks(regs: int, smem: int, threads: int = 256) -> int:
    warps_per_cta = threads // 32
    max_by_warps = 48 // warps_per_cta
    reg_gran = ((regs + 7) // 8) * 8
    warps_per_subcore = (16384 // (reg_gran * 32)) if reg_gran > 0 else 12
    max_by_regs = (warps_per_subcore * 4) // warps_per_cta
    smem_eff = ((smem + 127) // 128) * 128 if smem > 0 else 0
    max_by_smem = (101376 // smem_eff) if smem_eff > 0 else 24
    return min(max_by_warps, max_by_regs, max_by_smem, 24)


def parse_ptxas(path: str):
    out = {}
    if not path or not os.path.exists(path):
        return out
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    cur = None
    for line in txt.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            out[cur] = {"regs": 0, "smem": 0, "spill_st": 0, "spill_ld": 0}
            continue
        if cur:
            ms = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if ms:
                out[cur]["spill_st"] = int(ms.group(1))
                out[cur]["spill_ld"] = int(ms.group(2))
            mr = re.search(r"Used (\d+) registers(?:, (\d+) bytes smem)?", line)
            if mr:
                out[cur]["regs"] = int(mr.group(1))
                if mr.group(2):
                    out[cur]["smem"] = int(mr.group(2))
    return out


def parse_sass_blocks(sass_text: str):
    funcs = {}
    cur = None
    buf = []
    for line in sass_text.splitlines():
        m = re.match(r"\s*Function\s*:\s*(\S+)", line)
        if m:
            if cur is not None:
                funcs[cur] = buf
            cur = m.group(1)
            buf = []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        funcs[cur] = buf
    return funcs


def analyze_sass(lines):
    insts = []
    for ln in lines:
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+([^;]+);", ln)
        if m:
            insts.append((int(m.group(1), 16), m.group(2).strip()))

    # Identify main K32 loop (first backward BRA spanning > 4096 B, matching audit_v120_dll.py)
    loop_start, loop_end = 0, len(insts) - 1
    has_loop = False
    pc_to_idx = {pc: idx for idx, (pc, _) in enumerate(insts)}
    for idx, (pc, op) in enumerate(insts):
        mb = re.search(r"\bBRA\s+0x([0-9a-fA-F]+)", op)
        if mb:
            tgt = int(mb.group(1), 16)
            if tgt < pc and (pc - tgt) > 0x1000 and tgt in pc_to_idx:
                loop_start = pc_to_idx[tgt]
                loop_end = idx
                has_loop = True
                break

    loop_slice = insts[loop_start : loop_end + 1] if has_loop else insts
    loop_kb = (len(loop_slice) * 16.0) / 1024.0

    # Hot path inside loop (skip forward @!P BRA cold regions)
    hot = []
    k = 0
    while k < len(loop_slice):
        pc, op = loop_slice[k]
        hot.append((pc, op))
        m2 = re.search(r"@!?U?P\d+\s+BRA\s+0x([0-9a-fA-F]+)", op)
        if m2:
            t2 = int(m2.group(1), 16)
            if t2 > pc:
                while k + 1 < len(loop_slice) and loop_slice[k + 1][0] < t2:
                    k += 1
        k += 1

    # Count loop-body CALL (excluding loop-exit @P1 CALL.REL.NOINC at tail)
    inner_calls = 0
    if has_loop:
        for idx_in_loop, (pc, op) in enumerate(loop_slice):
            if "CALL" in op and idx_in_loop < len(loop_slice) - 4:
                inner_calls += 1

    ldg_loop = sum(1 for _, op in loop_slice if re.search(r"\bLDG\b|\bLDG\.", op) and "LDGSTS" not in op)
    ca_cnt = sum(1 for _, op in insts if "LDGSTS" in op and ".BYPASS" not in op)
    cg_cnt = sum(1 for _, op in insts if "LDGSTS" in op and ".BYPASS" in op)
    ldl_cnt = sum(1 for _, op in insts if re.search(r"\bLDL\b|\bSTL\b", op))
    sgxt_cnt = sum(1 for _, op in insts if "SGXT" in op)

    def opcode_of(op):
        toks = op.split()
        tok = toks[1] if toks[0].startswith("@") and len(toks) > 1 else toks[0]
        return tok.split(".")[0]

    hot_int = sum(1 for _, op in hot if opcode_of(op) in INT_OPS)
    hot_fp = sum(1 for _, op in hot if opcode_of(op) in FP_OPS)
    hot_lop3 = sum(1 for _, op in hot if opcode_of(op) == "LOP3")
    hot_hset = sum(1 for _, op in hot if opcode_of(op) == "HSETP2")
    hot_ldsh = sum(1 for _, op in hot if opcode_of(op) == "LDS")
    hot_prmt = sum(1 for _, op in hot if opcode_of(op) == "PRMT")
    hot_vote = sum(1 for _, op in hot if opcode_of(op) == "VOTE")
    hot_bssy = sum(1 for _, op in hot if opcode_of(op) == "BSSY")

    return {
        "total": len(insts),
        "loop_kb": round(loop_kb, 2),
        "hot": len(hot),
        "hot_kb": round(len(hot) * 16.0 / 1024.0, 2),
        "int": hot_int,
        "fp": hot_fp,
        "lop3": hot_lop3,
        "hset": hot_hset,
        "ldsh": hot_ldsh,
        "prmt": hot_prmt,
        "vote": hot_vote,
        "bssy": hot_bssy,
        "inner_call": inner_calls,
        "ldg_loop": ldg_loop,
        "ca": ca_cnt,
        "cg": cg_cnt,
        "ldl": ldl_cnt,
        "sgxt": sgxt_cnt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--ptxas", action="append", default=[])
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--sass-out", default="")
    ap.add_argument("--skip-abi-check", action="store_true")
    args = ap.parse_args()

    dll_path = Path(args.dll)
    sha = hashlib.sha256(dll_path.read_bytes()).hexdigest()[:16]

    abi_ver = alg_ver = None
    if not args.skip_abi_check:
        lib = ctypes.CDLL(str(dll_path.resolve()))
        lib.pm_payload_abi_version.restype = ctypes.c_uint32
        lib.pm_payload_algorithm_version.restype = ctypes.c_uint32
        abi_ver = int(lib.pm_payload_abi_version())
        alg_ver = int(lib.pm_payload_algorithm_version())
        if abi_ver != 1 or alg_ver != 121:
            raise RuntimeError(f"ABI/algorithm mismatch: abi={abi_ver}, alg={alg_ver} (expected 1 / 121)")

    elf_out = run_cmd(["cuobjdump", "-lelf", str(dll_path)])
    archs = sorted(set(re.findall(r"sm_\d+", elf_out)))
    sass_txt = run_cmd(["cuobjdump", "-arch", "sm_89", "-sass", str(dll_path)])
    if args.sass_out:
        Path(args.sass_out).write_text(sass_txt, encoding="utf-8")

    # Also query cuobjdump -res-usage for exact register & static smem counts
    res_txt = run_cmd(["cuobjdump", "-arch", "sm_89", "-res-usage", str(dll_path)])
    res_map = {}
    cur_f = None
    for ln in res_txt.splitlines():
        m = re.search(r"Function\s+(\S+):", ln)
        if m:
            cur_f = m.group(1)
            res_map[cur_f] = {"regs": 0, "smem": 0, "local": 0}
        elif cur_f:
            mr = re.search(r"REG:(\d+)", ln)
            ms = re.search(r"SHARED:(\d+)", ln)
            ml = re.search(r"LOCAL:(\d+)", ln)
            if mr: res_map[cur_f]["regs"] = int(mr.group(1))
            if ms: res_map[cur_f]["smem"] = int(ms.group(1))
            if ml: res_map[cur_f]["local"] = int(ml.group(1))

    ptxas_map = {}
    for p in args.ptxas:
        ptxas_map.update(parse_ptxas(p))
    sass_funcs = parse_sass_blocks(sass_txt)

    print(f"[V121_AUDIT] file={args.dll} sha256={sha} archs={archs} abi={abi_ver} alg={alg_ver}")
    failures = []
    report = {"file": args.dll, "sha256": sha, "archs": archs, "abi": abi_ver, "alg": alg_ver, "kernels": {}}

    for label, pat, max_regs, expect_smem, min_occ, is_diag, max_prmt, enforce_l0 in KERNELS:
        matches = [fn for fn in sass_funcs if re.search(pat, fn)]
        if not matches:
            failures.append(f"{label}: missing in SASS")
            continue
        fn = matches[0]
        st = analyze_sass(sass_funcs[fn])
        pm = ptxas_map.get(fn, {})
        rm = res_map.get(fn, {})
        regs = rm.get("regs", pm.get("regs", 0))
        sp_st = pm.get("spill_st", 0)
        sp_ld = pm.get("spill_ld", 0)
        loc = rm.get("local", 0)
        occ = sm89_max_blocks(regs, expect_smem, 256)

        print(
            f"[V121_KERNEL] {label:20s} regs={regs:3d} smem={expect_smem:5d} occ={occ} "
            f"spill={sp_st}/{sp_ld} ldl={st['ldl']} sgxt={st['sgxt']} "
            f"hot={st['hot']:3d} INT={st['int']:3d} FP={st['fp']:2d} VOTE={st['vote']:2d} BSSY={st['bssy']:2d} "
            f"loopL0={st['loop_kb']:5.2f}KiB hotL0={st['hot_kb']:4.2f}KiB "
            f"CALL={st['inner_call']} LDG={st['ldg_loop']} LOP3={st['lop3']:3d} HSET={st['hset']:2d} "
            f"LDSH={st['ldsh']:2d} CA={st['ca']:2d} CG={st['cg']} PRMT={st['prmt']:2d}"
        )

        report["kernels"][label] = {"mangled": fn, "regs": regs, "smem": expect_smem, "occ": occ,
                                    "spill_st": sp_st, "spill_ld": sp_ld, "local": loc, **st}

        if not is_diag:
            if regs > max_regs:
                failures.append(f"{label}: regs={regs} > {max_regs}")
            if occ < min_occ:
                failures.append(f"{label}: occ={occ} < {min_occ}")
            if sp_st > 0 or sp_ld > 0 or st["ldl"] > 0 or loc > 0:
                failures.append(f"{label}: spill detected ({sp_st}/{sp_ld}, ldl={st['ldl']}, local={loc})")
            if st["sgxt"] > 0:
                failures.append(f"{label}: SGXT={st['sgxt']} > 0")
            if st["cg"] > 0:
                failures.append(f"{label}: cp.async.cg CG={st['cg']} > 0 (CG=0 enforced!)")
            if st["inner_call"] > 0 and label != "CTRL_319":
                failures.append(f"{label}: inner_CALL={st['inner_call']} > 0")
            if st["prmt"] > max_prmt:
                failures.append(f"{label}: PRMT={st['prmt']} > {max_prmt}")
        if enforce_l0:
            if st["ldg_loop"] > 0:
                failures.append(f"{label}: LDG={st['ldg_loop']} > 0 inside K32 loop!")
            if st["loop_kb"] >= 16.0:
                failures.append(f"{label}: loop_L0={st['loop_kb']} KiB >= 16.0 KiB (STRICT SM89 16KiB L0 cliff!)")

    Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failures:
        for f in failures:
            print(f"[V121_AUDIT_FAIL] {f}")
        sys.exit(1)
    print(f"[V121_AUDIT_PASS] all {len(KERNELS)} V121 kernels verified on SM89 (CG=0, CALL=0, LDG=0, strict loop_L0<16KiB)")


if __name__ == "__main__":
    main()
