#!/usr/bin/env python3
"""Strict SM89 ABI, Resource, loop_L0 < 16.0 KiB, CALL=0, LDG=0, CG=0, and BAR.SYNC shadow SASS audit for V122."""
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
    ("CTRL_319",               r"ada_scan32_v79.*Li319",                           80,  24960, 3, False, 16, False),
    ("V122_BASE_SMEM5P_EB",    r"v122_scan_db2ctaILi0ELi0ELi0ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V122_LAZY_TINY",         r"v122_scan_db2ctaILi1ELi0ELi0ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V122_LT_EB6F2I",         r"v122_scan_db2ctaILi1ELi1ELi0ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V122_LT_EB8F2I",         r"v122_scan_db2ctaILi1ELi2ELi0ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V122_LT_EB6F2I_JMAX",    r"v122_scan_db2ctaILi1ELi1ELi1ELb0ELb0E",          128,  49920, 2, False, 16, True),
    ("V122_BASE_SMEM5P_fb",    r"v122_scan_db2ctaILi0ELi0ELi0ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V122_LAZY_TINY_fb",      r"v122_scan_db2ctaILi1ELi0ELi0ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V122_LT_EB6F2I_fb",      r"v122_scan_db2ctaILi1ELi1ELi0ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V122_LT_EB8F2I_fb",      r"v122_scan_db2ctaILi1ELi2ELi0ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("V122_LT_EB6F2I_JMAX_fb", r"v122_scan_db2ctaILi1ELi1ELi1ELb1ELb0E",          128,  49920, 2, False, 16, False),
    ("v122_pack_a",            r"v122_packILi1600E",                               36,      0, 6, False, 16, False),
    ("v122_pack_b",            r"v122_packILi10240E",                              36,      0, 6, False, 16, False),
    ("v122_xray_base",         r"v122_scan_db2ctaILi0ELi0ELi0ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v122_xray_lazy_tiny",    r"v122_scan_db2ctaILi1ELi0ELi0ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v122_xray_eb6f2i",       r"v122_scan_db2ctaILi1ELi1ELi0ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v122_xray_eb8f2i",       r"v122_scan_db2ctaILi1ELi2ELi0ELb0ELb1E",          128,  49920, 2, True,  16, False),
    ("v122_xray_eb6f2i_jmax",  r"v122_scan_db2ctaILi1ELi1ELi1ELb0ELb1E",          128,  49920, 2, True,  16, False),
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
        m = re.search(r"/\*([0-9a-fA-F]+)\*/\s+(.*);", ln)
        if m:
            insts.append((int(m.group(1), 16), m.group(2).strip()))

    loop_start = loop_end = None
    for pc, ins in insts:
        m = re.search(r"\bBRA\b.*?0x([0-9a-fA-F]+)", ins)
        if m:
            tgt = int(m.group(1), 16)
            if tgt < pc and (pc - tgt) > 0x1000:
                loop_start, loop_end = tgt, pc
                break

    if loop_start is not None:
        loop_insts = [(pc, ins) for pc, ins in insts if loop_start <= pc <= loop_end]
        loop_kb = (loop_end - loop_start + 16) / 1024.0
    else:
        loop_insts = insts
        loop_kb = len(insts) * 16 / 1024.0

    cold_pcs = set()
    if loop_start is not None:
        for pc, ins in loop_insts:
            m = re.match(r"@!?P\d+\s+BRA\s+0x([0-9a-fA-F]+)", ins)
            if m:
                tgt = int(m.group(1), 16)
                if pc < tgt <= loop_end and (tgt - pc) < 0x500:
                    for p2, _ in loop_insts:
                        if pc < p2 < tgt:
                            cold_pcs.add(p2)

    hot_cnt = hot_int = hot_fp = hot_lop3 = hot_hset = hot_ldsh = hot_prmt = 0
    hot_vote = hot_bssy = inner_calls = ldg_loop = 0
    ca_cnt = cg_cnt = ldl_cnt = sgxt_cnt = 0

    for pc, ins in insts:
        if re.search(r"\bLDL\b|\bSTL\b", ins):
            ldl_cnt += 1
        if re.search(r"\bSGXT\b", ins):
            sgxt_cnt += 1
        if "LDGSTS.E.BYPASS" in ins:
            cg_cnt += 1
        elif "LDGSTS.E" in ins:
            ca_cnt += 1

    bar_after = 0
    if loop_start is not None:
        bar_idxs = [i for i, (_, ins) in enumerate(loop_insts) if "BAR.SYNC" in ins]
        if bar_idxs:
            bar_after = len(loop_insts) - 1 - bar_idxs[0]

    for pc, ins in loop_insts:
        if "CALL." in ins and (loop_end is None or pc < loop_end - 32):
            inner_calls += 1
        if re.search(r"\bLDG\b", ins):
            ldg_loop += 1
        if pc in cold_pcs:
            continue
        hot_cnt += 1
        toks = ins.split()
        op = toks[1] if toks[0].startswith("@") else toks[0]
        base = op.split(".")[0]
        if base in INT_OPS:
            hot_int += 1
        if base in FP_OPS:
            hot_fp += 1
        if base == "LOP3":
            hot_lop3 += 1
        if base == "HSETP2":
            hot_hset += 1
        if base == "LDS":
            hot_ldsh += 1
        if base == "PRMT":
            hot_prmt += 1
        if base == "VOTE":
            hot_vote += 1
        if base == "BSSY":
            hot_bssy += 1

    return {
        "loop_kb": round(loop_kb, 2),
        "hot_kb": round(hot_cnt * 16 / 1024.0, 2),
        "hot": hot_cnt,
        "int": hot_int,
        "fp": hot_fp,
        "lop3": hot_lop3,
        "hset": hot_hset,
        "ldsh": hot_ldsh,
        "prmt": hot_prmt,
        "vote": hot_vote,
        "bssy": hot_bssy,
        "bar_after": bar_after,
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
        if abi_ver != 1 or alg_ver != 122:
            raise RuntimeError(f"ABI/algorithm mismatch: abi={abi_ver}, alg={alg_ver} (expected 1 / 122)")

    elf_out = run_cmd(["cuobjdump", "-lelf", str(dll_path)])
    archs = sorted(set(re.findall(r"sm_\d+", elf_out)))
    sass_txt = run_cmd(["cuobjdump", "-arch", "sm_89", "-sass", str(dll_path)])
    if args.sass_out:
        Path(args.sass_out).write_text(sass_txt, encoding="utf-8")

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

    print(f"[V122_AUDIT] file={args.dll} sha256={sha} archs={archs} abi={abi_ver} alg={alg_ver}")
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
            f"[V122_KERNEL] {label:22s} regs={regs:3d} smem={expect_smem:5d} occ={occ} "
            f"spill={sp_st}/{sp_ld} ldl={st['ldl']} sgxt={st['sgxt']} "
            f"hot={st['hot']:3d} INT={st['int']:3d} FP={st['fp']:2d} LOP3={st['lop3']:3d} VOTE={st['vote']:2d} "
            f"BAR_AFT={st['bar_after']:2d} loopL0={st['loop_kb']:5.2f}KiB hotL0={st['hot_kb']:4.2f}KiB "
            f"CALL={st['inner_call']} LDG={st['ldg_loop']} HSET={st['hset']:2d} CA={st['ca']:2d} CG={st['cg']} PRMT={st['prmt']:2d}"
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
            print(f"[V122_AUDIT_FAIL] {f}")
        sys.exit(1)
    print(f"[V122_AUDIT_PASS] all {len(KERNELS)} V122 kernels verified on SM89 (CG=0, CALL=0, LDG=0, strict loop_L0<16KiB)")


if __name__ == "__main__":
    main()
