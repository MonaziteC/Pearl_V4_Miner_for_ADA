#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Static ABI, SM89 architecture, exact SM89 occupancy (+1024 B reserved), L0 I-Cache K32-loop size, IMAD.WIDE/I2FP/FMUL, and SASS audit for V111 fp8-payload.dll."""

import argparse
import ctypes
import hashlib
import json
import pathlib
import re
import subprocess
import sys


def run(cmd):
    return subprocess.run(
        cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300
    ).stdout


def parse_ptxas(text):
    funcs = {}
    cur = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            funcs[cur] = {"regs": 0, "smem": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0}
            continue
        if cur is None:
            continue
        m_st = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_st:
            funcs[cur]["stack"] = int(m_st.group(1))
            funcs[cur]["spill_stores"] = int(m_st.group(2))
            funcs[cur]["spill_loads"] = int(m_st.group(3))
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_rg:
            funcs[cur]["regs"] = int(m_rg.group(1))
            m_sm = re.search(r"(\d+) bytes smem", line)
            if m_sm:
                funcs[cur]["smem"] = int(m_sm.group(1))
    return funcs


SASS_OP_RE = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(?:@!?(?:U?P\d+|PT)\s+)?([A-Z0-9_]+)(.*)")
BRA_TGT_RE = re.compile(r"0x([0-9a-fA-F]+)")


def parse_sass_by_func(sass_text):
    funcs = {}
    cur = None
    keys = (
        "total", "k32_loop_insts", "QMMA", "IMMA", "HMMA", "LDGSTS", "LDSM", "LDS", "LDS128",
        "BAR", "LDL_STL", "SGXT", "BRA", "VOTE", "PRMT",
        "IMAD_WIDE", "I2FP", "FMUL", "FFMA",
        "k32_hot_insts", "k32_hot_l0_lines",
    )
    inst_lists = {}
    for line in sass_text.splitlines():
        m = re.search(r"Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = {k: 0 for k in keys}
            inst_lists[cur] = []
            continue
        if cur is None:
            continue
        mo = SASS_OP_RE.match(line)
        if mo:
            pc = int(mo.group(1), 16)
            op = mo.group(2)
            rest = mo.group(3)
            d = funcs[cur]
            d["total"] += 1
            inst_lists[cur].append((pc, op, line))
            if op == "QMMA": d["QMMA"] += 1
            elif op == "IMMA": d["IMMA"] += 1
            elif op == "HMMA": d["HMMA"] += 1
            elif op == "LDGSTS": d["LDGSTS"] += 1
            elif op == "LDSM": d["LDSM"] += 1
            elif op == "LDS":
                d["LDS"] += 1
                if ".128" in rest:
                    d["LDS128"] += 1
            elif op == "BAR" and "BAR.SYNC" in line: d["BAR"] += 1
            elif op in ("LDL", "STL"): d["LDL_STL"] += 1
            elif op == "SGXT": d["SGXT"] += 1
            elif op == "PRMT": d["PRMT"] += 1
            elif op == "IMAD" and ".WIDE" in rest: d["IMAD_WIDE"] += 1
            elif op == "I2FP": d["I2FP"] += 1
            elif op == "FMUL": d["FMUL"] += 1
            elif op == "FFMA": d["FFMA"] += 1
            elif op == "BRA":
                d["BRA"] += 1
                mt = BRA_TGT_RE.search(rest)
                if mt:
                    tgt = int(mt.group(1), 16)
                    if tgt < pc:
                        span_insts = (pc - tgt) // 16 + 1
                        if span_insts > d["k32_loop_insts"]:
                            d["k32_loop_insts"] = span_insts
            elif op == "VOTE": d["VOTE"] += 1
    for fn, ins in inst_lists.items():
        d = funcs[fn]
        ks = ke = 0
        best_span = 0
        for pc, op, ln in ins:
            if op == "BRA":
                mt = BRA_TGT_RE.search(ln)
                if mt:
                    tgt = int(mt.group(1), 16)
                    if tgt < pc and (pc - tgt) > 0x1800 and (pc - tgt) > best_span:
                        best_span = pc - tgt
                        ks, ke = tgt, pc
        if best_span == 0:
            continue
        loop = [(pc, op, ln) for pc, op, ln in ins if ks <= pc <= ke]
        pc_to_i = {pc: i for i, (pc, _, _) in enumerate(loop)}
        cold = set()
        for i, (pc, op, ln) in enumerate(loop):
            if op == "BRA":
                mt = BRA_TGT_RE.search(ln)
                if mt:
                    tgt = int(mt.group(1), 16)
                    if ks <= tgt < pc and (pc - tgt) < 0x500 and tgt in pc_to_i:
                        for j in range(pc_to_i[tgt], i + 1):
                            cold.add(loop[j][0])
                    elif pc < tgt <= ke and (tgt - pc) < 0x800 and tgt in pc_to_i and "@" in ln:
                        span = loop[i + 1:pc_to_i[tgt]]
                        st = "\n".join(x[2] for x in span)
                        if any(k in st for k in ("LDS.U8", "0x3bff", "0x2800")):
                            for x in span:
                                cold.add(x[0])
        hot_pcs = [pc for pc, _, _ in loop if pc not in cold]
        d["k32_hot_insts"] = len(hot_pcs)
        d["k32_hot_l0_lines"] = len(set(pc >> 7 for pc in hot_pcs))
        d["k32_imad_wide"] = sum(1 for _, op, ln in loop if op == "IMAD" and ".WIDE" in ln)
        d["k32_i2fp"] = sum(1 for _, op, _ in loop if op == "I2FP")
        d["k32_fmul"] = sum(1 for _, op, _ in loop if op == "FMUL")
    return funcs


def max_cta_sm89(regs, smem, threads=256):
    reg_gran = ((regs + 7) // 8) * 8 if regs > 0 else 0
    warps_per_cta = threads // 32
    regs_per_cta = reg_gran * 32 * warps_per_cta
    by_regs = 65536 // regs_per_cta if regs_per_cta else 24
    by_warps = 48 // warps_per_cta
    smem_alloc = ((smem + 1024 + 127) // 128) * 128
    by_smem = 102400 // smem_alloc
    return min(24, by_regs, by_warps, by_smem)


def classify_v111_name(mangled):
    if "v111_scan_3cta" in mangled:
        if "Li0ELb0ELb0E" in mangled: return "V111_BASE_P8HOIST"
        if "Li0ELb1ELb0E" in mangled: return "V111_BASE_P8H_fb"
        if "Li1ELb0ELb0E" in mangled: return "V111_I32_END"
        if "Li1ELb1ELb0E" in mangled: return "V111_I32_END_fb"
        if "Li2ELb0ELb0E" in mangled: return "V111_AHEAD3CTA"
        if "Li0ELb0ELb1E" in mangled: return "v111_xray_base"
        if "Li1ELb0ELb1E" in mangled: return "v111_xray_i32"
        if "Li2ELb0ELb1E" in mangled: return "v111_xray_ahead"
    if "v111_scan_b2x_128x64" in mangled:
        if "Lb0ELb0E" in mangled: return "V111_B2X_128x64"
        if "Lb1ELb0E" in mangled: return "V111_B2X_128x64_fb"
        if "Lb0ELb1E" in mangled: return "v111_xray_b2x"
    if "v111_scan_e5m2_db2cta" in mangled:
        if "Lb0ELb0E" in mangled: return "V111_E5M2_DB2CTA"
        if "Lb1ELb0E" in mangled: return "V111_E5M2_DB2_fb"
        if "Lb0ELb1E" in mangled: return "v111_xray_db2"
    if "v111_pack" in mangled:
        if "Li1600E"  in mangled: return "v111_pack_a"
        if "Li10240E" in mangled: return "v111_pack_b"
    if "Li319E" in mangled:
        return "CTRL_319"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--v111-ptxas", required=True)
    ap.add_argument("--fallback-ptxas", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-sass", required=True)
    args = ap.parse_args()

    dll_path = pathlib.Path(args.dll).resolve()
    sha256 = hashlib.sha256(dll_path.read_bytes()).hexdigest()

    abi_ver = algo_ver = None
    if sys.platform == "win32":
        dll = ctypes.CDLL(str(dll_path))
        abi_fn = dll.pm_payload_abi_version
        algo_fn = dll.pm_payload_algorithm_version
        abi_fn.restype = algo_fn.restype = ctypes.c_uint
        abi_fn.argtypes = algo_fn.argtypes = []
        abi_ver = int(abi_fn())
        algo_ver = int(algo_fn())
        assert dll.pm_payload_run, "missing pm_payload_run export"
        print(f"[V111_AUDIT_ABI] abi={abi_ver} algorithm={algo_ver} sha256={sha256}")
        if abi_ver != 1 or algo_ver != 111:
            raise SystemExit(f"ABI/Algorithm mismatch: abi={abi_ver} algo={algo_ver}")

    elf_list = run(["cuobjdump", "--list-elf", str(dll_path)])
    sms = sorted(set(re.findall(r"sm_[0-9]+", elf_list)))
    print(f"[V111_AUDIT_ELF] architectures={sms}")
    if sms != ["sm_89"]:
        raise SystemExit(f"Expected sm_89 only, got {sms}")

    ptx_v111 = parse_ptxas(pathlib.Path(args.v111_ptxas).read_text(encoding="utf-8", errors="replace"))
    ptx_fb = parse_ptxas(pathlib.Path(args.fallback_ptxas).read_text(encoding="utf-8", errors="replace"))
    all_ptx = {**ptx_fb, **ptx_v111}

    sass_text = run(["cuobjdump", "--dump-sass", str(dll_path)])
    pathlib.Path(args.out_sass).write_text(sass_text, encoding="utf-8")
    sass_map = parse_sass_by_func(sass_text)

    summary = {}
    failures = []

    print("\n=== V111 SM89 STATIC RESOURCE, L0 I-CACHE & SASS AUDIT ===")
    print(
        f"{'KERNEL':<18} | {'REGS':>4} | {'SMEM':>5} | {'CTA':>3} | {'SPILL':>5} | {'INST':>5} | "
        f"{'K32LP':>5} | {'L0HOT':>5} | {'IMADW':>5} | {'I2FP':>4} | {'FMUL':>4} | {'LDS128':>6} | "
        f"{'BAR':>3} | {'PRMT':>4} | {'SGXT':>4} | {'LDL/STL':>7}"
    )
    print("-" * 150)

    e5m2_prod = ("V111_BASE_P8HOIST", "V111_I32_END", "V111_B2X_128x64", "V111_E5M2_DB2CTA")
    e5m2_fb   = ("V111_BASE_P8H_fb",  "V111_I32_END_fb", "V111_B2X_128x64_fb", "V111_E5M2_DB2_fb")
    packers   = ("v111_pack_a", "v111_pack_b")
    xrays     = ("v111_xray_base", "v111_xray_i32", "v111_xray_b2x", "v111_xray_db2", "v111_xray_ahead")

    order = (
        ["CTRL_319"]
        + list(e5m2_prod) + list(e5m2_fb) + ["V111_AHEAD3CTA"]
        + list(packers) + list(xrays)
    )

    by_label = {}
    for fn, p in all_ptx.items():
        lbl = classify_v111_name(fn)
        if lbl:
            by_label[lbl] = (fn, p)

    dyn_smem_map = {
        "V111_E5M2_DB2CTA": 49920,
        "V111_E5M2_DB2_fb": 49920,
        "v111_xray_db2":    49920,
    }
    min_cta_map = {
        "V111_BASE_P8HOIST": 3, "V111_BASE_P8H_fb": 3,
        "V111_I32_END":      3, "V111_I32_END_fb":  3,
        "V111_B2X_128x64":   2, "V111_B2X_128x64_fb": 2,
        "V111_E5M2_DB2CTA":  2, "V111_E5M2_DB2_fb": 2,
        "V111_AHEAD3CTA":    3,
    }

    for label in order:
        if label not in by_label:
            continue
        fn, p = by_label[label]
        s = sass_map.get(fn, {})
        total_smem = p["smem"] + dyn_smem_map.get(label, 0)
        cta = max_cta_sm89(p["regs"], total_smem)
        spills = p["spill_stores"] + p["spill_loads"] + p["stack"]
        k32_insts = s.get("k32_loop_insts", 0)
        k32_kib = (k32_insts * 16.0) / 1024.0
        hot_lines = s.get("k32_hot_l0_lines", 0)
        hot_kib = (hot_lines * 128.0) / 1024.0
        k32_iw = s.get("k32_imad_wide", s.get("IMAD_WIDE", 0))
        k32_i2f = s.get("k32_i2fp", s.get("I2FP", 0))
        k32_fmul = s.get("k32_fmul", s.get("FMUL", 0))
        print(
            f"{label:<18} | {p['regs']:>4} | {total_smem:>5} | {cta:>3} | {spills:>5} | "
            f"{s.get('total', 0):>5} | {k32_insts:>5} | {hot_kib:>5.2f} | {k32_iw:>5} | "
            f"{k32_i2f:>4} | {k32_fmul:>4} | {s.get('LDS128', 0):>6} | "
            f"{s.get('BAR', 0):>3} | {s.get('PRMT', 0):>4} | {s.get('SGXT', 0):>4} | {s.get('LDL_STL', 0):>7}"
        )
        summary[label] = {
            "mangled": fn, "ptxas": p, "total_smem": total_smem, "sass": s,
            "k32_loop_kib": round(k32_kib, 3),
            "k32_hot_l0_kib": round(hot_kib, 3),
            "max_cta_sm89": cta,
        }

        if label == "V111_AHEAD3CTA":
            if spills != 0: failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0: failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("HMMA", 0) != 8: failures.append(f"{label}: expected 8 HMMA, got {s.get('HMMA')}")
            if s.get("IMMA", 0) != 12: failures.append(f"{label}: expected 12 IMMA, got {s.get('IMMA')}")
            if cta < 3: failures.append(f"{label}: occupancy {cta} < 3 CTAs/SM")
            if k32_insts >= 1024: failures.append(f"{label}: K32 loop {k32_insts} >= 1024")
        elif label in e5m2_prod or label in e5m2_fb:
            if spills != 0: failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0: failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("HMMA", 0) != 0: failures.append(f"{label}: unexpected HMMA ({s.get('HMMA')})")
            if s.get("SGXT", 0) != 0: failures.append(f"{label}: expected 0 SGXT, got {s.get('SGXT')}")
            need_cta = min_cta_map[label]
            if cta < need_cta: failures.append(f"{label}: occupancy {cta} < {need_cta} CTAs/SM")
            if label in ("V111_BASE_P8HOIST", "V111_I32_END", "V111_E5M2_DB2CTA", "V111_B2X_128x64"):
                if s.get("QMMA", 0) != 4: failures.append(f"{label}: expected 4 QMMA, got {s.get('QMMA')}")
                if s.get("IMMA", 0) != 12: failures.append(f"{label}: expected 12 IMMA, got {s.get('IMMA')}")
                if s.get("PRMT", 0) > 16: failures.append(f"{label}: PRMT={s.get('PRMT')} > 16")
                if hot_lines > 128: failures.append(f"{label}: hot L0 footprint {hot_lines} lines ({hot_kib:.2f} KiB) > 16.00 KiB")
            if label in ("V111_I32_END", "V111_E5M2_DB2CTA", "V111_B2X_128x64"):
                if k32_iw > 18:
                    failures.append(f"{label}: expected K32 IMAD_WIDE <= 18 (I32_END), got {k32_iw}")
                if k32_i2f > 16:
                    failures.append(f"{label}: expected K32 I2FP <= 16 (I32_END), got {k32_i2f}")
                if k32_fmul < 16:
                    failures.append(f"{label}: expected K32 FMUL >= 16 (I32_END), got {k32_fmul}")
            if label == "V111_E5M2_DB2CTA":
                if s.get("LDS128", 0) != 10:
                    failures.append(f"{label}: expected 10 LDS.128 (HOIST=2), got {s.get('LDS128')}")
        elif label in packers:
            if spills != 0: failures.append(f"{label}: packer has spill/stack ({p})")

    for req in order:
        if req not in summary:
            failures.append(f"Missing required kernel: {req}")

    report = {
        "dll_sha256": sha256, "abi": abi_ver, "algorithm": algo_ver,
        "architectures": sms, "kernels": summary, "failures": failures,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        print("\n[V111_AUDIT_FAIL] Violations detected:")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)

    print("\n[V111_AUDIT_PASS] All V111 SM89 resource, zero-spill, I32_END, B2X_128x64 & E5M2_DB2CTA gates PASSED!")


if __name__ == "__main__":
    main()
