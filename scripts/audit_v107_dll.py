#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Static ABI, SM89 architecture, exact SM89 occupancy (+1024 B reserved), L0 I-Cache K32-loop size, and SASS audit for V107 fp8-payload.dll."""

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
        "total", "k32_loop_insts", "QMMA", "IMMA", "HMMA", "LDGSTS", "LDSM", "LDS", "LDS128", "LDG",
        "BAR", "LDL_STL", "SGXT", "BRA", "BSSY", "VOTE",
    )
    for line in sass_text.splitlines():
        m = re.search(r"Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = {k: 0 for k in keys}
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
            if op == "QMMA": d["QMMA"] += 1
            elif op == "IMMA": d["IMMA"] += 1
            elif op == "HMMA": d["HMMA"] += 1
            elif op == "LDGSTS": d["LDGSTS"] += 1
            elif op == "LDSM": d["LDSM"] += 1
            elif op == "LDS":
                d["LDS"] += 1
                if ".128" in rest:
                    d["LDS128"] += 1
            elif op == "LDG": d["LDG"] += 1
            elif op == "BAR" and "BAR.SYNC" in line: d["BAR"] += 1
            elif op in ("LDL", "STL"): d["LDL_STL"] += 1
            elif op == "SGXT": d["SGXT"] += 1
            elif op == "BRA":
                d["BRA"] += 1
                mt = BRA_TGT_RE.search(rest)
                if mt:
                    tgt = int(mt.group(1), 16)
                    if tgt < pc:
                        span_insts = (pc - tgt) // 16 + 1
                        if span_insts > d["k32_loop_insts"]:
                            d["k32_loop_insts"] = span_insts
            elif op == "BSSY": d["BSSY"] += 1
            elif op == "VOTE": d["VOTE"] += 1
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


def classify_v107_name(mangled):
    # v107_scan_3cta<bool USE_E5M2, bool HOIST2, bool USE_LDSMX4, bool COUNT_FB, bool XRAY>
    if "v107_scan_3cta" in mangled:
        if "Lb1ELb0ELb0ELb0ELb0E" in mangled: return "V107_BASE_P8HOIST"
        if "Lb1ELb0ELb0ELb1ELb0E" in mangled: return "V107_BASE_P8H_fb"
        if "Lb1ELb1ELb0ELb0ELb0E" in mangled: return "V107_HOIST2"
        if "Lb1ELb1ELb0ELb1ELb0E" in mangled: return "V107_HOIST2_fb"
        if "Lb1ELb0ELb1ELb0ELb0E" in mangled: return "V107_LDSMX4"
        if "Lb1ELb0ELb1ELb1ELb0E" in mangled: return "V107_LDSMX4_fb"
        if "Lb1ELb1ELb1ELb0ELb0E" in mangled: return "V107_HOIST2_X4"
        if "Lb1ELb1ELb1ELb1ELb0E" in mangled: return "V107_HOIST2_X4_fb"
        if "Lb0ELb0ELb0ELb0ELb0E" in mangled: return "V107_AHEAD3CTA"
        if "Lb1ELb0ELb0ELb0ELb1E" in mangled: return "v107_xray_base"
        if "Lb1ELb1ELb0ELb0ELb1E" in mangled: return "v107_xray_hoist2"
        if "Lb1ELb0ELb1ELb0ELb1E" in mangled: return "v107_xray_ldsmx4"
        if "Lb1ELb1ELb1ELb0ELb1E" in mangled: return "v107_xray_hoist2_x4"
        if "Lb0ELb0ELb0ELb0ELb1E" in mangled: return "v107_xray_ahead"
    if "v107_pack" in mangled:
        return "v107_pack_a" if "Li1600E" in mangled else "v107_pack_b"
    if "Li319E" in mangled:
        return "CTRL_319"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--v107-ptxas", required=True)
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
        print(f"[V107_AUDIT_ABI] abi={abi_ver} algorithm={algo_ver} sha256={sha256}")
        if abi_ver != 1 or algo_ver != 107:
            raise SystemExit(f"ABI/Algorithm mismatch: abi={abi_ver} algo={algo_ver}")

    elf_list = run(["cuobjdump", "--list-elf", str(dll_path)])
    sms = sorted(set(re.findall(r"sm_[0-9]+", elf_list)))
    print(f"[V107_AUDIT_ELF] architectures={sms}")
    if sms != ["sm_89"]:
        raise SystemExit(f"Expected sm_89 only, got {sms}")

    ptx_v107 = parse_ptxas(pathlib.Path(args.v107_ptxas).read_text(encoding="utf-8", errors="replace"))
    ptx_fb = parse_ptxas(pathlib.Path(args.fallback_ptxas).read_text(encoding="utf-8", errors="replace"))
    all_ptx = {**ptx_fb, **ptx_v107}

    sass_text = run(["cuobjdump", "--dump-sass", str(dll_path)])
    pathlib.Path(args.out_sass).write_text(sass_text, encoding="utf-8")
    sass_map = parse_sass_by_func(sass_text)

    summary = {}
    failures = []

    print("\n=== V107 SM89 STATIC RESOURCE, L0 I-CACHE & SASS AUDIT ===")
    print(
        f"{'KERNEL':<20} | {'REGS':>4} | {'SMEM':>5} | {'CTA':>3} | {'SPILL':>5} | {'INST':>5} | "
        f"{'K32LP':>5} | {'KiB':>5} | {'QMMA':>4} | {'IMMA':>4} | {'HMMA':>4} | {'LDSM':>4} | "
        f"{'LDS128':>6} | {'SGXT':>4} | {'VOTE':>4} | {'LDL/STL':>7}"
    )
    print("-" * 148)

    e5m2_prod = ("V107_BASE_P8HOIST", "V107_HOIST2", "V107_LDSMX4", "V107_HOIST2_X4")
    e5m2_fb = ("V107_BASE_P8H_fb", "V107_HOIST2_fb", "V107_LDSMX4_fb", "V107_HOIST2_X4_fb")
    packers = ("v107_pack_a", "v107_pack_b")
    xrays = ("v107_xray_base", "v107_xray_hoist2", "v107_xray_ldsmx4", "v107_xray_hoist2_x4", "v107_xray_ahead")

    order = (
        ["CTRL_319"]
        + list(e5m2_prod) + list(e5m2_fb) + ["V107_AHEAD3CTA"]
        + list(packers) + list(xrays)
    )

    by_label = {}
    for fn, p in all_ptx.items():
        lbl = classify_v107_name(fn)
        if lbl:
            by_label[lbl] = (fn, p)

    expected_ldsm = {
        "V107_BASE_P8HOIST": 20, "V107_BASE_P8H_fb": 20,
        "V107_HOIST2": 20,       "V107_HOIST2_fb": 20,
        "V107_LDSMX4": 12,       "V107_LDSMX4_fb": 12,
        "V107_HOIST2_X4": 14,    "V107_HOIST2_X4_fb": 14,
    }
    expected_lds128 = {
        "V107_BASE_P8HOIST": 13, "V107_BASE_P8H_fb": 13,
        "V107_HOIST2": 10,       "V107_HOIST2_fb": 10,
        "V107_LDSMX4": 13,       "V107_LDSMX4_fb": 13,
        "V107_HOIST2_X4": 10,    "V107_HOIST2_X4_fb": 10,
    }

    for label in order:
        if label not in by_label:
            continue
        fn, p = by_label[label]
        s = sass_map.get(fn, {})
        cta = max_cta_sm89(p["regs"], p["smem"])
        spills = p["spill_stores"] + p["spill_loads"] + p["stack"]
        k32_insts = s.get("k32_loop_insts", 0)
        k32_kib = (k32_insts * 16.0) / 1024.0
        print(
            f"{label:<20} | {p['regs']:>4} | {p['smem']:>5} | {cta:>3} | {spills:>5} | "
            f"{s.get('total', 0):>5} | {k32_insts:>5} | {k32_kib:>5.2f} | {s.get('QMMA', 0):>4} | "
            f"{s.get('IMMA', 0):>4} | {s.get('HMMA', 0):>4} | {s.get('LDSM', 0):>4} | "
            f"{s.get('LDS128', 0):>6} | {s.get('SGXT', 0):>4} | {s.get('VOTE', 0):>4} | {s.get('LDL_STL', 0):>7}"
        )
        summary[label] = {
            "mangled": fn, "ptxas": p, "sass": s,
            "k32_loop_kib": round(k32_kib, 3), "max_cta_sm89": cta,
        }

        if label == "V107_AHEAD3CTA":
            if spills != 0: failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0: failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("HMMA", 0) != 8: failures.append(f"{label}: expected 8 HMMA, got {s.get('HMMA')}")
            if s.get("IMMA", 0) != 12: failures.append(f"{label}: expected 12 IMMA, got {s.get('IMMA')}")
            if s.get("QMMA", 0) != 0: failures.append(f"{label}: unexpected QMMA ({s.get('QMMA')})")
            if s.get("VOTE", 0) != 0: failures.append(f"{label}: unexpected VOTE ({s.get('VOTE')})")
            if cta < 3: failures.append(f"{label}: occupancy {cta} < 3 CTAs/SM")
            if k32_insts >= 1024: failures.append(f"{label}: K32 loop {k32_insts} insts ({k32_kib:.2f} KiB) >= 16 KiB")
        elif label in e5m2_prod or label in e5m2_fb:
            if spills != 0: failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0: failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("QMMA", 0) != 4: failures.append(f"{label}: expected 4 QMMA, got {s.get('QMMA')}")
            if s.get("IMMA", 0) != 12: failures.append(f"{label}: expected 12 IMMA, got {s.get('IMMA')}")
            if s.get("HMMA", 0) != 0: failures.append(f"{label}: unexpected HMMA ({s.get('HMMA')})")
            if s.get("LDSM", 0) != expected_ldsm[label]:
                failures.append(f"{label}: expected {expected_ldsm[label]} LDSM, got {s.get('LDSM')}")
            if s.get("LDS128", 0) != expected_lds128[label]:
                failures.append(f"{label}: expected {expected_lds128[label]} LDS.128, got {s.get('LDS128')}")
            if s.get("SGXT", 0) != 0: failures.append(f"{label}: expected 0 SGXT, got {s.get('SGXT')}")
            if s.get("VOTE", 0) != 1: failures.append(f"{label}: expected single-site VOTE=1, got {s.get('VOTE')}")
            if cta < 3: failures.append(f"{label}: occupancy {cta} < 3 CTAs/SM")
            if label in e5m2_prod and k32_insts >= 1024:
                failures.append(f"{label}: K32 loop {k32_insts} insts ({k32_kib:.2f} KiB) >= 16 KiB L0 I-Cache")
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
        print("\n[V107_AUDIT_FAIL] Violations detected:")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)

    print("\n[V107_AUDIT_PASS] All V107 SM89 resource, zero-spill, 3-CTA, 0-SGXT, single-VOTE, <16 KiB L0 I-Cache, LDSM.X4, and Dual-Hoist gates PASSED!")


if __name__ == "__main__":
    main()
