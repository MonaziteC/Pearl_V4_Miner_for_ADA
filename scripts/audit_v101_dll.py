#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Static ABI, SM89 architecture, ptxas resource, and SASS audit for V101 fp8-payload.dll."""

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


def parse_sass_by_func(sass_text):
    funcs = {}
    cur = None
    for line in sass_text.splitlines():
        m = re.search(r"Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = {
                "total": 0, "QMMA": 0, "IMMA": 0, "HMMA": 0,
                "LDGSTS": 0, "LDSM": 0, "LDG": 0, "BAR": 0, "LDL_STL": 0,
            }
            continue
        if cur is None:
            continue
        if re.match(r"^\s*/\*[0-9a-fA-F]+\*/", line):
            d = funcs[cur]
            d["total"] += 1
            if "QMMA" in line: d["QMMA"] += 1
            if "IMMA" in line: d["IMMA"] += 1
            if "HMMA" in line: d["HMMA"] += 1
            if "LDGSTS" in line: d["LDGSTS"] += 1
            if "LDSM" in line: d["LDSM"] += 1
            if re.search(r"\bLDG\b|\bLDG\.", line): d["LDG"] += 1
            if "BAR.SYNC" in line: d["BAR"] += 1
            if re.search(r"\b(LDL|STL)\b", line): d["LDL_STL"] += 1
    return funcs


def max_cta_sm89(regs, smem, threads=256):
    reg_gran = ((regs + 1) // 2) * 2
    warps_per_cta = threads // 32
    regs_per_cta = reg_gran * 32 * warps_per_cta
    by_regs = 65536 // regs_per_cta if regs_per_cta else 24
    by_warps = 48 // warps_per_cta
    by_smem = 102400 // smem if smem > 0 else 24
    return min(24, by_regs, by_warps, by_smem)


def classify_v101_name(mangled):
    if "v101_scan" in mangled:
        if "Lb0ELb0ELb0E" in mangled: return "V101_A"
        if "Lb0ELb0ELb1E" in mangled: return "V101_A_fb"
        if "Lb0ELb1ELb0E" in mangled: return "V101_A_AHEAD"
        if "Lb0ELb1ELb1E" in mangled: return "V101_A_AHEAD_fb"
        if "Lb1ELb0ELb0E" in mangled: return "V101_B_SP25"
        if "Lb1ELb0ELb1E" in mangled: return "V101_B_SP25_fb"
    if "v101_xray" in mangled:
        return "v101_xray_e5m2" if "Lb1E" in mangled else "v101_xray_319"
    if "v101_pack" in mangled:
        return "v101_pack_a" if "Li1600E" in mangled else "v101_pack_b"
    if "Li319E" in mangled:
        return "CTRL_319"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--v101-ptxas", required=True)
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
        print(f"[V101_AUDIT_ABI] abi={abi_ver} algorithm={algo_ver} sha256={sha256}")
        if abi_ver != 1 or algo_ver != 101:
            raise SystemExit(f"ABI/Algorithm mismatch: abi={abi_ver} algo={algo_ver}")

    elf_list = run(["cuobjdump", "--list-elf", str(dll_path)])
    sms = sorted(set(re.findall(r"sm_[0-9]+", elf_list)))
    print(f"[V101_AUDIT_ELF] architectures={sms}")
    if sms != ["sm_89"]:
        raise SystemExit(f"Expected sm_89 only, got {sms}")

    ptx_v101 = parse_ptxas(pathlib.Path(args.v101_ptxas).read_text(encoding="utf-8", errors="replace"))
    ptx_fb = parse_ptxas(pathlib.Path(args.fallback_ptxas).read_text(encoding="utf-8", errors="replace"))
    all_ptx = {**ptx_fb, **ptx_v101}

    sass_text = run(["cuobjdump", "--dump-sass", str(dll_path)])
    pathlib.Path(args.out_sass).write_text(sass_text, encoding="utf-8")
    sass_map = parse_sass_by_func(sass_text)

    summary = {}
    failures = []

    print("\n=== V101 SM89 STATIC RESOURCE & SASS AUDIT ===")
    print(f"{'KERNEL':<18} | {'REGS':>4} | {'SMEM':>6} | {'CTA':>3} | {'SPILL':>5} | {'INST':>5} | {'QMMA':>4} | {'IMMA':>4} | {'HMMA':>4} | {'LDGSTS':>6} | {'LDSM':>4} | {'LDG':>3} | {'BAR':>3} | {'LDL/STL':>7}")
    print("-" * 124)

    order = [
        "CTRL_319", "V101_A", "V101_A_AHEAD", "V101_B_SP25",
        "V101_A_fb", "V101_A_AHEAD_fb", "V101_B_SP25_fb",
        "v101_pack_a", "v101_pack_b", "v101_xray_319", "v101_xray_e5m2",
    ]
    by_label = {}
    for fn, p in all_ptx.items():
        lbl = classify_v101_name(fn)
        if lbl:
            by_label[lbl] = (fn, p)

    for label in order:
        if label not in by_label:
            continue
        fn, p = by_label[label]
        s = sass_map.get(fn, {})
        cta = max_cta_sm89(p["regs"], p["smem"])
        spills = p["spill_stores"] + p["spill_loads"] + p["stack"]
        print(
            f"{label:<18} | {p['regs']:>4} | {p['smem']:>6} | {cta:>3} | {spills:>5} | "
            f"{s.get('total', 0):>5} | {s.get('QMMA', 0):>4} | {s.get('IMMA', 0):>4} | {s.get('HMMA', 0):>4} | "
            f"{s.get('LDGSTS', 0):>6} | {s.get('LDSM', 0):>4} | {s.get('LDG', 0):>3} | {s.get('BAR', 0):>3} | {s.get('LDL_STL', 0):>7}"
        )
        summary[label] = {"mangled": fn, "ptxas": p, "sass": s, "max_cta_sm89": cta}

        if label in ("V101_A", "V101_A_AHEAD", "V101_B_SP25"):
            if spills != 0:
                failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0:
                failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("HMMA", 0) != 0:
                failures.append(f"{label}: unexpected HMMA ({s.get('HMMA')})")
            if s.get("QMMA", 0) != 4:
                failures.append(f"{label}: expected 4 QMMA, got {s.get('QMMA')}")
            if s.get("IMMA", 0) != 12:
                failures.append(f"{label}: expected 12 IMMA, got {s.get('IMMA')}")
            if cta < 3:
                failures.append(f"{label}: occupancy {cta} < 3 CTAs/SM")
        elif label in ("v101_pack_a", "v101_pack_b"):
            if spills != 0:
                failures.append(f"{label}: packer has spill/stack ({p})")

    for req in ("CTRL_319", "V101_A", "V101_A_AHEAD", "V101_B_SP25", "v101_pack_a", "v101_pack_b", "v101_xray_319", "v101_xray_e5m2"):
        if req not in summary:
            failures.append(f"Missing required kernel: {req}")

    report = {
        "dll_sha256": sha256, "abi": abi_ver, "algorithm": algo_ver,
        "architectures": sms, "kernels": summary, "failures": failures,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        print("\n[V101_AUDIT_FAIL] Violations detected:")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)

    print("\n[V101_AUDIT_PASS] All SM89 resource, zero-spill, 3-CTA, 4xQMMA + 12xIMMA + 0xHMMA gates PASSED!")


if __name__ == "__main__":
    main()
