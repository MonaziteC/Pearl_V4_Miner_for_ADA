#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Static ABI, architecture, ptxas resource, and SASS audit for V100 SM89 fp8-payload.dll."""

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
    """Parse nvcc -Xptxas=-v output into per-function resource dicts."""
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
    """Split cuobjdump --dump-sass output into per-function instruction counts."""
    funcs = {}
    cur = None
    for line in sass_text.splitlines():
        m = re.search(r"Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = {
                "total": 0,
                "QMMA": 0,
                "IMMA": 0,
                "HMMA": 0,
                "LDGSTS": 0,
                "LDSM": 0,
                "BAR": 0,
                "LDL_STL": 0,
                "BRA": 0,
            }
            continue
        if cur is None:
            continue
        if re.match(r"^\s*/\*[0-9a-fA-F]+\*/", line):
            d = funcs[cur]
            d["total"] += 1
            if "QMMA" in line:
                d["QMMA"] += 1
            if "IMMA" in line:
                d["IMMA"] += 1
            if "HMMA" in line:
                d["HMMA"] += 1
            if "LDGSTS" in line:
                d["LDGSTS"] += 1
            if "LDSM" in line:
                d["LDSM"] += 1
            if "BAR.SYNC" in line:
                d["BAR"] += 1
            if re.search(r"\b(LDL|STL)\b", line):
                d["LDL_STL"] += 1
            if re.search(r"\bBRA\b", line):
                d["BRA"] += 1
    return funcs


def max_cta_sm89(regs, smem, threads=256):
    # SM89 Ada: 65536 regs/SM, 48 warps/SM, 24 CTAs/SM, up to 100 KiB SMEM/SM (102400 B)
    reg_gran = ((regs + 1) // 2) * 2
    warps_per_cta = threads // 32
    regs_per_cta = reg_gran * 32 * warps_per_cta
    by_regs = 65536 // regs_per_cta if regs_per_cta else 24
    by_warps = 48 // warps_per_cta
    by_smem = 102400 // smem if smem > 0 else 24
    return min(24, by_regs, by_warps, by_smem)


def classify_v100_name(mangled):
    if "v100_scan_p1" in mangled:
        if "Lb0ELb0ELb0E" in mangled:
            return "V100_P1"
        if "Lb1ELb1ELb0E" in mangled:
            return "V100_P1_P3"
        if "Lb1ELb1ELb1E" in mangled:
            return "V100_P1_WF_P3"
    if "v100_scan_p2" in mangled:
        return "V100_P2_P3"
    if "v100_e5m2_hw_probe" in mangled:
        return "v100_e5m2_hw_probe"
    if "v100_pack" in mangled:
        return mangled
    if "Li319E" in mangled:
        return "CTRL_319"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--v100-ptxas", required=True)
    ap.add_argument("--fallback-ptxas", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-sass", required=True)
    args = ap.parse_args()

    dll_path = pathlib.Path(args.dll).resolve()
    sha256 = hashlib.sha256(dll_path.read_bytes()).hexdigest()

    # 1. Windows DLL ABI check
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
        print(f"[V100_AUDIT_ABI] abi={abi_ver} algorithm={algo_ver} sha256={sha256}")
        if abi_ver != 1 or algo_ver != 100:
            raise SystemExit(f"ABI/Algorithm mismatch: abi={abi_ver} algo={algo_ver}")

    # 2. SM89-only device image check
    elf_list = run(["cuobjdump", "--list-elf", str(dll_path)])
    sms = sorted(set(re.findall(r"sm_[0-9]+", elf_list)))
    print(f"[V100_AUDIT_ELF] architectures={sms}")
    if sms != ["sm_89"]:
        raise SystemExit(f"Expected sm_89 only, got {sms}")

    # 3. Parse ptxas & SASS
    ptx_v100 = parse_ptxas(pathlib.Path(args.v100_ptxas).read_text(encoding="utf-8", errors="replace"))
    ptx_fb = parse_ptxas(pathlib.Path(args.fallback_ptxas).read_text(encoding="utf-8", errors="replace"))
    all_ptx = {**ptx_fb, **ptx_v100}

    sass_text = run(["cuobjdump", "--dump-sass", str(dll_path)])
    pathlib.Path(args.out_sass).write_text(sass_text, encoding="utf-8")
    sass_map = parse_sass_by_func(sass_text)

    summary = {}
    failures = []

    print("\n=== V100 SM89 STATIC RESOURCE & SASS AUDIT ===")
    print(f"{'KERNEL':<28} | {'REGS':>4} | {'SMEM':>6} | {'CTA':>3} | {'SPILL':>5} | {'INST':>5} | {'QMMA':>4} | {'IMMA':>4} | {'HMMA':>4} | {'LDGSTS':>6} | {'BAR':>3} | {'LDL/STL':>7}")
    print("-" * 116)

    for fn, p in sorted(all_ptx.items()):
        label = classify_v100_name(fn)
        if label is None:
            continue
        s = sass_map.get(fn, {})
        cta = max_cta_sm89(p["regs"], p["smem"])
        spills = p["spill_stores"] + p["spill_loads"] + p["stack"]
        short_label = label if len(label) <= 28 else label[-28:]
        print(
            f"{short_label:<28} | {p['regs']:>4} | {p['smem']:>6} | {cta:>3} | {spills:>5} | "
            f"{s.get('total', 0):>5} | {s.get('QMMA', 0):>4} | {s.get('IMMA', 0):>4} | {s.get('HMMA', 0):>4} | "
            f"{s.get('LDGSTS', 0):>6} | {s.get('BAR', 0):>3} | {s.get('LDL_STL', 0):>7}"
        )
        summary[label] = {"mangled": fn, "ptxas": p, "sass": s, "max_cta_sm89": cta}

        if label in ("V100_P1", "V100_P1_P3", "V100_P1_WF_P3", "V100_P2_P3"):
            if spills != 0:
                failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0:
                failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("HMMA", 0) != 0:
                failures.append(f"{label}: unexpected HMMA ({s.get('HMMA')})")
            if s.get("IMMA", 0) < 12:
                failures.append(f"{label}: expected >=12 IMMA, got {s.get('IMMA')}")
            if label.startswith("V100_P1") and s.get("QMMA", 0) < 4:
                failures.append(f"{label}: expected >=4 QMMA (E5M2), got {s.get('QMMA')}")
            if label == "V100_P2_P3" and s.get("QMMA", 0) != 0:
                failures.append(f"{label}: expected 0 QMMA, got {s.get('QMMA')}")
            if cta < 3:
                failures.append(f"{label}: occupancy {cta} < 3 CTAs/SM (regs={p['regs']}, smem={p['smem']})")
        elif label == "v100_e5m2_hw_probe":
            if spills != 0 or s.get("QMMA", 0) < 1:
                failures.append(f"{label}: expected 0 spill and >=1 QMMA")
        elif "v100_pack" in fn:
            if spills != 0:
                failures.append(f"{label}: packer has spill/stack ({p})")

    required = ["CTRL_319", "V100_P1", "V100_P1_P3", "V100_P1_WF_P3", "V100_P2_P3", "v100_e5m2_hw_probe"]
    for req in required:
        if req not in summary:
            failures.append(f"Missing required kernel: {req}")

    report = {
        "dll_sha256": sha256,
        "abi": abi_ver,
        "algorithm": algo_ver,
        "architectures": sms,
        "kernels": summary,
        "failures": failures,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        print("\n[V100_AUDIT_FAIL] Violations detected:")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)

    print("\n[V100_AUDIT_PASS] All SM89 resource, zero-spill, 3-CTA, QMMA/IMMA/0-HMMA gates PASSED!")


if __name__ == "__main__":
    main()
