#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Static ABI, SM89 architecture, ptxas resource, and SASS audit for V103 fp8-payload.dll."""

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


SASS_OP_RE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?(?:U?P\d+|PT)\s+)?([A-Z0-9_]+)")


def parse_sass_by_func(sass_text):
    funcs = {}
    cur = None
    keys = (
        "total", "QMMA", "IMMA", "HMMA", "LDGSTS", "LDSM", "LDS", "LDG", "BAR",
        "LDL_STL", "I2F", "F2I", "FFMA", "BRA", "BSSY", "VOTE",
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
            op = mo.group(1)
            d = funcs[cur]
            d["total"] += 1
            if op == "QMMA": d["QMMA"] += 1
            elif op == "IMMA": d["IMMA"] += 1
            elif op == "HMMA": d["HMMA"] += 1
            elif op == "LDGSTS": d["LDGSTS"] += 1
            elif op == "LDSM": d["LDSM"] += 1
            elif op == "LDS": d["LDS"] += 1
            elif op == "LDG": d["LDG"] += 1
            elif op == "BAR" and "BAR.SYNC" in line: d["BAR"] += 1
            elif op in ("LDL", "STL"): d["LDL_STL"] += 1
            elif op in ("I2F", "I2FP"): d["I2F"] += 1
            elif op in ("F2I", "F2IP"): d["F2I"] += 1
            elif op == "FFMA": d["FFMA"] += 1
            elif op == "BRA": d["BRA"] += 1
            elif op == "BSSY": d["BSSY"] += 1
            elif op == "VOTE": d["VOTE"] += 1
    return funcs


def max_cta_sm89(regs, smem, threads=256):
    # SM89 allocates registers in granularity of 8 regs per warp (256 regs per warp-group -> round up to multiple of 2/8)
    reg_gran = ((regs + 7) // 8) * 8 if regs > 0 else 0
    warps_per_cta = threads // 32
    regs_per_cta = reg_gran * 32 * warps_per_cta
    by_regs = 65536 // regs_per_cta if regs_per_cta else 24
    by_warps = 48 // warps_per_cta
    by_smem = 102400 // smem if smem > 0 else 24
    return min(24, by_regs, by_warps, by_smem)


def classify_v103_name(mangled):
    if "v103_scan_3cta" in mangled:
        if "Lb0ELb0ELb0E" in mangled: return "V103_AHEAD3CTA"
        if "Lb1ELb0ELb0E" in mangled: return "V103_E5M2_RAW8"
        if "Lb1ELb1ELb0E" in mangled: return "V103_E5M2_RAW8_fb"
        if "Lb0ELb0ELb1E" in mangled: return "v103_xray_ahead"
        if "Lb1ELb0ELb1E" in mangled: return "v103_xray_raw8"
    if "v103_scan_db2cta" in mangled:
        if "Lb0ELb0ELb0E" in mangled: return "V103_DB2CTA"
        if "Lb1ELb0ELb0E" in mangled: return "V103_E5M2_DB2CTA"
        if "Lb1ELb1ELb0E" in mangled: return "V103_E5M2_DB2_fb"
        if "Lb0ELb0ELb1E" in mangled: return "v103_xray_db2"
        if "Lb1ELb0ELb1E" in mangled: return "v103_xray_e5db2"
    if "v103_pack" in mangled:
        return "v103_pack_a" if "Li1600E" in mangled else "v103_pack_b"
    if "Li319E" in mangled:
        return "CTRL_319"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--v103-ptxas", required=True)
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
        print(f"[V103_AUDIT_ABI] abi={abi_ver} algorithm={algo_ver} sha256={sha256}")
        if abi_ver != 1 or algo_ver != 103:
            raise SystemExit(f"ABI/Algorithm mismatch: abi={abi_ver} algo={algo_ver}")

    elf_list = run(["cuobjdump", "--list-elf", str(dll_path)])
    sms = sorted(set(re.findall(r"sm_[0-9]+", elf_list)))
    print(f"[V103_AUDIT_ELF] architectures={sms}")
    if sms != ["sm_89"]:
        raise SystemExit(f"Expected sm_89 only, got {sms}")

    ptx_v103 = parse_ptxas(pathlib.Path(args.v103_ptxas).read_text(encoding="utf-8", errors="replace"))
    ptx_fb = parse_ptxas(pathlib.Path(args.fallback_ptxas).read_text(encoding="utf-8", errors="replace"))
    all_ptx = {**ptx_fb, **ptx_v103}

    sass_text = run(["cuobjdump", "--dump-sass", str(dll_path)])
    pathlib.Path(args.out_sass).write_text(sass_text, encoding="utf-8")
    sass_map = parse_sass_by_func(sass_text)

    summary = {}
    failures = []

    print("\n=== V103 SM89 STATIC RESOURCE & SASS AUDIT ===")
    print(
        f"{'KERNEL':<18} | {'REGS':>4} | {'SMEM':>6} | {'CTA':>3} | {'SPILL':>5} | {'INST':>5} | "
        f"{'QMMA':>4} | {'IMMA':>4} | {'HMMA':>4} | {'LDGSTS':>6} | {'LDSM':>4} | {'LDS':>4} | "
        f"{'BAR':>3} | {'BRA':>3} | {'VOTE':>4} | {'LDL/STL':>7}"
    )
    print("-" * 136)

    order = [
        "CTRL_319",
        "V103_AHEAD3CTA", "V103_DB2CTA",
        "V103_E5M2_RAW8", "V103_E5M2_RAW8_fb",
        "V103_E5M2_DB2CTA", "V103_E5M2_DB2_fb",
        "v103_pack_a", "v103_pack_b",
        "v103_xray_ahead", "v103_xray_db2", "v103_xray_raw8", "v103_xray_e5db2",
    ]
    db2_labels = {"V103_DB2CTA", "V103_E5M2_DB2CTA", "V103_E5M2_DB2_fb", "v103_xray_db2", "v103_xray_e5db2"}

    by_label = {}
    for fn, p in all_ptx.items():
        lbl = classify_v103_name(fn)
        if lbl:
            by_label[lbl] = (fn, p)

    for label in order:
        if label not in by_label:
            continue
        fn, p = by_label[label]
        s = sass_map.get(fn, {})
        eff_smem = p["smem"] + (49920 if label in db2_labels else 0)
        cta = max_cta_sm89(p["regs"], eff_smem)
        spills = p["spill_stores"] + p["spill_loads"] + p["stack"]
        print(
            f"{label:<18} | {p['regs']:>4} | {eff_smem:>6} | {cta:>3} | {spills:>5} | "
            f"{s.get('total', 0):>5} | {s.get('QMMA', 0):>4} | {s.get('IMMA', 0):>4} | {s.get('HMMA', 0):>4} | "
            f"{s.get('LDGSTS', 0):>6} | {s.get('LDSM', 0):>4} | {s.get('LDS', 0):>4} | "
            f"{s.get('BAR', 0):>3} | {s.get('BRA', 0):>3} | {s.get('VOTE', 0):>4} | {s.get('LDL_STL', 0):>7}"
        )
        summary[label] = {"mangled": fn, "ptxas": p, "eff_smem": eff_smem, "sass": s, "max_cta_sm89": cta}

        if label in ("V103_AHEAD3CTA", "V103_DB2CTA"):
            req_cta = 2 if label in db2_labels else 3
            if spills != 0:
                failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0:
                failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("HMMA", 0) != 8:
                failures.append(f"{label}: expected 8 HMMA, got {s.get('HMMA')}")
            if s.get("IMMA", 0) != 12:
                failures.append(f"{label}: expected 12 IMMA, got {s.get('IMMA')}")
            if s.get("QMMA", 0) != 0:
                failures.append(f"{label}: unexpected QMMA ({s.get('QMMA')})")
            if cta < req_cta:
                failures.append(f"{label}: occupancy {cta} < {req_cta} CTAs/SM")
        elif label in ("V103_E5M2_RAW8", "V103_E5M2_RAW8_fb", "V103_E5M2_DB2CTA", "V103_E5M2_DB2_fb"):
            req_cta = 2 if label in db2_labels else 3
            if spills != 0:
                failures.append(f"{label}: non-zero spill/stack ({p})")
            if s.get("LDL_STL", 0) != 0:
                failures.append(f"{label}: non-zero LDL/STL ({s.get('LDL_STL')})")
            if s.get("QMMA", 0) != 4:
                failures.append(f"{label}: expected 4 QMMA, got {s.get('QMMA')}")
            if s.get("IMMA", 0) != 12:
                failures.append(f"{label}: expected 12 IMMA, got {s.get('IMMA')}")
            if s.get("HMMA", 0) != 0:
                failures.append(f"{label}: unexpected HMMA ({s.get('HMMA')})")
            if s.get("LDSM", 0) != 20:
                failures.append(f"{label}: expected 20 LDSM, got {s.get('LDSM')}")
            if cta < req_cta:
                failures.append(f"{label}: occupancy {cta} < {req_cta} CTAs/SM")
        elif label in ("v103_pack_a", "v103_pack_b"):
            if spills != 0:
                failures.append(f"{label}: packer has spill/stack ({p})")

    for req in order:
        if req not in summary:
            failures.append(f"Missing required kernel: {req}")

    report = {
        "dll_sha256": sha256, "abi": abi_ver, "algorithm": algo_ver,
        "architectures": sms, "kernels": summary, "failures": failures,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        print("\n[V103_AUDIT_FAIL] Violations detected:")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)

    print("\n[V103_AUDIT_PASS] All V103 SM89 resource, zero-spill, 3-CTA/2-CTA, HMMA/QMMA/IMMA, and LDSM gates PASSED!")


if __name__ == "__main__":
    main()
