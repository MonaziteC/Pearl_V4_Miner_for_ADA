#!/usr/bin/env python3
"""Strict SM89 binary & SASS audit gate for V118 (enforces CG=0 pure cp.async.ca on all 20 kernels)."""
import argparse, ctypes, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

EXPECTED = {
    "CTRL_319":                   (r"ada_scan32_v79.*Li319",                              3,  80, 24960,     0, False),
    "V118_BASE_PEEL":             (r"v118_scan_db2cta.*Lb0ELb0ELb0ELb0ELb0ELb0",          2, 128, 49920, 49920, False),
    "V118_V117_COMBO":            (r"v118_scan_db2cta.*Lb1ELb1ELb1ELb0ELb0ELb0",          2, 128, 49920, 49920, False),
    "V118_COMPACT_B5":            (r"v118_scan_db2cta.*Lb1ELb0ELb0ELb1ELb0ELb0",          2, 128, 49920, 49920, False),
    "V118_COMPACT_B5_S1H":        (r"v118_scan_db2cta.*Lb1ELb0ELb1ELb1ELb0ELb0",          2, 128, 49920, 49920, False),
    "V118_COMPACT_B5_COMBO":      (r"v118_scan_db2cta.*Lb1ELb1ELb1ELb1ELb0ELb0",          2, 128, 49920, 49920, False),
    "V118_BASE_PEEL_fb":          (r"v118_scan_db2cta.*Lb0ELb0ELb0ELb0ELb1ELb0",          2, 128, 49920, 49920, False),
    "V118_V117_COMBO_fb":         (r"v118_scan_db2cta.*Lb1ELb1ELb1ELb0ELb1ELb0",          2, 128, 49920, 49920, False),
    "V118_COMPACT_B5_fb":         (r"v118_scan_db2cta.*Lb1ELb0ELb0ELb1ELb1ELb0",          2, 128, 49920, 49920, False),
    "V118_COMPACT_B5_S1H_fb":     (r"v118_scan_db2cta.*Lb1ELb0ELb1ELb1ELb1ELb0",          2, 128, 49920, 49920, False),
    "V118_COMPACT_B5_COMBO_fb":   (r"v118_scan_db2cta.*Lb1ELb1ELb1ELb1ELb1ELb0",          2, 128, 49920, 49920, False),
    "v118_pack_orig_a":           (r"v118_pack.*Li1600ELb0",                              6,  36,     0,     0, True),
    "v118_pack_orig_b":           (r"v118_pack.*Li10240ELb0",                             6,  36,     0,     0, True),
    "v118_pack_cb5_a":            (r"v118_pack.*Li1600ELb1",                              6,  36,     0,     0, True),
    "v118_pack_cb5_b":            (r"v118_pack.*Li10240ELb1",                             6,  36,     0,     0, True),
    "v118_xray_base":             (r"v118_scan_db2cta.*Lb0ELb0ELb0ELb0ELb0ELb1",          2, 128, 49920, 49920, True),
    "v118_xray_v117":             (r"v118_scan_db2cta.*Lb1ELb1ELb1ELb0ELb0ELb1",          2, 128, 49920, 49920, True),
    "v118_xray_cb5":              (r"v118_scan_db2cta.*Lb1ELb0ELb0ELb1ELb0ELb1",          2, 128, 49920, 49920, True),
    "v118_xray_cb5_s1h":          (r"v118_scan_db2cta.*Lb1ELb0ELb1ELb1ELb0ELb1",          2, 128, 49920, 49920, True),
    "v118_xray_cb5_combo":        (r"v118_scan_db2cta.*Lb1ELb1ELb1ELb1ELb0ELb1",          2, 128, 49920, 49920, True),
}

def sm89_max_cta(regs, smem, threads=256):
    if regs <= 0:
        return 0
    r_per_warp = ((regs * 32 + 255) // 256) * 256
    warps_per_sm = 4 * (16384 // r_per_warp)
    cta_by_reg = warps_per_sm // (threads // 32)
    smem_eff = ((smem + 1024 + 127) // 128) * 128 if smem > 0 else 1024
    cta_by_smem = 102400 // smem_eff
    return min(cta_by_reg, cta_by_smem, 24)

def parse_ptxas(paths):
    info = {}
    cur = None
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8", errors="ignore"):
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m:
                cur = m.group(1)
                info.setdefault(cur, {"regs": 0, "smem": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0})
                continue
            if not cur:
                continue
            m = re.search(r"Used (\d+) registers", line)
            if m:
                info[cur]["regs"] = int(m.group(1))
            m = re.search(r"(\d+) bytes smem", line)
            if m:
                info[cur]["smem"] = int(m.group(1))
            m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m:
                info[cur]["stack"] = int(m.group(1))
                info[cur]["spill_stores"] = int(m.group(2))
                info[cur]["spill_loads"] = int(m.group(3))
    return info

def analyze_sass(sass_text):
    out = {}
    blocks = re.split(r"\n(?=\s*Function\s*:\s*)", sass_text)
    for b in blocks:
        lines = b.splitlines()
        if not lines:
            continue
        hm = re.search(r"Function\s*:\s*(\S+)", lines[0])
        if not hm:
            continue
        name = hm.group(1)
        insts = []
        for ln in lines[1:]:
            im = re.search(r"/\*([0-9a-fA-F]+)\*/\s+(.*);", ln)
            if im:
                insts.append((int(im.group(1), 16), im.group(2).strip()))
        if not insts:
            continue

        bar_idx = [i for i, (_, s) in enumerate(insts) if "BAR.SYNC" in s]
        lo_i = bar_idx[0] if bar_idx else 0
        hi_i = bar_idx[-1] if len(bar_idx) >= 2 else len(insts) - 1
        k32 = insts[lo_i:hi_i + 1]
        k32_cnt = len(k32)

        def cnt(seq, pat):
            return sum(1 for _, s in seq if re.search(pat, s))

        cold_ranges = []
        for idx, (pc, s) in enumerate(k32):
            if "LDS.U8" in s or "ATOMG" in s:
                cold_ranges.append((max(0, idx - 8), min(k32_cnt, idx + 24)))
        hot_lines = set()
        hot_cnt = 0
        hot_seq = []
        for idx, (pc, s) in enumerate(k32):
            if any(a <= idx < b for a, b in cold_ranges):
                continue
            hot_cnt += 1
            hot_lines.add(pc >> 7)
            hot_seq.append((pc, s))

        out[name] = {
            "total": len(insts),
            "k32_loop_insts": k32_cnt,
            "k32_hot_insts": hot_cnt,
            "k32_hot_l0_lines": len(hot_lines),
            "QMMA": cnt(insts, r"\bQMMA\b"),
            "IMMA": cnt(insts, r"\bIMMA\b"),
            "LDGSTS": cnt(insts, r"\bLDGSTS\.E\.128\b"),
            "LDGSTS_BYPASS": cnt(insts, r"\bLDGSTS\.E\.BYPASS\b"),
            "LDSM": cnt(k32, r"\bLDSM\b"),
            "LDS128": cnt(k32, r"\bLDS\.128\b"),
            "BAR": cnt(k32, r"\bBAR\.SYNC\b"),
            "LDL_STL": cnt(insts, r"\b(?:LDL|STL)\b"),
            "SGXT": cnt(insts, r"\bSGXT\b"),
            "VOTE": cnt(k32, r"\bVOTE\b"),
            "PRMT": cnt(k32, r"\bPRMT\b"),
            "SEL": cnt(hot_seq, r"\bSEL\b"),
            "LOP3_HOT": cnt(hot_seq, r"\bLOP3\b"),
            "HSETP2_HOT": cnt(hot_seq, r"\bHSETP2\b"),
            "FMNMX_HOT": cnt(hot_seq, r"\bFMNMX\b"),
            "k32_imad_wide": cnt(k32, r"\bIMAD\.WIDE\b"),
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--ptxas", action="append", default=[])
    ap.add_argument("--sass-out", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--skip-abi-check", action="store_true")
    args = ap.parse_args()

    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda-12.8/bin/cuobjdump"
    elf_out = subprocess.check_output([cuobjdump, "--list-elf", args.dll], text=True, stderr=subprocess.STDOUT)
    archs = sorted(set(re.findall(r"sm_\d+", elf_out)))
    sass_text = subprocess.check_output([cuobjdump, "--dump-sass", args.dll], text=True, stderr=subprocess.STDOUT)
    if args.sass_out:
        Path(args.sass_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.sass_out).write_text(sass_text, encoding="utf-8")

    abi_val, alg_val = None, None
    if not args.skip_abi_check and sys.platform == "win32":
        lib = ctypes.CDLL(os.path.abspath(args.dll))
        lib.pm_payload_abi_version.restype = ctypes.c_uint
        lib.pm_payload_algorithm_version.restype = ctypes.c_uint
        abi_val = lib.pm_payload_abi_version()
        alg_val = lib.pm_payload_algorithm_version()

    ptx_info = parse_ptxas(args.ptxas)
    sass_info = analyze_sass(sass_text)
    sha256 = hashlib.sha256(Path(args.dll).read_bytes()).hexdigest()

    failures = []
    if archs != ["sm_89"]:
        failures.append(f"unexpected archs={archs}, want ['sm_89']")
    if not args.skip_abi_check and sys.platform == "win32":
        if abi_val != 1 or alg_val != 118:
            failures.append(f"ABI/ALG mismatch abi={abi_val} alg={alg_val}, want 1/118")

    report = {"dll_sha256": sha256, "abi": abi_val, "algorithm": alg_val, "architectures": archs, "kernels": {}}
    print(f"[V118_AUDIT] file={args.dll} sha256={sha256[:16]} archs={archs} abi={abi_val} alg={alg_val}")
    for label, (pat, min_cta, max_reg, max_smem, dyn_smem, is_diag) in EXPECTED.items():
        s_matches = [k for k in sass_info if re.search(pat, k)]
        p_matches = [k for k in ptx_info if re.search(pat, k)]
        if not s_matches:
            failures.append(f"{label}: missing in SASS ({pat})")
            continue
        mangled = s_matches[0]
        sa = sass_info[mangled]
        pt = ptx_info.get(p_matches[0], {"regs": 0, "smem": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0}) if p_matches else {"regs": 0, "smem": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0}
        tot_smem = pt["smem"] + dyn_smem
        occ = sm89_max_cta(pt["regs"], tot_smem) if pt["regs"] else 0
        l0_kb = sa["k32_hot_l0_lines"] * 128.0 / 1024.0
        report["kernels"][label] = {
            "mangled": mangled, "ptxas": pt, "total_smem": tot_smem, "sass": sa,
            "k32_hot_l0_kib": round(l0_kb, 3), "max_cta_sm89": occ,
        }
        print(
            f"[V118_KERNEL] {label:26s} regs={pt['regs']:3d} smem={tot_smem:5d} occ={occ} "
            f"spill={pt['spill_stores']}/{pt['spill_loads']} ldl={sa['LDL_STL']} sgxt={sa['SGXT']} "
            f"hot={sa['k32_hot_insts']:3d} L0={l0_kb:5.2f}KiB LOP3H={sa['LOP3_HOT']:3d} HSET={sa['HSETP2_HOT']:2d} "
            f"FMNMX={sa['FMNMX_HOT']:2d} CA={sa['LDGSTS']:2d} CG={sa['LDGSTS_BYPASS']:1d} PRMT={sa['PRMT']:2d}"
        )
        if sa["LDGSTS_BYPASS"] != 0:
            failures.append(f"{label}: forbidden LDGSTS.E.BYPASS={sa['LDGSTS_BYPASS']} (must be 0!)")
        if not is_diag:
            if pt["regs"] and pt["regs"] > max_reg:
                failures.append(f"{label}: regs={pt['regs']} > {max_reg}")
            if pt["regs"] and occ < min_cta:
                failures.append(f"{label}: occ={occ} < {min_cta}")
            if tot_smem > max_smem:
                failures.append(f"{label}: smem={tot_smem} > {max_smem}")
            if pt["spill_stores"] or pt["spill_loads"] or pt["stack"] or sa["LDL_STL"]:
                failures.append(f"{label}: spill/stack/LDL_STL non-zero ({pt}, ldl={sa['LDL_STL']})")
            if sa["SGXT"]:
                failures.append(f"{label}: SGXT={sa['SGXT']}")
            if l0_kb >= 16.0:
                failures.append(f"{label}: L0HOT={l0_kb:.2f} KiB >= 16 KiB")
            if sa["PRMT"] > 16:
                failures.append(f"{label}: PRMT={sa['PRMT']} > 16")
        else:
            if sa["SGXT"]:
                failures.append(f"{label}: SGXT={sa['SGXT']}")
            if label.startswith("v118_pack") and (pt["spill_stores"] or pt["spill_loads"] or sa["LDL_STL"]):
                failures.append(f"{label}: packer spill non-zero")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        for f in failures:
            print(f"[V118_AUDIT_FAIL] {f}", file=sys.stderr)
        sys.exit(1)
    print("[V118_AUDIT_PASS] all 20 V118 kernels verified on SM89 (100% cp.async.ca, CG=0)")

if __name__ == "__main__":
    main()
