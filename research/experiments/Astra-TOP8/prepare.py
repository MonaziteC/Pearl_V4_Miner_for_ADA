#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Generate a narrow, reproducible, offline TOP8 trial from immutable V106.
The pinned control header and fallback sources are never modified.
"""
import pathlib
import subprocess
import sys
import hashlib

HERE = pathlib.Path(__file__).resolve().parent
PIN = "f3e95f7904472d1c49500b69a480e32c26056886"
HEADER_BLOB = "c5800784f408a2b1c8b621fd00416b3856fa106d"
SCAN_BLOB = "6ee54f4d9d037256d6226e873a68264a223a2247"

def blob_hash(b):
    return hashlib.sha1(("blob %d\0" % len(b)).encode() + b).hexdigest()

def once(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError("Expected exactly one immutable source anchor: " + old[:120])
    return s.replace(old, new, 1)

def main():
    root = pathlib.Path(sys.argv[1]).resolve()
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if sha != PIN:
        raise RuntimeError("Wrong V106 baseline: " + sha)
    h = root / "kernels/ada_v106_kernels.cuh"
    c = root / "kernels/scan_v106.cu"
    hb, cb = h.read_bytes(), c.read_bytes()
    if blob_hash(hb) != HEADER_BLOB or blob_hash(cb) != SCAN_BLOB:
        raise RuntimeError("Source blob drift")
    text, scan = hb.decode(), cb.decode()
    start = text.index("template<bool USE_E5M2, bool HOIST_AP, bool COLD_MX, bool PACK8_V106, bool COUNT_FB, bool XRAY>\n__global__")
    end = text.index("\n// =========================================================================\n// V106 E5M2+PACK8 packer", start)
    kernel = text[start:end]
    kernel = once(kernel, "v106_scan_3cta(", "astra_top8_scan_3cta(")
    # This trial uses the unchanged V106 gate/fallback. Compact only AFTER both paths rejoin.
    kernel = once(kernel,
        "            if constexpr (XRAY) xc[1] += xclock() - ck_t;\n\n            ExpPlanes ap0_h{};",
        """            const uint32_t q0 = astra_top8_pack(t0, t1);
            const uint32_t q1 = astra_top8_pack(t2, t3);
            const uint32_t q2 = astra_top8_pack(t4, t5);
            const uint32_t q3 = astra_top8_pack(t6, t7);
            if constexpr (XRAY) xc[1] += xclock() - ck_t;

            ExpPlanes ap0_h{};""")
    kernel = once(kernel,
        """                const uint32_t pair0 = (j == 0) ? t0 : (j == 1 ? t2 : (j == 2 ? t4 : t6));
                const uint32_t pair1 = (j == 0) ? t1 : (j == 1 ? t3 : (j == 2 ? t5 : t7));""",
        """                const uint32_t q = (j == 0) ? q0 : (j == 1 ? q1 : (j == 2 ? q2 : q3));
                const uint32_t pair0 = astra_top8_unpack<0>(q);""")
    kernel = once(kernel,
        """                const ExpPlanes ap1 = a2p(da0 + 128u + delta_s1);
                a2_tri_v106<true, PACK8_V106, XRAY>(j == 0,""",
        """                const uint32_t pair1 = astra_top8_unpack<1>(q);
                const ExpPlanes ap1 = a2p(da0 + 128u + delta_s1);
                a2_tri_v106<true, PACK8_V106, XRAY>(j == 0,""")
    helper = r'''// SPDX-License-Identifier: ISC
// Generated from immutable V106. No arithmetic/gate/RTZ/order change.
#pragma once
namespace v106 {
__device__ __forceinline__ uint32_t astra_top8_pack(uint32_t p0, uint32_t p1) {
    uint32_t q;
    // The low byte in each half is exactly zero (nonnegative anchor or d_raw fallback).
    asm volatile("prmt.b32 %0,%1,%2,0x7531;" : "=r"(q) : "r"(p0), "r"(p1));
    return q;
}
template<int HALF>
__device__ __forceinline__ uint32_t astra_top8_unpack(uint32_t q) {
    static_assert(HALF == 0 || HALF == 1);
    uint32_t p;
    if constexpr (HALF == 0) {
        asm volatile("prmt.b32 %0,%1,%2,0x1404;" : "=r"(p) : "r"(q), "r"(0u));
    } else {
        asm volatile("prmt.b32 %0,%1,%2,0x3424;" : "=r"(p) : "r"(q), "r"(0u));
    }
    return p;
}
'''
    # Only instantiate the E5M2/P8HOIST specialization. The original control
    # remains in the original header with its exact mangled name.
    generated = helper + "\n" + kernel + "\n} // namespace v106\n"
    (root / "kernels/ada_astra_top8_trial.cuh").write_text(generated, encoding="utf-8", newline="\n")

    # Immutable helper prefix, restricted lookup only to the three frozen control
    # specializations and packers actually used by this offline experiment.
    prefix = scan[:scan.index("int v106_run_bench(int dev) {")]
    prefix = once(prefix, '#include "ada_v106_kernels.cuh"',
                  '#include "ada_v106_kernels.cuh"\n#include "ada_astra_top8_trial.cuh"')
    start = prefix.index("const void* scan_lookup_v106(")
    end = prefix.index("\nv106::Arm v106_selected_arm()", start)
    old_lookup = prefix[start:end]
    names = ("v106_pack_a_v106", "v106_pack_b_v106", "v106_spread_p8hoist",
             "v106_spread_p8hoist_fb", "v106_xray_spread_p8hoist")
    selected = [line for line in old_lookup.splitlines()
                if any(('"' + name + '"') in line for name in names)]
    if len(selected) != len(names):
        raise RuntimeError("Control lookup drift")
    new_lookup = 'const void* scan_lookup_v106(const char* name) {\n' + "\n".join(selected) + "\n    return nullptr;\n}\n"
    prefix = prefix[:start] + new_lookup + prefix[end:]
    # No user/pool input, host adapter or online entrypoint is included.
    output = prefix + "\n" + (HERE / "offline-bench.cu.inc").read_text(encoding="utf-8")
    (root / "kernels/scan_astra_top8_trial.cu").write_text(output, encoding="utf-8", newline="\n")
    assert h.read_bytes() == hb and c.read_bytes() == cb
    print("Frozen", PIN, HEADER_BLOB, SCAN_BLOB, "control header and source intact")
    print("Generated independent TOP8 trial from exactly three local source edits")
if __name__ == "__main__":
    main()
