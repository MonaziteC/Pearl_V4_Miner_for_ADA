#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Stage the existing V106 normal Windows miner with the tested Astra-TOP8 arm.
Exactly three local source overlays; no host, verifier, transport or protocol edits.
The upstream checkout is immutable; these edits exist only in the CI worktree.
"""
import pathlib
import shutil
import subprocess
import sys

HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"Astra-TOP8"))
import prepare
RELEASE_BLOB="6d93c37770d06291ce07bdbde7374ba3e695ae93"

def main():
    root=pathlib.Path(sys.argv[1]).resolve()
    subprocess.check_call([sys.executable,str(HERE.parent/"Astra-TOP8"/"prepare.py"),str(root)])
    h=root/"kernels/ada_v106_kernels.cuh"
    c=root/"kernels/scan_v106.cu"
    release=root/"kernels/ada_v38_release.cuh"
    hb,cb,rb=h.read_bytes(),c.read_bytes(),release.read_bytes()
    assert prepare.blob_hash(hb)==prepare.HEADER_BLOB
    assert prepare.blob_hash(cb)==prepare.SCAN_BLOB
    assert prepare.blob_hash(rb)==RELEASE_BLOB
    frozen=root/"build/frozen-top8"
    frozen.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(h,frozen/h.name)
    shutil.copyfile(c,frozen/c.name)
    once=prepare.once

    hs=hb.decode()
    hs=once(hs,"    ARM_319 = 5            // immutable correctness oracle / legacy control",
               "    ARM_319 = 5,           // immutable correctness oracle / legacy control\n    ARM_ASTRA_TOP8 = 6     // exact TOP8 research arm; same V106 pack layout and ABI")
    cs=cb.decode()
    cs=once(cs,'#include "ada_v106_kernels.cuh"',
               '#include "ada_v106_kernels.cuh"\n#include "ada_astra_top8_trial.cuh"')
    cs=once(cs,'const void* scan_lookup_v106(const char* name) {\n',
               'const void* scan_lookup_v106(const char* name) {\n'
               '    if (!std::strcmp(name, "astra_top8")) return reinterpret_cast<const void*>(v106::astra_top8_scan_3cta<true, true, true, true, false, false>);\n')
    cs=once(cs,'if (!env || !*env) return v106::ARM_SPREAD_P8FAST;',
               'if (!env || !*env) return v106::ARM_ASTRA_TOP8;')
    cs=once(cs,'    const std::string s(env);',
               '    const std::string s(env);\n    if (s == "astra_top8" || s == "top8") return v106::ARM_ASTRA_TOP8;')
    cs=once(cs,'ADA_V106_ARM must be one of: base_spread,',
               'ADA_V106_ARM must be one of: astra_top8, base_spread,')
    cs=once(cs,'        case v106::ARM_319:            return "CTRL_319";',
               '        case v106::ARM_319:            return "CTRL_319";\n        case v106::ARM_ASTRA_TOP8:      return "ASTRA_TOP8";')
    # Export only an informational query of the existing genuine arm selector.
    # No CUDA initialization, network operation, job input, mining or policy change.
    cs=once(cs,'void v106_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false) {',
               '''#ifdef _WIN32
extern "C" __declspec(dllexport) const char* pm_payload_selected_arm(void) {
    try { return v106_arm_name(v106_selected_arm()); }
    catch (...) { return "INVALID_ARM"; }
}
#endif
void v106_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false) {''')
    rs=rb.decode()
    rs=once(rs,'v106::Arm active_arm = v106::ARM_SPREAD_P8FAST;',
               'v106::Arm active_arm = v106::ARM_ASTRA_TOP8;')
    rs=once(rs,'        if (arm == v106::ARM_SPREAD_P8HOIST) return "v106_spread_p8hoist";',
               '        if (arm == v106::ARM_SPREAD_P8HOIST) return "v106_spread_p8hoist";\n'
               '        if (arm == v106::ARM_ASTRA_TOP8) return "astra_top8";')
    rs=once(rs,'           arm == v106::ARM_SPREAD_P8FAST || arm == v106::ARM_SPREAD_P8HOIST;',
               '           arm == v106::ARM_SPREAD_P8FAST || arm == v106::ARM_SPREAD_P8HOIST || arm == v106::ARM_ASTRA_TOP8;')
    rs=once(rs,'    return arm == v106::ARM_SPREAD_P8FAST || arm == v106::ARM_SPREAD_P8HOIST;',
               '    return arm == v106::ARM_SPREAD_P8FAST || arm == v106::ARM_SPREAD_P8HOIST || arm == v106::ARM_ASTRA_TOP8;')
    # Assert the ordinary admission gate and selected-arm launch are unchanged,
    # including all 32,000 tiles and the digest-disabled independent hit set.
    gate_begin=rb.decode().index("    {\n        auto& v106b = v106_live_buffers(dev);\n        v106b.active_arm = v106_selected_arm();")
    gate_end=rb.decode().index("\n#endif",gate_begin)
    gate=rb.decode()[gate_begin:gate_end]
    if gate not in rs: raise RuntimeError("existing startup admission gate changed")
    for invariant in ("v106_dig != reference_digest || v106_hits != expected",
                      "run_v106(nullptr) != expected", "all_tiles=32000 digest_words=256000 oracle=arm63 PASS",
                      "v106_check_resource(vfn, v106_arm_name(v106b.active_arm), 3, false)"):
        if invariant not in gate: raise RuntimeError("startup admission invariant missing: "+invariant)
    live_begin=rb.decode().index("        auto& v106b = v106_live_buffers(dev);",gate_end)
    live_end=rb.decode().index("\n#else",live_begin)
    if rb.decode()[live_begin:live_end] not in rs: raise RuntimeError("existing runtime launch changed")
    h.write_text(hs,encoding="utf-8",newline="\n")
    c.write_text(cs,encoding="utf-8",newline="\n")
    release.write_text(rs,encoding="utf-8",newline="\n")
    print("ASTRA_TOP8 integrated into normal V106 production arm selector and same PACK8 buffers.")
    print("Existing independent startup admission and live stream launch text unchanged.")
    print("Host adapter, protocol, network, validator, wallet/pool config unchanged.")
if __name__=="__main__":
    main()
