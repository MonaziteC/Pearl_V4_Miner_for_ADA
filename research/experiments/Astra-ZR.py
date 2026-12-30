#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build Astra-ZR v1 (R256_EB6 champ control, ZR_FAST, ZR_QUAD4, ZR_Z9 + SM89 unlock probe)."""
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import runpy
import shutil
import sys

HERE = Path(__file__).resolve().parent
K = Path('kernels')
OUT = Path('build/audit')
NAME = 'Astra-ZR'
r256 = runpy.run_path(str(HERE / 'Astra-R256.py'))
d14 = r256['d14']
n9 = r256['n9']
once = r256['once']

ZR_ARMS = {
    'zrfast':  (0, 0),  # per-j single-VOTE d>=14 + hoisted d14_onehot_u_fast
    'zrquad4': (1, 0),  # 4-acc coalesced Quad4 warp replay + per-j single-VOTE d>=14
    'zrz9':    (1, 1),  # asymmetric zero-10x10 Z9 bitplanes + Quad4 + single-VOTE d>=14
}


def kernels(s):
    s = once(s, 'ARM_R256_NOP8_EB4 = 14,',
             'ARM_R256_NOP8_EB4 = 14, ARM_ZR_FAST = 15, ARM_ZR_QUAD4 = 16, ARM_ZR_Z9 = 17,')
    s = once(s, 'inline bool uses_nop8(Arm arm) { return arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4; }',
             'inline bool uses_nop8(Arm arm) { return arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4; }\n'
             'inline bool uses_zr_r256(Arm arm) { return uses_r256(arm) || arm == ARM_ZR_FAST || arm == ARM_ZR_QUAD4; }\n'
             'inline bool uses_zr_z9(Arm arm) { return arm == ARM_ZR_Z9; }')
    return once(s, '#include "Astra-R256.cuh"',
                '#include "Astra-R256.cuh"\n#include "Astra-ZR.cuh"')


def live(s):
    tag = '        if (arm == v122::ARM_R256_NOP8_EB4) return "r256n4_scan";'
    s = once(s, tag, tag + '''
        if (arm == v122::ARM_ZR_FAST)  return "zrfast_scan";
        if (arm == v122::ARM_ZR_QUAD4) return "zrquad4_scan";
        if (arm == v122::ARM_ZR_Z9)    return "zrz9_scan";''')
    for side in ('a', 'b'):
        old = (f'scan_ref32(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : '
               f'(v122::uses_r256(v.active_arm) ? "r256_pack_{side}" : '
               f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}")))')
        new = (f'scan_ref32(v122::uses_zr_z9(v.active_arm) ? "zr_z9_pack_{side}" : '
               f'(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : '
               f'(v122::uses_zr_r256(v.active_arm) ? "r256_pack_{side}" : '
               f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}"))))')
        s = once(s, old, new)
    return s


def registry(s):
    start = '    if (!std::strcmp(name,"n9f_scan"))'
    extra = (
        '    if (!std::strcmp(name,"zr_z9_pack_a")) return reinterpret_cast<const void*>(v122::r256::zr_z9_pack<1600>);\n'
        '    if (!std::strcmp(name,"zr_z9_pack_b")) return reinterpret_cast<const void*>(v122::r256::zr_z9_pack<10240>);\n'
    )
    for k, (qm, z9) in ZR_ARMS.items():
        for fb, suf in (('false', ''), ('true', '_fb')):
            extra += f'    if (!std::strcmp(name,"{k}_scan{suf}")) return reinterpret_cast<const void*>(v122::r256::zr_scan_db2cta<{qm},{z9},{fb}>);\n'
    s = once(s, start, extra + start)

    s = once(s, '    if (!std::strcmp(env,"r256e4")) return v122::ARM_R256_EB4;',
             '    if (!std::strcmp(env,"zrfast"))  return v122::ARM_ZR_FAST;\n'
             '    if (!std::strcmp(env,"zrquad4")) return v122::ARM_ZR_QUAD4;\n'
             '    if (!std::strcmp(env,"zrz9"))    return v122::ARM_ZR_Z9;\n'
             '    if (!std::strcmp(env,"r256e4"))  return v122::ARM_R256_EB4;')
    s = once(s, 'one of: r256,', 'one of: r256, zrfast, zrquad4, zrz9,')
    s = once(s, '        case v122::ARM_R256_EB6:',
             '        case v122::ARM_ZR_FAST:   return "ASTRA_ZR_FAST";\n'
             '        case v122::ARM_ZR_QUAD4:  return "ASTRA_ZR_QUAD4";\n'
             '        case v122::ARM_ZR_Z9:     return "ASTRA_ZR_Z9";\n'
             '        case v122::ARM_R256_EB6:')
    s = once(s, '(v122::uses_r256(arm) ? v122::r256::SMEM_R256 : v122::SMEM_DB2)',
             '((v122::uses_zr_r256(arm) || v122::uses_zr_z9(arm)) ? v122::r256::SMEM_R256 : v122::SMEM_DB2)')

    s = once(s, '#include "Astra-R256.cu"', '#include "Astra-R256.cu"\n#include "Astra-ZR.cu"')
    s = once(s, '    r256_test::run();', '    r256_test::run();\n    zr_test::run();')
    s = once(s, '    r256_check_gpu();', '    r256_check_gpu();\n    zr_check_gpu();\n    sm89_unlock_probe();')

    # Wire Z9 packers alongside R256 packers
    s = once(s, '    const void* fn_nop8_b = scan_lookup_v122("r256_nop8_pack_b");',
             '    const void* fn_nop8_b = scan_lookup_v122("r256_nop8_pack_b");\n'
             '    const void* fn_z9_a = scan_lookup_v122("zr_z9_pack_a");\n'
             '    const void* fn_z9_b = scan_lookup_v122("zr_z9_pack_b");')
    s = once(s, 'fn_nop8_a && fn_nop8_b,"missing reference or pack symbol");',
             'fn_nop8_a && fn_nop8_b && fn_z9_a && fn_z9_b,"missing reference or pack symbol");')
    s = once(s, '    v122_check_resource(fn_nop8_b,"r256_nop8_pack_b",6);',
             '    v122_check_resource(fn_nop8_b,"r256_nop8_pack_b",6);\n'
             '    v122_check_resource(fn_z9_a,"zr_z9_pack_a",6);\n'
             '    v122_check_resource(fn_z9_b,"zr_z9_pack_b",6);')

    # Replace 4 bench arms: R256_EB6 (champ control), ZR_FAST, ZR_QUAD4, ZR_Z9
    s = once(s, 'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_R256_EB4,v122::ARM_R256_NOP8_EB6,v122::ARM_R256_NOP8_EB4};',
             'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_ZR_FAST,v122::ARM_ZR_QUAD4,v122::ARM_ZR_Z9};')
    s = once(s, '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("r256e4_scan"),
        scan_lookup_v122("r256n_scan"),scan_lookup_v122("r256n4_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("r256e4_scan_fb"),
        scan_lookup_v122("r256n_scan_fb"),scan_lookup_v122("r256n4_scan_fb")};''', '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("zrfast_scan"),
        scan_lookup_v122("zrquad4_scan"),scan_lookup_v122("zrz9_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("zrfast_scan_fb"),
        scan_lookup_v122("zrquad4_scan_fb"),scan_lookup_v122("zrz9_scan_fb")};''')

    # Repack Z9 before arm i==3 in validation (arms 0,1,2 all share R256 layout!)
    s = once(s, '''            } else if(i==2) {
                v122_launch(fn_nop8_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_nop8_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''', '''            } else if(i==3) {
                v122_launch(fn_z9_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_z9_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''')

    # Reuse pb_nop8 buffer to hold Z9 packed B for ABBA & steady-state burst
    s = once(s, 'v122::uses_nop8(arms[a]) ? fn_nop8_a : fn_r256_a,',
             'v122::uses_zr_z9(arms[a]) ? fn_z9_a : fn_r256_a,')
    s = once(s, 'v122::uses_nop8(arm) ? pb_nop8.p : pb_5p.p,',
             'v122::uses_zr_z9(arm) ? pb_nop8.p : pb_5p.p,')
    s = once(s, 'v122_launch(fn_nop8_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);',
             'v122_launch(fn_z9_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);')
    s = once(s, 'std::printf("[R256] epoch_packB_ms R256=%.4f NOP8=%.4f\\n", packB_ms, packB_nop8);',
             'std::printf("[ZR] epoch_packB_ms R256=%.4f Z9=%.4f\\n", packB_ms, packB_nop8);')

    s = s.replace('[R256_BASE]', '[ZR_BASE]').replace('[R256_PAIR]', '[ZR_PAIR]')
    s = s.replace('[R256_RESULT]', '[ZR_RESULT]').replace('[R256_BENCH_DONE]', '[ZR_BENCH_DONE]')
    s = s.replace('[R256_STEP2B_BURST]', '[ZR_STEP2B_BURST]')
    s = once(s, 'best==0?"r256":best==1?"r256e4":best==2?"r256n":"r256n4"',
             'best==0?"r256":best==1?"zrfast":best==2?"zrquad4":"zrz9"')
    return s


def driver(s):
    s = once(s, 'int astra_r256_selftest();',
             'int astra_r256_selftest();\nint astra_zr_selftest();')
    s = once(s, 'return astra_r256_selftest();', 'return astra_zr_selftest();')
    return s.replace('--r256-', '--zr-').replace('[R256] arm=', '[ZR] arm=')


def integrate():
    r256['integrate']()
    for suffix in ('.cuh', '.cu', '-test.h'):
        shutil.copyfile(HERE / (NAME + suffix), K / (NAME + suffix))
    for path, fn in [('ada_v122_kernels.cuh', kernels), ('scan_v122.cu', registry),
                     ('ada_v38_release.cuh', live), ('scan_driver38.cu', driver)]:
        p = K / path
        p.write_bytes(fn(p.read_text(encoding='utf8')).encode())
    shutil.copyfile(K / (NAME + '.cuh'), OUT / (NAME + '.cuh'))
    shutil.copyfile(K / 'ada_v122_kernels.cuh', OUT / 'ada_v122_kernels.cuh')
    with (OUT / 'COMMIT.txt').open('a', encoding='ascii') as f:
        f.write('ZR_v1=R256_EB6(champ), ZR_FAST, ZR_QUAD4, ZR_Z9 + SM89_UNLOCK_PROBE\n')


def audit():
    spec = importlib.util.spec_from_file_location('audit_v122', 'scripts/audit_v122_dll.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    ptx = api.parse_ptxas(str(OUT / 'v122-ptxas.txt'))
    ptx.update(api.parse_ptxas(str(OUT / 'rtz-fallback-ptxas.txt')))
    exe = Path('build/dist/fp8-payload.dll')
    blocks = api.parse_sass_blocks(api.run_cmd(['cuobjdump', '--dump-sass', str(exe)]))
    report = {}
    errors = []

    targets = [
        ('CTRL319',    r'ada_scan32_v79.*Li319'),
        ('packA_r256', 'r256_packILi1600ELb0E'),
        ('packB_r256', 'r256_packILi10240ELb0E'),
        ('packA_z9',   'zr_z9_packILi1600E'),
        ('packB_z9',   'zr_z9_packILi10240E'),
        ('R256',       'r256_scan_db2ctaILi0ELi1ELb0E'),
        ('R256_fb',    'r256_scan_db2ctaILi0ELi1ELb1E'),
    ]
    for k, (qm, z9) in ZR_ARMS.items():
        for fb in (0, 1):
            label = k.upper() + ('_fb' if fb else '')
            marker = f'zr_scan_db2ctaILi{qm}ELi{z9}ELb{fb}E'
            targets.append((label, marker))

    for label, marker in targets:
        matches = [fn for fn in blocks if re.search(marker, fn)]
        if len(matches) != 1 or matches[0] not in ptx:
            raise ValueError(f'Expected one compiled and linked {label}, got {matches}')
        fn, = matches
        lines = blocks[fn]
        asm = '\n'.join(lines)
        (OUT / (label + '.sass')).write_text(asm, encoding='utf8')
        vals = {**ptx[fn], **api.analyze_sass(lines)}
        report[label] = vals
        if not vals['regs'] or any(vals[k] for k in ('ldl', 'spill_ld', 'spill_st')):
            errors.append(label + ' local memory or missing register record')
        if label.startswith('pack'):
            if vals['regs'] > 36:
                errors.append(label + ' packer register budget')
        elif label != 'CTRL319':
            dyn_smem = 38400
            vals['occ'] = api.sm89_max_blocks(vals['regs'], dyn_smem + vals['smem'])
            vals['imma'] = asm.count('IMMA.16832')
            vals['qmma'] = asm.count('QMMA.16832')
            vals['flo_u32'] = len(re.findall(r'\bFLO\.U32\b', asm))
            insts = []
            for ln in lines:
                m = re.match(r'\s*/\*([0-9a-f]+)\*/\s+(.*?);', ln)
                if m:
                    insts.append((int(m.group(1), 16), m.group(2)))
            loop_start_pc, loop_end_pc = 0, 0
            for pc, ins in insts:
                m_br = re.search(r'\bBRA\s+0x([0-9a-f]+)', ins)
                if m_br:
                    tgt = int(m_br.group(1), 16)
                    if tgt < pc and (pc - tgt) > (loop_end_pc - loop_start_pc):
                        loop_start_pc, loop_end_pc = tgt, pc
            loop_insts = [(pc, ins) for pc, ins in insts if loop_start_pc <= pc <= loop_end_pc]
            vals['wide_loop'] = sum(1 for _, ins in loop_insts if 'IMAD.WIDE' in ins)
            vals['loop_flo'] = sum(1 for _, ins in loop_insts if re.search(r'\bFLO\.U32\b', ins))
            vals['loop_vote'] = sum(1 for _, ins in loop_insts if re.search(r'\bVOTE\.ANY\b', ins))
            vals['ldsm'] = asm.count('LDSM.')
            vals['ldgsts'] = asm.count('LDGSTS.')
            if vals['regs'] > 128 or vals['occ'] < 2:
                errors.append(label + ' capacity')
            if not label.endswith('_fb'):
                if vals['loop_kb'] >= 16.0 or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label + ' hot loop')
                if vals['ldg_loop'] != 0:
                    errors.append(f'{label} ldg_loop={vals["ldg_loop"]} != 0')
                if (vals['imma'], vals['qmma'], vals['wide_loop']) != (32, 8, 0):
                    errors.append(f"{label} unexpected MMA/WIDE {(vals['imma'], vals['qmma'], vals['wide_loop'])}")
                if vals['bar_after'] < 40:
                    errors.append(f"{label} BAR_AFT too low: {vals['bar_after']} < 40")
                if label in ('ZRQUAD4', 'ZRZ9') and vals['loop_flo'] != 4:
                    errors.append(f"{label} loop_flo={vals['loop_flo']} != 4")
                if label.startswith('ZR') and vals['loop_vote'] > 5:
                    errors.append(f"{label} loop_vote={vals['loop_vote']} > 5")
        print(label, json.dumps(vals, sort_keys=True), flush=True)

    for label in ('R256', 'ZRFAST', 'ZRQUAD4', 'ZRZ9'):
        report[label]['delta_hot'] = report[label]['hot'] - report['R256']['hot']
        report[label]['delta_int'] = report[label]['int'] - report['R256']['int']
        print(f"{label} vs R256: regs={report[label]['regs']} (R256 {report['R256']['regs']}), "
              f"hot={report[label]['hot']} ({report[label]['delta_hot']:+d}), "
              f"int={report[label]['int']} ({report[label]['delta_int']:+d}), "
              f"loop_kb={report[label]['loop_kb']:.2f}, bar_after={report[label]['bar_after']}, "
              f"loop_vote={report[label]['loop_vote']}, loop_flo={report[label]['loop_flo']}", flush=True)

    out = dict(kernels=report, errors=errors, sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
    (OUT / 'audit.json').write_text(json.dumps(out, indent=2), encoding='utf8')
    if errors:
        raise ValueError(', '.join(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['audit']:
        audit()
    elif len(sys.argv) == 3 and sys.argv[1] == 'prepare':
        n9['prepare'](sys.argv[2])
        integrate()
    else:
        raise SystemExit('Use prepare RESEARCH_SHA or audit in a clean EB6 checkout')
