#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build Astra-TClipU4 v1 (R256_EB6 + ZR_FAST controls vs R256_RCP and Zero-LDG 4-bit U4 TClipU4)."""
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
NAME = 'Astra-TClipU4'
tc = runpy.run_path(str(HERE / 'Astra-TClip.py'))
zr = tc['zr']
r256 = tc['r256']
n9 = tc['n9']
once = tc['once']


def kernels(s):
    s = once(s, 'ARM_TCLIP7_EB4 = 19,',
             'ARM_TCLIP7_EB4 = 19, ARM_R256_RCP = 20, ARM_TCLIP_U4 = 21,')
    s = once(s, 'inline bool uses_tclip7(Arm arm) { return arm == ARM_TCLIP7 || arm == ARM_TCLIP7_EB4; }',
             'inline bool uses_tclip7(Arm arm) { return arm == ARM_TCLIP7 || arm == ARM_TCLIP7_EB4; }\n'
             'inline bool uses_tclip_u4(Arm arm) { return arm == ARM_TCLIP_U4; }\n'
             'inline bool uses_r256_rcp(Arm arm) { return arm == ARM_R256_RCP; }')
    s = once(s, 'inline bool uses_zr_r256(Arm arm) { return uses_r256(arm) || arm == ARM_ZR_FAST || arm == ARM_ZR_QUAD4; }',
             'inline bool uses_zr_r256(Arm arm) { return uses_r256(arm) || arm == ARM_ZR_FAST || arm == ARM_ZR_QUAD4 || arm == ARM_R256_RCP; }')
    return once(s, '#include "Astra-TClip.cuh"',
                '#include "Astra-TClip.cuh"\n#include "Astra-TClipU4.cuh"')


def live(s):
    tag = '        if (arm == v122::ARM_TCLIP7_EB4) return "tclip7e4_scan";'
    s = once(s, tag, tag + '''
        if (arm == v122::ARM_R256_RCP)   return "r256rcp_scan";
        if (arm == v122::ARM_TCLIP_U4)   return "tclipu4_scan";''')
    for side in ('a', 'b'):
        old = f'scan_ref32(v122::uses_tclip7(v.active_arm) ? "tclip7_pack_{side}" : '
        new = (f'scan_ref32(v122::uses_tclip_u4(v.active_arm) ? "tclip_u4_pack_{side}" : '
               f'(v122::uses_tclip7(v.active_arm) ? "tclip7_pack_{side}" : ')
        s = once(s, old, new)
        old_end = f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}")))))'
        new_end = f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}"))))))'
        s = once(s, old_end, new_end)
    return s


def registry(s):
    start = '    if (!std::strcmp(name,"n9f_scan"))'
    extra = (
        '    if (!std::strcmp(name,"tclip_u4_pack_a")) return reinterpret_cast<const void*>(v122::r256::tclip_u4_pack<1600>);\n'
        '    if (!std::strcmp(name,"tclip_u4_pack_b")) return reinterpret_cast<const void*>(v122::r256::tclip_u4_pack<10240>);\n'
        '    if (!std::strcmp(name,"r256rcp_scan"))    return reinterpret_cast<const void*>(v122::r256::r256_rcp_scan_db2cta<false>);\n'
        '    if (!std::strcmp(name,"r256rcp_scan_fb")) return reinterpret_cast<const void*>(v122::r256::r256_rcp_scan_db2cta<true>);\n'
        '    if (!std::strcmp(name,"tclipu4_scan"))    return reinterpret_cast<const void*>(v122::r256::tclip_u4_scan_db2cta<false>);\n'
        '    if (!std::strcmp(name,"tclipu4_scan_fb")) return reinterpret_cast<const void*>(v122::r256::tclip_u4_scan_db2cta<true>);\n'
    )
    s = once(s, start, extra + start)

    s = once(s, '    if (!std::strcmp(env,"tclip7"))   return v122::ARM_TCLIP7;',
             '    if (!std::strcmp(env,"r256rcp"))  return v122::ARM_R256_RCP;\n'
             '    if (!std::strcmp(env,"tclipu4"))  return v122::ARM_TCLIP_U4;\n'
             '    if (!std::strcmp(env,"tclip7"))   return v122::ARM_TCLIP7;')
    s = once(s, 'one of: r256, zrfast, tclip7,', 'one of: r256, zrfast, r256rcp, tclipu4, tclip7,')
    s = once(s, '        case v122::ARM_TCLIP7:',
             '        case v122::ARM_R256_RCP:   return "ASTRA_R256_RCP";\n'
             '        case v122::ARM_TCLIP_U4:   return "ASTRA_TCLIP_U4";\n'
             '        case v122::ARM_TCLIP7:')
    s = once(s, '(v122::uses_tclip7(arm) ? v122::r256::SMEM_TC7 :',
             '(v122::uses_tclip_u4(arm) ? v122::r256::SMEM_TCU4 : (v122::uses_tclip7(arm) ? v122::r256::SMEM_TC7 :')
    s = once(s, 'v122::r256::SMEM_R256 : v122::SMEM_DB2)))',
             'v122::r256::SMEM_R256 : v122::SMEM_DB2))))')

    s = once(s, '#include "Astra-TClip.cu"', '#include "Astra-TClip.cu"\n#include "Astra-TClipU4.cu"')
    s = once(s, '    tclip_test::run();', '    tclip_test::run();\n    tcu4_test::run();')
    s = once(s, '    tclip_check_gpu();', '    tclip_check_gpu();\n    tcu4_check_gpu();')

    # Wire TClipU4 packers
    s = once(s, '    const void* fn_tc7_b = scan_lookup_v122("tclip7_pack_b");',
             '    const void* fn_tc7_b = scan_lookup_v122("tclip7_pack_b");\n'
             '    const void* fn_tcu4_a = scan_lookup_v122("tclip_u4_pack_a");\n'
             '    const void* fn_tcu4_b = scan_lookup_v122("tclip_u4_pack_b");')
    s = once(s, 'fn_tc7_a && fn_tc7_b,"missing reference or pack symbol");',
             'fn_tc7_a && fn_tc7_b && fn_tcu4_a && fn_tcu4_b,"missing reference or pack symbol");')
    s = once(s, '    v122_check_resource(fn_tc7_b,"tclip7_pack_b",6);',
             '    v122_check_resource(fn_tc7_b,"tclip7_pack_b",6);\n'
             '    v122_check_resource(fn_tcu4_a,"tclip_u4_pack_a",6);\n'
             '    v122_check_resource(fn_tcu4_b,"tclip_u4_pack_b",6);')

    # 4 bench arms: R256_EB6, ZR_FAST, R256_RCP, TCLIP_U4
    s = once(s, 'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_ZR_FAST,v122::ARM_TCLIP7,v122::ARM_TCLIP7_EB4};',
             'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_ZR_FAST,v122::ARM_R256_RCP,v122::ARM_TCLIP_U4};')
    s = once(s, '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("zrfast_scan"),
        scan_lookup_v122("tclip7_scan"),scan_lookup_v122("tclip7e4_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("zrfast_scan_fb"),
        scan_lookup_v122("tclip7_scan_fb"),scan_lookup_v122("tclip7e4_scan_fb")};''', '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("zrfast_scan"),
        scan_lookup_v122("r256rcp_scan"),scan_lookup_v122("tclipu4_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("zrfast_scan_fb"),
        scan_lookup_v122("r256rcp_scan_fb"),scan_lookup_v122("tclipu4_scan_fb")};''')

    # Repack TClipU4 before arm i==3 in validation (arms 0,1,2 all share R256 layout!)
    s = once(s, '''            } else if(i==2) {
                v122_launch(fn_tc7_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_tc7_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''', '''            } else if(i==3) {
                v122_launch(fn_tcu4_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_tcu4_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''')

    # Use pb_nop8 to hold TClipU4 packed B for ABBA & steady-state burst
    s = once(s, 'v122::uses_tclip7(arms[a]) ? fn_tc7_a : fn_r256_a,',
             'v122::uses_tclip_u4(arms[a]) ? fn_tcu4_a : fn_r256_a,')
    s = once(s, 'v122::uses_tclip7(arm) ? pb_nop8.p : pb_5p.p,',
             'v122::uses_tclip_u4(arm) ? pb_nop8.p : pb_5p.p,')
    s = once(s, 'v122_launch(fn_tc7_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);',
             'v122_launch(fn_tcu4_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);')
    s = once(s, 'std::printf("[TCLIP] epoch_packB_ms R256=%.4f TCLIP7=%.4f\\n", packB_ms, packB_nop8);',
             'std::printf("[TCU4] epoch_packB_ms R256=%.4f TCLIP_U4=%.4f\\n", packB_ms, packB_nop8);')

    s = s.replace('[TCLIP_BASE]', '[TCU4_BASE]').replace('[TCLIP_PAIR]', '[TCU4_PAIR]')
    s = s.replace('[TCLIP_RESULT]', '[TCU4_RESULT]').replace('[TCLIP_BENCH_DONE]', '[TCU4_BENCH_DONE]')
    s = s.replace('[TCLIP_STEP2B_BURST]', '[TCU4_STEP2B_BURST]')
    s = once(s, 'best==0?"r256":best==1?"zrfast":best==2?"tclip7":"tclip7e4"',
             'best==0?"r256":best==1?"zrfast":best==2?"r256rcp":"tclipu4"')
    return s


def driver(s):
    s = once(s, 'int astra_tclip_selftest();',
             'int astra_tclip_selftest();\nint astra_tcu4_selftest();')
    s = once(s, 'return astra_tclip_selftest();', 'return astra_tcu4_selftest();')
    return s.replace('--tclip-', '--tcu4-').replace('[TCLIP] arm=', '[TCU4] arm=')


def integrate():
    tc['integrate']()
    for suffix in ('.cuh', '.cu', '-test.h'):
        shutil.copyfile(HERE / (NAME + suffix), K / (NAME + suffix))
    for path, fn in [('ada_v122_kernels.cuh', kernels), ('scan_v122.cu', registry),
                     ('ada_v38_release.cuh', live), ('scan_driver38.cu', driver)]:
        p = K / path
        p.write_bytes(fn(p.read_text(encoding='utf8')).encode())
    shutil.copyfile(K / (NAME + '.cuh'), OUT / (NAME + '.cuh'))
    shutil.copyfile(K / 'ada_v122_kernels.cuh', OUT / 'ada_v122_kernels.cuh')
    with (OUT / 'COMMIT.txt').open('a', encoding='ascii') as f:
        f.write('TClipU4_v1=R256_EB6, ZR_FAST, R256_RCP(MUFU.RCP), TCLIP_U4(Zero-LDG 4-bit U4 Tensor + RCP)\n')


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
        ('CTRL319',      r'ada_scan32_v79.*Li319'),
        ('packA_r256',   'r256_packILi1600ELb0E'),
        ('packB_r256',   'r256_packILi10240ELb0E'),
        ('packA_tcu4',   'tclip_u4_packILi1600E'),
        ('packB_tcu4',   'tclip_u4_packILi10240E'),
        ('R256',         'r256_scan_db2ctaILi0ELi1ELb0E'),
        ('R256_fb',      'r256_scan_db2ctaILi0ELi1ELb1E'),
        ('ZRFAST',       'zr_scan_db2ctaILi0ELi0ELb0E'),
        ('ZRFAST_fb',    'zr_scan_db2ctaILi0ELi0ELb1E'),
        ('R256RCP',      'r256_rcp_scan_db2ctaILb0E'),
        ('R256RCP_fb',   'r256_rcp_scan_db2ctaILb1E'),
        ('TCLIPU4',      'tclip_u4_scan_db2ctaILb0E'),
        ('TCLIPU4_fb',   'tclip_u4_scan_db2ctaILb1E'),
    ]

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
            is_u4 = label.startswith('TCLIPU4')
            dyn_smem = 46080 if is_u4 else 38400
            vals['occ'] = api.sm89_max_blocks(vals['regs'], dyn_smem + vals['smem'])
            vals['imma_s8'] = asm.count('IMMA.16832.S8')
            vals['imma_u4'] = asm.count('IMMA.16832.U4') + asm.count('IMMA.16864.U4')
            vals['qmma'] = asm.count('QMMA.16832')
            vals['mufu_rcp'] = asm.count('MUFU.RCP')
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
                if is_u4:
                    if (vals['imma_s8'], vals['imma_u4'], vals['qmma'], vals['wide_loop']) != (32, 16, 8, 0):
                        errors.append(f"{label} unexpected MMA/WIDE {(vals['imma_s8'], vals['imma_u4'], vals['qmma'], vals['wide_loop'])}")
                    if vals['loop_vote'] > 2:
                        errors.append(f"{label} loop_vote={vals['loop_vote']} > 2")
                else:
                    if (vals['imma_s8'], vals['qmma'], vals['wide_loop']) != (32, 8, 0):
                        errors.append(f"{label} unexpected MMA/WIDE {(vals['imma_s8'], vals['qmma'], vals['wide_loop'])}")
                if label in ('R256RCP', 'TCLIPU4') and vals['mufu_rcp'] < 16:
                    errors.append(f"{label} mufu_rcp={vals['mufu_rcp']} < 16")
                if vals['bar_after'] < 40:
                    errors.append(f"{label} BAR_AFT too low: {vals['bar_after']} < 40")
        print(label, json.dumps(vals, sort_keys=True), flush=True)

    for label in ('R256', 'ZRFAST', 'R256RCP', 'TCLIPU4'):
        report[label]['delta_hot'] = report[label]['hot'] - report['R256']['hot']
        report[label]['delta_int'] = report[label]['int'] - report['R256']['int']
        print(f"{label} vs R256: regs={report[label]['regs']} (R256 {report['R256']['regs']}), "
              f"hot={report[label]['hot']} ({report[label]['delta_hot']:+d}), "
              f"int={report[label]['int']} ({report[label]['delta_int']:+d}), "
              f"loop_kb={report[label]['loop_kb']:.2f}, bar_after={report[label]['bar_after']}, "
              f"vote={report[label]['loop_vote']}, imma_u4={report[label]['imma_u4']}, "
              f"mufu_rcp={report[label]['mufu_rcp']}, ldg_loop={report[label]['ldg_loop']}", flush=True)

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
