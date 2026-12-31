#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build Astra-TClip v1 (R256_EB6 + ZR_FAST controls vs 7-IMMA Algebraic 5/7 Tensor Clip-Counter)."""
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
NAME = 'Astra-TClip'
zr = runpy.run_path(str(HERE / 'Astra-ZR.py'))
r256 = zr['r256']
n9 = zr['n9']
once = zr['once']

TCLIP_ARMS = {
    'tclip7':   1,  # 7-IMMA 5/7 algebraic clip-counter, 50,176 B SMEM (2 CTAs/SM), EB6
    'tclip7e4': 0,  # 7-IMMA 5/7 algebraic clip-counter, 50,176 B SMEM (2 CTAs/SM), EB4
}


def kernels(s):
    s = once(s, 'ARM_ZR_Z9 = 17,',
             'ARM_ZR_Z9 = 17, ARM_TCLIP7 = 18, ARM_TCLIP7_EB4 = 19,')
    s = once(s, 'inline bool uses_zr_z9(Arm arm) { return arm == ARM_ZR_Z9; }',
             'inline bool uses_zr_z9(Arm arm) { return arm == ARM_ZR_Z9; }\n'
             'inline bool uses_tclip7(Arm arm) { return arm == ARM_TCLIP7 || arm == ARM_TCLIP7_EB4; }\n'
             'constexpr size_t TILE_BYTES_TC7 = 128u * 13568u;')
    return once(s, '#include "Astra-ZR.cuh"',
                '#include "Astra-ZR.cuh"\n#include "Astra-TClip.cuh"')


def live(s):
    # Enlarge live buffers to fit TILE_BYTES_TC7 (1,736,704 B > 1,474,560 B) safely for all arms
    s = once(s, 'if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v122::STRIDE_5P);',
             'if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * v122::TILE_BYTES_TC7);')
    s = once(s, 'if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v122::STRIDE_5P);',
             'if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * v122::TILE_BYTES_TC7);')
    tag = '        if (arm == v122::ARM_ZR_Z9)    return "zrz9_scan";'
    s = once(s, tag, tag + '''
        if (arm == v122::ARM_TCLIP7)     return "tclip7_scan";
        if (arm == v122::ARM_TCLIP7_EB4) return "tclip7e4_scan";''')
    for side in ('a', 'b'):
        old = (f'scan_ref32(v122::uses_zr_z9(v.active_arm) ? "zr_z9_pack_{side}" : '
               f'(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : '
               f'(v122::uses_zr_r256(v.active_arm) ? "r256_pack_{side}" : '
               f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}"))))')
        new = (f'scan_ref32(v122::uses_tclip7(v.active_arm) ? "tclip7_pack_{side}" : '
               f'(v122::uses_zr_z9(v.active_arm) ? "zr_z9_pack_{side}" : '
               f'(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : '
               f'(v122::uses_zr_r256(v.active_arm) ? "r256_pack_{side}" : '
               f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}")))))')
        s = once(s, old, new)
    return s


def registry(s):
    start = '    if (!std::strcmp(name,"n9f_scan"))'
    extra = (
        '    if (!std::strcmp(name,"tclip7_pack_a")) return reinterpret_cast<const void*>(v122::r256::tclip7_pack<1600>);\n'
        '    if (!std::strcmp(name,"tclip7_pack_b")) return reinterpret_cast<const void*>(v122::r256::tclip7_pack<10240>);\n'
    )
    for k, eb in TCLIP_ARMS.items():
        for fb, suf in (('false', ''), ('true', '_fb')):
            extra += f'    if (!std::strcmp(name,"{k}_scan{suf}")) return reinterpret_cast<const void*>(v122::r256::tclip7_scan_db2cta<{eb},{fb}>);\n'
    s = once(s, start, extra + start)

    s = once(s, '    if (!std::strcmp(env,"zrfast"))  return v122::ARM_ZR_FAST;',
             '    if (!std::strcmp(env,"tclip7"))   return v122::ARM_TCLIP7;\n'
             '    if (!std::strcmp(env,"tclip7e4")) return v122::ARM_TCLIP7_EB4;\n'
             '    if (!std::strcmp(env,"zrfast"))   return v122::ARM_ZR_FAST;')
    s = once(s, 'one of: r256, zrfast,', 'one of: r256, zrfast, tclip7, tclip7e4,')
    s = once(s, '        case v122::ARM_ZR_FAST:',
             '        case v122::ARM_TCLIP7:     return "ASTRA_TCLIP7";\n'
             '        case v122::ARM_TCLIP7_EB4: return "ASTRA_TCLIP7_EB4";\n'
             '        case v122::ARM_ZR_FAST:')
    s = once(s, '(v122::uses_nop8(arm) ? v122::r256::SMEM_NOP8 : ((v122::uses_zr_r256(arm) || v122::uses_zr_z9(arm)) ? v122::r256::SMEM_R256 : v122::SMEM_DB2))',
             '(v122::uses_tclip7(arm) ? v122::r256::SMEM_TC7 : (v122::uses_nop8(arm) ? v122::r256::SMEM_NOP8 : ((v122::uses_zr_r256(arm) || v122::uses_zr_z9(arm)) ? v122::r256::SMEM_R256 : v122::SMEM_DB2)))')

    s = once(s, '#include "Astra-ZR.cu"', '#include "Astra-ZR.cu"\n#include "Astra-TClip.cu"')
    s = once(s, '    zr_test::run();', '    zr_test::run();\n    tclip_test::run();')
    s = once(s, '    sm89_unlock_probe();', '    tclip_check_gpu();\n    sm89_unlock_probe();')

    # Wire TClip7 packers
    s = once(s, '    const void* fn_z9_b = scan_lookup_v122("zr_z9_pack_b");',
             '    const void* fn_z9_b = scan_lookup_v122("zr_z9_pack_b");\n'
             '    const void* fn_tc7_a = scan_lookup_v122("tclip7_pack_a");\n'
             '    const void* fn_tc7_b = scan_lookup_v122("tclip7_pack_b");')
    s = once(s, 'fn_z9_a && fn_z9_b,"missing reference or pack symbol");',
             'fn_z9_a && fn_z9_b && fn_tc7_a && fn_tc7_b,"missing reference or pack symbol");')
    s = once(s, '    v122_check_resource(fn_z9_b,"zr_z9_pack_b",6);',
             '    v122_check_resource(fn_z9_b,"zr_z9_pack_b",6);\n'
             '    v122_check_resource(fn_tc7_a,"tclip7_pack_a",6);\n'
             '    v122_check_resource(fn_tc7_b,"tclip7_pack_b",6);')

    # Enlarge bench buffers so pa_5p / pb_5p / pb_nop8 all safely hold TILE_BYTES_TC7 (1,736,704 B/tile)
    s = once(s, '    Buffer<uint8_t>  pa_5p(25u * 128u * v122::STRIDE_5P),   pb_5p(160u * 128u * v122::STRIDE_5P);\n'
                '    Buffer<uint8_t>  pb_nop8(160u * 128u * v122::r256::STRIDE_R256);',
             '    Buffer<uint8_t>  pa_5p(25u * v122::r256::TILE_BYTES_TC7),  pb_5p(160u * v122::r256::TILE_BYTES_TC7);\n'
             '    Buffer<uint8_t>  pb_nop8(160u * v122::r256::TILE_BYTES_TC7);')

    # 4 bench arms: R256_EB6 (control), ZR_FAST (9.52T ABBA champ), TCLIP7 (7-IMMA EB6), TCLIP7_EB4 (7-IMMA EB4)
    s = once(s, 'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_ZR_FAST,v122::ARM_ZR_QUAD4,v122::ARM_ZR_Z9};',
             'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_ZR_FAST,v122::ARM_TCLIP7,v122::ARM_TCLIP7_EB4};')
    s = once(s, '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("zrfast_scan"),
        scan_lookup_v122("zrquad4_scan"),scan_lookup_v122("zrz9_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("zrfast_scan_fb"),
        scan_lookup_v122("zrquad4_scan_fb"),scan_lookup_v122("zrz9_scan_fb")};''', '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("zrfast_scan"),
        scan_lookup_v122("tclip7_scan"),scan_lookup_v122("tclip7e4_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("zrfast_scan_fb"),
        scan_lookup_v122("tclip7_scan_fb"),scan_lookup_v122("tclip7e4_scan_fb")};''')

    # Repack TC7 before arm i==2 in validation (arms 0,1 share R256 layout; arms 2,3 share TC7 layout!)
    s = once(s, '''            } else if(i==3) {
                v122_launch(fn_z9_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_z9_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''', '''            } else if(i==2) {
                v122_launch(fn_tc7_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_tc7_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''')

    # Use pb_nop8 to hold TClip7 packed B for ABBA & steady-state burst
    s = once(s, 'v122::uses_zr_z9(arms[a]) ? fn_z9_a : fn_r256_a,',
             'v122::uses_tclip7(arms[a]) ? fn_tc7_a : fn_r256_a,')
    s = once(s, 'v122::uses_zr_z9(arm) ? pb_nop8.p : pb_5p.p,',
             'v122::uses_tclip7(arm) ? pb_nop8.p : pb_5p.p,')
    s = once(s, 'v122_launch(fn_z9_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);',
             'v122_launch(fn_tc7_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);')
    s = once(s, 'std::printf("[ZR] epoch_packB_ms R256=%.4f Z9=%.4f\\n", packB_ms, packB_nop8);',
             'std::printf("[TCLIP] epoch_packB_ms R256=%.4f TCLIP7=%.4f\\n", packB_ms, packB_nop8);')

    s = s.replace('[ZR_BASE]', '[TCLIP_BASE]').replace('[ZR_PAIR]', '[TCLIP_PAIR]')
    s = s.replace('[ZR_RESULT]', '[TCLIP_RESULT]').replace('[ZR_BENCH_DONE]', '[TCLIP_BENCH_DONE]')
    s = s.replace('[ZR_STEP2B_BURST]', '[TCLIP_STEP2B_BURST]')
    s = once(s, 'best==0?"r256":best==1?"zrfast":best==2?"zrquad4":"zrz9"',
             'best==0?"r256":best==1?"zrfast":best==2?"tclip7":"tclip7e4"')
    return s


def driver(s):
    s = once(s, 'int astra_zr_selftest();',
             'int astra_zr_selftest();\nint astra_tclip_selftest();')
    s = once(s, 'return astra_zr_selftest();', 'return astra_tclip_selftest();')
    return s.replace('--zr-', '--tclip-').replace('[ZR] arm=', '[TCLIP] arm=')


def integrate():
    zr['integrate']()
    for suffix in ('.cuh', '.cu', '-test.h'):
        shutil.copyfile(HERE / (NAME + suffix), K / (NAME + suffix))
    for path, fn in [('ada_v122_kernels.cuh', kernels), ('scan_v122.cu', registry),
                     ('ada_v38_release.cuh', live), ('scan_driver38.cu', driver)]:
        p = K / path
        p.write_bytes(fn(p.read_text(encoding='utf8')).encode())
    shutil.copyfile(K / (NAME + '.cuh'), OUT / (NAME + '.cuh'))
    shutil.copyfile(K / 'ada_v122_kernels.cuh', OUT / 'ada_v122_kernels.cuh')
    with (OUT / 'COMMIT.txt').open('a', encoding='ascii') as f:
        f.write('TClip_v1=R256_EB6, ZR_FAST, TCLIP7(7-IMMA 5/7 EB6), TCLIP7_EB4(7-IMMA 5/7 EB4)\n')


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
        ('packA_tclip7', 'tclip7_packILi1600E'),
        ('packB_tclip7', 'tclip7_packILi10240E'),
        ('R256',         'r256_scan_db2ctaILi0ELi1ELb0E'),
        ('R256_fb',      'r256_scan_db2ctaILi0ELi1ELb1E'),
        ('ZRFAST',       'zr_scan_db2ctaILi0ELi0ELb0E'),
        ('ZRFAST_fb',    'zr_scan_db2ctaILi0ELi0ELb1E'),
    ]
    for k, eb in TCLIP_ARMS.items():
        for fb in (0, 1):
            label = k.upper() + ('_fb' if fb else '')
            marker = f'tclip7_scan_db2ctaILi{eb}ELb{fb}E'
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
            is_tc7 = label.startswith('TCLIP7')
            dyn_smem = 50176 if is_tc7 else 38400
            vals['occ'] = api.sm89_max_blocks(vals['regs'], dyn_smem + vals['smem'])
            vals['imma'] = asm.count('IMMA.16832')
            vals['qmma'] = asm.count('QMMA.16832')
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
            cold_pcs = set()
            for pc, ins in loop_insts:
                if '@' in ins and 'BRA' in ins:
                    m_br = re.search(r'0x([0-9a-f]+)', ins)
                    if m_br:
                        tgt = int(m_br.group(1), 16)
                        if pc < tgt <= loop_end_pc and (tgt - pc) < 0x600:
                            for p2, _ in loop_insts:
                                if pc < p2 < tgt:
                                    cold_pcs.add(p2)
            vals['wide_loop'] = sum(1 for _, ins in loop_insts if 'IMAD.WIDE' in ins)
            vals['loop_vote'] = sum(1 for _, ins in loop_insts if re.search(r'\bVOTE\.ANY\b', ins))
            vals['hot_ldg'] = sum(1 for pc, ins in loop_insts if pc not in cold_pcs and re.search(r'\bLDG\b', ins))
            vals['ldsm'] = asm.count('LDSM.')
            vals['ldgsts'] = asm.count('LDGSTS.')
            if vals['regs'] > 128 or vals['occ'] < 2:
                errors.append(label + ' capacity')
            if not label.endswith('_fb'):
                if vals['loop_kb'] >= 16.0 or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label + ' hot loop')
                if is_tc7:
                    if vals['hot_ldg'] != 0:
                        errors.append(f'{label} hot_ldg={vals["hot_ldg"]} != 0')
                    if (vals['imma'], vals['qmma'], vals['wide_loop']) != (56, 8, 0):
                        errors.append(f"{label} unexpected MMA/WIDE {(vals['imma'], vals['qmma'], vals['wide_loop'])}")
                    if vals['loop_vote'] > 2:
                        errors.append(f"{label} loop_vote={vals['loop_vote']} > 2")
                else:
                    if vals['ldg_loop'] != 0:
                        errors.append(f'{label} ldg_loop={vals["ldg_loop"]} != 0')
                    if (vals['imma'], vals['qmma'], vals['wide_loop']) != (32, 8, 0):
                        errors.append(f"{label} unexpected MMA/WIDE {(vals['imma'], vals['qmma'], vals['wide_loop'])}")
                min_bar = 36 if label == 'TCLIP7E4' else 40
                if vals['bar_after'] < min_bar:
                    errors.append(f"{label} BAR_AFT too low: {vals['bar_after']} < {min_bar}")
        print(label, json.dumps(vals, sort_keys=True), flush=True)

    for label in ('R256', 'ZRFAST', 'TCLIP7', 'TCLIP7E4'):
        report[label]['delta_hot'] = report[label]['hot'] - report['ZRFAST']['hot']
        report[label]['delta_int'] = report[label]['int'] - report['ZRFAST']['int']
        print(f"{label} vs ZRFAST: regs={report[label]['regs']} (ZRFAST {report['ZRFAST']['regs']}), "
              f"hot={report[label]['hot']} ({report[label]['delta_hot']:+d}), "
              f"int={report[label]['int']} ({report[label]['delta_int']:+d}), "
              f"loop_kb={report[label]['loop_kb']:.2f}, bar_after={report[label]['bar_after']}, "
              f"vote={report[label]['loop_vote']}, imma={report[label]['imma']}, "
              f"hot_ldg={report[label]['hot_ldg']}", flush=True)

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
