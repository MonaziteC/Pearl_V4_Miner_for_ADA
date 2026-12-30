#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build Astra-R256 (R256_EB6, R256_JMAX, R256_EB8U) alongside frozen N9FR control."""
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
NAME = 'Astra-R256'
d14 = runpy.run_path(str(HERE / 'Astra-R240-D14.py'))
n9 = d14['n9']
once = d14['once']

ARMS = {
    'r256':    (0, 1),  # ShiftSplit + EB6_F2I (BAR_AFT=58, dyn_smem=38400)
    'r256e8':  (0, 2),  # ShiftSplit + pure unhoisted EB8U (BAR_AFT=74, dyn_smem=38400)
    'r256e10': (0, 3),  # ShiftSplit + pure unhoisted EB10U (BAR_AFT~90, dyn_smem=38400)
}


def kernels(s):
    s = once(s, 'ARM_N9FR = 10,',
             'ARM_N9FR = 10, ARM_R256_EB6 = 11, ARM_R256_EB8U = 12, ARM_R256_EB10U = 13,')
    s = once(s, '|| arm == ARM_N9FR; }',
             '|| arm == ARM_N9FR; }\n'
             'inline bool uses_r256(Arm arm) { return arm == ARM_R256_EB6 || arm == ARM_R256_EB8U || arm == ARM_R256_EB10U; }')
    mark = '// =========================================================================\n// V122 5-Plane Packer'
    return once(s, mark, 'namespace r256 {\n#include "Astra-R256.cuh"\n} // namespace r256\n\n' + mark)


def live(s):
    s = once(s, 'v122::Arm active_arm = v122::ARM_N9F;',
             'v122::Arm active_arm = v122::ARM_N9FR;')
    tag = '        if (arm == v122::ARM_D14R) return "d14r_scan";'
    s = once(s, tag, tag + '''
        if (arm == v122::ARM_R256_EB6)   return "r256_scan";
        if (arm == v122::ARM_R256_EB8U)  return "r256e8_scan";
        if (arm == v122::ARM_R256_EB10U) return "r256e10_scan";''')
    for side in ('a', 'b'):
        old = f'scan_ref32(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}")'
        new = f'scan_ref32(v122::uses_r256(v.active_arm) ? "r256_pack_{side}" : (v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}"))'
        s = once(s, old, new)
    return s


def registry(s):
    start = '    if (!std::strcmp(name,"n9f_scan"))'
    extra = (
        '    if (!std::strcmp(name,"r256_pack_a")) return reinterpret_cast<const void*>(v122::r256::r256_pack<1600>);\n'
        '    if (!std::strcmp(name,"r256_pack_b")) return reinterpret_cast<const void*>(v122::r256::r256_pack<10240>);\n'
    )
    for k, (cm, eb) in ARMS.items():
        for fb, suf in (('false', ''), ('true', '_fb')):
            extra += f'    if (!std::strcmp(name,"{k}_scan{suf}")) return reinterpret_cast<const void*>(v122::r256::r256_scan_db2cta<{cm},{eb},{fb}>);\n'
    s = once(s, start, extra + start)

    s = once(s, 'if (!env || !*env || !std::strcmp(env,"d14r")) return v122::ARM_D14R;', '''if (!env || !*env || !std::strcmp(env,"n9fr")) return v122::ARM_N9FR;
    if (!std::strcmp(env,"r256"))    return v122::ARM_R256_EB6;
    if (!std::strcmp(env,"r256e8"))  return v122::ARM_R256_EB8U;
    if (!std::strcmp(env,"r256e10")) return v122::ARM_R256_EB10U;
    if (!std::strcmp(env,"d14r"))    return v122::ARM_D14R;''')
    s = once(s, 'one of: d14r,', 'one of: n9fr, r256, r256e8, r256e10, d14r,')
    s = once(s, '        case v122::ARM_319:', '''        case v122::ARM_R256_EB6:   return "ASTRA_R256_EB6";
        case v122::ARM_R256_EB8U:  return "ASTRA_R256_EB8U";
        case v122::ARM_R256_EB10U: return "ASTRA_R256_EB10U";
        case v122::ARM_319:''')
    s = once(s, 'size_t   v122_dyn_smem(v122::Arm arm) { return (arm == v122::ARM_319) ? 0u : v122::SMEM_DB2; }',
             'size_t   v122_dyn_smem(v122::Arm arm) { return (arm == v122::ARM_319) ? 0u : (v122::uses_r256(arm) ? v122::r256::SMEM_R256 : v122::SMEM_DB2); }')

    # Wire GPU probe + 4-arm bench (N9FR, R256_EB6, R256_EB8U, R256_EB10U)
    s = once(s, '#include "Astra-R240-D14.cu"', '#include "Astra-R240-D14.cu"\n#include "Astra-R256.cu"')
    s = once(s, '    d14_test::run();', '    d14_test::run();\n    r256_test::run();')
    s = once(s, '    d14_check_gpu();', '    d14_check_gpu();\n    r256_check_gpu();')

    # Add fn_r256_a / fn_r256_b lookups right after fn_n9_b
    s = once(s, '    const void* fn_n9_b = scan_lookup_v122("n9_pack_b");',
             '    const void* fn_n9_b = scan_lookup_v122("n9_pack_b");\n'
             '    const void* fn_r256_a = scan_lookup_v122("r256_pack_a");\n'
             '    const void* fn_r256_b = scan_lookup_v122("r256_pack_b");')
    s = once(s, '            fn_n9_a && fn_n9_b,"missing reference or pack symbol");',
             '            fn_n9_a && fn_n9_b && fn_r256_a && fn_r256_b,"missing reference or pack symbol");')
    s = once(s, '    v122_check_resource(fn_n9_b,"n9_pack_b",6);',
             '    v122_check_resource(fn_n9_b,"n9_pack_b",6);\n'
             '    v122_check_resource(fn_r256_a,"r256_pack_a",6);\n'
             '    v122_check_resource(fn_r256_b,"r256_pack_b",6);')
    # Fix v122_check_resource to configure actual 38,400 B dyn_smem for R256 arms (frees 25.6 KB L1/SM!)
    s = once(s, '        v122_check_resource(prod[i],label.c_str(),2,v122::SMEM_DB2);\n'
                '        v122_check_resource(counted[i],(label+"_fb").c_str(),2,v122::SMEM_DB2);',
             '        v122_check_resource(prod[i],label.c_str(),2,v122_dyn_smem(arms[i]));\n'
             '        v122_check_resource(counted[i],(label+"_fb").c_str(),2,v122_dyn_smem(arms[i]));')

    s = once(s, 'const v122::Arm arms[n_arms]={v122::ARM_N9F,v122::ARM_N9FR,v122::ARM_D14,v122::ARM_D14R};',
             'const v122::Arm arms[n_arms]={v122::ARM_N9FR,v122::ARM_R256_EB6,v122::ARM_R256_EB8U,v122::ARM_R256_EB10U};')
    s = once(s, '''    const void* prod[n_arms]={scan_lookup_v122("n9f_scan"),scan_lookup_v122("n9fr_scan"),
        scan_lookup_v122("d14_scan"),scan_lookup_v122("d14r_scan")};
    const void* counted[n_arms]={scan_lookup_v122("n9f_scan_fb"),scan_lookup_v122("n9fr_scan_fb"),
        scan_lookup_v122("d14_scan_fb"),scan_lookup_v122("d14r_scan_fb")};''', '''    const void* prod[n_arms]={scan_lookup_v122("n9fr_scan"),scan_lookup_v122("r256_scan"),
        scan_lookup_v122("r256e8_scan"),scan_lookup_v122("r256e10_scan")};
    const void* counted[n_arms]={scan_lookup_v122("n9fr_scan_fb"),scan_lookup_v122("r256_scan_fb"),
        scan_lookup_v122("r256e8_scan_fb"),scan_lookup_v122("r256e10_scan_fb")};''')

    # Allocate pb_r256 alongside pb_5p (194 MB) so ABBA alternates N9FR and R256 with zero B-repack
    s = once(s, '    Buffer<uint8_t>  pa_5p(25u * 128u * v122::STRIDE_5P),   pb_5p(160u * 128u * v122::STRIDE_5P);',
             '    Buffer<uint8_t>  pa_5p(25u * 128u * v122::STRIDE_5P),   pb_5p(160u * 128u * v122::STRIDE_5P);\n'
             '    Buffer<uint8_t>  pb_r256(160u * 128u * v122::r256::STRIDE_R256);')

    # Validation loop: arm 0 uses already-packed N9 (pa_5p/pb_5p); arm 1 repacks R256 into pa_5p/pb_5p
    s = once(s, '''        for(int i=0;i<n_arms;++i) {
            if(!verify_v122(v122_arm_name(arms[i]),arms[i],counted[i],prod[i])) return 3;
        }''', '''        for(int i=0;i<n_arms;++i) {
            if(i==1) {
                v122_launch(fn_r256_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_r256_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }
            if(!verify_v122(v122_arm_name(arms[i]),arms[i],counted[i],prod[i])) return 3;
        }''')

    # ABBA loop: pb_5p holds N9FR B-panels, pb_r256 holds R256 B-panels; pack_a_now picks fn_r256_a vs fn_n9_a
    s = once(s, '        v122_launch(fn_n9_a,\n                    dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);',
             '        v122_launch(v122::uses_r256(arms[a]) ? fn_r256_a : fn_n9_a,\n                    dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);')
    s = once(s, '            nullptr,pa_5p.p,pb_5p.p,dkey.p,dbound.p,',
             '            nullptr,pa_5p.p,v122::uses_r256(arm) ? pb_r256.p : pb_5p.p,dkey.p,dbound.p,')
    mark = '    ck(cudaEventElapsedTime(&packB_ms, ev0, ev1));'
    s = once(s, mark, mark + '''
    ck(cudaEventRecord(ev0));
    v122_launch(fn_r256_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_r256.p);
    ck(cudaEventRecord(ev1));
    ck(cudaEventSynchronize(ev1));
    float packB_r256 = 0.0f;
    ck(cudaEventElapsedTime(&packB_r256, ev0, ev1));
    std::printf("[R256] epoch_packB_ms N9FR=%.4f R256=%.4f\\n", packB_ms, packB_r256);''')

    s = s.replace('vs N9F', 'vs N9FR').replace('"vs_N9F", "full_N9F"', '"vs_N9FR", "full_N9FR"')
    s = s.replace('[D14_BASE] N9F', '[R256_BASE] N9FR')
    s = s.replace('[D14_PAIR]', '[R256_PAIR]').replace('[D14_RESULT]', '[R256_RESULT]')
    s = s.replace('[D14_BENCH_DONE]', '[R256_BENCH_DONE]')
    s = once(s, 'best==0?"n9f":best==1?"n9fr":best==2?"d14":"d14r"',
             'best==0?"n9fr":best==1?"r256":best==2?"r256e8":"r256e10"')

    # Add steady-state 80-scan full (packA+scan) NVML burst per arm right before [R256_BENCH_DONE]
    burst = '''    std::printf("\\n[R256_STEP2B_BURST] steady-state 80-scan full (packA+scan) burst per arm (20 warmup + 60 timed, NVML=%s, PL=%.1fW, vs N9FR)\\n",
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w());
    std::printf("%-20s | %8s | %9s | %8s | %7s | %7s | %9s\\n",
        "ARM", "full_ms", "full_TMAC", "vs_N9FR", "SM_MHz", "Power_W", "TMAC_perW");
    float pwr_base_fu = 0.0f;
    for (int a = 0; a < n_arms; ++a) {
        std::vector<double> mhz_s, pwr_s;
        for (int i = 0; i < 20; ++i) {
            ck(cudaMemset(dcnt.p, 0, 4));
            pack_a_now(a);
            launch_arm_scan(a, false, nullptr);
        }
        ck(cudaDeviceSynchronize());
        ck(cudaEventRecord(ev0));
        for (int i = 0; i < 60; ++i) {
            ck(cudaMemset(dcnt.p, 0, 4));
            pack_a_now(a);
            launch_arm_scan(a, false, nullptr);
            if ((i % 6) == 5 && nvml.ok) {
                ck(cudaDeviceSynchronize());
                mhz_s.push_back(nvml.sm_mhz());
                pwr_s.push_back(nvml.power_w());
            }
        }
        ck(cudaEventRecord(ev1));
        ck(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        ck(cudaEventElapsedTime(&total_ms, ev0, ev1));
        const float avg_fu = total_ms / 60.0f;
        if (a == 0) pwr_base_fu = avg_fu;
        const double ftmac = (macs / (double(avg_fu) * 1e-3)) * 1e-12;
        const double vs = (double(pwr_base_fu) / double(avg_fu) - 1.0) * 100.0;
        const double mhz = median_d(mhz_s);
        const double pw  = median_d(pwr_s);
        const double tpw = (pw > 1.0) ? (ftmac / pw) : 0.0;
        std::printf("%-20s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.2f | %9.5f\\n",
            v122_arm_name(arms[a]), avg_fu, ftmac, vs, mhz, pw, tpw);
    }
'''
    s = once(s, '    std::printf("[R256_BENCH_DONE]', burst + '    std::printf("[R256_BENCH_DONE]')
    return s


def driver(s):
    s = once(s, 'int astra_d14_selftest();',
             'int astra_d14_selftest();\nint astra_r256_selftest();')
    s = once(s, 'return astra_d14_selftest();', 'return astra_r256_selftest();')
    return s.replace('--d14-', '--r256-').replace('[D14] arm=', '[R256] arm=')


def integrate():
    d14['integrate']()
    for suffix in ('.cuh', '.cu', '-test.h'):
        shutil.copyfile(HERE / (NAME + suffix), K / (NAME + suffix))
    for path, fn in [('ada_v122_kernels.cuh', kernels), ('scan_v122.cu', registry),
                     ('ada_v38_release.cuh', live), ('scan_driver38.cu', driver)]:
        p = K / path
        p.write_bytes(fn(p.read_text(encoding='utf8')).encode())
    shutil.copyfile(K / (NAME + '.cuh'), OUT / (NAME + '.cuh'))
    shutil.copyfile(K / 'ada_v122_kernels.cuh', OUT / 'ada_v122_kernels.cuh')
    with (OUT / 'COMMIT.txt').open('a', encoding='ascii') as f:
        f.write('R256_v2=reference N9FR, R256_EB6, R256_EB8U, R256_EB10U\n')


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
        ('CTRL319', r'ada_scan32_v79.*Li319'),
        ('packA_n9', 'n9_packILi1600E'),
        ('packB_n9', 'n9_packILi10240E'),
        ('packA_r256', 'r256_packILi1600E'),
        ('packB_r256', 'r256_packILi10240E'),
        ('N9FR', 'v122_scan_db2ctaILi6ELi1ELi0ELb0ELb0E'),
        ('N9FR_fb', 'v122_scan_db2ctaILi6ELi1ELi0ELb1ELb0E'),
    ]
    for k, (cm, eb) in ARMS.items():
        for fb in (0, 1):
            label = k.upper() + ('_fb' if fb else '')
            marker = f'r256_scan_db2ctaILi{cm}ELi{eb}ELb{fb}E'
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
            is_r256 = label.startswith('R256')
            dyn_smem = 38400 if is_r256 else 49920
            vals['occ'] = api.sm89_max_blocks(vals['regs'], dyn_smem + vals['smem'])
            vals['imma'] = asm.count('IMMA.16832')
            vals['qmma'] = asm.count('QMMA.16832')
            # Detect main K32 loop PC bounds from largest backward BRA; count any IMAD.WIDE inside it.
            loop_start_pc, loop_end_pc = 0, 0
            for ln in lines:
                m_br = re.search(r'/\*([0-9a-f]+)\*/.*?\bBRA\s+0x([0-9a-f]+)', ln)
                if m_br:
                    pc, tgt = int(m_br.group(1), 16), int(m_br.group(2), 16)
                    if tgt < pc and (pc - tgt) > (loop_end_pc - loop_start_pc):
                        loop_start_pc, loop_end_pc = tgt, pc
            wide_loop = 0
            for ln in lines:
                if 'IMAD.WIDE' in ln:
                    m_pc = re.search(r'/\*([0-9a-f]+)\*/', ln)
                    if m_pc and loop_start_pc <= int(m_pc.group(1), 16) <= loop_end_pc:
                        wide_loop += 1
            vals['wide_loop'] = wide_loop
            vals['ldsm'] = asm.count('LDSM.')
            vals['ldgsts'] = asm.count('LDGSTS.')
            if vals['regs'] > 128 or vals['occ'] < 2:
                errors.append(label + ' capacity')
            if not label.endswith('_fb'):
                if vals['loop_kb'] >= 16.0 or vals['ldg_loop'] or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label + ' hot loop')
                if is_r256:
                    if (vals['imma'], vals['qmma'], vals['wide_loop']) != (32, 8, 0):
                        errors.append(f"{label} unexpected MMA/WIDE {(vals['imma'], vals['qmma'], vals['wide_loop'])}")
                else:
                    if (vals['imma'], vals['qmma']) != (24, 8):
                        errors.append(label + ' unexpected N9FR MMA count')
                if vals['bar_after'] < 50:
                    errors.append(f"{label} BAR_AFT too low: {vals['bar_after']}")
        print(label, json.dumps(vals, sort_keys=True), flush=True)

    if report['N9FR']['hot'] != 533 or report['N9FR']['vote'] != 9 or report['N9FR']['bar_after'] < 59:
        errors.append('N9FR control drift')
    for label in ('R256', 'R256E8', 'R256E10'):
        report[label]['delta_hot'] = report[label]['hot'] - report['N9FR']['hot']
        report[label]['delta_int'] = report[label]['int'] - report['N9FR']['int']
        print(f"{label} vs N9FR: regs={report[label]['regs']} (N9FR {report['N9FR']['regs']}), "
              f"hot={report[label]['hot']} ({report[label]['delta_hot']:+d}), "
              f"int={report[label]['int']} ({report[label]['delta_int']:+d}), "
              f"loop_kb={report[label]['loop_kb']:.2f}, bar_after={report[label]['bar_after']}, "
              f"vote={report[label]['vote']}", flush=True)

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
