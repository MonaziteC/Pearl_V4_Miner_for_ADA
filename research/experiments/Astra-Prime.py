#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build Astra-Prime v1 (Frozen R256_EB6 vs P128B, P128B_EB8, P128B_EB8M) with upgraded 9-way SM89 audit gate."""
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
import runpy
import shutil
import sys

HERE = Path(__file__).resolve().parent
K = Path('kernels')
OUT = Path('build/audit')
NAME = 'Astra-Prime'
r256 = runpy.run_path(str(HERE / 'Astra-R256.py'))
d14 = r256['d14']
n9 = r256['n9']
once = r256['once']


def kernels(s):
    s = once(s, 'ARM_R256_NOP8_EB4 = 14,',
             'ARM_R256_NOP8_EB4 = 14, ARM_R256_P128B = 15, ARM_R256_P128B_EB8 = 16, ARM_R256_P128B_EB8M = 17,')
    s = once(s, 'inline bool uses_r256(Arm arm) { return arm == ARM_R256_EB6 || arm == ARM_R256_EB4 || arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4; }',
             'inline bool uses_prime(Arm arm) { return arm == ARM_R256_P128B || arm == ARM_R256_P128B_EB8 || arm == ARM_R256_P128B_EB8M; }\n'
             'inline bool uses_r256(Arm arm) { return arm == ARM_R256_EB6 || arm == ARM_R256_EB4 || arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4 || uses_prime(arm); }')
    return once(s, '#include "Astra-R256.cuh"',
                '#include "Astra-R256.cuh"\n#include "Astra-Prime.cuh"')


def live(s):
    tag = '        if (arm == v122::ARM_R256_NOP8_EB4) return "r256n4_scan";'
    return once(s, tag, tag + '''
        if (arm == v122::ARM_R256_P128B)      return "p128b_scan";
        if (arm == v122::ARM_R256_P128B_EB8)  return "p128b_eb8_scan";
        if (arm == v122::ARM_R256_P128B_EB8M) return "p128b_eb8m_scan";''')


def registry(s):
    # NVML energy counter support
    s = once(s, '    typedef int (*fn_get_pl_t)(void*, unsigned int*);',
             '    typedef int (*fn_get_pl_t)(void*, unsigned int*);\n'
             '    typedef int (*fn_get_energy_t)(void*, unsigned long long*);')
    s = once(s, '    fn_get_pl_t fn_pl = nullptr;',
             '    fn_get_pl_t fn_pl = nullptr;\n'
             '    fn_get_energy_t fn_energy = nullptr;')
    s = once(s, '        fn_pl        = reinterpret_cast<fn_get_pl_t>(GetProcAddress(lib, "nvmlDeviceGetEnforcedPowerLimit"));',
             '        fn_pl        = reinterpret_cast<fn_get_pl_t>(GetProcAddress(lib, "nvmlDeviceGetEnforcedPowerLimit"));\n'
             '        fn_energy    = reinterpret_cast<fn_get_energy_t>(GetProcAddress(lib, "nvmlDeviceGetTotalEnergyConsumption"));')
    s = once(s, '    double power_limit_w() const {\n        if (!ok || !fn_pl) return 0.0;\n        unsigned int mw = 0;\n        return (fn_pl(dev, &mw) == 0) ? (double(mw) * 1e-3) : 0.0;\n    }',
             '    double power_limit_w() const {\n        if (!ok || !fn_pl) return 0.0;\n        unsigned int mw = 0;\n        return (fn_pl(dev, &mw) == 0) ? (double(mw) * 1e-3) : 0.0;\n    }\n'
             '    unsigned long long energy_mj() const {\n        if (!ok || !fn_energy) return 0ull;\n        unsigned long long mj = 0ull;\n        return (fn_energy(dev, &mj) == 0) ? mj : 0ull;\n    }')
    s = once(s, '    double power_limit_w() const { return 0.0; }',
             '    double power_limit_w() const { return 0.0; }\n'
             '    unsigned long long energy_mj() const { return 0ull; }')

    start = '    if (!std::strcmp(name,"n9f_scan"))'
    extra = (
        '    if (!std::strcmp(name,"p128b_scan"))         return reinterpret_cast<const void*>(v122::r256::prime_scan_db2cta<0,0,false>);\n'
        '    if (!std::strcmp(name,"p128b_scan_fb"))      return reinterpret_cast<const void*>(v122::r256::prime_scan_db2cta<0,0,true>);\n'
        '    if (!std::strcmp(name,"p128b_eb8_scan"))     return reinterpret_cast<const void*>(v122::r256::prime_scan_db2cta<1,0,false>);\n'
        '    if (!std::strcmp(name,"p128b_eb8_scan_fb"))  return reinterpret_cast<const void*>(v122::r256::prime_scan_db2cta<1,0,true>);\n'
        '    if (!std::strcmp(name,"p128b_eb8m_scan"))    return reinterpret_cast<const void*>(v122::r256::prime_scan_db2cta<1,1,false>);\n'
        '    if (!std::strcmp(name,"p128b_eb8m_scan_fb")) return reinterpret_cast<const void*>(v122::r256::prime_scan_db2cta<1,1,true>);\n'
    )
    s = once(s, start, extra + start)

    s = once(s, '    if (!std::strcmp(env,"n9fr"))   return v122::ARM_N9FR;',
             '    if (!std::strcmp(env,"p128b"))  return v122::ARM_R256_P128B;\n'
             '    if (!std::strcmp(env,"peb8"))   return v122::ARM_R256_P128B_EB8;\n'
             '    if (!std::strcmp(env,"peb8m"))  return v122::ARM_R256_P128B_EB8M;\n'
             '    if (!std::strcmp(env,"n9fr"))   return v122::ARM_N9FR;')
    s = once(s, 'one of: r256, r256e4, r256n, r256n4, n9fr,',
             'one of: r256, p128b, peb8, peb8m, n9fr, r256e4, r256n, r256n4,')
    s = once(s, '        case v122::ARM_319:',
             '        case v122::ARM_R256_P128B:      return "ASTRA_R256_P128B";\n'
             '        case v122::ARM_R256_P128B_EB8:  return "ASTRA_R256_P128B_EB8";\n'
             '        case v122::ARM_R256_P128B_EB8M: return "ASTRA_R256_P128B_EB8M";\n'
             '        case v122::ARM_319:')

    s = once(s, '#include "Astra-R256.cu"', '#include "Astra-R256.cu"\n#include "Astra-Prime.cu"')
    s = once(s, '    r256_test::run();', '    r256_test::run();\n    require(astra_prime_test::run_cpu_tests(), "PRIME CPU test failed");')
    s = once(s, '    r256_check_gpu();', '    r256_check_gpu();\n    prime_check_gpu();')

    # 4 bench arms: R256_EB6, P128B, P128B_EB8, P128B_EB8M (all share exact R256 packA/packB!)
    s = once(s, 'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_R256_EB4,v122::ARM_R256_NOP8_EB6,v122::ARM_R256_NOP8_EB4};',
             'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_R256_P128B,v122::ARM_R256_P128B_EB8,v122::ARM_R256_P128B_EB8M};')
    s = once(s, '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("r256e4_scan"),
        scan_lookup_v122("r256n_scan"),scan_lookup_v122("r256n4_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("r256e4_scan_fb"),
        scan_lookup_v122("r256n_scan_fb"),scan_lookup_v122("r256n4_scan_fb")};''', '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("p128b_scan"),
        scan_lookup_v122("p128b_eb8_scan"),scan_lookup_v122("p128b_eb8m_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("p128b_scan_fb"),
        scan_lookup_v122("p128b_eb8_scan_fb"),scan_lookup_v122("p128b_eb8m_scan_fb")};''')

    # No repack needed between arms (all 4 use exact R256 layout!)
    s = once(s, '''            } else if(i==2) {
                v122_launch(fn_nop8_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_nop8_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''', '            }')

    s = once(s, 'std::printf("[R256] epoch_packB_ms R256=%.4f NOP8=%.4f\\n", packB_ms, packB_nop8);',
             'std::printf("[PRIME] epoch_packB_ms R256=%.4f (shared across all 4 arms)\\n", packB_ms);')

    # Upgrade STEP2B_BURST to 3s thermal-steady with NVML W, Energy-diff W, SM_MHz, and eq_cyc
    old_burst = '''    std::printf("\\n[R256_STEP2B_BURST] steady-state 80-scan full (packA+scan) burst per arm (20 warmup + 60 timed, NVML=%s, PL=%.1fW, vs R256_EB6)\\n",
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w());
    std::printf("%-20s | %8s | %9s | %8s | %7s | %7s | %9s\\n",
        "ARM", "full_ms", "full_TMAC", "vs_R256", "SM_MHz", "Power_W", "TMAC_perW");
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
    }'''

    new_burst = '''    std::printf("\\n[PRIME_STEP2B_STEADY] 3s thermal-steady full (packA+scan) burst per arm (150 warmup + 400 timed, NVML=%s, PL=%.1fW, sms=%d, vs R256_EB6)\\n",
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w(), prop.multiProcessorCount);
    std::printf("%-21s | %8s | %9s | %8s | %7s | %7s | %7s | %8s | %9s\\n",
        "ARM", "full_ms", "full_TMAC", "vs_R256", "SM_MHz", "eq_cyc", "NVML_W", "Energy_W", "TMAC_perW");
    float pwr_base_fu = 0.0f;
    for (int a = 0; a < n_arms; ++a) {
        std::vector<double> mhz_s, pwr_s;
        for (int i = 0; i < 150; ++i) {
            ck(cudaMemset(dcnt.p, 0, 4));
            pack_a_now(a);
            launch_arm_scan(a, false, nullptr);
        }
        ck(cudaDeviceSynchronize());
        const unsigned long long e0_mj = nvml.energy_mj();
        ck(cudaEventRecord(ev0));
        for (int i = 0; i < 400; ++i) {
            ck(cudaMemset(dcnt.p, 0, 4));
            pack_a_now(a);
            launch_arm_scan(a, false, nullptr);
            if ((i % 20) == 19 && nvml.ok) {
                ck(cudaDeviceSynchronize());
                mhz_s.push_back(nvml.sm_mhz());
                pwr_s.push_back(nvml.power_w());
            }
        }
        ck(cudaEventRecord(ev1));
        ck(cudaEventSynchronize(ev1));
        const unsigned long long e1_mj = nvml.energy_mj();
        float total_ms = 0.0f;
        ck(cudaEventElapsedTime(&total_ms, ev0, ev1));
        const float avg_fu = total_ms / 400.0f;
        if (a == 0) pwr_base_fu = avg_fu;
        const double ftmac = (macs / (double(avg_fu) * 1e-3)) * 1e-12;
        const double vs = (double(pwr_base_fu) / double(avg_fu) - 1.0) * 100.0;
        const double mhz = median_d(mhz_s);
        const double pw  = median_d(pwr_s);
        const double ew  = (e1_mj > e0_mj && total_ms > 1.0f) ? (double(e1_mj - e0_mj) / double(total_ms)) : 0.0;
        const double eq_cyc = (double(avg_fu) * 1000.0 * mhz * double(prop.multiProcessorCount)) / 512000.0;
        const double tpw = (pw > 1.0) ? (ftmac / pw) : 0.0;
        std::printf("%-21s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.1f | %7.2f | %8.2f | %9.5f\\n",
            v122_arm_name(arms[a]), avg_fu, ftmac, vs, mhz, eq_cyc, pw, ew, tpw);
    }'''
    s = once(s, old_burst, new_burst)

    s = once(s, 'best==0?"r256":best==1?"r256e4":best==2?"r256n":"r256n4"',
             'best==0?"r256":best==1?"p128b":best==2?"peb8":"peb8m"')
    s = s.replace('[R256_PAIR]', '[PRIME_PAIR]').replace('[R256_BASE]', '[PRIME_BASE]')
    s = s.replace('[R256_RESULT]', '[PRIME_RESULT]').replace('[R256_BENCH_DONE]', '[PRIME_BENCH_DONE]')
    return s


def driver(s):
    s = once(s, 'int astra_r256_selftest();',
             'int astra_r256_selftest();\nint astra_prime_selftest();')
    s = once(s, 'return astra_r256_selftest();', 'return astra_prime_selftest();')
    return s.replace('--r256-', '--prime-').replace('[R256] arm=', '[PRIME] arm=')


def integrate():
    r256['integrate']()
    for name in ('Astra-Prime.cuh', 'Astra-Prime.cu', 'Astra-Prime-test.h'):
        shutil.copy2(HERE / name, K / name)
    for path, fn in ((K / 'ada_v122_kernels.cuh', kernels),
                     (K / 'ada_v38_release.cuh', live),
                     (K / 'scan_v122.cu', registry),
                     (K / 'scan_driver38.cu', driver)):
        path.write_bytes(fn(path.read_text(encoding='utf8')).encode())
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('Astra-Prime.cuh', 'ada_v122_kernels.cuh'):
        shutil.copy2(K / name, OUT / name)
    with (OUT / 'COMMIT.txt').open('a', encoding='ascii') as f:
        f.write('AstraPrime_v1=R256_EB6(frozen) vs P128B(EB6+L2::128B+0ILV+31i_rep), P128B_EB8(+clean_EB8), P128B_EB8M(+merged_stage)\n')


def analyze_pipes_and_stalls(lines):
    """Parse per-pipe opcodes, SM89 hardware stalls, dynamic wait_mask count, and replay pre/inner split."""
    insns = []
    i = 0
    while i < len(lines) - 1:
        m1 = re.search(r'/\*([0-9a-fA-F]+)\*/\s+(.*?);\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/', lines[i])
        if m1:
            m2 = re.search(r'/\*\s*0x([0-9a-fA-F]+)\s*\*/', lines[i + 1])
            if m2:
                pc = int(m1.group(1), 16)
                body = m1.group(2).strip()
                hi = int(m2.group(1), 16)
                stall = (hi >> 41) & 0xf
                wait_mask = (hi >> 52) & 0x3f
                insns.append((pc, body, stall, wait_mask))
                i += 2
                continue
        i += 1

    loop_start = loop_end = None
    for pc, ins, _, _ in insns:
        m = re.search(r'\bBRA\b.*?0x([0-9a-fA-F]+)', ins)
        if m:
            tgt = int(m.group(1), 16)
            if tgt < pc and (pc - tgt) > 0x1000:
                loop_start, loop_end = tgt, pc
                break
    loop = [x for x in insns if loop_start <= x[0] <= loop_end] if loop_start is not None else insns

    cold_pcs = set()
    replay_blocks = []
    for pc, ins, _, _ in loop:
        m = re.match(r'@!?P\d+\s+BRA\s+0x([0-9a-fA-F]+)', ins)
        if m:
            tgt = int(m.group(1), 16)
            if pc < tgt <= loop_end and (tgt - pc) < 0x500:
                blk = [x for x in loop if pc < x[0] < tgt]
                txt = ' '.join(y[1] for y in blk)
                for p2, _, _, _ in blk:
                    cold_pcs.add(p2)
                if 'FLO.U32' in txt and 'LDS.U8' in txt:
                    replay_blocks.append(blk)

    pipes = Counter()
    hot_true = cold_true = loop_vote = wide_loop = 0
    hot_stalls = hot_hi_stalls = hot_wm = 0
    dummy_lds = 0
    for pc, ins, st, wm in loop:
        if 'IMAD.WIDE' in ins:
            wide_loop += 1
        if pc in cold_pcs:
            cold_true += 1
            continue
        hot_true += 1
        hot_stalls += st
        if st >= 6:
            hot_hi_stalls += st
        if wm != 0:
            hot_wm += 1
        if '@!PT LDS RZ, [RZ]' in ins:
            dummy_lds += 1
        toks = ins.split()
        op = toks[1] if toks[0].startswith('@') else toks[0]
        base = op.split('.')[0]
        if base == 'VOTE':
            loop_vote += 1
        if base in ('IMMA', 'QMMA', 'HMMA'):
            pipes['tensor'] += 1
        elif base in ('F2I', 'I2FP', 'MUFU'):
            pipes['xu'] += 1
        elif base in ('FMUL', 'FFMA', 'FADD', 'FMNMX', 'FSETP'):
            pipes['fp32'] += 1
        elif base in ('HMNMX2', 'HSETP2', 'HADD2', 'HMUL2', 'HFMA2'):
            pipes['fp16'] += 1
        elif base in ('LDSM', 'LDS', 'STS', 'LDGSTS', 'LDG', 'STG', 'LDGDEPBAR'):
            pipes['lsu'] += 1
        elif base in ('BRA', 'BSSY', 'BSYNC', 'BAR', 'DEPBAR', 'VOTE', 'PLOP3', 'NOP',
                      'CALL', 'S2UR', 'R2UR', 'UIADD3', 'ULOP3', 'USEL', 'UISETP', 'UIMAD', 'SHFL'):
            pipes['ctrl_uniform'] += 1
        elif base in ('IADD3', 'IMAD', 'LEA', 'LOP3', 'SHF', 'BMSK', 'PRMT', 'SEL', 'ISETP', 'POPC', 'FLO', 'MOV'):
            pipes['int32_alu'] += 1
        else:
            pipes['other'] += 1

    rep_insts = round(sum(len(b) for b in replay_blocks) / len(replay_blocks), 1) if replay_blocks else 0.0
    rep_stalls = round(sum(sum(x[2] for x in b) for b in replay_blocks) / len(replay_blocks), 1) if replay_blocks else 0.0
    pre_counts = []
    inner_counts = []
    for b in replay_blocks:
        flo_idx = next((idx for idx, x in enumerate(b) if 'FLO.U32' in x[1]), 0)
        pre_counts.append(flo_idx)
        inner_counts.append(len(b) - flo_idx)
    rep_pre = round(sum(pre_counts) / len(pre_counts), 1) if pre_counts else 0.0
    rep_inner = round(sum(inner_counts) / len(inner_counts), 1) if inner_counts else 0.0
    return dict(
        hot_true=hot_true,
        cold_true=cold_true,
        loop_total=len(loop),
        loop_vote=loop_vote,
        wide_loop=wide_loop,
        hot_stalls=hot_stalls,
        hot_hi_stalls=hot_hi_stalls,
        hot_wm=hot_wm,
        dummy_lds=dummy_lds,
        replay_blocks=len(replay_blocks),
        replay_insts=rep_insts,
        replay_pre=rep_pre,
        replay_inner=rep_inner,
        replay_stalls=rep_stalls,
        pipes=dict(sorted(pipes.items())),
    )


def audit():
    spec = importlib.util.spec_from_file_location('audit_v122_dll', 'scripts/audit_v122_dll.py')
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
        ('R256',         'r256_scan_db2ctaILi0ELi1ELb0E'),
        ('R256_fb',      'r256_scan_db2ctaILi0ELi1ELb1E'),
        ('P128B',        'prime_scan_db2ctaILi0ELi0ELb0E'),
        ('P128B_fb',     'prime_scan_db2ctaILi0ELi0ELb1E'),
        ('P128B_EB8',    'prime_scan_db2ctaILi1ELi0ELb0E'),
        ('P128B_EB8_fb', 'prime_scan_db2ctaILi1ELi0ELb1E'),
        ('P128B_EB8M',   'prime_scan_db2ctaILi1ELi1ELb0E'),
        ('P128B_EB8M_fb','prime_scan_db2ctaILi1ELi1ELb1E'),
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
            errors.append(label + f" spill/local ldl={vals['ldl']} spill={vals['spill_ld']}/{vals['spill_st']}")
        if label.startswith('pack'):
            if vals['regs'] > 36:
                errors.append(label + ' packer register budget')
        elif label != 'CTRL319':
            vals['occ'] = api.sm89_max_blocks(vals['regs'], 38400 + vals['smem'])
            vals['imma_s8'] = asm.count('IMMA.16832.S8')
            vals['qmma'] = asm.count('QMMA.16832')
            vals['ldsm'] = asm.count('LDSM.')
            vals['ldgsts'] = asm.count('LDGSTS.')
            vals['ltc128b'] = asm.count('LDGSTS.E.LTC128B')
            vals.update(analyze_pipes_and_stalls(lines))
            if vals['occ'] < 2:
                errors.append(label + f" occupancy occ={vals['occ']} < 2 (regs={vals['regs']})")
            if not label.endswith('_fb'):
                if vals['loop_kb'] >= 16.0 or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label + f" hot loop kb={vals['loop_kb']} call={vals['inner_call']} cg={vals['cg']}")
                if vals['ldg_loop'] != 0:
                    errors.append(f"{label} ldg_loop={vals['ldg_loop']} != 0")
                if (vals['imma_s8'], vals['qmma'], vals['wide_loop']) != (32, 8, 0):
                    errors.append(f"{label} unexpected MMA/WIDE {(vals['imma_s8'], vals['qmma'], vals['wide_loop'])}")
                if vals['bar_after'] < 52:
                    errors.append(f"{label} BAR_AFT={vals['bar_after']} < 52")
        print(label, json.dumps(vals, sort_keys=True), flush=True)

    # UPGRADED 9-WAY STRICT PRE-DELIVERY GATE vs FROZEN R256_EB6!
    base = report['R256']
    base_int32 = base['pipes'].get('int32_alu', 0)
    base_lsu   = base['pipes'].get('lsu', 0)
    print('\n=== UPGRADED 9-WAY SM89 SASS + SCOREBOARD + REPLAY AUDIT (Astra-Prime v1) ===', flush=True)
    for label in ('R256', 'P128B', 'P128B_EB8', 'P128B_EB8M'):
        r = report[label]
        p = r['pipes']
        print(f"{label:10s} | regs={r['regs']:3d} occ={r['occ']} kb={r['loop_kb']:5.2f} bar={r['bar_after']:2d} | "
              f"hot={r['hot_true']:3d} INT32={p.get('int32_alu',0):3d} LSU={p.get('lsu',0):2d}(d={r['dummy_lds']}) "
              f"CTRL={p.get('ctrl_uniform',0):2d} | wm={r['hot_wm']:2d} st={r['hot_stalls']:4d}(hi={r['hot_hi_stalls']:3d}) | "
              f"rep={r['replay_insts']:4.1f}i({r['replay_pre']:.1f}+{r['replay_inner']:.1f})/{r['replay_stalls']:4.1f}st | "
              f"ltc128={r['ltc128b']:2d} spill={r['spill_ld']}/{r['spill_st']}", flush=True)
        if label != 'R256':
            if p.get('int32_alu', 0) > base_int32:
                errors.append(f"{label} INT32={p.get('int32_alu',0)} > R256({base_int32})")
            if r['hot_true'] > base['hot_true']:
                errors.append(f"{label} hot_true={r['hot_true']} > R256({base['hot_true']})")
            if p.get('lsu', 0) > base_lsu:
                errors.append(f"{label} LSU={p.get('lsu',0)} > R256({base_lsu})")
            if r['hot_wm'] > base['hot_wm']:
                errors.append(f"{label} hot_wm={r['hot_wm']} > R256({base['hot_wm']})")
            if r['hot_stalls'] >= base['hot_stalls']:
                errors.append(f"{label} hot_stalls={r['hot_stalls']} >= R256({base['hot_stalls']})")
            if r['replay_insts'] > base['replay_insts']:
                errors.append(f"{label} replay_insts={r['replay_insts']} > R256({base['replay_insts']})")
            if r['replay_pre'] > base['replay_pre']:
                errors.append(f"{label} replay_pre={r['replay_pre']} > R256({base['replay_pre']})")
            if r['replay_stalls'] >= base['replay_stalls']:
                errors.append(f"{label} replay_stalls={r['replay_stalls']} >= R256({base['replay_stalls']})")
            if r['ltc128b'] < 10:
                errors.append(f"{label} ltc128b={r['ltc128b']} < 10")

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
