#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build Astra-Next v1 (Frozen R256_EB6 vs ONESHOT, FPMIX, U4PEEL — 3 single-variable-isolated arms)."""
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
NAME = 'Astra-Next'
r256 = runpy.run_path(str(HERE / 'Astra-R256.py'))
d14 = r256['d14']
n9 = r256['n9']
once = r256['once']


def kernels(s):
    s = once(s, 'ARM_R256_NOP8_EB4 = 14,',
             'ARM_R256_NOP8_EB4 = 14, ARM_R256_ONESHOT = 15, ARM_R256_FPMIX = 16, ARM_U4PEEL = 17,')
    s = once(s, 'inline bool uses_nop8(Arm arm) { return arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4; }',
             'inline bool uses_nop8(Arm arm) { return arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4; }\n'
             'inline bool uses_next_r256(Arm arm) { return uses_r256(arm) || arm == ARM_R256_ONESHOT || arm == ARM_R256_FPMIX; }\n'
             'inline bool uses_fpmix(Arm arm) { return arm == ARM_R256_FPMIX; }\n'
             'inline bool uses_u4peel(Arm arm) { return arm == ARM_U4PEEL; }')
    return once(s, '#include "Astra-R256.cuh"',
                '#include "Astra-R256.cuh"\n#include "Astra-Next.cuh"')


def live(s):
    tag = '        if (arm == v122::ARM_R256_NOP8_EB4) return "r256n4_scan";'
    s = once(s, tag, tag + '''
        if (arm == v122::ARM_R256_ONESHOT)  return "oneshot_scan";
        if (arm == v122::ARM_R256_FPMIX)    return "fpmix_scan";
        if (arm == v122::ARM_U4PEEL)        return "u4peel_scan";''')
    for side in ('a', 'b'):
        old = f'scan_ref32(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : (v122::uses_r256(v.active_arm) ? "r256_pack_{side}" : (v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}")))'
        new = (f'scan_ref32(v122::uses_u4peel(v.active_arm) ? "u4peel_pack_{side}" : '
               f'(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : '
               f'(v122::uses_next_r256(v.active_arm) ? "r256_pack_{side}" : '
               f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}"))))')
        s = once(s, old, new)
    return s


def registry(s):
    # Add NVML energy counter support (nvmlDeviceGetTotalEnergyConsumption) for true energy-diff W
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
        '    if (!std::strcmp(name,"u4peel_pack_a"))   return reinterpret_cast<const void*>(v122::r256::u4peel_pack<1600>);\n'
        '    if (!std::strcmp(name,"u4peel_pack_b"))   return reinterpret_cast<const void*>(v122::r256::u4peel_pack<10240>);\n'
        '    if (!std::strcmp(name,"oneshot_scan"))    return reinterpret_cast<const void*>(v122::r256::r256_oneshot_scan_db2cta<false>);\n'
        '    if (!std::strcmp(name,"oneshot_scan_fb")) return reinterpret_cast<const void*>(v122::r256::r256_oneshot_scan_db2cta<true>);\n'
        '    if (!std::strcmp(name,"fpmix_scan"))      return reinterpret_cast<const void*>(v122::r256::r256_fpmix_scan_db2cta<false>);\n'
        '    if (!std::strcmp(name,"fpmix_scan_fb"))   return reinterpret_cast<const void*>(v122::r256::r256_fpmix_scan_db2cta<true>);\n'
        '    if (!std::strcmp(name,"u4peel_scan"))     return reinterpret_cast<const void*>(v122::r256::u4peel_scan_db2cta<false>);\n'
        '    if (!std::strcmp(name,"u4peel_scan_fb"))  return reinterpret_cast<const void*>(v122::r256::u4peel_scan_db2cta<true>);\n'
    )
    s = once(s, start, extra + start)

    s = once(s, '    if (!std::strcmp(env,"n9fr"))   return v122::ARM_N9FR;',
             '    if (!std::strcmp(env,"oneshot")) return v122::ARM_R256_ONESHOT;\n'
             '    if (!std::strcmp(env,"fpmix"))   return v122::ARM_R256_FPMIX;\n'
             '    if (!std::strcmp(env,"u4peel"))  return v122::ARM_U4PEEL;\n'
             '    if (!std::strcmp(env,"n9fr"))    return v122::ARM_N9FR;')
    s = once(s, 'one of: r256, r256e4, r256n, r256n4, n9fr,',
             'one of: r256, oneshot, fpmix, u4peel, n9fr, r256e4, r256n, r256n4,')
    s = once(s, '        case v122::ARM_319:',
             '        case v122::ARM_R256_ONESHOT: return "ASTRA_R256_ONESHOT";\n'
             '        case v122::ARM_R256_FPMIX:   return "ASTRA_R256_FPMIX";\n'
             '        case v122::ARM_U4PEEL:       return "ASTRA_U4PEEL";\n'
             '        case v122::ARM_319:')
    s = once(s, 'size_t   v122_dyn_smem(v122::Arm arm) { return (arm == v122::ARM_319) ? 0u : (v122::uses_nop8(arm) ? v122::r256::SMEM_NOP8 : (v122::uses_r256(arm) ? v122::r256::SMEM_R256 : v122::SMEM_DB2)); }',
             'size_t   v122_dyn_smem(v122::Arm arm) { return (arm == v122::ARM_319) ? 0u : (v122::uses_u4peel(arm) ? v122::r256::SMEM_U4P : (v122::uses_fpmix(arm) ? v122::r256::SMEM_FPMIX : (v122::uses_nop8(arm) ? v122::r256::SMEM_NOP8 : (v122::uses_next_r256(arm) ? v122::r256::SMEM_R256 : v122::SMEM_DB2)))); }')

    s = once(s, '#include "Astra-R256.cu"', '#include "Astra-R256.cu"\n#include "Astra-Next.cu"')
    s = once(s, '    r256_test::run();', '    r256_test::run();\n    next_test::run();')
    s = once(s, '    r256_check_gpu();', '    r256_check_gpu();\n    next_check_gpu();')

    # Wire U4PEEL packers
    s = once(s, '    const void* fn_nop8_b = scan_lookup_v122("r256_nop8_pack_b");',
             '    const void* fn_nop8_b = scan_lookup_v122("r256_nop8_pack_b");\n'
             '    const void* fn_u4p_a = scan_lookup_v122("u4peel_pack_a");\n'
             '    const void* fn_u4p_b = scan_lookup_v122("u4peel_pack_b");')
    s = once(s, 'fn_nop8_a && fn_nop8_b,"missing reference or pack symbol");',
             'fn_nop8_a && fn_nop8_b && fn_u4p_a && fn_u4p_b,"missing reference or pack symbol");')
    s = once(s, '    v122_check_resource(fn_nop8_b,"r256_nop8_pack_b",6);',
             '    v122_check_resource(fn_nop8_b,"r256_nop8_pack_b",6);\n'
             '    v122_check_resource(fn_u4p_a,"u4peel_pack_a",6);\n'
             '    v122_check_resource(fn_u4p_b,"u4peel_pack_b",6);')

    # 4 isolated bench arms: frozen R256_EB6, R256_ONESHOT, R256_FPMIX, U4PEEL
    s = once(s, 'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_R256_EB4,v122::ARM_R256_NOP8_EB6,v122::ARM_R256_NOP8_EB4};',
             'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_R256_ONESHOT,v122::ARM_R256_FPMIX,v122::ARM_U4PEEL};')
    s = once(s, '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("r256e4_scan"),
        scan_lookup_v122("r256n_scan"),scan_lookup_v122("r256n4_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("r256e4_scan_fb"),
        scan_lookup_v122("r256n_scan_fb"),scan_lookup_v122("r256n4_scan_fb")};''', '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("oneshot_scan"),
        scan_lookup_v122("fpmix_scan"),scan_lookup_v122("u4peel_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("oneshot_scan_fb"),
        scan_lookup_v122("fpmix_scan_fb"),scan_lookup_v122("u4peel_scan_fb")};''')

    # Resize pb_nop8 to STRIDE_U4P (11,520 B) so U4PEEL B fits cleanly with zero overrun!
    s = once(s, '    Buffer<uint8_t>  pb_nop8(160u * 128u * v122::r256::STRIDE_R256);',
             '    Buffer<uint8_t>  pb_nop8(160u * 128u * v122::r256::STRIDE_U4P);')

    # Repack U4PEEL before arm i==3 in validation (arms 0,1,2 all share exact R256 9,472 B layout!)
    s = once(s, '''            } else if(i==2) {
                v122_launch(fn_nop8_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_nop8_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''', '''            } else if(i==3) {
                v122_launch(fn_u4p_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_u4p_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''')

    # ABBA packA / packB dispatch
    s = once(s, 'v122::uses_nop8(arms[a]) ? fn_nop8_a : fn_r256_a,',
             'v122::uses_u4peel(arms[a]) ? fn_u4p_a : fn_r256_a,')
    s = once(s, 'v122::uses_nop8(arm) ? pb_nop8.p : pb_5p.p,',
             'v122::uses_u4peel(arm) ? pb_nop8.p : pb_5p.p,')
    s = once(s, 'v122_launch(fn_nop8_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);',
             'v122_launch(fn_u4p_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);')
    s = once(s, 'std::printf("[R256] epoch_packB_ms R256=%.4f NOP8=%.4f\\n", packB_ms, packB_nop8);',
             'std::printf("[NEXT] epoch_packB_ms R256=%.4f U4PEEL=%.4f\\n", packB_ms, packB_nop8);')

    # Upgrade STEP2B_BURST to 150 warmup + 400 timed scans (~3.0 s > 1.0 s NVML window!)
    # reporting full_ms, full_TMAC, vs_R256, SM_MHz, cyc_K32, NVML_W, Energy_W, TMAC_perW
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

    new_burst = '''    std::printf("\\n[NEXT_STEP2B_STEADY] 3s thermal-steady full (packA+scan) burst per arm (150 warmup + 400 timed, NVML=%s, PL=%.1fW, sms=%d, vs R256_EB6)\\n",
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w(), prop.multiProcessorCount);
    std::printf("%-20s | %8s | %9s | %8s | %7s | %7s | %7s | %8s | %9s\\n",
        "ARM", "full_ms", "full_TMAC", "vs_R256", "SM_MHz", "cyc_K32", "NVML_W", "Energy_W", "TMAC_perW");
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
        const double cyc_k32 = (double(avg_fu) * 1000.0 * mhz * double(prop.multiProcessorCount)) / 512000.0;
        const double pw  = median_d(pwr_s);
        const double ew  = (e1_mj > e0_mj && total_ms > 1.0f) ? (double(e1_mj - e0_mj) / double(total_ms)) : 0.0;
        const double tpw = (pw > 1.0) ? (ftmac / pw) : 0.0;
        std::printf("%-20s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.1f | %7.2f | %8.2f | %9.5f\\n",
            v122_arm_name(arms[a]), avg_fu, ftmac, vs, mhz, cyc_k32, pw, ew, tpw);
    }'''
    s = once(s, old_burst, new_burst)

    s = s.replace('[R256_BASE]', '[NEXT_BASE]').replace('[R256_PAIR]', '[NEXT_PAIR]')
    s = s.replace('[R256_RESULT]', '[NEXT_RESULT]').replace('[R256_BENCH_DONE]', '[NEXT_BENCH_DONE]')
    s = once(s, 'best==0?"r256":best==1?"r256e4":best==2?"r256n":"r256n4"',
             'best==0?"r256":best==1?"oneshot":best==2?"fpmix":"u4peel"')
    return s


def driver(s):
    s = once(s, 'int astra_r256_selftest();',
             'int astra_r256_selftest();\nint astra_next_selftest();')
    s = once(s, 'return astra_r256_selftest();', 'return astra_next_selftest();')
    return s.replace('--r256-', '--next-').replace('[R256] arm=', '[NEXT] arm=')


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
        f.write('AstraNext_v1=R256_EB6(frozen), R256_ONESHOT(2-hop shadow replay), R256_FPMIX(LUT+FMUL,0 RCP), U4PEEL({6,7} merged-LDSM U4,0 RCP)\n')


def classify_pipe_counts(lines):
    """True per-pipe SM89 hot-loop opcode classification (no mixed INT_OPS bucket!)."""
    insts = []
    for ln in lines:
        m = re.match(r'\s*/\*([0-9a-f]+)\*/\s+(.*?);', ln)
        if m:
            insts.append((int(m.group(1), 16), m.group(2).strip()))
    ls, le = 0, 0
    for pc, ins in insts:
        m = re.search(r'\bBRA\s+0x([0-9a-f]+)', ins)
        if m:
            t = int(m.group(1), 16)
            if t < pc and (pc - t) > (le - ls):
                ls, le = t, pc
    loop = [(pc, ins) for pc, ins in insts if ls <= pc <= le]
    cold = set()
    for pc, ins in loop:
        m = re.search(r'@!?P\d+\s+BRA\s+0x([0-9a-f]+)', ins)
        if m:
            t = int(m.group(1), 16)
            if pc < t <= le:
                for pc2, _ in loop:
                    if pc < pc2 < t:
                        cold.add(pc2)
    hot = [(pc, ins) for pc, ins in loop if pc not in cold]
    pipes = Counter()
    ops = Counter()
    for _, ins in hot:
        toks = ins.split()
        op = toks[1] if toks[0].startswith('@') else toks[0]
        base = op.split('.')[0]
        ops[op] += 1
        if base in ('IMMA', 'QMMA', 'HMMA'):
            pipes['tensor'] += 1
        elif base in ('FADD', 'FMUL', 'FFMA', 'FMNMX', 'FSETP'):
            pipes['fp32'] += 1
        elif base in ('HADD2', 'HMUL2', 'HFMA2', 'HMNMX2', 'HSETP2'):
            pipes['fp16'] += 1
        elif base in ('F2I', 'I2FP', 'MUFU', 'FLO', 'POPC', 'BREV', 'FRND', 'F2F'):
            pipes['xu'] += 1
        elif base in ('LDS', 'LDSM', 'LDG', 'LDGSTS', 'STS', 'STG', 'LDGDEPBAR', 'DEPBAR', 'BAR'):
            pipes['lsu'] += 1
        elif base in ('IMAD', 'LEA', 'IADD3', 'LOP3', 'SHF', 'PRMT', 'BMSK', 'ISETP', 'SEL', 'IMNMX', 'SHL', 'SHR', 'IABS', 'MOV'):
            pipes['int32_alu'] += 1
        elif base in ('BRA', 'BSSY', 'BSYNC', 'VOTE', 'PLOP3', 'CALL', 'NOP', 'S2UR', 'UIADD3', 'ULOP3', 'UISETP', 'USEL'):
            pipes['ctrl_uniform'] += 1
        else:
            pipes['other'] += 1
    return {
        'loop_total': len(loop),
        'hot_true': len(hot),
        'cold_true': len(cold),
        'wide_loop': sum(1 for _, ins in loop if 'IMAD.WIDE' in ins),
        'loop_vote': sum(1 for _, ins in loop if re.search(r'\bVOTE\.ANY\b', ins)),
        'pipes': dict(pipes),
        'top_ops': dict(ops.most_common(12)),
    }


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
        ('packA_u4p',    'u4peel_packILi1600E'),
        ('packB_u4p',    'u4peel_packILi10240E'),
        ('R256',         'r256_scan_db2ctaILi0ELi1ELb0E'),
        ('R256_fb',      'r256_scan_db2ctaILi0ELi1ELb1E'),
        ('ONESHOT',      'r256_oneshot_scan_db2ctaILb0E'),
        ('ONESHOT_fb',   'r256_oneshot_scan_db2ctaILb1E'),
        ('FPMIX',        'r256_fpmix_scan_db2ctaILb0E'),
        ('FPMIX_fb',     'r256_fpmix_scan_db2ctaILb1E'),
        ('U4PEEL',       'u4peel_scan_db2ctaILb0E'),
        ('U4PEEL_fb',    'u4peel_scan_db2ctaILb1E'),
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
            if label.startswith('U4PEEL'):
                dyn_smem = 46080
            elif label.startswith('FPMIX'):
                dyn_smem = 38656
            else:
                dyn_smem = 38400
            vals['occ'] = api.sm89_max_blocks(vals['regs'], dyn_smem + vals['smem'])
            vals['imma_s8'] = asm.count('IMMA.16832.S8')
            vals['imma_u4'] = asm.count('IMMA.16832.U4') + asm.count('IMMA.16864.U4')
            vals['qmma'] = asm.count('QMMA.16832')
            vals['mufu_rcp'] = asm.count('MUFU.RCP')
            vals['ldsm'] = asm.count('LDSM.')
            vals['ldgsts'] = asm.count('LDGSTS.')
            vals.update(classify_pipe_counts(lines))
            if vals['regs'] > 128 or vals['occ'] < 2:
                errors.append(label + f" capacity regs={vals['regs']} occ={vals['occ']}")
            if not label.endswith('_fb'):
                if vals['loop_kb'] >= 16.0 or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label + f" hot loop kb={vals['loop_kb']}")
                if vals['ldg_loop'] != 0:
                    errors.append(f"{label} ldg_loop={vals['ldg_loop']} != 0")
                if vals['mufu_rcp'] != 0:
                    errors.append(f"{label} mufu_rcp={vals['mufu_rcp']} != 0")
                if label.startswith('U4PEEL'):
                    if (vals['imma_s8'], vals['imma_u4'], vals['qmma'], vals['wide_loop']) != (32, 16, 8, 0):
                        errors.append(f"{label} unexpected MMA/WIDE {(vals['imma_s8'], vals['imma_u4'], vals['qmma'], vals['wide_loop'])}")
                    if vals['loop_vote'] > 2:
                        errors.append(f"{label} loop_vote={vals['loop_vote']} > 2")
                else:
                    if (vals['imma_s8'], vals['qmma'], vals['wide_loop']) != (32, 8, 0):
                        errors.append(f"{label} unexpected MMA/WIDE {(vals['imma_s8'], vals['qmma'], vals['wide_loop'])}")
                if vals['bar_after'] < 40:
                    errors.append(f"{label} BAR_AFT too low: {vals['bar_after']} < 40")
        print(label, json.dumps({k: v for k, v in vals.items() if k != 'top_ops'}, sort_keys=True), flush=True)

    print('\n=== TRUE PER-PIPE SM89 HOT-LOOP BREAKDOWN (vs frozen R256_EB6) ===', flush=True)
    for label in ('R256', 'ONESHOT', 'FPMIX', 'U4PEEL'):
        r = report[label]
        p = r['pipes']
        print(f"{label:8s} | regs={r['regs']:3d} occ={r['occ']} kb={r['loop_kb']:5.2f} bar={r['bar_after']:2d} | "
              f"hot={r['hot_true']:3d} cold={r['cold_true']:3d} | "
              f"INT32={p.get('int32_alu',0):3d} FP32={p.get('fp32',0):2d} FP16={p.get('fp16',0):2d} "
              f"XU={p.get('xu',0):2d} TEN={p.get('tensor',0):2d} LSU={p.get('lsu',0):2d} CTRL={p.get('ctrl_uniform',0):2d} | "
              f"vote={r['loop_vote']} u4={r['imma_u4']} rcp={r['mufu_rcp']} ldg={r['ldg_loop']}", flush=True)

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
