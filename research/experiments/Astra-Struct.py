#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build Astra-Struct v1 (Frozen R256_EB6 vs R256_XSWZ, 64X32_3CTA [24w/SM], 64X32_W32 [32w/SM])."""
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
NAME = 'Astra-Struct'
r256 = runpy.run_path(str(HERE / 'Astra-R256.py'))
d14 = r256['d14']
n9 = r256['n9']
once = r256['once']


def kernels(s):
    s = once(s, 'ARM_R256_NOP8_EB4 = 14,',
             'ARM_R256_NOP8_EB4 = 14, ARM_R256_XSWZ = 15, ARM_64X32_3CTA = 16, ARM_64X32_W32 = 17,')
    s = once(s, 'inline bool uses_nop8(Arm arm) { return arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4; }',
             'inline bool uses_nop8(Arm arm) { return arm == ARM_R256_NOP8_EB6 || arm == ARM_R256_NOP8_EB4; }\n'
             'inline bool uses_xswz(Arm arm) { return arm == ARM_R256_XSWZ || arm == ARM_64X32_3CTA || arm == ARM_64X32_W32; }\n'
             'inline bool uses_64x32(Arm arm) { return arm == ARM_64X32_3CTA || arm == ARM_64X32_W32; }\n'
             'inline bool uses_w32(Arm arm) { return arm == ARM_64X32_W32; }')
    return once(s, '#include "Astra-R256.cuh"',
                '#include "Astra-R256.cuh"\n#include "Astra-Struct.cuh"')


def live(s):
    tag = '        if (arm == v122::ARM_R256_NOP8_EB4) return "r256n4_scan";'
    s = once(s, tag, tag + '''
        if (arm == v122::ARM_R256_XSWZ)     return "xswz_scan";
        if (arm == v122::ARM_64X32_3CTA)    return "s3cta_scan";
        if (arm == v122::ARM_64X32_W32)     return "sw32_scan";''')
    for side, pside in (('a', 'xswz_pack_a'), ('b', 'xswz_pack_b32')):
        old = f'scan_ref32(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : (v122::uses_r256(v.active_arm) ? "r256_pack_{side}" : (v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}")))'
        new = (f'scan_ref32(v122::uses_xswz(v.active_arm) ? "{pside}" : '
               f'(v122::uses_nop8(v.active_arm) ? "r256_nop8_pack_{side}" : '
               f'(v122::uses_r256(v.active_arm) ? "r256_pack_{side}" : '
               f'(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}"))))')
        s = once(s, old, new)
    return s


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
        '    if (!std::strcmp(name,"xswz_pack_a"))   return reinterpret_cast<const void*>(v122::r256::xswz_pack<1600,64>);\n'
        '    if (!std::strcmp(name,"xswz_pack_b32")) return reinterpret_cast<const void*>(v122::r256::xswz_pack<10240,32>);\n'
        '    if (!std::strcmp(name,"xswz_scan"))     return reinterpret_cast<const void*>(v122::r256::xswz_64x64_scan<false>);\n'
        '    if (!std::strcmp(name,"xswz_scan_fb"))  return reinterpret_cast<const void*>(v122::r256::xswz_64x64_scan<true>);\n'
        '    if (!std::strcmp(name,"s3cta_scan"))    return reinterpret_cast<const void*>(v122::r256::xswz_64x32_3cta_scan<false>);\n'
        '    if (!std::strcmp(name,"s3cta_scan_fb")) return reinterpret_cast<const void*>(v122::r256::xswz_64x32_3cta_scan<true>);\n'
        '    if (!std::strcmp(name,"sw32_scan"))     return reinterpret_cast<const void*>(v122::r256::xswz_64x32_w32_scan<false>);\n'
        '    if (!std::strcmp(name,"sw32_scan_fb"))  return reinterpret_cast<const void*>(v122::r256::xswz_64x32_w32_scan<true>);\n'
    )
    s = once(s, start, extra + start)

    s = once(s, '    if (!std::strcmp(env,"n9fr"))   return v122::ARM_N9FR;',
             '    if (!std::strcmp(env,"xswz"))   return v122::ARM_R256_XSWZ;\n'
             '    if (!std::strcmp(env,"3cta"))   return v122::ARM_64X32_3CTA;\n'
             '    if (!std::strcmp(env,"w32"))    return v122::ARM_64X32_W32;\n'
             '    if (!std::strcmp(env,"n9fr"))   return v122::ARM_N9FR;')
    s = once(s, 'one of: r256, r256e4, r256n, r256n4, n9fr,',
             'one of: r256, xswz, 3cta, w32, n9fr, r256e4, r256n, r256n4,')
    s = once(s, '        case v122::ARM_319:',
             '        case v122::ARM_R256_XSWZ:  return "ASTRA_R256_XSWZ";\n'
             '        case v122::ARM_64X32_3CTA: return "ASTRA_64X32_3CTA";\n'
             '        case v122::ARM_64X32_W32:  return "ASTRA_64X32_W32";\n'
             '        case v122::ARM_319:')

    # Grid size (8000 for 64x32, 4000 for 64x64) and SMEM size
    s = once(s, 'unsigned v122_grid_x(v122::Arm arm)   { (void)arm; return 4000u; }',
             'unsigned v122_grid_x(v122::Arm arm)   { return v122::uses_64x32(arm) ? 8000u : 4000u; }')
    s = once(s, 'size_t   v122_dyn_smem(v122::Arm arm) { return (arm == v122::ARM_319) ? 0u : (v122::uses_nop8(arm) ? v122::r256::SMEM_NOP8 : (v122::uses_r256(arm) ? v122::r256::SMEM_R256 : v122::SMEM_DB2)); }',
             'size_t   v122_dyn_smem(v122::Arm arm) { return (arm == v122::ARM_319) ? 0u : (v122::uses_64x32(arm) ? v122::r256::SMEM_64X32 : (arm == v122::ARM_R256_XSWZ ? v122::r256::SMEM_XSWZ64 : (v122::uses_nop8(arm) ? v122::r256::SMEM_NOP8 : (v122::uses_r256(arm) ? v122::r256::SMEM_R256 : v122::SMEM_DB2)))); }')
    s = once(s, 'int      v122_min_cta(v122::Arm arm)  { return (arm == v122::ARM_319) ? 3 : 2; }',
             'int      v122_min_cta(v122::Arm arm)  { return (arm == v122::ARM_319 || arm == v122::ARM_64X32_3CTA) ? 3 : 2; }\n'
             'static inline unsigned v122_fn_block_x(const void* fn) {\n'
             '    return (fn == reinterpret_cast<const void*>(v122::r256::xswz_64x32_w32_scan<false>) ||\n'
             '            fn == reinterpret_cast<const void*>(v122::r256::xswz_64x32_w32_scan<true>)) ? 512u : 256u;\n'
             '}')

    # Ensure 64X32_3CTA gets max SMEM carveout (100 KB -> 3 x 28,416 B = 85.2 KB fits 3 CTAs/SM!)
    # and v122_check_resource / v122_launch_scan_on dispatch 512 threads for W32!
    s = once(s, '        if (dyn_smem <= 32768u) ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 50));',
             '        if (min_cta >= 3 && dyn_smem > 0u) ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));\n'
             '        else if (dyn_smem <= 32768u && v122_fn_block_x(fn) == 256u) ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 50));')
    s = once(s, '    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, dyn_smem));',
             '    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, int(v122_fn_block_x(fn)), dyn_smem));')
    s = once(s, '    ck(cudaLaunchKernel(fn, dim3(grid_x), dim3(256), p, dyn_smem, s));',
             '    ck(cudaLaunchKernel(fn, dim3(grid_x), dim3(v122_fn_block_x(fn)), p, dyn_smem, s));')

    s = once(s, '#include "Astra-R256.cu"', '#include "Astra-R256.cu"\n#include "Astra-Struct.cu"')
    s = once(s, '    r256_test::run();', '    r256_test::run();\n    struct_test::run();')
    s = once(s, '    r256_check_gpu();', '    r256_check_gpu();\n    struct_check_gpu();')

    # Wire xswz packers
    s = once(s, '    const void* fn_nop8_b = scan_lookup_v122("r256_nop8_pack_b");',
             '    const void* fn_nop8_b = scan_lookup_v122("r256_nop8_pack_b");\n'
             '    const void* fn_xswz_a = scan_lookup_v122("xswz_pack_a");\n'
             '    const void* fn_xswz_b = scan_lookup_v122("xswz_pack_b32");')
    s = once(s, 'fn_nop8_a && fn_nop8_b,"missing reference or pack symbol");',
             'fn_nop8_a && fn_nop8_b && fn_xswz_a && fn_xswz_b,"missing reference or pack symbol");')
    s = once(s, '    v122_check_resource(fn_nop8_b,"r256_nop8_pack_b",6);',
             '    v122_check_resource(fn_nop8_b,"r256_nop8_pack_b",6);\n'
             '    v122_check_resource(fn_xswz_a,"xswz_pack_a",6);\n'
             '    v122_check_resource(fn_xswz_b,"xswz_pack_b32",6);')
    s = once(s, '        v122_check_resource(prod[i],label.c_str(),2,v122_dyn_smem(arms[i]));\n'
                '        v122_check_resource(counted[i],(label+"_fb").c_str(),2,v122_dyn_smem(arms[i]));',
             '        v122_check_resource(prod[i],label.c_str(),v122_min_cta(arms[i]),v122_dyn_smem(arms[i]));\n'
             '        v122_check_resource(counted[i],(label+"_fb").c_str(),v122_min_cta(arms[i]),v122_dyn_smem(arms[i]));')

    # 4 bench arms: R256_EB6, R256_XSWZ, 64X32_3CTA, 64X32_W32
    s = once(s, 'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_R256_EB4,v122::ARM_R256_NOP8_EB6,v122::ARM_R256_NOP8_EB4};',
             'const v122::Arm arms[n_arms]={v122::ARM_R256_EB6,v122::ARM_R256_XSWZ,v122::ARM_64X32_3CTA,v122::ARM_64X32_W32};')
    s = once(s, '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("r256e4_scan"),
        scan_lookup_v122("r256n_scan"),scan_lookup_v122("r256n4_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("r256e4_scan_fb"),
        scan_lookup_v122("r256n_scan_fb"),scan_lookup_v122("r256n4_scan_fb")};''', '''    const void* prod[n_arms]={scan_lookup_v122("r256_scan"),scan_lookup_v122("xswz_scan"),
        scan_lookup_v122("s3cta_scan"),scan_lookup_v122("sw32_scan")};
    const void* counted[n_arms]={scan_lookup_v122("r256_scan_fb"),scan_lookup_v122("xswz_scan_fb"),
        scan_lookup_v122("s3cta_scan_fb"),scan_lookup_v122("sw32_scan_fb")};''')

    # Repack XSWZ before arm i==1 in validation (arms 1,2,3 all share xswz_pack_a + xswz_pack_b32!)
    s = once(s, '''            } else if(i==2) {
                v122_launch(fn_nop8_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_nop8_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''', '''            } else if(i==1) {
                v122_launch(fn_xswz_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_xswz_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }''')

    # ABBA packA / packB dispatch (pb_5p = R256, pb_nop8 = XSWZ B32 — exact same 194 MiB!)
    s = once(s, 'v122::uses_nop8(arms[a]) ? fn_nop8_a : fn_r256_a,',
             'v122::uses_xswz(arms[a]) ? fn_xswz_a : fn_r256_a,')
    s = once(s, 'v122::uses_nop8(arm) ? pb_nop8.p : pb_5p.p,',
             'v122::uses_xswz(arm) ? pb_nop8.p : pb_5p.p,')
    s = once(s, 'v122_launch(fn_nop8_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);',
             'v122_launch(fn_xswz_b, dim3(10240 * 128 / 32), dim3(256), nullptr, db.p, pb_nop8.p);')
    s = once(s, 'std::printf("[R256] epoch_packB_ms R256=%.4f NOP8=%.4f\\n", packB_ms, packB_nop8);',
             'std::printf("[STRUCT] epoch_packB_ms R256=%.4f XSWZ_B32=%.4f\\n", packB_ms, packB_nop8);')

    # Upgrade STEP2B_BURST to 3s steady-state with NVML W, Energy-diff W, SM_MHz, and cyc_K32 (normalized per 64x64 K32!)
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

    new_burst = '''    std::printf("\\n[STRUCT_STEP2B_STEADY] 3s thermal-steady full (packA+scan) burst per arm (150 warmup + 400 timed, NVML=%s, PL=%.1fW, sms=%d, vs R256_EB6)\\n",
        nvml.ok ? "ON" : "OFF", nvml.power_limit_w(), prop.multiProcessorCount);
    std::printf("%-20s | %8s | %9s | %8s | %7s | %7s | %7s | %8s | %9s\\n",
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
        const double eq_cyc = (double(avg_fu) * 1000.0 * mhz * double(prop.multiProcessorCount)) / 512000.0;
        const double pw  = median_d(pwr_s);
        const double ew  = (e1_mj > e0_mj && total_ms > 1.0f) ? (double(e1_mj - e0_mj) / double(total_ms)) : 0.0;
        const double tpw = (pw > 1.0) ? (ftmac / pw) : 0.0;
        std::printf("%-20s | %8.4f | %9.4f | %+7.2f%% | %7.1f | %7.1f | %7.2f | %8.2f | %9.5f\\n",
            v122_arm_name(arms[a]), avg_fu, ftmac, vs, mhz, eq_cyc, pw, ew, tpw);
    }'''
    s = once(s, old_burst, new_burst)

    s = s.replace('[R256_BASE]', '[STRUCT_BASE]').replace('[R256_PAIR]', '[STRUCT_PAIR]')
    s = s.replace('[R256_RESULT]', '[STRUCT_RESULT]').replace('[R256_BENCH_DONE]', '[STRUCT_BENCH_DONE]')
    s = once(s, 'best==0?"r256":best==1?"r256e4":best==2?"r256n":"r256n4"',
             'best==0?"r256":best==1?"xswz":best==2?"3cta":"w32"')
    return s


def driver(s):
    s = once(s, 'int astra_r256_selftest();',
             'int astra_r256_selftest();\nint astra_struct_selftest();')
    s = once(s, 'return astra_r256_selftest();', 'return astra_struct_selftest();')
    return s.replace('--r256-', '--struct-').replace('[R256] arm=', '[STRUCT] arm=')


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
        f.write('AstraStruct_v1=R256_EB6(frozen 16w), XSWZ(64x64 0-pad+FMNMX 1-VOTE), 64X32_3CTA(24w/SM <=80r), 64X32_W32(32w/SM <=64r 45.6K L1)\n')


def sm89_max_blocks_t(regs, smem, threads):
    """Exact SM89 max blocks/SM for arbitrary CTA thread count (256 or 512)."""
    warps = threads // 32
    # SM89: 65536 regs/SM (256-reg alloc granularity per warp), 101376 B max SMEM, 48 warps/SM, 24 CTAs/SM
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    reg_blocks = 65536 // (regs_per_warp * warps) if regs_per_warp else 24
    smem_blocks = 101376 // smem if smem else 24
    return min(reg_blocks, smem_blocks, 48 // warps, 24)


def classify_pipe_counts(lines):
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
    for _, ins in hot:
        toks = ins.split()
        op = toks[1] if toks[0].startswith('@') else toks[0]
        base = op.split('.')[0]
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
        ('packA_xswz',   'xswz_packILi1600ELi64E'),
        ('packB_xswz',   'xswz_packILi10240ELi32E'),
        ('R256',         'r256_scan_db2ctaILi0ELi1ELb0E'),
        ('R256_fb',      'r256_scan_db2ctaILi0ELi1ELb1E'),
        ('XSWZ',         'xswz_64x64_scanILb0E'),
        ('XSWZ_fb',      'xswz_64x64_scanILb1E'),
        ('S3CTA',        'xswz_64x32_3cta_scanILb0E'),
        ('S3CTA_fb',     'xswz_64x32_3cta_scanILb1E'),
        ('SW32',         'xswz_64x32_w32_scanILb0E'),
        ('SW32_fb',      'xswz_64x32_w32_scanILb1E'),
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
            if label.startswith('SW32'):
                dyn_smem, thr, min_occ, exp_s8, exp_e5, min_bar = 28416, 512, 2, 8, 2, 12
            elif label.startswith('S3CTA'):
                dyn_smem, thr, min_occ, exp_s8, exp_e5, min_bar = 28416, 256, 3, 16, 4, 24
            elif label.startswith('XSWZ'):
                dyn_smem, thr, min_occ, exp_s8, exp_e5, min_bar = 37888, 256, 2, 32, 8, 40
            else:
                dyn_smem, thr, min_occ, exp_s8, exp_e5, min_bar = 38400, 256, 2, 32, 8, 40
            vals['threads'] = thr
            vals['occ'] = sm89_max_blocks_t(vals['regs'], dyn_smem + vals['smem'], thr)
            vals['warps_sm'] = vals['occ'] * (thr // 32)
            vals['imma_s8'] = asm.count('IMMA.16832.S8')
            vals['qmma'] = asm.count('QMMA.16832')
            vals['ldsm'] = asm.count('LDSM.')
            vals['ldgsts'] = asm.count('LDGSTS.')
            vals.update(classify_pipe_counts(lines))
            if vals['occ'] < min_occ:
                errors.append(label + f" occupancy occ={vals['occ']} < {min_occ} (regs={vals['regs']})")
            if not label.endswith('_fb'):
                if vals['loop_kb'] >= 16.0 or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label + f" hot loop kb={vals['loop_kb']} call={vals['inner_call']}")
                if vals['ldg_loop'] != 0:
                    errors.append(f"{label} ldg_loop={vals['ldg_loop']} != 0")
                if (vals['imma_s8'], vals['qmma'], vals['wide_loop']) != (exp_s8, exp_e5, 0):
                    errors.append(f"{label} unexpected MMA/WIDE {(vals['imma_s8'], vals['qmma'], vals['wide_loop'])}")
                if vals['bar_after'] < min_bar:
                    errors.append(f"{label} BAR_AFT={vals['bar_after']} < {min_bar}")
        print(label, json.dumps(vals, sort_keys=True), flush=True)

    print('\n=== TRUE PER-PIPE SM89 HOT-LOOP BREAKDOWN (Astra-Struct v1) ===', flush=True)
    for label in ('R256', 'XSWZ', 'S3CTA', 'SW32'):
        r = report[label]
        p = r['pipes']
        print(f"{label:6s} | thr={r['threads']:3d} regs={r['regs']:3d} occ={r['occ']} w/SM={r['warps_sm']:2d} kb={r['loop_kb']:5.2f} bar={r['bar_after']:2d} | "
              f"hot={r['hot_true']:3d} cold={r['cold_true']:3d} | "
              f"INT32={p.get('int32_alu',0):3d} FP32={p.get('fp32',0):2d} FP16={p.get('fp16',0):2d} "
              f"XU={p.get('xu',0):2d} TEN={p.get('tensor',0):2d} LSU={p.get('lsu',0):2d} CTRL={p.get('ctrl_uniform',0):2d} | "
              f"vote={r['loop_vote']} ldg={r['ldg_loop']} spill={r['spill_ld']}/{r['spill_st']}", flush=True)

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
