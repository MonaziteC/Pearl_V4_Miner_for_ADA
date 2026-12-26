#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build the dual-mode Astra-R240-S64 miner on a pinned EB6 checkout."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import shutil
import textwrap

PIN = 'ae8fbf14c9ceaa7ca14bc1754390ca6e33542b75'
TRIAL = 'Astra-R240-S64'
OUT = Path('build/audit')
BLOBS = {
    'kernels/ada_v122_kernels.cuh': 'ed40be919a96845e496fa7728d22964ac774f626',
    'kernels/scan_v122.cu': 'd0c7b608f790c46c0a80d6ebb870018bcdc19775',
    'kernels/ada_v100_kernels.cuh': '840b172b07720f23e1ef79e4fb026ed8c16a29fc',
    'kernels/scan_fallback38.cu': 'eeee710bcc48b97e7c76427f0cff6eebf729e4d6',
    'experiments/fp8/probe.cu': '36060939c5ddb6cade10acf58cc2606b9128b2fd',
}


HERE = Path(__file__).resolve().parent


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Expected one frozen source anchor: ' + old[:100])
    return text.replace(old, new)


def full_power(src):
    """Extend the pinned v122_run_bench, retaining its actual Step 2 loop."""
    # Preserve the five V122 controls. Run the original Step 1 twice so both
    # input sets have independent 319 digests before using either packer.
    first = src.index('    ck(cudaMemcpy(da.p, ha_stress.data()')
    primary = src.index('    // STEP 2: PRIMARY FULL-POWER')
    end = src.index('    // STEP 2B: STEADY-STATE')
    header, gate, body = src[:first], src[first:primary], src[primary:end]
    header = once(header, 'int v122_run_bench(int dev) {',
                  '#include "Astra-R240-S64.cu"\n\nint v122_run_bench(int dev) {\n    s64_test::run();')
    header = once(header, '    nvml.init(pci_id);',
                  '    nvml.init(pci_id);\n    require(prop.major==8 && prop.minor==9,"SM89 required");')
    header = header.replace('    Buffer<unsigned long long> ddiag(8);\n', '')
    header += '''    v122_check_resource(fn_arm319, "CTRL_319", 3);
    edge_test();
    S64Bench s64(da.p,db.p,pa_5p.p,dkey.p,dbound.p,dcnt.p,dhits.p,ddig.p);
    auto validate = [&](bool stress) -> int {
        std::printf("[V122_STEP1] input=%s\\n", stress ? "stress" : "regular");
        const auto& input_a = stress ? ha_stress : ha_real;
        const auto& input_b = stress ? hb_stress : hb_real;
'''
    gate = gate[:gate.rindex('    // ====')].replace('ha_stress', 'input_a').replace('hb_stress', 'input_b')
    for counter, anchor in [('cnt', 'ref_hits.resize(cnt);'),
                            ('cnt', 'std::vector<uint32_t> hits(cnt);'),
                            ('cnt2', 'std::vector<uint32_t> hits2(cnt2);')]:
        gate = once(gate, anchor, f'require({counter}<=TILES,"V122 hit overflow");\n        '+anchor)
    header += textwrap.indent(gate, '    ')
    header += '''        s64.check(stress, ref_dig, ref_hits);
        return 0;
    };
    if (int rc=validate(true)) return rc;
    if (int rc=validate(false)) return rc;

'''

    # Step 2 is the full-power measurement. Step 2B (separate 175 W
    # diagnostic) and Step 3 (cycle counters) do not run in this package.
    body = body[:body.rindex('    // ====')]
    body = once(body, 'const v122::Arm arms[5]', 'const v122::Arm arms[]')
    body = once(body, 'v122::ARM_LT_EB6F2I_JMAX\n    };',
                'v122::ARM_LT_EB6F2I_JMAX, v122::ARM_ASTRA_S64\n    };')
    body = once(body, 'ArmStats stats[5];', '''constexpr int n_arms = int(sizeof(arms)/sizeof(arms[0]));
    ArmStats stats[n_arms];''')
    if body.count('a < 5;') != 3 or body.count('pack_a_now();') != 2:
        raise ValueError('Unexpected V122 loop or pack sites')
    body = body.replace('a < 5;', 'a < n_arms;').replace('a = 4; a >= 0;', 'a = n_arms - 1; a >= 0;')
    body = once(body, 'auto pack_a_now = [&]() {', 'auto pack_a_now = [&](v122::Arm arm) {')
    body = once(body, 'v122_launch(fn_pack_a,', 'v122_launch(arm == v122::ARM_ASTRA_S64 ? s64.fn_a : fn_pack_a,')
    body = body.replace('pack_a_now();','pack_a_now(arms[a]);')
    body = once(body, '        const void* fn = nullptr;', '''        if (arm == v122::ARM_ASTRA_S64) {
            s64.scan(dig_dst,count_fb);
            return;
        }
        const void* fn = nullptr;''')
    anchor = 'ck(cudaEventElapsedTime(&packB_ms, ev0, ev1));'
    body = once(body, anchor, anchor+'\n    s64.prepare_epoch(ev0,ev1);')
    # Counted repair tiles and V122 fallback counters measure different units.
    body = once(body, '%7u\\n",', '%7s\\n",')
    body = once(body, 'vs_sc, vs_fu, stats[a].real_fb);',
                'vs_sc, vs_fu, arms[a]==v122::ARM_ASTRA_S64 ? "-" : std::to_string(stats[a].real_fb).c_str());')
    body = once(body, '    auto measure_one =',
                '    std::puts("[Bench] V122 full-power ABBA | 6 rounds | 12 samples per arm");\n    auto measure_one =')
    body += r'''    for (const auto& sample : stats) {
        require(sample.pa.size()==2*ROUNDS && sample.sc.size()==2*ROUNDS &&
                sample.fu.size()==2*ROUNDS, "incomplete ABBA samples");
    }
    auto full_ms = [&](v122::Arm arm) -> double {
        for (int a=0; a<n_arms; ++a) if (arms[a]==arm) return median_of(stats[a].fu);
        throw std::runtime_error("missing comparison arm");
    };
    const double eb6 = full_ms(v122::ARM_LT_EB6F2I);
    const double trial = full_ms(v122::ARM_ASTRA_S64);
    const double rate = macs / (trial * 1e9);
    std::printf("[S64] epoch_packB_ms=%.4f repair_probe_ms=%.4f (repair included in scan and Full)\n",
                s64.pack_b_ms,s64.repair_ms);
    std::printf("[ASTRA_S64_BENCH_DONE] full_TMAC=%.4f EB6=%.4f delta=%+.3f%% target=8.2 %s\n",
                rate,macs/(eb6*1e9),100.*(eb6/trial-1.),rate>=8.2 && trial<eb6 ? "met" : "missed");
    ck(cudaEventDestroy(ev0)); ck(cudaEventDestroy(ev1)); ck(cudaEventDestroy(ev2));
    return 0;
}
'''
    # Fail the build if the V122 measurement or the ABBA order drifts.
    a = src.index('    auto measure_one =')
    b = src.index('    const double macs =', a)
    original = src[a:b]
    normalized = body[body.index('    auto measure_one ='):body.index('    const double macs =')]
    normalized = normalized.replace('pack_a_now(arms[a]);', 'pack_a_now();')
    normalized = normalized.replace('a < n_arms;', 'a < 5;').replace('a = n_arms - 1;', 'a = 4;')
    if normalized != original or 'steady_clock' in body:
        raise ValueError('V122 measurement loop changed')
    print('Full-power V122 measure_one and ABBA schedule verified, 6 rounds, 12 samples per arm')
    return header + body


def patch_sources():
    # Keep the registered V122 ABI and the original EB6 control. Do not
    # change the miner host, proof verifier, reference or transport.
    kernels = Path('kernels')
    for ext in ('.cu', '.cuh', '-test.h'):
        shutil.copyfile(HERE/(TRIAL+ext), kernels/(TRIAL+ext))

    def edit(name, transform):
        src = kernels / name
        src.write_bytes(transform(src.read_text(encoding='utf8')).encode())

    edit('ada_v122_kernels.cuh', lambda t: once(t, 'ARM_319              = 5 ',
        'ARM_ASTRA_S64        = 6,\n    ARM_319              = 5 '))

    def registry(t):
        t = '#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n' + t
        t = once(t, '#include "ada_v122_kernels.cuh"',
                 '#include "ada_v122_kernels.cuh"\n#include "Astra-R240-S64.cuh"')
        marker = '    if (!std::strcmp(name, "v122_pack_a"))'
        t = once(t, marker, '''    if (!std::strcmp(name, "astra_s64_scan"))   return reinterpret_cast<const void*>(astra_s64::astra_s64_scan);
    if (!std::strcmp(name, "astra_s64_pack_a")) return reinterpret_cast<const void*>(astra_s64::astra_s64_pack<1600>);
    if (!std::strcmp(name, "astra_s64_pack_b")) return reinterpret_cast<const void*>(astra_s64::astra_s64_pack<10240>);
''' + marker)
        t = once(t, 'if (!env || !*env) return v122::ARM_BASE_SMEM5P_EB;',
                 'if (!env || !*env || !std::strcmp(env, "s64")) return v122::ARM_ASTRA_S64;')
        t = once(t, 'ADA_V122_ARM must be one of: ', 'ADA_V122_ARM must be one of: s64, ')
        t = once(t, 'case v122::ARM_319:', 'case v122::ARM_ASTRA_S64: return "ASTRA_R240_S64";\n        case v122::ARM_319:')
        return full_power(t)

    edit('scan_v122.cu', registry)
    edit('scan_dispatch38.cu', lambda t: once(t, 'const void* scan_lookup_v122(const char*);',
        '''void astra_s64_launch_live(cudaStream_t stream, const uint8_t* pa, const uint8_t* pb,
    const uint8_t* a, const uint8_t* b, const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* dig);
const void* scan_lookup_v122(const char*);'''))

    def dispatch(t):
        t = once(t, 'v122::Arm active_arm = v122::ARM_BASE_SMEM5P_EB;',
                 'v122::Arm active_arm = v122::ARM_ASTRA_S64;')
        t = once(t, 'const char* scan_name(v122::Arm arm) const {',
                 'const char* scan_name(v122::Arm arm) const {\n        if (arm == v122::ARM_ASTRA_S64) return "astra_s64_scan";')
        for side in ('a','b'):
            t = once(t, f'scan_ref32("v122_pack_{side}")',
                     f'scan_ref32(v.active_arm == v122::ARM_ASTRA_S64 ? "astra_s64_pack_{side}" : "v122_pack_{side}")')
        t = once(t, 'v122b.active_arm = v122_selected_arm();',
                 '''const auto selected = v122_selected_arm();
        if (selected != v122b.active_arm) v122b.owner_b.reset();
        v122b.active_arm = selected;''')
        # Admission must exercise exactly the same queue and repair kernels as
        # the scan stream. Original full digest and both hit-set checks stay.
        t = once(t, '''                v122_launch_scan_on(vfn, gx, dsm, nullptr,
                    v122b.pa->p, v122b.pb->p,
                    z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);''',
                 '''                if (v122b.active_arm == v122::ARM_ASTRA_S64) {
                    astra_s64_launch_live(nullptr, v122b.pa->p, v122b.pb->p,
                        job->a->p, job->b->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst);
                } else {
                    v122_launch_scan_on(vfn, gx, dsm, nullptr,
                        v122b.pa->p, v122b.pb->p,
                        z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                }''')
        t = once(t, '''            v122_launch_scan_on(scan_ref32(v122b.scan_name(v122b.active_arm)),
                v122_grid_x(v122b.active_arm), v122_dyn_smem(v122b.active_arm), scan_stream,
                v122b.pa->p, v122b.pb->p,
                slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);''',
                 '''            if (v122b.active_arm == v122::ARM_ASTRA_S64) {
                astra_s64_launch_live(scan_stream, v122b.pa->p, v122b.pb->p,
                    ap, bp, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p);
            } else {
                v122_launch_scan_on(scan_ref32(v122b.scan_name(v122b.active_arm)),
                    v122_grid_x(v122b.active_arm), v122_dyn_smem(v122b.active_arm), scan_stream,
                    v122b.pa->p, v122b.pb->p,
                    slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
            }''')
        if t.count('astra_s64_launch_live(') != 2 or 'v122_dig != reference_digest || v122_hits != expected' not in t or 'run_v122(nullptr) != expected' not in t:
            raise ValueError('S64 dispatch or independent admission missing')
        return t

    edit('ada_v38_release.cuh', dispatch)

    def driver(t):
        t = once(t, 'int v122_run_bench(int dev);',
                 '''int v122_run_bench(int dev);
int astra_s64_selftest();
extern "C" const char* pm_payload_selected_arm();''')
        anchor = '    if(argc==3&&std::string(argv[1])=="--v122-bench")'
        return once(t, anchor, '''    if(argc==2&&std::string(argv[1])=="--s64-info"){
        const std::string arm = pm_payload_selected_arm();
        std::printf("[S64] arm=%s bench=V122_ABBA rounds=6 samples=12 live=V122\\n",arm.c_str());
        return arm=="INVALID_ARM" ? 1 : 0;
    }
    if(argc==2&&std::string(argv[1])=="--s64-selftest")return astra_s64_selftest();
    if(argc==3&&std::string(argv[1])=="--s64-bench")return v122_run_bench(std::stoi(argv[2]));
''' + anchor)

    edit('scan_driver38.cu', driver)


def prepare(head):
    if not re.fullmatch('[0-9a-f]{40}', head):
        raise ValueError('Missing research commit')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != PIN:
        raise ValueError('Expected frozen EB6 checkout')
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], check=True)
    for name, digest in BLOBS.items():
        b = Path(name).read_bytes()
        if hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest() != digest:
            raise ValueError('Unexpected source ' + name)
    patch_sources()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'COMMIT.txt').write_text(f'research={head}\ncontrol={PIN}\n', encoding='ascii')


def audit():
    # Reuse the exact loop and branch accounting used for the baseline.
    spec = importlib.util.spec_from_file_location('audit_eb6', 'scripts/audit_v122_dll.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    ptx = api.parse_ptxas(str(OUT/'v122-ptxas.txt'))
    ptx.update(api.parse_ptxas(str(OUT/'rtz-fallback-ptxas.txt')))
    exe = Path('build/dist/fp8-payload.dll')
    blocks = api.parse_sass_blocks(api.run_cmd(['cuobjdump', '--dump-sass', str(exe)]))
    report = {}
    errors = []
    for label, marker in [('CTRL319', r'ada_scan32_v79.*Li319'),
                          ('EB6', r'v122_scan_db2ctaILi1ELi1ELi0ELb0ELb0E'),
                          ('S64', 'astra_s64_scan'), ('repair', 'astra_s64_repair'),
                          ('packA', 'astra_s64_packILi1600E'), ('packB', 'astra_s64_packILi10240E')]:
        matches = [fn for fn in blocks if re.search(marker, fn)]
        if len(matches) != 1 or matches[0] not in ptx:
            raise ValueError(f'Expected one linked {label} and matching compiler record, saw {matches}')
        fn, = matches
        lines = blocks[fn]
        asm = '\n'.join(lines)
        (OUT / (label + '.sass')).write_text(asm, encoding='utf8')
        vals = {**ptx[fn], **api.analyze_sass(lines)}
        report[label] = vals
        if not vals['regs'] or any(vals[k] for k in ('ldl','spill_ld','spill_st')):
            errors.append(label+' missing register record or local memory traffic')
        if label in ('S64', 'EB6'):
            vals['occ'] = api.sm89_max_blocks(vals['regs'], 49920 + vals['smem'])
            vals['imma'] = asm.count('IMMA.16832')
            vals['qmma'] = asm.count('QMMA.16832')
            vals['wide15360'] = len(re.findall(r'IMAD\.WIDE[^\n]*0x3c00,',asm))
            if vals['regs'] > 128 or vals['occ'] < 2 or vals['loop_kb'] >= 16:
                errors.append(label+' capacity limit')
            if vals['ldg_loop'] or vals['inner_call'] or vals['cg']:
                errors.append(label+' unexpected hot load/call/cache mode')
            if (vals['imma'], vals['qmma']) != (24,8):
                errors.append(label+' incorrect count for loop plus peeled tail')
            if (label=='EB6' and vals['wide15360']!=32) or (label=='S64' and vals['wide15360']):
                errors.append(label+' unexpected wide reconstruction')
        print(label, json.dumps(vals,sort_keys=True),flush=True)
    print('Hot instruction delta:',report['S64']['hot']-report['EB6']['hot'])
    (OUT/'audit.json').write_text(json.dumps(dict(kernels=report,errors=errors),indent=2),encoding='utf8')
    if errors:
        raise ValueError('; '.join(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['audit']:
        audit()
    elif len(sys.argv)==3 and sys.argv[1]=='prepare':
        prepare(sys.argv[2])
    else:
        raise SystemExit('Use prepare RESEARCH_SHA or audit in the pinned checkout')
