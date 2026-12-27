#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build N9 on a pinned EB6 checkout without changing the host or verifier."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import textwrap

PIN = 'ae8fbf14c9ceaa7ca14bc1754390ca6e33542b75'
HERE = Path(__file__).resolve().parent
OUT = Path('build/audit')
TRIAL = 'Astra-R240-N9'
BLOBS = {
    'kernels/ada_v122_kernels.cuh': 'ed40be919a96845e496fa7728d22964ac774f626',
    'kernels/scan_v122.cu': 'd0c7b608f790c46c0a80d6ebb870018bcdc19775',
    'kernels/ada_v100_kernels.cuh': '840b172b07720f23e1ef79e4fb026ed8c16a29fc',
    'kernels/ada_v74_valuation.h': '5c440929dfeb94234058fcabf86a59e6ea2061a0',
    'kernels/ada_v38_release.cuh': '847f91749403ca7166f31e3add183f4226ad18c1',
    'kernels/scan_driver38.cu': '155982d9e537e89dcb3d98e7b1b5935f451d9b29',
    'kernels/scan_fallback38.cu': 'eeee710bcc48b97e7c76427f0cff6eebf729e4d6',
    'experiments/fp8/probe.cu': '36060939c5ddb6cade10acf58cc2606b9128b2fd',
    'scripts/audit_v122_dll.py': '9dfba0a960e12a33026988f2cda1db8192ecc519',
}


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError('Unexpected frozen source anchor: '+old[:80])
    return src.replace(old, new)


def kernels(src):
    # The first template parameter is the replay policy. Preserve values
    # 0 and 1 (including the EB6 symbols). 2/3 use the same lazy tiny replay.
    src = once(src, '    ARM_319              = 5 ', '''    ARM_N9 = 6, ARM_N9F = 7,
    ARM_319              = 5 ''')
    anchor = '#if defined(__CUDACC__) && defined(ADA_V122_DEFINE_KERNELS)'
    src = once(src, anchor, '''inline bool uses_n9(Arm arm) { return arm == ARM_N9 || arm == ARM_N9F; }
constexpr int FINE_N9 = 2, FUSED_N9 = 3;
#include "Astra-R240-N9.cuh"
''' + anchor)
    anchor = '        pending_pair_5p_bra(ap, bp0, bp1, pair, da_dp, db_dp0, db_dp1, m0, m1);'
    src = once(src, anchor, '''        if constexpr (LAZY_TINY == FINE_N9 || LAZY_TINY == FUSED_N9) {
            pending_pair_n9<LAZY_TINY == FUSED_N9>(ap,bp0,bp1,pair,da_dp,db_dp0,db_dp1,m0,m1);
        } else {
    '''+anchor+'''
        }''')
    src = once(src, 'if constexpr (LAZY_TINY == 1)', 'if constexpr (LAZY_TINY != 0)')
    # Derive the N9 packer from the original, changing only its three masks.
    begin = src.index('template<int ROWS>\n__global__ void __maxnreg__(36) v122_pack(')
    end = src.index('\n#endif', begin)
    pack = once(src[begin:end], 'v122_pack(', 'n9_pack(')
    i = pack.index('        const uint32_t cross =')
    j = pack.index('        *reinterpret_cast<uint4*>', i)
    pack = pack[:i] + '''        uint32_t N, cross, Dp;
        n9_planes(a,b,c,d,N,cross,Dp);
''' + pack[j:]
    return src[:end]+pack+src[end:]


def live(src):
    src = once(src, 'v122::Arm active_arm = v122::ARM_BASE_SMEM5P_EB;',
               'v122::Arm active_arm = v122::ARM_N9F;')
    src = once(src, 'const char* scan_name(v122::Arm arm) const {',
               '''const char* scan_name(v122::Arm arm) const {
        if (arm == v122::ARM_N9)  return "n9_scan";
        if (arm == v122::ARM_N9F) return "n9f_scan";''')
    src = once(src, 'v122b.active_arm = v122_selected_arm();',
               '''const auto selected = v122_selected_arm();
        if (v122b.active_arm != selected) v122b.owner_b.reset();
        v122b.active_arm = selected;''')
    for side in ('a','b'):
        src = once(src, f'scan_ref32("v122_pack_{side}")',
                   f'scan_ref32(v122::uses_n9(v.active_arm) ? "n9_pack_{side}" : "v122_pack_{side}")')
    for check in ('v122_dig != reference_digest || v122_hits != expected',
                  'run_v122(nullptr) != expected', 'v122b.scan_name(v122b.active_arm)'):
        if check not in src:
            raise ValueError('V122 admission missing')
    return src


def driver(src):
    src = once(src, 'int v122_run_bench(int dev);', '''int v122_run_bench(int dev);
int astra_n9_selftest();
extern "C" const char* pm_payload_selected_arm();''')
    mark = '    if(argc==3&&std::string(argv[1])=="--v122-bench")'
    return once(src, mark, r'''    if(argc==2&&std::string(argv[1])=="--n9-info"){
        const std::string arm=pm_payload_selected_arm();
        std::printf("[N9] arm=%s bench=V122_ABBA rounds=6 samples=12 live=V122\n",arm.c_str());
        return arm=="INVALID_ARM" ? 1 : 0;
    }
    if(argc==2&&std::string(argv[1])=="--n9-selftest")return astra_n9_selftest();
    if(argc==3&&std::string(argv[1])=="--n9-bench")return v122_run_bench(std::stoi(argv[2]));
''' + mark)


def registry(src):
    src = '#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n' + src
    start = '    if (!std::strcmp(name, "v122_pack_a"))'
    src = once(src, start, '''    if (!std::strcmp(name,"n9_pack_a")) return reinterpret_cast<const void*>(v122::n9_pack<1600>);
    if (!std::strcmp(name,"n9_pack_b")) return reinterpret_cast<const void*>(v122::n9_pack<10240>);
    if (!std::strcmp(name,"n9_scan")) return reinterpret_cast<const void*>(v122::v122_scan_db2cta<v122::FINE_N9,1,0,false,false>);
    if (!std::strcmp(name,"n9_scan_fb")) return reinterpret_cast<const void*>(v122::v122_scan_db2cta<v122::FINE_N9,1,0,true,false>);
    if (!std::strcmp(name,"n9f_scan")) return reinterpret_cast<const void*>(v122::v122_scan_db2cta<v122::FUSED_N9,1,0,false,false>);
    if (!std::strcmp(name,"n9f_scan_fb")) return reinterpret_cast<const void*>(v122::v122_scan_db2cta<v122::FUSED_N9,1,0,true,false>);
''' + start)
    src = once(src, 'if (!env || !*env) return v122::ARM_BASE_SMEM5P_EB;',
               '''if (!env || !*env || !std::strcmp(env,"n9f")) return v122::ARM_N9F;
    if (!std::strcmp(env,"n9")) return v122::ARM_N9;''')
    src = once(src, 'ADA_V122_ARM must be one of: ', 'ADA_V122_ARM must be one of: n9f, n9, ')
    src = once(src, 'case v122::ARM_319:', '''case v122::ARM_N9: return "ASTRA_R240_N9";
        case v122::ARM_N9F: return "ASTRA_R240_N9F";
        case v122::ARM_319:''')
    return bench(src)


def bench(src):
    # Reuse both the original validation and its event timing loop. No wall
    # timer, steady-state diagnostic or X-ray pass in the Windows menu.
    start = src.index('    ck(cudaMemcpy(da.p, ha_stress.data()')
    primary = src.index('    // STEP 2: PRIMARY FULL-POWER')
    finish = src.index('    // STEP 2B: STEADY-STATE')
    header, gate, body = src[:start], src[start:primary], src[primary:finish]
    header = once(header, 'int v122_run_bench(int dev) {',
                  '#include "Astra-R240-N9.cu"\n\nint v122_run_bench(int dev) {\n    n9_test::run();')
    header = once(header, '    nvml.init(pci_id);',
                  '    nvml.init(pci_id);\n    require(prop.major==8 && prop.minor==9,"SM89 required");')
    header = once(header, 'primary_baseline=V122_BASE_SMEM5P_EB', 'primary_baseline=V122_LT_EB6F2I')
    i = header.index('    const void* fn_base ')
    j = header.index('    constexpr int M = 1600, N = 10240',i)
    header = header[:i]+'''    const void* fn_n9_a = scan_lookup_v122("n9_pack_a");
    const void* fn_n9_b = scan_lookup_v122("n9_pack_b");
    constexpr int n_arms = 3;
    const v122::Arm arms[n_arms]={v122::ARM_LT_EB6F2I,v122::ARM_N9,v122::ARM_N9F};
    const void* prod[n_arms]={scan_lookup_v122("v122_lt_eb6f2i"),
        scan_lookup_v122("n9_scan"),scan_lookup_v122("n9f_scan")};
    const void* counted[n_arms]={scan_lookup_v122("v122_lt_eb6f2i_fb"),
        scan_lookup_v122("n9_scan_fb"),scan_lookup_v122("n9f_scan_fb")};
    require(fn_tri_a && fn_tri_b && fn_arm319 && fn_pack_a && fn_pack_b &&
            fn_n9_a && fn_n9_b,"missing reference or pack symbol");
    v122_check_resource(fn_arm319,"CTRL_319",3);
    v122_check_resource(fn_pack_a,"v122_pack_a",6);
    v122_check_resource(fn_pack_b,"v122_pack_b",6);
    v122_check_resource(fn_n9_a,"n9_pack_a",6);
    v122_check_resource(fn_n9_b,"n9_pack_b",6);
    for (int i=0;i<n_arms;++i) {
        require(prod[i] && counted[i],"missing scan symbol");
        const std::string label=v122_arm_name(arms[i]);
        v122_check_resource(prod[i],label.c_str(),2,v122::SMEM_DB2);
        v122_check_resource(counted[i],(label+"_fb").c_str(),2,v122::SMEM_DB2);
    }
    n9_check_gpu();
''' + header[j:]
    header = once(header, '    Buffer<unsigned long long> ddiag(8);',
                  '    Buffer<uint8_t> pb_n9(160u * 128u * v122::STRIDE_5P);')
    header += '''    auto validate = [&](bool stress) -> int {
        std::printf("[V122_STEP1] input=%s\\\\n",stress ? "stress" : "regular");
        const auto& input_a=stress ? ha_stress : ha_real;
        const auto& input_b=stress ? hb_stress : hb_real;
'''
    gate = gate[:gate.index('    if (!verify_v122(')].replace('ha_stress','input_a').replace('hb_stress','input_b')
    for count, mark in [('cnt','ref_hits.resize(cnt);'), ('cnt','std::vector<uint32_t> hits(cnt);'),
                        ('cnt2','std::vector<uint32_t> hits2(cnt2);')]:
        gate = once(gate, mark, f'require({count}<=TILES,"hit overflow");\n        '+mark)
    # Check the production kernel's digest too, separately from COUNT_FB.
    mark = '        const bool ok = (diff_words == 0 && hits == ref_hits && hits2 == ref_hits);'
    gate = once(gate, mark, '''        ck(cudaMemset(dcnt.p, 0, 4));
        ck(cudaMemset(ddig.p, 0xff, TILES * 8 * 4));
        v122_launch_scan_on(fn_prod,gx,dsm,nullptr,pa_5p.p,pb_5p.p,dkey.p,dbound.p,
            dcnt.p,dhits.p,ddig.p,nullptr,nullptr);
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(cand_dig.data(),ddig.p,TILES*8*4,cudaMemcpyDeviceToHost));
        uint32_t cnt3=0;
        ck(cudaMemcpy(&cnt3,dcnt.p,4,cudaMemcpyDeviceToHost));
        require(cnt3<=TILES,"production hit overflow");
        std::vector<uint32_t> hits3(cnt3);
        if(cnt3) ck(cudaMemcpy(hits3.data(),dhits.p,cnt3*4,cudaMemcpyDeviceToHost));
        std::sort(hits3.begin(),hits3.end());
        const bool ok = diff_words==0 && cand_dig==ref_dig && hits==ref_hits &&
            hits2==ref_hits && hits3==ref_hits && fb==(stress ? 168653267u : 504u);''')
    gate = gate.replace('stress_fb=%u','fb=%u')
    header += textwrap.indent(gate,'    ')
    header += '''        for(int i=0;i<n_arms;++i) {
            if(i==1) {
                v122_launch(fn_n9_a,dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
                v122_launch(fn_n9_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_5p.p);
                ck(cudaDeviceSynchronize());
            }
            if(!verify_v122(v122_arm_name(arms[i]),arms[i],counted[i],prod[i])) return 3;
        }
        return 0;
    };
    if(int rc=validate(true)) return rc;
    if(int rc=validate(false)) return rc;

'''
    body=body[:body.rindex('    // ====')]
    body=body[:body.index('    const v122::Arm arms[5]')] + body[body.index('    struct ArmStats'):]
    body=once(body,'ArmStats stats[5];','ArmStats stats[n_arms];')
    i=body.index('    auto pack_a_now =')
    j=body.index('    cudaEvent_t ev0',i)
    body=body[:i]+'''    auto pack_a_now = [&](int a) {
        v122_launch(v122::uses_n9(arms[a]) ? fn_n9_a : fn_pack_a,
                    dim3(1600*128/32),dim3(256),nullptr,da.p,pa_5p.p);
    };
    auto launch_arm_scan = [&](int a,bool with_fb,uint32_t* dig_dst) {
        auto arm=arms[a];
        v122_launch_scan_on(with_fb ? counted[a] : prod[a],v122_grid_x(arm),v122_dyn_smem(arm),
            nullptr,pa_5p.p,v122::uses_n9(arm) ? pb_n9.p : pb_5p.p,dkey.p,dbound.p,
            dcnt.p,dhits.p,dig_dst,with_fb ? dfb.p : nullptr,nullptr);
    };

''' + body[j:]
    mark='    ck(cudaEventElapsedTime(&packB_ms, ev0, ev1));'
    body=once(body,mark,mark+'''
    ck(cudaEventRecord(ev0));
    v122_launch(fn_n9_b,dim3(10240*128/32),dim3(256),nullptr,db.p,pb_n9.p);
    ck(cudaEventRecord(ev1));
    ck(cudaEventSynchronize(ev1));
    float packB_n9=0;
    ck(cudaEventElapsedTime(&packB_n9,ev0,ev1));
    std::printf("[N9] epoch_packB_ms EB6=%.4f N9/N9F=%.4f\\\\n",packB_ms,packB_n9);
    std::puts("[Bench] V122 ABBA | 6 rounds | 12 samples per arm | vs EB6");
''')
    anchor='        ck(cudaMemcpy(&stats[a].real_fb, dfb.p, 4, cudaMemcpyDeviceToHost));'
    body=once(body,anchor,anchor+'\n        require(stats[a].real_fb==504,"epoch pack mismatch");')
    body=body.replace('a < 5;', 'a < n_arms;').replace('a = 4; a >= 0;', 'a = n_arms - 1; a >= 0;')
    body=body.replace('pack_a_now();','pack_a_now(a);').replace('launch_arm_scan(arms[a],','launch_arm_scan(a,')
    body=body.replace('V122_BASE_SMEM5P_EB','V122_LT_EB6F2I').replace('"vs_BASE", "full_vs"','"vs_EB6", "full_EB6"')
    def timing(t):
        return t[t.index('    auto measure_one ='):t.index('    const double macs =')]
    restored=timing(body).replace('pack_a_now(a);','pack_a_now();').replace('launch_arm_scan(a,','launch_arm_scan(arms[a],')
    restored=restored.replace('a < n_arms;', 'a < 5;').replace('a = n_arms - 1;', 'a = 4;')
    if restored != timing(src) or 'steady_clock' in body:
        raise ValueError('Timing changed from the pinned ABBA loop')
    return header+body+r'''    int best=0;
    for(int a=0;a<n_arms;++a) {
        const auto& f=stats[a].fu;
        require(f.size()==2*ROUNDS && stats[a].sc.size()==f.size() &&
                stats[a].pa.size()==f.size(),"incomplete samples");
        for(float v:f) require(v>0 && v<1e6f,"invalid duration");
        if(median_of(f)<median_of(stats[best].fu)) best=a;
        if(!a) continue;
        const double ms=median_of(f), rate=macs/(ms*1e9);
        unsigned wins=0;
        for(size_t j=0;j<f.size();++j) wins+=f[j]<stats[0].fu[j];
        std::printf("[N9_RESULT] arm=%s full_TMAC=%.4f vs_EB6=%+.3f%% wins=%u/12 target=8.2 %s\n",
            v122_arm_name(arms[a]),rate,(base_fu/ms-1.)*100.,wins,
            ms<base_fu && rate>=8.2 ? "met" : "missed");
    }
    std::printf("[N9_BENCH_DONE] best=%s full_TMAC=%.4f live_option=%s\n",
        v122_arm_name(arms[best]),macs/(median_of(stats[best].fu)*1e9),
        best==0?"eb6":best==1?"n9":"n9f");
    ck(cudaEventDestroy(ev0)); ck(cudaEventDestroy(ev1)); ck(cudaEventDestroy(ev2));
    return 0;
}
'''


def prepare(head):
    if not re.fullmatch('[0-9a-f]{40}',head):
        raise ValueError('Missing research SHA')
    if subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()!=PIN:
        raise ValueError('Wrong EB6 revision')
    subprocess.run(['git','diff','--exit-code','HEAD'],check=True)
    integrate()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'COMMIT.txt').write_text(f'research={head}\ncontrol={PIN}\n',encoding='ascii')


def integrate():
    for path, expected in BLOBS.items():
        data=Path(path).read_bytes()
        if hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()!=expected:
            raise ValueError('Source drift: '+path)
    for suffix in ('.cu','.cuh','-test.h'):
        shutil.copyfile(HERE/(TRIAL+suffix),Path('kernels')/(TRIAL+suffix))
    for name, fn in [('ada_v122_kernels.cuh',kernels),('scan_v122.cu',registry),
                     ('ada_v38_release.cuh',live),('scan_driver38.cu',driver)]:
        path=Path('kernels')/name
        path.write_bytes(fn(path.read_text(encoding='utf8')).encode('utf8'))


def audit():
    spec=importlib.util.spec_from_file_location('audit_v122','scripts/audit_v122_dll.py')
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    ptx=api.parse_ptxas(str(OUT/'v122-ptxas.txt'))
    ptx.update(api.parse_ptxas(str(OUT/'rtz-fallback-ptxas.txt')))
    exe=Path('build/dist/fp8-payload.dll')
    blocks=api.parse_sass_blocks(api.run_cmd(['cuobjdump','--dump-sass',str(exe)]))
    report={}
    errors=[]
    targets=[('CTRL319',r'ada_scan32_v79.*Li319'),('packA','n9_packILi1600E'),
             ('packB','n9_packILi10240E')]
    for n,label in enumerate(('EB6','N9','N9F'),1):
        for fb in (0,1):
            targets.append((label+('_fb' if fb else ''),f'v122_scan_db2ctaILi{n}ELi1ELi0ELb{fb}ELb0E'))
    for label,marker in targets:
        matches=[fn for fn in blocks if re.search(marker,fn)]
        if len(matches)!=1 or matches[0] not in ptx:
            raise ValueError(f'Expected one compiled and linked {label}, got {matches}')
        fn,=matches
        lines=blocks[fn]
        asm='\n'.join(lines)
        (OUT/(label+'.sass')).write_text(asm,encoding='utf8')
        vals={**ptx[fn],**api.analyze_sass(lines)}
        report[label]=vals
        if not vals['regs'] or any(vals[k] for k in ('ldl','spill_ld','spill_st')):
            errors.append(label+' local memory or missing register record')
        if label.startswith('pack'):
            if vals['regs']>36:
                errors.append(label+' packer register budget')
        elif label!='CTRL319':
            vals['occ']=api.sm89_max_blocks(vals['regs'],49920+vals['smem'])
            vals['imma']=asm.count('IMMA.16832')
            vals['qmma']=asm.count('QMMA.16832')
            vals['wide15360']=len(re.findall(r'IMAD\.WIDE[^\n]*0x3c00,',asm))
            vals['predicated_ea']=len(re.findall(r'@P\d+ LOP3\.LUT[^\n]*0xea,',asm))
            if vals['regs']>128 or vals['occ']<2:
                errors.append(label+' capacity')
            if not label.endswith('_fb'):
                if vals['loop_kb']>=16 or vals['ldg_loop'] or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label+' hot loop')
                if (vals['imma'],vals['qmma'],vals['wide15360'])!=(24,8,32):
                    errors.append(label+' unexpected MMA or reconstruction count')
                if vals['bar_after']<1:
                    errors.append(label+' missing EB6 barrier')
        print(label,json.dumps(vals,sort_keys=True),flush=True)
    for label in ('N9','N9F'):
        report[label]['delta_hot']=report[label]['hot']-report['EB6']['hot']
        print(label,'Hot instruction delta vs EB6:',report[label]['delta_hot'])
    out=dict(kernels=report,errors=errors,sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
    (OUT/'audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    if errors:
        raise ValueError(', '.join(errors))


if __name__=='__main__':
    if sys.argv[1:]==['audit']:
        audit()
    elif len(sys.argv)==3 and sys.argv[1]=='prepare':
        prepare(sys.argv[2])
    else:
        raise SystemExit('Use prepare RESEARCH_SHA or audit in a clean EB6 checkout')
