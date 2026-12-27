#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build the D14 overlay on the measured N9F, keeping the N9F schedule fixed."""
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import runpy
import shutil
import sys

HERE=Path(__file__).resolve().parent
K=Path('kernels')
OUT=Path('build/audit')
NAME='Astra-R240-D14'
BASE='Astra-R240-N9'
n9=runpy.run_path(str(HERE/(BASE+'.py')))
once=n9['once']
SHA='a271a62c7cb39985f5bbc56ba44f40de8ff8d16f1a3f2721ef93f70d3e730eeb'


def freeze_n9f():
    schedules=runpy.run_path(str(HERE/(BASE+'-codegen.py')))['schedules']
    path=K/(BASE+'.cuh')
    code=dict(schedules(path.read_text(encoding='utf8')))['edges'].encode()
    if hashlib.sha256(code).hexdigest()!=SHA:
        raise ValueError('Measured N9F header changed')
    path.write_bytes(code)
    shutil.copyfile(path,OUT/path.name)
    with (OUT/'COMMIT.txt').open('a',encoding='ascii') as f:
        f.write('N9F=edges\nN9_HEADER_SHA256='+SHA+'\n')


def kernels(s):
    s=once(s,'ARM_N9 = 6, ARM_N9F = 7,','ARM_N9 = 6, ARM_N9F = 7, ARM_D14 = 8, ARM_D14R = 9, ARM_N9FR = 10,')
    s=once(s,'|| arm == ARM_N9F;', '|| arm == ARM_N9F || arm == ARM_D14 || arm == ARM_D14R || arm == ARM_N9FR;')
    s=once(s,'FUSED_N9 = 3;', 'FUSED_N9 = 3, D14 = 4, D14R = 5, N9FR = 6;')
    # Specialize only the cold loop. bfind(m0|m1) belongs to max(m0,m1).
    begin=s.index('template<bool XRAY>\n__device__ __forceinline__ void replay_pack8_smem_do_lt(')
    end=s.index('struct TriPending {',begin)
    loop=once(s[begin:end],'replay_pack8_smem_do_lt(', 'd14_onehot(')
    loop=once(loop,'bmsk.clamp.b32 clear,0,idx;', 'bmsk.clamp.b32 bit,idx,1;')
    loop=once(loop,'            "shl.b32 bit,1,idx;\\n\\t"\n','')
    for i in (0,1):
        loop=once(loop,f'and.b32 %{i},%{i},clear;',f'xor.b32 %{i},%{i},bit;')
    s=s[:end]+loop+'#include "Astra-R240-D14.cuh"\n'+s[end:]
    s=once(s,'    uint32_t m0, m1;\n    if constexpr (JMAX == 1)', '''    uint32_t m0, m1, high=0;
    if constexpr (LAZY_TINY==D14 || LAZY_TINY==D14R) {
        high=d14_prefix(ap,bp0,bp1,pair,m0,m1);
    } else if constexpr (JMAX == 1)''')
    s=once(s,'LAZY_TINY == FINE_N9 || LAZY_TINY == FUSED_N9',
           'LAZY_TINY == FINE_N9 || LAZY_TINY == FUSED_N9 || LAZY_TINY == N9FR')
    s=once(s,'pending_pair_n9<LAZY_TINY == FUSED_N9>',
           'pending_pair_n9<LAZY_TINY == FUSED_N9 || LAZY_TINY == N9FR>')
    gate='            replay_pack8_smem_do_lt<XRAY>('
    s=once(s,gate,'''            if constexpr (LAZY_TINY==N9FR)
                d14_onehot<XRAY>(da,db,oa,ob,ta_cold,tb0,tb1,sx0,sx1,
                                 clip0,clip1,r0,r1,lo0,lo1,xc);
            else
    '''+gate)
    anchor='    if constexpr (LAZY_TINY != 0) {'
    return once(s,anchor,'''    if constexpr (LAZY_TINY==D14 || LAZY_TINY==D14R) {
        uint32_t r0=s1_peel_opt(m0,tb0,sx0,clip0,lo0);
        uint32_t r1=s1_peel_opt(m1,tb1,sx1,clip1,lo1);
        if (__builtin_expect((r0 | r1 | ta | high)!=0u, 0)) {
            if (__builtin_expect(high!=0u, 0))
                d14_extend(pair,da_dp,db_dp0,db_dp1,ap.b[0],bp0.b[0],bp1.b[0],m0,m1,r0,r1);
            uint32_t at=ta;
            asm("" : "+r"(at));
            r0|=at;
            r1|=at;
            if (r0 | r1) {
                if constexpr (LAZY_TINY==D14R)
                    d14_onehot<XRAY>(da,db,oa,ob,at,tb0,tb1,sx0,sx1,
                                     clip0,clip1,r0,r1,lo0,lo1,xc);
                else
                    replay_pack8_smem_do_lt<XRAY>(da,db,oa,ob,at,tb0,tb1,sx0,sx1,
                                                  clip0,clip1,r0,r1,lo0,lo1,xc);
            }
        }
    } else if constexpr (LAZY_TINY != 0) {''')


def live(s):
    tag='        if (arm == v122::ARM_N9F) return "n9f_scan";'
    return once(s,tag,tag+'''
        if (arm == v122::ARM_N9FR) return "n9fr_scan";
        if (arm == v122::ARM_D14) return "d14_scan";
        if (arm == v122::ARM_D14R) return "d14r_scan";''')


def registry(s):
    start='    if (!std::strcmp(name,"n9f_scan"))'
    extra=''
    for key in ('d14','d14r','n9fr'):
        for suffix,fb in (('','false'),('_fb','true')):
            extra+=f'    if (!std::strcmp(name,"{key}_scan{suffix}")) return reinterpret_cast<const void*>(v122::v122_scan_db2cta<v122::{key.upper()},1,0,{fb},false>);\n'
    s=once(s,start,extra+start)
    s=once(s,'if (!env || !*env || !std::strcmp(env,"n9f"))', '''if (!env || !*env || !std::strcmp(env,"d14r")) return v122::ARM_D14R;
    if (!std::strcmp(env,"n9fr")) return v122::ARM_N9FR;
    if (!std::strcmp(env,"d14")) return v122::ARM_D14;
    if (!std::strcmp(env,"n9f"))''')
    s=once(s,'one of: n9f,','one of: d14r, d14, n9fr, n9f,')
    s=once(s,'case v122::ARM_N9:', '''case v122::ARM_N9FR: return "ASTRA_R240_N9FR";
        case v122::ARM_D14: return "ASTRA_R240_D14";
        case v122::ARM_D14R: return "ASTRA_R240_D14R";
        case v122::ARM_N9:''')
    s=once(s,'#include "Astra-R240-N9.cu"','#include "Astra-R240-N9.cu"\n#include "Astra-R240-D14.cu"')
    s=once(s,'    n9_test::run();','    n9_test::run();\n    d14_test::run();')
    s=once(s,'    n9_check_gpu();','    n9_check_gpu();\n    d14_check_gpu();')
    s=once(s,'constexpr int n_arms = 3;', 'constexpr int n_arms = 4;')
    i=s.index('    const v122::Arm arms[n_arms]')
    j=s.index('    require(fn_tri_a',i)
    s=s[:i]+'''    const v122::Arm arms[n_arms]={v122::ARM_N9F,v122::ARM_N9FR,v122::ARM_D14,v122::ARM_D14R};
    const void* prod[n_arms]={scan_lookup_v122("n9f_scan"),scan_lookup_v122("n9fr_scan"),
        scan_lookup_v122("d14_scan"),scan_lookup_v122("d14r_scan")};
    const void* counted[n_arms]={scan_lookup_v122("n9f_scan_fb"),scan_lookup_v122("n9fr_scan_fb"),
        scan_lookup_v122("d14_scan_fb"),scan_lookup_v122("d14r_scan_fb")};
'''+s[j:]
    # All three variants consume the same N9 A/B panels, including admission.
    i=s.index('            if(i==1) {')
    j=s.index('            if(!verify_v122',i)
    s=s[:i]+s[j:]
    s=once(s,'    Buffer<uint8_t> pb_n9(160u * 128u * v122::STRIDE_5P);','')
    s=s.replace('v122_launch(fn_pack_', 'v122_launch(fn_n9_')
    s=once(s,'v122::uses_n9(arms[a]) ? fn_n9_a : fn_pack_a','fn_n9_a')
    s=once(s,'v122::uses_n9(arm) ? pb_n9.p : pb_5p.p','pb_5p.p')
    mark='    ck(cudaEventElapsedTime(&packB_ms, ev0, ev1));'
    s=s[:s.index(mark)+len(mark)]+'\n'+s[s.index('    std::puts("[Bench] V122 ABBA'):]
    s=once(s,'primary_baseline=V122_LT_EB6F2I','primary_baseline=ASTRA_R240_N9F')
    s=s.replace('vs V122_LT_EB6F2I','vs ASTRA_R240_N9F').replace('vs EB6','vs N9F')
    s=s.replace('vs_EB6','vs_N9F').replace('full_EB6','full_N9F')
    s=s.replace('[N9_RESULT]', '[D14_RESULT]').replace('[N9_BENCH_DONE]', '[D14_BENCH_DONE]')
    s=once(s,'best==0?"eb6":best==1?"n9":"n9f"', 'best==0?"n9f":best==1?"n9fr":best==2?"d14":"d14r"')
    s=once(s,'        if(!a) continue;',r'''        if(!a) {
            std::printf("[D14_BASE] N9F full_TMAC=%.4f full_ms=%.4f\n",macs/(base_fu*1e9),base_fu);
            continue;
        }''')
    s=once(s,'    int best=0;',r'''    // Pair diagnostics are outside the timed region.
    for(size_t j=0;j<2*ROUNDS;++j)
        std::printf("[D14_PAIR] %02u ms %.4f %.4f %.4f %.4f\n",unsigned(j+1),
            stats[0].fu.at(j),stats[1].fu.at(j),stats[2].fu.at(j),stats[3].fu.at(j));
    int best=0;''')
    return s


def driver(s):
    s=once(s,'int astra_n9_selftest();','int astra_n9_selftest();\nint astra_d14_selftest();')
    s=once(s,'return astra_n9_selftest();','return astra_d14_selftest();')
    return s.replace('--n9-','--d14-').replace('[N9] arm=','[D14] arm=')


def integrate():
    freeze_n9f()
    for suffix in ('.cuh','.cu','-test.h'):
        shutil.copyfile(HERE/(NAME+suffix),K/(NAME+suffix))
    for path,fn in [('ada_v122_kernels.cuh',kernels),('scan_v122.cu',registry),
                    ('ada_v38_release.cuh',live),('scan_driver38.cu',driver)]:
        p=K/path
        p.write_bytes(fn(p.read_text(encoding='utf8')).encode())
    shutil.copyfile(K/(NAME+'.cuh'), OUT/(NAME+'.cuh'))
    shutil.copyfile(K/'ada_v122_kernels.cuh', OUT/'ada_v122_kernels.cuh')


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
    for n,label in enumerate(('EB6','N9','N9F','D14','D14R','N9FR'),1):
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
    for label in ('D14','D14R','N9FR'):
        report[label]['delta_hot']=report[label]['hot']-report['N9F']['hot']
        print(label,'Hot instruction delta vs N9F:',report[label]['delta_hot'])
    if report['N9F']['hot']!=533 or report['N9F']['vote']!=9:
        errors.append('N9F control drift')
    if report['N9FR']['vote']!=9 or report['N9FR']['bar_after']<59:
        errors.append('N9FR vote or barrier drift')
    for label in ('D14','D14R'):
        v=report[label]
        if v['vote']!=1 or v['bar_after']<59:
            errors.append(label+' unexpected hot votes or barrier drift')
    out=dict(kernels=report,errors=errors,sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
    (OUT/'audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    if errors:
        raise ValueError(', '.join(errors))


if __name__=='__main__':
    if sys.argv[1:]==['audit']:
        audit()
    elif len(sys.argv)==3 and sys.argv[1]=='prepare':
        n9['prepare'](sys.argv[2])
        integrate()
    else:
        raise SystemExit('Use prepare RESEARCH_SHA or audit in a clean EB6 checkout')
