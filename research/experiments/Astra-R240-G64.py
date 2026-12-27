#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build G64 alongside the unchanged N9FR in a pinned V122 checkout."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import runpy
import shutil
import sys

HERE=Path(__file__).resolve().parent
K=Path('kernels')
OUT=Path('build/audit')
NAME='Astra-R240-G64'
d14=runpy.run_path(str(HERE/'Astra-R240-D14.py'))
once=d14['once']
ARMS={'g64c':(1,1),'g64':(0,1),'g64e':(1,2)}

def kernels(s):
    # Use the exact N9FR prefix and one-hot loop. Shift only the comparison
    # constants that encode the previous value divided by another 64.
    header=(K/'Astra-R240-N9.cuh').read_text(encoding='utf8')
    masks=header[header.index('template<bool Fused>'):header.rindex('#endif')]
    for a,b in [('pending_pair_n9','gmask'),('46804680','43804380'),
                ('47004700','44004400'),('47804780','44804480')]:
        masks=once(masks,a,b)

    loop=s[s.index('template<bool XRAY>\n__device__ __forceinline__ void d14_onehot'):s.index('#include "Astra-R240-D14.cuh"')]
    loop=re.sub(r'%(\d+)',lambda m:'%'+str(int(m[1])+(int(m[1])>=4)),loop)
    for a,b in [('d14_onehot','greplay'),('uint32_t (&xc)[6])','uint32_t (&xc)[6], uint32_t mx)'),
                ('"+r"(lo1)','"+r"(lo1), "+r"(xc[5])'),('"r"(m0 | m1)','"r"(m0 | m1), "r"(mx)'),
                ('choose,tiny,neg;', 'choose,tiny,neg,low;')]:
        loop=once(loop,a,b)
    start='            "selp.b32 tm,'
    loop=once(loop,start,r'''            "shr.u32 tm,%17,16;\n\t"
            "and.b32 sb,%17,65535;\n\t"
            "selp.b32 tm,tm,sb,choose;\n\t"
            "setp.eq.u32 low,tm,0x4000;\n\t"
            "@low or.b32 %4,%4,p;\n\t"
            "shr.u32 p,p,6;\n\t"
'''+start)

    # Use a pair of half predicates and select the flag for the active
    # dot instead of unpacking two magnitudes inside the replay branch.
    compact=once(loop,'greplay(', 'creplay(')
    compact=once(compact,'choose,tiny,neg,low;', 'choose,tiny,neg,low,q0,q1;')
    compact=once(compact,'.reg .pred choose,tiny,neg,low,q0,q1;', '.reg .pred choose,tiny,neg,low,q0,q1; .reg .b32 mag2,cut2;')
    i=compact.index('            "shr.u32 tm,%17')
    j=compact.index('            "@low or.',i)
    compact=compact[:i]+r'''            "mov.b32 cut2,0x40004000; mov.b32 mag2,%17;\n\t"
            "setp.eq.f16x2 q0|q1,mag2,cut2;\n\t"
            "not.pred low,choose;\n\t"
            "and.pred q0,q0,low;\n\t"
            "and.pred q1,q1,choose;\n\t"
            "or.pred low,q0,q1;\n\t"
'''+compact[j:]
    loop+=compact

    def specialize(src):
        return (src.replace('a2_tri_pre_v122','gpre').replace('a2_tri_v122','gpair')
                .replace('tri_end_i32_v122(','finish<LAZY_TINY>(')
                .replace('tri_end_f2i_v122(','deferred<Early>('))
    pair=s[s.index('template<int LAZY_TINY, int JMAX, bool DEFER_F2I, bool XRAY>'):s.index('__device__ __forceinline__ void v122_epilogue_tile')]
    pair=specialize(once(pair,'0x3b003b00u','0x38203820u'))
    i=pair.index('    uint32_t m0, m1, high=0;')
    j=pair.index('    return TriPending{',i)
    pair=pair[:i]+'''    uint32_t m0,m1;
    gmask<true>(ap,bp0,bp1,pair,da_dp,db_dp0,db_dp1,m0,m1);
    const uint32_t sx0=ap.b[3]^bp0.b[3],sx1=ap.b[3]^bp1.b[3];
    // Addition of the signed residual commutes with the multiply-add
    // modulo 2^32. Both halves of a marked lane are discarded as before.
    if constexpr (LAZY_TINY) {
        lo0=int(unsigned(lo0)+240u*unsigned(hi0));
        lo1=int(unsigned(lo1)+240u*unsigned(hi1));
    }
    uint32_t r0=s1_peel_opt(m0,tb0,sx0,clip0,lo0);
    uint32_t r1=s1_peel_opt(m1,tb1,sx1,clip1,lo1);
    if (__builtin_expect((r0 | r1 | ta)!=0u, 0)) {
        uint32_t at=ta;
        asm("" : "+r"(at));
        r0|=at; r1|=at;
        if constexpr(LAZY_TINY)
            creplay<XRAY>(da,db,oa,ob,at,tb0,tb1,sx0,sx1,clip0,clip1,r0,r1,lo0,lo1,xc,mx);
        else
            greplay<XRAY>(da,db,oa,ob,at,tb0,tb1,sx0,sx1,clip0,clip1,r0,r1,lo0,lo1,xc,mx);
    }
'''+pair[j:]
    mark='// V122 5-Plane Packer'
    sig='template<int LAZY_TINY, int EB_MODE, int JMAX, bool COUNT_FB, bool XRAY>'
    scan=specialize(s[s.index(sig+'\n__global__'):s.index(mark)])
    scan=once(scan,sig,'template<int Early,int EB_MODE,bool COUNT_FB>')
    scan=once(scan,'v122_scan_db2cta(', 'g64_scan(')
    scan=once(scan,'    extern __shared__','''    constexpr int LAZY_TINY=Early, JMAX=0;
    constexpr bool XRAY=false;
    extern __shared__''')
    scan=once(scan,'    uint32_t xc[6] = {};','''    uint32_t xc[6] = {};
    init_seeds(smem_base,tx);
    unsigned range=0;''')
    for sym in ('qa','qb','da0_base','db0_base'):
        # Materialize the four invariant addresses only in the prologue.
        scan,n=re.subn(r'(\b'+sym+r' = )([^;]+);',r'\1fixed_address(\2,lane);',scan)
        if n!=1: raise ValueError(sym)
    scan=once(scan,'        int vv0[4]','''        const int4 u=seed(smem_base+1024u);
        const int4 v=seed(smem_base+2064u);
        const int4 qs=u;
        int vv0[4]''')
    for name in ('vv0','vv_n','uu0','uu_n'):
        scan=once(scan,name+'[4] = {}',name+'[4] = {'+','.join(name[0]+'.'+i for i in 'xyzw')+'}')
    scan=once(scan,'float a[4] = {};','float a[4] = {'+','.join('__int_as_float(qs.'+i+')' for i in 'xyzw')+'};')
    scan=scan[:scan.index('        const uint32_t m_tops = min_f16x2(')]+'''        check_range(range,uu0);
'''+scan[scan.index('        if constexpr (XRAY) xc[1]'):]
    end=': "r"(uu_n[i]));'
    if scan.count(end)!=2 or scan.count('64 * vv_c[')!=12:
        raise ValueError('Unexpected MMA schedule')
    scan=scan.replace(end,end+'\n                check_range(range,uu_n);').replace('64 * vv_c[','vv_c[')
    ep='    v122_epilogue_tile(prev, out_tc.row, out_tc.col,'
    scan=once(scan,ep,'''    unsigned tid_out;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_out) :: "memory");
    finalize<COUNT_FB>(prev,pack_a,pack_b,out_tc.row,out_tc.col,
                       tid_out>>6,(tid_out>>5)&1,tid_out&31,range,xc[5],fb_count);
'''+ep)
    scan=once(scan,'out_tc.col, t, lane, key','out_tc.col, tid_out&3, tid_out&31, key')
    s=once(s,'ARM_N9FR = 10,','ARM_N9FR = 10, ARM_G64C=11, ARM_G64=12, ARM_G64E=13,')
    s=once(s,'|| arm == ARM_N9FR;', '|| arm == ARM_N9FR || arm == ARM_G64C || arm == ARM_G64 || arm == ARM_G64E;')
    return once(s,mark,'namespace g64 {\n#include "Astra-R240-G64.cuh"\n'+masks+loop+pair+scan+'} // g64\n'+mark)

def live(s):
    mark='        if (arm == v122::ARM_N9FR)'
    return once(s,mark,''.join(f'        if (arm == v122::ARM_{k.upper()}) return "{k}_scan";\n' for k in ARMS)+mark)

def registry(s):
    sym='    if (!std::strcmp(name,"n9fr_scan"))'
    extra=''
    for k,(early,eb) in ARMS.items():
        for suf,fb in (('','false'),('_fb','true')):
            extra+=f'    if (!std::strcmp(name,"{k}_scan{suf}")) return reinterpret_cast<const void*>(v122::g64::g64_scan<{early},{eb},{fb}>);\n'
    s=once(s,sym,extra+sym)
    s=once(s,'if (!env || !*env || !std::strcmp(env,"d14r"))','''if (!env || !*env || !std::strcmp(env,"g64e")) return v122::ARM_G64E;
    if (!std::strcmp(env,"g64c")) return v122::ARM_G64C;
    if (!std::strcmp(env,"g64")) return v122::ARM_G64;
    if (!std::strcmp(env,"d14r"))''')
    s=once(s,'one of: d14r,','one of: g64e, g64, g64c, d14r,')
    mark='case v122::ARM_N9FR:'
    s=once(s,mark,''.join(f'case v122::ARM_{k.upper()}: return "ASTRA_R240_{k.upper()}";\n        ' for k in ARMS)+mark)
    s=once(s,'#include "Astra-R240-D14.cu"','''#include "Astra-R240-D14.cu"
#include "Astra-R240-G64.cu"
static uint32_t g64_expected(v122::Arm arm,bool stress) {
    if(arm==v122::ARM_N9FR) return stress ? 168653267u : 504u;
    return stress ? 87841u : 35u;
}''')
    s=once(s,'    d14_test::run();','    g64_test::run();')
    s=once(s,'    d14_check_gpu();','    g64_check_gpu();')
    i=s.index('    const v122::Arm arms[n_arms]')
    j=s.index('    require(fn_tri_a',i)
    s=s[:i]+'''    const v122::Arm arms[n_arms]={v122::ARM_N9FR,v122::ARM_G64C,v122::ARM_G64,v122::ARM_G64E};
    const void* prod[n_arms]={scan_lookup_v122("n9fr_scan"),scan_lookup_v122("g64c_scan"),
        scan_lookup_v122("g64_scan"),scan_lookup_v122("g64e_scan")};
    const void* counted[n_arms]={scan_lookup_v122("n9fr_scan_fb"),scan_lookup_v122("g64c_scan_fb"),
        scan_lookup_v122("g64_scan_fb"),scan_lookup_v122("g64e_scan_fb")};
    std::puts("[G64] Count = anchor fallbacks for N9FR, repaired lanes for G64 variants.");
'''+s[j:]
    s=once(s,'fb==(stress ? 168653267u : 504u)','fb==g64_expected(arm,stress)')
    s=once(s,'stats[a].real_fb==504','stats[a].real_fb==g64_expected(arms[a],false)')
    s=once(s,'best==0?"n9f":best==1?"n9fr":best==2?"d14":"d14r"', 'best==0?"n9fr":best==1?"g64c":best==2?"g64":"g64e"')
    i=s.index('int v122_run_bench(')
    return s[:i]+re.sub('N9F(?!R)','N9FR',s[i:]).replace('[D14_', '[G64_').replace('"real_fb"','"count"').replace('fb=%u %s','count=%u %s')

def driver(s):
    return s.replace('astra_d14_selftest','astra_g64_selftest').replace('--d14-','--g64-').replace('[D14] arm=','[G64] arm=')

def integrate():
    for suffix in ('.cuh','.cu','-test.h'):
        shutil.copyfile(HERE/(NAME+suffix),K/(NAME+suffix))
    for path,fn in [('ada_v122_kernels.cuh',kernels),('scan_v122.cu',registry),
                    ('ada_v38_release.cuh',live),('scan_driver38.cu',driver)]:
        p=K/path
        p.write_bytes(fn(p.read_text(encoding='utf8')).encode())
    for p in [K/(NAME+'.cuh'),K/'ada_v122_kernels.cuh']:
        shutil.copyfile(p,OUT/p.name)
    with (OUT/'COMMIT.txt').open('a',encoding='ascii') as f:
        f.write('G64=reference N9FR, early EB6, late EB6 and early EB8\n')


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
    for key,(early,eb) in ARMS.items():
        for fb in (0,1):
            targets.append((key.upper()+('_fb' if fb else ''),f'g64_scanILi{early}ELi{eb}ELb{fb}E'))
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
            vals['wide240']=len(re.findall(r'IMAD\.WIDE[^\n]*0xf0,',asm))
            vals['predicated_ea']=len(re.findall(r'@P\d+ LOP3\.LUT[^\n]*0xea,',asm))
            if vals['regs']>128 or vals['occ']<2:
                errors.append(label+' capacity')
            if not label.endswith('_fb'):
                if vals['loop_kb']>=16 or vals['ldg_loop'] or vals['inner_call'] or vals['cg'] or vals['sgxt']:
                    errors.append(label+' hot loop')
                if (vals['imma'],vals['qmma'],vals['wide15360'])!=(24,8,0 if label.startswith('G64') else 32):
                    errors.append(label+' unexpected MMA or reconstruction count')
                if vals['bar_after']<1:
                    errors.append(label+' missing EB6 barrier')
        print(label,json.dumps(vals,sort_keys=True),flush=True)
    if report['N9FR']['hot']!=533 or report['N9FR']['vote']!=9 or report['N9FR']['bar_after']<59:
        errors.append('N9FR control drift')
    for label in ('G64C','G64','G64E'):
        v=report[label]
        v['delta_hot']=v['hot']-report['N9FR']['hot']
        print(label,'Hot instruction delta vs N9FR:',v['delta_hot'])
        if v['vote']!=8 or v['wide240']!=0:
            errors.append(label+' unexpected mask votes or wide count')
    out=dict(kernels=report,errors=errors,sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
    (OUT/'audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    if errors:
        raise ValueError(', '.join(errors))


if __name__=='__main__':
    if sys.argv[1:]==['audit']:
        audit()
    elif len(sys.argv)==3 and sys.argv[1]=='prepare':
        d14['n9']['prepare'](sys.argv[2])
        d14['integrate']()
        integrate()
    else:
        raise SystemExit('Use prepare RESEARCH_SHA or audit in a clean EB6 checkout')
