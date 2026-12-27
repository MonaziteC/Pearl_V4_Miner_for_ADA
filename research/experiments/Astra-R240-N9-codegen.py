#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Compare equivalent N9F condition schedules using the linked-kernel audit rules.

Only scratch copies of the EB6 overlay are transformed. A trial must save real
instructions with the same vote and branch structure. The DLL is built and
audited separately afterwards, including the production PTX mask probe.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

OUT = Path('build/audit')
K = Path('kernels')
TRIAL = 'Astra-R240-N9.cuh'
SOURCE = 'ada_v122_kernels.cuh'


def schedules(header):
    """Change only the two half predicates and their conditional OR."""
    def once(text, old, new):
        if text.count(old)!=1:
            raise ValueError(old[:80])
        return text.replace(old,new)

    def line(ptx):
        return '            "' + ptx + r'\n\t"' + '\n'

    ors=[line(f'@c{i} lop3.b32 m{i}, %4, %{6+i*2}, m{i}, 0xea;') for i in range(2)]
    guarded=''.join(ors)
    compare=r'    "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\n\t"'
    yield 'original',header
    # If-conversion of an explicit forward edge versus direct predication.
    edges=''.join(line(f'@!c{i} bra N9_SKIP{i};')+o.replace(f'@c{i} ','')+
                  line(f'N9_SKIP{i}:') for i,o in enumerate(ors))
    yield 'edges',once(header,guarded,edges)
    # Feed conditional per-column X directly into the OR. This spelling
    # gives ptxas a different independent instruction scheduling choice.
    mux=''.join(line(f'selp.b32 t{i}, %{6+i*2}, 0, c{i};') for i in range(2))
    mux+=''.join(line(f'lop3.b32 m{i}, %4, t{i}, m{i}, 0xea;') for i in range(2))
    yield 'mux',once(header,guarded,mux)
    # Keep N9's original shared suffix untouched. In N9F, applying X
    # after the high branch requires disabling it on each corrected half.
    first=header.index('#define N9_SUFFIX')
    last=header.index('#define N9_OPERANDS',first)
    tail=header[first:last]
    tag=r'    "N9_DONE:\n\t"'
    for name,flags in [
        ('late',r'    "not.pred d0, d0; not.pred d1, d1; and.pred c0, c0, d0; and.pred c1, c1, d1;\n\t"'),
        ('late_mov',r'    "@d0 mov.pred c0, 0; @d1 mov.pred c1, 0;\n\t"'),
    ]:
        block=tail.replace('N9_SUFFIX','N9_LATE')
        block=once(block,tag,flags+' \\\n'+tag+' \\\n'+guarded.rstrip().replace('\n',' \\\n').rstrip('\n'))
        alt=header[:last]+block+header[last:]
        alt=once(alt,guarded+'            N9_SUFFIX N9_OPERANDS);','            N9_LATE N9_OPERANDS);')
        yield name,once(alt,'#undef N9_PREFIX','#undef N9_LATE\n#undef N9_PREFIX')
    # An exact d==13 test can also be scheduled after the high-d vote.
    eq=tail.replace('N9_SUFFIX','N9_EQ')
    check=r'    "and.b32 mag, mag, 0x7f807f80; mov.b32 cut, 0x46804680; setp.eq.f16x2 c0|c1, mag, cut;\n\t"'
    eq=once(eq,tag,tag+' \\\n'+check+' \\\n'+guarded.rstrip().replace('\n',' \\\n').rstrip('\n'))
    src=header[:last]+eq+header[last:]
    src=once(src,guarded+'            N9_SUFFIX N9_OPERANDS);','            N9_EQ N9_OPERANDS);')
    yield 'equal',once(src,'#undef N9_PREFIX','#undef N9_EQ\n#undef N9_PREFIX')
    # Avoid changing arithmetic when experimenting with operand ordering.
    perm=''.join(line(f'@c{i} lop3.b32 m{i}, m{i}, %4, %{6+2*i}, 0xf8;') for i in range(2))
    yield 'reorder',once(header,guarded,perm)
    late=once(header,guarded,'            "mov.b32 cut, 0x46804680; setp.ge.f16x2 c0|c1, mag, cut;\\n\\t"\n'+perm)
    # Moving the compare only in the fused body leaves the fine body intact.
    prefix=header[header.index('#define N9_PREFIX'):first].replace('N9_PREFIX','N9_DELAY')
    prefix=once(prefix,compare+' \\\n','')
    late=once(late,'    if constexpr (Fused) {',prefix+'    if constexpr (Fused) {')
    late=late.replace('asm(N9_PREFIX','asm volatile(N9_DELAY',1)
    yield 'delay',once(late,'#undef N9_PREFIX','#undef N9_DELAY\n#undef N9_PREFIX')


def generate():
    options=list(schedules((K/TRIAL).read_text(encoding='utf8')))
    src=(K/SOURCE).read_text(encoding='utf8')
    prefix=(K/'scan_v122.cu').read_text(encoding='utf8').split('#include "ada_v122_kernels.cuh"')[0]
    # Instantiate the same launch bounds, dimensions, and full production
    # loop. The policy number makes each specialization independently visible.
    src=src.replace('LAZY_TINY == FUSED_N9','LAZY_TINY >= FUSED_N9')
    src=src.replace('pending_pair_n9<LAZY_TINY >= FUSED_N9>',
                    'pending_pair_n9<LAZY_TINY>')
    base=options[0][1]
    before=base[:base.index('template<bool Fused>')]
    variants=[]
    for idx,(_,h) in enumerate(options,3):
        body=h[h.index('template<bool Fused>'):h.rindex('#endif')]
        body=body.replace('pending_pair_n9(',f'pending_n9_trial_{idx}(')
        variants.append(body)
    calls='\n'.join(f'    if constexpr(P=={i}) pending_n9_trial_{i}<true>(a,b,c,p,da,db,dc,x,y);'
                    for i in range(3,3+len(options)))
    extra=before+'\n'.join(variants)+'''
template<int P>
__device__ __forceinline__ void pending_pair_n9(const ExpPlanes& a,const ExpPlanes& b,
    const ExpPlanes& c,uint32_t p,uint32_t da,uint32_t db,uint32_t dc,uint32_t& x,uint32_t& y) {
'''+calls+'''
}
#endif
'''
    (K/'n9-temporary.cuh').write_text(extra,encoding='utf8')
    src=src.replace(TRIAL,'n9-temporary.cuh')
    (K/'n9-template.cuh').write_text(src,encoding='utf8')
    sig=src[src.index('__global__ void __launch_bounds__(256, 2) v122_scan_db2cta'):].split(' {',1)[0]
    sig=sig.replace('__launch_bounds__(256, 2) ','')
    defs=''.join('template '+sig.replace('v122_scan_db2cta(',f'v122_scan_db2cta<{i},1,0,false,false>(')+';\n'
                 for i in range(3,3+len(options)))
    (K/'n9-codegen.cu').write_text(prefix+'#include "n9-template.cuh"\nnamespace v122 {\n'+defs+'}\n',encoding='utf8')
    return options


def run():
    options=generate()
    cmd=['nvcc','-O3','-std=c++17','-lineinfo','-Xptxas=-v','-Ibuild/generated','-Ikernels',
         '-arch=sm_89','-DADA_V79_LOCAL=1','-DADA_V80_SIGNED=1','-DADA_V81_DESCENDING=1',
         '-DADA_V82_B_LUT=1','-DADA_V82_B_PACK=1','-DADA_A3_RTZ_LOWACC=1',
         '-DADA_A3_REPLAY_ALU=1','-DADA_V122_BUILD=1','--cubin','kernels/n9-codegen.cu',
         '-o','build/n9-codegen.cubin']
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    log=OUT/'n9-codegen.log'
    log.write_text(p.stdout,encoding='utf8')
    if p.returncode:
        print(p.stdout[-4500:])
        raise RuntimeError('N9F comparison did not compile')
    spec=importlib.util.spec_from_file_location('audit','scripts/audit_v122_dll.py')
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    blocks=api.parse_sass_blocks(api.run_cmd(['cuobjdump','--dump-sass','build/n9-codegen.cubin']))
    ptx=api.parse_ptxas(str(log))
    rows=[]
    for idx,(name,h) in enumerate(options,3):
        key,=[k for k in blocks if f'v122_scan_db2ctaILi{idx}ELi1ELi0ELb0ELb0E' in k]
        row=dict(schedule=name,**ptx[key],**api.analyze_sass(blocks[key]))
        row['eligible']=(0<row['regs']<=128 and row['loop_kb']<16 and row['bar_after']>=59
            and row['vote']==9 and row['bssy']==8 and not any(row[k] for k in
            ('ldl','spill_ld','spill_st','ldg_loop','inner_call','cg','sgxt')))
        print('N9_CODEGEN',json.dumps(row),flush=True)
        rows.append(row)
    winner=min((i for i,r in enumerate(rows) if r['eligible']),
               key=lambda i:(rows[i]['hot'],rows[i]['loop_kb'],i))
    name,h=options[winner]
    (K/TRIAL).write_bytes(h.encode('utf8'))
    shutil.copyfile(K/TRIAL,OUT/TRIAL)
    meta=dict(selected=name,sha256=hashlib.sha256(h.encode()).hexdigest(),rows=rows)
    (OUT/'n9-schedules.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('N9_CODEGEN_SELECTED',name,rows[winner]['hot'])
    with (OUT/'COMMIT.txt').open('a',encoding='ascii') as f:
        f.write('N9F='+name+'\nN9_HEADER_SHA256='+meta['sha256']+'\n')


if __name__=='__main__':
    run()
