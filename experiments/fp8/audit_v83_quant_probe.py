#!/usr/bin/env python3
"""Compare two real SM89 cubins for the private quantization route."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import struct
import sys
def text_sections(path):
    b=Path(path).read_bytes()
    h=struct.unpack_from('<16sHHIQQQIHHHHHH',b)
    assert h[0][:6]==b'\x7fELF\x02\x01' and h[2]==190 and h[7]&255==89
    sh=[struct.unpack_from('<IIQQQQIIQQ',b,h[6]+i*h[11]) for i in range(h[12])]
    sn=sh[h[13]]
    names=b[sn[4]:sn[4]+sn[5]]
    return {n:(b[s[4]:s[4]+s[5]],s[7]>>24) for s in sh
            if (n:=names[s[0]:names.find(b'\0',s[0])].decode()).startswith('.text.')}
def emit(old,with_new,new_log,ptx_file):
    A=text_sections(old)
    B=text_sections(with_new)
    new=set(B)-set(A)
    assert len(new)==1
    nsym=new.pop()
    assert nsym.startswith('.text._Z15noise38_quant83')
    assert len(A)==6 and set(A)|{nsym}==set(B)
    assert all(A[k]==B[k] for k in A),[k for k in A if A[k]!=B[k]]
    for s in ('noise38_exact','quant26','quant_samples27'):
        sym=next(k for k in A if s in k)
        print(f"V83_QUANT_REFERENCE {s} byte_identical=1 sha={hashlib.sha256(A[sym][0]).hexdigest()}")
    code,regs=B[nsym]
    log=Path(new_log).read_text()
    prop=re.search(r'Function properties for '+re.escape(nsym[6:])+r'\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers',log)
    assert prop and tuple(map(int,prop.groups()))==(0,0,0,40) and regs==40
    ops=Counter(x&4095 for x,y in struct.iter_unpack('<QQ',code))
    assert ops[0x983]==ops[0x387]==0 and ops[0x986]==2
    ptx=Path(ptx_file).read_text()
    # Only this function; all inline PTX block braces are indented.
    at=ptx.index('.entry '+nsym[6:])
    stop=ptx.index('\n}',at)
    body=ptx[at:stop]
    assert body.count('shfl.sync.idx.b32')==2
    assert body.count('st.global.u16')==2 and 'st.global.u32' not in body
    assert body.count('fma.rn.f32')==4 and body.count('mul.rn.f32')==4
    print(f"V83_QUANT_NATIVE regs=40 stack=0 spills=0 local=0 stores=2 sha={hashlib.sha256(code).hexdigest()}")
    print('V83_QUANT_PTX shfl=2 u16_out=2 fma_rn=4 mul_rn=4 PASS (not device timing or full native equality)')
if __name__=='__main__':
    emit(*sys.argv[1:])
