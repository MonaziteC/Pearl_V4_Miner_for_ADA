#!/usr/bin/env python3
"""Audit actual Windows/Linux SM89 machine bytes; no execution or timing."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import struct

p=argparse.ArgumentParser()
p.add_argument("cubin")
p.add_argument("--ptxas-log",required=True)
a=p.parse_args()
data=Path(a.cubin).read_bytes()
log=Path(a.ptxas_log).read_text(encoding="utf-8-sig",errors="replace")
head=struct.unpack_from("<16sHHIQQQIHHHHHH",data)
assert head[0][:6]==b"\x7fELF\x02\x01" and head[2]==190 and head[7]&255==89
secs=[struct.unpack_from("<IIQQQQIIQQ",data,head[6]+i*head[11]) for i in range(head[12])]
n=secs[head[13]]
names=data[n[4]:n[4]+n[5]]
found={}
for s in secs:
    full=names[s[0]:names.index(b"\0",s[0])].decode()
    if full.startswith(".text._Z14ada_scan32_v75"): arm="V75"
    elif full.startswith(".text._Z14ada_scan32_v79"):
        assert re.search(r"ELi63EEv",full),full
        arm="V82"
    else: continue
    assert arm not in found
    src=data[s[4]:s[4]+s[5]]
    sha=hashlib.sha256(src).hexdigest()
    props=re.search(r"Function properties for "+re.escape(full[6:])+r"\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers[^\n]*",log)
    assert props,(arm,full)
    frame,write,read,reg=map(int,props.groups())
    assert frame==write==read==0 and s[7]>>24==reg<=80 and "32768 bytes smem" in props[0],(arm,props[0])
    assert 3*256*((reg+7)//8*8)<=65536 and 3*(32768+1024)<=102400
    ops=list(struct.iter_unpack("<QQ",src))
    assert not any(x&4095 in (0x983,0x387) for x,y in ops),arm
    bars=[i for i,(x,y) in enumerate(ops) if x&4095==0xb1d]
    assert len(bars)==3,(arm,bars)
    stage,hot=ops[bars[0]+1:bars[1]],ops[bars[1]+1:bars[2]]
    copies=[(x,y) for x,y in stage if x&4095==0xfae and y&0xff00==0x1c00]
    assert len(copies)==5 and sum(bool(y&0x20000) for x,y in copies)==4,(arm,len(copies))
    c=Counter((x&4095,y&0xff00) for x,y in hot)
    lds_matrix=[(t,c[0x83b,t]) for t in (0x100,0x200)]
    assert sum(cnt for (op,_),cnt in c.items() if op==0x83b)==sum(j for _,j in lds_matrix),arm
    assert c[0x245,0xd000]==16 and c[0x237,0x5c00]==20 and c[0x23c,0x1800]==8,(arm,c)
    hm=[(x>>16&255,y&255) for x,y in hot if x&4095==0x23c and y&0xff00==0x1800]
    if arm=="V82":
        for j in (0,4):
            group=hm[j:j+4]
            first={r for r,prev in group[:2] if prev==255}
            assert len(first)==2 and {prev for _,prev in group[2:]}==first,(arm,group)
    loops=[]
    dot=[]
    for i,(x,y) in enumerate(hot):
        if x&4095!=0x947:continue
        delta=struct.unpack("<i",struct.pack("<I",x>>32))[0]
        if delta>=0:continue
        assert delta%16==0 and i+1+delta//16>=0
        loop=hot[i+1+delta//16:i+1]
        loops.append((len(loop),sum(x&4095==0x984 and y&0xff00==0x400 for x,y in loop)))
        dot.append(sum(x&4095 in (0x226,0xa26) and y&0xff00==0x600 for x,y in loop))
    if arm=="V75":
        assert sha=="5847266da8d3fc15de2e0fa0fd12d673cf3592752158033a67c6a16bf2cc204c",sha
        assert lds_matrix==[(0x100,8),(0x200,28)] and loops==[(25,2)]*16,(arm,lds_matrix,loops)
    else:
        assert lds_matrix==[(0x100,0),(0x200,28)],(arm,lds_matrix)
        assert len(loops)==8 and all(0<sz<=28 and loads==2 for sz,loads in loops),(arm,loops)
        assert dot==[1]*8,(arm,dot)
        assert len(hot)<=1667,(arm,len(hot))
        prep_backedges=[]
        for i,(x,y) in enumerate(stage):
            if x&4095!=0x947:continue
            offset=struct.unpack("<i",struct.pack("<I",x>>32))[0]
            if offset<0:
                assert offset%16==0 and i+1+offset//16>=0,(arm,i,offset)
                prep_backedges.append(-offset//16)
        assert prep_backedges==[45] and len(stage)<=150,(arm,len(stage),prep_backedges)
        assert bars[0]<=86,(arm,bars[0])
        print(f"V82_PREP_NATIVE cta_setup={bars[0]} k32_stage={len(stage)} b_row_backedges={prep_backedges}")
        assert c[0x984,0xcc00]==24,(arm,"four-plane shared loads",c[0x984,0xcc00])
    found[arm]=sha
    print(f"V82_NATIVE arm={arm} regs={reg} shared=32768 cta=3 zero_spill=1 sha={sha} "
          f"static_hot={len(hot)} ldsm={sum(j for _,j in lds_matrix)} residue_backedges={loops} dp4a={dot} ")
assert set(found)=={"V75","V82"},found
print("V82 real SM89 shared B LUT/grouped transpose/descending signed-DP4A/unchanged V75/zero-spill native gate PASS (not timing)")
