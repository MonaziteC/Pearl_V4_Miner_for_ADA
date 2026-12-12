#!/usr/bin/env python3
"""Read actual SM89 executable machine words and ptxas resources, not timing."""
from pathlib import Path
import argparse
import collections
import hashlib
import re
import struct

P=argparse.ArgumentParser()
P.add_argument("cubin")
P.add_argument("--ptxas-log",required=True)
a=P.parse_args()
raw=Path(a.cubin).read_bytes()
stats=Path(a.ptxas_log).read_text()
h=struct.unpack_from("<16sHHIQQQIHHHHHH",raw)
assert h[0][:6]==b"\x7fELF\x02\x01" and h[2]==190 and h[7]&255==89
secs=[struct.unpack_from("<IIQQQQIIQQ",raw,h[6]+h[11]*n) for n in range(h[12])]
ns=secs[h[13]]
names=raw[ns[4]:ns[4]+ns[5]]
baseline={
    "v74":"51d150fe26deecbe1c19012142614e38ca513e8ea549ba2b7b5092ae53cd518b",
    "v73":"4b58ea460fe8374b20f5fb7322b8e2332a8557b0fcff656621aaf710e6eeac8a",
    "v72":"9fc2dff077574430daabdcf74b4cb0c839107b7d1466fb8be3105282694a7ad3",
    "xplane":"48076d2c5835898da01ff7764242781b7feb08d8f8321081d16d6687a5aa578a",
    "prep73":"98d10558f5a715574ccd62bbb8718b2cee00984cf2355b90badcd283ad625fc5",
}
seen={}
for s in secs:
    full=names[s[0]:names.index(b"\0",s[0])].decode()
    if not full.startswith(".text."):continue
    n=full[6:]
    if n.startswith("_Z14ada_scan32_v75"):arm="v75"
    elif n.startswith("_Z14ada_scan32_v74"):
        flag=re.search(r"Lb([01])EEv",n)
        assert flag and flag[1]=="1",n
        arm="v74"
    elif n.startswith("_Z14ada_scan32_v73"):arm="v73"
    elif n.startswith("_Z14ada_scan32_v72"):arm="v72"
    elif n.startswith("_Z10ada_scan32ILi4ELi2ELi18ELb0ELi6ELb0ELin1ELb0ELb1ELb1ELb0ELb0EE"):arm="xplane"
    elif n=="_Z13xplane68_packPKhPjii":arm="prep73"
    elif n=="_Z13xplane74_packPKhPjii":arm="prep74"
    elif n in ("_Z15xplane75_pack_aPKhPhPjPKm","_Z15xplane75_pack_aPKhPhPjPKy"):arm="prep75"
    else:
        assert not any(x in n for x in ("_Z14ada_scan32_v71","v74_ablation")),n
        continue
    assert arm not in seen,(arm,n)
    data=raw[s[4]:s[4]+s[5]]
    digest=hashlib.sha256(data).hexdigest()
    if arm in baseline:assert digest==baseline[arm],(arm,digest)
    prop=re.search(r"Function properties for "+re.escape(n)+r"\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers[^\n]*",stats)
    assert prop,(arm,n)
    stack,stores,loads,regs=map(int,prop.groups())
    words=list(struct.iter_unpack("<QQ",data))
    lds_ls=[i for i,(x,y) in enumerate(words) if x&4095 in (0x983,0x387)]
    assert stack==stores==loads==0 and not lds_ls and s[7]>>24==regs,(arm,stack,stores,loads,lds_ls)
    if arm.startswith("prep"):
        c=collections.Counter(x&4095 for x,y in words)
        if arm=="prep75":
            assert c[0xf89]==12 and c[0x986]==10,(arm,c)
            assert regs<=40 and len(words)<=224,(arm,regs,len(words))
            print(f"V75_PREP arm={arm} regs={regs} sites={len(words)} stg=10 shuffle=12 local=0 sha={digest}")
        else:
            assert c[0xf89]==(12 if arm=="prep74" else 15)
            assert c[0x986]==(4 if arm=="prep74" else 5)
            assert regs<=20 and len(words)<=144,(arm,regs,len(words))
        seen[arm]=(len(words),0,0)
        continue
    smem=re.search(r"(\d+) bytes smem",prop[0])
    assert smem
    sm=int(smem[1])
    assert regs<=80 and 3*256*((regs+7)//8*8)<=65536
    new=arm in ("v73","v74","v75")
    assert sm==(32768 if new else 29184) and 3*(sm+1024)<=102400,(arm,sm)
    bars=[i for i,(x,y) in enumerate(words) if x&4095==0xb1d]
    assert len(bars)==3,(arm,bars)
    stage=words[bars[0]+1:bars[1]]
    hot=words[bars[1]+1:bars[2]]
    c=collections.Counter((x&4095,y&0xff00) for x,y in hot)
    hmma=[(i,x>>16&255,y&255) for i,(x,y) in enumerate(hot) if x&4095==0x23c and y&0xff00==0x1800]
    imma=[(i,x>>16&255,y&255) for i,(x,y) in enumerate(hot) if x&4095==0x237 and y&0xff00==0x5c00]
    assert len(imma)==20 and sum(src!=255 for _,_,src in imma)==(0 if arm=="xplane" else 8)
    assert all(any(j<i and old==src for j,old,_ in imma) for i,_,src in imma if src!=255)
    assert c[0x245,0xd000]==16
    if new:
        assert len(hmma)==8
        for (_,out,first),(i,_,second) in zip(hmma[::2],hmma[1::2]):
            assert first==255 and second==out and i>0
        assert c[0x984,0x400]==32 and c[0x984,0]==0
        assert c[0x83b,0x200]==28 and c[0x83b,0x100]==8 and c[0x984,0xcc00]==32
        assert any(x&4095==0x388 and y&0xff00==0xa00 for x,y in stage)
    else:
        assert not hmma and c[0x984,0]==32
    if arm!="xplane":
        prm=collections.Counter((x>>32)&65535 for x,y in hot if x&4095 in (0x816,0xa16))
        assert [prm[x] for x in (0x8888,0x9999,0xaaaa,0xbbbb)]==[16]*4
        async_=[(x,y) for x,y in stage if x&4095==0xfae and y&0xff00==0x1c00]
        assert len(async_)==(5 if arm=="v75" else 1)
        assert sum(bool(y&0x20000) for x,y in async_)==(4 if arm=="v75" else 0)
    backedges=[]
    for i,(lo,hi) in enumerate(stage):
        if lo&4095!=0x947:continue
        delta=struct.unpack("<i",struct.pack("<I",lo>>32))[0]
        if delta<0:
            assert delta%16==0 and i+1+delta//16>=0
            backedges.append(-delta//16)
    back=backedges[0] if len(backedges)==1 else 0
    if arm=="v75":assert 85<=back<=92,(arm,back,backedges)
    print(f"V75_SCAN arm={arm} producer={len(stage)} loop_span={back} hot={len(hot)} regs={regs} shared={sm} "
          f"imma={len(imma)} hmma={len(hmma)} rtz=16 stack=0 spill=0 local=0 sha={digest}")
    seen[arm]=(len(stage),len(hot),back)
assert set(seen)=={"v75","v74","v73","v72","xplane","prep73","prep74","prep75"},seen
assert seen["v75"][0]<=200 and seen["v75"][1]<=seen["v74"][1] and seen["v75"][2]<seen["v74"][2],seen
print("V75 actual SM89 exact V73/V74 controls, B producer backedge, 4 A plus 1 metadata native async, zero spill PASS")
