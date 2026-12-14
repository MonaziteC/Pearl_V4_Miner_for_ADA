"""Static-only Windows gate for the isolated A1 packed-top lookahead payload."""
import hashlib
import json
import pathlib as P
import re
import struct
import subprocess
import tempfile

def run(*args, **kw):
    return subprocess.run(args, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, **kw).stdout

def sections(path):
    d = path.read_bytes()
    assert d[:7] == b"\x7fELF\x02\x01\x01", path
    e = struct.unpack_from("<16sHHIQQQIHHHHHH", d)
    assert e[2] == 190 and e[7] & 255 == 89 and e[11] == 64, (path, e)
    entries = [struct.unpack_from("<IIQQQQIIQQ", d, e[6]+64*i) for i in range(e[12])]
    names = entries[e[13]]
    name_bytes = d[names[4]:names[4]+names[5]]
    out = {}
    for v in entries:
        name = name_bytes[v[0]:].split(b"\0", 1)[0].decode("ascii")
        if name.startswith(".text.") and v[5] and v[2] & 4:
            assert name not in out and v[5] % 16 == 0
            out[name] = (d[v[4]:v[4]+v[5]], v[7] >> 24)
    return out

def sha(b):
    return hashlib.sha256(b).hexdigest()

root = P.Path("build")
audit = root/"audit"
ref = sections(root/"reference.cubin")
dll=(root/"release/fp8-payload.dll").resolve()
assert set(re.findall(r"sm_[0-9]+", run("cuobjdump","--list-elf",str(dll)))) == {"sm_89"}
out = {}
with tempfile.TemporaryDirectory() as temp:
    run("cuobjdump","--extract-elf","sm_89",str(dll),cwd=temp)
    files=[p for p in P.Path(temp).iterdir() if p.suffix.lower() in {".elf",".cubin"}]
    assert len(files) in (4,5),files
    for f in files:
        for k,v in sections(f).items():
            assert k not in out,k
            out[k]=v
names=[k for k in ref if k.startswith(".text._Z14ada_scan32_v79") and "ELi319EEv" in k]
assert len(names)==1,names
key=names[0]; fun=key.removeprefix(".text.")
assert sha(ref[key][0])=="dddf4d9046a9f315267d3ad76131db15e7ca7f629b89973cfc26b08b339f1a5f", "319 control changed"
assert all(out.get(k)==v for k,v in ref.items() if k!=key), [k for k,v in ref.items() if k!=key and out.get(k)!=v]
body,reg=out[key]
assert ref[key][0]!=body and 0<reg<=80,(reg,sha(body))
ptx=(audit/"candidate-ptxas.txt").read_text(encoding="utf-8-sig")
assert re.search(r"Function properties for "+re.escape(fun)+r"[^\r\n]*[\r\n]+\s*0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads[\r\n]+[^\r\n]*Used "+str(reg)+r" registers[^\r\n]*24960 bytes smem",ptx),"Candidate stack/spill/shared/allocator gate failed"
assert all(word&4095 not in (0x983,0x387) for word,_ in struct.iter_unpack("<QQ",body))
asm=run("cuobjdump","--dump-sass","--function",fun,str(dll))
(audit/"ahead319.sass").write_text(asm,encoding="utf-8")
inst={int(a,16):b.strip() for a,b in re.findall(r"/\*([0-9a-f]+)\*/\s*([^\r\n;]+);",asm,re.I)}
edges=[(a,int(m.group(1),16)) for a,s in inst.items() if (m:=re.search(r"\bBRA(?:\.U)?\s+0x([0-9a-f]+)\b",s,re.I))]
back=[(a,b) for a,b in edges if b<a]; assert back
end,begin=max(back,key=lambda p:p[0]-p[1])
queues=sorted((b,a) for a,b in back if begin<=b<a<end)
assert len(queues)==8 and all((hi-lo)//16+1==26 for lo,hi in queues),queues
def sites(word,lo=begin,hi=end):
    return sorted(a for a,s in inst.items() if lo<=a<=hi and re.search(r"\b"+word+r"\b",s))
hm,im=sites("HMMA"),sites("IMMA")
assert len(hm)==8 and len(im)==12,(hm,im)
assert hm[1]<queues[0][0],hm
ahead=[]
for j in range(3):
    lo,hi=queues[2*j][1],queues[2*j+1][0]
    h=sites("HMMA",lo+16,hi-16)
    ld=sites("LDSM",lo+16,hi-16)
    assert len(h)==2 and len([a for a in ld if a<h[-1]])>=2,(j,hex(lo),hex(hi),h,ld)
    ahead.append({"after_old_q0":hex(lo),"before_old_q2":hex(hi),"hmma":[hex(x) for x in h],"ldsm":[hex(x) for x in ld]})
assert not sites("LDL") and not sites("STL")
(audit/"ahead319.json").write_text(json.dumps({"reference_text":sha(ref[key][0]),"candidate_text":sha(body),"dll_sha256":sha(dll.read_bytes()),"registers":reg,"shared_bytes":24960,"stack_bytes":0,"spill_bytes":0,"queue_count":len(queues),"hmma":len(hm),"imma":len(im),"hot_range":[hex(begin),hex(end)],"groups":ahead,"gpu_run":False},indent=2),encoding="utf-8")
print("PACKED_AHEAD_SASS_PASS",reg,sha(dll.read_bytes()))
