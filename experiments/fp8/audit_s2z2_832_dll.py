import hashlib,json,pathlib,re,struct,subprocess,tempfile
P=pathlib.Path
def sha(x):return hashlib.sha256(x).hexdigest()
def run(*cmd, **kwargs):
    return subprocess.run(cmd,check=True,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=180,**kwargs).stdout
def images(path):
    path=path.resolve()
    ls=run("cuobjdump","--list-elf",str(path))
    assert set(re.findall(r"sm_[0-9]+",ls))=={"sm_89"},ls
    out={}
    with tempfile.TemporaryDirectory() as temp:
        run("cuobjdump","--extract-elf","sm_89",str(path),cwd=temp)
        fs=sorted(p for p in P(temp).iterdir() if p.suffix.lower() in (".elf",".cubin"))
        assert len(fs) in (4,5),fs
        for f in fs:
            d=f.read_bytes()
            assert d[:7]==b"\x7fELF\x02\x01\x01",f
            e=struct.unpack_from("<16sHHIQQQIHHHHHH",d)
            assert e[2]==190 and e[7]&255==89 and e[11]==64,(f,e)
            sections=[struct.unpack_from("<IIQQQQIIQQ",d,e[6]+64*i) for i in range(e[12])]
            n=sections[e[13]];ns=d[n[4]:n[4]+n[5]]
            for z in sections:
                label=ns[z[0]:].split(b"\0",1)[0].decode("ascii")
                if label.startswith(".text.") and z[5] and z[2]&4:
                    part=d[z[4]:z[4]+z[5]]
                    assert len(part)==z[5] and len(part)%16==0 and label not in out,label
                    out[label]=part,z[7]>>24
    return out
control=P("build/control/fp8-payload.dll")
fresh=P("build/dist/fp8-payload.dll")
b,n=images(control),images(fresh)
assert b and set(b)<set(n) and all(n[x]==y for x,y in b.items()), "Existing kernel bytes/register metadata differ"
added=list(set(n)-set(b))
assert len(added)==1 and "ada_scan32_s2zILi832E" in added[0],added
sym=added[0]
raw,regs=n[sym]
assert regs==80 and sha(raw)=="f4b7f91676d21be3091ba8cb303276c4a759337c966cb40587bb145e6ad08198"
assert not any(a&4095 in (0x983,0x387) for a,_ in struct.iter_unpack("<QQ",raw))
anchors={".text._Z8tri_packILi10240ELb1EEvPKhPh":("fdfff1cb88bd3c1715f78f4e97a6f47d2a7bd7d0126ed65933500851f552a15d",34),".text._Z8tri_packILi1600ELb1EEvPKhPh":("66002afcde69e336bf4bd326ae5a85452c2b82afadc7d1b49ccdbe88bc201747",34),".text._ZN9next_rank4packEPKhS1_Ph":("4ac3d8fe81d022fd653c4bfd741209c3e4fcbfb4654f6456b6266103ff3c5e1e",10),".text._ZN9next_rank7quant32EPKhS1_PKjPh":("130af9f2bb1c01b1ae5b37ad4118caa93b897b9a5d43902fd640ecba2c7ccacd",32)}
for k,(sig,reg) in anchors.items():
    assert sha(n[k][0])==sig and n[k][1]==reg,k
for arm,sig in [(319,"dddf4d9046a9f315267d3ad76131db15e7ca7f629b89973cfc26b08b339f1a5f"),(63,"ce460ddab8195f6362866f068b73c79a18d30f4ad4ed9acae8898e331f326bd0")]:
    keys=[k for k in b if "ada_scan32_v79" in k and f"ELi{arm}EEv" in k]
    assert len(keys)==1 and sha(b[keys[0]][0])==sig and b[keys[0]][1]==80,(arm,keys)
log=P("build/audit/live-fallback-ptxas.txt").read_text(encoding="utf-8-sig")
pat=r"Function properties for "+re.escape(sym[6:])+r"[^\r\n]*[\r\n]+\s*0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads[\r\n]+[^\r\n]*Used 80 registers[^\r\n]*24960 bytes smem"
assert re.search(pat,log),"No exact ptxas zero-spill/resource evidence"
dis=run("cuobjdump","--dump-sass","--function",sym[6:],str(fresh.resolve()))
assert "IMMA" in dis and not re.search(r"\b(?:LDL|STL)(?:\.|\s)",dis)
P("build/audit/832-final.sass.txt").write_text(dis,encoding="utf-8")
out=dict(dll_sha256=sha(fresh.read_bytes()),candidate_text=sha(raw),registers=regs,stack=0,local=0,static_shared=24960,unchanged_device_symbols=len(b),gpu_test="not run")
P("build/audit/832-final.json").write_text(json.dumps(out,sort_keys=True,indent=2),encoding="utf-8")
print("ADA_S2Z2_DLL_NATIVE PASS",json.dumps(out,sort_keys=True))
