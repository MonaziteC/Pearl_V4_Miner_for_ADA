import hashlib
import json
import pathlib
import re
import struct

def sha(data):
    return hashlib.sha256(data).hexdigest()

def sections(path):
    data = path.read_bytes()
    assert data[:7] == b"\x7fELF\x02\x01\x01", path
    h = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
    assert h[2] == 190 and h[11] == 64 and h[12] > 0, path
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, h[6]+64*i) for i in range(h[12])]
    strtab = headers[h[13]]
    names = data[strtab[4]:strtab[4]+strtab[5]]
    out = {}
    for name, kind, flags, addr, loc, size, link, info, align, entsize in headers:
        key = names[name:names.index(b"\0",name)].decode("ascii")
        if key.startswith(".text.") and size:
            assert kind != 8 and loc+size <= len(data), key
            out[key[6:]] = sha(data[loc:loc+size])
    return out

audit = pathlib.Path("build/audit")
control = sections(pathlib.Path("build/control.cubin"))
candidate = sections(pathlib.Path("build/s2z2.cubin"))
new = sorted(set(candidate)-set(control))
removed = sorted(set(control)-set(candidate))
changed = sorted(k for k in control.keys() & candidate.keys() if control[k] != candidate[k])
m = [k for k in new if "ada_scan32_s2z" in k and "Li832E" in k]
report = {"new_text": new,"removed_text": removed,"changed_text": changed}
(audit/"static.json").write_text(json.dumps(report,sort_keys=True,indent=2),encoding="utf8")
assert len(new) == len(m) == 1 and not removed and not changed, report
n = m[0]
anchor = [k for k in control if "ada_scan32_v79" in k and "Li319E" in k]
assert len(anchor) == 1, anchor
assert control[anchor[0]] == "dddf4d9046a9f315267d3ad76131db15e7ca7f629b89973cfc26b08b339f1a5f", control[anchor[0]]

ptx = (audit/"s2z2-ptxas.txt").read_text(encoding="utf-8-sig",errors="replace")
entry = ptx.find("entry function '"+n+"'")
assert entry >= 0, n
next_entry = ptx.find("entry function '",entry+16)
span=ptx[entry:next_entry if next_entry>=0 else None]
used = re.search(r"Used\s+(\d+)\s+registers",span)
stack = re.search(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads",span)
assert used and stack, span[:3000]
sass = (audit/"s2z2-sass.txt").read_text(encoding="utf-8-sig",errors="replace")
f = re.search(r"(?m)^\s*Function\s*:\s*"+re.escape(n)+r"\s*$",sass)
assert f, n
end = re.search(r"(?m)^\s*Function\s*:",sass[f.end():])
body=sass[f.end():f.end()+end.start() if end else None]
(audit/"832-only.sass.txt").write_text(body.strip()+"\n",encoding="utf8")
local = len(re.findall(r"\b(?:LDL|STL)(?:\.|\s)",body))
regs = int(used[1])
raw = pathlib.Path("build/s2z2.cubin").read_bytes()
h = struct.unpack_from("<16sHHIQQQIHHHHHH",raw)
headers = [struct.unpack_from("<IIQQQQIIQQ", raw, h[6]+64*i) for i in range(h[12])]
shstr=headers[h[13]]
tab=raw[shstr[4]:shstr[4]+shstr[5]]
shared=[row[5] for row in headers if tab[row[0]:tab.index(b"\0",row[0])].decode("ascii")==".nv.shared."+n]
report.update(registers=regs,stack=int(stack[1]),spill_stores=int(stack[2]),spill_loads=int(stack[3]),local_ops=local,static_shared=shared,text_sha256=candidate[n],control_319_sha256=control[anchor[0]])
(audit/"static.json").write_text(json.dumps(report,sort_keys=True,indent=2),encoding="utf8")
print("ADA_S2Z2_RESOURCE",json.dumps(report,sort_keys=True))
assert 0 < regs <= 80 and shared == [24960] and int(stack[1]) == int(stack[2]) == int(stack[3]) == local == 0, report
print("ADA_S2Z2_RESOURCE_PASS; manual scheduling audit pending; GPU_NOT_RUN; NO_DLL")
