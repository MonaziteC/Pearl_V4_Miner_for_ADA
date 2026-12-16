"""Compile-only W96 release gate. Never invoke CUDA or mining."""
import ctypes
import hashlib
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path("build").resolve()
OLD = "dddf4d9046a9f315267d3ad76131db15e7ca7f629b89973cfc26b08b339f1a5f"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def run(*argv, **kwargs):
    return subprocess.run(argv, timeout=180, encoding="utf-8", errors="replace",
                          capture_output=True, check=True, **kwargs).stdout

def elf_sections(path):
    b = path.read_bytes()
    assert b[:7] == b"\x7fELF\x02\x01\x01", path
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", b)
    assert header[2] == 190 and header[7] & 255 == 89 and header[11] == 64, path
    sections = [struct.unpack_from("<IIQQQQIIQQ", b, header[6]+64*i)
                for i in range(header[12])]
    h = sections[header[13]]
    names = b[h[4]:h[4]+h[5]]
    out = {}
    for h in sections:
        name = names[h[0]:].split(b"\0", 1)[0].decode("ascii")
        if name.startswith(".text.") and h[2] & 4 and h[5]:
            v = b[h[4]:h[4]+h[5]]
            assert len(v) == h[5] and len(v)%16 == 0 and name not in out, name
            out[name] = v, h[7] >> 24
    return out

def candidate_symbol(name):
    return "ada_scan32_v79_w96_phase" in name and "Li6ELi2ELi18E" in name and "Li319EEv" in name

def control_symbol(name):
    return "ada_scan32_v79" in name and "Li4ELi2ELi18E" in name and "Li319EEv" in name

def ptxas_candidate():
    log = (ROOT/"audit/candidate-ptxas.txt").read_text(encoding="utf-8-sig")
    records = re.findall(r"Function properties for\s+(\S+)\s*\r?\n\s*(\d+) bytes stack frame, "
                         r"(\d+) bytes spill stores, (\d+) bytes spill loads\s*\r?\n"
                         r"[^\r\n]*?Used (\d+) registers[^\r\n]*?(\d+) bytes smem", log)
    rows = [(sym, *map(int, fields)) for sym, *fields in records if candidate_symbol(sym)]
    assert len(rows) == 1, f"Missing or duplicate 384-thread candidate: {rows}"
    sym, frame, st, ld, regs, shared = rows[0]
    assert (frame, st, ld) == (0, 0, 0), rows[0]
    assert 0 < regs <= 80 and 0 < shared <= 40960, rows[0]
    assert 2 * 12 * ((32 * regs + 255)//256*256) <= 65536, rows[0]
    return sym, regs, shared

sym, regs, shared = ptxas_candidate()
ref = elf_sections(ROOT/"reference.cubin")
control = [n for n in ref if control_symbol(n)]
assert len(control) == 1 and sha(ref[control[0]][0]) == OLD, ("319 source or compiler changed", control)
ref96=[k for k in ref if "ada_scan32_v79_w96I" in k and "Li319EEv" in k]
assert len(ref96)==1 and sha(ref[ref96[0]][0])=="0e4e982e057a4613dc36a1579a425086458e35f27d0ebf151f2d9e1cc1a1d2f5","W96 delivered control changed"

def spans(raw):
    words=list(struct.iter_unpack("<QQ",raw))
    edges=[(j+1+struct.unpack("<i",struct.pack("<I",lo>>32))[0]//16,j)
           for j,(lo,_) in enumerate(words) if lo&4095==0x947]
    begin,end=max(((i,j) for i,j in edges if 0<=i<j),key=lambda ab:ab[1]-ab[0])
    bar=next(i for i in range(begin,end+1) if words[i][0]&4095==0xb1d)
    return end-begin+1,bar-begin

if sys.argv[1] == "prelink":
    print(f"W96 prelink: {regs} regs, {shared} B shared, zero frame and spill; exact 319 control")
    sys.exit(0)

dll = ROOT/"release/fp8-payload.dll"
listed = run("cuobjdump", "--list-elf", str(dll))
assert set(re.findall(r"sm_[0-9]+", listed)) == {"sm_89"}, listed
out = {}
with tempfile.TemporaryDirectory() as work:
    run("cuobjdump","--extract-elf","sm_89",str(dll),cwd=work)
    for path in pathlib.Path(work).iterdir():
        if path.suffix.lower() not in (".elf",".cubin"):
            continue
        ex = elf_sections(path)
        for name, data in ex.items():
            assert name not in out, name
            out[name] = data
assert ref and all(out.get(name) == value for name, value in ref.items()), "An existing control device section changed"
name = ".text."+sym
img, nregs = out[name]
assert nregs == regs and name not in ref
before=spans(ref[ref96[0]][0]); after=spans(img)
assert before==(865,49) and after[0]<=847 and after[1]<=41,(before,after)
assert not any(op & 4095 in (0x983,0x387) for op, _ in struct.iter_unpack("<QQ",img)), "Local memory instruction in W96"
sass = run("cuobjdump","--dump-sass","--function",sym,str(dll))
for opcode in ("IMMA", "HMMA", "LDGSTS", "BAR"):
    assert re.search(r"\b"+opcode+r"\b", sass), f"Missing {opcode} instructions"
metadata = run("cuobjdump", "--dump-elf", str(dll))
key = re.search(r"(?m)^\.nv\.info\."+re.escape(sym)+r"\s*$([\s\S]*?)(?=^\.\w|\Z)", metadata, re.M)
assert key and re.search(r"EIATTR_MAX_THREADS\s+Format:\s+EIFMT_SVAL\s+Value:\s+0x180\s+0x1\s+0x1",key[1]), "Missing 384-thread final launch metadata"
assert not re.search(r"\b(?:LDL|STL)\b",sass), "Local-memory SASS in W96"
(ROOT/"audit/w96-sm89.sass").write_text(sass,encoding="utf-8")
data = dll.read_bytes()
off = struct.unpack_from("<I",data,0x3c)[0]
assert data[:2] == b"MZ" and data[off:off+4] == b"PE\0\0"
assert struct.unpack_from("<H",data,off+4)[0] == 0x8664 and struct.unpack_from("<H",data,off+22)[0] & 0x2000
for marker in (b"[ADA_A1_W96_PHASE_319]",b"[ADA_CUDA_ADMISSION]",b"[ADA_V82_RTZ_BUILD]",b"[ADA_NEXT_ACK1]",b"A3_RTZ_V82_REFERENCE"):
    assert marker in data, marker
d = ctypes.CDLL(str(dll))
for name, value in (("pm_payload_abi_version",1),("pm_payload_algorithm_version",83)):
    f = getattr(d,name)
    f.argtypes=[]
    f.restype=ctypes.c_uint
    assert f() == value, name
assert d.pm_payload_run
receipt = dict(dll_sha256=sha(data), control_319_sha256=OLD, candidate_sass_sha256=sha(img),
               control_fallback_sections_preserved=len(ref), threads=384, registers=regs, static_shared=shared,
               theoretical_resident_warps=24, stack_frame=0, spill_stores=0, spill_loads=0, old_W96_K32=before[0], phase_K32=after[0], old_W96_prebar=before[1], phase_prebar=after[1], runtime_gpu="not run")
(ROOT/"audit/w96-receipt.json").write_text(json.dumps(receipt, indent=2)+"\n",encoding="utf-8")
print(json.dumps(receipt))
