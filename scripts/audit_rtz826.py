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

def selected(name):
    return "ada_scan32_v79" in name and "Li4ELi2ELi18E" in name and "Li319EEv" in name

source_sha = "be7179805bb2d08c6f86ba98c43a64c7d4da585042bff8dfb5c6fea662217edc"

def positions(data):
    return list(struct.iter_unpack("<QQ", data))

def hot_loop(machine):
    words = positions(machine)
    edges = [(i + 1 + struct.unpack("<i", struct.pack("<I", lo >> 32))[0] // 16, i)
             for i, (lo, _) in enumerate(words) if lo & 4095 == 0x947]
    return max((end - start + 1 for start, end in edges if 0 <= start < end))

base = elf_sections(ROOT / "reference.cubin")
new = elf_sections(ROOT / "candidate.cubin")
assert base.keys() == new.keys()
targets = [n for n in base if selected(n)]
assert len(targets) == 1
name, = targets
assert sha(base[name][0]) == OLD and base[name][1] == 80 and hot_loop(base[name][0]) == 844
assert all(new[k] == v for k, v in base.items() if k != name), "Unrelated fallback changed"
code, registers = new[name]
assert sha(code) == source_sha, "Windows kernel differs from statically audited 826 candidate"
assert registers == 80 and hot_loop(code) == 826
assert not any(lo & 4095 in (0x983, 0x387) for lo, _ in positions(code))
symbol = name.removeprefix(".text.")
log = (ROOT / "audit" / "candidate-ptxas.txt").read_text(encoding="utf-8-sig")
assert re.search(r"Function properties for " + re.escape(symbol)
    + r"\s*\r?\n\s*0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
    + r"\s*\r?\n[^\r\n]*Used 80 registers[^\r\n]*24960 bytes smem", log), "Resource mismatch"
if sys.argv[1] == "prelink":
    print("319 844-slot control and 826-slot candidate verified before linking")
    sys.exit(0)

dll = ROOT / "release" / "fp8-payload.dll"
listed = run("cuobjdump", "--list-elf", str(dll))
assert set(re.findall(r"sm_[0-9]+", listed)) == {"sm_89"}, listed
linked = {}
with tempfile.TemporaryDirectory() as work:
    run("cuobjdump", "--extract-elf", "sm_89", str(dll), cwd=work)
    for path in pathlib.Path(work).iterdir():
        if path.suffix.lower() in (".elf", ".cubin"):
            sections = elf_sections(path)
            assert not linked.keys() & sections.keys()
            linked.update(sections)
assert all(linked.get(k) == v for k,v in new.items()), "Linker changed audited fallback sections"
sass = run("cuobjdump", "--dump-sass", "--function", symbol, str(dll))
assert not re.search(r"\b(?:LDL|STL)\b", sass)
for op in ("IMMA", "HMMA", "LDGSTS", "BAR"):
    assert re.search(r"\b" + op + r"\b", sass), op
(ROOT / "audit" / "rtz826-sm89.sass").write_text(sass, encoding="utf-8")
data = dll.read_bytes()
off = struct.unpack_from("<I",data,0x3c)[0]
assert data[:2] == b"MZ" and data[off:off+4] == b"PE\0\0"
assert struct.unpack_from("<H",data,off+4)[0] == 0x8664 and struct.unpack_from("<H",data,off+22)[0] & 0x2000
for marker in (b"[ADA_CUDA_ADMISSION]", b"[ADA_V82_RTZ_BUILD]", b"[ADA_NEXT_ACK1]", b"A3_RTZ_V82_REFERENCE",
               b"pm_payload_abi_version", b"pm_payload_algorithm_version"):
    assert marker in data, marker
import ctypes
payload = ctypes.CDLL(str(dll))
for symbol_,expected in (("pm_payload_abi_version",1),("pm_payload_algorithm_version",83)):
    getter = getattr(payload,symbol_)
    getter.argtypes = []
    getter.restype = ctypes.c_uint32
    assert getter() == expected
manifest = {
  "candidate": "319 direct RTZ (826)", "source_commit": run("git", "rev-parse", "HEAD").strip(),
  "baseline_text_sha256": OLD, "candidate_text_sha256": sha(code), "dll_sha256": sha(data),
  "registers": registers, "local_memory": 0, "shared_bytes": 24960, "k32_static_sites": hot_loop(code),
  "host_exe_changed": False, "abi": 1, "algorithm": 83, "gpu_runtime_test": False,
}
(ROOT / "audit" / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
(ROOT / "release" / "fp8-payload.dll.sha256").write_text(sha(data)+"  fp8-payload.dll\n",encoding="ascii")
print(json.dumps(manifest))
