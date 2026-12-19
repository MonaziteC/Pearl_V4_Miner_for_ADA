"""Verify matched Windows A/B artifacts without running the application."""
import ctypes
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HOST = "c539eebf297373c6367770823dfde215695d38704df161e9c7f1d636928dece6"
ENGINE = "b57b0306d9be2a39e153d74bc351211e556f252cc64ccf540e1c2b05d59e8ab9"
BASE = "e56301fa1516bb80f42c0386aa23b3b74bbb61456ec0503a3d9af42ae9f70fdf"
BASE_DEVICE = "dddf4d9046a9f315267d3ad76131db15e7ca7f629b89973cfc26b08b339f1a5f"

def sha(b):
    return hashlib.sha256(b).hexdigest()

def file_sha(p):
    return sha(p.read_bytes())

def find_exact(root, name, digest):
    candidates = list(root.rglob(name))
    assert len(candidates) == 1 and file_sha(candidates[0]) == digest, (root, name, candidates)
    return candidates[0]

def pe64(path, dll):
    b = path.read_bytes()
    (ptr,) = struct.unpack_from("<I", b, 0x3c)
    assert b[:2] == b'MZ' and b[ptr:ptr+4] == b"PE\0\0", path
    assert struct.unpack_from("<H", b, ptr+4)[0] == 0x8664, path
    assert struct.unpack_from("<H", b, ptr+24)[0] == 0x20b, path
    assert bool(struct.unpack_from("<H", b, ptr+22)[0] & 0x2000) == dll, path

def capture(args, **options):
    return subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace",
                          timeout=180, check=True, **options).stdout

def image(p):
    b = p.read_bytes()
    assert b[:7] == b"\x7fELF\x02\x01\x01", p
    hdr = struct.unpack_from("<16sHHIQQQIHHHHHH", b)
    assert hdr[2] == 190 and hdr[11] == 64 and hdr[12] > 0, p
    ss = [struct.unpack_from("<IIQQQQIIQQ", b, hdr[6]+64*i) for i in range(hdr[12])]
    nb = ss[hdr[13]]
    names = b[nb[4]:nb[4]+nb[5]]
    rows = []
    for ni, typ, flags, _, off, size, _, _, alignment, _ in ss:
        name = names[ni:names.index(b'\0', ni)].decode("ascii")
        if (flags & 4 or name == ".nv.info" or name.startswith(
            (".nv.info.", ".nv.constant", ".nv.shared", ".nv.global", ".nv.local",
             ".nv.rel", ".nv.callgraph", ".rel", ".rela"))):
            digest = "NOBITS" if typ == 8 else sha(b[off:off+size])
            assert typ == 8 or len(b[off:off+size]) == size, (p,name)
            rows.append((name, typ, flags, size, alignment, digest))
    executable = [x for x in rows if x[0].startswith(".text.") and (x[2]&4) and x[3]]
    if not executable:
        rows.append(("whole-metadata-image", 0, 0, len(b), 0, sha(b)))
    return sorted(rows)

def scan(dll):
    listed = capture(["cuobjdump", "--list-elf", str(dll)])
    assert set(re.findall(r"sm_\d+", listed)) == {"sm_89"}, (dll, listed)
    with tempfile.TemporaryDirectory() as td:
        capture(["cuobjdump", "--extract-elf", "sm_89", str(dll)], cwd=td)
        images = sorted(p for p in Path(td).iterdir() if p.suffix.lower() in (".cubin", ".elf"))
        assert len(images) == 5 and len([l for l in listed.splitlines() if "sm_89" in l]) == 5
        contents = [image(p) for p in images]
    bins = {name: h for items in contents for name, typ, flags, size, align, h in items
            if name.startswith(".text.") and size and flags & 4}
    base_fn = [name for name, val in bins.items() if val == BASE_DEVICE]
    assert len(base_fn) == 1, (dll, base_fn)
    sass = capture(["cuobjdump", "--dump-sass", "--function", base_fn[0][len(".text."):], str(dll)])
    ops = [l.strip() for l in sass.splitlines() if re.match(r"^\s*/\*[0-9a-fA-F]+\*/", l)]
    assert ops and any("IMMA" in l for l in ops) and any("HMMA" in l for l in ops), dll
    return (Counter(json.dumps(x) for x in contents), bins, sha("\n".join(ops).encode("utf8")))

def exports(dll):
    lines = capture(["dumpbin", "/nologo", "/exports", str(dll)]).splitlines()
    return sorted(l.split()[-1] for l in lines if re.match(r"^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+\S+\s*$", l))

def main(argv):
    old_host, old_payload, candidate, out, commit, patch = map(Path, argv)
    candidate, out = candidate.resolve(), out.resolve()
    browserless_host = find_exact(old_host, "Pearl-Ada.exe", HOST)
    verified_engine = find_exact(old_payload, "fp8-engine.exe", ENGINE)
    base = find_exact(old_payload, "fp8-payload.dll", BASE).resolve()
    assert file_sha(candidate) != BASE
    for p, dll in ((browserless_host, False), (verified_engine, False), (base, True), (candidate, True)):
        pe64(p, dll)
    exp = exports(base)
    assert {"pm_payload_abi_version", "pm_payload_algorithm_version", "pm_payload_run"} <= set(exp)
    assert exports(candidate) == exp
    orig = scan(base)
    cand = scan(candidate)
    assert orig == cand, "Device code, resource metadata, or anchor SASS differs"
    for arm, library in (("A-control", base), ("B-transfer", candidate)):
        dest = out / arm
        dest.mkdir(parents=True)
        shutil.copyfile(browserless_host, dest / "Pearl-Ada.exe")
        shutil.copyfile(verified_engine, dest / "fp8-engine.exe")
        shutil.copyfile(library, dest / "fp8-payload.dll")
        actual = dest / "fp8-payload.dll"
        assert file_sha(actual) == file_sha(library)
        assert file_sha(dest / "Pearl-Ada.exe") == HOST
        assert file_sha(dest / "fp8-engine.exe") == ENGINE
        dll = ctypes.CDLL(str(actual))
        abi, algo = dll.pm_payload_abi_version, dll.pm_payload_algorithm_version
        abi.restype = algo.restype = ctypes.c_uint
        abi.argtypes = algo.argtypes = []
        assert abi() == 1 and algo() == 83 and dll.pm_payload_run
        reply = capture([str(dest / "fp8-engine.exe"), "--payload-info"], cwd=dest)
        assert "PAYLOAD_INFO abi=1 algorithm=83" in reply, (arm, reply)
    report = {
        "build_workflow_commit": str(commit), "patch_sha256": file_sha(patch),
        "payload_control_origin": "5c9f34bb8b03a7972053eeb83f6ea90b1d13d441",
        "host_origin": "ad2d98c780a5960d3ca43df9600c8d04dda57e1b",
        "A_control_DLL_sha256": BASE, "B_transfer_DLL_sha256": file_sha(candidate),
        "both_hosts_sha256": HOST, "both_engine_loaders_sha256": ENGINE,
        "ABI": 1, "algorithm_ID": 83, "SM89_images": 5,
        "equal_executable_symbols": len(orig[1]), "equal_device_resource_metadata": True,
        "known_anchor_device_text_sha256": BASE_DEVICE, "equal_anchor_SASS": orig[2],
        "both_non_compute_loader_inspections": "PASS", "gpu_runtime": "NOT_RUN"
    }
    (out / "provenance.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))

if __name__ == "__main__":
    main(sys.argv[1:])
