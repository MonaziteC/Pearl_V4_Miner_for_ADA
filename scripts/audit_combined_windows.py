"""Static Windows gate for original 319 with OracleAhead and F range reuse."""
import ctypes
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

SCAN0 = "dddf4d9046a9f315267d3ad76131db15e7ca7f629b89973cfc26b08b339f1a5f"
SCAN1 = SCAN0


def run(*args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, encoding="utf-8", errors="replace", timeout=180, **kwargs).stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sections(path):
    data = path.read_bytes()
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
    assert data[:7] == b"\x7fELF\x02\x01\x01" and header[2] == 190 and header[7] & 255 == 89
    entries = [struct.unpack_from("<IIQQQQIIQQ", data, header[6] + header[11] * i) for i in range(header[12])]
    entry = entries[header[13]]
    names = data[entry[4]:entry[4] + entry[5]]
    out = {}
    for e in entries:
        name = names[e[0]:].split(b"\0", 1)[0].decode("ascii")
        if name.startswith(".text.") and e[2] & 4 and e[5]:
            assert name not in out
            assert e[5] % 16 == 0
            out[name] = (e[7] >> 24, data[e[4]:e[4] + e[5]])
    return out


def main():
    root = Path("build")
    dll = (root / "release/fp8-payload.dll").resolve()
    scan = sections(root / "scan-ref.cubin")
    driver = sections(root / "driver-ref.cubin")
    assert len(scan) == 21 and len(driver) == 7 and not scan.keys() & driver.keys()
    assert set(re.findall(r"sm_\d+", run("cuobjdump", "--list-elf", str(dll)))) == {"sm_89"}
    linked = {}
    with tempfile.TemporaryDirectory() as temp:
        run("cuobjdump", "--extract-elf", "sm_89", str(dll), cwd=temp)
        images = list(Path(temp).glob("*.cubin")) + list(Path(temp).glob("*.elf"))
        assert images, "missing final CUDA image"
        for image in images:
            for k, v in sections(image).items():
                assert k not in linked, ("duplicate CUDA symbol", k)
                linked[k] = v
    reference = scan | driver
    altered = [k for k, v in reference.items() if linked.get(k) != v]
    assert not altered, altered
    keys = [k for k in scan if "ELi319EEv" in k]
    assert len(keys) == 1, keys
    key = keys[0]
    function = key.removeprefix(".text.")
    assert sha(scan[key][1]) == SCAN0 and sha(linked[key][1]) == SCAN1
    regs, candidate = linked[key]
    assert regs == 80 and len(candidate) == len(scan[key][1])
    assert all(word & 4095 not in (0x983, 0x387) for word, _ in struct.iter_unpack("<QQ", candidate))
    ptxas = (root / "audit/candidate-ptxas.txt").read_text(encoding="utf-8-sig")
    assert re.search(r"Function properties for " + re.escape(function) + r"[^\r\n]*[\r\n]+\s*0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads[\r\n]+[^\r\n]*Used 80 registers[^\r\n]*24960 bytes smem", ptxas)
    sass = run("cuobjdump", "--dump-sass", "--function", function, str(dll))
    assert "IMMA" in sass and "HMMA" in sass and "LDSM.16.M88.4" in sass
    data = dll.read_bytes()
    pe = struct.unpack_from("<I", data, 0x3c)[0]
    assert data[:2] == b"MZ" and data[pe:pe + 4] == b"PE\0\0"
    assert struct.unpack_from("<H", data, pe + 4)[0] == 0x8664
    assert struct.unpack_from("<H", data, pe + 22)[0] & 0x2000
    assert struct.unpack_from("<H", data, pe + 24)[0] == 0x20b
    for tag in (b"NRTN-OracleAhead-FRange base_709=", b"[ADA_CUDA_ADMISSION]", b"A3_RTZ_V82_REFERENCE", b"[ADA_QWAKE]", b"[ADA_Q64]", b"[ADA_NEXT_ACK1]"):
        assert tag in data, tag
    for tag in (b"[ADA_V75_ABBA]", b"[ADA_V82_ABBA]", b"[ADA_V83_Q_WINDOW]", b"[ADA_SAMPLE_ABBA_BEGIN]", b"split_upload=1"):
        assert tag not in data, tag
    lib = ctypes.CDLL(str(dll))
    for key, value in (("pm_payload_abi_version", 1), ("pm_payload_algorithm_version", 83)):
        f = getattr(lib, key)
        f.argtypes = []
        f.restype = ctypes.c_uint
        assert f() == value, key
    assert lib.pm_payload_run
    info = {"dll_sha256": sha(data), "base319_text": SCAN0, "candidate319_text": SCAN1, "untouched_scan_sections": 21, "untouched_driver_sections": 7, "registers": 80, "stack_bytes": 0, "spill_bytes": 0, "shared_bytes": 24960, "GPU_or_pool_run": False}
    (root / "audit/combined-319.sass").write_text(sass, encoding="utf-8")
    (root / "audit/combined.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("ADA319_QSTREAM_ORACLEAHEAD_FRANGE_WINDOWS_PASS", json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
