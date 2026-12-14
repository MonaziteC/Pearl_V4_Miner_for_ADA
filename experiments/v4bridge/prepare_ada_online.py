#!/usr/bin/env python3
"""Install the narrow online adapter into the exact V75 cert-v4 verifier checkout."""
from pathlib import Path
import shutil
import subprocess
import sys

PIN = "c205b5e5737f4ba5a82b37464a9b46d1860519a9"
if len(sys.argv) != 2:
    raise SystemExit("usage: prepare_ada_online.py OFFICIAL_CHECKOUT")
root = Path(sys.argv[1]).resolve()
bridge = Path(__file__).resolve().parent
head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
if head != PIN:
    raise SystemExit(f"cert-v4 source pin mismatch: {head}")
verify = root / "zk-pow/src/v4/api/verify.rs"
parent = verify.parent
canonical = subprocess.check_output(["git", "-C", str(root), "show", "HEAD:zk-pow/src/v4/api/verify.rs"])
suffix = b'\n#[path = "ada_online_support.rs"]\npub mod ada_online_support;\n'
if verify.read_bytes() not in (canonical, canonical + suffix):
    raise SystemExit("official verifier source has unrelated changes")
verify.write_bytes(canonical + suffix)
shutil.copyfile(bridge / "ada_online_support.rs", parent / "ada_online_support.rs")
shutil.copyfile(bridge / "ada_v84_verify.rs", parent / "ada_v84_verify.rs")
shutil.copyfile(bridge / "ada_319_total_probe.rs", parent / "ada_319_total_probe.rs")
shutil.copyfile(bridge / "ada_pair8.rs", parent / "ada_pair8.rs")
shutil.copyfile(bridge / "ada_v92_replay.rs", parent / "ada_v92_replay.rs")
shutil.copyfile(bridge / "ada_v89_sample_io.rs", parent / "ada_v89_sample_io.rs")
shutil.copyfile(bridge / "ada_v85_cache.rs", parent / "ada_v85_cache.rs")
# Scope the V86 hook to the original Rank32 E×F noise call in the exact pin.
utils = parent / "utils.rs"
utils_original = subprocess.check_output(["git", "-C", str(root), "show", "HEAD:zk-pow/src/v4/api/utils.rs"])
utils_add = b'\n#[path = "ada_v86_profile.rs"]\npub(crate) mod v86_rank32;\n'
if utils.read_bytes() not in (utils_original, utils_original + utils_add):
    raise SystemExit("official utils source has unrelated changes")
utils.write_bytes(utils_original + utils_add)
quant = parent / "quantization.rs"
quant_original = subprocess.check_output(["git", "-C", str(root), "show", "HEAD:zk-pow/src/v4/api/quantization.rs"])
old_noise = b"let noise = self.device.matmul_fp8(e, f, None, num_rows, k, r)?;"
new_noise = b"let noise = crate::v4::api::utils::v86_rank32::noise(self.device, e, f, num_rows, k, r)?;"
if quant_original.count(old_noise) != 1:
    raise SystemExit("official Rank32 noise anchor changed")
quant_new = quant_original.replace(old_noise,new_noise,1)
if quant.read_bytes() not in (quant_original, quant_new):
    raise SystemExit("official quantization source has unrelated changes")
quant.write_bytes(quant_new)
shutil.copyfile(bridge / "ada_v86_profile.rs", parent / "ada_v86_profile.rs")
shutil.copyfile(bridge / "ada_v86_noise.rs", parent / "ada_v86_noise.rs")
dest = root / "zk-pow/examples/pearl_ada_online.rs"
dest.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(bridge / "ada_online_cli.rs", dest)
console = dest.parent / "ada_online_console"
console.mkdir(exist_ok=True)
shutil.copyfile(bridge / "ada_online_console.rs", console / "mod.rs")

pipeline = dest.parent / "ada_online_pipeline"
pipeline.mkdir(exist_ok=True)
shutil.copyfile(bridge / "ada_online_pipeline.rs", pipeline / "run.rs")
shutil.copyfile(bridge / "ada_pipeline_state.rs", pipeline / "state.rs")
shutil.copyfile(bridge / "ada_pipeline_abba.rs", pipeline / "abba.rs")

shutil.copyfile(bridge / "ada_v86_cpu.rs", pipeline / "cpu86.rs")
shutil.copyfile(bridge / "ada_v86_trial.rs", pipeline / "trial86.rs")

shutil.copyfile(bridge / "ada_v87_thread_cpu.rs", parent / "ada_v87_thread_cpu.rs")
for name in ("watchdog", "trial", "thread_cpu"):
    shutil.copyfile(bridge / f"ada_v87_{name}.rs", pipeline / f"{name}87.rs")
