# Pearl Miner for Ada FP8

[Reference source](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/main) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/research)

This repository maintains a Windows port of the Pearl testnet miner for NVIDIA Ada GPUs. It is based on [Blackwell Pearl Miner](https://github.com/pushsoftnow/blackwell_pearl_miner). The Blackwell build and its results are not part of the Ada validation.

## 319 reference source

`main` tracks the **319 reference configuration: FlatA + E32Lut host with the QWake GPU payload**. The two components came from separate CI builds. The [provenance record](research/319-PROVENANCE.md) identifies both source commits and explains what has and has not been verified. The older [709 reconstruction](research/BASELINE.md) is a historical reference, not the active performance baseline.

| Component | Reference environment |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4070 SUPER (Ada, compute capability 8.9) |
| System | 64-bit Windows and an AVX2-capable CPU |
| Driver | NVIDIA driver compatible with CUDA 12.8 |

Other Ada GPUs are not covered by this validation. See the [hardware and toolchain notes](research/HARDWARE.md).

## Build and verify

Use the [GitHub Actions workflows](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions) for [host compilation](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/build-host.yml), [payload compilation](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/build-payload.yml), or [same-commit packaging](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/release.yml). The packaging workflow produces temporary CI artifacts, not a GitHub Release.

Keep `Pearl-Ada.exe`, `fp8-engine.exe`, and `fp8-payload.dll` from one build together. In PowerShell, inspect their identities without connecting to the testnet:

```powershell
.\Pearl-Ada.exe --version
.\fp8-engine.exe --payload-info
```

Report compatibility issues with the commit SHA, GPU model, driver version, and a sanitized error excerpt. Never share credentials, pool configuration, or raw personal logs.

## License and attribution

See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md), and the [original upstream README](README.blackwell.md).
