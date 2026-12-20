# Pearl Miner for Ada FP8

[Stable baseline](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/main) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/f2724f3c4ce9372a6c7a27c39523a5c3e6b2d3a4)

This repository maintains a Windows port of the Pearl testnet miner for NVIDIA Ada GPUs. It is based on [Blackwell Pearl Miner](https://github.com/pushsoftnow/blackwell_pearl_miner). The Blackwell build and its results are not part of the Ada validation.

## Stable source baseline

`main` carries the reproducible Ada source baseline, **R240 QEarly F / 709 Fold13 / K2**, for the cert-v4 testnet. The [baseline record](research/BASELINE.md) describes the original hardware observation, the reconstructed build and the limits of the available evidence. A successful reconstruction is not evidence of a new GPU result or a sustained hashrate.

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
