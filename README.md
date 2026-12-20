# Pearl Miner for Ada FP8

A Windows port of the Pearl testnet miner for NVIDIA Ada GPUs, based on [Blackwell Pearl Miner](https://github.com/pushsoftnow/blackwell_pearl_miner).

**319 reference:** FlatA + E32Lut host and QWake GPU payload. [Build records](research/319-PROVENANCE.md) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/research)

## Requirements

- 64-bit Windows and an AVX2-capable CPU
- NVIDIA Ada GPU (SM89); the reference card is the GeForce RTX 4070 SUPER
- NVIDIA driver compatible with CUDA 12.8

## Build and verify

See [GitHub Actions](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions) for Windows build workflows. Keep the matching `Pearl-Ada.exe`, `fp8-engine.exe`, and `fp8-payload.dll` in the same directory. Check the components from PowerShell without connecting to the testnet:

```powershell
.\Pearl-Ada.exe --version
.\fp8-engine.exe --payload-info
```

[ISC license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
