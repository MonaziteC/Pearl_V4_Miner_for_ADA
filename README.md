# Pearl Miner for Ada FP8

A Windows miner for the Pearl testnet on NVIDIA GeForce RTX 40-series GPUs. The reference card is the **RTX 4070 SUPER**. Other Ada GPUs have not been validated by this project.

## Requirements

- 64-bit Windows and an AVX2-capable CPU
- NVIDIA Ada GPU (SM89)
- NVIDIA driver compatible with CUDA 12.8

## Get the Windows package

There is no published GitHub Release. The [Assemble Windows reference package](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/release.yml) workflow produces a temporary download on its Actions run page when it succeeds.

Extract the package to a folder and keep `Pearl-Ada.exe`, `fp8-engine.exe`, and `fp8-payload.dll` from that package together. A source ZIP or a DLL-only download is not a runnable package.

## Check the package

Open PowerShell in the extracted folder. These commands identify the host and payload without connecting to the testnet:

```powershell
.\Pearl-Ada.exe --version
.\fp8-engine.exe --payload-info
```

[319 reference build records](research/BASELINE.md) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/research)

Based on [Blackwell Pearl Miner](https://github.com/pushsoftnow/blackwell_pearl_miner). [ISC license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
