# Pearl Miner for Ada FP8

A Windows miner for the Pearl testnet, based on [Blackwell Pearl Miner](https://github.com/pushsoftnow/blackwell_pearl_miner). This port runs FP8 on NVIDIA Ada GPUs (SM89) and ships the Windows host, engine, and GPU payload as separate files. The reference GPU is the **GeForce RTX 4070 SUPER**.

## Quickstart: Windows

Open [Assemble Windows reference package](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/release.yml) and download the artifact from a successful run while it’s available. These downloads expire; there is no published GitHub Release.

Extract the package and keep `Pearl-Ada.exe`, `fp8-engine.exe`, and `fp8-payload.dll` together. A source ZIP or a DLL-only artifact is not a runnable package.

Open PowerShell in the extracted folder. These commands identify the host and payload without connecting to the testnet:

```powershell
.\Pearl-Ada.exe --version
.\fp8-engine.exe --payload-info
```

## 319 benchmark

The [319 reference build](research/BASELINE.md) combines the FlatA + E32Lut host with the QWake payload. Two recorded windows on the **RTX 4070 SUPER** reached:

| Measurement window | Compute throughput |
| --- | ---: |
| Trailing 704 groups | 6.447 TMAC/s |
| Separate comparison window | 6.527 TMAC/s |

TMAC/s is compute throughput, not hash rate or accepted shares. These are window measurements, not full-run averages or a promise of the same speed from a new build.

## Requirements

- 64-bit Windows on an AVX2-capable CPU
- NVIDIA Ada GPU with compute capability 8.9 (SM89)
- NVIDIA driver compatible with CUDA 12.8

The RTX 4070 SUPER is the reference card. Other Ada models have not been validated here.

## Build

Run [Assemble Windows reference package](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/release.yml) in GitHub Actions for a matched package from one source revision. For component builds, use [Ada Windows host](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/build-host.yml) or [Ada SM89 payload](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/build-payload.yml).

### Portable checks

From the repository checkout, with Python 3 and a C++20-capable `g++` on `PATH`:

```powershell
python scripts/check.py --portable
```

These are source checks, not a GPU benchmark or a testnet validation.

## Project links

[319 build records](research/BASELINE.md) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/research)

## License

[ISC license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
