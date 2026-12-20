# Pearl Miner for Ada FP8

A native Windows port of the Pearl testnet miner for NVIDIA Ada GPUs. The **319 reference build reached 6.53 TMAC/s in a recorded benchmark window on a GeForce RTX 4070 SUPER**.

- **Ada-native FP8:** The GPU payload targets Ada’s SM89 architecture.
- **Matched Windows package:** The host, engine, and GPU payload are packaged together.
- **Offline build checks:** Confirm the host and payload versions from PowerShell without connecting to the testnet.

## Recorded 319 benchmarks

Configuration: **FlatA + E32Lut host / QWake payload**, tested on the RTX 4070 SUPER.

| Recorded window | Compute throughput |
| --- | ---: |
| Trailing 704-group window | 6.447 TMAC/s |
| Separate comparison window | 6.527 TMAC/s |

These are measured windows, not full-run averages or a guarantee for a new build. TMAC/s measures compute throughput, not hashes per second or accepted shares.

## Requirements

- 64-bit Windows and an AVX2-capable CPU
- NVIDIA Ada GPU (SM89); other models have not been validated here
- NVIDIA driver compatible with CUDA 12.8

## Get the Windows package

There is no published GitHub Release yet. A successful [Assemble Windows reference package](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/workflows/release.yml) run provides a temporary download on its Actions run page.

Extract the archive and keep its `Pearl-Ada.exe`, `fp8-engine.exe`, and `fp8-payload.dll` in the same folder. A source ZIP or a DLL-only artifact is not a runnable package.

From PowerShell in that folder, check the components:

```powershell
.\Pearl-Ada.exe --version
.\fp8-engine.exe --payload-info
```

[319 build records](research/BASELINE.md) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/research)

Based on [Blackwell Pearl Miner](https://github.com/pushsoftnow/blackwell_pearl_miner). [ISC license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md).
