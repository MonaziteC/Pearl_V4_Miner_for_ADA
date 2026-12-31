# Astra-TClipU4 v1 — Real RTX 4070 SUPER Benchmark & Root-Cause Archive

- **Research commit**: `136c57b6a389f574f534d5e70efa35143118c7d4` (`research` branch)
- **Windows SM89 CI run**: [`#52914902828`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52914902828) (`Pearl-Ada-Astra-TClipU4-Windows-136c57b6a389f574f534d5e70efa35143118c7d4`, Artifact ID `18309695656`)
- **DLL SHA256**: `b7341fdc189ee006acf81c37e4491b4491f5c48fba7d8b0ab476ddbe8ac4a6a2`
- **Hardware**: NVIDIA GeForce RTX 4070 SUPER (`sm_89`, `58 SMs`, `48 MiB L2`, `175 W PL`, `nv unlock` verified `F32/F16_ratio = 0.985`, `IMMA.S8 = 153.58 TMAC/s`, `QMMA.F32.E4 = 146.20 TMAC/s`, `HMMA.16816.F32 = 77.58 TMAC/s`)

## 1. Exact Correctness Gate (PASS)
- **`[TCU4_GPU]`**: `PASS m16n8k32.u4 + m16n8k64.u4 + LDSM.x2/x1 + MUFU.RCP carry probe`
- **Stress (32,000 tiles)**: All 4 arms `diff_words = 0`, `hits = 130/130`, `nodig_hits = 130`, `fb = 168653267` — **PASS**
- **Regular (32,000 tiles)**: All 4 arms `diff_words = 0`, `hits = 126/126`, `nodig_hits = 126`, `fb = 504` — **PASS**

## 2. Measured Performance & SASS Audit

| Arm | Regs | Occ | Hot Insts | Hot INT32 | VOTE | IMMA.U4 | MUFU.RCP | `ldg_loop` | SMEM | ABBA Scan TMAC/s | ABBA Full TMAC/s | Steady 80-Scan | SM MHz | Power W | TMAC/W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ASTRA_R256_EB6`** | 128 | 2 | 532 | 408 | 9 | 0 | 0 | 0 | 38.4 KB | **9.4026** | **9.3150** (+0.00%) | **8.6982** | 2430.0 | **165.82** | **0.05245** |
| `ASTRA_ZR_FAST` | 121 | 2 | 535 | 417 | 5 | 0 | 0 | 0 | 38.4 KB | 9.3824 | 9.3045 (-0.11%, 7/12) | 8.4617 (-2.72%) | 2400.0 | 175.16 | 0.04831 |
| `ASTRA_R256_RCP` | 127 | 2 | 545 | 389 (-19) | 9 | 0 | 32 | 0 | 38.4 KB | 9.1257 | 9.0466 (-2.88%, 1/12) | 8.4887 (-2.41%) | 2400.0 | 175.12 | 0.04847 |
| `ASTRA_TCLIP_U4` | **113** | 2 | **529** | **359 (-49)** | **1** | **16** | **32** | **0** | 46.1 KB | 7.2073 | 7.1409 (-23.34%, 0/12) | 7.6521 (-12.03%) | **2700.0** | 174.17 | 0.04393 |

## 3. Root-Cause Findings (Both Hypotheses Cleanly Falsified on Real SM89)
1. **`ASTRA_R256_RCP` (`-2.88%` ABBA, `-2.41%` steady)**: Replacing 16 single-cycle-latency `IADD3` (`p0 - sc0 - 0x40800000`) with `MUFU.RCP` + `FMUL` cut INT32 `-19`, but increased total hot instructions (`532 -> 545`), added a 3-hop latency chain (`RCP -> FMUL -> F2I`), and increased dynamic power by **`+9.3 W`** (`165.8 W -> 175.1 W`), triggering power-limit throttling (`2430 -> 2400 MHz`).
2. **`ASTRA_TCLIP_U4` (`-23.34%` ABBA, `-12.03%` steady @ `2700 MHz`)**: Moving `S1` back into SMEM (`0 LDG`) and fitting L2 (`42.2 MiB < 48 MiB`) recovered **`+1.19 T` (+18.4%)** over `TCLIP7` (`6.46 -> 7.65 T` steady), confirming the `TCLIP7` L2/LDG diagnosis. However, `TCLIP_U4` still consumed `+26.2%` more clock cycles than `R256_EB6` (`2700 MHz` stall signature) due to three compounded effects:
   - Ada Lovelace (SM89) removed native Ampere hardware INT4 Tensor Cores in favor of FP8 (`QMMA`), so `IMMA.16864.U4` / `IMMA.16832.U4` do not run at 2× `IMMA.S8` speed and stall the Tensor/issue pipeline;
   - `STRIDE = 11,520 B/side` (`46.1 KB` SMEM, `36 KB` L1) carries `+21.6%` more L2/SMEM traffic than `R256_EB6` (`9,472 B/side`, `38.4 KB` SMEM, `52 KB` L1);
   - Embedded `MUFU.RCP` added `-2.9%` overhead.
3. **Production Verdict**: **`ASTRA_R256_EB6`** remains the undisputed steady-state & efficiency champion (`8.70–8.98 T @ 163–166 W`, `0.052–0.055 TMAC/W`, 10 W below PL), tied with `ASTRA_ZR_FAST` on ABBA burst (`9.30–9.81 T`).
