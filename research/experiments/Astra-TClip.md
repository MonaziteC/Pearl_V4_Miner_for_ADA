# Astra-TClip v1 — Real RTX 4070 SUPER Benchmark & Root-Cause Archive

- **Research commit**: `05bf1af1f33ca46b9cb51b69edba7e1c1c3e8ad6` (`research` branch)
- **Windows SM89 CI run**: [`#52909852702`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52909852702) (`Pearl-Ada-Astra-TClip-Windows-05bf1af1f33ca46b9cb51b69edba7e1c1c3e8ad6`, Artifact ID `18306628322`)
- **DLL SHA256**: `59bc5dc2e63cb9e2a33bc4f122dc91fc6a0beaa504da267e56daab4b4a567c99`
- **Hardware**: NVIDIA GeForce RTX 4070 SUPER (`sm_89`, `58 SMs`, `48 MiB L2`, `175 W PL`, `nv unlock` verified `F32/F16_ratio = 0.982`, `IMMA.S8 = 153.97 TMAC/s`, `QMMA.F32.E4 = 145.50 TMAC/s`, `HMMA.16816.F32 = 77.57 TMAC/s`)

## 1. Exact Correctness Gate (PASS)
All 4 arms passed 100% bit-exact against `CTRL_319` + 16-tile scalar CPU oracle across all 32,000 tiles:
- **Stress**: `diff_words = 0`, `hits = 130/130`, `nodig_hits = 130`, `fb = 168653267` — **PASS**
- **Regular (Pearl-dist)**: `diff_words = 0`, `hits = 126/126`, `nodig_hits = 126`, `fb = 504` — **PASS**
- **`[TCLIP_GPU]`**: `PASS 5/7 fused PTX peel & unified cold-gate cases=4096`

## 2. Measured Performance & SASS Audit

| Arm | Regs | Occ | Hot Insts | Hot INT32 | VOTE | IMMA | SMEM | ABBA Scan TMAC/s | ABBA Full TMAC/s | Steady 80-Scan | SM MHz | Power W | TMAC/W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ASTRA_R256_EB6` | 128 | 2 | 532 | 408 | 9 | 32 | 38,400 B | 9.8766 | 9.7713 | **8.9796** | 2505.0 | 162.78 | **0.05517** |
| **`ASTRA_ZR_FAST`** | 121 | 2 | 535 | 417 | 5 | 32 | 38,400 B | **9.9042** | **9.8147** (+0.44%, 9/12) | 8.5688 | 2377.5 | 174.59 | 0.04908 |
| `ASTRA_TCLIP7` | **120** | 2 | **513** | **370 (-47)** | **1** | **56** | 50,176 B | 6.2436 | 6.1968 (-36.58%) | 6.4607 | **2790.0** | 173.94 | 0.03714 |
| `ASTRA_TCLIP7_EB4` | **120** | 2 | **512** | **370 (-47)** | **1** | **56** | 50,176 B | 6.0975 | 6.0569 (-38.01%) | 6.4049 | **2790.0** | 174.71 | 0.03666 |

## 3. Root-Cause Diagnosis
The `{5, 7}` algebraic Tensor clip-counter **succeeded mathematically and in SASS** (`Hot INT32` dropped `417 -> 370` = `-47`, `LOP3` dropped `88 -> 13`, `VOTE` dropped `9 -> 1`, `regs = 120`, `0 spill`), yet ran at `6.20–6.46 T` while boosting to **`2790.0 MHz`** (classic memory-stall signature, identical to `R256_NOP8` at `2790.0 MHz`). Two exact hardware bottlenecks caused the `+3.95 ms` stall:
1. **Cold `3 × LDG.128` (`S1_cold`) inside `~31.4%` of warps** with only `28 KB` L1 (`SMEM = 50,176 B × 2 = 100 KB`): mirrors `R256_NOP8` (`+2.07 ms` from cold `LDG.U8`).
2. **Working set overflowed the 48 MiB L2 cache**: `STRIDE_TC7 = 13,568 B/side` made `A (41.4 MiB) + 5 active B tiles (8.3 MiB) = 49.7 MiB > 48 MiB L2` (vs `R256`'s `34.7 MiB < 48 MiB L2`), causing continuous L2 eviction (`+1.89 ms`).

## 4. Next Direction (`Astra-TClipU4`)
1. **INT4 Tensor Cores (`m16n8k32.u4` + `m16n8k64.u4`)**: Pack `{0, 5, 7}` clip weights in **4-bit `u4`** (`2,048 B` total for BOTH `am_u4` + `a10_u4`, half the bytes/regs and 2× Tensor throughput), allowing **`S1` to stay 100% in SMEM (`0 LDG` in loop!)** with `STRIDE = 11,520 B/side`, `SMEM = 46,080 B` (`2 CTAs/SM`, `36 KB` L1), and working set `42.2 MiB < 48 MiB` L2.
2. **`MUFU.RCP` + `FMUL` Carry Scaling (`-16` hot `IADD3`)**: Replace `p0 - sc0 - 0x40800000u` (`16` INT32 `IADD3` = `32` ALU cycles) with bit-exact `(-p0) * rcp.approx.f32(sc0)` on the 76%-idle XU + 98%-idle FP32 pipes — tested both on `R256` (`ASTRA_R256_RCP`) and on `TClipU4` (`ASTRA_TCLIP_U4`).
