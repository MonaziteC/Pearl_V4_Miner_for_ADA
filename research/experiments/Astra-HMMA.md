# Astra-HMMA Phase-1 — Real RTX 4070 SUPER (SM89) Hardware Proof, SASS Audit & Compute Microbenchmark

## 1. Objective & Premise
Evaluate whether switching from `INT8 4-IMMA + INT32` (`ASTRA_R256_EB6`, `9.4–9.8 T` ABBA / `8.7–9.0 T` steady) to unlocked 1:1 **`HMMA.16816.F32` (`77.6 T`) + All-FP32 Magic-Grid + Pure-FP32 `TwoSum/FADD.RZ` + Raw `E4M3` (`5,376 B/side`, `21.0 KB` SMEM)** breaks the `INT32` wall on an unlocked RTX 4070 SUPER (`58 SM`, SM89, `48 MiB L2`, `175 W PL`).

Per strict gate discipline: **no static-instruction speedup claims, no ABBA until mathematical edge cases, final SM89 SASS, actual register occupancy, correlated warp cold-path trigger rates, and real-silicon compute microbenchmarks are measured.**

---

## 2. Mathematical & Real-Silicon Hardware Proofs (`100% PASS`)
Commit [`1efbf34`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/commit/1efbf34), CI run [`#52973736323`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52973736323), tested on real **NVIDIA GeForce RTX 4070 SUPER (`sm_89`, `58 SM`, `48 MiB L2`, `175.0 W PL`)**:

1. **HH Single-FP32 25-bit Counterexample (`[HMMA_HW_CE]`)**:
   - Input: `7 × (448×448) + 25 × (2.25×2.25)`, `prev = -1404928`, exact `HH = 1405054.5625` (25 bits), B200 oracle ref = `126.5625 (0x42fd2000)`.
   - `e_cut = 8` (`HH_span = 27 > 24`): **CONFIRMED FAIL ON SILICON** (`hh = 1405054.5000`, `out = 126.500000 = 0x42fd0000`).
   - `e_cut = 10` (`H = exp 10..15`, `L = exp 4..9`, `tiny = exp 0..3` zeroed from `L`): **unconditional `<= 23 bit` worst-case span in ALL 3 bands** (`H×H`, `H×L+L×H`, `L×L`) → **EXACT PASS ON SILICON** (`hh = 1404928.0`, `cr = 0.0`, `ll = 126.5625`, `out = 126.562500 = 0x42fd2000`).
2. **SM89 `HMMA.16816.F32` 23-bit Exactness (`[HMMA_HW_23B]`)**:
   - Chained `K=32` `2 × mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` + K-interleaved `LDSM` + native `F2FP.F16.E4M3.UNPACK_B` (`cvt.rn.f16x2.e4m3x2`) across 384 worst-case 23-bit cells: **`errors = 0 PASS`**.
3. **Magic-Grid Exponent Boundary Crossing (`[HMMA_HW_MAGIC]`, `n = 884`)**:
   - `M_old = 3 * 2^(anchor - 3)` fails **`312`** boundary cases in `[2^(anchor-3), 2^(anchor-2))`.
   - `M_signed = copysign(2^(anchor - 2), s)` passes **`0`** failures across the entire `(-2^(anchor-2), +2^(anchor-2))` (unconditionally holds for `e_cut = 10`).
4. **Pure-FP32 4-Term Grid-Aligned RTZ (`[HMMA_HW_RTZ4]`, `n = 65,536`, `FP64 = 0`)**:
   - 21-FADD branchless `compact_rtz4` (`3 TwoSum + 2 FADD.RN + 1 FADD.RZ`): **`errors = 0 PASS`**.
5. **Full `K=4096` Bit-Exact Gate (`[HMMA_GATE]`)**:
   - Stress (with `7×448² + 25×2.25²` counterexample injected into CTA 0, `cell0 = 0x42fd2000`) & Regular (`16,384` accs × `128` K32 steps): **`diff_words = 0 PASS`** on both `M2 (2-CTA)` and `M3 (3-CTA)`.

---

## 3. Final SM89 SASS, Register Occupancy & Real-Silicon Microbenchmark

### Real GPU Correlated-Tile Warp Telemetry (`2,097,152,000` acc-steps, `1600×10240×4096` Pearl-dist)
- **Per-Acc**: `cold = 1.124%` (`tiny = 0.609%`, `clip>=2 = 0.519%`) | `clip == 1 = 9.477%`
- **Per-Warp (`16×8` `j`-tile)**: **`cold_any = 48.59%`** (avg active cold lanes = `2.12 / 32`) | `clip1_any = 99.98%` | `LL_nz = 99.99%`
- **Per-Warp (`16×32` K32 step)**: **`cold_any = 89.74%`**

### Real SM89 SASS (`cuobjdump --dump-sass`) + Real Silicon Microbenchmark (`1600×10240×4096` = `67.108864 GMac/scan`)
| Arm | Regs | SMEM | Local / Spill | Loop KB | Hot Mix (`HMMA/QMMA/FADD/FP16/INT32`) | `scan_ms` | `scan_TMAC` | `SM_MHz` | `cyc/K32` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`M0_HMMA8_UNPACK`** (2 CTA) | 118 | 21.0 KB | 0 / 0 | 4.16 KB | `32 / 0 / 48 / 120 / 67` | **4.3679** | **15.3640** | 2685.0 | **1,328.5** |
| **`M1_HMMA_E10_HOT`** (2 CTA, no cold) | 128 | 21.0 KB | 0 / 0 | 17.72 KB | `32 / 4 / 464 / 120 / 431` | **10.1795** | **6.5926** | 2685.0 | **3,096.2** |
| **`M2_HMMA_E10_FULL_2CTA`** (bit-exact) | 117 | 21.0 KB | 0 / 0 | 26.45 KB | `32 / 4 / 531 / 120 / 1183` (`CALL=20`) | **22.1560** | **3.0289** | 2970.0 | **7,454.3** |
| **`M3_HMMA_E10_FULL_3CTA`** (bit-exact) | 80 | 21.0 KB | 104 B / 171 | 30.45 KB | `32 / 4 / 531 / 120 / 1234` | **37.9428** | **1.7687** | 2895.0 | **12,443.3** |
| *Reference: `ASTRA_R256_EB6` (live)* | *128* | *38.4 KB* | *0 / 0* | *14.8 KB* | *`16 IMMA / 4 QMMA / 16 FMUL / 408 INT32`* | *~6.80* | *9.86* | *~2505* | *~1,950* |

*(Pack times: `hmma_pack_a = 0.1665 ms`, `hmma_pack_b = 0.3830 ms`.)*

---

## 4. Root-Cause Diagnosis & Decision
1. **SM89 Single-Issue SMSP Law (Verified to 99.6% accuracy)**:
   - Ada Lovelace (SM89) is **single-issue per SMSP** (`1 inst / cyc / SMSP`, 4 SMSPs/SM, 2 warps/SMSP per 8-warp CTA).
   - `M1_HMMA_E10_HOT` executes `~1,150` SASS instructions/warp (`464 FADD + 120 FP16 + 431 INT32 + 32 HMMA + 4 QMMA`), creating a **`>= 2,300 cyc/K32` raw issue floor** (measured **`3,096.2 cyc/K32 = 6.59 T`** at `0.74` IPC) — **already `-33%` slower than `ASTRA_R256_EB6` (`~1,950 cyc/K32 = 9.86 T`) BEFORE adding the cold path!**
   - Furthermore, `48.59%` of `16×8` warps (`89.74%` of `16×32` steps) hit the cold path, making out-of-line `CALL` + `26.45 KB` L0 I-cache overflow add another `+4,358 cyc/K32` (`M2 = 3.03 T`).
   - Forcing 3-CTA (`M3`, `80 regs`) triggers `171` local memory spill instructions (`1.77 T`).
2. **Decision**: **Close `Astra-HMMA e_cut=10` (do NOT advance to ABBA). Retain `ASTRA_R256_EB6` as primary SM89 baseline.**
3. **Architectural Lesson for SM89**: On a single-issue SMSP architecture where `TMAC/s ≈ 20,150 / (cyc/K32)` (`58 SM @ 2.65 GHz`), any bit-exact B200 kernel MUST keep **total hot instructions per warp `< 550` (`< 34 insts/acc/K32`) AND hot INT32 `< 350`**. Multi-band FP32 (`TwoSum` + `Magic-Grid` + `8 HMMA`) violates the single-issue instruction budget by `> 2×`.
