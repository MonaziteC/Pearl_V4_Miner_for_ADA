# V116 Proposal: `PACED3 + S3OPT` + `MID + S3OPT` + `S3OPT2` (Non-Volatile `pending_pair_ctrl`/`run_e5` + Early `bp LDS.128`) + Peeled `s=127` Epilogue

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal (full-power max throughput)**: Push past V115's all-time full-power champion (`V115_PACED_SP25_S3OPT`: `8.8627 ms` / `7.5720 scan_TMAC/s` / `7.5135 full_TMAC/s`, `K32_TOT = 5,301.8 cyc`) toward `8.50–8.65 ms` (`7.75–7.90+ scan_TMAC/s`), by:
  1. Combining V115's proven `-115.9 cyc` `S0+GAP` winner (`PACED3` `3+3` pacing) with V115's proven `-138.7 cyc` `S3` winner (`S3OPT`);
  2. Testing `MID` (`6` `cp.async.ca` after `S1`) + `SP25` + `S3OPT`;
  3. Unlocking `ptxas` cross-row scheduling across 112 additional pure-register instructions (`pending_pair_ctrl` [104 ops/K32] + `run_e5 prmt` [8 ops/K32]) plus pre-issuing startup `bp0_c/bp1_c LDS.128` before `cp.async.ca` (`S3OPT2`);
  4. Peeling the final `s = 127` step outside the hot loop so `s = 0..126` runs with compile-time `HAS_NEXT = true` (zero `if (s+1<128)` / `UISETP` / `PLOP3` / `@!P0` guards and zero trailing `wait_group` / `BAR.SYNC`).
- **Baseline promotion policy**:
  - **`V116_BASE_S3OPT` (`= verbatim V115_PACED_SP25_S3OPT`, verified all-time full-power champion `8.8627 ms` / `7.5720 scan_TMAC/s` / `7.5135 full_TMAC/s`)** is promoted to the new primary `+0.00%` baseline across Step 2 ABBA, Step 2B burst, Step 3 X-Ray, and default live mining arm.
  - `V115_PACED_EARLY_SP25` and `DEFER_MAD` remain permanently retired (`PARK`).
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V116` (`V116_BASE_S3OPT` primary full-power baseline + `V116_PACED3_S3OPT` + `V116_MID_SP25_S3OPT` + `V116_PACED3_S3OPT2` + `V116_PACED3_S3OPT2_PEEL`, plus `CTRL_319` oracle).
- **Parent family IDs & closest historical kernels**:
  - `A09/A10/E01/E02/E04`: `v115_scan_db2cta` (`kernels/ada_v115_kernels.cuh:430`, `4dc1bf86`) and `v100::single_pass_tile` (`kernels/ada_v100_kernels.cuh:56-60`).
- **Classification & exact delta**:
  1. **`V116_PACED3_S3OPT`** (`COMBINATION` of `V115_PACED3` `3+3` + `V115_S3OPT`, `2 CTAs/SM`, `49,920 B`, `CG=0`):
     - Directly pairs `PACED3`'s `-115.9 cyc` lower `S0+GAP` (`1430.2` vs `1546.1`) with `S3OPT`'s `-138.7 cyc` lower `S3` (`2669.9` vs `2808.6`).
  2. **`V116_MID_SP25_S3OPT`** (`COMBINATION` of V114 `MID` 6-at-once + `SP25` + `S3OPT`, `2 CTAs/SM`, `49,920 B`, `CG=0`):
     - Eliminates multi-site pacing branches entirely while preserving `SP25` (`41.25 < 48 MiB` L2) and `S3OPT`.
  3. **`V116_PACED3_S3OPT2`** (`VARIANT` on `V116_PACED3_S3OPT`, `2 CTAs/SM`, `49,920 B`, `CG=0`):
     - Drops unnecessary `volatile` from pure-register `pending_pair_ctrl` (104 ops/K32) and `run_e5 prmt.b32` (8 ops/K32), and pre-issues `bp0_c/bp1_c LDS.128` alongside `ap0_h/ap1_h` before `cp.async.ca` (`S3OPT2`).
  4. **`V116_PACED3_S3OPT2_PEEL`** (`VARIANT` on `V116_PACED3_S3OPT2`, `2 CTAs/SM`, `49,920 B`, `CG=0`):
     - Peels `s = 127` outside the `for (int s = 0; s < 127; ++s)` loop so every hot iteration has compile-time `HAS_NEXT = true` (zero `UISETP` / `PLOP3` / `@!P0` guards on `LDGSTS` + pointer updates) and skips the unnecessary final `cp.async.wait_group` and `BAR.SYNC`.
- **Quantified expected gain vs cost**:
  - `V116_PACED3_S3OPT`: expected **`+1.5% ~ +2.2%`** full-power (`8.65–8.73 ms` / `7.68–7.76 scan_TMAC/s`).
  - `V116_PACED3_S3OPT2` / `PEEL`: expected **`+2.5% ~ +4.0%`** full-power (`8.50–8.65 ms` / `7.75–7.90 scan_TMAC/s`), zero arithmetic delta, zero spill.
- **Correctness & falsification gates**:
  - Preserves `early_hi` `shf.r.clamp` and `volatile` on all memory/MMA/barrier ops; `0` diff across all `32,000` tiles vs `CTRL_319` + `16/16` CPU scalar oracle.
  - Static SM89 SASS audit enforces `CG=0`, `0` spill, `0 LDL/STL`, `0 SGXT`, `PRMT <= 16`, `L0 < 16 KiB` on the hot `s = 0..126` loop, `regs <= 128`, exact `2 CTAs/SM` across ALL 18 kernels.
  - Stop criterion: park any arm that fails to beat `V116_BASE_S3OPT` (`8.8627 ms / 7.5720 scan_TMAC/s`) at full power.
- **Decision**: `APPROVE_FOR_TEST` (standing user authorization to proceed immediately after log reporting).

## Measured Results (RTX 4070 SUPER SM89)

- Pending GPU execution (`--v116-bench 0`).

## RTX 4070 SUPER Measured Results (`d9a00586`, CI `#51762029872`, Artifact `17839621219`, `CG=0`)

- **Step 0/1 Exact Gate**: PASS across all 5 arms (`all_tiles=32000`, `diff_words=0`, `hits=124/124`, `nodig_hits=124`, `stress_fb=168653277`, `local=0`, `2 CTAs/SM`, `49,920 B` dyn SMEM).
- **Step 2 Full-Power ABBA** (`rounds=6`, `samples=12`, `epoch_packB_ms=0.6175`, vs `V116_BASE_S3OPT`):
  | Arm | `packA_ms` | `scan_ms` | `full_ms` | `scan_TMAC` | `full_TMAC` | `vs_BASE` | `full_vs` | `real_fb` | Verdict |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | `V116_BASE_S3OPT` | `0.0742` | `9.0854` | `9.1601` | `7.3864` | `7.3262` | `+0.00%` | `+0.00%` | `528` | Previous baseline |
  | `V116_PACED3_S3OPT` | `0.0650` | `9.0573` | `9.1182` | `7.4094` | `7.3599` | `+0.31%` | `+0.46%` | `528` | Positive (`+0.17%` burst / `0.04172 TMAC/W` / `K32_TOT=5224.0`) |
  | `V116_MID_SP25_S3OPT` | `0.0676` | `9.1545` | `9.2288` | `7.3307` | `7.2717` | `-0.75%` | `-0.74%` | `528` | **PARK** (`-1.55%` burst) |
  | `V116_PACED3_S3OPT2` | `0.0634` | `8.9708` | `9.0408` | `7.4808` | `7.4229` | `+1.28%` | `+1.32%` | `528` | Positive (`+0.97%` over `PACED3_S3OPT`) |
  | **`V116_PACED3_S3OPT2_PEEL`** | **`0.0640`** | **`8.7875`** | **`8.8520`** | **`7.6369`** | **`7.5812`** | **`+3.39%`** | **`+3.48%`** | **`528`** | **NEW ALL-TIME FULL-POWER CHAMPION (PROMOTE TO V117 PRIMARY BASELINE)** |
- **Step 2B Sustained Continuous Burst** (`PL=175.0 W`, NVML=ON): `V116_PACED3_S3OPT` `9.2451 ms / 7.2588 T (+0.17%, 2430 MHz, 173.99 W, 0.04172 TMAC/W)`; `V116_PACED3_S3OPT2_PEEL` `9.2720 ms / 7.2378 T (-0.12% at 2445 MHz vs BASE 2520 MHz -> -2.86% SM-cycles/scan, 0.04145 TMAC/W)`.
- **Step 3 X-Ray (`4,096,000` samples, `iters=0.187`)**:
  - `V116_BASE_S3OPT`: `S0=933.3 | S1=591.7 | S2=497.3 | S3=2679.1 | GAP=601.3 | K32_TOT=5302.6`
  - `V116_PACED3_S3OPT`: `S0=879.7 (-53.6) | S1=594.6 | S2=499.3 | S3=2685.3 | GAP=565.2 (-36.1) | K32_TOT=5224.0 (-78.6)`
  - `V116_PACED3_S3OPT2_PEEL`: `S0=858.2 (-75.0) | S1=570.3 (-21.3) | S2=501.4 | S3=2671.6 (-7.5) | GAP=669.9 (+68.6) | K32_TOT=5271.5 (-31.1)`
- **Key mechanism verified in SASS**: Peeling `s=127` eliminated all `has_next` predicates on the 5 main `LDGSTS` (`hot=607`), AND allowed `ptxas` to hoist `DEPBAR.LE SB0 + BAR.SYNC` above `j=3 row1 tri_end_i32_sh`, cutting `S0` by `-75.0 cyc` and boosting full-power scan by `+3.39%` (`+2.09%` over `PACED3_S3OPT2` alone).
