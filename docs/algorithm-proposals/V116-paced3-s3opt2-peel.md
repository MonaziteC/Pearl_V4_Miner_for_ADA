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
