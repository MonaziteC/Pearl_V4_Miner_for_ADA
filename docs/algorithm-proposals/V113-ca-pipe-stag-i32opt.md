# V113 Proposal: Restoring `cp.async.ca` L1 Reuse on `DB2_PIPE` (Top & Mid), 4-Slab `B2X_STAG_CA`, and `I32_OPT_CA`

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Eliminate the V112 `cp.async.cg` (`LDGSTS.E.BYPASS`) L1-bypass regression (which destroyed intra-SM L1 panel sharing across concurrent CTAs and doubled `I32_OPT` `S0` from `1539 → 3234 cyc`) and harvest V112's verified cycle wins (`DB2_PIPE` `-175.8 cyc / -3.20%` across all 5 stages and `+3.59%` ABBA; `B2X_STAG` `+4.53%` over `DB2_PIPE` under identical `cg`) at full `cp.async.ca` L1 efficiency (`2550+ MHz` @ 175 W).
- **Baseline promotion policy**:
  - **`V113_BASE_DB2` (`= verbatim V112_BASE_DB2 / V111_E5M2_DB2CTA`, verified 175 W champion `6.9086 scan_TMAC/s` @ `174.38 W`)** remains the primary `+0.00%` baseline across Step 2 ABBA, Step 2B 30-scan pre-warmed 175 W NVML burst, Step 3 X-Ray, and default live mining arm.
  - `cp.async.cg` and `tri_end_ctrl` are permanently retired (`PARK`).
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V113` (`V113_BASE_DB2` primary baseline + `V113_DB2_PIPE_TOP` + `V113_DB2_PIPE_MID` + `V113_B2X_STAG_CA` + `V113_I32_OPT_CA`, plus `CTRL_319` oracle).
- **Parent family IDs & closest historical kernels**:
  - `A09/A10/E01/E02/E04`: `V112_BASE_DB2`, `V112_DB2_PIPE`, `V112_B2X_STAG_DB`, `V112_I32_OPT` (`kernels/ada_v112_kernels.cuh`, `4792a82b`).
- **Classification & exact delta**:
  1. **`V113_DB2_PIPE_TOP`** (`VARIANT` on `V112_DB2_PIPE`, `2 CTAs/SM`, `49,920 B` dynamic SMEM, `<=128 regs`):
     - Restores **`cp.async.ca`** (`LDGSTS.E.128`, `CG = 0`) and moves `issue_stage(s + 1)` back to **TOP of the K32 loop** (matching `BASE_DB2`'s full `~4,000 cyc` hide window and intra-SM L1 caching), while keeping V112's proven **`IMMA(j+1)/bp(j+1)` software pipeline + shared `sh = e << 23`** (`-175.8 cyc / -3.20%` across all 5 X-Ray stages, `+3.59%` ABBA).
  2. **`V113_DB2_PIPE_MID`** (`VARIANT`, clean 1-variable ablation vs `PIPE_TOP`):
     - Identical to `V113_DB2_PIPE_TOP` except `issue_stage(s + 1)` (`cp.async.ca`) is issued **AFTER `S1`** (isolating whether avoiding `S1`'s `11× LDSM` SMEM bank contention helps once `cg` is removed).
  3. **`V113_B2X_STAG_CA`** (`COMBINATION` on `V112_B2X_STAG_DB`, `2 CTAs/SM`, `49,920 B` 4-slab dynamic SMEM, `grid = 2,080`):
     - Restores **`cp.async.ca`** (`CG = 0`) and moves `issue_one_side / issue_two_sides` to **TOP of `ph`** (hiding DRAM/L1 behind ALL of `S1 + S2 + S3 + prev swap`), retaining 4-slab staggered ping-pong (`1.0 BAR/tile`), zero-tail `row 24` compute, `IMMA(j+1)/bp(j+1)` software pipeline, shared `sh = e << 23`, and **`-48%` GDDR6X `B` reads**.
  4. **`V113_I32_OPT_CA`** (`VARIANT` on `V112_I32_OPT`, `3 CTAs/SM`, `80 regs`, `24,960 B` static SMEM):
     - Restores **`cp.async.ca`** (`CG = 0`) to `V112_I32_OPT` (`hot = 585` insts, `L0 = 10.12 KiB`, shared `sh = e << 23`), eliminating V112's `+1,695 cyc` `S0` L1-bypass penalty on the 245 W / iso-clock 3-CTA architecture (`V111_I32_END` `7.3078 TMAC/s`).
- **Quantified expected gain vs cost**:
  - `V113_DB2_PIPE_TOP / MID`: expected **`+2.5% ~ +4.0%`** @ 175 W over `V113_BASE_DB2` (`6.91 → 7.08–7.18 scan_TMAC/s`), zero extra spill/occupancy cost.
  - `V113_B2X_STAG_CA`: expected **`+3.0% ~ +5.0%`** @ 175 W (`7.12–7.25 scan_TMAC/s`) combining L1 reuse + `-48%` B DRAM power savings.
  - `V113_I32_OPT_CA`: expected **`+1.0% ~ +2.0%`** iso-clock over `V111_I32_END` (`7.31 → 7.38–7.45 scan_TMAC/s`).
- **Correctness & falsification gates**:
  - 100% bit-equivalent arithmetic to V112 (`0` diff across all `32,000` tiles vs `CTRL_319` + `16/16` CPU scalar oracle).
  - Static SM89 SASS audit enforces **`CG = 0`** (`0` `LDGSTS.E.BYPASS` across ALL 18 kernels!), `0` spill, `0 LDL/STL`, `0 SGXT`, `PRMT <= 16`, `L0 < 16 KiB`, exact `2/2/2/2/3 CTAs/SM`.
  - Step 2 ABBA + Step 2B 30-scan pre-warmed 175 W NVML + Step 3 X-Ray: park any arm that fails to beat `V113_BASE_DB2` (175 W) or `V111_I32_END` (iso-clock).
- **Decision**: `APPROVE_FOR_TEST` (user authorized `"开工"`).

## Measured Results (RTX 4070 SUPER SM89)

- Pending local SM89 SASS audit, Windows CI build, and user RTX 4070 SUPER `--v113-bench 0` execution.
