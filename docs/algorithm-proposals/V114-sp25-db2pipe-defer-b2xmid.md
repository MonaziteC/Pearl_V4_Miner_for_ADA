# V114 Proposal: Full-Power Baseline Promotion (`V114_BASE_PMID` = `8.9994 ms / 7.4570 T`) + `SP25` + Independent-IMMA `DEFER_MAD` + Paced `2+2+2` `cp.async.ca`

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal (user directive: full power / max throughput only, NOT 175 W)**: Maximize uncapped / iso-clock full-power `scan_TMAC/s` (`full_TMAC/s`), pushing past V113's all-time full-power record (`V113_DB2_PIPE_MID`: `8.9994 ms` / `7.4570 scan_TMAC/s`, `K32_TOT = 5,367.6 cyc`) toward `7.60–7.85+ scan_TMAC/s` (`< 8.80 ms`).
- **Baseline promotion policy**:
  - **`V114_BASE_PMID` (`= verbatim V113_DB2_PIPE_MID`, verified all-time full-power champion `8.9994 ms` / `7.4570 scan_TMAC/s`, `2 CTAs/SM`, `49,920 B` dyn SMEM, `CG=0`)** is promoted to the primary `+0.00%` baseline across Step 2 ABBA (primary ranking), Step 2B steady-state telemetry, Step 3 X-Ray, and default live mining arm.
  - 3-CTA `V113_I32_OPT_CA`, `cp.async.cg`, and `tri_end_ctrl` remain permanently retired (`PARK`).
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V114` (`V114_BASE_PMID` primary full-power baseline + `V114_PMID_SP25` + `V114_PMID_DEFER` + `V114_PMID_PACED` + `V114_PMID_PACED_SP25`, plus `CTRL_319` oracle).
- **Parent family IDs & closest historical kernels**:
  - `A09/A10/E01/E02/E04`: `v113_scan_db2cta` (`kernels/ada_v113_kernels.cuh:414`, `f0059765`), plus `v100::single_pass_tile` (`kernels/ada_v100_kernels.cuh:56-60`, `f4e11ef7` V101).
- **Classification & exact delta**:
  1. **`V114_PMID_SP25`** (`COMBINATION` of `V113_DB2_PIPE_MID` + `single_pass_tile`, `2 CTAs/SM`, `49,920 B` dyn SMEM, `<=128 regs`, `CG=0`):
     - Strict 1-variable ablation vs `V114_BASE_PMID`: replaces `v100::folded_tile(cta)` (`440 MiB` `B` DRAM) with `v100::single_pass_tile(cta)` (`25×1` B-column snake, `220 MiB` `B` DRAM). Directly resolves V101's `-4.16%` failure (`52.0 MiB > 48 MiB L2` at `3 CTAs/SM`) because 2-CTA `11,264 B/side` fits L2 (`41.25 MiB < 48.00 MiB`, `6.75 MiB` margin) with 96% adjacent-CTA L1 `B`-sharing.
  2. **`V114_PMID_DEFER`** (`VARIANT` on `V114_BASE_PMID`, `folded_tile`, `2 CTAs/SM`, `<=128 regs`, `CG=0`):
     - Strict 1-variable ablation on `S2` Tensor-Core-to-ALU stalls: in V113, `mm_n[i] = vv_n[i]` serialized `IMMA(aq[2])` behind `IMMA(aq[0])` (~18 cyc), and `mad.lo.s32` serialized behind `IMMA(aq[2])` (~18 cyc) right before `a2_tri(row 1)`. `DEFER_MAD` computes `ww_n` via an independent `IMMA(aq[2])` so **all 3 `IMMA(j+1)` + `2× bp_n LDS.128` issue back-to-back with zero inter-IMMA stall**, executes `a2_tri(row 1)` (~150 cyc hide window), then combines `ww_n + 241*uu_n + vv_n` afterward (only `+4` live regs, well inside `112 → 128` headroom), plus pre-issues `bp0_c/bp1_c` `LDS.128` before `issue_stage(s+1)`.
  3. **`V114_PMID_PACED`** (`VARIANT` on `V114_PMID_DEFER`, `folded_tile`, `2 CTAs/SM`, `<=128 regs`, `CG=0`):
     - Directly exploits V113's biggest discovery (`TOP → MID` cut `S0` by `-137.1 cyc` and jumped `+4.37%` ABBA by avoiding SMEM/LSU lockstep burst): paces the 6 `cp.async.ca` (`LDGSTS.E.128`) as **`2 + 2 + 2`** across `after S1`, `after j=0`, and `after j=1` (1 `commit_group` at `j=1`, still `~1,800 cyc` hide window before `wait_group 0`), cutting peak LSU/L1/SMEM bank pressure by `3×` while warps are naturally desynchronized by `S3` replay.
  4. **`V114_PMID_PACED_SP25`** (`COMBINATION` of `SP25` + `PACED 2+2+2` + `DEFER_MAD`, `2 CTAs/SM`, `<=128 regs`, `CG=0`):
     - Combines all three orthogonal full-power wins (`-50%` GDDR6X `B` reads + zero LSU/SMEM burst + zero inter-IMMA stall).
- **Quantified expected gain vs cost**:
  - `V114_PMID_DEFER`: removes `3 × ~36 = ~108 cyc/K32` of serial `IMMA→IMMA→mad` stalls (`+1.5% ~ +2.5%` iso-clock), cost `+12 IADD3` / `+4` live regs (`<= 128`, `0` spill).
  - `V114_PMID_PACED`: targets another `-50..120 cyc` in `S0/GAP` (`+1.0% ~ +2.5%` on top of `DEFER`).
  - `V114_PMID_SP25` / `V114_PMID_PACED_SP25`: cuts `B` DRAM traffic `440 → 220 MiB` (`+1% ~ +3%` full-power + major sustained-clock headroom), targeting **`7.60–7.85 scan_TMAC/s` (`8.55–8.80 ms`)**.
- **Correctness & falsification gates**:
  - Exact 32-bit int associativity `(ww_n + 241*uu_n) + vv_n === (vv_n + ww_n) + 241*uu_n` (`|sum| <= 125M << 2^31`); race-free `nxt_off` `2+2+2` staging; zero diff across all `32,000` tiles vs `CTRL_319` + `16/16` CPU scalar oracle.
  - Static SM89 SASS audit enforces `CG=0`, `0` spill, `0 LDL/STL`, `0 SGXT`, `PRMT <= 16`, `L0 < 16 KiB`, `regs <= 128`, exact `2 CTAs/SM` across ALL 18 kernels.
  - Stop criterion: park any arm that fails to beat `V114_BASE_PMID` (`8.9994 ms / 7.4570 scan_TMAC/s`) at full power.
- **Decision**: `APPROVE_FOR_TEST` (user authorized `"开工"` + `"主基线只取最高功耗，不取175"`).

## Measured Results (RTX 4070 SUPER SM89)

- Pending GPU execution (`--v114-bench 0`).
