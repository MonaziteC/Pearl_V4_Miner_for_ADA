# V115 Proposal: Clean Paced `cp.async.ca` (`2+2+2` / `3+3` / `Early 2+2+2`, `DEFER_MAD=false`) + `SP25` + `S3OPT`

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal (full-power max throughput)**: Harvest the untapped winning quadrant proved by V114 — stripping `DEFER_MAD` (`+621.4 cyc` X-Ray / `-1.39%` sustained burst dead weight) off `PACED` (`-516.2 cyc` `S0`!) + `SP25` (`+4.15%` continuous / `0.04191 TMAC/W`, `41.25 < 48 MiB` L2), testing optimal `cp.async.ca` pacing schedules (`2+2+2`, `3+3`, `Early 2+2+2`), and trimming `S3`'s `52.6%` (`222 LOP3 + 68 SEL + 54 IMAD.MOV`) instruction overhead.
- **Baseline promotion policy**:
  - **`V115_BASE_PACED_SP25` (`= verbatim V114_PMID_PACED_SP25`, verified V114 full-power champion `9.0752 ms` / `7.3948 scan_TMAC/s`, `+2.32%` over V113 `DB2_PIPE_MID`)** is promoted to the new primary `+0.00%` baseline across Step 2 ABBA (primary full-power ranking), Step 2B continuous burst, Step 3 X-Ray, and default live mining arm.
  - Step 2 ABBA hoists `pack_b` outside the per-sample loop (matching real epoch mining where `B` is packed once and reused across thousands of scans, while still timing `packB_ms` separately), accurately measuring `SP25` L2 residency alongside `packA_ms + scan_ms`.
  - `DEFER_MAD` is permanently retired (`PARK`, retained solely inside the verbatim `V115_BASE_PACED_SP25` control).
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V115` (`V115_BASE_PACED_SP25` primary full-power baseline + `V115_PACED_CLEAN_SP25` + `V115_PACED3_CLEAN_SP25` + `V115_PACED_EARLY_SP25` + `V115_PACED_SP25_S3OPT`, plus `CTRL_319` oracle).
- **Parent family IDs & closest historical kernels**:
  - `A09/A10/E01/E02/E04`: `v114_scan_db2cta` (`kernels/ada_v114_kernels.cuh:397`, `b6609b9b`) and `v100::single_pass_tile` (`kernels/ada_v100_kernels.cuh:56-60`).
- **Classification & exact delta**:
  1. **`V115_PACED_CLEAN_SP25`** (`VARIANT` on `V114_PMID_PACED_SP25`, `2 CTAs/SM`, `49,920 B` dyn SMEM, `<=128 regs`, `CG=0`):
     - Strips `DEFER_MAD` (`DEFER_MAD=false`, removing `+621 cyc` X-Ray / `+12 IADD3` / `+4` live reg pressure) while keeping `SP25` + `2+2+2` `cp.async.ca` (`S1 / j=0 / j=1`), and hoists `next_base = panel_base + (s+1)*STRIDE` once to eliminate V114 `PACED`'s redundant `+2 IMAD.WIDE`.
  2. **`V115_PACED3_CLEAN_SP25`** (`VARIANT`, `2 CTAs/SM`, `49,920 B`, `CG=0`):
     - Clean **`3 + 3`** pacing (`3× LDGSTS` after `S1`, `3× LDGSTS + commit` after `j=0`, `DEFER_MAD=false`): 50% longer DRAM hide window (`j=1 + j=2 + j=3 ≈ 2,600 cyc` vs `~1,800 cyc`) with only 2 injection sites and minimal branch/address overhead.
  3. **`V115_PACED_EARLY_SP25`** (`VARIANT`, `2 CTAs/SM`, `49,920 B`, `CG=0`):
     - Clean **early-shifted `2 + 2 + 2`** pacing (`2× LDGSTS` at loop `TOP`, `2×` after `S1`, `2× + commit` after `j=0`, `DEFER_MAD=false`): initiates DRAM prefetch ~580 cycles earlier at only 1/3rd `TOP` LSU burst pressure while finishing all 6 `LDGSTS` by `j=0`.
  4. **`V115_PACED_SP25_S3OPT`** (`VARIANT` on `V115_PACED_CLEAN_SP25`, `2 CTAs/SM`, `49,920 B`, `CG=0`):
     - Directly targets `S3`'s `52.6%` (`2,821 cyc`, `222 LOP3 + 68 SEL + 54 IMAD.MOV`) hot body: (a) drops unnecessary `volatile` on pure arithmetic PTX (`bmsk.wrap`, `cvt.rzi`, `mad.lo`) so `ptxas` eliminates redundant `IMAD.MOV` copies and freely schedules across `128 regs`; (b) fuses branchless `s1_peel` (`setp.ne` + predicated `add` in one asm block) and reuses precomputed `s_xor = sa ^ sb` across both `s1_peel` and `replay_pack8_smem` (saving `16×` XORs/K32).
- **Quantified expected gain vs cost**:
  - `V115_PACED_CLEAN_SP25` / `PACED3` / `EARLY`: expected **`+1.5% ~ +3.0%`** full-power over `V115_BASE_PACED_SP25` (`+4.0% ~ +5.5%` cumulative over V113 `DB2_PIPE_MID`) and **`+4.0% ~ +6.0%`** continuous burst (`7.40–7.60 T` @ 175 W, `7.65–7.90 T` @ 245 W).
  - `V115_PACED_SP25_S3OPT`: targets `-80..180 cyc` inside `S3` (additional `+1.5% ~ +3.0%`), zero extra registers, zero arithmetic delta.
- **Correctness & falsification gates**:
  - Zero arithmetic delta (`0` diff across all `32,000` tiles vs `CTRL_319` + `16/16` CPU scalar oracle).
  - Static SM89 SASS audit enforces `CG=0`, `0` spill, `0 LDL/STL`, `0 SGXT`, `PRMT <= 16`, `L0 < 16 KiB`, `regs <= 128`, exact `2 CTAs/SM` across ALL 18 kernels.
  - Stop criterion: park any arm that fails to beat `V115_BASE_PACED_SP25` at full power.
- **Decision**: `APPROVE_FOR_TEST` (user authorized `"开工"`).

## Measured Results (RTX 4070 SUPER SM89)

- Pending GPU execution (`--v115-bench 0`).
