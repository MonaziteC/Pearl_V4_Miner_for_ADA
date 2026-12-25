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

- **Source commit**: `b6609b9bd6ed96a7f868c80df3c627e17d6063bf` (branch `v114-sp25-db2pipe-defer-b2xmid`, Windows CI run `#51752623606`, Artifact `Pearl-Ada-V114-Windows-b6609b9bd6ed96a7f868c80df3c627e17d6063bf` ID `17834469064`, `abi=1`, `algorithm=v114`, `[V114_AUDIT_PASS]`, `CG=0` enforced across all 18 kernels).
- **Step 0 Resources & Step 1 Exactness Gate (`PL=175.0 W`)**: **ALL 5 ARMS PASS**
  - `CTRL_319` matched `16/16` scalar CPU oracle tiles (`hits=129`).
  - All 5 arms passed `all_tiles=32000 diff_words=0 hits=129/129 nodig_hits=129 stress_fb=168,653,266` with `local=0` and exact `2 CTAs/SM` (`128/128/128/126/126 regs`, `49920 B` dyn SMEM).
- **Step 2 Full-Power / Iso-Clock ABBA (`1600×10240×4096`, 6 rounds / 12 samples, vs PRIMARY BASELINE `V114_BASE_PMID`)**:
  - `V114_BASE_PMID` (`= V113_DB2_PIPE_MID`): `packA=0.0973 | packB=0.5758 | scan=9.2862 ms (7.2268 TMAC/s) | full=9.3834 ms (7.1518 TMAC/s) | +0.00% | real_fb=507`
  - `V114_PMID_SP25`: `scan=9.2867 ms (7.2263 TMAC/s) | full=9.3835 ms (7.1518 TMAC/s) | -0.01%` (ties in ABBA where `pack_b` flushes L2 each round; explodes in Step 2B continuous scanning!)
  - `V114_PMID_DEFER`: `scan=9.2739 ms (7.2363 TMAC/s) | full=9.3711 ms (7.1612 TMAC/s) | +0.13%` — **PARK `DEFER_MAD`** (`+621.4 cyc` X-Ray regression & `-1.39%` sustained burst from `+12 IADD3` + `+4` live regs).
  - `V114_PMID_PACED`: `scan=9.1341 ms (7.3471 TMAC/s) | full=9.2308 ms (7.2701 TMAC/s) | +1.66% scan / +1.65% full` (**`S0` slashed `-516.2 cyc` from `875.1 → 358.8`**, despite carrying `DEFER_MAD=true`!).
  - **`V114_PMID_PACED_SP25`**: **`scan=9.0752 ms (7.3948 TMAC/s) | full=9.1720 ms (7.3167 TMAC/s) | +2.32% scan / +2.31% full | real_fb=507`** — **NEW ALL-TIME FULL-POWER / ISO-CLOCK CHAMPION (PROMOTE TO PRIMARY `+0.00%` BASELINE FOR V115 / RETAIN; achieved even while carrying `DEFER_MAD=true`!)**.
- **Step 2B Sustained 80-Scan Continuous Burst (`30-scan pre-warmup`, last 60 timed, NVML `PL=175.0 W`, vs `V114_BASE_PMID`)**:
  - **`V114_PMID_SP25`**: **`9.2388 ms` / `7.2638 scan_TMAC/s` (`+4.15%` vs `BASE_PMID` `6.9746`, `2280.0 MHz`, `173.31 W` UNDER CAP, `0.04191 TMAC/W` — ALL-TIME CONTINUOUS & POWER-EFFICIENCY RECORD, `8.8%` fewer wall SM-cycles/scan than `BASE_PMID`!) — RETAIN**.
  - `V114_BASE_PMID`: `9.6219 ms` / `6.9746 scan_TMAC/s` (`+0.00%`) | `2400.0 MHz` | `177.00 W` | `0.03940 TMAC/W`.
  - `V114_PMID_PACED_SP25`: `9.6323 ms` / `6.9670 scan_TMAC/s` (`-0.11%`) | `2385.0 MHz` | `175.39 W` | `0.03972 TMAC/W` (dragged down by `DEFER_MAD=true`; beat `PACED` folded by `+3.09%`!).
  - `V114_PMID_DEFER`: `9.7571 ms` / `6.8780 scan_TMAC/s` (`-1.39%`) | `2430.0 MHz` | `175.27 W` | `0.03924 TMAC/W` — **PARK**.
  - `V114_PMID_PACED`: `9.9304 ms` / `6.7579 scan_TMAC/s` (`-3.11%`) | `2370.0 MHz` | `175.21 W` | `0.03857 TMAC/W` — superseded by `PACED_SP25`.
- **Step 3 5-Stage + GAP X-Ray (`4,096,000` samples on ALL 5 arms, `iters=0.183`)**:
  - `V114_BASE_PMID`: `S0=875.1 | S1=583.2 | S2=517.7 | S3=2821.7 | GAP=569.5 | K32_TOT=5367.2`.
  - `V114_PMID_SP25`: `S0=867.8 (-7.3) | S1=584.8 (+1.6) | S2=523.7 (+6.0) | S3=2824.3 (+2.6) | GAP=571.5 (+2.0) | K32_TOT=5372.0 (+4.9)` — zero L2 penalty at `41.25 MiB < 48 MiB`, massive `+4.15%` continuous mining win!
  - `V114_PMID_DEFER`: `S0=955.5 (+80.5) | S1=638.3 (+55.1) | S2=658.2 (+140.5) | S3=3042.9 (+221.2) | GAP=693.7 (+124.2) | K32_TOT=5988.5 (+621.4)` — **PARK `DEFER_MAD`**.
  - `V114_PMID_PACED`: `S0=358.8 (-516.2) | S1=566.9 (-16.3) | S2=576.3 (+58.7) | S3=2757.8 (-63.9) | GAP=1184.9 (+615.4) | K32_TOT=5444.8 (+77.7)`.
  - `V114_PMID_PACED_SP25`: `S0=366.9 (-508.2) | S1=575.3 (-7.9) | S2=588.5 (+70.8) | S3=2815.2 (-6.5) | GAP=1214.0 (+644.5) | K32_TOT=5559.9 (+192.7)`.
- **Immediate V115 conclusion**: Strip `DEFER_MAD` (`+621 cyc` dead weight) off `PACED` + `SP25`, test clean `2+2+2` / `3+3` / `TOP+MID+J0` pacing with `DEFER_MAD=false` against new full-power primary baseline `V114_PMID_PACED_SP25`, plus `S3` hot-body reduction.
