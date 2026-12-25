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

- **Source commit**: `f005976514428a8ff3be7ed98a6ee3454fd9180e` (branch `v113-ca-pipe-stag-i32opt`, Windows CI run `#51743261241`, Artifact `Pearl-Ada-V113-Windows-f005976514428a8ff3be7ed98a6ee3454fd9180e` ID `17832327175`, `abi=1`, `algorithm=v113`, `[V113_AUDIT_PASS]`, `CG=0` enforced across all 18 kernels).
- **Step 0 Resources & Step 1 Exactness Gate (`PL=175.0 W`)**: **ALL 5 ARMS PASS**
  - `CTRL_319` matched `16/16` scalar CPU oracle tiles (`hits=142`).
  - All 5 arms passed `all_tiles=32000 diff_words=0 hits=142/142 nodig_hits=142 stress_fb=168,653,299` with `local=0` and exact occupancy (`2/2/2/2/3 CTAs/SM`, `128/128/128/128/80 regs`, `49920/49920/49920/49920/24960 B` SMEM).
- **Step 2 Iso-Clock ABBA (`1600×10240×4096`, 6 rounds / 12 samples, vs `V113_BASE_DB2`)**:
  - `V113_BASE_DB2`: `packA=0.0963 ms | packB=0.5688 ms | scan=9.5601 ms (7.0197 TMAC/s) | full=9.6568 ms (6.9494 TMAC/s) | +0.00% | real_fb=539`
  - **`V113_DB2_PIPE_MID`**: **`scan=8.9994 ms (7.4570 TMAC/s) | full=9.0972 ms (7.3769 TMAC/s) | +6.23% scan / +6.15% full | real_fb=539`** — **NEW ALL-TIME 245 W / ISO-CLOCK CHAMPION (SUB-9.00 ms FIRST EVER, BEATS 3-CTA `I32_OPT_CA` `7.2508` BY `+2.84%`! RETAIN)**.
  - `V113_I32_OPT_CA`: `scan=9.2554 ms (7.2508 TMAC/s) | full=9.3522 ms (7.1757 TMAC/s) | +3.29%` (superseded by 2-CTA `V113_DB2_PIPE_MID` on BOTH iso-clock and 175 W!).
  - `V113_DB2_PIPE_TOP`: `scan=9.3926 ms (7.1448 TMAC/s) | full=9.4889 ms (7.0724 TMAC/s) | +1.78%`.
  - `V113_B2X_STAG_CA`: `scan=9.9185 ms (6.7660 TMAC/s) | full=10.0158 ms (6.7003 TMAC/s) | -3.61%`.
- **Step 2B Steady-State 80-Scan Burst @ `PL=175.0 W` (30-scan pre-warmup, last 60 timed, NVML, vs `V113_BASE_DB2`)**:
  - **`V113_DB2_PIPE_TOP`**: **`9.6014 ms` / `6.9895 scan_TMAC/s` (`+2.84%` vs `BASE_DB2` `6.7963`) | `2325.0 MHz` | `173.72 W` | `0.04023 TMAC/W` (`FIRST EVER > 0.0400 TMAC/W` warm steady-state!) — NEW ALL-TIME 175 W CHAMPION (PROMOTE TO PRIMARY BASELINE FOR V114 / RETAIN)**.
  - **`V113_B2X_STAG_CA`**: **`9.6030 ms` / `6.9883 scan_TMAC/s` (`+2.83%` vs `BASE_DB2`) | `2385.0 MHz` | `175.32 W` | `0.03986 TMAC/W` — TIED 175 W CO-CHAMPION (RETAIN)** despite `-3.61%` ABBA (`+6.44%` 175 W power-efficiency swing from single-pass `B` GDDR6X `220 MiB` vs `folded_tile`'s `440 MiB` + `-48%` `B` SMEM `cp.async`!).
  - `V113_DB2_PIPE_MID`: `9.7159 ms` / `6.9071 scan_TMAC/s` (`+1.63%`) | `2385.0 MHz` | `175.23 W` | `0.03942 TMAC/W` — **RETAIN (ALL-TIME 245 W / ISO-CLOCK CHAMPION `7.4570 TMAC/s`)**.
  - `V113_BASE_DB2`: `9.8743 ms` / `6.7963 scan_TMAC/s` (`+0.00%`) | `2535.0 MHz` | `176.65 W` | `0.03847 TMAC/W` — superseded by all 3 new 2-CTA pure-`ca` arms!
  - `V113_I32_OPT_CA`: `9.9781 ms` / `6.7256 scan_TMAC/s` (`-1.04%`) | `2295.0 MHz` | `175.10 W` | `0.03841 TMAC/W` — **PARK** (beaten by 2-CTA `DB2_PIPE_MID` on both iso-clock `+2.84%` and 175 W `+2.70%`).
- **Step 3 5-Stage + GAP X-Ray (`4,096,000` samples on ALL 5 arms, `iters=0.181`)**:
  - `V113_BASE_DB2`: `S0=987.7 | S1=610.8 | S2=562.7 | S3=2866.2 | GAP=603.2 | K32_TOT=5630.6`.
  - `V113_DB2_PIPE_TOP`: `S0=1005.3 (+17.6) | S1=603.9 (-6.9) | S2=519.2 (-43.6) | S3=2773.0 (-93.2) | GAP=607.6 (+4.5) | K32_TOT=5509.1 (-121.5 cyc = -2.16%)`.
  - **`V113_DB2_PIPE_MID`**: **`S0=868.2 (-119.4) | S1=586.5 (-24.3) | S2=519.0 (-43.7) | S3=2828.0 (-38.2) | GAP=565.8 (-37.3) | K32_TOT=5367.6 (-263.0 cyc = -4.67% ALL-TIME LOWEST CYCLES!)`**.
  - `V113_B2X_STAG_CA`: `S0=1077.3 (+89.7) | S1=559.5 (-51.3) | S2=521.1 (-41.7) | S3=3184.3 (+318.0) | GAP=993.9 (+390.7) | K32_TOT=6336.0 (+705.4)` — proved huge GDDR6X power headroom (`folded_tile` reads `B` twice = `440 MiB` vs `13×1`/`25×1` single-pass `220 MiB`).
  - `V113_I32_OPT_CA`: `S0=1523.2 | S1=786.3 | S2=625.3 | S3=3799.6 | GAP=1293.0 | K32_TOT=8027.3` (restoring `ca` slashed `S0` from `3234 → 1523 cyc`, confirming V112 root cause 100%).

