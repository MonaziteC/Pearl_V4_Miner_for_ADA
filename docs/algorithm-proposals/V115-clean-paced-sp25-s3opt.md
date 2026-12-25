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

- **Source commit**: `4dc1bf865697401797564d7e654f821536467a91` (branch `v115-clean-paced-sp25-s3opt`, Windows CI run `#51754927428`, Artifact `Pearl-Ada-V115-Windows-4dc1bf865697401797564d7e654f821536467a91` ID `17836463845`, `abi=1`, `algorithm=v115`, `[V115_AUDIT_PASS]`, `CG=0` enforced across all 18 kernels).
- **Step 0 Resources & Step 1 Exactness Gate**: **ALL 5 ARMS PASS**
  - `CTRL_319` matched `16/16` scalar CPU oracle tiles (`hits=123`).
  - All 5 arms passed `all_tiles=32000 diff_words=0 hits=123/123 nodig_hits=123 stress_fb=168,653,221` with `local=0` and exact `2 CTAs/SM` (`124/120/124/122/121 regs`, `49920 B` dyn SMEM).
- **Step 2 Primary Full-Power Epoch-Resident ABBA (`1600×10240×4096`, `epoch_packB_ms=0.6165`, 6 rounds / 12 samples, vs `V115_BASE_PACED_SP25`)**:
  - `V115_BASE_PACED_SP25` (`= V114_PMID_PACED_SP25`): `packA=0.0592 | scan=9.0972 ms (7.3769 TMAC/s) | full=9.1555 ms (7.3299 TMAC/s) | +0.00% | real_fb=459`
  - **`V115_PACED_SP25_S3OPT`**: **`packA=0.0583 | scan=8.8627 ms (7.5720 TMAC/s) | full=8.9318 ms (7.5135 TMAC/s) | +2.65% scan / +2.51% full (+3.13% vs PACED_CLEAN_SP25!) | real_fb=459`** — **NEW ALL-TIME FULL-POWER CHAMPION (FIRST EVER > `7.50 full_TMAC/s` AND SUB-`8.90 ms`! PROMOTE TO V116 PRIMARY `+0.00%` BASELINE / RETAIN)**.
  - `V115_PACED3_CLEAN_SP25`: `scan=9.1284 ms (7.3516 TMAC/s) | -0.34%` (lowest `S0+GAP = 1430.2`, `-115.9 cyc` better `S0+GAP` than `S3OPT` — combine `PACED3 + S3OPT` in V116!).
  - `V115_PACED_CLEAN_SP25`: `scan=9.1402 ms (7.3422 TMAC/s) | -0.47%` (won Step 2B 175 W burst `+0.94%` at `7.2230 T` / `0.04146 TMAC/W`).
  - `V115_PACED_EARLY_SP25`: `scan=9.2959 ms (7.2192 TMAC/s) | -2.14%` — **PARK** (`TOP` `LDGSTS` adds `+61 cyc` `S0` contention).
- **Step 2B Sustained 80-Scan Continuous Burst (`30-scan pre-warmup`, last 60 timed, NVML `PL=175.0 W`, vs `V115_BASE_PACED_SP25`)**:
  - `V115_PACED_CLEAN_SP25`: `9.2911 ms` / `7.2230 scan_TMAC/s` (`+0.94%`) | `2400.0 MHz` | `174.20 W` | `0.04146 TMAC/W`.
  - `V115_BASE_PACED_SP25`: `9.3784 ms` / `7.1557 scan_TMAC/s` (`+0.00%`) | `2385.0 MHz` | `176.37 W` | `0.04057 TMAC/W`.
  - `V115_PACED_SP25_S3OPT`: `9.3930 ms` / `7.1445 scan_TMAC/s` (`-0.16%`) | `2295.0 MHz` | `174.90 W` | `0.04085 TMAC/W` — **uses `21.557M` wall SM-cycles/scan (`-3.62%` fewer SM cycles than `BASE`'s `22.367M`!)**.
  - `V115_PACED3_CLEAN_SP25`: `9.4354 ms` / `7.1124 scan_TMAC/s` (`-0.60%`) | `2445.0 MHz` | `174.89 W` | `0.04067 TMAC/W`.
  - `V115_PACED_EARLY_SP25`: `9.5205 ms` / `7.0489 scan_TMAC/s` (`-1.49%`) | `2580.0 MHz` | `175.12 W` | `0.04025 TMAC/W` — **PARK**.
- **Step 3 5-Stage + GAP X-Ray (`4,096,000` samples on ALL 5 arms, `iters=0.184`)**:
  - `V115_BASE_PACED_SP25`: `S0=985.8 | S1=664.4 | S2=609.0 | S3=2923.4 | GAP=719.0 | K32_TOT=5901.6`.
  - `V115_PACED_CLEAN_SP25`: `S0=915.0 (-70.8) | S1=588.7 (-75.8) | S2=494.1 (-114.8) | S3=2808.6 (-114.8) | GAP=594.4 (-124.6) | K32_TOT=5400.7 (-500.9)`.
  - `V115_PACED3_CLEAN_SP25`: `S0=875.8 (-110.0) | S1=588.4 (-76.1) | S2=491.6 (-117.4) | S3=2817.1 (-106.2) | GAP=554.4 (-164.6) | K32_TOT=5327.3 (-574.3)`.
  - `V115_PACED_EARLY_SP25`: `S0=975.8 (-10.0) | S1=584.3 (-80.2) | S2=498.2 (-110.8) | S3=2828.8 (-94.6) | GAP=611.4 (-107.6) | K32_TOT=5498.5 (-403.1)`.
  - **`V115_PACED_SP25_S3OPT`**: **`S0=939.3 (-46.5) | S1=595.3 (-69.2) | S2=490.6 (-118.4) | S3=2669.9 (-253.5 / -138.7 vs CLEAN!) | GAP=606.8 (-112.2) | K32_TOT=5301.8 (-599.8 ALL-TIME LOWEST CYCLES!)`**.
