# V104 Proposal: 3-CTA Energy-Cut `E5M2+RAW8` Single-Site Pre-Loop Fallback (L0 I-Cache Resident) + `33,280 B` Partial Double-Buffered `tags/aux` (`S1/S0` Overlap)

## Candidate identification
- **Candidate ID / version / branch**: `V104` (`pm_payload_algorithm_version() == 104`, ABI `1`), branch `v104-pdb3cta-e5m2-singlefb`.
- **Target**: Beat both `CTRL_319` and `V103_AHEAD3CTA` (`+3.70%` ABBA / `7.04T` live @ 245 W, `6.5T` @ 175 W) under **both 245 W unthrottled (peak throughput)** and **175 W power wall (`Joules/K32`)**, strictly preserving `3 CTAs/SM`, `≤80 regs`, `SPILL=0`, `LDL/STL=0`, `<16 KiB` L0 I-Cache K32 loop, and verbatim `tri_end_ctrl`.
- **Arms included in one V104 package**:
  1. **`V104_AHEAD3CTA` (Retained Control)**: Verbatim `V103_AHEAD3CTA` (`24,960 B`, `3 CTAs/SM`, `80 regs`, `8 HMMA`, `25 LDSM`, `0` fallback).
  2. **`V104_E5M2_SFB` (Primary 175 W + 245 W Energy-Cut Arm, `24,960 B`, `3 CTAs/SM`)**:
     - Zero-bloat `11,264 B/side` `E5M2+RAW8` (`4× E5M2 QMMA`, `20 LDSM`, `-4 HMMA` & `-5 LDSM` dynamic energy per K32).
     - **Single-site pre-loop fallback**: computes all `4× E5M2 QMMA` anchors (`tops[4][2]`), reduces via `7× HMNMX2(min)` + **`1× VOTE.ANY`** ONCE per K32, and on the `~10^-9` cold path runs a single rolled fallback loop patching `tops_half = 0x2800 + (d_raw << 10)` (`d_raw ∈ {0..5}`). Eliminates all 8× inlined fallback copies (`-490` static insts, `-32 BRA`, `-16 LDS`, `-7 VOTE`), bringing the K32 loop back under SM89's `16 KiB` (`1,024`-inst) L0 I-Cache.
     - Uses freed `aq[4]` registers to hoist `ap0` (`q=0` A-row `ExpPlanes`) + `ta0` + `tb0/tb1` where register budget permits (`≤80 regs`, `0` spill).
  3. **`V104_PDB3CTA` (3-CTA `33,280 B` `tags[2]` Partial Double Buffer + `S1/S0` Overlap, `0` fallback)**:
     - Uses the `9,173 B` unused SMEM per CTA at 3 CTAs/SM to double-buffer `tags[2]` (`16,640 B`) alongside `enc` (`16,640 B`) → `33,280 B/CTA` (`3 × 33,280 = 99,840 B ≤ 102,400 B`, static `__shared__`, `3 CTAs/SM`).
     - Prefetches `s+1`'s `tags` (`2 LDGSTS`, 36.4% traffic) during `s`; at top of `s+1`, issues remaining `4 LDGSTS` (`enc`) and overlaps strip-0 (`pack_anchor_tops(0)`) BF16 `HMMA` on already-resident `tags[cur]` BEFORE `wait_group 0; __syncthreads()`.
  4. **`V104_E5M2_PDB3CTA` (Combined 175 W Energy Cut + 245 W `S0/S1` Overlap, `33,280 B`, `3 CTAs/SM`)**:
     - Double-buffers `aux[2]` (`E5M2+RAW8`, `16,640 B`) + single-buffered `enc` (`16,640 B`) = `33,280 B`.
     - While `4 LDGSTS` fetch `s+1`'s `enc`, executes **ALL `4× E5M2 QMMA` + `7× HMNMX2(min)` + `1× VOTE.ANY`** 100% overlapped on already-resident `aux[cur]` BEFORE `wait_group 0; __syncthreads()`!
  5. **`V104_XRAY`**: 5-stage `clock()` diagnostic (`S0_Stage`, `S1_Anchor`, `S2_IMMA`, `S3_a2_tri`, `K32_TOT`, `iters`) across all 4 arms.
  6. Preserved controls (unchanged): `CTRL_319`, `arm63`, `MODE4/18`, `V41/42`, `F780`.

## Parent family IDs and closest historical kernels
- Families: `A08`, `A09`, `A10`, `E02/E04`.
- Closest kernels: `V103_AHEAD3CTA`, `V103_E5M2_RAW8` (`96888fb9`, `kernels/ada_v103_kernels.cuh`), `CTRL_319` (`kernels/ada_scan32_kernel.inc`, `kernels/ada_v79_pairs.cuh`).

## Duplicate classification and why
- `V104_AHEAD3CTA`: `CONTROL_ONLY` (verbatim `V103_AHEAD3CTA` retained control).
- `V104_E5M2_SFB`: `VARIANT` of `V103_E5M2_RAW8` (A10+A09). Directly addresses V103's measured `S3 +638.3 cyc` regression caused by 8× inlined cold fallback blowing K32 loop size from `772` (`12.35 KiB`) to `1,320` insts (`21.12 KiB > 16 KiB` L0 I-Cache) by replacing 8× per-pair fallback with a single pre-loop `min_cut` + `1× VOTE.ANY` + `d_raw ∈ {0..5}` `tops_half` patch.
- `V104_PDB3CTA` & `V104_E5M2_PDB3CTA`: `COMBINATION` / `VARIANT` (E04+A10). Directly addresses `V103_DB2CTA`'s 2-CTA occupancy loss by double-buffering ONLY the `8,320 B` `tags`/`aux` slab (`33,280 B × 3 = 99,840 B ≤ 102,400 B`, staying at `3 CTAs/SM`) so `S1_Anchor` executes concurrently with `S0_Stage`'s `4 LDGSTS`.

## Existing results and known failure reasons
- `V103_AHEAD3CTA` (`96888fb9`): `+3.70%` ABBA (`9.3988 ms` / `7.1402 full TMAC/s`), live `7.04T` vs `6.92T` (`+1.73%`) @ 245 W, `6.5T` vs `6.5T` (`~0%`) @ 175 W power cap (identical dynamic energy/K32).
- `V103_DB2CTA` (`96888fb9`): `+0.59%` vs `CTRL_319` (`3087` vs `2801 SM-cyc/CTA`, proved `3 CTAs/SM` must be preserved).
- `V103_E5M2_RAW8` (`96888fb9`): `-4.49%` vs `CTRL_319`; X-ray proved `S0=+9.5 cyc` & `S1=-327.8 cyc (-33.4%)`, undone solely by `S3=+638.3 cyc` from 8× inlined cold fallback (`1,320` loop insts > `16 KiB` L0 I-Cache).

## Exact delta
- **Input encoding / layout**: `V104_AHEAD3CTA` & `V104_PDB3CTA` use verbatim `11,264 B/side` `tri_pack`; `V104_E5M2_SFB` & `V104_E5M2_PDB3CTA` use V103's `11,264 B/side` `E5M2+RAW8` packer (`v104_pack`).
- **SMEM & staging**: `24,960 B` (`AHEAD3CTA`, `E5M2_SFB`) vs `33,280 B` (`PDB3CTA`, `E5M2_PDB3CTA`, `enc[4][130][32] + aux[2][130][32]`), all `3 CTAs/SM`, `0` dynamic SMEM.
- **Fallback**: `0` fallback (`AHEAD3CTA`, `PDB3CTA`); single pre-loop `min_cut < 0x4280` `1× VOTE.ANY` patching `tops_half = 0x2800 + (d_raw << 10)` (`E5M2_SFB`, `E5M2_PDB3CTA`), `0` fallback code inside `a2_tri`.

## Quantified expected savings vs added cost
- `V104_E5M2_SFB`: saves `-327.8 cyc` `S1_Anchor` (`-4 HMMA`, `-5 LDSM` dynamic energy) + removes `+490` cold fallback insts (`L0 I-Cache` hit restored); expected **`+2%..+5%` over `V103_AHEAD3CTA`** (`+6%..+9%` over `CTRL_319`) at 245 W AND **positive `TMAC/s/W` gain at 175 W**.
- `V104_PDB3CTA`: overlaps strip-0 `HMMA` with `4 LDGSTS` (`S0_Stage -200..-400 cyc`), expected **`+1.5%..+4%` over `V103_AHEAD3CTA`** at 245 W.
- `V104_E5M2_PDB3CTA`: overlaps ALL `4× E5M2 QMMA` (`~650 cyc`) with `4 LDGSTS` while cutting `-4 HMMA / -5 LDSM` energy, expected **`+5%..+10%` over `V103_AHEAD3CTA`** (`+9%..+14%` over `CTRL_319`) at 245 W AND real 175 W power-wall gain.

## Correctness proof and verification
- Exhaustive Python verification over all `64,516` finite E4M3 pairs × all `|P|` exponents proving `tops_half = 0x2800 + (d_raw << 10)` yields bit-exact `e = max(exp(|P|), 128 + d_raw)` for every `d_raw ∈ {0..5}`.
- Exact `PDB3CTA` synchronization proof (zero WAR/RAW hazard on `aux[2]` and `enc`).
- On-device RTX 4070 SUPER `--v104-bench 0`: Step 1 32,000-tile production+adversarial exactness gate against 16 scalar CPU oracle tiles + `CTRL_319`, Step 2 6-round warm ABBA (recommended to run at both 245 W and 175 W power cap), Step 3 5-stage X-Ray.

## Stop criterion
- Any digest/hit mismatch, `local > 0`, `LDL/STL > 0`, `occ < 3`, or hot K32 loop exceeding `1,024` instructions (`16 KiB`) rejects the arm.
- Any arm not beating `V103_AHEAD3CTA` (at 245 W or 175 W) is marked `PARK` with full logged measurements.

## Decision
- **`APPROVE_FOR_TEST`** (authorized by user: "开发104").

## After execution
- **Source commit / CI / Artifact**: `910998c110bfdda4fba02ef9f6df9d9c2c6b6e06` (after compacting PDB SMEM from `33,280 B` to `31,104 B` via `W_xor (4,096 B) + S1_lin (2,048 B)` to account for SM89's `+1,024 B` `reservedSharedMemPerBlock`, achieving `32,128 × 3 = 96,384 B ≤ 102,400 B` → `3 CTAs/SM`), Windows CI Run `51507315501` (`v104-payload`, `v104-host`, `v104-package` all green), artifact `Pearl-Ada-V104-Windows-910998c110bfdda4fba02ef9f6df9d9c2c6b6e06` (`abi=1 algorithm=104`, `host=V104`, `sm_89` only, `0` spill across all 4 production arms).
- **Hardware**: NVIDIA GeForce RTX 4070 SUPER (`sm=89`, `56 SMs`, `48.00 MB L2`, `102,400 B SMEM/SM`).
- **Step 0 Resource & Occupancy Gate (PASS)**:
  - `CTRL_319`: `80 regs | 24,960 B | local=0 | 3 CTAs/SM`
  - `V104_AHEAD3CTA`: `80 regs | 24,960 B | local=0 | 3 CTAs/SM`
  - `V104_E5M2_SFB`: `80 regs | 24,960 B | local=0 | 3 CTAs/SM`
  - `V104_PDB3CTA`: `80 regs | 31,104 B | local=0 | 3 CTAs/SM`
  - `V104_E5M2_PDB3CTA`: `80 regs | 31,104 B | local=0 | 3 CTAs/SM`
- **Step 1 32,000-Tile Production + Adversarial Exactness Gate (PASS)**:
  - `CTRL_319`: matched `16/16` scalar CPU oracle tiles (`hits=115`) PASS.
  - All 4 arms: `all_tiles=32000 diff_words=0 hits=115/115 nodig_hits=115 PASS` (`V104_E5M2_SFB` & `V104_E5M2_PDB3CTA` `stress_fb=21,056,479`).
- **Step 2 6-Round Warm ABBA (`1600×10240×4096`, `12` samples/arm)**:
  - `CTRL_319`:          `packA=0.0973 | packB=0.5683 | scan=9.8729 ms | full=9.9717 ms | scan=6.7973 | full=6.7299 TMAC/s | +0.00% | real_fb=0`
  - **`V104_AHEAD3CTA`**: **`packA=0.0963 | packB=0.5676 | scan=9.6415 ms | full=9.7398 ms | scan=6.9604 | full=6.8902 TMAC/s | +2.40% scan / +2.38% full | real_fb=0`**
  - `V104_PDB3CTA`:      `packA=0.0973 | packB=0.5693 | scan=9.7741 ms | full=9.8729 ms | scan=6.8660 | full=6.7973 TMAC/s | +1.01% scan / +1.00% full | real_fb=0`
  - `V104_E5M2_PDB3CTA`: `packA=0.0968 | packB=0.5668 | scan=9.9451 ms | full=10.0434 ms | scan=6.7479 | full=6.6819 TMAC/s | -0.73% scan / -0.71% full | real_fb=513`
  - `V104_E5M2_SFB`:     `packA=0.0973 | packB=0.5668 | scan=9.9630 ms | full=10.0613 ms | scan=6.7358 | full=6.6700 TMAC/s | -0.90% scan / -0.89% full | real_fb=513`
- **Step 3 5-Stage X-Ray (`4,096,000` warp-K32 samples, `iters=0.185`)**:
  - `V104_AHEAD3CTA`:    `S0=1425.2 | S1=1012.0 | S2= 878.8 | S3=3768.3 | K32_TOT=8697.5`
  - `V104_E5M2_SFB`:     `S0=1459.4 | S1= 644.1 | S2= 878.5 | S3=3956.4 | K32_TOT=8462.5` (**`-235.0 cyc / -2.70%` vs `AHEAD3CTA`**; `S1=-367.9`, `S3=+188.2`, down from V103's `+638.3`!)
  - `V104_PDB3CTA`:      `S0=2238.3 | S1= 930.6 | S2= 901.3 | S3=3842.6 | K32_TOT=8868.1` (`+170.6 cyc`)
  - `V104_E5M2_PDB3CTA`: `S0=2235.8 | S1= 657.3 | S2=1023.7 | S3=4735.0 | K32_TOT=9313.4` (`+615.9 cyc`)
- **Key Physics Discovery**:
  1. Single-site pre-loop fallback (`<16 KiB` L0 I-Cache) **succeeded in cycles**: `V104_E5M2_SFB` cut `S3` overhead by `-450.1 cyc` vs V103 and achieved **`K32_TOT = 8,462.5 cyc` (`-235.0 cyc / -2.70%` fewer cycles than `V104_AHEAD3CTA`)**!
  2. Yet in wall-clock ABBA, `V104_E5M2_SFB` was `+3.33%` slower (`9.9630 ms` vs `9.6415 ms`, effective `849.4 cyc/ms` vs `902.1 cyc/ms`, a `-5.85%` clock/throughput gap), pointing to either SM89 `QMMA` FP8 power/clock throttling under TDP or `real_fb=513` (128× V103's `4`, because `tops < 0x3c00` was tested before `max(|P|, cut)`) / non-xray vs xray scheduling divergence.
  3. Partial DB `31,104 B` at 3 CTAs/SM (`V104_PDB3CTA`) beat `CTRL_319` (`+1.00%`) but lost `-1.35%` to `V104_AHEAD3CTA` (`31,104×3 = 96.4 KiB` SMEM leaves less L1 cache + extra `DEPBAR` + `pe` unpacking).
- **Decision**:
  - **`RETAIN`** `V104_AHEAD3CTA` (`+2.38%` / `+3.70%` vs `CTRL_319`, `0` fb, `3 CTAs/SM`) as current best production arm.
  - **`PARK`** `V104_PDB3CTA` and `V104_E5M2_PDB3CTA` (close SMEM double-buffering branch on SM89).
  - **`PARK`** `V104_E5M2_SFB` as-is (retain the proven `-235 cyc` cycle-reduction result for controlled power/clock + `S3` investigation).

