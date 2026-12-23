# V100 — Native Ada E5M2 QMMA Anchor, Zero-HMMA Bitmask Anchor, Tagless (u,v) Replay, and 3-CTA Double Buffering

## Candidate identification
- **Candidate ID / version / branch**: `V100` (`pm_payload_algorithm_version() == 100`, ABI `1`), branch `v100-e5m2-zanchor` (based on `origin/develop`).
- **Arms included in one V100 package**:
  1. `V100_P1` (`E5M2-Tagless-DB`): 4× native SM89 `mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32` spacing-8 anchor + Tagless `(u,v)` bijection replay + L1-cached `S1` + 2-stage 32 KiB `cp.async` double buffering (3 CTAs/SM) + original `folded_tile` (isolates P1).
  2. `V100_P1_P3`: `V100_P1` + `Single-Pass-25R` L2 schedule + `Branchless-S1` predicated `a2_tri_pending_pair` (isolates P3 on top of P1).
  3. `V100_P1_WF_P3`: `V100_P1_P3` + `W-Free` register SWAR `W = U - V` (`7,168 B/side`, 28 KiB double buffer, -36.4% L2 traffic).
  4. `V100_P2_P3` (`ZAnchor-Tagless-DB` + P3): 0 HMMA / 0 QMMA, 100% pure-integer carry-dominated + 4-bitmask (`e15/e14/e13/e12`) exact anchor + Tagless `(u,v)` replay + 2-stage 32 KiB `cp.async` double buffering + P3.
  5. Preserved controls (unchanged device text): `CTRL_319` (`arm319`), `arm63` (`A3_RTZ_V82_REFERENCE`), `MODE4`, `MODE18`, `V41/42` (`ada_scan42_h<2,2>`), `F780` (SM120).

## Parent family IDs and closest historical kernels
- Families: `A10` (native Ada FP8 MMA), `A08` (R240 balanced Karatsuba), `A09` (exponent bitplanes & S1 peel), `E02/E04` (2-stage `cp.async` double buffering & L2 CTA ordering).
- Closest historical kernels:
  - `kernels/ada_scan32_kernel.inc` (`V79_ARM == 319`, `arm319` 709-instruction baseline; `V79_ARM == 63`, `arm63` V82 exact oracle)
  - `kernels/ada_v79_pairs.cuh` (`a2_tri`, `a2_tri_pending_pair`, `a2_s1_peel`, `a2_tri_end`)
  - `kernels/scan_fallback38.cu` (`tri_pack<1600/10240, true>`)
  - `kernels/ada_v73_anchor.cuh` (`v73_hmma` BF16 anchor)
  - `kernels/scan_native38.cu` (`ada_scan41_h` V41/42 native FP8+CRT3)
  - `origin/research` `38837a9` (`ada_scan32_s2z` S2Z2 832 single-slot split overlap)

## Duplicate classification and rationale
- **`V100_P1` (`E5M2-Tagless-DB`)**: `COMBINATION` + local `NEW_MECHANISM`.
  - Unlike V34–V43 / V51–V53 (which used E4M3 FP8 for signed dot approximation and suffered F13 precision / CRT overhead / high fallback), P1 uses native SM89 **E5M2** FP8 QMMA strictly for the **nonnegative exponent anchor** with asymmetric normal biases (A: `3,11,19,27`, B: `4,12,20,28`, spacing $2^8$, zero subnormals), halving anchor MMA count (8× BF16 HMMA → 4× E5M2 QMMA) and anchor `ldmatrix` count (10 → 5) while preserving `PRMT + SHR 3 + ADD 0x3b003b00` unpacking.
  - Introduces **Tagless `(u,v)` bijection replay**: for all non-tiny finite E4M3 pairs (99.992% of Pearl data), $64(240u_a+v_a)(240u_b+v_b)$ recovers the exact product directly from SMEM `V, U`, eliminating the 4,096 B/side 16-bit `tags` array. Only the 0.008% `tiny` elements read 1-byte raw FP8 via `__ldg`.
  - Shrinks SMEM per stage from 24,960 B to 16,384 B, enabling **true 2-stage 32 KiB `cp.async` double buffering at 3 CTAs/SM** (96 KiB ≤ 100 KiB SMEM) with 1 `__syncthreads()` per K32.
- **`V100_P1_WF_P3`**: `VARIANT` of `V100_P1_P3` adding register-side 5-op SWAR `W = U - V` (`7,168 B/side`, 28 KiB double buffer).
- **`V100_P2_P3` (`ZAnchor-Tagless-DB`)**: `COMBINATION / VARIANT` of A08 + A09 + E04. Eliminates all anchor MMAs (0 HMMA / 0 QMMA, -57.1% TC cycles) using 93.74% carry-dominance skip + 4-bitmask (`e15,e14,e13,e12`) top-exponent resolution + rare exact raw scan fallback.
- **P3 (`Single-Pass-25R + Branchless-S1`)**: `E02 / A09 VARIANT` (engineering/scheduling delta, isolated via `V100_P1` vs `V100_P1_P3`).

## Existing results and known failure reasons
- `319` (`arm319`, RTX 4070 SUPER): 6.447 / 6.527 TMAC/s in two recorded windows (`README.md`, `research/BASELINE.md`). Bottlenecked by 8× BF16 HMMA (256/448 TC cycles), single-buffered `cp.async.wait_group 0` + 2 barriers, 11,264 B/side L2 traffic, and 13+12 two-pass DRAM B reads (461 MB).
- `V41/42` FP8+CRT3: 1.2656 TMAC/s (1 FP8 + 3 INT8 CRT = 80 TC cycles vs R240's 48 TC cycles).
- `V51` CRT2: 0.2148 TMAC/s, 45.15% fallback.
- `V48 RAW_BYPASS`: 1.7210 vs 1.8609 (before S1-peel, 10× higher replay density and no global traffic saved).

## Exact delta
- **Input encoding**:
  - P1: `V(2048) + U(2048) + W(2048) + E5M2(2048)` = `8,192 B/side` panel + `S1(1024 B/side)` sidecar (`9,216 B/side` total, -18.2%).
  - P1-WF: `V(2048) + U(2048) + E5M2(2048)` = `6,144 B/side` panel + `S1(1024 B/side)` sidecar (`7,168 B/side` total, -36.4%).
  - P2: `V(2048) + U(2048) + W(2048) + ETop(1024)` = `7,168 B/side` panel + `S1(1024 B/side)` sidecar (`8,192 B/side` total, -27.3%).
- **MMA**:
  - P1 / P1-WF: 12× INT8 IMMA + 4× native SM89 `E5M2->FP32` QMMA (320 TC cycles vs 448).
  - P2: 12× INT8 IMMA + 0 anchor MMA (192 TC cycles vs 448).
- **Reconstruction / carry / rounding**: Unchanged R240 + `a2_tri_end` exact integer/RTZ path.
- **Fallback**:
  - P1 / P1-WF: exact `mx < 0x42804280` gate (0.000% on real Pearl data) falls back to exact raw-byte `pmax` scan; `tiny` replay bits (0.008%) load 1-byte raw FP8 via `__ldg`.
  - P2: Tier-2 fallback when neither carry nor `{e15,e14,e13,e12}` reaches `max(11+eB_max, eA_max+11)-14` (0.000% on real Pearl data).

## Quantified expected savings vs added cost
- Targeted bottlenecks: single-buffer `cp.async.wait_group 0` stalls (~400–600 cyc), BF16 HMMA (256 TC cyc), L2 traffic (11,264 B/side), two-pass DRAM B reads (461 MB).
- P1 saves -28.6% TC cycles, -18.2% L2 traffic, -59% DRAM B traffic, removes 1 `__syncthreads()` and hides L2 latency via 2-stage 32 KiB double buffering at 3 CTAs/SM; adds 16 gate ALU ops/warp-K32 + ~5 avg dynamic ALU ops for `(u,v)` replay.
- P2 saves -57.1% TC cycles and -27.3% L2 traffic, at the cost of ~120–160 ALU ops/warp-K32 for warp-active Tier-1 bitmask evaluation.

## Correctness proof and limitations
- Tagless `(u,v)` bijection and 5-op SWAR `W = U - V` exhaustively verified on all 64,516 finite E4M3 pairs (0 failures).
- E5M2 spacing-8 separation ($2^{8k} \le S \le 32\cdot 2^{8k} < 2^{8(k+1)}$) requires only $\ge 6$ mantissa bits and monotonic nonnegative accumulation; verified on 20,000 real + adversarial F13/K16-simulated trials (0 errors, 0.000% real fallback). Because PTX does not formally certify internal QMMA rounding, Step 1 executes an on-device SM89 hardware boundary probe before Step 2's 32,000-tile full digest/hit gate against independent `arm63` and `MODE4`.
- P2 is unconditionally bit-exact pure integer arithmetic.

## Test plan (all three steps built into V100)
1. **Step 1 (`--v100-bench` Phase 1)**: On-device RTX 4070 SUPER hardware probe of `mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32` across all extreme boundary combinations (`1..32` identical pairs, `1 high + 31 low`, `e=11+15`, `0x3c000000` / `0x4280` edge).
2. **Step 2 (`--v100-bench` Phase 2 & online admission)**: Full `1600×10240×4096` Pearl-distribution job comparing all 32,000 tile digests (256,000 words) and complete sorted hit sets of `V100_P1`, `V100_P1_P3`, `V100_P1_WF_P3`, `V100_P2_P3` against independent `arm63` and `CTRL_319`, plus resource/occupancy (`numRegs`, `sharedSizeBytes`, `localSizeBytes`, active blocks/SM) and fallback counts.
3. **Step 3 (`--v100-bench` Phase 3 & live `Pearl-Ada.exe`)**: Rotated warm ABBA same-clock benchmark reporting `pack_A_ms`, `pack_B_ms`, `scan_ms`, `full_ms`, `scan_TMAC/s`, `full_TMAC/s`, delta vs `CTRL_319`, plus online selectable live mining via `ADA_V100_ARM`.

## Stop criterion
- Any Step 1 hardware boundary error, any Step 2 digest/hit mismatch, or any spill/local memory > 0 rejects the failing arm immediately.
- Any arm not beating `CTRL_319` in same-run ABBA `full_ms` by ≥ +3% (or regressing live `[KC2]` throughput) is marked `PARK` with full logged measurements.

## Decision
- **`APPROVE_FOR_TEST`** (user explicitly authorized V100 combined build of P1, P2, P3 with matched Windows DLL + EXE for RTX 4070 SUPER evaluation).

## After execution (RTX 4070 SUPER SM89, commit `1cd4a61f`)
- **Step 1 (`[V100_STEP1_E5M2_HW]`)**: **PASS** — `cells=32768`, `fast_exact=28544`, `fb_pearl=0/16384`, `fb_boundary=1984`, `fb_uniform=2240/12288`, `errors=0`. All 5 exponent bands `d=5..9` matched `[120..125] .. [152..157]` (`ok=1`). SM89 native `E5M2` spacing-8 `QMMA` anchor theorem is hardware-verified.
- **Step 2 (`[V100_STEP2_GATE]`)**: **PASS** — All 4 V100 arms matched `CTRL_319` + 16 scalar CPU oracle tiles on `32,000` tiles (`256,000` digest words, `diff_words=0`, `hits=125/125`, `nodig_hits=125`). All kernels verified `regs=80`, `local=0`, `max_blocks_per_sm=3`.
- **Step 3 (`[V100_STEP3_ABBA]`, 6 rounds / 12 samples per arm, `1600x10240x4096` Pearl-dist warm same-clock)**:
  | ARM | packA_ms | packB_ms | scan_ms | full_ms | scan_TMAC | full_TMAC | vs_319 | real_fb |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `CTRL_319` | 0.0968 | 0.5740 | 9.0936 | 9.1924 | 7.3798 | 7.3004 | +0.00% | 0 |
  | `V100_P1` | 0.0829 | 0.4849 | 10.5907 | 10.6742 | 6.3366 | 6.2870 | -13.88% | 4 |
  | `V100_P1_P3` | 0.0819 | 0.4817 | 10.8580 | 10.9420 | 6.1806 | 6.1332 | -15.99% | 4 |
  | `V100_P1_WF_P3` | 0.0676 | 0.3962 | 11.6352 | 11.7038 | 5.7677 | 5.7339 | -21.46% | 4 |
  | `V100_P2_P3` | 0.0742 | 0.4511 | 21.0811 | 21.1574 | 3.1834 | 3.1719 | -56.55% | 0 |
- **Decision**: **`PARK`** for all 4 V100 standalone-rewrite scan arms (failed ≥ +3% stop criterion). Retain `E5M2 QMMA` hardware theorem (`real_fb=4/524.3M` = `7.6e-9`) and faster packers (`-15%..-30%`).
- **Root-cause diagnosis**:
  1. `V100_P1_WF_P3` (-6.5% vs `V100_P1_P3` despite -25% SMEM/LDGSTS) proves the K32 loop is **ALU/issue/L1-latency bound, NOT DRAM/SMEM-bandwidth bound**.
  2. `V100_P1` lost `+1.50 ms` vs `CTRL_319` because its rewrite discarded 4 core `CTRL_319` strengths: (a) moved `s1` (`xplanes`) out of SMEM to global `__ldg` (16 `LDG.128`/warp/K32) while 100 KiB SMEM carveout shrank L1 to 28 KiB and `cp.async.ca` evicted `s1` every K32; (b) unpaired `j=0..3` doubled A-side `LDSM` (32 vs 20 `LDSM`); (c) Tagless `4×LDS.S8 + 240*u+v` replay + 64-bit pointer IMADs + 8 `VOTE.ANY` fallback checks inflated static SASS to 3,536 vs 2,096; (d) double buffering paid L1 starvation for memory latency that was not the bottleneck.
  3. `V100_P1_P3` lost `+0.267 ms` vs `V100_P1` due to `Branchless-S1` extra `selp/or/VOTE.ANY` instructions (and/or `single_pass_tile`).
  4. `V100_P2_P3` (`21.08 ms`, -56.6%) hit the warp-level probability trap: `P(|P|<2^10) = 6.26%` per cell becomes `1 - (1 - 0.0626)^64 = 98.4%` per 32-lane warp (64 cells), causing 98.4% of warps to execute the slow bitmask cascade every `(j,q)`.
  5. **Actionable next step**: Graft `4× E5M2 QMMA` directly onto `CTRL_319`'s verbatim 709-instruction body (keeping `xplanes` in SMEM, paired `j=0,2`, `2×LDS.U16` fast tag replay, 0 global `LDG`, `pc319/pd319`) to isolate pure `-192 TC cyc` / `-4 LDSM` gain without non-TC regressions.

