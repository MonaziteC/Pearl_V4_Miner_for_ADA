# V101 Proposal: Surgical E5M2 QMMA Graft onto CTRL_319 + Isolated Single-Pass-25R + Stage Cycle X-Ray

## Classification
- **Type**: `VARIANT` (surgical arithmetic substitution on `CTRL_319` using hardware-verified V100 SM89 `E5M2 QMMA` spacing-8 anchor) + `CONTROL_ONLY` diagnostic (`V101_C` cycle breakdown).
- **Parents / Closest historical attempts**:
  - `CTRL_319` (`ada_scan32_kernel.inc`, `V79_ARM==319`): 709-instruction K32 body, 80 regs, 24,960 B SMEM, 3 CTAs/SM, 8× BF16 `HMMA` (256 TC cyc) + 12× INT8 `IMMA` (192 TC cyc), SMEM `tags` + `xplanes`, 0 global `LDG`, measured `9.0936 ms` scan / `9.1924 ms` full (`7.3798 / 7.3004 TMAC/s`) in V100 Step 3 ABBA on RTX 4070 SUPER.
  - `V100` (`V100_P1`, `V100_P1_P3`, `V100_P1_WF_P3`, `V100_P2_P3`, commit `1cd4a61f`): hardware-proved the SM89 `E5M2 QMMA` spacing-8 separation theorem (`0` errors on 32,768 probe cells, `0` diff on 32,000 tiles, `real_fb = 4 / 524,288,000 = 7.6e-9`), but regressed `-13.88%` to `-56.55%` because its standalone rewrite discarded `CTRL_319`'s SMEM `xplanes`, `aq[4]` A-fragment reuse, `2×LDS.U16` fast tag replay, and 709-instruction footprint.
  - `319 PackedTopsAhead` (`ADA_A1_PACKED_TOPS_AHEAD`): one-strip lookahead packing `prmt(0x7f3b)` anchor tops into 2 registers.

## Exact delta over `CTRL_319` and why V100's failure mechanisms are eliminated
1. **Zero rewrite of `CTRL_319`'s hot body**: Preserves `CTRL_319`'s exact `aq[0..2]` A-fragment reuse across `j=0..3`, exact `2×LDS.U16` SMEM tag replay, exact B5 `a2_tri_pending_pair`, exact `s1_peel` + `tri_end`, and **zero global `LDG` in the K32 loop**.
2. **Surgical `8× BF16 HMMA -> 4× E5M2 QMMA`**:
   - Packs `W` (bytes `0..31`) and `E5M2` (bytes `32..63`) in the exact same interleaved 64-byte slab layout as `V` and `U` (`enc[2..3]`, 8,320 B), reusing `aw` and `bw` addresses with **zero extra address registers**.
   - Moves `S1` (`xplanes`, `1024 B/side`) into a dedicated contiguous `uint4 s1_smem[128]` (2,048 B) staged via `cp.async`, keeping total SMEM at **27,008 B** (`3 CTAs/SM = 81,024 B <= 100 KiB`, leaving **47 KiB L1** free vs V100's 28 KiB).
   - Collapses `aq[3], aq[4]` (8 regs, 2 `LDSM.x4`) into a single `aq[3]` (4 regs, 1 `LDSM.x4`), cuts anchor `LDSM` from `10 -> 5` (`-5 LDSM`), and cuts anchor Tensor Core cycles from `256 -> 64` (`-192 TC cyc`, `-43%` total TC cycles).
   - **Zero-global-load SMEM-tag fallback**: When the rare (`7.6e-9`) `mx < 0x4280` gate triggers, exact `d = max(0, (tag_a >> 10) + (tag_b >> 10) - 15)` is computed directly from the SMEM `tags` already at `(da, db)` in an unroll-1 cold loop — requiring **zero `raw_a`/`raw_b` pointers and zero global loads**.
3. **Three cleanly isolated test arms + X-ray profiler**:
   - **`V101_A` (`V101_E5M2_319`)**: Verbatim `CTRL_319` + surgical `4× E5M2 QMMA` (`folded_tile`).
   - **`V101_A_AHEAD` (`V101_E5M2_319_AHEAD`)**: `V101_A` + 1-strip `pack_anchor_tops` lookahead (`1 LDSM.x2 + 1 QMMA + 2 PRMT` overlapped with `q=2` replay).
   - **`V101_B` (`V101_E5M2_319_SP25`)**: `V101_A` + `single_pass_tile` ONLY (isolates 25-row L2 sweep without `Branchless-S1`).
   - **`V101_C` (Diagnostic X-ray)**: `clock64()` 5-stage breakdown (`LDGSTS+BAR1`, `Anchor MMA`, `IMMA+mad241`, `a2_tri`, `BAR2`) on both `CTRL_319` and `V101_A` to pinpoint remaining cycles directly on RTX 4070 SUPER silicon.

## Expected gain vs falsification criterion
- **Expected**: `-192` TC cycles and `-5` `LDSM` at equal or lower instruction count and `0` spills / `3 CTAs/SM` -> target `scan_ms` reduction from `9.09 ms` to `~7.9–8.5 ms` (`+7%` to `+15%`).
- **Falsification**:
  - Any digest/hit mismatch across 32,000 stress+real tiles vs `CTRL_319` / `arm63` / 16 CPU scalar tiles -> immediate rejection.
  - Any register spill (`local > 0`) or occupancy drop (`< 3 CTAs/SM`) -> immediate rejection.
  - If `V101_A` improves `< +2%` over `CTRL_319` in 6-round warm ABBA, that directly falsifies "HMMA throughput is a primary bottleneck in 319", and `V101_C`'s 5-stage cycle log immediately identifies the true bottleneck for V102.

## Decision
- **`APPROVE_FOR_TEST`** (authorized by user: "直接一起验证").

## After execution (RTX 4070 SUPER SM89, commit `f4e11ef7`)
- **Step 1 (`[V101_STEP1_GATE]`)**: **PASS** — All 3 V101 arms (`V101_A`, `V101_A_AHEAD`, `V101_B_SP25`) matched `CTRL_319` + 16 scalar CPU oracle tiles across 32,000 tiles (`diff_words=0`, `hits=125/125`, `nodig_hits=125`), `regs=78–80`, `smem=27008`, `local=0`, `3 CTAs/SM`.
- **Step 2 (`[V101_STEP2_ABBA]`, 6 rounds / 12 samples per arm, `1600x10240x4096` Pearl-dist warm same-clock)**:
  | ARM | packA_ms | packB_ms | scan_ms | full_ms | scan_TMAC | full_TMAC | scan_vs | full_vs | real_fb |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `CTRL_319` | 0.0968 | 0.5744 | 9.4597 | 9.5585 | 7.0942 | 7.0208 | +0.00% | +0.00% | 0 |
  | `V101_A` | 0.1121 | 0.6743 | 9.8365 | 9.9497 | 6.8224 | 6.7448 | -3.83% | -3.93% | 4 |
  | `V101_A_AHEAD` | 0.1122 | 0.6735 | 9.7224 | 9.8365 | 6.9025 | 6.8224 | -2.70% | -2.83% | 4 |
  | `V101_B_SP25` | 0.1116 | 0.6783 | 9.8703 | 9.9835 | 6.7990 | 6.7220 | -4.16% | -4.26% | 4 |
- **Step 3 (`[V101_STEP3_XRAY]`, 1,024,000 warp-K32 samples)**:
  - `CTRL_319`: `S0_StageBAR1=1137.8 (19.2%)`, `S1_AnchorMMA=873.5 (14.7%)`, `S2_IMMA_R240=662.6 (11.2%)`, `S3_a2_tri=3230.6 (54.5%)`, `S4_EndBAR2=23.1 (0.4%)`, `SUM=5927.6 cyc/K32`.
  - `V101_A`: `S0_StageBAR1=1220.6 (21.0%)`, `S1_AnchorMMA=590.5 (10.1%)`, `S2_IMMA_R240=672.4 (11.5%)`, `S3_a2_tri=3317.5 (57.0%)`, `S4_EndBAR2=22.4 (0.4%)`, `SUM=5823.4 cyc/K32`.
  - `Delta (V101_A - 319)`: `S0=+82.8`, **`S1_Anchor=-283.0`**, `S2=+9.8`, `S3_a2_tri=+86.9`, `S4=-0.7`, `SUM=-104.2 cyc`.
- **Decision**: **`PARK`** V101 (`13,312 B/side` dual `tags+E5M2` layout regressed `-2.70%..-4.16%` in ABBA). **CRITICAL DISCOVERY FROM X-RAY**:
  1. `S3_a2_tri` is **`54.5%`** (`3,231 cyc/K32`) of `CTRL_319` even though 63.7% of `a2_tri` calls have 0 replay loop iterations (avg 0.42 warp iters)!
  2. `S0_StageBAR1` is **`19.2%`** (`1,138 cyc/K32`), and carrying BOTH `tags` (`4096 B`) and `E5M2` (`2048 B`) increased L2/DRAM traffic `+18.2%` (`13,312` vs `11,264 B/side`), wiping out `E5M2`'s proven `-283 cyc` anchor win at 3 CTAs/SM.
  3. `V101_A_AHEAD` beat `V101_A` by `+1.17%`; `V101_B_SP25` lost `-0.34%` vs `V101_A` (confirming `folded_tile` > `single_pass_tile`).
  4. **Next target (V102)**: Attack `S3_a2_tri` (`54.5%` — single-`I2F.RZ` `a2_tri_end_fast` + 0-branch predicated `B5` + sub-stage X-ray of `S3`) AND eliminate `4,096 B/side` `tags` traffic in `E5M2-319` (`9,216 B/side`, `18,688 B` SMEM, `S1` kept in SMEM, `72 KiB` L1 free).

