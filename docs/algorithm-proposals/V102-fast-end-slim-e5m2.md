# V102 Proposal: Single-I2F `fast_tri_end` + Branchless Predicated B5 + 9,216 B/side Tagless-SMEM `E5M2-319` + S3 Sub-Stage X-Ray

## Classification
- **Type**: `VARIANT` (targets the 73.7% measured bottleneck of `CTRL_319`: `S3_a2_tri` 54.5% + `S0_StageBAR1` 19.2%) + `CONTROL_ONLY` diagnostic (`V102_S3_XRAY`).
- **Parents / Closest historical attempts**:
  - `CTRL_319` (`ada_scan32_kernel.inc`, `9.4597 ms` scan / `9.5585 ms` full): X-ray proved `S3_a2_tri = 3,230.6 cyc (54.5%)` and `S0_StageBAR1 = 1,137.8 cyc (19.2%)`.
  - `V101` (`f4e11ef7`, `PARK`): proved `4× E5M2 QMMA` saves `-283.0 cyc (-32.4%)` in `S1_AnchorMMA` and `AHEAD` adds `+1.17%`, but keeping `4,096 B/side` of `tags` alongside `2,048 B/side` of `E5M2` inflated L2 traffic `+18.2%` (`13,312 B/side`) and hurt ABBA `-2.7%..-3.8%`.

## Exact delta over `CTRL_319` and V101
1. **`V102_SELF319` (Control arm on verbatim `11,264 B/side` `tri_pack` panels)**:
   - Self-contained re-statement of `CTRL_319`'s non-AHEAD K32 body in `v102_scan_319<false,false,false>` to isolate compiler/re-statement effects before attributing deltas to `fast_tri_end` or predicated B5.
2. **`V102_END` (Isolated `S3d` attack on `V102_SELF319`, `11,264 B/side`)**:
   - Replaces `a2_tri_end` (`3932160ll*high + 256ll*low + neg_j*nrc`, `2× I2FP` + `FFMA.RZ` + `2× IMAD.WIDE`) with `fast_tri_end`:
     `d = popc(clip)` (`clip = 2^d - 1`, `d = e & 31` in `0..22`), `q = (15360ll * high + low) >> d - neg_j`, `mag = |q| < 3.84e9 < 2^32`, `result = (sign & 0x80000000) | (__uint2float_rz(mag) * 2^(d-24))`. Uses `res_hi` directly as `neg_mask` and exact power-of-2 `FMUL.RZ` (`(d + 103) << 23`) to handle `mag == 0` with zero predicates, zero extra live registers across replay, full `aq[4]` caching (`25` `LDSM`), and 0 spill at 80 regs.
   - Cuts **16 quarter-rate `I2FP`** (`32 -> 16`), **16 `FFMA.RZ`** (`16 -> 0`), **16 `nrc` `IMAD`**, and **16 64-bit `neg_j*nrc` multiplies** per warp per K32 with 0 extra bytes and 0 fallback risk.
   - Exhaustively verified bit-exact against `a2_tri_end` across 69,000 extreme + random cases (`d=0..22`, up to `±3.84e9`, sign flips, zero).
3. **`V102_AHEAD` (`V102_END` + 1-strip `PackedTops AHEAD` HMMA lookahead, `11,264 B/side`)**:
   - CI1 static SASS proved `pending_pair_ctrl` is **already 100% if-converted** by `ptxas` on SM89 (`BRA=41, BSSY=24` identical across `CTRL_319`, `V102_SELF319`, `V102_END`, and the removed `V102_PRED`, which only added `+32` instructions). Replaced `V102_PRED` with `V102_AHEAD` (matching `ada_scan32_kernel.inc` `ADA_A1_PACKED_TOPS_AHEAD`: overlaps strip `j+1` HMMA with strip `j` `a2_tri`, saves 2 anchor registers, 0 extra bytes, 0 fallback).
4. **`V102_SLIM` (Combined `S0` + `S1` + `S3` attack: `9,216 B/side`, `18,688 B` SMEM, `64 KiB` L1 free)**:
   - Drops `4,096 B/side` `tags` completely (`11,264 -> 9,216 B/side`, **`-18.2%` less L2/DRAM traffic than `CTRL_319`**, **`-30.8%` less than V101**; `LDGSTS`: `6 -> 5`; SMEM: `24,960 -> 18,688 B` at 3 CTAs/SM).
   - Keeps `S1` (`xplanes`) in SMEM (`s1_smem[128]`, 0 global `LDG` on hot path), keeps `aq[4]` reuse (`20` `LDSM` vs `25`), uses `4× E5M2 QMMA` with 1-strip `AHEAD` overlap, 2-instruction `vote.sync.any.pred` cold fallback (rolled loop), `pending_pair_ctrl`, and `fast_tri_end`.
   - Replays non-tiny pending terms directly from `V+U` already resident in `enc[0..1]` via `CTRL_319`'s identical `da0/db0` offsets (`+0` = V, `+32` = U, `+1040` = col+1). Because tiny E4M3 tags cannot be recovered from `V+U`, rare tiny replay terms (`T = Y & ~D'`, masks `tn0`/`tn1`) take the `__forceinline__` cold raw-FP8 path `slim_tiny_z_raw`, reloading both raw bytes via `__ldg`.
5. **`V102_S3_XRAY` (Diagnostic)**: 4-sub-stage `clock()` breakdown inside `S3_a2_tri` (`S3a: anchor+F2I`, `S3b: B5+peel`, `S3c: while replay`, `S3d: tri_end`), plus `K32_TOT` and replay iterations across `V102_SELF319`, `V102_AHEAD`, and `V102_SLIM`.

## Stop criterion
- Any digest/hit mismatch across 32,000 stress+real tiles, or any spill/local > 0 or occ < 3 rejects the arm.
- Target: beat `CTRL_319` in 6-round warm ABBA `full_ms` (goal ≥ +5% to +15%).

## Decision
- **`APPROVE_FOR_TEST`** (user authorized).

## After execution
- Pending RTX 4070 SUPER `--v102-bench 0` logs.
