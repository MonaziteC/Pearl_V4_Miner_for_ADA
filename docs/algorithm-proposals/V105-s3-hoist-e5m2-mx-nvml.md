# V105 Proposal: 3-CTA `S3` `ExpPlanes` Hoist (`V105_AHEAD_HOIST`) + `E5M2` `PACK8` & `mx<0x4280` Single-Site Gate + `QMMA` Spread + Live `NVML` Clock/Power Telemetry

## Candidate identification
- **Candidate ID / version / branch**: `V105` (`pm_payload_algorithm_version() == 105`, ABI `1`), branch `v105-s3-energy-e5m2-ahead-nvml`.
- **Target**:
  1. Beat `V104_AHEAD3CTA` (`+2.38%` / `+3.70%` vs `CTRL_319`) at both **245 W unthrottled** and **175 W power cap** by cutting real silicon energy (`LDS.128`, `LOP3`, `SGXT`) on `24,960 B` single-buffered `3 CTAs/SM` (`≤80 regs`, `0 spill`, `<16 KiB` L0 I-Cache).
  2. Resolve V104's `V104_E5M2_SFB` paradox (`K32_TOT = -235.0 cyc / -2.70%` faster in cycles yet `-3.2%` slower in wall-clock ms, `-5.85%` lower `cyc/ms`, `real_fb = 513`) via live `NVML` SM-clock (`MHz`) & power (`W`, `TMAC/s/W`) instrumentation plus three surgical fixes (`PACK8`, `mx < 0x4280` exact gate cutting `real_fb` `513 → 4`, and `QMMA`-spread scheduling).
- **Arms included in one V105 package (all `24,960 B`, all `3 CTAs/SM`, all `0 spill`, all `<16 KiB` L0 I-Cache)**:
  1. **`V105_AHEAD3CTA` (Retained Control)**: Verbatim `V104_AHEAD3CTA` (`24,960 B`, `3 CTAs/SM`, `80 regs`, `8 HMMA`, `25 LDSM`, `0` fb).
  2. **`V105_AHEAD_HOIST` (BF16 `S3` Energy + Latency Cut, `0` fb)**:
     - Hoists loop-invariant `ap0` (and `ap1` where register budget fits `≤80 regs`, `0 spill`) + `ta0` (`ap0.b[2] & ~ap0.b[1]`) out of `j = 0..3`, eliminating `3–6× LDS.128` + `3–6× LOP3` per K32 step directly from `S3_a2_tri` (`43.3%` of kernel).
  3. **`V105_E5M2_MX` (Fixed `V104_E5M2_SFB`, `4× QMMA`, `20 LDSM`, `1× VOTE.ANY`)**:
     - **`PACK8 = (exp << 4) | (sign << 3) | mant`** in `v105_pack` replaces raw E4M3 byte in `aux` (`11,264 B/side` unchanged), eliminating `2× SGXT` per replay loop (`-16` static insts) and decoupling `na/nb` (`xa >= 16`) from `ea = xa >> 4`.
     - **Exact `mx = max_f16x2(abs(pair), cut) < 0x42804280` pre-loop gate**: eliminates 128× false-positive fallbacks on `s ≥ 1` (`real_fb`: `513 → 4`), while keeping single-site pre-loop `1× VOTE.ANY` + 8-reg cyclic shift cold patch (`<16 KiB` L0 I-Cache).
     - Hoists `ap0` (+ `ap1` if `0 spill`) out of `j = 0..3` using freed `aq[3..4]` register budget.
  4. **`V105_E5M2_SPREAD` (Power-Smoothed `E5M2` + `PACK8` + `mx<0x4280` + Hoist)**:
     - Interleaves `4× E5M2 QMMA` with `V/U/W` `LDSM` loads (instead of firing 4× `QMMA` back-to-back in a dense Tensor-Core burst) to test whether smoothing instantaneous FP8 Tensor-Core power eliminates any SM89 TDP boost-clock drop.
  5. **`V105_NVML_METER` (Step 2 ABBA Telemetry)**: Dynamically loads `nvml.dll` (zero link dependency, graceful fallback) to report per-arm `SM_MHz`, `Power_W`, and `TMAC/W` alongside `scan_ms`, `full_ms`, `scan_TMAC`, `full_TMAC`, and `real_fb`.
  6. **`V105_XRAY`**: 5-stage `clock()` diagnostic (`S0_Stage`, `S1_Anchor`, `S2_IMMA`, `S3_a2_tri`, `K32_TOT`, `iters`) across all 4 arms.
  7. Preserved controls (unchanged): `CTRL_319`, `arm63`, `MODE4/18`, `V41/42`, `F780`.

## Parent family IDs and closest historical kernels
- Families: `A08`, `A09`, `A10`, `E02`.
- Closest kernels: `V104_AHEAD3CTA`, `V104_E5M2_SFB` (`910998c1`, `kernels/ada_v104_kernels.cuh`), `CTRL_319` (`kernels/ada_scan32_kernel.inc`, `kernels/ada_v79_pairs.cuh`).

## Duplicate classification and why
- `V105_AHEAD3CTA`: `CONTROL_ONLY` (verbatim `V104_AHEAD3CTA`).
- `V105_AHEAD_HOIST`: `VARIANT` of `V104_AHEAD3CTA` (A09+E02). Directly cuts `S3_a2_tri` redundant `LDS.128` + `LOP3` reloads of constant `ap0/ap1` across `j = 0..3`.
- `V105_E5M2_MX` & `V105_E5M2_SPREAD`: `VARIANT` of `V104_E5M2_SFB` (A10+A09). Directly addresses V104's three measured bottlenecks: `real_fb=513` (`tops < 0x3c00` before `max(|P|,cut)`), `S3 +188.2 cyc` (`RAW8` `bfe` emitting `2× SGXT` + serial `ea->na`), and potential 4× burst `QMMA` clock throttling under SM89 TDP.
- `V105_NVML_METER`: `CONTROL_ONLY` instrumentation (no device arithmetic change).

## Existing results and known failure reasons
- `V104_AHEAD3CTA` (`910998c1`): `+2.38%` full (`9.7398 ms` / `6.8902 full TMAC/s`), `0` fb, `8,697.5 cyc/K32` (`902.1 cyc/ms`).
- `V104_E5M2_SFB` (`910998c1`): **`8,462.5 cyc/K32` (`-235.0 cyc / -2.70%` faster than `V104_AHEAD3CTA`)**, yet `10.0613 ms` (`-0.89%` vs `CTRL_319`, `849.4 cyc/ms`, `real_fb=513`).
- `V103_DB2CTA` (`+0.59%`, 2 CTA) and `V104_PDB3CTA` (`+1.00%`, `31,104 B` L1 shrinkage) closed the SMEM double-buffering branch.

## Exact delta
- **SMEM**: All 4 arms stay strictly at `24,960 B` (`26,112 B × 3 = 78,336 B ≤ 102,400 B`, preserving ~50 KiB L1 cache and `3 CTAs/SM`).
- **Input encoding**: `V105_E5M2_*` replaces raw E4M3 byte in `aux` (`+32..63`) with `PACK8 = (exp << 4) | (sign << 3) | mant` (still `11,264 B/side`).
- **Fallback gate**: `V105_E5M2_*` checks `min_f16x2(max_f16x2(abs(pair_i), cut_i)) < 0x42804280` with `1× VOTE.ANY` (`real_fb`: `513 → 4`).
- **S3 hoisting & QMMA spread**: Hoists constant `ap0` (+ `ap1` where `0 spill`) out of `j = 0..3`; `V105_E5M2_SPREAD` interleaves `QMMA` with `LDSM(V/U/W)` before `j = 0`.
- **NVML telemetry**: Reports `SM_MHz`, `Power_W`, `TMAC/W` per arm in Step 2 ABBA.

## Quantified expected savings vs added cost
- `V105_AHEAD_HOIST`: `-3` to `-6× LDS.128` and `-3` to `-6× LOP3` per K32 step (`0` extra fallback/SMEM), targeting `+0.8%..+2.0%` over `V104_AHEAD3CTA` at both 245 W and 175 W.
- `V105_E5M2_MX` / `V105_E5M2_SPREAD`: retains `-235+ cyc` `S1` win, cuts `RAW8` replay (`-16` `SGXT` + shorter critical path), cuts `real_fb` `513 → 4`, hoists `ap0` (`-3× LDS.128`), and directly measures `SM_MHz` & `Power_W` via NVML to confirm whether `E5M2` delivers a wall-clock & `TMAC/W` win or proves hardware `QMMA` TDP clock-throttling.

## Correctness proof and verification
- Exhaustive Python verification over all `64,516` finite E4M3 pairs proving `PACK8` decode (`p`, `tiny`, `neg`, `ea = xa >> 4`) and `mx = max_f16x2(abs(pair), cut) < 0x4280` exactness across all `tops_h < 0x3c00`, `d_raw ∈ {0..5}`, and all `|P|` exponents.
- On-device RTX 4070 SUPER `--v105-bench 0`: Step 0 resource gate (`3 CTAs/SM`, `0 spill`), Step 1 32,000-tile production + adversarial exactness gate against 16 CPU oracle tiles + `CTRL_319`, Step 2 6-round warm ABBA with `NVML` `MHz/W/TMAC-per-W`, Step 3 5-stage X-Ray.

## Stop criterion
- Any digest/hit mismatch, `local > 0`, `LDL/STL > 0`, `occ < 3`, or production K32 loop `≥ 1,024` insts (`16 KiB`) rejects the arm.
- If `NVML` confirms SM89 `FP8 QMMA` persistently forces a lower SM boost clock / worse `TMAC/W` than `BF16 HMMA` even with `real_fb=4`, `PACK8`, and `QMMA`-spread, formally close the `E5M2` anchor branch on SM89 and focus exclusively on `BF16 + S3` reductions.

## Decision
- **`APPROVE_FOR_TEST`** (authorized by user: "继续研发105").

## After execution
- Pending RTX 4070 SUPER `--v105-bench 0` logs (with NVML `SM_MHz` / `Power_W` / `TMAC/W`).
