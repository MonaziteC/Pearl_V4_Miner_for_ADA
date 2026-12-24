# V108 Proposal: True 4-Step `E5M2_AHEAD` Schedule (Freeing `t0..t7` Registers to Close the `+301 cyc` `S3_a2_tri` Gap)

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Beat the retained **175 W champion `V106_SPREAD_P8HOIST`** (`6.7278 scan_TMAC/s`, `0.03888 TMAC/W`; iso-clock `6.9935`) AND overtake `AHEAD3CTA` (`7.0303`) at 245 W iso-clock, by replacing the upfront 8-register `t0..t7` E5M2 burst with a true per-`j` `E5M2_AHEAD` pipeline (`cur/nxt` = 2–3 live regs) that directly eliminates `BASE`'s `+301.3 cyc` `S3_a2_tri` register-pressure penalty while spreading `4× E5M2 QMMA` power evenly across the entire `j = 0..3` loop.
- **Baseline promotion policy**:
  - **`V108_BASE_P8HOIST` (= verbatim `V106_SPREAD_P8HOIST`) is the primary `+0.00%` baseline** across Step 2 ABBA, Step 2B NVML steady-state power, and Step 3 X-Ray deltas.
  - `V108_AHEAD3CTA` is retained as the 245 W iso-clock comparator.
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V108` (`V108_BASE_P8HOIST` primary baseline + `V108_E5M2_AHEAD` + `V108_E5M2_AHEAD_H1` + `V108_E5M2_AHEAD_H2`, with `V108_AHEAD3CTA` 245 W comparator and `CTRL_319` oracle).
- **Classification**: `VARIANT` on `V106_SPREAD_P8HOIST` and `V103_AHEAD3CTA` (A10/A09/E02). No new cryptographic or R240 arithmetic primitive.
- **Closest historical attempts and measured bottlenecks**:
  1. **`V106_SPREAD_P8HOIST`** (`f766260b`, re-verified in V107 `b19b2b94`): **Retained 175 W champion** (`6.7278 scan_TMAC/s`, `0.03888 TMAC/W`, `+3.71%` vs `AHEAD3CTA`; iso-clock `6.9935`). V107 X-Ray proved `BASE` already beats `AHEAD3CTA` by `-399.4 cyc` overall (`S1+S2 = -420.8 cyc`) while STILL losing **`+301.3 cyc` in `S3_a2_tri`** (`4028.0` vs `3726.7`) because all 8 `t0..t7` registers remain live across `j=0..3` alongside `ap0_h` (and adding `ap1_h` in `V107_HOIST2` slammed into the 80-reg scheduling cliff, `-1.79%` iso-clock / `-1.13%` @ 175 W).
  2. **`V103_E5M2_RAW8`** (`96888fb9`, `-4.49%` — PARK): Previously combined `E5M2` with `AHEAD`, but failed from three distinct bottlenecks (`S3 = +638.3 cyc`): (a) 8× inlined 32-iter `RAW8` fallback loops (`+536` insts, overflowing 16 KiB L0 I-Cache), (b) slow `RAW8` replay with `SGXT`, and (c) 8× `VOTE.ANY`.
- **Exact engineering & scheduling delta in V108**:
  1. **True 4-Step `E5M2_AHEAD` Pipeline (`V108_E5M2_AHEAD`)**:
     - Computes `cur = run_e5_checked(0)` before `j=0` and `nxt = run_e5_checked(j+1)` between `a2_tri(ap0)` and `a2_tri(ap1)` for `j=0..2`.
     - Replaces 8 live `t0..t7` registers with 2–3 live `cur/nxt` registers and only 4 `a_e5` registers (vs `AHEAD3CTA`'s 8 `aq[3..4]` registers → **4 fewer live registers than `AHEAD3CTA` across `S3_a2_tri`**!).
     - Spreads the 4 `E5M2 QMMA` instructions uniformly across the entire `j = 0..3` K32 loop instead of bunching them before `j = 0`.
  2. **Compact `<16 KiB` 4-Site Cold Fallback + Proven `PACK8_V106` Single-Shift Replay**:
     - Retains V106's proven `PACK8_V106 = (ea<<4)|ma` 9-inst single-shift replay (`0 SGXT`).
     - Uses 1× `min_f16x2(pair0, pair1) < 0x3c00` + 1× `VOTE.ANY` per `j` (4 total instead of V103's 8) with a compact `#pragma unroll 1` 2-pair cold helper keeping all production kernels well inside `<16 KiB` L0 I-Cache with `0 spill`, `80 regs`, `3 CTAs/SM`.
  3. **Unlocked `HOIST1` / `HOIST2` A/B Under Lower Register Pressure (`V108_E5M2_AHEAD_H1`, `V108_E5M2_AHEAD_H2`)**:
     - Tests `HOIST_MODE = 0 / 1 / 2` (`16 / 13 / 10` hot `LDS.128`) now that 4–6 registers have been freed from `t0..t7`.
- **Falsification / reject gates**:
  - Any arm with `diff_words != 0`, `hits != ref_hits`, `local > 0`, `max_blocks_per_sm < 3`, `SGXT > 0`, or `k32_loop_insts >= 1024` is immediately rejected.
  - Any candidate arm failing to reduce `S3_a2_tri` cycles or failing to beat `V108_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) in Step 2B steady-state 175 W `scan_TMAC/s` (or Step 2 iso-clock) is parked and recorded as a negative result.

## Measured Results (RTX 4070 SUPER SM89)

- Pending Windows CI build and user RTX 4070 SUPER `--v108-bench 0` execution.
