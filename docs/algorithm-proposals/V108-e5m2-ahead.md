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

## Measured Results (RTX 4070 SUPER SM89, `463948b2`, CI `51521819074`, `PL=175.0 W`, 3 consecutive runs)

- **Step 0 Resource Gate**: PASS. All 16 kernels `sm=89`, `local=0`, `smem=24960` (`max_blocks_per_sm=3`), `regs=80` (`v108_xray_e5m2_ahead` `regs=78`; `v108_pack_a/b` `regs=35`, `smem=0`, `max_blocks_per_sm=6`).
- **Step 1 Exactness Gate**: PASS. `CTRL_319` matched `16/16` scalar CPU oracle tiles (`hits=111 PASS`). All 5 arms passed `32,000` tiles (`diff_words=0`, `hits=111/111`, `nodig_hits=111`; `stress_fb=21,038,436` / `real_fb=580` for E5M2 arms; `0` for `V108_AHEAD3CTA`).
- **Step 2 Iso-Clock ABBA (`6 rounds, 12 samples/arm`, vs `V108_BASE_P8HOIST`)**:
  - `V108_BASE_P8HOIST`: Run1 `9.6604 ms` (`6.9468 scan_TMAC/s`, `+0.00%`); Run2 `9.5488 ms` (`7.0280`, `+0.00%`); Run3 `9.5488 ms` (`7.0280`, `+0.00%`).
  - **`V108_E5M2_AHEAD_H1` (iso-clock winner on all 3 runs, beating BOTH `BASE` and `AHEAD3CTA`)**: Run1 `9.5831 ms` (`7.0028`, **`+0.81%`**); Run2 `9.4966 ms` (`7.0666`, **`+0.55%`**); Run3 `9.4925 ms` (`7.0697`, **`+0.59%`**).
  - `V108_AHEAD3CTA`: Run1 `9.6911 ms` (`6.9248`, `-0.32%`); Run2 `9.5805 ms` (`7.0047`, `-0.33%`); Run3 `9.5785 ms` (`7.0062`, `-0.31%`).
  - `V108_E5M2_AHEAD_H2`: Run1 `9.8115 ms` (`-1.54%`); Run2 `9.6835 ms` (`-1.39%`); Run3 `9.6835 ms` (`-1.39%`).
  - `V108_E5M2_AHEAD`: Run1 `9.8406 ms` (`-1.83%`); Run2 `9.7608 ms` (`-2.17%`); Run3 `9.7664 ms` (`-2.23%`).
- **Step 2B Steady-State Power (`80-scan burst, last 60 timed, NVML=ON, PL=175.0 W` — PRIMARY METRIC)**:
  - **`V108_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) — RETAINED 175 W CHAMPION (won all 3 runs, drawing `<174 W`)**:
    - Run1 `9.8733 ms | 6.7970 scan_TMAC/s | +0.00% | 2402.0 MHz | 173.95 W | 0.03907 TMAC/W`
    - Run2 `9.8639 ms | 6.8035 scan_TMAC/s | +0.00% | 2410.0 MHz | 172.69 W | 0.03940 TMAC/W`
    - Run3 `9.9196 ms | 6.7653 scan_TMAC/s | +0.00% | 2415.0 MHz | 171.76 W | 0.03939 TMAC/W`
  - `V108_E5M2_AHEAD_H2` (**PARK @ 175 W**, proved **`+42..+59 MHz`** clock boost from `10 LDS.128`): Run1 `10.0720 ms / 6.6629` (`-1.97%`, `2444 MHz`, `174.99 W`, `0.03808`); Run2 `9.9680 / 6.7324` (`-1.04%`, `2469 MHz`, `174.91 W`, `0.03849`); Run3 `9.9567 / 6.7401` (`-0.37%`, `2460 MHz`, `175.01 W`, `0.03851`).
  - `V108_E5M2_AHEAD_H1` (**PARK @ 175 W**): Run1 `10.1757 / 6.5950` (`-2.97%`, `2351 MHz`, `174.76 W`, `0.03774`); Run2 `10.0892 / 6.6515` (`-2.23%`, `2380 MHz`, `174.92 W`, `0.03803`); Run3 `10.0998 / 6.6446` (`-1.78%`, `2383 MHz`, `174.87 W`, `0.03800`).
  - `V108_E5M2_AHEAD` (**PARK**): Run1 `10.2737 / 6.5321` (`-3.90%`, `2368 MHz`, `174.73 W`, `0.03738`); Run2 `10.1782 / 6.5934` (`-3.09%`, `2397 MHz`, `174.56 W`, `0.03777`); Run3 `10.1982 / 6.5805` (`-2.73%`, `2406 MHz`, `174.71 W`, `0.03767`).
  - `V108_AHEAD3CTA`: Run1 `10.3722 / 6.4701` (`-4.81%`, `2324 MHz`, `174.85 W`, `0.03700`); Run2 `10.2683 / 6.5356` (`-3.94%`, `2337 MHz`, `174.93 W`, `0.03736`); Run3 `10.2637 / 6.5385` (`-3.35%`, `2341 MHz`, `174.99 W`, `0.03737`).
- **Step 3 X-Ray (`4,096,000` samples, `iters=0.177`, Run 1 / Run 2 consistent)**:
  - `V108_BASE_P8HOIST`: `S0=1411.4 | S1=773.9 | S2=644.4 | S3=3886.4 | K32_TOT=8070.4`.
  - `V108_E5M2_AHEAD_H1 - BASE`: `S0=-31.9 | S1=+186.3 | S2=+217.1 | S3=-235.0 | K32_TOT=+355.1`.
  - `V108_E5M2_AHEAD_H2 - BASE`: `S0=-26.4 | S1=+169.7 | S2=+195.4 | S3=-225.4 | K32_TOT=+311.6`.
  - `V108_E5M2_AHEAD - BASE`: `S0=-65.4 | S1=+174.2 | S2=+215.7 | S3=-156.9 | K32_TOT=+388.3`.
  - `V108_AHEAD3CTA - BASE`: `S0=-16.5 | S1=+206.5 | S2=+205.0 | S3=-256.2 | K32_TOT=+349.6`.
- **Root-Cause Diagnosis & Decision**:
  - **Retain `V106_SPREAD_P8HOIST` as the 175 W champion; PARK all V108 4-step `E5M2_AHEAD` arms at 175 W** (noting `V108_E5M2_AHEAD_H1` as the first E5M2 schedule to win iso-clock ABBA at `+0.55%..+0.81%`).
  - `E5M2_AHEAD` validated two critical hypotheses: (1) freeing `t0..t7` registers slashed `S3_a2_tri` by **`-235.0 cyc`** (nearly matching `AHEAD3CTA`'s `-256.2 cyc`), and (2) `HOIST=2` (`10 LDS.128`) lifted 175 W steady-state clock by **`+42..+59 MHz`** (`2444–2469 MHz`).
  - However, splitting the E5M2 burst into 4 per-`j` `E5M2_AHEAD` calls added **`+170..+187 cyc` in `S1`** + **`+195..+217 cyc` in `S2`** (`+312..+388 cyc` `K32_TOT`) due to `4× VOTE.ANY`, 4× fallback checks, and losing `BASE`'s `j=0` IMMA/QMMA interleaving — raising `Joules/K32` so `BASE` won at 175 W (`0.03907–0.03940` vs `0.03808–0.03851 TMAC/W`).
  - **Next step (`V109`)**: Keep `BASE`'s exact `S1+S2` interleaved schedule and **`1× VOTE.ANY`**, while **losslessly byte-packing `t2..t7` (6 regs → 3 regs)** using the mathematical invariant that all 16 anchor half-words have low byte `0x00`, unlocking `HOIST=2` (`+45..+59 MHz`) without either V107's 80-reg cliff or V108's `+312 cyc` `S1+S2` tax.
