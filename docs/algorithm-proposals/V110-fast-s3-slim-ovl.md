# V110 Proposal: Warp-Uniform `FAST_S3` + `HOIST=2` (`-80` Hot INT/ALU Insts) & `SLIM_OVL` (`S1[2]` Zero-Bloat Overlap + `SP25` `-57%` GDDR6X Traffic)

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Deliver a structural step-change beyond the 1–3% micro-tuning plateau of V107–V109 against the retained **175 W champion `V106_SPREAD_P8HOIST`** (`6.8126 scan_TMAC/s`, `171.72 W`, `0.03968 TMAC/W`, iso-clock `7.0929`), by simultaneously attacking the two largest remaining runtime & energy sinks: **`S3_a2_tri` (`48.1%`, 70%-saturated INT/ALU pipe)** and **`S0_Stage` + GDDR6X board power (`17.5%`)**.
- **Baseline promotion policy**:
  - **`V110_BASE_P8HOIST` (= verbatim `V106_SPREAD_P8HOIST`) is the primary `+0.00%` baseline** across Step 2 ABBA, Step 2B NVML steady-state power, Step 3 X-Ray deltas, and default live mining arm until a new champion is verified on GPU.
  - `V110_AHEAD3CTA` is retained as the 245 W iso-clock comparator.
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V110` (`V110_BASE_P8HOIST` primary baseline + `V110_FAST_S3` + `V110_SLIM_OVL` + `V110_TURBO`, with `V110_AHEAD3CTA` 245 W comparator and `CTRL_319` oracle).
- **Classification**:
  - `V110_FAST_S3`: `NEW_MECHANISM` / `VARIANT` (`A09/A10/E02`) — first warp-uniform `no_d & no_e & no_tiny` specialization of `pending_pair_ctrl` + `tiny`-elimination + `Dp`-free `HOIST=2` (`10 LDS.128`) in V1–V110.
  - `V110_SLIM_OVL`: `COMBINATION` (`A10/E02/E03/E04`) — moves `1.07%`-read `PACK8` out of SMEM `cp.async` to `__ldg` (`5` vs `6` `LDGSTS`, `9,216 B/side`), double-buffers **only** `S1[2]` inside existing unused `enc[2..3]` bytes `48..63` (`0 B` extra SMEM, `24,960 B`, `3 CTAs/SM`), overlaps `cp.async(s+1)` 100% behind `j=3`'s `~1,000 cyc` `a2_tri` with zero extra barriers (`2 BAR.SYNC`), and applies `single_pass_tile` (`25×1` snake, `42.3 MiB < 48 MiB` L2, `-57%` GDDR6X reads).
  - `V110_TURBO`: Full fusion of `V110_FAST_S3` + `V110_SLIM_OVL`.
- **Closest historical attempts and why their bottlenecks are directly resolved**:
  1. **`V106_SPREAD_P8HOIST`** (`f766260b`, retained champion `6.8126` @ 175 W): Executes full 13-inst `pending_pair_ctrl` (`104` hot insts) + `32` `tiny` `LOP3`s unconditionally on every K32 despite exact 4.2M-cell Pearl V4 profiling showing `e (>= 0x4880) = 0.0000%`, `d (>= 0x4700) = 0.060%` (`96.42%` per-pair zero), and `tiny = 0.465%` (`96.33%` per-pair zero → `92.86%` per-pair `no_d & no_e & no_tiny`). Also stalls `~1,445 cyc` in `S0_Stage` copying `11,264 B/side` (including `1.07%`-read `PACK8`) with `folded_tile` (2× B DRAM passes).
  2. **`V107_HOIST2`** (`b19b2b94`, PARK `-1.13%`) & **`V109_TPACK`** (`7335daa8`, PARK `-1.09%..-1.71%`): Both proved `HOIST=2` (`10 LDS.128`) unlocks `+50..+84 MHz` at 175 W, but `V107` hit the 80-reg cliff and `V109` added `+12 PRMT` onto the 70%-saturated INT/ALU pipe. `V110_FAST_S3` frees `ap0.Dp`, `ap1.Dp`, `tb0`, `tb1` on the fast path with **ZERO extra `PRMT` (`PRMT == 16`)** while deleting `-80` hot INT/ALU instructions!
  3. **`V102_SLIM`** (`cd6a8e4f`, PARK `-12.81%`): Dropped `PACK8` completely and reconstructed from `(V, U)` (`S3c +665 cyc`). `V110_SLIM_OVL` retains fast 9-inst `PACK8_V106` (`0 SGXT`), moving only the `1.07%`-read `PACK8` array to `__ldg` L1/L2.
  4. **`V103_DB2CTA`** (`49,920 B`, `2 CTAs/SM`, PARK) & **`V104_PDB3CTA`** (`31,104 B`, `6 KiB` L1, PARK): Double-buffered `V+U+W` or `aux` at the cost of occupancy or L1 cache. `V110_SLIM_OVL` places `S1[0]` (`+32`) and `S1[1]` (`+48`) in the existing unused 16 B/row gap of `enc[2..3]` (`0 B` extra SMEM, `3 CTAs/SM`), packs `E5M2` with `wr` (`1× cp_async16` instead of `2×`), and overlaps `cp.async(s+1)` behind `j=3`'s `a2_tri` (`~1,000 cyc`) with `2` `BAR.SYNC`.
  5. **`V101_B_SP25`** (`f4e11ef7`, PARK): Ran `single_pass_tile` on bloated `13,312 B/side` (`42.6 MiB` A → `54 MiB > 48 MiB` L2 thrashing). `V110_SLIM_OVL`'s `9,216 B/side` keeps hot `A` at `28.1 MiB` (`+6.25 MiB` `PACK8_A` + `7.9 MiB` B = `42.3 MiB < 48 MiB` L2), cutting GDDR6X read traffic `-57%`.
- **Exactness proof**:
  - When `ta_flag == 0 && tb_j_flag == 0`, `tiny == 0` identically across all rows/cols of `(warp, j)` so `Y = tiny | cross = cross = Dp & Y`. When additionally `max(|prev[j][0..3]|) < 32768.0f` (`0x47000000`, checked on idle FP32 `FMNMX` + `FSETP` + `VOTE`), both `d` (`>= 0x4700`) and `e` (`>= 0x4880`) are identically `false`, so `pending_pair_fast` (`c ? (a.Y & b.Y) : 0`, `maj(a.N, b.N, m)`) and `s1_peel_notiny` are 100% bit-identical to `CTRL_319`. Whenever ANY lane fails the warp guard, the exact full `pending_pair_ctrl` + `tiny` path runs (100% exercised on Step 1 adversarial stress rows).
  - Byte-exact verification proved `E5M2` `wr -> ww` SMEM placement matches `V106` `tr -> xy` at all 2,048 bytes/side, and `S1[0]` (`+32`) / `S1[1]` (`+48`) / `W` have 0 byte overlap inside `enc[2..3]`.
- **Falsification / reject gates**:
  - Static audit: `0 spill`, `0 LDL/STL`, `3 CTAs/SM`, `0 SGXT`, `PRMT <= 16`, `k32_loop_insts < 1024` (`<16 KiB` L0 I-Cache) on all production arms.
  - Step 1 exactness: `32,000/32,000` tiles `diff_words = 0`, `hits == ref_hits` vs `CTRL_319` + `16/16` CPU scalar oracle (including adversarial `tiny != 0` & large `|prev|` rows).
  - Step 2 & Step 2B: Report iso-clock ABBA and 175 W steady-state NVML (`TMAC/s`, `SM_MHz`, `Power_W`, `TMAC/W`) for every arm vs `V110_BASE_P8HOIST`; park and record any arm that fails to beat baseline.

## Measured Results (RTX 4070 SUPER SM89, commit `e9544138`, CI `#51560706557`, `PL=175.0 W`)

- **Step 0 / Resource Gate**: PASS (`sm=89`, all 9 production/`_fb` kernels `80 regs`, `24,960 B` SMEM, `local=0`, `3 CTAs/SM`, `0 SGXT`, `PRMT=16`, executed L0 I-Cache `10.88–12.75 KiB < 16 KiB`; all 4 packers `33–36 regs`, `6 CTAs/SM`).
- **Step 1 Exactness Gate**: PASS (`CTRL_319` matched `16/16` CPU scalar oracle tiles `hits=133`; all 5 arms `32,000/32,000` tiles `diff_words=0`, `hits=133/133`, `nodig_hits=133`; E5M2 arms `stress_fb=21,041,263`, `real_fb=506`).
- **Step 2 Iso-Clock ABBA (`1600×10240×4096`, vs primary baseline `V110_BASE_P8HOIST`)**:
  - **`V110_BASE_P8HOIST`** (`= V106_SPREAD_P8HOIST`): `scan=9.3148 ms` (`7.2045 scan_TMAC/s`, `full=9.4131 ms` / `7.1293 full_TMAC/s`, `+0.00%`)
  - `V110_FAST_S3`: `scan=9.5718 ms` (`7.0111`, `-2.69%`) — **PARK**
  - `V110_SLIM_OVL`: `scan=10.9768 ms` (`6.1137`, `-15.14%`) — **PARK**
  - `V110_TURBO`: `scan=10.7367 ms` (`6.2504`, `-13.24%`) — **PARK**
  - `V110_AHEAD3CTA`: `scan=9.2749 ms` (`7.2355`, `+0.43%`) — retained 245 W comparator
- **Step 2B Steady-State Power Wall (`80`-scan burst, `NVML=ON`, `PL=175.0 W`)**:
  - **`V110_BASE_P8HOIST` RETAINED as 175 W champion**: `9.9421 ms` / `6.7500 scan_TMAC/s` / `2456.0 MHz` / `171.92 W` / **`0.03926 TMAC/W`** (`+4.12%` vs `AHEAD3CTA` `6.4720` @ `2324 MHz`)
  - `V110_FAST_S3`: `10.2475 ms` / `6.5488` (`-2.98%`, `2429 MHz`, `174.77 W`, `0.03747 TMAC/W`) — **PARK**
  - `V110_SLIM_OVL`: `10.5066 ms` / `6.3873` (`-5.37%`, `2682 MHz`, `174.66 W`, `0.03657 TMAC/W`) — **PARK**
  - `V110_TURBO`: `10.3023 ms` / `6.5140` (`-3.50%`, `2679 MHz`, `174.65 W`, `0.03730 TMAC/W`) — **PARK**
- **Step 3 X-Ray (`4,096,000` samples, `iters=0.184`) Root-Cause Diagnosis**:
  - `V110_BASE_P8HOIST`: `S0=1418.2 | S1=789.6 | S2=648.0 | S3=3901.1 | K32_TOT=8053.4` (`GAP = K32_TOT - sum(S0..S3) = 1296.5 cyc = 16.1%` at `BAR.SYNC #2`!).
  - `V110_FAST_S3`: **ALL FOUR measured stages beat baseline** (`S0=-56.2`, `S1=-58.3`, `S2=-13.7`, `S3=-97.4`, sum **`-225.6 cyc`**!), YET `K32_TOT` rose `+111.2 cyc` (`GAP = 1633.3 cyc`, **`+336.8 cyc`**!) because (a) two untimed `__ldg(tiny_a/b)` loads sat outside `S0..S3`, and (b) CTA-level `BAR.SYNC #2` waits for `max_w(8 warps)`: whenever even 1 of 8 warps in a CTA failed `warp_fast` (`|prev| >= 32768` or `tiny != 0`) and took the heavier `else` path (`+LDS.32 apDp`), all 7 fast warps stalled at `BAR.SYNC #2`.
  - `V110_SLIM_OVL`: Uncoalesced 1-byte global `__ldg(p8_a/b)` inside `S3` replay (`48.5 MiB` flat arrays) stalled `S3` by `+788.6 cyc` and trashed L2, inflating `K32_TOT` by `+1219.6 cyc` (raising SM clock to `2682 MHz` due to memory-stall IPC drop).
  - **Key architectural takeaway**: Moving `PACK8` to global `__ldg` is closed (`PARK`), and per-warp conditional `if (warp_fast)` inside an 8-warp `BAR.SYNC` CTA fails because `CTA time = max(8 warps)`. Any speedup must reduce **every warp's unconditional worst-case work** (especially `V110_BASE_P8HOIST`'s `48× IMAD.WIDE + 16× F2I + 28× I2FP` in `tri_end` and `1,296 cyc` `BAR.SYNC` warp skew).

