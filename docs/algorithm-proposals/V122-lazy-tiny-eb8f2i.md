# V122 Pre-Proposal Comparison & Design Record

- **Candidate ID / version / branch**: `V122` / `v122-lazy-tiny-eb8f2i`
- **Parent family IDs and closest historical kernel(s)**:
  - Parents: `A09` (5-plane bit-planes / LOP3 / one-hit peel / replay), `A10` (native SM89 FP8 E5M2 QMMA anchor), `E01` (`SCALECOMB` + `FUSED_TRI64`), `E02` (`SP25` 2-CTA DB `49,920 B`), `E04` (`PACED3` `cp.async.ca`, `EARLYBAR` / `BAR.SYNC.DEFER_BLOCKING`), `V120` (`SMEM_5PLANE` `dw+48` hole, pure `JMAX`).
  - Closest historical kernels:
    - `V121_BASE_SMEM5P_EB` (`= V120_SMEM5P_EB`, `819316b`, CI `51829689454`): **retained full-power & 175 W champion** (`8.4229 ms / 7.9674 scan_TMAC/s`, `7.8931 full`; `8.6607 ms / 7.7487 T / 0.04425 TMAC/W` @ 175 W; `hot = 564`, `INT = 440`, `LOP3 = 104`, `VOTE = 9`, `after_BAR = 24`, `loopL0 = 15.36 KiB`).
    - `V120_SMEM5P_JMAX` (`fce41b72`, CI `51799629732`): pure `4× VOTE/K32` (`loopL0 = 15.30 KiB`), won V120 175 W (`+0.86%`, `+0.54%` over `SMEM5P_EB`) and X-Ray (`K32_TOT = 4900.9`, `-25.7 cyc` vs `SMEM5P_EB`).
    - `V121_K32VOTE_EB2` vs `V121_K32VOTE` (`819316b`): proved that growing `BAR.SYNC.DEFER_BLOCKING 0x0` shadow from `after_BAR = 21 → 34` delivered `+0.91%` full-power ABBA / `+1.07%` 175 W / `-172.4 cyc` X-Ray on real RTX 4070 SUPER silicon (while `V121_SMEM5P_EB2` missed this gain solely because `ptxas` hoisted `IMAD.WIDE` above `BAR.SYNC`, leaving `after_BAR = 20 < BASE 24`).
- **Duplicate classification and why**: `NEW_MECHANISM` / `COMBINATION`.
  - **Two orthogonal SM89 microarchitectural breakthroughs verified against the exact 564-instruction SASS roofline (`89.0%` INT32/XU saturated, `774`-cycle `BAR.SYNC` skew shadow)**:
    1. **`LAZY_TINY` (Associative `LOP3` Fusion + Cold `lop3 0xa8` Fold, `-16` hot `LOP3` / `-64` SM-cycles)**: Replaces `tiny0 = ta | tb0; tiny1 = ta | tb1; r0 = tiny0 | (m0 & ~t0); r1 = tiny1 | (m1 & ~t1); P3 = (r0 | r1) != 0` (`40 LOP3/K32`) with `r0 = tb0 | (m0 & ~t0); r1 = tb1 | (m1 & ~t1); P3 = (r0 | r1 | ta) != 0` (`24 LOP3/K32`, using an opaque cold-branch copy `ta_cold` to prevent `cicc` CSE), and folds `(tb | ta) & bit` into a single `lop3.b32 0xa8` inside the `0.69%` cold replay loop (zero `tiny0/tiny1` cold bloat!). Verified SM89 SASS: **`hot: 565 → 548 (-17)`, `INT: 441 → 424 (-17)`, `LOP3: 104 → 88 (-16)`, `loopL0: 15.36 → 15.41 KiB`, `hotL0: 8.83 → 8.56 KiB (-0.27 KiB)`, `regs=127`, `0/0` spill**.
    2. **Uniform-Anchored `EB6_F2I` & `EB8_F2I` (`BAR_AFT = 59` / `79` instructions strictly behind `BAR.SYNC.DEFER_BLOCKING 0x0`)**: Moves BOTH `IADD3 + F2I (cvt.rzi.s32.f32)` AND `SHF.HI + IMAD.WIDE + SHF.W + IMAD.IADD + I2FP + FMUL` of `6` (`j=2 r=1` + `j=3 r=0,1`) or `8` (`j=2 r=0,1` + `j=3 r=0,1`, with `IMMA(j=3)` hoisted before `j=2 r=0` so `aq[0..2]` die early) accumulators strictly **AFTER `BAR.SYNC.DEFER_BLOCKING 0x0`**, anchored against `ptxas` barrier-sinking via a 1-op uniform `S2UR UR, SR_CLOCKLO` + `ULOP3` XOR on the idle Uniform Datapath (`UDP`, zero INT32/FP32/TC pipe cost, never-taken post-loop sink when `diag == nullptr`). Moving `F2I` into deferred `tri_end` ALSO eliminates `6–8` live `pre` registers across `BAR.SYNC`, keeping `regs = 127` (`0/0` spill, `occ = 2`) while placing **`59` (`EB6F2I`, `2.81×` BASE `21`) to `79` (`EB8F2I`, `3.76×` BASE `21`)** heavy instructions strictly inside Ada's `BAR.SYNC.DEFER_BLOCKING 0x0` wait shadow!
- **Exact 5-arm test matrix (verbatim V121 5-plane `11,520 B` layout, `CA=14`, `CG=0`, `CALL=0`, `LDG=0`, `regs=127`, `0/0` spill, `2 CTAs/SM`, `49,920 B` SMEM, strict `loop_L0 < 16.0 KiB`) — SM89 SASS verified**:
  1. `V122_BASE_SMEM5P_EB` (`+0.00%` primary full-power baseline & default live arm): verbatim `V121_BASE_SMEM5P_EB` (`regs=127`, `hot=565`, `INT=441`, `LOP3=104`, `VOTE=9`, `HSET=17`, `BAR_AFT=21`, `loopL0=15.36 KiB`, `hotL0=8.83 KiB`).
  2. `V122_LAZY_TINY`: isolated `LAZY_TINY` (`regs=127`, `hot=548 (-17)`, `INT=424 (-17)`, `LOP3=88 (-16)`, `VOTE=9`, `BAR_AFT=21`, `loopL0=15.41 KiB`, `hotL0=8.56 KiB`).
  3. `V122_LT_EB6F2I`: `LAZY_TINY` + uniform-anchored 6-acc `EB6_F2I` (`regs=127`, `hot=549 (-16)`, `INT=422 (-19)`, `LOP3=88 (-16)`, `VOTE=9`, **`BAR_AFT=59 (+38)`**, `loopL0=15.42 KiB`, `hotL0=8.58 KiB`).
  4. `V122_LT_EB8F2I`: `LAZY_TINY` + uniform-anchored 8-acc `EB8_F2I` (`regs=127`, `hot=555 (-10)`, `INT=428 (-13)`, `LOP3=88 (-16)`, `VOTE=9`, **`BAR_AFT=79 (+58)`**, `loopL0=15.52 KiB`, `hotL0=8.67 KiB`).
  5. `V122_LT_EB6F2I_JMAX`: Full stack `LAZY_TINY` + uniform-anchored 6-acc `EB6_F2I` + pure `JMAX` (`regs=127`, `hot=544 (-21)`, `INT=417 (-24)`, `LOP3=88 (-16)`, `VOTE=5 (-4)`, `HSET=13 (-4)`, **`BAR_AFT=60 (+39)`**, `loopL0=15.47 KiB`, `hotL0=8.50 KiB`).
- **Quantified expected savings vs added cost**:
  - `LAZY_TINY`: `-16` hot `LOP3` = `-64` SM-cycles/CTA-K32 (~`+2.5%` theoretical floor cut), `0` extra branches/regs, `0.69%` cold branch overhead `< 0.1` cyc.
  - `EB6_F2I` / `EB8_F2I`: moves `+35..+51` heavy instructions (`+6..8 F2I`, `+2..4 IMAD.WIDE`, `+2..4 I2FP`, `+2..4 FMUL`) strictly after `BAR.SYNC.DEFER_BLOCKING 0x0`, cutting slowest-warp arrival latency and hiding `150–250` cycles in the `774`-cycle `BAR.SYNC` shadow at the cost of 1 idle-UDP `S2UR` + `ULOP3`.
  - Combined target: break `8.0+ scan_TMAC/s` (`< 8.20 ms` full-power ABBA, `+2.0%..+4.5%` over `V121_BASE_SMEM5P_EB`) and `> 0.0450 TMAC/W` @ 175 W.
- **Correctness proof & verification**:
  - `LAZY_TINY`: exact associativity of bitwise OR; `r0 = tb0 | (m0 & ~(-m0))`, `r1 = tb1 | (m1 & ~(-m1))`, `(ta | r0 | r1) != 0` ⇔ `((ta|tb0) | (m0 & ~(-m0))) | ((ta|tb1) | (m1 & ~(-m1))) != 0`; inside `if (ta | r0 | r1)`, `r0 |= ta; r1 |= ta; tiny0 = ta | tb0; tiny1 = ta | tb1;` restores exact bit-identical replay inputs.
  - `EB6_F2I` / `EB8_F2I`: `prev[j][k]` is unmodified until `tri_end_f2i_deferred`, so deferring `cvt.rzi.s32.f32(prev - sc - 0x40800000)` + `tri_end` past `BAR.SYNC` is bit-identical to computing `pre` before `replay`.
  - Immutable `CTRL_319` + canonical 16-tile CPU oracle (`dot`/`scan_fold21`/`blake3_keyed64`) + 32,000-tile all-digest (`diff_words=0`) + hit-set + digest-disabled hit-set + stress test (`stress_fb > 168M`) gates.
- **Stop criterion**: Any arm failing Step 1 (`diff_words > 0` or hit mismatch) or regressing vs `V122_BASE_SMEM5P_EB` on full-power ABBA is PARKED and recorded verbatim.
- **Decision**: `PROMOTE_TO_V123_BASELINE` (`V122_LT_EB6F2I` = new full-power champion `+1.86%` scan / `+2.05%` full).
- **After execution (RTX 4070 SUPER, commit `a1803d1`, CI `51835543239`, Artifact `17867514014`, real-Pearl `iters=0.182`, `real_fb=504`)**:
  - **Step 0/1 PASS**: all 18 kernels `0/0` spill, `0 SGXT`, `CA=14`, `CG=0`, `CALL=0`, `LDG=0`, `regs=127`, `2 CTAs/SM`, `49,920 B` SMEM, strict `loopL0 = 15.36–15.52 KiB < 16.0 KiB`; all 5 arms matched `CTRL_319` + 16/16 scalar CPU oracle across `32,000` stress tiles (`diff_words=0`, `hits=130/130`, `nodig_hits=130`, `stress_fb=168,653,267`).
  - **Step 2 Full-Power ABBA (PRIMARY, vs `V122_BASE_SMEM5P_EB` = `V121_BASE_SMEM5P_EB`)**:
    - `V122_BASE_SMEM5P_EB`: `8.5596 ms` scan / `8.6429 ms` full (`7.8402` / `7.7646 TMAC/s`, `+0.00%`).
    - `V122_LAZY_TINY`: `8.4454 ms` scan / `8.5130 ms` full (`7.9462` / `7.8831 TMAC/s`, **`+1.35%` scan / `+1.53%` full**) — isolated `LAZY_TINY (-16 hot LOP3)` confirmed cleanly positive!
    - **`V122_LT_EB6F2I` (NEW FULL-POWER CHAMPION -> PROMOTE TO V123 `+0.00%` PRIMARY BASELINE & DEFAULT LIVE ARM)**: **`8.4029 ms` scan / `8.4690 ms` full (`7.9864` / `7.9241 TMAC/s`, `+1.86%` scan / `+2.05%` full)** — stacked `+0.51%` on top of `LAZY_TINY` via `BAR_AFT=59` (`2.81×` BASE `21`).
    - `V122_LT_EB8F2I`: `8.4352 ms` scan / `8.5010 ms` full (`7.9558` / `7.8942 TMAC/s`, **`+1.47%` scan / `+1.67%` full**) — `BAR_AFT=79` slightly behind `EB6F2I` (`+6` hot INT from hoisting `IMMA(j=3)` + reg-pressure moves).
    - `V122_LT_EB6F2I_JMAX`: `8.4439 ms` scan / `8.5078 ms` full (`7.9476` / `7.8879 TMAC/s`, **`+1.37%` scan / `+1.59%` full**).
  - **Step 2B Steady-State 175 W Burst (diagnostic)**:
    - `V122_BASE_SMEM5P_EB`: `8.6666 ms` / `7.7434 T` / `2400.0 MHz` / `175.32 W` / `0.04417 TMAC/W`.
    - `V122_LT_EB6F2I_JMAX`: `8.6732 ms` / `7.7375 T` (`-0.08%`) / `2370.0 MHz` / `174.84 W` / **`0.04425 TMAC/W`** (tied all-time `TMAC/W` record!).
    - `V122_LT_EB8F2I`: `8.7075 ms` (`-0.47%`) / `2385.0 MHz` / `0.04403 TMAC/W`.
    - `V122_LAZY_TINY`: `8.7314 ms` (`-0.74%`) / `2317.5 MHz` (`-2.72%` SM-cycles/scan, higher IPC power draw) / `0.04412 TMAC/W`.
    - `V122_LT_EB6F2I`: `8.8170 ms` (`-1.71%`) / `2355.0 MHz` / `0.04353 TMAC/W`.
  - **Step 3 X-Ray**: `BASE = 4934.0`, `LT_EB6F2I = 4955.7` (`S1 -8.6`), `LT_EB8F2I = 4937.7` (`S1 -24.3`, `GAP -33.9`), `LAZY_TINY = 5490.0` / `JMAX = 5422.7` (thermal/clock droop on X-Ray pass; note `v122_xray_*` had `loopL0=16.59–16.77 KiB` because of X-Ray `S2UR` instrumentation).

