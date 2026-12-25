# V111 Proposal: Universal 32-bit `I32_END` + `128×64` 2× B-Reuse (`B2X_128x64`) + `E5M2_DB2CTA` (`1 BAR.SYNC` + Cliff-Free `HOIST=2`)

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Break past the V106–V110 ceiling (`6.75–6.81 scan_TMAC/s` @ 175 W, `7.09–7.20` iso-clock) with **100% unconditional, zero-warp-divergence structural improvements** directly targeting the two largest bottlenecks exposed by V110's SASS & X-Ray audit:
  1. `tri_end_ctrl` (`48× IMAD.WIDE` + `32× I2FP` + `16× IMAD(nrc)` + `16× LOP3` on the 69%-saturated INT32/XU pipe while the 128-wide FP32 pipe sits at <3% utilization),
  2. `S0_Stage` (`1,418 cyc`) + `BAR.SYNC #2` warp-skew (`1,296 cyc`) = `33.7%` of runtime, plus `25×` repeated reads of the `220 MiB` `B` matrix from GDDR6X and `61.5%` B-side SMEM reads (`8× LDS.128` + `16× LDSM`).
- **Baseline promotion policy**:
  - **`V111_BASE_P8HOIST` (`= verbatim V106_SPREAD_P8HOIST`, retained 175 W champion)** is the primary `+0.00%` baseline across Step 2 ABBA, Step 2B NVML 175 W steady-state, Step 3 X-Ray, and default live mining arm until RTX 4070 SUPER hardware results prove a new champion.
  - `V111_AHEAD3CTA` is retained as the 245 W iso-clock comparator.
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V111` (`V111_BASE_P8HOIST` primary baseline + `V111_I32_END` + `V111_B2X_128x64` + `V111_E5M2_DB2CTA`, plus `V111_AHEAD3CTA` comparator and `CTRL_319` oracle).
- **Classification**:
  - `V111_I32_END`: `NEW_MECHANISM` (`A09/E01`) — universal Pearl V4 32-bit `tri_end` reduction (`S32 = shf.r.wrap(15360·hi + lo, e) - neg_j`, `cvt.rz.f32.s32(S32) * __uint_as_float((e - 25u) << 23)`), eliminating `32× IMAD.WIDE`, `16× I2FP` (`-50%` XU), `16× IMAD(nrc)`, and `16× LOP3(v&nrc)` unconditionally on all 8 warps at `3 CTAs/SM` (`80 regs`, `24,960 B`).
  - `V111_B2X_128x64`: `COMBINATION` (`A10/E02/E03`) — `128×64` CTA (`2× A` + `1× B` = `37,440 B` SMEM, `2 CTAs/SM` leaving `25.5 KiB` L1, `<=128 regs`, `13×1` B-reuse snake: `12` full `128×64` + `1` half tail `64×64` = `4%` tail), sharing `B` GDDR6X loads (`-48%` DRAM traffic), `B` `LDSM` (`-50%`), `bp0/bp1` `LDS.128` (`-50%`), and `BAR.SYNC` (`-50%` per MAC) across two vertical `64×64` A halves, fused with `I32_END`.
  - `V111_E5M2_DB2CTA`: `COMBINATION` (`A10/E02/E04`) — `V106` E5M2 + single-site fallback + `PACK8_V106` + `I32_END` + cliff-free `HOIST=2` (`10 LDS.128`, `<=128 regs`) + race-free 2-stage dynamic SMEM double buffering (`49,920 B`, `2 CTAs/SM`, **1 `BAR.SYNC`/K32**, 100% overlapped `S0_Stage`).
- **Closest historical attempts and why their bottlenecks are directly resolved**:
  1. **`V102_END`** (`cd6a8e4f`, PARK `-2.16%`): Replaced `tri_end_ctrl` using `POPC` + serial carry chain (`S3d +547 cyc`, quarter-rate XU contention). `V111_I32_END` uses **0 `POPC`**, cuts XU `I2FP` in half (`32 → 16`), cuts `IMAD.WIDE` (`48 → 16`), eliminates `nrc` and `v & nrc`, and offloads scaling to the idle 128-wide FP32 `FMUL` pipe.
  2. **`V110_FAST_S3`** (`e9544138`, PARK `-2.98%`): Cut all 4 stages (`-225.6 cyc` avg) but failed because per-warp `if (warp_fast)` caused `max_8` CTA stall at `BAR.SYNC #2` (`+336.8 cyc` gap). All three V111 arms are **100% unconditional across all 8 warps** (zero warp divergence).
  3. **`V40/V42`** (`CRT3` CTA tiling) & **`V103_DB2CTA` / `V103_E5M2_DB2CTA`** (`96888fb9`, PARK): `V103_E5M2_DB2CTA` failed due to V103's 8× inlined fallback (`+638 cyc`) + `RAW8` replay and was never tested under the 175 W power wall; `128×64` `2× B`-reuse on `V106` E5M2 + `I32_END` has never been tested in V1–V110.
- **Universal Exactness Proof (`I32_END`)**:
  - For every finite Pearl FP8 byte (`(x & 127) != 127`), `|fixed_fp8(x)| <= 229,376 = 56 * 2^12`, so across all `K = 4096` slices `|prev| <= 4096 * 56^2 = 12,845,056 < 2^24` and `e ∈ [128, 150]`, `s = e - 128 ∈ [0, 22]`.
  - Since `q = 256 * (15360 * hi + lo) - neg_j * 256 * 2^s`, `q_masked / 2^32 = ((D >> s) - neg_j) * 2^(s - 24)` where `D = 15360 * hi + lo`.
  - Even on adversarial all-`0x7e` matrices (`d_raw = 11`, `s >= 11`) or `d_raw = 0` (`ea + eb <= 19`), `|S32| = |(D >> s) - neg_j| <= 947,912,704 < 2^30 < 2^31`, and `|u| = |q >> 32| < 2^24` so `__int2float_rn(u)` is always exact.
  - Because `s ∈ [0, 22]`, `scale = 2^(s - 24) = __uint_as_float((e - 25u) << 23)` is always a positive normal power of 2 (upper bits of `e = mx >> 7` are shifted out since bit 8 of `e` is `0`), so `cvt.rz.f32.s32(S32) * scale` is 100% bit-identical to `tri_end_ctrl` (verified `0/500,000` mismatches across all `e ∈ [128, 150]`, including `0`, negatives, and boundary values).
- **Falsification / reject gates**:
  - Static SM89 `-O3` SASS audit: `0 spill`, `0 LDL/STL`, exact occupancy (`3/3/2/2/3 CTAs/SM`), `0 SGXT`, `PRMT <= 16`, L0 I-Cache hot loop `< 16 KiB` (explicitly audited on every production arm), verified `IMAD.WIDE` & `I2FP` reduction on `I32_END`.
  - Step 1 exactness: `32,000/32,000` tiles `diff_words = 0`, `hits == ref_hits`, `nodig_hits == ref_hits` vs `CTRL_319` + `16/16` CPU scalar oracle (including adversarial stress rows).
  - Step 2 & Step 2B: Report iso-clock ABBA and 175 W steady-state NVML (`TMAC/s`, `SM_MHz`, `Power_W`, `TMAC/W`) for every arm vs `V111_BASE_P8HOIST`; park any arm that fails to beat baseline.

## Measured Results (RTX 4070 SUPER SM89)

- Pending local SM89 SASS audit, Windows CI build, and user RTX 4070 SUPER `--v111-bench 0` execution.
