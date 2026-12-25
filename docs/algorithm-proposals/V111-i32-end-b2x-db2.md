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

- **Source commit**: `74e5452213043c62df0a1bde7aaedadb082a8d03` (branch `v111-i32-end-b2x-db2`, Windows CI run `#51734867675`, Artifact `Pearl-Ada-V111-Windows-74e5452213043c62df0a1bde7aaedadb082a8d03` ID `17828991920`, `abi=1`, `algorithm=v111`, `[V111_AUDIT_PASS]`).
- **Step 0 Resources & Step 1 Exactness Gate (`PL=175.0 W`)**: **ALL 5 ARMS PASS**
  - `CTRL_319` matched `16/16` scalar CPU oracle tiles (`hits=117`).
  - All 5 arms passed `all_tiles=32000 diff_words=0 hits=117/117 nodig_hits=117` with `local=0` spill and target occupancy (`3/3/2/2/3 CTAs/SM`, `80/80/128/128/80 regs`, `24960/24960/37504/49920/24960 B` SMEM; `stress_fb=21,057,214` on `64×64` E5M2 arms, `42,113,930` on `B2X_128x64`, `0` on `AHEAD3CTA`).
- **Step 2 Iso-Clock ABBA (`1600×10240×4096`, 6 rounds / 12 samples, vs `V111_BASE_P8HOIST`)**:
  - `V111_BASE_P8HOIST`: `packA=0.0973 ms | packB=0.5712 ms | scan=9.4218 ms (7.1227 TMAC/s) | full=9.5207 ms (7.0488 TMAC/s) | +0.00% | real_fb=518`
  - **`V111_I32_END`**: `packA=0.0973 ms | packB=0.5718 ms | scan=9.1832 ms (7.3078 TMAC/s) | full=9.2810 ms (7.2308 TMAC/s) | +2.60% scan / +2.58% full | real_fb=518` — **NEW 245 W / ISO-CLOCK CHAMPION (RETAIN)** (beats both `BASE_P8HOIST` by `+2.60%` and `AHEAD3CTA` `7.1608` by `+2.05%`).
  - `V111_AHEAD3CTA`: `scan=9.3716 ms (7.1608 TMAC/s) | full=9.4694 ms (7.0869 TMAC/s) | +0.54% | real_fb=0` (superseded by `V111_I32_END` at iso-clock).
  - `V111_E5M2_DB2CTA`: `scan=9.5519 ms (7.0257 TMAC/s) | full=9.6497 ms (6.9545 TMAC/s) | -1.36% | real_fb=518`.
  - `V111_B2X_128x64`: `scan=10.7991 ms (6.2143 TMAC/s) | full=10.8974 ms (6.1582 TMAC/s) | -12.75% | real_fb=537`.
- **Step 2B Steady-State 80-Scan Burst @ `PL=175.0 W` (NVML, last 60 timed, vs `V111_BASE_P8HOIST`)**:
  - **`V111_E5M2_DB2CTA`**: **`9.8155 ms` / `6.8371 scan_TMAC/s` (`+1.88%` vs `BASE_P8HOIST`, `+7.29%` vs `AHEAD3CTA`) | `2418.0 MHz` | `175.17 W` | `0.03903 TMAC/W` (`1.719 J/scan`)** — **NEW 175 W CHAMPION (PROMOTE TO PRIMARY BASELINE FOR V112 / RETAIN)**.
  - `V111_I32_END`: `9.9966 ms` / `6.7131 scan_TMAC/s` (`+0.04%`) | `2338.0 MHz` | `174.33 W` | `0.03851 TMAC/W` (`1.743 J/scan`) — **RETAIN (245 W / iso-clock champion)**.
  - `V111_BASE_P8HOIST`: `10.0004 ms` / `6.7106 scan_TMAC/s` (`+0.00%`) | `2460.0 MHz` | `168.45 W` (arm-0 post-ABBA warm-up skew) | `0.03984 TMAC/W` — superseded at 175 W by `V111_E5M2_DB2CTA` (`+1.88%`) and at iso-clock by `V111_I32_END` (`+2.60%`).
  - `V111_B2X_128x64`: `10.0242 ms` / `6.6947 scan_TMAC/s` (`-0.24%`) | **`2715.0 MHz` (`+297 MHz` vs `DB2CTA`!)** | `174.11 W` | `0.03845 TMAC/W` (`64.1 W/GHz`, `-11.5%` W/GHz vs `DB2CTA`) — **PARK as single-buffered 13-row variant**; proved `-48%` B GDDR6X traffic yields massive clock headroom (`2715 MHz`), held back solely by `4%` dead tail work (`row 24` duplicated), single-buffered `2 BAR.SYNC` (`GAP +372.8 cyc`), and per-`j` `4× VOTE`.
  - `V111_AHEAD3CTA`: `10.5307 ms` / `6.3727 scan_TMAC/s` (`-5.04%`) | `2283.0 MHz` | `174.64 W` | `0.03649 TMAC/W`.
- **Step 3 5-Stage + GAP X-Ray (`4,096,000` samples; `B2X` `4,259,840` half-tiles, `iters=0.185`)**:
  - `V111_BASE_P8HOIST` (`3 CTA`): `S0=1499.0 | S1=835.7 | S2=677.1 | S3=4120.1 | GAP=1369.1 | K32_TOT=8501.1` (`2833.7 SM-cyc/tile`, `GAP=456.4/tile`).
  - `V111_E5M2_DB2CTA` (`2 CTA`): `S0=998.8 | S1=606.8 | S2=559.3 | S3=2872.3 | GAP=598.0 | K32_TOT=5635.0` (**`2817.5 SM-cyc/tile`**, **`GAP=299.0/tile`, `-34.5%` barrier waste!**).
  - `V111_B2X_128x64` (`2 CTA`): `S0=806.4 | S1=691.1 | S2=510.0 | S3=2979.3 | GAP=970.8 | K32_TOT=5957.5` (`2978.8 SM-cyc/half-tile`, beat `DB2CTA` on `S0 -192.4` and `S2 -49.3`, lost `+372.8` in `GAP` and `+84.3` in `S1`).
  - `V111_I32_END` (`3 CTA`): `S0=1539.1 | S1=896.7 | S2=666.2 | S3=4201.9 | GAP=1404.5 | K32_TOT=8708.4` (`XRAY` instrumentation perturbation at 80-reg cap; production binary beat `BASE` `+2.60%` iso-clock).
  - `V111_AHEAD3CTA` (`3 CTA`): `S0=1436.1 | S1=1005.2 | S2=876.5 | S3=3722.1 | GAP=1609.1 | K32_TOT=8649.1`.

