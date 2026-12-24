# V109 Proposal: Lossless `TPACK` Anchor-Top Byte Packing (`8 → 3` Regs) + Dual-Hoist (`10 LDS.128`)

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Beat the retained **175 W champion `V106_SPREAD_P8HOIST`** (`6.7653–6.8035 scan_TMAC/s`, `0.03907–0.03940 TMAC/W`, `171.76–173.95 W` in V108 3-run verification) AND overtake `AHEAD3CTA` at 245 W iso-clock, by **preserving `V106_SPREAD_P8HOIST`'s exact `S1+S2` interleaved schedule and `1× VOTE.ANY` single-site fallback** while **losslessly byte-packing `t2..t7` (6 regs → 3 regs `tp1, tp2, tp3`)** across `j = 0..3`, freeing registers to cut `S3_a2_tri` pressure AND unlock `HOIST=2` (`10 LDS.128`, proven `+42..+59 MHz` 175 W clock boost in V107/V108) without hitting V107's 80-reg scheduling cliff or paying V108's `+312 cyc` `4× VOTE.ANY` / `S1+S2` tax.
- **Baseline promotion policy**:
  - **`V109_BASE_P8HOIST` (= verbatim `V106_SPREAD_P8HOIST`) is the primary `+0.00%` baseline** across Step 2 ABBA, Step 2B NVML steady-state power, and Step 3 X-Ray deltas.
  - `V109_AHEAD3CTA` is retained as the 245 W iso-clock comparator.
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V109` (`V109_BASE_P8HOIST` primary baseline + `V109_TPACK_H1` + `V109_TPACK_H2` + `V109_TPACK_H2_TA`, with `V109_AHEAD3CTA` 245 W comparator and `CTRL_319` oracle).
- **Classification**: `VARIANT` on `V106_SPREAD_P8HOIST` and `V107_HOIST2` (A10/A09/E02). No new cryptographic or R240 arithmetic primitive.
- **Closest historical attempts and measured bottlenecks**:
  1. **`V106_SPREAD_P8HOIST`** (`f766260b`, re-verified in V107 `b19b2b94` & V108 `463948b2`): **Retained 175 W champion** (`6.7653–6.8035 scan_TMAC/s`, `0.03907–0.03940 TMAC/W`, `<174 W`). Has the best `S1+S2` (`773.9 + 644.4 = 1418.3 cyc`) and `1× VOTE.ANY`, but holds all 8 `t0..t7` registers live across `j=0..3` (`S3_a2_tri = 3886.4 cyc`, `+256 cyc` worse than `AHEAD3CTA`).
  2. **`Astra-TOP8`** (`origin/research` `391b962`, `78730f5`, unverified on GPU): Isolated `V106_SPREAD_P8HOIST` (`HOIST=1`, `13 LDS.128`) late byte-packing trial (`q0..q3` packed after the existing `7× HMNMX2` gate & 8-reg fallback, `939 insts` vs `925`).
  3. **`V107_HOIST2`** (`b19b2b94`, `-1.13%` @ 175 W / `-1.79%` iso-clock — PARK): Proved `HOIST=2` (`10 LDS.128`) boosts 175 W clock by `+54 MHz`, but keeping `t0..t7` (8 regs) + `ap0_h` (4 regs) + `ap1_h` (4 regs) live simultaneously slammed into the 80-reg scheduling cliff.
  4. **`V108_E5M2_AHEAD_H1 / H2`** (`463948b2`, PARK @ 175 W): Proved freeing `t0..t7` slashes `S3_a2_tri` by `-235.0 cyc` and `HOIST=2` lifts 175 W clock by `+42..+59 MHz` (`2444–2469 MHz`), AND `H1` won iso-clock ABBA (`+0.55%..+0.81%`). However, splitting E5M2 into 4 per-`j` steps cost `+170..187 cyc` (`S1`) + `+195..217 cyc` (`S2`) = `+312..388 cyc` `K32_TOT` (`4× VOTE.ANY` + loss of `j=0` IMMA/QMMA overlap), raising `Joules/K32`.
- **Universal Mathematical Invariant & Exact Delta in V109 (`Early-TPACK` + `SWAR 0x44444444` Gate)**:
  - In `encode_e5m2_anchor` (`kernels/ada_v100_kernels.cuh`), every encoded E5M2 byte is nonnegative (`<= 2^{12}` for A, `<= 2^{13}` for B). Hence every `e5m2_qmma` accumulator output satisfies `0.0f <= a[i] <= 32 * 2^{25} = 2^{30}` (`FP32` top byte `b in [0x00, 0x4e]`, MSB bit 7 strictly `0`).
  - Therefore, V106's `prmt.b32 0x7f3b` half-word `h = (b << 8)` ALWAYS has low byte `0x00`, and on the cold fallback path `patched = 0x2800u + (d_raw << 10) = ((0x28u + (d_raw << 2)) << 8)` likewise has low byte `0x00`.
  - **Early-TPACK (`8 → 4` regs across `S1 + S2 + fallback + S3`)**: Instead of keeping `t0..t7` (8 regs) alive through `S1`, `S2`, `7× HMNMX2`, and an 8-reg fallback (which spilled `V109_TPACK_H2_fb` in early draft `1fd913c`), V109 packs all 4 nonnegative top bytes immediately after each `e5m2_qmma` into `tp0..tp3` (4 regs total) via `prmt.b32` (`0x0073` / `0x5410`), and uses a compact 4-reg bytewise cold fallback (`patch_all_tp_once`), eliminating all spills at full `-O3`.
  - **Universal SWAR `0x44444444` Gate**: Since `b in [0x00, 0x4e]`, `b + 0x44 <= 0x92 < 0x100` NEVER carries across bytes, and `((b + 0x44) & 0x80) == 0` iff `b < 0x3c` (iff `h < 0x3c00` in FP16). Thus `(tp0+0x44444444) & (tp1+0x44444444) & (tp2+0x44444444) & (tp3+0x44444444) & 0x80808080 != 0x80808080` replaces all `7× HMNMX2 + HSETP2 + PLOP3` FP16 gate ops with pure integer ALU and shrinks `V109_TPACK_H2` to **922 K32-loop insts** (fewer than `V109_BASE_P8HOIST`'s 925!).
- **Controlled A/B Arms**:
  1. `V109_BASE_P8HOIST`: Primary `+0.00%` baseline (`V106_SPREAD_P8HOIST`, `8 regs t0..t7`, `HOIST=1`, `13 LDS.128`, `VOTE=1`, default live arm until a new champion is verified on GPU).
  2. `V109_TPACK_H1`: `Early-TPACK (tp0..tp3)` + `SWAR 0x44444444` + `HOIST=1` (`13 LDS.128`, `VOTE=1`) — isolates pure Early-TPACK + SWAR relief on `S1+S2+S3`.
  3. `V109_TPACK_H2`: `Early-TPACK (tp0..tp3)` + `SWAR 0x44444444` + eager `HOIST=2` (`10 LDS.128`, `VOTE=1`, `ap0_h + ap1_h` hoisted before `j=0`) — unlocks `+45..+59 MHz` 175 W clock boost at `922` K32 insts (`0` spill at `-O3`).
  4. `V109_TPACK_H2_TA`: `Early-TPACK (tp0..tp3)` + `SWAR 0x44444444` + lazy `HOIST=2` (`ap1_h` & `ta1_h` hoisted at `j=0` second half, `10 LDS.128`, `VOTE=1`) — tests lower `j=0` first-half live-reg pressure.
  5. `V109_AHEAD3CTA`: Retained 245 W iso-clock comparator (`0 fb`).
- **Falsification / reject gates**:
  - Any arm with `diff_words != 0`, `hits != ref_hits`, `local > 0`, `max_blocks_per_sm < 3`, `SGXT > 0`, `VOTE != 1` (for E5M2 arms), or `k32_loop_insts >= 1024` is immediately rejected.
  - Any candidate failing to beat `V109_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) in Step 2B steady-state 175 W `scan_TMAC/s` (or Step 2 iso-clock) is parked and recorded as a negative result.

## Measured Results (RTX 4070 SUPER SM89 — 3 Consecutive Runs)

- **Build**: `v109-tpack-hoist2` @ `7335daa89431fe18e90b82aa2f271786f6ff2011`, Windows CI Run `51549081615` (all-green at full `-O3`), Artifact `Pearl-Ada-V109-Windows-7335daa89431fe18e90b82aa2f271786f6ff2011` (ID `17751659772`, `fp8-payload.dll` SHA256 `411ac28dcc3ae062ec136357d21e248f712753023541d800cb2c4e17da44ff56`).
- **Step 0 & Step 1 (all 3 runs)**: **PASS** — all 16 kernels `sm=89`, `0 spill`, `0 LDL/STL`, `3 CTAs/SM`, `<16 KiB` L0 I-Cache (`V109_TPACK_H2` & `H2_TA` = `922` K32 insts / `14.41 KiB` < BASE `925`); `CTRL_319` matched `16/16` CPU oracle tiles (`hits=162`), all 5 arms `32,000/32,000` tiles `diff_words=0`, `hits=162/162`, `stress_fb=21,054,263`, `real_fb=459`. Early-TPACK + universal SWAR `0x44444444` gate + 4-reg cold fallback proved 100% bit-exact.
- **Step 2 Iso-Clock ABBA (`1600×10240×4096`, 3-run mean vs `V109_BASE_P8HOIST`)**:
  - **`V109_BASE_P8HOIST`**: `9.4336 / 9.4633 / 9.4874 ms` (mean **`7.0929 scan_TMAC/s`**, `+0.00%` — **RETAINED**)
  - `V109_AHEAD3CTA`: `9.4761 / 9.4413 / 9.4853 ms` (mean `7.0883`, `-0.07%`)
  - `V109_TPACK_H2`: `9.7075 / 9.6430 / 9.6686 ms` (mean `6.9378`, **`-2.18%`** — **PARK**)
  - `V109_TPACK_H1`: `9.7316 / 9.7418 / 9.8007 ms` (mean `6.8774`, **`-3.04%`** — **PARK**)
  - `V109_TPACK_H2_TA`: `9.7725 / 9.7137 / 9.8079 ms` (mean `6.8727`, **`-3.11%`** — **PARK**)
- **Step 2B Steady-State @ `PL=175.0 W` (NVML, 3-run mean vs `V109_BASE_P8HOIST`)**:
  - **`V109_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`)**: `6.8858 / 6.7393 / 6.8127` (mean **`6.8126 scan_TMAC/s`**, `2431.7 MHz`, **`171.72 W`**, **`0.03968 TMAC/W`**, peaking at `0.04010 TMAC/W` — **RETAINED CHAMPION**, `+4.62%` vs `AHEAD3CTA`)
  - `V109_TPACK_H2_TA`: `6.7298 / 6.7833 / 6.6991` (mean `6.7374`, **`-1.09%`**, **`2516.0 MHz (+84 MHz)`**, `174.91 W`, `0.03852 TMAC/W` — **PARK**)
  - `V109_TPACK_H2`: `6.6860 / 6.7493 / 6.6957` (mean `6.7103`, **`-1.49%`**, `2451.7 MHz`, `174.79 W`, `0.03839 TMAC/W` — **PARK**)
  - `V109_TPACK_H1`: `6.6960 / 6.7208 / 6.6706` (mean `6.6958`, **`-1.71%`**, `2468.7 MHz`, `174.50 W`, `0.03837 TMAC/W` — **PARK**)
  - `V109_AHEAD3CTA`: `6.4926 / 6.4949 / 6.5051` (mean `6.4975`, `-4.62%`, `2335.7 MHz`, `174.95 W`, `0.03714 TMAC/W`)
- **Root-Cause Findings (SASS + NVML)**:
  1. `V109_TPACK_H1` vs `V109_BASE_P8HOIST` (identical `HOIST=1` / `13 LDS.128`) shifted `7× HMNMX2` off the mostly-idle FP16 pipe (`15 → 8`) and added **`+12 PRMT + 4 IADD3 + 4 LOP3 = +20` INT/ALU/SHF instructions** (`PRMT: 16 → 28`) onto the 100%-saturated INT/ALU pipe (`644 / 925 = 70%` of K32), costing `-3.04%` iso-clock and `-4.5%` `TMAC/W` — closing byte-packing `TPACK` / `Astra-TOP8`-style `PRMT` compression on Ada SM89.
  2. `V109_TPACK_H2` beat `H1` by `+0.88%` iso-clock and `H2_TA` reached **`2516 MHz` (`+84 MHz` over BASE)**, confirming again that cutting `LDS.128` (`13 → 10`) unlocks massive 175 W clock headroom whenever register relief does NOT tax the INT/ALU (`PRMT`) pipe.
  3. **Decision**: **PARK** all `TPACK` byte-packing arms (`V109_TPACK_H1`, `H2`, `H2_TA`); **RETAIN** `V106_SPREAD_P8HOIST` (`V109_BASE_P8HOIST`) as primary 175 W champion (`6.8126 scan_TMAC/s`, `0.03968 TMAC/W`).
