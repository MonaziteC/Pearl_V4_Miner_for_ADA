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
  2. **`V107_HOIST2`** (`b19b2b94`, `-1.13%` @ 175 W / `-1.79%` iso-clock — PARK): Proved `HOIST=2` (`10 LDS.128`) boosts 175 W clock by `+54 MHz`, but keeping `t0..t7` (8 regs) + `ap0_h` (4 regs) + `ap1_h` (4 regs) live simultaneously slammed into the 80-reg scheduling cliff.
  3. **`V108_E5M2_AHEAD_H1 / H2`** (`463948b2`, PARK @ 175 W): Proved freeing `t0..t7` slashes `S3_a2_tri` by `-235.0 cyc` and `HOIST=2` lifts 175 W clock by `+42..+59 MHz` (`2444–2469 MHz`), AND `H1` won iso-clock ABBA (`+0.55%..+0.81%`). However, splitting E5M2 into 4 per-`j` steps cost `+170..187 cyc` (`S1`) + `+195..217 cyc` (`S2`) = `+312..388 cyc` `K32_TOT` (`4× VOTE.ANY` + loss of `j=0` IMMA/QMMA overlap), raising `Joules/K32`.
- **Mathematical Invariant & Exact Delta in V109 (`TPACK`)**:
  - In `encode_e5m2_anchor` (`kernels/ada_v100_kernels.cuh`), every encoded E5M2 byte has sign bit `0` (`>= 0`). Thus all `e5m2_qmma` outputs `a[0..3] >= 0.0f`.
  - Consequently, `prmt.b32 p, a0, a1, 0x7f3b` writes `sign_ext(a0[31]) = 0x00` to byte 0 and `sign_ext(a1[31]) = 0x00` to byte 2.
  - On the cold fallback path, `patched = 0x2800u + (d_raw << 10)` (`d_raw >= 0`) likewise has low byte `0x00`.
  - Therefore, **all 16 anchor half-words in `t0..t7` have low byte identically `0x00`**.
  - Immediately after the single-site `VOTE.ANY` fallback (`j=0` consumes `t0, t1` directly), `t2..t7` (6 regs) are losslessly byte-packed into **3 registers (`tp1, tp2, tp3`)** via `prmt.b32 tp, p_lo, p_hi, 0x7531` (3 full-rate ALU instructions), and unpacked lazily per-`j` (`pair0` before first `a2_tri`, `pair1` before second `a2_tri`) via `prmt.b32 pair0, tp, 0, 0x1404` and `prmt.b32 pair1, tp, 0, 0x3424` (6 full-rate ALU instructions).
  - **Net effect**: `S1+S2` interleaved schedule is **100% preserved** (`VOTE=1`, single cold fallback site), while peak live anchor registers across `j=0..3` drop by **3–5 registers** (6→3 packed regs, `t0..t1` dead after `j=0`).
- **Controlled A/B Arms**:
  1. `V109_BASE_P8HOIST`: Primary `+0.00%` baseline (`V106_SPREAD_P8HOIST`, `8 regs t0..t7`, `HOIST=1`, `13 LDS.128`, `VOTE=1`).
  2. `V109_TPACK_H1`: `TPACK` + `HOIST=1` (`13 LDS.128`, `VOTE=1`) — isolates pure `TPACK` register relief on `S3_a2_tri`.
  3. `V109_TPACK_H2`: `TPACK` + `HOIST=2` (`10 LDS.128`, `VOTE=1`, `ap0_h + ap1_h` hoisted, `ta` rematerialized via `lop3.b32 0x30`) — unlocks `+45..+59 MHz` 175 W clock boost without V107's reg cliff or V108's `S1+S2` tax.
  4. `V109_TPACK_H2_TA`: `TPACK` + `HOIST=2` (`10 LDS.128`, `VOTE=1`, `ap0_h + ap1_h + ta0_h + ta1_h` hoisted) — A/B test of 2 extra live regs vs 6 fewer `LOP3`.
  5. `V109_AHEAD3CTA`: Retained 245 W iso-clock comparator (`0 fb`).
- **Falsification / reject gates**:
  - Any arm with `diff_words != 0`, `hits != ref_hits`, `local > 0`, `max_blocks_per_sm < 3`, `SGXT > 0`, `VOTE != 1` (for E5M2 arms), or `k32_loop_insts >= 1024` is immediately rejected.
  - Any candidate failing to beat `V109_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) in Step 2B steady-state 175 W `scan_TMAC/s` (or Step 2 iso-clock) is parked and recorded as a negative result.

## Measured Results (RTX 4070 SUPER SM89)

- Pending Windows CI build and user RTX 4070 SUPER `--v109-bench 0` execution.
