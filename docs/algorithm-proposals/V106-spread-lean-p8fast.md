# V106 Proposal: `V105_E5M2_SPREAD` New Champion Baseline + Hot/Cold Split Gate + `PACK8_V106` Single-Shift Replay

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Beat the newly promoted **175 W champion `V105_E5M2_SPREAD`** (`6.6468 scan_TMAC/s`, `2504.0 MHz`, `174.89 W`, `0.03801 TMAC/W`) in unblended steady-state `TMAC/s` and `TMAC/W`, while closing/reversing the iso-clock (`245 W`) gap against `V105_AHEAD3CTA`, preserving bit-exact Pearl V4 arithmetic (`VERIFIER_PIN = c205b5e5737f4ba5a82b37464a9b46d1860519a9`).
- **Baseline promotion policy (mandatory from V106 onward)**:
  - **`V106_BASE_SPREAD` (= verbatim `V105_E5M2_SPREAD`) is the primary `+0.00%` baseline** across Step 2 ABBA, Step 2B NVML steady-state power, and Step 3 X-Ray deltas.
  - `V106_AHEAD3CTA` is retained as the 245 W iso-clock comparator.
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set), not as the primary performance denominator.

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V106` (`V106_BASE_SPREAD` baseline + `V106_SPREAD_LEAN` + `V106_SPREAD_P8FAST` + `V106_SPREAD_P8HOIST`, with `V106_AHEAD3CTA` 245 W comparator and `CTRL_319` oracle).
- **Classification**: `VARIANT` on `V105_E5M2_SPREAD` (A10/A09/E02). No new cryptographic or R240 arithmetic primitive; exact bit-equivalent encoding and hot/cold gate refactoring.
- **Closest historical attempts and measured bottlenecks**:
  1. **`V105_E5M2_SPREAD`** (`02c2db09`, RTX 4070 SUPER @ `175.0 W`): **Current 175 W champion** (`6.6468 scan_TMAC/s`, `2504 MHz`, `0.03801 TMAC/W`, `+3.77%` vs `V105_AHEAD3CTA`, `real_fb=15`). However, comparing V105 X-Ray (`K32_TOT = +114.9 cyc` vs `AHEAD3CTA`) against V104's `V104_E5M2_SFB` (`K32_TOT = -235.0 cyc` vs `AHEAD3CTA`) exposed **`~350 cyc/K32` of self-inflicted overhead** inside V105:
     - Hot-path 8× `pair_mx_e5m2` before `j=0` recomputed `prmt/cut/abs/max` already done inside `a2_tri`, costing **`+128.3 cyc` in `S1`** (`-239.6` vs V104's `-367.9`).
     - `HOIST_AP=true` pinned 5 extra long-lived registers (`ap0_h` + `ta0_h`) alongside `t0..t7` (8 regs), costing **`+157.2 cyc` in `S3`** (`+345.4` vs V104's `+188.2`).
  2. **`V104_E5M2_SFB`** (`910998c1`): Proved `-235.0 cyc/K32` cycle advantage over `AHEAD3CTA` with `m_tops < 0x3c00` and `HOIST_AP=false`, but lacked cold `|P| < 0x4280` pruning (`real_fb=513`) and used 17-instruction `PACK8` replay with 2× `SHF.L`.
- **Exact mathematical and scheduling delta in V106**:
  1. **Lean `m_tops < 0x3c00` Gate (`V106_SPREAD_LEAN`)**:
     - Replaces the 8× hot `pair_mx_e5m2` (`prmt/cut/abs/max`) before `j=0` with ONLY `7× min_f16x2(t0..t7) < 0x3c00` + `1× VOTE.ANY` (`-24` to `-60` K32 loop SASS instructions vs `V106_BASE_SPREAD`, keeping all production arms in `14.45–15.02 KiB` well inside SM89's 16 KiB L0 I-Cache). On Pearl distribution, `m_tops < 0x3c00` fires on only `~513 / 2.1B` pairs (`~20 ns` total across a `10 ms` scan).
     - Local audit rejected adding an unrolled 16-way `|prev| < 0x4280` cold mask because it inflated `V106_SPREAD_LEAN` to `1026 insts (16.03 KiB >= 16 KiB L0 I-Cache)`.
  2. **Unpin `HOIST_AP` on E5M2 (`V106_SPREAD_LEAN` & `V106_SPREAD_P8FAST`, A/B-tested by `V106_SPREAD_P8HOIST`)**:
     - Frees 5 long-lived registers alongside `t0..t7` to recover `S3` scheduling ILP (`~-157 cyc` observed between V104 and V105).
  3. **`PACK8_V106 = (ea << 4) | ma` + Single-Shift Replay + Live `tiny/sign` Bitmask Reuse (`V106_SPREAD_P8FAST`)**:
     - Pre-encode `ea = exp ? (exp - 1) : 0` (bits 7..4, `0..14`) and `ma = exp ? (8 | mant) : mant` (bits 3..0, `0..15`) in `v106_pack` (identical `11,264 B` panel stride and identical `packA/B` memory traffic).
     - Fallback exponent `d = max(0, exp_a + exp_b - 21)` equals `max(0, ea + eb - 19)` exactly over all 64,516 finite FP8 E4M3 pairs (`err_d = 0`).
     - Replay replaces 17 instructions (2× `setp.ge`, 4× predicated `or/add`, 2× `shl`, `mul`, 2× `lop3.and`) with 9 instructions: parallel `ma * mb` and `ea + eb`, single `shl.b32 p, p, sh`, and `tiny`/`neg` extracted directly from already-live `tiny_mask = ta | tb` and `sign_mask = sa ^ sb` via `bit = clear + 1` (`clear = bmsk.clamp(0, idx) = (1<<idx)-1` → `clear + 1 == 1u << idx` for all `idx ∈ [0..31]`), overlapping completely with the two `LDS.U8` loads.
     - Exhaustively verified in Python over all `254 × 254 × 5 = 322,580` finite `(a, b, clip)` tuples: `err_d = 0`, `err_z = 0`.
- **Falsification / reject gates**:
  - Any arm with `diff_words != 0`, `hits != ref_hits`, `local > 0`, `max_blocks_per_sm < 3`, `SGXT > 0`, or `k32_loop_insts >= 1024` is immediately rejected.
  - Any candidate arm failing to beat `V106_BASE_SPREAD` (`V105_E5M2_SPREAD`) by `>= +0.5%` in Step 2B steady-state `scan_TMAC/s` at 175 W (or failing to reduce `K32_TOT` cycles in Step 3 X-Ray) is parked and recorded as a negative result.

## Measured Results (RTX 4070 SUPER SM89)

- Pending Windows CI build and user RTX 4070 SUPER `--v106-bench 0` execution.
