# V119 Proposal: Zero-CALL Fused `TRI64` (`-16`) + `NO_E0` (`-24`, 23.4σ) + Inline L2-Resident `Dp` `COMPACT_B5` (`-89` Hot INT32/ALU Insts/K32, `loop_L0 < 15.5 KiB`)

- **Classification**: `NEW_MECHANISM` / `COMBINATION` (C++ `int64_t` `IMAD.WIDE` operand fusion `FUSED_TRI64` + 23.4σ zero-trigger `NO_E0` + inline L2-resident `Dp` buffer eliminating V118's `__noinline__ CALL` & 32-iter `PACK8` loop, stacked with `S1HOIST`-free `SCALECOMB` and `EARLYBAR` on promoted full-power champion `V116_PACED3_S3OPT2_PEEL`).
- **Decision**: `APPROVE_FOR_TEST`.
- **Target**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 100 KiB SMEM/SM, `2 CTAs/SM`, `49,920 B` dyn SMEM, `100% cp.async.ca (CG=0)`, **hard `loop_L0 < 16.0 KiB` & `0` inner-loop `CALL` gates**).
- **Primary Baseline**: `V119_BASE_PEEL` (`+0.00%` primary full-power baseline & default live arm = verbatim `V116_PACED3_S3OPT2_PEEL`, measured `7.3774 ms / 9.0965 scan_TMAC/s / 9.0271 full_TMAC/s` full-power in V118). `CTRL_319` preserved strictly as immutable Step 1 oracle; `arm63`, `MODE4/18`, `V41/42`, and `F780` untouched.

## Roofline & V118 Post-Mortem

- At full boost (`2.94 GHz`), `V118_BASE_PEEL` (`7.3774 ms` = `1,186` sub-core cyc/warp-K32) spends **`1,014` sub-core cyc (`85.5%`)** on its `507` hot INT32/ALU warp-instructions (`2` cyc/warp on SM89's 16-wide INT32 pipe), while the 32-wide FP32 pipe is **`98.7%` idle** (`16 FMUL`/K32).
- V118 proved `V118_V117_COMBO` beats `BASE` by **`+2.13%`** at 175 W (`7.2515` vs `7.1004 T`) while losing `-0.37%` full-power solely due to `S1HOIST`'s `+159.1 cyc` `S1` stall (`S0 -48.6`, `GAP -86.0`).
- V118 `COMPACT_B5` regressed `-51.4%` (`S0 +4080`, `S3 +2080`) for two proven causes: (1) `d0` hits `22.27%` warps / `43.75%` CTAs, so replacing a 2-cyc inline bitmask with a 32-iter `LDS.U8 PACK8` scan inside `__noinline__ CALL.REL.NOINC 0xcc40` (52 KiB away, 8× per slow thread) stalled CTA `BAR.SYNC`; (2) 8× `CALL` pushed `loop_L0` to `16.00–16.03 KiB` (crossing SM89's 16 KiB L0 I-Cache cliff).

## Pre-Proposal Anti-Duplication Comparison (Mandatory Registry Check)

Checked against `docs/ALGORITHM_REGISTRY.md` (through V118) and `docs/ALGORITHM_HISTORY_V1_V52.md`:

| Proposed Mechanism | Closest Historical Attempt(s) | Exact Delta | Why Historical Bottleneck Is Addressed | Falsification Criterion |
|---|---|---|---|---|
| **`FUSED_TRI64` (`int64_t` `IMAD.WIDE` accumulation fusion)** | V111–V118 `tri_end_i32` inline PTX `cvt.s64.s32 + mad.wide.s32` (emitted 3 insts: `IMAD.WIDE(RZ) + IADD3 + LEA.HI.X.SX32` = `48` insts/K32) | Plain C++ `int64_t d = int64_t(high) * 15360LL + int64_t(low)` lets `ptxas` allocate an even-odd register pair and emit **`SHF.R.S32.HI + IMAD.WIDE(..., R_lo)`** (**2 insts instead of 3 = `-16` hot INT32 insts/K32**, verified on `nvcc 12.8` SM89). | Directly cuts `-16` hot INT32 insts/K32 with zero branches, zero extra regs, smaller L0 I-Cache, and 100% bit-exact arithmetic. | Fails if SASS does not drop `16` insts, spills, or fails to beat `V119_BASE_PEEL` in full-power ABBA. |
| **`NO_E0` (23.4σ FP32-pipe `e0` elimination + 3-inst inline register fixup)** | V79–V118 `pending_pair_orig` (`8× HSETP2 e0\|e1 + 16× @e LOP3 0xfe` = `24` dead insts/K32); V118 `COMPACT_B5` (`d0` hit `43.75%` CTAs via `CALL` + `PACK8` loop) | Eliminates ONLY `e0` (`|prev| >= 262,144.0f` = **23.4σ, `0.000000%` of real Pearl lanes/warps/CTAs**!) via idle-FP32 `15× FMNMX + 1× FSETP`, folded into existing replay `LOP3 0xfe`. Cold fixup (Step 1 stress tiles only) uses **already-in-register** `(a.N, a.Dp, b.N, b.Dp)` in 3 inline insts (`0` CALL, `0` `PACK8` loop, `loop_L0 ~ 13.6 KiB`). | Cuts **`-24` hot INT32/ALU insts/K32** (`-56` stacked with `SCALECOMB + FUSED_TRI64`) with **`0.000%` real-Pearl cold trigger** and smaller L0 I-Cache than baseline. | Fails if any of 32,000 stress tiles differs (`diff_words != 0`) or `V119_SC_TRI64_NOE0` fails to beat `V119_BASE_PEEL` and `V119_SC_TRI64`. |
| **`L2DP_CB5` (Inline L2-resident `Dp` buffer for `COMPACT_B5`, zero `CALL`, zero `PACK8` loop)** | V118 `COMPACT_B5` (reconstructed `Dp` via `__noinline__ CALL` + 32-iter SMEM `PACK8` scan; `-51.4%` ABBA) | Stores `Dp` in tiny L2-resident `dp_a` (`800 KiB`) + `dp_b` (`5.0 MiB`) = `5.8 MiB << 48 MiB` L2 (`0` extra SMEM, `SMEM=49,920 B` unchanged). For the `0.06%` `d0` lanes, inline `2× __ldg` recovers `a_dp, b_dp` in ~10 insts with **zero `CALL`**, **zero 32-iter loop**, and **`loop_L0 < 16 KiB`**, cutting **`-89` hot INT32/ALU insts/K32 (`507 → ~418`, `-17.6%`)**. | Eliminates both V118 failure modes (52 KiB `CALL` + 32-iter `LDS.U8` loop + `>16 KiB` L0 overflow) while preserving the full `-89` hot INT32 instruction reduction. | Fails if `loop_L0 >= 16.0 KiB`, spills, fails 32,000-tile stress gate, or fails to beat `V119_SC_TRI64_NOE0` in full-power ABBA. |

## V119 5-Arm Matrix (All `S1HOIST=false`, `0` Inner `CALL`, `loop_L0 < 16 KiB`, `2 CTAs/SM`, `CG=0`)

1. **`V119_BASE_PEEL`** (`+0.00%` PRIMARY FULL-POWER BASELINE & default live arm): verbatim `V116_PACED3_S3OPT2_PEEL` (`507` hot INT/ALU insts/K32).
2. **`V119_SC_TRI64`**: `SCALECOMB (-16)` + `FUSED_TRI64 (-16)` = **`-32` hot INT/ALU insts/K32** (100% branchless, zero cold path).
3. **`V119_SC_TRI64_NOE0`**: `SCALECOMB (-16)` + `FUSED_TRI64 (-16)` + `NO_E0 (-24)` = **`-56` hot INT/ALU insts/K32** (`0.000%` real-Pearl cold trigger, `loop_L0 ~ 13.6 KiB`).
4. **`V119_NOE0_EB`**: `SCALECOMB` + `FUSED_TRI64` + `NO_E0` + `EARLYBAR` (clean `EARLYBAR` without `S1HOIST`).
5. **`V119_L2DP_CB5`**: `SCALECOMB (-16)` + `FUSED_TRI64 (-16)` + `COMPACT_B5 (-58)` + inline L2-resident `Dp` (`__ldg`, `0` CALL, `0` loop) = **`-89` hot INT/ALU insts/K32**.
