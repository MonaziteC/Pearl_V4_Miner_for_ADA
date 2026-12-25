# V118 Proposal: Prepacked `(N, cross, tiny, signs)` + FP32-Pipe `any_d0` Warp Gate (`COMPACT_B5`, `-58` Hot INT32/ALU Insts/K32)

- **Classification**: `NEW_MECHANISM` / `COMBINATION` (bit-exact B5 plane re-encoding `(N, cross, tiny, signs)` + FP32-pipe `FMNMX` `any_d0` warp gate + 256/256-proven SMEM `PACK8` cold `Dp` recovery, stacked on V117 `SCALECOMB + EARLYBAR + S1HOIST` and promoted V116 champion `V116_PACED3_S3OPT2_PEEL`).
- **Decision**: `APPROVE_FOR_TEST`.
- **Target**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 100 KiB SMEM/SM, `2 CTAs/SM`, `49,920 B` dyn SMEM, 100% `cp.async.ca` with `CG=0`).
- **Primary Baseline & Harness Fix**:
  - `V118_BASE_PEEL` (`+0.00%` primary baseline & default live arm) = verbatim `V116_PACED3_S3OPT2_PEEL` (`8.7875 ms / 7.6369 scan / 7.5812 full`).
  - Restores **verbatim V116 `sample_pearl_fp8`** (`iters ~ 0.185`), fixing V117's `iters = 3.175` synthetic distribution bug.
  - Preserves `CTRL_319` as immutable Step 1 oracle; `arm63`, `MODE4/18`, `V41/42`, and `F780` untouched.

## Roofline Diagnosis (Why V118 Targets `-80` to `-100` Hot INT32 Insts/K32)

On RTX 4070 SUPER (SM89), each sub-core has **16 INT32 ALU units** (`2` cycles/warp-inst) and **32 FP32 units** (`1` cycle/warp-inst):
- `V116_PACED3_S3OPT2_PEEL` executes `~511` INT32/ALU warp-instructions per K32 → `511 × 2 warps/sub-core × 2 cyc = 2,044 SM cycles/CTA-K32` = **`84.4%` of the measured `2,422 SM cycles` wall-clock time** (`8.7875 ms`), while Tensor Cores (`22%`) and the 32-wide FP32 pipe (`3%`, only `16 FMUL`/K32!) are mostly idle.
- Bit-exact Pearl V4 simulation (`1,048,576` lanes, verified `iters = 0.184` matching GPU X-Ray `0.187`) proved:
  - `e0` (`|prev| >= 0x48800000` = `262,144.0f`): **`0.00%` of lanes, `100.00%` of warp-K32s FALSE**.
  - `d0` (`|prev| >= 0x47000000` = `32,768.0f`): **`0.04%` of lanes (`97.41%` of warp-pairs, `84.86%` of entire warp-K32s FALSE)**.

## Pre-Proposal Anti-Duplication Comparison (Mandatory Registry Check)

Checked against `docs/ALGORITHM_REGISTRY.md` (through V117) and `docs/ALGORITHM_HISTORY_V1_V52.md`:

| Proposed Mechanism | Closest Historical Attempt(s) | Exact Delta | Why Historical Bottleneck Is Addressed | Falsification Criterion |
|---|---|---|---|---|
| **Prepacked `(N, cross, tiny, signs)` + FP32-Pipe `d0` Gate Fused into Existing Replay Guard + `__noinline__` SMEM `PACK8` Cold `Dp` Recovery (`COMPACT_B5`)** | V79/V100–V117 `(N, Dp, Y, signs)` B5 classifier (`104` insts/K32 + `10` `ta/tb` `LOP3`); V110 `FAST_S3` (`-2.98%`, parked: duplicated whole loop and suffered `BAR.SYNC` warp skew on `15%+` slow warps) | (1) Re-encodes 16-B `ExpPlanes` as `(N, cross=Dp&Y, tiny=~Dp&Y, signs)` (`0` extra SMEM/global bytes), eliminating all `10` `ta/tb` `LOP3` and `16` `@!d LOP3 0x80`. (2) Computes per-thread `d0_flag = (max_16(|prev|) >= 32768.0f)` using `15× FMNMX + 1× FSETP` on the **97%-idle 32-wide FP32 pipe** (`0` `VOTE`, `0` INT32 insts!, true on `0.64%` of threads). (3) Fuses `d0_flag` into the **existing** replay guard via 3-input `LOP3 0xfe` (`r0 \| r1 \| d0_flag`) — **`+0` extra hot `BRA`, `+0` extra `LOP3`, `+0` `SHF`** — proved universally bit-exact because `m_fast ⊆ m_exact` and `m_fast & tiny == 0`. (4) Cold `d0`/`e0` fixup (`0.04%` lanes) calls single `__noinline__ patch_d0_pair_cold` (`0` stack/spill, SMEM `PACK8` `dp_rec` exhaustively proven 256/256 zero-error), cutting dynamic hot INT/ALU insts/K32 from **`507 → 434` (`-73`, `-14.4%` vs `V118_BASE_PEEL`)** and shrinking `hot_L0` from `9.56 → 8.73 KiB`. | Directly attacks the 84.4%-saturated 16-wide INT32 issue bottleneck by cutting **`-73` dynamic hot INT/ALU insts/K32** (`-50 LOP3`, `-16 HSETP2`, `-8 IMAD`, `-8 IADD3`), offloading `d0` detection to the 97%-idle FP32 pipe, with zero extra SMEM, zero extra hot `BRA`, and zero CTA `BAR.SYNC` skew. | Fails if any of 32,000 stress tiles differs (`diff_words != 0`), spills (`local > 0`), `occ < 2`, `L0 >= 16 KiB`, or `V118_COMPACT_B5*` fails to beat `V118_BASE_PEEL` and `V118_V117_COMBO` in full-power ABBA on real Pearl data. |

## V118 5-Arm Matrix

All 5 arms run on verbatim V116 real Pearl data (`iters ~ 0.185`), `2 CTAs/SM`, `49,920 B` dyn SMEM, `100% cp.async.ca (CG=0)`:

1. **`V118_BASE_PEEL`** (`+0.00%` PRIMARY FULL-POWER BASELINE & default live arm): verbatim `V116_PACED3_S3OPT2_PEEL` (`(N, Dp, Y, signs)` packer `v118_pack_orig`).
2. **`V118_V117_COMBO`**: verbatim `V117_FULL_COMBO` (`SCALECOMB + EARLYBAR + S1HOIST`, `v118_pack_orig`) — true unfiltered real-Pearl measurement of V117.
3. **`V118_COMPACT_B5`**: `SCALECOMB + COMPACT_B5` (`(N, cross, tiny, signs)` packer `v118_pack_cb5`, FP32-pipe `any_d0`, per-pair cold `Dp` fixup).
4. **`V118_COMPACT_B5_S1H`**: `SCALECOMB + S1HOIST + COMPACT_B5` (`v118_pack_cb5`, `EARLYBAR=false`).
5. **`V118_COMPACT_B5_COMBO`**: `SCALECOMB + EARLYBAR + S1HOIST + COMPACT_B5` (full 4-layer orthogonal stack).
