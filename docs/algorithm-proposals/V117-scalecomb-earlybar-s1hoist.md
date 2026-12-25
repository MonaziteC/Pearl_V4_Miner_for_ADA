# V117 Proposal: Shared-Scale `0x40800000` Fusion + Explicit Dual-Row Early-BAR + Idle-LSU `S1` Hoist

- **Classification**: `VARIANT` / `COMBINATION` (on top of promoted full-power champion `V116_PACED3_S3OPT2_PEEL` = `8.7875 ms` / `7.6369 scan_TMAC/s` / `7.5812 full_TMAC/s`).
- **Decision**: `APPROVE_FOR_TEST`.
- **Target**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 100 KiB SMEM/SM, `2 CTAs/SM`, `49,920 B` dyn SMEM, 100% `cp.async.ca` with `CG=0`).
- **Primary Baseline Policy**: Full-power / iso-clock champion promoted to `+0.00%` primary baseline and default live mining arm (`V117_BASE_PEEL` = verbatim `V116_PACED3_S3OPT2_PEEL`). `CTRL_319` preserved strictly as immutable Step 1 oracle; `MODE4/18`, `arm63`, `V41/42`, and `F780` untouched.

## Pre-Proposal Anti-Duplication Comparison (Mandatory Registry Check)

Checked against `docs/ALGORITHM_REGISTRY.md` (through V116) and `docs/ALGORITHM_HISTORY_V1_V52.md`:

| Proposed Mechanism | Closest Historical Attempt(s) | Exact Delta | Why Historical Bottleneck Is Addressed | Falsification Criterion |
|---|---|---|---|---|
| **Shared-Scale `0x40800000` (`SCALECOMB`)** | V111–V116 `tri_end_i32_sh` (`sh0 = e0<<23`, `sh1 = mx & 0x7f800000`, `p - sh - 0x34000000`, `sh - 0x0c800000`) | Precomputes `scale0 = (e0<<23) - 0x0c800000` (`1 LEA`) and `scale1 = (e1<<23) - 0x0c800000` (`1 LEA`), computes `pre = cvt.rzi(p - scale - 0x40800000)` (`1 IADD3`), and feeds `scale` directly into `tri_end_i32_sc` (`0` extra insts). Bit-exact mod `2^32` because `mx >= 0` guarantees bit 31 = 0 (`e1<<23 == mx & 0x7f800000`). | V116 SASS proved `p0` emitted `IMAD(-0x800000,-0x34000000) + IMAD.IADD` + separate `LEA(e0, 0xf3800000)` (3 insts) and `p1` emitted `LOP3(0x7f800000) + IADD3 + IADD3` (3 insts). `SCALECOMB` cuts **-17 hot-path insts/K32** (`607 -> ~590`, sub-600 hot loop!) and frees `mx` immediately. | Fails if `V117_SCALECOMB` fails 32,000-tile exact gate, spills, or regresses in full-power ABBA vs `V117_BASE_PEEL`. |
| **Explicit Dual-Row `j=3` `EARLYBAR`** | V116 `PACED3_S3OPT2_PEEL` (where `ptxas` implicitly hoisted `BAR.SYNC` above `j=3 row1 tri_end`, yielding `+2.09%`) | Explicitly splits `j=3` into `a2_tri_pre` (SMEM-touching `pending_pair + s1_peel + replay` for BOTH `row0` and `row1`), immediately executes `cp.async.wait_group 0; __syncthreads();`, and runs ALL 4 `j=3` `tri_end_i32_sc` chains (`row0` + `row1`, 28 pure-register insts) AFTER `BAR.SYNC`. | At `j=3` end, `>40` regs (`aq[0..2]`, `t0..t7`, `ap0/1`, `bp0/1`) are dead, so deferring `row0` `tri_end` adds zero register pressure while pulling the slowest warp's `BAR.SYNC` arrival ~40–60 cycles earlier and overlapping all 4 `tri_end`s with `s+1` `LDSM`. | Fails if regs exceed 128 (`occ < 2`), `L0 >= 16 KiB`, or `V117_SCALECOMB_EARLYBAR` does not beat `V117_SCALECOMB`. |
| **Idle-LSU `S1` Hoist (`S1HOIST`)** | V115 `PACED_EARLY` (`-2.14%`, parked: issued `LDGSTS` at loop `TOP` BEFORE `LDSM`, colliding with `LDSM`) & V116 `S3OPT2` (issued `bp0/1` `LDS.128` after `VOTE.ANY`) | Issues `ap0_h/ap1_h/bp0_c/bp1_c` (`4× LDS.128`) and `issue_p3_a` (`3× LDGSTS` into disjoint `nxt_off`) AFTER all 11 `LDSM` finish and BEFORE `4× mad.lo 241 + 7× HMNMX2 + VOTE.ANY` — inside the 30-inst 100%-idle LSU window during `S1` Tensor Core execution. | Unlike V115 `PACED_EARLY`, zero `LDSM`/`LDGSTS` contention occurs; `4× LDS.128` latency (~25 cyc) is hidden inside `S1` and `nxt_off` DRAM/L2 prefetch starts ~200 cycles earlier without blocking behind `VOTE.ANY`. | Fails if `S0+S1` X-Ray cycles increase or `V117_SCALECOMB_S1HOIST` regresses vs `V117_SCALECOMB`. |

## V117 5-Arm Ablation Matrix (`v117_scan_db2cta<SCALECOMB, EARLYBAR, S1HOIST, COUNT_FB, XRAY>`)

All 5 arms inherit `PACE_MODE=1 (3+3)`, `SP25`, `S3OPT2`, `PEEL (s=0..126 + peeled s=127)`, `100% cp.async.ca (CG=0)`, `49,920 B` dyn SMEM, `2 CTAs/SM`, `local=0`, `L0 < 16 KiB`:

1. **`V117_BASE_PEEL`** (`<false, false, false>`): **PRIMARY `+0.00%` FULL-POWER BASELINE** & default live arm (= verbatim `V116_PACED3_S3OPT2_PEEL`).
2. **`V117_SCALECOMB`** (`<true, false, false>`): Isolates Shared-Scale `0x40800000` (`-17` hot insts/K32).
3. **`V117_SCALECOMB_EARLYBAR`** (`<true, true, false>`): `SCALECOMB` + explicit dual-row `j=3` `tri_end` after `BAR.SYNC`.
4. **`V117_SCALECOMB_S1HOIST`** (`<true, false, true>`): `SCALECOMB` + idle-LSU `S1` hoist (`4× LDS.128` + `issue_p3_a` after `LDSM`, before `VOTE.ANY`).
5. **`V117_FULL_COMBO`** (`<true, true, true>`): Full orthogonal combination (`SCALECOMB` + `EARLYBAR` + `S1HOIST`).

## RTX 4070 SUPER Measured Results (`2a9ba2ce`, CI `#51773032293`, Artifact `17843967376`, `CG=0`)

- **Step 0/1 Exact Gate**: PASS across all 5 arms (`all_tiles=32000`, `diff_words=0`, `hits=119/119`, `nodig_hits=119`, `stress_fb=168652800`, `local=0`, `2 CTAs/SM`, `49,920 B` dyn SMEM).
- **Important Harness Bug Caught**: `scan_v117.cu` accidentally used a wrong synthetic `sample_pearl_fp8` (`5% exp=15`, `30% exp=14` instead of V116's real Pearl distribution `0.4% exp=15`, `20.6% exp=14`), inflating replay `iters` 17× (`3.175` vs V116's `0.187`), inflating `S3` (`4490` vs `2671 cyc`), dropping absolute scan rate to `5.78 T`, and diluting hot-path gains. **Fixed immediately in V118** by restoring verbatim V116 `sample_pearl_fp8`.
- **Step 2 ABBA & Step 2B Burst (even under 17× diluted replay, all 4 candidates monotonically beat `V117_BASE_PEEL`)**:
  - `V117_BASE_PEEL`: `11.6122 ms` (`+0.00%`) | Burst `11.7450 ms` (`+0.00%`, `0.03271 TMAC/W`)
  - `V117_SCALECOMB`: `11.5722 ms` (`+0.35%`) | Burst `11.6967 ms` (`+0.41%`, `K32_TOT -29.1 cyc`)
  - `V117_SCALECOMB_EARLYBAR`: `11.5543 ms` (`+0.50%`) | Burst `11.6227 ms` (`+1.05%`)
  - `V117_SCALECOMB_S1HOIST`: `11.5056 ms` (`+0.93%`) | Burst `11.6029 ms` (`+1.22%`, `S0 -55.3`, `S3 -44.3`, `GAP -74.8`)
  - **`V117_FULL_COMBO`**: **`11.4995 ms` (`+0.98%`) | Burst `11.6016 ms` (`+1.24%`, `2760 MHz`, `173.94 W`, `0.03326 TMAC/W`)** — re-measured on real Pearl data (`iters ~ 0.185`) in V118 alongside the new `-58`-inst `COMPACT_B5` breakthrough.
