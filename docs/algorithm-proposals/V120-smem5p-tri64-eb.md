# V120 Pre-Proposal Comparison & Design Record

- **Candidate ID / version / branch**: `V120` / `v120-smem5p-tri64-eb`
- **Parent family IDs and closest historical kernel(s)**:
  - Parents: `A09` (exponent bit-planes / LOP3 / one-hit peel / replay), `A10` (native SM89 FP8 E5M2 QMMA anchor), `E01` (Split32 / `FUSED_TRI64`), `E02` (`SP25` 2-CTA DB `49,920 B`), `E04` (`PACED3` `cp.async.ca`, `EARLYBAR`).
  - Closest historical kernels:
    - `V119_SC_TRI64` (`kernels/ada_v119_kernels.cuh`, `0545707d`, CI `51793921632`): **new double champion** (`8.4577 ms / 7.9346 scan_TMAC/s`, `+0.84%` full-power ABBA; `8.8221 ms / 7.6069 T / 0.04371 TMAC/W`, `+2.44%` @ 175 W; X-Ray `K32_TOT = 5056.6 (-108.0 cyc)`, `S3 -92.1`, `loopL0 = 14.22 KiB`, `INT = 481`). Promoted to V120 `+0.00%` primary baseline & default live arm (`V120_BASE_TRI64`).
    - `V119_L2DP_CB5` (`0545707d`): parked L2-resident `Dp` (`-15.46%` ABBA, `S0 +622.8 cyc` from L2 `LDG` in `43.75%` CTAs, `iters +0.007` from post-peel `d0` fixup, `loopL0 = 17.44 KiB > 16.0 KiB`).
    - `V119_SC_TRI64_NOE0` (`0545707d`): parked `>16 KiB` `NOE0` (`loopL0 = 16.50 KiB >= 16.0 KiB` L0 set-conflict cliff + `15× FMNMX` `S1 +68.8 cyc`).
- **Duplicate classification and why**: `NEW_MECHANISM` / `COMBINATION`.
  - **Exact architectural discovery**: Inside `dw` (`8,320 B` per stage of the existing `49,920 B` SMEM), `W` occupies `[0..31]` and `S1` occupies `[32..47]` of every 64-byte row group, leaving **`16 B/row` (`[48..63]`, `2,048 B/stage`) completely unused and disjoint**. Moreover, the 6th `cp.async.ca` (`load_s1`) leaves 64 threads per side (`tx & 127 = 64..127`) idle.
  - V120 places the 5th plane `Dp` (`256 B/side`, `STRIDE_5P = 11,520 B`, 128-byte aligned) directly into `dw + s1_map[r] + 16u` via `cp.async.ca.shared.global 4B` on those 64 idle threads (`0` extra SMEM, `0` extra `cp.async` slots/thread, `0` extra pointer registers — reader address is literally `da0/db0 + DELTA_S1 + 16u`!).
  - Resolving `d0/e0` inline inside `pending_pair_5p` via 1-cycle SMEM `LDS.U32` **before** `s1_peel_opt` eliminates **all three V119 failure modes simultaneously**: (1) `0` L2 `LDG` latency (`S0 +623 cyc` gone); (2) `iters = 0.182` unchanged (`+0.000` extra replay); (3) `0` `FMNMX` in `S1`, and strict **`loop_L0 < 16.0 KiB`** enforced across all production kernels.
- **Exact 5-arm test matrix (all `CG=0`, `CALL=0`, `0 spill`, `2 CTAs/SM`, `49,920 B` SMEM, strict `loop_L0 < 16.0 KiB`)**:
  1. `V120_BASE_TRI64` (`+0.00%` primary full-power baseline & default live arm): verbatim `V119_SC_TRI64` (`orig` `11,264 B` packer, `INT = 481`, `loopL0 = 14.22 KiB`).
  2. `V120_TRI64_EB`: `V119_SC_TRI64 + EARLYBAR` (`orig` packer, isolates `EARLYBAR` strictly below `16 KiB` L0).
  3. `V120_SMEM5P`: `SCALECOMB + FUSED_TRI64 + SMEM_5PLANE` (single-`asm` `VOTE.ANY` warp-uniform skip, `3.21%` warps/pair cold SMEM `LDS.U32` `d0/e0`, `0` extra `BSSY`/`BSYNC`, `-33` hot INT32/ALU insts/K32 -> `INT=448`, `loopL0=15.41 KiB < 16.0 KiB`).
  4. `V120_SMEM5P_EB`: `SMEM_5PLANE + EARLYBAR` (stacks `-33` INT32 cut with post-barrier `j=3` `tri_end` overlap, `INT=448`, `loopL0=15.41 KiB < 16.0 KiB`).
  5. `V120_SMEM5P_JMAX`: `SMEM_5PLANE + EARLYBAR + per-j fused max.f16x2 VOTE.ANY` (shares 1 `HMNMX2 + HSETP2 + PLOP3 + VOTE.ANY` across `r=0,1` per `j`, `6.32%` warps/`j`, `regs=125`, `HSET=13 (-12)`, `PRMT=16`, `INT=442 (-39)`, `loopL0 < 15.5 KiB`). *(Note: initial draft `V120_SMEM5P_PRED` zero-branch predicated `@d0 LDS` was abandoned during local SM89 SASS audit because it inflated `INT` from `481 → 498 (+17)` and `LDSH` from `16 → 40 (+24)`.)*
- **Quantified expected savings vs added cost**:
  - `V119_SC_TRI64` executes `481` hot INT32/ALU warp-insts (`1,924 / 2,266 = 84.9%` of SM89 INT32 pipe roof).
  - Cutting `-33` to `-39` hot INT32/ALU insts/K32 (`481 → 448/442`, `-6.9%` to `-8.1%`) with `0` extra `BSSY/BSYNC`, `0` L2 `LDG`, `0` extra replay iters, and strict `loop_L0 < 16.0 KiB` targets `+4%..+7%` full-power ABBA and `+4%..+8%` 175 W steady-state gain; cost is `+2.27%` panel bytes (`11,264 → 11,520 B`, `42.19 MiB < 48 MiB` L2) and `3.21%`/`6.32%` warp-uniform cold SMEM `LDS.U32` (~6–10 cyc amortized).
- **Correctness proof & verification**:
  - Exact 100% bit-equivalence to `pending_pair_orig` verified case-by-case for `(c0, d0, e0) ∈ {000, 100, 110, 111}`; Python exhaustive proof confirmed `W`, `S1`, and `Dp` are 100% disjoint inside `8,320 B` `dw` and `da0/db0 + DELTA_S1 + 16` matches all 64 A rows & 64 B cols.
  - Immutable `CTRL_319` + 16-tile scalar CPU oracle + 32,000-tile all-digest (`diff_words=0`) + hit-set + digest-disabled hit-set + high-magnitude stress test (`stress_fb > 168M`, triggering `d0` & `e0` heavily) gates.
- **Stop criterion**: Any arm failing Step 1 (`diff_words > 0` or hit mismatch) or regressing vs `V120_BASE_TRI64` on full-power ABBA is PARKED and recorded verbatim.
- **Decision**: `APPROVE_FOR_TEST` → **PROMOTE `V120_SMEM5P_EB` TO V121 PRIMARY FULL-POWER BASELINE & DEFAULT LIVE ARM** (`V120_SMEM5P_JMAX` retained as 175 W / X-Ray co-reference).
- **After execution** (RTX 4070 SUPER, `fce41b72`, CI `51799629732`, Artifact `17852829926`, real Pearl dist `iters=0.184`, `CG=0`, `CALL=0`, `LDG=0`, strict `loop_L0 < 16.0 KiB`):
  - **Step 0/1**: ALL 20 kernels `0/0` spill, `0 SGXT`, `2 CTAs/SM`, `49,920 B` SMEM; ALL 5 arms passed `32,000`-tile exact gate (`diff_words=0`, `hits=107/107`, `nodig_hits=107`, `stress_fb=168,653,241`, `real_fb=479`).
  - **Step 2 Full-Power ABBA (PRIMARY, vs `V120_BASE_TRI64` `8.7951 ms / 7.6302 scan_TMAC/s / 7.5786 full`)**:
    - **`V120_SMEM5P_EB`**: **`8.5688 ms` / `7.8317 scan_TMAC/s` (`7.7739 full`, `+2.64%` scan / `+2.58%` full)** — **NEW FULL-POWER CHAMPION (PROMOTED TO V121 PRIMARY BASELINE & DEFAULT LIVE ARM)**!
    - `V120_SMEM5P_JMAX`: **`8.5929 ms` / `7.8098 scan_TMAC/s` (`7.7479 full`, `+2.35%` scan / `+2.23%` full)**.
    - `V120_SMEM5P`: **`8.5985 ms` / `7.8047 scan_TMAC/s` (`7.7470 full`, `+2.29%` scan / `+2.22%` full)**.
    - `V120_TRI64_EB`: `8.8417 ms` (`-0.53%` scan / `-0.55%` full) — `EARLYBAR` hurts on `BASE_TRI64` (`481 INT`) but helps `+0.35%` on `SMEM5P` (`448 INT`)!
  - **Step 2B 175 W Steady-State Burst (vs `V120_BASE_TRI64` `8.8794 ms / 7.5578 T / 0.04255 TMAC/W`)**:
    - **`V120_SMEM5P_JMAX`**: **`8.8038 ms` / `7.6227 scan_TMAC/s` / `0.04370 TMAC/W` (`+0.86%`, `+2.70%` `TMAC/W`)** — 175 W winner!
    - `V120_SMEM5P_EB`: **`8.8515 ms` / `7.5817 T` / `0.04336 TMAC/W` (`+0.32%`)**.
    - `V120_SMEM5P`: `8.9670 ms` (`-0.98%`, `0.04269 TMAC/W`); `V120_TRI64_EB`: `9.0404 ms` (`-1.78%`).
  - **Step 3 X-Ray (`iters=0.184` exact across all 5 arms)**:
    - `V120_BASE_TRI64`: `S0=836.2, S1=553.2, S2=478.3, S3=2539.1, GAP=648.8, K32_TOT=5055.6`.
    - `V120_SMEM5P`: `S0=772.8 (-63.3), S1=547.2 (-6.0), S2=480.2 (+1.9), S3=2569.1 (+30.0), GAP=593.7 (-55.1), K32_TOT=4963.1 (-92.5)`.
    - `V120_SMEM5P_EB`: `S0=774.1 (-62.1), S1=515.8 (-37.4), S2=476.2 (-2.1), S3=2573.6 (+34.5), GAP=586.9 (-61.8), K32_TOT=4926.6 (-129.0)`.
    - **`V120_SMEM5P_JMAX`**: **`S0=781.8 (-54.4), S1=512.7 (-40.5), S2=477.5 (-0.8), S3=2539.8 (+0.7), GAP=589.1 (-59.7), K32_TOT=4900.9 (-154.7)`** — first kernel under `5,000 cyc/K32`!
