# V112 Proposal: New 175 W Baseline `DB2` + Software-Pipelined `DB2_PIPE` + 4-Slab Staggered Ping-Pong `B2X_STAG_DB` + `I32_OPT`

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Build directly on V111's two verified RTX 4070 SUPER breakthroughs (`V111_E5M2_DB2CTA` **`6.8371 scan_TMAC/s` / `+1.88%`** @ 175 W and `V111_I32_END` **`7.3078 scan_TMAC/s` / `+2.60%`** iso-clock) to push 175 W steady-state toward **`7.00+ scan_TMAC/s`** and 245 W iso-clock toward **`7.40+ scan_TMAC/s`**.
- **Baseline promotion policy**:
  - **`V112_BASE_DB2` (`= verbatim V111_E5M2_DB2CTA`, verified V111 175 W champion `6.8371 TMAC/s`)** is promoted to the **primary `+0.00%` baseline** across Step 2 ABBA, Step 2B NVML 175 W steady-state, Step 3 X-Ray, and default live mining arm.
  - Step 2B adds a **30-scan pre-burst thermal warmup** before Arm 0 so all 5 arms start at identical `~175 W` power/thermal equilibrium (eliminating V108–V111's Arm 0 post-ABBA `168–172 W` cool-start skew).
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V112` (`V112_BASE_DB2` new primary baseline + `V112_DB2_PIPE` + `V112_DB2_CTRLEND` + `V112_B2X_STAG_DB` + `V112_I32_OPT`, plus `CTRL_319` oracle).
- **Parent family IDs & closest historical kernels**:
  - `A09/A10/E01/E02/E04`: `V111_E5M2_DB2CTA`, `V111_I32_END`, `V111_B2X_128x64` (`kernels/ada_v111_kernels.cuh`, `74e54522`); V40/V42 CRT3 CTA tiling; V103 BF16 `DB2CTA`.
- **Classification & exact delta**:
  1. **`V112_DB2_PIPE`** (`VARIANT` on `V111_E5M2_DB2CTA`, `2 CTAs/SM`, `49,920 B` dynamic SMEM, `<=128 regs`):
     - **Shared `sh = e << 23`** across `a2_tri` (`p - sh - 0x34000000u`) and `tri_end_i32` (`scale = sh - 0x0c800000u`), cutting **`32` hot INT32/SHF instructions per K32** (`-16 SHF.L - 16 IADD3`) unconditionally on all 8 warps.
     - **Zero-cliff software pipelining of `IMMA(j+1)` + `bp(j+1)`** using `128 regs` headroom: overlaps `j=1,2,3` Tensor Core `IMMA` (`S2=559.3 cyc` in V111) and `bp0/bp1` `LDS.128` behind `a2_tri(j)` INT32/FP32 ALU.
     - **`cp.async.cg.shared.global`** (L2-only bypass, zero pollution of `28 KiB` L1) scheduled after `S1`'s `11× LDSM` burst to avoid SMEM bank contention.
  2. **`V112_DB2_CTRLEND`** (`VARIANT` ablation): identical to `V112_DB2_PIPE` except `USE_I32_END = false` (`tri_end_ctrl`), isolating whether `I32_END`'s `FMUL` increases `W/GHz` vs `tri_end_ctrl` under the 175 W power wall.
  3. **`V112_B2X_STAG_DB`** (`COMBINATION` of `V111_E5M2_DB2CTA` + `V111_B2X_128x64`, `2 CTAs/SM`, `49,920 B` dynamic SMEM = `4 × 12,480 B` slabs `{A0, B[0], A1, B[1]}`):
     - **4-Slab staggered ping-pong double buffering** (`128×64` CTA, `13×1` B-reuse snake, `2,080` CTAs):
       - Phase 0 (`A0[s] × B[cur]`): overlaps `cp.async.cg(A1[s] -> Slab2)` (only 2.75 LDGSTS/thread) behind `A0 × B`, then `wait 0; BAR #1`.
       - Phase 1 (`A1[s] × B[cur]`): overlaps `cp.async.cg(A0[s+1] -> Slab0, B[s+1] -> B[nxt])` behind `A1 × B`, then `wait 0; BAR #2`.
       - **Zero tail compute waste**: CTA-uniform `if (!has_a1)` on `row 24` (`160` CTAs) ping-pongs `{Slab0,Slab1} <-> {Slab2,Slab3}` in Phase 0 and breaks before Phase 1 (`4,000` exact `64×64` tiles computed, `0.00%` wasted compute).
     - Directly eliminates all 4 measured weaknesses of `V111_B2X_128x64` (`4%` duplicated `row 24`, single-buffered `GAP +372.8 cyc`, `4× VOTE` `S1 +84.3 cyc`, unhoisted `ap1`) while retaining `-48%` GDDR6X `B` reads (`2715 MHz` / `-11.5% W/GHz` power headroom in V111) inside a rolled 2-phase loop (`< 12 KiB` L0 I-Cache).
  4. **`V112_I32_OPT`** (`VARIANT` on `V111_I32_END`, `3 CTAs/SM`, `80 regs`, `24,960 B` static SMEM):
     - Applies shared `sh = e << 23` (`-32` hot INT32/SHF insts -> `k32_hot_insts: 641 → ~609`, 22 fewer than `BASE_P8HOIST`!) + `cp.async.cg` to the V111 245 W / iso-clock champion (`7.3078 TMAC/s`).
- **Quantified expected gain vs cost**:
  - `V112_B2X_STAG_DB`: expected **`+2.5% ~ +4.5%`** @ 175 W over `V112_BASE_DB2` (`6.84 → 7.00–7.15 scan_TMAC/s`); cost is `prev0 <-> prev1` register swap once per `64×64` tile (`~0.5%` full-rate `MOV`).
  - `V112_DB2_PIPE`: expected **`+1.5% ~ +3.0%`** both iso-clock and @ 175 W; cost is slightly higher live register count within the already-paid `<=128 regs` 2-CTA budget.
  - `V112_I32_OPT`: expected **`+1.0% ~ +2.0%`** iso-clock over `V111_I32_END` (`7.31 → 7.40+ scan_TMAC/s`).
- **Correctness & falsification gates**:
  - `sh = e << 23`: exact modulo `2^32` identity (`((e + 104u) << 23) == sh + 0x34000000u` and `((e - 25u) << 23) == sh - 0x0c800000u`).
  - 4-slab staggered DB: every slab write occurs strictly after a CTA `BAR.SYNC` guaranteeing all warps finished reading that slab.
  - Static SM89 SASS audit: `0` spill, `0 LDL/STL`, exact `2/2/2/2/3 CTAs/SM`, `0 SGXT`, `PRMT <= 16`, L0 hot `< 16 KiB`, verified `-16 SHF.L` on shared `e << 23`.
  - Step 1: `32,000/32,000` tiles `diff_words = 0`, `hits == ref_hits`, `nodig_hits == ref_hits` vs `CTRL_319` + `16/16` CPU scalar oracle (including adversarial `0x7e` rows in panel 0 & `row 24` tail).
  - Step 2 / Step 2B: any arm failing to beat `V112_BASE_DB2` (175 W) or `V111_I32_END` (iso-clock) is parked and recorded honestly.
- **Decision**: `APPROVE_FOR_TEST` (user authorized `"开工！"`).

## Measured Results (RTX 4070 SUPER SM89)

- **Source commit**: `4792a82b9ec09d38dc19284034cb98d7d87eb8c4` (branch `v112-db2-pipe-stag-b2x`, Windows CI run `#51738507814`, Artifact `Pearl-Ada-V112-Windows-4792a82b9ec09d38dc19284034cb98d7d87eb8c4` ID `17830017521`, `abi=1`, `algorithm=v112`, `[V112_AUDIT_PASS]`).
- **Step 0 Resources & Step 1 Exactness Gate (`PL=175.0 W`)**: **ALL 5 ARMS PASS**
  - `CTRL_319` matched `16/16` scalar CPU oracle tiles (`hits=134`).
  - All 5 arms passed `all_tiles=32000 diff_words=0 hits=134/134 nodig_hits=134 stress_fb=168,653,277` with `local=0` and exact occupancy (`2/2/2/2/3 CTAs/SM`, `128/128/128/128/80 regs`, `49920/49920/49920/49920/24960 B` SMEM).
- **Step 2 Iso-Clock ABBA (`1600×10240×4096`, 6 rounds / 12 samples, vs NEW BASELINE `V112_BASE_DB2`)**:
  - `V112_BASE_DB2`: `packA=0.0973 ms | packB=0.5688 ms | scan=10.1965 ms (6.5816 TMAC/s) | full=10.2938 ms (6.5194 TMAC/s) | +0.00% | real_fb=514`
  - **`V112_DB2_PIPE`**: `scan=9.8427 ms (6.8181 TMAC/s) | full=9.9400 ms (6.7514 TMAC/s) | +3.59% scan / +3.56% full | real_fb=514` — **PROVED `+3.59%` ISO-CLOCK SPEEDUP** over `V112_BASE_DB2` even with the `cp.async.cg` bug!
  - `V112_DB2_CTRLEND`: `scan=10.1279 ms (6.6262 TMAC/s) | +0.68%` (confirms `I32_END` beats `tri_end_ctrl` by `+2.89%` iso-clock).
  - `V112_B2X_STAG_DB`: `scan=10.4637 ms (6.4135 TMAC/s) | -2.55%`.
  - `V112_I32_OPT`: `scan=10.6353 ms (6.3100 TMAC/s) | -4.13%` (crippled by `cp.async.cg` L1 bypass: `S0` doubled `+1695 cyc`!).
- **Step 2B Steady-State 80-Scan Burst @ `PL=175.0 W` (30-scan pre-warmup, last 60 timed, NVML, vs `V112_BASE_DB2`)**:
  - **`V112_BASE_DB2` (`= V111_E5M2_DB2CTA`, `cp.async.ca`)**: **`9.7138 ms` / `6.9086 scan_TMAC/s` (`+0.00%`) | `2550.0 MHz` | `174.38 W` | `0.03962 TMAC/W` — RETAINED 175 W CHAMPION (NEW ALL-TIME VERIFIED READING `6.9086 TMAC/s` @ `174.38 W`!)**.
  - `V112_B2X_STAG_DB` (`cp.async.cg`): `10.2301 ms` / `6.5600 scan_TMAC/s` (`-5.05%`) | `2355.0 MHz` | `174.44 W` | `0.03760 TMAC/W` — fastest of the 4 `cp.async.cg` arms (`+4.53%` over `DB2_PIPE` under identical `cg` bypass!).
  - `V112_DB2_PIPE` (`cp.async.cg`): `10.6929 ms` / `6.2760 scan_TMAC/s` (`-9.16%`) | `2445.0 MHz` | `173.78 W` | `0.03611 TMAC/W`.
  - `V112_DB2_CTRLEND` (`cp.async.cg`): `10.9163 ms` / `6.1476 scan_TMAC/s` (`-11.02%`) | `2160.0 MHz` | `174.20 W` | `0.03529 TMAC/W` — **PARK `tri_end_ctrl` permanently** (`I32_END` beat it by `+2.89%` iso, `+2.09%` / `+285 MHz` @ 175 W, and `-291.3 cyc` X-Ray).
  - `V112_I32_OPT` (`cp.async.cg`): `11.0625 ms` / `6.0663 scan_TMAC/s` (`-12.19%`) | `2475.0 MHz` | `175.19 W` | `0.03463 TMAC/W`.
- **Step 3 5-Stage + GAP X-Ray (`4,096,000` samples on ALL 5 arms, `iters=0.169`)**:
  - `V112_BASE_DB2`: `S0=975.5 | S1=588.6 | S2=546.1 | S3=2802.0 | GAP=580.9 | K32_TOT=5493.1`.
  - **`V112_DB2_PIPE`**: `S0=964.6 (-10.9) | S1=559.9 (-28.7) | S2=491.6 (-54.5) | S3=2749.6 (-52.4) | GAP=551.7 (-29.2) | K32_TOT=5317.3 (-175.8 cyc = -3.20% across ALL 5 stages!)`.
  - `V112_DB2_CTRLEND`: `S0=946.5 | S1=587.9 | S2=520.7 | S3=2984.1 (+182.1) | GAP=569.4 | K32_TOT=5608.6 (+115.5)`.
  - `V112_B2X_STAG_DB`: `S0=904.8 (-70.7) | S1=578.4 (-10.3) | S2=454.1 (-91.9) | S3=2922.9 (+120.9) | GAP=775.1 (+194.2) | K32_TOT=5635.3 (+142.2)`.
  - `V112_I32_OPT`: `S0=3234.1 (+1695 cyc vs V111_I32_END 1539.1!) | S1=670.1 | S2=570.6 | S3=3109.2 | GAP=1115.9 | K32_TOT=8699.9`.
- **Root-Cause Finding (`cp.async.cg` L1 Bypass Disaster on SM89)**:
  - All 4 new V112 arms switched `cp.async.ca` → `cp.async.cg` (`LDGSTS.E.BYPASS`), forbidding intra-SM L1 caching across the 2–3 concurrent CTAs sharing the same `A`/`B` panel on an SM. This doubled/tripled L2 crossbar traffic and power during sustained 175 W bursts (`V112_I32_OPT` `S0` jumped `1539 → 3234 cyc`; `DB2_PIPE` lost `-9.16%` @ 175 W despite winning ABBA `+3.59%` and X-Ray `-3.20%` across every stage!).
  - **Decision**: **RETAIN** `V112_BASE_DB2` (`6.9086 TMAC/s` @ 175 W) as primary baseline; **PARK** `cp.async.cg` permanently and **PARK** `V112_DB2_CTRLEND` (`tri_end_ctrl`); immediately re-test `DB2_PIPE`, `B2X_STAG_DB`, and `I32_OPT` with **`cp.async.ca` restored** in **V113**.

