# V107 Proposal: `V106_SPREAD_P8HOIST` New Champion Baseline + `ap0/ap1` Dual-Hoist + `LDSM.M88.4` B-Fragment Merging

- **Target hardware**: NVIDIA GeForce RTX 4070 SUPER (Ada SM89, 56 SMs, 48 MiB L2, 102,400 B SMEM/SM, `+1,024 B` `reservedSharedMemPerBlock`).
- **Primary optimization goal**: Beat the newly promoted **175 W champion `V106_SPREAD_P8HOIST`** (`6.6955 scan_TMAC/s`, `2457.0 MHz`, `174.92 W`, `0.03828 TMAC/W`, and `7.0242` iso-clock) by directly reducing **SMEM read energy (`Joules/K32`)** via eliminating redundant `LDS.128` reloads and merging paired `LDSM.16.M88.2` instructions into `LDSM.16.M88.4`, targeting both **175 W `6.80+ scan_TMAC/s`** AND **245 W iso-clock overtake of `AHEAD3CTA` (`> 7.07 scan_TMAC/s`)**.
- **Baseline promotion policy**:
  - **`V107_BASE_P8HOIST` (= verbatim `V106_SPREAD_P8HOIST`) is the primary `+0.00%` baseline** across Step 2 ABBA, Step 2B NVML steady-state power, and Step 3 X-Ray deltas.
  - `V107_AHEAD3CTA` is retained as the 245 W iso-clock comparator.
  - `CTRL_319` (`ADA_V79_FN`) is retained strictly as the immutable Step 1 arithmetic oracle (`16/16` CPU scalar tiles + `32,000`-tile reference digest/hit set).

## Required Pre-Proposal Comparison (per `docs/ALGORITHM_REGISTRY.md`)

- **Proposed name**: `V107` (`V107_BASE_P8HOIST` primary baseline + `V107_HOIST2` + `V107_LDSMX4` + `V107_HOIST2_X4`, with `V107_AHEAD3CTA` 245 W comparator and `CTRL_319` Step 1 oracle).
- **Classification**: `VARIANT` on `V106_SPREAD_P8HOIST` (A10/A09/E02). No new cryptographic or R240 arithmetic primitive; exact bit-equivalent SMEM load elimination and `ldmatrix.m8n8.x4` vectorization.
- **Closest historical attempts and measured bottlenecks**:
  1. **`V106_SPREAD_P8HOIST`** (`f766260b`, RTX 4070 SUPER @ `175.0 W`): **Current 175 W champion** (`6.6955 scan_TMAC/s`, `2457 MHz`, `0.03828 TMAC/W`, `+0.79%` vs `V105_E5M2_SPREAD`, `+3.23%` vs `AHEAD3CTA`; iso-clock `7.0242`, `+4.40%` vs `V105_E5M2_SPREAD`, only `-0.64%` behind `AHEAD3CTA`).
     - V106 A/B comparison (`P8HOIST` vs `P8FAST`) proved that eliminating just `3× LDS.128` (`ap0` hoist) raised **BOTH** iso-clock speed (`+0.94%`) **AND** 175 W steady-state clock (`+27 MHz`, `+1.49%` net at 175 W!).
     - Static SASS profiling of `V106_SPREAD_P8HOIST` (`925 insts / 14.45 KiB`) revealed two untouched SMEM read bottlenecks:
       - `ap1` (`[R11+-0x1fe0]`) is still reloaded **4 times** inside `j=0..3` (3 redundant `LDS.128` = `23%` of all 13 hot `LDS.128` loads!).
       - All 16 B-matrix `ldmatrix` loads (`4× E5M2`, `4× V`, `4× U`, `4× W`) are issued as half-width `LDSM.16.M88.2` (`x2`), leaving lanes `16..31` idle on every `LDSM`.
- **Exact engineering & microarchitectural delta in V107**:
  1. **`V107_HOIST2` (`ap0` + `ap1` Dual-Hoist)**:
     - Hoists loop-invariant `ap1 = a2p(da0 + 128u + delta_s1)` alongside `ap0 = a2p(da0 + delta_s1)` out of `j=0..3`, cutting hot `LDS.128` from **`13 → 10` (`-23%`)** while enforcing `<= 80 regs / 0 spill / 3 CTAs/SM`.
  2. **`V107_LDSMX4` (`ldmatrix.m8n8.x4` B-Fragment Merging)**:
     - Exploits the fact that `qb` is already identical for lanes `0..15` and `16..31` (`lane & 7` and `(lane >> 3) & 1` are mod-16 periodic!).
     - Merges `E5M2 (j=0,1)` and `(j=2,3)` (`+128 B` for `lane & 16`), `V+U` per `j=0..3` (`+32 B` for `lane & 16`), and `W (j=0,1)` / `(j=2,3)` (`+128 B` for `lane & 16`) into **`ldmatrix.sync.aligned.m8n8.x4.shared.b16`**, slashing total `LDSM` instructions from **`20 → 12` (`-40%`)** with zero bank conflicts and zero extra SMEM.
  3. **`V107_HOIST2_X4` (Combined Dual-Hoist + `LDSM.X4`)**:
     - Stacks both SMEM energy reductions (`10` hot `LDS.128` + `14` `LDSM` — keeping `W` as `bsingle` avoids holding `bw1/bw3` across `a2_tri`, guaranteeing `0 spill`, `80 regs`, `3 CTAs/SM`, `15.14 KiB` L0 I-Cache).
- **Falsification / reject gates**:
  - Any arm with `diff_words != 0`, `hits != ref_hits`, `local > 0`, `max_blocks_per_sm < 3`, `SGXT > 0`, or `k32_loop_insts >= 1024` is immediately rejected.
  - Any candidate arm failing to beat `V107_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) in Step 2B steady-state 175 W `scan_TMAC/s` (or Step 2 iso-clock `scan_TMAC/s`) is parked and recorded as a negative result.

## Measured Results (RTX 4070 SUPER SM89, `b19b2b94`, CI `51519536194`, `PL = 175.0 W`, `nvml=ON`)

- **Step 0 & Step 1 (PASS)**: All 16 kernels `sm=89`, `local=0`, `3 CTAs/SM` (`24,960 B`), `0 SGXT`, `VOTE=1`, `<16 KiB` L0 I-Cache. `CTRL_319` oracle matched `16/16` CPU scalar tiles (`hits=119`); all 5 arms passed 32,000-tile exactness gate (`diff_words=0`, `hits=119/119`, `nodig_hits=119`, `stress_fb=21,068,765`, `real_fb=490`).
- **Step 2B Unblended Steady-State Power (`PL = 175.0 W`, 80 scans/arm, last 60 timed — PRIMARY METRIC vs `V107_BASE_P8HOIST`)**:

| Arm | `scan_ms` | `scan_TMAC/s` | `vs_BASE` (`V106_SPREAD_P8HOIST`) | `SM_MHz` | `Power_W` | `TMAC/W` | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| **`V107_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`)** | **`9.9748`** | **`6.7278`** | **`+0.00%`** | **`2406.0`** | **`173.05`** | **`0.03888`** | **RETAINED 175 W CHAMPION** |
| `V107_HOIST2` (`10 LDS.128`) | `10.0892` | `6.6516` | `-1.13%` | `2460.0` | `174.50` | `0.03812` | PARK (negative result) |
| `V107_LDSMX4` (`12 LDSM`) | `10.1583` | `6.6063` | `-1.81%` | `2424.0` | `174.75` | `0.03780` | PARK (negative result) |
| `V107_HOIST2_X4` (`10 LDS.128, 14 LDSM`) | `10.2136` | `6.5705` | `-2.34%` | `2478.0` | `174.92` | `0.03756` | PARK (negative result) |
| `V107_AHEAD3CTA` (245 W comparator) | `10.3587` | `6.4785` | `-3.71%` | `2328.0` | `174.91` | `0.03704` | 245 W comparator |

- **Step 2 Iso-Clock Rotated ABBA (6 rounds, 12 samples/arm, vs `V107_BASE_P8HOIST`)**:
  - **`V107_BASE_P8HOIST`**: `9.5959 ms` scan / `9.6952 ms` full (`6.9935` / `6.9218 TMAC/s`, `+0.00%`, `real_fb=490`)
  - `V107_HOIST2`: `9.7705 ms` (`6.8685`, `-1.79%`)
  - `V107_LDSMX4`: `9.7044 ms` (`6.9153`, `-1.12%`)
  - `V107_HOIST2_X4`: `9.8596 ms` (`6.8065`, `-2.67%`)
  - `V107_AHEAD3CTA`: `9.5457 ms` (`7.0303`, `+0.53%`)
- **Step 3 X-Ray (`4,096,000` samples, `iters=0.187`, deltas vs `V107_BASE_P8HOIST`)**:
  - `V107_BASE_P8HOIST`: `S0=1449.6 | S1=794.6 | S2=656.2 | S3=4028.0 | K32_TOT=8256.9`
  - `V107_HOIST2`: `S0=-17.3 | S1=-3.8 | S2=-2.8 | S3=-27.5 | K32_TOT=-7.4`
  - `V107_LDSMX4`: `S0=+144.8 | S1=+123.0 | S2=+85.4 | S3=+559.6 | K32_TOT=+1080.4`
  - `V107_HOIST2_X4`: `S0=+18.8 | S1=+20.9 | S2=+6.1 | S3=+136.8 | K32_TOT=+266.8`
  - `V107_AHEAD3CTA`: `S0=-10.4 | S1=+205.9 | S2=+214.9 | S3=-301.3 | K32_TOT=+399.4`
- **Root-Cause Analysis**:
  1. `V107_HOIST2` boosted 175 W SM clock `+54 MHz` (`2460` vs `2406 MHz`) by cutting 3× `LDS.128`, yet lost `-3.3%` IPC (`-1.79%` iso-clock / `-1.13%` @ 175 W) because pinning `ap1_h` (+4 regs) alongside `t0..t7` (8 regs) + `ap0_h` (4 regs) slammed `ptxas` against the 80-register ceiling and serialized scheduling.
  2. `V107_LDSMX4` read the exact same 48 SMEM matrices while adding 4-register barrier dependencies and `bw1/bw3` live-range pressure (`+1080.4 cyc` X-Ray, `-1.81%` @ 175 W). **PARK `LDSM.X4` B-merging.**
  3. **Key breakthrough diagnosis**: `V107_BASE_P8HOIST` ALREADY beats `AHEAD3CTA` by **`-399.4 cyc` overall** (`S1+S2 = -420.8 cyc`) while STILL losing **`+301.3 cyc` in `S3_a2_tri`** (`4028.0` vs `3726.7`) purely because holding all 8 `t0..t7` regs alive across `j=0..3` starves `S3` of registers. Switching to true 4-step `E5M2_AHEAD` (`cur/nxt` = 2–4 regs instead of `t0..t7` = 8 regs, using 4 fewer live regs than `AHEAD3CTA`!) with compact `#pragma unroll 1` 2-pair cold fallbacks directly targets that `+301 cyc` `S3` gap AND opens register headroom for `ap0+ap1` hoisting without hitting the 80-reg cliff.

