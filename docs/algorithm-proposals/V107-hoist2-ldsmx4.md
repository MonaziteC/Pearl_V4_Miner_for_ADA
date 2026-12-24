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

## Measured Results (RTX 4070 SUPER SM89)

- Pending Windows CI build and user RTX 4070 SUPER `--v107-bench 0` execution.
