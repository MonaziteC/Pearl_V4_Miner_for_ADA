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

- Pending local SM89 SASS audit, Windows CI build, and user RTX 4070 SUPER `--v112-bench 0` execution.
