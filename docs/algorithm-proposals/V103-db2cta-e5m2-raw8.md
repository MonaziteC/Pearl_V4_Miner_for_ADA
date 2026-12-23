# V103 Proposal: Pure `SELF319+AHEAD` + 2-CTA Full Double-Buffered `49,920 B` SMEM (128-Reg) + Zero-Bloat `11,264 B/side` `E5M2+RAW8`

## Candidate identification
- **Candidate ID / version / branch**: `V103` (`pm_payload_algorithm_version() == 103`, ABI `1`), branch `v103-db2cta-e5m2-raw8`.
- **Arms included in one V103 package**:
  1. **`V103_AHEAD3CTA`**: `V102_SELF319` (`+0.73%` vs `CTRL_319`) + `PackedTops AHEAD` + verbatim `tri_end_ctrl` (NO `fast_tri_end`) + `tb0/tb1` hoist across `q=0,2` (`24,960 B`, `3 CTAs/SM`, `≤80 regs`). Isolates the `-227.5 cyc` `S3a+S3b+S3c` AHEAD win masked by `fast_tri_end` in V102.
  2. **`V103_DB2CTA`**: 2-CTA full `cp.async` double-buffered `SELF319 + AHEAD` (`49,920 B` SMEM × 2 = `99,840 B ≤ 102,400 B`, `2 CTAs/SM`, `≤128 regs/thread`, `1 BAR.SYNC` per K32) with hoisted `ap0/ap1` (`-6 LDS.128`) and `ta0/ta1/tb0/tb1` (`-14 LOP3`), preserving `11,264 B/side` `tri_pack`, `tags` SMEM replay, and `tri_end_ctrl`.
  3. **`V103_E5M2_RAW8`** (`3 CTAs/SM`, `24,960 B` SMEM, `≤80 regs`): Zero-bloat `11,264 B/side` layout replacing 16-bit BF16 `tags (4,096 B)` with `E5M2 (2,048 B) + RAW8 (2,048 B)` inside the exact same `4,096 B` slot (`6 LDGSTS`, `4× E5M2 QMMA`, `20 LDSM`, `AHEAD`, `tri_end_ctrl`, compact branchless `2× LDS.U8` SMEM replay, SMEM `RAW8` cold fallback, `0` global `LDG`).
  4. **`V103_E5M2_DB2CTA`** (`2 CTAs/SM`, `49,920 B` SMEM, `≤128 regs`, `1 BAR.SYNC`): Full 2-CTA double-buffered combination of `V103_DB2CTA` + `V103_E5M2_RAW8` (hoisted `ap0/ap1/ta/tb` + `4× E5M2 QMMA` + `2× LDS.U8` SMEM replay + `tri_end_ctrl`).
  5. **`V103_XRAY` (5-stage diagnostic)**: Measures `S0_StageBAR1`, `S1_AnchorMMA`, `S2_IMMA`, `S3_a2_tri`, `S4_EndBAR2` across `V103_AHEAD3CTA`, `V103_DB2CTA`, `V103_E5M2_RAW8`, and `V103_E5M2_DB2CTA`.
  6. Preserved controls (unchanged): `CTRL_319`, `arm63`, `MODE4/18`, `V41/42`, `F780`.

## Parent family IDs and closest historical kernels
- Families: `A08` (R240 Karatsuba), `A09` (S1 exponent planes & peel), `A10` (SM89 native E5M2 QMMA spacing-8 anchor), `E02/E04` (`PackedTops AHEAD`, 2-stage `cp.async` double buffering).
- Closest kernels: `CTRL_319` (`kernels/ada_scan32_kernel.inc`, `kernels/ada_v79_pairs.cuh`), `ADA-319-packed-tops-ahead`, `V100` (`1cd4a61f`), `V101` (`f4e11ef7`), `V102` (`cd6a8e4f`, `kernels/ada_v102_kernels.cuh`).

## Duplicate classification and why
- `V103_AHEAD3CTA`: `VARIANT` / controlled ablation of `V102_SELF319` + `ADA-319-packed-tops-ahead` without `fast_tri_end`.
- `V103_DB2CTA`: `VARIANT` (E04/E02). First full `2-CTA × 49,920 B` double-buffered `CTRL_319` keeping verbatim `11,264 B/side`, SMEM `S1`, SMEM `tags`, `tri_end_ctrl`, and using `+48` freed registers (`80 -> 128`) to hoist `ap0/ap1/ta/tb`. Distinct from V100's 3-CTA tagless/global-S1 rewrite.
- `V103_E5M2_RAW8` & `V103_E5M2_DB2CTA`: `COMBINATION` / `VARIANT` (A10 + A09 + E04). Splits the existing `4,096 B` `tags` slot evenly into `E5M2 (2,048 B) + RAW8 (2,048 B)` so total panel size stays `11,264 B/side` (`24,960 B` SMEM), directly addressing both V101's `+18.2%` traffic bloat (`13,312 B/side`) and V102_SLIM's tagless `4× LDS.S8` + cold-tiny branch bloat (`+665.5 cyc` in `S3c_Replay`).

## Existing results and known failure reasons
- `CTRL_319`: `10.1064 ms` full / `10.0081 ms` scan (`6.6403 / 6.7055 TMAC/s`, V102 run); `V102_SELF319`: `10.0332 ms` (`+0.73%`).
- `V101`: `4× E5M2 QMMA` saved `-283.0 cyc (-32.4%)` in `S1_AnchorMMA` and `AHEAD` gained `+1.17%`, but `13,312 B/side` dual `tags+E5M2` regressed `-2.70%..-3.83%`. X-ray showed `S0_StageBAR1 = 19.2%` (`1,138 cyc`).
- `V102`: `fast_tri_end` regressed `S3d_End` by `+547.0 cyc` (XU `POPC` contention + serial chain); `V102_SLIM` tagless replay regressed `S3c_Replay` by `+665.5 cyc` and `NON_S3` by `+540.4 cyc` (`-12.81%`). X-ray showed `S3b_B5Peel = 18.2%` (`1,583.4 cyc`) and `AHEAD` saved `-227.5 cyc` in `S3a+S3b+S3c`.

## Exact delta
- **Input encoding / layout**:
  - `AHEAD3CTA` & `DB2CTA`: verbatim `11,264 B/side` `tri_pack`.
  - `E5M2_RAW8` & `E5M2_DB2CTA`: `V(2048) + U(2048) + W(2048) + E5M2(2048) + RAW8(2048) + S1(1024) = 11,264 B/side`. `E5M2` uses the exact V100/V101 `LDSM` swizzle; `RAW8` uses linear 32-byte rows matching `da0/db0` offsets (`da_raw = row0*32`, `db_raw = col0*32`, `col+1 = +32 B` or matching 64-row layout with zero bank conflict) — zero 16-bit BF16 tag computation in packer.
- **MMA**: `12 IMMA + 8 HMMA` (`AHEAD3CTA`/`DB2CTA`) vs `12 IMMA + 4 E5M2 QMMA` (`E5M2_RAW8`/`E5M2_DB2CTA`, `20 LDSM` vs `25`).
- **Reconstruction / carry / rounding**: unchanged R240 + verbatim `tri_end_ctrl`.
- **Replay / fallback**:
  - `AHEAD3CTA` / `DB2CTA`: verbatim `2× LDS.U16` tag replay, `0` fallback.
  - `E5M2_RAW8` / `E5M2_DB2CTA`: branchless `2× LDS.U8` SMEM `RAW8` replay (`0` global `LDG`, `0` tiny branch) + SMEM `RAW8` cold fallback on `mx < 0x42804280` (`~7.6e-9` on Pearl data).

## Quantified expected savings vs added cost
- `V103_AHEAD3CTA`: `-227.5 cyc` (`+1.5%..+3.0%` expected), zero added cost.
- `V103_DB2CTA`: targets `S0_StageBAR1` (`19.2%`) + `-1 BAR.SYNC` + `-6 LDS.128` + `-14 LOP3`; risk is `3 -> 2 CTAs/SM` (`24 -> 16 warps/SM`), expected `+5%..+12%` if 16 warps hide S3 ALU/LDS latency.
- `V103_E5M2_RAW8`: targets `S1_AnchorMMA` (`-283 cyc`) + `-5 LDSM` + faster pack at identical `11,264 B/side` traffic; adds ~`3–5` ALU ops inside the rare (`iters=0.183`) replay loop + `8× VOTE.ANY` gate, expected `+2%..+5%` over `AHEAD3CTA` (and compounding with `DB2CTA` in `V103_E5M2_DB2CTA`).

## Correctness proof and verification
- Exhaustive offline check of branchless `RAW8` replay formula (`z_raw8(xa, xb, clip)`) and SMEM `RAW8` anchor fallback (`e_raw8`) against `CTRL_319` 16-bit tag math across all `254 × 254 = 64,516` finite E4M3 pairs and `d = 0..22`.
- On-device RTX 4070 SUPER `--v103-bench 0` Step 1: 16 scalar CPU oracle tiles + 32,000 production+adversarial tiles (`256,000` digest words + sorted hit sets with/without digest) across all 4 arms + `CTRL_319`.

## Stop criterion
- Any digest/hit mismatch, `local > 0`, `LDL/STL > 0`, or wrong SM89 occupancy (`<3` for 3-CTA arms, `<2` for 2-CTA arms) rejects the arm.
- Any arm not beating `CTRL_319` (and `V102_SELF319`) in 6-round warm ABBA `full_ms` is marked `PARK` with full logged measurements.

## Decision
- **`APPROVE_FOR_TEST`** (authorized by user: "批准").

## After execution (RTX 4070 SUPER SM89, commit `96888fb9`, CI Run `51397339074`)
- **Step 0 (`[V103_RESOURCE]`)**: **PASS** — All 13 kernels `sm=89`, `local=0`; 3-CTA arms (`V103_AHEAD3CTA` `80 regs`, `V103_E5M2_RAW8` `78 regs`) = `3 CTAs/SM` (`24,960 B`); 2-CTA DB arms (`V103_DB2CTA` `117 regs`, `V103_E5M2_DB2CTA` `95 regs`) = `2 CTAs/SM` (`49,920 B` dyn SMEM).
- **Step 1 (`[V103_STEP1_GATE]`)**: **PASS** — All 4 V103 arms matched `CTRL_319` + 16 scalar CPU oracle tiles across 32,000 production+adversarial tiles (`diff_words=0`, `hits=125/125`, `nodig_hits=125`; E5M2 arms `stress_fb=10,974,111`, `real_fb=4`).
- **Step 2 (`[V103_STEP2_ABBA]`, 6 rounds / 12 samples per arm, `1600x10240x4096` Pearl-dist warm same-clock)**:
  | ARM | packA_ms | packB_ms | scan_ms | full_ms | scan_TMAC | full_TMAC | scan_vs | full_vs | real_fb |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `CTRL_319` | 0.0973 | 0.5693 | 9.6481 | 9.7464 | 6.9556 | 6.8855 | +0.00% | +0.00% | 0 |
  | **`V103_AHEAD3CTA`** | **0.0973** | **0.5693** | **9.3005** | **9.3988** | **7.2156** | **7.1402** | **+3.74%** | **+3.70%** | **0** |
  | `V103_DB2CTA` | 0.0973 | 0.5691 | 9.5903 | 9.6896 | 6.9976 | 6.9259 | +0.60% | +0.59% | 0 |
  | `V103_E5M2_RAW8` | 0.0973 | 0.5677 | 10.1064 | 10.2042 | 6.6403 | 6.5766 | -4.53% | -4.49% | 4 |
  | `V103_E5M2_DB2CTA` | 0.0973 | 0.5687 | 10.5139 | 10.6127 | 6.3829 | 6.3234 | -8.23% | -8.16% | 4 |
- **Step 3 (`[V103_STEP3_XRAY]`, 4,096,000 warp-K32 samples, `iters=0.183`)**:
  | ARM | S0_Stage | S1_Anchor | S2_IMMA | S3_a2_tri | K32_TOT | SM-cyc/CTA |
  |---|---:|---:|---:|---:|---:|---:|
  | `V103_AHEAD3CTA` (3 CTA) | 1369.3 | 980.6 | 849.4 | 3632.1 | 8402.9 | 2801.0 |
  | `V103_DB2CTA` (2 CTA) | 926.7 | 782.7 | 785.5 | 2769.4 | 6174.1 | 3087.1 |
  | `V103_E5M2_RAW8` (3 CTA) | 1378.8 | 652.9 | 839.7 | 4270.4 | 8774.2 | 2924.7 |
  | `V103_E5M2_DB2CTA` (2 CTA) | 990.3 | 532.6 | 772.9 | 3383.6 | 6518.0 | 3259.0 |
  - `DB2CTA - AHEAD3CTA`: `S0=-442.6`, `S1=-197.9`, `S2=-63.9`, `S3=-862.7`, `K32_TOT=-2228.8` (per-CTA `-26.5%`, but `3->2` CTA occupancy loss leaves `SM-cyc/CTA` `+10.2%` higher than `V103_AHEAD3CTA`, though still `+0.59%` faster than `CTRL_319`).
  - `E5M2_RAW8 - AHEAD3CTA`: `S0=+9.5` (zero traffic bloat confirmed!), **`S1=-327.8` (`-33.4%`!)**, `S2=-9.7`, **`S3=+638.3`**, `K32_TOT=+371.3`.
- **Decision**:
  - **`RETAIN` `V103_AHEAD3CTA` as new best candidate baseline (`+3.70%` full / `+3.74%` scan vs `CTRL_319`, `7.1402 full TMAC/s`, `0` fallback, `0` spill, `3 CTAs/SM`)**.
  - **`PARK` `V103_DB2CTA`** (proved `3 CTAs/SM` beats `2 CTAs/SM` even with full double buffering & 128 regs, though `DB2CTA` still beat `CTRL_319` by `+0.59%`).
  - **`PARK` `V103_E5M2_RAW8` / `V103_E5M2_DB2CTA` as-is**, while **preserving the zero-bloat `11,264 B/side` `E5M2+RAW8` win (`S0=+9.5`, `S1=-327.8 cyc`)** to isolate and eliminate the `+638.3 cyc` `S3_a2_tri` regression in V104.
- **Live miner comparison (user-reported, RTX 4070 SUPER)**:
  - Unthrottled (`245 W` power limit): `V103_AHEAD3CTA` **`7.04 TMAC/s`** vs baseline `CTRL_319` **`6.92 TMAC/s`** (**`+1.73%`** live end-to-end).
  - Power-capped (`175 W` power limit): `V103_AHEAD3CTA` **`6.5 TMAC/s`** vs baseline `CTRL_319` **`6.5 TMAC/s`** (`~0%` delta).
  - **Physics diagnosis**: `V103_AHEAD3CTA` hides latency (higher IPC → `+1.73%` at 245 W) while executing identical work per K32 (`8 HMMA`, `12 IMMA`, `25 LDSM`, `6 LDGSTS`, `11,264 B/side`), so dynamic energy/K32 is unchanged and `175 W` boost throttling equalizes throughput. Beating `CTRL_319` under a `175 W` power wall requires cutting actual **Joules/K32** (fewer Tensor Core ops, fewer `LDSM`/`LDS`, or fewer DRAM/L2 bytes).


