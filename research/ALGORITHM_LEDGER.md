# Ada 历史研发索引

登记入口为 [唯一的算法登记表](../docs/ALGORITHM_REGISTRY.md)。新增提案先查 [V1–V52](../docs/ALGORITHM_HISTORY_V1_V52.md) 与 [V53 起的提案](../docs/algorithm-proposals/)，再检索 [完整历史分支、提交与构建标题](archive/INDEX.md)。以下按源码依赖梳理，构建成功不代表优于前一版。

| 阶段 | 追溯入口 | 交接要点 |
|---|---|---|
| V53–V61 | v53-fp8-bands 至 v61-grid-exact | 保留 SCAN32、残差、网格研究历史 |
| V62–V79 | ada-v62、v64 至 v79 | 主机与载荷逐步独立，部分版本只交付一侧 |
| V80–V83 | V82 B LUT、V83 量化 | 现有设备对照和 ABI 来源 |
| V84–V92 | 主机验证、缓存、等待策略 | 当前使用固定 V92 路由、B320 和 K2 |
| V93–V97.1、B96 | 其他对照线 | 未并入当前基线，禁止仅按版本号判定最新 |
| RTZ、Early-Q、1498、FusedZ0 | V82 RTZ 及 1139、1062 | 根据旧父提交与补丁链追溯 |
| R240 | 1010 → 763 → C08 → JFS → K2 Fold13 → 709 → QEarly F | 另有 838、798 UV、BPFX1、755 等实验，不能假定全已合并 |

各组源码与证据关联见 [709 历史重建](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/research/research/BASELINE.md)。独立智能体的本地未提交研究必须由对应负责人补录，未找到来源的实验不要登记为已完成。

- [Pair8](../docs/algorithm-proposals/V-R240-A3-Pair8.md): A01, c205 independent AVX2 K4096 sample replay proposal. Static review only.
- Raw4: E03/E05 storage-only variant. Distinct from JFS no-pad and V49 GPU cache; every A byte is generated fresh, with no allocation-backed content reused. Await measured host CPU and package power.
- [CleanA](../docs/algorithm-proposals/V-R240-A3-CleanA.md): E05 equivalent host candidate; qualified hot K2 only, both official sample verifiers unchanged. Preregistered, no build or production reading yet.
- [OS16](../docs/algorithm-proposals/V-R240-A1-OS16.md): experimental Windows K2 A generation only; no proof, GPU, or pool-path change.
- [EcoSplit + QTrace](../docs/algorithm-proposals/V-R240-EcoSplit-QTrace.md): E03/E05 thread-scheduling variant and passive Q diagnostic, pending source review; no claimed power or throughput result.
- [R240 EventNotify](../docs/algorithm-proposals/V-R240-Q64-EventNotify.md): E05 Windows-only hot Q wait variant, no change to the proof contract or device instruction stream; pending static and real-job gates.

- [319 PackedTopsAhead](../docs/algorithm-proposals/ADA-319-packed-tops-ahead.md): exact same-window anchor exponent lookahead; candidate static and live evidence tracked independently from frozen 319.
- [V100 E5M2-Tagless-DB / ZAnchor-DB / P3](../docs/algorithm-proposals/V100-e5m2-zanchor-db.md): RTX 4070 SUPER (`1cd4a61f`) hardware-verified SM89 `E5M2` spacing-8 `QMMA` (`0` err / 32,768 cells; `0` diff / 32,000 tiles; `real_fb=4/524.3M`), but standalone scan rewrites regressed vs `CTRL_319` (`9.1924 ms` / `7.3004 full TMAC/s`): `P1` `-13.88%`, `P1_P3` `-15.99%`, `P1_WF_P3` `-21.46%`, `P2_P3` `-56.55%` (L1-thrashing global S1 + unpaired `LDSM` + Tagless replay + P2 98.4% warp trigger). **PARK** standalone scan arms; next direction is surgical `4× E5M2 QMMA` directly inside `CTRL_319`'s 709-instruction body.
- [V101 Surgical E5M2-319 + SP25 + Stage X-Ray](../docs/algorithm-proposals/V101-surgical-e5m2-319.md): RTX 4070 SUPER (`f4e11ef7`) 32,000-tile exact PASS (`78` regs, `0` spill, `3` CTAs/SM), ABBA `V101_A_AHEAD` `-2.70%` / `V101_A` `-3.83%` / `V101_B_SP25` `-4.16%` vs `CTRL_319` (`9.4597 ms`). **PARK** dual-`tags+E5M2` (`13,312 B/side`). X-ray proved `CTRL_319` is **`54.5%` `S3_a2_tri` (`3,231 cyc`) + `19.2%` `S0_StageBAR1` (`1,138 cyc`)**, while `E5M2 QMMA` cut `S1_AnchorMMA` by `-283 cyc` (`-32.4%`).
- [V102 FastEnd + Ahead + Slim-E5M2-319 + S3 X-Ray](../docs/algorithm-proposals/V102-fast-end-slim-e5m2.md): RTX 4070 SUPER (`cd6a8e4f`) 32,000-tile exact PASS (`0` diff, `77–80` regs, `0` spill, `3` CTAs/SM), ABBA vs `CTRL_319` (`10.1064 ms`): `V102_SELF319` `+0.73%` (`10.0332 ms`), `V102_END` `-2.16%`, `V102_AHEAD` `-2.97%`, `V102_SLIM` `-12.81%` (`real_fb=4`, `packA/B -16%`). **PARK** `fast_tri_end` (`S3d +547 cyc`, `POPC` XU contention + serial chain) and tagless `V+U` replay (`S3c +665.5 cyc`, `NON_S3 +540.4 cyc`). X-ray (`4,096,000` samples, `iters=0.183`) proved `V102_SELF319` `S3` is `S3b_B5Peel=1583.4` (18.2%) > `S3c_Replay=1377.9` (15.8%) > `S3a_AncF2I=1047.1` (12.0%) ≈ `S3d_End=1041.6` (12.0%) (`NON_S3=3660.6`, 42.0%).
- [V103 DB2CTA + E5M2-RAW8 + Pure Ahead](../docs/algorithm-proposals/V103-db2cta-e5m2-raw8.md): RTX 4070 SUPER (`96888fb9`) 32,000-tile exact PASS (`0` diff, `0` spill), ABBA vs `CTRL_319` (`9.7464 ms` / `6.8855 full TMAC/s`): **`V103_AHEAD3CTA` `+3.70%` (`9.3988 ms` / `7.1402 full TMAC/s`, `0` fb, `3 CTAs/SM` — RETAIN; live `7.04T` vs `6.92T` @ 245W, `6.5T` vs `6.5T` @ 175W cap)**, `V103_DB2CTA` `+0.59%` (`2 CTAs/SM` — PARK), `V103_E5M2_RAW8` `-4.49%` (`S0=+9.5`, **`S1=-327.8`**, `S3=+638.3` — PARK as-is), `V103_E5M2_DB2CTA` `-8.16%` (PARK).
- [V104 PDB3CTA + E5M2 Single-Site Fallback](../docs/algorithm-proposals/V104-pdb3cta-e5m2-singlefb.md): RTX 4070 SUPER (`910998c1`) 32,000-tile exact PASS (all 4 production arms `80 regs`, `local=0`, `3 CTAs/SM`, `<16 KiB` L0 I-Cache), ABBA vs `CTRL_319` (`9.9717 ms` / `6.7299 full TMAC/s`): **`V104_AHEAD3CTA` `+2.38%` (`9.7398 ms` / `6.8902 full TMAC/s`, `0` fb — RETAIN)**, `V104_PDB3CTA` `+1.00%` (`31,104 B` — PARK), `V104_E5M2_PDB3CTA` `-0.71%` (`real_fb=513` — PARK), `V104_E5M2_SFB` `-0.89%` (`real_fb=513` — PARK). X-ray proved `V104_E5M2_SFB` **beat `AHEAD3CTA` by `-235.0 cyc` (`8462.5` vs `8697.5`, `-2.70%` cycles)** yet ran `-5.85%` lower effective `cyc/ms` (`849.4` vs `902.1`), revealing an SM89 FP8 `QMMA` clock/power-wall or `real_fb=513` wall-clock gap; SMEM double-buffering branch closed (`PDB` `+170.6 cyc`).
- [V105 S3 Hoist + E5M2 PACK8/mx-Gate/Spread + NVML](../docs/algorithm-proposals/V105-s3-hoist-e5m2-mx-nvml.md): RTX 4070 SUPER (`02c2db09`, `PL=175 W`) 32,000-tile exact PASS (`0` spill, `3 CTAs/SM`, `real_fb=15`). **Step 2B steady-state @ 175 W (`NVML`) broke the 175 W power wall**: **`V105_E5M2_SPREAD` `6.6468 scan_TMAC/s` (`2504 MHz`, `174.89 W`, `0.03801 TMAC/W`, `+3.77%` vs `AHEAD3CTA`'s `6.4051` @ `2312 MHz`, `+3.06%` vs `CTRL_319`'s `6.4493` — NEW 175 W CHAMPION)**, `V105_E5M2_MX` `6.5705` (`+2.58%`), `V105_AHEAD_HOIST` `6.4664` (`+0.96%`). Iso-clock ABBA (`10 ms` blended power window) still had `E5M2` behind `AHEAD3CTA` due to removable `+128 cyc` hot `pair_mx` + `+157 cyc` `HOIST_AP` reg pressure vs V104 (`-235 cyc`).
- [V106 Spread-Lean + PACK8_V106 Single-Shift Replay](../docs/algorithm-proposals/V106-spread-lean-p8fast.md): Promotes **`V105_E5M2_SPREAD` (`V106_BASE_SPREAD`) to primary `+0.00%` baseline**; tests `V106_SPREAD_LEAN` (hot/cold split gate + `HOIST_AP=false`), `V106_SPREAD_P8FAST` (`PACK8_V106=(ea<<4)|ma` single-shift + live `tiny/sign` mask reuse via `clear+1`), and `V106_SPREAD_P8HOIST`, with `V106_AHEAD3CTA` 245 W comparator and `CTRL_319` oracle. Pending RTX 4070 SUPER measurement.



