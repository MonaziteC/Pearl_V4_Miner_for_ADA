# 算法登记表与重复性门控

配套历史：[V1–V52 审计](ALGORITHM_HISTORY_V1_V52.md)。本表为后续研发的长期登记入口；旧条目不删除、不改写失败为成功。新增记录追加于末尾。

## 算术家族（非互斥）

| ID | 机制 | 历史版本 | 当前状态 |
|---|---|---|---|
| A01 | 标量/SIMT 精确模拟、U32/packed LUT | V1–8 | reference/fallback |
| A02 | FP16 辅助、独立 K16/链式、radix512 | V2/6/8–13/29/34–37 | parked |
| A03 | 多段 INT8、radix128/64、9/6 MMA | V3/4/9/13 | superseded |
| A04 | 公共二进制因子、格点整除、adaptive limbs | V9/9.1/12/27/31/51/52 | parked unless new evidence |
| A05 | CRT raw/aligned/coarse, 255/253/251/256/257、1–6 moduli | V10–12/35–43/51–52 | reference V41/42; other variants parked |
| A06 | 高位点积 + 低位精确补偿 | V11/12/16/29/34/38.2 | parked |
| A07 | Toom-3 五 INT8 MMA，radix64/80/128 | V14–50 | retained MODE4/18 |
| A08 | Karatsuba 三 MMA + 精确补偿 | V16 | parked |
| A09 | 指数位平面、LOP3、稀疏残差、one-hit/replay46 | V8–52 | retained |
| A10 | 原生 Ada FP8 MMA + 精确修正 | V10/34–43/51–52 | research objective; not yet fast |
| E01 | Split32、MAD.WIDE、dual MAD | V15/28/31/44/45/50 | retain MODE18; dual MAD parked |
| E02 | CTA geometry、A/B fragment reuse、CHUNK、single/paired | V14–50 | engineering, not new arithmetic |
| E03 | LUT、metadata、raw cache、padding/packing | V7/9.1/18/20/31/48/49 | parked unless bottleneck evidence |
| E04 | warp producer/consumer、ring、barrier、async | V13/19/30/38 | parked unless overlap evidence |
| E05 | GPU noise/quant、B cache、job queue、streams | V21–28/50 | preserve pipeline; multi-stream parked |

## Mandatory pre-proposal comparison / 新算法提出前的强制比对

Before proposing a new algorithm (including discussion-only proposals), read this registry, the historical audit, the current main version of both, and relevant actual kernel functions/commits. If a branch lacks these files, consult main first. Do not rely on chat recollection or version number. An alias, rename, new geometry, change in modulus count, new LUT or packing location is not a new mathematical family. Reuse family IDs for variants; create a new ID only for a genuinely different mechanism.

Required classification:
- EXACT_DUPLICATE: same formula, correction, and scheduling; no implementation/build; at most an explicit retained control.
- VARIANT: same mathematical mechanism, differing layout/moduli/guard/etc.; identify actual difference and why previous failure no longer applies.
- COMBINATION: known mechanisms joined; identify both parents, benefit and cost.
- NEW_MECHANISM: new invariant or computation method, with derivation.
- UNKNOWN: insufficient historical evidence; inspect source/logs first, do not assert novelty.

For a failed/parked direction, no new implementation merely because it has a new name. Require a measured bottleneck, proven new invariant, or a new controlled experiment that directly addresses the previous failure. If prior data are missing, label unverified rather than claiming a failed result or novelty.

### Copy this record for every candidate before coding/building

Create docs/algorithm-proposals/Vxxx-<slug>.md, and link it below. For analysis-only work, present the same comparison in the response; do not create commits unless the task authorizes changes.

- Candidate ID/version/branch:
- Parent family IDs and closest historical kernel(s), source paths, commit links:
- Duplicate classification and why (compare mathematical equations, actual producer/replay functions, not names):
- Existing results and known failure reasons, with log identifiers and scope:
- Exact delta: input encoding; MMA type/count; raw/aligned reconstruction; carry and rounding; residue mask and fallback; layout/packing/queue:
- Quantified expected savings vs added cost; measured bottleneck targeted:
- Correctness proof or conditional model with limitations; independent scalar oracle:
- Test plan: actual production-shaped Pearl input, same shape and comparable clocks; MODE4/MODE18 and V41/42 as appropriate; F780 native cross-check only; full digest/hit equality; fallback reason/count; pack/scan/full and wall separately:
- Stop criterion (predeclared); how failure is recorded:
- Decision: BLOCK / APPROVE_FOR_TEST / CONTROL_ONLY:
- After execution: source commit, actual DLL algorithm/version, CI run/artifact, measured GPU log/results, correctness outcome, decision RETAIN/PARK/REJECT/UNVERIFIED:

Do not count calibration or synthetic test as real mining performance. Do not claim a compiled DLL is tested or promote a candidate based on manifest alone. Verify the actual payload version, symbol registration, source commit and logs. Keep exact reference separate from the performance baseline. Historic records are immutable evidence; append corrections/results with provenance.

## Initial decisions / pending record

- V50 MODE18: 1.869899 full TMAC/s, +0.49% vs MODE4 in the same run; retained candidate, needs repeatability.
- V41/42: zero fallback and digest match in recorded production-shaped test, best listed 1.265565 full TMAC/s (V42 2×2); retained native control, conditional arithmetic model.
- V51 CRT2: 0.214822 full TMAC/s, 45.15% fallback; rejected for production; parked.
- V52 CRT3: combination/variant of A04+A05+A10, closest V41 and V51; source/build known, GPU result unverified. Do not initiate further CRT sweeps until actual evidence distinguishes mechanisms.
- V50 and V50 Lattice are different branches. V51/52 omit MODE18; restore the correct control when next changing benchmark code, not as part of this documentation commit.

## New candidate ledger

| Candidate | Classification | Parents | Decision | Evidence/proposal |
|---|---|---|---|---|
| V50 MODE18 | COMBINATION | A07,A09,E01,E02 | RETAIN | history V50 |
| V51 CRT2 | VARIANT/COMBINATION | A04,A05,A10 | PARK | history V51 |
| V52 CRT3 | VARIANT | A04,A05,A10 | UNVERIFIED | history V52 |

| V53 EBP | COMBINATION | A04,A09,A10 | PARK (user-reported performance below 1 TMAC/s) | [V53 novelty gate](algorithm-proposals/V53-fp8-bands.md) |
| V53 sparse complement | VARIANT | A10,E02 | PARK (user-reported performance below 1 TMAC/s) | [V53 novelty gate](algorithm-proposals/V53-fp8-bands.md) |
| V53 encoding search | COMBINATION | A03,A07,A10 | PARK (user-reported performance below 1 TMAC/s) | [V53 novelty gate](algorithm-proposals/V53-fp8-bands.md) |
| V54 SCAN32 pipeline diagnostic | CONTROL_ONLY / instrumentation; no new arithmetic | A07,A09,E01,E02 | APPROVE_FOR_MEASUREMENT | [V54 pipeline diagnostic](algorithm-proposals/V54-scan32-pipeline.md) |

| V55 Replay46 internal profile | CONTROL_ONLY / five-stage clock64 instrumentation; no arithmetic change | A09, V54 | APPROVE_FOR_MEASUREMENT | [V55 Replay46 profile](algorithm-proposals/V55-replay46-internal-profile.md) |

| V55.1 Replay46 sampled-timing correction | CONTROL_ONLY / diagnostic bug fix; no arithmetic change | V55 | APPROVE_FOR_MEASUREMENT | [V55.1 timing correction](../experiments/fp8/V55.1.md) |

| V56 Replay46 low-register isolated-stage profile | CONTROL_ONLY / four isolated diagnostic kernels; no arithmetic change | A09, V55.1 | APPROVE_FOR_MEASUREMENT | [V56 low-register Replay46 profile](algorithm-proposals/V56-low-register-replay46.md) |

| V57 One-hit Residue46 | VARIANT / controlled COMBINATION | A09, E01, V50 MODE18 | APPROVE_FOR_TEST | [V57 one-hit Residue46](algorithm-proposals/V57-onehit-residue46.md) |

| V59 packed K8 upper-grid replay | VARIANT with upper-grid exactness proof and packed borrow guard | A09, V50 MODE18, bounded15/replay31 | APPROVE_FOR_TEST; synthetic only; real same-run regression recorded | [V59 proof and model](../experiments/fp8/V59.md) |

| V60 UGER real-device cost audit | CONTROL_ONLY / instrumentation, no arithmetic change | A09, V50 MODE18, V56, V59 MODE22 | APPROVE_FOR_MEASUREMENT; V59 excluded from AUTO promotion | [V60 cost audit](algorithm-proposals/V60-uger-cost-audit.md) |

| V62 exact split-to-signed33 | VARIANT / keep signed33 sign through exact same K32 | E01, A09, V31/V50 | Candidate only; matched real admission/resource and time thresholds required | [V62 split signed33](algorithm-proposals/V62-split-signed33.md) |

| V64 XPlane exponent sidecar | A09/E01 VARIANT on V62 Split33; exact once-per-row/K32 exponent-mask generation with same-stream copying | V27/V30/V48/V59/V62/V63 | Candidate; subject to strict SM89 resource limits and original real-job ABBA | [V64 proof/budget](algorithm-proposals/V64-xplane-sidecar.md) |

| V65 overlapped exact B receipt | E05 variant of original queue28/V64; two exact tile slabs, pinned async receipt, direct resident Q | V30/V50/V64 | Private candidate, same authenticated job ABBA/live only | [V65 receipt proof](algorithm-proposals/V65-receipt-overlap.md) |

## V68 以后与历史索引

见 [后续研发索引](../research/ALGORITHM_LEDGER.md)、[实验问题](../research/FAILED_DESIGNS.md) 和 [115 个原始提交入口](../research/archive/INDEX.md)。QEarly F 重建只恢复既有实现，分类为 CONTROL_ONLY。原 709 参考保留。新增提案继续按本表模板登记，不能依据新分支名称认定数学创新。

- [Pair8](algorithm-proposals/V-R240-A3-Pair8.md): A01 CPU replay variant; isolated proposal, no release or power claim.
- Raw4 (`2c472822`): E03/E05 storage-only variant, bounded reuse of fully overwritten A buffers after successful K2 upload acknowledgment; baseline NR+TN. No arithmetic, seed, verifier, or power claim.
- [R240 CleanA](algorithm-proposals/V-R240-A3-CleanA.md): E05 host-only variant; omits duplicate clean A expansion after independent official authentication. Candidate only; no build or power result.
- [R240 OS16](algorithm-proposals/V-R240-A1-OS16.md): E03/E05 host producer variant; isolated raw A random-source candidate on the APool2+O3 control, no power result yet.
- [EcoSplit + QTrace](algorithm-proposals/V-R240-EcoSplit-QTrace.md): E03/E05 thread-scheduling variant and passive Q diagnostic, pending source review; no claimed power or throughput result.
- [R240 EventNotify](algorithm-proposals/V-R240-Q64-EventNotify.md): E05 Windows-only hot Q wait variant, no change to the proof contract or device instruction stream; pending static and real-job gates.

- [R240 ContextWait](algorithm-proposals/V-R240-ContextWait.md) E05 opt-in context scheduling control, no device arithmetic delta. GPU results pending.
  Host stub test passed for option parsing and flag preservation. CUDA build pending.
- [V100 E5M2-Tagless-DB / ZAnchor-DB / P3](algorithm-proposals/V100-e5m2-zanchor-db.md): A10/A08/A09/E02/E04 combined package (`V100_P1`, `V100_P1_P3`, `V100_P1_WF_P3`, `V100_P2_P3`) preserving `319`, `arm63`, `MODE4/18`, `V41/42`, and `F780` controls; RTX 4070 SUPER (`1cd4a61f`): Step 1 E5M2 HW probe PASS (`0` err, `0/16384` Pearl fb), Step 2 32,000-tile exact gate PASS (`0` diff, `125/125` hits, `0` spill, `3` CTAs/SM), Step 3 ABBA `CTRL_319` `9.1924 ms` (`7.3004 full TMAC/s`) vs `V100_P1` `10.6742 ms` (`-13.88%`, `real_fb=4`), `V100_P1_P3` `10.9420 ms` (`-15.99%`), `V100_P1_WF_P3` `11.7038 ms` (`-21.46%`), `V100_P2_P3` `21.1574 ms` (`-56.55%`). **PARK** V100 standalone scan rewrites; retain hardware-proven SM89 `E5M2 QMMA` spacing-8 anchor theorem for surgical integration into `CTRL_319`'s 709-instruction body.
- [V101 Surgical E5M2-319 + SP25 + Stage X-Ray](algorithm-proposals/V101-surgical-e5m2-319.md): `VARIANT` on `CTRL_319` (`V101_A`, `V101_A_AHEAD`, `V101_B_SP25`) + `V101_C` 5-stage `clock64` X-ray; RTX 4070 SUPER (`f4e11ef7`): Step 1 32,000-tile exact gate PASS (`0` diff, `78–80` regs, `0` spill, `3` CTAs/SM), Step 2 ABBA `CTRL_319` `9.4597 ms` (`7.0942 scan TMAC/s`) vs `V101_A_AHEAD` `9.7224 ms` (`-2.70%`), `V101_A` `9.8365 ms` (`-3.83%`), `V101_B_SP25` `9.8703 ms` (`-4.16%`). **PARK** dual-`tags+E5M2` (`13,312 B/side`) layout. Step 3 X-ray (`1,024,000` samples) proved `CTRL_319` spends **`54.5%` (`3,231 cyc`) in `S3_a2_tri`** and **`19.2%` (`1,138 cyc`) in `S0_StageBAR1`** (`S1_AnchorMMA` dropped `-283 cyc` with E5M2, offset by `+83 cyc` S0 traffic and `+87 cyc` `fb_flags`).
- [V102 FastEnd + Ahead + Slim-E5M2-319 + S3 X-Ray](algorithm-proposals/V102-fast-end-slim-e5m2.md): `VARIANT` (`V102_SELF319`, `V102_END`, `V102_AHEAD`, `V102_SLIM`) + `V102_S3_XRAY`; RTX 4070 SUPER (`cd6a8e4f`): Step 0/1 PASS (all 11 kernels `sm=89`, `local=0`, `3 CTAs/SM`, 32,000-tile exact gate `diff_words=0`, `hits=125/125`, `V102_SLIM` `stress_fb=10,974,111`, `real_fb=4`), Step 2 ABBA `CTRL_319` `10.1064 ms` (`6.6403 full TMAC/s`) vs `V102_SELF319` `10.0332 ms` (`+0.73%`), `V102_END` `10.3296 ms` (`-2.16%`), `V102_AHEAD` `10.4162 ms` (`-2.97%`), `V102_SLIM` `11.5917 ms` (`-12.81%`, despite `packA/B` `-15.8%/-16.8%`). **PARK** `fast_tri_end` (`S3d +547 cyc`: `POPC` competes on quarter-rate XU pipe + longer serial chain) and tagless `V+U` replay (`S3c +665.5 cyc`, `NON_S3 +540.4 cyc`). Step 3 X-ray (`4,096,000` samples) broke down `V102_SELF319` (`8,710.6 cyc/K32`, `iters=0.183`): `S3a=1047.1 (12.0%)`, `S3b_B5Peel=1583.4 (18.2%)`, `S3c_Replay=1377.9 (15.8%)`, `S3d_End=1041.6 (12.0%)`, `NON_S3=3660.6 (42.0%)`.
- [V103 DB2CTA + E5M2-RAW8 + Pure Ahead](algorithm-proposals/V103-db2cta-e5m2-raw8.md): `VARIANT`/`COMBINATION` (`V103_AHEAD3CTA`, `V103_DB2CTA`, `V103_E5M2_RAW8`, `V103_E5M2_DB2CTA`) + 5-stage `V103_XRAY`; RTX 4070 SUPER (`96888fb9`, CI `51397339074`): Step 0/1 PASS (all 13 kernels `sm=89`, `local=0`, 32,000-tile exact gate `diff_words=0`, `hits=125/125`, `E5M2` `stress_fb=10,974,111`, `real_fb=4`), Step 2 ABBA vs `CTRL_319` (`9.7464 ms` / `6.8855 full TMAC/s`): **`V103_AHEAD3CTA` `9.3988 ms` (`+3.70%` full / `+3.74%` scan, `7.1402 full TMAC/s`, `0` fb, `3 CTAs/SM` — RETAIN)**; `V103_DB2CTA` `9.6896 ms` (`+0.59%`, `2 CTAs/SM` — PARK); `V103_E5M2_RAW8` `10.2042 ms` (`-4.49%` — PARK); `V103_E5M2_DB2CTA` `10.6127 ms` (`-8.16%` — PARK). User-reported live mining: `7.04T` vs `6.92T` (`+1.73%`) at `245 W`, `6.5T` vs `6.5T` (`~0%`) at `175 W` power cap (latency-only gain does not cut Joules/K32). Step 3 X-ray (`4,096,000` samples) proved zero-bloat `11,264 B/side` `E5M2+RAW8` achieves **`S0=+9.5 cyc` & `S1=-327.8 cyc (-33.4%)`**, offset solely by **`S3=+638.3 cyc`** from 8× inlined cold fallback (`+536` insts, `+32 BRA`, `+16 LDS`) and `RAW8` replay; and proved `3 CTAs/SM` (`2801 SM-cyc/CTA`) beats `2 CTAs/SM` DB (`3087 SM-cyc/CTA`).
- [V104 PDB3CTA + E5M2 Single-Site Fallback](algorithm-proposals/V104-pdb3cta-e5m2-singlefb.md): `VARIANT`/`COMBINATION` (`V104_AHEAD3CTA` control, `V104_E5M2_SFB`, `V104_PDB3CTA` `31,104 B` `W_xor+S1_lin` + `aux[2]` 3-CTA DB, `V104_E5M2_PDB3CTA`) + 5-stage `V104_XRAY`; RTX 4070 SUPER (`910998c1`, CI `51507315501`): Step 0/1 PASS (all 4 production arms `80 regs`, `local=0`, `3 CTAs/SM`, `<16 KiB` L0 I-Cache, 32,000-tile exact gate `diff_words=0`, `hits=115/115`), Step 2 ABBA vs `CTRL_319` (`9.9717 ms` / `6.7299 full TMAC/s`): **`V104_AHEAD3CTA` `9.7398 ms` (`+2.38%` full / `+2.40%` scan, `6.8902 full TMAC/s`, `0` fb — RETAIN)**; `V104_PDB3CTA` `9.8729 ms` (`+1.00%`, `0` fb — PARK); `V104_E5M2_PDB3CTA` `10.0434 ms` (`-0.71%`, `real_fb=513` — PARK); `V104_E5M2_SFB` `10.0613 ms` (`-0.89%`, `real_fb=513` — PARK). Step 3 X-ray (`4,096,000` samples) proved **`V104_E5M2_SFB` beat `V104_AHEAD3CTA` by `-235.0 cyc` (`8462.5` vs `8697.5`, `-2.70%` cycles: `S1=-367.9`, `S3=+188.2` vs V103's `+638.3`)** yet ran `-3.2%` slower in wall-clock ms (`849.4` vs `902.1 cyc/ms`, `-5.85%` lower effective clock/throughput under TDP or pre-`max` `513` fb / schedule gap); `V104_PDB3CTA` lost `+170.6 cyc` (less L1 cache at `96.4 KiB` SMEM).
- [V105 S3 Hoist + E5M2 PACK8/mx-Gate/Spread + NVML Telemetry](algorithm-proposals/V105-s3-hoist-e5m2-mx-nvml.md): `VARIANT` (`V105_AHEAD3CTA`, `V105_AHEAD_HOIST`, `V105_E5M2_MX`, `V105_E5M2_SPREAD`) + `V105_NVML_METER` + 5-stage `V105_XRAY`; RTX 4070 SUPER (`02c2db09`, CI `51511708759`, `PL=175.0 W`): Step 0/1 PASS (all 13 kernels `0` spill, `3 CTAs/SM`, `0 SGXT`, 32,000-tile exact gate `diff_words=0`, `hits=122/122`, `real_fb=15`). **Step 2B unblended steady-state @ 175 W (`NVML`) PROVED native SM89 `FP8 E5M2 QMMA` breaks the power wall**: **`V105_E5M2_SPREAD` `10.0965 ms` / `6.6468 scan_TMAC/s` / `2504.0 MHz` / `174.89 W` / `0.03801 TMAC/W` (`+3.77%` vs `AHEAD3CTA`'s `6.4051` @ `2312 MHz`, `+3.06%` vs `CTRL_319`'s `6.4493` @ `2377 MHz` — NEW 175 W CHAMPION, RETAIN)**; `V105_E5M2_MX` `6.5705` @ `2496 MHz` (`+2.58%` — PARK); `V105_AHEAD_HOIST` `6.4664` @ `2379 MHz` (`+0.96%` — PARK). Iso-clock ABBA (`10 ms` rotation blending power window) still favored `V105_AHEAD3CTA` (`6.9660` vs `6.5582` full_TMAC) because V105 added `+128 cyc` hot `pair_mx` + `+157 cyc` `HOIST_AP` reg pressure over V104's `V104_E5M2_SFB` (`-235 cyc`).
- [V106 Spread-Lean + PACK8_V106 Single-Shift Replay](algorithm-proposals/V106-spread-lean-p8fast.md): `VARIANT` promoting `V105_E5M2_SPREAD` (`V106_BASE_SPREAD`) to primary `+0.00%` baseline; RTX 4070 SUPER (`f766260b`, CI `51516123332`, `PL=175.0 W`): Step 0/1 PASS (all 18 kernels `0` spill, `3 CTAs/SM`, `0 SGXT`, `<16 KiB`, 32,000-tile exact gate `diff_words=0`, `hits=120/120`). **Step 2B steady-state @ 175 W (`NVML`)**: **`V106_SPREAD_P8HOIST` `10.0230 ms` / `6.6955 scan_TMAC/s` / `2457 MHz` / `174.92 W` / `0.03828 TMAC/W` (`+0.79%` vs `V106_BASE_SPREAD` `6.6432`, `+3.23%` vs `AHEAD3CTA` `6.4858` — NEW 175 W CHAMPION, RETAIN)**; `V106_SPREAD_LEAN` `6.6116` (`-0.48%` — PARK); `V106_SPREAD_P8FAST` `6.5971` (`-0.69%`, `2430 MHz` — PARK). **Step 2 iso-clock ABBA**: **`V106_SPREAD_P8HOIST` `7.0242 scan_TMAC/s` (`+4.40%` vs `V106_BASE_SPREAD` `6.7282`**, closing 245 W gap to `AHEAD3CTA` `7.0693` to `-0.64%`!). Proved `HOIST_AP=true` (`-3× LDS.128`) wins BOTH iso-clock (`+0.94%`) AND 175 W clock (`+27 MHz`, `+1.49%` net).
- [V107 Dual-Hoist + LDSM.M88.4 B-Fragment Merging](algorithm-proposals/V107-hoist2-ldsmx4.md): `VARIANT` promoting `V106_SPREAD_P8HOIST` (`V107_BASE_P8HOIST`) to primary `+0.00%` baseline; RTX 4070 SUPER (`b19b2b94`, CI `51519536194`, `PL=175.0 W`): Step 0/1 PASS (all 16 kernels `0` spill, `3 CTAs/SM`, `0 SGXT`, `<16 KiB`, 32,000-tile exact gate `diff_words=0`, `hits=119/119`, `real_fb=490`). **Step 2B steady-state @ 175 W**: **`V107_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) RETAINED as 175 W champion at `9.9748 ms` / `6.7278 scan_TMAC/s` / `2406 MHz` / `173.05 W` / `0.03888 TMAC/W` (`+3.71%` vs `AHEAD3CTA` `6.4785`)**; all 3 candidates regressed and are **PARKED**: `V107_HOIST2` `6.6516` (`-1.13%` @ 175 W, `-1.79%` iso-clock despite `+54 MHz` clock — 80-reg scheduling cliff from `t0..t7 + ap0_h + ap1_h`), `V107_LDSMX4` `6.6063` (`-1.81%`, `+1080 cyc` X-Ray — 4-reg `LDSM.X4` dependency stall), `V107_HOIST2_X4` `6.5705` (`-2.34%`). Step 3 X-Ray proved `V107_BASE_P8HOIST` already beats `AHEAD3CTA` by `-399.4 cyc` overall (`S1+S2 = -420.8 cyc`) while losing `+301.3 cyc` in `S3_a2_tri` (`4028.0` vs `3726.7`) due to holding all 8 `t0..t7` regs live across `j=0..3`.
- [V108 True 4-Step E5M2_AHEAD + PACK8_V106 + Hoist0/1/2](algorithm-proposals/V108-e5m2-ahead.md): `VARIANT` against retained 175 W champion **`V106_SPREAD_P8HOIST` (`V108_BASE_P8HOIST` = `+0.00%`)**; RTX 4070 SUPER (`463948b2`, CI `51521819074`, `PL=175.0 W`, 3 runs): Step 0/1 PASS (all 16 kernels `0` spill, `3 CTAs/SM`, `0 SGXT`, 32,000-tile exact gate `diff_words=0`, `hits=111/111`, `real_fb=580`). **Step 2B steady-state @ 175 W**: **`V108_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) RETAINED as 175 W champion (`6.7653–6.8035 scan_TMAC/s`, `2402–2415 MHz`, `171.76–173.95 W`, `0.03907–0.03940 TMAC/W`)**; **PARK** `V108_E5M2_AHEAD_H2` (`-0.37%..-1.97%` @ 175 W, though `+42..+59 MHz` clock `2444–2469 MHz`), `V108_E5M2_AHEAD_H1` (`-1.78%..-2.97%` @ 175 W; won Step 2 iso-clock ABBA on all 3 runs at **`+0.55%..+0.81%`**, `7.0028–7.0697 scan_TMAC/s` beating both `BASE` and `AHEAD3CTA`), and `V108_E5M2_AHEAD` (`-2.73%..-3.90%`). Step 3 X-Ray proved freeing `t0..t7` cut `S3_a2_tri` by `-235.0 cyc`, but `4× VOTE.ANY` + losing `j=0` IMMA/QMMA overlap added `+170..187 cyc` (`S1`) + `+195..217 cyc` (`S2`) = `+312..388 cyc` `K32_TOT`.
- [V109 Early-TPACK (8→4 Regs) + Universal SWAR 0x44444444 Gate + Dual-Hoist](algorithm-proposals/V109-tpack-hoist2.md): `VARIANT` against retained 175 W champion **`V106_SPREAD_P8HOIST` (`V109_BASE_P8HOIST` = `+0.00%`)** (related to unverified `Astra-TOP8` `391b962`); RTX 4070 SUPER (`7335daa8`, CI `51549081615`, `PL=175.0 W`, 3 runs): Step 0/1 PASS (all 16 kernels `0` spill at full `-O3`, `3 CTAs/SM`, `922` K32 insts on `H2/H2_TA`, `32,000`-tile exact gate `diff_words=0`, `hits=162/162`, `real_fb=459`). **Step 2B steady-state @ 175 W (3-run mean)**: **`V109_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) RETAINED as 175 W champion (`6.8126 scan_TMAC/s`, `2431.7 MHz`, `171.72 W`, `0.03968 TMAC/W`, peaking at `6.8858` / `0.04010 TMAC/W`, `+4.62%` vs `AHEAD3CTA`)**; **PARK** all `TPACK` arms: `V109_TPACK_H2_TA` (`6.7374`, `-1.09%` @ 175 W despite **`2516 MHz (+84 MHz)`**, `-3.11%` iso-clock), `V109_TPACK_H2` (`6.7103`, `-1.49%` @ 175 W, `-2.18%` iso-clock), `V109_TPACK_H1` (`6.6958`, `-1.71%` @ 175 W, `-3.04%` iso-clock). SASS proved `TPACK` shifted `7× HMNMX2` off the idle FP16 pipe and added `+12 PRMT + 8 IADD3/LOP3 = +20` INT/ALU ops onto the 70%-saturated INT pipe (`PRMT: 16 → 28`), closing byte-packing `PRMT` compression on SM89.
- [V110 Warp-Uniform FAST_S3 + HOIST=2 & SLIM_OVL (S1[2] Overlap + SP25) + TURBO](algorithm-proposals/V110-fast-s3-slim-ovl.md): `NEW_MECHANISM`/`COMBINATION` against retained 175 W champion **`V106_SPREAD_P8HOIST` (`V110_BASE_P8HOIST` = `+0.00%`)**; RTX 4070 SUPER (`e9544138`, CI `51560706557`, `PL=175.0 W`): Step 0/1 PASS (all 9 prod/`_fb` kernels `80 regs`, `local=0`, `3 CTAs/SM`, `0 SGXT`, `PRMT=16`, L0 hot `10.88–12.75 KiB`, 32,000-tile exact gate `diff_words=0`, `hits=133/133`, `real_fb=506`). **Step 2B steady-state @ 175 W**: **`V110_BASE_P8HOIST` (`V106_SPREAD_P8HOIST`) RETAINED as 175 W champion (`9.9421 ms` / `6.7500 scan_TMAC/s`, `2456 MHz`, `171.92 W`, `0.03926 TMAC/W`, `+4.12%` vs `AHEAD3CTA` `6.4720`; iso-clock `7.2045`)**; **PARK** all 3 candidates: `V110_FAST_S3` (`-2.98%` @ 175 W / `-2.69%` iso), `V110_SLIM_OVL` (`-5.37%` @ 175 W @ `2682 MHz` / `-15.14%` iso), `V110_TURBO` (`-3.50%` @ 175 W / `-13.24%` iso). Step 3 X-Ray (`4,096,000` samples, `iters=0.184`) revealed: (1) `V110_FAST_S3` sped up ALL 4 measured stages (`S0=-56.2`, `S1=-58.3`, `S2=-13.7`, `S3=-97.4` = `-225.6 cyc`), yet `K32_TOT` rose `+111.2 cyc` because CTA `BAR.SYNC #2` gap grew `+336.8 cyc` (`1296.5 → 1633.3 cyc`) whenever ≥1 of 8 warps took the slower fallback path + untimed `tiny` LDGs; (2) `V110_SLIM_OVL` global `__ldg(p8)` inside `S3` replay stalled `S3` `+788.6 cyc` and trashed L2 (`K32_TOT +1219.6 cyc`), closing global-`PACK8` offload; (3) `V110_BASE_P8HOIST` itself wastes `1296.5 cyc (16.1%)` at `BAR.SYNC #2` and executes `48× IMAD.WIDE + 16× F2I + 28× I2FP` inside hot `tri_end`.
- [V111 Universal 32-bit I32_END + 128×64 B2X + E5M2_DB2CTA](algorithm-proposals/V111-i32-end-b2x-db2.md): `NEW_MECHANISM`/`COMBINATION` against retained 175 W champion **`V106_SPREAD_P8HOIST` (`V111_BASE_P8HOIST` = `+0.00%`)**; RTX 4070 SUPER (`74e54522`, CI `51734867675`, Artifact `17828991920`, `PL=175.0 W`): Step 0/1 PASS (all 17 kernels `0` spill, `0 SGXT`, `<16 KiB` L0 hot, `3/3/2/2/3 CTAs/SM`, `32,000`-tile exact gate `diff_words=0`, `hits=117/117`). **TWO NEW CHAMPIONS**: (1) **Step 2B steady-state @ 175 W**: **`V111_E5M2_DB2CTA` `9.8155 ms` / `6.8371 scan_TMAC/s` (`+1.88%` vs `V111_BASE_P8HOIST` `6.7106`, `+7.29%` vs `AHEAD3CTA` `6.3727` | `2418 MHz` | `175.17 W` | `0.03903 TMAC/W`, `GAP -34.5%`/tile) — NEW 175 W CHAMPION (PROMOTE TO PRIMARY BASELINE FOR V112 / RETAIN)**; (2) **Step 2 iso-clock ABBA**: **`V111_I32_END` `9.1832 ms` / `7.3078 scan_TMAC/s` (`7.2308 full_TMAC/s`, `+2.60%` vs `BASE_P8HOIST` `7.1227`, `+2.05%` vs `AHEAD3CTA` `7.1608`; `6.7131` @ 175 W / `2338 MHz`) — NEW 245 W / ISO-CLOCK CHAMPION (RETAIN)**; (3) `V111_B2X_128x64` `-0.24%` @ 175 W (`6.6947` @ **`2715 MHz`, `+297 MHz` vs `DB2CTA`, `64.1 W/GHz`**) / `-12.75%` iso-clock — **PARK** single-buffered 13-row variant (proved `-48%` B GDDR6X power savings, held back by `4%` duplicated `row 24` tail, single-buffered `GAP +372.8 cyc`, and `4× VOTE`).
- [V112 DB2_PIPE + 4-Slab B2X_STAG_DB + DB2_CTRLEND + I32_OPT](algorithm-proposals/V112-db2-pipe-stag-b2x.md): `VARIANT`/`COMBINATION` promoting verified V111 175 W champion **`V111_E5M2_DB2CTA` (`V112_BASE_DB2` = `+0.00%`)** to primary baseline (with 30-scan Step 2B pre-burst warmup); tests: (1) `V112_DB2_PIPE` (`2 CTAs/SM`, `49,920 B`, shared `sh = e<<23` `-32` hot insts + `128`-reg software-pipelined `IMMA(j+1)`/`bp(j+1)` + `cp.async.cg` after `S1`), (2) `V112_DB2_CTRLEND` (`tri_end_ctrl` 175 W `W/GHz` ablation), (3) `V112_B2X_STAG_DB` (`2 CTAs/SM`, `49,920 B` 4-slab staggered ping-pong `128×64` + zero-tail `row 24` compute + `1.0 BAR/tile` + full `SPREAD` + `-48%` B GDDR6X), (4) `V112_I32_OPT` (`3 CTAs/SM`, `80 regs`, `V111_I32_END` + shared `e<<23` + `cp.async.cg`). Build & RTX 4070 SUPER verification pending.




