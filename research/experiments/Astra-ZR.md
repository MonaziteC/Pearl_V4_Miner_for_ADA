# Astra-ZR v1（ZeroReplay + SM89 Unlock Probe）

2026-12-30 在真实 **RTX 4070 SUPER（SM89，58 SM，175 W，已 `nv unlock` 解锁 FP16/32）** 上完成全量 32,000-tile 比特精确门禁、硬件张量核心峰值实测、ABBA 与 80-scan NVML 稳态测试。

- **Commit**：`0db19dcd1f4d573abe6aa252ab22f644bb65a64b`（`research`）
- **CI Run**：[`#52849919303`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52849919303)
- **Windows Bundle**：`Pearl-Ada-Astra-ZR-Windows-0db19dcd1f4d573abe6aa252ab22f644bb65a64b`（DLL SHA256 `b1cf594aed91fce6a6ef1ce760b9a85f9ce8c66ec38a00f4e08bf60928d3872e`）

## 1. `[SM89_UNLOCK_PROBE]` 真实硬件张量核峰值实测

| 指令 | 实测峰值 (TMAC/s) | 折算 TOPS / TFLOPS | 结论 |
|---|---:|---:|---|
| `IMMA.16832.S8.S8` | **153.97 TMAC/s** | 307.94 TOPS | 4-IMMA 峰值 38.5 T |
| `QMMA.16832.F32.E4M3` | **145.88 TMAC/s** | 291.76 TFLOPS | **已真实解锁 2×**（4-IMMA + 4-E5M2 联合 Tensor 顶升至 **30.3 T**） |
| `HMMA.16816.F32.F16` | **77.57 TMAC/s** | 155.15 TFLOPS | **`F32/F16_ratio = 0.985`（`UNLOCKED_1:1` 满血解锁！）** |
| `HMMA.16816.F16.F16` | **78.78 TMAC/s** | 157.56 TFLOPS | 基准对照 |

## 2. 正确性与资源门禁

- CPU 自检：`[N9_CPU] PASS`, `[D14_CPU] PASS`, `[R256_CPU] PASS`, `[ZR_CPU] PASS Z9_pairs=3840 z10_saved=1 quad4_trials=32768 quad4_steps=605305`。
- GPU PTX 探针：`[ZR_GPU] PASS per-j single-VOTE N9 & Z9 quad masks + d>=15 sticky PTX=23552`。
- 全量 32,000-tile 比特精确门禁（vs `CTRL_319` + 16-tile CPU 标量真值）：
  - **Stress**：全部 4 个 Arm `diff_words=0`, `hits=130/130`, `nodig_hits=130`, `fb=168653267` **PASS**。
  - **Regular**：全部 4 个 Arm `diff_words=0`, `hits=126/126`, `nodig_hits=126`, `fb=504` **PASS**。

## 3. RTX 4070 SUPER（58 SM, 175 W）实机吞吐对照

### Step 2 ABBA（6 rounds / 12 samples，vs 冠军 `ASTRA_R256_EB6`）

| Arm | Regs / Loop | packA_ms | scan_ms | full_ms | scan_TMAC | full_TMAC | vs_R256 (Full) | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ASTRA_R256_EB6` *(对照)* | 128 / 14.77 KiB | 0.0582 | 7.0999 | 7.1617 | 9.4521 | 9.3705 | +0.00% | — |
| **`ASTRA_ZR_FAST`** | **121** / 14.53 KiB | 0.0588 | **7.0502** | **7.1178** | **9.5187** | **9.4283** | **+0.62%** | **10/12** |
| `ASTRA_ZR_QUAD4` | 124 / **13.67 KiB** | 0.0555 | 7.3795 | 7.4347 | 9.0940 | 9.0264 | -3.67% | 2/12 |
| `ASTRA_ZR_Z9` | 124 / 14.44 KiB | 0.0579 | 7.9734 | 8.0421 | 8.4166 | 8.3447 | -10.95% | 0/12 |

### Step 2B 80-Scan NVML 稳态 Burst（20 warmup + 60 timed, PL=175.0 W）

| Arm | full_ms | full_TMAC | vs_R256 | SM_MHz | Power_W | TMAC/W |
|---|---:|---:|---:|---:|---:|---:|
| `ASTRA_R256_EB6` | 7.4695 | 8.9844 | +0.00% | 2572.5 | 161.63 | **0.05559** |
| `ASTRA_ZR_FAST` | 7.4966 | 8.9519 | -0.36% | 2460.0 | 173.63 | 0.05156 |
| **`ASTRA_ZR_QUAD4`** | **7.4508** | **9.0070** | **+0.25%** | 2572.5 | 174.60 | 0.05159 |
| `ASTRA_ZR_Z9` | 8.1666 | 8.5854 | -4.44% | 2640.0 | 174.45 | 0.04921 |

## 4. 关键工程结论

1. **`ASTRA_ZR_FAST` 成为新 ABBA 冠军**（`9.5187 Scan / 9.4283 Full`，`10/12` 胜，寄存器从 `128 → 121`），证明外提 SMEM 指针的 `d14_onehot_u_fast` + 单 `VOTE` 有效；但 `zr_quad_pre` 引入了 `+9` 条热 INT32 且抬高稳态功耗（`161.6 W → 173.6 W` 导致稳态降频到 `2460 MHz`）。
2. **`ASTRA_ZR_QUAD4`** 虽然将重放迭代减少 `-17.7%` 且在 175 W 稳态下以 `9.0070 T`（`+0.25%`）小胜 `R256_EB6`，但四路 `selp` 将单次迭代指令膨胀到 ~50 条，ABBA 净输 `-3.67%`。
3. **`ASTRA_ZR_Z9` 证伪并封存**：非对称 `Z9` 新增 `+42` 条热 INT32，净亏 `-10.95% (0/12)`。
4. **解锁版 `HMMA.16816.F32`（77.57 T）算力边界**：尽管 `nv unlock` 100% 真实解锁至 1:1，但在精确 Pearl V4 下 `HMMA8` 仍需 `N9F` 裁剪、SMEM 膨胀至 `>52 KB`（跌回 1 CTA/SM）、且需要 `80` 条 XU `F2I/I2FP` 或 `448` 条 FP32 `TwoSum`，综合上限仍低于已解锁 `QMMA.F32` 加持的 `4-IMMA + E5M2`（Tensor 顶 30.3 T）。
