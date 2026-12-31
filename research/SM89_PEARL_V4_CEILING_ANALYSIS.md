# Pearl V4（B200 25-bit 共识）在 Ada Lovelace（SM89）架构上的理论算力上限分析报告

> **用途**：供外部 GPU / CUDA 架构师与算法审核人员评审。
> **评估对象**：NVIDIA GeForce RTX 4070 SUPER（`AD104`，`sm_89`，**58 SM**，**48 MiB L2**，**175.0 W PL**，已通过 `nv unlock` 解锁 1:1 满血 `HMMA.F32` 与 `QMMA.F32`）。
> **核心结论**：
> 1. 在严格遵守 **100% 比特精确 B200 25-bit 共识**的前提下，当前冠军范式 **`INT8 4-IMMA + INT32`（`ASTRA_R256_EB6`）** 在 58 SM / 175 W 下的真实工程算力上限为 **`11.0 – 12.5 TMAC/s`**（短时高频峰值约 **`12.6 – 13.7 TMAC/s`**）；当前实测（稳态 `8.98–9.03 T`，峰值 `9.79–9.86 T`）已达该路线架构天花板的 **75%–85%**。
> 2. 脱离具体算法，仅按 SM89 硬件张量核与单发射（single-issue SMSP）物理约束推演：4-IMMA + E5M2 纯 Tensor 裸算极限（0 ALU / 0 冷路径 / 0 同步）为 **`30.3 – 32.1 TMAC/s`**；而任何需要 `> 520 cyc/K32` 的方案都不可能在 58–60 SM 的 SM89 卡上达到 `40 T+`（该区间属于原生支持 25-bit FP8 MMA 的 Blackwell `sm_120`）。
> 3. 本文第 6 节显式给出 **4 条可证伪条件（Falsification Conditions）**，明确标注推翻上述上限所需突破的确切前提。

---

## 1. 任务不变量与共识协议约束（为什么不能做近似预筛选）

Pearl V4 挖矿单次扫描的矩阵形状固定为：
- $M = 1600,\; N = 10240,\; K = 4096$，输入元素为 E4M3 FP8（`s | eeee | mmm`，bias = 7）。
- 单次完整扫描逻辑 MAC 总量：
  $$\text{MACs}_{\text{scan}} = 1600 \times 10240 \times 4096 = 67{,}108{,}864{,}000 = 0.067108864\;\text{TMAC}$$
- **B200 25-bit 串行归约协议**（每 $K=32$ 步执行一次，共 $4096/32 = 128$ 个强依赖串行步）：
  1. 确定当前 32 项乘积的最大指数 $\text{top} = \max_k e_p(k)$ 及上一步 FP32 累加状态 `state` 的指数 $e_c$，取对齐锚点 $\text{anchor} = \max(\text{top}, e_c)$；
  2. 将全部 32 个乘积与上一步 `state` 统一按步长 $\text{grid} = 2^{\text{anchor}-25}$ **向零截断（RTZ）** 对齐到 25-bit 整数网格；
  3. 对齐后精确求和，并按 **RTZ（Round Toward Zero）** 舍入回 IEEE-754 FP32 作为下一步的 `state`。
- **强密码学摘要门控（不可近似）**：
  - 在全部 128 个 K32 步结束后，内核将每个 `16×32` 输出块（512 个 FP32 输出字）直接送入 256-bit 密码学哈希生成摘要 `d[0..7]`，与目标难度 `bound[0..7]` 逐字比较（见基线代码 `v122_epilogue_tile` / `v100_scan_p1` 末尾 `digests` 与 `bound` 比较逻辑）。
  - **推论（协议不变量）**：16,384,000 个输出 FP32 中**任意 1 个单元偏差 1 ULP** 都会导致该 `16×32` tile 的 256-bit 哈希完全翻转，使对应 Share 失效。因此，所有性能边界分析均建立在 **100% 比特精确（Stress + Regular 全量 32,000 tiles `diff_words = 0`）** 基础上，不讨论会丢失有效 Share 的有损近似。

---

## 2. 实测硬件基线与 SM89 微架构校准公式

### 2.1 目标硬件真卡实测参数（RTX 4070 SUPER，`sm_89`）

通过自研硬件探针 `[SM89_UNLOCK_PROBE]`（已归档于 [`research/experiments/Astra-ZR.md`](experiments/Astra-ZR.md) 与 [`research/experiments/Astra-TClipU4.md`](experiments/Astra-TClipU4.md)）在目标实卡上直接测得：

| 硬件部件 / 指令 | 实测峰值 | 等效单 SMSP 吞吐（4 SMSP / SM） | 备注 |
|---|---:|---|---|
| SM 数量 / L2 / 功耗墙 | **58 SM** / **48 MiB** / **175.0 W** | 128 KiB 统一 SMEM+L1（SMEM 上限 100 KiB） | `AD104`，NVML 实测确认 |
| `IMMA.16832.S8.S8` | **153.97 TMAC/s**（307.94 TOPS） | **16 cyc / warp**（4,096 MACs / inst） | 4-IMMA 裸顶 38.49 T |
| `QMMA.16832.F32.E4M3` | **145.88–146.20 TMAC/s**（292 TFLOPS） | **16 cyc / warp**（4,096 MACs / inst） | 已解锁 1:1；内部仅 ~13-bit FP22 累加 |
| `HMMA.16816.F32.F16` | **77.57–77.58 TMAC/s**（155.15 TFLOPS） | **16 cyc / warp**（2,048 MACs / inst） | `F32/F16_ratio = 0.985`（**已满血解锁 1:1**） |
| `HMMA.16816.F16.F16` | **78.78–78.98 TMAC/s**（157.97 TFLOPS） | **16 cyc / warp**（2,048 MACs / inst） | 解锁校验对照 |
| Warp 调度器 | 单发射（Single-Issue） | **1 inst / cyc / SMSP**（4 inst/cyc/SM） | NVIDIA Ada Lovelace 白皮书 |
| INT32 ALU（含 `IMAD` / `LOP3` / `SHF`） | 16 宽 / SMSP（与半数 FP32 共享） | **2 cyc / warp**（`IMAD.WIDE` 为 4 cyc） | **SM89 核心瓶颈管线** |
| FP32 ALU（`FADD` / `FMUL` / `FFMA`） | 32 宽 / SMSP（16 专用 + 16 共享） | **1 cyc / warp**（与 INT32 争抢共享半区） | 受单发射槽限制仍 $\ge 1$ cyc/inst |
| SFU / XU（`F2I` / `I2FP` / `MUFU`） | 4 宽 / SMSP | **8 cyc / warp** | — |
| L0 Instruction Cache | 16 KiB / SMSP | 主循环 $> 16.0$ KiB 触发明显取指崖线 | 已在 `R256`/`TClip`/`TClipU4` 多次复现 |

### 2.2 吞吐量与单步周期数（`cyc/K32`）精确换算恒等式

在标准 `64×64` CTA（256 线程 = 8 warps/CTA，每 SMSP 分配 **2 warps**，每 lane 维护 16 个累加器）分解下：
- 单次扫描共 $(1600/64)\times(10240/64) = 4{,}000$ 个 CTA，每个 CTA 执行 $128$ 个 K32 步，合计 $512{,}000$ 个 `CTA-K32` 步。
- 在 $S = 58$ 个 SM、有效 SM 频率 $f_{\text{GHz}}$ 下，单次扫描耗时与吞吐量满足精确恒等式：
  $$\text{scan\_ms} = \frac{512{,}000 \times (\text{cyc/K32})}{58 \times f_{\text{GHz}} \times 10^6}$$
  $$\text{scan\_TMAC/s} = \frac{0.067108864}{\text{scan\_ms} \times 10^{-3}} = \frac{7{,}602.176 \times f_{\text{GHz}}}{\text{cyc/K32}}$$

> **推论**：在 175 W 稳态频率 $f \approx 2.50\text{–}2.65\text{ GHz}$ 下，分子约为 **`19,005 – 20,146`**：
> - 要达到 **10 T**：`cyc/K32` 必须 $\le 1{,}900\text{–}2{,}015$；
> - 要达到 **12 T**：`cyc/K32` 必须 $\le 1{,}584\text{–}1{,}679$；
> - 要达到 **15 T**：`cyc/K32` 必须 $\le 1{,}267\text{–}1{,}343$；
> - 要达到 **40 T**（即便是 60 SM 的 4070 Ti @ 2.70 GHz）：`cyc/K32` 必须 **$\le 531$**。

### 2.3 模型与真卡实测的交叉校准（误差 `< 1%`）

| 实测内核 | 真卡实测 `scan_TMAC` | 实测频率 `SM_MHz` | 反推 `cyc/K32` | 微架构底向周期分解 | 吻合度 |
|---|---:|---:|---:|---|---|
| **`ASTRA_R256_EB6`**（稳态 80-scan） | 9.044 (`full` 8.980) | 2505.0 | **2,105.6** | `408 INT32 × 4 = 1,632` + 冷路径 `~220` + 同步/尾声 `~240` = **`2,092`** | **99.4%** |
| **`ASTRA_R256_EB6`**（短时 ABBA 峰值） | 9.877 (`full` 9.771) | ~2700 | **2,078** | 同上（同频 IPC 恒定，纯算力受限特征） | **99.3%** |
| **`HMMA M0_HMMA8_UNPACK`**（纯 8-HMMA+解包） | 15.364 | 2685.0 | **1,328.5** | `32 HMMA × 16 × 2 = 1,024` Tensor 周期 / `0.77` 效率 | 符合预期 |
| **`HMMA M1_HMMA_E10_HOT`**（仅热路径，无冷路径） | 6.593 | 2685.0 | **3,096.2** | `~1,150 热指令 × 2 warp/SMSP = 2,300` 发射下限 / `0.74` IPC = **`3,108`** | **99.6%** |

---

## 3. 四层理论上限推导

### 第 1 层：各 Tensor 原语的纯硬件裸算极限（假设 ALU / 对齐 / 裁剪 / 同步 = 0 周期）

| Tensor 路线 | 满足 25-bit B200 精确性的最小分解 | 每 `CTA-K32` Tensor 周期（2 warp/SMSP） | 裸算极限（2.55–2.70 GHz） | 结论 |
|---|---|---:|---:|---|
| 原生 FP8 `QMMA.F32.E4M3` | **无可行 1-pass 分解**（内部累加器仅 ~13-bit FP22；历史 `V51` 45% 回退，无损需 $\ge 10$ 段） | $\ge 1{,}280$ | $< 5\text{ T}$（含重构） | **数学淘汰** |
| INT4 `IMMA.U4` | Ada SM89 已移除 Ampere 原生 INT4 Tensor 硬件阵列（`Astra-TClipU4` 实证 `2700 MHz` 仅 `7.65 T`） | 非 2× 速率 | 低于 `IMMA.S8` | **硬件淘汰** |
| 解锁 1:1 `HMMA.16816.F32`（`e_cut=10`） | 硅片反例实证 `e_cut=8/9` 在 `7×448²+25×2.25²` 下溢出 24-bit，无条件精确必须 `e_cut=10`（3 段均 $\le 23$-bit），且真卡 `L×L≠0` Warp 触发率 `99.99%` → **必须 8-HMMA/j = 32 HMMA/warp** | `1,024`（加 `4 QMMA` 锚点 = `1,152`） | `19.9 T`（纯 HMMA）；含解包实测 `M0 = 15.36 T` | **单发射热尾声过大，实测 `M1=6.59 T`** |
| **2-Limb Radix-256 `4-IMMA.S8 + 1-QMMA.E5M2`** | 全部 254 个有限非 tiny E4M3 精确满足 $y = 256u + v$（$u\in[-112,112], v\in[-128,120]$），无第 3 张 `W` 矩阵，4 条 `IMMA.S8` + 1 条 `E5M2 QMMA` | `16×16×2 + 4×16×2 = 640` | **`30.3 – 32.1 TMAC/s`** | **SM89 已知最高 Tensor 效率路线** |

> 注：传统 `R240` Karatsuba 虽仅用 `3-IMMA`（`512` Tensor 周期），但引入第 3 张 `W` 面板（`+2,048 B/side`、`+11.5 KB` SMEM、`+5 LDSM`、`+1 LDGSTS`）与 `16×` 半速率 `IMAD.WIDE`，真机实测稳态落后 `R256_EB6` 达 `-15.96%`（`7.79 T` vs `9.03 T`，见 [`Astra-R256.md`](experiments/Astra-R256.md)）。

---

### 第 2 层：当前 `INT8 4-IMMA + INT32` 基线家族（`R256`）的真实架构天花板

基于 `cuobjdump --dump-sass` 对冠军核 `ASTRA_R256_EB6`（提交 `0b0b58e` / `1a4136c`，`loop_kb = 14.77 KiB < 16 KiB`，`0 spill`，`0 LDG`，`SMEM = 38.4 KB`，`2 CTAs/SM`）的完整指令级解剖：

1. **当前热循环指令构成（每 warp 每 K32，16 个累加器）**：
   - 总热指令：**`532` 条/warp**，其中 **热 INT32 = `408` 条/warp（平均 `25.5` 条 INT32 / 累加器 / K32）**。
   - **408 条热 INT32 的功能归属分解**：
     - **A. 锚点与缩放参数（`~64` INT32，4.0/acc）**：`E5M2` 结果提取（`PRMT`）、与 `prev` 合并取最大指数（`HMNMX2`/`SHF`）、生成 `sc` 与 `clip` 掩码（`IMAD`/`BMSK`）；
     - **B. `N9` 精确裁剪掩码 + `s1_peel` 单击剥离（`~144–160` INT32，9.5/acc）**：5 平面位运算判定全部 32 项乘积是否触发 B200 裁剪、符号异或 `sx`、以及单裁剪项的快速分支免回放剥离（`LOP3`/`ISETP`/`VOTE`）；
     - **C. Radix-256 双 limb 精确重构与 `prev` 合并（`~96` INT32，6.0/acc）**：`hi_b = (uu<<8) + cr`、偏置抵消模 $2^{32}$ `ShiftSplit`（`SHF.L.WRAP` + `SHF.R.WRAP` + `IADD3`）并扣除 `neg_j`；
     - **D. 循环控制 / SMEM 地址 / `LDGSTS` / `LDSM` / 寄存器流转（`~88–104` INT32，6.0/acc）**。
2. **冷路径不可消除项（真实 Pearl 分布）**：
   - 单累加器冷路径概率（`tiny || clip>=2`）虽仅 **`0.874%`**，但在 `16×8` 相关矩阵块（32 lanes × 4 accs = 128 accs）下，Warp 级 `__any_sync` 触发率实测达 **`31.28%`**（触发时平均活跃 `2.28 / 32` lanes）。
   - 该部分即使经由 SMEM one-hot 极简回放（`0 LDG`，`28` 条/iter），在 2 warp/SMSP 下仍消耗 **`~180–260 cyc/K32`**。
3. **极限压缩估算（乐观下界）**：
   - 假设通过后续算法与指令调度极限优化，将热 INT32 从 `408` 再压缩 **-22% ~ -26%** 至 **`300 – 320` 条/warp**（即每累加器压到极限 `18.75–20.0` 条 INT32，同时不增加 `loop_kb >= 16 KB`、不触发 `spill`、不爆 `48 MiB` L2）：
     - INT32 管线硬下限：$300 \times 2\text{ cyc} \times 2\text{ warp/SMSP} = \mathbf{1{,}200\text{ cyc/K32}}$（`320` 条对应 **`1,280 cyc/K32`**）；
     - 叠加不可消除的 `31.3%` Warp 冷路径 + `BAR.SYNC` + Scoreboard/收尾开销（从当前 `~460 cyc` 极限压缩至 **`~300–350 cyc/K32`**）；
     - **真实最小 `cyc/K32` 下限**：**`1,500 – 1,630 cyc/K32`**。
   - 代入已校准恒等式 $\text{scan\_TMAC/s} = 7{,}602.176 \times f_{\text{GHz}} / (\text{cyc/K32})$：
     - **175 W 稳态频率（`2.50 – 2.60 GHz`）**：`scan = 11.7 – 13.2 T` → 计入 `packA`（`~0.055 ms`，约 `-0.8%`）后，**工程实际天花板为 `11.0 – 12.5 Full TMAC/s`**；
     - **短时高 Boost 峰值（`2.70 GHz`）**：最高约 **`12.6 – 13.7 Full TMAC/s`**；
     - **极端零损耗理论红线（假设 0% 冷路径、0 BAR 延迟、100% IPC、仅计 300 条 INT32 = `1,200 cyc/K32` @ `2.55 GHz`）**：**`16.15 TMAC/s`**（工程不可达的绝对数学硬墙）。

---

## 4. 全部已实测替代路线的真卡证伪证据矩阵

在得出上述上限前，我们并未仅靠纸面推演，而是把 **6 条不同硬件管线方案** 全部编译为 SM89 实码、通过 32,000-tile Stress + Regular `diff_words = 0` 比特精确门禁，并在同一张 RTX 4070 SUPER（58 SM / 175 W / 已解锁 1:1）上实测证伪：

| 方案（Commit / CI Run） | 核心思路（试图利用的闲置部件） | Regs / Spill | SMEM / L2 占用 | Loop KB | 热指令 / 热 INT32 | 实测峰值 (TMAC/s) | 80-Scan 稳态 (SM MHz / W) | 实卡证伪根因 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`ASTRA_R240_N9FR`** (`57b84c6`) | 3-IMMA Karatsuba | 127 / 0 | 49.9 KB / 42.1 MiB | 14.92 | 533 / 406 (+16 `IMAD.WIDE`) | 8.97 | 7.79 (2168 MHz / 166 W) | `IMAD.WIDE` 2-slot + 第 3 张 `W` 面板带宽与 SMEM 过大 |
| **`ASTRA_R256_EB6`** (`0b0b58e`, **当前冠军**) | 2-Limb 4-IMMA + 模 $2^{32}$ `ShiftSplit` | 128 / 0 | **38.4 KB** / **34.7 MiB** | **14.77** | **532 / 408** (`0 WIDE`) | **9.77–9.88** | **8.98–9.03** (2505–2550 MHz / **163–174 W**) | INT32 管线 77.5% 饱和（`1,632 / 2,105 cyc`） |
| **`ASTRA_ZR_FAST`** (`0db19dc`) | 单 `VOTE` + 外提冷指针 | 121 / 0 | 38.4 KB / 34.7 MiB | 14.53 | 535 / 417 | **9.81–9.90** | 8.57–8.95 (2378–2460 MHz / 175 W) | +9 INT32 与 +12 W 功耗触发 175 W 降频 |
| **`ASTRA_R256_RCP`** (`136c57b`, [`#52914902828`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52914902828)) | `MUFU.RCP + FMUL` 卸载 carry 到闲置 XU/FP32 | 127 / 0 | 38.4 KB / 34.7 MiB | 14.81 | 545 / **389 (-19)** | 9.05 (-2.88%) | 8.49 (2400 MHz / 175.1 W) | 总热指令反增 +13、3 跳延迟链、动态功耗 +9.3 W 降频 |
| **`ASTRA_TCLIP7`** (`05bf1af`, [`#52909852702`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52909852702)) | 7-IMMA `{5,7}` 代数张量裁剪计数 | 120 / 0 | 50.2 KB / **49.7 MiB** | 15.45 | 513 / **370 (-47)** | 6.20 (-36.6%) | 6.46 (**2790 MHz** / 174 W) | 超过 48 MiB L2 引发 thrashing + 31.4% Warp 冷 `LDG.128` |
| **`ASTRA_TCLIP_U4`** (`136c57b`, [`#52914902828`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52914902828)) | 零 LDG 4-bit `IMMA.U4` 张量裁剪 + RCP | 113 / 0 | 46.1 KB / 42.2 MiB | 15.73 | 529 / **359 (-49)** | 7.14 (-23.3%) | 7.65 (**2700 MHz** / 174 W) | Ada 移除原生 INT4 Tensor 硬件，+21.6% 流量与 Tensor 阻塞 |
| **`ASTRA_HMMA` Phase-1** (`1efbf34`, [`#52973736323`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52973736323)) | 解锁 1:1 `HMMA.F32` (`e_cut=10`) + 全 FP32 Magic-Grid + 纯 FP32 `TwoSum/RTZ4` | 117–128 / 0 | **21.0 KB** / 16.4 MiB A | `M0` 4.16 / `M1` 17.72 / `M2` 26.45 | `M1`: **1,237** (`464 FADD` + `431 INT32` + `120 FP16`) | `M0`: **15.36** / `M1`: **6.59** / `M2`: **3.03** | `M3` (3-CTA, 171 spill): **1.77** | **SM89 单发射铁律**：总热指令暴增 2.3×（`3,096 cyc/K32`），且真卡 Warp 冷触发率 `48.59% / j`（`89.74% / step`） |

**从上述 6 组真卡实验提炼出的 SM89 三条铁律**：
1. **单发射总指令预算铁律**：由于 SM89 每 SMSP 仅单发射且 FP32 半区与 INT32 共享，**任何以总热指令大幅膨胀换取 INT32 转移的跨管线方案**（例如 `HMMA` 用 `464 FADD + 120 FP16` 换重构，或 `RCP` 用 2 条 XU/FP32 换 1 条 `IADD3`）都会被发射槽或动态功耗反噬。
2. **工作集 48 MiB L2 + 0 内循环 `LDG` 铁律**：一旦面板步长超过 `~12 KB/side`（工作集 `> 48 MiB`）或在 31%+ 的 Warp 冷分支里引入 `LDG`，实卡立刻呈现 `2700–2790 MHz` 高频内存停顿特征（`R256_NOP8` `-23.3%`，`TCLIP7` `-36.6%`）。
3. **16 KiB L0 I-Cache 与 0 Spill 铁律**：主循环 `> 16.0 KiB` 或强压 3-CTA（`80 regs`）触发本地内存溢出（`M3`: 171 `LDL/STL` → `1.77 T`）均导致吞吐断崖下跌。

---

## 5. 关于“RTX 4070 Ti 跑 40 T+”传闻的物理核查

套用已校准恒等式，对于 **RTX 4070 Ti（`AD104`，`60 SM`，假设满血 `2.70 GHz`）**：
$$\text{scan\_TMAC/s} = \frac{0.067108864 \times 60 \times 2.70 \times 10^9}{512{,}000 \times (\text{cyc/K32})} = \frac{21{,}233.66}{\text{cyc/K32}}$$
要达到 **`40 TMAC/s`**，必须满足：
$$\text{cyc/K32} \le \frac{21{,}233.66}{40} = \mathbf{530.8\;\text{cyc/K32}}$$

但即便不计任何对齐、裁剪、RTZ、内存加载、同步指令：
- `4-IMMA.S8 + 1-QMMA.E5M2` 仅纯 Tensor 发射周期就需要 **`640 cyc/K32`**（已超过 `530.8`）；
- `8-HMMA.16816.F32` 仅纯 Tensor 发射周期就需要 **`1,024 cyc/K32`**（接近 2 倍超标）；
- 唯一能在 SM89 上做到 `cyc/K32 <= 530` 的硬件指令是 **单次原生 `QMMA.F32.E4M3`（`128 cyc/K32`）**——但 Ada 的 `QMMA` 内部累加器仅 ~13-bit FP22，无法通过 Pearl V4 25-bit 精确共识校验。

因此，对于严格符合 Pearl V4 B200 25-bit 共识的挖矿程序，**SM89 60-SM 显卡在物理上不可能达到 `40 T+`**；该算力区间对应的是原生硬件即实现 B200 25-bit FP8 MMA 的 **Blackwell（`sm_120`，如 RTX 5070 Ti / 5080 / 5090）**，或是非严格 25-bit 精确 / 不同算法版本（v3/近似测试）的读数。

---

## 6. 审核清单：本上限分析的显式前提与 4 条可证伪条件

为便于外部专家直接针对性审查，本报告结论严格依赖以下前提；**若存在满足任一条件的新发现，则对应上限将被推翻**：

1. **证伪条件 A（突破 `INT8+INT32` 指令密度墙）**：若能构造出一种全新的 100% 比特精确 25-bit B200 数学分解，同时满足：① Tensor 周期 $\le 640\text{ cyc/K32}$（$\le 4$ 次 `IMMA.S8` 或 $\le 4$ 次 `HMMA`）；② 热 INT32 降至 **`< 250` 条/warp**（且总热指令 `< 480` 条/warp，不触发单发射瓶颈）；③ 工作集 $\le 48\text{ MiB}$ L2、`loop_kb < 16 KiB`、`0 spill`、`0 LDG`。满足上述条件时，RTX 4070 SUPER（58 SM / 175 W）的算力可突破 `12.5 T`，进入 **`13 – 17 TMAC/s`** 区间（但仍受 `640 cyc/K32` Tensor 墙硬限制于 `< 30 T`）。
2. **证伪条件 B（硬件规模 / 功耗墙变化）**：本报告全部数字锚定 **58 SM / 175 W PL / `2.50–2.70 GHz`**。若更换为更高功耗墙（如 285 W 的 4070 Ti 或解锁功耗墙）或更多 SM 型号（如 RTX 4090 `128 SM @ 2.75 GHz`），算力按 `SMs × f_GHz` 近似线性缩放（4090 上同款 `R256_EB6` 约 `23–25 T`，该路线天花板约 `28–31 T`）。
3. **证伪条件 C（放宽 100% 比特精确共识）**：若挖矿端主动放弃 100% 精确率（允许在裁剪或 tiny 步产生一定比例的无效 Share 丢弃以换取移除 `N9` 掩码与冷回放），则 `有效 Share 算力 = 原始速度 × 整 Tile 精确率` 需另行建立概率优化模型，不在本报告“严格 `diff_words = 0`”范围内。
4. **证伪条件 D（存在未公开的 SM89 硬件指令）**：本报告假设 Ada `sm_89` 不存在未文档化的原生 25-bit FP8 `m16n8k32` 精确累加硬件指令（公开 PTX/SASS 中的 `QMMA.16832.F32.E4M3` 已实证为 ~13-bit 内部归约）。

---

## 7. 可复现证据索引

所有数据均可直接从本仓库 `research` 分支及对应 GitHub Actions 审计产物复核：
- 主基线 `ASTRA_R256_EB6` 设计、SASS 审计与实机 ABBA/NVML 归档：[`research/experiments/Astra-R256.md`](experiments/Astra-R256.md)
- `[SM89_UNLOCK_PROBE]` 真卡 1:1 解锁实测与 `ZR` 消融：[`research/experiments/Astra-ZR.md`](experiments/Astra-ZR.md)
- `7-IMMA TClip`（L2 49.7 MiB 溢出证伪）：[`research/experiments/Astra-TClip.md`](experiments/Astra-TClip.md)
- `U4 Tensor + MUFU.RCP`（SM89 无原生 INT4 Tensor 证伪）：[`research/experiments/Astra-TClipU4.md`](experiments/Astra-TClipU4.md)
- `Astra-HMMA Phase-1`（25-bit 反例硅片证明、20.97 亿累加 Warp 遥测、`M0/M1/M2/M3` 实卡微基准与最终 SASS）：[`research/experiments/Astra-HMMA.md`](experiments/Astra-HMMA.md)
