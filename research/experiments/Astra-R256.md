# Astra-R256: 幂次基数 2-Limb 4-IMMA + 模 $2^{32}$ `ShiftSplit` 精确重构

## 2026-12-30 实验登记（测试前）

`research` 沿用现有实验目录。本轮在当前已测冠军 `N9FR`（RTX 4070 SUPER 175 W 同场实测 **8.4803 Full / 8.5623 Scan TMAC/s**，提交 `57b84c6` / `aab8de4`）底座上，登记并测试三个正交臂：

- **`R256_EB6`（`r256`，主方案）**：分类为 **COMBINATION / NEW_MECHANISM**（`A03` 二段幂次分解思想 + `A09/A10/E02/E04` `N9FR` 底座 + 新机制：无 `W` 面板 2-limb `R=256` 4-IMMA、只读偏置 `IMMA` 累加器抵消 `lo_u` 符号扩展的模 $2^{32}$ `ShiftSplit`、以及基于 `(r0|r1|ta)!=0` 数学不变量的零热路径代价 `d>=15` 冷折叠）。
- **`R256_JMAX`（`r256j`，消融臂 1）**：分类为 **VARIANT / COMBINATION**（`A09/E02`），在 `R256_EB6` 上叠加直接布尔 `N9F-JMAX`（每 K32 `8→4` 次 `VOTE.ANY`，Pearl 实测 `per-J` `d>=14` 触发率仅 `5.57%`）以及 `d14_onehot_u`（循环携带 `u=r0|r1`，补算循环 `29→28` 条/iter）。
- **`R256_EB8U`（`r256e8`，消融臂 2）**：分类为 **VARIANT**（`E02/E04`），利用 `R256` 释放 `aq[2]`（`-4` reg）与 64-bit `IMAD.WIDE` 偶对寄存器后，测试**不提前 `IMMA(j=3)`** 的 8-acc `BAR_AFT`（直接针对 `V122_LT_EB8F2I` 与 `G64E` 因强制提前 `IMMA(j=3)` 导致调度退化的历史瓶颈）。
- **不可变对照**：同场保留逐字节冻结的 `N9FR`（默认实挖臂，未实测胜出绝不替换）与 `CTRL_319` 正确性对照；保留 `MODE4`、`MODE18`、`V41/42`、`F780` 历史基线。

### 与主分支登记表及历史版本的强制比对

对照 `origin/main` 的 `docs/ALGORITHM_REGISTRY.md` 与 `docs/ALGORITHM_HISTORY_V1_V52.md` 及 `origin/research` 近期记录：

1. **最接近历史父代与实测失败记录**：
   - `A03`（`V3/4/9/13`）：三段 6/9-IMMA（radix 64/128），被 `R240` Karatsuba 取代；尚未出现 `E5M2` 锚点、`N9F` 五平面、`s1_peel`、`LAZY_TINY` 与 `EB6_F2I`。
   - `A08/A09/E01`（`V16` → `V70` → `V122` `ae8fbf1` → `N9FR` `57b84c6`）：`R=240` Karatsuba 3-IMMA，在 RTX 4070 SUPER 上达到 `8.4803 Full TMAC/s`。但对 `N9FR.sass` 逐条剖析表明：**SM89 实测已严重倒挂——INT32 管线占墙钟 ~80%（`~425` 加权槽/warp-K32），而 Tensor 管线仅占 ~24%（`12 IMMA + 4 QMMA`）**。为省 4 条几乎免费的 `IMMA`，`R240` 付出了 `16×` 半速率 `IMAD.WIDE 0x3c00`（`32` INT32 槽 + 64-bit 偶对寄存器约束）、`16× SHF.R.S32.HI`、以及第 3 张 `W` 矩阵（`+2,048 B/面板`、`+5 LDSM`、`+4` 常驻 `aq[2]` 寄存器、`+11,520 B` SMEM）。
   - `S64`（`20b6ca9`，**-1.891%**）与 `G64C/G64/G64E`（`aab8de4`，**-2.938% / -4.997% / -5.292%**，0/12 负于 `N9FR`）：试图用 `/64` 缩放消除 `IMAD.WIDE`，但引入 `SeedU/SeedV` 的 `LDS.128` 停顿、寄存器顶死 `128`、`BAR_AFT` 跌至 `46`、`greplay` 膨胀（`29→33` 条/iter）、`check_range` 与 `UU` 越界/低端修复。
   - `V51`（`A10`，45% 回退）：SM89 原生 `E4M3 QMMA` 仅 13-bit 内部累加器，无法无损 24-bit 重构。
2. **精确增量与为何能击中历史瓶颈**：
   - 对全部 254 个有限非 tiny E4M3 值，$y = \pm(\text{mag}\gg 3) = 256u + v$（$u=\lfloor(y+128)/256\rfloor \in [-112,112]$，$v=y-256u\in[-128,120]$）**零例外**落入 `int8_t`，彻底去除 `W` 面板（面板 `11,520→9,472 B` `-17.8%`；双缓冲 SMEM `49,920→38,400 B` `-23.1%`；`-5 LDSM`；`-1 LDGSTS`；`-4` `aq[2]` 寄存器；打包去除 `/240` 除法）。
   - 用循环外初始化一次的只读常量四元组 `{-65536,-65536,-65536,-65536}` 作为第 3 条 `IMMA`（`cross = u_a v_b + v_a u_b - 2^{16}`）的非破坏性累加输入 `C`（零 `LDS.128`、零热指令），配合 `lo_u = (vv<<6) + 2^{30}`（单条 `LEA`，零增量指令），使 `lo_u` 严格保持正值 $[0x20000000, 0x60000000]$。由此对所有 $0\le d\le 14$（真实 Pearl 为 100.00%），精确成立模 $2^{32}$ 恒等式：
     $$d_{\text{sh}} \equiv \text{shf.l.wrap}(0, \text{high}_b, 14-e) + \text{shf.r.wrap}(\text{lo}_u, 0, e) \pmod{2^{32}}$$
     并与 `-neg_j` 融合进单条 `IADD3`。彻底消除 `16× IMAD.WIDE`（`-32` INT32 槽）、`16× SHF.R.S32.HI`、`16× IMAD.IADD` 及全部 64-bit 偶对寄存器约束，同时保持 `tri_end` 为 4 条全速率 INT32（`BAR_AFT` 维持 `~60`）、保持 `d14_onehot` 29/28 条不膨胀、零 `UU` 越界/低端修复。
   - 当 $d\ge 15$（仅压力测试出现）时，`N9F` 置 `m=~(ta|tb)`，数学保证 `(r0|r1|ta)!=0` 必进已有冷补算；在冷补算末尾对 `e>=143` 执行精确 32-bit 折算并重设 `hi_b=-2^{16}, lo_u=d_{\text{sh}}+2^{30}, e=128`（真实 `sc` 已提前计算），热路径零开销。
3. **证伪条件与停止标准（预先声明）**：
   - SM89 静态审计若出现任何 local spill、`regs > 128`、`occ < 2`、`loop_kb >= 16.0`、内循环 `LDG/CALL/CG/SGXT`、或 `IMAD.WIDE != 0`（对 R256 臂）→ 直接拦截，不交付。
   - 正确性门控：CPU 全 64,516 有限对 + `d=0..22` 边界自测、GPU PTX 探针、以及压力与常规两组 32,000 tile 全摘要与双命中集合（对照 `CTRL_319` 与独立 CPU 标量）任一不一致 → 立即拒绝。
   - 真机性能门控（RTX 4070 SUPER, 175 W, 6 轮正反序 12 样本/臂同场 ABBA，分报 `packA/packB/scan/full` 与 `fb`）：若 Full 中位数未稳定胜过同场 `N9FR` → 拒绝晋升、保留 `N9FR` 为默认，并在本文完整记录实测数据与负结果。
4. **登记结论**：`APPROVE_FOR_TEST`。

## 2026-12-30 SM89 静态 SASS 审计结果（通过）

- **构建提交**：`1a4136c2110f6eaa347d90d6a4be26b9e2ff6f6b`（branch `research`）
- **GitHub Actions 构建**：[`#52827713899`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52827713899)（`v122-payload` + `v122-package` 均 `success`，`errors: []`）
- **Windows 实测成品 Artifact**：`Pearl-Ada-Astra-R256-Windows-1a4136c2110f6eaa347d90d6a4be26b9e2ff6f6b`（`fp8-payload.dll` SHA256 `026b9f15fa6de621eca486b105288d6f20e8dbf5cdf81eb0c8eb67bb9d1de959`，`fp8-engine.exe` SHA256 `c8790e73236ea2c8e745f03234396fe6a2e11238df16b2031fa4e565cab56679`，`Pearl-Ada.exe` SHA256 `50c1f29490fa5e027fad224ab0b5bf39a6643f036f87bd66fb566698fda3f774`）

### 审计驱动的 2 项关键实现修正
1. **主循环 `loop_kb` 门禁（`17.80 → 14.73 KiB`）**：初版（`5b58100`）在循环内 8 处内联 `d>=15` 冷折算，使 `loop_kb` 升至 `17.80 KiB` 触碰 SM89 16 KiB L0 I-Cache 崖线。改为在已有 3.04% `d>=14` 冷分支中置 1-bit `d15_bad` 粘滞标志（0 热指令），并在 K32 循环结束后由 `__forceinline__` `r256_repair_d15` 从 R256 `P8+signs` 面板精确重算受影响 lane（真实 Pearl 0.000% 触发；压力测试 100% 精确；`local == 0`、`inner_call == 0`）。
2. **消除热循环 `16× IMAD.MOV.U32 -0x10000`（`bias_mov: 32 → 0`）**：`ptxas` 会对 `mov.s32 -65536` 做常量折叠，在循环内重复物化 `-0x10000`。改为在 prologue 用 4 个 1D 启动恒零特权寄存器（`%tid.y/%tid.z/%ctaid.y/%ctaid.z`）构造不透明 `bias4[4]` 四元组并配合 `"=&r"` early-clobber，使 SM89 原生 `IMMA.16832.S8.S8 D, A, B, C`（`D != C`）直接复用该常量四元组，净省 **16 条热 INT 指令/K32**。

### SM89 实编 SASS 对比（`cuobjdump --dump-sass`，`SM89-Audit.json`）

| 指标 | `N9FR`（冻结对照） | `R256`（EB6） | `R256J`（JMAX+EB6） | `R256E8`（JMAX+EB8U） | `R256E8` vs `N9FR` |
|---|---:|---:|---:|---:|---:|
| `hot` 指令/K32 | 533 | 532 | **522** | **522** | **-11** |
| `int` 指令/K32 | 406 | 408 | **397** | **397** | **-9** |
| `wide_loop`（`IMAD.WIDE` 2-slot） | 16 | **0** | **0** | **0** | **-16（净 -25 INT32 槽）** |
| `SHF.R.S32.HI`（全函数） | 32 | **0** | **0** | **0** | **-32** |
| `bias_mov`（`-0x10000`） | 0 | **0** | **0** | **0** | **0** |
| `LDSM`（全函数 / 每 K32） | 40 / 20 | **30 / 15** | **30 / 15** | **30 / 15** | **-25%** |
| `LDGSTS`（全函数 / 每 K32） | 14 / 7 | **12 / 6** | **12 / 6** | **12 / 6** | **-1 / -17.8% 带宽** |
| `VOTE.ANY` / `HSETP2` | 9 / 17 | 9 / 17 | **5 / 13** | **5 / 13** | **-4 / -4** |
| `loop_kb`（门禁 `< 16.0`） | 14.92 | 14.77 | **14.73** | **14.73** | **-0.19 KiB** |
| `hot_kb` | 8.33 | 8.31 | **8.16** | **8.16** | **-0.17 KiB** |
| `BAR_AFT`（`DEFER_BLOCKING` 后指令） | 60 | 58 | 58 | **74** | **+14（无 IMMA 提前）** |
| `regs` / `occ` / `local` | 127 / 2 / 0 | 128 / 2 / 0 | 128 / 2 / 0 | 128 / 2 / 0 | 0 spill / 2 CTAs/SM |
| 双缓冲 SMEM / CTA | 49,920 B | **38,400 B** | **38,400 B** | **38,400 B** | **-23.1%** |
| `packA/packB` hot 指令 | 296 | **272** | **272** | **272** | **-24（-8.1%）** |

## 待补充（RTX 4070 SUPER 175 W 真机实测后追加）
- 6 轮正反序（12 样本/臂）同场 ABBA 实测结果（`N9FR` vs `R256` vs `R256J` vs `R256E8`）与晋升/淘汰结论。

