# Astra-R240-N9 · SM89 补算筛选

## 登记与对照

本轮在 research 现有 experiments 目录登记。N9 为精细筛选，N9F 为条件融合。两项均为 A09 / E03 的 VARIANT，保留 A10 的 E5M2 锚点、E01 的宽整数重构和 E04 的 EB6 屏障调度。决策为 APPROVE_FOR_TEST，真机状态 UNVERIFIED。

- 直接对照为 [V122_LT_EB6F2I](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/ae8fbf14c9ceaa7ca14bc1754390ca6e33542b75/kernels/ada_v122_kernels.cuh)，关注 v122_pack、pending_pair_5p_bra、s1_peel_opt 和 replay_pack8_smem_do_lt。V120 的 SMEM5P 保留第五平面，V119_L2DP_CB5 将其放到 L2 后 ABBA 慢 15.46%。本轮不增加全局内存访问。
- [S64 实测](Astra-R240-S64.md) 在 RTX 4070 SUPER 的同场 Full 为 7.7613，EB6 为 7.9108 TMAC/s。S64 减少了 34 条静态热指令，但有独立修复及更少的屏障后工作，结果为 PARK。本轮回到 EB6，取消 S64 的队列与修复步骤。
- 以 [main 的算法登记](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/50a584f5b6a44a315dd38e940ab97f7503c1d3b0/docs/ALGORITHM_REGISTRY.md) 与 V1–52 记录核对。保留 MODE4、MODE18、V41/42、F780 及旧实验源码。SM89 速度只与同场 EB6 比较。

## 计算变化

在 2^-9 的整数格点上，非零样本的 z 为整数绝对值的尾零数加一，预打包时截到 15。零用 0，1 至 3 继续走 tiny。乘积截断 d 位时，两个非零、非 tiny 项需要修正的必要充分条件为未截顶的 zA + zB ≤ d + 1。本组输入自身只能将 d 推至 9，故 13 以上各档可直接比较上一步累加值。保留 EB6 的实际 clip、逐 K32 进位和向零舍入。

新五平面保留 tiny、sign，重编码 N 为 4 至 9，X 为 {4,10}，D 为 {4,5,10,11}。A、B 采用同一编码。pack8 原值、E5M2、R240、12 IMMA + 4 QMMA、宽乘加、49,920 B 双缓冲和每行步长均不变。沿用首项符号修正与剩余项补算。

| d | N9 | N9F |
| --- | --- | --- |
| ≤12 | 两侧 N | 同左 |
| 13 | 两侧 N，或两侧 X 且至少一侧 N | 两侧 N 或两侧 X |
| 14 | 两侧 N，或两侧 D 且至少一侧 N | 同左 |
| ≥15 | 所有非 tiny 组合 | 同左 |

d≤12 时最小非 tiny 的 z 为 4，另一侧最多为 9。d=13 新增跨界组合 4 与 10，d=14 还需覆盖 4 与 11、5 与 10。N9F 多选的 10 与 10 乘积本已对齐。若被多选项占据首项，其他必要修正均逐项执行，此时剩余和整除 2^d，额外符号偏置小于 2^d，算术右移结果保持。高档无条件覆盖全部非 tiny 组合，代价是极端输入可能补算增多。两个候选共用打包结果，禁止与 EB6 互用 B 缓存。

## 成本与验收

使用原版 1600 × 10240 × 4096 固定数据的 CPU 逐项模型，按线程束内最深补算循环统计。常规组的 EB6、N9、N9F 依次为 12,836,824、10,378,114、10,783,512 次。压力组依次为 164,743,906、162,923,102、163,293,196 次。N9F 尝试将每组判断的 3 条指令压至 2 条，每 K32 最多少 16 条。实际收益取决于条件指令、寄存器、访存与同步。上述为建模结果。

1. 核验 254 个有限值的所有配对以及 0 至 22 位移，带符号极端连续累加对照独立标量参考。Windows CI 检查 DLL 的 ABI、选择器与 SASS。扫描必须 ≤128 寄存器、无溢出、2 CTA/SM、主循环 <16 KiB，无循环内 CALL 或全局读。
2. Bench 用原版种子、压力及常规输入，各自先对 16 个 CPU 样本，再对 CTRL_319 的 32,000 个 tile、完整摘要和两种命中集合。候选与 EB6 对比回退数。沿用 6 轮正反序、12 样本和中位数，分别报告 epoch B、A、scan、Full。目标 Full ≥8.2 TMAC/s 即 ≤8.18401 ms。任一校验失败立即停止。同场 Full 落后 EB6 就记录为 PARK。
3. Windows 菜单保留 Bench 与实挖，实挖使用同一组打包和扫描内核，先走原版 arm63 独立准入。池端实测、墙钟和接受份额单独记录。禁止用 CPU、静态计数或离线 Full 代替实挖结果。

## 首轮 Windows 构建

[20fff51b](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/commit/20fff51b0226d10d95083ca1e2d7053eae2d89cc) · [CI 52061522610](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52061522610) · [指令审计](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52061522610/artifacts/17956961032)

ABI 1、algorithm 122。CPU 域检查、主机加载、选择器测试和菜单模拟通过。三个扫描均为 127 寄存器、零溢出、每 SM 2 块、屏障后 59 条。EB6 与 N9 热路径为 548 条，N9F 为 550 条。融合版原定的 16 条节省未实现。SASS 显示 ptxas 把条件 LOP3 拆成 LOP3 与 SEL，并新增 2 条 IMAD.MOV.U32。

后续限定为 A09 同一判定的指令调度对照。比较原始写法、显式跳转、选择输入、延后合并、条件清零、相等比较、操作数换序和延后比较。保留原来 9 次投票与 8 个 BSSY，检查循环大小、屏障后指令和寄存器。按实际生成的热路径长度选择，再核对 DLL。没有 GPU 速度与份额结果。
