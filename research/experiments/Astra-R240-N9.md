# Astra-R240-N9 · SM89 补算筛选

## RTX 4070 SUPER 实测 · 2026-12-27

**N9F 本轮 Full 为 7.9036 TMAC/s，较同场 EB6 提升 3.787%，12 次配对均胜。** 在 research 保留 N9F 作为后续性能对照，EB6 和 N9 作为控制组。8.2 TMAC/s 目标未达成。记录限于 Bench，尚无池端或持续运行结果。

数据来自用户回传的两张运行截图。程序显示 N9、算法 v122、GPU 0、SM89、56 SM、48 MiB L2、NVML 开启，功耗上限为 175.0 W。对应此前交付的 [Windows 构建 e905b2c9](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52062256657)。截图未打印运行中 DLL 的哈希。V122 ABBA 取 6 轮正反序共 12 个样本，矩阵为 1600 × 10240 × 4096。各列耗时单独取中位数，胜次比较同一采样序号的 Full 耗时。

| 内核 | A 打包 ms | 扫描 ms | Full ms | Scan TMAC/s | Full TMAC/s | Full 相对 EB6 | 胜 EB6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V122_LT_EB6F2I | 0.0742 | 8.7388 | 8.8125 | 7.6794 | 7.6152 | 基准 | — |
| ASTRA_R240_N9 | 0.0695 | 8.4582 | 8.5339 | 7.9341 | 7.8638 | +3.264% | 11/12 |
| ASTRA_R240_N9F | 0.0686 | 8.4244 | 8.4909 | 7.9660 | **7.9036** | **+3.787%** | **12/12** |

- CPU 的 1,483,868 个组合、32,768 次 K32 检查及 23,552 个 GPU 掩码均通过。压力和常规两组输入各有 16/16 个 CPU 样本通过 CTRL_319。三项内核在每组 32,000 个 tile 上均为 `diff_words=0`，输出和关闭摘要的命中集合均一致。压力组命中 130、回退 168,653,267，常规组命中 126、回退 504。
- N9F 相对 EB6 的 Full 中位数减少 0.3216 ms，扫描中位数减少 0.3144 ms。相对 N9 的 Full 中位数只减少 0.0430 ms，吞吐再提高约 0.51%。截图没有 N9F 对 N9 的逐样本胜次。每个周期只计一次 B 打包，EB6 为 1.2432 ms，N9/N9F 为 0.6532 ms，均在 Full 计时之外。
- [上一轮 S64 对照](Astra-R240-S64.md) 中 EB6 为 7.9108 TMAC/s，本轮 EB6 低约 3.74%。本次 N9F 仍低于上一轮 EB6 约 0.09%。缺少逐轮频率、实际功耗和温度，不能据此归因。两轮用各自同场的 EB6 做比较。
- 8.2 TMAC/s 需要 Full ≤8.18401 ms，仍须减少 0.30689 ms。即使完全消除 A 打包，当前扫描单项也只有 7.9660 TMAC/s。后续优先考察扫描阶段，继续保留原有计时和校验。

回传截图中的输入类型与 B 打包耗时两行显示了字面量 `\n`。已修正源代码生成器的转义，并核对生成的 CUDA 源码只改变这两处输出。此前交付的测试包保持原样。

## 登记与对照

本轮在 research 现有 experiments 目录登记。N9 为精细筛选，N9F 为条件融合。两项均为 A09 / E03 的 VARIANT，保留 A10 的 E5M2 锚点、E01 的宽整数重构和 E04 的 EB6 屏障调度。立项时决策为 APPROVE_FOR_TEST，当时尚无真机结果。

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

## 双模式测试包与最终汇编

[源码 e905b2c9](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/commit/e905b2c99df26d8acd57e6e4639f89e653d3feea) · [Windows CI 52062256657](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52062256657) · [完整审计 17956418165](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52062256657/artifacts/17956418165)

由 CUDA 12.8.93 编译。ABI 1，算法编号 122，主机与载荷独立。构建脚本以固定版本 EB6 为起点，运行 `Astra-R240-N9.py prepare` 后执行 `Astra-R240-N9-codegen.py`，再编译 DLL。后者只改工作副本的融合判定。实际头文件保存在审计包，校验值在 COMMIT.txt。若跳过第二步，得到的是首轮条件写法。

预编译的 SM89 cubin 中，八种等价写法的热路径指令依次为 original 551、edges 534、mux 553、late 550、late_mov 550、equal 568、reorder 551、delay 551。equal 屏障后只剩 58 条，未通过筛选。选中 edges，显式跳过融合条件的 PTX 在最终 SASS 中被转换为谓词控制的 LOP3。下表以实际链接后的 DLL 为准。

| 内核 | 热路径指令 | 整数指令 | 循环 KiB | 屏障后指令 | 屏障后 F2I | 每线程寄存器 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V122_LT_EB6F2I | 548 | 421 | 15.41 | 59 | 6 | 127 |
| ASTRA_R240_N9 | 548 | 421 | 15.41 | 59 | 6 | 127 |
| ASTRA_R240_N9F | 533 | 406 | 15.17 | 60 | 6 | 127 |

三项均保留每步 12 IMMA、4 QMMA、16 次宽乘加和 9 次投票。每块 49,920 字节动态共享内存，静态资源估算 2 CTA/SM，未见溢出、主循环全局读或内部 CALL。N9F 将 16 条独立 SEL 去掉，整体净减 15 条。A/B 新打包均为 32 个寄存器。DLL SHA-256 为 `220d313f65bbe127280f3bc2ad5e828356abafeac752945aae432d8bb861f7e0`。

CPU 自检在 Linux 与 Windows 各通过 1,483,868 个组合和 32,768 次 K32 标量对比。本地另外核对了 8,258,048 次同值极端累加和 282,624 次正负进位边界更新。构建时真机结果为 UNVERIFIED。后续 Bench 结果见文首。

### 使用方法

[Windows x64 构建 17957515669](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52062256657/artifacts/17957515669) 已通过三个任务。主机与载荷版本匹配，菜单路由通过模拟命令验证，全程没有连接矿池。

解压后运行 `Start.bat`。菜单 1 对 EB6、N9、N9F 各测 12 个样本。无联网、无固定时长，完成后输出 `N9_RESULT` 与 `N9_BENCH_DONE`。菜单 2 使用 N9F，可运行 `Start.bat n9` 或 `Start.bat eb6` 后选 2 进行对照。使用公开 CI 包实挖前，在本地设置 `PEARL_WALLET`。运行时核对 `[ADA_V122_ADMISSION]` 打印的内核名称。基准结果不会触发自动挖矿或修改功耗限制。
