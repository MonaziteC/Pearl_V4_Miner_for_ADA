# Astra-R240-D14 · 延迟扩展补算掩码

## 实验登记 2026-12-27

在 research 现有目录登记 D14 和 D14R，直接基线为 [N9F](Astra-R240-N9.md)。两者属于 A09 / E03 / E04 的 VARIANT，决策 APPROVE_FOR_TEST。与 [登记表](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/50a584f5b6a44a315dd38e940ab97f7503c1d3b0/docs/ALGORITHM_REGISTRY.md) 和 [早期实验](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/50a584f5b6a44a315dd38e940ab97f7503c1d3b0/docs/ALGORITHM_HISTORY_V1_V52.md) 比对，沿用 A10 与 E01 算术。保留 MODE4、MODE18、V41/42 和 F780 源码及独立 CTRL_319。

- 最近的对照是 [N9F 的融合筛选](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/commit/e905b2c99df26d8acd57e6e4639f89e653d3feea) 及 [EB6 的逐对判定](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/ae8fbf14c9ceaa7ca14bc1754390ca6e33542b75/kernels/ada_v122_kernels.cuh)。查阅 pending_pair_n9、pending_pair_5p_bra、s1_peel_opt、replay_pack8_smem_do_lt 及 v122_scan_db2cta。N9F 的 4070 SUPER 同场 Full 为 7.9036，EB6 为 7.6152，N9 为 7.8638 TMAC/s。N9F 的扫描已用 8.4244 ms，达到 8.2 需 Full 不高于 8.18401 ms。S64 缩短热路径但增加独立修复并削弱屏障后重叠，同场慢 1.891%。V119_L2DP_CB5 把第五平面放在 L2 时慢 15.46%。本轮保留所有五个共享内存平面、双缓冲和 EB6 延迟重构。
- D14 先用 N9F 的低档掩码 M 完成首项处理。把 d≥14 的检查与剩余项补算入口合并，只有命中高档时才补上缺项。d=14 的增量为 (Da & Db) & ~M，d≥15 为 ~(tinyA | tinyB | M)。首项只从 M 中取，已经剥掉的位不会重入。若 M 为空则新增项全部精确补算。d=14 的新增必要组合仅为 4 与 11、5 与 10，D 为 {4,5,10,11}。允许多选对齐项，修正量为零。d≥15 覆盖所有非 tiny 项。两侧 tiny 仍单独处理。空集合禁止进入 do-while 补算。对照关键差异为先处理首项，后扩展，首项的选取可能随之改变。
- D14R 在此基础上尝试把补算循环的清位掩码和单比特检测合并为同一位。两列中无符号值较大者必含两者并集的最高位，故可用该位异或清除。保持 12 IMMA、4 QMMA、16 个宽乘加、逐步进位与向零舍入、原打包和 49,920 字节共享内存。无新队列。
- 预计从每个 K32 的常规路径移走 8 个高档投票和 8 个分支，代价是新增掩码合并、冷路径分支、极少数没有首项的额外补算和寄存器压力。D14R 目标每轮补算少 1 至 2 条指令。按最终 DLL 复核静态指令、循环大小、屏障后工作及溢出，静态减少不保证提速。
- 预先规定使用固定分布 1600 × 10240 × 4096 的 V122 ABBA，同一设备、功耗策略下正反序各 6 轮，分别报告 A、每周期 B、扫描与 Full。独立标量、压力与常规全 32,000 tile 摘要、开启和关闭摘要的命中集合、回退次数都须一致。任何差异均拒绝，寄存器溢出或不足 2 CTA/SM 不交付。Full 未超过同场 N9F 则保留 N9F。实挖与 Bench 分开，未取得实测前标记 UNVERIFIED。

## 首轮审计与调整

[8c35a59b](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52067843358) 的 N9F 热路径 533 条，D14 与 D14R 均为 521 条。D14 的循环大小为 16.09 KiB，未通过 16 KiB 限制，保留失败记录。[08bfce46](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52068347666) 用一条双半字比较恢复两列的高位移谓词，去掉两个独立选择。两项循环分别为 15.72 与 15.47 KiB，静态审计通过。两次编译均未取得 GPU 实测。

按固定常规输入的 CPU 模型，32,768,000 次线程束双列判定中 1,054,638 次触发高档。早期 D14 把 N9F 的 10,783,512 次补算循环增加至 11,222,892 次。按各分支的平均指令数乘以进入次数，计入补算后，N9F、D14、D14R 每个 K32 约 627.1、635.8、630.3 条，未包括共同的锚点回退。未考虑指令吞吐、收敛、依赖与访存延迟。D14R 的投票减少仍需真机验证。

### 追加登记

- N9FR 为上述 A09 / E03 的交叉对照，CONTROL_ONLY。沿用同一 N9F 的 pending_pair_n9 和首项、完整高档筛选、五平面与 EB6 的时序，单独引入 D14R 的最高位复用。预计每次补算从 31 条变为 29 条，常规输入约节省每 K32 5.27 条，其他编译差异须在 DLL 核对。
- D14 与 D14R 的 d=14 掩码进一步要求至少一侧属于 N，去除两侧都在 {10,11} 的多选项，保留 4 与 11、5 与 10。预计多花 2 条高档逻辑指令，省去 308,190 次常规补算循环。d≥15 仍全部覆盖。两项为上述变体的改进，APPROVE_FOR_TEST。所有四项沿用同一验收方案，每项 12 个样本，N9F 仍为唯一性能基线。
