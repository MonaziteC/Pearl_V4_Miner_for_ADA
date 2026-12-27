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

## 最终构建和验证

[源码 57b84c6e](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/commit/57b84c6efe98ad0d146630c473befb73b4bf439a) · [Windows CI 52068882845](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52068882845) · [Windows 测试包](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52068882845/artifacts/17960076580) · [完整载荷审计](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52068882845/artifacts/17959269950)

主程序、CUDA 载荷及打包任务均通过。使用 CUDA 12.8.93，载荷 ABI 1，算法 122。N9F 固定采用已实测的 edges 写法。N9F、packA、packB 三份最终汇编与 [N9 Windows 构建](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/52062256657) 对应文件逐字节相同。四项生产内核均为双缓冲 49,920 B，资源估算每 SM 可驻留 2 个 CTA。主循环保留 12 IMMA、4 QMMA、16 次宽乘加，屏障后 60 条指令含 6 次 F2I，未见寄存器溢出、循环内 LDG 或内部 CALL。DLL 的 SHA-256 为 `631b8b369152848aa62284e8972aaba9360eca9ba11103ec56857545c81668a7`。

| 内核 | 延迟扩展 | 复用最高位 | 寄存器 | 循环 KiB | 常规路径指令 | 投票 | 每轮补算指令 | 估算每 K32 指令 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N9F | 否 | 否 | 127 | 15.17 | 533 | 9 | 31 | 627.1 |
| N9FR | 否 | 是 | 127 | 14.92 | 533 | 9 | 29 | 621.8 |
| D14 | 是 | 否 | 108 | 15.95 | 521 | 1 | 31 | 633.5 |
| D14R | 是 | 是 | 106 | 15.70 | 521 | 1 | 29 | 628.2 |

### CPU 模型

在 [固定的 V122 源码](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/tree/ae8fbf14c9ceaa7ca14bc1754390ca6e33542b75) 根目录用 Python 调用 research 工作副本中的 [Astra-R240-D14-model.py](Astra-R240-D14-model.py)，需要支持 OpenMP 的 g++。脚本核对输入版本，按固定数据模拟 32,000 个 tile，以每个线程束中最深的补算循环计数。两组 N9F 均复现历史模型。最终筛选相对最初的 D14 减少了 308,190 次常规补算，仍比 N9F 多 1.22%。

| 数据 | 高位移入口 | N9F / N9FR 总补算轮数 | D14 / D14R 总补算轮数 | 延迟扩展入口 | 进入后无需补算 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 常规 | 1,054,638 | 10,783,512 | 10,914,702 | 10,283,764 | 575,972 |
| 压力 | 1,277,011 | 163,293,196 | 163,481,989 | 12,217,238 | 525,707 |

常规输入中 N9F 两项在高档次数上乘 12，进入补算的 9,597,084 次乘 4，再加补算轮数乘 31 或 29。D14 两项的高档次数乘 13，延迟扩展入口次数乘 7.75，真正进入补算的 9,707,792 次乘 3，再加补算轮数乘 31 或 29。把这些开销除以 4,096,000 个线程束 K32 后加上常规路径条数。采用八处循环的均值，末步按同样成本估算，忽略共有的锚点回退。模型显示 N9FR 总指令数最低。D14R 的收益取决于减少投票与寄存器使用能否抵消额外开销。实际速度须在 SM89 验证。

独立 CPU 校验在 Linux、Windows 均通过。新测试覆盖 1,483,868 个输入组合与位移、65,536 次 K32 更新、2,564 个仅由扩展触发的样本以及 1,832,387 次清位。另在本地用带未定义行为检查的 CPU 模型核对 600,000 个输出，含 1,985 组高位移触发后补算为空的输入。CUDA 编译有旧版未使用的变量和函数警告。设备端 PTX 掩码、全 tile 摘要、命中集合、回退计数与算力均待真机验证，决定为 UNVERIFIED。

### 使用

解压后运行 `Start.bat`。选 1 先校验后按 N9F、N9FR、D14、D14R 做 6 轮正反序 V122 ABBA。每项 12 个样本，无固定时长，无网络连接。D14_PAIR 输出每次 Full 毫秒数，D14_RESULT 对照 N9F 的 Full、胜次及 8.2 目标，D14_BENCH_DONE 给出最快项。四项共用同一份 B 打包数据，Full 包含 A 打包和扫描。计时、输入生成及校验主体与 N9 版逐段比对相同。

选 2 为 Suprnova 测试网，默认 D14R。可通过 `Start.bat n9f`、`Start.bat n9fr`、`Start.bat d14`、`Start.bat d14r` 指定实挖内核，再选 2，按 Ctrl+C 结束。公开 CI 包须自行设置 `PEARL_WALLET`。不自动连接或保存 Bench 选择，不更改功耗上限。四个内核选择均已验证，CI 以模拟命令检查两个菜单入口，未联网挖矿。
