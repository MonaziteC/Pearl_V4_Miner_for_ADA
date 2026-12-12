# V83-A2-CB1 · 主扫与 NEXT 共同预算

**CONTROL_ONLY，astra2。当前验收线是 6.5 TMAC/s；80+ 是长期约束。** 只整理已授权的匿名生产汇总、静态来源和必要条件。不新增算法、计时器或开关；没有候选构建、离线执行、设备调用或新矿池结果。

## 比对与控制

从 [51351312](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/51351312d66476462ee69d59fc9f201794fe5900) 核对[登记表](../ALGORITHM_REGISTRY.md)、[V1–V52](../ALGORITHM_HISTORY_V1_V52.md)、[研发索引](../../research/ALGORITHM_LEDGER.md)和[当前对照](../../research/BASELINE.md)。与 V54–56 内部计时、V65 收据交叠不同，本项只划分现有跨进程计时边界。A09/E01/E02/E03/E05 同一 709 路径，无输入或投影变更；假设换成 A03/A10 单遍也只是容量筛选，不是算法登记或许可。历史 V50 MODE18 同场仅比 MODE4 快 0.49%，V51 CRT2 回退约 45.15%，V53 候选报告不足 1 T；不可把这些不同条件的旧率或稀疏假设代入 709。

源链：[原宿主](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/28869bcd1f99e63b62404a237b0b2d6d362140d6)、[载荷](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f1f6352dde002ec4ad6d4c51c50011fb96e6dbdc)、[调度](../../experiments/v4bridge/ada_online_pipeline.rs)、[queue_batch28](../../kernels/ada_v38_release.cuh)、[quant_command](../../kernels/scan_driver38.cu)、[arm319](../../kernels/ada_scan32_kernel.inc)、[前缀与回放](../../kernels/ada_v79_pairs.cuh)。

## 6.5：用同组墙时证伪

同一复测场次中最长连续同 epoch 的 2,696 个已计功间隔；另列最后 704 个。无 share，B 未重建，均有相邻的嵌套 Q 和 ahead 命中。不是跨包对比，不由此断言换版增益或接受率。每组 67,108,864,000 MAC，目标 10,324.44 µs。

| 每组均值，µs | 连续段 | 末 704 |
|---|---:|---:|
| KC2 计功间距 | 10,835.18 | 10,854.66 |
| D = KT2 gpu_done 间距（宿主时钟） | 10,838.73 | 10,854.11 |
| G = KG2 gpu_span | 10,317.12 | 10,329.95 |
| K = KG2 scan | 10,242.23 | 10,254.14 |
| N = KQ2 发送方 done − begin | 10,208.03 | 10,218.17 |
| Q = 子进程 next_q | 10,070.37 | 10,086.36 |
| J − G，J = queue wall − collect | 110.29 | 112.86 |
| K、Q 同在 J 内的交集下界估值 | 9,885.17 | 9,897.68 |
| D 距目标 | 514.29 | 529.67 |

- 同一父组中，J 从队列开始覆盖至 scan 完成同步后，包含两段。对齐父子序号，逐组用 `max(0,K+Q−J)` 取长度下界，再求平均。假设 CUDA 与宿主持续时间可比，约 1 µs 的打印舍入及不同计时源误差未扣；不跨进程相减绝对时间。Q 包含接收、提交和 64-cell 同步检查等，**不是**量化核独占时间，交集不是节省量。无法由此把瓶颈归给某个 CUDA 内核或驱动策略。
- 同宿主可严格拆成 `D = idle + (scan_begin−gpu_begin) + (N.begin−scan_begin) + N + (gpu_done−N.done)`。连续段五项为 1.99 + 99.30 + 155.37 + 10,208.03 + 374.04 µs。固定其余项，N 要降到 9,693.74；另一种拆法固定 D−K，则 K 要降到 9,727.94（约 5.02%）。两个差额属于同一个 D，不能相加。
- 若 G 与队列外及 collect 不变，仅挪动 J 内 Q 的理想余量不超过 J−G。反向看，若 Q 及其余服务完全不动，则只消掉可见 scan_fence 和 digest_wait 合计也仅 13.18 / 11.84 µs。实际改 K 能否让 Q 同步提前，必须看同组 D、K、Q、N 和 KC2，而不能认定两个计时同降就是两份收益。
- 该段最快连续 64、704 组的 **K 自身**分别为 10,155.64、10,222.94 µs；按 D 自身选出的最快 704 组仍为 10,820.05 µs。不能拼不同窗口的最小值。即把现有 F 段、外部尾差及 [AP1](V83-a2-next-pack.md) A 打包三项慷慨地全额扣除，仍差 110.41 / 124.99 µs；真实交叠不保证这些都能消失。
- 研发判定：优先常态 K32 工作量与随之消退的 NEXT 等待。只有主核更快而 D 不动、单个字段因换位置变小、或仅一次性短峰超过目标，均不算稳态通过。要求同任务、同设备、相近频率与功耗、同 epoch 连续 704 及至少 20 秒的 KT2 与 KC2，报告完整准入、双样本、全 digest/hit、份额与过期情况；保留 MODE4、MODE18、V41/42、F780 和 arm63。未授权前不采集新数据。

## 长期筛选：80+ 的独立资源账

一个间隔最多 838.8608 µs。下列是**参考频率的理想容量**，不是本次设备频率、时延预测、不可突破的数学界或候选实测。按 NVIDIA [4070 系列参数](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/) 的 7,168 核、2.48 GHz，结合 [Ada 白皮书第 10、29–31、33–35 页](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30) 的每 SM 128 核及同代 GeForce **稠密**峰值推算 56 SM。Tensor 每 MAC 按两操作折算，不能用稀疏 TOPS。频率改变须重算。

1. **矩阵遍数**：每 warp 的四个 j 各 3 条 m16n8k32 INT8 和 2 条 m16n8k16 BF16→FP32，相当于每个有效 MAC 做 3+1 遍。按每 SM 每周期约 1,024 和 256 个 MAC 计，参考峰值约 142.21 和 35.55 TMAC/s；需求分别为 240、80。任一都超出，删回放仍不够。单遍 FP8→FP32 约 71.11，也不能当作 80 的充分解；较快的 FP16 累加不是原有 RTZ 语义。
2. **前缀工作量**：每组 4,000 CTA × 8 warp × 128 窗。每 warp 窗 16,384 MAC、512 个有序前缀。按 [CUDA 12.8 编程指南 Hardware Multithreading / Multiprocessor Level](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#multiprocessor-level) 的四路理想发射，80 时每窗平均仅 113.77 个 warp 发射位置，且未扣前后段。原 [709 机器码](../../research/SASS.md) PC 72..780，去掉八段入口及循环仍 471 个固定位置；另有激活开销 [2,5,3,5,2,5,4,4] 与每轮 26。真实最慢 lane 轮数未知，位置数不可当周期。
3. **数据流**：每窗 5 组 x4 与 20 组 x2 LDSM，读矩阵 7,680 B；每 CTA 两侧各 11,264 B 入共享，摊 2,816 B/warp。仅 LDSM 即 31.45728 GB/组，入共享另有 11.534336 GB/组，非实测 DRAM。按 [CUDA 共享存储银行](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) 32×4 B/SM/周期的无冲突模型，80 的每窗预算约 3,641 B。即使忽略写和掩码，原每窗矩阵读也超额；需要删面、改变复用或不再走同一搬运链。
4. **宿主独立服务率**：同一连续段，一位绑定准备 owner 占位均值 3,132.07 µs，两条双样本验收 lane 的每组 KT2 验收均值 8,543.78 µs，KV2 配对本身 8,539.44。若这些服务时长不变，长期容量分别仅约 21.43 和 15.71 T；要到 80，同一并发度须降到 838.86 和 1,677.72 µs。非 CPU 指令时间，不能相加，也非提高排队深度即可解决。

**部分重算的淘汰线**：若先做一遍稠密 INT8，再对占总 MAC 份额 p 的失败单元重做整套 709，分立资源的必要条件为 `80(1+3p)≤142.21` 且 `80p≤35.55`，故 p 至多约 25.92%。若串行争用同一 Tensor 容量，则 `80(1+7p)≤142.21`，收紧到约 11.11%。同几何每窗一遍 INT8 读 1,536 B、摊写 512 B；若所有读写共享同一银行预算且整套重拉，`2,048+10,496p≤3,640.66`，则 p 至多 15.17%。按实际支付的整 warp 或 CTA 计算，不能拿标量非零率替代。若稀疏修正不用整套回退，或布局、写路径、频率变了，重新列账。这几条不是可相加的增益。

**结论**：6.5 是当前连续窗口验收线。重做长线时，先证明 K32、符号、裁剪、逐窗前缀和 Fold 完全等价，再分别筛稠密遍数、前缀发射、共享搬运和宿主服务率；某一项理想条件都达不到就不能用它承诺 80。尚无满足全部条件的实测候选。
