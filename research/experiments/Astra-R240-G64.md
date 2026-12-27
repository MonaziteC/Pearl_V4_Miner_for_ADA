# Astra-R240-G64 · 同一线程束内完成异常点积重算

## 2026-12-27 实验登记

research 沿用现有目录。G64 与 G64E 属于 A04 / A09 / A10 / E01 / E04 的 COMBINATION，G64W 为宽整数对照。决策 APPROVE_FOR_TEST，未做真机测试。直接对照为 [N9FR](Astra-R240-D14.md)，4070 SUPER 上实测 Full 8.0304 TMAC/s，同轮 N9F 为 8.0015。8.2 的预算是 8.18401 ms，至少需要节省 0.1728 ms。

- 对照 [算法登记](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/50a584f5b6a44a315dd38e940ab97f7503c1d3b0/docs/ALGORITHM_REGISTRY.md) 和 V1–52 审计。V50 MODE19 的双乘加为 1.655246，慢于 MODE18 的 1.869899。V51 曾因回退约 45% 失去优势。保留 MODE4、MODE18、V41/42、F780 和 CTRL_319。原始 [V122 源码](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/ae8fbf14c9ceaa7ca14bc1754390ca6e33542b75/kernels/ada_v122_kernels.cuh) 的 a2_tri_pre_v122、tri_end_i32_v122、patch_all_e5m2_tops_once 与 [N9FR 实现](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/commit/57b84c6efe98ad0d146630c473befb73b4bf439a) 是直接比较对象。
- [S64](Astra-R240-S64.md) 已使用六位缩放和带偏置的范围检查。同轮落后 EB6 1.891%，单独的修复任务和屏障后计算减少是风险。D14R 比 N9FR 慢约 0.49%。这里保留 N9FR 的完整筛选、最高位复用及第五平面。取消 S64 的队列、额外矩阵写出与第二个 kernel。异常时在本线程束尾部直接用原打包数据中的 P8 和符号重算受影响的线程输出，之后才进入统一的结果处理。所有工作在 Full 计时内。
- 新的锚点在原始 N9FR E5M2 输入上加 257/512，复用原 A、B 打包。非 tiny 乘积以 64 为单位，重构 VV + 240 × (VV + WW + 241 × UU)，前次累加值以实际值除 4096 保存。延续逐 K32 向零截断。原锚点最高字节的换算常数改为 0x3820。窄模式对 UU 加 0x3f008000，VV 加对应的模 2^32 抵消项。检查有符号 UU 是否在 [−32768,32767]，越界时放弃该线程的窄结果。极低指数且有非整格 tiny 贡献时同样重算。宽模式始终保留有符号宽乘加，只需处理低端例外。G64 延后 6 项，G64E 尝试延后 8 项，均为 12 IMMA、4 QMMA、49,920 字节共享内存。
- 预期每 K32 省去 16 次 VV 左移和常规锚点回退检测，窄模式还可去掉 16 次符号扩展，新增范围合并、补算判定及尾部精确重算。先检查指令和资源，再以同场 ABBA 为准。计数单位分开标注。CPU 独立标量检查后验证压力和常规输入的全 32,000 个 tile、摘要与两种命中集合。任一不一致则拒绝，溢出到本地内存或不能保持双 CTA 则不交付。真机 Full 不胜 N9FR 则保留 N9FR。实挖收益独立验证。
