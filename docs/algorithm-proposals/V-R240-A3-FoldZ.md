# R240-A3-FoldZ · 仅 arm319 省去负零规范化

**Astra3 · E01/E02 VARIANT · astra3，基线 [main 51351312](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/51351312d66476462ee69d59fc9f201794fe5900)。** APPROVE_FOR_TEST 仅表示允许独立源码审查；没有本项的实编或实测结论。构建与组合由整合者另审。

- 比对：[登记表](../ALGORITHM_REGISTRY.md)、[V1–52](../ALGORITHM_HISTORY_V1_V52.md)、[后续研发索引](../../research/ALGORITHM_LEDGER.md)。V17 的并行 Fold，V21 的 warp 内融合和 V24 的多 warp 共享输出，已研究过折叠排程。当前 [709](../../research/BASELINE.md) 使用 [a2_tri_end](../../kernels/ada_v79_pairs.cuh) 和 [scan_fold21](../../kernels/scan_shared_ops.cuh)。只证明这一条生产路径的负零不可达，不改分工或称新数学族。不能把旧版本吞吐当作本变体的效果。
- 范围：[ada_scan32_kernel.inc](../../kernels/ada_scan32_kernel.inc) 中 V79 主体且编译期 arm319 的末尾 Fold；其余实例仍调用原助手。无输入域、量化、投影、锚、回放、宽位合成、RTZ、布局、队列、样本、凭据或回退变化。原 t==v 条件、两行、四列次序、全掩码 shuffle、原乘 64、所有消息字与 BLAKE3、命中阈值都不改。
- 证明：初始前缀位型全 0。arm319 只通过 a2_tri 的结尾更新这 16 格，不走后面的其它 replay 分支。q 为 256 的倍数，绝对值小于 2^56。u=floor(q/2^32)，v=q mod 2^32；高字有符号可在 FP32 精确表达，低字低 8 位清零也精确。q 非零则一次 FFMA.RZ 的精确输入和至少为 2^-24（绝对值），且小于 2^24，结果正常、有限，乘 64 仍正常、精确，不可能得到负零。q 为零当且仅当 u=v=0；两个整数 0 转换都为正零，正零乘正的 2^-32 再加正零得到正零，乘 64 不变。原始的两个 FP8 零及正负完全抵消均落在同一证明内。既未把任意浮点负零当正零，也未把约束扩大到其它生产者。
- 因此仅这个模板实例可直接使用原式 32 位回绕乘加和左旋 13。输入 v=0 时与原规范化相同，其余 v 绝对值非零时也是原位型。沿四列逐次归纳，递推、消息、摘要、命中及输出坐标一样。每个 warp 完成 128 窗后只有一次尾部，64 个展开的检查点，**不是每窗少 64 条指令**。编译器可能已消去部分，实际是否减少待核。与 XH2、qpartial 及其它 Fold / shuffle 方案分开。
- 否决：任何写前缀路径绕开上述合成、改变位型、资源不满足 80R / 24,960 B / 无栈与溢出 / 3 CTA，或没有实质消除对应检查，都不能宣称这项收益。合并时独立核实真实 arm 与未变控制，保留 MODE4、MODE18、V41/42、F780 和 c205 独立精确对照。获准后正式同设备同任务核验完整 tile、摘要、命中和两个官方样本，记录 pack/scan/full、真实 FIFO 计功以及失败和回退。无另外的离线性能项目。

## 联合源码复核及首次否决

登记 [d7a9170b](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/d7a9170b647ff3e0f89ea01cc13ad4942417ba6f) 后，FoldZ 独立补丁 SHA-256 `908036f1088b1b6b09ddc1ef1ae520ea82afdb203008762ec1c6a974a8c4edf1`。两位独审复核了 0x9e3779b1、13/19 位旋转、原 t==v 门和 shuffle。与 Pending P、W32M 按六种顺序逐段还原，合并后 inc 为 `635961fba88b87ed2bad896fbb79249b152a3ecbca46cf878fa1aec7c1fd810c`。

[Main3 首次集成](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/9b30e28eb48ad925fbac2784fda526ada6ed97d8) 的 [SM89 公开构建](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49023542085/job/150790595777) **REJECT**：两次 ptxas 均为 80R、24,960 B、184 B 栈、348 B spill stores、396 B spill loads。静态审计为 1,960 总位置、866 热段、17 分支、157 个全臂 local 位置、[12,8,5]。未过门，不交付。没有失败 SASS；全臂 local 与热段增长量碰巧相同，不能据此断言溢出位置或把失败归因于某一个变体。FoldZ 在循环外，没有新增显式跨窗临时值，但不能排除其对全函数排程的间接影响。

## 两次只改合版的资源结果与 S1 边界

两次均为集成者的公开构建。审计中 ptxas 主编和独立编译的 arm319 结论一致，均为 80R / 24,960 B，16 B frame、12 B spill stores、12 B spill loads，仍未达到原来的零栈及零溢出要求。静态总位置 1,824、17 个热段分支、全臂 6 个 local 位置、矩阵计数 [12,8,5]：

- [R1](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/c2c877fb0011e84dedcd5e64fa439178968abcb8) 的 [公开日志](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49024466580/job/150793612166)：Pending P1 + W32MR + FoldZ，热段 746，REJECT。
- [R2](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/23654090f8d856018090570e0ee93e33013d6cfa) 的 [公开日志](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49025108829/job/150795701006)：Pending P2 + W32MR + FoldZ，热段 747，REJECT。两个可变列掩码加一个 u16 缓存字取代独立 todo；两版仍使用相同的 inc（Git c9d2a8e1）与生产者。少一个显式状态不等于少一个物理寄存器。

失败发生在产出 SASS 之前，不能从资源总数定位溢出所在的指令，也不能把其中任何一个子项单独判死。若只需对 R2 归因，分别检查撤去 P2、W32MR、FoldZ 的三个同源对照；撤 W32MR 必须同时恢复共享地址和对应生产者。纯 W32MR 的 inc 是 Git 70c5f5f033301edd3bfcace1c9af85270f1be557，纯 FoldZ 的 inc 是 Git 3c438404d00ebfee499042b47b782d699e705f87。未运行这些对照。

**[S1](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/f3d668ecb4df7a127f4cadcb90a68e267ec05640/docs/algorithm-proposals/V83-a1-s1.md) 与 FoldZ 的接口条件（并非本次组合）**：各列独立的负项偏置在 s64 合成前完成。原宽整数 q 是 rc=2^(d+8) 的倍数，补偿后 q≤q′<q+rc；rc 整除 2³²，因此 q′ 高字与 q 相同。每格每个 K32 都必须在低字 I2F 之前执行 uint32(q′) 与 (0u−rc) 的按位交，再以原有双 I2F、FFMA.RZ 写前缀；不能推迟到最终折叠。这样回到原 q，含原零、完全抵消、补回 tiny 及未删项的情况，FoldZ 的正零前提才继续成立。若另有改写触碰 FFMA、精度或前缀位型，必须重新证明。资源与性能不能由此推得。
