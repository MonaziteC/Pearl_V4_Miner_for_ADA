# Astra3 · astra3

2026-12-12 UTC · 交接基点：main、dev、astra3 同为 `51351312d66476462ee69d59fc9f201794fe5900`。此前是隔离源码快照，不是待推送的分支。保留本地快照，不迁移历史工作流或未采用实验。已核对 [原主机 28869bcd1 与 DLL f1f6352dd](../archive/INDEX.md)、[QEarly F 基线](../BASELINE.md) 和恢复后的在线 CLI、pipeline、support、双样本验证器及 driver 的 Git blob。现有 709 Fold13 是对照，679 与 704 均未启用。

## 当前工作

- [R240-A3-QDrop](../../docs/algorithm-proposals/V-R240-A3-K2-send-lifetime.md)：E05 主机调度变体。仅考察 K2 嵌套 A 发送成功后、接收 0xa7 前的输入析构时点。验证器、量化、四槽、ACK1、P0 和网络策略不变。
- 历史最接近 V65 设备收尾重叠和 V67 主机预备 A；本项既不改设备收尾，也不增加投机组。
- 先登记 [960ed8f5](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/960ed8f5a10f3330e4959363e418ea7c882c3892)，后在隔离目录完成三项 Rust 输入的补丁。Astra1 与 Astra2 交叉审阅，正向应用与反向检查通过。仅静态候选，未推送源码，未编译，未进行 portable、CI、设备或矿池验证。没有可交付的 EXE，也没有性能结论。
- 保留基线生成物门禁，原工作流会拒绝候选 run.rs。候选独立审计需求及标识见提案。暂不合并。
- 后续区分正常交接、GPU 已重叠的区段和结算长尾。不能将 KQ2 内部计时位置改变、STRIP 写入时长或另一候选的重叠窗口直接相加。

## 长期容量边界

- [R240-A3-Capacity](../../docs/algorithm-proposals/V-R240-A3-capacity.md)：现有工作量下的服务能力约束，非吞吐预测。独立 K32 双半宽归约只作数学留档，不改官方路径，不编译。短期回到 6.5 T 的真实串行段。

## K2 常态交接

- [R240-A3-CQGuard](../../docs/algorithm-proposals/V-R240-A3-channel-control.md)：仅静态复核旧 channel-v1 能否在新 K2/CQF 主机保留同一截止仲裁并省去两次临时线程生命周期。不是重启 V87。与 QDrop 分开，不推源码，不编译。

- CQGuard 预登记 [c02507c0](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/c02507c010cc5acec701db33358e88980f9d0859) 后，主机两个文件已在隔离目录完成重接检查。Astra1、Astra2 独立核对代次、关停和 KW2=2 标记。仅静态，未发布源码、未编译，不能直接用于正式构建。普通错误的回号与 panic 时等待原截止分别处理。详见提案末节。

## NEXT 两行量化

- [R240-A3-Q2x2](../../docs/algorithm-proposals/V-R240-A3-Q2x2.md)：归档 PackedQ 的同排四元不能直接用在现役跨两排的量化。考察两组独立行参数、独立 coin 在一字内并排处理；不改 709、QEarly F 门禁、已留的独立补丁或采样探针。先登记，仅做隔离源码审计。

- [73758120](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/737581208bd845d6463e3c9a91c0003758bf3e2a) 后隔离源码已成，Astra1、Astra2 独核两行顺序、舍入和阈值，Astra2 同时核对 AP1 与本项源级可分离。仅改 driver 的量化末段，未编，资源门和性能均待证。不能从现有 PackedQ 的指令推算这一版收益。

## 回到 709 主核

- Q2x2 后续已单独构建并作线上对照，未取得可确认的提速。仅凭原 709 日志标记也不能单独确认量化 DLL 身份。保留原 709 QEarly F 为对照，停止该上游方向。不向此记录附加设备日志。
- [R240-A3-XH2](../../docs/algorithm-proposals/V-R240-A3-XH2.md)：两格锚点的字节选择与指数偏置合并，先只看旧 5 对，另列全 8 对的接口条件。与回放守门独立，但组合寄存器和依赖必须重审。仅数学和源码结论，无构建、无实测。

- [R240-A3-FoldZ](../../docs/algorithm-proposals/V-R240-A3-FoldZ.md)：仅 arm319、只去终局冗余负零判断。已登记，先独立静审，未将上游、XH2、qpartial 或额外折叠改动带入。

- [Main3 首次整合失败](../../docs/algorithm-proposals/V-R240-A3-FoldZ.md#联合源码复核及首次否决)：184 B 栈，拒绝；无证据单独归因 FoldZ。独核修订版单 tag cache 与相对地址，未在本分支发起构建。
- [C17 精确边界](../../docs/algorithm-proposals/V-R240-A3-C17.md)、[G4 摘要接力](../../docs/algorithm-proposals/V-R240-A3-G4.md) 均为纸面 BLOCK，不混入当前修复。

- [Main3 R1、R2 与 S1 边界](../../docs/algorithm-proposals/V-R240-A3-FoldZ.md#两次只改合版的资源结果与-s1-边界)：R1 和 R2 均仍有 16 B frame、12/12 B spills，均拒绝，不能由总量单独归因。S1 要先在每窗恢复原宽整数低位，才可沿用 FoldZ 的证明。
- [D8 有符号低字节](../../docs/algorithm-proposals/V-R240-A3-D8.md)：修正 BF16 归一和区间，保留首式反例。D8 若不对锚负零显式清符号则不安全；即使修正也缺少净收益证据，BLOCK，仅文档。
