# Astra3 · astra3

2026-12-12 UTC · 交接基点：main、dev、astra3 同为 `51351312d66476462ee69d59fc9f201794fe5900`。此前是隔离源码快照，不是待推送的分支。保留本地快照，不迁移历史工作流或未采用实验。已核对 [原主机 28869bcd1 与 DLL f1f6352dd](../archive/INDEX.md)、[QEarly F 基线](../BASELINE.md) 和恢复后的在线 CLI、pipeline、support、双样本验证器及 driver 的 Git blob。现有 709 Fold13 是对照，679 与 704 均未启用。

## 当前工作

- [R240-A3-QDrop](../../docs/algorithm-proposals/V-R240-A3-K2-send-lifetime.md)：E05 主机调度变体。仅考察 K2 嵌套 A 发送成功后、接收 0xa7 前的输入析构时点。验证器、量化、四槽、ACK1、P0 和网络策略不变。
- 历史最接近 V65 设备收尾重叠和 V67 主机预备 A；本项既不改设备收尾，也不增加投机组。
- 本条先登记提案，尚未发布候选源码。交叉复核待完成。未作离线性能、Windows、实机或矿池测试。无新 SASS 或构建链接，不适合合并。
- 后续：按提案核收发失败、停机、租约和双样本生命周期。若改动 pipeline，固定主机生成物 pin 需要候选专属审计，不能改基线门禁。
