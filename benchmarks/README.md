# 线上日志口径

在 [`main` 源码](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/main)的根目录执行 `python scripts/steady.py PATH_TO_LOG`。输入是解压后的单次 K2 日志。脚本拒绝混合会话、错误几何和不连续的 credit_index。对最后一条 KC2 记录向前取 5、10、20 秒窗口。取窗口内首尾记录的组数差乘以 1600 × 10240 × 4096，再除以实际时间差。计量单位为 TMAC/s，每个 MAC 计一次。

| 709 历史样本末段 | 计入组数差 | 实际秒数 | TMAC/s |
|---|---:|---:|---:|
| 5 秒 | 460 | 4.994279 | 6.181088 |
| 10 秒 | 921 | 9.991885 | 6.185746 |
| 20 秒 | 1844 | 19.995238 | 6.188911 |

数据来自 [709 历史记录](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/research/research/BASELINE.md)。全程从 ADA_EXIT 读取，为 5.858429 TMAC/s。没有测得池端 accepted。未来报告请附源提交、配套二进制摘要、GPU、驱动、温度和功耗条件、有效组、过期组、样本与验算错误、接受和拒绝数量。仅提交脱敏统计。
