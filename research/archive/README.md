# 研究归档：版本与证据交接

本页是 `MonaziteC/Pearl_V4_Miner_for_ADA` 的交接入口。先分清下面几条版本线，再用完整提交 SHA 查改动、构建和验证记录。

## 先分清版本

| 记录 | 已确认 | 不能据此断言 |
| --- | --- | --- |
| **历史 709 与后续重建** | 原 Windows 主程序和 DLL 分别由 `28869bcd1f99`、`f1f6352dde00` 构建。后续重建分别使用 `fdd5a3329c57`、`7e2dd4ce7ba0`，有独立的 CI 构建与检查记录。见 [709 历史与重建](../BASELINE.md)。 | 重建包没有重新上机，不能继承旧包的实测结果，也不能称 DLL 与旧包逐字节相同。 |
| **原始 319** | Windows 主程序（FlatA + E32Lut）来自 `ac32eca461d3`，QWake DLL 来自 `69018eca6944`，两者分别构建。RTX 4070 SUPER 有两段历史记录：尾部 704 组为 **6.447 TMAC/s**，另一次对照窗口为 **6.527 TMAC/s**。见 [组件溯源](../319-PROVENANCE.md)和[实测说明](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/d53e4eef426d16c148d36fccf2ebad904712076e/README.md#319-benchmark)。 | 原始整包和加载器未独立核对哈希。这两个值不是全程均值、哈希率或矿池接受率，也不能归给重编包。 |
| **后来的 319 传输 A/B** | [CI `50512222043`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/50512222043) 对应 `ffde7882198b`，是独立对照包，不是原始 319。 | 不能继承原始 319 的实测，也不能仅凭这次 CI 判断吞吐变化。 |
| **独立测试样件** | [CI `50539426861`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/50539426861) 对应 `388e2790b1e1`，有编译记录。 | 没有目标 GPU 的实测结论，不能当作 319 或 709 的验证。 |

## 从哪里查

- **按提交浏览：** [01](COMMITS-01.md) · [02](COMMITS-02.md) · [03](COMMITS-03.md) · [04](COMMITS-04.md) · [05](COMMITS-05.md) · [06](COMMITS-06.md) · [07](COMMITS-07.md) · [08](COMMITS-08.md)。每个完整 SHA 只列一次，可跳到 GitHub 查看改动。
- **按版本查验证：** [重点验证记录](VERIFICATION.md)列出 832、W96、826 等候选版本的具体构建提交、CI 运行和证据限制。
- **按旧分支名查提交：** [分支迁移快照](../../BRANCH_ARCHIVE.md) · [早期归档标签](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/51351312d66476462ee69d59fc9f201794fe5900/research/archive/INDEX.md)。

| 供检索的表 | 文件 |
| --- | --- |
| 提交、所有父提交和证据链接 | [01](commits-01.tsv) · [02](commits-02.tsv) · [03](commits-03.tsv) · [04](commits-04.tsv) |
| 逐提交变更路径 | [01](changed-paths-01.tsv) · [02](changed-paths-02.tsv) · [03](changed-paths-03.tsv) · [04](changed-paths-04.tsv) · [05](changed-paths-05.tsv) |
| 分支、标签和 PR 引用 | [refs-01.tsv](refs-01.tsv) |
| Actions 运行与对应 SHA | [01](actions-runs-01.tsv) · [02](actions-runs-02.tsv) |
| CI 作业及结论 | [01](actions-jobs-01.tsv) · [02](actions-jobs-02.tsv) |
| 产物元数据、ZIP 摘要和到期时间 | [actions-artifacts-01.tsv](actions-artifacts-01.tsv) |

## 使用边界

[snapshot.json](snapshot.json) 记录采集时间、分支指针和完整文件清单。快照收录 **521 个提交、309 次 Actions 运行、470 个 CI 作业和 123 条产物记录**。它覆盖采集时能从项目分支、历史标签、PR 和公开 CI 追溯的提交，不遍历上游继承历史或外部依赖。

CI 按 Actions 报告的完整 `head_sha` 关联；这不等于工作流检出的所有组件都来自同一提交。**构建通过、离线检查通过、真机实测是三种不同证据。** 合并提交列出所有父提交，路径表默认和第一父提交比较，但不会把父提交的 CI 结论算作合并后的验证。产物条目不保证现在还能下载，ZIP 摘要也不能替代包内文件的哈希。

没有查到公开记录，不代表从未做过。交接时引用公开记录，不转发私人聊天、原始日志、矿池配置或凭据。
