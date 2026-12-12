# QEarly F · 709 Fold13

2026-12-13 整理。当前是原有算法的源码恢复，无算法改版。唯一参考身份由 [源目录、配套文件哈希及官方提交](baseline.json) 确定。历史线上包与本次重建包分别记录。

| 项目 | 已核对的值 |
|---|---|
| 线上协议 | Pearl cert-v4 testnet，ABI 1，algorithm 83，默认 K2 和 proof-ack-v1 |
| 数据 | 1600 × 10240 × 4096，tile 16 × 32，共 32000 tiles |
| 运行标识 | TRI-R240-709-FOLD13，SCAN32_4x2_V82_B_LUT_TRANSPOSE |
| 设备 | RTX 4070 SUPER，SM89，AVX2 主机，B 缓存 320 槽 |
| 现场日志 | 单次 33.334 s，2910 组有效，4 组过期，全程 5.858429 TMAC/s，最后约 20 s 为 6.188911 TMAC/s |
| 限制 | 该次未提交 share。短窗口不能代表长时间稳定性或矿池接受率。日志的内核指纹、13 条紧凑日志定义均吻合，未包含完整 DLL 文件哈希。 |

## 复原证据

- [旧主机构建](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/48975609639) 从 1b076ae 出发，按顺序重放 16 份主机补丁，保留原默认值。原 CLI 和 pipeline 文件的 SHA-256 分别为 `1ee90b070283f11c0e94e0b7519923514182970969a6c2964cf6f46fa967de89`、`e76c28bcf54b8d9b88a08b0a84b53671a8aed3d0ee995f8ab2907f51f636ab00`。
- [旧载荷构建](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/48975608373) 从 a16a09b 出发，按原顺序重放 18 份 GPU 补丁和 JFS 的 MSVC 作用域修正。scan_driver38.cu 的 SHA-256 为 `6a606f3a096cd66ae60a16b71445a0755fadafcfdb51b3d14fe814b68e75767c`。
- [还原提交](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/fdd5a3329c574b615e490535028c126c203079ee) 合并了原 main、DLL、主机三条历史。所有补丁已落实为源码。运行时不需要旧分支或历史 CI 产物。

## 重建结果

[Windows EXE](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49007973902) 的 .text 与旧包一致。[Windows DLL 与加载器](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49008304180) 通过原有 SM89、资源、指令和加载门禁。DLL 的 PE 段存在差异，不能称整个文件相同。两次构建源目录相同，主机与载荷来自不同 CI 提交，详细标识见 [rebuild.json](rebuild.json)。

重建包未作真机测试。以原包作为运行对照，后续做相同设备和配置的配套 A/B，验证真实任务准入、全 tile、双样本、hit 集、过期和吞吐。完成前不将重建包标成已验收的新正式版。
