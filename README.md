# Pearl_V4_Miner_for_ADA: Research

## 后续研发依据 · SM89 Ada FP8

以 [58 SM Ada FP8 实测与研发决策（2027-01-01）](research/SM89-58SM-FP8-Research-1.1.md) 作为后续方案设计、筛选和性能评审的基准。参考平台为 RTX 4070 SUPER（58 SM、175 W），EB6 离线长测为 **8.664 Full T**，墙钟为 **8.651 T**。

新方案请在相同条件下与 EB6 对照，记录正确性、持续吞吐、频率和每 SM 驻留 CTA 数。评估新路线潜力时，分开报告合成微基准、模型估算和完整内核实测。若新证据改变结论，请附上测试条件、原始记录和对应提交。

Build records, benchmark notes, and archives for the Windows x64 reference system (RTX 4070 SUPER, Ada SM89). Source lives on [`main`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/tree/main); experiments go to [`develop`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/tree/develop).

- [Research archive by commit](research/archive/README.md): changes, CI and verification evidence.
- [319 build records](research/319-PROVENANCE.md): host and payload source commits and CI.
- [Astra-R240-G64](research/experiments/Astra-R240-G64.md) records the RTX 4070 SUPER comparison. N9FR won all 12 pairs against each candidate at 8.4803 TMAC/s Full and is the restored default for this build.
- [Astra-R240-D14](research/experiments/Astra-R240-D14.md) compares deferred residue expansion against the measured N9F control on SM89.
- [Astra-R240-N9](research/experiments/Astra-R240-N9.md) compares two residue filters against EB6 on SM89. N9F won this comparison and is the next research control.
- [Astra-R240-S64](research/experiments/Astra-R240-S64.md) offers two Windows modes from `Start.bat`. Choose **1** for the V122 full-power ABBA benchmark with S64 (6 rounds, 12 samples per kernel) or **2** for the Suprnova testnet miner. Set `PEARL_WALLET` locally before using mode 2 with the [CI build](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/workflows/build-research-s64.yml?query=branch%3Aresearch).
- [Benchmark notes](benchmarks/README.md): measurement records and context.
- [Hardware and toolchain](research/HARDWARE.md): reference environment.
- [Branch archive](BRANCH_ARCHIVE.md): original branch tips and the [historical tag inventory](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/51351312d66476462ee69d59fc9f201794fe5900/research/archive/INDEX.md).

Record the build ID, GPU, driver, metric, and measurement window. Keep CI results separate from on-device measurements. Do not publish credentials, pool settings, or raw user logs.

[License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
