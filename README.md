# Pearl Ada FP8 · RTX 4070 SUPER

**当前源码基线为 R240 QEarly F，709 Fold13，K2，cert-v4 测试网。** 首次接手请读 [Dots 交接说明](research/HANDOFF.md)、[实验规则](AGENTS.md) 和 [基线与实测](research/BASELINE.md)。上游 Blackwell 项目的说明已[单独保留](README.blackwell.md)。

| 工作 | 入口 |
|---|---|
| 查当前代码和构建依据 | [CUDA](kernels/) · [Rust 主程序与验证器适配](experiments/v4bridge/) · [机器可读基线](research/baseline.json) |
| 继续实验 | [分工与状态](research/agents/) · [研究计划](research/ROADMAP.md) · [算法登记](docs/ALGORITHM_REGISTRY.md) |
| 核对旧版本 | [分支和提交对照](research/archive/INDEX.md) · [失败与待证实项](research/FAILED_DESIGNS.md) |
| 比较实测 | [K2 计时](benchmarks/README.md) · [SM89 审计](research/SASS.md) · [硬件与工具链](research/HARDWARE.md) |

## 检查源码

在全新检出目录执行。Python 3.10+ 可完成基本检查，完整离线测试另需 g++ 支持 C++20。

```sh
python scripts/check.py --baseline --portable
python scripts/archive.py
```

修改算法后运行 `python scripts/check.py --portable`。仅在核对原基线时加 `--baseline`。这两项检查不联网挖矿。归档核对会访问 GitHub。

## 构建和运行

在 Actions 选择对应分支，按需运行 [主程序](.github/workflows/build-host.yml)、[载荷与汇编审计](.github/workflows/build-payload.yml) 或 [同一提交的整套基线打包](.github/workflows/release.yml)。打包只生成临时产物，不自动发布。Windows x64 需要支持 AVX2 的 CPU 和兼容 CUDA 12.8 的驱动。

将 `Pearl-Ada.exe`、`fp8-engine.exe`、`fp8-payload.dll` 放在同一目录。先运行 `./fp8-engine.exe --payload-info` 和 `./Pearl-Ada.exe --version`。基线应报告 ABI 1、algorithm 83。实机测试需自行配置测试网账户并确认运行授权。不要提交原始日志、账户、密钥、完整任务和证明数据。
