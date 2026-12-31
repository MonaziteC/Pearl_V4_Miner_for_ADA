# Pearl_V4_Miner_for_ADA: Development

`develop` is for experiments and integration. See [`main`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/tree/main) for the 319 reference source and [`research`](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/tree/research) for project records.

## Windows 测试包开发规范

[开发指南](docs/DEVELOPMENT_GUIDE.md) · 后续测试包保留一键分段分析，提供 Bench.cmd 和 Mine.cmd。完整 Bench 的赢家自动晋升为项目基准，立即用于 Mine 并由下一版继承为默认算法和对照。未完成的测试不改变已有基准。

## Contributing

1. Base changes on `develop` and target it with a focused pull request. Identify the reference commit.
2. Link the [CI run](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions) for the tested commit. State what passed and what was not tested.
3. For performance comparisons, report both build IDs, hardware, metric and test conditions. A successful build is not a benchmark.

[License](LICENSE)
