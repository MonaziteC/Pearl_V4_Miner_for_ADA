# Ada 319：两项传输调度实验

[Windows CI](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/50512222043) 已完成构建和静态检查，未验证真机吞吐量。

- [提前上传](early-e-upload.patch)：热路径只把已就绪的 50 KiB 上传提前，仍用原 CUDA 流和后续检查。
- [冷 B 直写](cold-direct.patch)：输出直接写入新驻留缓冲，去掉 B 刷新时的一次 40 MiB 显存内复制，暂存申请从 40 MiB 降到 6.25 MiB。旧缓冲的所有权与发布点不变，不计为稳态算力提升。
- [独立组合补丁](combined-early-cold.patch)：从未改过的基线直接应用；不要在已应用单项的副本上再应用组合。

三个补丁在基线源码副本上分别通过 `git apply --check`、应用及反向回退。两份 C++17 测试共含 10 项编译期断言，覆盖主机提交顺序、冷/热分支和四种候选的路径；它们模拟调用，不执行 CUDA。另做过输入截断、提交失败及缓冲所有权的主机模型检查，未将这些结果当作真机验证。

在仓库根目录可独立运行主机检查：

```sh
c++ -std=c++17 -fsyntax-only docs/runtime-experiments/319-transfer/early-e-upload-fixture.cpp docs/runtime-experiments/319-transfer/four-way-cold-fixture.cpp
```

后续对比须区分启动、切换任务和稳态。提前提交通常会改变日志分项的归属，整组耗时未下降就不算提速。
