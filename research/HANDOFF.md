# Dots 与 Astra 接手指南

每次接管从远端 main 的 AGENTS.md 和本页开始。仓库为 MonaziteC/pearl_miner_for_ada_fp8，设备为 RTX 4070 SUPER。上次已交付的是 QEarly F 配套主机和 DLL。这里保留其 709 Fold13 主核，A1 的 679 和 704 没有升为基线。

## 先保护原工作区

1. 在旧工作区记录 `git status --short --branch`、`git rev-parse HEAD` 和 `git branch -vv`。未提交文件、未推送的提交、个人实验笔记、编译缓存和本地日志不在远端快照里。不要用 reset、clean 或强推来切换。
2. `git fetch origin --tags`，初次迁移先不 prune。用 [历史索引](archive/INDEX.md) 找到旧分支原提交。若有本地新提交，先比较 `git log --oneline <旧提交>..HEAD` 和 `git diff <旧提交>`。把旧工作区留在原地，在新工作树迁移需要的代码。不要整合旧版工作流或向归档标签推送。
3. 每个智能体只使用自己的分支。首次接入示例适用于没有同名本地分支的 Astra1。已有同名工作树时先检查分叉，再选择快进或普通合并。主控使用 dev。

```sh
git fetch origin --tags
git worktree add --track -b astra1 ../ada-astra1 origin/astra1
cd ../ada-astra1
git log --oneline --left-right HEAD...origin/dev
git merge --ff-only origin/dev
python scripts/check.py --baseline
```

若已存在独立实验，快进会停止。保留实验，核对来源后在自己的工作树合并 dev，执行不带 --baseline 的检查。旧目录有工作成果时先迁移差异，再开始新实验。需要并行工作时给各智能体独立工作树和构建目录。

## 从哪里改

- 设备主核在 `kernels/ada_scan32_kernel.inc` 和 `kernels/ada_v79_pairs.cuh`，入口与准入在 `kernels/ada_v38_release.cuh`。量化和下一组数据准备在 `kernels/scan_driver38.cu`。
- 主机入口、调度、验证依次查看 `experiments/v4bridge/ada_online_cli.rs`、`ada_online_pipeline.rs`、`ada_online_support.rs` 和 `ada_v84_verify.rs`。保留原路径使旧脚本的 include、生成器和代理定位仍然有效。
- 稳定加载器为 `kernels/payload_host.cpp`。官方验证器用 [固定提交](baseline.json)，不要用仓库内较早的 Blackwell 子模块替代。
- 直接编辑源码。不要向工作流写入编码补丁。历史对照文件位于 `ci/controls`，保持独立。若修改了对照也依赖的共享源码，先隔离新路径，确保原对照仍可按原门禁复现。

## 分工、构建与归并

[状态页](agents/README.md) 记录五个工作区。优先保留仍在进行的分工。开始前查 main 与 dev 的算法登记、近期提交及其他人的提案。按 AGENTS.md 先登记，再实施。每人只更新自己的状态文件。同行复核、结果和淘汰理由需记录在 Git，聊天上下文丢失也可追溯。

1. 实验分支同步 dev，提交源码、独立验算和状态。使用普通 push。不要复用 win1、win2 等一次性分支。
2. 离线执行 `python scripts/check.py --portable`。需要 Windows 构建时用 Actions 选择当前分支。仅有 Git 写入能力时，更新 `ci/requests/host.txt`、`payload.txt` 或 `pair.txt` 中的一个，内容写任务编号和原因并提交到自己的分支。每次用不同内容。普通文档提交不会请求 Windows 编译。构建失败可在相同分支修复再请求。分支间整合时不要携带无关构建请求。
3. 主机与载荷分别核对提交和 SHA-256。基线校验固定设备指令、资源与生成文件。新算法必须单独登记候选与预期证据，保留历史对照和独立验证。不得通过直接更新期望摘要、关掉比对或更换对照让构建通过。
4. 只从通过的构建下载，及时保全结果。载荷包还需要加载器，完整基线包包含三件套。用 `python scripts/steady.py <log>` 复核试机。离线、CI 和 4070 SUPER 实测结果分列。保留两份官方样本验证、整组检查、过期及拒绝统计。
5. 主控审查后将具体实验合到 dev，一次只接入可归因的变化。通过配套验证、原有精度门禁及实测比较后，才将算法变更从 dev 快进或合并到 main。给出源提交、配套文件哈希、审计与测量窗口。禁止覆盖其他智能体分支和未提交成果。

## 按原提交复核

[原始主机](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/28869bcd1f99e63b62404a237b0b2d6d362140d6) 和 [原始 DLL](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f1f6352dde002ec4ad6d4c51c50011fb96e6dbdc) 均在 Git 历史中。旧构建只用于追溯。需要旧分支时优先从准确的标签单独检出。无须重新激活旧 CI。
