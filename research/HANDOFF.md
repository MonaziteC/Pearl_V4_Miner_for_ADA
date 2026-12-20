# Repository handoff

| Branch | Purpose |
| --- | --- |
| [`main`](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/main) | 319 reference source. See the [build records](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/main/research/319-PROVENANCE.md). |
| [`develop`](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) | Experiments and candidate changes. |
| [`research`](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/research) | Benchmark notes, source provenance, and the [branch archive](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/research/BRANCH_ARCHIVE.md). |

Before starting, check for uncommitted and unpushed work, fetch the remote refs, and record your base commit. Use a separate worktree and leave existing changes untouched. Restore a historical revision in a local worktree rather than recreating its remote branch. Keep PR branches short-lived.

For each handoff, record the source commit, artifact identity, what was verified, and what remains untested. Keep CI results separate from hardware measurements. Do not submit raw user logs, pool settings, or credentials.
