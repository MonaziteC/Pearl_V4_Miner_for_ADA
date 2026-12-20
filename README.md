# Pearl Miner for Ada FP8 | Development

[Stable baseline](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/main) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/f2724f3c4ce9372a6c7a27c39523a5c3e6b2d3a4)

`develop` is the integration branch for experimental changes. Start with `main` for the stable source baseline. A successful CI build on `develop` is not a release or evidence of higher performance.

## Working on an experiment

1. Start from `develop` and identify the reference commit. Keep changes isolated so results can be attributed and reverted.
2. Record the exact test commit, CI run, GPU and driver, measurement window, metric, and units. Keep short peaks separate from sustained measurements. Label missing evidence **not tested**.
3. Update the documentation with positive and negative outcomes. Do not publish raw logs, pool configuration, credentials, or private test data.

| Status | What it establishes |
| --- | --- |
| Compiled | An artifact exists for the specified source commit. |
| Offline checked | The named reproducibility or correctness checks passed. |
| Device tested | The named test passed on the documented hardware. |
| Comparable benchmark | Both revisions ran under equivalent conditions with the same metric. |

## Project records

- [Baseline notes](research/BASELINE.md)
- [Benchmark records](benchmarks/README.md)
- [Branch archive](BRANCH_ARCHIVE.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)

Archived branch tips are retained for reproducibility. Their inclusion in history does not merge their source into the active experiment.
