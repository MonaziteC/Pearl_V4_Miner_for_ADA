# Pearl Miner for Ada FP8 | Research

[Reference source](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/main) · [Development](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/develop) · [Research](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/research)

This branch is a documentation index, not a runnable build. It records the reference environment, source provenance, and what was or was not validated. The Windows reference device is the RTX 4070 SUPER (Ada, SM89).

## Documentation

| Reference | Contents |
| --- | --- |
| [319 reference provenance](research/319-PROVENANCE.md) | Original host and payload build records and verification limits |
| [Historical 709 reconstruction](research/BASELINE.md) | Original observation and source reconstruction |
| [Hardware and toolchain](research/HARDWARE.md) | Reference device, driver and build environment |
| [Benchmark notes](benchmarks/README.md) | How measurements were recorded |
| [Branch migration snapshot](BRANCH_ARCHIVE.md) | Exact commit of each pre-migration branch |
| [Earlier archive index](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/51351312d66476462ee69d59fc9f201794fe5900/research/archive/INDEX.md) | Historical tag inventory |

## Evidence standards

Separate **CI build**, **offline check**, **on-device measurement**, and **live validation**. Include the source commit, run link, hardware, driver, duration and metric. Label peak and sustained results separately. Keep unreproduced observations distinct from measurements and report negative results as well as positive ones.

Keep public records sanitized. Do not publish raw user logs, pool settings, credentials, or private inputs.

[License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
