# Repository research rules (mandatory)

## Algorithm novelty and anti-duplication
Before **proposing** a new algorithm, not just before coding, read [the algorithm registry](docs/ALGORITHM_REGISTRY.md) and [the V1–V52 audit](docs/ALGORITHM_HISTORY_V1_V52.md). Always check their latest versions on main, even when working on a historical branch. Compare the proposed arithmetic and actual relevant source functions against the ledger. Cite the closest previous attempts and their measured failures/limitations. Do not present renamed kernels, CRT modulus sweeps, CTA changes, resource ablations, or recombinations of old methods as new mathematical algorithms.

Follow the required pre-proposal comparison template in the registry. If EXACT_DUPLICATE, block development except an explicit control. If VARIANT or COMBINATION, explain the exact delta, why the historical bottleneck is addressed, and what evidence would falsify the improvement. UNKNOWN must not be called new. For any implementation/build authorized by the user, first register the comparison in docs/algorithm-proposals/ and append a ledger entry; after testing, append actual measurements including negative results. For discussion-only requests, report comparison without unauthorized code or build changes. Do not erase historical failures.

## Research goal and validation
- SM89 / RTX 4070 SUPER is the optimization target; leverage its native FP8 when researching residual recovery. SM120 / RTX 5060 is a native comparison only.
- Preserve independent exact MODE4, latest measured MODE18 performance baseline, best relevant V41/42 native control and F780 comparator. Avoid rebuilding/testing every archived variant; preserve source/history. Do not silently replace the best known baseline.
- Use real Pearl production-shaped data, independent reference, all-tile digest and hit-set gates; empirical floating hardware bounds and fixture checks are not universal proofs. Never weaken verifier arithmetic. Report fallbacks, preparation and full timing separately, compare like-for-like. No unsupported mainnet or mining-rate claims.
- Keep payload and host separate; incremental builds; confirm source commit, actual registered algorithm, exported version, artifact and GPU log before claiming delivery or performance.
- No new version solely to rename, alter CTA or repeat a known failed idea. No compilation for documentation-only work.

These instructions also apply to AI coding assistants and future branches. The registry is the persistent source of truth; keep it up to date.

## Branch roles

Read the [319 reference baseline](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/main/research/BASELINE.md) before touching a worktree. Preserve local-only work and compare it to the archived tip before migration. Use `main` for the accepted reference, `develop` for experiments and integration, and `research` for documentation. Keep the ABI loader, Windows host, and CUDA payload separate. All archived references and original arithmetic gates remain controls. A successful build alone does not qualify a new mining baseline.

## Windows test packages (mandatory)

Follow the [development guide](docs/DEVELOPMENT_GUIDE.md) for every future user test package. Ship exactly Bench.cmd and Mine.cmd as the two CMD launchers. Preserve the fast one-click comparison, stage timings, percentages and deltas. Every complete, successful Bench automatically promotes its winner to the project baseline without manual approval. Mine uses that winner immediately. Carry the winning implementation into the next build as both the default and the benchmark control. A missing, running, interrupted or failed Bench leaves the last promoted baseline intact. Do not change the user workflow without approval.
