# ADA 319 coarse-grid census v1

This diagnostics-only variant of the existing 319 census preserves the CUDA payload, protocol, proof checks, sample cadence and CLI. It consumes the same certified random tile, after both official openings and the original gate. It does not activate or time an alternative kernel.

Prefixes are reconstructed by the official B200 CPU reference, not captured from SM89 registers. Prefix J is compared using signed integer division toward zero. For each K32 sample, each `cg_*` value reports `16x8 strips / complete 16x32 warps`: the warp increments only when all four strips in the same window pass. Denominators are `coarse_strips` and `coarse_k32_warps`. The other seven warps of the CTA are not observed, so no CTA hit rate is reported.

- `exact_whole` uses raw same-coordinate exponent bounds and exact power-of-two valuations. `oldclasses_whole` uses the same exponent bound with conservative old class minima, including the zero/high-class ambiguity.
- `producer_whole` uses separate A/B maxima and conservative old class minima; `producer_whole_j` adds the RTZ prefix check at both ends of the implied anchor range.
- `fixed22_j` adds the fixed grid 22 predicate with producer exponent bound at most 24. `fixed22_jsufficient` uses the cheaper sufficient condition for the prefix.
- `exact_split16` applies a separate grid to each half. `producer_split16_j` adds conservative per-half producer bounds and uses the maximum anchor bound to check the common prefix.
- `coarse_invalid_prefix` counts strips with at least one prefix not representable in the required checked integer units.

These are mathematical coverage counters only; they do not establish the group layout or accuracy of a native SM89 instruction, net workload savings, or throughput.
