# Ada 319 total production census

Classification: COMBINATION / CONTROL_ONLY. Ancestors: A4 V83 production Fold13 census,
A1 S1 replay analysis, 319 B5+S1, and the A1/A2/A3 structural candidates.
This is an observational build, not a mining algorithm or a performance baseline.

- Frozen production reference: 319 B5/S1, device source `c6dbcbb4`. Use the exact
  baseline DLL, the existing K2 flow, original two official validations, original
  proof-ACK logic and original mining launch. No new flags or device changes.
- Select a full existing official random tile approximately once per 32 eligible
  production pairs. Reuse identical certified bytes and approved B200 prefixes for
  all candidates. Do not count incomplete or mismatched official samples. No raw
  operands, tile identities, endpoint, credentials or user logs in the census output.
- Costs use one actual execution queue per 32 lanes, two outputs per lane, eight
  queues per warp/K32. Take the per-lane dual-column count then the maximum; for
  combining candidate predicates recompute the maximum instead of adding savings.
- Targets: exact d distribution; anchor eligibility; K16 FP8 pinned-grid
  model eligibility; low-order residue grouping and old peel interaction;
  high-d zero cleanup; common-k replay; low-rank and affine projection coverage.
  Stop-list: invalid 679, all-domain fixed two projections, and A4's tiny old
  d14–16 candidate are historical controls, not build candidates.
- Counts are diagnostic only. Coverage is not arithmetic verification of native
  FP8 on RTX 4070 SUPER, baseline timing, or measured speed. Re-open only candidates
  with enough observed net work reduction after pricing data motion, dispatch and
  register costs, then preserve the regular correctness and performance gates.

On normal shutdown use the single `[ADA_TOTAL_CENSUS]` line. Replay hit counts use
`warp_queues`; anchor, native and projection hits use `strips`. Values are
`hit/saved` where present. Use `scripts/report_ada_total_census.py` on the local
log; only share the census summary privately, not the full log.
