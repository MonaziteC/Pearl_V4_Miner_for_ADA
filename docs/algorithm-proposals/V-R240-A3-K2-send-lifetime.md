# R240-A3-QDrop · K2 nested A sender lifetime

**VARIANT / E05 host scheduling only.** Branch `astra3`, parent [51351312](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/51351312d66476462ee69d59fc9f201794fe5900). Decision: APPROVE_FOR_TEST as an isolated source experiment, not a build request or a new baseline. Execution: UNVERIFIED.

## Comparison before implementation

- Current [QEarly F / 709 Fold13](../../research/BASELINE.md), old [host](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/28869bcd1f99e63b62404a237b0b2d6d362140d6) and [DLL](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f1f6352dde002ec4ad6d4c51c50011fb96e6dbdc). The reference [20-second window](../../benchmarks/README.md) is not evidence for this experiment.
- E05 V26/28 and queue28 already schedule GPU quantization and receipts. Historical V50 multiple streams did not improve its recorded serial jobs/s. [V65](V65-receipt-overlap.md) overlapped split device receipts, with no live gain reported in [V66](V66-k32-prefetch.md). [V67](V67-one-use-ahead.md) prepared one unbound A before use. None of these is a new arithmetic basis here. No additional worker, stream, scan, speculative admission or pipelined wire transaction is proposed.
- In `experiments/v4bridge`, `ada_online_pipeline.rs::gpu_window` checks NEXT eligibility. `ada_online_support.rs::PipelinePlan::quantize` owns A while `ada_online_cli.rs::Gpu::write_quant` both transmits inputs and waits for the device acknowledgement. Input destructors run on the owner before reading ACK1 and draining the parent strips. The child in `kernels/scan_driver38.cu` uses its own received bytes; no Rust address crosses the pipe.

## Single independent variable

Only on a negotiated, eligible K2 nested Q with a matching resident B, fully write the original A payload and flush. Release sender-only input storage before waiting for the original 0xa7, not after. No implicit success on write. Preserve the original full E/F, raw and metadata lengths, order, one pipe owner, one command, current deadlines, NEXT_A1, ACK1, parent strips, samples, HITS/STATS, DONE and post-scan P0. No changes to fresh A, binding F, discard D, N or legacy routes.

This changes when 6,553,600 raw bytes, 51,200 E bytes, 131,072 F bytes and 19,200 row metadata bytes can cease to be owned by the sender (6,755,072 logical bytes, excluding temporary serialization and capacity). It does not remove those bytes from transfer, eliminate their allocation, or lower arithmetic work. Cost: restructuring the write/receipt boundary and doing the same destruction sooner. Wall time hidden cannot exceed either actual destruction time or available post-write slack. The KQ2 interval minus wire time includes other work and is not a measurement of that slack. Backpressure and digest readback overlap; never add their durations as savings.

All masks, carry, alignment, input generation, tensor instructions, Fold, signed RTZ, packing, fallback policy, device identity, proof and pool handling remain unchanged. No silent downgrade on write, flush, ACK, ownership or deadline failure. Work retains its own committed trees, B identity and sequence. Both official sample derivations and byte comparisons still run independently. A cancelled or stale transaction cannot borrow a new input or gain credit.

## Evidence and stop criteria

First review actual ownership across send success, partial failure, termination, epoch change and verifier handoff. Preserve the pinned verifier, independent reference, real admission (16 samples, all 32,000 digests/hits, no-digest path), pair gate and FIFO settlement. Historical MODE4, MODE18, V41/V42 and F780 stay independent controls. No new CUDA or ABI. Do not edit the reference host seal or request a Windows build for this review.

Only a later authorized matched RTX 4070 SUPER production comparison with the same DLL, job class, warm B, clocks and comparable windows can test the claim. Compare full-wall KC2 intervals, KT2 GPU spacing and KQ2 begin-to-done, not changes in the definition of the wire subspan. Keep KG2 pack/scan/full, KV2, stale, rejection, accepted, fault and fallback counts separate. Label ACK backlog and non-nested cases rather than excluding bad groups. Reject an ownership or verification regression immediately. Park if the only difference is movement between timing fields or a nonrepeatable end-to-end gain. Record the actual source commit, artifact identity, CI and measured results separately after any authorized execution. No production data in this proposal.

## Static review, 2026-12-12 UTC

**ISOLATED / NOT BUILT / UNVERIFIED**. Registered in [960ed8f5](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/960ed8f5a10f3330e4959363e418ea7c882c3892) before preparing a private diff. This branch records documentation only. No source pushed, no workflow changed, no build requested. Checked forward application and reverse applicability, not execution. Diff SHA-256: `606182eddf4a8384ba9530987cb7d762124effdbeb5099997a7eeaa3b6631665`.

| Bridge file | Reference Git blob | Candidate Git blob |
|---|---|---|
| ada_online_cli.rs | `20b9108f9134c1aa9074370b8c01f48eb7ef23c4` | `0169e2127892aa22cdb9881b7a097e38f3389124` |
| ada_online_pipeline.rs | `bfd0524b38a69f05139ab254f9699410bed14fd9` | `52b90dd1df41cf384f2b7ee9599da39745836b7c` |
| ada_online_support.rs | `3e3e5a8fe24eee1d9b66fb90416ffc2860fb3a1d` | `4448f01584aea520be32c8037a7d0bce63f1f89f` |

Astra1 reviewed Work, tree ownership, shutdown and receipt boundaries. Astra2 checked the child copies, F/B lifetimes, device gates and successor pack interaction. No source-level blocker. Neither review was a type check or runtime validation.

- Only on an eligible K2 offer, recheck the request sequence and resident B (parent, seed, same allocation). A one-use sender serializes the original metadata and writes the complete Q frame to the same pipe. Release the private inputs after flush, then read exactly one actual 0xa7 before returning Work. The committed trees and immutable request do not borrow those inputs. The child verifies its own copies.
- Partial write, failed flush, EOF and wrong ACK do not create a ready successor or permit retries. The parent must still complete ACK1, sample transfer, digest/hit gates, DONE and P0. Original deadlines, stale F/D, terminal ownership teardown, independent pair checks and FIFO credit are unchanged.
- Wire time now includes destruction. A smaller KQ2 residual is not a gain. Draining STRIP earlier can change successor pack overlap; test one variable at a time.
- The generator copies pipeline to run.rs verbatim. The reference workflow correctly rejects this candidate. Any later authorized build needs a separately reviewed candidate-specific binding. Keep the baseline pipeline, state and verifier pins unchanged. No loader, GPU image or ABI change.
