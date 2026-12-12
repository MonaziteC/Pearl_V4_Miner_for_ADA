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
