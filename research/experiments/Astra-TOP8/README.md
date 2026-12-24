# Astra-TOP8: isolated V106 research trial

**Offline test only. No production promotion. No network job, account, pool, or wallet input.**
Source provenance: V106 winner f3e95f7904472d1c49500b69a480e32c26056886.
The original V106 control and CTRL319 are retained; the source and all V100–V108, main, and develop branch refs remain unchanged. This research branch holds only the trial overlay, test harness and its CI configuration.

## Idea and falsifiable budget

The exact E5M2 exponent anchor encoding ignores sign and uses only nonnegative powers of two (or zero). Existing V106 PRMT 0x7f3b produces two halfwords from the high byte of four nonnegative F32 accumulators; each low byte is zero. The original single-site fallback rewrites a halfword to 0x2800 + (d_raw << 10), also low byte zero. TOP8 applies only after the existing gate/fallback has completed. It stores each pair of two original 32-bit words as one word via PRMT 0x7531, then recovers each original word just before its corresponding a2_tri call. No loss of bits, no approximation, no altered arithmetic/RTZ or frame order.

The steady S3 anchor representation shrinks from eight to four registers in source. This is a live-range hypothesis, not a claim that ptxas will use fewer registers. Peak allocation is capped at 80, 24,960 B SMEM and three CTAs. Predicted extra work is 4 pack + 8 unpack PRMT instructions per K32 = 12 instructions (approximately 0.19 KiB). The actual linked SASS must be audited: <=970 loop instructions, <16KiB, no spill, same 4 QMMA/12 IMMA/20 LDSM/13 LDS.128, one VOTE, no extra global or shared-memory traffic/barriers. The linked V106 SASS and resources must match an independently built frozen V106. Static passing does not establish speed.

Historical V106 recheck: 6.7278 synthetic scan TMAC/s at ~173 W. A 301-cycle S3 gap supplies an upper lever of ~3.65% cycles, not a measured benefit. The preliminary estimate was 6.76–6.88 TMAC/s at similar clocks if net savings are 40–180 of 8257 cycles. This is only a hypothesis. The trial may be slower. No unsupported actual hash/s claim.

## Windows use

Requires an SM89 device and compatible NVIDIA CUDA driver. Extract locally and run in PowerShell:

- CPU-only self-test: .\Astra-TOP8.exe --selftest
- Read build ID: .\Astra-TOP8.exe --version
- Explicit synthetic GPU experiment, device 0, 60 seconds per ABBA window: .\Astra-TOP8.exe --run 0 60

No argument prints help and performs no GPU work. The test uses two deterministic synthetic data sets (one adversarial), not live work. GPU PRMT roundtrip, 16 independent CPU tiles per dataset, full 32,000-tile ordered digest/hit equality for both production and count-fallback kernels, and equal fallback counts are mandatory. Any mismatch aborts. Then 4 paired ABBA windows alternate V106/TOP8/TOP8/V106, with 5 s warmup per window plus measurement; both scan and A-pack+scan throughput, wall rate, estimated power and SM clock are reported. B pack is measured separately. The test does not set GPU clocks or power. Configure a common power limit on your machine independently if desired.

Default duration is about 4–5 minutes; --run 0 10 is a quick smoke. Exit 1 = test/verification failure; exit 2 = correct but paired performance/energy gate did not justify promotion or power measurements are missing; exit 0 only means both paired full-throughput windows improved >=1% with positive scan gain and better measured efficiency, not statistical certification. Repeat and check long-run results before any production adoption. CI can verify CPU representation and linked static assembly only; GPU digest/performance require physical SM89 and are not marked as measured.

Record raw result locally; do not commit user logs. The artifact includes SHA256SUMS, COMMIT, small static audit and assembly from the selected trial and control functions.
