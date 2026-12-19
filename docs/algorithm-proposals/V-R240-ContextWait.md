# R240 ContextWait (dev, ABI 1 / 83 unchanged)

E05 VARIANT of [ccf475e8](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/cf475e8bb4995a1ec658d987e438182035f10c63). Inspired by the Blocking Sync option described in [danusha](https://github.com/danusha2345/danusha-pearl-miner/blob/main/README_ZH.md). No external code imported.

V1–8 A01 SIMT is a reference here. No evidence the external SIMT path beats Fold13. V91 QueueTimer (kernels/ada_v91_scan_wait.cuh), strip/digest events in ada_v38_release.cuh and sampled/QWake in scan_driver38.cu target individual fences. No comparable result found for context scheduling. Explicit event waits retain their flags.

In gpu_loop26 only, ADA_CONTEXT_BLOCKING=1 requests blocking scheduling for context-governed waits including eligible synchronous transfers. Unset or 0 preserves the control. CUDA 12.8, dedicated engine child. No change to inputs, MMA, reconstruction, rounding, masks, fallback, queue order, proofs or independent verifier. Zero added GPU instructions, three startup API calls, no per-job calls. Savings bounded by residual CPU spin time, possibly zero. OS wake latency can increase full job time.

Compare 0/1/0 on SM89 matched clocks and K2 real cert-v4 work, 60s each after warmup. Record child CPU seconds, watts, preparation, scan and full timing, accepted rate, fallback counts/reasons. Reject if no repeatable CPU saving or throughput regression. Replay identical inputs against control and MODE4, compare every digest and hit, official validation required. Preserve MODE18, V41/42 and F780 controls. No GPU measurement yet.

Local g++ C++17 stub test passed for unset, empty, 0, invalid input, and 1 preserving unrelated flags (25 to 28). CUDA compilation and hardware tests pending.
