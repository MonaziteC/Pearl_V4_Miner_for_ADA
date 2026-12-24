# Pearl-Ada Astra-TOP8 — normal Windows miner trial

This is the complete ordinary Windows miner package: Pearl-Ada.exe, fp8-engine.exe and fp8-payload.dll. It is **not** the earlier synthetic/offline-only executable. Uses the existing V106 host, protocol, engine and admission path at immutable source f3e95f7904472d1c49500b69a480e32c26056886. Only the CUDA arm wiring and lossless anchor packing change; the official adapter, network operations and verifier are unchanged from the existing V106 build.

The payload's compatibility ABI/revision remains 1/106. The actual default GPU arm is ASTRA_TOP8; existing admission emits arm=ASTRA_TOP8 after independent all-32,000-tile digest/hit comparisons pass. The ordinary V106_SPREAD_P8HOIST frozen arm remains selectable for control. No pool address, wallet, user configuration, credential, or logs are supplied.

## Use

Replace the three matching binaries together in a separate test directory or extract the package and follow your existing V106 command-line invocation. Check executable versions with Pearl-Ada.exe --version and fp8-engine.exe --payload-info. Pearl-Ada.exe --help is the existing CLI documentation. The normal startup admission is mandatory; stop if it fails.

To select the new default, clear any inherited ADA_V106_ARM environment override in your test shell (or set it to top8). To test the frozen V106 control, set ADA_V106_ARM to spread_p8hoist and use the same ordinary invocation. These are the existing arm-selection mechanism, not a network/configuration change.

## Validation boundary

The TOP8 representation is bit-exact in the CPU test; the prior isolated SM89 build passed linked static audit with 939 instructions vs 925, 80 registers, 24,960 B SMEM, 3 CTA, 0 spill, no added matrix/load/barrier counts. This full miner build separately audits the actual linked default TOP8 kernel and unchanged frozen control, confirms the informational selector, verifies the packaged DLL hash and ordinary host/payload ABI, and preserves the original independent full-digest startup gate. No external mining is run by CI. The real GPU admission and any actual hashrate gain require your own GPU test; no throughput claim yet.

No public release or automatic upgrade. SHA256SUMS and COMMIT identify the exact three matching Windows binaries.
