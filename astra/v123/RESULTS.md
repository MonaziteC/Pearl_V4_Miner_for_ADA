94fac0da: control 549 hot / 15.42 KiB. All-pair sign and combo hit 562 / 564 instructions and 16.30 / 16.34 KiB. Rejected. Split2 and Split4 were 550 instructions at 15.44 KiB. Retest sign on final j=3 only with speculative any-negative selection and exact multi-bit correction before replay. The identity n = mask & (sa ^ sb) makes n & -mask the original signed low bit. No new arithmetic, no GPU measurement yet.

[SM89 audit aacd2c01](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/actions/runs/51898025981). All five production paths have 127 registers, 2 resident CTAs, no spills.

| Arm | Hot | INT | After barrier | Loop KiB |
|---|---:|---:|---:|---:|
| CTRL_V122_EB6 |549|422|59|15.42|
| A123_SIGN |546|419|58|15.75|
| A123_SPLIT2 |550|423|68|15.44|
| A123_SPLIT4 |550|423|63|15.44|
| A123_COMBO |549|422|63|15.80|

The 525 instruction planning budget was missed. Neither a win nor 8.2 TMAC/s is established. 1,000,000 host-only mask/sign/shift arithmetic cases passed. GPU oracle and full-power measurements pending.

The workflow uses ae8fbf14 as immutable dependency and overlays only astra/v123 kernels and audit script in CI. Run fp8-engine.exe --v122-bench 0 for the entire comparison. Loader revision 122 is intentional. ADA_ASTRA_ARM = control (default), sign, split2, split4, combo.
