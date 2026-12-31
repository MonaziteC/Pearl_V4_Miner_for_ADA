# Astra V124 SM89

Extract the complete Pearl-Ada-Astra124-Windows artifact. Close competing GPU jobs. Run Hot124.cmd with the target card as CUDA device 0 at the usual 175 W setting. The test uses offline inputs only. Send Hot124.log including both oracle checks and the final PASS. Allow about seven minutes. HOT124 reports Full (packA + scan), wall, average sampled MHz and W, and regular fallback count. The fixed order is control, lane, xor, both, tail and reverse. Compare the two windows per arm and check control drift. Use a separate same-job live comparison for mining performance.

The launcher ABI remains V122. ADA_ASTRA_ARM defaults to control (EB6). Candidate values are lane, xor, both and tail. No production default change. CPU mask removal comparison passed 1,000,000 cases (seed 124, exhaustive byte pairs plus random 32-bit pairs). Device results pending.
