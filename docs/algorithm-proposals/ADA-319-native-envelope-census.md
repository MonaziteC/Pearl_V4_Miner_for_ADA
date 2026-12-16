# 319 native FP8 envelope census

CONTROL_ONLY / no CUDA change, no new arithmetic path. Base: ece94aa2cc7cb4be45d1c7f06b29d5fbe3c1b330. Use the same already-authenticated random K2 tile (one draw per 32 eligible pairs), existing full B200 reference and all original authentication/comparison. No raw data, keys, logs or tile IDs are printed.

For each 16×8 strip, masked Y is X/8 when X is divisible by 8 and zero otherwise. Count the sufficient condition max-A16 abs Y times max-B8 abs Y ≤ 524,288. Separately count the two K16 maxima sum and Cauchy integer envelopes for the **same K32** dot, and their union; no split device dot is implied. Count same-window 16×32 warps only when all four strips pass. Direct-raw counts require the same condition **and** no nonzero tiny anywhere in either operand for that strip; zero including negative zero is allowed. The direct histogram uses the primary, not the union, bound. Direct/raw is only mathematical input eligibility; it does not mean no extra device reads. No CTA coverage inferred from a sample of one warp.

Coverage is not an SM89 equivalence result or speed measurement. The old 21.3% optimistic strip floor is not a production-runtime break-even; quantify mixed warp, loading and SM issue costs before writing a device route. Existing 319 DLL, engine, verification, ABI and NEXT unchanged.
