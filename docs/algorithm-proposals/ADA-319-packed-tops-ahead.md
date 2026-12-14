# 319 PackedTopsAhead

VARIANT; historical comparison: 319 NR+TN, 832, S1 C2 and C3, as recorded in the
registry. This does not change projected arithmetic or remove a tensor dot.
Gate hypothesis: move next strip's paired B-tag loads and BF16 anchor HMMA
into the end of the preceding strip without carrying the four raw anchor words.

In some 319 paths the separately formed FP32 anchor is used only for its
exponent. The packed upper bytes supply the identical exponent; same-binade
mantissa tie does not affect d. Current pair 0 → generate two packed words
for the next strip (only j<3) → current pair 2 → publish next. Never across K32.
Keep H4 j0/q2, exact S1, all admitted digests/samples and ABI1/algorithm83.

Compiles only with ADA_A1_PACKED_TOPS_AHEAD in the candidate fallback object.
Frozen independently-built 319 and Arm63 are controls. Window timing or
performance cannot be inferred from static reordering; no offline mining.
