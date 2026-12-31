# Astra V124 · 175 W EB6 hot comparison

develop 7c954a8b, versioned overlay of [056e23d2](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/tree/056e23d2f1827e341e248fba0673bbebddad47cb/astra/v123) on the original ae8fbf14 ABI. [Measurement basis](https://github.com/MonaziteC/Pearl_V4_Miner_for_ADA/blob/5896875/research/SM89-58SM-FP8-Research-1.1.md).

A09/E01/E04 VARIANT and COMBINATION. Closest controls are V46/V57 sparse correction, V120 per-pair VOTE, V122 EB6 lazy tiny. V123 SIGN, SPLIT2, SPLIT4, COMBO measured 7.8606, 7.9868, 7.8360, 7.6821 vs 8.0221 Full (revert 7c954a8b). Leave sign peel and EB6 barrier scheduling unchanged. No new mathematical family.

- lane replaces the per-pair warp vote in pending_pair_5p_bra with a lane branch. A lane below both D thresholds never writes the exceptional masks. Only shared reads and local integer work occur within the branch. Target 8 fewer votes/K32 at risk of divergence and reconvergence costs.
- xor changes replay_pack8_smem_do_lt. The numerically larger unsigned mask contains the highest set bit of the union, including ties. XOR with the existing one-hot removes exactly that bit, saving one BMSK per iteration, 2.633 iterations per regular warp step on average. The one-hot dependency could delay the loop.
- both combines these changes. tail limits lane branching to the last two pairs with XOR throughout. No change to inputs, MMA mix, shift, carry, rounding, fallback, packing or queue. No conversion of exact bitwise corrections to approximate FP32.
- Keep historical controls intact. Require SM89 static audit, 2 CTAs, CTRL_319 tile digests, CPU samples, hit checks and fallback counts, same clocks/power policy. Compare repeated warm Full and wall vs EB6. Reject divergence, resource regression or a win smaller than drift. Preserve existing MODE4/18, V41/42 and F780 historical controls outside this build. Target 9 T from 7.7–7.8 requires 15.4–16.9% more throughput. No speed claim. GPU results pending.
