# 2026-12-24 — `R41`: `R37`'s command on a second seed

## Why
`R37` meets the gate's numbers on its declared set (182 of 288, median 462.5)
and its doubt test (335 of 576), but its second set alone reads 153
([report](../results/2026-12-24-neon-single-command-restart.md)). The gate of
December 13 was recorded on two seeds of one command. This is the second seed.

## Run (`queue-38-R41.json`, root `/x/Temp/kindle-neon-20261216`)
`queue-36-R37.json`'s command with never-used seed 41011 and nothing else
changed: driver `atari_vector_neon7.py`, native build `65052a66`,
`--restart-actions 1200000`, 6.4M actions. About 15.5 hours.

## Reading
The single 6.4M checkpoint's shadow EMA in sampled play on 24 cohorts no agent
has used: set A, 4001111001 in steps of 1009, and set B, 4001211001 in steps of
1009, twelve each. The tests are `R37`'s, unchanged:

1. **Gate**, on set A: 161 of 288 past 432, median 437, each half 73 of 144, no
   game cut below 864, at most 1% of lives waiting over 100 actions for the
   serve, effective encoder dimensions at 6.4M at least half of those at 1.2M.
2. **Doubt:** under 322 of 576 on both sets, a pass on set A is reported as not
   met.
3. **The command's level** is `R37` and `R41` pooled over 1,152 games. At 644
   or more (55.9%, the gate's rate) the command holds the level, whatever set A
   reads here.

## Predictions
Gate and doubt test both pass 55%. Pooled level holds 70%.

## Limits
Two seeds of one command. No third seed follows from any reading. The user's
answer on whether one restart fits the goal is still open, and no reading here
answers it.
