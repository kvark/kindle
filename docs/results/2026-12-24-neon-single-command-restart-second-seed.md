# 2026-12-24 — `R41`: second seed of the single-command live-encoder restart passes every declared test

[Declaration](../experiments/2026-12-24-neon-single-command-restart-second-seed.md).
`queue-38-R41.json` (training) and `queue-39-R41-eval.json` (24 cells, hash
appended to `sources-39.sha256`) in root `/x/Temp/kindle-neon-20261216`; readers
`scratch-scripts/r41.py`, `serve_delay_pooled.py` and `encoder35.sh`, outputs
`analysis/r41.txt`, `analysis/serve41.txt` and `analysis/encoder41.txt`. 6.4M
actions in 14.9 hours (119.4 actions/s) on seed 41011, 399,955 updates, one
restart at 1.2M actions, every learner report finite, no GPU fault record.

Same command as [`R37`](2026-12-24-neon-single-command-restart.md) on a second
never-used seed: no donor, no freeze, no averaging of checkpoints; at 1.2M
actions the driver replaced the agent by a fresh one on its own image encoder
and went on with the same games. Read from the single 6.4M checkpoint's shadow
EMA in sampled play (`T=1.0`, no uniform mix).

## Declared readings

| | Bar | Set A | Set B | Both | `R37 + R41` |
|---|---|---|---|---|---|
| Games past 432 | 161 of 288 | **182 (63.2%)** | **170 (59.0%)** | **352 of 576 (61.1%)** | **687 of 1,152 (59.6%)** |
| Median | 437 | **477.5** | **447.0** | **460.5** | **455.0** |
| Halves | 73 each | **88, 94** | **85, 85** | 182, 170 | 335, 352 |
| Games cut below 864 | 0 | **0** | **0** | **0** | **0** |
| Lives waiting over 100 actions to serve | 1% | **0 of 1,933** | **0 of 1,948** | 0 of 3,881 | |
| Effective encoder dimensions, 1.2M to 6.4M | at least half | **178 to 167** | | | |

1. **Gate, on set A: every number passes.**
2. **Doubt test: passes**, 352 of 576 against 322 (+30 games). Set B alone also
   passes every gate bar (170 of 288, median 447.0, halves 85 and 85, no cut
   game, longest serve wait 13 actions). The two sets differ by 4.2 points (1.0
   standard error), and the 24 cohorts match binomial noise (chi-square per
   degree of freedom 0.99).
3. **The command's level: holds**, 687 of 1,152 (59.6%) against 644 (+43 games).

The encoder kept 94% of its effective dimensions from the restart to the end
(178 to 167; variance-weighted share following the ball cell rose from 0.289 to
0.444).

## Against the other agents

Over 576 sampled games each: **`R41` 61.1%**, `E17` 58.7%, `R37` 58.2%, `K27`
57.1%, `R35` 56.9%, `N27` 50.7%, `N24` 50.0% (`E15` and `E17` pooled on their
288-game gate sets: 355 of 576, 61.6%, median 459).

- The two single-command restart seeds together pass the wall in **687 of 1,152
  games (59.6%, median 455.0)** against 50.3% (580 of 1,152) for the two live
  runs without a restart (`N27`, `N24`): **+9.3 points, 4.5 standard errors**.
  With `R35` included, all three restarted live-encoder runs pass in 1,015 of
  1,728 games (58.7%).
- `R37 + R41` is level with `E17`, the met recipe with a frozen donor encoder
  and seven averaged checkpoints (+1.0 points, standard error 2.5).

In training, `R41` passed the wall in 42% to 58% of games from 4.0M actions on
(58% and mean 535 over 6.0M to 6.4M) and lost 1.76 to 2.09 lives per 1,000
actions late in the wall.

## Status

**The gate's numbers are met on a second never-used seed, and the command holds
the gate's level across 1,152 games. The live-encoder goal is still not recorded
as reached:** whether a run that replaces its agent once at 1.2M actions fits
`NEON-PLAN.md`'s "single run from random initialization, unfrozen, no donor"
remains the user's call.

## Limits and next

Two seeds of one command (`R37` and `R41`), matching the two-seed standard of
`E15` and `E17`. As declared, **no third seed follows from any reading.** Next
step waits on the user's ruling on the restart.
