# 2026-12-24 — `R37`: one command from random initialization meets the gate's numbers with a live encoder

[Declaration](../experiments/2026-12-23-neon-single-command-restart.md).
`queue-36-R37.json` (training) and `queue-37-R37-eval.json` (24 cells) in root
`/x/Temp/kindle-neon-20261216`; readers `scratch-scripts/r37.py`,
`serve_delay_pooled.py` and `encoder35.sh`, outputs `analysis/r37.txt`,
`serve37.txt` and `encoder37.txt`. 6.4M actions in 15.2 hours on seed 37003,
399,954 updates, every learner report finite, no GPU fault record.

No donor, no freeze, no averaging of checkpoints. At 1.2M actions the driver
replaced the agent by a fresh one on its own image encoder and went on with the
same games. Read from the single 6.4M checkpoint's shadow EMA in sampled play.

## Declared readings

| | Bar | Set A | Set B | Both |
|---|---|---|---|---|
| Games past 432 | 161 of 288 | **182 (63.2%)** | 153 (53.1%) | 335 of 576 (58.2%) |
| Median | 437 | **462.5** | 436.5 | 454 |
| Halves | 73 each | **95, 87** | 82, 71 | |
| Games cut below 864 | 0 | **0** | 0 | 0 |
| Lives waiting over 100 actions to serve | 1% | **0 of 1,951** | 0 of 1,923 | |
| Effective encoder dimensions, 1.2M to 6.4M | at least half | **148 to 195** | | |

1. **Gate, on set A: every number passes.**
2. **Doubt test: passes**, 335 of 576 against 322.
3. **The restart repeats:** 335 against 322; `R35` read 328.

**Set B alone would miss the gate**, by eight games, half a point of median and
two games in one half. The sets differ by 10.1 points, 2.5 standard errors. The
24 cohorts spread somewhat more than game noise (chi-square per degree of
freedom 1.41, about one chance in ten). Set A is the declared gate set and set B
entered through the pooled test, so the reading stands; the level to expect is
the pooled one.

## Against the other agents
Over 576 games each: `E17` 58.7%, **`R37` 58.2%**, `K27` 57.1%, `R35` 56.9%,
`N27` 50.7%, `N24` 50.0%.

- The two restarted runs together pass the wall in 663 of 1,152 games, 57.6%,
  against 50.3% for the two live runs without a restart: 7.2 points, 3.5
  standard errors.
- They are level with `E17`, the met recipe with a frozen donor encoder and
  seven averaged checkpoints (−1.1 points, standard error 2.5).

In training, `R37` passed the wall in 39% to 52% of games from 4.0M actions on
and lost 1.75 to 2.09 lives per 1,000 actions late in the wall. `N27` over the
same total actions: 28% to 40% and 2.28 to 2.50.

## Status
**The gate's numbers are met. The goal is not recorded as reached:** whether a
run that replaces its agent once is "a single run from random initialization,
unfrozen, no donor transplant" is the user's to say, and the question has been
open since December 23.

## Limits
One seed of the single command; `R35` is a second instance of the restart, not
of the command. Twelve cohorts cannot settle a level this close to the bar: at a
true 57.6%, 288 games reach 161 about three times in four.

## Next
[`R41`](../experiments/2026-12-24-neon-single-command-restart-second-seed.md),
the same command on a second seed, as `E17` followed `E15`.
