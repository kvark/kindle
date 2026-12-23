# 2026-12-23 — Four agents on the same never-used cohorts

## Why
`K27` (`E17`'s recipe on `N27`'s frozen encoder) read between its bars, with
the count at `E17`'s level and the loss rate halfway to `N27`
([report](../results/2026-12-23-neon-encoder-as-donor.md)). The next run costs
10 to 14 hours and depends on whether that encoder can hold the gate's level.
The live agents have also never been read on the same cohorts as `E17`.

## Cells (`queue-32-fresh-cohorts.json`, root `/x/Temp/kindle-neon-20261216`)
Evaluation only, about 52 minutes. `K27` and `E17` (seven-checkpoint means),
`N27` and `N24` (single 6.4M checkpoint, shadow EMA), 24 sampled games each
(temperature one, no mix, `--life-loss-reset`) on twelve cohorts from
4000611001 in steps of 1009, in none of the 185 seeds of the stored queues.

## Tests
1. **`N27`'s encoder holds the gate's level** if `K27` passes the usual
   numbers on these cohorts: 161 or more of 288 past 432, median 437 or more,
   each half 73, no game cut below 864.
   - Holds: the next run restarts world, actor and critic on the live run's
     own encoder and keeps that encoder learning.
   - Does not hold: the encoder's objective comes first.
2. **Where the gap lies**, an estimate without a bar: the late-wall loss rate
   of each agent on these cohorts and pooled with its earlier twelve.

## Predictions
`K27` holds 60%. `E17` 161 or more: 75%. `N24` and `N27` both under 161: 90%.

## Limits
One trained agent per row: this sharpens the reading of these agents, not of
their recipes. `K27`'s earlier verdict stays undecided.
