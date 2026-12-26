# 2026-12-23 — `R35`: restart world, actor and critic on the run's own live encoder

## Why
Pooled over 24 cohorts, `N27` and `N24` pass the first wall in 50.3% of games,
and `K27`, a fresh agent on `N27`'s frozen encoder, in 57.1% (`E17` 58.7%)
([report](../results/2026-12-23-neon-fresh-cohort-comparison.md)). The live
agents' world and actor grew up on an encoder that was itself just starting.
If that early history is what costs the level, a fresh start on the partly
trained encoder recovers it with the encoder still learning.

This departs from the previous declaration, whose rule sent a miss by `K27`
to the encoder's objective; the reason is in the report.

## Run (`queue-33-R35.json`, root `/x/Temp/kindle-neon-20261216`)
`N27`'s training command (live encoder, EMA target .002, VICReg .2/.01, shadow
EMA 2e-5, cuts at update 150,000, own-play acting from there), driver
`atari_vector_neon6.py`, native build `65052a66`, with:

- world, actor and critic from random initialization, the encoder from
  **`N27`'s own 1.2M checkpoint, never frozen** (`D60`'s donor also had 1.2M
  actions of training);
- 5.2M actions, so 6.4M with the encoder's first phase, `N27`'s total;
- never-used seed 35027.

About 11.5 hours. After launch the initial encoder is compared with `N27`'s
1.2M tensors; a mismatch stops the run.

## Reading
The single 5.2M checkpoint's shadow EMA, sampled play, 24 cohorts of 24 games:
the twelve of `queue-32` (shared with `N27`, `N24`, `K27`, `E17`) and twelve
never used (4000711001 in steps of 1009). Reference: 290 of 576, the live
agents' pooled rate.

1. **The restart works** at **322 or more of 576** past 432 (the gate's 161 of
   288, twice), 2.7 binomial standard errors over the reference.
2. **No effect** at 302 or fewer.
3. Between: undecided.

What follows, each under its own declaration:
- Works: the restart goes into a single command, from random initialization
  on a new seed, read at the gate on never-used cohorts.
- No effect: standing still is what `K27` gained from, and a permanently live
  encoder costs the level; that goes to the user, as `NEON-PLAN.md`'s gate
  excludes a freeze.

## Predictions
Works 30%, no effect 40%, undecided 30%.

## Limits
One seed. Two processes joined at 1.2M actions, so not a gate run whatever it
reads. Whether a restart within one run fits "from random init, unfrozen, no
donor" is the user's to say. `N27`'s 1.2M encoder has not been tried frozen.
