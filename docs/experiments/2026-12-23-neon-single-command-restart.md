# 2026-12-23 — `R37`: the restart inside one run, from random initialization

## Why
`R35`, a fresh agent on `N27`'s own 1.2M encoder with that encoder still
learning, passes the first wall in 328 of 576 games against the live agents'
50.3% ([report](../results/2026-12-23-neon-restart-on-live-encoder.md)). It
joined two runs by hand. This run does both phases in one command on a new
seed, so it repeats the effect and can be read at the gate.

## Change
`atari_vector.py --restart-actions N`: after N actions the driver saves a
checkpoint, drops the agent, and continues **the same games** with a fresh one
(new world, actor, critic, optimizer, empty replay, step 0) on that
checkpoint's image encoder. It is `--encoder-transplant` with the run's own
checkpoint. The native build stays `65052a66`. The audit checks the restart.

Differences from `R35`: the games continue where they are, and the fresh agent
has the run's seed, so its initial weights equal those the run began with.

## Run (`queue-36-R37.json`, root `/x/Temp/kindle-neon-20261216`)
`N27`'s command, driver `atari_vector_neon7.py`, with `--restart-actions
1200000`, 6.4M actions in total, never-used seed 37003. No donor, no freeze.
The schedule counts the fresh agent's updates, so its cuts fall at 3.6M actions
of the run. About 15 hours.

Smoked on December 23 (`queue-35`, `analysis/smoke35.txt`): the refactored
transplant repeats `R35`'s first 4,096 actions in every field but the clock
readings; after a restart the encoder's 12 tensors equal the saved checkpoint's
and all other tensors (184 world, 66 behavior, the slow critic, both shadow
copies) equal the run's initial ones; updates resume at step 1; GPU memory is
released.

## Reading
The single 6.4M checkpoint's shadow EMA in sampled play (temperature one, no
mix) on 24 cohorts no agent has used: set A, 4000811001 in steps of 1009, and
set B, 4000911001 in steps of 1009, twelve each.

1. **Gate**, on set A: 161 or more of 288 past 432, median 437 or more, each
   half 73 of 144 or more, no game cut below 864, at most 1% of lives
   waiting over 100 actions for the serve (`serve_delay_pooled.py`), and an
   encoder that has not collapsed (effective dimensions of its single-frame
   output at 6.4M, `encoder_variance_spectrum.py`, at least half of those at
   1.2M).
2. **Doubt:** if set A passes but A and B together have fewer than 322 of 576,
   the pass is in doubt and is reported as not met.
3. **The restart repeats** at 322 or more of 576, whatever set A reads; at 302
   or fewer it does not; between is undecided.

If set A misses and the pooled count is 322 or more, the level is `R35`'s and
288 games cannot settle it; the next step is a better agent, not another draw
of cohorts.

## Predictions
Gate met 40%. Restart repeats 55%, undecided 25%, does not 20%. At `R35`'s 56.9%
the count bar alone passes about two times in three.

## Limits
One seed. **Whether a run that restarts its agent once counts as "a single run
from random initialization, unfrozen, no donor transplant" is the user's to
say; the question was put on December 23 and is open.** Until it is answered, a
pass is reported as a pass of the numbers, not as the goal reached.
