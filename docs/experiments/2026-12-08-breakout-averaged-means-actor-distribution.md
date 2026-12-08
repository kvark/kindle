# The averaged agents sampled from the actor at temperature one without the uniform mix

Declared 11:45 UTC December 8, before any of its cells. Evaluation
only; the assistant's design, the user was not asked. To be launched by
hand after [`Q90`](2026-12-08-breakout-averaged-recipe-new-seed.md)'s
evaluation queue (`queue-67.json`) has ended; nothing in `Q90` is
changed by this declaration.

## Why

The recipe's averaged agents read at the gate's level in own play
(temperature .1, no uniform mix) and in greedy play, and
[not in the earlier protocol's sampled play](../results/2026-12-08-breakout-averaged-means-sampled-play.md)
(temperature one with the 1% uniform mix: medians 427 and 420, 53 and
32 of 144 games past the first wall). That play differs from own play
in two things at once.
[The planner note](../results/2026-12-08-breakout-planner-uniform-mix.md)
shows the first is not the agents' shortfall: the mix costs the gate's
own planner .010 on each paddle and puts it below the gate's wording.
The second, the actor's own distribution at temperature one, has not
been read on the averaged agents by itself. On single checkpoints
([December 7](../results/2026-12-07-breakout-play-without-uniform-mix.md))
temperature one without the mix passed the wall in 116 of 288 games
against 84 with the mix and 142 at temperature .1.

## Cells

Each recipe-length mean on the first six cohorts of its reading, 24
games per cell, `--life-loss-reset --action-temperature 1
--action-unimix 0`, prefix `mean4052-t1u0`:

- `T80`'s mean (seed 8017) and `T50`'s mean (held-out seed 5011) on
  cohorts 4000271828 to 4000223607;
- `Q90`'s mean (seed 9029) on cohorts 4000577215 to 4000915965, if
  `Q90` has produced it. If `Q90` was stopped by a stop rule or has no
  mean, the screen runs on the two existing means.

Root `/x/Temp/kindle-breakout-acting-20261207`, `make_nomix_queue68.py`
(templates: the sampled-play cells of `queue-66s.json` and
`queue-67.json`; the builder asserts only the mix value, the output
paths and the job names differ), `queue-68.json` (12 or 18 cells, about
2.2 minutes each), guards `guards-68`, the plain host guard, runner
copy `atari_vector_c.py`.

## Test

For each mean, 144 games: **at the gate's level in the actor's own
distribution** if the median is 437 or more and 84 or more games pass
432 (the share's 95% lower bound above one half), no game is cut below
864 and at most 1% of lives wait more than 100 actions at the serve.
Otherwise not.

A pass is not a claim that the gate is met. It would say that the
reservation on own play is the 1% uniform mix alone, which the gate's
planner does not survive either. A fail says the actor's width at
temperature one is itself short of the gate's level, and that the
level is reached only under the acting schedule's temperature. Which
play the gate asks for stays the user's to say.

## Observations, not tests

- The three plays of the same weights on the same cohorts, games past
  432 of 144 and balls returned by paddle width: with the mix at
  temperature one, without it at temperature one, own play. The mix's
  part is the first difference, the temperature's the second.
- The planner's cost of the mix (.010 wide, .011 narrow, 20 points of
  games) beside the agents'.

## Predictions

Each mean at the gate's level in this play: one in four (expected 70 to
80 games of 144 and a median of 430 to 440). The mix's part between
.004 and .010 on the wide paddle.

## Limits

- Six cohorts per mean, one mean per run, evaluation only.
- The cohorts are those of each mean's earlier cells, so the three
  plays are compared on the same games' seeds, not on fresh ones.
