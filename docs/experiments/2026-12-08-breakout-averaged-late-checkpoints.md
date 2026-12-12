# Does the mean of `T80`'s late checkpoints play better than they do? An evaluation-only screen

Declared 05:31 UTC December 8, before launch. The assistant's design;
the user was not asked. Evaluation only; a new experiment, not a
consequence of [`T80`](../results/2026-12-08-breakout-recipe-fresh-seed-long.md)'s
declaration, whose gate reading was below the gate's level.

## Why

- `T80`, the recipe on a fresh seed, passes the first wall in 48% of
  its games in own and in greedy play, where the gate asks for most.
  Its four late checkpoints differ by more than their games alone
  would give (own play 66, 70, 58 and 80 of 144; a chi-square of 7.0
  on 3 degrees of freedom), which is what weights that still move
  around a level would look like.
- Before the rate cut the plain mean of several checkpoints played
  better than any of them
  ([November 22](../results/2026-11-22-breakout-averaged-checkpoints.md));
  after the cut, on seed 22003, the mean of five checkpoints 100,000
  actions apart added nothing
  ([`D22`](../results/2026-11-23-breakout-learning-rate-drop.md)). That
  was one seed, at 3.6M, without the acting schedule, read on 96 games.
- `T80` kept a checkpoint every 200,000 actions, so the question can be
  asked again at no training cost.

The question: is the weights' remaining movement after the rate cut
costing play on this run?

## Run

`M80`: the plain mean of the float tensors of `T80`'s seven checkpoints
from 5.6M to 6.8M (`average_checkpoints.py` from the collapse root,
unchanged; metadata from the 6.8M checkpoint, so the restored agent is
past its acting schedule's update), written to
`averaged/T80-mean-5600k-6800k-7` under root
`/x/Temp/kindle-breakout-acting-20261207`. Cells: own play and greedy
on the six cohorts of `T80`'s gate reading (4000313131, 4000777001,
4000022003, 4000818181, 4000929293, 4000131415), 288 games.
`make_mean_queue64.py`, `queue-64.json`, 12 jobs, guards `guards-64`,
the plain host guard, runner copy `atari_vector_c.py`; the commands are
`T80`'s 6.8M cells with the restored checkpoint and the output names
changed. About 20 minutes on the card.

## Test 1: does the mean play better than its parents?

Games past 432 of the 288 (own and greedy play pooled, which `T80`'s
cells do not distinguish). The parents on the same cohorts: 550 of
1,152 (47.7%); by checkpoint 140, 139, 119 and 152 of 288.

| Band | Games past 432 of 288 | Reading |
|---|---|---|
| Better | 161 or more (56%) | The mean plays above every parent: the weights' movement after the cut costs play. Declared next, separately: the mean on cohorts not used here, the same for `T50`, and a training-side version (a further rate cut). |
| Not separated | 115 to 160 | No gain shown. Averaging and a further rate cut are not pursued for this recipe. |
| Worse | below 115 | The mean is not a sound agent. |

## Test 2: is the mean a sound agent?

No game cut at the action cap in any cell, and at most 1% of lives
waiting more than 100 actions at the serve in each mode.

## Observations, not tests

Own and greedy play separately; medians and means; return rates by
paddle width; the lives left on reaching 400 (parents 2.77 and 2.80).

## Predictions

Better: three in twenty. Not separated: three in four. Worse: one in
ten.

## Limits

- One mean of one run on one seed, on the cohorts of that run's own
  reading; evaluation only. A "better" reading is a development reading
  and no gate reading.
- The bands are set from the parents' pooled share with room for the
  spread between checkpoints; a mean inside the parents' range says
  nothing either way.
