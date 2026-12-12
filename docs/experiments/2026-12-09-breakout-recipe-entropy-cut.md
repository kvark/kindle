# Does the recipe with the entropy cut play at the gate's level at temperature one? `N90`, a twin of `Q90` on seed 9029

Declared 12:33 UTC December 9, before the queue was built and before
launch. The assistant's design; the user was not asked.

## Why

The recipe's averaged agents read at the gate's level in their own
play (temperature .1, no uniform mix) and greedily on three seeds, and
not at temperature one: without the mix they pass the first wall in
43% to 50% of games with medians of 431 to 432.5
([reading](../results/2026-12-08-breakout-averaged-means-actor-distribution.md)).
Which play the gate asks for is the user's to say; until then the gate
is not met, and the distance that is left is the width of the actor's
own distribution on the narrow paddle.

Two screens on the checkpoints of an older recipe say the width can be
trained away without the loss it showed on single checkpoints. A run
trained with a tenth of the entropy coefficient from 2.4M (`N60`)
plays at temperature one as it plays greedily
([single checkpoints](../results/2026-12-09-breakout-entropy-cut-actor-distribution.md)),
and the mean of its three late checkpoints passes the wall in 53% of
216 games at temperature one where the plain run's mean has 35% at
temperature one and 46% greedily
([means](../results/2026-12-09-breakout-entropy-cut-averaged-agents.md)).
That screen's declaration makes this run the next one.

## Run

`N90`: [`Q90`](../results/2026-12-08-breakout-averaged-recipe-new-seed.md)'s
training command (the recipe on seed 9029: `D60`'s encoder transplanted
and frozen, byte replay, learning rates cut to a quarter and the
acting schedule at temperature .1 without the mix from update 150,000,
5.2M actions, a checkpoint every 200,000) with
`--actor-entropy-drop-update 150000 --actor-entropy-drop-factor 0.1`
appended and nothing else changed. Root
`/x/Temp/kindle-breakout-acting-20261207`, `make_entropy_queue71.py`
(the builder asserts that these options and the run directory are the
only differences), `queue-71.json` (one job, time limit 86,400 s),
guards `guards-71`, `run_gpu_queue_longboot.py`. About 10 hours.

The agent is the recipe's: the plain mean of the seven checkpoints
from 4.0M through 5.2M (`averaged/N90-mean-4000k-5200k-7`).

Cells after training (`make_entropy_cells72.py`, written before the
mean exists; `queue-72.json`, 54 cells of 24 games, about 1.8 hours),
on `Q90`'s twelve cohorts (4000577215, 4000693147, 4000302585,
4000434294, 4000618033, 4000915965, 4000120205, 4000164493,
4000268545, 4000130357, 4000466920, 4000250290):

- the mean at temperature one without the mix
  (`--action-temperature 1 --action-unimix 0`), in own play and
  greedily, on all twelve (36 cells);
- `Q90`'s mean at temperature one without the mix on the last six (6
  cells; it has the first six), so that the two means are paired on
  twelve;
- the mean at temperature one with the 1% mix on the first six (6
  cells; `Q90`'s mean has 48 of 144 there);
- `N90` at 5.2M at temperature one without the mix on the first six (6
  cells).

## Twin check

The training games that end by 2.4M should be `Q90`'s game for game.
If they are not, that is reported, the run continues, and the two runs
are then paired by seed and cohorts only.

## Stop rule

If a 400,000-action stretch from 2.8M on is below 380 per training
game (`Q90`'s lowest: 467.3), the queue is stopped at the next
checkpoint and the run is reported as: the entropy cut costs the
learner under the acting schedule.

## Test 1: does learning hold in the agent's own play?

Return per training game over 4.4M to 5.2M against `Q90`'s 507.3 (233
games, standard error 10.5; the difference of two such runs has a
standard error near 15). Holds at 477 or more; costs below.

## Test 2, the main one: the level at temperature one without the mix

The mean's 288 games on the twelve cohorts. **At the level** if all
four hold, the conditions the recipe's agents met in own play:

1. median 437 or more;
2. 161 or more of 288 games past 432;
3. more than half past 432 in each half of the cohorts (73 or more of
   144 in the first six and in the last six);
4. no game cut below 864 and no life waiting more than 100 actions at
   the serve.

Otherwise not at the level.

## Test 3: the lift over the twin

Games past 432 of 288 at temperature one without the mix, `N90`'s mean
minus `Q90`'s (standard error about 12). Lifts at +24 or more; lowers
at −24 or less; otherwise not separated.

## Test 4: does own play hold?

The mean's own play on the twelve cohorts against `Q90`'s 187 of 288
and median of 483.5: holds at 161 or more of 288 with a median of 437
or more. Greedy play is reported beside it (`Q90`'s mean 176 of 288,
median 453).

## What follows

| Outcome | What follows |
|---|---|
| Test 2 at the level and test 4 holds | The entropy cut is a candidate for the recipe. The whole procedure is repeated on a seed never used, under its own declaration, before anything is said about the gate at temperature one. |
| Test 3 lifts, test 2 not at the level | Reported as a partial gain. No run follows from this declaration. |
| Test 3 not separated or lowers | The entropy cut is closed as a way to the gate's level at temperature one. The recipe is unchanged. |
| Test 4 fails | The cut is not added to the recipe whatever tests 2 and 3 read. |

In every case which play the gate asks for stays the user's to say.

## Observations, not tests

- Play with the 1% mix (the earlier protocol's sampled play; the
  gate's own planner under that mix passes the wall in 19 of 40 games
  with a median of 426).
- The 5.2M checkpoint against the mean at temperature one: what
  averaging adds to a sharp policy on this recipe.
- Return rates by paddle width and speed in every play; serve waits;
  lives left at 400.
- From the training log: policy entropy, the critic's value, latent
  loss and KL against `Q90`'s after 2.4M.

## Predictions

Stop rule triggers: one in twenty. Test 1 holds: eight in ten. Test 2
at the level: one in three. Test 3 lifts: one in two. Test 4 holds:
seven in ten.

## Limits

- One run. Seed 9029 has been used once, by `Q90`; the entropy cut was
  found on seed 6007 and the cohorts are those of `Q90`'s reading. "At
  the level" here is a development reading, not a gate reading.
- The two screens behind the run are from a recipe without the donor
  encoder and the acting schedule. Under the schedule the agent's own
  actions after 2.4M are near-greedy whatever the actor's width, so
  what the cut does to the learner there has not been seen.
- The training return is the agent's own play and says nothing about
  play at temperature one.

## Amendment, 16:59 UTC December 9: the first launch was stopped by another project's use of the card; relaunch unchanged

The first launch (`queue-71.json`, guards `guards-71`, 12:34 UTC) ended
at 16:55:50 UTC at action 2,251,456, before the entropy cut takes
effect (update 150,000, action 2.4M). The runner's memory-headroom
check stopped it: another project's model server started on the card
at 16:54:24 UTC and took about 11.5 GiB, which left the trainer (7.0
GiB) 1,919 MiB of headroom against its declared 2,048. No kernel fault
record; not a device fault. Nothing of the experiment was read.

What the stopped run shows: its 1,273 training games through action
2,250,832 are `Q90`'s game for game, and its eleven checkpoints
(200,000 to 2.2M) equal `Q90`'s tensor for tensor. Its directory, its
games and the check are kept under `stopped-N90-20261209-1655/` in the
root.

The run is relaunched unchanged when the card has room: the same job
(`make_relaunch_queue71b.py` copies it from `queue-71.json` and reads
the host block again), `queue-71b.json`, guards `guards-71b`. Tests,
bars, cells and predictions are as declared. The headroom stays at
2,048 MiB; if the other project keeps its server up, the launch waits
for it or for an arrangement with its session, and the arrangement is
reported.

## Amendment, 17:03 UTC December 9: relaunched beside the other project's server

The other project's session restarted its server with more of the
model on the CPU and reported a fixed footprint of 6.46 GiB plus 0.5 to
2 GiB for its game, at most about 8.5 GiB, which leaves the trainer's
7.0 GiB and its 2,048 MiB headroom with room to spare; it will ask
before taking more. On that arrangement the run was relaunched at
17:03 UTC, unchanged (`queue-71b.json`, guards `guards-71b`, unit
`kindle-breakout-n90b-20261209`; the job equals the first launch's).
The card is shared for the run and its cells, so the pace may be below
the 141 actions per second of a free card; the result does not depend
on the pace. The milestone checks (`scratch-scripts/wait_step71b.sh`)
also report the lowest memory headroom seen.
