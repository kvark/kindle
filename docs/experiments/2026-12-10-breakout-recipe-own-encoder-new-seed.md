# Does the whole procedure reach the gate's level without the donor encoder? `G13` and `H13`: a seed never used grows its own encoder

Declared 07:30 UTC December 10, before the queue was built and before
launch. The assistant's design; the user was not asked.

## Why

Three seeds read at the gate's level in own play and greedily (8017,
5011, 9029; 62% to 65% of 288 own-play games past the first wall,
medians 461.5 to 483.5). All three start on one encoder: the one `D60`
grew on development seed 6007 in its first 1.2M actions, chosen because
it was the best of the encoders grown. How much the encoder matters is
on record: the plain recipe's seeds trained at 364, 382 and 411 per
game on their own encoders, and seed 5011 restarted on its own mature
encoder at 399 where it trained at 425 on `D60`'s. The reservation was
written into [`Q90`'s declaration](2026-12-08-breakout-averaged-recipe-new-seed.md):
"the procedure from an encoder grown on the run's own seed has not been
run with the schedule and the mean."

It is the one reservation about the gate-level readings that does not
turn on which play the gate asks for, and it can be tested without the
user: run the whole procedure from nothing on a seed never used, with
no encoder carried in and no choice among encoders.

## The procedure, fixed here

1. **Grow** (`G13`): the plain recipe's first 1.2M actions on seed
   13007, which has not been used in this project.
   [`B60`](../results/2026-11-26-breakout-byte-replay-100k.md)'s
   training command with `--seed 13007 --steps 1200000` and nothing
   else changed (life-terminal training, 12m, 96x96, train ratio 16,
   byte replay; its encoder freeze at update 75,000 and its rate cut at
   150,000 fall at or after the last update and do nothing). Its 1.2M
   checkpoint holds the encoder as `D60`'s run froze its own.
2. **Train** (`H13`): [`Q90`](../results/2026-12-08-breakout-averaged-recipe-new-seed.md)'s
   training command with `--seed 13007` and `--encoder-transplant`
   pointing at `G13`'s 1.2M checkpoint instead of `D60`'s; nothing else
   changed (encoder frozen from the first update, byte replay, learning
   rates cut to a quarter and the acting schedule at temperature .1
   without the mix from update 150,000, 5.2M actions, a checkpoint
   every 200,000).
3. **Average**: the plain mean of the seven checkpoints from 4.0M
   through 5.2M (`average_checkpoints.py`, unchanged), written to
   `averaged/H13-mean-4000k-5200k-7`.
4. **Read** (`make_scratch_cells74.py`, written before the mean exists;
   `queue-74.json`, 36 cells of 24 games): the mean in own play and
   greedily on twelve cohorts never used (4000538516, 4000556776,
   4000608276, 4000640312, 4000655743, 4000685565, the first six, and
   4000728010, 4000768114, 4000781024, 4000818535, 4000842614,
   4000854400); the mean at temperature one without the mix on the
   first six; `H13` at 5.2M in own play on the first six.

`H13` follows `G13` whatever level `G13` trains at: nothing is chosen.
Root `/x/Temp/kindle-breakout-acting-20261207`,
`make_scratch_queue73.py` (it asserts that `G13`'s command is `B60`'s
and `H13`'s is `Q90`'s apart from the seed, the length, the paths and
the donor), `queue-73.json` (two jobs, time limits 21,600 s and 86,400
s), guards `guards-73`, `run_gpu_queue_longboot.py`, runner copy
`atari_vector_c.py`. About 2.4 hours, then about 10.3. Not a twin of
anything.

## Stop rules

- `G13`: none on its level. If the job fails, the queue stops and the
  failure is reported.
- `H13`: if the return per training game over 0.8M to 1.2M is below
  150, or over a 400,000-action stretch from 2.8M on below 300, the
  queue is stopped at the next checkpoint and the run is reported as
  not at the level, with what was measured. The bars are below `Q90`'s
  (250 and 380) so that a run on a weaker encoder is read to its end.

## Test 1: the level in the agent's own play during training

`H13`'s return per training game over 4.4M to 5.2M against the donor
recipe's 507.3, 513.5 and 521.0 (`Q90`, `T80`, `T50`): at the donor
recipe's level at 477 or more (the bar `N90` was held to), below it
otherwise.

## Test 2, the main one: the reading against the gate

The mean on its twelve cohorts reads **at the gate's level** only if
all four hold, the conditions of `Q90`'s reading:

1. Own play, 288 games: median 437 or more, and 161 or more games past
   432.
2. Own play and greedy pooled, 576 games: median 437 or more, and 312
   or more games past 432.
3. Each half of the cohorts: 73 or more of its 144 own-play games past
   432.
4. No game cut at the action cap below 864 points, and at most 1% of
   lives waiting more than 100 actions at the serve in each mode.

| Outcome | Reading |
|---|---|
| All four hold | The whole procedure, from nothing and with nothing chosen, plays at the gate's level in own play and greedily on a seed never used. The donor reservation is lifted for one seed; a second such seed would be declared separately. Which play the gate asks for stays the user's to say. |
| Any fails | The level depends on the encoder a run starts from: the readings on record are for the recipe with `D60`'s encoder, and growing such an encoder reliably is the open problem. Reported with the shortfall against `Q90`'s, `T80`'s and `T50`'s means and with the encoder's readouts. No run follows from this declaration. |

## Observations, not tests

- `G13`'s return per training game over 0.8M to 1.2M beside the plain
  runs' (`D60` 249, `B60` 287, `D50` 159.8), and its encoder at 1.2M on
  the 64,000 reference frames: the single-frame ball readout (`D60` 8.0
  px, `D50` 10.2, `D22` 10.6), effective dimensions and the
  variance-weighted ball share (`D60` .363, `D22` .217, `D50` .172).
  Among plain encoders these ordered five runs by level, read after the
  fact; here they are read before `H13`'s level is known.
- `H13`'s return per training game by 400,000-action stretch beside
  `Q90`'s, `T80`'s and `T50`'s; when it first reaches 300 per game.
- The mean against its 5.2M parent in own play on the first six
  cohorts; the mean at temperature one without the mix (the three donor
  means: 62 to 72 of 144); return rates by paddle width; lives left on
  reaching 400; actions per point over 410 to 432.

## Predictions

`G13` trains at 100 or more per game over 0.8M to 1.2M: nine in ten.
`H13`'s stop rules stay clear: nine in ten. Test 1 at the donor
recipe's level: one in three. Test 2 all four hold: one in three.

## Limits

- One seed and one draw of an encoder. A failure does not say how often
  the procedure fails, and a pass does not say how often it passes.
- The seed spends 6.4M actions (1.2M to grow the encoder, 5.2M on it)
  where the donor recipe's seeds spend 5.2M on an encoder grown once.
- `H13` is a fresh agent on `G13`'s encoder, as the recipe's runs are
  fresh agents on `D60`'s; `G13`'s own agent is not continued.
- The reading at temperature one is for the record; it is not part of
  test 2.

## `G13` and its encoder, recorded 10:14 UTC December 10

Written after `G13` finished (10:08 UTC, no fault; 156.8 minutes at
127.5 actions per second, peak 6.84 GiB) and before any of `H13`'s
training returns were read (`H13` was at about 50,000 actions). The
tests above are not changed.

`G13` trains at 11.2, 128.6 and 263.6 per game over its three
400,000-action stretches (standard errors .5, 6.1 and 8.4; `D60` 6.6,
109.3 and 249; `B60` 287 and `D50` 159.8 over the last): the seed's
plain run is with the stronger plain seeds.

Its 1.2M encoder on the 64,000 reference frames, beside the frozen
plain encoders read the same way (the level is each run's return per
training game over 2.8M to 3.6M in the plain recipe):

| Encoder | Ball x, px (median) | Ball y, px | Paddle, px | Effective dimensions | Variance-weighted ball share | Level |
|---|---:|---:|---:|---:|---:|---:|
| `G13` | 8.4 (4.1) | 7.1 | 1.8 | 215 | .320 | not run |
| `D60` | 8.0 (4.1) | 6.8 | 1.7 | 323 | .363 | 412 |
| `B60` | 8.4 (4.1) | 7.6 | 1.8 | 148 | .368 | 410 |
| `R60` | 9.9 (5.1) | 7.9 | 1.9 | 61 | .258 | 392 |
| `D22` | 10.6 (5.9) | 8.2 | 2.0 | 354 | .217 | 382 |
| `D50` | 10.2 (5.2) | 8.5 | 1.8 | 233 | .172 | 364 |

(`D60`'s 1.2M checkpoint, encoded again in the same call as a check of
the method, gives 311 effective dimensions and .364.) On the readouts
and on the ball share `G13`'s encoder sits with the two encoders of
seed 6007 or just below them, and above the three weaker ones; the
effective dimensions do not order these runs. If the ordering by ball share
holds for it, `H13` trains a little below the donor recipe's runs and
above where a run on `D50`'s encoder would. Expectation before the
data, replacing the odds given above without changing a test: test 1
at the donor recipe's level (477 or more), one in two; test 2 all four
conditions, four in ten.
