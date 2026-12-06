# The best seed restarted on its own mature encoder trains at 421 per game: level with the held-out seed on that encoder, not above it

Result of [the declaration](../experiments/2026-11-29-breakout-own-encoder-seed6007.md).
`S60` is [`X50`](2026-11-26-breakout-encoder-transplant.md)'s command
with the seed changed to 6007 and nothing else: `D60`'s 3.6M checkpoint
as the donor (seed 6007's own encoder as frozen at 1.2M), the encoder
frozen from the first update, the byte replay. Root
`/x/Temp/kindle-breakout-transplant-20261126`, `queue-46.json` (21
jobs, 17:52 UTC November 29 to 00:56 UTC November 30; training 402
minutes, 149.1 actions per second, peak 6.84 GiB), under the reviewed
guard, no kernel fault. Readings in `analysis/` under the root
(`*S60*`, `scratch-scripts/replay46.sh`, `train_returns46.py`). The
assistant's design; the user was not asked.

**Result.** Test 1 fails, test 2 passes, test 3 fails. The run trains
at 420.8 per game over 2.8M to 3.6M (297 games, standard error 6.5):
4.3 below `X50` (standard error 9.5), 9.6 above the two fresh runs of
this seed (411.2; standard error 7.8), and far from the 445 that
`S50`'s gain over `D50` would have added. Its curve follows `X50`'s in
all nine 400k stretches, never more than 1.5 standard errors apart,
although the two runs share nothing but the encoder: **on this encoder
the recipe trains to about 423 per game from either seed's other
weights.** The declared reading for 418 to 432 applies: the encoder
sets the level, the mature start brings a run to it sooner (300 per
game by 0.5M actions against 1.1M and 1.3M), and it adds little or
nothing to the late level of the seed that grew the encoder. Play
pools to 420.5 / 423.5 / 424 at 2.8M / 3.2M / 3.6M with 38 / 43 / 46 of
144 games past the first wall; greedy play at 3.6M stalls at the serve
and six of its games are cut at the cap.

## Checks

- 21 of 21 jobs complete; no `amdgpu` or out-of-memory line in the
  kernel log since the launch; the boot is the reviewed one.
- The header records the transplant (12 tensors, all changed). The
  initial checkpoint's encoder equals `D60`'s frozen encoder and its
  other 172 tensors equal `D60`'s initial ones; the encoder equals
  `D60`'s in the 0.4M, 1.2M, 2.4M, 2.8M, 3.2M and 3.6M checkpoints.
- No training game was cut (1,823 natural games).
- Peak device memory 6.84 GiB.

## Tests

| Test | Bar | Result | |
|---|---|---:|---|
| 1. Level: training return per game, 2.8M to 3.6M | 432 or more | 420.8 (297 games, se 6.5) | fails |
| 2. Safety: that return, and no training game cut | 400 or more, none | 420.8, none | passes |
| 3. Play: pooled at 3.6M, 144 games | median 430 or more, 55 or more past 432, none cut | 424, 46 past 432, 6 cut | fails |

Declared odds were one in three, nine in ten and one in five. The
gate-level reading (430 with 72 of 144 past 432 at any checkpoint, no
game cut) is not met.

## Training

Returns per training game by stretch (games; standard error). "Fresh"
pools `D60` and `B60`, the two runs of the unchanged recipe on this
seed; their paths differ by up to 55 per game before 1.2M, so the
pooled standard error understates the early spread.

| Actions | `S60` | `X50` (seed 5011, same encoder) | Fresh seed 6007 | `S60` minus `X50` (se) | `S60` minus fresh (se) |
|---|---:|---:|---:|---:|---:|
| 0 to 0.4M | 57.7 (456; 4.1) | 60.2 (481; 4.5) | 7.6 (2,416; 0.3) | -2.5 (6.1) | 50.1 (4.1) |
| 0.4M to 0.8M | 291.3 (205; 7.8) | 308.3 (199; 8.3) | 140.5 (536; 4.8) | -17.0 (11.4) | 150.8 (9.2) |
| 0.8M to 1.2M | 336.4 (182; 8.3) | 340.5 (187; 7.7) | 267.1 (429; 5.9) | -4.1 (11.3) | 69.3 (10.2) |
| 1.2M to 1.6M | 338.0 (187; 7.4) | 347.6 (177; 7.7) | 315.7 (387; 5.6) | -9.5 (10.6) | 22.3 (9.3) |
| 1.6M to 2.0M | 360.1 (172; 7.5) | 370.1 (174; 6.5) | 336.5 (374; 5.4) | -9.9 (9.9) | 23.6 (9.2) |
| 2.0M to 2.4M | 367.5 (174; 7.0) | 369.9 (169; 8.9) | 348.3 (360; 5.8) | -2.4 (11.4) | 19.2 (9.1) |
| 2.4M to 2.8M | 411.4 (150; 6.6) | 412.5 (153; 8.5) | 390.5 (314; 5.8) | -1.1 (10.8) | 20.9 (8.8) |
| 2.8M to 3.2M | 405.5 (150; 7.6) | 421.0 (146; 9.6) | 409.8 (309; 6.4) | -15.5 (12.3) | -4.3 (9.9) |
| 3.2M to 3.6M | 436.4 (147; 10.4) | 429.2 (146; 10.0) | 412.6 (301; 5.9) | 7.1 (14.4) | 23.7 (12.0) |
| 0.4M to 1.2M | 312.5 (387; 5.8) | 323.9 (386; 5.7) | 196.8 (965; 4.3) | -11.4 (8.2) | 115.7 (7.2) |
| 1.2M to 2.4M | 354.8 (533; 4.3) | 362.3 (520; 4.5) | 333.1 (1,121; 3.3) | -7.6 (6.2) | 21.7 (5.4) |
| 2.4M to 3.6M | 417.6 (447; 4.8) | 420.8 (445; 5.4) | 404.2 (924; 3.5) | -3.2 (7.3) | 13.5 (6.0) |
| 2.8M to 3.6M | 420.8 (297; 6.5) | 425.1 (292; 6.9) | 411.2 (610; 4.4) | -4.3 (9.5) | 9.6 (7.8) |

- **`S60` and `X50` are one curve.** The two runs share the encoder and
  the command; their seeds, games, random streams and the other 172
  initial tensors differ. No stretch separates them by more than 1.5
  standard errors. `S60` is the lower one in eight of nine stretches,
  by 1 to 17, which this run does not establish as a difference.
- **Against the fresh runs the gain is early.** 151 per game ahead over
  0.4M to 0.8M and 69 over 0.8M to 1.2M; about 20 from 1.2M to 2.8M,
  where the fresh runs' encoder is frozen too; -4 and +24 in the last
  two stretches. The run passes 200 per game in the 100k bin from 0.4M
  and 300 in the bin from 0.5M (`X50` 0.3M and 0.4M; `D60` 0.8M and
  1.3M; `B60` 0.6M and 1.1M).
- **The late level is 9.6 above the fresh runs', standard error 7.8.**
  One run does not separate that from nothing. Post hoc, pooling the
  two runs on this encoder gives 422.9 over 2.8M to 3.6M (589 games,
  standard error 4.7), 11.7 above the fresh 411.2 (standard error 6.4),
  and 15.0 above over 2.4M to 3.6M (standard error 5.0): starting on
  the mature encoder may be worth 10 to 15 late, not the 35 `S50` had
  over `D50`.
- Against `S50` (seed 5011's own encoder, same way of training) the run
  is 21.5 ahead (standard error 8.6) at the end and 93.9 ahead over
  0.4M to 1.2M: the two encoders differ by about as much under seed
  6007's other weights as under seed 5011's (25.8 and 105.3).
- 62 of 297 training games pass 432 over 2.8M to 3.6M (21%; `X50` 66 of
  292, fresh 101 of 610); one training game reaches 864 (`X50` has two,
  both before 2.8M; no run on a growing encoder has one).
- The latent loss is .029 to .035 from 0.2M to the rate cut and .036 to
  .039 after it; the dynamics KL falls from 7.5 to between 4.8 and 5.2
  before the cut and is 5.6 to 6.0 after it. `X50`'s are the same (.029
  to .035, then .035 to .039; 7.3 to 4.9, then 5.2 to 5.7).

## Play

Three cohorts, 72 sampled and 72 greedy games per checkpoint,
`--life-loss-reset`. No game ends at zero. Six greedy games at 3.6M are
cut at the cap; they count with the return they had.

| Checkpoint | Pooled median | At 400 or more | Past 432 | Sampled median | Greedy median | Sampled past 432 | Greedy past 432 | Cut | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S60` 2.8M | 420.5 | 106 | 38 | 408.5 | 428 | 10 | 28 | 0 | 864 |
| `S60` 3.2M | 423.5 | 102 | 43 | 413.5 | 428 | 12 | 31 | 0 | 860 |
| `S60` 3.6M | 424 | 112 | 46 | 421 | 427 | 19 | 27 | 6 | 860 |
| `X50` 2.8M / 3.2M / 3.6M | 426 / 427 / 423 | 122 / 117 / 113 | 50 / 51 / 38 | 424 / 424 / 420 | 428 / 429.5 / 425 | 20 / 16 / 17 | 30 / 35 / 21 | 0 | 864 |
| `D60` 2.8M / 3.2M / 3.6M | 424 / 423 / 424.5 | | 45 / 40 / 39 | | | | | 0 | |
| `B60` 3.6M | 428 | | 54 | 424 | 431 | 20 | 34 | 0 | |

- Over the three checkpoints 127 of 432 games pass the wall (29%):
  41 of 216 sampled and 86 of 216 greedy. `X50` has 139 (53 and 86);
  the two fresh runs together 77 of 432 sampled and 160 of 432 greedy.
  320 games reach 400 (`X50` 352).
- **Greedy play at 3.6M stalls at the serve**: nine waits of more than
  100 actions (the longest 15,221), on UP and NOOP, and six games over
  all three cohorts run to the 25,000-action cap with 380 to 429
  points. Greedy play waits a median of 1 action at 2.8M and none at
  3.2M; sampled play serves within about one action throughout. This
  is the fragile greedy serve seen on `S50` at 3.2M, `C60` and `R60` at
  2.8M and `D22` at 3.2M; `X50`, `D60` and `B60` did not show it at
  their late checkpoints.

Balls returned, pooled over the three checkpoints (descents in
brackets):

| Run | Sampled wide | Sampled narrow | Greedy wide | Greedy narrow | Narrow fastest, sampled / greedy |
|---|---:|---:|---:|---:|---:|
| `S60` | .967 (11,065) | .886 (6,265) | .973 (11,699) | .919 (9,339) | .84 / .88 |
| `X50` | .972 (12,009) | .897 (7,261) | .978 (12,068) | .923 (10,650) | .85 / .89 |
| `S50` | .955 (10,979) | .883 (5,017) | .961 (11,654) | .907 (6,568) | .84 / .87 |
| `D60` | .966 | .899 | .975 | .920 | |

- The rates are `D60`'s (and the gate's planner's .98 and .94 remain
  ahead on the narrow paddle).
- A move among the last two actions in .68 to .76 of wide descents and
  .63 to .73 of narrow ones. A paddle within 5 px of the landing two
  actions early that holds still returns .998 to 1.000 of wide balls.

## The 3.6M dump

| | `S60` | `X50` | `S50` | `D60` |
|---|---:|---:|---:|---:|
| Paddle (px, mean abs) | 4.1 | 3.4 | 3.8 | 2.3 |
| Ball x / ball height | 3.7 / 3.3 | 4.2 / 3.6 | 5.0 / 4.6 | 3.3 / 3.3 |
| Landing minus paddle, all descending rows / one action out | 9.0 / 7.5 | 9.3 / 7.9 | 10.9 / 9.4 | 7.6 / 6.3 |
| Paddle in place two actions / one action before contact: mass on holding | .66 / .62 | .68 / .49 | .69 / .61 | .79 / .69 |
| Descents lost | 102 of 1,903 | 121 of 1,874 | 129 of 1,893 | 107 of 1,879 |
| Critic AUC for a lost ball, at contact / one action before | .87 / .67 | .92 / .74 | .90 / .73 | .88 / .73 |
| Mean value over the life's real return | 1.71 (70.8 / 41.3) | 1.60 | 1.58 | 1.49 |
| Reset probe: ball within 4 px / 8 px | .37 / .74 | .27 / .67 | .18 / .50 | .36 / .78 |

- On the same encoder as `D60`, with a recurrent model that never saw
  it move, the state reads the paddle worse than `D60`'s (4.1 px
  against 2.3) and the landing relative to the paddle worse (9.0
  against 7.6), and the run trains no lower. As on `X50` and `S50`,
  **the state's linear position readout does not track play across ways
  of training.**

## Reading

The declared reading for a return of 418 to 432 applies, with the run
near the band's lower edge:

- **The encoder sets the level.** Two runs on `D60`'s encoder from the
  first update, from different seeds, games and initial weights, train
  to 420.8 and 425.1 and are indistinguishable in every stretch; two
  runs on `D50`'s encoder under the two ways of training are at 364
  and 399. What a seed contributes to the recipe's level is mostly the
  encoder it grows in its first 1.2M actions.
- **The mature start is a way to learn sooner, and at most a small
  gain late.** On the best seed it is worth 9.6 per game at the end
  (standard error 7.8), against 35 on seed 5011. `S50`'s 35 over `D50`
  is therefore not a general property of two-stage training; it was
  seed 5011's (a fresh run there may pay for its slow take-off to the
  end) or its random streams'.
- **The recipe's ceiling on the best encoder is about 423 per training
  game**, with pooled play of 420.5 to 428 and 26% to 38% of games past
  the wall at single checkpoints. The gate-level reading is not met on
  any run. Of the changes tried since the rate cut (actor entropy, the
  crop, the 1:1 input, replay length, the mature start), only a
  different encoder has raised a seed's level.
- **The greedy serve is still fragile**: one checkpoint of three here,
  as in four runs before.

What follows, undeclared: by this reading the way up is a better
encoder, and two things are open about that: how to tell a good one
without labels (the stretch from 0.4M to 0.8M of a restarted run
separates `D60`'s from `D50`'s by 112 to 129 per game under either
seed's weights, at a cost of 90 minutes), and how to grow one better
than `D60`'s (every encoder so far was grown in a fresh run's first
1.2M actions, on the frames of an agent averaging under 300 per game).
The direction, the gate and its play mode remain the user's.

## Limits

- One run. The level test's result sits 2.8 above the lower edge of the
  band whose reading is applied; "no gain from the mature start" (below
  418) is 0.4 standard errors away.
- `S60` and `X50` differ in seed, games and initial weights at once;
  that they agree does not say which of those would matter on another
  encoder.
- The pooled comparison of the two runs on this encoder with the two
  fresh runs is post hoc.
- One encoder per seed; `D60`'s was chosen as the best seed's.
- The same three cohorts as every run since November 17; 24 games per
  cell.
