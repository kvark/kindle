# The mean of `T80`'s late checkpoints plays far above them

Result of [the `M80` declaration](../experiments/2026-12-08-breakout-averaged-late-checkpoints.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: the averaged checkpoint
in `averaged/T80-mean-5600k-6800k-7`, `queue-64.json` (12 cells, 05:32
to 06:00 UTC December 8, on the card under the plain host guard, no
fault), cells `mean7-*` in `T80`'s run directory, readings in
`analysis/cells64*.txt`, `analysis/T80-mean7-*`,
`analysis/stall64.txt` and `analysis/weight-walk64.txt`. Evaluation
only; the assistant's design, the user was not asked.

`M80` is the plain mean of the float tensors of
[`T80`](2026-12-08-breakout-recipe-fresh-seed-long.md)'s seven
checkpoints from 5.6M to 6.8M (world model, actor, critic and slow
critic alike; the encoder is frozen and identical in all seven;
metadata from the 6.8M checkpoint, so the restored agent acts under the
run's acting schedule). Nothing is trained and nothing is selected on
play: one mean was built and evaluated.

**Result.** Test 1 reads **better**: 195 of 288 games pass the first
wall (band edge 161) against its four evaluated parents' 140, 139, 119
and 152 on the same six cohorts. Own play passes it in 90 of 144 games
with a median of 465, greedy play in 105 of 144 with a median of 483.
Test 2 fails by its letter: one greedy game is cut at the action cap.
It is a game at 864 points, both walls cleared, which can score no
further; no life waits at the serve. This is a development reading on
the cohorts of `T80`'s own reading and no gate reading.

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| 1. Games past 432 of 288, own and greedy pooled | better at 161 or more; worse below 115 | 195 (67.7%) | better |
| 2. Sound agent | no game cut at the cap; at most 1% of lives waiting more than 100 actions at the serve | 1 of 288 games cut, at 864 points after 25,000 actions; 0 of 1,059 and 0 of 1,127 lives wait | fails (the cut game) |

## Play

24 games per cell, `--life-loss-reset`, the six cohorts of `T80`'s gate
reading. Parents: `T80` at 5.6M, 6.0M, 6.4M and 6.8M, 144 games per
mode each.

| Agent | Mode | Games | Past 432 | Median | Mean | At 800 or more | At 864 | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `M80` | own play | 144 | 90 (62.5%) | 465 | 568.5 | 33 | 13 | 1.21 |
| `M80` | greedy | 144 | 105 (72.9%) | 483 | 593.6 | 34 | 6 | 1.19 |
| `M80` | pooled | 288 | 195 (67.7%) | 477.5 | 581.1 | 67 | 19 | 1.20 |
| parents | own play | 576 | 274 (47.6%) | 431 | 520.7 | 88 | 12 | 1.42 to 1.45 |
| parents | greedy | 576 | 276 (47.9%) | 431 | 502.7 | 68 | 13 | 1.43 to 1.50 |
| best parent (6.8M) | pooled | 288 | 152 (52.8%) | 435.5 | 518.5 | 38 | 6 | 1.44 |

By cohort, games past 432 of 24 (median) for `M80`, of 96 for the four
parents together:

| Cohort | `M80` own | `M80` greedy | Parents own | Parents greedy |
|---|---|---|---|---|
| 4000313131 | 16 (594.5) | 16 (472) | 58 (465.5) | 40 (428) |
| 4000777001 | 19 (545.5) | 19 (648) | 36 (430) | 52 (444) |
| 4000022003 | 14 (460) | 19 (465.5) | 45 (431) | 47 (431.5) |
| 4000818181 | 17 (475.5) | 15 (530.5) | 44 (431) | 44 (431) |
| 4000929293 | 12 (433.5) | 17 (587) | 49 (434) | 43 (428) |
| 4000131415 | 12 (435.5) | 19 (467.5) | 42 (431) | 50 (436) |

Every cell of the mean is at 12 of 24 or more; the parents' cells
average 11.4 (own play) and 11.5 (greedy) of 24. The lowest score of the mean's 288 games is
284.

## Observations

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest |
|---|---:|---:|---:|---:|
| `M80` own play | .982 (7,765) | .960 | .941 (9,759) | .910 |
| `M80` greedy | .984 (7,517) | .960 | .940 (10,022) | .910 |
| parents, own play | .977 (30,764) | .938 | .928 (29,793) | .885 |
| parents, greedy | .976 | .940 | .926 | .880 |
| the gate's planner (20 games) | .980 | .951 | .937 | .904 |
| the hedging planner (12 games) | .983 | .964 | .953 | .941 |

- **The mean returns more balls than the planner the gate was set
  from, on both paddles and at the fastest speed.** That planner passed
  the first wall in 11 of its 20 games with a median of 437.
- The gain is everywhere, not in one stretch of the game: the mean
  loses fewer lives per 1,000 actions than its parents in every score
  band (own play .84 against 1.01 below 100 points, .54 against .78
  from 100 to 300, 1.61 against 1.91 from 300 to 380, 2.12 against 2.40
  from 380 to 410, 2.28 against 2.57 from 410 to 432), takes as many
  actions per point, and reaches 400 with 3.13 lives left against 2.77
  (greedy 3.14 against 2.80); 91% of its own-play games reach 400
  against 87%.
- It moves into contact as often as its parents (a move among the last
  two actions in .62 of wide and .63 of narrow descents; parents .61 to
  .73 and .61 to .68) and returns more of both kinds: narrow, .982
  still and .917 moving, against .966 to .976 and .896 to .910.
- No serve wait in any life of either mode.
- **`T80`'s weights random-walk after the rate cut.** Between the seven
  checkpoints the actor's relative distance is .043, .062, .076, .088,
  .098 and .109 at lags of 200,000 to 1.2M actions (the square root of
  the lag: the ratio of lag 4 to lag 1 is 2.05), the critic's .030 to
  .083, the world model's (without the frozen encoder) .131 to .284.
  The parents sit .032 to .061 from the mean in the actor and .100 to
  .162 in the world model, the middle ones nearest.

## Reading

The recipe's learner is still held below its level by its own step
size, after the cut to a quarter: seven checkpoints over 1.2M actions
scatter around a point that plays better than any of them, by 15 to 26
points of games past the wall and about .013 of narrow-paddle balls
returned. The same was read before the cut on November 22 and not
after it on seed 22003 at 3.6M ([`D22`](2026-11-23-breakout-learning-rate-drop.md):
means of five and of ten checkpoints 100,000 actions apart, 96 games
each); here the encoder is frozen from the first update and shared by
all seven parents, the run is twice as long, and the window is wider
(1.2M actions against 0.4M and 0.9M).

By its declaration the result leads to three separate questions: the
mean on cohorts it was not read on, the same mean inside the recipe's
length and on the held-out seed, and a training-side version. The
first two are [declared](../experiments/2026-12-08-breakout-averaged-recipe-fresh-cohorts.md)
and running as `queue-65.json`.

## Limits

- One mean of one run on one seed, read on the six cohorts `T80` itself
  was read on; 288 games. Evaluation only. Not a gate reading.
- The window (5.6M to 6.8M) is past the recipe's length of 5.2M.
- The planners' rates are from 20 and 12 games of their own play, not
  from the agent's states.
- Which part of the agent the mean improves (world model, actor or
  critic) is not separated.
