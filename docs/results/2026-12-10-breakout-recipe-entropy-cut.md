# `N90`: the recipe with the entropy cut is not at the gate's level at temperature one, and its own play falls

Result of [the declaration](../experiments/2026-12-09-breakout-recipe-entropy-cut.md)
and its two amendments. Root `/x/Temp/kindle-breakout-acting-20261207`:
training `queue-71b.json` (guards `guards-71b`), 17:03 UTC December 9 to
03:21 UTC December 10; the averaged agent
`averaged/N90-mean-4000k-5200k-7`; cells `queue-72.json` (54 cells,
guards `guards-72`), 04:15 to 06:00 UTC December 10; readings in
`analysis/N90-train-returns.txt`, `analysis/cells72.txt`,
`analysis/*q72*` and `analysis/N90-learner-metrics.txt`. No kernel
fault. The assistant's design; the user was not asked.

**Result.** The stop rule stays clear and test 1 **holds**; test 2, the
main one, reads **not at the level**; test 3 **not separated**; test 4
**fails**. `N90` is `Q90`'s exact twin through 2.4M and then trains with
a tenth of the actor's entropy coefficient. On `Q90`'s twelve cohorts
the mean of its seven checkpoints from 4.0M through 5.2M passes the
first wall in **145 of 288 games at temperature one without the mix
(median 434)**, 150 in its own play (median 436.5) and 166 greedily
(median 459); `Q90`'s mean has 131 (430), 187 (483.5) and 176 (453).
The cut does what it was meant to do on the paddle: at temperature one
the agent returns the narrow paddle's balls as in its own play (.936
both; `Q90`'s mean .922 and .941). It does not bring the level with it:
the three plays come together at about half the games past the wall,
because own play loses 37 games of 288 while temperature one gains 14.
By the declaration **the entropy cut is closed as a way to the gate's
level at temperature one and is not added to the recipe.** The gate
stays recorded as not met.

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| Twin check | games ending by 2.4M equal `Q90`'s | 1,332 games identical | twin |
| Stop rule | a 400,000-action stretch from 2.8M below 380 per training game | lowest 463.5 | clear |
| 1. Learning holds in own play | 477 or more per training game over 4.4M to 5.2M (`Q90` 507.3) | 498.3 (230 games, standard error 10.3) | holds |
| 2. The level at temperature one without the mix, 288 games | median 437 or more; 161 or more past 432; 73 or more of 144 in each cohort half; no game cut below 864 and no serve wait over 100 actions | median 434; 145; 71 and 74; no game cut, longest serve wait 10 actions | not at the level |
| 3. The lift over the twin at temperature one | +24 games of 288 or more lifts, −24 or less lowers | 145 − 131 = +14 (standard error 12.0) | not separated |
| 4. Own play holds | 161 or more of 288 with a median of 437 or more (`Q90` 187 and 483.5) | 150, median 436.5 | fails |

Predictions against outcomes: stop rule one in twenty (clear), test 1
holds eight in ten (holds), test 2 at the level one in three (not),
test 3 lifts one in two (not separated), test 4 holds seven in ten
(fails).

## Training

616.7 minutes at 140.5 actions per second, peak 6.84 GiB, beside
another project's model server on the card (lowest memory headroom
5,376 MiB against the declared 2,048). Return per
training game by 400,000-action stretch, in the agent's own play
(temperature .1, no mix, from 2.4M):

| Stretch | `N90` | `Q90` | `N90` past 432 | `Q90` past 432 | `N90` policy entropy, nats | `Q90` |
|---|---:|---:|---:|---:|---:|---:|
| 2.0M to 2.4M | 381.6 | 381.6 | 14 of 164 | 14 of 164 | 2.33 | 2.33 |
| 2.4M to 2.8M | 472.5 | 503.0 | 52 of 120 | 49 of 112 | 1.86 | 2.41 |
| 2.8M to 3.2M | 513.3 | 477.4 | 55 of 114 | 46 of 118 | 1.38 | 2.40 |
| 3.2M to 3.6M | 478.7 | 467.3 | 48 of 124 | 44 of 119 | 1.18 | 2.41 |
| 3.6M to 4.0M | 463.5 | 503.3 | 45 of 126 | 63 of 116 | 1.02 | 2.37 |
| 4.0M to 4.4M | 498.0 | 510.9 | 53 of 109 | 62 of 112 | 1.09 | 2.33 |
| 4.4M to 4.8M | 495.4 | 509.3 | 56 of 118 | 56 of 115 | 1.07 | 2.31 |
| 4.8M to 5.2M | 501.3 | 505.2 | 46 of 112 | 57 of 118 | 1.17 | 2.30 |
| 4.4M to 5.2M | 498.3 | 507.3 | 102 of 230 | 113 of 233 | | |

The policy's entropy over the eighteen actions halves within 1.2M
actions of the cut and stays near 1.1 nats. Nothing else in the
learner's reports moves: over the last stretch the latent loss is .0294
against .0302, the dynamics KL 4.25 against 4.34, the return scale 143
against 136 and the value loss 1.38 against 1.40. Over 3.6M to 5.2M
`N90` is behind `Q90` in every stretch, by 4 to 40 per game (488.8
against 507.2 over the four, 465 and 461 games; difference −18.4,
standard error 10.0); over 2.4M to 3.6M it is 5.4 ahead (standard error
11.7).

## Play

24 games per cell, `--life-loss-reset`; 288 games are twelve cohorts,
144 the first six.

| Agent | Play | Games | Past 432 | Median | Mean | At 864 | Lowest | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `N90` mean | temperature 1, no mix | 288 | 145 (50.3%) | 434 | 521.8 | 10 | 62 | 1.31 |
| `N90` mean | own play | 288 | 150 (52.1%) | 436.5 | 542.8 | 10 | 282 | 1.30 |
| `N90` mean | greedy | 288 | 166 (57.6%) | 459 | 565.6 | 12 | 244 | 1.22 |
| `Q90` mean | temperature 1, no mix | 288 | 131 (45.5%) | 430 | 503.2 | 4 | 146 | 1.48 |
| `Q90` mean | own play | 288 | 187 (64.9%) | 483.5 | 585.8 | 14 | 142 | 1.24 |
| `Q90` mean | greedy | 288 | 176 (61.1%) | 453 | 557.8 | 18 | 147 | 1.29 |
| `N90` mean | temperature 1 with the 1% mix | 144 | 63 (43.8%) | 428 | 503.7 | 1 | 170 | 1.45 |
| `Q90` mean | temperature 1 with the 1% mix | 144 | 48 (33.3%) | 428 | 462.4 | 1 | 82 | 1.62 |
| `N90` at 5.2M | temperature 1, no mix | 144 | 65 (45.1%) | 431 | 489.6 | 0 | 176 | 1.44 |

`Q90`'s own-play, greedy and with-the-mix rows and its first six
cohorts at temperature one are from
[its report](2026-12-08-breakout-averaged-recipe-new-seed.md) and
[the no-mix screen](2026-12-08-breakout-averaged-means-actor-distribution.md);
its last six cohorts at temperature one are new here. Against the twin,
`N90`'s mean is +14 games of 288 at temperature one (standard error
12.0), −37 in own play (11.7) and −10 greedily (11.8); over the three
plays 461 of 864 against 494 (−33, standard error 21).

Games past 432 of 24 by cohort (577215, 693147, 302585, 434294, 618033,
915965; 120205, 164493, 268545, 130357, 466920, 250290):

| Agent | Play | First six | Last six |
|---|---|---|---|
| `N90` mean | temperature 1, no mix | 9, 16, 11, 13, 12, 10 (71) | 9, 17, 10, 10, 12, 16 (74) |
| `N90` mean | own play | 14, 11, 15, 12, 9, 9 (70) | 13, 10, 14, 13, 11, 19 (80) |
| `N90` mean | greedy | 17, 17, 14, 10, 12, 15 (85) | 9, 18, 15, 13, 9, 17 (81) |
| `Q90` mean | temperature 1, no mix | 14, 13, 12, 11, 12, 10 (72) | 7, 10, 9, 9, 13, 11 (59) |
| `Q90` mean | own play | 15, 14, 16, 15, 12, 21 (93) | 12, 16, 17, 19, 14, 16 (94) |
| `Q90` mean | greedy | 17, 18, 15, 18, 16, 16 (100) | 15, 11, 11, 15, 13, 11 (76) |

No game at temperature one or in own play is cut at the action cap and
no life waits more than 10 actions at the serve. One greedy game of
`N90`'s mean (cohort 466920) is cut at the cap at 424 points with three
lives left, after 22,600 actions in which it scores one point; no
greedy life waits at the serve.

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest | Reach 400 | Lives left on reaching 400 | A move among the last two actions, wide |
|---|---:|---:|---:|---:|---:|---:|---:|
| `N90` mean, temperature 1, no mix | .978 (15,344) | .95 | .936 (17,152) | .90 | .88 | 3.04 | .65 |
| `N90` mean, own play | .979 (15,371) | .95 | .936 (17,477) | .90 | .91 | 2.90 | .65 |
| `N90` mean, greedy | .981 (15,105) | .95 | .940 (18,946) | .91 | .93 | 3.09 | .65 |
| `Q90` mean, temperature 1, no mix | .977 (14,830) | .95 | .922 (14,007) | .88 | .91 | 2.80 | .66 |
| `Q90` mean, own play | .981 (15,839) | .95 | .941 (19,324) | .91 | .95 | 3.02 | .60 |
| `Q90` mean, greedy | .979 (15,092) | .95 | .939 (18,595) | .90 | .90 | 2.96 | .59 |
| `N90` mean, temperature 1 with the mix | .974 (7,432) | .94 | .925 (7,090) | .88 | .85 | 2.78 | .65 |
| `N90` at 5.2M, temperature 1, no mix | .974 (7,598) | .95 | .929 (7,342) | .89 | .86 | 2.75 | .64 |
| the gate's planner, 40 games | .985 | .959 | .938 | .908 | | | |

## Observations

- **The cut closes the paddle's gap between temperature one and own
  play, at own play's expense.** `N90`'s mean returns .978 wide and
  .936 narrow at temperature one and .979 and .936 in its own play;
  `Q90`'s mean .977 and .922 against .981 and .941. At temperature one
  the narrow paddle gains .014 (standard error .003) and lives are lost
  at 1.31 per 1,000 actions against 1.48; in own play the narrow paddle
  is .005 lower (standard error .003) and lives go at 1.30 against 1.24.
- **Post hoc: the sharp agent is slower through the last bricks of the
  first wall.** Over 410 to 432 points `N90`'s mean takes 37.2, 40.6
  and 37.2 actions per point (temperature one, own play, greedy) where
  `Q90`'s takes 32.0, 26.8 and 29.8 and every earlier run read took 28
  to 34; per descent it returns the ball there as `Q90`'s does (narrow
  .942 against .944 over 400 to 432 in own play). More round trips per
  point means more lives spent there: in own play 458 of 1,440 lives go
  between 400 and 432 against 420, 113 games end there against 86, and
  from the same number of lives at 400 fewer games pass (two lives: 16
  of 55 against 30 of 65; three: 44 of 63 against 59 of 74; four: 57 of
  65 against 65 of 69). The one cut game is a volley in that band. A
  reading of one pair of agents; not a test.
- **Averaging adds little to this agent at temperature one.** On the
  first six cohorts the mean passes the wall in 71 of 144 games and its
  5.2M parent in 65 (+6, standard error 8.5; the parent returns .929 of
  the narrow paddle's balls there, the mean .936 on the twelve
  cohorts). In own play `Q90`'s mean had 93 of 144 against its parent's
  76.
- **The uniform mix costs the sharp agent less.** With the 1% mix
  `N90`'s mean passes the wall in 63 of 144 games against 71 without it
  on the same cohorts; `Q90`'s mean 48 against 72. Both medians with
  the mix are 428 (the gate's planner under that mix: 19 of 40 games,
  median 426).
- The older recipe's screen
  ([means of three checkpoints](2026-12-09-breakout-entropy-cut-averaged-agents.md))
  had the entropy-cut mean 39 games of 216 above the plain mean at
  temperature one. Under the donor encoder, the acting schedule and the
  longer run the lift is +14 of 288 and not separated.

## Reading

Cutting the entropy coefficient makes the agent's raw action
distribution nearly as good as its tempered one, and makes all of its
plays about equal: half the games past the wall, medians of 434 to 459.
The level that the recipe's agents show in own play (62% to 65% of
games past the wall on three seeds) is not kept: the sharp agent
returns the ball as well per descent and needs a sixth to a half more
actions per point to clear the last bricks.

By the declaration's table: test 3 is not separated, so the entropy cut
is closed as a way to the gate's level at temperature one; test 4
fails, so the cut is not added to the recipe. The recipe is unchanged
(`Q90`'s command and the mean of the checkpoints from 4.0M through
5.2M). Three seeds read at the gate's level in own play and greedily
and none at temperature one, with or without the mix; which play the
gate asks for stays the user's to say, and until then the gate is
recorded as not met. Nothing follows from this declaration.

## Limits

- One run on a seed used once before, on the cohorts of `Q90`'s
  reading; the comparison with `Q90` is one pair of twins.
- Own play's fall (−37 games of 288, about three standard errors of a
  single comparison) and the slower endgame are read on that one pair.
  The three earlier means' own play spans 179 to 187 of 288.
- The cut was tried at one factor (a tenth) and one starting point
  (2.4M).

## Disclosures

- The first launch (12:34 UTC December 9) was stopped at action
  2,251,456 by the runner's memory-headroom check when another
  project's model server took 11.5 GiB of the card; its games and
  checkpoints equal `Q90`'s. The run was relaunched unchanged at 17:03
  UTC beside that server at a smaller, agreed footprint (the
  declaration's amendments).
- Between training and the cells (03:22 to 04:15 UTC December 10) and
  after the cells (06:02 to 07:02 UTC) the card and CPU were lent to
  another project's benchmarks at its session's request; the cells ran
  with the card to themselves.
- The CPU replays behind the return rates ran after an unattended
  system upgrade at 06:32 UTC (libc; a kernel package that is installed
  and not booted). The boot, the GPU driver and the extension are those
  of the training run.
- The cells' 162 frozen-export weight files (12.3 GiB), each equal by
  tensor content to a kept checkpoint, were deleted afterwards
  (`cleanup-20261210/` under the root).
