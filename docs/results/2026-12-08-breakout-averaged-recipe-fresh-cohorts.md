# The recipe with averaged checkpoints reads at the gate's level on fresh cohorts, on a fresh and on the held-out seed

Result of [the fresh-cohort declaration](../experiments/2026-12-08-breakout-averaged-recipe-fresh-cohorts.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: averaged checkpoints in
`averaged/`, `queue-65.json` (84 cells, launched 06:05 UTC December 8;
the host guard stopped it at 08:22 UTC after 65 cells on its
kernel-journal read timing out, no kernel fault record) and
`queue-65b.json` (the 19 remaining cells, all of the control arms),
cells `mean7-*`, `mean4052-*` and `5200000-*` on the twelve new cohorts
in the runs' directories, readings in `analysis/cells65*.txt`,
`analysis/q65-*`, `analysis/*-q65-*`. Evaluation only; the assistant's
design, the user was not asked.

The rule was fixed before any of these cells ran: the recipe's agent
is the plain mean of the float tensors of every checkpoint kept from
4.0M through 5.2M of a 5.2M-action recipe run.

**Result.** Test 1 holds: [`M80`](2026-12-08-breakout-averaged-late-checkpoints.md)
passes the first wall in 175 of 288 games on six cohorts it had not
been read on (band edge 161). Test 2: **both learners read at the
gate's level**, each meeting the four conditions on twelve cohorts
never used before. `T80`'s mean (fresh seed 8017, seven checkpoints)
passes the wall in 186 of 288 own-play games with a median of 477.5 and
in 364 of 576 games with greedy play pooled; `T50`'s mean (held-out
seed 5011, four checkpoints) in 179 of 288 with a median of 461.5 and
in 355 of 576. By the declaration this is not a claim that the gate is
met; the declared next step is the whole procedure on a seed never
used.

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| 1. `M80` off its cohorts (arm A): games past 432 of 288 | holds at 161 or more | 175 (60.8%); own play 80 of 144, median 441; greedy 95 of 144, median 482.5 | holds |
| 2. Gate reading, `T80`'s mean (arm B) | all four conditions | all four hold | at the gate's level |
| 2. Gate reading, `T50`'s mean (arm E) | all four conditions | all four hold | at the gate's level |

| Condition | Bar | B: `T80`, seed 8017 | E: `T50`, seed 5011 |
|---|---|---|---|
| 1. Own play, 288 games | median 437 or more; 161 or more past 432 | median 477.5; 186 (64.6%) | median 461.5; 179 (62.2%) |
| 2. Own play and greedy, 576 games | median 437 or more; 312 or more past 432 | median 475; 364 (63.2%) | median 457; 355 (61.6%) |
| 3. Own play, each half of the cohorts | 73 or more of 144 | 100 and 86 | 93 and 86 |
| 4. Sound | no game cut below 864; at most 1% of lives waiting more than 100 actions at the serve | 1 game cut, at 864; longest serve wait 10 actions | 1 game cut, at 864; no serve wait |

## Play

24 games per cell, `--life-loss-reset`, own play (the agent's actions
under its acting schedule) and greedy.

| Arm | Mode | Games | Past 432 | Median | Mean | At 800 or more | At 864 | Lowest | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: `M80` | own play | 144 | 80 (55.6%) | 441 | 539.7 | 30 | 6 | 332 | 1.34 |
| A: `M80` | greedy | 144 | 95 (66.0%) | 482.5 | 584.4 | 32 | 11 | 286 | 1.19 |
| B: `T80` mean, 4.0M to 5.2M | own play | 288 | 186 (64.6%) | 477.5 | 582.9 | 80 | 23 | 270 | 1.25 |
| B: `T80` mean, 4.0M to 5.2M | greedy | 288 | 178 (61.8%) | 471 | 578.8 | 77 | 21 | 305 | 1.22 |
| E: `T50` mean, 4.0M to 5.2M | own play | 288 | 179 (62.2%) | 461.5 | 570.7 | 71 | 17 | 78 | 1.23 |
| E: `T50` mean, 4.0M to 5.2M | greedy | 288 | 176 (61.1%) | 452.5 | 544.7 | 56 | 9 | 70 | 1.32 |
| P8: `T80` at 5.2M | own play | 144 | 79 (54.9%) | 442 | 540.6 | | 3 | | 1.37 |
| P8: `T80` at 5.2M | greedy | 144 | 86 (59.7%) | 442 | 524.8 | | 5 | | 1.28 |
| P5: `T50` at 5.2M | own play | 144 | 56 (38.9%) | 428 | 492.0 | | 4 | | 1.52 |
| P5: `T50` at 5.2M | greedy | 144 | 61 (42.4%) | 429 | 486.4 | | 3 | | 1.51 |

Games past 432 of 24 (median) by cohort:

| Cohort | A own | A greedy | B own | B greedy | E own | E greedy |
|---|---|---|---|---|---|---|
| 4000271828 | 13 (452.5) | 13 (471.5) | 16 (545) | 18 (486.5) | 16 (487) | 16 (449) |
| 4000314159 | 16 (558) | 18 (737) | 21 (640.5) | 17 (551.5) | 16 (466) | 14 (438.5) |
| 4000161803 | 12 (430.5) | 18 (540) | 14 (448) | 18 (485) | 14 (450.5) | 13 (434) |
| 4000141421 | 11 (428) | 14 (475.5) | 15 (471.5) | 11 (432) | 15 (440) | 16 (456) |
| 4000173205 | 14 (458.5) | 14 (445) | 19 (516) | 13 (440.5) | 15 (477.5) | 16 (562) |
| 4000223607 | 14 (443) | 18 (499.5) | 15 (489.5) | 13 (473.5) | 17 (621.5) | 12 (439) |
| 4000264575 | | | 14 (441.5) | 18 (514) | 11 (428) | 18 (470) |
| 4000331662 | | | 17 (481.5) | 14 (458.5) | 11 (429.5) | 15 (452.5) |
| 4000360555 | | | 11 (427) | 19 (679) | 14 (450) | 14 (446) |
| 4000412310 | | | 16 (466.5) | 13 (437.5) | 18 (486.5) | 14 (484) |
| 4000435889 | | | 12 (437.5) | 12 (450) | 17 (727.5) | 14 (451.5) |
| 4000479583 | | | 16 (482.5) | 12 (434.5) | 15 (455.5) | 14 (446) |

Of the 48 cells of B and E, 44 are at 12 of 24 or more and the lowest
four are at 11. Three of E's 576 games end under 100 points (78, 70 and
98; five lives lost in 1,330 to 1,554 actions, no serve wait); B's
lowest is 270.

## Observations

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest | Lives left on reaching 400 |
|---|---:|---:|---:|---:|---:|
| A own play | .980 (7,767) | .95 | .934 (8,446) | .89 | 2.89 |
| A greedy | .981 (7,456) | .95 | .944 (10,195) | .91 | 3.20 |
| B own play | .981 (15,706) | .95 | .938 (18,560) | .90 | 3.17 |
| B greedy | .981 (15,356) | .95 | .939 (18,773) | .91 | 3.05 |
| E own play | .983 (15,743) | .96 | .941 (19,854) | .91 | 3.07 |
| E greedy | .981 (15,847) | .96 | .937 (18,166) | .91 | 2.99 |
| `T80`'s four late checkpoints, own play | .977 | .938 | .928 | .885 | 2.77 |
| the gate's planner (20 games) | .980 | .951 | .937 | .904 | |

- **The window inside the recipe's length is no worse than the late
  one.** On the first six cohorts B passes the wall in 190 of 288 games
  against A's 175 (own play 100 against 80).
- **Four checkpoints 400,000 actions apart do what seven at 200,000
  do.** E, on the held-out seed with `T50`'s coarser cadence, is within
  three points of B in every share.
- Own play and greedy play of the means are level (B 64.6% and 61.8%,
  E 62.2% and 61.1%), as they were for the parents under the acting
  schedule.
- The two recipe-length means return the narrow paddle's balls at the
  gate's planner's rate or above in both modes (`M80`'s own play on
  these cohorts is at .934), and every mean reaches 400 with 2.9 to
  3.2 lives left against the parents' 2.8.
- The means move into contact as often as their parents (a move among
  the last two actions in .59 to .67 of descents).

**Against their 5.2M parents on the same six cohorts** (288 games
each, own play and greedy pooled): `T80`'s mean passes the wall in 190
games against the parent's 165 (difference 25, standard error 11.6;
medians 480.5 against 442), `T50`'s mean in 180 against 117 (difference
63, standard error 11.7; medians 457.5 against 428). `T80`'s 5.2M
checkpoint is one of that run's best (57% of its games here and 57%
of its 72 own-play games on the standard cohorts, against 40% to 56%
for the run's four later checkpoints); `T50`'s is at its run's usual
level. One greedy game of `T80`'s
parent is cut at the action cap at 408 points; no game of a mean is cut
below 864. (The control rows were added at 08:59 UTC, when
`queue-65b.json` finished; the first version of this report was
written with 5 of their 24 cells done.)

## Reading

Against the parents' earlier readings (48% of games past the first
wall, medians of 431), averaging the checkpoints the recipe already
keeps is worth 13 to 20 points of games and 10 to 46 points of median,
on three means of two runs and eighteen cohorts, twelve of them never
used before; against the 5.2M parents on the same cohorts it is worth
9 and 22 points of games, less where the single checkpoint happens to
be a good one. The recipe's play was held under
its level by the scatter of its own weights after the rate cut; the
mean of four to seven checkpoints removes most of it. With the mean
both learners meet conditions written in advance that put one half
outside the 95% bound of the share of games past the wall, in own play
and pooled.

What this is not: a reading on a seed chosen after everything was
fixed. Seed 5011 has been in the recipe's development since November
and the averaging was found on seed 8017's run. The declared next step,
[`Q90`](../experiments/2026-12-08-breakout-averaged-recipe-new-seed.md),
runs the whole procedure on a seed never used and reads the means in
the earlier protocol's sampled play as well.

## Limits

- Evaluation only; two learners, both on the donor encoder grown on
  seed 6007.
- "Own play" is play under the acting schedule (temperature .1, no
  uniform mix), not the sampled play of the December 5 readings.
- One mean per run; the reading is over 576 games per learner, not over
  several checkpoints.
- The planner's rates are from its own 20 games.
