# `Q90`: the whole procedure on a seed never used plays at the gate's level in own play and in greedy play, not in sampled play with the mix

Result of [the declaration](../experiments/2026-12-08-breakout-averaged-recipe-new-seed.md)
(with its amendment on the guard). Root
`/x/Temp/kindle-breakout-acting-20261207`: run directory
`Q90-cdp-life-ratio16-96-encoderD60-freeze1-lrdrop150k-acting150k-t010-u0-5200k-s9029`,
`queue-66.json` (training, 09:16 to 19:24 UTC December 8),
`averaged/Q90-mean-4000k-5200k-7`, `queue-67.json` (17 cells) and
`queue-67b.json` (the other 25, under the long-boot guard wrapper;
finished 20:47 UTC), readings in `analysis/Q90-*`, `analysis/cells67*`
and `analysis/*q67*`. No kernel fault. The assistant's design; the user
was not asked.

The procedure was fixed before the seed was used: the recipe (the
encoder grown by `D60`, transplanted and frozen; byte replay; learning
rates cut to a quarter and the acting schedule from update 150,000;
5.2M actions) on seed 9029, then the plain mean of the seven
checkpoints kept from 4.0M through 5.2M, read on twelve cohorts never
used before.

**Result.** The stop rules are clear, test 1 reads **repeats**, test 2
reads **all four conditions hold**, test 3 **fails**. The averaged
agent passes the first wall in 187 of 288 own-play games with a median
of 483.5 and in 363 of 576 games with greedy play pooled, in both
halves of the cohorts, with no game cut and no wait at the serve. In
the earlier protocol's sampled play (temperature one with the 1%
uniform mix) it has a median of 428 with 48 of 144 games past the
wall. **Three seeds now read at the gate's level in own play and in
greedy play, one of them never used before the procedure was fixed;
none does in sampled play with the mix. By the rule of December 5 the
gate is not claimed as met: which play it asks for is the user's to
say.**

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| Stop rule 1: return per training game, 0.8M to 1.2M | 250 or more | 357.4 | clear |
| Stop rule 2: each 400,000-action stretch from 2.8M | 380 or more | 477.4, 467.3, 503.3, 510.9, 509.3, 505.2 | clear |
| 1. Return per training game, 4.4M to 5.2M | repeats at 489 to 553 | 507.3 (233 games, standard error 10.5; `T80` 513.5, `T50` 521.0) | repeats |
| 2. Gate reading of the mean, twelve cohorts never used | all four conditions | all four hold | at the gate's level in own play and pooled |
| 3. The mean in sampled play, temperature one with the 1% mix, 144 games | median 437 or more; 84 or more past 432 | median 428; 48 (33.3%) | not in sampled play |

| Condition of test 2 | Bar | `Q90`, seed 9029 | `T80`, seed 8017 | `T50`, seed 5011 |
|---|---|---|---|---|
| 1. Own play, 288 games | median 437 or more; 161 or more past 432 | median 483.5; 187 (64.9%) | 477.5; 186 | 461.5; 179 |
| 2. Own play and greedy, 576 games | median 437 or more; 312 or more past 432 | median 471.5; 363 (63.0%) | 475; 364 | 457; 355 |
| 3. Own play, each half of the cohorts | 73 or more of 144 | 93 and 94 | 100 and 86 | 93 and 86 |
| 4. Sound | no game cut below 864; at most 1% of lives waiting more than 100 actions at the serve | no game cut; longest serve wait 7 actions | 1 cut at 864; 10 actions | 1 cut at 864; none |

The two earlier columns are
[the fresh-cohort reading](2026-12-08-breakout-averaged-recipe-fresh-cohorts.md)'s,
on other cohorts.

## Training

607 minutes at 142.7 actions per second, peak 6.84 GiB, 2,142 training
games, none cut.

| Stretch | `Q90` per game | Past 432 | `T80` | `T50` |
|---|---:|---:|---:|---:|
| 0 to 0.4M | 71.8 | 0% | 56.9 | 60.2 |
| 0.4M to 0.8M | 283.1 | 1% | 292.5 | 308.3 |
| 0.8M to 1.2M | 357.4 | 6% | 336.3 | 340.5 |
| 1.2M to 1.6M | 347.3 | 6% | 370.1 | 347.6 |
| 1.6M to 2.0M | 365.8 | 7% | 366.3 | 370.1 |
| 2.0M to 2.4M | 381.6 | 9% | 395.7 | 369.9 |
| 2.4M to 2.8M | 503.0 | 44% | 483.7 | 471.4 |
| 2.8M to 3.2M | 477.4 | 39% | 482.6 | 474.4 |
| 3.2M to 3.6M | 467.3 | 37% | 497.0 | 481.7 |
| 3.6M to 4.0M | 503.3 | 54% | 533.6 | 469.7 |
| 4.0M to 4.4M | 510.9 | 55% | 497.3 | 449.7 |
| 4.4M to 4.8M | 509.3 | 49% | 492.2 | 495.5 |
| 4.8M to 5.2M | 505.2 | 48% | 536.2 | 549.4 |

`Q90` is inside the other two runs' range or within 20 of it in every
stretch but the last (31 below; the standard error of a difference is
about 23 there). From the rate cut and the acting schedule at 2.4M on, `Q90`'s
training games are its own play: 377 of 810 pass the wall (46.5%), 175
of 345 over the window of the mean (50.7%).

## Play

24 games per cell, `--life-loss-reset`.

| Agent | Play | Games | Past 432 | Median | Mean | At 800 or more | At 864 | Lowest | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mean, 4.0M to 5.2M | own play | 288 | 187 (64.9%) | 483.5 | 585.8 | 77 | 14 | 142 | 1.24 |
| mean, 4.0M to 5.2M | greedy | 288 | 176 (61.1%) | 453 | 557.8 | 59 | 18 | 147 | 1.29 |
| 5.2M checkpoint | own play | 144 | 76 (52.8%) | 440 | 519.3 | 18 | 3 | 208 | 1.40 |
| 5.2M checkpoint | greedy | 144 | 75 (52.1%) | 437.5 | 523.2 | 24 | 7 | 208 | 1.34 |
| mean, 4.0M to 5.2M | sampled, temperature 1 with the mix | 144 | 48 (33.3%) | 428 | 462.4 | 7 | 1 | 82 | 1.62 |

Games past 432 of 24 (median) by cohort:

| Cohort | Mean, own play | Mean, greedy | 5.2M, own play | 5.2M, greedy | Mean, sampled with the mix |
|---|---|---|---|---|---|
| 4000577215 | 15 (491) | 17 (474.5) | 13 (448) | 15 (466.5) | 10 (428) |
| 4000693147 | 14 (442.5) | 18 (604.5) | 13 (443.5) | 15 (452) | 5 (423.5) |
| 4000302585 | 16 (474.5) | 15 (456.5) | 15 (507) | 10 (431) | 11 (431) |
| 4000434294 | 15 (498) | 18 (490.5) | 9 (424) | 10 (428) | 6 (420) |
| 4000618033 | 12 (430.5) | 16 (468.5) | 12 (429.5) | 14 (469) | 10 (431) |
| 4000915965 | 21 (784) | 16 (497.5) | 14 (461) | 11 (427.5) | 6 (421.5) |
| 4000120205 | 12 (432.5) | 15 (490) | | | |
| 4000164493 | 16 (621) | 11 (431.5) | | | |
| 4000268545 | 17 (488.5) | 11 (429.5) | | | |
| 4000130357 | 19 (621) | 15 (466.5) | | | |
| 4000466920 | 14 (456.5) | 13 (451) | | | |
| 4000250290 | 16 (578.5) | 11 (429.5) | | | |

Of the mean's 24 cells 21 are at 12 of 24 or more and three greedy
cells are at 11. Own play's share has a 95% lower bound of .594. No
game of any arm is cut at the action cap.

**Against its 5.2M parent on the same six cohorts** (288 games each,
own play and greedy pooled) the mean passes the wall in 193 games
against 151 (difference 42, standard error 11.6; medians 484 against
439).

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest | Reach 400 | Lives left on reaching 400 | A move among the last two actions, wide |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean, own play | .981 (15,839) | .95 | .941 (19,324) | .91 | .95 | 3.02 | .60 |
| mean, greedy | .979 (15,092) | .95 | .939 (18,595) | .90 | .90 | 2.96 | .59 |
| 5.2M, own play | .979 (8,010) | .95 | .929 (7,697) | .89 | .84 | 2.94 | .71 |
| 5.2M, greedy | .979 (7,549) | .95 | .934 (8,496) | .89 | .88 | 2.83 | .70 |
| mean, sampled with the mix | .971 (7,328) | .94 | .916 (6,018) | .87 | .83 | 2.64 | .67 |
| the gate's planner, 40 games | .985 | .959 | .938 | .908 | | | |
| the gate's planner with the 1% mix, 40 games | .975 | .941 | .927 | .892 | | | |

## Observations

- **The mean's gain repeats.** It adds 15 points of games past the wall
  to its parent on the same cohorts (`T80` 9, `T50` 22), at most .002
  on the wide paddle and .005 to .012 on the narrow one, and it reaches
  400 in more games with slightly more lives left. The parent alone, at
  52%, is where single checkpoints of the recipe have been (48% over
  `T80`'s four late ones; the two earlier 5.2M parents 57% and 41%).
- **Own play and greedy play of the mean are level** (64.9% and 61.1%
  of 288; on the first six cohorts greedy is ahead, on the last six own
  play), as on the two earlier seeds.
- **The mean's own play returns the ball at the gate's planner's rates
  on the narrow paddle** (.941 against .938 over the planner's 40
  games) **and .004 under it on the wide one** (.981 against .985).
- Frozen play agrees with training: over the window of the mean 50.7%
  of training games pass the wall, the frozen 5.2M checkpoint 52.8% in
  own play.
- The weights walk as `T80`'s did: the actor's relative distance
  between checkpoints is .045 at 200,000 actions and .094 at 800,000
  (ratio 2.10; a random walk gives 2.00), the world model's .138 and
  .255; the seven parents are .034 to .064 from the mean in the actor
  and .105 to .173 in the world model.
- Learner reports from 2.4M: latent loss .030 to .032, dynamics KL 4.3
  to 5.0, policy entropy in imagination 2.30 to 2.41 nats, return scale
  130 to 142, as in `T80` and `T50`.
- **Sampled play with the mix is where it was for the other two means**
  (33.3% against 36.8% and 22.2%; .971 wide and .916 narrow): 31 points
  of games under own play on the same cohorts (standard error 5.6).
  [The no-mix screen](2026-12-08-breakout-averaged-means-actor-distribution.md)
  divides that between the mix and the temperature.

## Reading

The procedure does on a seed never used what it did on the two seeds it
was developed and found on: three seeds, 864 own-play games and 1,728
with greedy play, on 24 cohorts never used before (the two earlier
agents share twelve), pass the first wall in 64.9%, 64.6% and 62.2% of
own-play games with medians of 483.5, 477.5 and 461.5, against a gate
of a median near 437 with most games past 432. The planner the gate was
set from passes it in 27 of its 40 games with a median of 504.

What is measured is named in the declaration and unchanged by this
result: own play under the acting schedule (temperature .1, no uniform
mix) and greedy play, by an agent whose encoder was grown on seed 6007.
In sampled play at temperature one with the 1% mix all three agents are
at medians of 420 to 428 with 22% to 37% of games past the wall; the
gate's planner under that mix is at 426 with 19 of 40.

Whether the gate is met therefore turns on one question the data do not
answer: which play the gate asks for. By the rule of December 5 it is
recorded as **not met** until the user says.

## Limits

- One run on the new seed; the two others were development seeds of the
  procedure.
- All three agents share one donor encoder, grown on development seed
  6007. The procedure from an encoder grown on the run's own seed has
  not been run with the schedule and the mean.
- One mean per run: the reading is over many games of one set of
  weights, not over several checkpoints.
- The parent control is one checkpoint on half the cohorts.
- 17 of the 42 cells ran under the plain guard and 25 under the
  long-boot wrapper (see the declaration's amendment); the cells
  themselves are unchanged.
