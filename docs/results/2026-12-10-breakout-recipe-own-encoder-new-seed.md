# `G13` and `H13`: the whole procedure from nothing on a seed never used trains at the donor recipe's level; its averaged agent is just short of the gate-level reading in own play

Result of [the declaration](../experiments/2026-12-10-breakout-recipe-own-encoder-new-seed.md)
(with its record of `G13`'s encoder, written before `H13`'s returns
were read). Root `/x/Temp/kindle-breakout-acting-20261207`: run
directories
`G13-cdp-life-ratio16-96-bytereplay100k-freeze75k-lrdrop150k-1200k-s13007`
and
`H13-cdp-life-ratio16-96-encoderG13-freeze1-lrdrop150k-acting150k-t010-u0-5200k-s13007`,
`queue-73.json` (training, 07:31 to 20:38 UTC December 10),
`averaged/H13-mean-4000k-5200k-7`, `queue-74.json` (36 cells, 20:47 to
21:53 UTC, under the long-boot guard wrapper), readings in
`analysis/G13-*`, `analysis/H13-*`, `analysis/cells74.txt`,
`analysis/report74-H13.txt` and `analysis/*q74*`. No kernel fault. The
assistant's design; the user was not asked.

The procedure was fixed before the seed was used and nothing in it was
chosen: `G13` grows an encoder on seed 13007 (the plain recipe's first
1.2M actions); `H13` is the recipe on that encoder (transplanted and
frozen, byte replay, learning rates cut to a quarter and the acting
schedule from update 150,000, 5.2M actions); the agent is the plain
mean of the seven checkpoints from 4.0M through 5.2M, read on twelve
cohorts never used before. The three agents on record at the gate's
level in own play all start on the encoder `D60` grew on development
seed 6007.

**Result.** Both stop rules are clear, test 1 reads **at the donor
recipe's level**, test 2 reads **not at the gate's level**. `H13`
trains at 490.5 per game over 4.4M to 5.2M (bar 477; the three runs on
`D60`'s encoder 507.3, 513.5 and 521.0). Its averaged agent passes the
first wall in **156 of 288 own-play games with a median of 435** (bars
161 and 437: the first condition fails by five games and two points)
and in 325 of 576 with greedy play pooled, with a median of 443 (bars
312 and 437: holds); both halves of the cohorts hold (74 and 82 of
144), no game is cut and no life waits at the serve. Against the three
averaged agents on `D60`'s encoder the shortfall is in own play (156
against 179 to 187 of 288; 9.7 points of games under the three
together, standard error 3.4), not in greedy play (169 against 176 to
178). **From nothing the procedure comes close to the level and does
not reach it on this seed; by the declaration the readings on record
are for the recipe with `D60`'s encoder.** The gate stays recorded as
not met.

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| Stop rule 1: return per training game, 0.8M to 1.2M | 150 or more | 308.0 | clear |
| Stop rule 2: each 400,000-action stretch from 2.8M | 300 or more | 439.9, 494.2, 479.8, 487.8, 503.6, 478.8 | clear |
| 1. Return per training game, 4.4M to 5.2M | 477 or more | 490.5 (243 games, standard error 10.2; `Q90` 507.3, `T80` 513.5, `T50` 521.0) | at the donor recipe's level |
| 2. Gate reading of the mean, twelve cohorts never used | all four conditions | the first fails, three hold | not at the gate's level |

| Condition of test 2 | Bar | `H13`, seed 13007, own encoder | `Q90`, seed 9029 | `T80`, seed 8017 | `T50`, seed 5011 |
|---|---|---|---|---|---|
| 1. Own play, 288 games | median 437 or more; 161 or more past 432 | **median 435; 156 (54.2%)** | 483.5; 187 | 477.5; 186 | 461.5; 179 |
| 2. Own play and greedy, 576 games | median 437 or more; 312 or more past 432 | median 443; 325 (56.4%) | 471.5; 363 | 475; 364 | 457; 355 |
| 3. Own play, each half of the cohorts | 73 or more of 144 | 74 and 82 | 93 and 94 | 100 and 86 | 93 and 86 |
| 4. Sound | no game cut below 864; at most 1% of lives waiting more than 100 actions at the serve | no game cut; no serve wait | no game cut; 7 actions | 1 cut at 864; 10 actions | 1 cut at 864; none |

The three columns on `D60`'s encoder are the earlier readings', each on
its own twelve cohorts.

## Training

`G13`: 156.8 minutes at 127.5 actions per second, 1,420 training games.
`H13`: 629.7 minutes at 137.6 actions per second, 2,383 training games.
Peak 6.84 GiB in both; no game cut.

`G13` trains at 11.2, 128.6 and 263.6 per game over its three
400,000-action stretches (`D60` 6.6, 109.3 and 249; `B60` 287 and `D50`
159.8 over the last): with the stronger plain seeds.

| Stretch | `H13` per game | Past 432 | `Q90` | `T80` | `T50` |
|---|---:|---:|---:|---:|---:|
| 0 to 0.4M | 44.3 | 0% | 71.8 | 56.9 | 60.2 |
| 0.4M to 0.8M | 267.3 | 0% | 283.1 | 292.5 | 308.3 |
| 0.8M to 1.2M | 308.0 | 1% | 357.4 | 336.3 | 340.5 |
| 1.2M to 1.6M | 332.0 | 5% | 347.3 | 370.1 | 347.6 |
| 1.6M to 2.0M | 348.0 | 4% | 365.8 | 366.3 | 370.1 |
| 2.0M to 2.4M | 349.1 | 5% | 381.6 | 395.7 | 369.9 |
| 2.4M to 2.8M | 422.4 | 21% | 503.0 | 483.7 | 471.4 |
| 2.8M to 3.2M | 439.9 | 27% | 477.4 | 482.6 | 474.4 |
| 3.2M to 3.6M | 494.2 | 37% | 467.3 | 497.0 | 481.7 |
| 3.6M to 4.0M | 479.8 | 38% | 503.3 | 533.6 | 469.7 |
| 4.0M to 4.4M | 487.8 | 49% | 510.9 | 497.3 | 449.7 |
| 4.4M to 4.8M | 503.6 | 41% | 509.3 | 492.2 | 495.5 |
| 4.8M to 5.2M | 478.8 | 39% | 505.2 | 536.2 | 549.4 |

`H13` is below all three runs on `D60`'s encoder in each of the first
eight stretches, by 13 to 81 per game, and most in the first 800,000
actions after the rate cut and the acting schedule (430.8 per game over
2.4M to 3.2M against 481.8 for the three together; difference 50.9,
standard error 8.9). From 3.2M it is inside their range in four
stretches of five (488.6 against 498.5 over 3.2M to 5.2M; difference
9.9, standard error 7.3) and 26 under the lowest in the last. Over the
test's window it is 23.3 below the three together (standard error
12.0) and passes the wall in 40% of its games against their 48% to
51%; it loses 1.52 lives per 1,000 actions there against 1.40 to 1.45.

From the rate cut and the acting schedule at 2.4M on, `H13`'s training
games are its own play: 317 of 895 pass the wall (35.4%; the three
earlier runs 44.8% to 46.5%), 158 of 367 over the window of the mean
(43.1%; 46.1% to 50.7%).

## Play

24 games per cell, `--life-loss-reset`.

| Agent | Play | Games | Past 432 | Median | Mean | At 800 or more | At 864 | Lowest | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mean, 4.0M to 5.2M | own play | 288 | 156 (54.2%) | 435 | 536.8 | 50 | 18 | 252 | 1.38 |
| mean, 4.0M to 5.2M | greedy | 288 | 169 (58.7%) | 453.5 | 552.0 | 57 | 4 | 282 | 1.38 |
| 5.2M checkpoint | own play | 144 | 71 (49.3%) | 431.5 | 501.9 | 17 | 3 | 239 | 1.53 |
| mean, 4.0M to 5.2M | temperature 1 without the mix | 144 | 56 (38.9%) | 428 | 486.5 | 14 | 3 | 182 | 1.59 |

Games past 432 of 24 (median) by cohort:

| Cohort | Mean, own play | Mean, greedy | 5.2M, own play | Mean, temperature 1 without the mix |
|---|---|---|---|---|
| 4000538516 | 11 (429.5) | 13 (439) | 12 (435) | 11 (431) |
| 4000556776 | 12 (434) | 13 (454.5) | 13 (434) | 6 (423.5) |
| 4000608276 | 12 (438.5) | 16 (488) | 9 (412) | 13 (437.5) |
| 4000640312 | 12 (432) | 12 (432.5) | 8 (426) | 8 (429) |
| 4000655743 | 14 (480) | 18 (651) | 15 (450.5) | 10 (428) |
| 4000685565 | 13 (433.5) | 15 (472.5) | 14 (439.5) | 8 (428.5) |
| 4000728010 | 15 (472) | 17 (600.5) | | |
| 4000768114 | 8 (419) | 16 (484) | | |
| 4000781024 | 14 (451) | 9 (426.5) | | |
| 4000818535 | 16 (631) | 13 (434) | | |
| 4000842614 | 14 (473) | 16 (498) | | |
| 4000854400 | 15 (461.5) | 11 (430) | | |

Of the mean's 24 cells 20 are at 12 of 24 or more (ten of twelve in
each play; the lowest are 8 in own play and 9 greedily). Own play's
share has a 95% interval of .484 to .599, the pooled share .524 to
.605. No game of any arm is cut at the action cap and no life waits at
the serve (the longest wait is 8 actions, at temperature one).

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest | Reach 400 | Lives left on reaching 400 | A move among the last two actions, wide |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean, own play | .978 (15,093) | .94 | .929 (15,640) | .89 | .85 | 2.91 | .72 |
| mean, greedy | .979 (15,226) | .94 | .929 (15,732) | .89 | .88 | 3.12 | .73 |
| 5.2M, own play | .974 (7,400) | .93 | .914 (6,156) | .87 | .83 | 2.92 | .72 |
| mean, temperature 1 without the mix | .973 (6,948) | .94 | .913 (6,122) | .87 | .88 | 2.70 | .74 |
| `Q90`'s mean, own play | .981 (15,839) | .95 | .941 (19,324) | .91 | .95 | 3.02 | .60 |
| `T80`'s mean, own play | .981 (15,706) | .95 | .938 (18,560) | .90 | | 3.17 | .60 |
| `T50`'s mean, own play | .983 (15,743) | .96 | .941 (19,854) | .91 | | 3.07 | .67 |
| `Q90` at 5.2M, own play | .979 (8,010) | .95 | .929 (7,697) | .89 | .84 | 2.94 | .71 |
| the gate's planner, 40 games | .985 | .959 | .938 | .908 | | | |

## Observations

- **The agent returns fewer balls than the three on `D60`'s encoder,
  in both plays, and the games show it in own play.** The mean returns
  .929 of narrow-paddle balls in own play and greedily (the three
  means .938 to .941 in own play, .937 to .939 greedily) and .978 to
  .979 of wide-paddle balls (.981 to .983 and .979 to .981). In games
  past the wall own play is 23 to 31 of 288 under each of the three
  (standard errors 11.7 to 11.8; 9.7 points under the three together,
  standard error 3.4) and greedy play 7 to 9 (standard errors 11.7 to
  11.8).
- **The averaged agent plays where single checkpoints of the donor
  recipe do.** Its return rates (.978 and .929) are those of `Q90` at
  5.2M (.979 and .929) and of `T80`'s four late checkpoints (.977 and
  .928), and its share past the wall (54.2%) is near theirs (52.8% and
  48%). Averaging still helps it: against its own 5.2M checkpoint on
  the same six cohorts it returns more balls (wide .974 to .978,
  narrow .914 to .929) and loses fewer lives (1.53 to 1.39 per 1,000
  actions); in games past the wall the gain is 3 of 144 (74 against
  71, standard error 8.5), where `Q90`'s mean gained 17 in own play on
  its six (93 against 76). The single checkpoint it starts from is the
  weaker one (narrow .914 against `Q90`'s .929).
- **The paddle moves into contact as often after averaging as before.**
  A move among the last two actions precedes .72 of the mean's
  wide-paddle descents and .72 of its 5.2M parent's; the three means on
  `D60`'s encoder are at .60, .60 and .67 (`Q90`'s parent .71). Per
  kind of descent the mean returns what they do (wide .993 with the
  paddle still and .972 moving; narrow .971 and .912; theirs .995 to
  .996 and .970 to .976, .977 and .912 to .922).
- The endgame is the usual one: the mean reaches 400 in 85% of
  own-play games (`Q90`'s mean 95%) with 2.91 lives left (3.02 to
  3.17), takes 28.8 actions per point over 410 to 432 (every earlier
  set but `N90`'s 24 to 35), and 90 of its 288 own-play games end
  between 400 and 432. Whether a game passes follows the lives left at
  400 (4 of 35, 20 of 51, 59 of 82, 51 of 56 and 22 of 22 with one to
  five).
- **The reading of the encoder made before the data pointed the right
  way.** `G13`'s encoder sat with seed 6007's two or just below them
  (ball's x 8.4 px against 8.0; variance-weighted ball share .320
  against .363), and the expectation written then was a run a little
  below the donor recipe's. `H13` trains 23.3 per game below the three
  over the test's window (standard error 12.0) and 23.2 below over
  2.4M to 5.2M (standard error 5.8). One run: the seed differs too.
- At temperature one without the mix the mean passes the wall in 56 of
  144 games with a median of 428 (the three means 62 to 72) and returns
  .973 and .913.
- Frozen play agrees with training: 43.1% of training games over the
  window of the mean pass the wall, the frozen 5.2M checkpoint 49.3%
  in own play.
- The weights walk as `Q90`'s did (the actor's relative distance
  between checkpoints .043 at 200,000 actions and .090 at 800,000,
  the world model's .138 and .253; the seven parents .033 to .061 from
  the mean in the actor), so the mean sits in the same geometry.
  Learner reports from 2.4M: latent loss .033 to .039 (`Q90` .030 to
  .032), dynamics KL 4.8 to 5.5 (4.3 to 5.0), policy entropy in
  imagination 2.31 to 2.41 nats, return scale 133 to 139.
- `G13`'s twelve encoder tensors are in `H13` unchanged at every
  checkpoint read and in the mean.

## Reading

By the declaration the reading is its second row: the level depends on
the encoder a run starts from; the gate-level readings on record are
for the recipe with `D60`'s encoder, and growing such an encoder
reliably is the open problem.

How far from nothing: on a seed never used, with an encoder grown on
that seed and nothing chosen, the averaged agent passes the first wall
in 54.2% of own-play games (median 435), 58.7% of greedy games (median
453.5) and 56.4% pooled (median 443), against a gate of a median near
437 with most games past 432. Conditions 2 to 4 hold (the first half of
the cohorts by one game) and the own-play bar is missed by five games
of 288, inside that count's standard error (8.4); by the rule of
December 5 that is not met. Against the three agents on `D60`'s encoder it is 8 to 11
points of own-play games lower.

What the run does not say is why. `G13`'s encoder read slightly weaker
than `D60`'s before the data, and `H13` is behind from its first
400,000 actions, which is what a weaker encoder would do; but the seed
differs too, and the recipe has not been run on seed 13007 with
`D60`'s encoder. That run would separate the two; it is not part of
this declaration.

The gate stays recorded as **not met**: from nothing the procedure is
just short in own play, and for the agents that are at the level the
question of which play the gate asks for is still the user's.

## Limits

- One seed and one draw of an encoder: a miss by five games does not
  say how often the procedure from nothing misses, or by how much.
- The encoder and the seed both differ from the three earlier runs.
- The three earlier readings are on other cohorts; the comparison of
  counts is between cohort sets as well as agents.
- One mean of one run; the parent control is one checkpoint in own
  play on half the cohorts, with no greedy cells.
- The seed spends 6.4M actions (1.2M growing the encoder, 5.2M on it)
  and 13.1 hours of training.

## Disclosures

- Training pace was 127.5 and 137.6 actions per second (`Q90` 142.7).
- The card was lent to another project's session between training and
  the cells (20:38 to 20:46 UTC) and after the cells (21:53 to 23:10
  UTC), at its request for tests its user had asked for; its builds
  ran at low priority while the cells ran (21:26 to 21:29 UTC, about
  9 GB of host memory) and no cell was disturbed. The CPU replays ran
  after its release, 23:10 to 23:42 UTC.
- The 108 frozen duplicates the cells wrote (8.2 GiB) were deleted
  after each was verified against a kept checkpoint
  (`cleanup-20261210b/` under the root): 67,235 MiB free.
