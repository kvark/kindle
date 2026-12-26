# `Q13`: seed 13007 on the donor encoder meets the gate-level conditions by one game and is not separated from the same seed on its own encoder

Result of [the declaration](../experiments/2026-12-10-breakout-recipe-donor-encoder-seed13007.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: run directory
`Q13-cdp-life-ratio16-96-encoderD60-freeze1-lrdrop150k-acting150k-t010-u0-5200k-s13007`,
`queue-75.json` (training, 00:04 to 10:14 UTC December 11),
`averaged/Q13-mean-4000k-5200k-7`, `queue-76.json` then
`queue-76b.json` (36 cells, 10:16 to 11:32 UTC, under the long-boot
guard wrapper), readings in `analysis/Q13-*`, `analysis/cells76.txt`,
`analysis/report74-Q13.txt` and `analysis/*q76*`. No kernel fault. The
assistant's design; the user was not asked.

[`H13`](2026-12-10-breakout-recipe-own-encoder-new-seed.md), the whole
procedure from nothing on seed 13007, missed the gate-level reading in
own play by five games, and two things differed from the three runs
that read at the level: the encoder and the seed. `Q13` is the recipe
on that seed with the encoder `D60` grew: `H13`'s command with the
donor encoder changed back. The two runs start from the same weights
outside the encoder (all 172 other world tensors, the actor and the
critic are identical; the twelve encoder tensors are `D60`'s in one and
`G13`'s in the other) and play the same first eight training games.

**Result.** Both stop rules are clear and test 1 reads **at the donor
recipe's level** (501.7 per training game over 4.4M to 5.2M; bar 477).
Test 2 reads **all four conditions hold, the first by one game**: the
averaged agent passes the first wall in **162 of 288 own-play games
with a median of 445** (bars 161 and 437) and in 316 of 576 with greedy
play pooled, with a median of 440.5 (bars 312 and 437); the cohort
halves have 80 and 82 of 144; no game is cut below 864 and no life
waits more than 100 actions at the serve. Test 3 reads **not separated**: on the same twelve
cohorts `Q13`'s mean passes the wall in 316 of 576 games and `H13`'s in
325 (own play 162 against 156, greedy 154 against 169). **On this seed
the encoder makes no difference that the cells can show, and both
agents sit at the bars, about 8 points of games under the three
earlier seeds on `D60`'s encoder** (own play 56.2% and 54.2% against
62.2% to 64.9%, those read on other cohorts). `H13`'s shortfall is not
shown to be the encoder's. Post hoc, the two agents fall short
differently: with `D60`'s encoder the agent returns the ball as the
three earlier agents do (.982 wide, .943 narrow) and reaches 400 as
often, and then takes 36 actions per point through the last 22 points
of the wall where they take 27 to 28. The gate stays recorded as not
met.

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| Stop rule 1: return per training game, 0.8M to 1.2M | 150 or more | 326.9 | clear |
| Stop rule 2: each 400,000-action stretch from 2.8M | 300 or more | 487.5, 494.0, 512.8, 482.8, 503.5, 500.0 | clear |
| 1. Return per training game, 4.4M to 5.2M | 477 or more | 501.7 (220 games, standard error 11.3; `H13` 490.5, `Q90` 507.3, `T80` 513.5, `T50` 521.0) | at the donor recipe's level |
| 2. Gate reading of the mean, `H13`'s twelve cohorts | all four conditions | all four hold, the first by one game | all four hold |
| 3. Pooled games past 432, `Q13`'s mean minus `H13`'s mean's 325 | 33 or more | -9 (316 of 576; standard error 16.9) | not separated |

| Condition of test 2 | Bar | `Q13`, seed 13007, `D60`'s encoder | `H13`, seed 13007, own encoder | `Q90`, seed 9029 | `T80`, seed 8017 | `T50`, seed 5011 |
|---|---|---|---|---|---|---|
| 1. Own play, 288 games | median 437 or more; 161 or more past 432 | **median 445; 162 (56.2%)** | 435; 156 | 483.5; 187 | 477.5; 186 | 461.5; 179 |
| 2. Own play and greedy, 576 games | median 437 or more; 312 or more past 432 | median 440.5; 316 (54.9%) | 443; 325 | 471.5; 363 | 475; 364 | 457; 355 |
| 3. Own play, each half of the cohorts | 73 or more of 144 | 80 and 82 | 74 and 82 | 93 and 94 | 100 and 86 | 93 and 86 |
| 4. Sound | no game cut below 864; at most 1% of lives waiting more than 100 actions at the serve | 1 cut at 864; longest wait 80 actions | no game cut; no serve wait | no game cut; 7 actions | 1 cut at 864; 10 actions | 1 cut at 864; none |

`Q13` and `H13` are read on the same twelve cohorts; the three other
columns are the earlier readings', each on its own twelve.

## Training

609.9 minutes at 142.1 actions per second, 2,139 training games, none
cut; peak 6.84 GiB.

| Stretch | `Q13` per game | Past 432 | `H13` | `Q90` | `T80` | `T50` |
|---|---:|---:|---:|---:|---:|---:|
| 0 to 0.4M | 76.5 | 0% | 44.3 | 71.8 | 56.9 | 60.2 |
| 0.4M to 0.8M | 287.4 | 1% | 267.3 | 283.1 | 292.5 | 308.3 |
| 0.8M to 1.2M | 326.9 | 3% | 308.0 | 357.4 | 336.3 | 340.5 |
| 1.2M to 1.6M | 354.3 | 5% | 332.0 | 347.3 | 370.1 | 347.6 |
| 1.6M to 2.0M | 363.2 | 6% | 348.0 | 365.8 | 366.3 | 370.1 |
| 2.0M to 2.4M | 368.7 | 7% | 349.1 | 381.6 | 395.7 | 369.9 |
| 2.4M to 2.8M | 466.5 | 39% | 422.4 | 503.0 | 483.7 | 471.4 |
| 2.8M to 3.2M | 487.5 | 42% | 439.9 | 477.4 | 482.6 | 474.4 |
| 3.2M to 3.6M | 494.0 | 45% | 494.2 | 467.3 | 497.0 | 481.7 |
| 3.6M to 4.0M | 512.8 | 45% | 479.8 | 503.3 | 533.6 | 469.7 |
| 4.0M to 4.4M | 482.8 | 44% | 487.8 | 510.9 | 497.3 | 449.7 |
| 4.4M to 4.8M | 503.5 | 45% | 503.6 | 509.3 | 492.2 | 495.5 |
| 4.8M to 5.2M | 500.0 | 46% | 478.8 | 505.2 | 536.2 | 549.4 |

`Q13` is ahead of `H13` in each of the first eight stretches, by 15 to
48 per game (most in the two after the rate cut: 476.8 against 430.8
over 2.4M to 3.2M, difference 46.0, standard error 12.3), and level
with it from 3.2M on (498.6 against 488.6 over 3.2M to 5.2M,
difference 10.1, standard error 9.3). Over 2.4M to 5.2M it trains at
492.2 per game against `H13`'s 470.4 (difference 21.7, standard error 7.5) and against 493.6
for the three earlier runs on `D60`'s encoder together (difference
-1.4, standard error 6.5); over the test's window the two runs of the
seed are 11.2 apart (standard error 15.2). Of its training games from
2.4M on, which are its own play, 352 of 807 pass the wall (43.6%;
`H13` 35.4%, the three earlier runs 44.8% to 46.5%), and 151 of 337
over the window of the mean (44.8%; `H13` 43.1%, the three 46.1% to
50.7%).

## Play

24 games per cell, `--life-loss-reset`.

| Agent | Play | Games | Past 432 | Median | Mean | At 800 or more | At 864 | Lowest | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mean, 4.0M to 5.2M | own play | 288 | 162 (56.2%) | 445 | 561.9 | 72 | 19 | 263 | 1.20 |
| mean, 4.0M to 5.2M | greedy | 288 | 154 (53.5%) | 438.5 | 534.8 | 53 | 8 | 173 | 1.29 |
| 5.2M checkpoint | own play | 144 | 66 (45.8%) | 431 | 492.3 | 16 | 3 | 107 | 1.37 |
| mean, 4.0M to 5.2M | temperature 1 without the mix | 144 | 62 (43.1%) | 428 | 491.1 | 17 | 1 | 238 | 1.56 |
| `H13`'s mean | own play | 288 | 156 (54.2%) | 435 | 536.8 | 50 | 18 | 252 | 1.38 |
| `H13`'s mean | greedy | 288 | 169 (58.7%) | 453.5 | 552.0 | 57 | 4 | 282 | 1.38 |
| `H13` at 5.2M | own play | 144 | 71 (49.3%) | 431.5 | 501.9 | 17 | 3 | 239 | 1.53 |
| `H13`'s mean | temperature 1 without the mix | 144 | 56 (38.9%) | 428 | 486.5 | 14 | 3 | 182 | 1.59 |

Games past 432 of 24 (median) by cohort, with `H13`'s mean's counts in
own play and greedily beside them:

| Cohort | Mean, own play | Mean, greedy | 5.2M, own play | Mean, temperature 1 without the mix | `H13`'s mean, own play | `H13`'s mean, greedy |
|---|---|---|---|---|---|---|
| 4000538516 | 12 (438) | 9 (428) | 15 (445.5) | 9 (428) | 11 | 13 |
| 4000556776 | 16 (436.5) | 17 (468.5) | 13 (469) | 12 (432) | 12 | 13 |
| 4000608276 | 7 (428) | 11 (429.5) | 9 (428) | 12 (432.5) | 12 | 16 |
| 4000640312 | 18 (476) | 10 (429.5) | 7 (427.5) | 10 (428) | 12 | 12 |
| 4000655743 | 16 (496) | 12 (435) | 10 (430.5) | 11 (431) | 14 | 18 |
| 4000685565 | 11 (431.5) | 11 (431) | 12 (433.5) | 8 (426) | 13 | 15 |
| 4000728010 | 11 (429) | 16 (465) | | | 15 | 17 |
| 4000768114 | 16 (484.5) | 13 (472) | | | 8 | 16 |
| 4000781024 | 16 (461.5) | 15 (476) | | | 14 | 9 |
| 4000818535 | 15 (765.5) | 15 (451.5) | | | 16 | 13 |
| 4000842614 | 13 (450.5) | 11 (428) | | | 14 | 16 |
| 4000854400 | 11 (431) | 14 (500.5) | | | 15 | 11 |

Of the mean's 24 cells 15 are at 12 of 24 or more (eight of twelve in
own play, seven greedily; the lowest are 7 and 9). Own play's share has
a 95% interval of .505 to .620, the pooled share .508 to .589. One
own-play game is cut at the action cap, at 864 points; no life waits
more than 100 actions at the serve (the longest wait is 80 actions in
own play and 46 greedily).

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest | Reach 400 | Lives left on reaching 400 | Past 432 of games reaching 400 | Actions per point, 410 to 432 | A move among the last two actions, wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean, own play | .982 (15,417) | .96 | .943 (20,285) | .91 | .93 | 3.02 | .60 | 36.3 | .74 |
| mean, greedy | .980 (15,182) | .96 | .939 (18,545) | .90 | .91 | 3.01 | .59 | 36.5 | .73 |
| 5.2M, own play | .973 (7,487) | .92 | .936 (8,093) | .90 | .85 | 2.91 | .54 | 36.0 | .76 |
| mean, temperature 1 without the mix | .979 (7,353) | .96 | .917 (6,760) | .88 | .89 | 3.00 | .48 | 28.7 | .75 |
| `H13`'s mean, own play | .978 (15,093) | .94 | .929 (15,640) | .89 | .85 | 2.91 | .63 | 28.8 | .72 |
| `H13`'s mean, greedy | .979 (15,226) | .94 | .929 (15,732) | .89 | .88 | 3.12 | .67 | 28.7 | .73 |
| `Q90`'s mean, own play | .981 (15,839) | .95 | .941 (19,324) | .91 | .95 | 3.02 | .68 | 26.8 | .60 |
| the gate's planner, 40 games | .985 | .959 | .938 | .908 | | | | | |

## Observations

- **The two agents of the seed are level in games past the wall and
  differ in how they get there.** On the same cohorts they are 6
  own-play games of 288 apart (standard error 11.9), 15 the other way
  greedily and 9 the other way pooled; first half 80 against 74, second
  half 82 against 82; at temperature one without the mix 62 against 56
  of 144.
- **With `D60`'s encoder the agent returns the ball as the three
  earlier agents on that encoder do.** `Q13`'s mean returns .982 of
  wide-paddle and .943 of narrow-paddle balls in own play (theirs .981
  to .983 and .938 to .941; `H13`'s .978 and .929) and reaches 400 in
  269 of 288 games with 3.02 lives left (`Q90`'s mean 273 with 3.02;
  `H13`'s 246 with 2.91, difference 23, standard error 7.3). Post hoc,
  this is where the encoder shows in play.
- **Its games are lost in the last bricks, to pace.** Of the games
  that reach 400, .60 pass the wall (`Q90`'s mean .68, `H13`'s .63):
  over 410 to 432 points it takes 36.3 actions per point in own play
  and 36.5 greedily (standard error 2.0 each, by a bootstrap over
  games), where the three earlier means take 26.8 to 28.3 in own play
  and 29.2 to 30.5 greedily, `H13`'s 28.8 and 28.7 and single
  checkpoints of earlier runs 28 to 31; in own play it is 7.5 to 9.5
  slower than each of the four other means (standard error 2.4 to
  2.5). Only the entropy-cut agent `N90` was as slow (37 to 41). Per
  descent it is no worse there (narrow paddle .945 at 400 to 432
  against `Q90`'s .944); it makes more round trips for the same points
  (8,359 narrow descents in that band against 7,340) and so loses
  about .076 lives per point there against .066 to .071. The single
  5.2M checkpoint is as slow (36.0, standard error 3.6), so the pace
  is the run's, not the mean's. At temperature one without the mix the
  mean takes 28.7 actions per point there (standard error 1.7) and
  loses more lives for another reason (narrow paddle .917); the three
  earlier means are slower at temperature one than in own play (29.1
  to 32.3 against 26.8 to 28.3), so the direction is this run's too.
- Why this run is slow there is not explained. The policy's entropy in
  imagination does not account for it: over the window of the mean
  `Q13` is the lowest of the five plain runs by little (2.16 to 2.20
  nats; `T80` 2.24 to 2.25, `T50` 2.24 to 2.33, `Q90` 2.30 to 2.33,
  `H13` 2.35 to 2.41), where the entropy-cut run was at 1.07 to 1.17.
- Averaging helps this run as it helped `Q90`: the mean passes the wall
  in 80 of 144 own-play games on the six cohorts where its 5.2M parent
  passes it in 66 (standard error 8.4; `Q90` 93 against 76, `H13` 74
  against 71), and returns .982 and .943 against the parent's .973 and
  .936.
- In training the donor encoder is worth 15 to 48 per game in each of
  the first eight stretches, most just after the rate cut, and nothing
  that shows from 3.2M on; over the window of the mean 44.8% of `Q13`'s
  training games pass the wall against `H13`'s 43.1% and 46.1% to 50.7%
  for the three earlier runs. The frozen 5.2M checkpoint agrees with
  training (45.8% in own play).
- Against the three earlier agents on `D60`'s encoder `Q13`'s mean is
  17 to 25 own-play games of 288 lower (7.6 points under the three
  together, standard error 3.3), 22 to 24 lower greedily and 39 to 48
  of 576 lower pooled (7.8 points, standard error 2.4). The two agents
  of seed 13007 together are 8.7 points of own-play games under those
  three (standard error 2.6).
- The weights walk as in the earlier runs (the actor's relative
  distance between checkpoints .046 at 200,000 actions and .097 at
  800,000, the world model's .140 and .257; the parents .035 to .067
  from the mean in the actor). Learner reports from 2.4M: latent loss
  .029 to .034 (`H13` .033 to .039), dynamics KL 4.6 to 5.4, return
  scale 130 to 138.
- The mean at temperature one without the mix passes the wall in 62 of
  144 games with a median of 428, as the three earlier means do (62 to
  72).

## Reading

The declaration reads the same cells twice, and the two readings do
not agree. By test 2 the row "all four hold" applies, and its text
says that on this pair the shortfall is the encoder's. By test 3,
declared for that question, the encoder's effect is not separated: the
first condition holds by one game where `H13` missed it by five, and
the bar falls between two agents the cells do not tell apart. The
cautious reading is taken: **`Q13` is recorded as at the bars, not as a
fourth seed at the gate's level with room, and the encoder is not
shown to be what kept `H13` under them.**

What the pair does show. The donor encoder made the run learn sooner
and, post hoc, return more balls and reach 400 more often; it did not
make it pass the first wall more often, because this run is slow
through the last bricks. Each agent of seed 13007 falls short of the
three earlier agents for its own reason, the one on its own encoder in
balls returned, the one on `D60`'s in the pace of the endgame, and
both end about 8 points of games under them. The reservation that
`H13` was written to test, that the gate-level readings need `D60`'s
encoder, is not supported on the one seed where it was tested: from
nothing the procedure plays as the recipe does there.

Over four seeds on `D60`'s encoder the recipe's averaged agent now
passes the first wall in 64.6%, 62.2%, 64.9% and 56.2% of 288 own-play
games, with medians of 477.5, 461.5, 483.5 and 445; the planner the
gate was set from passes it in 27 of 40 games with a median of 504.
All four meet the four conditions written in advance, the fourth by
one game. What separates the fourth from the others is not the ball
at the paddle, which all four return at the planner's rates, but how
many round trips the last 22 points of the wall take: 36 actions per
point against 27 to 28. That stretch is where games are decided
([`T80`](2026-12-08-breakout-recipe-fresh-seed-long.md)), nothing in
the recipe is known to steer it, and it differs between runs by a
third. The counts of the earlier three were read on other cohorts;
whether a set of cohorts can move a count by this much has not been
measured.

The gate stays recorded as **not met**: a pass by one game is doubt,
and which play the gate asks for is still the user's to say.

## Limits

- One pair on one seed.
- The three earlier agents were read on other cohorts (two other sets
  of twelve); the comparison of counts with them is between cohort
  sets as well as agents. The return rates, the share of games
  reaching 400 and the pace of the endgame are properties of the play
  and are less exposed to that than the counts.
- The twelve cohorts are used a second time, with `H13`'s reading
  known when `Q13`'s cells ran.
- One mean of one run; the parent control is one checkpoint in own
  play on half the cohorts.
- The readings of return rates, of games reaching 400, of the pace of
  the endgame and of the policy's entropy are post hoc, and the pace
  is the one of several such readings that stood out; its estimate
  spreads a life's actions evenly over its points.

## Disclosures

- `queue-76` stopped in its third cell at 10:21 UTC on the guard's
  kernel-journal read exceeding its 3-second limit while the cell was
  at a periodic write (no kernel fault record; the whole boot's kernel
  journal was read again before the relaunch). The cell was cut with
  21 of its 24 games finished; its partial files are in the run
  directory's `interrupted-76/`, and the 34 remaining cells, that one
  among them, ran unchanged as `queue-76b`
  (`make_remaining_queue76b.py`). The rerun repeats those 21 games
  exactly.
- The card was lent to another project's session before the launch
  (23:42 to 00:04 UTC, two sweeps) and after the cells (11:33 to 12:23
  UTC), at its request for work its user had asked for. The CPU
  replays ran after its release, 12:22 to 12:58 UTC.
- The 111 frozen duplicates the cells wrote (8.4 GiB) were deleted
  after each was verified against a kept copy (`cleanup-20261211/`
  under the root): 54,758 MiB free. Under the long-boot wrapper each
  job's guard directory keeps a 61 MB copy of the boot's kernel
  journal, 2 GiB for a 36-cell queue; these were left.
