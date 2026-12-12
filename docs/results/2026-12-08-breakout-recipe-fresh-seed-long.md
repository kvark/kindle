# The recipe on a fresh seed at 6.8M actions: the level repeats, length past 5.2M is flat, own play passes the wall in 48% of games: `T80`

Result of [the declaration](../experiments/2026-12-07-breakout-recipe-fresh-seed-long.md).
Root `/x/Temp/kindle-breakout-acting-20261207`, `queue-63.json` (57
jobs, guards `guards-63`); readings in `analysis/`
(`train-returns63.txt`, `cells63.txt`, `online-frozen63.txt`,
`pool-rates63.txt`, `T80-*-width-speed.txt`,
`serve-delay-pooled-T80-*.txt`, `learner-metrics63.txt`, the dump
readings `*-T80-6800000.txt`, and the post hoc `stall63.txt`,
`stall63b.txt`, `endgame-ascents-T80-6800000.txt`,
`endgame-descents-T80.txt`, `band-value-T80-6800000.txt`). `T80` is
[`T50`](2026-12-07-breakout-acting-schedule.md)'s training command with
`--seed 8017 --steps 6800000 --checkpoint-every 200000`: the recipe as
it stands (`D60`'s encoder transplanted and frozen, byte replay,
learning rates cut to a quarter and environment actions drawn at
temperature .1 without the uniform mix from update 150,000) on a seed
not used before, at the length `L60` was meant to reach. Training ran
from 13:06 UTC December 7 to 03:34 UTC December 8: 868 minutes of wall
time, 787 of them running (144.0 actions per second, peak 6.84 GiB);
the cells finished at 05:09 UTC. No kernel fault record. The design was
the assistant's; the user was not asked.

**Result.** Neither stop rule triggers, test 1 reads "repeats", test 2
reads "flat", and the pre-declared gate reading is **not at the gate's
level**. The fresh seed trains at 513.5 per game over 4.4M to 5.2M
(`T50` 521.0) and at 530.2 over 6.0M to 6.8M. Over the four late
checkpoints and both cohort sets its own play passes the first wall in
274 of 576 games (48%; bar 311) with a median of 431 and a mean of
520.7, and its greedy play in 276 of 576; one checkpoint of four is
above one half. Own play returns .977 of wide-paddle and .928 of
narrow-paddle balls (the planner the gate was set from: .980 and .937).
By the rule of December 5 the gate is not met.

## Checks

- Not a twin of anything. The command differs from `T50`'s in the
  seed, the length and the checkpoint cadence only (asserted by the
  queue builder).
- Stop rules: the return per training game over 0.8M to 1.2M is 336.3
  (bar 250; seeds 5011 and 6007 on this encoder 340.5 and 336.4); the
  lowest 400,000-action stretch from 2.8M on is 482.6 (bar 380).
- The unit was frozen from 19:36:47 to 20:57:44 UTC December 7 (81
  minutes, at 3.37M actions) for another project's benchmarks on the
  card, requested by that project's session, and thawed on its
  release. The training job used 52,087 s of its 86,400 s limit.
- Before the schedule the seed follows the two earlier seeds on this
  encoder: 56.9, 292.5, 336.3, 370.1, 366.3 and 395.7 per training game
  over the six stretches to 2.4M (`T50`, whose games to 2.4M are
  `L50`'s: 60.2, 308.3, 340.5, 347.6, 370.1 and 369.9).

## Declared tests

| Test | Bar | Measured | |
|---|---|---:|---|
| 1. Return per training game, 4.4M to 5.2M | higher above 553; repeats 489 to 553; lower below 489 | 513.5 (225 games, standard error 11.3; `T50` 521.0, difference -7.5, standard error 16.1) | **repeats** |
| 2. Return per training game, 6.0M to 6.8M less 4.4M to 5.2M | rising 32 or more; flat between; falling -32 or less | 530.2 (220 games, standard error 11.8) less 513.5 = +16.7 (standard error 16.3) | **flat** |

The gate reading, on the cells at 5.6M, 6.0M, 6.4M and 6.8M:

| Condition | Bar | Measured | |
|---|---|---:|---|
| 1. Own play past the first wall | 311 of 576 or more | 274 of 576 (48%) | fails |
| 2. Own play on each cohort set | more than half of 288 | standard 139, new 135 | fails |
| 2. Own play by checkpoint | more than half of 144 at three of four | 66, 70, 58, 80 | fails |
| 3. Own and greedy play pooled | more than half of 1,152 | 550 (48%); median 431 | fails |
| 4. Games cut at the action cap | 0 | 0 of 1,152 | holds |
| 4. Lives waiting more than 100 actions at the serve | at most 1% at each checkpoint | 0 (no life waits one action, in either mode) | holds |

**Not at the gate's level.**

## Training games

Return per game by 400,000-action stretch (games by the action at which
they ended); games past 432 and lives lost per 1,000 actions (five per
game over the games' actions) beside it.

| Stretch | `T80` | past 432 | lives / 1,000 | `T50` | past 432 | lives / 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| 2.0M to 2.4M (before the schedule) | 395.7 | 19 of 163 | 2.04 | 369.9 | 14 of 169 | 2.13 |
| 2.4M to 2.8M | 483.7 | 56 of 121 | 1.54 | 471.4 | 54 of 125 | 1.57 |
| 2.8M to 3.2M | 482.6 | 43 of 122 | 1.52 | 474.4 | 56 of 123 | 1.56 |
| 3.2M to 3.6M | 497.0 | 55 of 114 | 1.42 | 481.7 | 66 of 123 | 1.50 |
| 3.6M to 4.0M | 533.6 | 58 of 110 | 1.37 | 469.7 | 43 of 127 | 1.62 |
| 4.0M to 4.4M | 497.3 | 50 of 118 | 1.47 | 449.7 | 50 of 134 | 1.66 |
| 4.4M to 4.8M | 492.2 | 46 of 116 | 1.47 | 495.5 | 44 of 117 | 1.50 |
| 4.8M to 5.2M | 536.2 | 63 of 109 | 1.35 | 549.4 | 70 of 105 | 1.30 |
| 5.2M to 5.6M | 497.5 | 56 of 121 | 1.52 | | | |
| 5.6M to 6.0M | 516.0 | 57 of 117 | 1.47 | | | |
| 6.0M to 6.4M | 523.6 | 57 of 112 | 1.39 | | | |
| 6.4M to 6.8M | 537.1 | 54 of 108 | 1.35 | | | |

Standard errors are 13 to 18 per stretch. In 800,000-action windows
from 2.8M the run is at 489.5, 514.8, 513.5, 506.6 and 530.2 per game
with 42%, 47%, 48%, 47% and 50% of games past the wall; the slope over
2.8M to 6.8M is 3.9 per 400,000 actions (standard error 1.7). Of the
1,268 training games after 2.4M, 595 pass the wall (47%), 161 score
800 or more and 27 clear both walls at 864 (`T50`: 8 of 854; `L50` and
`L60`, sampled play with the mix: 7 of 1,014 and 6 of 1,405).

## Frozen cells

Games past 432 of 72, with the median, by checkpoint and cohort set
(standard: 4000313131, 4000777001, 4000022003; new: 4000818181,
4000929293, 4000131415). Own play is the runner's sampled mode of a
checkpoint that carries the acting schedule.

| Checkpoint | Own play, standard | Own play, new | Greedy, standard | Greedy, new |
|---|---:|---:|---:|---:|
| 5.2M | 41 (437.5) | | 33 (428) | |
| 5.6M | 33 (431) | 33 (428) | 35 (431.5) | 39 (447) |
| 6.0M | 36 (432.5) | 34 (431) | 38 (447) | 31 (428) |
| 6.4M | 29 (427.5) | 29 (427.5) | 31 (429) | 30 (427.5) |
| 6.8M | 41 (435.5) | 39 (442) | 35 (431.5) | 37 (435) |
| 5.6M to 6.8M | 139 of 288 | 135 of 288 | 139 of 288 | 137 of 288 |

| Four late checkpoints, both sets | Games | Past 432 | Median | Mean | 400 or more | 800 or more | At 864 | Under 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Own play | 576 | 274 (48%) | 431 | 520.7 (standard error 7.4) | 502 | 88 | 12 | 1 |
| Greedy | 576 | 276 (48%) | 431 | 502.7 (6.6) | 497 | 68 | 13 | 1 |

At 5.2M, where `T50` and `L50` have cells on the same cohorts: `T80`
own play 41 of 72 and greedy 33; `T50` 28 and 32; `L50` sampled 19 and
greedy 27.

Balls returned, the four late checkpoints pooled (descents in
brackets; fastest is 13 px per action or more):

| Play | Wide | Wide, fastest | Narrow | Narrow, fastest |
|---|---:|---:|---:|---:|
| `T80` own play | .977 (30,764) | .938 | .928 (29,793) | .885 |
| `T80` greedy | .976 (30,499) | .940 | .926 (28,867) | .880 |
| `T50` own play, 4.4M to 5.2M | .976 (11,704) | .944 | .925 (10,799) | .885 |
| `T50` greedy | .978 (12,166) | .957 | .930 (11,618) | .888 |
| The gate's planner (20 games) | .980 | | .937 | .904 |

By checkpoint own play returns .974 to .979 wide and .927 to .928
narrow. Of own play's 2,880 lost balls, 2,157 are on the narrow paddle
and 1,603 are its fastest balls. A move among the last two actions:
.61 to .73 of wide descents and .61 to .68 of narrow ones; a narrow
paddle that is still for both returns .966 to .976, one that moves
.896 to .910.

## Observations

- **Online and frozen play agree on this seed.** The training games of
  the 400,000 actions before each checkpoint against that checkpoint's
  own-play cells, share past the wall: .578 and .569 at 5.2M, .463 and
  .458 at 5.6M, .487 and .486 at 6.0M, .509 and .403 at 6.4M, .500 and
  .556 at 6.8M (differences +.009, +.004, +.001, +.106 and -.056, each
  with a standard error of .06 to .075). Pooled over the four late
  checkpoints: training games 224 of 458 (49%), frozen own play 48%,
  greedy 48%. `T50`'s last stretch (67% of training games past the
  wall against 42% frozen) does not recur; it reads as a high draw.
- **Checkpoints differ by more than their games alone would give, not
  by much:** 66, 70, 58 and 80 of 144 in own play (a chi-square of 7.0
  on 3 degrees of freedom against a common share).
- Learner reports from 2.4M: latent loss .030 to .036 (`T50` .031 to
  .035), dynamics KL 4.5 to 5.5 (4.8 to 5.3), policy entropy in
  imagination 2.24 to 2.39 nats (2.17 to 2.33), return scale 133 to
  143 (133 to 139). Nothing moves with the level.
- The dump at 6.8M: the state reads the paddle to 2.7 px, the ball's x
  to 3.6 and its height to 3.0, the landing relative to the paddle one
  action out to 7.7 (`T50` at 5.2M: 3.2, 3.9, 3.4 and 7.5); the
  critic's value is 1.46 times the real discounted per-life return
  (50.5 against 34.5; `T50` 1.32) with a correlation of .68. The reset
  probe on the teacher's play reads the ball within 8 px .73 (`T50`
  .68) and the paddle to 9.6 px (6.5).

## Post hoc: where the games end

CPU, from the cell logs and the dump; not declared.

**Most games reach the last bricks of the first wall and end there.**
Of the 576 own-play games 502 reach 400 (87%); 228 end between 400 and
432 (40%), 154 of them between 420 and 432; 274 pass. The score and
action at every lost life give, by score band:

| Score band | Lives lost (of 2,880) | Actions per point | Lives lost per 1,000 actions | Points per life lost |
|---|---:|---:|---:|---:|
| 0 to 100 | 456 | 7.9 | 1.01 | 126 |
| 100 to 200 | 145 | 4.0 | 0.64 | 394 |
| 200 to 300 | 200 | 3.8 | 0.93 | 284 |
| 300 to 380 | 449 | 5.4 | 1.91 | 98 |
| 380 to 410 | 422 | 11.6 | 2.40 | 36 |
| 410 to 432 | 653 | 29.2 | 2.57 | 13 |
| 432 to 600 | 325 | 8.8 | 1.20 | 94 |
| 600 to 800 | 96 | 4.3 | 0.85 | 275 |
| 800 to 864 | 134 | 12.0 | 3.02 | 28 |

The stretch from 380 to 432 is 12% of the wall's points and takes 37%
of all lives lost; the last 22 points take 23%. Whether a game passes
is decided by the lives it has left at 400: 3 of 85 pass with one, 36
of 126 with two, 102 of 149 with three, 97 of 105 with four and 36 of
37 with five (2.77 left on average). Greedy play gives the same table
(29.5 actions per point and 2.60 lives per 1,000 actions over 410 to
432).

**The cause is exposure, not worse play.** On the 6.8M dump every
paddle return scores before the ball is back while the wall is whole
(1.00 below 300 and again from 432 to 600), .77 of them from 300 to
380, .41 from 380 to 410 and .25 from 410 to 432 (0.8 points per round
trip of about 30 actions), and each round trip there carries a .07 to
.08 chance of losing the ball. Per descent the cells show no
weakness specific to the end of the wall: the narrow paddle's fastest
balls are returned .879 and .888 over 380 to 410 and 410 to 432 against
.874 to .905 in every other band, its slower ones .961 and .965 against
.956 to .970.

**No run does this faster.** Actions per point over 410 to 432 are 28
to 34 in every run and mode read (`T80`, `T50`, `L50`, `L60`, `D60`,
`N60`; sampled, own and greedy play); what differs between them is the
lives lost per 1,000 actions there (2.4 to 3.8) and the lives left at
400 (2.4 to 3.0).

**The agent does not know which round trip will score.** A linear
readout of the state at the return tells a scoring trip from an empty
one at AUC .56 over 380 to 432 (64 principal components, held out by
lane; a crude readout on about 500 returns) and the critic's value two
actions later at .66. The critic's value is 5 to 11 over 380 to 432
against 108 mid-wall and 79 at the start of the second wall, and the
policy's entropy is highest there (2.7 nats over all rows, the maximum
being 2.89). The flat policy is not what loses the lives:
[`N60`](2026-11-24-breakout-actor-entropy-schedule.md), whose entropy
there is 1.3 to 1.5 nats against its twin `D60`'s 2.6 to 2.7, loses as
many lives per 1,000 actions in greedy play over 380 to 432 (2.74 and
2.76 against 2.29 and 2.67).

## Reading

- **The recipe repeats on a fresh seed.** Seed 8017 follows the two
  development seeds through the first 2.4M actions and under the
  schedule trains at `T50`'s level; its frozen play, on cohorts used
  before and on three new ones, is the same in own and greedy play and
  the same on both cohort sets.
- **Its level is just under the gate's.** 48% of games past the wall
  where the gate asks for most, a median of 431 against 437, and
  return rates within .003 (wide) and .009 (narrow) of the planner the
  gate was set from, whose 20 games passed the wall 11 times. Own play
  under the schedule is not the earlier protocol's sampled play, the
  encoder comes from development seed 6007, and the reading was
  declared before the run: not at the gate's level, and the gate is not
  met.
- **Length past 5.2M shows no gain under the schedule.** The window
  from 6.0M to 6.8M is 16.7 above the one from 4.4M to 5.2M (standard
  error 16.3) and the frozen checkpoints from 5.2M to 6.8M do not
  order by length (41 of 72, then 66, 70, 58 and 80 of 144). The
  recipe's length stays at 5.2M.
- **What is left is structural.** A game is decided in the last 50
  points of the first wall, where three round trips in four are empty
  and each costs the same risk as any other fast ball on the narrow
  paddle. Passing more often takes either fewer balls lost per descent
  everywhere (the narrow paddle's fastest balls are 56% of all lost
  balls) or round trips that score more often there, which no run
  shows and the state does not hold the knowledge for.

Predictions were: stop rules one in twenty each (neither triggered),
test 1 repeats six in ten (repeats), test 2 flat seven in ten (flat),
at the gate's level one in ten (not).

## Limits

- One run on one seed; the seed and the three new cohorts are what is
  held out. The encoder was grown on development seed 6007 and every
  choice of the recipe was made on seeds 22003, 5011 and 6007.
- Own play is the agent's play under its acting schedule (temperature
  .1, no uniform mix), not sampled play at temperature 1 with the mix.
- The readings under "Post hoc" were not declared; the readout of a
  scoring round trip is crude and its AUC is a lower bound on what the
  state holds. The dump is 64,000 actions of one checkpoint.
- The run was frozen once for 81 minutes; a frozen unit's buffers leave
  the card and return on thaw, and the run's pace after the thaw was
  its pace before.
- Test 1's reference, `T50`'s 521.0, includes that run's high last
  stretch.
