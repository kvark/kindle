# Acting without the uniform mix at temperature .1 after the rate cut: learning holds, the learner is unchanged, own play passes the wall in 43% of games: `T50`

Result of [the declaration](../experiments/2026-12-07-breakout-acting-schedule.md).
Root `/x/Temp/kindle-breakout-acting-20261207`, `queue-61.json` then
`queue-61b.json`; readings in `analysis/` (`train-returns61.txt`,
`cells61.txt`, `T50-*-width-speed.txt`, `serve-delay-pooled-T50.txt`,
`learner-metrics61.txt`). `T50` is
[`L50`](2026-12-05-breakout-budget-after-cut.md)'s training command
(held-out seed 5011 on `D60`'s frozen encoder, byte replay, learning
rates cut to a quarter from update 150,000, 5.2M actions) with
`--acting-drop-update 150000 --acting-temperature 0.1 --acting-unimix
0`: from 2.4M actions on the agent draws its environment actions
without the 1% uniform mix at temperature .1. Training ran from 01:46
to 11:54 UTC December 7 (608 minutes, 142.6 actions per second, peak
6.84 GiB); the cells finished at 12:33 UTC. No kernel fault record. The
design was the assistant's; the user was not asked.

**Result.** Test 1 holds, test 2 is not separated, test 3 passes.
Under its own near-greedy play the agent keeps learning as `L50` did
and trains at 521.0 per game over 4.4M to 5.2M (`L50` 445.5); its
greedy play is `L50`'s (106 against 103 of 216 games past the first
wall); and its own play, the frozen "sampled" mode of its checkpoints,
passes the wall in 92 of 216 games (`L50`'s sampled play 61), returning
.976 of wide-paddle balls and .925 of narrow-paddle balls (greedy .978
and .930). The schedule moves the agent's own play to within 14 games
of 216 of its greedy play and does not make a better learner. The
development reading against the gate is below it (pooled median 431,
46% of games past the wall); the gate is not met.

## Checks

- Twin of `L50` through the schedule's update: the first 1,387 training
  games are identical (step, stream, return and length); the first
  that differs ends at action 2,400,872. The 2.4M checkpoint is
  identical tensor for tensor (184 of 184).
- Stop rule (a 400k stretch from 2.8M on below 380 per training game):
  not triggered; the lowest is 449.7.

## Declared tests

| Test | Bar | Measured | |
|---|---|---:|---|
| 1. Return per training game, 4.4M to 5.2M | holds 464 or more; partly 446 to 464; harm below 446 | 521.0 (222 games, standard error 11.5; `L50` 445.5, difference 75.5, standard error 14.5) | **holds** |
| 2. Greedy cells at 4.4M, 4.8M and 5.2M, games past 432 of 216 | better 124 or more; not separated 82 to 123; worse below 82 (`L50` 103) | 106 | **not separated** |
| 3. Own-play cells at the three checkpoints, games past 432 of 216 | 82 or more | 92 | passes |
| 3. Games cut at the action cap | 0 | 0 of 216 | passes |
| 3. Lives waiting more than 100 actions at the serve, each checkpoint | at most 1% | 0 (longest wait 4 actions; greedy 12) | passes |

The gate, as a development reading over the three late checkpoints:
pooled median 431 against 437; games past 432 in own play 92 of 216
(43%) and pooled 198 of 432 (46%) against one half. Not at that level,
on a seed in development use.

## Training games

Return per game by 400,000-action stretch (games by the action at which
they ended). Lives per 1,000 actions is five per game over the games'
actions. From 2.4M on `T50`'s games are its own near-greedy play and
`L50`'s are sampled play with the mix, so the rows compare the agents'
play, not the learners.

| Stretch | `T50` | games | past 432 | lives per 1,000 | `L50` | games | past 432 | lives per 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.0M to 2.4M (twins) | 369.9 | 169 | 14 | 2.13 | 369.9 | 169 | 14 | 2.13 |
| 2.4M to 2.8M | 471.4 | 125 | 54 | 1.57 | 412.5 | 153 | 23 | 1.92 |
| 2.8M to 3.2M | 474.4 | 123 | 56 | 1.56 | 421.0 | 146 | 35 | 1.82 |
| 3.2M to 3.6M | 481.7 | 123 | 66 | 1.50 | 429.2 | 146 | 31 | 1.81 |
| 3.6M to 4.0M | 469.7 | 127 | 43 | 1.62 | 416.0 | 148 | 23 | 1.91 |
| 4.0M to 4.4M | 449.7 | 134 | 50 | 1.66 | 439.2 | 146 | 35 | 1.80 |
| 4.4M to 4.8M | 495.5 | 117 | 44 | 1.50 | 446.2 | 137 | 40 | 1.73 |
| 4.8M to 5.2M | 549.4 | 105 | 70 | 1.30 | 444.8 | 138 | 39 | 1.72 |
| 4.4M to 5.2M | 521.0 | 222 | 114 | 1.40 | 445.5 | 275 | 79 | 1.72 |

The change shows in the first stretch (59 per game above `L50`) and is
about 53 over the next three, 10 over 4.0M to 4.4M, then 49 and 105.
The frozen screen had put it at 37 (standard error near 18). The last
400,000 actions are the highest stretch of any run: 549.4 per game,
two thirds of the games past the wall, a median of 462.

## Frozen cells

Three cohorts, 24 games per cell; games past 432 of 72, with the
median. `T50`'s own-play cells take no evaluation option: the restored
agent acts on its schedule. `L50`'s sampled cells are temperature 1
with the mix.

| Checkpoint | `T50` own play | `T50` greedy | `L50` sampled | `L50` greedy |
|---|---:|---:|---:|---:|
| 3.6M (`X50`'s cells in the `L50` columns) | 30 (431) | 30 (428) | 17 (420) | 21 (425) |
| 4.4M | 32 (428) | 30 (428) | 19 (424.5) | 35 (429) |
| 4.8M | 32 (428) | 44 (449) | 23 (427) | 41 (448) |
| 5.2M | 28 (431) | 32 (430) | 19 (424) | 27 (426.5) |
| 4.4M to 5.2M, of 216 | 92 (428) | 106 (431) | 61 (424) | 103 (431.5) |
| mean return, 4.4M to 5.2M | 502.7 | 505.8 | 451.4 | 509.0 |

Pooled over both modes the three late checkpoints have 198 of 432 games
past the wall and a median of 431 (`L50` 164 and 427); the 4.8M
checkpoint alone has 76 of 144 with a median of 438. No game is cut;
one greedy game at 4.8M ends under 100 points.

Balls returned, the three late checkpoints pooled (descents in
brackets; fastest is 13 px per action or more):

| Play | Wide | Wide, fastest | Narrow | Narrow, fastest |
|---|---:|---:|---:|---:|
| `T50` own play | .976 (11,704) | .944 | .925 (10,799) | .885 |
| `T50` greedy | .978 (12,166) | .957 | .930 (11,618) | .888 |
| `L50` sampled | .970 (11,056) | .934 | .909 (8,189) | .867 |
| `L50` greedy | .974 (11,550) | .937 | .931 (11,390) | .898 |

Own play is at the rates the screen measured on `L50`'s checkpoints
without the mix at .1 (.975 and .929; 66 of 144 games past the wall,
which would be 99 of 216). The agent moves into contact as before: a
move among the last two actions in .66 to .71 of wide-paddle descents
(`L50` .68 to .72).

## Observations

- **The world model fits the narrower play slightly better and nothing
  degrades.** Latent loss .034 to .035 over 2.4M to 4.8M and .031 in the
  last stretch (`L50` .035 to .037 and .034); dynamics KL 5.2 to 5.3 and
  4.8 (5.4 to 5.6 and 5.3); the policy's entropy in imagination 2.17 to
  2.33 nats (2.24 to 2.41); return scale 133 to 139 (138 to 148);
  imagined reward per step .145 to .157 (.161 to .168).
- Own-play dump at 5.2M: the state reads the paddle to 3.2 px, the
  ball's x to 3.9 and its height to 3.4, and the landing relative to
  the paddle one action out to 7.5 (`L50` 3.0, 4.0, 3.4 and 7.1). The
  critic's value is 1.32 times the real per-life return (54.1 against
  40.9; `L50` 1.63 times) and follows it more closely (correlation .71
  against .62). The action taken is in the policy's top move class in
  .89 to .97 of rows by phase (`L50` .55 to .85), which is the schedule
  itself; the policy in imagination is little changed (entropy 2.28
  nats against 2.44, between move classes .68 against .73).
- The pinned reset probe on the teacher's play at 5.2M reads the ball
  within 8 px .68 (`L50` .49) and the paddle to 6.5 px (5.5). One
  reading.
- Games last longer and score slightly slower per action (.146 points
  against .154 over 4.4M to 5.2M), as the long runs' gain did.

## Post hoc: the last stretch is not in the frozen checkpoint

The training games of the last 400,000 actions pass the wall in 70 of
105 games. The 5.2M checkpoint's own play passes it in 28 of 72. Six
more cells of that checkpoint on three cohort seeds not used before
(`queue-62.json`, evaluation only, 12:40 to 12:50 UTC, no fault) give 32
of 72 in own play and 38 of 72 greedy, so over six cohorts the frozen
checkpoint is at 60 of 144 in own play (42%; mean 482.6; 1.54 lives per
1,000 actions) and 70 of 144 greedy, where the training games just
before it were at 67%, 549.4 and 1.30. The difference in the share is
four standard errors. The 4.8M checkpoint's own play (32 of 72, 1.40
lives per 1,000) is not at that level either. A game's position in its
evaluation stream does not matter (over the four checkpoints the
first, second and third games of a stream pass the wall in 40, 35 and
47 of 96 in own play). Over the
whole window of test 1 the training games (114 of 222 past the wall,
mean 521.0) and the own-play cells of its three checkpoints (92 of 216,
mean 502.7) are 1.9 standard errors apart in the share. Not explained:
weights that passed through a better region between two checkpoints, or
something online play has that a frozen checkpoint lacks. Earlier
stretches show no such gap (training 3.2M to 4.0M 44% past the wall,
own-play cells at 3.6M 42%).

## Reading

- **Test 1, holds:** learning holds under the agent's own near-greedy
  play, through 2.8M actions of it, with a replay that holds only that
  play.
- **Test 2, not separated:** the learner is as good as `L50`. Training
  on its own longer games did not make a better one in greedy play
  (106 against 103 games of 216; wide .978 against .974, narrow .930
  against .931).
- **Test 3, passes:** the agent's own play is now near its greedy play:
  92 against 106 games of 216, where `L50`'s sampled and greedy play
  were 61 and 103. No serve stall at any checkpoint.
- The acting schedule costs the learner nothing and makes the agent's
  own play the play its policy prefers. It is kept for the runs that
  follow; a run with it reports "own play", not the earlier protocol's
  sampled play.
- The gate is not met. Own play and greedy play of this seed's long run
  sit at 43% and 49% of games past the wall with a pooled median of
  431; the recipe's distance to the gate on this seed is now its greedy
  play's distance.

## The queue

The host guard stopped `queue-61` at 12:05 UTC in its tenth job (the
first 4.8M cell) on its kernel-journal read timing out (3 s limit,
"kernel: probe timed out"); the kernel log has no fault record, and the
child ended as interrupted after 16 of 24 games. Its partial files were
moved to `interrupted-20261207-1205/` in the run directory and the 18
remaining cells ran as `queue-61b.json` (12:07 to 12:33 UTC, 18 of 18).
The assistant's own reads of the kernel journal and of the training log
were running at that moment and may have slowed the guard's read.

## Limits

- One run on one seed, in development use; the schedule's temperature
  was chosen on frozen checkpoints of this seed and of seed 6007.
- The training return under the schedule measures the agent's own
  play; test 2 is the comparison of learners.
- Two things change at the schedule's update, the temperature and the
  mix; the run does not separate them.
- Cells of one checkpoint differ by more than their binomial errors
  suggest (own play 28 to 32 of 72 here, greedy 30 to 44).
- The last stretch's level is one stretch of training games; the
  frozen checkpoints on either side do not show it.
- The gate is not met.
