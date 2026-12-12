# The longer run's gain repeats on seed 6007 (448.4 per training game over 4.4M to 5.2M against 420.8); greedy play is at the gate's planner over five checkpoints and sampled play is not

Result of [the declaration](../experiments/2026-12-05-breakout-budget-seed6007.md)
and its two amendments. `L60` is
[`S60`](2026-11-30-breakout-own-encoder-seed6007.md)'s queue with
`--steps 6800000`: the fixed recipe as a fresh plain agent on seed 6007
on `D60`'s frozen encoder, byte replay, learning rates cut to a quarter
from 2.4M. **Training was stopped at action 6,343,176 by the host
guard's time limit, not at 6.8M** (see "The pauses and the time
limit"). Root `/x/Temp/kindle-breakout-transplant-20261126`,
`queue-53.json` (training 02:27 to 19:40 UTC December 5: 792 minutes of
running at 133.6 actions per second and 242 minutes frozen; peak 6.84
GiB), then `queue-53c.json` (34 jobs, 19:42 to 22:10 UTC with a hold of
107 minutes; no kernel fault in either). Readings in `analysis/` under
the root (`L60-train-returns.txt`, `L60-train-stretches.txt`,
`L60-cells-pooled.txt`, `L60-cells-three.txt`,
`L60-return-rates-pooled.txt`, `encoder-identity-L60.txt`;
`scratch-scripts/train_returns53b.py`, `train_stretches53c.py`,
`replay53c.sh`, `cells_three.py`, `pool_rates.py`). The assistant's
design; the user was not asked.

**Result: test 1 repeats; test 2 is not resolved.** The run equals
`S60` game for game through 3.6M and then trains at 448.4 per game over
4.4M to 5.2M (285 games, standard error 8.5) against 420.8 over 2.8M to
3.6M: 27.6 higher (standard error 10.7), inside the "repeats" band.
With [`L50`](2026-12-05-breakout-budget-after-cut.md)'s 20.4 the
two-seed mean gain is 24.0 (standard error 7.8). **Length after the
rate cut is a lever on both seeds.** Where the rise stops is not
answered: the slope over 4.4M to 6.34M is 2.7 per 400,000 actions with
a standard error of 3.9. The last 800,000 actions are the run's
highest stretch (466.1 per game). **Greedy play at the five
checkpoints from 4.4M to 6.34M has a median of 442.5 with 212 of 360
games past the first wall (59%); sampled play 421 with 98 of 360
(27%).** The gate is not met.

## Checks

- **Twin:** the first 1,823 training games (to 3.6M) equal `S60`'s in
  step, return and length, across the reboot. The reference stretch is
  the run's own and is `S60`'s 420.8.
- The header records the transplant (12 tensors), the 96x96
  observation, the byte replay, the freeze from update 1 and seed 6007.
- The encoder equals `D60`'s 3.6M encoder in the initial checkpoint and
  in the five checked from 0.4M to 6,343,176 (12 of 12 tensors); no
  other tensor equals the donor's.
- No training game was cut (2,781 natural games). No evaluation game
  in the thirty cells is cut (842 games), and none ends at zero.
- 35 of the 41 declared jobs' outputs exist in their declared or
  amended place: training (stopped short), the 26 jobs for 4.4M, 4.8M,
  5.2M and 6.0M, and the eight declared for 6.8M taken at 6,343,176.
  The six cells at 6.4M do not exist.
- No kernel fault record on this boot.

## Test 1: does the gain repeat?

| Band | Return per game, 4.4M to 5.2M | |
|---|---|---|
| Repeats | 432 or more | **448.4** (285 games, se 8.5) |
| Not settled | 421 to 432 | |
| Does not repeat | below 421 | |

Declared odds: repeats five in ten, does not repeat two in ten. By the
declared reading the recipe's length is raised to 5.2M at least.

## Test 2: where does the rise stop? (amended window)

The declared window was 4.4M to 6.8M; the amendment of 17:56 UTC,
written before anything past 5.49M had been read, moved its end to the
last action trained.

| Band | Slope per 400k | |
|---|---|---|
| Still rising | 5 or more | |
| Unclear | 2.5 to 5 | **2.7** (674 games, se 3.9), 4.4M to 6.34M |
| Level | -2.5 to 2.5 | |
| Falling | below -2.5 | |

The point value is in "unclear" and, by the amendment's rule, within
one standard error of both of that band's edges: **the test does not
tell level from still rising.** "Falling" is 1.3 standard errors away.
By the declared reading no longer run follows from this declaration.

Beside it, as declared:

- The last 800,000 actions trained (5.54M to 6.34M) stand at 466.1 per
  game (262 games, standard error 8.6; 95 past 432, median 428): 17.8
  above 4.4M to 5.2M (standard error 12.1) and 45.4 above 2.8M to 3.6M
  (10.8).
- Over longer windows the slope is 3.0 per 400,000 actions from 3.6M
  (958 games, standard error 2.3) and 4.8 from 2.8M (1,255 games,
  standard error 1.5); `L50`'s over 2.8M to 5.2M was 5.6 (2.5).

## Training

Return per training game by 400,000-action stretch (standard error).
Through 3.6M the numbers are `S60`'s.

| Stretch | Return per game | Games | Past 432 | Median | Game length (actions) | Lives lost per 1,000 actions | Points per action |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.4M to 2.8M | 411.4 (6.6) | 150 | 27 | 416 | 2,646 | 1.51 | .156 |
| 2.8M to 3.2M | 405.5 (7.6) | 150 | 24 | 417 | 2,637 | 1.52 | .154 |
| 3.2M to 3.6M | 436.4 (10.4) | 147 | 38 | 420 | 2,753 | 1.44 | .158 |
| 3.6M to 4.0M | 448.1 (11.5) | 141 | 40 | 421 | 2,810 | 1.44 | .160 |
| 4.0M to 4.4M | 425.2 (10.5) | 143 | 29 | 420 | 2,768 | 1.43 | .153 |
| 4.4M to 4.8M | 474.7 (13.4) | 132 | 42 | 424.5 | 3,058 | 1.32 | .155 |
| 4.8M to 5.2M | 425.6 (10.6) | 153 | 36 | 418 | 2,629 | 1.53 | .163 |
| 5.2M to 5.6M | 430.8 (9.8) | 145 | 33 | 424 | 2,756 | 1.45 | .156 |
| 5.6M to 6.0M | 469.2 (12.6) | 134 | 48 | 427 | 3,003 | 1.32 | .156 |
| 6.0M to 6.34M | 463.9 (12.9) | 110 | 43 | 428 | 3,029 | 1.32 | .153 |
| 2.8M to 3.6M | 420.8 (6.5) | 297 | 62 (20.9%) | 419 | | | |
| 3.6M to 4.4M | 436.6 (7.8) | 284 | 69 (24.3%) | 420 | | | |
| 4.4M to 5.2M | 448.4 (8.5) | 285 | 78 (27.4%) | 421 | | | |
| 5.2M to 6.34M | 453.4 (6.8) | 389 | 124 (31.9%) | 427 | | | |

- **The rise is uneven again.** Single 400,000-action stretches swing
  between 425 and 475 with standard errors of 10 to 13; the 800,000
  after 3.6M gain 16, the next 800,000 another 12, and the last
  1.14M 5 more.
- **The share of training games past the wall rises in every block:**
  21%, 24%, 27% and 32%, and 36% in the last 800,000 actions (each with
  a standard error near 2.5 points). The median moves from 419 to 427.
- **Again the gain is longer games, not faster scoring.** Lives lost
  per 1,000 actions fall from 1.44 to 1.52 before 3.6M to 1.32 in three
  of the last six stretches, while points per action stay at .153 to
  .163.
- The latent loss, KL and policy entropy do not move after 3.6M (.034
  to .036, 5.4 to 5.6 and 2.39 to 2.44 nats against .037, 5.8 and 2.38
  to 2.44 over 2.8M to 3.6M).

## Play

Three cohorts, 72 sampled and 72 greedy games per checkpoint,
`--life-loss-reset`. No game is cut or ends at zero. Greedy play serves
at once in every life (2,433 greedy lives; the longest wait is two
actions); sampled play waits a median of no action and at most eight.

| Checkpoint | Pooled median | At 400 or more | Past 432 | Sampled median | Greedy median | Sampled past 432 | Greedy past 432 | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L60` 4.4M | 434 | 120 | 74 | 421 | 470 | 24 | 50 | 864 |
| `L60` 4.8M | 424.5 | 112 | 49 | 420 | 431 | 14 | 35 | 864 |
| `L60` 5.2M | 426.5 | 111 | 56 | 416.5 | 437.5 | 18 | 38 | 864 |
| `L60` 6.0M | 428 | 119 | 60 | 422.5 | 448 | 19 | 41 | 864 |
| `L60` 6,343,176 | 431.5 | 125 | 71 | 424 | 465.5 | 23 | 48 | 864 |

Pooled over checkpoints (216 games per mode in a group of three, 144 in
the group of two):

| Run | Pooled median | Past 432 | Sampled median | Sampled past 432 | Greedy median | Greedy past 432 | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L60` 4.4M to 5.2M | 428 | 179 of 432 (41.4%) | 420 | 56 (25.9%) | 441 | 123 (56.9%) | 481.2 (se 7.7) |
| `L60` 6.0M and 6.34M | 431 | 131 of 288 (45.5%) | 424 | 42 of 144 (29.2%) | 456 | 89 of 144 (61.8%) | 500.3 (se 9.4) |
| `L60`, all five | 428 | 310 of 720 (43.1%) | 421 | 98 of 360 (27.2%) | 442.5 | 212 of 360 (58.9%) | 488.9 (se 6.0) |
| `L50` 4.4M to 5.2M | 427 | 164 of 432 (38.0%) | 424 | 61 (28.2%) | 431.5 | 103 (47.7%) | 480.2 (se 7.2) |
| `S60` 2.8M to 3.6M | 423 | 127 of 432 (29.4%) | 415 | 41 (19.0%) | 428 | 86 (39.8%) | 451.8 (se 6.6) |

(`S60`: six greedy games cut at 3.6M.)

- **The longer run plays better than the same run at 3.6M.** Over 4.4M
  to 5.2M the share past the wall is 12.0 points above `S60`'s
  (standard error 3.2) and the pooled median 5 higher; the two late
  checkpoints are another 4.1 points up (standard error 3.8).
- **Greedy play passes the wall in more than half its games at four of
  the five checkpoints** (50, 35, 38, 41 and 48 of 72) and its median
  is at or above the gate's planner's 437 at four of them. At `S60`'s
  three checkpoints it was 27 to 31 of 72.
- **Sampled play does not follow as far:** 14 to 24 of 72 past the wall
  at every checkpoint (27% over the five; `S60` 19%), medians of 416.5
  to 424.
- **Gate-level flag, as declared:** the 4.4M checkpoint pools to a
  median of 434 with 74 of 144 past 432 and meets the single-checkpoint
  reading; the final checkpoint misses it by one game (431.5 with 71).
  The three checkpoints from 4.4M to 5.2M do not (179 of 432, 41.4%),
  and the declaration says one checkpoint is not evidence of a level.
  **By the user's rule of December 5 the gate is not met:** pooled play
  is under half past the wall, sampled play at a quarter to a third,
  and seed 6007 is a development seed.

Balls returned, pooled over each group (descents in brackets):

| Run | Sampled wide | Sampled narrow | Greedy wide | Greedy narrow | Narrow fastest, sampled / greedy |
|---|---:|---:|---:|---:|---:|
| `L60` 4.4M to 5.2M | .968 (11,145) | .906 (7,740) | .978 (11,409) | .932 (12,130) | .862 / .888 |
| `L60` 6.0M and 6.34M | .970 (7,143) | .904 (5,288) | .977 (7,302) | .937 (8,591) | .856 / .900 |
| `L50` 4.4M to 5.2M | .970 (11,056) | .909 (8,189) | .974 (11,550) | .931 (11,390) | .867 / .898 |
| `S60` 2.8M to 3.6M | .967 (11,065) | .886 (6,265) | .973 (11,699) | .919 (9,339) | .841 / .878 |

- **The gain is on the narrow paddle, as on seed 5011.** Narrow: .906
  and .904 sampled, .932 and .937 greedy, against `S60`'s .886 and
  .919: a sixth to a fifth fewer balls lost. Wide: .968 and .970
  sampled against .967; greedy .978 and .977 against .973.
- **Greedy play returns the ball at the gate's planner's rates:** .977
  wide, .937 narrow and .900 of the narrow paddle's fastest balls at
  the two late checkpoints, against the planner's .98, .94 and .90.
- **Sampled play is three points short of greedy on the narrow paddle
  and a point short on the wide one** (.905 and .969 against .934 and
  .977 over the five checkpoints). That gap goes with 27% against 59%
  of games past the wall.
- The agent moves into contact as often as before: a move among the
  last two actions in .71 to .74 of sampled wide descents and .68 to
  .72 of greedy ones.

## The two dumps

| | `L60` 5.2M | `L60` 6,343,176 | `S60` 3.6M |
|---|---:|---:|---:|
| Paddle (px, mean abs) | 4.0 | 4.2 | 4.1 |
| Ball x / ball height | 3.6 / 3.1 | 3.6 / 3.2 | 3.7 / 3.3 |
| Landing minus paddle, all descending rows / one action out | 8.9 / 7.2 | 9.0 / 7.4 | 9.0 / 7.5 |
| Paddle in place two actions / one action before contact: mass on holding | .65 / .53 | .68 / .51 | .66 / .62 |
| Descents lost | 109 of 1,897 | 107 of 1,900 | 102 of 1,903 |
| Critic AUC for a lost ball, at contact / one action before | .89 / .70 | .90 / .72 | .87 / .67 |
| Mean value over the life's real return | 1.81 (65.7 / 36.2) | 1.70 (59.2 / 34.8) | 1.71 (70.8 / 41.3) |
| Policy entropy, total / between move classes (nats) | 2.39 / .70 | 2.46 / .74 | |
| Reset probe: ball within 4 px / 8 px | .38 / .75 | .32 / .63 | .37 / .74 |

- **Nothing in the state's readouts, the critic or the policy's
  entropy moves with the level.** The three dumps read alike; the
  sampled own-play dump loses as many balls at 6.34M as at 3.6M (it is
  64,000 sampled actions, about twenty games). What changed between
  3.6M and 6.34M shows in play and not in these readings.

## The pauses and the time limit

- The user asked for the card twice during training, and the unit was
  frozen from 04:03:50 to 06:15:49 UTC and from 16:04:44 to 17:54:32
  UTC. **The host guard's limit for a job (62,000 seconds here) is
  wall-clock time and runs through a freeze**, so the guard stopped
  training at 19:40:32 UTC ("job time budget exceeded") at action
  6,343,176.
- **The trainer ends cleanly on that stop and writes its last
  weights**, so the final checkpoint exists; the 6.4M and 6.8M
  checkpoints do not. The first amendment (17:56 UTC) had expected
  6.0M to be the last checkpoint; the second (19:42 UTC, before any
  cell was launched) moved the 6.8M cells, dump and probe to 6,343,176.
- The queue stopped on the failed training job. The cells ran as
  `queue-53c.json`. Between its tenth and eleventh jobs the queue was
  held for 107 minutes for another project's benchmarks (the queue
  runner stopped while no job was running, so no job's limit was
  counting); no job was lost.
- **On this boot the trainer runs at 133.6 actions per second against
  149.1 before the reboot.** `L60` and `S60` play the same games
  through 3.6M, so their update timings compare directly: 109.5 ms per
  update against 100.1 over 2.8M to 3.6M. The world-model update is nearly unchanged
  (58.9 ms against 57.6); the extra time is in the phases made of many
  small submissions (replay sampling 5.9 ms against 4.1, the posterior
  pass 21.3 against 18.2, imagination 18.2 against 15.4) and in acting.
  The kernel changed from 7.0.0-38 to 7.0.0-44 with the reboot; the
  cause is not established. The declaration's "12.8 hours at 148
  actions per second" was wrong by this much, and without it the run
  would have reached 6.8M inside the limit, both pauses included.

## Reading

- **Length after the rate cut is a lever on both seeds.** Two runs on
  `D60`'s encoder, from different seeds, gain 20.4 and 27.6 per
  training game between 2.8M to 3.6M and 4.4M to 5.2M (mean 24.0,
  standard error 7.8), and both gain on the narrow paddle. The recipe's
  length goes to 5.2M at least.
- **Whether it keeps rising past 5.2M is open.** The declared slope
  cannot tell; the last 800,000 actions are the highest of the run and
  the share of training games past the wall has risen in every block
  since the cut, by about three points per 800,000 actions. The run was
  cut 457,000 actions short of where the question was to be read.
- **Greedy play on this seed is where the gate's planner is:** its
  return rates in the two late checkpoints (.977, .937, .900 of the
  fastest narrow balls) are the planner's (.98, .94, .90), its median
  over five checkpoints is 442.5 against 437, and 59% of its games pass
  the wall. It is the first run in which more than one checkpoint's
  greedy play has a median of 437 or more with over half its games
  past the wall (four of five here; `L50` had one of three).
- **The distance to the gate is now sampled play**, which loses one
  ball in ten on the narrow paddle where greedy play loses one in
  fifteen. The CPU reading of December 5 found that sampled actions
  off the policy's top move class near contact account for at most 7
  to 15 of a dump's 100 to 121 lost balls, and tempered play
  (November 22) returned no more balls than sampled play at a lower
  level, so where sampling loses the rest is not known.
- **Not at the gate.** Pooled play passes the wall in 43% of games over
  the five checkpoints, sampled play in 27%, on a development seed;
  the held-out evidence at this length is `L50`'s (38% pooled, 48%
  greedy, at 5.2M).

## Limits

- One run on a development seed that is also the encoder's own seed.
- Training stopped 457,000 actions short of the declared length; test
  2 was read on a shorter window than declared, under an amendment
  written after 5.49M of the training log had been read.
- The late group is two checkpoints, not three, and its second
  checkpoint sits 343,000 actions after the first, not 400,000.
- The reference stretch is the same run's earlier self.
- The 4.4M to 5.2M stretch is in both tests.
- Greedy and sampled cells share cohorts; games past the wall at one
  checkpoint have spanned 25 to 54 of 144 between repeats of one
  configuration at 3.6M.
