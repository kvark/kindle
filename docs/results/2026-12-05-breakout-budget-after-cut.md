# The held-out recipe run to 5.2M trains at 445.5 per game over 4.4M to 5.2M, 20 above its level at 3.6M: the edge of the "rising" band, with the gain on the narrow paddle

Result of [the declaration](../experiments/2026-11-30-breakout-budget-after-cut.md)
and its two amendments. `L50` is
[`X50`](2026-11-26-breakout-encoder-transplant.md)'s queue with
`--steps 5200000`: the fixed recipe as a fresh plain agent on held-out
seed 5011 on `D60`'s frozen encoder, byte replay, learning rates cut to
a quarter from 2.4M, run 1.6M actions longer, with the twenty cells
moved to 4.4M, 4.8M and 5.2M. Root
`/x/Temp/kindle-breakout-transplant-20261126`, `queue-51.json`
(training 19:19 UTC November 30 to 05:04 UTC December 1, 585 minutes,
148.2 actions per second, peak 6.84 GiB). Evaluation came in three
parts, described under "The fault and the outage": two cells on the
card on December 1, two on llvmpipe the same day, and 14 cells, the
dump and the probe on the card on December 5 (`queue-51b.json`, 16
minutes, no kernel fault). Readings in `analysis/` under the root
(`train-returns-L50.txt`, `cells-pooled-L50.txt`, `cells-three-L50.txt`,
`return-rates-pooled-L50.txt`, `timeline-L50-0-5200-400k.txt`;
`scratch-scripts/train_returns51.py`, `replay51.sh`, `cells_three.py`,
`pool_rates.py`). The assistant's design; the user was not asked.

**Result: the "rising" band, by half a point.** The run repeats `X50`
game for game through 3.6M and then trains at 445.5 per game over 4.4M
to 5.2M (275 games, standard error 8.8) against 425.1 over 2.8M to
3.6M: 20.4 higher, 1.8 standard errors (11.2), with the band's edge at
445. The declared reading applies, and this is the weakest result that
can carry it: **the recipe was still improving at 3.6M, slowly, and
its length is a lever.** The frozen cells, which are other games,
point the same way by the same margin (164 of 432 games past the wall
over the three checkpoints against `X50`'s 139, a difference of 5.8
points with a standard error of 3.2), and the gain has a place: the
narrow paddle returns more balls in both modes while the wide paddle
is unchanged. The gate-level reading is not met at any checkpoint.

## Checks

- The first 1,832 training games (to 3.6M) equal `X50`'s in step,
  return and length, so the reference stretch is the run's own.
- The header records the transplant (12 tensors), the 96x96
  observation, the byte replay, the freeze from update 1 and seed 5011.
- The encoder equals `D60`'s 3.6M encoder in the initial checkpoint and
  in the five checked from 0.4M to 5.2M (12 of 12 tensors); no other
  tensor equals the donor's.
- No training game was cut (2,401 natural games); no evaluation game
  in the eighteen cells is cut (487 games), and none of the 432
  counted ends at zero.
- All 21 declared outputs exist: training and two cells from
  `queue-51`, two cells from llvmpipe, sixteen jobs from `queue-51b`.
- The boot of December 2 reproduces earlier results exactly (see
  below).

## Test

| Band | Return per game, 4.4M to 5.2M | |
|---|---|---|
| Rising | 445 or more | **445.5** (275 games, se 8.8) |
| Suggestive | 435 to 445 | |
| Level | 405 to 435 | |
| Falling | below 405 | |

Declared odds: rising two in ten, suggestive or better four in ten,
falling one in ten.

## Training

Return per training game by 400,000-action stretch (standard error).
Through 3.6M the numbers are `X50`'s.

| Stretch | Return per game | Games | Past 432 | Median | Game length (actions) | Lives lost per 1,000 actions | Points per action |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.4M to 2.8M | 412.5 (8.5) | 153 | 23 | 409 | 2,600 | 1.52 | .160 |
| 2.8M to 3.2M | 421.0 (9.6) | 146 | 35 | 420 | 2,755 | 1.47 | .153 |
| 3.2M to 3.6M | 429.2 (10.0) | 146 | 31 | 420 | 2,763 | 1.45 | .154 |
| 3.6M to 4.0M | 416.0 (8.2) | 148 | 23 | 416 | 2,623 | 1.50 | .160 |
| 4.0M to 4.4M | 439.2 (10.5) | 146 | 35 | 420 | 2,775 | 1.45 | .158 |
| 4.4M to 4.8M | 446.2 (13.6) | 137 | 40 | 424 | 2,885 | 1.38 | .155 |
| 4.8M to 5.2M | 444.8 (11.4) | 138 | 39 | 424 | 2,914 | 1.38 | .152 |
| 2.8M to 3.6M | 425.1 (6.9) | 292 | 66 | 420 | | | |
| 3.6M to 4.4M | 427.5 (6.7) | 294 | 58 | 418 | | | |
| 4.4M to 5.2M | 445.5 (8.8) | 275 | 79 | 424 | | | |

- **The rise is not steady.** The first 400,000 actions after 3.6M
  are the lowest stretch since the rate cut (416.0), and the 800,000
  after 3.6M are level with the 800,000 before (427.5 against 425.1).
  The gain is in the last 800,000. A straight line through the games
  from 2.8M to 5.2M rises 5.6 per 400,000 actions (standard error 2.5;
  861 games); through 3.6M to 5.2M, 8.6 (4.7).
- **The gain is longer games, not faster scoring.** Lives lost per
  1,000 actions fall from 1.45 to 1.47 to 1.38 while points per action
  stay at .152 to .160; 79 of 275 games pass the wall (29%) against 66
  of 292 (23%), and the median moves from 420 to 424.
- The latent loss, KL and policy entropy do not move after 3.6M (.034
  to .036, 5.3 to 5.6 and 2.38 to 2.41 nats against .036, 5.4 to 5.5
  and 2.37 to 2.38 before).

## Play

Three cohorts, 72 sampled and 72 greedy games per checkpoint,
`--life-loss-reset`. No game is cut or ends at zero; greedy play
serves at once in every life (no wait at all in 1,426 greedy lives).

| Checkpoint | Pooled median | At 400 or more | Past 432 | Sampled median | Greedy median | Sampled past 432 | Greedy past 432 | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L50` 4.4M | 426.5 | 118 | 54 | 424.5 | 429 | 19 | 35 | 860 |
| `L50` 4.8M | 428 | 121 | 64 | 427 | 448 | 23 | 41 | 864 |
| `L50` 5.2M | 424 | 110 | 46 | 424 | 426.5 | 19 | 27 | 864 |
| `X50` 2.8M / 3.2M / 3.6M | 426 / 427 / 423 | 122 / 117 / 113 | 50 / 51 / 38 | 424 / 424 / 420 | 428 / 429.5 / 425 | 20 / 16 / 17 | 30 / 35 / 21 | 864 |

The three checkpoints pooled (432 games, 216 per mode):

| Run | Pooled median | Past 432 | Sampled median | Sampled past 432 | Greedy median | Greedy past 432 | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L50` 4.4M to 5.2M | 427 | 164 (38.0%) | 424 | 61 (28.2%) | 431.5 | 103 (47.7%) | 480.2 (se 7.2) |
| `X50` 2.8M to 3.6M | 425 | 139 (32.2%) | 423 | 53 (24.5%) | 428 | 86 (39.8%) | 467.5 (se 6.8) |
| `S60` 2.8M to 3.6M | 423 | 127 (29.4%) | 415 | 41 (19.0%) | 428 | 86 (39.8%) | 451.8 (se 6.6) |

(`S60`: six greedy games cut at 3.6M.)

- **The 4.8M checkpoint is the best single checkpoint on record by
  games past the wall** (64 of 144; before: 54), and its greedy cells
  are the first with more than half the games past the wall (41 of 72,
  median 448). One checkpoint: the 5.2M cells have 46 and 27, and
  repeats of one configuration have spanned 25 to 54 of 144.
- **The declared gate-level reading (a pooled median of 430 or more
  with 72 or more of 144 past 432) is not met** at any checkpoint; the
  nearest is 428 with 64.
- Over three checkpoints the share past the wall is 5.8 points above
  `X50`'s (standard error 3.2) and the pooled median 2 higher. Greedy
  play over 216 games has a median of 431.5 with 47.7% past the wall.

Balls returned, pooled over the three checkpoints (descents in
brackets):

| Run | Sampled wide | Sampled narrow | Greedy wide | Greedy narrow | Narrow fastest, sampled / greedy |
|---|---:|---:|---:|---:|---:|
| `L50` 4.4M to 5.2M | .970 (11,056) | .909 (8,189) | .974 (11,550) | .931 (11,390) | .867 / .898 |
| `X50` 2.8M to 3.6M | .972 (12,009) | .897 (7,261) | .978 (12,068) | .923 (10,650) | .854 / .889 |

- **The narrow paddle returns more balls and the wide paddle does
  not.** Narrow: .909 sampled and .931 greedy against .897 and .923, a
  tenth fewer balls lost in each mode, higher at each checkpoint than
  `X50`'s pooled rate in both modes (.902, .906, .917 sampled; .926,
  .934, .933 greedy). Wide: .970 and .974 against .972 and .978.
- The gate's planner returns .98 on the wide paddle and .94 on the
  narrow one (.90 of its fastest balls). Greedy play on the narrow
  paddle is within a point of it (.931; the fastest balls .898), and
  the wide paddle's gap is now of the same size (.974).
- The agent moves into contact as often as before: a move among the
  last two actions in .71 to .72 of sampled wide descents and .68 to
  .69 of greedy ones (`X50` .67 to .71 and .67 to .70).

## The 5.2M dump

| | `L50` 5.2M | `X50` 3.6M |
|---|---:|---:|
| Paddle (px, mean abs) | 3.0 | 3.4 |
| Ball x / ball height | 4.0 / 3.4 | 4.2 / 3.6 |
| Landing minus paddle, all descending rows / one action out | 8.8 / 7.1 | 9.3 / 7.9 |
| Paddle in place two actions / one action before contact: mass on holding | .75 / .58 | .68 / .49 |
| Descents lost | 100 of 1,834 | 121 of 1,874 |
| Critic AUC for a lost ball, at contact / one action before | .84 / .60 | .92 / .74 |
| Mean value over the life's real return | 1.63 (55.1 / 33.8) | 1.60 (59.0 / 36.8) |
| Policy entropy, total / between move classes (nats) | 2.44 / .73 | 2.39 / .69 |
| Reset probe: ball within 4 px / 8 px | .19 / .49 | .27 / .67 |

- The state's own-play readouts are a little sharper (paddle 3.0 px,
  landing minus paddle 7.1 one action out) and the policy holds still
  from a paddle in place a little more; the critic separates a lost
  ball no better and the reset probe reads the ball worse. One dump
  each; differences of this size have appeared between repeats of one
  configuration.

## The fault and the outage

- **A seventh GPU kernel fault** (ring timeout, mode-1 reset, VRAM
  lost; again a frozen-inference job) stopped `queue-51` at 05:06 UTC
  December 1 in its third cell, after training. Evidence:
  `gpu-fault-20261201-0506/` under the root (nine fault records). It
  was not reviewed by the user.
- The remaining cells were started on llvmpipe (104 and 150 minutes
  per cell). Two finished.
- **The host went down at about 10:20 UTC December 1** with no
  shutdown record in the journal and no kernel GPU record after 05:07
  UTC; cause not known. It came back at 16:51 UTC December 2 on kernel
  7.0.0-44 (before 7.0.0-38), with a new build of the amdgpu module.
  The frozen survival learner and every other job ended with the old
  boot.
- On December 5 the user's instruction was to continue. The new boot
  has no GPU fault record, so jobs run under the plain host guard. A
  bounded check came first (`queue-52-boot-smoke.json`): the
  16,384-action training smoke of November 26 **reproduces record for
  record** (3,210 log records, 184 of 184 final tensors identical),
  and `L50`'s first cell, run again, **repeats game for game** (10,673
  records): frozen cells on the card are deterministic, and twins of
  runs made before the reboot still hold.
- The two llvmpipe cells (cohort 777001 at 5.2M) stand as declared.
  They pool to 423 with 14 of 48 games past the wall; the two cohorts
  the card played at that checkpoint pool to 426 with 17 and 426.5
  with 15.

## Reading

- **Length is a lever, and a slow one.** 1.6M more actions at the
  quarter rate are worth about 20 per training game and six points of
  games past the wall, each at 1.8 standard errors on separate games.
  The earlier statement that budget is closed was made on an unfrozen
  learner (`L22`) and on the full rate (`E22`); after the rate cut the
  learner keeps improving. The ten-run slope of November 30 (3.2 per
  400,000 actions, standard error 3.2) and this run's (5.6, standard
  error 2.5) do not disagree.
- **What improves is the narrow paddle**, where the gap to the gate's
  planner was. In greedy play that gap is now under a point; the
  greedy wide-paddle rate on this encoder was .973 and .978 at 3.6M
  (`S60`, `X50`) and is .974 here.
- **Not at the gate.** Held-out pooled play is a median of 427 with
  38% of games past the wall; greedy play 431.5 with 48%; the gate is
  a median near 437 with most games past 432. Which mode the gate
  reads is the user's call. At this run's rate (six points per 1.6M
  actions) half the pooled games past the wall is about three million
  more actions away, if the rise continues at all.
- Declared next, separately: the same length on seed 6007 and where
  the rise stops.

## Limits

- One run on one seed, in its band by half a point; a difference of
  1.8 standard errors.
- The reference stretch is the same run's earlier self, so a slow
  drift of the games met would read as a change of level; the frozen
  cells, on fixed cohorts, answer that in part.
- The 800,000 actions after 3.6M show no gain; the reading rests on
  the last 800,000.
- A held-out seed on a development seed's encoder; the cohorts are the
  three used throughout.
- Two of the eighteen cells ran on llvmpipe.
