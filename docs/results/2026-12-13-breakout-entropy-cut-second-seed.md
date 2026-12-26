# `E17`: the second seed reads at the gate's level in sampled play; the Breakout gate is met

Result of [the declaration](../experiments/2026-12-13-breakout-entropy-cut-second-seed.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: training
`queue-84.json` (guards `guards-84`), 08:19 to 18:19 UTC December 13;
the averaged agent `averaged/E17-mean-4000k-5200k-7`; cells
`queue-85.json` (42 cells, guards `guards-85`), 18:19 to 19:20 UTC;
readings in `analysis/report85.txt`, `analysis/E17-episodes.jsonl`,
`analysis/*q85*`, `analysis/pace-85.txt` and
`analysis/learner-metrics-85.txt`. No kernel fault. The assistant's
design, named in advance by `E15`'s declaration; the user was not
asked.

**Result.** Every declared test passes. `E17` is
[`E15`](2026-12-13-breakout-entropy-cut-sampled-gate.md)'s command on
never-used seed 17011: the recipe with the actor's entropy coefficient
cut to a hundredth from 2.4M. On twelve never-used cohorts, its mean of
seven checkpoints from 4.0M through 5.2M plays the gate's play
(sampled at temperature one, without a mix). It passes the first wall
in **172 of 288 games (59.7%), median 456.5**, against bars of 161 and
437. Its cohort halves have 86 and 86 of 144 (bar 73 each), no game was
cut, and no life waited more than 36 actions at the serve. **By the
two declarations, the gate is recorded as met**: two seeds of one
command, each read at the planner's level in DreamerV3's standard
sampled play, on cohorts never used, with the test set before each
run. Pooled, the two seeds pass the wall in 355 of 576 sampled games
(61.6%) with a median of 459. The planner the gate was set from has 27
of 40 (67.5%), median 504.

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| Stop rule 1 | 0.8M to 1.2M below 150 per training game | 330.9 (185 games, standard error 8.3) | clear |
| Stop rule 2 | a complete 400,000-action stretch from 2.8M below 380 | lowest 457.6 | clear |
| 1. Learning holds | 477 or more per training game over 4.4M to 5.2M | 521.0 (232 games, standard error 11.6) | holds |
| 2. Gate-level reading in sampled play, 288 games | median 437 or more; 161 or more past 432; 73 or more of 144 in each half; no game cut below 864; at most 1% of lives waiting over 100 actions at the serve | median 456.5; 172; 86 and 86; no game cut; 0 of 1,907 lives (longest wait 36 actions) | **passes** |

## Training

5,200,000 actions in 9.99 hours (144.5 actions per second), 324,978
learner updates and 2,184 training games, none cut. The memory peak
was 7,007 MiB. The run was not paused. Return per training game in the
agent's own play:

| Stretch | `E17` | Games | Past 432 | `E15` |
|---|---:|---:|---:|---:|
| 0.8M–1.2M | 330.9 | 185 | 10 | 331.1 |
| 2.0M–2.4M | 371.1 | 169 | 19 | 379.0 |
| 2.4M–2.8M | 464.4 | 128 | 50 | 474.3 |
| 2.8M–3.2M | 479.8 | 119 | 48 | 493.7 |
| 3.2M–3.6M | 457.6 | 131 | 48 | 498.8 |
| 3.6M–4.0M | 496.9 | 120 | 48 | 492.2 |
| 4.0M–4.4M | 485.1 | 121 | 44 | 502.5 |
| 4.4M–5.2M (test 1) | 521.0 | 232 | 121 | 516.8 |

Learner reports by stretch (means of 25,000 reports each):

| Stretch | Policy entropy `E17` / `E15` (nats) | Latent loss `E17` / `E15` | Dynamics KL `E17` / `E15` | Return scale `E17` / `E15` |
|---|---|---|---|---|
| 2.0M–2.4M | 2.31 / 2.38 | .030 / .030 | 5.24 / 5.42 | 136 / 147 |
| 2.4M–2.8M | 1.52 / 1.55 | .036 / .037 | 5.39 / 5.85 | 136 / 142 |
| 2.8M–3.2M | 0.84 / 0.93 | .034 / .036 | 5.05 / 5.76 | 142 / 145 |
| 3.6M–4.0M | 0.41 / 0.63 | .034 / .035 | 5.16 / 5.29 | 143 / 147 |
| 4.4M–4.8M | 0.40 / 0.46 | .033 / .035 | 5.17 / 5.44 | 146 / 147 |
| 4.8M–5.2M | 0.56 / 0.37 | .033 / .033 | 5.04 / 5.21 | 146 / 147 |

The two seeds train alike: the actor's entropy falls to about half a
nat within 1.2M actions of the cut, and the world model's losses stay
close.

## The reading

Twelve never-used cohorts, 24 games each with `--life-loss-reset`:

| Agent and play | Past 432 of 288 | Median | Mean | Games at 864 | Lowest | Lives lost per 1,000 actions |
|---|---:|---:|---:|---:|---:|---:|
| Mean, **sampled** (temperature 1, no mix) | **172 (59.7%)** | **456.5** | 542.7 | 11 | 102 | 1.37 |
| Mean, own play (temperature .1) | 172 (59.7%) | 445 | 545.0 | 7 | 319 | 1.34 |
| Mean, greedy | 168 (58.3%) | 448.5 | 554.8 | 20 | 177 | 1.29 |
| 5.2M checkpoint, sampled, first six cohorts | 51 of 144 (35.4%) | 424 | 451.2 | 0 | 120 | 1.70 |

By cohort, games past 432 of 24 in sampled play: 9, 14, 17, 14, 16, 16
(first half, 86) and 14, 17, 15, 12, 15, 13 (second half, 86).

The two seeds, each on its own twelve never-used cohorts:

| Play | `E15` | `E17` | Pooled, 576 games |
|---|---|---|---|
| Sampled (the gate's play) | 183, median 460.5 | 172, median 456.5 | 355 (61.6%), median 459 |
| Own play | 176, median 460 | 172, median 445 | 348 (60.4%), median 449.5 |
| Greedy | 178, median 464 | 168, median 448.5 | 346 (60.1%), median 454 |
| 5.2M checkpoint alone, sampled, 144 games | 66, median 431 | 51, median 424 | 117 of 288 (40.6%) |

- **Sampled against own play: 172 against 172.** On both seeds the
  three plays read within 10 games of one another.
- **The mean against its 5.2M parent** in sampled play on the first six
  cohorts: 86 against 51 of 144 (difference 35, standard error 8.2);
  medians 449 against 424. With `E15`'s 87 against 66, the checkpoint
  average carries a large part of the level in sampled play. A single
  checkpoint of either run is not at the gate's level.
- **Balls returned** in sampled play: wide paddle .977 (fastest .936),
  narrow paddle .932 (fastest .896). `E15` had .978 and .938; the
  planner has .985 and .938.
  Own play returns .980 and .935, greedy play .979 and .937.
- **Pace over 410 to 432 points**: 28.2 actions per point in sampled
  play (bootstrap standard error 1.4), 31.4 in own play, 31.7 greedily;
  `E15`'s sampled play 28.5 (difference −0.3, standard error 2.0).
- **Serve waits**: no life in any of the three plays waited more than
  100 actions (longest 36 in sampled play, 29 in own and greedy play).

## Disclosures

- No pause during training or cells.
- The training run took 9.99 hours as declared; the cells took 61
  minutes (declared about 70).
- After the reading, the 126 frozen-export files of the 42 cells (9.6
  GiB) were deleted. Each one's tensors equal a kept file: the mean or
  the 5.2M checkpoint (`cleanup-20261213b/` under the root).
- The learner-report read of the training log, the replays and the
  cleanup ran after the cells ended, with no GPU job of Kindle's
  running.

## Predictions

| Prediction | Odds given | Outcome |
|---|---|---|
| A stop rule triggers | 1 in 20 | did not |
| Test 1 holds | 8 in 10 | held |
| Test 2 passes | 1 in 2 | passed |
| `E17`'s sampled count within 30 games of `E15`'s 183 | 7 in 10 | within 11 |

## What the gate being met means, and its limits

- **Met by the declared standard**: the user's gate (November 18: a
  held-out median near the planner's 437 with most games past 432,
  sticky actions .25, 18 actions), read in the play the user chose on
  December 12 (DreamerV3's standard sampled play). Each seed had to pass
  bars stricter than the gate's words: 161 of 288 (56%) for "most", a
  median of 437 or more, both cohort halves, no cut game and no serve
  wait. A second never-used seed was required before the gate counts.
- **Margins.** `E17` is 11 games over the count bar and 19.5 points
  over the median bar; `E15` 22 and 23.5. A single mean's 288-game count
  spreads by about 17 games beyond its binomial error of about 8. On
  either seed alone, a repeat could fall under 161. The pooled 355 of
  576 (61.6%) is about 2.5 such standard errors above half.
- **Two seeds of one command.** Broad reliability across seeds is not
  established. Seed 13007 read about 6 points of games under three
  other seeds with the earlier recipe.
- **The agent is the recipe's, not upstream DreamerV3's training**: a
  frozen encoder transplanted from development seed 6007's `D60`, the
  learning-rate cut, the acting schedule (temperature .1 in the
  environment from 2.4M), the actor's entropy coefficient cut to a
  hundredth from 2.4M, and the plain mean of seven checkpoints. The play
  read is upstream's.
- The planner the gate was set from passes the wall in 27 of 40 games
  with a median of 504. The agents' medians (456.5 and 460.5) are near
  437 as the gate asks, not at the planner's median.
