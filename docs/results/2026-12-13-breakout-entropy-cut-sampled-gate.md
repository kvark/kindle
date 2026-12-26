# `E15`: the recipe with the entropy cut to a hundredth reads at the gate's level in sampled play on one seed

Result of [the declaration](../experiments/2026-12-12-breakout-entropy-cut-sampled-gate.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: smoke
`queue-82-smoke.json` (guards `guards-82-smoke`), 20:48 to 20:52 UTC
December 12; training `queue-82.json` (guards `guards-82`), 20:52 UTC
December 12 to 06:54 UTC December 13; the averaged agent
`averaged/E15-mean-4000k-5200k-7`; cells `queue-83.json` (42 cells,
guards `guards-83`), 06:55 to 08:01 UTC; readings in
`analysis/report83.txt`, `analysis/E15-episodes.jsonl`,
`analysis/*q83*`, `analysis/pace-83.txt` and
`analysis/learner-metrics-84.txt`. No kernel fault. The assistant's
design; the user was not asked.

**Result.** Every declared test passes. The run is the recipe on
never-used seed 15013 with the actor's entropy coefficient cut to a
hundredth from 2.4M. On twelve never-used cohorts, the mean of its
seven checkpoints from 4.0M through 5.2M plays the gate's play:
sampled at temperature one, without a mix. It passes the first wall in
**183 of 288 games (63.5%), median 460.5**, against bars of 161 and
437. The cohort halves have 87 and 96 of 144 (bar 73 each), no game
was cut, and no life waited more than one action at the serve. Its
own play (176, median 460) and greedy play (178, median 464) read
within 7 games of it. Sampled play is no longer the weaker way to
play. **This is the first gate-level reading in the gate's play.** As
declared, one seed does not meet the gate. The same command on a second
never-used seed,
[`E17`](../experiments/2026-12-13-breakout-entropy-cut-second-seed.md),
was declared and launched at 08:19 UTC December 13. The gate is
recorded as met only if that reading passes too. Until then it stays
**not met**.

## Declared checks and tests

| Check or test | Bar | Reading | Verdict |
|---|---|---|---|
| Smoke (32,768 actions, schedules at update 1,000) | ends at its budget, finite losses, peak under 8 GiB, factor .01 in its configuration | `budget_complete` at 32,768; 2,025 reports, no non-finite value; 4,511 MiB; factor .01 | passes |
| Stop rule 1 | 0.8M to 1.2M below 150 per training game | 331.1 (191 games, standard error 7.5) | clear |
| Stop rule 2 | a complete 400,000-action stretch from 2.8M below 380 | lowest 492.2 | clear |
| 1. Learning holds | 477 or more per training game over 4.4M to 5.2M | 516.8 (231 games, standard error 11.3) | holds |
| 2. Gate-level reading in sampled play, 288 games | median 437 or more; 161 or more past 432; 73 or more of 144 in each half; no game cut below 864; at most 1% of lives waiting over 100 actions at the serve | median 460.5; 183; 87 and 96; no game cut; 0 of 2,003 lives (longest wait 1 action) | **passes** |

## Training

5,200,000 actions in 10.02 hours (144.2 actions per second), 324,977
learner updates and 2,214 training games, none cut. The memory peak was
7,007 MiB. The run was not paused. Return per training game in the agent's own play, by stretch,
beside its two references (`Q90` is the recipe; `N90` is `Q90`'s twin
with the coefficient cut to a tenth):

| Stretch | `E15` | Games | Past 432 | `Q90` | `N90` |
|---|---:|---:|---:|---:|---:|
| 0.8M–1.2M | 331.1 | 191 | 7 | — | — |
| 2.0M–2.4M | 379.0 | 169 | 20 | — | — |
| 2.4M–2.8M | 474.3 | 124 | 48 | 503.0 | 472.5 |
| 2.8M–3.2M | 493.7 | 121 | 51 | 477.4 | 513.3 |
| 3.2M–3.6M | 498.8 | 122 | 50 | — | — |
| 3.6M–4.0M | 492.2 | 129 | 49 | — | — |
| 4.0M–4.4M | 502.5 | 116 | 53 | — | — |
| 4.4M–5.2M (test 1) | 516.8 | 231 | 122 | 507.3 | 498.3 |

Learner reports by stretch (means of 25,000 reports each), beside
`N90`'s and `Q90`'s:

| Stretch | Policy entropy `E15` / `N90` / `Q90` (nats) | Latent loss `E15` / `Q90` | Dynamics KL `E15` / `Q90` | Return scale `E15` / `Q90` |
|---|---|---|---|---|
| 2.0M–2.4M | 2.38 / 2.33 / 2.33 | .030 / .029 | 5.42 / 5.02 | 147 / 142 |
| 2.4M–2.8M | 1.55 / 1.86 / 2.41 | .037 / .031 | 5.85 / 4.68 | 142 / 134 |
| 2.8M–3.2M | 0.93 / 1.38 / 2.40 | .036 / .032 | 5.76 / 4.93 | 145 / 130 |
| 3.6M–4.0M | 0.63 / 1.02 / 2.37 | .035 / .032 | 5.29 / 4.97 | 147 / 138 |
| 4.4M–4.8M | 0.46 / 1.07 / 2.31 | .035 / .031 | 5.44 / 4.78 | 147 / 133 |
| 4.8M–5.2M | 0.37 / 1.17 / 2.30 | .033 / .030 | 5.21 / 4.34 | 147 / 136 |

The cut works as intended: the actor's entropy keeps falling to 0.37
nats over 18 actions by the end. `N90`'s levelled off near 1.1 and
`Q90`'s stayed at 2.3. The world model's losses stay close to the
recipe's.

## The reading

Twelve never-used cohorts, 24 games each with `--life-loss-reset`:

| Agent and play | Past 432 of 288 | Median | Mean | Games at 864 | Lowest | Lives lost per 1,000 actions |
|---|---:|---:|---:|---:|---:|---:|
| Mean, **sampled** (temperature 1, no mix) | **183 (63.5%)** | **460.5** | 564.3 | 14 | 89 | 1.30 |
| Mean, own play (temperature .1) | 176 (61.1%) | 460 | 566.6 | 16 | 165 | 1.28 |
| Mean, greedy | 178 (61.8%) | 464 | 568.3 | 7 | 216 | 1.29 |
| 5.2M checkpoint, sampled, first six cohorts | 66 of 144 (45.8%) | 431 | 479.2 | 1 | 129 | 1.46 |

By cohort, games past 432 of 24 in sampled play: 14, 13, 18, 15, 13,
14 (first half, 87) and 15, 19, 14, 17, 16, 15 (second half, 96). No
cohort is under 13.

- **Sampled against own play: 183 against 176**, within the declared
  12 games. The two plays read the same. The entropy no longer
  separates them, as the cut intended. In `Q90` the gap was 56 games
  (131 against 187), in `N90` 5 at a lower level (145 against 150).
- **The mean against its 5.2M parent** in sampled play on the first six
  cohorts: 87 against 66 of 144 (difference 21, standard error 8.4);
  medians 450.5 against 431. Averaging adds 14.6 points of games here;
  in own play on five earlier runs it added 2 to 22.
- **Balls returned** (replays of all 288 games of each play):

| Play | Wide paddle | Wide, fastest | Narrow paddle | Narrow, fastest |
|---|---:|---:|---:|---:|
| Sampled | .978 | .944 | .938 | .905 |
| Own play | .979 | .949 | .936 | .902 |
| Greedy | .980 | .949 | .935 | .900 |

  The planner the gate was set from returns .985 and .938; the
  recipe's agents in own play .981 to .983 and .938 to .943. Sampled
  play now returns the narrow paddle's balls as well as own play does.
  `Q90`'s mean at temperature one returned .922.
- **Pace over 410 to 432 points**: 28.5 actions per point in sampled
  play (bootstrap standard error 1.4), 28.6 in own play, 32.0 greedily;
  lives lost per point there .066, .068 and .071. The recipe's runs
  spread from 27 to 36.
- **Serve waits**: 0 of 2,003 lives in sampled play waited more than
  100 actions (longest 1 action); own play and greedy play had none.

## Predictions

| Prediction | Odds given | Outcome |
|---|---|---|
| The smoke fails | 1 in 20 | did not |
| A stop rule triggers | 1 in 10 | did not |
| Test 1 holds | 7 in 10 | held |
| Test 2 passes | 3 in 10 | passed |
| Sampled play within 12 games of own play | 6 in 10 | within 7 |

## Disclosures

- The cells were paused for 77 seconds (07:08:50 to 07:10:07 UTC)
  after 8 cells, for the Meganeura session's test of three rebased pull
  requests. The kernel log had no records over that window, and at the
  thaw the only process on the card was the cell. Frozen
  cells repeat game for game, so the pause changes timings only.
- The training run took 10.02 hours; the declaration said about 10.2.
  The cells took 66 minutes; it said about 90.
- After the reading, the 126 frozen-export files of the 42 cells (9.6
  GiB) were deleted. Each one's tensors equal a kept file: the mean or
  the 5.2M checkpoint (`cleanup-20261213/` under the root).
- `E17`'s declaration was committed and its run launched after test 2's
  four cell conditions and the serve waits were read. The learner-report
  read of `E15`'s training log finished before `E17`'s launch; the
  replays (CPU) ran through `E17`'s first 20 minutes, and `E15`'s
  445 MiB memory log was read once in `E17`'s first minute.

## Limits

- One seed. A single mean's 288-game count spreads by about 17 games
  beyond its binomial error, and seed 13007 read 6 points of games
  under the other seeds with the same recipe. 183 is 22 over the bar.
  Hence the second seed.
- `E15` and `N90` differ in seed, cohorts and factor. Their sampled
  counts (183 and 145) do not isolate the factor. Within `E15`, the
  reading is that sampled play stands at own play's level.
- The training differs from DreamerV3's in disclosed ways: the frozen
  encoder transplanted from development seed 6007's `D60`, the
  learning-rate cut, the acting schedule, the entropy cut and the
  checkpoint average. The play read is upstream's sampled play.
- The factor of .01 was set before the run, not tuned.
