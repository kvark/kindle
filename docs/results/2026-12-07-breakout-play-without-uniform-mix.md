# Without the 1% uniform action mix, sampled play returns the wide paddle's balls as greedy play does: all three tests pass

Result of [the declaration](../experiments/2026-12-07-breakout-play-without-uniform-mix.md).
Root `/x/Temp/kindle-breakout-temperature-20261206`, `queue-60.json`,
cells in `cells/` (tags `u0t100`, `u0t025`, `u0t010`), readings in
`analysis/` (`summary60.txt`, `cells60.txt`,
`serve-delay-pooled-u0t*.txt`, `*-width-speed.txt`). Evaluation only:
36 sampled cells with `--action-unimix 0` at temperature .1, 1 and .25
on `L60` at 6.0M and 6,343,176 and `L50` at 4.8M and 5.2M, three
cohorts, 24 games per cell. The queue ran on the card from 00:53 to
01:34 UTC December 7, 36 of 36 jobs, no kernel fault record. The
screen was the assistant's design; the user was not asked. These cells
are not gate readings.

**Result.** All three tests pass. Without the uniform mix the
wide-paddle return rate is .975 to .977 at every temperature, greedy
play's level (.974), where every cell with the mix had .968 to .969.
At temperature .1 without the mix 142 of 288 games pass the first wall
(119 with the mix, 157 greedy), and no game is cut or waits at the
serve. By the declared rule the training run that follows acts at
temperature .1 without the mix:
[`T50`](../experiments/2026-12-07-breakout-acting-schedule.md),
declared and launched at 01:46 UTC December 7.

## Declared tests

| Test | Bar | Measured | |
|---|---|---:|---|
| 1. Wide-paddle return rate pooled over the three settings | .971 or more | .976 (43,930 descents; standard error .001) | passes |
| 2. Games past the first wall at temperature .1 without the mix | 138 of 288 or more | 142 | passes |
| 3. Games cut at the action cap, 36 cells | 0 | 0 of 864 | passes |
| 3. Lives waiting more than 100 actions at the serve, each setting and checkpoint | at most 1% | 0 of 5,697 (longest wait 10 actions) | passes |

The rule for the training run's temperature (the highest of 1, .25 and
.1 whose cells pass the wall in 138 games or more and pass test 3):
116 at 1, 135 at .25, 142 at .1, so .1. The .25 cells miss the bar by
three games.

## By setting, four checkpoints pooled

288 games per row; rates with the number of descents. The rows with
the mix are the references and
[the temperature screen](2026-12-07-breakout-tempered-play-long-runs.md)'s.

| Play | Past 432 | Median | At 400 or more | Wide returned | Wide, fastest | Narrow returned | Narrow, fastest |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sampled: temperature 1 with the mix | 84 | 424 | 228 | .969 (14,383) | .930 | .908 (10,892) | .863 |
| Temperature .25 with the mix | 110 | 427 | 222 | .969 (14,748) | .925 | .915 (11,586) | .865 |
| Temperature .1 with the mix | 119 | 428 | 235 | .968 (14,994) | .925 | .929 (13,425) | .890 |
| No mix, temperature 1 | 116 | 428 | 244 | .975 (14,287) | .933 | .912 (12,313) | .870 |
| No mix, temperature .25 | 135 | 431 | 249 | .977 (14,765) | .945 | .930 (15,588) | .893 |
| No mix, temperature .1 | 142 | 431 | 252 | .975 (14,878) | .940 | .929 (15,158) | .888 |
| Greedy | 157 | 441 | 247 | .974 (14,811) | .933 | .935 (16,249) | .903 |

- **The mix is the wide paddle's whole gap.** Dropping it adds .006 to
  .008 at each temperature and leaves nothing to greedy play.
- **Dropping the mix alone, at temperature 1, is worth 32 games**: 116
  against 84, as much as lowering the temperature to .5, .25 or .1 with
  the mix kept (116, 110, 119). The actor's own distribution is the
  recipe's sampled play less one uniform action in a hundred.
- On the narrow paddle the mix costs about .004 at temperature 1 and
  the temperature the rest: .929 to .930 at .25 and .1 without the mix
  against greedy play's .935.
- A game lasts 88 descents in sampled play, 92 without the mix, 104 to
  105 without the mix at .25 and .1, and 108 in greedy play.
- At .25 the narrow-paddle rate is .930 without the mix and was .915
  with it, more than the mix moves it at 1 or at .1. Cells of one
  setting share long games, so the rates' binomial standard errors
  (.002 to .003) understate how far two sets of cells can differ; the
  two .25 rows are read as noisy, not as an effect of the mix at .25.

By run:

| Play | `L60`: past 432 of 144 | wide | narrow | `L50`: past 432 of 144 | wide | narrow |
|---|---:|---:|---:|---:|---:|---:|
| Sampled | 42 | .970 | .904 | 42 | .969 | .912 |
| No mix, 1 | 61 | .974 | .911 | 55 | .976 | .913 |
| No mix, .25 | 72 | .979 | .931 | 63 | .974 | .929 |
| No mix, .1 | 76 | .976 | .930 | 66 | .975 | .929 |
| Greedy | 89 | .977 | .937 | 68 | .972 | .934 |

On `L50`, the held-out seed's run, play without the mix at .1 is level
with greedy play (66 and 68 of 144; medians 430 and 432).

## By checkpoint

Games past 432 of 72, with the median.

| Checkpoint | Sampled | No mix, 1 | No mix, .25 | No mix, .1 | Greedy |
|---|---:|---:|---:|---:|---:|
| `L60` 6.0M | 19 (422.5) | 33 (431) | 38 (435.5) | 40 (447.5) | 41 (448) |
| `L60` 6.34M | 23 (424) | 28 (425.5) | 34 (431) | 36 (438.5) | 48 (465.5) |
| `L50` 4.8M | 23 (427) | 20 (428) | 31 (428) | 36 (432) | 41 (448) |
| `L50` 5.2M | 19 (424) | 35 (431) | 32 (428) | 30 (428) | 27 (426.5) |

## Serve

No game is cut. The longest wait at the serve is 8 actions at
temperature 1, 10 at .25 and 5 at .1, with a median of 0 at every
checkpoint.

## Reading

- The declared reading for "1 and 2 pass": the uniform mix is what
  tempered play lacked. The recipe's sampled play loses to greedy play
  of the same weights for two separable reasons, a uniform action in a
  hundred (the wide paddle, and 32 games of 288 by itself) and the
  width of the actor's own distribution (the narrow paddle).
- Every sampled evaluation and every training game of the
  life-terminal recipe's runs carried the mix. The sampled rows of
  their reports are the recipe's play with it.
- This is evaluation of frozen agents under another way of drawing
  actions. Whether an agent that acts this way while it trains learns
  as well is what `T50` tests.

## Limits

- Evaluation only, on four checkpoints of two runs that share one
  encoder; both seeds' checkpoints are in development use.
- The references share cohort seeds with these cells and differ in
  their action draws.
- The temperature for `T50` was chosen by a count that separates .25
  from .1 by seven games of 288; the rule was declared, the difference
  is not a finding.
- The bars were midpoints; passing them says a setting is nearer greedy
  play than play with the mix, and at .1 it is still 15 games of 288
  below greedy play.
- Not gate readings. The gate is not met.
