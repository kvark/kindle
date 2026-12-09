# The mean of the entropy-cut run's checkpoints passes the wall in 53% of games at temperature one, level with or above the plain mean's greedy play

Result of [the declaration](../experiments/2026-12-09-breakout-entropy-cut-averaged-agents.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: `queue-70.json`, 36
cells, 11:16 to 12:18 UTC December 9, guards `guards-70`, cells under
`cells70/`, readings in `analysis/cells70.txt` and `analysis/*q70*`. No
kernel fault, no stop. Evaluation only; the assistant's design, the
user was not asked.

**Result.** Test 1 **passes** and test 2 reads **has a prospect**. Of
216 games on nine cohorts, the plain mean of `D60`'s checkpoints at
2.8M, 3.2M and 3.6M passes the first wall in 76 at temperature one
without the uniform mix and in 99 greedily; the mean of `N60`'s, the
run trained with a tenth of the entropy coefficient, in **115 at
temperature one (53.2%, median 435.5)** and 104 greedily. The sharp
mean returns the narrow paddle's balls at temperature one as the plain
mean does greedily (.930 both; the plain mean at temperature one .914).
Averaging adds about 20 points of games to the entropy-cut run in both
plays and 4 to 6 to the plain run.

## Declared tests

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| 1. The plain mean shows the gap | greedy − temperature one is 11 games or more | 99 − 76 = 23 (standard error 10.1) | passes |
| 2. Where the sharp mean plays at temperature one | has a prospect: at least 89 (the plain mean's greedy count − 10) and more than 86 (its count at temperature one + 10) | 115 | has a prospect |

The sharp mean at temperature one is 39 games above the plain mean at
temperature one (standard error 10.2) and 16 above the plain mean's
greedy play (10.4).

## The plays

216 games per mean and play: nine cohorts, 24 games per cell,
`--life-loss-reset`.

| Mean of | Play | Past 432 | Median | Mean | Reach 400 | Lives left at 400 | Lives lost per 1,000 actions | Wide | Narrow | Narrow, fastest | A move among the last two actions, wide |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D60` | temperature 1, no mix | 76 (35.2%) | 427 | 483.4 | .833 | 2.63 | 1.56 | .978 (12,050) | .914 (9,378) | .88 | .63 |
| `D60` | greedy | 99 (45.8%) | 431 | 500.0 | .843 | 2.99 | 1.38 | .979 (12,048) | .930 (11,932) | .89 | .59 |
| `N60` | temperature 1, no mix | 115 (53.2%) | 435.5 | 519.4 | .917 | 2.82 | 1.38 | .978 (12,500) | .930 (11,534) | .89 | .60 |
| `N60` | greedy | 104 (48.1%) | 431 | 508.9 | .852 | 2.92 | 1.43 | .978 (12,183) | .929 (11,385) | .89 | .59 |

No game of the 864 is cut at the action cap; the longest wait at the
serve is 12 actions. Games past 432 of 24 by cohort (313131, 777001,
022003, 818181, 929293, 131415, 271828, 314159, 161803):

| Mean of | Play | By cohort |
|---|---|---|
| `D60` | temperature 1, no mix | 7, 7, 7, 11, 10, 8, 7, 10, 9 |
| `D60` | greedy | 8, 8, 9, 10, 13, 13, 13, 13, 12 |
| `N60` | temperature 1, no mix | 11, 14, 16, 15, 12, 8, 13, 11, 15 |
| `N60` | greedy | 11, 13, 11, 10, 11, 15, 14, 7, 12 |

## Each mean against its three parents

On the six cohorts shared with [the single-checkpoint screen](2026-12-09-breakout-entropy-cut-actor-distribution.md):
the mean's 144 games against its parents' 432.

| Run | Play | Parents past 432 | Mean past 432 | Gain in points of games (standard error) | Narrow paddle, parents to mean |
|---|---|---:|---:|---:|---|
| `D60` | temperature 1, no mix | 126 of 432 (29.2%) | 50 of 144 (34.7%) | 5.6 (4.5) | .908 to .914 |
| `D60` | greedy | 166 of 432 (38.4%) | 61 of 144 (42.4%) | 3.9 (4.7) | .921 to .930 |
| `N60` | temperature 1, no mix | 142 of 432 (32.9%) | 76 of 144 (52.8%) | 19.9 (4.7) | .912 to .930 |
| `N60` | greedy | 132 of 432 (30.6%) | 71 of 144 (49.3%) | 18.8 (4.7) | .915 to .929 |

(The means' return rates are over all nine cohorts, the parents' over
the six.) The wide paddle goes from .972 to .974 on the parents to .978
to .979 on every mean.

## Observations

- **The sharp mean's two plays are alike, as its parents' were, and
  both are where the plain mean's greedy play is:** 115 and 104 against
  99 of 216, narrow paddle .930 and .929 against .930. The single
  checkpoints had met low (31% to 33%, under the plain run's greedy
  38%); the means do not.
- **Averaging adds about 20 points of games to the entropy-cut run and
  4 to 6 to the plain run**, in both plays. The plain run's small gain
  agrees with the earlier reading on this recipe that a mean of
  checkpoints after the rate cut adds nothing. Why the sharp run gains
  so much more is not explained.
  Post hoc (`analysis/weight-walk70.txt`): it is not that the sharp
  run's weights move farther. Both runs' actors move .064 of their norm
  between neighbouring checkpoints and .091 to .094 over 800,000
  actions, and each parent is .029 to .049 from its run's mean; the
  critics and world models move alike too.
- At temperature one the sharp mean reaches 400 in .917 of games where
  the other three cells are at .833 to .852.
- For scale, not a comparison: the recipe's three averaged agents (the
  donor encoder, the acting schedule, 5.2M actions; other cohorts) pass
  the wall in 43% to 50% of games at temperature one without the mix
  with medians of 431 to 432.5, and in 62% to 69% in own play and
  greedily.

## Reading

By the declaration the screen gives the recipe run with the entropy
cut a prospect, and it is declared separately as the next training
run, to be read at temperature one without the mix. The prediction for
this outcome was one in four.

This is not a gate reading and not evidence that the recipe's averaged
agent would be at the gate's level at temperature one: 53.2% and a
median of 435.5 on reused cohorts, from one mean of one run of an older
recipe, are below the conditions used for the gate's level (55.9% and
437). Which play the gate asks for stays the user's to say.

## Limits

- One mean of three checkpoints per run, one run of each kind, one
  seed, from the recipe before the donor encoder and the acting
  schedule.
- The standard error of a difference of two counts of 216 is about 10
  games; the sharp mean's two plays and the plain mean's greedy play
  are not separated from one another.
- Cohorts used before with other agents; evaluation only.
