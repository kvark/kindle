# Does a mean of sharp policies play at temperature one as the plain mean plays greedily? The means of `N60`'s and `D60`'s late checkpoints

Declared 11:15 UTC December 9, before the means were built and before
any of its cells. Evaluation only; the assistant's design, the user was
not asked.

## Why

[The screen of single checkpoints](../results/2026-12-09-breakout-entropy-cut-actor-distribution.md)
read "closes": the run trained with a tenth of the entropy coefficient
(`N60`) plays at temperature one, without the uniform mix, as it plays
greedily. Its declaration makes the recipe with the entropy cut the
next training run. The same screen shows why that run may gain
nothing: the two plays met at 31% to 33% of games past the wall, near
the plain run's play at temperature one (29%) and under its greedy
play (38%).

The recipe's agent is not a single checkpoint but the plain mean of
several, and averaging has lifted the two plays unequally: the
recipe's means pass the wall in 60% to 69% of greedy and own-play
games where single checkpoints are near 48%, and in 43% to 50% of
games at temperature one without the mix where single checkpoints of
the long runs were at 40%. If a mean's gain goes to the top of the
distribution, a mean of policies whose distribution is already narrow
could carry that gain into play at temperature one. That is the case
in which the ten-hour run has a prospect, and it can be read on the
checkpoints that exist.

## Agents and cells

`averaged/D60-mean-2800k-3600k-3` and `averaged/N60-mean-2800k-3600k-3`:
the plain mean of each run's float tensors at 2.8M, 3.2M and 3.6M
(`average_checkpoints.py`, the 3.6M checkpoint first for its
metadata). Seed 6007, twins through 2.4M.

36 cells, 24 games each, `--life-loss-reset`: each mean sampled with
`--action-temperature 1 --action-unimix 0` and greedy, on nine cohorts:
the six of the single-checkpoint screen (4000313131, 4000777001,
4000022003, 4000818181, 4000929293, 4000131415) and 4000271828,
4000314159 and 4000161803. That gives 216 games per mean and play.
Root `/x/Temp/kindle-breakout-acting-20261207`, `make_mean_queue70.py`
(templates: the single-checkpoint screen's cells at 3.6M; the builder
asserts that only the restored agent, the output paths and the cohort
seed differ), `queue-70.json`, guards `guards-70`,
`run_gpu_queue_longboot.py`, outputs under `cells70/`. About 75
minutes.

Games past 432 of 216: D1 and DG for `D60`'s mean at temperature one
and greedy, N1 and NG for `N60`'s. The difference of two such counts
has a standard error of about 10 games.

## Test 1: does the plain mean show the gap?

DG − D1 is 11 or more. If not, a mean of this older recipe's
checkpoints does not show what the recipe's means show, and the screen
does not answer its question.

## Test 2: where does the sharp mean play at temperature one?

| Reading | Condition | What follows |
|---|---|---|
| Has a prospect | N1 is at least DG − 10 and more than D1 + 10 | The recipe with the entropy cut is declared as the next training run, to be read at temperature one without the mix. |
| No prospect | N1 is at most D1 + 10 and less than DG − 10 | That run is not declared. The entropy cut is closed as a way to the gate's level at temperature one. |
| Not separated | otherwise | That run is not declared from this screen. |

## Observations, not tests

- NG against DG: whether the sharp mean's greedy play is below the
  plain mean's, as the single checkpoints' was.
- Each mean against its three parents on the six shared cohorts (144
  games against 432), in each play: what averaging adds on this older
  recipe, where an earlier reading on the same recipe (seed 22003)
  found that averaging after the rate cut added nothing in pooled play
  with the mix.
- Return rates by paddle width, medians, cut games and serve waits.

## Predictions

Test 1 passes: seven in ten. Test 2: has a prospect one in four, no
prospect four in ten, not separated the rest.

## Limits

- One mean of three checkpoints per run, one run of each kind, one
  seed, from the recipe before the donor encoder and the acting
  schedule; the means span 0.8M actions at 400,000 apart where the
  recipe's span 1.2M at 200,000 apart.
- "Has a prospect" is a reason to spend the run, not evidence that the
  recipe's averaged agent would be at the gate's level at temperature
  one.
- Cohorts used before with other agents; evaluation only.
