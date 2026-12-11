# Is seed 13007 lower, or do its cohorts read lower? The three earlier averaged agents on `H13`'s twelve cohorts

Declared 13:08 UTC December 11, before the queue was built and before
launch. Evaluation only. The assistant's design; the user was not
asked.

## Why

The two averaged agents of seed 13007 pass the first wall in 156
([`H13`](../results/2026-12-10-breakout-recipe-own-encoder-new-seed.md),
own encoder) and 162
([`Q13`](../results/2026-12-11-breakout-recipe-donor-encoder-seed13007.md),
`D60`'s encoder) of 288 own-play games, 318 of 576 together (55.2%).
The three earlier averaged agents on `D60`'s encoder pass it in 187,
186 and 179 of 288 (`Q90`, `T80`, `T50`; 552 of 864, 63.9%). The
difference, 8.7 points of games (standard error 2.6), is what puts seed
13007 at the bars where the other three are above them. But the two
groups were read on different cohorts: seed 13007's agents on one set
of twelve, `T80`'s and `T50`'s on a second, `Q90`'s on a third. A
cohort fixes the games' seeds, and whether one set of twelve can read 8
points lower than another for the same agent has not been measured.
Until it is, "seed 13007 is a weaker seed" and "these cohorts are
harder" are not told apart, and the second would mean that every
gate-level count on record carries more noise than its binomial error.

## Cells

`make_cohort_control77.py` (written before this declaration, not run)
for `queue-77.json`: the stored means of the checkpoints from 4.0M
through 5.2M of `Q90`, `T80` and `T50`
(`averaged/Q90-mean-4000k-5200k-7`, `averaged/T80-mean-4000k-5200k-7`,
`averaged/T50-mean-4000k-5200k-4`), each in own play on the twelve
cohorts of `H13`'s and `Q13`'s readings (4000538516 to 4000854400): 36
cells of 24 games, outputs under `cells77/` in root
`/x/Temp/kindle-breakout-acting-20261207`, guards `guards-77`,
`run_gpu_queue_longboot.py`. About 70 minutes. The command is the one
of those agents' earlier own-play cells with the seed and the output
paths changed (the builder asserts it). Own play only: it is the play
in which the difference was read. None of the three agents has been
run on these cohorts.

## Test

Games past 432 of the three agents together, 864 own-play games
(`scratch-scripts/cells77.py`), between two marks: their 552 on their
own cohort sets, and 477, what they would have at the 55.2% of seed
13007's agents. The marks are 75 games apart; a count of 864 games at
these shares has a standard error of 14, the difference of two such
counts 20.

| Outcome | Reading |
|---|---|
| 515 or more | The cohort set is not what lowers seed 13007's agents: on the same games' seeds the three earlier agents stay above them. The recipe's own-play level differs between seeds by about the gap that remains, and seed 13007 is the lowest of four. |
| 514 or fewer | This set of cohorts reads lower for the earlier agents too: half or more of the gap is the cohorts'. Counts read on different cohort sets carry more noise than their binomial error, the gate-level readings on record are restated with that caveat, and seed 13007 is not shown to be a weaker seed. |

Reported beside it, not tests: each agent's count against its own
earlier count (a difference has a standard error near 12), medians,
games cut, counts by cohort, a chi-square for equal cohorts over the
three agents and over all five, and the correlation between the
cohorts' counts of the three agents and of seed 13007's two.

## Predictions

515 or more: three in four. Each agent within 20 games of its earlier
count: six in ten.

## Limits

- Own play only; three agents on one further cohort set.
- The 552 is itself a count with a standard error of 14; the bar sits
  midway between the marks and a result near it decides little.
- A reading of 515 or more says the cohort set does not explain the
  gap; it leaves a difference between seeds measured on two agents of
  one seed.
- No run follows from this declaration.
