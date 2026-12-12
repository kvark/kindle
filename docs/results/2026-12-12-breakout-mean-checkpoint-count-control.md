# Leaving the 5.2M checkpoint out of the recipe's mean costs nothing in general; readings of near-identical means move by up to 31 games

Result of [the declaration](../experiments/2026-12-12-breakout-mean-checkpoint-count-control.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: `make_count_cells81.py`,
`queue-81.json` (48 cells, 06:37 to 07:49 UTC December 12, 71.5
minutes, plain host guard, all 48 verdicts passed, no kernel fault),
the four means in `averaged/` (`scratch-scripts/average81.sh`),
sources pinned in `sources-81.sha256`, reading in
`analysis/report81.txt` (`scratch-scripts/report81.py`). Evaluation
only; the assistant's design, the user was not asked.

`U13`'s [cut run](2026-12-12-breakout-standardized-recipe-cut-run.md)
needed its agent to be a mean of six checkpoints (4.0M through 5.0M)
instead of seven, and the control of that substitution, `H13`'s own
six-checkpoint mean, read 26 games of 288 under its seven-checkpoint
mean (130 against 156; standard error 12.0). This control repeats the
substitution on the three other runs with a stored seven-checkpoint
reading on the same twelve cohorts, and reads `H13`'s other
six-checkpoint mean (4.2M through 5.2M).

**Result.** Test 1: **no general cost shown**: the three differences
are +31, +8 and −1, mean +12.7 (standard error 6.7). Test 2: **not
more than the game count shown** by its bar (chi-square 7.62 on 3
degrees of freedom, bar 7.81). With `H13`'s difference, seen before
the declaration, the chi-square is 12.35 on 4 (bar 9.49), and the four
differences have a root mean square of 20.6 games against 11.7
expected from the game counts alone. `H13`'s late six reads 168, with
its seven (156).

## Play

Own play, 24 games per cell, `--life-loss-reset`, `H13`'s twelve
cohorts.

| Run | Mean of seven, 4.0M to 5.2M (stored) | Mean of six, 4.0M to 5.0M | Difference (standard error) | Medians, seven and six |
|---|---:|---:|---:|---|
| `Q13` (seed 13007, `D60`'s encoder) | 162 | **193** | +31 (11.6) | 445, 476.5 |
| `Q90` (seed 9029) | 172 | 180 | +8 (11.7) | 467.5, 476.5 |
| `T80` (seed 8017) | 186 | 185 | −1 (11.5) | 460, 461 |
| `H13` (seed 13007, own encoder; from `queue-80`) | 156 | 130 | −26 (12.0) | 435, 431 |
| `H13`, mean of six, 4.2M to 5.2M | 156 | 168 | +12 (11.9) | 435, 446 |

No game of the new arms is cut; their lowest games are 163 to 259 and
they lose 1.20 to 1.34 lives per 1,000 actions (the seven-checkpoint
means 1.20 to 1.38). Halves of the cohorts: `Q13` six 100 and 93,
`Q90` six 82 and 98, `T80` six 94 and 91, `H13` late six 86 and 82.

## Reading

- The recipe's rule (every checkpoint kept from 4.0M through 5.2M)
  stays; the last checkpoint is not what makes a mean.
- **One mean's count carries more spread than its game count.** Means
  that share five or six of their checkpoints read 162 and 193 (`Q13`)
  or 130, 156 and 168 (`H13`) of 288 on the same cohorts. The declared
  test does not establish an excess on three differences; the five
  readings together put the extra spread of a difference at about 17
  games beside the 12 from the game counts. Until a declared test
  says otherwise, a difference under about 30 games between two single
  means is not read as an effect.
- That applies to earlier comparisons on these cohorts. Seed 13007's
  shortfall against the three runs on `D60`'s encoder (6.0 points of
  games in the [cohort control](2026-12-11-breakout-cohort-control.md))
  rested on one mean per run; `Q13`'s six-checkpoint mean (193, median
  476.5) reads above all three. `U13`'s "not separated" is unaffected.
- `Q13`'s 193 is the highest count on these cohorts, but it is one
  variant among several of one run, read on cohorts already read for
  nine agents: no claim about the gate follows.

## Predictions

Test 1, no general cost shown: seven in ten (so read). Test 2, more
than the game count: two in ten (not shown, by .19 of chi-square).
`H13`'s late six at 150 or more: four in ten (so read).

## Limits

- Three runs on `D60`'s encoder and one on `G13`'s; one cohort set,
  now read for eleven agents.
- The differences are between agents sharing most of their weights:
  they measure the reading's spread for near-identical agents, not
  the spread between runs.
- Own play only.

## Disclosures

- The queue took 71.5 minutes against the 55 declared.
- Its 48 frozen exports (144 weight files, 11.0 GiB) were deleted
  after each file was verified against a kept one (`cleanup-20261212b/` under the root).
