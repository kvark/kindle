# Does leaving the 5.2M checkpoint out of the recipe's mean cost games? A control on three more runs

Declared 06:35 UTC December 12, before any of its cells. Evaluation
only; the assistant's design, the user was not asked.

## Why

`U13` was cut at 5.0M, so its agent is the mean of six checkpoints
(4.0M through 5.0M) instead of the recipe's seven (through 5.2M). The
[amendment](2026-12-12-breakout-standardized-recipe-cut-run.md)
controlled the substitution with `H13`'s own six-checkpoint mean on
the same twelve cohorts. That control came out far from its
seven-checkpoint mean: **130 of 288 own-play games past the first wall
against 156**, a difference of 26 with a standard error of 12.0 (the
amendment gave seven in ten that it would be within 12). `U13`'s
reading did not depend on it (137; "not separated" against either
anchor), but the difference matters for three things:

- the recipe's rule ("the plain mean of every checkpoint kept from
  4.0M through 5.2M") if one checkpoint of seven moves an agent by
  nine points of games;
- how much of `U13`'s 137 is the cut;
- every band declared so far, which takes the game count's binomial
  error (9.2 games on 288, 12.0 for a difference) as the error of a
  reading. If means built from nearly the same checkpoints scatter
  more than that, the bands are too narrow.

One difference of 2.2 standard errors, among the many comparisons on
record, does not say which. Three more runs have all seven checkpoints
and a stored reading of their seven-checkpoint mean on these cohorts.

## Run

Root `/x/Temp/kindle-breakout-acting-20261207`,
`make_count_cells81.py`, `queue-81.json`, guards `guards-81`, the plain
host guard: 48 cells of 24 games in own play with `--life-loss-reset`
on `H13`'s twelve cohorts, in cohort order with the four arms
interleaved. About 55 minutes, 7.0 GiB per cell.

| Arm | Agent | Stored reading of the seven-checkpoint mean on these cohorts |
|---|---|---|
| `Q13` six | mean of 4.0M through 5.0M (`averaged/Q13-mean-4000k-5000k-6`) | 162 |
| `Q90` six | the same steps (`averaged/Q90-mean-4000k-5000k-6`) | 172 |
| `T80` six | the same steps (`averaged/T80-mean-4000k-5000k-6`) | 186 |
| `H13` late six | mean of 4.2M through 5.2M (`averaged/H13-mean-4200k-5200k-6`) | 156; its first six 130 |

The means are built with `scratch-scripts/average_checkpoints.py`,
sources from the latest step down, as every earlier mean. Reader:
`scratch-scripts/report81.py`, which asserts the stored counts above
before it prints.

## Test 1: does leaving out the last checkpoint cost in general?

The mean of the three differences, six-checkpoint count minus
seven-checkpoint count, of `Q13`, `Q90` and `T80` (each difference has
a standard error of about 12; their mean about 6.9).

| Band | Mean difference | Reading |
|---|---|---|
| Costs | −14 or less | The mean depends on its last checkpoint beyond the game count's error. `U13`'s 137 is then a low reading of what the full run would have given, and a mean with more late checkpoints is worth its own declaration. |
| No general cost shown | between −14 and 14 | `H13`'s 26 is its own: its 5.2M checkpoint, or the scatter of test 2. |
| Gains | 14 or more | The reverse; reported, nothing follows without another reading. |

`H13`'s difference was seen before this text and is not part of the
test; the mean of all four is reported beside it.

## Test 2: do readings of near-identical means scatter more than the game count?

Chi-square of the three differences against their binomial variances,
3 degrees of freedom.

| Band | Chi-square | Reading |
|---|---|---|
| More than the game count | 7.81 or more | Later declarations take their bands from the measured scatter, and the differences on record between single means are read with it. |
| Not shown | below 7.81 | The bands stay. Three differences cannot show a modest excess. |

With `H13`'s included (4 degrees of freedom, bar 9.49) it is reported
as an observation.

## Observation, not a test

`H13`'s late six (4.2M through 5.2M, with the 5.2M checkpoint and
without 4.0M) against 156 and 130: at 150 or more it is with the
seven, at 136 or fewer with the first six, between is not determined.
One count cannot separate 130 from 156 firmly (standard error 12).

Also reported: games cut below 864, the lowest game and the lives lost
per 1,000 actions of each arm (the first six of `H13` and `U13`'s six
both have games under 100; no seven-checkpoint mean has one under
157).

## Predictions

Test 1: costs two in ten, no general cost shown seven in ten, gains
one in ten. Test 2: more than the game count two in ten. `H13`'s late
six at 150 or more: four in ten; 136 or fewer: three in ten.

## Limits

- Three runs, all on `D60`'s encoder, and one cohort set that has now
  been read for six agents; nothing was chosen on it.
- The differences are between agents that share five or six of their
  checkpoints: they measure this substitution, not the scatter between
  runs.
- Own play only; no greedy cells, no replays unless a band other than
  the middle ones is read.
- Evaluation only. No change to the recipe and no claim about the gate
  follows from any band.
