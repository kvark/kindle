# The entropy cut makes play at temperature one and greedy play alike, mostly by lowering greedy play

Result of [the declaration](../experiments/2026-12-09-breakout-entropy-cut-actor-distribution.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: `queue-69.json` (22
cells) and `queue-69b.json` (the other 32), 08:54 to 10:49 UTC December
9, guards `guards-69` and `guards-69b`, cells under `cells69/`,
readings in `analysis/cells69.txt` and `analysis/*q69*`. No kernel
fault. Evaluation only; the assistant's design, the user was not asked.

Two interruptions, neither a device fault. The queue runner was held
between jobs from 08:58 to 09:29 UTC while the Meganeura session used
the card. At 10:01 UTC the guard stopped the twenty-third cell on one
of its reads of the kernel journal exceeding its 3-second limit; the
cut cell's partial files are in `cells69/interrupted-69/` and the cell
was run again with the remaining 31.

**Result.** Test 1 **passes** and test 2 reads **closes**. On the plain
run `D60`, play at temperature one without the uniform mix passes the
first wall in 126 of 432 games against 166 in greedy play and returns
.908 of the narrow paddle's balls against .921. On `N60`, trained with
a tenth of the entropy coefficient from 2.4M, the two plays are alike:
142 against 132 of 432, .912 against .915. **But the two plays meet
nearer the plain run's sampled play than its greedy play:** `N60` at
temperature one is 16 games above `D60` at temperature one (standard
error 13.6) and `N60`'s greedy play is 34 games below `D60`'s (standard
error 13.9). The screen does not show that the entropy cut lifts play
at temperature one to the level the plain run plays greedily.

## Declared tests

432 games per run and play: three checkpoints (2.8M, 3.2M, 3.6M), six
cohorts, 24 games per cell, `--life-loss-reset`.

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| 1. A gap on the plain run `D60` | temperature one at least 14 games under greedy play, or the narrow paddle at least .006 under | 126 against 166 (gap 40, standard error 13.8); .908 against .921 (gap .013, standard error .003) | passes on both |
| 2. `N60` | closes if temperature one is at least greedy − 13 games and the narrow paddle is within .005 | 142 against 132 (gap −10, standard error 13.7); .912 against .915 (gap .003, standard error .003) | closes |

The two runs' gaps differ by 50 games (standard error 19.5).

## The plays

| Run | Play | Games | Past 432 | Median | Mean | Lives lost per 1,000 actions | Wide | Narrow | Narrow, fastest | A move among the last two actions, wide |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D60` | temperature 1, no mix | 432 | 126 (29.2%) | 424 | 442.8 | 1.68 | .972 (23,053) | .908 (16,332) | .86 | .64 |
| `D60` | greedy | 432 | 166 (38.4%) | 428 | 467.8 | 1.55 | .974 (24,358) | .921 (19,389) | .88 | .60 |
| `N60` | temperature 1, no mix | 432 | 142 (32.9%) | 424 | 453.0 | 1.63 | .973 (23,716) | .912 (17,337) | .87 | .62 |
| `N60` | greedy | 432 | 132 (30.6%) | 424 | 460.3 | 1.60 | .974 (23,718) | .915 (18,336) | .87 | .61 |

Games past 432 of 144 by checkpoint, and of 216 by cohort set:

| Run | Play | 2.8M | 3.2M | 3.6M | The runs' own three cohorts | The three additional cohorts |
|---|---|---:|---:|---:|---:|---:|
| `D60` | temperature 1, no mix | 42 | 38 | 46 | 68 | 58 |
| `D60` | greedy | 62 | 52 | 52 | 82 | 84 |
| `N60` | temperature 1, no mix | 36 | 53 | 53 | 65 | 77 |
| `N60` | greedy | 37 | 46 | 49 | 70 | 62 |

No game of the 1,728 is cut at the action cap; no life waits more than
11 actions at the serve.

The mix's part, on the runs' own three cohorts (216 games; the cells
with the mix are the runs' own of November):

| Run | With the 1% mix | Without it | Wide | Narrow |
|---|---:|---:|---|---|
| `D60` | 42 | 68 | .966 to .973 | .899 to .909 |
| `N60` | 47 | 65 | .968 to .975 | .903 to .911 |

## Observations

- **`D60`'s greedy play is ahead of its play at temperature one at
  every checkpoint and on both cohort sets** (by 20, 14 and 6 games of
  144; by 14 and 26 of 216). `N60`'s two plays cross: greedy ahead by 5
  on the runs' own cohorts, temperature one ahead by 15 on the
  additional ones.
- **`N60`'s greedy play is below `D60`'s** on both cohort sets (70
  against 82 and 62 against 84 of 216; 132 against 166, a difference of
  7.9 points of games with a standard error of 3.2) and on the narrow
  paddle (.915 against .921, standard error .003). The November cells
  showed it on three cohorts (70 against 82) and it was read as one
  weak checkpoint; the three additional cohorts repeat it at every
  checkpoint (20, 19 and 23 of 72 against 31, 26 and 27).
- **At temperature one the sharper policy gains little:** 3.7 points of
  games over `D60` (standard error 3.1) and .004 on the narrow paddle
  (standard error .003).
- The mix costs both runs the same as it costs everything else read so
  far: .007 on the wide paddle, .008 to .010 on the narrow one, 18 and
  26 games of 216.
- The move into contact follows the play, not the run: a move among the
  last two actions in .62 to .64 of wide descents at temperature one
  and .60 to .61 in greedy play.

## Reading

The declared reading is "closes", and the prediction behind the screen
held: a policy trained with a tenth of the entropy coefficient plays at
temperature one, without the mix, as it plays greedily. What the screen
was for, though, is whether that would bring an agent's play at
temperature one up to the level it reaches greedily, and on that the
observations are discouraging: the sharper run's common level (31% to
33% of games past the wall) is near the plain run's play at temperature
one (29%), not its greedy play (38%). One run of each kind, so whether
the lower greedy play is the entropy cut's doing or this run's is not
separated; the plain recipe's two runs on this seed had greedy play at
82 and 78 of 216 on the own cohorts where `N60` has 70.

The declaration makes the recipe with the entropy cut the next training
run, under its own declaration. That stands as the next training run on
this line. Before ten hours are spent on it, a cheaper check is
declared separately: the recipe's agent is a mean of checkpoints, and
averaging has lifted greedy play much more than play at temperature
one, so the plain means of `N60`'s and of `D60`'s three checkpoints are
read at temperature one and greedily. If a mean of sharp policies plays
at temperature one as the plain mean plays greedily, the run has a
prospect; if not, it does not.

Which play the gate asks for stays the user's to say.

## Limits

- Single checkpoints of one seed, one run of each kind, from the recipe
  before the donor encoder, the acting schedule and the averaging.
- Half of the greedy games are the runs' own cells from November
  (earlier boot, the runner before `--action-unimix`).
- Cohorts used before with other agents; evaluation only.
