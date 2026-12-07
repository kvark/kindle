# Lower action temperatures on the long runs: the narrow paddle recovers most of its gap to greedy play, the wide paddle none, and the tests at .25 fail

Result of [the declaration](../experiments/2026-12-06-breakout-tempered-play-long-runs.md).
Root `/x/Temp/kindle-breakout-temperature-20261206`, `queue-58.json`,
cells in `cells/`, readings in `analysis/` (`summary58.txt`,
`cells58.txt`, `serve-delay-pooled-t*.txt`, `*-width-speed.txt`).
Evaluation only: 36 sampled cells with `--action-temperature` .25, .1
and .5 on `L60` at 6.0M and 6,343,176 and `L50` at 4.8M and 5.2M, three
cohorts, 24 games per cell. The queue ran on the card from 23:54 UTC
December 6 to 00:40 UTC December 7, 36 of 36 jobs, no kernel fault
record. The screen was the assistant's design; the user was not asked.
These cells are not gate readings.

**Result.** At temperature .25 test 2 passes and tests 1 and 3 fail.
Sampling at a lower temperature returns more narrow-paddle balls, up to
.929 at .1 against sampled play's .908 and greedy play's .935, and
passes the wall in 110 to 119 of 288 games against 84 and 157. On the
wide paddle no temperature returns more balls than sampled play (.968
to .969 against .969; greedy .974). The declared reading applies: at
.25 the gap is not half closed, and .1 does not close it either. What
still separates the .1 cells from greedy play is about .006 on each
paddle, and every tempered cell kept the 1% uniform action mix that
greedy play does not have. That mix is the candidate for the rest; this
screen did not test it.

## Declared tests, temperature .25

| Test | Bar | Temperature .25 | Sampled | Greedy | |
|---|---|---:|---:|---:|---|
| 1. Narrow-paddle return rate, four checkpoints | .922 or more | .915 (11,586; standard error .003) | .908 (10,892) | .935 (16,249) | fails |
| 2. Games cut at the action cap | 0 | 0 of 288 | 0 | 0 | passes |
| 2. Lives waiting more than 100 actions at the serve, each checkpoint | at most 1% | 0 of 1,900 (longest wait 10 actions) | | | passes |
| 3. Games past the first wall | 121 of 288 or more | 110 | 84 | 157 | fails |

The declaration quoted greedy play's narrow-paddle rate as .936; pooled
from the per-checkpoint tables by descent count it is .935. The bar was
set from .936 and is not moved.

## By temperature, four checkpoints pooled

288 games per row; rates with the number of descents.

| Play | Past 432 | Median | At 400 or more | Cut | Wide returned | Wide, fastest | Narrow returned | Narrow, fastest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sampled (temperature 1) | 84 | 424 | 228 | 0 | .969 (14,383) | .930 | .908 (10,892) | .863 |
| Temperature .5 | 116 | 427.5 | 226 | 0 | .968 (14,823) | .925 | .920 (12,171) | .883 |
| Temperature .25 | 110 | 427 | 222 | 0 | .969 (14,748) | .925 | .915 (11,586) | .865 |
| Temperature .1 | 119 | 428 | 235 | 0 | .968 (14,994) | .925 | .929 (13,425) | .890 |
| Greedy | 157 | 441 | 247 | 0 | .974 (14,811) | .933 | .935 (16,249) | .903 |

The narrow-paddle rates carry a standard error of .002 to .003, so .5
and .25 are not separated from each other; .1 is above both and .006
below greedy play (standard error of the difference .003). The three
tempered wide-paddle rates pool to .968 of 44,565 descents, .006 below
greedy play's (standard error of the difference .002) and level with
sampled play's.

By run the picture is the same:

| Play | `L60`: past 432 of 144 | wide | narrow | `L50`: past 432 of 144 | wide | narrow |
|---|---:|---:|---:|---:|---:|---:|
| Sampled | 42 | .970 | .904 | 42 | .969 | .912 |
| Temperature .5 | 63 | .967 | .920 | 53 | .970 | .920 |
| Temperature .25 | 61 | .972 | .913 | 49 | .967 | .916 |
| Temperature .1 | 62 | .968 | .928 | 57 | .968 | .929 |
| Greedy | 89 | .977 | .937 | 68 | .972 | .934 |

## By checkpoint

Games past 432 of 72, with the median.

| Checkpoint | Sampled | .5 | .25 | .1 | Greedy |
|---|---:|---:|---:|---:|---:|
| `L60` 6.0M | 19 (422.5) | 29 (427) | 33 (428) | 34 (430.5) | 41 (448) |
| `L60` 6.34M | 23 (424) | 34 (431) | 28 (428) | 28 (427.5) | 48 (465.5) |
| `L50` 4.8M | 23 (427) | 22 (425.5) | 22 (423.5) | 29 (428) | 41 (448) |
| `L50` 5.2M | 19 (424) | 31 (428) | 27 (424.5) | 28 (428) | 27 (426.5) |

## Serve

No tempered game is cut at the action cap. The longest wait at the
serve is 10 actions at .25, 5 at .1 and 9 at .5; the median is 0 in
every checkpoint. Greedy play of these four checkpoints also serves at
once.

## Reading

- The declared reading for "1 or 3 fails, 2 passes": at .25 sampling
  still costs most of what it costs at 1. Of the gap between sampled
  and greedy play, .25 closes a quarter on the narrow paddle and a
  third in games past the wall.
- At .1 the narrow paddle is at .929, three quarters of the way to
  greedy play, and the games past the wall are at 119, half of the way.
  The two readings differ because half of all descents are on the wide
  paddle, and there no temperature returns more balls than sampled play
  does: of the balls that .1 still loses and greedy play does not,
  about half are on each paddle (.006 of some 15,000 wide and 13,400
  narrow descents). A game lasts 88 descents in sampled play, 99 at .1
  and 108 in greedy play.
- So the policy's own sampling costs balls on the narrow paddle, where
  lowering the temperature recovers them, and something that
  temperature does not touch costs about .006 on both paddles. The
  runner's temperature divides the logits before the softmax and keeps
  the 1% uniform mix; greedy play takes the top action and has no mix.
  As a check of size, not a measurement: one action in a hundred is
  uniform over 18 actions, twelve of which move the paddle in another
  way than the six of the intended kind, so about 2% of descents have
  an unintended move among the last three actions, and a third of those
  lost would be the .006.
- [Tempered play at .5 on `E22` and `F50`](2026-11-22-breakout-tempered-play.md)
  tested the wide paddle and found no gain, which agrees with this
  screen's wide-paddle rows. Its narrow-paddle rate rose by .005 on
  2,872 descents, inside one standard error; here .5 adds .012 on
  12,171.

## Built afterwards

To test the uniform mix directly, the extension was rebuilt on
December 7 (commit `1ceaa242`; the installed binary before it is kept
in `build/` under the root) with two options, both off unless set:
`--action-unimix U` replaces the uniform mix in a sampled frozen
restore, and `--acting-drop-update N --acting-temperature T
--acting-unimix U` makes a training agent draw its environment actions
at temperature T with mix U from learner update N on, with imagination
and the actor's loss unchanged; a restored agent keeps its learner
step, so frozen play of such a checkpoint follows the schedule. A
five-job smoke (`queue-59-smoke.json`, `make_smoke59.py`, 00:43 to
00:49 UTC December 7, no fault) passed every check:

- the unchanged recipe's 16,384-action smoke repeats the November 26
  reference record for record (3,210 records) and tensor for tensor
  (184 tensors);
- the same command with the acting schedule from update 512 equals it
  up to the first action drawn after update 512 (environment step
  8,560) and differs from there;
- `L50`'s stored sampled cell at 5.2M, run again with `--action-unimix
  0.01` (the agent's own value), repeats record for record;
- a frozen cell of the scheduled smoke's checkpoint equals the same
  cell with the schedule's temperature and mix given explicitly, so a
  restored agent acts on its schedule.

No experiment has used the options yet.

## Limits

- Evaluation only, on four checkpoints of two runs that share one
  encoder; both seeds' checkpoints are in development use.
- The reference cells and the tempered cells share cohort seeds and
  differ in their action draws.
- Three temperatures were read and only .25 carried tests; the .5 and
  .1 rows are observations.
- The attribution of the remaining gap to the uniform mix is an
  inference from what the temperature option leaves in place, with an
  estimate of its size. It is not measured here.
- A temperature applied at evaluation is not the protocol's sampled
  play, and nothing here is a gate reading. The gate is not met.
