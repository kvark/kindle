# Does a lower action temperature close sampled play's gap to greedy play on the long runs? An evaluation-only screen at .5, .25 and .1

Declared 23:54 UTC December 6, before launch. The assistant's design;
the user was not asked. Evaluation only: no training, no checkpoint is
changed.

## Why

The distance to the gate is sampled play. On the two long runs' late
checkpoints greedy play returns the ball at the gate planner's rates
and sampled play of the same weights does not:

| Checkpoints | Sampled: wide / narrow returned | Greedy: wide / narrow | Sampled: games past 432 | Greedy: games past 432 |
|---|---|---|---|---|
| `L60` at 6.0M and 6.34M | .970 / .904 | .977 / .937 | 42 of 144 | 89 of 144 |
| `L50` at 4.8M and 5.2M | .969 / .912 | .972 / .934 | 42 of 144 | 68 of 144 |
| all four | narrow .908 (10,892) | narrow .936 (16,249) | 84 of 288 | 157 of 288 |

The same weights differ only in how the action is drawn, so sampling
costs these learners about three points of narrow-paddle return rate
and half of their games past the wall. Two earlier results said
temperature was not the lever: [tempered play at .5](../results/2026-11-22-breakout-tempered-play.md)
on `E22` and `F50` returned no more balls, and
[`N60`](../results/2026-11-24-breakout-actor-entropy-schedule.md),
trained with a tenth of the entropy coefficient, returned none more in
sampled play. Neither was at a temperature low enough to settle a near
tie (halving the temperature turns .6 against .4 into .69 against .31),
and neither was read on learners whose greedy play is this far ahead of
their sampled play. Post hoc on stored descent tables
(`analysis/sampled-vs-greedy-descents-*.txt` in the standardized root),
sampled play's paddle is about 5 px farther from the landing five
actions before contact than greedy play's on `L60` and `D60`.

The runner's evaluation temperature divides the actor's logits before
the softmax and keeps the 1% uniform mix, so at any temperature one
action in a hundred is still uniform. At the serve these learners'
greedy play serves at once on all four checkpoints.

The question: at which temperature, if any, does sampled play reach
greedy play's return rates on these checkpoints without stalling at the
serve?

## Run

Root `/x/Temp/kindle-breakout-temperature-20261206`,
`make_temperature_queue.py`, `queue-58.json`: 36 sampled cells, the
long runs' own sampled cell commands with `--action-temperature T`
added and the outputs under `cells/` in the new root: `L60` at 6.0M and
6,343,176 and `L50` at 4.8M and 5.2M (checkpoints in
`/x/Temp/kindle-breakout-transplant-20261126`), cohorts 4000313131,
4000777001 and 4000022003, T = .25, then .1, then .5, 24 games per
cell. Guards `guards-58`, the plain host guard. One to two minutes per
cell on the card unless games run long.

The references are the existing sampled and greedy cells of the same
checkpoints and cohorts.

## Tests, at temperature .25

1. **Balls.** Narrow-paddle return rate pooled over the four
   checkpoints of .922 or more (midway between sampled play's .908 and
   greedy play's .936; with about 11,000 descents the standard error is
   .003).
2. **Serve.** No game cut at the action cap, and in each checkpoint at
   most 1% of lives waiting more than 100 actions at the serve.
3. **Games.** At least 121 of the 288 games past the first wall
   (midway between sampled play's 84 and greedy play's 157).

| Outcome | Reading |
|---|---|
| All three pass | A lower acting temperature is a lever on these learners. Declared next, separately: a training run in which the agent acts at that temperature after the rate cut, so that its own training games are played that way (the option is evaluation-only today and needs a native change). |
| 1 or 3 fails, 2 passes | At .25 sampling still costs what it costs at 1. The .1 cells say whether any temperature short of greedy closes the gap. |
| 2 fails | The lever, if tests 1 and 3 show one, is blocked by the serve. |

The .5 and .1 cells are observations: return rates by paddle width,
games past the wall, cut games and serve waits at each temperature, and
where between sampled and greedy play each lies.

**These cells are not gate readings.** An evaluation-time temperature
is not the protocol's sampled play, and the gate is read on the
unchanged protocol.

## Predictions

Test 1 passes: five in ten. Test 2 passes: seven in ten. Test 3 passes:
four in ten. All three: three in ten. At .1 the narrow-paddle rate is
.925 or more: seven in ten.

## Limits

- Evaluation only, on four checkpoints of two runs that share one
  encoder; development use of both seeds' checkpoints.
- The references were run earlier; a cell rerun on this boot repeats
  game for game, so the comparison is on the same cohorts' game seeds
  but different action draws.
- A temperature applied only at evaluation says what the trained
  ranking can do; it does not say what training under that temperature
  would learn.
- Three temperatures are read; only .25 carries tests.
