# In the earlier protocol's sampled play the averaged agents are not at the gate's level

Result of the screen declared in
[`Q90`'s declaration](../experiments/2026-12-08-breakout-averaged-recipe-new-seed.md)
(test 3 for the two existing means). Root
`/x/Temp/kindle-breakout-acting-20261207`, `queue-66s.json` (12 cells,
guards `guards-66s`, 08:59 to 09:15 UTC December 8, no fault), cells
`mean4052-t1u01-*` in the two runs' directories, readings in
`analysis/cells66s*.txt` and `analysis/*q66s*`. Evaluation only; the
assistant's design, the user was not asked.

The two recipe-length means that
[read at the gate's level in own play](2026-12-08-breakout-averaged-recipe-fresh-cohorts.md)
were played the way every reading before December 7 was taken: sampled
from the actor at temperature one with the recipe's 1% uniform action
mix (`--action-temperature 1 --action-unimix 0.01`), on the first six
cohorts of that reading, 144 games each.

**Result.** Test 3 fails for both: `T80`'s mean (seed 8017) has a
median of 427 with 53 of 144 games past the first wall, `T50`'s mean
(held-out seed 5011) a median of 420 with 32 of 144 (bars 437 and 84).
By the declaration the gate-level reading of these agents holds for own
play only (temperature .1, no mix), and that reservation stands until
the user says which play the gate asks for. **The gate is not met.**

## Declared test

| Mean | Bar | Sampled play, 144 games | Verdict |
|---|---|---|---|
| `T80`, 4.0M to 5.2M (seed 8017) | median 437 or more; 84 or more past 432 | median 427; 53 (36.8%) | not in sampled play |
| `T50`, 4.0M to 5.2M (seed 5011) | median 437 or more; 84 or more past 432 | median 420; 32 (22.2%) | not in sampled play |

## Play

The same weights on the same six cohorts, 24 games per cell.

| Mean | Play | Past 432 of 144 | Median | Mean | At 400 or more | At 864 | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|
| `T80` | sampled, temperature 1 with the mix | 53 | 427 | 478.7 | 118 | 0 | 1.60 |
| `T80` | own play, temperature .1 without it | 100 | 490 | 601.0 | 134 | 11 | 1.23 |
| `T50` | sampled, temperature 1 with the mix | 32 | 420 | 456.3 | 112 | 1 | 1.74 |
| `T50` | own play, temperature .1 without it | 93 | 466.5 | 572.9 | 135 | 9 | 1.25 |

Games past 432 of 24 (median) by cohort:

| Cohort | `T80` mean, sampled | `T80` mean, own play | `T50` mean, sampled | `T50` mean, own play |
|---|---|---|---|---|
| 4000271828 | 7 (424.5) | 16 (545) | 5 (416) | 16 (487) |
| 4000314159 | 9 (423.5) | 21 (640.5) | 5 (412.5) | 16 (466) |
| 4000161803 | 13 (440) | 14 (448) | 6 (416) | 14 (450.5) |
| 4000141421 | 6 (422) | 15 (471.5) | 5 (419.5) | 15 (440) |
| 4000173205 | 11 (431) | 19 (516) | 8 (428) | 15 (477.5) |
| 4000223607 | 7 (427.5) | 15 (489.5) | 3 (424) | 17 (621.5) |

The two ways of drawing the action are 33 and 42 points of games apart
(standard errors 5.6 and 5.3) and about 120 points of mean return. No
game is cut and no life waits more than 10 actions at the serve; one
game of `T80`'s mean ends under 100 points (63).

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest | Reach 400 | Lives left on reaching 400 |
|---|---:|---:|---:|---:|---:|---:|
| `T80` mean, sampled | .974 (7,572) | .94 | .910 (5,842) | .88 | .82 | 2.75 |
| `T50` mean, sampled | .970 (7,447) | .94 | .909 (5,427) | .87 | .78 | 2.39 |
| `T80` mean, own play (twelve cohorts) | .981 | .95 | .938 | .90 | .92 | 3.17 |
| `T50` mean, own play (twelve cohorts) | .983 | .96 | .941 | .91 | .93 | 3.07 |
| single checkpoints of `L60` and `L50`, sampled ([December 7](2026-12-07-breakout-play-without-uniform-mix.md)) | .969 | .930 | .908 | .863 | | |
| the gate's planner | .980 | .951 | .937 | .904 | | |

## Observations

- **In sampled play the means are where single checkpoints were.**
  `L50`, the same command as `T50` without the acting schedule, passed
  the wall in 61 of 216 sampled games over its three late checkpoints
  (28%, median 424), and the four late checkpoints of `L60` and `L50`
  in 84 of 288 (29%); the means are at 22% and 37%, returning .970 to
  .974 wide and .909 to .910 narrow against .969 and .908. Other
  cohorts and other runs, so this is not a paired comparison: the
  means' own parents have not been played this way.
- The gain of averaging read so far (13 to 20 points of games, .004 to
  .006 on the wide paddle and .010 to .013 on the narrow one) is a
  reading of own play and of greedy play.
- From the [December 7 screen](2026-12-07-breakout-play-without-uniform-mix.md)
  on single checkpoints, the mix alone was worth 32 games of 288 and
  the temperature another 26; how the means' 33 and 42 points divide
  between the two has not been measured.

## Reading

The recipe's agents play at the gate's level when they draw their
actions the way they do while they learn after the rate cut, and in
greedy play; they do not when one action in a hundred is uniform and
the rest are drawn from the actor at temperature one. Under that play
the averaged agents sit at medians of 420 to 427, where the recipe's
single checkpoints sat.

Which play the gate asks for is the user's to say. Until then the
record is: own play and greedy play at the gate's level on a fresh and
on the held-out seed, sampled play in the earlier sense not.
[`Q90`](../experiments/2026-12-08-breakout-averaged-recipe-new-seed.md)
reads all three on a seed never used.

## Limits

- Six cohorts per mean, 144 games; one mean per run.
- The comparison with single checkpoints is across runs and cohorts.
- Temperature one without the mix was not run on the means.
