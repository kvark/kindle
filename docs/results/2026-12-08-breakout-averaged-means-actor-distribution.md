# The averaged agents sampled at temperature one without the uniform mix are not at the gate's level: the mix and the temperature each take about half of the gap

Result of [the declaration](../experiments/2026-12-08-breakout-averaged-means-actor-distribution.md).
Root `/x/Temp/kindle-breakout-acting-20261207`, `queue-68.json` (18
cells, 20:47 to 21:17 UTC December 8, guards `guards-68`), readings in
`analysis/cells68.txt` and `analysis/*q68*`. No kernel fault.
Evaluation only; the assistant's design, the user was not asked.

One deviation from the declaration: it names the plain host guard, and
the cells ran under `run_gpu_queue_longboot.py`, because the plain
guard refuses every job on this boot since 19:58 UTC (the kernel
journal passed its 50,001-record bound with no fault; see
[`Q90`'s amendment](../experiments/2026-12-08-breakout-averaged-recipe-new-seed.md)).
The cells are as declared.

**Result.** The test **fails for all three averaged agents.** Sampled
from the actor at temperature one with no uniform mix they pass the
first wall in 69, 62 and 72 of 144 games with medians of 432, 431 and
432.5 (bars 84 and 437). The level the three agents show in own play
is reached only at the acting schedule's temperature or in greedy
play: of the 35 points of games between sampled play with the mix and
own play, the mix accounts for 16 and the temperature for 19.

## Declared test

| Averaged agent | Bar | Median | Past 432 of 144 | Cut below 864 | Verdict |
|---|---|---:|---:|---:|---|
| `T80`, seed 8017 | median 437 or more; 84 or more | 432 | 69 (47.9%) | 0 | not at the gate's level |
| `T50`, held-out seed 5011 | the same | 431 | 62 (43.1%) | 0 | not at the gate's level |
| `Q90`, seed 9029 | the same | 432.5 | 72 (50.0%) | 0 | not at the gate's level |

Each fails on both the median and the count, so the serve condition
does not decide anything; it is reported below.

## The four plays of the same weights

24 games per cell on the first six cohorts of each agent's reading,
`--life-loss-reset`. Games past 432 of 144 (median; mean; lives lost
per 1,000 actions):

| Averaged agent | Temperature 1 with the 1% mix | Temperature 1, no mix | Own play (temperature .1, no mix) | Greedy |
|---|---|---|---|---|
| `T80` | 53 (427; 478.7; 1.60) | 69 (432; 524.2; 1.42) | 100 (490; 601.0; 1.23) | 90 (468.5; 582.5; 1.17) |
| `T50` | 32 (420; 456.3; 1.74) | 62 (431; 491.4; 1.53) | 93 (466.5; 572.9; 1.25) | 87 (451; 527.4; 1.36) |
| `Q90` | 48 (428; 462.4; 1.62) | 72 (432.5; 521.8; 1.44) | 93 (481; 593.2; 1.25) | 100 (490; 572.2; 1.26) |
| pooled, of 432 | 133 (30.8%) | 203 (47.0%) | 286 (66.2%) | 277 (64.1%) |

| Part of the gap, points of games past 432 | `T80` | `T50` | `Q90` | Pooled |
|---|---:|---:|---:|---:|
| the mix (no mix against the mix, temperature 1) | 11.1 | 20.8 | 16.7 | 16.2 (standard error 3.3) |
| the temperature (own play against temperature 1, no mix) | 21.5 | 21.5 | 14.6 | 19.2 (standard error 3.3) |

One agent's parts have a standard error of 5.4 to 5.8 points.

Games past 432 of 24 (median) at temperature one without the mix, by
cohort:

| `T80` and `T50` cohort | `T80` | `T50` | `Q90` cohort | `Q90` |
|---|---|---|---|---|
| 4000271828 | 9 (429.5) | 15 (462.5) | 4000577215 | 14 (449) |
| 4000314159 | 14 (495) | 7 (426) | 4000693147 | 13 (440.5) |
| 4000161803 | 10 (431) | 12 (433.5) | 4000302585 | 12 (432.5) |
| 4000141421 | 15 (446) | 5 (428) | 4000434294 | 11 (427.5) |
| 4000173205 | 11 (431.5) | 11 (430.5) | 4000618033 | 12 (436.5) |
| 4000223607 | 10 (431) | 12 (432.5) | 4000915965 | 10 (426) |

## Balls returned

CPU replays of the cells. The two sampled plays are the same six
cohorts; own play is each agent's twelve-cohort reading.

| Averaged agent | Play | Wide | Wide, fastest | Narrow | Narrow, fastest | Reach 400 | Lives left on reaching 400 | A move among the last two actions, wide |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `T80` | temperature 1 with the mix | .974 (7,572) | .94 | .910 (5,842) | .88 | .82 | 2.75 | .65 |
| `T80` | temperature 1, no mix | .981 (7,494) | .96 | .925 (7,685) | .88 | .92 | 2.98 | .63 |
| `T80` | own play | .981 (15,706) | .95 | .938 (18,560) | .90 | .92 | 3.17 | .60 |
| `T50` | temperature 1 with the mix | .970 (7,447) | .94 | .909 (5,427) | .87 | .78 | 2.39 | .70 |
| `T50` | temperature 1, no mix | .978 (7,160) | .96 | .919 (6,933) | .88 | .90 | 2.84 | .70 |
| `T50` | own play | .983 (15,743) | .96 | .941 (19,854) | .91 | .93 | 3.07 | .67 |
| `Q90` | temperature 1 with the mix | .971 (7,328) | .94 | .916 (6,018) | .87 | .83 | 2.64 | .67 |
| `Q90` | temperature 1, no mix | .978 (7,453) | .96 | .925 (7,403) | .88 | .92 | 2.89 | .66 |
| `Q90` | own play | .981 (15,839) | .95 | .941 (19,324) | .91 | .95 | 3.02 | .60 |
| the gate's planner, 40 games | no mix | .985 | .959 | .938 | .908 | | | |
| the gate's planner, 40 games | with the 1% mix | .975 | .941 | .927 | .892 | | | |

No life of the 2,855 in the no-mix cells waits more than 20 actions at
the serve, so the serve condition would hold.

## Observations

- **The mix costs the agents what it costs the planner.** Taking it
  away returns .007, .008 and .007 more wide-paddle balls (standard
  error .002 to .003 each) and .015, .010 and .009 more narrow-paddle
  balls (standard error .005), and 16 points of games; the planner
  loses .010 and .011 and 20 points of games to it. The prediction for
  the wide paddle (.004 to .010) holds.
- **The temperature's part is the narrow paddle.** Without the mix the
  wide paddle at temperature one is within .000 to .005 of own play;
  the narrow paddle is .013, .022 and .016 below it, at .919 to .925
  where own play is at the planner's .938. Single checkpoints showed
  the same on
  [December 7](2026-12-07-breakout-play-without-uniform-mix.md) (narrow
  .912 at temperature one and .929 at .1, wide .975 to .977 at both).
- At temperature one without the mix the agents reach 400 about as
  often as in own play (.90 to .92 against .92 to .95) with fewer
  lives left (2.84 to 2.98 against 3.02 to 3.17), and then end at the
  wall's last points: medians of 431 to 432.5 against a first wall of
  432.
- The expectation was 70 to 80 games of 144 and a median of 430 to
  440; the agents are at 62 to 72 and 431 to 432.5.

## Reading

The fail is the one the declaration named: the actor's distribution at
temperature one is itself short of the gate's level, by the narrow
paddle, and the three averaged agents reach that level only when their
actions are drawn at the acting schedule's temperature or greedily.
Of the three plays that are not own play or greedy play, one (with the
mix) is below the gate's level for the gate's own planner too; the
other (temperature one, no mix) is the agents' own shortfall: 43% to
50% of games past the wall with medians 4.5 to 6 points under 437.

Nothing here changes what the gate reading of
[`Q90`](2026-12-08-breakout-averaged-recipe-new-seed.md) says. Which
play the gate asks for stays the user's to say.

## Limits

- Six cohorts per agent, one averaged agent per run, evaluation only.
- The cohorts are those of each agent's earlier cells, so the plays
  are compared on the same games' seeds, not on fresh ones; own play's
  return rates are over twelve cohorts, the sampled plays' over the
  first six.
- A part's standard error for one agent is 5 to 6 points of games; the
  split between the mix and the temperature is read on the pooled 432
  games.
