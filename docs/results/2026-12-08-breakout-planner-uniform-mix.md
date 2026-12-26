# What the 1% uniform action mix costs the gate's own planner

Post hoc, CPU only, December 8; the assistant's reading, not a declared
test. Scripts `scratch-scripts/narrow_oracle2_mix.py` and
`oracle_mix.sh` in `/x/Temp/kindle-breakout-acting-20261207`, games in
`analysis/oracle-mix/`, summary `analysis/oracle-mix-summary.txt`.

[In the earlier protocol's sampled play](2026-12-08-breakout-averaged-means-sampled-play.md)
the averaged agents are not at the gate's level. That play replaces one
action in a hundred by a uniform draw from the 18 actions. The gate was
set from a perfect-knowledge planner (`narrow_oracle2.py`, November 17:
it reads the emulator's state, searches plans in a cloned emulator under
sampled sticky draws and replans every action) that takes no such
actions. The question here: what does the same mix do to that planner?

The variant differs from the planner in one line: with probability .01
the action it sends is replaced by a uniform draw from the 18 actions.
With the mix off it repeats the planner's saved games on its first seed
decision for decision (two games, every descent record equal).

**Result.** With the mix the gate's planner has a median of 426 and
passes the first wall in 19 of 40 games; without it 27 of 40 with a
median of 504. **By the gate's wording (a median near 437 with most
games past 432) the planner the gate was set from is not at the gate's
level when one action in a hundred is uniform.**

| Planner, sticky .25, 18 actions | Games | Past 432 | Median | Mean (se) | Wide returned | Wide, fastest | Narrow returned | Narrow, fastest | Lives lost per 1,000 actions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no mix: the gate's 20 games | 20 | 11 | 437 | 553.5 | .980 (1,516) | .951 | .937 (1,100) | .904 | |
| no mix: 20 games on new seeds | 20 | 16 | 780.5 | 662.9 | .990 (1,643) | .968 | .939 (1,373) | .911 | |
| **no mix: all 40** | 40 | 27 (67.5%) | 504 | 608.2 (30.9) | .985 (3,159) | .959 | .938 (2,473) | .908 | 1.20 |
| 1% mix: the gate's seeds | 20 | 6 | 417.5 | 444.8 | .971 (1,391) | .923 | .903 (619) | .860 | |
| 1% mix: the new seeds | 20 | 13 | 454 | 525.4 | .979 (1,410) | .957 | .940 (1,174) | .908 | |
| **1% mix: all 40** | 40 | 19 (47.5%) | 426 | 485.1 (24.6) | .975 (2,801) | .941 | .927 (1,793) | .892 | 1.46 |

The mix costs the planner .010 of the wide paddle's balls (standard
error .004), .011 of the narrow paddle's (.008), 20 points of games
past the wall (10.8) and 123 points of mean return (39.5); 1,366 of its
136,954 actions were uniform draws.

## Beside the agents

| Play | Past 432 | Median | Mean | Wide | Narrow | Lives lost per 1,000 actions |
|---|---:|---:|---:|---:|---:|---:|
| planner, no mix (40 games) | 67.5% | 504 | 608.2 | .985 | .938 | 1.20 |
| `T80`'s mean, own play (288 games) | 64.6% | 477.5 | 582.9 | .981 | .938 | 1.25 |
| `T50`'s mean, own play (288 games) | 62.2% | 461.5 | 570.7 | .983 | .941 | 1.23 |
| planner, 1% mix (40 games) | 47.5% | 426 | 485.1 | .975 | .927 | 1.46 |
| `T80`'s mean, sampled with the mix (144 games) | 36.8% | 427 | 478.7 | .974 | .910 | 1.60 |
| `T50`'s mean, sampled with the mix (144 games) | 22.2% | 420 | 456.3 | .970 | .909 | 1.74 |

- **Without the mix the averaged agents' own play is at the planner's
  rates** (.981 to .983 and .938 to .941 against .985 and .938) and
  within one standard error of its share of games past the wall (7.4
  points for the planner's 40 games).
- **With the mix the agents' sampled play is at the planner's rate on
  the wide paddle** (.970 to .974 against .975) **and .017 below it on
  the narrow one**, where the agents also play at temperature one; the
  planner with the mix has no temperature.
- **The gate's 437 was the median of 20 games, 11 of them past the
  wall.** On 20 more games the same planner passes the wall in 16 and
  has a median of 780.5; over the 40 the median is 504. The planner's
  scores fall in two groups (nineteen of the 40 games end between 403
  and 474 and nineteen at 684 or more), so the median of 20 games
  moves by hundreds of points with a few games.

## Reading

The 1% uniform mix is not a play in which the gate's level is on offer
to anyone: a planner that knows the emulator's state passes the wall in
19 games of 40 with it where it passes in 27 without. The distance between the agents' sampled
play and their own play has two parts, and the planner shows the first
(the mix, about .010 on each paddle) is not the agent's shortfall; the
second (the actor's width at temperature one on the narrow paddle,
about .017) is.

This is information for the user's choice of the play the gate asks
for, not a ruling: the gate stays not met.

## Limits

- 40 games per arm; the two seed sets differ by 5 and 7 games of 20
  within an arm.
- The planner is a weak search (a stronger one scored a median of 566
  on November 19); it bounds the control ceiling from below.
- The planner's return rates come from its own descent records, the
  agents' from replays of their logs; both use the same definitions.
- The mix replaces the action the planner sends, also at the serve; the
  planner replans from wherever the uniform action left it.
