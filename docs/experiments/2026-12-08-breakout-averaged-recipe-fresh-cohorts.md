# Does the recipe with averaged checkpoints reach the gate's level? The means of `T80` and held-out `T50` on fresh cohorts

Declared 06:05 UTC December 8, before launch. The assistant's design;
the user was not asked. Evaluation only; a new experiment, declared
separately as [`M80`](2026-12-08-breakout-averaged-late-checkpoints.md)'s
"better" band said.

## Why

`M80`, the plain mean of `T80`'s seven checkpoints from 5.6M to 6.8M,
passes the first wall in 195 of 288 games on the six cohorts of `T80`'s
gate reading (own play 90 of 144, median 465; greedy 105 of 144, median
483), where its four evaluated parents pass it in 119 to 152 of 288 on
the same cohorts (own-play medians 427.5 to 436.5). Every one of its
twelve cells is at 12 of 24 or more. It loses 1.20 lives per 1,000
actions against 1.43 to 1.46 and reaches 400 with 3.1 lives left
against 2.8. `T80`'s weights still random-walk after the rate cut (the
actor's relative distance between checkpoints grows from .043 at
200,000 actions to .088 at 800,000, the world model's from .13 to
.24), and the mean sits inside the walk.

That reading is on one mean of one run, on the cohorts `T80` itself was
read on, in a window past the recipe's length. Three questions follow:

1. Does `M80`'s level hold on cohorts it has not seen?
2. Does the same mean inside the recipe's length (4.0M to 5.2M) play at
   that level?
3. Does it on the held-out seed (`T50`, seed 5011), whose checkpoints
   are 400,000 actions apart?

## The rule, fixed here

The recipe's agent is the plain mean of the float tensors of every
checkpoint kept from 4.0M through 5.2M of a 5.2M-action recipe run
(`average_checkpoints.py`, unchanged; metadata from the 5.2M
checkpoint). `T80` kept seven such checkpoints, `T50` four. No other
window, weighting or selection is tried in this declaration.

## Runs

Root `/x/Temp/kindle-breakout-acting-20261207`, `make_mean_queue65.py`,
`queue-65.json`, 84 jobs, guards `guards-65`, the plain host guard,
runner copy `atari_vector_c.py`. The commands are the runs' own cells
with the restored checkpoint, the cohort seed and the output names
changed. Twelve cohort seeds not used before: 4000271828, 4000314159,
4000161803, 4000141421, 4000173205, 4000223607 (the first six) and
4000264575, 4000331662, 4000360555, 4000412310, 4000435889, 4000479583.
Own play and greedy in every cell pair. About 3.2 hours on the card.

| Arm | Agent | Cohorts | Games |
|---|---|---|---:|
| A | `M80` (`T80`, mean of 5.6M to 6.8M, seven checkpoints) | first six | 288 |
| B | `T80`, mean of 4.0M to 5.2M, seven checkpoints | all twelve | 576 |
| E | `T50`, mean of 4.0M to 5.2M, four checkpoints | all twelve | 576 |
| P8 | `T80` at 5.2M (a parent of B) | first six | 288 |
| P5 | `T50` at 5.2M (a parent of E) | first six | 288 |

## Test 1: does `M80`'s level hold off its cohorts?

Arm A, games past 432 of 288 (own and greedy pooled), with `M80`'s own
band edges: holds at 161 or more; not separated at 115 to 160; fails
below 115.

## Test 2: the reading against the gate

For B (fresh seed 8017) and for E (held-out seed 5011), each on its
twelve cohorts. A learner reads **at the gate's level** only if all
four hold:

1. Own play, 288 games: median 437 or more, and 161 or more games past
   432 (the share's 95% lower bound above one half).
2. Own play and greedy pooled, 576 games: median 437 or more, and 312
   or more games past 432.
3. Each half of the cohorts (the first six, the last six): 73 or more
   of its 144 own-play games past 432.
4. Sound: no game cut at the action cap below 864 points (a game that
   clears both walls can score no further and runs to the cap), and at
   most 1% of lives waiting more than 100 actions at the serve in each
   mode.

| Outcome | Reading |
|---|---|
| Both learners at the gate's level | The recipe with the averaging rule plays at the gate's level on a fresh and on the held-out seed, on cohorts neither was read on. Not a claim that the gate is met: seed 5011 has been used in the recipe's development and the averaging was found on `T80`. Declared next, separately: the whole procedure, fixed as it stands, on a seed never used, with this reading. |
| One learner | Not at the gate's level. The other learner's shortfall is reported; the cadence of the kept checkpoints (four against seven) and the window are the first things to separate, under their own declaration. |
| Neither | Not at the gate's level. If test 1 holds, the window is what differs from `M80`, and a later window is declared separately. |

## Observations, not tests

- P8 and P5 beside B and E on the first six cohorts: the paired
  difference in games past 432 of 288, with its standard error.
- A beside B on the first six cohorts (window 5.6M to 6.8M against
  4.0M to 5.2M).
- Medians, means, games at 864; return rates by paddle width; lives
  left on reaching 400; lives lost per 1,000 actions.

## Predictions

Test 1 holds: seventeen in twenty. B at the gate's level: one in two.
E at the gate's level: two in five. Both: three in ten.

## Limits

- Evaluation only, two learners, both on the same donor encoder (seed
  6007's). "Own play" is play under the acting schedule (temperature
  .1, no uniform mix); whether that is the play the gate asks for is
  the user's call.
- A mean is one set of weights; "several checkpoints of a run" in the
  earlier gate readings becomes one agent read on more games.
- The rule (window, plain mean) was written after seeing `M80` on
  another window of `T80`; `T50`'s mean has not been evaluated on any
  cohort.
