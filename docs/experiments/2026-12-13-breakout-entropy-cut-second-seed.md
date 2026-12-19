# Does `E15`'s sampled-play reading repeat on a second seed? `E17`: the same command on never-used seed 17011

Declared 08:18 UTC December 13, before launch. The assistant's design,
named in advance by `E15`'s declaration; the user was not asked about
this run.

## Why

[`E15`](2026-12-12-breakout-entropy-cut-sampled-gate.md), the recipe
with the actor's entropy coefficient cut to a hundredth from 2.4M on
never-used seed 15013, passed its deciding test. Its mean of seven
checkpoints, read in the gate's play (sampled at temperature one
without a mix) on twelve never-used cohorts, passed the wall in 183 of
288 games (bar 161) with a median of 460.5 (bar 437), 87 and 96 in the
two halves (bar 73 each), no game cut and no life waiting more than
100 actions at the serve. Test 1 held (516.8 per training game over
4.4M to 5.2M, bar 477).

`E15`'s declaration set what follows a pass: the gate is not recorded
as met on one seed; the same command on a second never-used seed is
declared next, and the gate is recorded as met only if that reading
passes too. A single mean's count spreads by about 17 games beyond its
binomial error, and seed 13007 read about 6 points of games under the
other seeds with the same recipe, so 22 games over the bar on one seed
is not enough.

## Run

`E17`: `E15`'s training command (`queue-82.json`) with `--seed 17011`
(never used), asserted equal token for token up to the seed and the
paths. One run of 5.2M actions on `D60`'s frozen encoder with a
checkpoint every 200,000; learning rates cut to a quarter, the acting
schedule (temperature .1, no mix) and the actor's entropy coefficient
cut to a hundredth from update 150,000. Root
`/x/Temp/kindle-breakout-acting-20261207`, `make_entropy_queue84.py`,
`queue-84.json`, guards `guards-84`, the plain host guard. About 10
hours, 6.84 GiB. No smoke: the command is `E15`'s up to the seed, and
`E15`'s smoke and run passed on this boot.

The agent is the plain mean of the seven checkpoints from 4.0M through
5.2M. Cells are built after training (`make_sampled_cells83.py` with
the run and cohorts changed, under a new name): 24 games per cell with
`--life-loss-reset`, on twelve cohorts never used (4000039143,
4000206184, 4000297363, 4000333990, 4000482672, 4000512894,
4000522950, 4000547047, 4000767065, 4000812545, 4000873580,
4000958463; drawn by `scratch-scripts/draw84.py` with a fixed
generator, each at least 1,000 from every cohort in any queue file
under `/x/Temp/kindle-*/` or any document): the mean in sampled play
(`--action-temperature 1 --action-unimix 0`), in own play and greedily
on all twelve, and the 5.2M checkpoint in sampled play on the first
six. 42 cells, about 70 minutes. Serve waits from the replays
(`replay83.sh`'s scripts under a new name).

## Stop rules

As `E15`'s, read from the stored training games with the light tail
reader: the return per training game over 0.8M to 1.2M below 150, or
a complete 400,000-action stretch from 2.8M on below 380.

## Test 1: does learning hold?

Return per training game over 4.4M to 5.2M: holds at 477 or more
(`E15` 516.8, `Q90` 507.3, `N90` 498.3).

## Test 2: the gate-level reading in sampled play, the test that decides

The mean's 288 sampled games on the twelve never-used cohorts. It
passes if all hold:

| Condition | Bar |
|---|---|
| Median score | 437 or more |
| Games past 432 | 161 or more of 288 |
| Each half of the cohorts (first six, last six) | 73 or more of 144 |
| Sound | no game cut below 864; at most 1% of lives waiting more than 100 actions at the serve |

- **Passes:** the gate is recorded as met: two seeds of one command,
  each read at the gate's level in the gate's play on twelve
  never-used cohorts, with a test set before each run.
- **Fails:** the gate stays not met. `E15`'s pass stays one reading of
  one seed, and the next step is chosen from what separates the two.

## Observations, not tests

- Own play and greedy play of the mean; sampled play against own play.
- The mean against its 5.2M parent in sampled play on the first six
  cohorts (`E15` 87 against 66 of 144).
- Policy entropy in imagination, latent loss, dynamics KL and return
  scale by stretch, beside `E15`'s.
- Balls returned by paddle width and speed and serve waits from the
  replays of the sampled cells.

## Predictions

A stop rule triggers: one in twenty. Test 1 holds: eight in ten.
Test 2 passes: one in two. `E17`'s sampled count within 30 games of
`E15`'s 183: seven in ten.

## Limits

- Two seeds of one command. Broad reliability across seeds is not
  established by two readings.
- The recipe differs from DreamerV3's training in disclosed ways: the
  frozen encoder transplanted from development seed 6007's `D60`, the
  learning-rate cut, the acting schedule, the entropy cut and the
  checkpoint average. The play read is upstream's sampled play.
- The factor of .01 was set before `E15`, not tuned on it.
