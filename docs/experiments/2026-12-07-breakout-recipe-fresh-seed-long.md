# Does the recipe with the acting schedule reach the gate's level on a fresh seed at 6.8M actions? `T80`

Declared 13:05 UTC December 7, before launch. The assistant's design;
the user was not asked. A new experiment, not a consequence of
[`T50`](../results/2026-12-07-breakout-acting-schedule.md)'s
declaration, whose reading was below the gate's level.

## Why

- Every reading against the gate so far is on a seed in development use
  (22003, 5011, 6007) and on cohorts reused since November. No run of
  the recipe as it now stands has been made on a seed chosen after the
  recipe was fixed.
- `T50` showed that the acting schedule (from the rate cut on the agent
  acts without the 1% uniform mix at temperature .1) costs the learner
  nothing and brings the agent's own play near its greedy play: on seed
  5011 at 4.4M to 5.2M own play passes the first wall in 92 of 216
  games and greedy play in 106, with a pooled median of 431.
- Length after the rate cut is a lever on both seeds tried (24 per
  training game from 3.6M to 5.2M), and
  [`L60`](../results/2026-12-05-breakout-budget-seed6007.md), seed 6007
  on the same encoder without the schedule, had its best stretch last.
  Its 6.0M and 6.34M checkpoints pass the wall in 89 of 144 greedy
  games and, evaluated without the mix at temperature .1, in 76 of 144
  with a median of 445.5: at that length, play of the kind the schedule
  gives was at the gate's level on a development seed.
- `T50`'s last 400,000 training actions were the highest stretch of any
  run (549.4 per game, 70 of 105 games past the wall) and its frozen
  5.2M checkpoint does not show it. Whether training games under the
  schedule hold such a level, and whether frozen checkpoints follow, is
  not known.

The question: on a fresh seed, at the length `L60` was meant to reach,
is the recipe's own play at the gate's level, and if not, how far is
it?

## Run

`T80`: `T50`'s training command with `--seed 8017 --steps 6800000
--checkpoint-every 200000` and nothing else changed: `D60`'s 3.6M
encoder transplanted and frozen from the first update, byte replay,
learning rates cut to a quarter from update 150,000, and from the same
update environment actions drawn at temperature .1 without the uniform
mix. Seed 8017 has not been used in this project. Root
`/x/Temp/kindle-breakout-acting-20261207`, `make_heldout_queue63.py`,
`queue-63.json`, 57 jobs, guards `guards-63`, the plain host guard,
runner copy `atari_vector_c.py`: training (about 13.5 hours, time
limit 86,400 s), then

- cells at 6.8M, 6.4M, 6.0M, 5.6M and 5.2M on the three standard
  cohorts (4000313131, 4000777001, 4000022003), own play and greedy;
- cells at 6.8M, 6.4M, 6.0M and 5.6M on three cohorts not used before
  (4000818181, 4000929293, 4000131415), own play and greedy;
- a dump and a reset probe at 6.8M.

A checkpoint is written every 200,000 actions instead of 400,000
(cadence does not change training), so that cells between the declared
checkpoints can be run afterwards if training games and frozen play
differ again. The cells take no evaluation option: a restored agent
acts on its schedule, and the runner's sampled mode is its own play.

Not a twin of anything.

## Stop rules

- If the return per training game over 0.8M to 1.2M is below 250 (seeds
  5011 and 6007 on this encoder: 340.5 and 336.4), the queue is stopped
  at the 1.2M checkpoint and the run is reported as the recipe's start
  not repeating on this seed.
- If the return per training game over a 400,000-action stretch from
  2.8M on is below 380 (`T50`'s lowest is 449.7), the queue is stopped
  at the next checkpoint and reported.

## Test 1: does the recipe's level repeat on a fresh seed?

Return per training game over 4.4M to 5.2M against `T50`'s 521.0 (222
games, standard error 11.5; the difference of two such runs has a
standard error near 16).

| Band | Return per game, 4.4M to 5.2M | Reading |
|---|---|---|
| Higher | above 553 | The fresh seed is above seed 5011 on this recipe. |
| Repeats | 489 to 553 | The recipe's level under the schedule repeats on a fresh seed. |
| Lower | below 489 | The level depends on the seed more than the two earlier seeds showed. |

## Test 2: does length pay under the schedule?

Return per training game over 6.0M to 6.8M less the same run's return
over 4.4M to 5.2M (standard error near 16).

| Band | Difference | Reading |
|---|---|---|
| Rising | 32 or more | Under the schedule the agent's own play keeps improving past 5.2M. |
| Flat | between -32 and 32 | No further gain shown from length. |
| Falling | -32 or less | Own play gets worse with length; 5.2M stays the recipe's length. |

## The gate reading

Cells at 5.6M, 6.0M, 6.4M and 6.8M on both cohort sets: 576 games of
own play and 576 of greedy play. The recipe is at the gate's level if
all of these hold:

1. own play passes the first wall (a return above 432) in 311 of its
   576 games or more (54%, so that one half is outside the one-sided
   95% bound of the share);
2. own play passes it in more than half of the 288 games on each
   cohort set, and in more than half of the 144 games at three or more
   of the four checkpoints;
3. own play and greedy play pooled (1,152 games) pass it in more than
   half the games, which puts the pooled median above 432;
4. no game is cut at the action cap in any cell, and at each
   checkpoint at most 1% of lives wait more than 100 actions at the
   serve.

Anything else is not at the gate's level, and by the rule of December 5
the gate is not met.

If all four hold, the report says that the recipe reaches the gate's
level in its own play on a held-out seed and names what that play is:
the agent's own actions under the acting schedule (temperature .1, no
uniform mix), not the earlier protocol's sampled play, by an agent on a
fresh seed whose encoder was grown on development seed 6007. A second
fresh seed would be declared as confirmation; whether own play under
the schedule is the play the gate asks for is the user's call.

## Observations, not tests

- Return per training game by 400,000-action stretch beside `T50`'s,
  with lives per 1,000 actions; the stretch from 2.0M to 2.4M against
  the earlier seeds' 368 to 370.
- At each of the five checkpoints with cells, the training games of the
  200,000 actions before it against that checkpoint's own-play cells
  (share past the wall, mean, lives per 1,000 actions): whether online
  play and frozen play differ as they did at the end of `T50`.
- Return rates by paddle width in both modes; games past the wall by
  checkpoint and cohort set; the cells at 5.2M against `T50`'s and
  `L50`'s.
- Latent loss, dynamics KL, policy entropy and the critic's value
  against the real per-life return; the dump and probe at 6.8M.

## Predictions

First stop rule triggers: one in twenty; second: one in twenty. Test 1:
repeats six in ten, lower three in ten, higher one in ten. Test 2:
rising two in ten, flat seven in ten, falling one in ten. At the gate's
level: one in ten.

## Limits

- One run on one seed.
- The recipe's choices (encoder, freeze, rate cut, length, the acting
  schedule and its temperature) were made on seeds 22003, 5011 and 6007
  and on the three standard cohorts; the encoder itself comes from seed
  6007's run. The seed of the agent and the three new cohorts are what
  is held out.
- Own play under the schedule is not the earlier protocol's sampled
  play (temperature 1 with the mix) and is reported under its own
  name.
- `T50`'s 521.0, the reference of test 1, includes its unexplained last
  stretch (495.5 and 549.4 over its two halves).
- Training returns under the schedule measure the agent's own play and
  are not comparable with runs before `T50`.
