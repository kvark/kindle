# Does an agent that acts without the uniform mix at temperature .1 after the rate cut keep learning, and is its own play then what greedy play was? `T50`

Declared 01:46 UTC December 7, before launch. The assistant's design;
the user was not asked. It follows from
[the screen without the uniform mix](2026-12-07-breakout-play-without-uniform-mix.md),
whose tests 1 and 2 pass and whose rule gives the temperature; that
screen's report is written after this launch from the numbers below.

## Why

On the long runs' late checkpoints (`L60` at 6.0M and 6.34M, `L50` at
4.8M and 5.2M; 288 games per row) how a frozen agent's actions are
drawn decides how it plays:

| Play | Games past 432 | Median | Wide returned | Narrow returned |
|---|---:|---:|---:|---:|
| Sampled: temperature 1, 1% uniform mix (the recipe) | 84 | 424 | .969 | .908 |
| Temperature .25 with the mix | 110 | 427 | .969 | .915 |
| Temperature .1 with the mix | 119 | 428 | .968 | .929 |
| No mix, temperature 1 | 116 | 428 | .975 | .912 |
| No mix, temperature .25 | 135 | 431 | .977 | .930 |
| No mix, temperature .1 | 142 | 431 | .975 | .929 |
| Greedy | 157 | 441 | .974 | .935 |

The uniform mix is the wide paddle's whole gap to greedy play, the
temperature most of the narrow paddle's. No setting cuts a game or
waits more than ten actions at the serve. By the screen's rule (the
highest of 1, .25 and .1 whose cells pass the wall in 138 games or
more without a serve stall) the temperature is .1.

Changing how a frozen agent is evaluated does not change the learner.
The acting schedule built on December 7 does: from a learner update on,
the agent itself draws its environment actions that way, its training
games and its replay are what it plays, and frozen play of its
checkpoints follows without an evaluation option. Two things are
unknown and are what this run tests:

- whether learning holds. The replay (100,000 frames) soon contains
  only near-greedy actions, while imagination still samples the actor
  at temperature 1 with the mix; the world model may lose accuracy on
  actions the agent no longer takes;
- whether the learner gains. Near-greedy games last longer, so more of
  the training data comes from the narrow paddle and the second wall,
  where the lives are lost.

## Run

`T50`: [`L50`](../results/2026-12-05-breakout-budget-after-cut.md)'s
training command (held-out seed 5011 on `D60`'s frozen encoder, byte
replay, learning rates cut to a quarter from update 150,000, 5.2M
actions) with `--acting-drop-update 150000 --acting-temperature 0.1
--acting-unimix 0`. Root `/x/Temp/kindle-breakout-acting-20261207`,
`make_acting_queue.py 0.1`, `queue-61.json`, 27 jobs: training (about
11 hours at this boot's pace, time limit 86,400 s), then cells at
5.2M, 4.8M, 4.4M and 3.6M on three cohorts in two modes, a dump and a
reset probe at 5.2M. Guards `guards-61`, the plain host guard, runner
copy `atari_vector_c.py`.

The cells take no evaluation option. A cell in the runner's sampled
mode restores a checkpoint whose learner step is past the schedule's
update, so it plays the agent's **own play**: temperature .1, no mix.
The greedy cells are greedy play as before.

Checks, not tests: the run is a twin of `L50` through update 150,000
(training games identical up to 2.4M actions, the 2.4M checkpoint
identical tensor for tensor) and differs after it.

## Stop rule

If the return per training game over a 400,000-action stretch from
2.8M on is below 380 (`L50`'s lowest such stretch is 416.0, standard
errors 8 to 14), the queue is stopped at the next checkpoint and the
run is reported as harmed by the schedule.

## Test 1: does learning hold?

Return per training game over 4.4M to 5.2M. `L50`: 445.5 (275 games,
standard error 8.8). On `L50`'s 4.8M and 5.2M checkpoints the screen's
cells without the mix at .1 average 491.8 per game against 455.2 for
the sampled cells, 36.6 more, so a learner the schedule leaves
unchanged would train at about 482.

| Band | Return per game, 4.4M to 5.2M | Reading |
|---|---|---|
| Holds | 464 or more (midway) | Learning holds under the agent's own near-greedy play. |
| Partly | 446 to 464 | Above `L50`, below what the frozen checkpoints promised: the schedule costs the learner something. |
| Harm | below 446 | The schedule harms learning and is not adopted. |

## Test 2: is the learner itself different?

Greedy play is the same mode on both runs. Greedy cells at 4.4M, 4.8M
and 5.2M, games past 432 of 216, against `L50`'s 103 (the difference of
two such counts has a standard error near 10).

| Band | Games past 432 of 216 | Reading |
|---|---|---|
| Better | 124 or more | Training on its own near-greedy games makes a better learner. |
| Not separated | 82 to 123 | The learner is as good as `L50`. |
| Worse | below 82 | The schedule made a worse learner, whatever its own play scores. |

## Test 3: own play of the frozen checkpoints

Own-play cells at 4.4M, 4.8M and 5.2M: at least 82 of 216 games past
432 (midway between `L50`'s 61 in sampled play and 103 in greedy play;
the screen's cells on `L50`'s two checkpoints give 66 of 144, which
would be 99 of 216), no game cut at the action cap, and at each
checkpoint at most 1% of lives waiting more than 100 actions at the
serve.

## The gate

Reported as a development reading only: over the three late
checkpoints, the pooled median of own play and greedy play against
437, and the share of games past 432 in own play alone and pooled
against one half. Seed 5011 has been in development use since November
17 and the temperature was chosen on its checkpoints, so by the rule
of December 5 this run cannot meet the gate; a reading at that level
would lead to the same recipe on a fresh seed, declared separately.
Own play here is not the earlier protocol's sampled play (temperature
1 with the mix) and is reported under its own name.

## Observations, not tests

- Return per training game by 400,000-action stretch against `L50`'s,
  lives lost per 1,000 actions and points per action.
- Latent loss, dynamics KL, policy entropy and the critic's value
  against the real per-life return after the schedule begins, against
  `L50`'s.
- Return rates by paddle width in both modes; the cells at 3.6M
  against `X50`'s; the dump and probe readings at 5.2M.

## Predictions

Stop rule triggers: one in ten. Test 1: holds five in ten, partly
three in ten, harm two in ten. Test 2: better one in ten, not
separated seven in ten, worse two in ten. Test 3 passes: six in ten.
Own play past 432 in more than half of the 216 games: one in ten.

## Limits

- One run on one seed, in development use.
- The schedule's temperature was chosen on frozen checkpoints of this
  seed and of seed 6007.
- The training return under the schedule measures the agent's own
  play. It is not comparable with earlier runs' training returns as a
  measure of the learner; test 2 is the like-for-like comparison.
- Two things change at the schedule's update, the temperature and the
  mix. The run does not separate them.
- Imagination keeps the actor's distribution at temperature 1 with the
  mix; an actor trained to be sharp in imagination is a different
  change and is not tested.
