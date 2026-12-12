# Can the recipe's actor play at the gate's level when sampled? `E15`: the entropy coefficient cut to a hundredth from 2.4M on a never-used seed

Declared 20:50 UTC December 12, before launch. The assistant's design;
the user was not asked about this run.

## Why

On December 12 the user ruled that the gate counts DreamerV3's
standard sampled play: actions sampled from the actor at temperature
one, without a uniform mix (upstream main's discrete policy is a plain
categorical; its 1% mix reaches only the world model's latents).
Under that play no agent is at the gate's level. The recipe's averaged
agents pass the first wall in 39% to 50% of games (medians 428 to
432.5), while the same weights pass it in 62% to 65% when the actor's
distribution is sharpened to temperature .1 (own play). Over 18
actions, the actor keeps 2.3 to 2.4 nats of entropy under DreamerV3's
coefficient of 3e-4.

The closest reading is
[`N90`](../results/2026-12-10-breakout-recipe-entropy-cut.md): `Q90`'s
twin with the actor's entropy coefficient cut to a tenth from update
150,000 (2.4M). Its mean passed the wall in 145 of 288 sampled games
(median 434; bars 161 and 437) against `Q90`'s 131, returning the
narrow paddle's balls as in its own play (.936). Its policy entropy in
imagination fell to 1.0 to 1.4 nats. Its own play fell from 187 to
150, which the
[checkpoint-count control](../results/2026-12-12-breakout-mean-checkpoint-count-control.md)
now puts partly within one mean's spread, and which the ruling makes
no longer the gate's play. `N90` was closed as a way to the gate at
temperature one by its own declaration; this declaration reopens the
lever for two reasons. The ruling changes what is read, and a cut to a
tenth left the actor at about half its entropy.

From 2.4M the recipe already acts at temperature .1 in the
environment, so its training data comes from near-greedy play. A
smaller entropy coefficient changes the actor that is trained in
imagination and read when sampled, not how the agent explores the
game.

## Run

`E15`: `Q90`'s training command (`queue-66.json`) with `--seed 15013`
(never used) and `--actor-entropy-drop-update 150000
--actor-entropy-drop-factor 0.01`; asserted equal token for token to
`N90`'s command with the seed, the factor and the paths mapped. One
run of 5.2M actions on `D60`'s frozen encoder with a checkpoint every
200,000; learning rates cut to a quarter, the acting schedule
(temperature .1, no mix) and the entropy cut from update 150,000.
Root `/x/Temp/kindle-breakout-acting-20261207`,
`make_entropy_queue82.py`, `queue-82.json`, guards `guards-82`, the
plain host guard. About 10.2 hours, 6.84 GiB. The actor's loss keeps
the recipe's `--actor-unimix .01` in imagination; the evaluation draws
actions without a mix.

Before it, `queue-82-smoke.json` (guards `guards-82-smoke`): the same
command cut to 32,768 actions with all three schedules moved to update
1,000. It must end at its budget with finite losses, a memory peak
under 8 GiB and the cut entropy coefficient in its configuration. If it
fails, the run is not launched and the failure is reported.

The agent is the recipe's: the plain mean of the seven checkpoints
from 4.0M through 5.2M (`scratch-scripts/average_checkpoints.py`).
Cells are built after training: 24 games per cell with
`--life-loss-reset`, on twelve cohorts never used (4000204190,
4000265030, 4000383233, 4000398453, 4000418972, 4000610792,
4000667740, 4000746857, 4000769667, 4000777894, 4000779832,
4000822117; drawn with a fixed generator and checked against every
queue file and document): the mean in sampled play (`--action-temperature 1
--action-unimix 0`), in own play and greedily on all twelve, and the
5.2M checkpoint in sampled play on the first six. 42 cells, about 90
minutes.

## Stop rules

Read from the stored training games with the light tail reader.

1. The return per training game over 0.8M to 1.2M is below 150 (the
   recipe on `D60`'s encoder: 326.9 to 357.4).
2. A complete 400,000-action stretch from 2.8M on is below 380 (`N90`
   463.5 or more, `Q90` 467.3 or more).

## Test 1: does learning hold?

Return per training game over 4.4M to 5.2M, from the agent's own play
in training: holds at 477 or more (`Q90` 507.3, `N90` 498.3, `T80`
513.5, `T50` 521.0).

## Test 2: the gate-level reading in sampled play, the test that decides

The mean's 288 sampled games on the twelve never-used cohorts. It
passes if all hold:

| Condition | Bar |
|---|---|
| Median score | 437 or more |
| Games past 432 | 161 or more of 288 |
| Each half of the cohorts (first six, last six) | 73 or more of 144 |
| Sound | no game cut below 864; at most 1% of lives waiting more than 100 actions at the serve |

- **Passes:** the first gate-level reading in the gate's play. The
  gate is still not recorded as met on one seed: the same command on a
  second never-used seed is declared next, and the gate is recorded as
  met only if that reading passes too.
- **Fails:** the gate stays not met. If sampled play reads within 12
  games of own play, the entropy is no longer what separates them and
  the learner's level is what limits sampled play. If not, a cut to a
  hundredth does not sharpen the actor enough either.

## Observations, not tests

- Own play and greedy play of the mean on the same cohorts; sampled
  play against own play (the gap the cut is meant to close; `N90` 145
  against 150, `Q90` 131 against 187).
- The mean against its 5.2M parent in sampled play on the first six
  cohorts.
- The policy entropy in imagination, the latent loss, the dynamics KL
  and the return scale by stretch, beside `N90`'s and `Q90`'s.
- Balls returned by paddle width and speed, the pace over 410 to 432
  points and serve waits, from replays of the sampled cells.

## Predictions

Smoke fails: one in twenty. A stop rule triggers: one in ten. Test 1
holds: seven in ten. Test 2 passes: three in ten. Sampled play within
12 games of own play: six in ten.

## Limits

- One run on one seed; a single mean's count spreads by about 17 games
  beyond its binomial error. A pass is one reading, hence the second
  seed.
- The entropy coefficient is DreamerV3's default divided by a hundred
  from 2.4M: a change to the training recipe, disclosed as such. The
  sampled play is upstream's; the actor read is trained differently
  from upstream's, like everything else in the recipe (frozen donor
  encoder, learning-rate cut, acting schedule, averaging).
- The factor of .01 is not tuned; `N90`'s .1 is the only other point.
- The donor encoder comes from development seed 6007.
