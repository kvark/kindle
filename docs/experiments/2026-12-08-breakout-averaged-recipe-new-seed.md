# The recipe with averaged checkpoints on a seed never used: `Q90`, with a reading against the gate

Declared 08:37 UTC December 8, before launch. The assistant's design;
the user was not asked. The step named in advance by
[the fresh-cohort declaration](2026-12-08-breakout-averaged-recipe-fresh-cohorts.md)
for the case that both of its learners read at the gate's level, which
they do (report: [results](../results/2026-12-08-breakout-averaged-recipe-fresh-cohorts.md)).

## Why

On twelve cohorts never used before, the recipe's mean of the
checkpoints from 4.0M through 5.2M passes the first wall in 186 of 288
own-play games on fresh seed 8017 (median 477.5) and in 179 of 288 on
held-out seed 5011 (median 461.5), and in 364 and 355 of 576 games with
greedy play pooled. Both readings meet the four conditions written
before their cells ran. Neither is a clean reading: seed 5011 has been
in the recipe's development since November, and the averaging was
found on seed 8017's run. Every element is now fixed; a seed that has
never been used gives the reading without those reservations.

The other reservation is the play itself. Under the acting schedule
"own play" is the agent's action distribution at temperature .1
without the 1% uniform mix; the gate readings of December 5 were on
sampled play at temperature one with the mix. How the averaged agents
play in that earlier sense has not been measured.

## The procedure, fixed here

1. **Train** `Q90`: [`T80`](../results/2026-12-08-breakout-recipe-fresh-seed-long.md)'s
   training command with `--seed 9029 --steps 5200000` and nothing else
   changed (life-terminal training, 12m, 96x96, train ratio 16, `D60`'s
   encoder transplanted and frozen from the first update, byte replay,
   learning rates cut to a quarter from update 150,000, the acting
   schedule from the same update at temperature .1 without the uniform
   mix, a checkpoint every 200,000 actions). Seed 9029 has not been
   used in this project. `make_newseed_queue66.py`, `queue-66.json`,
   one job, guards `guards-66`, time limit 86,400 s; about 10 hours.
2. **Average**: the plain mean of the float tensors of the seven
   checkpoints from 4.0M through 5.2M (`average_checkpoints.py`,
   unchanged; metadata from the 5.2M checkpoint), written to
   `averaged/Q90-mean-4000k-5200k-7`.
3. **Read** (`queue-67.json`, built after training by a builder that
   asserts these contents; guards `guards-67`): the mean on twelve
   cohorts never used (4000577215, 4000693147, 4000302585, 4000434294,
   4000618033, 4000915965, the first six, and 4000120205, 4000164493,
   4000268545, 4000130357, 4000466920, 4000250290), own play and
   greedy, 576 games; the 5.2M checkpoint on the first six, own play
   and greedy; the mean on the first six in the earlier protocol's
   sampled play (`--action-temperature 1 --action-unimix 0.01`).

Root `/x/Temp/kindle-breakout-acting-20261207`, the plain host guard,
runner copy `atari_vector_c.py`. Not a twin of anything.

Before the training run, a short screen on the card (`queue-66s.json`,
12 cells, guards `guards-66s`, about 25 minutes): the two existing
means (`T80`'s and `T50`'s, 4.0M to 5.2M) in the earlier protocol's
sampled play on the first six cohorts of the fresh-cohort reading
(4000271828 to 4000223607), 144 games each. It changes nothing about
`Q90`.

## Stop rules

`T80`'s: if the return per training game over 0.8M to 1.2M is below
250, or over a 400,000-action stretch from 2.8M on below 380, the queue
is stopped at the next checkpoint and reported.

## Test 1: does the recipe's level repeat?

Return per training game over 4.4M to 5.2M (`T50` 521.0, `T80` 513.5):
higher above 553, repeats at 489 to 553, lower below 489.

## Test 2: the reading against the gate

The mean on its twelve cohorts reads **at the gate's level** only if
all four hold (the conditions of the fresh-cohort reading):

1. Own play, 288 games: median 437 or more, and 161 or more games past
   432.
2. Own play and greedy pooled, 576 games: median 437 or more, and 312
   or more games past 432.
3. Each half of the cohorts: 73 or more of its 144 own-play games past
   432.
4. No game cut at the action cap below 864 points, and at most 1% of
   lives waiting more than 100 actions at the serve in each mode.

| Outcome | Reading |
|---|---|
| All four hold | The procedure, fixed in advance, plays at the gate's level on a seed never used, after doing so on a fresh and on the held-out seed. The report names what is measured: own play under the acting schedule, by an agent whose encoder was grown on seed 6007, on a first wall that the planner the gate was set from passes in 11 of 20 games. Whether that meets the gate is then stated with the sampled-play reading below beside it. |
| Any fails | Not at the gate's level on this seed; the gate is not met. The shortfall is reported against `T80`'s and `T50`'s means. |

## Test 3: the earlier protocol's sampled play

For each mean (`T80`'s and `T50`'s in the screen, `Q90`'s after
training), 144 games at temperature one with the 1% uniform mix: at the
gate's level in that play too if the median is 437 or more and 84 or
more games pass 432 (the share's 95% lower bound above one half). If it
is not, the gate reading above holds for own play only, and by the rule
of December 5 that reservation stands until the user says which play
the gate asks for.

## Observations, not tests

- Return per training game by 400,000-action stretch beside `T80`'s and
  `T50`'s; latent loss, dynamics KL, policy entropy.
- The mean against its 5.2M parent on the first six cohorts (games past
  432 of 288, with the standard error of the difference); return rates
  by paddle width; lives left on reaching 400; games at 864.
- The weights' distance between the seven checkpoints.

## Predictions

Stop rules clear: nineteen in twenty. Test 1 repeats: seven in ten.
Test 2 all four hold: three in five. Test 3 at the gate's level in
sampled play: one in four for each mean.

## Limits

- One run. A pass is one seed never used beside two used ones, all on
  one donor encoder grown on development seed 6007; the procedure from
  an encoder grown on the run's own seed has not been run with the
  schedule and the mean.
- The mean is one set of weights per run; the reading is over more
  games, not over several checkpoints.
- The parent control is one checkpoint on half the cohorts.

## Amendment, 20:02 UTC December 8: the guard for the remaining cells

Written after 17 of `queue-67.json`'s 42 cells had run and before any
of the other 25; it changes no cell, cohort, test or bar.

The host guard refused the eighteenth job at 19:58 UTC with "kernel
journal limit reached; coverage is incomplete". Before each job it
reads the boot's whole kernel journal, at most 50,001 records; this
boot, up since December 2, has 50,071 (the card logs 27 lines at every
runtime resume, about two resumes per cell). No record of the boot
matches the guard's fault patterns, and the job's process was never
started. The same growth explains the two "probe timed out" stops of
December 7 and 8: the read had a 3-second limit.

The remaining 25 cells (`make_remaining_queue67b.py`, `queue-67b.json`,
guards `guards-67b`) run under `run_gpu_queue_longboot.py`, which uses
`gpu_host_guard_longboot.py`: the same guard, unchanged, with the
baseline read enlarged to 1,000,001 records, 30 seconds and 1 GiB.
Every record of the boot is still parsed and matched against the same
fault patterns, the read still refuses at its bound, and the reads made
while a job runs keep their limits. Checked before use on synthetic
journals (a fault record older than the last 50,001 is refused; clean
journals pass; both bounds refuse) and on the live boot (passes in
1.1 s). `gpu_guard.py`, `gpu_host_guard.py` and `run_gpu_queue.py` are
not changed. The assistant's decision, not reviewed by the user; the
rule that a fault on this boot needs the user's review stands.
