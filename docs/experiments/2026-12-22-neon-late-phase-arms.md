# 2026-12-22 — Two late-phase arms from `N27`: smaller steps (`L`) and a frozen own encoder (`F`)

## Why
`N24`, `N25` and `N27` share one live-encoder configuration and read 145, 123
and 135 of 288 sampled games past the wall (mean 134; bar 161; `E15`/`E17`
183 and 172). Recomputed from the raw files on December 22, the gap is
survival, not pace. Lives lost per 1,000 actions while the score is 300 to
431 ("late-wall loss rate"), with its Poisson standard error:

| Agent, sampled play, 288 games | Late-wall loss rate | Actions per point, 400–432 |
|---|---|---|
| `E15`, `E17` (frozen `D60` encoder, seven-checkpoint mean) | 1.64, 1.67 (±.06) | 38.4, 38.5 |
| `N24`, `N27` (live encoder, shadow EMA) | 1.95, 1.94 (±.07) | 35.8, 39.4 |

The raw agent's rate during training (own-play acting, 4.4M to 5.2M) is 1.76
to 2.00 on six frozen-`D60` runs, 2.12 on `H13` (own encoder, frozen), 2.23
on `U13` (live, the code before December 16) and 2.39 on `N27`, where it has
been flat since 3.6M. Sharper play does not help: `N27` at temperature .1
passes in 134 of 288 against 135 (`queue-27`/`queue-28`; the 52 of 96 seen
on the first four cohorts did not hold).

Two late-phase causes remain that can be tested without a new 14-hour run:
the step size still in force after the cut at 2.4M, and the encoder's
continued drift under the world model and the actor.

## Arms (`queue-29-arms.json`)
Both continue `N27`'s 6.4M checkpoint (tensors identical, hashes checked;
`make_arms28.py`) for 1,300,000 actions with one config field changed:

- **`L`:** `learning_rate_drop_factor` .25 to .0625, every learning rate a
  quarter of `N27`'s late rate, the encoder live.
- **`F`:** `encoder_freeze_update` 1, `N27`'s own 6.4M encoder frozen,
  every other rate unchanged.

A checkpoint omits the replay, so the first 100,000 actions refill it
without updates (`--learning-starts`, new, with `--life-loss-terminal` now
allowed on a restored training run). A restored agent acts with its EMA
weights, unlike `N27`'s fresh run; both arms do. Environment seed 33018 in
both. Driver `atari_vector_neon6.py`, native build `65052a66` (`N27`'s).
The smoke `queue-29a` passed: `F`'s encoder unchanged bit for bit, `L`'s
world weights moving .3 to .4 times as far as `F`'s over 129 updates.

Each arm's final shadow-EMA checkpoint is read in sampled play (temperature
one, no mix, `--life-loss-reset`) on `N27`'s twelve cohorts, 288 games.

## Tests
Reference: `N27`'s own reading on these cohorts, 1.943 ± .068, 135 of 288.

1. **An arm works** if its late-wall loss rate is **1.74 or less** (two
   standard errors of the difference below 1.943) and it passes the wall in
   at least 135 games.
2. An arm at 1.75 to 1.85 is recorded as undecided, above that as no effect.

What follows, each under its own declaration:
- An arm that works gets an unchanged continuation of the same length as its
  control before the effect is credited to the lever.
- `L` works: a second learning-rate cut goes into a full run from random
  initialization with a live encoder, read at the gate.
- Only `F` works: a permanently live encoder is what costs the level. That
  conflicts with `NEON-PLAN.md`'s Phase 2 gate, so it goes to the user.
- Neither works: the late phase is closed, and the gap lies in what the
  live objective teaches the encoder and world model earlier on.

## Predictions
`L` works: 35%. `F` works: 30%. Neither: 45%.

## Limits
A development reading on one parent, one seed and cohorts already used; not
a gate reading, whatever the count. Poisson errors leave out the spread
between checkpoints (about ±.05 between averaged agents of one run).
