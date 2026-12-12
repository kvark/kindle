# Is the shortfall of the procedure from nothing the encoder's or the seed's? `Q13`: seed 13007 on the donor encoder

Declared 23:54 UTC December 10, before the queue was built and before
launch. The assistant's design; the user was not asked.

## Why

[`H13`](../results/2026-12-10-breakout-recipe-own-encoder-new-seed.md),
the whole procedure from nothing on seed 13007, trains at the donor
recipe's level by its declared bar (490.5 per training game over 4.4M
to 5.2M; bar 477; the three runs on `D60`'s encoder 507.3, 513.5 and
521.0) and its averaged agent misses the gate-level reading on its
first condition: 156 of 288 own-play games past the first wall with a
median of 435 (bars 161 and 437), where the three averaged agents on
`D60`'s encoder have 179 to 187 with medians of 461.5 to 483.5. Pooled
with greedy play it has 325 of 576 (they 355 to 364).

Two things differ between `H13` and those three runs: the encoder
(grown by `G13` on the run's own seed, not by `D60` on seed 6007) and
the seed. `G13`'s encoder read a little below `D60`'s before `H13`'s
returns were seen (variance-weighted ball share .320 against .363),
which points at the encoder; one run cannot say. The two readings lead
to different work: if the encoder, the recipe with `D60`'s encoder
stands as recorded and a procedure from nothing needs a way to an
encoder of that kind; if the seed, the recipe itself is not at the
gate's level on every seed, with any encoder.

## Run

`Q13`: [`Q90`](../results/2026-12-08-breakout-averaged-recipe-new-seed.md)'s
training command with `--seed 13007` and nothing else changed: the
recipe as recorded (`D60`'s encoder transplanted and frozen, byte
replay, learning rates cut to a quarter and the acting schedule at
temperature .1 without the mix from update 150,000, 5.2M actions, a
checkpoint every 200,000). It is `H13`'s command with the donor encoder
changed back from `G13`'s to `D60`'s, so the two commands differ in
the donor encoder alone. Root `/x/Temp/kindle-breakout-acting-20261207`,
`make_control_queue75.py` (it asserts both statements),
`queue-75.json` (one job, time limit 86,400 s), guards `guards-75`,
`run_gpu_queue_longboot.py`. About 10.3 hours.

Then, by hand: the plain mean of the seven checkpoints from 4.0M
through 5.2M (`averaged/Q13-mean-4000k-5200k-7`), and
`make_control_cells76.py` (written before the run) for `queue-76.json`,
36 cells of 24 games in `H13`'s layout and on `H13`'s twelve cohorts
(4000538516 to 4000854400): the mean in own play and greedily on all
twelve, the mean at temperature one without the mix and `Q13` at 5.2M
in own play on the first six. The cohorts have been used once, by
`H13`'s agent, and for no choice; they are reused so that the two
agents of this seed are compared on the same games' seeds.

## Stop rules

As `H13`'s: if the return per training game over 0.8M to 1.2M is below
150, or over a 400,000-action stretch from 2.8M on below 300, the queue
is stopped at the next checkpoint and the run is reported as below the
level, with what was measured.

## Test 1: the level in training

`Q13`'s return per training game over 4.4M to 5.2M: at the donor
recipe's level at 477 or more, below it otherwise (`H13` 490.5).

## Test 2, the main one: the reading against the gate

The four conditions of `Q90`'s and `H13`'s readings on the mean's
twelve cohorts: own play, 288 games, median 437 or more and 161 or more
past 432; own play and greedy pooled, 576 games, median 437 or more and
312 or more past 432; each half of the cohorts 73 or more of its 144
own-play games past 432; no game cut at the action cap below 864 points
and at most 1% of lives waiting more than 100 actions at the serve in
each mode.

| Outcome | Reading |
|---|---|
| All four hold | With `D60`'s encoder the recipe reads at the gate's level in own play and greedily on a fourth seed, the seed on which the procedure from nothing fell short: on this pair the shortfall is the encoder's. The recipe stands as recorded, with the encoder as a part of it; a way to grow or pick such an encoder without labels would be declared separately. Which play the gate asks for stays the user's to say. |
| Any fails | Seed 13007 is below the level with either encoder. The recipe's own-play level is then not at the gate's on every seed (three of four), and `H13`'s shortfall is not shown to be the encoder's. Reported with the shortfall; no run follows from this declaration. |

## Test 3: the pair

On the same twelve cohorts, own play and greedy pooled (576 games
each), games past 432 of `Q13`'s mean minus `H13`'s mean's 325 (the
difference of two such counts has a standard error near 17): the
encoder's effect is separated at 33 or more, not separated below. Own
play alone (against 156 of 288) and the return per training game from
2.4M on are reported beside it.

## Observations, not tests

- Whether the two runs of the seed start from the same weights outside
  the encoder and play the same first games (the initial checkpoints'
  tensors; the first training games).
- `Q13`'s return per training game by 400,000-action stretch beside
  `H13`'s and the three earlier runs on `D60`'s encoder; the stretch
  from 0.4M to 1.2M, where `H13` was 16 to 49 per game below all three.
- The mean against its 5.2M parent in own play on the first six cohorts
  (`H13`: 74 against 71 of 144); the mean at temperature one without
  the mix (`H13` 56 of 144; the three earlier means 62 to 72); return
  rates by paddle width; lives left on reaching 400.

## Predictions

Stop rules stay clear: nine in ten. Test 1 at the level: three in four.
Test 2 all four hold: six in ten. Test 3 separated: four in ten.

## Limits

- One pair on one seed. Four hold says the encoder made the difference
  here; it does not say how often an encoder grown from nothing falls
  short, or by how much.
- `D60`'s encoder was the best of the encoders grown on five seeds, and
  it was picked on development runs. A reading at the level with it is
  a reading of the recipe with that encoder.
- The twelve cohorts are used a second time.
- One mean of one run; the parent control is one checkpoint on half the
  cohorts.
