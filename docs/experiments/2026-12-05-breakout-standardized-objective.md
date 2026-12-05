# Does a per-dimension standardized latent objective let the encoder keep learning? The recipe on held-out seed 5011 without the freeze

Declared 03:18 UTC December 5, before launch. The assistant's design;
the user was not asked. To be launched by hand after
[`L60`](2026-12-05-breakout-budget-seed6007.md)'s queue has ended and a
smoke on the card has passed; `L60` is not changed by this declaration.

## Why

The encoder sets the level a run reaches (held-out seed 5011 trains at
364 per game on its own encoder as it grows, 399 restarted on that
encoder and 425 on the best seed's), and no way to grow a better one is
known. The
[readings of December 5](../results/2026-12-05-breakout-encoder-variance-readings.md)
say what the plain objective does to an encoder: it weighs every output
dimension by its variance, the encoder's variance moves into a few
dimensions as it grows, and on the run that collapsed those dimensions
carried nothing about the paddle or the ball while the other 2,290 kept
their content. The freeze stops that at 1.2M, and with it stops the
encoder. Among the five frozen plain encoders the share of the
objective that follows the ball orders the runs by level, and for seed
5011 it is the lowest (.172; the same encoder seen with every dimension
equal: .259).

`--cdp-scale-floor` divides every centered prediction and target
dimension by the root of that dimension's batch variance plus a floor
before the cosine. The loss is then invariant to rescaling a dimension,
which is what the drift consists of. It was written on November 20, is
in the installed extension and has not been run on the card; on
llvmpipe it runs (five updates, losses finite, latent loss 1.00 at the
start).

The question: with the rescaling route closed, does an encoder that is
never frozen stay usable, and does the learner end above the frozen
recipe on the seed where the plain encoder is weakest?

## Run

`U50`: [`D50`](../results/2026-11-23-breakout-learning-rate-drop-seed5011.md)'s
training command (the fixed recipe on held-out seed 5011, learning
rates cut to a quarter from update 150,000, 3.6M actions) with
`--encoder-freeze-update 75000` removed and `--replay-compact
--cdp-scale-floor 0.001` added, a checkpoint every 400,000 actions
instead of 100,000, then `D50`'s twenty cells (three cohorts at 2.8M,
3.2M and 3.6M, sampled and greedy, dump and reset probe at 3.6M). Root
`/x/Temp/kindle-breakout-standardized-20261205`,
`make_standardized_queue.py run 0.001 none queue-55.json` (21 jobs; the
builder asserts these are the only differences), guards `guards-55`,
the plain host guard. About 7 hours of training.

The floor is not tuned. An untrained encoder's dimensions have a median
variance of .0035 on the reference frames (a quarter under .0008), the
recipe's grown ones .035 to .08 where they have not concentrated (a
tenth under .005 to .012): .001 damps the weakest dimensions at the
start and almost none of a grown encoder's.

Before it, `queue-54-smoke.json` (one job, the same training command
cut to 16,384 actions): it must finish with finite losses, a latent
loss that falls, a pace of 120 actions per second or more (the plain
smoke runs at 140) and a memory peak under 8 GiB. If it fails, the run
is not launched and the failure is reported.

Not twins of anything: the objective differs from the first update.
The byte replay and the checkpoint cadence were each shown not to move
the level.

## Stop rule

If the return per training game over 0.8M to 1.2M is below 80 (half of
`D50`'s 159.8), the queue is stopped at the 1.2M checkpoint and the run
is reported as not learning under this objective.

## Test 1: does the unfrozen encoder stay usable?

On the plain objective an unfrozen run on seed 22003 fell from 264 per
training game to 50 after 2.2M, and on this seed the latent loss was
rising from 1.0M until the freeze at 1.2M.

Pass: from 1.2M on, no 400,000-action stretch's return per training
game is more than 15% below the highest earlier stretch, and the return
over 2.8M to 3.6M is 300 or more. Fail otherwise.

## Test 2: the level

Return per training game over 2.8M to 3.6M against `D50`'s 364.2 (346
games, standard error 5.6; the difference of two such runs has a
standard error near 8).

| Band | Return per game, 2.8M to 3.6M | Reading |
|---|---|---|
| Better | 381 or more | The standardized objective without the freeze beats the frozen recipe on this seed. Declared next, separately: the same command on seed 6007 (reference 411.2). |
| Not separated | 348 to 381 | No gain shown. The recipe is not changed. |
| Worse | below 348 | The recipe keeps the plain objective and the freeze. |

Marks reported beside it: 399.3 (`S50`, this seed restarted on its own
mature plain encoder) and 425.1 (`X50`, this seed on the best plain
encoder).

If test 1 fails, the frozen variant (the recipe with the standardized
objective and the freeze kept) is still open, since this run's first
1.2M is what that run would do; it would be declared separately.

## Observations, not tests

- The encoder at every 400k checkpoint on the 64,000 reference frames:
  effective dimensions, the equal-weight and variance-weighted shares
  that follow the paddle, the ball and the one-step change, and the
  single-frame linear readouts (`D50`'s frozen encoder reads the ball's
  x to 10.2 px and the paddle to 1.8; `D60`'s reads the ball to 8.0).
  Whether the readout keeps improving after 1.2M is reported; a sharper
  readout is not read as a better encoder
  ([`P60`](../results/2026-11-30-breakout-openloop-encoder-full-run.md)).
- Latent loss, dynamics KL, policy entropy and the critic's value
  against the real per-life return. The latent loss is on a different
  scale from the plain objective's and is not compared with it.
- Play at 2.8M, 3.2M and 3.6M, sampled and greedy separately, with cut
  games counted in every cell; return rates by paddle width; the state
  probe and dump readings.
- When the return per training game first reaches 300 (`D50`: 2.0M to
  2.4M).

## Predictions

Stop rule triggers: one in ten. Test 1 passes: six in ten. Test 2:
better three in ten, not separated four in ten, worse three in ten.

## Limits

- One run on one seed. Seed 5011 is the held-out seed of the recipe's
  runs, but this is a development use of it.
- Two things differ from `D50` at once, the objective and the freeze.
  A level above `D50`'s does not say which did it; a collapse says the
  objective alone does not replace the freeze.
- There is no unfrozen plain run of this seed past 1.2M. The collapse
  it is compared with is seed 22003's.
- Early returns of the same configuration differ by up to 55 per game
  between runs; only the stretch from 2.8M to 3.6M is read as a level.
- The readings that motivate the run are post hoc.
