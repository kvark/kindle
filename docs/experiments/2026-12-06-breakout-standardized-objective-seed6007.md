# Does the standardized objective without the freeze hold on the best seed? The same command on seed 6007

Declared 14:53 UTC December 6, before launch. The assistant's design;
the user was not asked. It is the step
[`U50`'s declaration](2026-12-05-breakout-standardized-objective.md)
named for its "better" band, which
[`U50`](../results/2026-12-06-breakout-standardized-objective.md)
entered by 1.6 points.

## Why

On held-out seed 5011 the standardized latent objective let the encoder
train for 3.6M actions without the collapse the plain objective shows,
and the run ended 18.4 per training game above the frozen recipe (382.6
against 364.2, standard error of the difference 8.2). That is one run,
a margin of 2.2 standard errors, on the seed whose plain encoder is the
weakest measured (single-frame ball readout 10.2 px, 233 effective
dimensions). Seed 6007's plain encoder is the best measured (8.0 px,
323 effective dimensions), the share of its variance that follows the
ball is higher with the plain weighting (.363) than with every
dimension equal (.305), and the recipe on that seed trains at 411.2.
The standardized run's encoder on seed 5011 ended at 7.9 px, the level
seed 6007 already has without it.

The question: is the gain a property of the objective, or the repair of
a weak seed? If the first, the recipe's objective and freeze change. If
the second, the standardized objective is a safe replacement for the
freeze that adds nothing where the plain encoder is already good.

## Run

`U60`: `U50`'s queue with seed 6007: the fixed recipe's training
command on seed 6007 (`D60`'s) with `--encoder-freeze-update 75000`
removed and `--replay-compact --cdp-scale-floor 0.001` added, learning
rates cut to a quarter from update 150,000, 3.6M actions, a checkpoint
every 400,000 actions, then the twenty cells (three cohorts at 2.8M,
3.2M and 3.6M, sampled and greedy, dump and reset probe at 3.6M). Root
`/x/Temp/kindle-breakout-standardized-20261205`,
`make_standardized_queue60.py queue-56.json` (21 jobs, built from
`queue-55.json`; the builder asserts that the run name, the seed and
the training job's time limit are the only differences), guards
`guards-56`, the plain host guard. About 7.5 hours of training at this
boot's pace.

No new smoke: the command differs from `U50`'s in the seed alone, the
extension and the boot are the ones `U50` ran on, and `U50`'s smoke and
full run are the functional check.

The training job's time limit is 86,400 seconds instead of 62,000. The
limit counts wall-clock time through a freeze, the card is shared, and
`U50` was frozen four times for 416 minutes for another project's
benchmarks. The cells keep their limits; if the card is wanted during
the cells the queue runner is stopped between jobs.

Not a twin of anything: the objective differs from the first update.

## Stop rule

If the return per training game over 0.8M to 1.2M is below 125 (half of
`D60`'s 249.3; `B60` 286.5), the queue is stopped at the 1.2M
checkpoint and the run is reported as not learning under this objective
on this seed.

## Test 1: does the unfrozen encoder stay usable?

As for `U50`. Pass: from 1.2M on, no 400,000-action stretch's return
per training game is more than 15% below the highest earlier stretch,
and the return over 2.8M to 3.6M is 300 or more. Fail otherwise.

## Test 2: the level

Return per training game over 2.8M to 3.6M against the recipe's 411.2
on this seed (`D60` and `B60` pooled, 610 games, standard error 4.4;
with about 310 games in this run the difference has a standard error
near 7.5).

| Band | Return per game, 2.8M to 3.6M | Reading |
|---|---|---|
| Better | 426 or more | On two seeds the standardized objective without the freeze beats the frozen recipe. The recipe's objective and freeze change; what follows (the mature start and the longer run on such an encoder) is declared separately. |
| Not separated | 396 to 426 | With test 1 passed: a safe replacement for the freeze that adds nothing on the best seed. The recipe is not changed; `U50`'s gain is read as the repair of a weak plain encoder. |
| Worse | below 396 | The recipe keeps the plain objective and the freeze. |

Marks reported beside it: 420.8 (`S60`, this seed restarted on its own
mature plain encoder) and the recipe's stretches (pooled 315.7, 336.5,
348.3 and 390.5 over the four stretches from 1.2M to 2.8M).

## Observations, not tests

- The encoder at every 400k checkpoint on the 64,000 reference frames:
  effective dimensions, the two ball shares and the single-frame
  readouts, against `D60`'s frozen encoder (ball x 8.0 px, height 6.8,
  paddle 1.7, 323 effective dimensions, shares .363 and .305) and
  `U50`'s path (9.0 px at 1.2M, 7.9 at 3.6M). A sharper readout is not
  read as a better encoder.
- Play at 2.8M, 3.2M and 3.6M, sampled and greedy separately, with cut
  games counted in every cell; return rates by paddle width.
- **Whether greedy play stalls at the serve late in the run**, as
  `U50`'s did (median wait 40 and 49 actions at 3.2M and 3.6M, 4 and 21
  of 72 games cut): serve waits by checkpoint and mode. `D60`'s and
  `B60`'s greedy play served without delay.
- Latent loss, dynamics KL, policy entropy, lives lost per 1,000
  actions and points per action by stretch; the state dump and probe
  readings at 3.6M.

## Predictions

Stop rule triggers: one in twenty. Test 1 passes: eight in ten. Test 2:
better two in ten, not separated five in ten, worse three in ten.
Greedy play at 3.6M has more than three cut games of 72: five in ten.

## Limits

- One run on one seed, a development seed.
- Two things differ from the recipe, the objective and the freeze.
- Early returns of the same configuration on this seed differ by up to
  55 per game between runs (`D60` and `B60`); only the stretch from
  2.8M to 3.6M is read as a level, and the reference there is the pool
  of two runs that are 2 apart.
- The band edges sit two standard errors of the difference from the
  reference; a result within one standard error of an edge is reported
  with that distance.
- The card is shared; pauses do not change the trained actions but
  stretch the wall-clock time.
