# The open-loop run's encoder under a plain agent for 0.8M actions: does the sharpest encoder measured teach faster than `D60`'s?

Declared 07:04 UTC November 30, before launch. The assistant's design;
the user was not asked. The gate, the play mode it reads and the
direction after the failed precision route remain the user's.

## Why

"The encoder sets the level"
([`S60`](../results/2026-11-30-breakout-own-encoder-seed6007.md)), and
[the 128x128 assay](../results/2026-11-30-breakout-encoder-assay-128.md)
closed the last way to a better one read so far. The
[CPU readings](../results/2026-11-30-breakout-encoder-growth-readouts.md)
of existing checkpoints then found one: the encoder of
[`O22`](../results/2026-11-18-breakout-open-loop-contact.md), the
recipe with eight-step open-loop supervision on seed 22003, reads the
ball's x from one frame to 7.1 px at 1.2M, against 8.0 for `D60`'s (the
best until now) and 10.4 for the plain recipe on the same seed. It is
ahead just above the paddle (6.5 px against 7.3) and above the bricks.

`O22` and its frozen twin `OF22` did not play better than the plain
recipe; with the term the model's KL stayed high and the critic
overvalued. Those runs kept the term in the model. A plain agent on
`O22`'s encoder has not been run, and the transplant makes it one job:
the term grows the encoder, the plain recipe uses it.

## Run

`Z60`: `S60`'s training command with two changes: the donor (`O22`'s
1.2M checkpoint; `OF22` froze the same encoder at that point) and
`--steps 800000`. Seed 6007, 96x96, no open-loop term, the encoder
frozen from the first update, the byte replay at 100,000 frames, the
same restore path and random streams as `S60`. One job, no evaluation
cells. Root `/x/Temp/kindle-breakout-transplant-20261126` (the pinned
runner of `sources-46.sha256`; `make_assay_queue2.py`, `queue-48.json`,
guards `guards-48`, unit `kindle-breakout-assayopenloop-20261130`, run
directory `Z60-cdp-life-ratio16-96-encoderO22-freeze1-800k-s6007`). The
review file is the one of 20:44 UTC November 24 (same boot, no fault
since). About 1.5 hours, peak memory near 6.8 GiB.

## Checks

The job completes; the kernel log; the header records the transplant
(12 tensors changed); the encoder's tensors equal `O22`'s 1.2M ones in
the initial, 0.4M and 0.8M checkpoints; no training game cut.

## Tests

The reference is the training return per game over 0.4M to 0.8M on
`D60`'s encoder: `S60` 291.3 (205 games, standard error 7.8), `X50`
308.3 (199 games, 8.3), pooled 299.7.

1. **No worse:** `Z60`'s return over 0.4M to 0.8M is 280 or more (two
   standard errors of the difference below the pooled reference).
2. **Better:** it is 330 or more (three standard errors above the
   pooled reference, about two above `X50`).

Observations: the return by 100k bin against `S60`, `X50` and `S50`;
the first 400,000 actions (57.7 and 60.2 on `D60`'s encoder); latent
loss and KL against `S60`.

## Readings

- **Test 2 passes:** by the label-free assay `O22`'s encoder is better
  than `D60`'s. Next, each declared separately: the full recipe (3.6M
  actions) on it, read against the 423 per game of `D60`'s encoder,
  and an open-loop encoder grown on seed 6007.
- **Test 1 passes, test 2 fails:** the encoder is as good as `D60`'s
  and not better. The open-loop term then turns the weakest seed's
  encoder into one of the best (a plain encoder that reads 10.2 px
  assays at 179), which is a way to an encoder that does not depend on
  the seed; the level is not raised by it. No full run on this
  encoder.
- **Test 1 fails:** the single-frame readout does not order encoders
  grown under different objectives. The route is closed.

The assay reads the speed of learning, not the late level; the link
between the two rests on two plain encoders.

## Predictions

Test 1: seven in ten. Test 2: three in ten.

## Limits

- One run of 0.8M actions; two runs on one encoder differ by 17 per
  game in the test stretch.
- The donor was grown on seed 22003; the reference encoder on seed
  6007, the seed of this run.
- The readout that motivates the run is label-based, on frames of one
  96x96 agent's play (seed 22003, the donor's seed).
