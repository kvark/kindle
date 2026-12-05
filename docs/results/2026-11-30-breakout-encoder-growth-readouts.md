# What grows a good encoder: actions rather than updates, the seed, and (one case) the input size

Post hoc CPU readings of November 30, after
[`S60`](2026-11-30-breakout-own-encoder-seed6007.md) read as "the
encoder sets the level". No GPU work and no new training. The measure is
the one of November 26: a checkpoint's image encoder (a NumPy port)
applied to the same 64,000 frames (`L22`'s 1.6M evaluation logs, two
cohorts, replayed in the emulator), then a held-out linear readout of
the ball's x from one frame's output. It uses emulator labels and is a
diagnostic, not a training signal. Scripts and outputs under
`/x/Temp/kindle-breakout-replay-20261125` (`scratch-scripts/encoder_path.sh`,
`encoder_means.sh`, `encoder_ratio.sh`, `encoder_wide.sh`,
`encoder_crop.sh`, `encoder_readout_bands.py`;
`analysis/encoder-readout-*`). The assistant's analysis; the user was
not asked.

## Readouts

Ball x from one frame, mean / median absolute error in native pixels:

| Run (seed) | 0.4M | 0.8M | 1.2M | Later |
|---|---:|---:|---:|---|
| `D60` (6007) | 10.9 / 5.7 | 8.9 / 4.5 | 8.1 / 4.2 | frozen: 8.0 / 4.1 |
| `B60` (6007, byte replay) | 10.8 / 5.5 | 8.9 / 4.5 | 8.4 / 4.1 | frozen |
| `R60` (6007, 300k replay) | 11.8 / 6.1 | 10.5 / 5.6 | 9.9 / 5.1 | frozen |
| `C60` (6007, playfield crop) | | | 8.7 / 4.7 | frozen |
| `H50` (5011) | 12.7 / 6.9 | 11.0 / 5.9 | 10.2 / 5.2 | frozen |
| `L22` (22003, never frozen) | 11.8 / 6.8 | 10.6 / 5.9 | 10.4 / 5.6 | 10.4, 10.3, 11.0, 10.2, 10.3, 9.7 at 1.6M to 3.6M |
| `B10` (1009) | 11.9 / 6.6 | 10.2 / 5.8 | 9.8 / 5.3 | |
| `M22` (22003, train ratio 64) | 11.9 / 6.3 | | | 13.8 / 8.3 at 0.1M, 12.3 / 7.0 at 0.2M |
| `M10` (1009, train ratio 64) | 11.5 / 6.1 | | | 11.2 / 6.0 at 0.2M |
| `W22` (22003, 128x128, never frozen) | | 9.2 / 5.4 | 8.6 / 4.7 | 8.7 / 4.8 at 1.6M |
| Mean of `D60`'s and `B60`'s frozen encoders | | | 8.4 / 4.2 | |
| Mean of `D60`'s, `B60`'s and `R60`'s | | | 9.3 / 5.0 | |

- **An encoder follows the actions it has seen, not the updates.** At
  train ratio 64 the encoder at 0.4M actions has had the updates of 1.6M
  actions at ratio 16 and reads the ball as the ratio-16 encoder does
  at 0.4M (seed 22003: 11.9 against 11.8; seed 1009: 11.5 against
  11.9), not as it does at 1.6M (10.4). A higher train ratio is not a
  way to a better encoder.
- **Every encoder is still improving at the 1.2M freeze, slowly** (0.2
  to 0.8 px over the last 400k actions), and the one run never frozen
  (`L22`) gains nothing in the following 2M actions.
- **The two best encoders are ahead from 0.4M and pull away by 0.8M**
  (`D60` and `B60`: 10.8 and 10.9 against 11.5 to 12.7, then 8.9
  against 10.2 to 11.0). The third run from the same initial weights
  (`R60`, with the longer replay) is not ahead at any point.
- **Runs from the same initial weights grow different encoders.**
  `D60`'s, `B60`'s and `R60`'s each moved 6.5 from the shared initial
  weights (norm 20.4) and end 7.0 to 7.7 from each other (cosine of the
  moves .31 to .42); seed 5011's is 21.7 away. Their plain means are
  working encoders that read about as the average of their parents:
  **averaging encoders is no gain.**
- **The crop did not grow a better encoder** (8.7 against 8.0 and 8.4
  on the same seed; paddle 2.2 px against 1.7), in line with `C60`'s
  lower level (392 against 411).
- **The 128x128 input did, on the one seed tried**: `W22`'s encoder
  reads the ball to 8.6 where the same seed's 96x96 encoder reads it to
  10.4, although `W22` itself learned far slower and its state read the
  paddle worse. It is not better than `D60`'s 8.0.
- **Every encoder is blind to the ball among and above the bricks**
  (`D60`: 22.6 and 25.0 px, 16% of the frames; `D50` 27.0 and 32.1). In
  open play `D60`'s reads it to 4.2 to 5.0 px (mean) and `D50`'s to 5.2
  to 6.9; just above the paddle 7.3 against 9.1.

Frozen encoders against the fresh run's training return over 2.8M to
3.6M: `D60` 8.0 px and 412, `B60` 8.4 and 410, `C60` 8.7 and 392, `R60`
9.9 and 392, `D50` 10.2 and 364, `D22` 10.6 and 382.

## Reading

Of the things that could grow a better encoder inside the recipe, three
are now closed by these readings (more updates per action, a later
freeze on a seed whose encoder has stopped improving, averaging
encoders) and one is left with a single supporting case: a larger
input. `W22` was run before the freeze and the rate cut, on a 50,000
frame replay, and learned slowly; whether a model at 128x128 learns
well on a mature, still encoder is not known. That is what the
[128x128 assay](../experiments/2026-11-30-breakout-encoder-assay-128.md)
asks.

## Later on November 30: initial weights, replay length, other objectives

After [the 128x128 assay](2026-11-30-breakout-encoder-assay-128.md)
closed the larger input, the same readout on more existing checkpoints
(`scratch-scripts/encoder_init.sh`, `encoder_replaysize.sh`;
`analysis/encoder-readout-init*`, `-C22r50-*`, `-V22-*`, `-O22-*`,
`-T22-*`, `-S25-*`, `encoder-readout-bands-O22.txt`). Ball x from one
frame, mean / median px:

| Encoder | Ball x | Note |
|---|---:|---|
| Untrained, seed 6007 | 16.0 / 11.5 | paddle 2.0 px |
| Untrained, seed 5011 | 17.0 / 11.8 | |
| Untrained, seed 22003 | 16.4 / 11.3 | |
| Untrained, seed 1009 | 16.4 / 11.6 | |
| `L22` at 1.2M (22003, 100,000-frame replay) | 10.4 / 5.6 | from the table above |
| `C22r50` at 0.8M, 1.2M (22003, 50,000 frames) | 10.8 / 6.1, 9.8 / 5.2 | |
| `V22` at 1.2M (22003, 50,000 frames, completed-value critic) | 10.8 / 5.8 | |
| `T22` at 1.2M (22003, 100,000 frames, prior-continuation term) | 11.6 / 6.5 | |
| `S25` at 1.2M (22003, 50,000 frames, model size 25m) | 8.5 / 4.4 | 3,456 features against 2,304 |
| **`O22` at 1.2M (22003, 100,000 frames, open-loop term)** | **7.1 / 3.6** | ball y 5.0 / 3.2 (`D60` 6.9 / 4.6), paddle 1.7 / 1.4 |

- **The order of the grown encoders is not visible in the initial
  weights**: the four untrained encoders read the ball to 16.0 to 17.0
  px and the paddle to 2.0 to 2.2.
- **The replay's length does not show** on seed 22003: 9.8 and 10.8
  with 50,000 frames, 10.4 and 11.6 with 100,000. `R60`'s worse encoder
  (300,000 frames, seed 6007) stands alone.
- **The open-loop term grew the sharpest encoder measured, on the seed
  whose plain encoder is the weakest**: 7.1 px against `D60`'s 8.0 and
  the same seed's 10.4. By ball height it is ahead of `D60`'s above the
  bricks (15.4 px against 25.0) and just above the paddle (6.5 against
  7.3; median 3.7 against 4.6), level in open play (5.2 and 4.0
  against 5.0 and 4.2) and still poor among the bricks (20.7 against
  22.6). [`O22`](2026-11-18-breakout-open-loop-contact.md) and its
  frozen twin [`OF22`](2026-11-22-breakout-open-loop-freeze.md) (the
  same encoder, checked tensor for tensor) did not play better than the
  plain recipe: with the term the model's KL stays high and the critic
  overvalues. Those are properties of the model trained with the term,
  not of the encoder, and the transplant separates the two.
- The larger model's encoder (`S25`) also reads sharper (8.5), with
  half again as many output features; it cannot be transplanted into
  the 12m model.

The [open-loop encoder assay](2026-11-30-breakout-encoder-assay-openloop.md)
asked whether a plain agent on `O22`'s encoder learns faster than on
`D60`'s: as fast from 0.4M on, and sooner before it. Its report holds
the readings of the open-loop encoder as it grew (10.1, 8.2, 7.1 and
6.7 px at 0.4M to 1.6M; `X22b`, the second run with the term, 7.2 at
1.2M).

## Limits

- One measure, linear, label-based, on one set of frames from one
  96x96 agent's play; it ordered levels across seeds and is not shown
  to order them across input sizes.
- One run per cell; the 128x128 gain is one seed.
