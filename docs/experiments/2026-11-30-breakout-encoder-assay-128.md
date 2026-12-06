# A 128x128 encoder under a fresh agent for 0.8M actions: does a model at the larger input learn on a mature, still encoder?

Declared 03:40 UTC November 30, before launch. The assistant's design;
the user was not asked. The gate, the play mode it reads and the
direction after the failed precision route remain the user's.

## Why

[`S60`](../results/2026-11-30-breakout-own-encoder-seed6007.md) read as
"the encoder sets the level": two runs on `D60`'s encoder from
different seeds train to 421 and 425 per game, a run on `D50`'s to 399.
The [CPU readings of November 30](../results/2026-11-30-breakout-encoder-growth-readouts.md)
leave one candidate for growing a better encoder: a larger input. On
seed 22003 the 128x128 encoder of
[`W22`](../results/2026-11-19-breakout-wide-input.md) reads the ball
from one frame to 8.6 px where the 96x96 encoder of the same seed reads
it to 10.4 (`D60`'s 8.0, `D50`'s 10.2). `W22` itself failed: it learned
far slower than the 96x96 recipe and its state read the paddle worse.
It ran before the freeze and the rate cut, grew its encoder and its
model together, and nothing separated a slow encoder from a slow model.

The transplant makes that separable and cheap. A fresh agent on a
mature, still encoder shows what the encoder is worth in the stretch
from 0.4M to 0.8M actions: 291.3 and 308.3 per training game on
`D60`'s encoder (`S60`, `X50`) against 179.0 on `D50`'s (`S50`). If a
fresh 128x128 agent on `W22`'s encoder learns in that stretch as its
readout predicts, growing a 128x128 encoder on the best seed and
restarting on it is worth its 14 hours. If it learns as slowly as `W22`
did, the larger input is closed for the model's reasons, whatever its
encoder reads.

## Run

`Y60`: `S60`'s training command with three changes: `--image-size 128`,
the donor `W22`'s 1.2M checkpoint (the recipe's freeze point; `W22`
never froze its encoder), and `--steps 800000`. Seed 6007, the encoder
frozen from the first update, the byte replay at 100,000 frames, the
same restore path and random streams as `S60`. One job, no evaluation
cells: the reading is the training return. Root
`/x/Temp/kindle-breakout-transplant-20261126` (the pinned runner of
`sources-46.sha256`; `make_assay_queue.py`, `queue-47.json`, guards
`guards-47`, unit `kindle-breakout-assay128-20261130`, run directory
`Y60-cdp-life-ratio16-128-encoderW22-freeze1-800k-s6007`). The review
file is the one of 20:44 UTC November 24 (same boot, no fault since).
About 2.3 hours if the larger input costs what it cost `W22` (1.51
times per action); memory is projected near 10 GiB and is read at
100,000 actions.

## Checks

The job completes; the kernel log; the header records the transplant
(12 tensors changed) and the 128x128 observation; the encoder's tensors
equal `W22`'s 1.2M ones in both checkpoints; no training game cut.

## Tests

1. **Learns:** the training return per game over 0.4M to 0.8M is 179 or
   more (`S50`, the 96x96 agent on the encoder that reads the ball to
   10.2 px).
2. **As its encoder reads:** that return is 250 or more. The readout
   puts `W22`'s encoder a quarter of the way from `D60`'s to `D50`'s,
   which interpolates to about 267 between 300 and 179.

Observations: the return by 100k bin against `S60`, `X50` and `S50`;
latent loss and KL against `S60`; actions per second and peak memory.

## Readings

- **Test 2 passes:** a 128x128 model learns on a still encoder as fast
  as the 96x96 model does on an encoder of that readout. `W22`'s
  slowness was its growing encoder's or the joint training's. Next,
  declared separately: grow a 128x128 encoder on seed 6007 (1.2M
  actions with the byte replay) and restart on it.
- **Test 1 passes, test 2 fails:** the model learns, slower than its
  encoder's readout predicts. The larger input costs the model
  something of its own; the route is open only if a seed-6007 encoder
  at 128x128 reads far better than `D60`'s.
- **Test 1 fails:** the 128x128 model learns slowly even on a mature,
  still encoder. The larger input is closed at this model
  configuration.

The assay reads the speed of learning, not the late level; the link
between the two rests on two 96x96 encoders.

## Predictions

Test 1: six in ten. Test 2: one in three.

## Limits

- One run, 0.8M actions, about 200 games in the test stretch (standard
  error about 8 per game on the 96x96 runs).
- The donor was grown on seed 22003 by a run that learned slowly, on a
  50,000-frame float replay, with no freeze; a failure does not say a
  better-grown 128x128 encoder would fail.
- The readout that motivates the run is label-based and was measured
  on frames of a 96x96 agent's play.
- Nothing is retuned for the larger input (33.5M world parameters
  against 17.9M).
