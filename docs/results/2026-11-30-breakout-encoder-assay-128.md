# A fresh 128x128 agent on a mature, still encoder learns at 116 per game over 0.4M to 0.8M: both bars missed, the larger input is closed

Result of [the declaration](../experiments/2026-11-30-breakout-encoder-assay-128.md).
`Y60` is [`S60`](2026-11-30-breakout-own-encoder-seed6007.md)'s
training command with `--image-size 128`, the donor
[`W22`](2026-11-19-breakout-wide-input.md)'s 1.2M checkpoint and
`--steps 800000`: a fresh agent on seed 6007 on a 128x128 encoder that
is frozen from the first update, the byte replay at 100,000 frames.
Root `/x/Temp/kindle-breakout-transplant-20261126`, `queue-47.json`
(one job, 03:41 to 05:55 UTC November 30; training 134 minutes, 99.6
actions per second, 1.50 times `S60`'s time per action, peak 10.56
GiB), under the reviewed guard, no kernel fault. Readings in
`analysis/` under the root (`train-returns-Y60.txt`,
`timeline-Y60-0-800-100k.txt`, `scratch-scripts/train_returns47.py`).
The assistant's design; the user was not asked.

**Result.** Both tests fail. The run trains at 115.5 per game over
0.4M to 0.8M (276 games, standard error 4.8) against bars of 179 and
250: 63.5 below `S50`, the 96x96 agent on the weakest encoder tried
(standard error 8.7), and 175.8 below `S60` (standard error 9.2). The
declared reading applies: **a 128x128 model learns slowly even on a
mature, still encoder, so the larger input is closed at this model
configuration.** `W22`'s slowness was not its growing encoder's alone.
No 128x128 encoder is grown on seed 6007.

## Checks

- 1 of 1 job complete; no `amdgpu` or out-of-memory line in the kernel
  log since the launch; the boot is the reviewed one.
- The header records the transplant (12 tensors, all changed), the
  128x128 observation, the byte replay and the freeze from update 1
  (33.5M world parameters).
- The encoder equals `W22`'s 1.2M encoder in the initial, 0.4M and 0.8M
  checkpoints (12 of 12 tensors); no other tensor equals the donor's.
- No training game was cut (910 natural games).

## Tests

| Test | Bar | Result | |
|---|---|---:|---|
| 1. Learns: training return per game, 0.4M to 0.8M | 179 or more | 115.5 (276 games, se 4.8) | fails |
| 2. As its encoder reads: the same return | 250 or more | 115.5 | fails |

Declared odds were six in ten and one in three.

## Training

Return per training game by 100,000-action bin (standard error).
`S60` and `X50` are 96x96 agents on `D60`'s encoder, `S50` on `D50`'s;
`W22` is the fresh 128x128 run that grew the donor (seed 22003, a
50,000-frame float replay, its encoder never frozen).

| From (k actions) | `Y60` | `S60` | `X50` | `S50` | `W22` (fresh) |
|---:|---:|---:|---:|---:|---:|
| 0 | 5.1 (0.3) | 8.9 (0.6) | 6.8 (0.5) | 6.6 (0.4) | 7.7 |
| 100 | 22.2 (0.7) | 47.2 (3.7) | 47.8 (3.0) | 26.6 (0.9) | 26.1 |
| 200 | 34.2 (1.1) | 123.5 (11.0) | 155.7 (12.2) | 45.9 (2.9) | 34.8 |
| 300 | 48.2 (1.8) | 195.0 (15.0) | 247.5 (17.1) | 121.3 (10.7) | 43.4 |
| 400 | 65.7 (2.9) | 257.3 (14.9) | 305.9 (15.7) | 136.3 (10.5) | 54.1 |
| 500 | 100.5 (7.0) | 306.0 (15.1) | 282.3 (17.6) | 155.4 (12.8) | 83.3 |
| 600 | 139.1 (10.0) | 291.4 (16.2) | 303.0 (17.6) | 196.9 (14.8) | 77.7 |
| 700 | 166.0 (12.4) | 313.8 (15.7) | 347.2 (14.0) | 235.7 (17.4) | 96.3 |
| 0 to 400 | 19.0 (0.7) | 57.7 (4.1) | 60.2 (4.5) | 31.4 (2.1) | 21.9 (0.7) |
| 400 to 800 | 115.5 (4.8) | 291.3 (7.8) | 308.3 (8.3) | 179.0 (7.3) | 76.8 (3.1) |

- **The mature encoder gives the 128x128 agent no head start.** Through
  the first 400,000 actions `Y60` follows the fresh `W22` bin for bin
  (19.0 against 21.9 per game), where a 96x96 agent on a mature encoder
  is at 121 to 248 per game by 0.3M.
- After 0.4M it pulls ahead of `W22` (115.5 against 76.8 over 0.4M to
  0.8M; difference 38.7, standard error 5.7; different seeds and
  replays), and it is inside the range of fresh 96x96 runs that grow
  their own encoder: `D60` 109.3 and `B60` 176.2 on this seed, `C22r50`
  118.7 on seed 22003.
- The curve is late, not flat: over its last 300,000 actions it rises
  by 27 to 39 per game per bin, the pace of `S50`'s last bins, about
  200,000 actions behind `S50` and 400,000 behind `S60`. The assay
  reads the speed of learning; `Y60`'s late level is not known.

Latent loss and dynamics KL by bin:

| From (k actions) | `Y60` loss | `S60` loss | `W22` loss | `Y60` KL | `S60` KL | `W22` KL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .097 | .075 | .162 | 5.5 | 6.9 | 6.7 |
| 100 | .064 | .038 | .078 | 6.4 | 7.5 | 7.6 |
| 200 | .051 | .034 | .074 | 6.3 | 7.1 | 8.6 |
| 300 | .034 | .035 | .062 | 5.9 | 7.2 | 8.3 |
| 400 | .030 | .035 | .042 | 5.6 | 7.0 | 7.6 |
| 700 | .025 | .032 | .055 | 5.0 | 6.2 | 9.7 |

The world model takes about 300,000 actions to bring the latent loss
to where the 96x96 model has it after 100,000, then goes below it (.025
against .032) with a lower KL. Play does not follow the loss: at 0.7M
`Y60` predicts its still target better than `S60` does and plays at
half its return.

## Reading

- The 128x128 model is slow for reasons downstream of the encoder.
  With the encoder mature and still, what remains at the larger input
  is an 8x8 output grid instead of 6x6, which the posterior reads and
  the latent objective predicts (33.5M world parameters against
  17.9M). Which of the two is slow is not separated.
- This agrees with `W22`'s own readings (an encoder sharper on every
  object, a state that reads the paddle worse) and with `A60`'s (the
  1:1 input: ball sharper, paddle and play worse).
- The donor's single-frame readout (8.6 px on the ball, between
  `D60`'s 8.0 and `D50`'s 10.2) predicted 250 or more; the run is at
  116. **The readout does not carry across input sizes**, and the
  label-free assay disagrees with it here.
- Of the ways to a better encoder read on November 30 (train ratio, a
  later freeze, averaging, the crop, the larger input), none is left
  open. `D60`'s encoder remains the best one, grown by the unchanged
  recipe on seed 6007.

## Limits

- One run of 0.8M actions on one donor, grown on seed 22003 by a run
  that learned slowly; a 128x128 encoder grown under better play is not
  tested.
- Nothing was retuned for the larger input. A fifth encoder stage
  (`--rgb-encoder-stage5`, a 4x4 grid at 128x128) would shrink the
  model's side of the difference; it needs an encoder of its own and is
  not declared.
- The comparison with `W22` crosses seeds, replay kinds and replay
  sizes.
