# A plain agent on the open-loop run's encoder learns at 298 per game over 0.4M to 0.8M: as good as the best plain encoder, and sooner off the ground

Result of [the declaration](../experiments/2026-11-30-breakout-encoder-assay-openloop.md).
`Z60` is [`S60`](2026-11-30-breakout-own-encoder-seed6007.md)'s
training command with the donor changed to
[`O22`](2026-11-18-breakout-open-loop-contact.md)'s 1.2M checkpoint
and `--steps 800000`: a fresh plain agent on seed 6007 on the encoder
that seed 22003 grew under eight-step open-loop supervision, frozen
from the first update, no open-loop term. Root
`/x/Temp/kindle-breakout-transplant-20261126`, `queue-48.json` (one
job, 07:04 to 08:40 UTC November 30; training 96 minutes, 139.1
actions per second with CPU readouts running beside it, peak 6.84
GiB), under the reviewed guard, no kernel fault. Readings in
`analysis/` under the root (`train-returns-Z60.txt`,
`timeline-Z60-0-800-100k.txt`, `scratch-scripts/train_returns48.py`).
The assistant's design; the user was not asked.

**Result.** Test 1 passes, test 2 fails. The run trains at 298.0 per
game over 0.4M to 0.8M (216 games, standard error 7.9) against 299.7
for the two runs on `D60`'s encoder (difference -1.7, standard error
9.7) and bars of 280 and 330. The declared reading applies: **the
open-loop term turned the weakest seed's encoder into one as good as
the best plain one.** A plain encoder that reads the ball to 10.2 px
assays at 179 (`S50`); seed 22003's plain encoder reads 10.4. In the
first 400,000 actions the run is ahead of both references (89.2 per
game against 57.7 and 60.2; differences 31.5 and 29.0, standard errors
7.2 and 7.4), an observation, not a declared test.

## Checks

- 1 of 1 job complete; no `amdgpu` or out-of-memory line in the kernel
  log since the launch; the boot is the reviewed one.
- The header records the transplant (12 tensors, all changed), the
  96x96 observation, the byte replay and the freeze from update 1.
- The encoder equals `O22`'s 1.2M encoder in the initial, 0.4M and 0.8M
  checkpoints (12 of 12 tensors); no other tensor equals the donor's.
- No training game was cut (618 natural games).

## Tests

| Test | Bar | Result | |
|---|---|---:|---|
| 1. No worse: training return per game, 0.4M to 0.8M | 280 or more | 298.0 (216 games, se 7.9) | passes |
| 2. Better: the same return | 330 or more | 298.0 | fails |

Declared odds were seven in ten and three in ten.

## Training

Return per training game by 100,000-action bin (standard error).
`S60` and `X50` are plain agents on `D60`'s encoder, `S50` on `D50`'s.

| From (k actions) | `Z60` | `S60` | `X50` | `S50` |
|---:|---:|---:|---:|---:|
| 0 | 11.2 (0.7) | 8.9 (0.6) | 6.8 (0.5) | 6.6 (0.4) |
| 100 | 90.3 (8.5) | 47.2 (3.7) | 47.8 (3.0) | 26.6 (0.9) |
| 200 | 215.9 (14.5) | 123.5 (11.0) | 155.7 (12.2) | 45.9 (2.9) |
| 300 | 243.4 (16.5) | 195.0 (15.0) | 247.5 (17.1) | 121.3 (10.7) |
| 400 | 275.7 (16.4) | 257.3 (14.9) | 305.9 (15.7) | 136.3 (10.5) |
| 500 | 298.2 (16.0) | 306.0 (15.1) | 282.3 (17.6) | 155.4 (12.8) |
| 600 | 296.6 (15.9) | 291.4 (16.2) | 303.0 (17.6) | 196.9 (14.8) |
| 700 | 324.8 (14.2) | 313.8 (15.7) | 347.2 (14.0) | 235.7 (17.4) |
| 0 to 400 | 89.2 (5.9) | 57.7 (4.1) | 60.2 (4.5) | 31.4 (2.1) |
| 400 to 800 | 298.0 (7.9) | 291.3 (7.8) | 308.3 (8.3) | 179.0 (7.3) |

- **Sooner off the ground.** `Z60` is at 90 per game in its second
  100,000 actions and at 216 in its third, where the runs on `D60`'s
  encoder are at 47 and 48, then 124 and 156: about 100,000 actions
  ahead. `X50` has caught up by 0.3M and `S60` by 0.5M.
- **Then the same curve.** From 0.4M on the three runs are never more
  than 1.5 standard errors apart in a bin.
- Latent loss and KL are those of `S60` (loss .030 against .032 to
  .035 from 0.4M on; KL 6.3 to 6.9 against 6.2 to 7.0).

## The growing open-loop encoder

CPU readings taken beside the run (`encoder_openloop.sh` in the replay
root; the label-based readout of the
[readings note](2026-11-30-breakout-encoder-growth-readouts.md)), ball
x from one frame, mean / median px:

| Encoder (seed 22003) | 0.4M | 0.8M | 1.2M | 1.6M |
|---|---:|---:|---:|---:|
| `O22` (open-loop term) | 10.1 / 5.3 | 8.2 / 4.2 | 7.1 / 3.6 | 6.7 / 3.7 |
| `X22b` (open-loop term and pixel auxiliary) | | | 7.2 / 3.2 | |
| `L22` (plain recipe) | 11.8 / 6.8 | 10.6 / 5.9 | 10.4 / 5.6 | 10.4 |
| `D60` (plain recipe, seed 6007) | 10.9 / 5.7 | 8.9 / 4.5 | 8.1 / 4.2 | frozen |

The term's effect on the encoder is there from the first checkpoint,
repeats in the second run that had the term, and is still growing at
1.6M, where the plain encoder of the same seed has stopped.

## Reading

- **The open-loop term is a way to a good encoder that does not hang
  on the seed.** The recipe's three seeds train to 364, 382 and 411 per
  game and their encoders order the same way; on seed 22003 the term
  alone moves the encoder from among the weakest measured to the level
  of the best.
  `O22` and `OF22` did not show it because they kept the term in the
  model, where it costs play; the transplant keeps the encoder and
  drops the term.
- **Whether this encoder is better than `D60`'s is not answered.** The
  assay's stretch cannot show it: the runs on `D60`'s encoder reach
  336 and 341 per game only in the following 400,000 actions, so the
  bar of 330 asked for a run 400,000 actions ahead. The test was set
  too high to separate two good encoders. What the run does show is a
  faster first 400,000 actions.
- The late level is what "the encoder sets the level" is about, and
  the assay does not read it. The declared reading says no full run on
  this encoder; a full run would be a new experiment with its own
  declaration and its own reason, not a consequence of this one.

## Limits

- One run of 0.8M actions; two runs on one encoder differ by 17 per
  game in the test stretch and by up to 52 per bin during the
  take-off.
- The donor's seed differs from the reference donor's; the term's
  effect on seed 6007's encoder is not measured.
- The readouts are label-based, on frames of seed 22003's play.
