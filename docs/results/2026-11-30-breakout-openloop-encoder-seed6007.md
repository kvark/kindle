# The open-loop term on seed 6007 grows an encoder that reads 8.0 px, as without the term: sharper below the bricks, no better above them, and the agent learns 300,000 to 400,000 actions later

Result of [the declaration](../experiments/2026-11-30-breakout-openloop-encoder-seed6007.md).
`G60` is [`B60`](2026-11-26-breakout-byte-replay-100k.md)'s training
command (the fixed recipe on seed 6007 with the byte replay) with
`--open-loop-length 8 --open-loop-scale 1` added and `--steps 1200000`.
Root `/x/Temp/kindle-breakout-transplant-20261126`, `queue-49.json`
(one job, 08:47 to 11:18 UTC November 30; training 151 minutes, 132.9
actions per second, peak 7.01 GiB), under the reviewed guard, no kernel
fault. Readings: `analysis/train-returns-G60.txt` and
`timeline-G60-0-1200-100k.txt` under the root
(`scratch-scripts/train_returns49.py`); the encoder readouts in the
replay root (`scratch-scripts/encoder_g60.sh`,
`analysis/encoder-readout-G60-*.txt`, `encoder-readout-bands-*.txt`).
The assistant's design; the user was not asked.

**Result.** Both tests fail. The 1.2M encoder reads the ball's x from
one frame to 8.0 px (mean absolute error) against bars of 7.6 and 7.1;
the same configuration without the term reads 8.1 (`D60`) and 8.4
(`B60`). The declared reading applies: **on this seed the term adds
nothing the declared readout sees, and no full run follows from this
declaration.** The mean hides two opposite parts, read post hoc below:
with the ball below the bricks the encoder is the sharpest measured,
and with the ball among or above them it is as blind as the plain
ones. The agent itself, with the term in its model, learned to play
300,000 to 400,000 actions later than the unchanged recipe.

## Checks

- 1 of 1 job complete; no `amdgpu` fault line in the kernel log since
  the launch; the boot is the reviewed one.
- The header records the open-loop term (horizon 8, scale 1), the byte
  replay and no transplant; the run ends at update 74,977, before the
  freeze at 75,000, so the encoder grew for the whole run.
- No training game was cut (2,722 natural games).
- The 16,384-action smoke before it completed with finite losses on
  every line. The launch command ran a few seconds before those losses
  had been read (a chained command after a failed parse); they were
  read immediately afterwards.

## Tests

Ball x from one frame of the shared 64,000 frames, linear readout, mean
absolute error.

| Test | Bar | Result | |
|---|---|---:|---|
| 1. Sharper than without the term: 1.2M encoder | 7.6 px or better | 8.0 px | fails |
| 2. As on seed 22003 | 7.1 px or better | 8.0 px | fails |

Declared odds were six in ten and four in ten.

## The encoder

Mean / median px; `O22` is the term on seed 22003, `D60` and `B60` the
unchanged recipe on seed 6007.

| Encoder | 0.4M ball x | 0.8M | 1.2M | within 3 px at 1.2M | ball y at 1.2M | paddle x at 1.2M |
|---|---:|---:|---:|---:|---:|---:|
| `G60` (term, seed 6007) | 12.2 / 6.8 | 8.7 / 4.1 | 8.0 / 3.5 | .45 | 5.3 / 3.4 | 1.7 / 1.5 |
| `D60` (plain, seed 6007) | 10.9 / 5.7 | 8.9 / 4.5 | 8.1 / 4.2 | .38 | 6.9 / 4.6 | 1.7 / 1.5 |
| `B60` (plain, seed 6007) | 10.8 / 5.5 | 8.9 / 4.5 | 8.4 / 4.1 | .39 | 7.6 / 5.1 | 1.8 / 1.6 |
| `O22` (term, seed 22003) | 10.1 / 5.3 | 8.2 / 4.2 | 7.1 / 3.6 | .43 | 5.0 / 3.2 | 1.7 / 1.4 |

The mean equals the plain encoders'; the median, the share within 3 px
and the ball's height are `O22`'s. Post hoc, by the ball's height
(ball x, mean px, median in brackets; the frozen encoders of the full
runs, which for `D60` and `B60` are their 1.2M encoders):

| Ball's height (share of frames) | `G60` | `O22` | `D60` | `B60` | `R60` | `D50` | `D22` |
|---|---:|---:|---:|---:|---:|---:|---:|
| above the bricks (.06) | 27.8 | 15.4 | 25.0 | 30.8 | 29.9 | 32.1 | 28.9 |
| among the bricks (.10) | 23.8 | 20.7 | 22.6 | 23.5 | 26.7 | 27.0 | 27.9 |
| open play, upper (.32) | 4.8 (3.1) | 5.2 (3.4) | 5.0 (3.6) | 5.0 (3.6) | 7.2 (4.8) | 6.9 (4.6) | 7.7 (5.3) |
| open play, lower (.36) | 3.9 (2.5) | 4.0 (2.7) | 4.2 (3.1) | 4.0 (3.0) | 5.0 (3.6) | 5.2 (3.8) | 5.8 (4.2) |
| just above the paddle (.16) | 6.2 (3.6) | 6.5 (3.7) | 7.3 (4.6) | 7.3 (4.5) | 8.7 (5.4) | 9.1 (5.5) | 9.7 (6.5) |
| training return per game, 2.8M to 3.6M | | | 412 | 410 | 392 | 364 | 382 |

- **Below the bricks both encoders grown with the term are the
  sharpest measured**, and most just above the paddle, where the ball
  is lost: 6.2 and 6.5 px (medians 3.6 and 3.7) against 7.3 (4.5 to
  4.6) for the best plain ones. Among the plain encoders that band
  orders as the mean does, 7.3 at 410 to 412 per training game and 8.7
  to 9.7 at 364 to 392.
- **Among and above the bricks `G60` is as blind as the plain
  encoders** (23.8 and 27.8 px), and those sixteen frames in a hundred carry
  the mean. `O22`'s
  lead in the mean over `D60` is mostly its 15.4 px above the bricks.
- `G60`'s agent seldom sent the ball above the bricks: it plays 118
  per game over its last 400,000 actions where `O22` played 225 and
  `D60` 249. The readings note found that an encoder follows the play
  it has seen; `G60` at 0.4M, playing 4 per game, reads worse than
  `D60` at 0.4M (12.2 against 10.9), and from there it gains 4.2 px by
  1.2M where `D60` gains 2.8 and `O22` 3.0.

## Training

Return per training game (standard error).

| Stretch | `G60` | `D60` | `B60` | `O22` (22003) | `L22` (22003, plain) |
|---|---:|---:|---:|---:|---:|
| 0 to 0.4M | 2.6 (0.0) | 6.6 (0.3) | 8.6 (0.5) | 16.5 (0.5) | 18.6 (0.9) |
| 0.4M to 0.8M | 26.1 (0.7) | 109.3 (5.6) | 176.2 (7.5) | 113.1 (4.7) | 130.2 (5.7) |
| 0.8M to 1.2M | 117.6 (5.6) | 249.3 (8.6) | 286.5 (7.9) | 225.4 (8.2) | 249.1 (8.7) |

- **With the term the seed takes off 300,000 to 400,000 actions
  later.** `G60` passes 13 per game in the bin from 0.4M (`D60` from
  0.2M), 48 from 0.7M (`D60` 42 from 0.4M, `B60` 54 from 0.3M) and 126
  from 0.9M (`D60` 144 from 0.6M). On seed 22003 the term cost about a
  tenth of the return in each stretch (`O22` against `L22`). Seed 6007
  is the late starter of the two without the term as well (2.3 per
  game in the first 100,000 actions against 4.4).
- Latent loss .067 and .047 over the last two stretches (`D60` .046
  and .043, `O22` .044 and .039); the dynamics KL 11.1 and 11.5 (`D60`
  7.7 and 8.3, `B60` 8.2 and 9.9, `O22` 10.9 and 11.4): the term's
  higher KL, as on seed 22003.
- 132.9 actions per second (`O22` 124; `D60` 138 without the term),
  peak 7.01 GiB with the byte replay.

## Reading

- **The declared question is answered no:** by the mean readout the
  term does not sharpen the best seed's encoder within 1.2M actions,
  and a grow-then-restart recipe on one seed costs the growth phase
  300,000 to 400,000 actions of play on this seed.
- **What the term does to an encoder is the same on both seeds where
  the agent's play takes the ball:** below the bricks `G60`'s ball x
  is `O22`'s or better and ahead of every plain encoder, as are the
  ball's height and the share within 3 px over all frames. The mean,
  which the tests read, is set by the frames above that. This split
  was found after the result; it was not a declared test.
- **Whether the sharper reading near the paddle raises the late
  level is still not read.** `Z60` showed a plain agent on `O22`'s
  encoder level with `D60`'s over 0.4M to 0.8M, a stretch that cannot
  separate two good encoders. Both declarations said no full run
  follows from them; a full run on an open-loop encoder would be a new
  experiment whose reason is the by-height reading above.

## Limits

- One growth run on one seed; two plain runs of this configuration
  read 0.3 px apart in the mean and are alike in every band below the
  bricks.
- The readout is label-based and linear, on frames of seed 22003's
  play at 1.6M, a level of play `G60`'s agent had not reached.
- The by-height table mixes 1.2M checkpoints (`G60`, `O22`) with
  frozen encoders read at 3.6M (frozen from 1.2M).
- The run ended at 1.2M with the agent still far from its level; what
  the encoder would read after another 400,000 actions (`O22` gained
  0.4 px) is not known.
