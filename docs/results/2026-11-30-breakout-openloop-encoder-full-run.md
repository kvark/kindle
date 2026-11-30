# A plain agent on the open-loop run's encoder trains at 395 per game over 2.8M to 3.6M, 28 below the best plain encoder: the sharper single-frame reading does not carry

Result of [the declaration](../experiments/2026-11-30-breakout-openloop-encoder-full-run.md).
`P60` is [`S60`](2026-11-30-breakout-own-encoder-seed6007.md)'s queue
with the donor changed to
[`O22`](2026-11-18-breakout-open-loop-contact.md)'s 1.2M checkpoint: the
fixed recipe as a fresh plain agent on seed 6007 on the encoder seed
22003 grew under eight-step open-loop supervision, frozen from the
first update, byte replay, no open-loop term, 3.6M actions, then twenty
cells. Root `/x/Temp/kindle-breakout-transplant-20261126`,
`queue-50.json` (21 jobs, 11:49 to 18:50 UTC November 30; training 405
minutes, 148.3 actions per second, peak 6.84 GiB), under the reviewed
guard, no kernel fault. Readings in `analysis/` under the root
(`train-returns-P60-se.txt`, `cells-pooled-P60.txt`,
`timeline-P60-0-3600-100k.txt`, `scratch-scripts/train_returns50.py`
and `replay50.sh`). The assistant's design; the user was not asked.

**Result: the "worse" band.** The run trains at 394.7 per game over
2.8M to 3.6M (335 games, standard error 6.2) against 422.9 for the two
runs on `D60`'s encoder: 28.2 lower, 3.6 standard errors (7.8), below
the band's edge of 407. It is also below the seed's fresh runs with
their own growing encoder (411.2) and level with `S50` (399.3), the
agent on an encoder the readout puts 2 px behind `D60`'s. The declared reading
applies: **the open-loop encoder costs level, and the single-frame
readout misleads for an encoder grown under another objective.** The
0.8M assay did not see it either: the run repeats
[`Z60`](2026-11-30-breakout-encoder-assay-openloop.md) game for game
through 0.8M, where it was level with the reference. The open-loop
term is closed as a way to a better encoder; `D60`'s remains the best.

## Checks

- 21 of 21 jobs complete; no `amdgpu` or out-of-memory line in the
  kernel log since the launch; the boot is the reviewed one.
- The header records the transplant (12 tensors, all changed), the
  96x96 observation, the byte replay and the freeze from update 1.
- The encoder equals `O22`'s 1.2M encoder in the initial checkpoint and
  in the six checked from 0.4M to 3.6M (12 of 12 tensors); no other
  tensor equals the donor's.
- No training game was cut (1,911 natural games); no evaluation game
  was cut in any of the eighteen cells.
- The first 618 training games (to 0.8M) equal `Z60`'s in step, return
  and length: a transplanted run repeats bit for bit from its command.

## Test

| Band | Return per game, 2.8M to 3.6M | |
|---|---|---|
| Better | 439 or more | |
| Suggestive | 431 to 439 | |
| Level | 407 to 431 | |
| Worse | below 407 | **394.7** (335 games, se 6.2) |

Declared odds: better two in ten, suggestive or better four in ten,
worse one in ten.

## Training

Return per training game by 400,000-action stretch (standard error).
`S60` and `X50` are plain agents on `D60`'s encoder.

| Stretch | `P60` | `S60` | `X50` | `P60` minus the two pooled |
|---|---:|---:|---:|---:|
| 0 to 0.4M | 89.2 (5.9) | 57.7 (4.1) | 60.2 (4.5) | 30.3 (6.6) |
| 0.4M to 0.8M | 298.0 (7.9) | 291.3 (7.8) | 308.3 (8.3) | -1.7 (9.8) |
| 0.8M to 1.2M | 318.3 (7.7) | 336.4 (8.3) | 340.5 (7.7) | -20.1 (9.6) |
| 1.2M to 1.6M | 341.4 (7.5) | 338.0 (7.4) | 347.6 (7.7) | -1.2 (9.2) |
| 1.6M to 2.0M | 350.4 (7.9) | 360.1 (7.5) | 370.1 (6.5) | -14.8 (9.3) |
| 2.0M to 2.4M | 353.9 (6.9) | 367.5 (7.0) | 369.9 (8.9) | -14.7 (8.9) |
| 2.4M to 2.8M | 372.2 (6.8) | 411.4 (6.6) | 412.5 (8.5) | -39.8 (8.7) |
| 2.8M to 3.2M | 403.7 (9.4) | 405.5 (7.6) | 421.0 (9.6) | -9.4 (11.2) |
| 3.2M to 3.6M | 385.8 (7.9) | 436.4 (10.4) | 429.2 (10.0) | -47.0 (10.7) |
| 1.2M to 2.4M | 348.4 (4.3) | 354.8 (4.3) | 362.3 (4.5) | -10.1 (5.3) |
| 2.4M to 3.6M | 386.9 (4.7) | 417.6 (4.8) | 420.8 (5.4) | -32.3 (5.9) |
| 2.8M to 3.6M | 394.7 (6.2) | 420.8 (6.5) | 425.1 (6.9) | -28.2 (7.8) |

- **Ahead for 0.4M, level to 0.8M, behind from there.** The head start
  `Z60` showed is real and is gone by 0.4M. On the full learning rate
  the run is about 10 per game behind (1.2M to 2.4M), two standard
  errors.
- **The rate cut buys less.** From the last full-rate stretch to the
  1.2M actions after the cut the run gains 33 per game (353.9 to 386.9)
  where the two on `D60`'s encoder gain 50 (368.7 to 419.2); two of
  the three stretches after the cut are 40 and 47 behind.
- **It scores faster and loses lives faster.** After the cut it earns
  .163 to .165 points per action against .153 to .160 and loses 1.62
  to 1.77 lives per 1,000 actions against 1.44 to 1.52; its games are
  2,260 to 2,450 actions long against 2,600 to 2,760.
- Its latent loss and KL are lower than `S60`'s from 0.8M on (.025 to
  .030 against .030 to .037; KL 4.7 to 5.5 against 4.9 to 5.8), and
  its policy entropy in training is lower after the cut (1.9 to 2.1
  nats against 2.3 to 2.4). A model that predicts this encoder's output better does
  not make a better player.

## Play

Three cohorts, 72 sampled and 72 greedy games per checkpoint,
`--life-loss-reset`. No game is cut or ends at zero.

| Checkpoint | Pooled median | At 400 or more | Past 432 | Sampled median | Greedy median | Sampled past 432 | Greedy past 432 | Cut | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P60` 2.8M | 411.5 | 86 | 31 | 404.5 | 414.5 | 7 | 24 | 0 | 859 |
| `P60` 3.2M | 423 | 106 | 46 | 420 | 424 | 22 | 24 | 0 | 864 |
| `P60` 3.6M | 424 | 116 | 43 | 409 | 431 | 10 | 33 | 0 | 864 |
| `S60` 2.8M / 3.2M / 3.6M | 420.5 / 423.5 / 424 | 106 / 102 / 112 | 38 / 43 / 46 | 408.5 / 413.5 / 421 | 428 / 428 / 427 | 10 / 12 / 19 | 28 / 31 / 27 | 0 / 0 / 6 | 864 |
| `X50` 2.8M / 3.2M / 3.6M | 426 / 427 / 423 | 122 / 117 / 113 | 50 / 51 / 38 | 424 / 424 / 420 | 428 / 429.5 / 425 | 20 / 16 / 17 | 30 / 35 / 21 | 0 | 864 |

- Over the three checkpoints 120 of 432 games pass the wall (39
  sampled, 81 greedy) against `S60`'s 127 and `X50`'s 139, and 308
  reach 400 against 320 and 352. The frozen cells show the deficit
  less than the training return does; single checkpoints' games past
  the wall span 25 to 54 of 144 between repeats of one configuration,
  so the cells neither confirm nor contradict it.
- Greedy play serves: two waits of more than 100 actions at 3.6M (the
  longest 199), no game cut. The 3.6M greedy cells are the run's best
  (431 with 33 of 72 past the wall).

Balls returned, pooled over the three checkpoints (descents in
brackets):

| Run | Sampled wide | Sampled narrow | Greedy wide | Greedy narrow | Wide fastest, sampled / greedy | Narrow fastest, sampled / greedy |
|---|---:|---:|---:|---:|---:|---:|
| `P60` | .959 (9,702) | .889 (6,145) | .965 (9,925) | .917 (8,917) | .90 / .91 | .84 / .87 |
| `S60` | .967 (11,065) | .886 (6,265) | .973 (11,699) | .919 (9,339) | .93 / .93 | .84 / .88 |
| `X50` | .972 (12,009) | .897 (7,261) | .978 (12,068) | .923 (10,650) | | .85 / .89 |

- **The lost ground is on the wide paddle, with the fastest balls.**
  The wide paddle returns .959 sampled and .965 greedy against .967
  and .973, lower at each of the three checkpoints in both modes; the
  narrow paddle is `S60`'s. A wide-paddle ball lost at 3.6M is a fast one (median speed
  13 px per action against 8 for those returned).

## The 3.6M dump

| | `P60` | `S60` | `X50` | `D60` |
|---|---:|---:|---:|---:|
| Paddle (px, mean abs) | 2.5 | 4.1 | 3.4 | 2.3 |
| Ball x / ball height | 3.7 / 2.9 | 3.7 / 3.3 | 4.2 / 3.6 | 3.3 / 3.3 |
| Landing minus paddle, all descending rows / one action out | 7.7 / 6.4 | 9.0 / 7.5 | 9.3 / 7.9 | 7.6 / 6.3 |
| Paddle in place two actions / one action before contact: mass on holding | .94 / .80 | .66 / .62 | .68 / .49 | .79 / .69 |
| Descents lost | 119 of 1,871 | 102 of 1,903 | 121 of 1,874 | 107 of 1,879 |
| Critic AUC for a lost ball, at contact / one action before | .89 / .73 | .87 / .67 | .92 / .74 | .88 / .73 |
| Mean value over the life's real return | 1.56 (55.2 / 35.3) | 1.71 | 1.60 | 1.49 |
| Reset probe: ball within 4 px / 8 px | .35 / .73 | .37 / .74 | .27 / .67 | .36 / .78 |

- **The state on this encoder is the sharpest of the transplanted
  runs and about as sharp as `D60`'s** (paddle 2.5 px, landing minus paddle
  7.7), the policy holds still from a paddle in place more than
  `D60`'s (.94 of its mass two actions early against .79), and the
  run trains 28 lower. The state's linear readout and
  the dump's policy readings again do not track the level.

## Reading

- **A sharper single-frame ball readout is not a better encoder.** The
  readout ordered five plain encoders by level, in the mean and in the
  near-paddle band; an encoder grown with the open-loop term reads
  better than all of them in that band (6.5 px against 7.3) and gives
  a level of 395, that of the agent on `D50`'s encoder, which reads
  9.1 there. What
  the term adds to the readout is not what the agent's level hangs on,
  and what makes `D60`'s encoder the best is not named by the readout.
- **The 0.8M assay is a filter for bad encoders, not a ranking of good
  ones.** It separated `D50`'s encoder from `D60`'s by 112 to 129 per
  game; it passed this one as level, and the late level is 28 lower.
  Only the full run reads the late level.
- **The open-loop term is closed** as a way to a better encoder, as it
  was closed inside the model (`O22`, `OF22`). What stands from today:
  it gives a fresh agent a faster first 0.4M actions.
- The post hoc reason this run was declared on (the near-paddle band
  of the by-height table) did not hold. The two declarations that said
  no full run follows were right about the outcome.
- The gate-level reading (430 with half the games past 432) is not
  met. The best encoder is still `D60`'s, at about 423 per training
  game under a plain agent; no way to a better one is known.

## Limits

- One run. Two runs on `D60`'s encoder differ by 4.3 per game over the
  test stretch and by up to 17 in one 400k stretch; this run's three
  stretches after the cut are 40, 9 and 47 behind.
- The donor differs from `D60`'s encoder in seed as well as objective;
  the run does not show that a plain encoder of seed 22003 (10.4 px)
  would have done better or worse.
- The frozen cells' games past the wall do not separate the run from
  `S60`.
- Development seeds throughout.
