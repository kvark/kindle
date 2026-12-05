# The transplant's control: seed 5011's own frozen encoder from the first update gives 399 per game; the donor's adds 26 more

Result of [the control declaration](../experiments/2026-11-26-breakout-encoder-transplant-control.md).
`S50` is [`X50`](2026-11-26-breakout-encoder-transplant.md)'s command
with the donor replaced by `D50`'s 3.6M checkpoint (seed 5011's own
encoder as frozen at 1.2M) and nothing else changed: seed 5011, the
encoder frozen from the first update, the byte replay, the same restore
path and random streams. Root
`/x/Temp/kindle-breakout-transplant-20261126`, `queue-45.json` (21
jobs, 17:52 UTC November 26 to 00:53 UTC November 27; training 402
minutes, 149.1 actions per second, peak 6.84 GiB), under the reviewed
guard, no kernel fault. Read on November 29. Readings in `analysis/`
under the root (`*S50*`, `scratch-scripts/replay45.sh`,
`train_returns45.py`). The assistant's design; the user was not asked.

**Result.** Test 1 passes at its bar and test 2 misses its bar by 1.4.
The run trains at 399.3 per game over 2.8M to 3.6M (321 games, standard
error 5.6): `X50` is 25.8 above it (standard error 8.9; bar 25), and it
is 35.1 above `D50` (standard error 7.9). Both things carry level on
this seed: starting on a mature, still encoder of the seed's own is
worth about 35 points per training game, and the donor's encoder
another 26. The same split holds early: 110.9, 218.6 and 323.9 per game
over 0.4M to 1.2M for `D50`, this run and `X50`. Play pools to 414 /
402 / 409 at 2.8M / 3.2M / 3.6M with 33 / 24 / 26 of 144 games past the
first wall, between `D50` (11 / 17 / 22) and `X50` (50 / 51 / 38);
greedy play at 3.2M stalls at the serve and four of its games are cut
at the cap.

## Checks

- 21 of 21 jobs complete; no `amdgpu` or out-of-memory line in the
  kernel log over the queue or since; the boot is the reviewed one.
- The header records the transplant (12 tensors, all changed). The
  initial checkpoint's encoder equals `D50`'s frozen encoder and its
  other 172 tensors equal `X50`'s initial ones; the encoder equals
  `D50`'s in the 0.4M, 1.2M, 2.4M and 3.6M checkpoints.
- No training game was cut (2,109 natural games).
- Peak device memory 6.84 GiB.

## Tests

| Test | Bar | Result | |
|---|---|---:|---|
| 1. Identity: `X50`'s training return per game over 2.8M to 3.6M minus this run's | 25 or more | 25.8 (425.1 against 399.3; se 8.9) | passes, by 0.8 |
| 2. Maturity: this run's training return per game, 0.4M to 1.2M | 220 or more | 218.6 (472 games, se 5.9) | fails, by 1.4 |

Declared odds were one in two and three in four. Both results sit on
their bars; neither verdict should be read as more than that.

## Training

Returns per training game by stretch (games; standard error):

| Actions | `D50` (fresh, own encoder growing) | `S50` (own encoder, mature) | `X50` (`D60`'s encoder) | `X50` minus `S50` (se) |
|---|---:|---:|---:|---:|
| 0 to 0.4M | 12.2 (820; 0.4) | 31.4 (572; 2.1) | 60.2 (481; 4.5) | 28.8 (5.0) |
| 0.4M to 0.8M | 70.6 (310; 3.2) | 179.0 (254; 7.3) | 308.3 (199; 8.3) | 129.4 (11.1) |
| 0.8M to 1.2M | 159.8 (255; 6.7) | 264.8 (218; 8.4) | 340.5 (187; 7.7) | 75.7 (11.4) |
| 1.2M to 1.6M | 232.3 (231; 8.0) | 295.4 (204; 8.7) | 347.6 (177; 7.7) | 52.2 (11.6) |
| 1.6M to 2.0M | 265.6 (216; 8.7) | 329.3 (192; 8.0) | 370.1 (174; 6.5) | 40.8 (10.3) |
| 2.0M to 2.4M | 301.6 (200; 8.0) | 344.8 (187; 7.6) | 369.9 (169; 8.9) | 25.1 (11.8) |
| 2.4M to 2.8M | 344.6 (182; 8.0) | 378.5 (161; 8.8) | 412.5 (153; 8.5) | 34.0 (12.2) |
| 2.8M to 3.2M | 355.1 (176; 8.1) | 402.9 (160; 7.8) | 421.0 (146; 9.6) | 18.1 (12.4) |
| 3.2M to 3.6M | 373.6 (170; 7.8) | 395.7 (161; 8.1) | 429.2 (146; 10.0) | 33.5 (12.8) |
| 0.4M to 1.2M | 110.9 (565; 4.0) | 218.6 (472; 5.9) | 323.9 (386; 5.7) | 105.3 (8.2) |
| 1.2M to 2.4M | 264.8 (647; 4.9) | 322.4 (583; 4.8) | 362.3 (520; 4.5) | 40.0 (6.6) |
| 2.4M to 3.6M | 357.4 (528; 4.6) | 392.4 (482; 4.8) | 420.8 (445; 5.4) | 28.4 (7.2) |
| 2.8M to 3.6M | 364.2 (346; 5.6) | 399.3 (321; 5.6) | 425.1 (292; 6.9) | 25.8 (8.9) |

- **`X50` is ahead in every one of the nine stretches**, by 18 to 129
  per game; over the last 1.2M actions the difference is 28.4 (standard
  error 7.2). The two runs share every initial tensor but the
  encoder's, the same games, schedule and random streams.
- **This run is ahead of `D50` in every stretch too**, by 19 to 108.
  That comparison is not as clean: besides the mature encoder from the
  first update it differs in its random streams and in the replay's
  storage, and seed 5011's run-to-run spread is not measured.
- The take-off is in between: this run passes 200 per game in the bin
  from 0.7M and 300 in the bin from 1.1M (`X50` 0.3M and 0.4M, `D50`
  1.2M and 1.9M).
- 38 of 321 training games pass 432 over 2.8M to 3.6M (12%), against
  `D50`'s 25 of 346 and `X50`'s 66 of 292.
- The latent loss is .031 to .035 from 0.3M to the rate cut and .039 to
  .041 after it (`X50` .029 to .035 and .035 to .039); the dynamics KL
  falls from 7.0 to 5.4 before the cut and is 5.7 to 6.2 after it
  (`X50` from 7.3 to 4.9, then 5.2 to 5.7). The donor's encoder is the easier
  one to predict.

## Play

Three cohorts, 72 sampled and 72 greedy games per checkpoint,
`--life-loss-reset`. No game ends at zero; four greedy games at 3.2M
are cut at the cap.

| Checkpoint | Pooled median | At 400 or more | Past 432 | Sampled median | Greedy median | Sampled past 432 | Greedy past 432 | Cut | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D50` 2.8M / 3.2M / 3.6M | 388.5 / 404.5 / 398 | 60 / 77 / 71 | 11 / 17 / 22 | 380.5 / 396.5 / 393 | 400.5 / 414.5 / 414 | 1 / 4 / 6 | 10 / 13 / 16 | 0 | 864 |
| `S50` 2.8M | 414 | 92 | 33 | 408.5 | 421.5 | 8 | 25 | 0 | 853 |
| `S50` 3.2M | 402 | 75 | 24 | 409 | 386.5 | 10 | 14 | 4 | 860 |
| `S50` 3.6M | 409 | 79 | 26 | 397 | 418.5 | 8 | 18 | 0 | 843 |
| `X50` 2.8M / 3.2M / 3.6M | 426 / 427 / 423 | 122 / 117 / 113 | 50 / 51 / 38 | 424 / 424 / 420 | 428 / 429.5 / 425 | 20 / 16 / 17 | 30 / 35 / 21 | 0 | 864 |

- Over the three checkpoints 83 of 432 games pass the wall (19%),
  against `D50`'s 50 and `X50`'s 139; 246 reach 400 (208 and 352).
- **Greedy play at 3.2M stalls at the serve**: 93 waits of more than
  100 actions (the longest 14,769), on UPLEFT and DOWNRIGHT, and four
  games on cohort 4000313131 run to the 25,000-action cap with 159 to
  344 points. Greedy play at 2.8M waits a median of 2 actions and at
  3.6M none; sampled play serves within about one action throughout.
  `X50` serves without delay in every greedy life.

Balls returned, pooled over the three checkpoints (descents in
brackets):

| Run | Sampled wide | Sampled narrow | Greedy wide | Greedy narrow | Narrow fastest, sampled / greedy |
|---|---:|---:|---:|---:|---:|
| `D50` | .953 (11,065) | .864 (4,123) | .966 (11,500) | .882 (5,821) | .81 / .84 |
| `S50` | .955 (10,979) | .883 (5,017) | .961 (11,654) | .907 (6,568) | .84 / .87 |
| `X50` | .972 (12,009) | .897 (7,261) | .978 (12,068) | .923 (10,650) | .85 / .89 |

- This run returns more narrow-paddle balls than `D50` (sampled .883
  against .864, greedy .907 against .882) and no more wide-paddle ones;
  `X50` is ahead of it on both paddles in both modes, by .017 on the
  wide paddle and .014 to .016 on the narrow one.
- A move among the last two actions in .67 to .74 of wide descents and
  .72 to .77 of narrow ones.

## The 3.6M dump

| | `S50` | `X50` | `D50` | `D60` |
|---|---:|---:|---:|---:|
| Paddle (px, mean abs) | 3.8 | 3.4 | 3.1 | 2.3 |
| Ball x / ball height | 5.0 / 4.6 | 4.2 / 3.6 | 4.6 / 4.1 | 3.3 / 3.3 |
| Landing minus paddle, all descending rows / one action out | 10.9 / 9.4 | 9.3 / 7.9 | 8.9 / 7.2 | 7.6 / 6.3 |
| Paddle in place two actions / one action before contact: mass on holding | .69 / .61 | .68 / .49 | .59 / .47 | .79 / .69 |
| Descents lost | 129 of 1,893 | 121 of 1,874 | 134 of 1,844 | 107 of 1,879 |
| Critic AUC for a lost ball, at contact / one action before | .90 / .73 | .92 / .74 | .86 / .70 | .88 / .73 |
| Mean value over the life's real return | 1.58 (55.4 / 35.1) | 1.60 | 1.77 | 1.49 |
| Reset probe: ball within 4 px / 8 px | .18 / .50 | .27 / .67 | .29 / .64 | .36 / .78 |

- **Both runs on an encoder frozen from the first update have states
  that a linear readout reads worse than the fresh runs' states**, this
  one worst of all (landing relative to the paddle 10.9 px, probe .50
  within 8 px), and both train and play above `D50`. Within the pair
  the order holds (`X50`'s state reads every position better and it
  plays better); across the two ways of training it does not.

## Reading

Test 1 passes on its bar and test 2 fails on its bar, so no declared
reading applies cleanly; the one for "between" describes the result:
both contribute.

- **Whose encoder it is matters.** With everything else held fixed, the
  donor's encoder is worth 25.8 per training game at the end (standard
  error 8.9), 28.4 over the last 1.2M actions (7.2), and it is ahead in
  every stretch. Seeds grow encoders of different worth, and the
  single-frame ball readout of November 26 ordered these two correctly.
- **Starting on a mature, still encoder matters too, with less
  certainty.** Seed 5011 on its own frozen encoder from the first
  update is 35 above its fresh run. The comparison carries the
  random-stream change, so it is one draw against an unmeasured spread;
  on seed 6007, under a smaller perturbation, two runs were 2 apart on
  the late level.
- **Together they close the seed gap and stop there.** `X50` plays at
  the best seed's level (426 / 427 / 423 with 32% of games past the
  wall), not above it. The gate-level reading is not met.
- **Greedy play's serve is still fragile** on this run and was not on
  `X50`; one checkpoint of three, as in several runs before.

What follows, undeclared: whether the best seed gains from its own
mature encoder as seed 5011 did (the same command on seed 6007 with
`D60`'s encoder; if two-stage training is worth 35 there too, that run
would be the first above 430 per training game), whether the donor
serves a third seed (22003), and how to tell a good encoder without
labels (the stretch from 0.4M to 0.8M on a candidate separates these
two by 129 per game).

## Limits

- One run per arm on one seed; both test results are within one point
  of their bars and the difference they rest on has a standard error of
  8.9.
- One donor per seed. The donor was the best seed's encoder, chosen
  after seeing all three seeds.
- The comparison with `D50` is not controlled for random streams.
- The same three cohorts as every run since November 17; 24 games per
  cell.
