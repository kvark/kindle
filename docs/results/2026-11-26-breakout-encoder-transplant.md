# Seed 5011 on seed 6007's frozen encoder: the held-out seed trains at 425 per game, and reaches 300 in a third of the time

Result of [the transplant declaration](../experiments/2026-11-26-breakout-encoder-transplant.md).
`X50` is the fixed recipe on held-out seed 5011
([`D50`](2026-11-23-breakout-learning-rate-drop-seed5011.md)'s command)
with three changes: the image encoder is copied from
[`D60`](2026-11-24-breakout-recipe-seed6007.md)'s 3.6M checkpoint
before the first update (`--encoder-transplant`; that encoder was
frozen at 1.2M of seed 6007's run), it is frozen from the first update
(`--encoder-freeze-update 1`), and the replay stores bytes
(`--replay-compact`, cleared by
[`B60`](2026-11-26-breakout-byte-replay-100k.md)). Root
`/x/Temp/kindle-breakout-transplant-20261126`, `queue-44.json` (21
jobs, 10:48 to 17:48 UTC November 26; training 402 minutes, 149.1
actions per second, peak 6.84 GiB), under the reviewed guard, no kernel
fault. Readings in `analysis/` under the root (`*X50*`,
`scratch-scripts/replay44.sh`, `train_returns44.py`). The assistant's
design; the user was not asked.

**Result.** Both tests pass, the first in its top band. The run trains
at 425.1 per game over 2.8M to 3.6M (292 games, standard error 6.9)
against `D50`'s 364.2 on the same seed (difference 60.9, standard error
8.9) and the donor seed's 411.2: the highest training level of any run.
It also learns far sooner: 247.5 per game in the 100,000 actions from
0.3M and 300 by 0.4M to 0.5M, a level `D60` reaches at 1.2M to 1.3M and
`D50` at about 1.9M. Play pools to 426 / 427 / 423 at 2.8M / 3.2M /
3.6M with 50 / 51 / 38 of 144 games past the first wall and no game cut
or at zero (`D50` 388.5 / 404.5 / 398 with 11 / 17 / 22); greedy play
returns .978 of balls on the wide paddle and .923 on the narrow one,
the best on record (the gate's planner .98 and .94). The gate-level
reading is not met. The run differs from `D50` in whose encoder it is,
in the encoder being mature and still from the first update, and in its
random streams; the [control](2026-11-27-breakout-encoder-transplant-control.md)
(the same command on seed 5011's own frozen encoder) separates them:
it trains at 399.3, so about 26 of the 61 points are the donor's
encoder and about 35 come with starting on a mature, still encoder of
the seed's own.

## Checks

- 21 of 21 jobs complete; no `amdgpu` or out-of-memory line in the
  kernel log over the queue; the boot is the reviewed one.
- The run's header records the transplant: 12 tensors, 220,416 values,
  all 12 changed. The initial checkpoint's encoder equals `D60`'s
  frozen encoder and its other 172 tensors equal `D50`'s initial ones;
  the encoder equals `D60`'s in the 0.4M, 1.2M, 2.4M and 3.6M
  checkpoints.
- No training game was cut (1,832 natural games).
- Peak device memory 6.84 GiB.

## Tests

| Test | Bar | `X50` | |
|---|---|---:|---|
| 1. Level: training return per game, 2.8M to 3.6M | 388 or more (400 or more: follows the encoder) | 425.1 (292 games, se 6.9) | passes, top band |
| 2. Safety: that return; training games cut | 340 or more; none | 425.1; none | passes |

The gate-level reading (pooled median 430 or more and 72 or more of 144
games past 432 at any checkpoint, no game cut) is not met: the closest
checkpoint is 3.2M with 427 and 51.

Declared odds were two in five (one in four for the top band) and four
in five.

## Training

Returns per training game by stretch (games; standard error):

| Actions | `X50` | `D50` (same seed) | `D60` (donor's run) | `B60` |
|---|---:|---:|---:|---:|
| 0 to 0.4M | 60.2 (481; 4.5) | 12.2 (820; 0.4) | 6.6 (1,276; 0.3) | 8.6 |
| 0.4M to 0.8M | 308.3 (199; 8.3) | 70.6 (310; 3.2) | 109.3 (286; 5.6) | 176.2 |
| 0.8M to 1.2M | 340.5 (187; 7.7) | 159.8 (255; 6.7) | 249.3 (224; 8.6) | 286.5 |
| 1.2M to 1.6M | 347.6 (177; 7.7) | 232.3 (231; 8.0) | 306.9 (196; 8.1) | 324.8 |
| 1.6M to 2.0M | 370.1 (174; 6.5) | 265.6 (216; 8.7) | 337.6 (188; 7.6) | 335.3 |
| 2.0M to 2.4M | 369.9 (169; 8.9) | 301.6 (200; 8.0) | 347.8 (176; 8.5) | 348.7 |
| 2.4M to 2.8M | 412.5 (153; 8.5) | 344.6 (182; 8.0) | 405.6 (152; 8.1) | 376.2 |
| 2.8M to 3.2M | 421.0 (146; 9.6) | 355.1 (176; 8.1) | 405.7 (157; 8.6) | 414.2 |
| 3.2M to 3.6M | 429.2 (146; 10.0) | 373.6 (170; 7.8) | 418.9 (150; 7.3) | 406.4 |
| 2.8M to 3.6M | 425.1 (292; 6.9) | 364.2 (346; 5.6) | 412.2 (307; 5.7) | 410.3 |

- **The level.** 60.9 above `D50` (standard error 8.9) and 13.9 above
  the donor seed's pooled 411.2 (standard error 8.2), which is inside
  the noise. 66 of 292 training games pass 432 (23%) against `D50`'s 25
  of 346 (7%) and `D60`'s 49 of 307 (16%); the median training game is
  420 against 395.5 and 415.
- **The speed.** By 100k bin from the start the run is at 6.8 / 47.8 /
  155.7 / 247.5 / 305.9 per game; `D50` is at 3.4 / 15.7 / 22.5 / 26.6 /
  41.6 and `D60` at 2.3 / 2.6 / 13.7 / 31.8 / 42.2. The run passes 300
  per game in the bin from 0.4M; `D60` first does in the bin from 1.3M
  and `D50` in the bin from 1.9M. Over 0.4M to 1.2M it earns 323.9 per
  game against 110.9 and 170.8.
- **Before and after the rate cut.** The run is level at 370 per game
  over 1.6M to 2.4M (`D60` 343, `D50` 283 and still rising) and gains
  42 to 59 after the cut; `D60` gained 58 to 71 on its last stretch
  before it.
- **The world losses.** The latent loss is .029 to .030 over 1.8M to
  2.4M and .035 to .039 after the cut, as in `D60` and `B60`. The
  dynamics KL is the lowest of any run: 4.9 to 5.4 over 1.8M to 2.4M
  and 5.2 to 5.7 after the cut (`D60` 5.9 to 6.3 and 5.8 to 6.2, `D50`
  5.8 and 6.0 to 6.2 by 400k stretch).

Relative distance between checkpoints 400k apart (`D60` in brackets):

| | 2.0M to 2.4M | 2.4M to 2.8M | 2.8M to 3.2M | 3.2M to 3.6M |
|---|---:|---:|---:|---:|
| Actor, first layer | .287 (.267) | .097 (.096) | .087 (.083) | .089 (.083) |
| Critic, first layer | .375 (.336) | .166 (.144) | .140 (.124) | .133 (.118) |
| Dynamics core | .437 (.420) | .181 (.180) | .165 (.166) | .158 (.159) |
| Future predictor, first layer | .580 (.475) | .283 (.226) | .264 (.211) | .250 (.201) |

## Play

Three cohorts (4000313131, 4000777001, 4000022003), 72 sampled and 72
greedy games per checkpoint, `--life-loss-reset`. No game is cut at the
cap and no game ends at zero in any of the 18 cells.

| Checkpoint | Pooled median | Pooled mean | At 400 or more | Past 432 | Sampled median | Greedy median | Sampled past 432 | Greedy past 432 | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D50` 2.8M | 388.5 | 371.2 | 60 | 11 | 380.5 | 400.5 | 1 | 10 | 783 |
| `D50` 3.2M | 404.5 | 385.9 | 77 | 17 | 396.5 | 414.5 | 4 | 13 | 845 |
| `D50` 3.6M | 398 | 384.1 | 71 | 22 | 393 | 414 | 6 | 16 | 864 |
| `X50` 2.8M | 426 | 460.2 | 122 | 50 | 424 | 428 | 20 | 30 | 864 |
| `X50` 3.2M | 427 | 482.8 | 117 | 51 | 424 | 429.5 | 16 | 35 | 864 |
| `X50` 3.6M | 423 | 459.5 | 113 | 38 | 420 | 425 | 17 | 21 | 864 |

- **Seed 5011 plays at seed 6007's level.** 139 of 432 games pass the
  wall over the three checkpoints (32%) against `D50`'s 50 (12%),
  `D60`'s 124 (29%) and `B60`'s 113 (26%); 352 of 432 games reach 400
  (`D50` 208).
- Greedy play is 428 / 429.5 / 425 with 30 / 35 / 21 of 72 games past
  the wall; 20 of its 216 games reach 800 and five clear both walls
  (864). Sampled play is 424 / 424 / 420 with 20 / 16 / 17 of 72 (before:
  20 once, `B60` at 3.6M, and 17 or fewer at every other checkpoint of
  the recipe).
- The pooled mean (460 to 483) is 75 to 97 above `D50`'s.
- Per cohort the pooled medians are 428, 424 and 426 at 2.8M, 427.5,
  424 and 427 at 3.2M, and 427, 417 and 421.5 at 3.6M.
- Greedy play serves without delay in every life at all three
  checkpoints; sampled play has a median delay of 0 (longest 7
  actions).

Balls returned, by paddle width (descents in brackets):

| Checkpoint | Sampled wide | Sampled narrow | Greedy wide | Greedy narrow | Narrow fastest, sampled / greedy |
|---|---:|---:|---:|---:|---:|
| `X50` 2.8M | .974 (4,050) | .902 (2,610) | .980 (3,913) | .918 (3,440) | .86 / .88 |
| `X50` 3.2M | .971 (3,969) | .898 (2,403) | .978 (4,323) | .933 (3,980) | .86 / .91 |
| `X50` 3.6M | .972 (3,990) | .890 (2,248) | .977 (3,832) | .915 (3,230) | .84 / .87 |
| `X50` pooled | .972 (12,009) | .897 (7,261) | .978 (12,068) | .923 (10,650) | .85 / .89 |
| `D50` pooled | .953 (11,065) | .864 (4,123) | .966 (11,500) | .882 (5,821) | .81 / .84 |
| `D60` pooled | .966 (11,529) | .899 (6,862) | .975 (12,588) | .920 (9,611) | .85 / .89 |

- Against `D50` the run loses 40% fewer balls on the wide paddle in
  sampled play (2.8% against 4.7%) and a third fewer on the narrow one
  in greedy play (7.7% against 11.8%).
- Sampled play on the wide paddle, .972, is above the recipe's other
  runs (`D60` .966, `N60` .968, `B60` .963); the other three rates are
  `D60`'s within .003.
- The share of descents with a move among the last two actions is .67
  to .71 on the wide paddle and .67 to .74 on the narrow one (`D50` .73
  to .79 and .74 to .79).

## The 3.6M dump

Own play, 64,000 rows, linear readouts held out by lane:

| | `X50` 3.6M | `D50` 3.6M | `D60` 3.6M |
|---|---:|---:|---:|
| Paddle (px, mean abs) | 3.4 | 3.1 | 2.3 |
| Ball x / ball height | 4.2 / 3.6 | 4.6 / 4.1 | 3.3 / 3.3 |
| Landing minus paddle, all descending rows / one action out | 9.3 / 7.9 | 8.9 / 7.2 | 7.6 / 6.3 |
| Policy entropy, total / between move classes (nats) | 2.39 / .69 | 2.54 / .78 | 2.46 / .72 |
| Paddle in place two actions / one action before contact: mass on holding | .68 / .49 | .59 / .47 | .79 / .69 |
| Median paddle offset to the landing two actions / one action before contact (px) | 11 / 8 | 14 / 11 | 9 / 8 |
| Descents lost | 121 of 1,874 | 134 of 1,844 | 107 of 1,879 |
| Critic AUC for a lost ball, at contact / one action before | .92 / .74 | .86 / .70 | .88 / .73 |
| Mean value over the life's real return | 1.60 (59.0 / 36.8) | 1.77 (56.9 / 32.1) | 1.49 (51.7 / 34.7) |
| Reset probe: ball within 4 px / 8 px | .27 / .67 | .29 / .64 | .36 / .78 |

- **The state does not read the positions better.** With the encoder
  that reads the ball best on single frames, this run's state reads the
  paddle to 3.4 px and the landing relative to the paddle to 9.3 px,
  no better than `D50`'s own state (3.1 and 8.9) and well short of
  `D60`'s (2.3 and 7.6), and the reset probe is `D50`'s. The run
  returns as many balls as `D60` does. A linear readout of positions
  from the state does not track how well this recipe plays.
- The paddle arrives earlier than in `D50` (11 px from the landing two
  actions out against 14) and the policy holds still from a paddle in
  place more of the time (.68 against .59).

## Reading

Test 1 passes in its top band, so the first declared reading applies:
the encoder carries at least half of the seed gap in this run, and here
all of it. It is not yet attributed, because three things differ from
`D50`. The control, the same command on seed 5011's own frozen encoder,
finished at 00:53 UTC November 27 and is
[reported separately](2026-11-27-breakout-encoder-transplant-control.md);
the difference between the two runs is the encoder alone.

What the run shows whichever way the control falls:

- **A held-out seed at the best seed's level.** Seed 5011 was the
  recipe's lowest (364 per training game, 398 pooled with 22 of 144
  past the wall at 3.6M). On a donor encoder it trains at 425 and plays
  426 / 427 / 423 with 50 / 51 / 38 past the wall.
- **Most of the first 1.2M actions were spent growing the encoder.**
  With a mature, still encoder from the first update the learner is at
  300 per game after 0.4M actions and level at 340 to 370 from 0.8M;
  the recurrent model, critic and actor learn the game in a third of
  the actions once the target they predict stops moving. The latent
  loss is at its final level (.030 to .036) from the first 100,000
  actions.
- **The state's position readouts do not explain it.** The mechanism
  proposed in the declaration (an encoder that reads the ball better
  gives a state that does) is not what the dump shows.

The cost of the recipe in this form is a donor run's first 1.2M actions
on top of 3.6M, paid once if one donor serves every seed. Whether the
learning-rate cut could come earlier now that the level before it is
reached by 1.6M is a question for after the control.

## Limits

- One run, one seed, one donor, and three differences from `D50`; the
  control addresses the first of the three only together with the
  second and third held fixed.
- Seed 5011's run-to-run spread is not measured. On seed 6007 two
  unchanged runs were 1.9 apart on the late level (standard error 8.7)
  and 55 apart in the take-off; this run's lead over `D50` in the
  take-off is 213.
- The donor was chosen as the best seed's encoder after seeing all
  three seeds' results; a donor picked blind might do less.
- The same three cohorts as every run since November 17; 24 games per
  cell.
