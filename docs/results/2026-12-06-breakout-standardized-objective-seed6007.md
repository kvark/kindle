# On seed 6007 the standardized objective without the freeze trains at 394.8 per game against the recipe's 411.2: no collapse, a sharper encoder and state, a lower level

Result of [the declaration](../experiments/2026-12-06-breakout-standardized-objective-seed6007.md).
`U60` is [`U50`](2026-12-06-breakout-standardized-objective.md)'s command
on seed 6007: the fixed recipe's training command with
`--encoder-freeze-update 75000` removed and `--replay-compact
--cdp-scale-floor 0.001` added (the centered latent objective with every
dimension divided by its batch deviation, the encoder trained to the
end), learning rates cut to a quarter from 2.4M, 3.6M actions. Root
`/x/Temp/kindle-breakout-standardized-20261205`, `queue-56.json` (21
jobs; training 14:53 to 22:37 UTC December 6: 464 minutes at 129.3
actions per second, no pause; peak 6.84 GiB; cells to 23:20 UTC; no
kernel fault), then `queue-57-probes.json` (four probe jobs, post hoc,
23:45 to 23:48 UTC). Readings in `analysis/` under the root
(`U60-train-returns.txt`, `U60-train-stretches.txt`, `U60-cells.txt`,
`U60-return-rates-pooled.txt`, `serve-delay-pooled-U60.txt`,
`encoder-readout-U60-*.txt`, `encoder-variance-spectrum-U60.txt`,
`state-precision-U60-3600000.txt`; `scratch-scripts/train_returns56.py`,
`cells56.py`, `replay56.sh`, `encoder_u60.sh`). The assistant's design;
the user was not asked.

**Result: the stop rule does not trigger, test 1 passes and test 2
lands in the "worse" band by 1.2 points.** The unfrozen encoder stays
usable on this seed too, and the run trains at 394.8 per game over 2.8M
to 3.6M (328 games, standard error 5.5) against the recipe's 411.2 on
this seed: 16.4 lower (standard error 7.0). Its encoder and its state
read positions more sharply than the plain recipe's (single-frame ball
x 7.3 px against 8.1; state's landing relative to the paddle one action
out 5.3 px against 6.3, the sharpest of the recipe's runs) and it plays
worse:
sampled play passes the first wall in 25 of 216 games against the plain
runs' 42 and 35, and greedy play stalls at the serve at 3.2M and 3.6M
(12 games cut). With `U50` (382.6 against 364.2 on seed 5011) the two
standardized runs are 12 apart where the plain recipe's seeds are 47
apart: **the objective makes the seeds alike, at a level below the best
plain encoder's. The recipe keeps the plain objective and the freeze.**
The gate is not met.

## Checks

- The header records seed 6007, no encoder freeze, the scale floor
  .001, the byte replay, the learning-rate cut at update 150,000 by .25
  and the future head `continuous-standardized-cosine-v1`. The training
  command is `D60`'s with the freeze removed and the two options added,
  and nothing else changed (compared argument by argument).
- The encoder kept training: none of its tensors (12 parameters and
  their optimizer moments) is equal between the 1.2M checkpoint and
  those at 1.6M, 2.4M and 3.6M.
- No training game was cut (2,472 natural games). Of the 432 evaluation
  games 12 are cut at the 25,000-action cap, all greedy (1 at 3.2M, 11
  at 3.6M); none ends at zero. **Pooled sampled-and-greedy medians of
  this run are not comparable with the plain runs', which have no cut
  game; sampled and greedy play are read separately.**
- All 21 declared jobs completed. No kernel fault record on this boot.
- No smoke was run, as declared: the command differs from `U50`'s in
  the seed alone.
- Not a twin of any run.

## Stop rule

Return per training game over 0.8M to 1.2M: **253.9** (223 games,
standard error 8.4) against a bar of 125; `D60` 249.3, `B60` 286.5. Not
triggered.

## Test 1: does the unfrozen encoder stay usable?

| Stretch | Return per game | Highest earlier | Ratio |
|---|---:|---:|---:|
| 1.2M to 1.6M | 301.2 | 253.9 | 1.19 |
| 1.6M to 2.0M | 328.9 | 301.2 | 1.09 |
| 2.0M to 2.4M | 345.2 | 328.9 | 1.05 |
| 2.4M to 2.8M | 397.3 | 345.2 | 1.15 |
| 2.8M to 3.2M | 388.1 | 397.3 | 0.98 |
| 3.2M to 3.6M | 402.0 | 397.3 | 1.01 |

**Passes**, as on seed 5011: no stretch is more than 2.3% below an
earlier one and the level over 2.8M to 3.6M is above 300.

## Test 2: the level

| Band | Return per game, 2.8M to 3.6M | |
|---|---|---|
| Better | 426 or more | |
| Not separated | 396 to 426 | |
| Worse | below 396 | **394.8** (328 games, se 5.5) |

**Worse, by 1.2 points of a band edge, which is within one standard
error of the run's own level.** Against the recipe's 411.2 (`D60` and
`B60` pooled, 610 games, standard error 4.4) the difference is -16.4
with a standard error of 7.0. Marks: `D60` 412.2 (this run 17.3 below,
standard error 7.9), `B60` 410.3 (15.4 below, standard error 8.6), `S60`
420.8 (25.9 below), `U50` 382.6 (12.2 above, standard error 8.1). Late
training games past the first wall: 42 of 328 (`D60` 49 of 307, `B60`
52 of 303). Both readings on either side of the edge leave the recipe
unchanged.

## Training

Return per training game (standard error; games) by 400,000-action
stretch.

| Stretch | `U60` | `D60` | `B60` | Lives lost per 1,000 actions, `U60` / `D60` / `B60` | Points per action, `U60` / `D60` / `B60` |
|---|---|---|---|---|---|
| 0.0M | 12.3 (0.5; 882) | 6.6 | 8.6 | 8.86 / 12.80 / 11.44 | .028 / .021 / .025 |
| 0.4M | 133.8 (6.2; 284) | 109.3 | 176.2 | 2.82 / 2.87 / 2.49 | .095 / .079 / .110 |
| 0.8M | 253.9 (8.4; 223) | 249.3 | 286.5 | 2.25 / 2.22 / 2.06 | .143 / .140 / .147 |
| 1.2M | 301.2 (7.5; 207) | 306.9 | 324.8 | 2.08 / 1.97 / 1.92 | .158 / .152 / .158 |
| 1.6M | 328.9 (7.7; 197) | 337.6 | 335.3 | 1.96 / 1.87 / 1.84 | .162 / .157 / .156 |
| 2.0M | 345.2 (8.0; 187) | 347.8 | 348.7 | 1.86 / 1.76 / 1.83 | .162 / .155 / .158 |
| 2.4M | 397.3 (7.4; 164) | 405.6 | 376.2 | 1.66 / 1.55 / 1.63 | .164 / .156 / .157 |
| 2.8M | 388.1 (7.0; 169) | 405.7 | 414.2 | 1.67 / 1.54 / 1.52 | .162 / .156 / .154 |
| 3.2M | 402.0 (8.5; 159) | 418.9 | 406.4 | 1.62 / 1.50 / 1.53 | .162 / .157 / .155 |

- Through 2.8M the run is inside or just under the spread of the two
  plain runs of this seed; in the two late stretches it is below both
  (by 17.6 and 26.1, then by 16.9 and 4.4).
- **It scores faster and loses lives faster**: .162 to .164 points per
  action against .154 to .158 from 1.6M on, and 1.62 to 1.67 lives lost
  per 1,000 actions over 2.8M to 3.6M against 1.50 to 1.54. The deficit
  is shorter games.
- It first reaches 300 per game in the stretch from 1.2M, as the plain
  runs do.
- The slope over 2.4M to 3.6M is 3.2 per 400,000 actions (standard
  error 5.1).
- The standardized latent loss falls throughout (.096 over 0.8M to
  1.2M, .078 over 2.0M to 2.4M, .048 over 3.2M to 3.6M). The dynamics
  KL is 8.3 to 9.1 before the rate cut and 6.5 to 7.1 after (`D60` 5.9
  to 8.3 and 6.0 to 6.1); policy entropy is 2.41 to 2.48 nats late.

## The encoder, checkpoint by checkpoint

Each checkpoint's encoder on the 64,000 reference frames (single
frames, linear readouts; "ball share" is the share of the output's
variance that follows the ball's cell).

| Encoder | Effective dimensions | Ball x, px | Ball height, px | Paddle, px | Ball share, variance-weighted | Ball share, equal weight |
|---|---:|---:|---:|---:|---:|---:|
| untrained | 568 | 16.0 | 12.9 | 2.0 | .107 | .121 |
| 0.4M | 666 | 11.3 | 9.7 | 2.0 | .210 | .258 |
| 0.8M | 695 | 10.0 | 9.2 | 1.9 | .251 | .286 |
| 1.2M | 705 | 9.0 | 8.4 | 1.8 | .250 | .280 |
| 1.6M | 740 | 8.3 | 8.0 | 1.9 | .270 | .308 |
| 2.0M | 737 | 7.8 | 7.4 | 1.8 | .268 | .302 |
| 2.4M | 804 | 7.6 | 7.1 | 1.9 | .266 | .301 |
| 2.8M | 768 | 7.3 | 6.8 | 1.8 | .276 | .311 |
| 3.2M | 723 | 7.2 | 6.5 | 1.8 | .292 | .321 |
| 3.6M | 748 | 7.3 | 6.5 | 1.7 | .291 | .319 |
| `D60`, plain, at its 1.2M checkpoint | 311 | 8.1 | 6.9 | 1.7 | .364 | .305 |
| `U50` at 3.6M | 732 | 7.9 | 7.3 | 1.7 | .282 | .304 |

- **The two standardized encoders grow along one path whatever the
  seed**: ball x 9.0 px at 1.2M on both, 7.8 and 8.2 at 2.0M, and no
  concentration (662 to 804 effective dimensions on both). The plain
  encoders of the two seeds read 8.1 and 10.2 px at their freeze.
- At 1.2M, where the recipe freezes, this seed's plain encoder is the
  sharper one (8.1 px against 9.0). The standardized encoder passes it
  by 2.0M and ends at 7.3 px for the ball's x and 6.5 for its height,
  the sharpest single-frame readout of any encoder grown without the
  open-loop term.
- One action before the paddle row the single-frame landing relative to
  the paddle reads 9.5 to 11.5 px from 1.2M on (`D60` 8.0): no gain
  there, as on seed 5011.
- With the plain weighting the share of this encoder's variance that
  follows the ball is .29 against `D60`'s .36; with every dimension
  equal it is .32 against .31.

## Play

Three cohorts, 24 games per cell, first three games per stream, any
ending. Median (games past 432 of 72; cut games). The plain runs have
no cut game.

| Checkpoint | `U60` sampled | `U60` greedy | `D60` sampled | `D60` greedy | `B60` sampled | `B60` greedy |
|---|---|---|---|---|---|---|
| 2.8M | 413.5 (9; 0) | 421 (18; 0) | 420 (14) | 428 (31) | 415 (11) | 424.5 (23) |
| 3.2M | 409 (10; 0) | 394.5 (17; 1) | 421.5 (14) | 426 (26) | 404.5 (4) | 424 (21) |
| 3.6M | 410.5 (6; 0) | 398.5 (6; 11) | 418 (14) | 427.5 (25) | 424 (20) | 431 (34) |
| three checkpoints | 412 (25 of 216; 0) | 412.5 (41 of 216; 12) | 420 (42 of 216) | 428 (82 of 216) | 416 (35 of 216) | 425 (78 of 216) |

- **Sampled play** is below both plain runs over the three checkpoints:
  25 of 216 games past the wall against 42 and 35, 130 games at 400 or
  more against 156 and 144, means 401.0 / 393.3 / 370.5. No sampled
  game is cut; it serves within an action (longest wait 12 over 1,386
  lives).
- **Greedy play at 2.8M** is sound: 421 with 18 of 72 past the wall,
  one game at 864, no wait at any serve.
- **Greedy play at 3.2M and 3.6M stalls at the serve**, as `U50`'s did
  at the same two checkpoints. At 3.2M the median wait is 27 actions
  and 56 of 693 lives wait more than 100 (on LEFT, DOWNRIGHT and
  RIGHT; one game cut). At 3.6M 60 of 1,366 lives wait more than 100
  actions, on UP in .98 of the waiting, the longest 15,134 actions, and
  11 games reach the cap.
- Pooled by checkpoint (not comparable with the plain runs, see
  Checks): 417.5 / 405.5 / 408.5 with 27 / 27 / 12 of 144 past the wall
  (`D60` 424 / 423 / 424.5 with 45 / 40 / 39, `B60` 417 / 415.5 / 428
  with 34 / 25 / 54).

Balls returned (descents in brackets):

| | Wide | Narrow | Narrow, fastest |
|---|---|---|---|
| `U60` sampled, three checkpoints | .957 (10,093) | .883 (5,497) | .840 (2,795) |
| `U60` greedy at 2.8M | .965 (3,489) | .912 (2,712) | |
| `U60` greedy, three checkpoints | .953 (10,063) | .911 (6,548) | .883 (3,424) |
| `D60` sampled / greedy | .966 / .975 | .899 / .920 | |
| `U50` sampled / greedy | .954 / .941 | .887 / .907 | .840 / .877 |
| the gate's planner | .98 | .94 | .90 |

The two standardized runs return the ball at the same rates in sampled
play (.957 and .954 wide, .883 and .887 narrow), below `D60` on both
paddles. A move among the last two actions precedes .70 to .76 of wide
descents in sampled play.

## The state at 3.6M

Own-play dump (sampled, 64,000 rows).

| | `U60` | `D60` | `B60` | `U50` |
|---|---:|---:|---:|---:|
| Paddle, px | 2.8 | 2.3 | 2.6 | 2.9 |
| Ball x / height, px | 3.0 / 3.0 | 3.3 / 3.3 | 3.6 / 4.0 | 3.3 / 3.3 |
| Landing minus paddle, all / one action out, px | 7.1 / 5.3 | 7.6 / 6.3 | 7.3 / 6.1 | 7.8 / 6.1 |
| Descents lost | 144 of 1,900 | 107 of 1,879 | 106 of 1,973 | 125 of 1,880 |
| Critic AUC at contact / one action before | .85 / .67 | .88 / .73 | .89 / .71 | .88 / .68 |
| Value over the real per-life return | 1.87 | 1.49 | 1.33 | 1.50 |
| Correlation of value with the life's return | .63 | .75 | .71 | .77 |
| Policy entropy, total / between move classes, nats | 2.48 / .75 | 2.46 / .72 | 2.47 / .73 | 2.44 / .70 |

On its own play this state reads the ball and the landing relative to
the paddle more sharply than the other runs of the recipe (5.3 px one
action out; the others 6.1 to 6.3), and the agent loses a third more
balls than the plain runs in the same dump. Its critic is the least calibrated of
the four.

**The pinned reset probe, which shows the agent a scripted teacher's
play, swings between this run's checkpoints** (the 2.8M and 3.2M probes
were added post hoc):

| Checkpoint | `U60`: ball within 8 px | ball x / height / paddle, px | `U50`: ball within 8 px | ball x / height / paddle, px |
|---|---:|---|---:|---|
| 2.8M | .49 | 9.6 / 5.2 / 5.4 | .77 | 5.2 / 4.5 / 4.1 |
| 3.2M | .85 | 5.3 / 3.4 / 7.5 | .75 | 5.1 / 5.1 / 5.0 |
| 3.6M | .28 | 4.3 / 17.3 / 22.5 | .81 | 4.3 / 5.4 / 3.9 |

At 3.2M the probe's .85 is the highest of any 96x96 run (`D60` .78,
`B60` .80 at 3.6M); at 3.6M the readouts of the paddle and of the
ball's height do not carry from the fitting lanes to the test lanes
(the ridge penalty is chosen at the top of its range), while the same
checkpoint's state reads both to 3 px on its own play. Not explained.
One probe reading of this run is not a level.

## Reading

- **The standardized objective replaces the freeze on both seeds and
  does not beat the recipe.** Neither run collapses. On the seed whose
  plain encoder is weakest it trains 18.4 per game above the recipe
  (standard error 8.2); on the seed whose plain encoder is best, 16.4
  below (standard error 7.0). The two standardized runs are 12.2 apart
  (standard error 8.1). `U50`'s gain is read as the repair of a weak
  plain encoder, as the declaration set out for this outcome.
- **Sharper readouts again do not mean better play.** The standardized
  encoder ends sharper than the best plain one in a single frame, the
  state built on it is the sharpest of the recipe's runs on own play,
  and the agent loses lives faster than the plain runs from 1.2M on.
  The open-loop encoder
  ([`P60`](2026-11-30-breakout-openloop-encoder-full-run.md)) showed the
  same, and the transplanted runs the converse (worse readouts, better
  play).
- **Late greedy serve stalls go with these two runs.** Both stall at
  3.2M and 3.6M and at neither run's 2.8M checkpoint; the frozen
  recipe's runs stall at single checkpoints. The note in `U50`'s
  report, that its policy at the serve is as flat as `D50`'s, stands,
  and it did not predict this. With the probe's swings it points to a
  state that keeps moving late in an unfrozen run; that is a reading of
  two runs, not a test.
- Whether an encoder grown this way carries a higher level under a
  restarted agent has not been run; a sharper readout is not evidence
  for it.
- The gate is not met: 66 of 432 games pass the wall, 25 of 216 in
  sampled play.

## Limits

- One run on one seed, a development seed; the band edge is missed by
  1.2 points with a standard error of 5.5 on the run's own level.
- Two things differ from the recipe, the objective and the freeze.
- The reference is the pool of two runs of the recipe on this seed that
  are 2 apart late and up to 67 apart early; only 2.8M to 3.6M is read
  as a level.
- Pooled sampled-and-greedy medians include 12 cut greedy games.
- The two added probes and the comparison of serve stalls across runs
  are post hoc.
- The encoder readings use frames from seed 22003's play at 1.6M; every
  encoder reads the ball among and above the bricks poorly.
