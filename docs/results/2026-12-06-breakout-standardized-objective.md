# The standardized latent objective keeps an unfrozen encoder usable and trains at 382.6 per game on seed 5011 against the frozen recipe's 364.2; greedy play stalls at the serve late in the run

Result of [the declaration](../experiments/2026-12-05-breakout-standardized-objective.md).
`U50` is [`D50`](2026-11-23-breakout-learning-rate-drop-seed5011.md)'s
command on held-out seed 5011 with `--encoder-freeze-update 75000`
removed and `--replay-compact --cdp-scale-floor 0.001` added: the
centered latent objective with every dimension divided by its batch
deviation, the encoder trained to the end, learning rates cut to a
quarter from 2.4M, 3.6M actions. Root
`/x/Temp/kindle-breakout-standardized-20261205`, `queue-54-smoke.json`
then `queue-55.json` (21 jobs; training 22:51 UTC December 5 to 13:24
UTC December 6: 456 minutes of running at 131.5 actions per second and
416 minutes frozen in four pauses; peak 6.84 GiB; cells to 14:15 UTC;
no kernel fault). Readings in `analysis/` under the root
(`U50-train-returns.txt`, `U50-train-stretches.txt`,
`U50-cells-pooled.txt`, `U50-cells-three.txt`,
`U50-return-rates-pooled.txt`, `serve-delay-pooled-U50.txt`,
`encoder-readout-U50-*.txt`, `encoder-variance-spectrum-U50.txt`;
`scratch-scripts/train_returns55.py`, `replay55.sh`, `encoder_u50.sh`,
`pool_rates55.py`). The assistant's design; the user was not asked.

**Result: the stop rule does not trigger, test 1 passes and test 2
lands in the "better" band by 1.6 points.** With the encoder never
frozen the run rises through every stretch but one, and trains at
382.6 per game over 2.8M to 3.6M (330 games, standard error 5.9)
against `D50`'s 364.2: 18.4 higher (standard error 8.2). The encoder's
output does not concentrate (732 effective dimensions at 3.6M against
233 for this seed's plain encoder), and its single-frame ball readout
improves to 7.9 px, the level of the best plain encoder. Sampled play
at the three late checkpoints has medians of 403.5 to 407 (`D50` 380.5
to 396.5). **Greedy play is sound at 2.8M and stalls at the serve at
3.2M and 3.6M** (25 of 216 greedy games cut at the action cap, 39 under
100 points). The run stays 16.7 below this seed restarted on its own
mature encoder (`S50`, 399.3) and 42.5 below it on the best seed's
encoder (`X50`, 425.1). The gate is not met.

## Checks

- The header records seed 5011, no encoder freeze, the scale floor
  .001, the byte replay, the learning-rate cut at update 150,000 by
  .25, and the future head `continuous-standardized-cosine-v1`.
- The encoder kept training: none of its 12 tensors is equal between
  the 1.2M checkpoint and those at 1.6M, 2.4M and 3.6M.
- The smoke passed its four bars before the launch (1,001 updates with
  finite losses, latent loss .98 to .30, 136.9 actions per second, peak
  3.78 GiB).
- No training game was cut (2,442 natural games). Of the 432 evaluation
  games, 25 are cut at the 25,000-action cap, all greedy (4 at 3.2M, 21
  at 3.6M); none ends at zero. **Pooled sampled-and-greedy medians of
  this run are not comparable with `D50`'s, which has no cut game;
  sampled and greedy play are read separately below.**
- All 21 declared jobs completed. No kernel fault record on this boot.
- Not a twin of any run: the objective differs from the first update.

## Stop rule

Return per training game over 0.8M to 1.2M: **205.8** (236 games,
standard error 7.8) against a bar of 80; `D50` 159.8. Not triggered.

## Test 1: does the unfrozen encoder stay usable?

Pass: from 1.2M on no 400,000-action stretch more than 15% below the
highest earlier one, and 300 or more over 2.8M to 3.6M.

| Stretch | Return per game | Highest earlier | Ratio |
|---|---:|---:|---:|
| 1.2M to 1.6M | 294.4 | 205.8 | 1.43 |
| 1.6M to 2.0M | 317.4 | 294.4 | 1.08 |
| 2.0M to 2.4M | 332.2 | 317.4 | 1.05 |
| 2.4M to 2.8M | 378.5 | 332.2 | 1.14 |
| 2.8M to 3.2M | 376.9 | 378.5 | 1.00 |
| 3.2M to 3.6M | 388.1 | 378.5 | 1.03 |

**Passes.** No stretch is below an earlier one by more than half a
percent, and the level over 2.8M to 3.6M is 382.6. On the plain
objective the unfrozen run on seed 22003 fell from 264 per training
game to 50 after 2.2M.

## Test 2: the level

| Band | Return per game, 2.8M to 3.6M | |
|---|---|---|
| Better | 381 or more | **382.6** (330 games, se 5.9) |
| Not separated | 348 to 381 | |
| Worse | below 348 | |

**Better, by 1.6 points of a band edge whose own uncertainty is 5.9.**
Against `D50`'s 364.2 (346 games, standard error 5.6) the difference is
+18.4 with a standard error of 8.2. Marks: `S50` 399.3 (this run is
16.7 below, standard error 8.1), `X50` 425.1 (42.5 below, standard
error 9.1). Late training games past the first wall: 29 of 330 (`D50`
25 of 346, `S50` 38 of 321, `X50` 66 of 292).

## Training

Return per training game (standard error; games) by 400,000-action
stretch.

| Stretch | `U50` | `D50` | `S50` | Lives lost per 1,000 actions, `U50` / `D50` | Points per action, `U50` / `D50` |
|---|---|---|---|---|---|
| 0.0M | 12.2 (0.4; 835) | 12.2 | 31.4 | 8.39 / 8.24 | .026 / .025 |
| 0.4M | 105.6 (5.0; 285) | 70.6 | 179.0 | 2.85 / 3.10 | .076 / .055 |
| 0.8M | 205.8 (7.8; 236) | 159.8 | 264.8 | 2.35 / 2.56 | .123 / .104 |
| 1.2M | 294.4 (8.3; 204) | 232.3 | 295.4 | 2.04 / 2.29 | .152 / .132 |
| 1.6M | 317.4 (8.2; 194) | 265.6 | 329.3 | 1.95 / 2.16 | .154 / .144 |
| 2.0M | 332.2 (7.8; 192) | 301.6 | 344.8 | 1.91 / 2.03 | .159 / .153 |
| 2.4M | 378.5 (6.8; 166) | 344.6 | 378.5 | 1.66 / 1.82 | .158 / .157 |
| 2.8M | 376.9 (9.8; 162) | 355.1 | 402.9 | 1.65 / 1.75 | .156 / .156 |
| 3.2M | 388.1 (6.8; 168) | 373.6 | 395.7 | 1.66 / 1.71 | .161 / .159 |

- The run is ahead of `D50` in every stretch from 0.4M, by 31 to 62 per
  game through 2.4M and by 15 to 34 after the rate cut. It first
  reaches 300 per game in the stretch from 1.6M (`D50` from 2.0M).
- From 1.2M to 2.8M it tracks `S50`, a restart on a mature frozen
  encoder, within 13 per game; it is 26 behind `S50` in the 2.8M
  stretch and 8 in the last.
- The late gain over `D50` is longer games, not faster scoring: 1.65
  lives lost per 1,000 actions against 1.71 to 1.75, at equal points
  per action. Every earlier gain had the same shape.
- The slope over 2.4M to 3.6M is 5.8 per 400,000 actions (standard
  error 5.2).
- The standardized latent loss (its own scale, not comparable with the
  plain loss) falls throughout: .094 over 0.8M to 1.2M, .078 over 2.0M
  to 2.4M, .052 over 3.2M to 3.6M. From 0.4M on the dynamics KL is 7.3
  to 8.5 (`D50` 5.9 to 7.8); policy entropy is 2.39 to 2.43 nats late.

## The encoder, checkpoint by checkpoint

The declared observation: each checkpoint's encoder on the same 64,000
reference frames as every earlier encoder reading (single frames,
linear readouts; "ball share" is the share of the output's variance
that follows the ball's cell).

| Encoder | Effective dimensions | Ball x, px | Ball height, px | Paddle, px | Ball share, variance-weighted | Ball share, equal weight |
|---|---:|---:|---:|---:|---:|---:|
| untrained | 622 | 17.0 | 12.8 | 2.2 | .112 | .125 |
| 0.4M | 662 | 12.0 | 10.0 | 1.9 | .189 | .234 |
| 0.8M | 694 | 9.9 | 8.9 | 1.9 | .231 | .268 |
| 1.2M | 726 | 9.0 | 8.5 | 1.9 | .240 | .276 |
| 1.6M | 714 | 8.3 | 7.7 | 1.8 | .256 | .286 |
| 2.0M | 723 | 8.2 | 7.9 | 1.8 | .256 | .291 |
| 2.4M | 702 | 8.0 | 7.3 | 1.8 | .264 | .297 |
| 2.8M | 663 | 8.1 | 7.5 | 1.7 | .291 | .302 |
| 3.2M | 706 | 7.9 | 7.4 | 1.8 | .294 | .302 |
| 3.6M | 732 | 7.9 | 7.3 | 1.7 | .282 | .304 |
| `D50`, plain, frozen at 1.2M | 233 | 10.2 | 8.5 | 1.8 | .172 | .259 |
| `D60`, plain, frozen at 1.2M | 323 | 8.0 | 6.8 | 1.7 | .363 | .305 |

- **The output does not concentrate.** The effective number of
  dimensions stays between 662 and 732 from 0.4M to 3.6M. On the plain
  objective seed 22003 went from 354 to 55 between 0.8M and 1.2M and
  this seed stood at 240 at 1.2M.
- **The readout keeps improving after 1.2M**, where the recipe freezes:
  ball x 9.0 px at 1.2M, 8.0 at 2.4M, 7.9 at 3.6M, level from about
  2.4M. At 3.6M it reads the ball's x as well as `D60`'s encoder, the
  best plain one, and the ball's height worse (7.3 against 6.8).
- One action before the paddle row the single-frame landing minus
  paddle reads 8.5, 8.0 and 10.7 px at 1.2M, 2.4M and 3.6M (`D50` 8.9,
  `D60` 8.0): no gain there, and the last point is worse.
- A sharper readout is not read as a better encoder
  ([`P60`](2026-11-30-breakout-openloop-encoder-full-run.md)); whether
  this encoder carries a higher level under a restarted agent has not
  been run.

## Play

Three cohorts, 24 games per cell, first three games per stream, any
ending. Median (games past 432 of 72; cut games).

| Checkpoint | `U50` sampled | `U50` greedy | `D50` sampled | `D50` greedy |
|---|---|---|---|---|
| 2.8M | 405 (3; 0) | 415 (16; 0) | 380.5 (1; 0) | 400.5 (10; 0) |
| 3.2M | 407 (6; 0) | 352.5 (8; 4) | 396.5 (4; 0) | 414.5 (13; 0) |
| 3.6M | 403.5 (7; 0) | 345 (1; 21) | 393 (6; 0) | 414 (16; 0) |
| three checkpoints | 404.5 (16 of 216; 0) | 381 (25 of 216; 25) | (11 of 216; 0) | (39 of 216; 0) |

- **Sampled play** is above `D50`'s at every checkpoint in the median
  and in the mean at two of three (384.3 / 362.1 / 398.3 against 343.6
  / 373.4 / 359.9); 125 of 216 sampled games reach 400 (`D50` 90). No
  sampled game is cut; four end under 100. It serves at once (median
  wait 1 action, longest 10, over 1,332 lives).
- **Greedy play at 2.8M** is the run's best point: 415 with 16 of 72
  past the wall, 49 at 400 or more, best 851, no game cut or under 100,
  a median serve wait of 1 action (2 of 464 lives wait more than 100).
- **Greedy play at 3.2M and 3.6M stalls at the serve.** The median wait
  before a serve is 40 and 49 actions, and 224 of 1,109 and 260 of
  1,063 lives wait more than 100 actions (longest 18,467) on LEFT or
  RIGHT, which do not serve. 4 and 21 games reach the action cap (the
  21 at 3.6M hold 362 to 431 points, most of the first wall cleared),
  and 17 and 22 games end under 100 points. Sampled play of the same
  checkpoints does not stall. `D50`'s greedy play served without delay
  at all three checkpoints; this failure is the one seen on `F50` at
  1.6M and 2.8M, `R60` at 2.8M and `S60` at 3.6M.
- Pooled by checkpoint (not comparable with `D50`, see Checks): 410.5 /
  392.5 / 384 with 19 / 14 / 8 of 144 past the wall.

Balls returned (descents in brackets):

| | Wide | Narrow | Narrow, fastest |
|---|---|---|---|
| `U50` sampled, three checkpoints | .954 (10,790) | .887 (5,181) | .840 (2,624) |
| `U50` greedy at 2.8M | .965 (3,924) | .907 (2,409) | |
| `U50` greedy, three checkpoints | .941 (10,124) | .907 (4,641) | .877 (2,595) |
| `D50` sampled / greedy | .953 / .966 | .864 / .882 | |
| the gate's planner | .98 | .94 | .90 |

Sampled play gains on the narrow paddle (.887 against .864) and not on
the wide one. A move among the last two actions precedes .76 to .78 of
wide descents in sampled play (`D50` .73 to .79): the late, moving
paddle is unchanged.

## The state at 3.6M

Own-play dump (sampled, 64,000 rows) and the reset probe.

| | `U50` | `D50` | `S50` | `D60` |
|---|---:|---:|---:|---:|
| Paddle, px | 2.9 | 3.1 | 3.8 | 2.3 |
| Ball x / height, px | 3.3 / 3.3 | 4.6 / 4.1 | 5.0 / 4.6 | 3.3 / 3.3 |
| Landing minus paddle, all / one action out, px | 7.8 / 6.1 | 8.9 / 7.2 | 10.9 / 9.4 | / 6.3 |
| Probe: ball within 4 / 8 px | .44 / .81 | .29 / .64 | | |
| Descents lost | 125 of 1,880 | 134 of 1,844 | | |
| Critic AUC at contact / one action before | .88 / .68 | .86 / .70 | | |
| Value over the real per-life return | 1.50 | 1.77 | | |
| Policy entropy, total / between move classes, nats | 2.44 / .70 | 2.54 / .78 | | |

The state reads the ball as sharply as `D60`'s, and the probe's .81
within 8 px is the highest of any 96x96 run (`B60` .80, `D60` .78; the
1:1-input run `A60` read .85). The critic still prices a lost
ball only at contact, and the value's correlation with the life's real
return is .77 (`D50` .60).

## Post hoc: the policy at the serve

Read on CPU after the report's first version, from sixteen own-play
dumps of sampled play (`analysis/serve-policy-dumps.txt`,
`scratch-scripts/serve_policy.py`). A row waits for the serve when the
ball is not on screen and no serving action has been taken since it
left; nine of the 18 actions serve, so a uniform policy puts .50 of its
mass on serving.

| Dump | Waiting rows | Mass on serving actions | Top action does not serve | Top action's mass | Greedy play at that checkpoint |
|---|---:|---:|---:|---:|---|
| `U50` 3.6M | 304 | .47 | .75 | .19 | stalls (21 of 72 cut) |
| `D50` 3.6M | 315 | .45 | .76 | .11 | serves |
| `S50` 3.6M | 235 | .59 | .17 | .26 | serves |
| `X50` 3.6M | 183 | .70 | .17 | .39 | serves |
| `L50` 5.2M | 126 | .79 | .02 | .49 | serves |
| `D60` 3.6M | 219 | .54 | .21 | .15 | serves |
| `B60` 3.6M | 218 | .59 | .31 | .17 | serves |
| `R60` 3.6M | 242 | .49 | .61 | .18 | serves |
| `S60` 3.6M | 269 | .44 | .61 | .24 | stalls (6 of 72 cut) |
| `L60` 5.2M / 6.34M | 189 / 207 | .67 / .60 | .12 / .25 | .28 / .22 | serves |
| `F50` 2.8M | 306 | .45 | .95 | .16 | stalls (22 of 72) |

- **No learner has learned to serve decisively.** Over the sixteen
  dumps the mass on the nine serving actions is .44 to .79 and the top
  action holds .11 to .49 of the mass (.64 in `N60`, trained with the
  entropy cut). Sampled play serves within an action or two at that
  mass; greedy play's serve is the highest point of a nearly flat
  distribution.
- `U50`'s policy at the serve is no flatter than `D50`'s (.47 against
  .45, the top action not serving in .75 and .76 of waiting rows), and
  `D50`'s greedy play served. The reading gives no sign that the
  objective or the unfrozen encoder makes the serve worse.
- The sampled dump does not say which checkpoints stall in greedy play:
  `D50` and `R60` at 3.6M have a non-serving top action in .61 to .76
  of waiting rows and served. Greedy play waits in states its own
  argmax moved it to. Whether it stalls where the top action stops
  changing the scene (NOOP, or LEFT with the paddle at the wall) was
  not checked.
- Added after [`U60`](2026-12-06-breakout-standardized-objective-seed6007.md),
  the same command on seed 6007: its greedy play stalls at the same two
  checkpoints (3.2M and 3.6M) and not at 2.8M, so late greedy serve
  stalls go with the two unfrozen standardized runs even though this
  reading of the sampled policy does not show why.

## The pauses

The training unit was frozen four times at the request of another
project's session for its benchmarks on the card (23:31 to 01:54,
02:27 to 03:59, 05:33 to 07:15 and 07:30 to 08:50 UTC; 416 minutes in
all), each time thawed on that session's release. The guard's training
limit (62,000 seconds of wall-clock time) left room for all four; the
run ended 2.7 hours inside it. After each thaw the trainer ran at 129
to 134 actions per second. No kernel fault line appeared.

## Reading

- **The standardized objective removes the need for the freeze on this
  seed.** The variance concentration that the December 5 readings
  pointed at does not happen, the encoder trains for 3.6M actions
  without the collapse the plain objective showed, and the level is 18
  per training game above the frozen recipe's.
- **The gain is small beside what the encoder is worth.** The same seed
  restarted on its own mature plain encoder trains 17 higher than this
  run, and on the best seed's encoder 42 higher. The standardized
  objective grew an encoder that reads the ball as sharply as the best
  plain one, and the agent that grew it did not reach the level of an
  agent started on a finished encoder.
- **Greedy play is worse than the frozen recipe's late in the run.**
  The serve stall is a known failure of greedy play with 18 actions;
  here it grows from none at 2.8M to a third of the games at 3.6M.
  Whether the unfrozen encoder or the objective has a part in that is
  not known; the policy at the serve is as flat on the frozen recipe
  (see the post hoc section). Sampled play, which training returns
  measure, is not affected.
- By the declaration the "better" band leads to the same command on
  seed 6007 (reference 411.2), to be declared separately. The margin of
  1.6 points does not make that reading safe on its own: a second seed
  is what decides whether the recipe changes.
- The gate is not met: sampled play passes the wall in 16 of 216 games.

## Limits

- One run on one seed, a development use of the held-out seed. The
  "better" band is entered by 1.6 points with a standard error of 5.9
  on the run's own level.
- Two things differ from `D50`, the objective and the freeze; the run
  does not say which carries the gain. The frozen variant of the
  standardized objective is not run.
- There is no unfrozen plain run of this seed past 1.2M; the collapse
  it is compared with is seed 22003's.
- Early returns of one configuration differ by up to 55 per game
  between runs; the lead over `D50` before 2.8M is not read as a level.
- Pooled sampled-and-greedy medians include 25 cut greedy games and are
  not comparable with runs that have none.
- The encoder readings use frames from seed 22003's play at 1.6M; the
  ball among and above the bricks is read poorly by every encoder.
