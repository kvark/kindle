# `U13`, cut at 5.0M: a live encoder under the full recipe from nothing plays where seed 13007's frozen agents do and trains below them

Result of [the declaration](../experiments/2026-12-11-breakout-standardized-recipe-seed13007.md)
as amended for the cut run
([amendment](../experiments/2026-12-12-breakout-standardized-recipe-cut-run.md)).
Root `/x/Temp/kindle-breakout-acting-20261207`: run directory
`U13-cdp-std0p001-life-ratio16-96-nofreeze-lrdrop150k-acting150k-t010-u0-5200k-s13007`,
`queue-78.json` (training, 16:17 UTC December 11 to 03:14 UTC
December 12, cut by the host guard at action 5,002,216),
`queue-80-boot-smoke.json` and `queue-80.json` (48 cells, 05:28 to
06:26 UTC December 12, plain host guard, all 48 verdicts passed),
`averaged/U13-mean-4000k-5000k-6` and `averaged/H13-mean-4000k-5000k-6`,
readings in `analysis/report80.txt` (`scratch-scripts/report80.py`),
`analysis/*q80*`,
`analysis/train-returns-80.txt`, `analysis/learner-metrics-80.txt`,
`analysis/weight-walk-80.txt`, `analysis/pace-80.txt` and
`analysis/encoder-*-U13*`. No kernel fault on either boot. The
assistant's design; the user was not asked.

`U13` is the recipe from nothing on seed 13007 in one run, with the
standardized latent objective (`--cdp-scale-floor 0.001`) and no
freeze, no transplant: the encoder learns for the whole run. It is the
no-code precursor of a live encoder with an information-preserving
term. The run was cut 197,784 actions before its end; no declared
test can be read as declared, and every reading here is of the cut
run.

**Result.** Its agent, the mean of the six checkpoints from 4.0M
through 5.0M, passes the first wall in **137 of 288 own-play games
(median 431)** and 133 of 288 greedily on `H13`'s twelve cohorts.
Against both anchors of the amendment, `H13`'s seven-checkpoint 156
and its six-checkpoint 130 on the same cohorts, that is **not
separated**: by the declared meaning, the live encoder holds the
frozen recipe's level of this seed in one run of 5.0M actions where
`H13` used 6.4M, the recipe is not changed and `U13` is the reference
for changes to a live encoder's objective. In training it is lower:
448.8 per game over 2.4M to 5.0M against `H13`'s 468.7 (difference
19.9, standard error 6.9). Its averaged agent is under the gate's bars
(161 and 437) and the gate stays **not met**; no claim about the gate
follows from this run in any band.

## Tests

| Test | Bar | Reading on the cut run | Verdict |
|---|---|---|---|
| Stop rule 1: return per training game, 0.8M to 1.2M | 100 or more | 274.6 | clear |
| Stop rule 2: each 400,000-action stretch from 2.8M | 300 or more | 437.6 to 451.8 | clear |
| 1. Live encoder usable | no stretch from 1.2M more than 15% under the highest earlier one; 4.4M to 5.2M at 400 or more | at most 1.9% under; 465.8 over 4.4M to 5.0M | passes on the cut run |
| 2. Level in training, 4.4M to 5.2M against `H13`'s 490.5 | better 521 or more, worse 460 or less | 465.8 over 4.4M to 5.0M (201 games, standard error 9.9); `H13` 489.8 over the same actions | not better; not determined between not separated and worse (fixed in the amendment before any cell) |
| 3. Own play, games past 432 of 288, two anchors | width 24 | 137 against 156 and against `H13`'s six-checkpoint 130 | **not separated** on both: the reading |

Tests 1 and 2 were read before the amendment and are not
pre-declared readings. Predictions of the amendment: the smoke
reproduced (eight in ten), `H13`'s six-checkpoint count was **not**
within 12 of 156 (seven in ten that it would be), the anchors agreed
(eight in ten), the band was not separated (five in ten).

## Training

10.94 hours to the cut (39,399 seconds) at 127.0 actions per second,
130.7 without the eight pauses for another session's runs (1,135
seconds); the frozen recipe ran at 137.6 (`H13`) to 142.7 (`Q90`).
Peak 7,007 MiB. 2,845 training games, none cut.

| Stretch | `U13` per game | Past 432 | `H13` | `Q13` |
|---|---:|---:|---:|---:|
| 0 to 0.4M | 11.5 | 0% | 44.3 | 76.5 |
| 0.4M to 0.8M | 134.5 | 0% | 267.3 | 287.4 |
| 0.8M to 1.2M | 274.6 | 0% | 308.0 | 326.9 |
| 1.2M to 1.6M | 285.8 | 0% | 332.0 | 354.3 |
| 1.6M to 2.0M | 354.0 | 4% | 348.0 | 363.2 |
| 2.0M to 2.4M | 355.2 | 6% | 349.1 | 368.7 |
| 2.4M to 2.8M | 446.1 | 30% | 422.4 | 466.5 |
| 2.8M to 3.2M | 437.6 | 27% | 439.9 | 487.5 |
| 3.2M to 3.6M | 441.2 | 31% | 494.2 | 494.0 |
| 3.6M to 4.0M | 450.9 | 34% | 479.8 | 512.8 |
| 4.0M to 4.4M | 443.4 | 32% | 487.8 | 482.8 |
| 4.4M to 4.8M | 451.8 | 32% | 503.6 | 503.5 |
| 4.8M to 5.0M (65 games) | 495.0 | 40% | 478.8 (to 5.2M) | 500.0 (to 5.2M) |

`H13`'s column starts after its 1.2M actions of encoder growth
(`G13`), so at equal stretches `U13` has 1.2M fewer actions of
encoder. It is slower to start (first 100,000-action stretch at 300
per game: 1.3M to 1.4M), level with `H13` from 1.6M to 3.2M, and flat
at 437 to 452 from 2.4M while `H13` rises to 480 to 504. From 2.4M
its training games are its own play: 278 of 879 pass the wall (31.6%;
`H13` 35.4%), 70 of 201 over 4.4M to 5.0M (34.8%).

## Play

24 games per cell, `--life-loss-reset`, `H13`'s twelve cohorts.

| Agent | Play | Games | Past 432 | Median | Mean | At 864 | Lowest | Lives lost per 1,000 actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `U13` mean of six, 4.0M to 5.0M | own play | 288 | 137 (47.6%) | 431 | 501.1 | 7 | 99 | 1.45 |
| `U13` mean of six | greedy | 288 | 133 (46.2%) | 431 | 510.1 | 4 | 137 | 1.44 |
| `H13` mean of six, 4.0M to 5.0M (control) | own play | 288 | 130 (45.1%) | 431 | 508.1 | 14 | 97 | 1.41 |
| `H13` mean of seven, 4.0M to 5.2M (stored) | own play | 288 | 156 (54.2%) | 435 | 536.8 | 18 | 252 | 1.38 |
| `U13` at 5.0M | own play | 144 | 54 (37.5%) | 428 | 474.6 | 4 | 124 | 1.58 |
| `U13` mean of six | temperature 1 without the mix | 144 | 41 (28.5%) | 424 | 443.1 | 0 | 109 | 1.73 |

Halves of the cohorts in own play: 70 and 67 of 144 (`H13` six 65 and
65, seven 74 and 82). Pooled with greedy play: 270 of 576 (46.9%),
median 431 (`H13` 325, `Q13` 316). No game of any arm is cut; the
longest serve wait is 1 action in own play and 10 at temperature one.

| Balls returned | Wide | Wide, fastest | Narrow | Narrow, fastest | Reach 400 | Lives left at 400 | Actions per point, 410 to 432 | A move among the last two actions, wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `U13` mean, own play | .975 (14,946) | .94 | .930 (15,172) | .89 | .86 | 2.71 | 29.4 (se 1.7) | .73 |
| `U13` mean, greedy | .974 (14,593) | .94 | .932 (15,482) | .90 | .86 | 2.71 | 32.7 (se 1.8) | .73 |
| `H13` mean of six, own play | .976 (15,154) | .93 | .929 (15,320) | .88 | .82 | 2.82 | 30.9 (se 1.6) | .74 |
| `H13` mean of seven, own play | .978 (15,093) | .94 | .929 (15,640) | .89 | .85 | 2.91 | 28.8 (se 1.5) | .72 |

## Observations

- **The three agents of seed 13007 play alike.** `U13`'s mean and
  `H13`'s two means return the same balls (wide .975 to .978, narrow
  .929 to .930, fastest narrow .88 to .89), move as late before
  contact (.72 to .74 of wide descents), take 29 to 31 actions per
  point near the wall and lose 1.38 to 1.45 lives per 1,000 actions;
  the counts past the wall (130, 137, 156) are spread by about two
  standard errors.
- **Averaging helps with a moving encoder.** On the first six cohorts
  the mean passes the wall in 70 games against its 5.0M parent's 54
  (difference 16, standard error 8.3; `H13` gained 3, `Q13` 14), with
  fewer lives lost (1.45 against 1.58 per 1,000 actions) and a higher
  median (431 against 428).
- **The encoder moves little late and the mean sits inside the walk.**
  Relative distance between checkpoints 200,000 actions apart: actor
  .040 (`H13` .044), critic .028 (.033), world model without the
  encoder .085 (.139), encoder .022 (frozen in `H13`); the distance
  grows as a random walk's (lag four over lag one 2.0 to 2.4), and the
  six parents sit .016 to .034 from the mean in the encoder.
- **The live encoder keeps learning and stays spread out.** On the
  64,000 frames of every earlier encoder reading its single-frame
  linear readout of the ball's x improves from 9.9 px at 1.2M to 9.0
  at 2.4M and 7.6 at 5.0M (`G13` 8.4 and `D60` 8.0 at 1.2M), the
  ball's y from 8.9 to 6.7 px (`G13` 7.1); the paddle holds at 1.7 to
  1.8 px. Its variance is spread over about 700 to 780 effective
  dimensions (`G13` 215, `D60` 311), with 6 to 10 dimensions under
  1e-4 of the median variance (none in the two frozen encoders). By
  the reading rules a single-frame readout does not rank agents
  across ways of training; here the better readout did not give a
  better agent.
- Learner reports from 2.0M: the latent loss falls from .083 to .039
  (standardized scale, not comparable with `H13`'s .032 to .039), the
  dynamics KL from 8.8 to 5.6 (`H13` 4.8 to 5.5), the policy entropy
  in imagination is 2.33 to 2.46 nats (2.31 to 2.41) and the return
  scale 129 to 139 (131 to 139).
- At temperature one without the mix the mean passes the wall in 41
  of 144 games (`H13` 56, `Q13` 62).
- The amendment's control did not behave as expected: `H13`'s mean
  without its 5.2M checkpoint reads 26 games lower than with it. A
  [separate control](2026-12-12-breakout-mean-checkpoint-count-control.md)
  on three more runs found no general cost of dropping that checkpoint
  and readings of near-identical means that move by up to 31 games.

## Reading

The live encoder under the standardized objective neither collapsed
nor lifted seed 13007: its averaged agent plays where the frozen
agents of the seed play, with the same returns, timing and endgame,
and its training return sits about 20 per game under `H13`'s from
2.4M. Its encoder kept improving its single-frame ball readout
through 5.0M, and that did not show in play. As declared, the recipe
keeps the freeze and `U13` is the reference for a live encoder's
objective; the next change on a live encoder would need its own
declaration and code (an information-preserving term, a per-location
loss or a slow target). The gate stays **not met**.

## Limits

- A run cut at 96%: a six-checkpoint mean ending 200,000 actions
  early, a training window ending at 5.0M, and no 5.2M parent.
- One run on one seed; the objective, the freeze and the length all
  differ from `H13` at once.
- The cells ran on a new kernel and driver build (7.0.0-48); the boot
  smoke and one repeated cell are the only checks of that.
- The control of the substitution moved by 26 games, more than the
  amendment expected; the separate control puts single-mean readings'
  spread at up to 31 games, so "not separated" is the only reading
  this run can support.

## Disclosures

- The guard stopped training at 03:14:08 UTC December 12 with
  "kernel: probe timed out" (6.8 seconds), not a device fault. The
  disk was saturated: another session's model download and the
  assistant's read-only survey of `/x/Temp` for a cleanup the user
  had asked for (03:06 to 03:14 UTC). The assistant had read the rule
  against disk-heavy work beside a trainer as not covering a metadata
  survey; that reading was wrong and the rule now covers all disk
  work.
- Eight pauses for the Meganeura session's runs, 1,135 seconds in
  all, the unit frozen each time (listed in `AGENTS.md` at commit
  `010cdfca`); the cells were frozen once, 05:42:43 to 05:45:03 UTC
  December 12 (140 seconds), inside the twelfth cell.
- The host was rebooted at 04:54 UTC onto kernel 7.0.0-48. The boot
  smoke passed by content: `bootcheck80b.py` finds every non-timing
  number of the 32,768-action smoke and every tensor identical (134.7
  against 132.3 actions per second, 4,511 MiB both) and the repeated
  cell identical game for game (11 of 24 past the wall). The pinned
  `bootcheck80.py` printed "does not reproduce" because it compared
  file hashes and timing fields; checkpoint files of twin runs differ
  byte for byte while their tensors are equal.
- The 153 frozen-export weight files left by these cells and earlier
  ones (11.6 GiB) were deleted after each was verified against a kept file
  (`cleanup-20261212/` under the root).
