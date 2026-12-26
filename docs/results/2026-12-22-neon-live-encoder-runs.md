# 2026-12-22 — The `NEON-PLAN` runs: Pong and Boxing pass, a live encoder stays under the Breakout gate

Runs of December 16 to 20, designed and launched by a Gemini session under
[`NEON-PLAN.md`](../../NEON-PLAN.md), which stopped on its usage quota before
writing them up. Every count below was recomputed on December 22 from the
raw evaluation files (`neon_read.py`, `survival.py`, `trainloss.py` in
`scratch-scripts/` of the run root `/x/Temp/kindle-neon-20261216`): all cells
complete, 24 games each, no truncated game.

**The question:** can one run from random initialization, with an encoder
that is never frozen or transplanted, reach the Breakout gate from a single
checkpoint in DreamerV3's standard sampled play (temperature one, no mix)?
**So far no.** The best configuration passes the first wall in 47% of games;
the gate asks for 56% and `E15`/`E17` (frozen donor encoder, mean of seven
checkpoints) reach 62%. The gate met on December 13 stands on those two runs
and is not affected.

## Code changes the runs carry
Return normalizer with bias correction; the continuation head trained on 0/1
with the discount applied outside it; a safe KL without latent mix; a frozen
encoder that skips its backward pass (`ff4d56d5`). New options: spatial
predictor, variance/covariance regularizer on the encoder (VICReg), an EMA
target encoder, EMA copies of world and policy, a separate late encoder rate.
On December 22 the diff was reviewed for the discount (applied in both the
imagined and the replayed returns), the detached targets and the EMA paths;
no fault was found. **None of this was run with `E17`'s recipe**, so whether
the code changes alone move the level is not measured.

## Pong and Boxing: 24 of 24 wins each
400,000 actions, train ratio 32, 12m, 64x64, live encoder, one EMA
checkpoint, 24 sampled games on one held-out environment seed.

| Game | Mean | Median | Range | Wins | Earlier evidence |
|---|---|---|---|---|---|
| Pong (`pong02`, seed 19007) | 15.17 | 15 | 11 to 18 | 24/24 | greedy 15.21 on two learners; sampled passed one of two |
| Boxing (`boxing03`, seed 19013) | 97.04 | 98 | 87 to 100 | 24/24 | 76.8 and 79.2 |

One learner per game. The Pong mean is .17 over its bar of 15.

## Breakout: sampled play, twelve cohorts new to each agent

| Run | Seed | Actions | What changed | Past 432 of 288 | Median | Halves | At 864 |
|---|---|---|---|---|---|---|---|
| `N21` | 21011 | 5.2M | spatial predictor, VICReg over all locations, policy EMA only | 81 (28.1%) | 425 | 40, 41 | 0 |
| `N22` | 23003 | 5.2M | per-location VICReg, world and policy EMA, acting with the EMA | 86 (29.9%) | 421 | 51, 35 | 3 |
| `N23` | 25013 | 5.2M | the EMA only for evaluation | 114 (39.6%) | 428 | 56, 58 | 3 |
| `N24` | 27007 | 6.4M | EMA target encoder .002, VICReg .2/.01, longer EMA | 145 (50.3%) | 433 | 77, 68 | 10 |
| `N25` | 29009 | 8.0M | `N24` for longer | 123 (42.7%) | 431 | 68, 55 | 4 |
| `N26` | 31013 | 6.0M | late encoder rate a tenth, target EMA .0002, VICReg .05/.002 | 108 (37.5%) | 428 | 51, 57 | 2 |
| `N27` | 33017 | 6.4M | `N24` with own-play acting and the 1% actor mix | 135 (46.9%) | 431 | 72, 63 | 10 |

Bars: 161 games, median 437, each half 73. No run passes.

- **`N24`, `N25` and `N27` are one level, not a trend:** 403 of 864 games
  (46.6%). `N24`'s 145 is the upper end of that spread, and neither 1.6M more
  actions nor sharper data collection moved it.
- **The encoder no longer collapses.** All seven runs trained past 5M actions
  without the loss of play that a live encoder used to show after 2.2M.
- **The EMA replaces the seven-checkpoint mean:** `N24` 145 against 141 of
  288 on the same games. On `N23` the mean read 41 of 96 against 37.
- **Sharper play adds nothing.** `N27` at temperature .1 passes in 134 of 288
  (135 at one). Its first four cohorts had read 52 of 96 against 43; the
  other eight took that back. `N24` 51 against 50 of 96.

## Where the games are lost: survival late in the first wall
**Corrected December 23:** on common cohorts this gap is smaller, about 9%
pooled, and the rate is no steadier than the count
([comparison](2026-12-23-neon-fresh-cohort-comparison.md)).

Lives lost per 1,000 actions while the score is between 300 and 431, sampled
play, 288 games (Poisson standard errors .06 to .07):

| | `E15` | `E17` | `N24` | `N27` |
|---|---|---|---|---|
| Lives lost per 1,000 actions, 300 to 431 | 1.64 | 1.67 | 1.95 | 1.94 |
| Actions per point, 400 to 432 | 38.4 | 38.5 | 35.8 | 39.4 |
| Games that reach 400 | 260 | 250 | 254 | 254 |

The live-encoder agents score as fast and arrive as often; they lose the ball
about 17% more often there. The rate separates agents more steadily than the
count of games past the wall.

The raw agent's rate during training, 4.4M to 5.2M, all with own-play acting:

| Encoder | Runs | Lives lost per 1,000 actions |
|---|---|---|
| `D60`'s, frozen | `E15`, `E17`, `Q90`, `Q13`, `T80`, `T50` | 1.86, 1.87, 2.00, 1.76, 1.82, 1.81 |
| own, frozen | `H13` | 2.12 |
| own, live, code before December 16 | `U13` | 2.23 |
| own, live | `N27` | 2.39 (2.30 over its last 0.8M) |

`N27` has been flat since 3.6M actions. `U13` sits near it on the older code,
which makes the code changes an unlikely main cause; one run per row does not
settle it.

## Limits
One seed per configuration, several settings changed in most steps, and each
step chosen after reading the last. Averages with `E15`/`E17` differ in
encoder, averaging, code and seed at once.

## Next
Two arms continue `N27`'s 6.4M checkpoint, one with a further learning-rate
cut and one with its own encoder frozen
([declaration](../experiments/2026-12-22-neon-late-phase-arms.md),
[read](2026-12-22-neon-late-phase-arms.md): neither reaches its bar).
Pixel reconstruction, `NEON-PLAN.md`'s Track A and declared on December 16 as
the comparison for the Breakout screen, was never run.
