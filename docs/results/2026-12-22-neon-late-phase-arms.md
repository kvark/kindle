# 2026-12-22 — Two late-phase arms from `N27`: smaller steps do nothing, freezing the own encoder is undecided

[Declaration](../experiments/2026-12-22-neon-late-phase-arms.md). Both arms
continue `N27`'s 6.4M checkpoint for 1.3M actions with one setting changed and
are read from their final shadow-EMA checkpoint in sampled play (temperature
one, no mix) on `N27`'s twelve cohorts. `queue-29-arms.json` in root
`/x/Temp/kindle-neon-20261216`, December 22, 06:43 to 12:57 UTC; reader
`scratch-scripts/arms29.py`, which repeats `N27`'s stored row exactly.

**Neither arm reaches its bar** (1.74 lives lost per 1,000 actions between 300
and 431 points, with at least 135 games past the wall).

| Agent | Late-wall loss rate | Past 432 of 288 | Median | Halves | Mean | Verdict |
|---|---|---|---|---|---|---|
| `N27`, parent at 6.4M | 1.943 ± .068 | 135 | 431 | 72, 63 | 515.4 | reference |
| `L`, learning rates cut to a further quarter | 1.980 ± .073 | 129 | 429.5 | 65, 64 | 491.2 | **no effect** (above 1.85) |
| `F`, own encoder frozen | 1.817 ± .067 | 142 | 431.5 | 65, 77 | 523.3 | **undecided** (1.75 to 1.85) |

- **The late step size is not the limit.** A quarter of an already quartered
  rate leaves the level where it was.
- **`F` may help a little, and not enough.** It is .126 under the parent (1.3
  standard errors) and .163 under `L` (1.6). Even at face value it closes
  less than half of the distance to `E15`/`E17` (1.64 and 1.67).
- **In training the arms are alike:** 1.92 ± .06 (`L`) and 1.88 ± .06 (`F`)
  over the whole continuation. These are not comparable with `N27`'s 2.39:
  a restored agent acts with its EMA weights, a fresh one with the raw ones.

By the declaration the late phase is closed: the gap was there before 6.4M
actions and does not go away with settling.

## Checks
All 24 cells complete, 24 games each on the declared cohorts, no truncated
game; 75,001 updates per arm, no non-finite learner report; no GPU fault
record on the boot. One seed per arm, one parent, cohorts already used:
a development reading, not a gate reading.

## Next
Not yet measured: whether the training-code changes of December 16 to 19 cost
any of the level. `E15` and `E17` come from the build before them, every
`N` run from the build after, so the gap mixes the encoder with the code. The
control named here first was `E17`'s own command on the current build; a
smoke the same day made the code an unlikely cause, so the run also swaps in
`N27`'s encoder
([declaration](../experiments/2026-12-22-neon-encoder-as-donor.md)).
