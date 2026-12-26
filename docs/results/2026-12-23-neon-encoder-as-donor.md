# 2026-12-23 — `K27`: with the live run's encoder as donor the reading falls between the bars

[Declaration](../experiments/2026-12-22-neon-encoder-as-donor.md). `E17`'s
training command, seed 17011, with one argument changed: the frozen encoder
is `N27`'s from 6.4M actions in place of `D60`'s. The agent is the mean of the
seven checkpoints from 4.0M to 5.2M, in sampled play (temperature one, no mix)
on `E17`'s twelve cohorts. `queue-30-K27.json` and `queue-31-K27-eval.json` in
root `/x/Temp/kindle-neon-20261216`; reader `scratch-scripts/k27.py`.

**Undecided by the declared bars.** The late-wall loss rate is 1.793: over the
1.77 that would clear the encoder, under the 1.86 that would blame it.

| Agent | Late-wall loss rate | Past 432 of 288 | Median | Halves | Mean |
|---|---|---|---|---|---|
| `E17` (`D60`'s encoder), same cohorts | 1.666 ± .063 | 172 | 456.5 | 86, 86 | 542.7 |
| **`K27`** (`N27`'s encoder) | **1.793 ± .066** | **169** | **458** | 82, 87 | 552.3 |
| `N27` itself (own cohorts) | 1.943 ± .068 | 135 | 431 | 72, 63 | 515.4 |

- **The two measures disagree.** By games past the wall, median and mean,
  `K27` is `E17`'s equal; by the loss rate it is .127 above `E17` (1.4
  standard errors) and .150 under `N27` (1.6).
- **The raw agent in training sides with the rate:** 2.16 ± .08 over 4.4M to
  5.2M, outside the six `D60` runs (1.76 to 2.00) and near `H13` (2.12, own
  frozen encoder). Declared as secondary, not deciding.
- **`N27`'s encoder supports a much better agent than `N27`:** 34 games more,
  on different cohorts. What `N27` lacks is therefore not only in its encoder.

`K27` meets the gate's numbers (161, 437, 73 per half), but does not count for
any gate: a frozen donor encoder, and cohorts `E17` had already used.

## Checks
Initial encoder equal to `N27`'s in all 12 tensors, no other world weight
shared; 324,978 updates; 12 cells of 24 games, no truncated game; no GPU fault
record. Training took 11.3 hours (128 actions per second; `E17` 10.0).

## Next
The same four agents (`K27`, `E17`, `N27`, `N24`) on twelve cohorts none has
used ([declaration](../experiments/2026-12-23-neon-fresh-cohort-comparison.md)).
This reading stays undecided whatever that one says
([read](2026-12-23-neon-fresh-cohort-comparison.md): `K27` 160, `E17` 166).
