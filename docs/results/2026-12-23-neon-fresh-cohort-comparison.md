# 2026-12-23 — Four agents on the same never-used cohorts: `K27` misses by one game, and the gap is smaller than first read

[Declaration](../experiments/2026-12-23-neon-fresh-cohort-comparison.md).
`queue-32-fresh-cohorts.json` in root `/x/Temp/kindle-neon-20261216`; reader
`scratch-scripts/fresh32.py`. Sampled play (temperature one, no mix), 24 games
on each of twelve cohorts no agent had used; 48 cells complete, no truncated
game, no GPU fault record.

| Agent | Encoder | Past 432 of 288 | Median | Halves | Late-wall loss rate |
|---|---|---|---|---|---|
| `E17` | `D60`'s, frozen | 166 | 442 | 86, 80 | 1.783 ± .067 |
| `K27` | `N27`'s at 6.4M, frozen | **160** | 445 | 86, 74 | 1.846 ± .067 |
| `N27` | own, live | 157 | 439.5 | 79, 78 | 1.817 ± .066 |
| `N24` | own, live | 143 | 431 | 76, 67 | 1.828 ± .064 |

**Declared test 1: `K27` does not hold the gate's level**, one game under
161. `N27` and `N24` are under it as well. `E17` meets all the gate's numbers
on a second set of never-used cohorts.

## Pooled with each agent's earlier twelve cohorts

| Agent | Past 432 of 576 | Median | Late-wall loss rate |
|---|---|---|---|
| `E17` | 338 (58.7%) | 449.5 | 1.723 ± .046 |
| `K27` | 329 (57.1%) | 454 | 1.819 ± .047 |
| `N27` | 292 (50.7%) | 433.5 | 1.880 ± .047 |
| `N24` | 288 (50.0%) | 432.5 | 1.884 ± .047 |

Cohorts add no spread of their own (chi-square per degree of freedom .81 to
1.14 per agent; .95 across the four on the common cohorts), so pooling is
fair and the movement between readings is game noise.

- **The live-encoder gap is real:** 58.7% against 50.3% for `N24` and `N27`
  together, 3.3 standard errors.
- **`N27`'s encoder is not visibly worse than `D60`'s:** `K27` and `E17`
  differ by 1.6 points, half a standard error.
- **Most of the gap sits between `K27` and `N27`:** 6.8 points, 2.7 standard
  errors, with the same encoder. `K27` differs in starting fresh on a mature
  encoder and in that encoder standing still. Freezing alone, without the
  fresh start, had read 142 against 135 (`F`).

## Correction
The [report of December 22](2026-12-22-neon-live-encoder-runs.md) says the
live agents lose about 17% more lives late in the wall and that this rate
separates agents more steadily than the count. On the common cohorts the four
rates lie within one standard error of each other. Pooled, the live agents are
9% above `E17` (2.8 standard errors), no sharper than the count. The count
past the wall is the primary measure again, over 24 cohorts where a decision
hangs on it: at a true 56%, 288 games clear the bar of 161 about half the time.

## Next
The declaration named the encoder's objective as the next lever if `K27` did
not hold. **That rule is not followed.** The verdict stands, but the estimates
above leave the encoder's content 1.6 points to win and the fresh start on a
moving encoder up to 6.8. The next run is
[`R35`](../experiments/2026-12-23-neon-restart-on-live-encoder.md).
