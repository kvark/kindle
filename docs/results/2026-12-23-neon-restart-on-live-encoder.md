# 2026-12-23 — `R35`: a fresh agent on the run's own encoder, still learning, works by its bar

[Declaration](../experiments/2026-12-23-neon-restart-on-live-encoder.md).
`queue-33-R35.json` (training) and `queue-34-R35-eval.json` (24 cells) in root
`/x/Temp/kindle-neon-20261216`; reader `scratch-scripts/r35.py`, output
`analysis/r35.txt`. 5.2M actions in 12.0 hours, 324,977 updates, every learner
report finite, no GPU fault record, all cells complete, no truncated game.

`N27`'s training command with world, actor and critic from random
initialization and the encoder from `N27`'s own 1.2M checkpoint, never frozen.
Read from the single 5.2M checkpoint's shadow EMA in sampled play.

## Declared reading: the restart works
**328 of 576 games past 432 (56.9%), median 440.5**; the bar was 322, "no
effect" 302, the live agents' reference 290.

| Cohorts | Past 432 of 288 | Median | Halves | Late-wall loss rate |
|---|---|---|---|---|
| `queue-32`'s twelve | 172 | 442.5 | 81, 91 | 1.552 ± .059 |
| twelve no agent had used | **156** | 438 | 77, 79 | 1.633 ± .061 |

Other agents on `queue-32`'s twelve: `E17` 166, `K27` 160, `N27` 157, `N24`
143. Over 576 games each: `E17` 58.7%, `K27` 57.1%, **`R35` 56.9%**, `N27`
50.7%, `N24` 50.0%.

- Against `N24` and `N27` together (580 of 1,152) the difference is 6.6 points,
  2.6 standard errors; against `N27` alone 6.2 points, 2.1.
- `R35` is level with the frozen agents `K27` and `E17` (−.2 and −1.7 points,
  standard error 2.9).
- **The margin is six games, and the twelve new cohorts alone are five games
  under the gate's 161.** The two halves differ by 1.4 standard errors.

## Training agrees
Both runs collect data the same way, so their training games compare directly.

| Actions of the agent's own training | `R35` past 432 | Loss rate | `N27` past 432 | Loss rate |
|---|---|---|---|---|
| 2.8M to 3.2M | 47% | 1.90 | 33% | 2.50 |
| 3.2M to 3.6M | 45% | 1.82 | 28% | 2.34 |
| 3.6M to 4.0M | 45% | 1.76 | 39% | 2.30 |
| 4.0M to 4.4M | 32% | 2.03 | 30% | 2.40 |
| 4.4M to 4.8M | 46% | 1.80 | 31% | 2.44 |
| 4.8M to 5.2M | 49% | 1.72 | 39% | 2.33 |

`N27`'s last 1.2M actions, at the same total with the encoder's first phase
counted, read 28% to 40% and 2.28 to 2.50. `R35` loses fewer lives in every
window. The windows were not a declared test.

## What it means
A continuously learning encoder does not by itself cost the level: `R35`'s
never stood still. What `N27` lacks is an agent that started on an encoder that
could already see. This is one seed, and run-to-run spread is known only from
`N24`, `N25` and `N27` (123 to 145 of 288).

It is not a gate run: two processes joined by hand at 1.2M actions.

## Next
As declared, the restart goes into a single command from random
initialization: [`R37`](../experiments/2026-12-23-neon-single-command-restart.md).
