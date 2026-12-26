# 2026-12-26 — `FW47`: second seed of unassisted `NEON-PLAN` Freeway passes 48/48 (two-seed 96/96)

[Declaration](../experiments/2026-12-26-neon-freeway-second-seed.md).
`queue-46-freeway-FW47.json` (training) and `queue-47-freeway-FW47-eval.json`
(48 sampled games across two never-used cohorts) in root
`/x/Temp/kindle-neon-20261216`; reader `scratch-scripts/read_game.py`, output
`analysis/fw47.txt`.

500,000 actions in 103.2 minutes (80.8 actions/s) on never-used seed `43019`,
62,454 updates, identical command to [`FW43`](2026-12-26-neon-freeway.md):
`12m/64x64/R32`, live unfrozen spatial CDP encoder with EMA target (`0.002`)
and temporal-delta VICReg (`0.2 / 0.01`), paired shadow world+policy EMA
(`0.0005`), and domain-general action-effects disagreement
(`--disagreement-scale 1.0`). **Zero action-override aid, zero teacher, zero
encoder freeze, zero offline averaging.** All 62,454 learner reports finite, 0
truncations, 0 GPU fault records.

## Declared readings (single `500000` shadow-EMA checkpoint, sampled play `T=1.0, unimix=0.0`)

| Run / Cohort | Games | Mean | Median | Range | ≥ 25 crossings | Truncations |
|---|---:|---:|---:|---|---:|---:|
| `FW47` `4002103001` | 24 | **31.17** | 31.00 | 29–32 | **24/24 (100%)** | 0 |
| `FW47` `4002104001` | 24 | **31.12** | 31.00 | 30–32 | **24/24 (100%)** | 0 |
| **`FW47` pooled** | **48** | **31.15 ± 0.12** | **31.00** | **29–32** | **48/48 (100%)** | **0** |
| `FW43` pooled (`43003`) | 48 | **30.42 ± 0.09** | 30.50 | 29–31 | **48/48 (100%)** | 0 |
| **`FW43 + FW47` combined** | **96** | **30.78** | **31.00** | **29–32** | **96/96 (100%)** | **0** |

Gate (mean ≥ 25.0, ≥ 90% reaching 25, 0 truncations): **met on two never-used
seeds unassisted** (Always-UP baseline: 21.67, 0/24; prior October 25 retained
Freeway runs required a 5% persistent-uniform 16-action override aid to pass
two seeds reliably).

## Training curve (50k-action windows, 240 natural episodes)

| Window | Episodes | Mean | Median | Max |
|---|---:|---:|---:|---:|
| 0k–50k | 24 | 0.58 | 0.00 | 2.0 |
| 50k–100k | 24 | 0.00 | 0.00 | 0.0 |
| 100k–150k | 24 | 0.33 | 0.00 | 1.0 |
| 150k–200k | 24 | 0.96 | 1.00 | 1.0 |
| 200k–250k | 24 | 2.17 | 2.00 | 3.0 |
| 250k–300k | 24 | 3.29 | 4.00 | 4.0 |
| 300k–350k | 24 | 4.00 | 4.00 | 5.0 |
| 350k–400k | 24 | 19.71 | 22.50 | 28.0 |
| 400k–450k | 24 | 28.17 | 29.00 | 31.0 |
| 450k–500k | 24 | 29.92 | 30.50 | 32.0 |

## Status and limits

**Freeway's `NEON-PLAN` live-encoder gate is met on two never-used seeds
(`FW43` and `FW47`, 96/96 sampled games, 30.78 mean, zero external aid).** No
third seed follows.
