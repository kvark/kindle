# 2026-12-26 — `FW43`: unassisted `NEON-PLAN` live-encoder Freeway passes 48/48 sampled games

[Declaration](../experiments/2026-12-26-neon-freeway.md).
`queue-40-freeway-smoke.json` (smoke), `queue-41-freeway-FW43.json` (training),
and `queue-42-freeway-FW43-eval.json` (48 sampled games across two fresh
cohorts) in root `/x/Temp/kindle-neon-20261216`; reader
`scratch-scripts/read_game.py`, output `analysis/fw43.txt`.

500,000 actions in 103.6 minutes (80.4 actions/s) on never-used seed `43003`,
62,454 updates (`12m/64x64/R32`), live unfrozen spatial CDP encoder with EMA
target (`0.002`) and temporal-delta VICReg (`0.2 / 0.01`), paired shadow
world+policy EMA (`0.0005`), and domain-general action-effects disagreement
(`--disagreement-scale 1.0`). **Zero action-override aid, zero teacher, zero
encoder freeze, zero offline checkpoint averaging.** All 62,454 learner reports
finite, 0 truncations, 0 GPU fault records.

## Declared readings (single `500000` shadow-EMA checkpoint, sampled play `T=1.0, unimix=0.0`)

| Cohort | Games | Mean | Median | Range | ≥ 25 crossings | Truncations |
|---|---:|---:|---:|---|---:|---:|
| `4002101001` | 24 | **30.33** | 30.50 | 29–31 | **24/24 (100%)** | 0 |
| `4002102001` | 24 | **30.50** | 30.50 | 30–31 | **24/24 (100%)** | 0 |
| **Pooled** | **48** | **30.42 ± 0.09** | **30.50** | **29–31** | **48/48 (100%)** | **0** |

Gate (mean ≥ 25.0, ≥ 90% reaching 25, 0 truncations): **passes on both cohorts
and pooled** (Always-UP reference: 21.67, 0/24).

## Training curve (50k-action windows, 240 natural episodes)

| Window | Episodes | Mean | Median | Max |
|---|---:|---:|---:|---:|
| 0k–50k | 24 | 0.21 | 0.00 | 1.0 |
| 50k–300k | 120 | 0.00 | 0.00 | 0.0 |
| 300k–350k | 24 | 13.04 | 15.50 | 28.0 |
| 350k–400k | 24 | 24.29 | 24.00 | 29.0 |
| 400k–450k | 24 | 30.25 | 30.00 | 31.0 |
| 450k–500k | 24 | 30.62 | 31.00 | 32.0 |

Without any external action-override aid, latent action-effects disagreement
drove the agent across the highway around 300k actions; once extrinsic reward
was discovered, online mean climbed to 30.62 (max 32.0) by 500k.

## Limits and next

One never-used seed (`43003`). Confirm unassisted reliability on a second
never-used seed (`FW47`, seed `43019`, separate declaration), and proceed with
unaided `NEON-PLAN` Qbert (`QB45`).
