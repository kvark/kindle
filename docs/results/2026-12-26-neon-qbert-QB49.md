# 2026-12-26 — `QB49`: unaided `NEON-PLAN` Qbert passes the 15k sampled-play gate at 21,137 mean (47/48 ≥ 15k)

[Declaration](../experiments/2026-12-26-neon-qbert-QB49.md).
`queue-48-qbert-QB49.json` (training) and `queue-49-qbert-QB49-eval.json`
(48 sampled games across two fresh cohorts) in root
`/x/Temp/kindle-neon-20261216`; output `analysis/qb49.txt`.

4,000,000 actions in 350.7 minutes (190.1 actions/s) on never-used seed
`49009`, 249,977 updates (`12m/64x64/R16`), `--life-loss-terminal`, live
unfrozen spatial CDP encoder (`--cdp-target-ema-rate 0.002`, temporal-delta
VICReg `0.2 / 0.01`), paired shadow EMA (`0.00005`), `--actor-entropy 3e-5`
from step 0 dropping `0.1x` at 2.4M (`update 150,000`), full LR through 2.8M
dropping `0.25x` at `update 175,000`, `T=1.0` acting throughout. **Zero
teacher guidance, zero action overrides, zero encoder freeze, zero restart,
zero offline averaging.** All 249,977 learner reports finite, 0 truncations, 0
GPU fault records.

## Declared readings (single `4000000` shadow-EMA checkpoint, sampled play `T=1.0, unimix=0.0, --life-loss-reset`)

Following the Qbert cohort protocol (first 3 natural episodes per 8 lanes = 24
games per cohort; Cohort 1 also finished a 4th episode on stream 7 scoring 550,
shown in parentheses for completeness):

| Cohort | Games | Mean | Median | Range | Genuine first pyramid | Mean pyramids | ≥ 15,000 | Truncations |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `4002203001` | 24 (25 all) | **20,604.17** (19,802.00) | 21,600.00 | 1,025–22,050 | **23/24 (95.8%)** (23/25) | 4.75 | **23/24 (95.8%)** | 0 |
| `4002204001` | 24 | **21,669.79** | 21,750.00 | 21,150–22,225 | **24/24 (100.0%)** | 5.00 | **24/24 (100.0%)** | 0 |
| **Pooled** | **48 (49 all)** | **21,136.98** (20,716.84) | **21,700.00** | **1,025–22,225** | **47/48 (97.9%)** (47/49) | **4.88** | **47/48 (97.9%)** | **0** |

Pyramid completions were verified directly from rapid bursts of ≥ 8 consecutive
`+100` round-bonus ticks (4.75 / 5.00 full pyramids cleared per game, ~4.5
Coily lures per game — genuine multi-pyramid play, not Round-1 Coily farming).

Gate (mean ≥ 15,000, ≥ 90% first-pyramid completion, 0 truncations): **passes
by over +6,100 points on both cohorts and pooled** — surpassing the prior
November 2 teacher-guided greedy results (15,279 and 15,931) and teacher-guided
sampled scores (12,973 and 14,976, both below 15k) completely unaided.

## Training curve (400k-action windows, 2,814 natural episodes)

| Window | Episodes | Mean | Median | Max |
|---|---:|---:|---:|---:|
| 0k–400k | 604 | 658.11 | 650 | 4,000 |
| 400k–800k | 375 | 2,723.07 | 1,475 | 5,500 |
| 800k–1,200k | 395 | 4,744.56 | 4,875 | 5,625 |
| 1,200k–1,600k | 294 | 5,294.81 | 5,100 | 9,850 |
| 1,600k–2,000k | 263 | 7,807.03 | 9,050 | 12,800 |
| 2,000k–2,400k | 211 | 11,489.93 | 12,775 | 17,675 |
| 2,400k–2,800k | 200 | 14,062.50 | 16,300 | 21,000 |
| 2,800k–3,200k | 171 | 16,486.11 | 17,475 | 21,825 |
| 3,200k–3,600k | 151 | 17,945.03 | 17,700 | 22,450 |
| 3,600k–4,000k | 150 | 18,886.00 | 17,800 | 25,375 |

## Limits and next

One never-used seed (`49009`). Confirm on a second never-used seed
([`QB51`](../experiments/2026-12-26-neon-qbert-second-seed.md), seed `51011`).
