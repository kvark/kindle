# 2026-12-26 — `QB51`: second seed of unaided `NEON-PLAN` Qbert 4.0M

## Why
[`QB49`](../results/2026-12-26-neon-qbert-QB49.md) (seed `49009`) passed the
Qbert 15,000 / 90%-first-pyramid gate completely unaided in standard sampled
play at **21,136.98 mean** (median 21,700, 47/48 = 97.9% clearing both the
first pyramid and 15,000). This is the second never-used seed confirming the
exact same command.

## Run (`queue-50-qbert-QB51.json`, root `/x/Temp/kindle-neon-20261216`)
Identical to `queue-48-qbert-QB49.json` with never-used seed `51011` and
nothing else changed: `ALE/Qbert-v5`, `12m/64x64/R16`, `4,000,000` actions,
`--life-loss-terminal`, spatial centered CDP, `--cdp-target-ema-rate 0.002`,
temporal-delta VICReg `0.2 / 0.01`, shadow world+policy EMA `0.00005`,
`--actor-entropy 3e-5` dropping `0.1x` at `update 150,000` (2.4M), LR dropping
`0.25x` at `update 175,000` (2.8M), `T=1.0` acting throughout, zero teacher,
zero encoder freeze, zero restart.

## Reading (`queue-51-qbert-QB51-eval.json`)
Fixed final checkpoint `final/4000000` (single shadow-EMA checkpoint) in
standard sampled play (`T=1.0`, `unimix=0.0`, `--life-loss-reset`), zero
updates, on two never-used 24-episode cohorts (`4002205001` and `4002206001`,
first 3 natural episodes per 8 lanes = 48 games total):

1. **Qbert gate:** mean ≥ **15,000** on each cohort and pooled, ≥ **90%**
   first-pyramid completion (≥ 22/24 per cohort, ≥ 44/48 pooled), **0**
   truncated episodes.
2. **Numerical & host hygiene:** all learner reports finite, **0** GPU fault
   records.

## Predictions
- `QB51` clears the 15,000 sampled-play gate cleanly: 85%.
- Wall time: ~5.9 hours on RX 7900 XT.

## Limits
Two seeds of one command (`QB49`, `QB51`), matching the two-seed standard of
Breakout (`R37`+`R41`) and Freeway (`FW43`+`FW47`). No third seed follows.
