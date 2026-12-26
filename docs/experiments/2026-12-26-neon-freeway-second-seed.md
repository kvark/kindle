# 2026-12-26 — `FW47`: second seed of unassisted `NEON-PLAN` Freeway

## Why
[`FW43`](../results/2026-12-26-neon-freeway.md) (seed `43003`) passed the
unassisted Freeway gate with **30.42 ± 0.09** crossings and **48/48 (100%)**
episodes ≥ 25 across two fresh cohorts in DreamerV3's standard sampled play.
Historically (October 2025), 1 of 3 unassisted 1M/RGB32 Freeway seeds stalled
at 0 crossings, so a second never-used seed is required to confirm unassisted
`NEON-PLAN` reliability.

## Run (`queue-46-freeway-FW47.json`, root `/x/Temp/kindle-neon-20261216`)
Identical to `queue-41-freeway-FW43.json` with never-used seed `43019` and
nothing else changed: `ALE/Freeway-v5`, `12m/64x64/R32`, `500,000` actions,
spatial centered CDP, `--cdp-target-ema-rate 0.002`, temporal-delta VICReg
`0.2 / 0.01`, shadow world+policy EMA `0.0005`, `--disagreement-scale 1.0`,
zero action-override aid, zero teacher, zero encoder freeze.

## Reading (`queue-47-freeway-FW47-eval.json`)
Fixed final checkpoint `final/500000` (single shadow-EMA checkpoint) in
standard sampled play (`T=1.0`, `unimix=0.0`), zero updates, on two never-used
24-episode cohorts (`4002103001` and `4002104001`, 48 games total):

1. **Freeway gate:** mean ≥ **25.0** on each cohort and pooled, ≥ **90%**
   reaching 25 crossings (≥ 22/24 per cohort, ≥ 44/48 pooled), **0** truncated
   episodes.
2. **Numerical & host hygiene:** all learner reports finite, **0** GPU fault
   records.

## Predictions
- `FW47` passes the unassisted Freeway gate (≥ 25 mean, ≥ 90%): 80%.
- Wall time: ~105 minutes on RX 7900 XT.

## Limits
Two seeds of one command (`FW43`, `FW47`); no third seed follows unless `FW47`
fails to discover crossings.
