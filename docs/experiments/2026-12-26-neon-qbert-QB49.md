# 2026-12-26 — `QB49`: unaided `NEON-PLAN` Qbert 4.0M with lower base entropy and late LR drop

## Why
[`QB45`](../results/2026-12-26-neon-qbert-QB45.md) cleared 48/48 first pyramids
and reached **9,130.73 ± 44.18** sampled mean (range 8,150–9,450) with zero
teacher guidance, proving the live spatial CDP + `--life-loss-terminal` recipe
learns Qbert cleanly. Its bottleneck was purely scheduling:
1. `--actor-entropy 3e-4` pinned policy entropy at `2.68 / 2.89` nats until
   1.2M actions, stalling training at ~4,800 for 700k actions;
2. Cutting LR by 4× at 1.2M left only 800k quarter-LR actions once the agent
   unlocked Level 2 (~9,300 pts), where it was still climbing (`8,206 -> 8,502
   -> 8,987`, max `10,800`).

`QB49` fixes both schedules in a single clean 4.0M-action run with **zero
teacher guidance, zero action overrides, zero encoder freeze, zero offline
averaging**.

## Run (`queue-48-qbert-QB49.json`, root `/x/Temp/kindle-neon-20261216`)
- Same architecture and live-encoder stack as `QB45`: `ALE/Qbert-v5`,
  `12m/64x64/R16`, `B16/T16`, `--replay-compact`, `--replay-capacity 100000`,
  `--life-loss-terminal`, `--cdp --cdp-centered --cdp-spatial
  --cdp-target-ema-rate 0.002 --cdp-vicreg-variance 0.2
  --cdp-vicreg-covariance 0.01 --encoder-learning-rate 4e-5
  --behavior-learning-rate 8e-5 --replay-value-scale 1.0
  --actor-critic-gradient --actor-unimix 0`, `T=1.0` acting throughout.
- Seed: never-used seed `49009`.
- Budget & schedules:
  - `4,000,000` actions (`250,000` updates at `R16`, ~5.9 hours on RX 7900 XT).
  - `--actor-entropy 3e-5` from step 0 (10× lower than `QB45`), dropping `0.1x`
    to `3e-6` at `--actor-entropy-drop-update 150000` (2.4M actions).
  - Full learning rate through 2.8M actions, dropping `0.25x` at
    `--learning-rate-drop-update 175000` (2.8M actions).
  - Paired shadow EMA `--world-ema-rate 0.00005 --policy-ema-rate 0.00005`
    (~20k-update smoothing window matched to 250k total updates).
  - Checkpoints every `1,000,000` actions (`final/1000000` .. `final/4000000`).

## Reading (`queue-49-qbert-QB49-eval.json`)
Fixed final checkpoint `final/4000000` (single shadow-EMA checkpoint) in
DreamerV3's standard sampled play (`T=1.0`, `unimix=0.0`, `--life-loss-reset`),
unaided, zero updates, on two never-used 24-episode cohorts (`4002203001` and
`4002204001`, 48 games total):

1. **Qbert gate:** mean score ≥ **15,000** on each cohort and pooled, ≥ **90%**
   first-pyramid completion (≥ 22/24 per cohort, ≥ 44/48 pooled), **0**
   truncated episodes.
2. **Numerical & host hygiene:** all learner reports finite, **0** GPU fault
   records.
3. **Second seed:** if `QB49` passes the 15,000 sampled-play gate cleanly,
   confirm on a second never-used seed (`51011`, separate declaration).

## Predictions
- `QB49` breaks cleanly past Level 2 and clears the 15,000 sampled-play gate:
  75%.
- Wall time: ~5.9 hours on RX 7900 XT.

## Limits
Single seed first; no checkpoint selection or automatic successor.
