# 2026-12-26 — `QB45`: `NEON-PLAN` live-encoder Qbert (unaided, sampled play)

## Why
Breakout (`R37`+`R41`), Pong (`pong02`), and Boxing (`boxing03`) pass their
sampled-play gates under `NEON-PLAN.md` (live unfrozen encoder, no donor, no
offline averaging, zero teacher guidance). Previously (November 2), Qbert
passed its 15,000 / 90%-first-pyramid gate only in **greedy** mode (15,279 and
15,931) with a hand-written color-mask teacher (`expert100`, 25% action
overrides) and **failed in sampled play** (12,973 and 14,976).

Here we test the `NEON-PLAN` live-encoder recipe on Qbert with **zero teacher
guidance, zero action overrides, zero encoder freeze, zero offline averaging**,
combining:
1. `--life-loss-terminal` (and `--life-loss-reset` in evaluation) so jumping
   off the pyramid or touching Coily has zero continuation value instead of
   bootstrapping across a respawn;
2. Full 15-step imagination horizon (vs. `H=5` used with the teacher);
3. Non-collapsing live spatial CDP (`--cdp --cdp-centered --cdp-spatial
   --cdp-target-ema-rate 0.002 --cdp-vicreg-variance 0.2
   --cdp-vicreg-covariance 0.01`, `12m/64x64`);
4. Late sampled-play sharpening (`--learning-rate-drop-update 75000
   --learning-rate-drop-factor 0.25 --actor-entropy-drop-update 75000
   --actor-entropy-drop-factor 0.01`) while keeping `T=1.0` acting throughout,
   plus online paired shadow EMA (`--world-ema-rate 0.0001 --policy-ema-rate
   0.0001`).

## Smoke (`queue-43-qbert-smoke.json`, root `/x/Temp/kindle-neon-20261216`)
4,096-action smoke + 8-game `--life-loss-reset` restore check verifying
compilation, throughput, finite losses, and VRAM headroom.

## Run (`queue-44-qbert-QB45.json`, root `/x/Temp/kindle-neon-20261216`)
- Environment: `ALE/Qbert-v5`, `--atari-protocol published`,
  `--sticky-actions 0.25`, 18 actions, `--observation-size native`,
  `--num-envs 8`.
- Driver: `/x/Temp/kindle-neon-20261216/atari_vector_neon7.py`, native build
  `65052a66` (source `8132c691`).
- Seed: never-used seed `45007`.
- Budget: `2,000,000` actions, `--train-ratio 16` (~125,000 updates), `12m`,
  `64x64`, `B16/T16`, `--replay-compact`, `--replay-capacity 100000`, Auto
  precision, `--life-loss-terminal`.
- Live encoder & shadow EMA: `--cdp --cdp-centered --cdp-spatial
  --cdp-target-ema-rate 0.002 --cdp-vicreg-variance 0.2
  --cdp-vicreg-covariance 0.01 --encoder-learning-rate 4e-5
  --world-ema-rate 0.0001 --policy-ema-rate 0.0001`.
- Behavior & sharpening: `--behavior-learning-rate 8e-5 --replay-value-scale
  1.0 --actor-critic-gradient --actor-unimix 0 --actor-entropy 3e-4
  --learning-rate-drop-update 75000 --learning-rate-drop-factor 0.25
  --actor-entropy-drop-update 75000 --actor-entropy-drop-factor 0.01`.
- Checkpoints every `500,000` actions (`final/500000` .. `final/2000000`).

## Reading (`queue-45-qbert-QB45-eval.json`)
Fixed final checkpoint `final/2000000` (single shadow-EMA checkpoint) evaluated
in DreamerV3's standard sampled play (`--action-temperature 1 --action-unimix
0 --life-loss-reset`), unaided, zero updates, on two never-used 24-episode
cohorts (`4002201001` and `4002202001`, 48 games total):

1. **Qbert gate:** mean score ≥ **15,000** on each cohort and pooled, at least
   **90%** first-pyramid completion (≥ 22/24 per cohort, ≥ 44/48 pooled;
   round-1 completion verified by score ≥ 1,525 / round bonus), **0** truncated
   episodes.
2. **Numerical & host hygiene:** all learner reports finite, **0** GPU fault
   records, encoder not collapsed.
3. **Second seed:** if `QB45` passes, confirm on a second never-used seed
   (`45019`, separate declaration). If `QB45` falls short of 15,000, inspect
   the training curve (learning trajectory, plateau vs. still climbing, life
   loss rate, entropy) before declaring any follow-up.

## Predictions
- Unaided `QB45` clears the first pyramid ≥ 90% and exceeds 10,000 mean: 80%.
- Unaided `QB45` clears the full 15,000 sampled-play gate at 2.0M actions: 55%
  (if still climbing cleanly at 2.0M or if early plasticity loss mirrors
  Breakout, a 4.0M run or 1.2M internal restart may be needed).
- Wall time: ~2.0–2.5 hours on RX 7900 XT.

## Limits
Single seed first; no automatic successor or checkpoint cherry-picking.
