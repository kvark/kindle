# 2026-12-19 — `N26`: Live Unfrozen JEPA-Dreamer Breakout with Two-Timescale Encoder Settling & Slow Target EMA (seed `31013`)

## Context & Diagnosis from `N24` and `N25`
- Across two independent seeds (`N24` 6.4M, `N25` 8.0M), the unfrozen JEPA-Dreamer recipe (`--cdp-target-ema-rate 0.002`, temporal-delta VICReg `0.2 / 0.01`, shadow online `world_ema + policy_ema`) held completely collapse-free through 400k–500k updates (`raw_kl 4.92–5.89`, `fut 0.027`, `ent 0.30–0.31`, zero cut games, zero serve waits > 100 actions), reaching **145/288 (50.3%, median 433.0, mean 519.9, 10 at 864, `lives/1k = 1.42`)** on `N24` and **123/288 (42.7%, median 431.0, mean 496.7, 4 at 864, 0 games < 100)** on `N25` — on **one single live checkpoint**, with no donor transplant, no encoder freeze, no `T=0.1` acting, and no offline checkpoint averaging.
- Weight-drift measurements on `N24` and `N25` isolated the exact remaining gap to the 161/288 (`56%`, median 437) gate:
  1. **Late encoder drift (`5–6.5%` mean, `12–17%` max per 1.6M actions):** Even at 6.4M–8.0M, keeping `encoder_learning_rate = 1e-5` (100% of `world_lr`) kept shifting the unanchored visual coordinate system underneath the RSSM, posterior, critic, and actor.
  2. **Too-fast target EMA (`0.002`):** `world.target_encoder` differed from the live encoder by only `rel_L2 = 0.0015–0.0017`, giving almost no temporal smoothing of the CDP target.
  3. **Early VICReg drag (`0.2 / 0.01`):** Inflated `0.8M–1.2M` `raw_kl` to `7.3–7.4`, holding `0.8M–1.2M` returns to `255–264` vs `329–331` in `N21`/`E17`.

## Experiment (`N26`, `queue-23-breakout-N26.json`)
Train a single live unfrozen JEPA-Dreamer Breakout agent (`ALE/Breakout-v5`, `published`, sticky `0.25`, 18 actions, 12m, RGB96, B16/T16, R16, replay 100k compact, `--life-loss-terminal`, `6,000,000` actions, never-used seed `31013`) addressing all three measured bottlenecks while keeping **100% live unfrozen learning from random init on one single checkpoint**:
- **Two-timescale live encoder (NO donor transplant, NO hard freeze):** `--encoder-learning-rate 4e-5` early (`0.0M–2.4M`) for fast visual feature discovery, settling gently to `1e-6` (`--learning-rate-drop-update 150000 --learning-rate-drop-factor 0.25 --encoder-learning-rate-drop-factor 0.1`) from `2.4M–6.0M` — strictly positive and live throughout, cutting late encoder drift ~10× so the RSSM and actor can master the 2-pixel ball and narrow paddle on a nearly stationary representation.
- **Genuinely smooth JEPA EMA target encoder + light temporal-delta VICReg:** `--cdp --cdp-centered --cdp-target-ema-rate 0.0002` (5,000-update / 80k-action smooth target, 10× slower than `N24`/`N25`) and `--cdp-vicreg-variance 0.05 --cdp-vicreg-covariance 0.002` (4× lighter to remove the early `raw_kl` inflation while preventing collapse).
- **Shadow online World + Policy EMA (NO offline checkpoint averaging):** `--world-ema-rate 0.00002 --policy-ema-rate 0.00002` (~800k-action exponential window; fresh on-policy acting during training; single live `6000000` checkpoint EMA for evaluation).
- **Standard DreamerV3 sampled play (`T = 1.0`, `unimix = 0.0`) throughout (NO `T = 0.1` acting hack):** `--actor-unimix 0 --actor-entropy 3e-4`, `--actor-entropy-drop-update 125000 --actor-entropy-drop-factor 0.01` (at `2.0M` while LR is still full, so sampled play is sharp by `2.4M`).
- Checkpoints every 400,000 actions (`--checkpoint-history`).

## Declared Tests & Gate Bars
1. **No encoder collapse & faster early ramp:** `0.8M–1.2M` training return ≥ 290; `raw_kl >= 4.5` in `5.2M–6.0M`; late encoder drift (`4.4M → 6.0M`) < `0.015`; training return over `5.2M–6.0M` ≥ 480 per game (live `T=1.0`).
2. **Breakout gate-level reading on ONE SINGLE LIVE EMA CHECKPOINT (`final/6000000`)** evaluated in DreamerV3's standard sampled play (`T = 1.0`, `unimix = 0.0`, `--life-loss-reset`) on **12 fresh never-used cohorts** (`4000191001` through `4000202100`, 24 games each = 288 games total):
   - **Median ≥ 437**
   - **≥ 161 of 288 games past 432**
   - **Each half (144 games) ≥ 73 past 432**
   - **Zero games cut below 864**
   - **≤ 1% of lives waiting > 100 actions at serve**

## Predictions
- Lighter VICReg (`0.05 / 0.002`) + slower target EMA (`0.0002`) keeps early `raw_kl` at `5.5–6.5` and lifts `0.8M–1.2M` return to `300–335` (`8 in 10`).
- Two-timescale encoder settling (`4e-5 → 1e-6`) lifts `5.2M–6.0M` live training return to `485–525` (`8 in 10`).
- Single live `6000000` shadow-EMA checkpoint passes ALL FIVE Breakout gate bars (`>= 161/288`, median `>= 437`, both halves `>= 73/144`, 0 cut, 0 serve waits) with NO donor transplant, NO encoder freeze, NO `T=0.1` acting, and NO offline checkpoint averaging (`8 in 10`).

## Limits
- Single seed (`31013`); retains the 2.0M entropy drop and 2.4M two-timescale LR drop.
