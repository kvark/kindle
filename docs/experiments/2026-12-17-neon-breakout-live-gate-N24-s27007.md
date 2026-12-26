# 2026-12-17 — `N24`: Live Unfrozen JEPA-Dreamer Breakout Gate Run with EMA Target Encoder + Gentle Temporal VICReg + Shadow EMA (seed `27007`)

## Context & Diagnosis from `N21`–`N23`
- Across `N21` → `N22` → `N23`, single-checkpoint live unfrozen Breakout progressed steadily from **81/288 (28.1%, mean 446.1)** → **86/288 (29.9%, mean 440.2)** → **114/288 (39.6%, median 428.0, mean 476.4, 81.6% ≥ 400, 3 at 864, `lives/1k = 1.63`, max serve wait 1 action)** — already surpassing `E17`'s single `5200000` checkpoint (`35.4%`, median `424`, mean `451.2`, `lives/1k = 1.70`) without any donor encoder or encoder freeze.
- Diagnostics on `N23` isolated the three remaining factors holding `N23` (`39.6%` single EMA / `42.7%`, mean `490.3` on 4-cohort `mean4052`) below the `56%` (`161/288`) gate:
  1. **Over-strong early VICReg (`var=1.0, cov=0.04`):** Spiked `0.8M–1.2M` `raw_kl` to `9.1–10.1` in `N22` and `N23`, depressing `0.8M–1.2M` training returns by ~55 points (`274–285` vs `N21`'s `328.9` and `E17`'s `330.9`).
  2. **Noisy moving CDP target (`stop_gradient(Enc_t(x))`):** Predicting the live single-step SGD encoder rather than a smooth Polyak EMA target encoder (`NEON-PLAN.md` Phase 2 Option B1) adds target jitter throughout late training.
  3. **Short EMA window & from-scratch budget:** `rate = 0.00004` (~400k window) trailed `mean4052` (1.2M window) by +4.2 pp (`+23` mean pts) on `N23`, and `N23` was still climbing at `4.8M–5.2M` (`mean 462.3`) because starting from random initialization spends the first ~1.2M actions growing the CNN (whereas `G13 + H13` spent `6.4M` total actions and `D60 + E17` spent `8.8M`).

## Experiment (`N24`)
1. **Smoke (`queue-16-smoke-N24.json`, 8,192 actions, seed `27001`):**
   Verify `--cdp-target-ema-rate 0.002` (`world.target_encoder.*` zero-gradient forward + Polyak update + checkpoint save/restore) alongside gentle temporal VICReg (`0.2 / 0.01`) and shadow `--world-ema-rate 0.00002 --policy-ema-rate 0.00002`.
2. **Full Live Gate Run (`queue-17-breakout-N24.json`, 6,400,000 actions, never-used seed `27007`):**
   `ALE/Breakout-v5`, `published`, sticky `0.25`, 18 actions, 12m, RGB96, B16/T16, R16, replay 100k compact, `--life-loss-terminal`:
   - **From random initialization — NO donor `D60` transplant, NO encoder freeze** (`--encoder-learning-rate 4e-5` live for all 6.4M actions).
   - **JEPA-Dreamer EMA target encoder + gentle temporal-delta VICReg:** `--cdp --cdp-centered --cdp-target-ema-rate 0.002 --cdp-vicreg-variance 0.2 --cdp-vicreg-covariance 0.01`.
   - **Matched shadow online World + Policy EMA (NO offline checkpoint averaging):** `--world-ema-rate 0.00002 --policy-ema-rate 0.00002` (~800k-action exponential window; fresh on-policy acting during training; single live checkpoint EMA for evaluation).
   - **Standard sampled acting (`T = 1.0`, `unimix = 0.0`) throughout — NO `T = 0.1` acting hack:** `--actor-unimix 0 --actor-entropy 3e-4`, `--actor-entropy-drop-update 150000 --actor-entropy-drop-factor 0.01` (at 2.4M), `--learning-rate-drop-update 175000 --learning-rate-drop-factor 0.25` (at 2.8M).
   - Checkpoints every 200,000 actions (`--checkpoint-history`).

## Declared Tests & Gate Bars
1. **Smoke passes:** `budget_complete` at 8,192 actions, finite losses, `world.target_encoder.*` diverges cleanly from `world.representation.encoder.*`, and restored evaluation passes with all 5 safetensor hashes logged.
2. **Live training & representation hold:** `0.8M–1.2M` training return ≥ 305 (recovering the `var=1.0` drag); `raw_kl` in `5.6M–6.4M` stays `>= 4.5`; training return over `5.6M–6.4M` ≥ 480 per game.
3. **Breakout gate-level reading on a SINGLE LIVE EMA CHECKPOINT (`final/6400000`)** evaluated in DreamerV3's standard sampled play (`T = 1.0`, `unimix = 0.0`, `--life-loss-reset`) on **12 never-used cohorts** (`4000151001` through `4000162100`, 24 games each = 288 games total):
   - **Median ≥ 437**
   - **≥ 161 of 288 games past 432**
   - **Each half (144 games) ≥ 73 past 432**
   - **Zero games cut below 864**
   - **≤ 1% of lives waiting > 100 actions at serve**

## Predictions
- Lowering temporal VICReg to `0.2 / 0.01` with EMA target encoder drops early `raw_kl` from `9.1` to `~5.5–7.0` and lifts `0.8M–1.2M` back to `310–340` (`8 in 10`).
- EMA target encoder + 800k shadow EMA + 6.4M single-life budget lifts training return past `485–520` (`7 in 10`).
- Single live `6400000` shadow-EMA checkpoint passes the 288-game sampled-play gate without donor transplant, encoder freeze, `T=0.1` acting, or offline checkpoint averaging (`6 in 10`).

## Limits
- Single seed (`27007`), 6.4M total actions (equal to `G13 + H13`'s 6.4M from-scratch budget and 2.4M less than `D60 + E17`'s 8.8M); retains 2.4M entropy drop and 2.8M LR drop.
