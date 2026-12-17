# 2026-12-17 — `N23`: Live Unfrozen Breakout Gate Run with Shadow Online World+Policy EMA & On-Policy Training (seed `25013`)

## Context & Diagnosis from `N21` and `N22`
- `N21` (unfrozen live encoder, spatial CDP + VICReg, fresh `world_train` acting) matched `E17`'s early learning pace without any donor encoder (`328.9` at `0.8M–1.2M`, `369.5` at `2.0M–2.4M`) and reached `65/144 (45.1%, median 431, mean 488.6, 4 at 864, lives/1k 1.48)` when `world + behavior` were averaged across `4.0M–5.2M`, but suffered late `raw_kl` erosion (`6.08 -> 3.98`) from spatial-pooled VICReg and delayed entropy convergence from cutting entropy simultaneously with the 2.4M LR cut.
- `N22` (unfrozen live encoder, per-location centered flat CDP + temporal-delta VICReg, paired online `world_ema + policy_ema` at `0.00004`, entropy drop at `2.0M`) proved **two critical wins**:
  1. **Zero representation erosion:** `raw_kl` held at `5.54` through 5.2M (`rew 0.0413`, `rval 1.679`, `vloss 1.289` all better than `E17`), and endgame pace over 410–432 (`51.4 actions/pt`) matched/beat `E17` (`54.0 actions/pt` under the same formula).
  2. **Online `world_ema + policy_ema` beats offline 7-checkpoint averaging:** On 4 identical cohorts (96 games), `N22`'s single live `5200000` EMA checkpoint scored **32/96 (33.3%, mean 439.1)** vs offline `mean4052`'s **27/96 (28.1%, mean 435.7)** — and beat the raw `5200000` checkpoint by **+22.9 pp** (`18/48 = 37.5%` vs `7/48 = 14.6%`, mean `453.1` vs `386.8`).
- However, `N22` used its 400k-action-lagging `world_ema + policy_ema` **for training data collection**, which depressed `0.4M–1.6M` training returns by ~45 points (`284.8` vs `N21`'s `328.9`) and delayed the `2.0M` entropy drop in environment acting by ~800k actions.

## Experiment (`N23`)
Fix `VectorCore` (`agent/vector.rs`) so `world_ema + policy_ema` acts as a **shadow online Polyak EMA**: fresh training collects 100% on-policy data using unlagged `world_train + behavior_train`, while `world_observe_live + policy_live` accumulate the online EMA (`rate = 0.00004`, power-law warmup `max(rate, min(0.49, 8/(8+step)))`) and save `world_ema.safetensors` + `policy_ema.safetensors` inside every single checkpoint for single-checkpoint evaluation/deployment.

1. **Smoke (`queue-12-smoke-N23.json`, 8,192 actions, seed `25001`):**
   Verify fresh on-policy acting + shadow `world_ema.safetensors` / `policy_ema.safetensors` update, finite losses, and restored EMA evaluation logging all 5 tensor SHA-256 hashes.
2. **Full Live Gate Run (`queue-13-breakout-N23.json`, 5,200,000 actions, never-used seed `25013`):**
   `ALE/Breakout-v5`, `published`, sticky `0.25`, 18 actions, 12m, RGB96, B16/T16, R16, replay 100k compact, `--life-loss-terminal`:
   - **From random initialization — NO donor `D60` transplant, NO encoder freeze** (`--encoder-learning-rate 4e-5` live for all 5.2M actions).
   - **Per-location centered CDP + temporal-delta VICReg:** `--cdp --cdp-centered --cdp-vicreg-variance 1.0 --cdp-vicreg-covariance 0.04`.
   - **Shadow online World + Policy EMA (NO offline checkpoint averaging):** `--world-ema-rate 0.00004 --policy-ema-rate 0.00004`.
   - **Standard sampled acting (`T = 1.0`, `unimix = 0.0`) throughout — NO `T = 0.1` acting hack:** `--actor-unimix 0 --actor-entropy 3e-4`, `--actor-entropy-drop-update 125000 --actor-entropy-drop-factor 0.01` (at 2.0M), `--learning-rate-drop-update 150000 --learning-rate-drop-factor 0.25` (at 2.4M).
   - Checkpoints every 200,000 actions (`--checkpoint-history`).

## Declared Tests & Gate Bars
1. **Smoke passes:** `budget_complete` at 8,192 actions, finite losses, `world_ema.safetensors` + `policy_ema.safetensors` diverge cleanly from live weights and restore cleanly with all 5 hashes logged.
2. **Live training & representation hold:** `0.8M–1.2M` training return ≥ 300 (confirming stale-acting penalty is gone); `raw_kl >= 4.5` in 4.4M–5.2M; training return over 4.4M–5.2M ≥ 470 per game.
3. **Breakout gate-level reading on a SINGLE LIVE EMA CHECKPOINT (`final/5200000`)** evaluated in DreamerV3's standard sampled play (`T = 1.0`, `unimix = 0.0`, `--life-loss-reset`) on **12 never-used cohorts** (`4000131001` through `4000142100`, 24 games each = 288 games total):
   - **Median ≥ 437**
   - **≥ 161 of 288 games past 432**
   - **Each half (144 games) ≥ 73 past 432**
   - **Zero games cut below 864**
   - **≤ 1% of lives waiting > 100 actions at serve**

## Predictions
- `0.8M–1.2M` training return rebounds to `310–345` (recovering the 45-point stale-EMA drag from `N22`) (`8 in 10`).
- `2.4M–2.8M` jumps past `430–470` immediately as fresh on-policy acting sees the `2.0M` entropy drop without 800k lag (`8 in 10`).
- Single live `5200000` (`world_ema + policy_ema`) checkpoint passes the 288-game sampled-play gate without donor transplant, encoder freeze, `T=0.1` acting, or offline checkpoint averaging (`7 in 10`).

## Limits
- Single seed (`25013`); retains 2.0M entropy drop and 2.4M LR drop under 18-action Atari aliasing.
