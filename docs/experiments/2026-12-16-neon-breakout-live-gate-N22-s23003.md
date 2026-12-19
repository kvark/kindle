# 2026-12-16 — `N22`: Live Unfrozen Breakout Gate Run with Temporal-Delta VICReg + Online World & Policy EMA (seed `23003`)

## Context & Diagnosis from `N21`
`N21` (seed `21011`, unfrozen live encoder from scratch, `--cdp-spatial`, `--policy-ema-rate 0.0003`, `T=1.0`, `unimix=0.0`) completed 5.2M actions with zero GPU faults and zero catastrophic collapse, reaching `328.9` at `0.8M–1.2M` and `369.5` at `2.0M–2.4M` (matching `E17` without any donor encoder). However, its single live `5200000` checkpoint missed the sampled-play gate (`81/288 = 28.1%` past 432, median `425.0`, mean `446.1`, `222/288 = 77.1%` ≥ 400, 0 cut, 0 serve waits > 100 actions).

A 6-cohort (144-game) diagnostic of `N21`'s 7-checkpoint mean (`4.0M–5.2M`, averaging `world + behavior + slow_value + policy_ema`) isolated two exact causes:
1. **Missing online World EMA:** Averaging `world + behavior` lifted `N21` on the exact same 6 cohorts from **40/144 (27.8%, median 423.0, mean 441.3, 0 at 864, lives/1k 1.83)** to **65/144 (45.1%, median 431.0, mean 488.6, 4 at 864, lives/1k 1.48)** — a **+25/144 (+17.3 pp)** jump, confirming that online EMA must cover the entire acting path (`world_observe_live` + `policy_live`), not just `behavior.actor.*`, over a late ~400k-action effective window.
2. **Static-spatial shortcut & 256-dim predictor bottleneck in `N21`:** In `N21`, `cdp_center` and `vicreg_regularization` pooled across all 36 spatial cells instead of removing each spatial location's temporal mean, allowing static walls/borders to satisfy VICReg while temporal detail eroded after 2.4M (`raw_kl: 6.08 -> 3.98`, `fut: 0.0326 -> 0.0225`). Combined with `SpatialCdpPredictor`'s `256`-dim trunk bottleneck and per-cell normalization, `N21`'s endgame pace over 410–432 degraded to **61.9 actions/pt** (vs `28.2–28.5` in `E15`/`E17` and `29.4` in `U13`), leaving 88/288 games stranded between 420 and 432.
3. **Delayed entropy convergence under `T = 1.0`:** Cutting actor entropy simultaneously with the 4× LR cut at 2.4M made entropy take 1.2M actions (`2.4M -> 3.6M`) to fall from `2.03 -> 0.68`, delaying second-wall replay coverage.

## Experiment (`N22`)
1. **Smoke (`queue-08-smoke-N22.json`, 32,768 actions, seed `23001`, Breakout 96×96):**
   Verify temporal-delta VICReg loss scale, finite gradients, `raw_kl` / `fut` health, VRAM peak `< 8 GiB`, throughput, and exact `world_ema.safetensors` + `policy_ema.safetensors` save and frozen restore.
2. **Full Live Gate Run (`queue-09-breakout-N22.json`, 5,200,000 actions, never-used seed `23003`):**
   `ALE/Breakout-v5`, `published`, sticky `0.25`, 18 actions, 12m, RGB96, B16/T16, R16, replay 100k compact, `--life-loss-terminal`:
   - **From random initialization — NO donor `D60` transplant, NO encoder freeze** (`--encoder-learning-rate 4e-5` live for all 5.2M actions).
   - **Per-location centered flat CDP + temporal-delta VICReg:** `--cdp --cdp-centered --cdp-vicreg-variance 1.0 --cdp-vicreg-covariance 0.04` (full `2048 -> 2304 -> 2304` predictor, per-location `[B*T, 2304]` centering, global centered cosine distance, and VICReg applied to `live_tokens - mu_loc` so static cells contribute zero shortcut variance).
   - **Paired online World + Policy EMA (NO offline checkpoint averaging):** `--world-ema-rate 0.00004 --policy-ema-rate 0.00004` with power-law warmup `max(rate, min(0.49, 8 / (8 + step)))` (~400k-action late exponential window, 95% mass in the last ~1.2M actions, stored directly in `world_ema.safetensors` and `policy_ema.safetensors`).
   - **Standard sampled acting (`T = 1.0`, `unimix = 0.0`) throughout — NO `T = 0.1` acting hack:** `--actor-unimix 0 --actor-entropy 3e-4`, `--actor-entropy-drop-update 125000 --actor-entropy-drop-factor 0.01` (at 2.0M while actor LR is still `8e-5`), `--learning-rate-drop-update 150000 --learning-rate-drop-factor 0.25` (at 2.4M).
   - Checkpoints every 200,000 actions (`--checkpoint-history`).

## Declared Tests & Gate Bars
1. **Smoke passes:** `budget_complete` at 32,768 actions, all losses finite, `world_ema.safetensors` and `policy_ema.safetensors` written and verified on frozen restore, VRAM `< 8 GiB`.
2. **Live representation & training hold:** `vicreg` finite and `< 0.5`; `raw_kl` stays `>= 4.5` in 4.4M–5.2M (no late erosion); training return over 4.4M–5.2M `>= 470` per game.
3. **Breakout gate-level reading on a SINGLE LIVE EMA CHECKPOINT (`final/5200000`)** evaluated in DreamerV3's standard sampled play (`T = 1.0`, `unimix = 0.0`, `--life-loss-reset`) on **12 never-used cohorts** (`4000111001` through `4000122100`, 24 games each = 288 games total):
   - **Median ≥ 437**
   - **≥ 161 of 288 games past 432**
   - **Each half (144 games) ≥ 73 past 432**
   - **Zero games cut below 864**
   - **≤ 1% of lives waiting > 100 actions at serve**

## Predictions
- Smoke passes with finite losses and exact `world_ema` + `policy_ema` restore (`9 in 10`).
- Temporal-delta VICReg + full centered CDP keeps `raw_kl >= 4.8` and drops 410–432 endgame pace from `61.9` back to `< 35 actions/pt` (`8 in 10`).
- Single live `5200000` checkpoint (`world_ema + policy_ema`) passes the 288-game sampled-play gate without offline checkpoint averaging (`7 in 10`).

## Limits
- Single seed (`23003`); a passing reading establishes single-seed unfrozen single-checkpoint gate performance under `NEON-PLAN.md` (a second seed confirmation can follow if desired).
- Retains a 2.0M entropy drop and 2.4M LR drop under 18-action Atari aliasing.
