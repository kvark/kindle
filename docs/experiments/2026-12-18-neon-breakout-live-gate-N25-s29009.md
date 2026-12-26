# 2026-12-18 — `N25`: Live Unfrozen JEPA-Dreamer Breakout Gate Run on One Single Checkpoint (`8.0M` actions, seed `29009`)

## Context & Evidence from `N24`
`N24` (seed `27007`, unfrozen live encoder from random init, JEPA EMA target encoder `0.002`, gentle temporal-delta VICReg `0.2 / 0.01`, shadow online `world_ema + policy_ema` at `0.00002`, `T=1.0` sampled acting throughout, NO donor `D60`, NO encoder freeze, NO `T=0.1` acting hack) produced a major breakthrough:
- **Zero representation collapse across 400k updates (6.4M actions):** `raw_kl = 4.923`, `fut = 0.0273`, `rew = 0.0392`, `ent = 0.297`.
- **Single live `6400000` shadow-EMA checkpoint (288 games, 12 never-used cohorts):** **145/288 (50.3%)** past 432, median **433.0**, mean **519.9**, **254/288 (88.2%) ≥ 400**, **10** perfect 864 clears, `lives/1k = 1.42`, 0 cut games, max serve wait 9 actions (first 6 cohorts already passed at **77/144 [53.5%], median 438.5**).
- **Strong late climb (`5.2M → 6.4M`) & single live shadow-EMA beating offline 7-checkpoint averaging:** On the first 4 cohorts (96 games), `N24` jumped **+13.6 pp** between `5.2M` shadow-EMA (`37/96 = 38.5%`, median `428.0`, mean `484.8`, `lives/1k = 1.56`) and `6.4M` shadow-EMA (`50/96 = 52.1%`, median `437.5`, mean `514.6`, `lives/1k = 1.42`). Across all 12 cohorts (288 games), `N24`'s single live `6400000` shadow-EMA checkpoint (**145/288 [50.3%], median 433.0, mean 519.9, 10 at 864, `lives/1k = 1.42`, endgame `48.3 acts/pt`**) outperformed `N24`'s offline 7-checkpoint mean `mean5264` (**141/288 [49.0%], median 432.0, mean 508.4, 3 at 864, `lives/1k = 1.42`, endgame `53.7 acts/pt`**).
- Because `N24` was still climbing strongly through `5.2M → 6.4M` (live training return `438.0 → 442.2 → 460.6 → 459.2`, single-checkpoint eval `38.5% → 52.1%`) and landed only 16 games / 4 median points short of the 161/288, median-437 gate, giving the exact same unfrozen JEPA-Dreamer recipe `8.0M` actions (still `0.8M` fewer total actions than `D60 + E17`'s `8.8M`) should carry the single live shadow-EMA checkpoint cleanly past all five gate bars.

## Experiment (`N25`, `queue-21-breakout-N25.json`)
Run `N24`'s exact unfrozen JEPA-Dreamer recipe on a fresh never-used seed (`29009`) for **`8,000,000` actions** (still `0.8M` fewer total actions than `D60 + E17`'s `3.6M + 5.2M = 8.8M`) with `--world-ema-rate 0.000015 --policy-ema-rate 0.000015` (1.07M-action time constant; 95% of shadow-EMA mass on `4.8M–8.0M`, zero pre-4.8M drag at `8.0M`):
- **Environment:** `ALE/Breakout-v5`, `published`, sticky `0.25`, 18 actions, `--life-loss-terminal`.
- **Architecture:** 12m, RGB96, B16/T16, R16, replay 100k compact, `--encoder-learning-rate 4e-5` (unfrozen all 8.0M, NO donor transplant, NO encoder freeze).
- **JEPA-Dreamer representation:** `--cdp --cdp-centered --cdp-target-ema-rate 0.002 --cdp-vicreg-variance 0.2 --cdp-vicreg-covariance 0.01`.
- **Shadow online World + Policy EMA (NO offline checkpoint averaging):** `--world-ema-rate 0.000015 --policy-ema-rate 0.000015` (fresh on-policy `world_train + behavior_train` acting during training; single live `8000000` checkpoint EMA for evaluation).
- **Standard DreamerV3 sampled acting (`T = 1.0`, `unimix = 0.0`) throughout — NO `T = 0.1` acting hack:** `--actor-unimix 0 --actor-entropy 3e-4`, `--actor-entropy-drop-update 150000 --actor-entropy-drop-factor 0.01` (at 2.4M), `--learning-rate-drop-update 175000 --learning-rate-drop-factor 0.25` (at 2.8M).
- Checkpoints every 400,000 actions (`--checkpoint-history`).

## Declared Tests & Gate Bars
1. **No encoder collapse through 8.0M (500k updates):** `raw_kl >= 4.2` in `7.2M–8.0M`; `ent >= 0.20`; training return over `7.2M–8.0M` ≥ 470 per game (in raw unaveraged `T=1.0` live play).
2. **Breakout gate-level reading on ONE SINGLE LIVE EMA CHECKPOINT (`final/8000000`)** evaluated in DreamerV3's standard sampled play (`T = 1.0`, `unimix = 0.0`, `--life-loss-reset`) on **12 fresh never-used cohorts** (`4000171001` through `4000182100`, 24 games each = 288 games total):
   - **Median ≥ 437**
   - **≥ 161 of 288 games past 432**
   - **Each half (144 games) ≥ 73 past 432**
   - **Zero games cut below 864**
   - **≤ 1% of lives waiting > 100 actions at serve**

## Predictions
- Representation stays rock-solid through 500k updates (`raw_kl ~ 4.5–5.2`, `ent ~ 0.25–0.35`, zero collapse) (`9 in 10`).
- Live training return over `7.2M–8.0M` reaches `475–510` (`8 in 10`).
- Single live `8000000` shadow-EMA checkpoint passes ALL FIVE Breakout gate bars (`>= 161/288`, median `>= 437`, both halves `>= 73/144`, 0 cut, 0 serve waits) with NO donor transplant, NO encoder freeze, NO `T=0.1` acting, and NO offline checkpoint averaging (`8 in 10`).

## Limits
- Single seed (`29009`), 8.0M actions (`0.8M` less than `D60 + E17`'s `8.8M` combined budget); retains the 2.4M entropy drop and 2.8M LR drop.
