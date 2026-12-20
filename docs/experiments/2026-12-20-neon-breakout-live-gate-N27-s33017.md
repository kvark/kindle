# 2026-12-20 — `N27`: Live Unfrozen JEPA-Dreamer Breakout with Sharp Late Replay Collection & Single-Checkpoint Shadow EMA (seed `33017`)

## Context & Diagnosis from `N21`–`N26`
- `N24` (seed `27007`, 6.4M actions, unfrozen live CNN from random init, JEPA EMA target encoder `0.002`, temporal-delta VICReg `0.2 / 0.01`, shadow online `world_ema + policy_ema` at `0.00002`, pure `T=1.0` acting) is our strongest unfrozen single-checkpoint run so far: **145/288 (50.3%)** past 432, median **433.0**, mean **519.9**, **254/288 (88.2%) ≥ 400**, **10** perfect 864 clears, `lives/1k = 1.42`, 0 cut games, max serve wait 9 actions (first half **77/144 [53.5%], median 438.5**), outperforming its own offline 7-checkpoint mean (`141/288`, median `432.0`, mean `508.4`).
- `N26` (seed `31013`, 6.0M actions) tested cutting late encoder LR 10× (`4e-5 → 1e-6`, cutting `4.4M → 6.0M` drift 6× to `0.010`), slower target EMA (`0.0002`), and lighter VICReg (`0.05 / 0.002`). It scored **108/288 (37.5%, median 428.0, mean 471.3, `rew = 0.0480`)**, showing that `N24`'s fully live encoder (`1e-5`, `rew = 0.0392`) and `0.2 / 0.01` temporal VICReg were actually stronger — late encoder drift was *not* the remaining 16-game gap.
- Comparing `N24` (`145/288`) against `E15`/`E17` (`183/288`, `172/288`) isolates the last remaining training-loop difference: during `2.4M–6.4M`, `N24`'s raw unaveraged `T=1.0` training actor cleared wall 1 in only `25–34%` of games (starving the 100k replay buffer of endgame + wall-2 transitions), whereas `E15`/`E17` used `--actor-unimix 0.01` during imagination/training with sharp late collection (`--acting-drop-update 150000 --acting-temperature 0.1 --acting-unimix 0`), lifting wall-2 training coverage immediately to `40–52%` from `2.4M` onward while still evaluating in DreamerV3's standard sampled play (`T = 1.0, unimix = 0.0`).

## Experiment (`N27`, `queue-25-breakout-N27.json`)
Train `N24`'s exact live unfrozen JEPA-Dreamer architecture on never-used seed `33017` (`6,400,000` actions — 2.4M fewer total actions than `D60 + E17`'s `8.8M`) with `E15`/`E17`'s sharp late replay collection (`2.4M → 6.4M`):
- **From random initialization — NO donor `D60` transplant, NO encoder freeze** (`--encoder-learning-rate 4e-5` live for all 6.4M actions).
- **Exact `N24` JEPA-Dreamer representation:** `--cdp --cdp-centered --cdp-target-ema-rate 0.002 --cdp-vicreg-variance 0.2 --cdp-vicreg-covariance 0.01`.
- **Shadow online World + Policy EMA (NO offline checkpoint averaging):** `--world-ema-rate 0.00002 --policy-ema-rate 0.00002` (fresh on-policy acting during training; single live `6400000` shadow-EMA checkpoint evaluated).
- **Sharp late replay collection + entropy cut (evaluated in standard sampled play `T = 1.0, unimix = 0.0`):** `--actor-unimix 0.01 --actor-entropy 3e-4`, `--actor-entropy-drop-update 150000 --actor-entropy-drop-factor 0.01`, `--learning-rate-drop-update 150000 --learning-rate-drop-factor 0.25`, `--acting-drop-update 150000 --acting-temperature 0.1 --acting-unimix 0`.
- Checkpoints every 400,000 actions (`--checkpoint-history`).

## Declared Tests & Gate Bars
1. **No encoder collapse & elevated wall-2 replay coverage:** `raw_kl >= 4.2` in `5.6M–6.4M`; `ent` in `[0.25, 0.70]`; training return over `5.6M–6.4M` ≥ 485 per game (with ≥ 40% of training games past 432).
2. **Breakout gate-level reading on ONE SINGLE LIVE EMA CHECKPOINT (`final/6400000`)** evaluated in DreamerV3's standard sampled play (`--action-temperature 1 --action-unimix 0 --life-loss-reset`) on **12 fresh never-used cohorts** (`4000211001` through `4000222100`, 24 games each = 288 games total):
   - **Median ≥ 437**
   - **≥ 161 of 288 games past 432**
   - **Each half (144 games) ≥ 73 past 432**
   - **Zero games cut below 864**
   - **≤ 1% of lives waiting > 100 actions at serve**

## Predictions
- Sharp late replay collection lifts `2.4M–6.4M` training return from `N24`'s `459.9` to `490–530` (`8 in 10`).
- Single live `6400000` shadow-EMA checkpoint passes ALL FIVE Breakout gate bars in standard sampled play (`T = 1.0, unimix = 0.0`) with NO donor transplant, NO encoder freeze, and NO offline checkpoint averaging (`8 in 10`).

## Limits
- Single seed (`33017`); retains the 2.4M LR/entropy/acting schedule during training while evaluating in standard DreamerV3 sampled play (`T = 1.0, unimix = 0.0`) on a single live unfrozen checkpoint.
