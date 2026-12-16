# 2026-12-16 — `N21`: Live Unfrozen Breakout Gate Run (`NEON-PLAN.md`, seed `21011`)

## Context
- Stage 1 passed both fast Atari gates on the first try with identical unfrozen `NEON-PLAN.md` code (commit `ff4d56d5`):
  - **Pong (`pong02`, 400k, R32):** 24/24 wins, mean **+15.17**, median **+15.0**.
  - **Boxing (`boxing03`, 400k, R32):** 24/24 wins, mean **+97.04**, median **+98.0** (10/24 perfect 100–0 knockouts).
- Stage 2 (`breakout04`, 1.0M screen, seed `19019`, unfrozen from scratch, no transplant, no freeze, `T=1.0`, `unimix=0.0`, single live EMA checkpoint) reached **mean 342.50, median 374.0** (max 423, 10/24 games at 398–423) at only 1.0M actions — outpacing `U13` (`0.8M–1.2M = 274.6`) and matching `E17`'s early pace without any donor encoder. `vicreg` stabilized at `0.0375`, `raw_kl` reached `6.93`, and binary continuation calibrated to `0.9961 / 0.9961`. Policy entropy crept to `1.81 nats` as `return_scale` reached `146`, confirming the need for late entropy sharpening under 18-action Atari aliasing.

## Experiment (`N21`, `queue-05-breakout-N21.json`)
Train a single live Breakout agent (`ALE/Breakout-v5`, `published`, sticky `0.25`, 18 actions, 12m, RGB96, B16/T16, R16, replay 100k compact, `--life-loss-terminal`, 5,200,000 actions, never-used seed `21011`) with `NEON-PLAN.md` live learning:
- **From random initialization — NO donor encoder transplant, NO encoder freeze** (`--encoder-learning-rate 4e-5` live for all 5.2M actions).
- **Spatial per-location CDP + VICReg anti-collapse:** `--cdp --cdp-centered --cdp-spatial --cdp-vicreg-variance 1.0 --cdp-vicreg-covariance 0.04`.
- **Phase 1 correctness fixes:** bias-corrected `PercentileNormalizer`, binary continuation `{0, 1}` + external `discount = 1 - 1/333`, default `CategoricalGpu`.
- **Online Policy EMA (NO offline checkpoint averaging):** `--policy-ema-rate 0.0003` (3,333-update effective window ≈ 53k actions).
- **Standard sampled acting throughout (NO `T=0.1` acting hack):** `--actor-unimix 0`, `T = 1.0` throughout; `--learning-rate-drop-update 150000 --learning-rate-drop-factor 0.25`; `--actor-entropy-drop-update 150000 --actor-entropy-drop-factor 0.01`.
- Checkpoints every 200,000 actions (`--checkpoint-history`).

## Declared Tests & Gate Bars
1. **No encoder collapse:** `vicreg` stays `< 0.15` through 5.2M; no 400k training stretch after 1.6M drops more than 15% below the highest earlier stretch; training return over 4.4M–5.2M ≥ 450 per game.
2. **Gate-level reading on a SINGLE LIVE EMA CHECKPOINT (`final/5200000`)** evaluated in DreamerV3's standard sampled play (`T=1.0`, `unimix=0.0`, `--life-loss-reset`) on **12 never-used cohorts** (`4000091001` through `4000102100`, 24 games each = 288 games total):
   - **Median ≥ 437**
   - **≥ 161 of 288 games past 432**
   - **Each half (144 games) ≥ 73 past 432**
   - **Zero games cut below 864**
   - **≤ 1% of lives waiting > 100 actions at serve**

## Predictions
- Live unfrozen encoder holds steady without collapse through 5.2M (`8 in 10`).
- Training return over 4.4M–5.2M reaches 470–530 (`7 in 10`).
- Single live `5200000` Policy EMA checkpoint passes the 288-game sampled-play gate without offline checkpoint averaging (`6 in 10`).

## Limits
- Single seed (`21011`); a passing reading demonstrates live unfrozen single-checkpoint gate performance on one seed and motivates a second-seed confirmation if desired.
- Retains a 2.4M LR + entropy schedule under 18-action Atari aliasing.
