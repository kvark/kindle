# 2026-12-16 — NEON-PLAN Stage 2: Unfrozen Breakout 1.0M Live Screen

## Context
Stage 1 validated the `NEON-PLAN.md` live-learning stack (commit `ff4d56d5`: Phase 1 correctness fixes + `--cdp-spatial` + VICReg `var=1.0, cov=0.04` + `--policy-ema-rate 0.002`, unfrozen from scratch, no transplant, `T=1.0, unimix=0.0`, sticky `0.25`, 18 actions) on two Atari games with identical hyperparameters:
- **Pong (`pong02`, 400k, R32):** 24/24 wins (100%), mean **+15.17**, median **+15.0** (passes Pong gate).
- **Boxing (`boxing03`, 400k, R32):** 24/24 wins (100%), mean **+97.04**, median **+98.0**, min 87, max 100 (10/24 perfect 100-0 knockouts; passes Boxing gate by +20 pts over prior best).

## Experiment (`queue-04-breakout-screen.json`)
Screen the exact same unfrozen live-learning stack on **Breakout (`ALE/Breakout-v5`)** at 96×96, 12m, B16/T16, R16, `--life-loss-terminal`, for **1,000,000 actions** on never-used seed `19019`, followed by a 24-game frozen sampled evaluation (`--life-loss-reset`, `T=1.0`, `unimix=0.0`) of the single live `1000000` EMA checkpoint.

- **No donor encoder transplant** (random init).
- **No encoder freeze** (live encoder throughout).
- **No acting temperature hack** (`T=1.0, unimix=0.0` throughout).
- **No offline checkpoint averaging** (online Policy EMA `0.002`).

## Bars & Decision Rules
Compare against `U13` (prior unfrozen live encoder from scratch: 0–0.4M = 11.5, 0.4–0.8M = 134.5, 0.8–1.2M = 274.6):
- **Advance to full 5.2M gate run if:**
  - 0.6M–1.0M training return ≥ 180 per game (competitive with or beating `U13`),
  - `vicreg` stays bounded (< 0.15) and `raw_kl` stays healthy (no encoder collapse),
  - 24-game sampled eval of the 1.0M live EMA checkpoint shows strong ball tracking and clean serves.
- Also read `policy_entropy` over 0.6M–1.0M to decide whether constant `actor_entropy = 3e-4` sharpens naturally on Breakout under `actor_unimix = 0` or whether a lower/scheduled entropy coefficient is needed for the 5.2M gate run.
- **Fallback if 0.6M–1.0M < 120:** Run Track A (clean pixel reconstruction 96×96, unfrozen) at 1.0M for direct head-to-head comparison.

## Limits
- Single seed 1.0M screen; not a gate reading (the gate requires a full run evaluated on 12 never-used cohorts = 288 games).
