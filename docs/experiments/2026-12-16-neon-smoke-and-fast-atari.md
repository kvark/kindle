# 2026-12-16 — NEON-PLAN Stage 1: Smoke & Fast Atari Validation

## Goal
Validate the `NEON-PLAN.md` Phase 1–3 implementation (commit `ff4d56d5`) on the RX 7900 XT before committing multi-hour GPU time to full live unfrozen Breakout training:
1. **Smoke (`queue-01-smoke.json`, 32,768 actions + restore eval):** Verify stability, finite losses, `CategoricalGpu` default decoding, binary continuation calibration, bias-corrected `PercentileNormalizer`, `--cdp-spatial` + VICReg (`var=1.0, cov=0.04`), and `--policy-ema-rate 0.002` checkpoint save/restore (`policy_ema.safetensors`) from random initialization (unfrozen, no transplant).
2. **Fast Atari multi-game validation (`queue-02-fast-atari.json`):** Validate the exact same unfrozen live-learning recipe (no transplant, no freeze, single live EMA checkpoint, standard sampled play `T=1.0`, `unimix=0.0`, sticky `0.25`, 18 actions) on **Pong (`ALE/Pong-v5`)** and **Boxing (`ALE/Boxing-v5`)** (~250k–400k actions each) and compare **Track B (Spatial CDP + VICReg)** vs **Track A (Clean Pixel Reconstruction)** on a fast Breakout screen (~400k–600k actions).

## Bars & Predictions
- **Smoke (`queue-01-smoke.json`):**
  - Completes 32,768 actions with zero NaNs, GPU headroom ≥ 2,048 MiB, throughput ≥ 145 actions/s (faster than flat 10M-param CDP's ~144 actions/s), `replay_continuation_target_mean` near `0.99–1.00` (binary `{0, 1}`), and exact restore of `policy_ema.safetensors` in Job 2.
- **Fast Atari validation:**
  - Pong (`ALE/Pong-v5`, sticky 0.25, 18 actions, sampled play): mean/median ≥ +15 within 400k actions (unfrozen, single live EMA checkpoint).
  - Boxing (`ALE/Boxing-v5`, sticky 0.25, 18 actions, sampled play): mean/median ≥ +70 within 400k actions (unfrozen, single live EMA checkpoint).
- **Breakout live screen (unfrozen, no transplant):**
  - Compare Track B (Spatial CDP + VICReg) vs Track A (Clean Pixel Reconstruction) at matched budget (~600k–1.0M actions) on training return, ball/reward prediction calibration, and encoder stability to pick the strongest track for the full 5.2M Breakout gate run.

## Limits
- Smoke tests numerical health, throughput, and checkpointing only; not a game-playing reading.
- Fast Atari validation uses never-used seeds (`19001`, `19007`, `19013`, `19019`, ...) and fresh held-out evaluation cohorts.
