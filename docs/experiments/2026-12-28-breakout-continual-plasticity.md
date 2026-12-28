# 2026-12-28 — Phase 1: Breakout restart-free continual plasticity (`--l2-init-rate`)

## Objective

Test whether time-invariant, GPU-resident regenerative regularization
(`--l2-init-rate`, pulling non-encoder world and behavior parameters continuously
toward deterministic initial weights $\theta_0$ via `Session::blend_parameters_from`)
eliminates the `--restart-actions 1200000` hack used by `R37`/`R41` on Breakout.

## Background & Hypothesis

- Continuous live-encoder Breakout without a restart (`R27`/`R32`/`R33`) reaches
  ~51–53% past the first wall (432), while adding a one-shot non-encoder wipe at
  1.2M (`R37`+`R41`) reached 687/1,152 (59.6%, median 455.0).
- At `R16`, 1.2M actions is 75,000 updates. A continuous L2-Init rate of
  `--l2-init-rate 1e-5` has an effective half-life of $\ln(2) / 10^{-5} \approx
  69{,}300$ updates (~1.1M actions) with zero policy discontinuity, keeping
  `RmsNorm` scales anchored to `1.0` and leaving `world.representation.encoder.*`
  and `world.target_encoder.*` untouched.
- **Prediction:** `CP01` matches the `R37`/`R41` sampled-play bar with zero
  restart while keeping encoder effective dimensionality $\ge 140$ through 6.4M.

## Experiment Design (Declared Before Launch)

1. **Smoke (`CP00-smoke`, 4,096 actions, ~1 min):**
   - Run the exact `CP01` command for `--steps 4096` to confirm finite losses,
     no VRAM surprise (+~48 MiB for deterministic $\theta_0$ anchors), and
     throughput within 5% of `R41`.
2. **Primary isolation (`CP01`, seed `51003`, 6.4M actions, ~15 h):**
   - Identical to `R37`/`R41` (`12m`, `96×96`, `R16`, `--life-loss-terminal`,
     centered CDP + EMA target `0.002` + temporal-delta VICReg `0.2/0.01` +
     shadow EMA `2e-5`), **removing `--restart-actions 1200000`** and **adding
     `--l2-init-rate 1e-5`**.
   - Single-variable change isolates whether continuous L2-Init replaces the
     1.2M restart before removing the 2.4M/2.8M LR/entropy cuts in `CP03`.
3. **Evaluation protocol:**
   - Single shadow-EMA checkpoint at 6.4M (`final/6400000`), plain categorical
     sampled play (`--action-temperature 1 --action-unimix 0`, `--life-loss-reset`),
     12 never-used cohorts (288 games, 3 episodes × 8 envs × 12 cohorts).
   - **Pass bar:** $\ge 161/288$ (>55.9%) games past 432, median $\ge 437$,
     each 144-game half $\ge 73/144$, 0 games cut below 864, 0 serve waits.
4. **Follow-up / Stop rule:**
   - If `CP01` passes: run held-out confirmation seed `CP02`, then test `CP03`
     dropping fixed-step LR/entropy cuts as well (fully schedule-free continual
     learning).
   - If `CP01` falls below 150/288: diagnose weight norms & encoder dims before
     trying `--l2-init-rate 3e-5` or adding two-timescale downstream warmup.
   - Any GPU kernel fault stops the queue immediately for user review.
