# 2026-12-29 — Phase 1 Arm B (`CP02`): Breakout downstream warmup on a maturing encoder

## Objective

Test whether **two-timescale downstream warmup** (`--downstream-warmup-updates 75000 --downstream-warmup-floor 0.1`) — letting the live CNN encoder learn at full rate (`4e-5`) while non-encoder world and behavior parameters ramp linearly from `0.1×` to `1.0×` over the first 75,000 updates (1.2M actions at `R16`) — eliminates Breakout's `--restart-actions 1200000` hack without any hard reset.

## Hypothesis & Rationale

- Arm A (`CP01`, `--l2-init-rate 1e-5`) failed Gate 1a (`220/576 = 38.2%`), confirming the Issue #32 review's diagnosis that `R37`/`R41`'s +9.3 pp advantage over `N27` (`59.6%` vs `50.7%`) is **not** a global weight-norm effect.
- What `R37`/`R41`'s 1.2M restart actually gave was:
  1. Non-encoder world and behavior weights not prematurely locked onto early unformed visual features during `0 → 1.2M`, and
  2. A full `2.4M` (`150,000`-update) full-rate downstream training window on the mature encoder (`1.2M → 3.6M`) before the `0.25×` LR / `0.01×` entropy / `0.1` acting cuts, followed by `2.8M` sharp play (`3.6M → 6.4M`).
- `CP02` replicates both properties continuously in a single uninterrupted life (exact same `6.4M` total budget, zero restart, zero L2-Init):
  - Updates `0 → 75,000` (`0 → 1.2M`): encoder at full `4e-5`; non-encoder world & behavior ramp linearly `0.1× → 1.0×` (keeping CDP predictive gradients and early ball-bouncing exploration alive while avoiding early lock-in).
  - Updates `75,000 → 225,000` (`1.2M → 3.6M`): full `1.0×` LR across all modules (matching `R37`/`R41`'s exact 2.4M full-rate window on the mature encoder).
  - Updates `225,000 → 400,000` (`3.6M → 6.4M`): standard cuts (`0.25×` LR, `0.01×` entropy, `0.1` acting temperature).

## Experiment Design (Declared Before Launch)

1. **Smoke (`CP02-smoke`, 4,096 actions, ~30s):**
   - Exact `CP02` command for `--steps 4096`: verify finite losses, ~145 actions/s, ~4.3 GiB VRAM, 0 GPU faults.
2. **Primary run (`CP02`, seed `52003`, 6.4M actions, ~14h):**
   - `N27` command + `--downstream-warmup-updates 75000 --downstream-warmup-floor 0.1`, with `--learning-rate-drop-update 225000 --actor-entropy-drop-update 225000 --acting-drop-update 225000` (zero `--restart-actions`, zero `--l2-init-rate`).
3. **Evaluation protocol (24 never-used cohorts = 576 games):**
   - Single shadow-EMA checkpoint at 6.4M (`final/6400000`), plain categorical sampled play (`--action-temperature 1 --action-unimix 0`, `--life-loss-reset`), 24 never-used cohorts (`4003201001`–`4003224001`, 576 games).
   - **Pass bar (Gate 1a):** $\ge \mathbf{322 / 576}$ (55.9%, doubt bar matching `R37`/`R41`, significantly above `N27`'s 50.7%), median $\ge 437$, 0 games cut below 864, 0 serve waits.
   - **Fail / stop rule (no undefined gap):** $< 322 / 576$ counts as **not met**. Do not tune endlessly on Breakout before moving to Phase 1.5 (`vkQuake2` real-time slice) and Phase 2 (`ActionSpec` GPU verification & synthetic benchmarks).
   - Any GPU kernel fault stops the queue immediately for user review.
