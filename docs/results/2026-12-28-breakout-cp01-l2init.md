# 2026-12-28 — Phase 1 Arm A (`CP01`): Breakout `--l2-init-rate 1e-5` (Gate 1a Not Met)

## Summary

**Verdict: Gate 1a NOT MET (`220 / 576 = 38.2%` > 432; bar `322 / 576 = 55.9%`; matched no-restart control `N27`: `50.7%`; restarted `R37`+`R41`: `59.6%`).**

Constant `--l2-init-rate 1e-5` on non-encoder weights degraded Breakout performance relative to the exact matched no-restart control `N27` (`-12.5 pp`). Build parity against `N27` is confirmed (`18/18` episodes exact match over 4,096 actions with `--l2-init-rate` off), isolating the regression strictly to `--l2-init-rate 1e-5`.

## Build Parity (`CP00-parity-N27-4096`)

- Exact `N27` command (4,096 actions, seed `33017`, `--l2-init-rate` omitted) run on the `CP01` binary (`4ce46cb7…`) and `atari_vector_cp01.py`:
  - **18/18 episodes exact bit-for-bit match** (`stream`, `episode`, `episode_return`, `episode_length`, `run_step`) against stored `N27`.

## 24-Cohort Sampled Evaluation (`CP01` `final/6400000`)

Plain categorical sampled play (`--action-temperature 1 --action-unimix 0`, `--life-loss-reset`), 24 never-used cohorts (`4003101001`–`4003124001`, 3 episodes × 8 envs = 24 games/cohort, 0 GPU faults, `24m29s` total):

| Cohort set | Games > 432 | Median | Mean | Halves | Cut < 864 | Min / Max |
|---|---|---|---|---|---|---|
| **Set A** (12 cohorts, 288 games) | **103 / 288 (35.8%)** | 426.0 | 466.0 | 45 / 58 | 0 | 125 / 864 |
| **Set B** (12 cohorts, 288 games) | **117 / 288 (40.6%)** | 428.0 | 478.8 | 59 / 58 | 0 | 121 / 864 |
| **Pooled (24 cohorts, 576 games)** | **220 / 576 (38.2%)** | **428.0** | **472.4** | **103 / 117** | **0** | **121 / 864** |
| Matched control `N27` (no restart, 576 games) | ~292 / 576 (50.7%) | — | — | — | 0 | — |
| Restarted `R37`+`R41` (1.2M restart, 1,152 games) | 687 / 1,152 (59.6%) | 455.0 | — | — | 0 | — |

## Diagnosis: Why `--l2-init-rate 1e-5` Regressed

### 1. Training Curve Comparison (`CP01` vs `N27`)

| Action window | `CP01` mean (`> 432`) | `N27` mean (`> 432`) |
|---|---|---|
| `(0.0M, 1.2M]` | 89.9 (0.0%) | 124.8 (0.2%) |
| `(1.2M, 2.4M]` | 303.6 (2.0%) | 341.1 (2.5%) |
| `(2.4M, 3.6M]` | **433.9 (26.4%)** | 439.7 (28.5%) |
| `(3.6M, 4.8M]` | 420.9 (22.8%) | 449.8 (33.4%) |
| `(4.8M, 5.6M]` | 415.3 (22.2%) | 462.0 (33.3%) |
| `(5.6M, 6.4M]` | **413.4 (23.1%)** | **463.5 (35.2%)** |

### 2. Parameter L2 Norm Collapse After the 2.4M LR Drop

| Checkpoint | Encoder | World non-encoder | Actor | Critic |
|---|---|---|---|---|
| `CP01` initial | 20.4 | 122.9 | 39.2 | 39.2 |
| `CP01` 1.2M | 20.9 | 366.2 | 42.8 | 75.6 |
| `CP01` 2.4M (pre LR cut) | 21.2 | **380.8** | **43.1** | **84.0** |
| `CP01` 4.0M (post 0.25× LR cut) | 21.2 | **207.4** | 40.5 | 78.6 |
| `CP01` 6.4M | 21.3 | **166.8** | **39.7** | 70.6 |
| `N27` 6.4M (control) | — | 718 | 51 | 128 |
| `R37` 6.4M (restarted) | — | 729 | 51 | 118 |

Two clear causes:
1. **Unscaled pull across the `0.25×` LR cut at 2.4M:** Because `apply_world_l2_init` / `apply_behavior_l2_init` applied a constant `1e-5` blend even after the 4× LR drop at 150k updates, the pull toward $\theta_0$ became 4× stronger relative to gradient steps, shrinking `world_non_enc` from `380.8 → 166.8` and `actor` from `43.1 → 39.7` (nearly back to initial `39.2`), actively erasing learned capacity between 2.4M and 6.4M.
2. **Even before 2.4M, `1e-5` was over-regularizing:** At full LR (`0–2.4M`), `CP01` trailed `N27` (`89.9` vs `124.8`, `303.6` vs `341.1`), confirming the Issue #32 review's diagnosis that `R37`/`R41`'s +9.3 pp gain over `N27` is **not** a global weight-norm effect.

## Next Actions

1. Fixed `apply_world_l2_init` / `apply_behavior_l2_init` in `agent.rs` to scale `l2_init_rate` by `config.learning_rate_drop(learner_step)` (matching decoupled weight decay semantics).
2. Ready to proceed to **Arm B (`CP02`: downstream warmup on a maturing encoder)** or pull forward **Phase 1.5 (`vkQuake2` real-time vertical slice)** per [docs/modern_games_plan.md](../modern_games_plan.md).
