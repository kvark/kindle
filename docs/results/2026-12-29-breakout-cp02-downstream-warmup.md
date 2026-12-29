# 2026-12-29 — Phase 1 Arm B (`CP02`): Breakout downstream warmup (Gate 1a Not Met)

## Summary

**Verdict: Gate 1a NOT MET (`250 / 576 = 43.4%` > 432; bar `322 / 576 = 55.9%`; matched control `N27`: `50.7%`; restarted `R37`+`R41`: `59.6%`).**

Ramping non-encoder world and behavior LR from `0.1× → 1.0×` over the first 75,000 updates (1.2M actions) while keeping the encoder at full `4e-5` (with cuts at 225,000 updates = 3.6M) outperformed Arm A (`CP01`, `38.2%`) and finished with healthy late training returns (`471.3` mean in `5.6M–6.4M`) and normal parameter L2 norms (`world_non_enc 734.8`, `actor 52.1`, `critic 123.8`), **but** still trailed the plain no-restart control `N27` (`50.7%`) in sampled play and missed Gate 1a cleanly.

## 24-Cohort Sampled Evaluation (`CP02` `final/6400000`)

Plain categorical sampled play (`--action-temperature 1 --action-unimix 0`, `--life-loss-reset`), 24 never-used cohorts (`4003201001`–`4003224001`, 3 episodes × 8 envs = 24 games/cohort, 0 GPU faults, `26m36s` total):

| Cohort set | Games > 432 | Median | Mean | Halves | Cut < 864 | Min / Max |
|---|---|---|---|---|---|---|
| **Set A** (12 cohorts, 288 games) | **129 / 288 (44.8%)** | 429.0 | 501.2 | 58 / 71 | 0 | 183 / 864 |
| **Set B** (12 cohorts, 288 games) | **121 / 288 (42.0%)** | 431.0 | 508.7 | 63 / 58 | 0 | 168 / 864 |
| **Pooled (24 cohorts, 576 games)** | **250 / 576 (43.4%)** | **430.5** | **504.9** | **129 / 121** | **0** | **168 / 864** |
| Arm A `CP01` (`--l2-init-rate 1e-5`, 576 games) | 220 / 576 (38.2%) | 428.0 | 472.4 | 103 / 117 | 0 | 121 / 864 |
| Control `N27` (no restart, 576 games) | ~292 / 576 (50.7%) | 431.0 | — | — | 0 | — |
| Restarted `R37`+`R41` (1.2M restart, 1,152 games) | 687 / 1,152 (59.6%) | 455.0 | — | — | 0 | — |

## Training Curve & Norms

| Action window | `CP02` mean (`> 432`) | `N27` mean (`> 432`) |
|---|---|---|
| `(0.0M, 1.2M]` | 43.4 (0.0%) | 124.8 (0.2%) |
| `(1.2M, 2.4M]` | 276.9 (0.9%) | 341.1 (2.5%) |
| `(2.4M, 3.6M]` | 349.8 (2.0%) | 439.7 (28.5%) |
| `(3.6M, 4.8M]` | 434.6 (24.8%) | 449.8 (33.4%) |
| `(4.8M, 5.6M]` | 462.4 (34.5%) | 462.0 (33.3%) |
| `(5.6M, 6.4M]` | 471.3 (33.8%) | 463.5 (35.2%) |

Parameter L2 norms (`initial` → `1.2M` → `2.4M` → `3.6M` → `6.4M`):
- Encoder: `20.4 → 20.9 → 21.2 → 21.7 → 21.8`
- World non-encoder: `122.9 → 333.1 → 557.3 → 712.3 → 734.8`
- Actor: `39.2 → 42.5 → 47.2 → 51.3 → 52.1`
- Critic: `39.2 → 76.1 → 96.7 → 115.4 → 123.8`

## Diagnosis & Stop Rule Action

1. Slowing downstream LR during `0–1.2M` depressed early exploration/returns (`43.4` vs `N27`'s `124.8`), delaying when the encoder first saw brick-clearing/tunnel frames, while still retaining early downstream weights and LaProp moments rather than starting fresh on a mature encoder.
2. Per the declared stop rule (`< 322/576`, do not tune endlessly on Breakout before testing Phases 1.5 and 2), **stopping Phase 1 Breakout sweeps here** and moving immediately to GPU verification of **Phase 2 (`ActionSpec` + `MultiKeyAimGrid` + `SpatialClickMenu`)** and **Phase 1.5 (`vkQuake` live-RGB real-time slice)**.
