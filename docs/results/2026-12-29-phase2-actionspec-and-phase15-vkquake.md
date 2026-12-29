# Phase 2 (`ActionSpec`) and Phase 1.5 (`vkQuake` Live-RGB) Results (2026-12-29)

Tracked under [Issue #32](https://github.com/kvark/kindle/issues/32), branch `phase2-action-spec`.

## Summary Verdict

| Gate / Check | Result | Bar / Target | Verdict |
| --- | --- | --- | --- |
| `ActionSpec` F64 forward + backward parity (`policy_loss`) | `grad max_diff = 1.14e-8`, `policy/ent/went <= 3.1e-7` | `< 1e-5` | **MET** |
| `ActionSpec` multi-head Gumbel-max GPU parity (`sample_action_spec`) | Exact bit-for-bit match vs CPU reference | Exact | **MET** |
| `tiny_hybrid_action_spec_act_learn_and_restore` (GPU) | Finite losses, save/restore exact parity | Pass | **MET** |
| `tiny_hybrid_action_spec_learns_multi_head_bandit` (GPU, 5 heads) | `91/100` exact hits (`490/500` head acc; `r(opt)=0.962` vs `r(anti)=0.014`) | `>= 80/100` | **MET** |
| Phase 2 Bench 1: `MultiKeyAimGrid` (50k steps, sparse `+1.0`) | `42.0%` eval (`Size4M` live CDP), `49.0%` eval (`Size1M` recon) vs `< 5%` random | `>= 90%` in 50k | **NOT MET** (learns 8–10x random; sample-limited at 50k) |
| Phase 2 Bench 2: `SpatialClickMenu` (50k steps, sparse `1/192`) | `1.0%` eval (`5/500`) after removing posterior shortcut | `>= 90%` in 50k | **NOT MET** (exposes flat-MLP pointer limit; informs Phase 3) |
| Phase 1.5: `vkQuake` E1M1 live-RGB `Size12M` (1024 frames, 95 inline updates) | `p50 = 0.71 ms`, `p95 = 0.98 ms`, `max = 5.52 ms`, `2.86 GB` VRAM, `world_loss 530.8 -> 507.0`, `0` readbacks, `0` GPU faults | `p95 <= 15 ms`, finite live learning, `0` faults | **MET (transport + live learning + latency)** |

## 1. Phase 2: Composable Factored-Categorical `ActionSpec`

Implemented in `kindle/src/dreamer/action.rs` and wired across `config.rs`, `behavior.rs`, `world.rs`, `replay.rs`, `agent.rs`, and `agent/vector.rs`:

- Components: `Discrete`, `MultiBinary`, symlog-binned `Continuous`, `SpatialPointer`, `FactoredPointer`.
- Legacy `ActionSpec::discrete(n)` takes the exact zero-overhead fast path (backward-compatible serialization and Atari parity).
- Direct GPU verification on AMD Radeon RX 7900 XT (`MEGANEURA_DEVICE_ID=0x744c`):
  - `multi_head_policy_loss_matches_f64_forward_and_gradients`: `policy diff = 1.69e-8`, `ent diff = 6.16e-8`, `went diff = 3.05e-7`, `grad max_diff = 1.14e-8` across `MultiBinary(2) + Continuous(1, 5) + FactoredPointer(2, 2)`.
  - `multi_head_sample_action_spec_matches_cpu_reference`: exact match.
  - `tiny_hybrid_action_spec_learns_multi_head_bandit`: `91/100` exact simultaneous 5-head hits (`490/500` per-head accuracy) in `8.7 s`.

### Named Synthetic Benchmarks (`/x/Temp/kindle-phase2-20261229/`)

| Run | Task | Model / Objective | Steps / Updates | Train Hits | Eval Metric | Wall Time |
| --- | --- | --- | --- | --- | --- | --- |
| `guards-bench3` | `MultiKeyAimGrid` | `Size4M` live CDP (`lr=1e-4`, `TR=64`) | `50k / 12,435` | `319 / 1,456` | `42.0%` (`84/200`) | `514 s` |
| `guards-bench4` | `MultiKeyAimGrid` | `Size1M` live CDP (`lr=3e-4`, `TR=64`) | `50k / 12,434` | `338 / 1,459` | `37.5%` (`75/200`, `recent100=45%`) | `443 s` |
| `guards-bench4` | `MultiKeyAimGrid` | `Size1M` recon (`lr=3e-4`, `TR=64`) | `50k / 12,434` | `265 / 1,422` | `49.0%` (`98/200`) | `469 s` |
| `guards-bench4` | `SpatialClickMenu` | `Size1M` recon (`lr=3e-4`, `TR=64`, no leak) | `50k / 12,436` | `298 / 50,000` | `1.0%` (`5/500`) | `462 s` |

### Key Findings from Phase 2 Benchmarks

1. **`MultiKeyAimGrid` learns simultaneous WASD + symlog mouse aim from raw 64x64 RGB**, reaching `42%` (live CDP) and `49%` (reconstruction) vs `< 5%` random and still climbing steeply at 50k steps, though 50k steps with pure sparse `+1.0` reward (~300 hits total) is not enough to reach `90%`.
2. **`SpatialClickMenu` exposed two concrete architectural lessons:**
   - First, spawning a new target only on `hit` created a posterior shortcut (`rpos = 0.986` on replay by detecting target teleportation in `o_{t+1}`, while eval accuracy stayed `0.8%`). Spawning a fresh target every step removes that shortcut.
   - Second, with `8x8x3 = 192` unstructured combinations and pure `1/192` sparse reward (~1.5 hits per cell in 50k steps), a **flat global-vector MLP actor + RSSM** cannot generalize spatially across pointer cells. For strategy / CRPG games (Phase 3), spatial pointer heads should score `(y, x)` directly over spatial CNN feature-map tokens rather than through a flat global MLP, and/or use demonstration warmstart (Phase 4).

## 2. Phase 1.5: `vkQuake` E1M1 Live-RGB Real-Time Slice

Ran `kindle-gym/examples/vkquake_gpu --live-rgb --learn` (full `Size12M`, live unfrozen 64x64 CNN + spatial centered CDP + EMA target + VICReg + shadow EMA + latent disagreement `0.1`, zero frozen encoder, X11 XTest input, Vulkan GPU-FD zero-copy capture) on RX 7900 XT (`guards-vkquake5`, `/x/Temp/kindle-phase2-20261229/vkquake-live-rgb-12m-1024/`):

- **Frames / Updates:** `1,024` live 640x480 Vulkan frames, `95` full `Size12M` learner updates in `9.84 s` (~104 FPS end-to-end).
- **Acting latency:** `p50 = 0.71 ms`, **`p95 = 0.98 ms`** (`15x` under the `15 ms` Phase 1.5 bar), `max = 5.52 ms`.
- **Zero-copy verified:** `acting_pixel_readbacks = 0`, `live_feature_readbacks = 0`; diagnostic frame 64 snapshot verified non-black (`mean_luma = 38.3`, `min = 0`, `max = 255`).
- **Live learning:** `world_loss` decreased monotonically `530.75 -> 521.60 -> 507.00` across the 95 inline updates; `behavior_loss` finite throughout (`4.15 -> 6.34`).
- **Memory & host health:** flat `2.86 GB / 21.30 GB` VRAM (`2.858 -> 2.864 GB`), `host_guard_passed = true`, `0` kernel GPU faults.
- **Note:** This run uses no reward adapter (`reward_adapter = false`, `competence_claim = false`); wiring a sparse telemetry reward + `MultiBinary + Continuous` mouse/WASD `ActionSpec` to `vkQuake` is the direct next step.
