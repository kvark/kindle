# Phase 1.5b (`vkQuake` E1M1 Learning) and Phase 3 (`128x128` Spatial Attention Vision) Results (2026-12-29)

Tracked under [Issue #32](https://github.com/kvark/kindle/issues/32), branch `phase2-action-spec`.

## 1. Phase 1.5b: `vkQuake` E1M1 Live-RGB Real-Time Learning vs Random Baseline

Added hybrid FPS `ActionSpec` (`MultiBinary(5)` `[W, S, A, D, Space]` + `Discrete(3)` `[Left, Straight, Right]`), 15 Hz action repeat (`--action-repeat 4` at 60 Hz ticks), binary pose telemetry (`--pose-env`, sparse `+1.0` per novel `96x96` horizontal cell and `+5.0` per kill, spawn-aware episode resets via `map e1m1`), and `--random-policy` to `kindle-gym/examples/vkquake_gpu.rs`.

**Protocol (RX 7900 XT, `96x96` live-RGB `Size12M`, zero frozen encoder, zero pixel readbacks, 256-decision episodes):**

| Arm | Decisions / Episodes | Updates | Early 1/3 Cells / Dist | Late 1/3 Cells / Dist | All-Ep Mean Cells / Dist | Peak Dist | Acting `p50 / p95` | Wall Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Random baseline** (`vkquake-e1m1-96-random-4k`) | `4,096 / 16` | `0` | `1.80 / 42.4` | `2.83 / 67.8` | `2.31 / 51.3` | `96.6` | `0.77 ms / 1.16 ms` | `12.5 s` |
| **Live-RGB `Size12M` learner** (`vkquake-e1m1-96-live-12m-12k`, `TR=64`, `lr=1e-4`, `disagreement=0.1`) | `12,288 / 48` | `2,993` | `2.44 / 58.0` | **`3.56 / 61.3`** (`mid: 3.62`) | **`3.21 / 58.8`** | **`139.2`** | **`0.59 ms / 0.74 ms`** | `425.5 s` |

- **Verdict:** **Phase 1.5b bar MET.** In ~7 minutes of wall time (~14 minutes of in-game E1M1 time) with zero demonstrations and zero frozen encoder, the live-RGB `96x96` `Size12M` learner exceeded both the random baseline (**+54% cells/ep**, **+44% peak distance**) and its own early third (**+46% cells/ep**), strongly shifting simultaneous key frequencies toward forward-left alcove escape (`W: 6,775` vs `S: 4,323`; `A: 8,512` vs `D: 4,709`), with `p95 = 0.74 ms` and `0` GPU faults.

## 2. Phase 3: `128x128` Live RGB + Bounded `SpatialAttentionPool`

Implemented in `kindle/src/dreamer/config.rs`, `kindle/src/dreamer/networks.rs`, and `kindle/src/vision/preprocess_gpu.rs`:

- Enabled `ObservationKind::Rgb { side: 128 }` (`8x8 = 64` spatial CNN tokens).
- Added optional `rgb_attention_pool_queries: Option<usize>` (`SpatialAttentionPool`: learned 2D token positional embeddings + `RmsNorm` key projection + learned query bank cross-attention via Meganeura `matmul_bt` / `softmax` / `batch_matmul`).
- Keeps `Posterior::obs0` input width bounded to `Q * C` (`16 * 128 = 2,048` at `Size12M`, `3x` smaller than unpooled `128x128`) while preserving full dense `8x8 = 64` spatial tokens for `cdp_spatial` and temporal-delta VICReg.
- **Verification:**
  - `rgb128_attention_pool_bounds_posterior_width_and_compiles` (CPU): PASS.
  - `spatial_attention_pool_matches_f64_forward_and_gradients` (GPU): PASS (`< 1e-5` exact F64 forward and finite-difference gradient parity on `encoded` and `queries`).

### Throughput-Budgeted Resolution Scaling on Real `vkQuake` E1M1 (`Size12M` Live-RGB + CDP + VICReg + Disagreement)

Each run executes `1,024` live 640x480 GPU-FD Vulkan frames (`4x` action repeat, `94` inline `Size12M` updates at `TR=32`) on RX 7900 XT (`/x/Temp/kindle-phase2-20261229/phase3-scale-*`):

| Resolution | Spatial Tokens | Attention Pool | Acting `p50 / p95` | Update `p50 / p95` | Sustainable `train_ratio` @ 15 Hz | Peak VRAM | World Loss (94 updates) | GPU Faults |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`64x64`** | `4x4 = 16` | `None` | `0.62 ms / 1.13 ms` | `83.3 ms / 87.9 ms` | **`204.8`** | `2.97 GB` | `553.6 -> 432.3` | `0` |
| **`96x96`** | `6x6 = 36` | `Q = 16` | `0.60 ms / 1.11 ms` | `127.4 ms / 128.9 ms` | **`133.9`** | `4.57 GB` | `551.2 -> 455.3` | `0` |
| **`128x128`** | `8x8 = 64` | `Q = 16` | **`0.67 ms / 0.89 ms`** | **`185.8 ms / 187.4 ms`** | **`91.9`** | **`6.89 GB`** | `555.3 -> 477.0` | `0` |

- **Takeaway:** Live unfrozen `128x128` `Size12M` runs at `< 1 ms` p95 acting latency, sustains **`train_ratio ~ 92`** at 15 Hz real-time play (nearly `3x` the Atari `TR = 32` budget), and uses `6.89 GB / 21.30 GB` VRAM (`14.4 GB` free for a concurrent 3D PC game).
