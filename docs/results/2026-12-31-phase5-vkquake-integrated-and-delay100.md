# Phase 4b (100-Step Gate) & Phase 5 Integrated `vkQuake` E1M1 Results

Date: 2026-12-31
Branch: `phase4-warmstart-pointer-memory`
Host: RX 7900 XT (RADV NAVI31), boot `18e65cf3-679d-4673-9650-170b6eac9484`, 0 GPU faults.
Retained run roots under `/x/Temp/kindle-phase2-20261229/`:
- `guards-phase5-resume-and-d100/` (`delay = 100` 75k + `vkQuake` 128×128 resume check)
- `guards-phase5-cleanaxes/` (`vkQuake` E1M1 clean-axes random / live-12k / frozen-eval-4k)

## Summary of Changes

1. **Zero-Pixel-Readback GPU Episodic Summary Shader (`summarize_4x4.wgsl`, `preprocess_gpu.rs`, `agent/vector.rs`)**:
   - Added a single-workgroup (`48`-thread) WGSL compute shader `kindle_summarize_4x4` that reduces the preprocessed centered CHW `[3, side, side]` observation directly on GPU into a `4×4×3` (`48`-float, `192`-byte/stream) episodic summary in the same submission as `pixels_to_patches`.
   - Verified `< 1e-5` parity against CPU `summarize_observation` across `64×64`, `96×96`, and `128×128` (`gpu_episodic_summary_matches_cpu_reference`).
   - Wired into `VectorDreamerAgent::observe_gpu` when `episodic_memory_slots > 0`, enabling `EpisodicMemory` on live Vulkan-captured games with `acting_pixel_readbacks = 0`.
2. **Checkpoint Deserialization Fix (`config.rs`)**:
   - Added missing `"rgb128"` variant to `ObservationKind::deserialize` (caught by our first `--resume` test) with unit test `rgb128_and_episodic_config_serde_roundtrip`.
3. **Phase 5 `vkQuake` Harness Upgrades (`kindle-gym/examples/vkquake_gpu.rs`)**:
   - Added `--token-proj`, `--episodic-memory`, `--resume`, `--checkpoint-every`, and `--stuck-steps` soft episode recovery (`< 16` units displacement for `N` decisions).
   - Replaced self-canceling `MultiBinary(5) [W, S, A, D, Space]` in `--hybrid-actions` with mutually-exclusive movement/strafe/turn axes (`Discrete(3) × 3 + MultiBinary(1)`) while preserving backwards-compatible decoding for resumed legacy checkpoints.

---

## 1. Phase 4b — Formal 100-Step Delayed-Cue Gate (`Issue #32 §4.2`)

Protocol: `DelayedCueCorridor`, `Size1M` live-RGB CDP (`500×`), `batch_length = 16`, `world_bptt = 16`, `replay_context = 1`, `--episodic-memory 32`, `lr = 1e-3`, zero demos, pure RL, `200` held-out sampled-play eval episodes (`actor_unimix = 0.0`, zero updates). Issue #32 §4.2 bar: `>= 85%` at 100-step delay (random `33.3%`).

| Cue Delay | BPTT Ratio | Steps / Episodes | Final `rpos / r0` | Held-Out Eval (200 eps) | Wall Time | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| 32 (baseline GRU, 0 slots) | 2.0× | 30k / 909 | 0.35 / 0.01 | `33.5%` (`67/200`) | 4.3m | Fail |
| 32 (`EpisodicMemory(32)`) | 2.0× | 30k / 909 | 1.000 / 0.000 | **`100.0%` (`200/200`)** | 4.4m | **PASS** |
| 64 (`EpisodicMemory(32)`) | 4.0× | 30k / 461 | 1.000 / 0.000 | **`100.0%` (`200/200`)** | 4.5m | **PASS** |
| 100 (`EpisodicMemory(32)`, 45k) | 6.25× | 45k / 445 | 0.999 / 0.000 | `62.5%` (`125/200`, climbing `73%` recent) | 6.8m | In progress |
| **100 (`EpisodicMemory(32)`, 75k)** | **6.25×** | **75k / 742** | **0.999 / 0.000** | **`100.0%` (`200/200`)** | **11.3m** | **PASS (`>= 85%`)** |

---

## 2. Phase 5 — Integrated Live-Vulkan `vkQuake` E1M1 (`Size12M`, `128×128 + SpatialTokenProjector(32) + EpisodicMemory(32)`)

Protocol: Native Vulkan FD capture (`15 Hz` decision rate, `action_repeat = 4`), `Size12M` live-RGB CDP (`500×`), `128×128` + `SpatialTokenProjector(32)` + `EpisodicMemory(32)` (GPU `4×4×3` summaries), mutually-exclusive hybrid FPS `ActionSpec` (`Discrete(3) × 3 + MultiBinary(1)`), binary pose SHM novel-cell (`+1.0`) + kill (`+5.0`) reward, `episode_steps = 256`, `stuck_steps = 96`, `train_ratio = 64`, `disagreement_scale = 0.1`, `lr = 1e-4`, `warmup = 200`.

| Arm | Decisions / Updates | Mean Cells/Ep (Early → Late) | Mean Max Dist (Early → Late, Peak) | Total Reward | Stuck Resets | Act `p50 / p95` | Update `p50` / Max TR @ 15 Hz | Pixel Readbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cleanaxes-random-4k` | 4,096 / 0 | `2.04` (`2.00 → 2.08`) | `35.0` (`35.8 → 34.3`, peak `91.1`) | `24` | `15` (`65%`) | `1.14 / 1.59 ms` | — | `0` |
| **`cleanaxes-live-12k`** | **12,288 / 2,992** | **`2.65` (`2.22 → 3.07`)** | **`67.6` (`54.5 → 80.7`, peak `148.1`)** | **`89`** | **`19` (`35%`)** | **`0.89 / 1.12 ms`** | **`196.2 ms` / `87.0`** | **`0`** |
| **`cleanaxes-eval-4k` (resumed, frozen)** | **4,096 / 0** | **`3.06` (`+50.0%` vs random)** | **`71.1` (`2.03×` random, peak `93.3`)** | **`37` (`+54%`)** | **`9` (`-40%`)** | **`1.10 / 1.59 ms`** | **— (frozen)** | **`0`** |

### Real-Time & Integration Bars
- **Acting latency:** `p95 = 1.12–1.59 ms` (`9×–13×` under the `15 ms` real-time bar) with live `128×128` CNN + `SpatialTokenProjector(32)` + GPU `4×4×3` episodic summaries + `EpisodicMemory(32)` + `0` pixel readbacks.
- **Real-time learning throughput:** `196.2 ms/update` (`Size12M`, `128×128 + proj32 + epmem32`), sustaining **`TR = 87.0`** at 15 Hz real-time play (`2.7×` above the `R32` bar, headroom above `R64`).
- **Checkpoint round-trip & held-out gain:** Restored `rgb128` + `SpatialTokenProjector(32)` + `EpisodicMemory(32)` checkpoint cleanly with `0` updates and sustained **`+50.0%` cells/ep** and **`2.03×` mean displacement** over the matched `4,096`-step random baseline (`0` GPU faults across all runs).
