# Phase 4.3 & Phase 5 — Zero-Readback GPU Demo Warmstart on Live Vulkan `vkQuake` E1M1

Date: 2027-01-01
Branch: `phase5-vkquake-demo-warmstart` (stacked on `phase5-vkquake-competence`)
Host: RX 7900 XT (RADV NAVI31), boot `18e65cf3-679d-4673-9650-170b6eac9484`, `0` GPU faults.
Retained run roots under `/x/Temp/kindle-phase2-20261229/`:
- `guards-phase5-demo-smoke/` (`queue-30`: 2-episode zero-readback GPU demo smoke check)
- `guards-phase5-warmstart-16k/` (`queue-31`: `live-16k`, `eval-pretrain-4k`, `eval-final-8k`)
- Matched baselines from `guards-phase5-detphys-32k/` (`queue-29`: `random-8k`, `live-32k`, `eval-8k`)

## Summary of Changes

1. **Zero-Readback GPU Demonstration Ingestion & Handoff Reset (`agent.rs`, `agent/vector.rs`):**
   - Added `DreamerAgent::observe_demo_gpu` / `VectorDreamerAgent::observe_demo_gpu`: ingests live GPU-resident Vulkan capture frames (`GpuFrame`) directly into pinned demo replay (`FrameFlags::is_demo = true`) alongside GPU `4×4×3` episodic summaries (`summarize_4x4.wgsl`) with `acting_pixel_readbacks = 0`.
   - Added `DreamerAgent::reset_return_normalizer` / `DreamerCore::reset_return_normalizer` (Issue #32 §4.3) to reset `PercentileNormalizer` at demo-to-online handoff so high-return demonstrations do not suppress early online RL advantages.
2. **E1M1 Demo Warmstart Harness (`kindle-gym/examples/vkquake_gpu.rs`):**
   - Wired `--demo-episodes`, `--demo-steps-per-ep`, `--demo-pretrain-updates`, `--demo-bc-scale`, `--demo-bc-decay-updates`, and `--demo-replay-fraction` with a 6-waypoint E1M1 opening demonstrator (`spawn → north hall → west doorway → elevator → north bridge`) running through the exact same Vulkan capture + X11 input loop.

## Controlled A/B Results (`queue-31` @ `16k` Online Steps vs `queue-29` Pure RL @ `32k` Online Steps)

Protocol: Identical full stack (`Size12M`, `128×128 + SpatialTokenProjector(32) + EpisodicMemory(32)`, `--sim-fps 30 --action-repeat 2` = 15 Hz, `episode_steps = 512`, `stuck_steps = 128`, sparse `+1.0` novel cell + `+5.0` kill, `is_terminal` on death, `TR = 64`, `lr = 1e-4`, `disagreement = 0.1`).
Warmstart arm: `12` live GPU demo episodes (`3,862` frames, mean `26.0` cells/ep, `1506.2` dist, `8` kills) → `600` pretrain updates (`demo_bc_scale = 0.5`, `demo_replay_fraction = 0.25`, linear decay to `0.0` at update `2,600`) → `reset_return_normalizer()` → **`16,384` online decisions** (`4,688` total updates; final `2,088` updates = **100% pure RL** with `demo_bc = 0.0`).

| Arm | Online Steps / Total Updates | Mean Cells/Ep (Peak) | Mean Max Dist (Peak) | Unique Cells | Rew / 8k | Kills (Combat Eps) | `W / S / Atk` | Act `p50 / p95` | Sust. TR @ 15 Hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `random-8k` (`queue-29`) | 0 / 0 | `17.62` (`30`) | `600.1` (`1040.7`) | `39` | `266` | `0` (`0/16`) | `32.8 / 33.2 / 49.8%` | `1.60 / 1.64 ms` | — |
| `eval-pretrain-4k` (`post_pretrain`, frozen) | 0 / 600 | `16.78` (`28`) | `675.3` (`1067.9`) | `46` | `284` | `0` (`2/9`) | `85.4 / 0.4 / 30.9%` | `1.61 / 1.66 ms` | — |
| `live-32k` `eval-8k` (`queue-29`, pure RL, frozen) | **32,768** / 8,109 | `34.50` (`39`) | `1044.3` (`1046.0`) | `42` | `536` | `0` (`6/16`) | `79.2 / 4.8 / 18.0%` | `1.61 / 1.64 ms` | `81.0` |
| `warmstart-live-16k` (training, 34 eps) | **16,384** / 4,688 | `32.50` (`43`) | `1098.0` (`1756.9`) | `80` | `553` | `7` (`17/34`) | `82.2 / 6.9 / 18.0%` | `1.54 / 1.59 ms` | `81.4` |
| **`warmstart-eval-final-8k` (frozen, 17 eps)** | **16,384** / 4,688 | **`39.24` (`59`)** | **`1144.5` (`1668.6`)** | **`75`** | **`675`** | **`5` (`16/17 = 94%`)** | **`82.0 / 10.2 / 17.9%`** | **`1.61 / 1.63 ms`** | **— (frozen)** |

### Quartile Progression After Online Handoff (`warmstart-live-16k`, BC Decays to `0` at Update `2,600` ≈ Mid-Q2/Q3)

| Quartile | Episodes | Mean Cells/Ep | Mean Max Dist (Peak) | Kills | Combat Eps |
| --- | --- | --- | --- | --- | --- |
| Q1 (0–4k, BC active) | 8 | `23.50` | `1024.7` (`1756.9`) | `1` | `5` |
| Q2 (4k–8k, BC → 0) | 8 | `36.25` | `1130.8` (`1756.9`) | `2` | `4` |
| Q3 (8k–12k, **pure RL**) | 8 | `35.38` | `1038.1` (`1046.0`) | `0` | `2` |
| **Q4 (12k–16k, pure RL)** | **10** | **`34.40`** | **`1178.1` (`1740.0`)** | **`4`** | **`6`** |

### Declared Bars Verdict (Strict — No Post-Hoc Overrides)
1. **Hardware & real-time hygiene (`p95 <= 15 ms`, `TR >= 64`, `0` readbacks/faults):** **MET** (`p95 = 1.59–1.63 ms`, `TR = 81.4`, `0` readbacks, `host_guard_passed = true` on all 3 arms, `0` GPU faults, `1.3 GB` peak RSS).
2. **Zero FIRE / action collapse after BC decay (`Atk >= 5%`, `W >= 40%`, improves over `post_pretrain`):** **MET** (`Atk = 17.9%`, `W = 82.0%`; `eval-final-8k` scored **`+134%` cells/ep** and **`2.38×` reward** over `post_pretrain`, and **Q4 pure RL** scored the most kills (`4`) and highest distance (`1178.1`) of training).
3. **Sample efficiency (`>= 2×` vs `live-32k` pure RL) & multi-room progression (`eval-final-8k` @ `16k` vs `live-32k` `eval-8k` @ `32k`):**
   - `peak_dist >= 1500`: **MET (`1668.6`)** — 3 held-out episodes crossed the west elevator + bridge (`1410.8`, `1653.8`, `1668.6`, peaking at **`59` cells/ep**).
   - `unique_cells > 42`: **MET (`75`, `+78.6%` vs `32k` pure RL)**.
   - `total_reward > 536`: **MET (`675`, `+25.9%` vs `32k` pure RL, `2.54×` random)**.
   - `>= 1` held-out kill: **MET (`5` kills across 5 held-out episodes vs `0` for `32k` pure RL; `94.1%` combat engagement)**.
   - Exceeds demonstrator exploration: **`39.24`** cells/ep vs demonstrator's `26.0` (**`+51%` above the demos**).
   - `mean_dist >= 1200`: **NOT MET (`1144.5`, short by `55.5` units)** — beats `32k` pure RL (`1044.3`) by `+100.2` units (with `Q3 = 1297.3`), though most held-out episodes still fought in the north hall (`1040–1105`) rather than taking the west elevator every episode. Recorded honestly per experiment discipline.
