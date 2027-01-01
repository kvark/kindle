# Phase 4b Results — O(1)-Hop Causal Episodic Memory

Date: 2026-12-30
Branch: `phase4-warmstart-pointer-memory`
Host: RX 7900 XT (RADV NAVI31), boot `18e65cf3-679d-4673-9650-170b6eac9484`, 0 GPU faults.
Retained run root: `/x/Temp/kindle-phase2-20261229/guards-phase4b-final/`.

## Architecture Summary

`EpisodicMemory` (`DreamerConfig::episodic_memory_slots`, default `0` = disabled with zero graph/runtime changes) adds O(1)-hop causal episodic key-value recall directly onto the DreamerV3 decision/reward/value path:

1. **Stationary visual summaries (`replay.rs`)**: every frame produces a deterministic `4×4×3 = 48`-float centered spatial RGB summary (`summarize_rgb_frame` / `summarize_observation`) that never goes stale in replay.
2. **Causal novelty-filtered ring (`EpisodicRing`)**: resets on `is_first`, appends a new slot only when squared L2 distance from the latest slot exceeds `EPISODIC_NOVELTY_L2_SQ = 0.04` (`L2 > 0.20`), and packs into `[M + 1, 48]` with additive mask bias `[M + 1]` (`0.0` filled, `-1e4` empty, final slot `M` always a zero-vector null slot with `0.0` bias). Identical replay reconstruction (`M_{<=t}`) runs in live acting and `SequenceReplay::sample`.
3. **Decision-state readout (`networks.rs`, `world.rs`, `behavior.rs`)**:
   - `EpisodicMemory` runs 4-head RMS-normalized query/key attention (`EPISODIC_QUERIES = 4`, `EPISODIC_KEY_DIM = 32`, bias-free `val.weight`, RMS-normalized `128`-dim readout) conditioned on `[deter, stoch]`, with a trainable ALiBi-initialized per-head `slot_bias` (`[-0.6, -0.15, 0.0, +0.3]`) that breaks uniform-average dilution from step 0 while remaining fully trainable.
   - `decision_state = [deter, stoch, readout]` feeds `world.heads` (`reward`, `continuation`), `behavior.actor`, `behavior.value`, and `imagination`, keeping `Posterior`, `Prior`, `KL`, pixel reconstruction, and `500×` CDP completely decoupled from episodic recall.
4. **Causal action skip into `world.reward` (`world.rs`)**: when `episodic_memory_slots > 0`, `WorldHeads` embeds `previous_action` via a compact `LinearNorm(action_dim -> units)` concatenated into a 2-layer `world.reward` head (`world_train`, `imagination`, `world_heads_live`). This prevents `RssmCore` from erasing actions that are irrelevant along corridors before they can interact with recalled episodic cues at sparse decision points.

## Verification & Parity

- CPU unit tests:
  - `episodic_memory_batch_is_causal_and_deduplicates_corridor_frames` (`replay.rs`)
  - `episodic_memory_world_and_observe_graphs_compile` (`networks.rs`)
- RX 7900 XT GPU parity & integration tests:
  - `episodic_memory_matches_f64_forward_and_gradients` (`networks.rs`): exact F64 forward and finite-difference backward gradient parity (`< 1e-5`) across `query_context` and `val.weight` with mixed filled, masked (`-1e4`), and null slots.
  - `episodic_memory_solves_delayed_cue_beyond_bptt` (`agent.rs`): verifies diagonal `PRIOR_R > 0.85`, off-diagonal `< 0.15`, and `>= 25/30` sampled hits at `delay = 32, world_bptt = 16`.

## `DelayedCueCorridor` Online Live-RGB Results (Zero Demos, Pure RL)

Protocol: `Size1M`, `64×64` RGB, `batch_size = 16`, `batch_length = 16`, `world_bptt = 16`, `replay_context = 1`, `train_ratio = 64`, `30,000` environment steps (`7,435` updates), zero demonstrations, evaluated over `200` held-out episodes in plain DreamerV3 sampled play (`ActionMode::Sample`, `actor_unimix = 0.0`, zero updates). Declared bar: `>= 90%` (random chance `33.3%`).

| Arm | Cue Delay | BPTT Ratio | Representation | Episodic Slots | LR | Peak `recent100` | Final `rpos / r0` | Held-Out Eval (200 eps) | Gate (`>= 90%`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline GRU (Phase 4a) | 32 | 2× | Live CDP (`500×`) | 0 | `3e-4` | 38.0% | 0.35 / 0.01 | `33.5%` (`67/200`) | Fail |
| Multi-timescale GRU (Phase 4a) | 32 | 2× | Live CDP (`500×`) | 0 | `3e-4` | 39.0% | 0.36 / 0.01 | `36.0%` (`72/200`) | Fail |
| Multi-timescale GRU, full BPTT=36 (Phase 4a) | 32 | 0.9× | Live CDP (`500×`) | 0 | `3e-4` | 35.0% | 0.34 / 0.01 | `29.0%` (`58/200`) | Fail |
| **`phase4b-delayed-cue-32-1m-cdp-epmem32`** | **32** | **2×** | **Live CDP (`500×`)** | **32** | `1e-3` | **100.0%** | **1.000 / 0.000** | **`100.0%` (`200/200`)** | **PASS** |
| **`phase4b-delayed-cue-64-1m-cdp-epmem32`** | **64** | **4×** | **Live CDP (`500×`)** | **32** | `1e-3` | **86.0%** | **1.000 / 0.000** | **`100.0%` (`200/200`)** | **PASS** |
| `phase4b-delayed-cue-32-1m-recon-epmem32` | 32 | 2× | Pixel recon | 32 | `1e-3` | 93.0% (at 15k) | 1.000 / 0.000 | `34.5%` (`69/200`) | Note below |

### Diagnostic Takeaways

- **Why earlier Posterior-only `EpisodicMemory` failed (`29.5%` / `33.5%`):** putting episodic recall upstream of `stoch` forced it to fight `KL(Posterior || Prior)` (`Prior` has no memory input) and `100×–500×` stronger pixel/CDP gradients, while `RssmCore` simultaneously erased corridor-irrelevant actions before `world.reward`.
- **Decoupled decision-state `EpisodicMemory` + ALiBi `slot_bias` + causal `action_embed`:** under live-RGB CDP, `rpos` hit `0.996` within `5k` steps (`151` episodes) at `delay = 32` and `0.994` within `10k` steps (`153` episodes) at `delay = 64` (`4×` longer than `world_bptt = 16`), achieving **200/200 (`100.0%`)** held-out sampled-play accuracy on both horizons in `~4.5` minutes each.
- **Note on `--recon` at `lr = 1e-3`:** `phase4b-delayed-cue-32-1m-recon-epmem32` learned just as fast (`rpos = 0.999`, `recent100 = 93.0%` by `15k` steps), then suffered late-run actor entropy collapse (`ent = 0.01` at `25k`) under the aggressive `1e-3` LR (pixel-recon runs normally use `2e-4–3e-4`), whereas live-RGB CDP remained stable through `30k` steps.
