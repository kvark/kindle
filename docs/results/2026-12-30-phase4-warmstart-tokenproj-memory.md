# Phase 4a/4b & Spatial Token Projector Results (2026-12-30)

Tracked under [Issue #32](https://github.com/kvark/kindle/issues/32), branch `phase4-warmstart-pointer-memory` (stacked on `phase2-action-spec`).

## Summary of Implementations

1. **Safe Demonstration Warmstart (`config.rs`, `replay.rs`, `behavior.rs`, `world.rs`, `agent.rs`, `agent/vector.rs`):**
   - Added `FrameFlags::is_demo`, pinned non-evicting demo stream in `SequenceReplay` (works with both host and device-resident replay), `demo_replay_fraction` batch mixing, and decaying multi-head BC loss (`demo_bc_scale`, `demo_bc_decay_updates`).
   - Added encoder-shaping frozen-actor BC gradient in `world.rs` when `actor_critic_gradient && demo_bc_scale > 0`, so recorded demonstrations directly shape the live CNN encoder and RSSM posterior without extra actor passes.
   - Exposed `DreamerAgent::begin_demo_episode` and `DreamerAgent::observe_demo_multi`.
2. **Spatial Token Channel Projector (`SpatialTokenProjector`, `rgb_token_proj_channels` in `config.rs`, `networks.rs`):**
   - Shared per-token 1x1 `LinearNorm` projection (`[batch, T, C] -> [batch, T * proj]`) preserving exact `(y, x)` spatial slots with zero global-average dilution while keeping `Posterior::obs0` bounded (`64 * 32 = 2,048` at `128x128`, identical width to `64x64`).
3. **Long-Horizon Memory Benchmark & Multi-Timescale GRU (`DelayedCueCorridor`, `multi_timescale_gru`):**
   - Added `DelayedCueCorridor` (`kindle-gym/src/hybrid_bench.rs`): frame 0 shows one of 3 cue colors; frames `1..delay` are identical neutral corridor frames; frame `delay` presents a yellow decision gate awarding `+1.0` for matching frame 0's cue (random `33.3%`).
   - Added chrono-spaced GRU update gate biases (`-1.0` to `-4.5` across RSSM blocks) in `networks.rs`.

## Empirical Results (RX 7900 XT, `0` GPU Faults)

### 1. `MultiKeyAimGrid` (Simultaneous `MultiBinary(4)` WASD + `Continuous(2, 15)` Aim, Live-RGB CDP)

| Run | Demos / Pretrain | Online Steps | Eval Hit Rate (`200` eps) | Recent Train Hit | Notes |
| --- | --- | --- | --- | --- | --- |
| No demos (`guards-bench3`, `Size4M` CDP) | `0` | `50,000` | `42.0%` (`84/200`) | `29.0%` | Baseline |
| Behavior-only BC (`guards-phase4a-demo`, `Size4M` CDP) | `50` eps (`115` steps) / `500` | `25,000` | `68.5%` (`137/200`) | `65.0%` | BC decayed to `0` at upd `4000` |
| **Encoder-shaping BC (`guards-phase4-all`, `Size4M` CDP)** | **`100` eps (`236` steps) / `500`** | **`25,000`** | **`83.0%` (`166/200`)** | **`87.0%`** | Climbed `62% -> 87%` under pure RL after BC reached `0` |

### 2. `SpatialClickMenu` (`FactoredPointer(8, 8) + Discrete(3)`, `1/192 = 0.52%` Random)

Controlled A/B isolating every bottleneck (`Size4M`, `free_nats = 6.0 > ln(192) = 5.26`, `200` demo eps, `15k` online steps, same seed `20296` for the `128x128` pair):

| Run | Vision Front-End | `eval_y` | `eval_x` | `eval_click` | Exact Joint `eval_acc` | Train Hits (`15k` steps) | Root Finding |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `guards-bench4` | `64x64` recon, `fn=1`, no demos | — | — | — | `1.0%` | `298` (`50k`) | `1/192` exploration + `fn=1 < ln(192)` |
| `guards-phase4-confirm` | `128x128 + SpatialAttentionPool(16)`, recon, `fn=6` | `16.0%` | `12.6%` | `32.6%` | `0.6%` | `79` | Uniform-init cross-attention dilutes `1/64` target `64x` |
| `guards-phase4-mt` | `64x64` unpooled, recon, `fn=6` | `51.8%` | `47.4%` | `57.6%` | `16.0%` (`46.5%` peak) | `4,688` | `4x4` tokens alias `8x8` tiles `2x2` (`~50%` axis cap) |
| **`guards-phase4-proj32`** | **`128x128 + SpatialTokenProjector(32)`, recon, `fn=6`** | **`93.4%`** | **`95.4%`** | **`83.8%`** | **`74.2%` (`371/500`)** | **`10,618` (`77.0%` recent)** | **`8x8` exact spatial slots + zero dilution (`142x` random!)** |

**Key architectural lesson for Phase 3:** At `128x128`, `SpatialTokenProjector(32)` beats `SpatialAttentionPool(16)` by **`123x`** on exact spatial click accuracy (`74.2%` vs `0.6%`, `95.4%` X / `93.4%` Y) at the **exact same `2,048` posterior width** and with fewer FLOPs, because per-token 1x1 channel reduction preserves each `(y, x)` spatial slot from step 0 without global-average dilution of small icons/UI targets.

### 3. `DelayedCueCorridor` (`delay = 32`, Pure RL, Zero Demos, Random `33.3%`)

| Run | Sequence / BPTT | Multi-Timescale GRU | Eval Accuracy (`200` eps) | `rpos` | Verdict |
| --- | --- | --- | --- | --- | --- |
| `guards-phase4-all` | `B_len=16`, `bptt=16`, `ctx=24` | Off | `33.5%` (`67/200`) | `0.317` | Baseline forgets cue across 32 steps |
| `guards-phase4-mt` | `B_len=16`, `bptt=16`, `ctx=24` | On (`-1.0..-4.5`) | `36.0%` (`72/200`) | `0.368` (peak `0.511`) | Slow decay suppresses write & forget equally |
| `guards-phase4-confirm` | `B_len=36`, `bptt=36`, `ctx=1` | On (`-1.0..-4.5`) | `29.0%` (`58/200`) | `0.243` | Even full 36-step BPTT cannot push 1/33 sparse reward gradient past `500x` CDP + KL |

**Key architectural lesson for Phase 4b:** Recurrent GRU memory alone (even with chrono-spaced update biases and `world_bptt = 36`) cannot reliably propagate a sparse 1-of-33 reward gradient back through 32 neutral corridor steps under `500x` CDP + KL pressure. Solving `DelayedCueCorridor` (`>= 90%`) will require **O(1)-hop episodic key-value attention** over cached past episode states so step `t` attends directly back to step `0` in a single differentiable hop.
