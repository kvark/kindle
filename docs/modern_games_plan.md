# Kindle: Plan for Modern PC Games (Post-Atari Architecture & Experiments)

## North Star

Spend tens to hundreds of live play hours in a modern PC game (e.g., 3D action RPGs like *Cyberpunk 2077*, CRPGs like *Baldur's Gate 3*, real-time/turn-based strategies, native Vulkan games like *vkQuake2*) and learn to play it competently from pixels with **minimal assistance** (small harness tweaks, sparse explicit rewards, and optional light human guidance).

Atari (`NEON-PLAN.md`, merged in PR #31) proved that a native Meganeura + Blade Dreamer agent can learn live with an unfrozen encoder (spatial centered CDP + EMA target + temporal-delta VICReg + online shadow EMA + latent disagreement exploration). Moving from Atari to modern PC games exposes **five structural gaps** that this plan attacks in order, keeping every piece minimal, general, and testable.

---

## Structural Gaps: Atari → Modern PC Games

| Dimension | Current Atari baseline (`main`) | Required for modern PC games |
|---|---|---|
| **Continual plasticity** | Breakout used a hard-coded 1.2M agent restart (`--restart-actions 1200000`); Breakout & Qbert used fixed-step LR/entropy cuts at 2.4M–2.8M | **Time-invariant continual learning** over 100+ hours of non-stationary zones/mechanics with zero hard-coded restarts or terminal LR cliffs |
| **Action space** | Single flat `Discrete(18)` categorical head | **Composable hybrid `ActionSpec`**: multi-binary simultaneous keys (WASD/hotkeys/clicks), continuous mouse/stick `(dx, dy)`, and **spatial pointer** `(x, y)` over the encoder grid |
| **Visual backbone** | 4-layer scratch CNN at `64×64` or `96×96` flattened into a flat MLP | **Higher-res (`224×224`+) spatial token encoder** (ViT / ConvNeXt stem) with pretrained general vision priors adapted **live** via spatial CDP + VICReg + spatial attention pooling (readable HUDs, text, minimaps, distant 3D targets) |
| **Memory & sparse credit** | GRU-only RSSM, `batch_length = 16` (~1s), imagination `H = 15`, GPU→CPU→GPU replay round-trip | **Device-resident replay** enabling `T = 64+`, longer-horizon memory (Transformer/SSM or episodic recall over latent states), curiosity + **light human-demo replay warmstart** |
| **Live single-life runtime** | 8 synchronous paused Python emulators | **Real-time single-instance (`num_envs = 1`) native Vulkan capture** (`vkquake_gpu.rs` path) with <20 ms acting latency, interleaved/async learning, and checkpointable multi-session replay |

---

## Phase 1 — Continual Plasticity & Zero Fixed-Step Schedules (Current)

**Goal:** Eliminate fixed-step hacks (`--restart-actions`, fixed-step LR/entropy drops) using principled, time-invariant mechanisms that preserve plasticity indefinitely.

### Why Breakout needed the 1.2M restart
Continuous live training without a restart already reaches ~51–53% past the first wall on Breakout (and passes Pong, Boxing, Freeway, and Qbert `QB49` with zero restart). The 1.2M restart closed the remaining ~7–8 pp (`~52% → 59.6%`) by wiping **primacy bias** in the non-encoder networks (RSSM, world heads, actor, critic): early updates run plain LaProp with `weight_decay = 0` on rapidly shifting early CNN features, causing weight-norm growth and early low-score lock-in.

### Implementation
1. **GPU-resident regenerative regularization (`--l2-init-rate` / L2-Init, Kumar et al. NeurIPS 2023):**
   - Continuously blend non-encoder `world.*` and `behavior.*` parameters toward their deterministic initial snapshot $\theta_0$ (generated from `config.seed` via `initialize_d3`, requiring zero checkpoint format changes and ~48 MiB VRAM for 12M):
     $$\theta \leftarrow (1 - \alpha)\,\theta + \alpha\,\theta_0$$
   - Applied on GPU via `Session::blend_parameters_from` right after each world/behavior optimizer step.
   - Keeps `RmsNorm` scales anchored to `1.0` (unlike naive L2 toward `0.0`), preserves matrix rank/scale, and gives a continuous half-life of $\ln(2)/\alpha$ (e.g. $\alpha = 10^{-5} \Rightarrow$ ~69k updates ≈ 1.1M actions at `R16`) with **zero policy discontinuity**.
   - Leaves `world.representation.encoder.*` and `world.target_encoder.*` untouched so learned visual features never erode.
2. **Decoupled weight decay (`--weight-decay`):**
   - Expose Meganeura's built-in `session.set_weight_decay(wd)` (LaPropW) as a clean baseline control and optional regularizer.
3. **Diagnostic follow-ups if needed:**
   - Two-timescale downstream warmup (ramping behavior/dynamics LR while early vision forms).
   - Adaptive entropy / KL-to-EMA-policy regularization to replace fixed-step entropy cuts.

### Phase 1 Gate
- **Breakout (restart-free):** Single continuous run from random initialization with **zero `--restart-actions`** matching `R37`+`R41` (≥ 161/288 past 432, median ≥ 437 on held-out cohorts, 2 seeds).
- **Qbert / Freeway sanity:** Confirm continual plasticity does not regress Freeway (unassisted) and improves multi-seed stability on Qbert without fixed-step schedules.

---

## Phase 2 — Composable Hybrid & Spatial Action Spaces (`ActionSpec`)

**Goal:** Generalize `DreamerConfig`, `world.rs`, `behavior.rs`, `replay.rs`, and bindings from `action_count: usize` (`Discrete(N)`) to a composable `ActionSpec`:
- `Discrete(n)` (Atari, menu/dialogue choices, hotkeys)
- `MultiBinary(k)` (simultaneous keyboard/mouse buttons: WASD + sprint + jump + crouch + attack)
- `Continuous { dims, low, high }` (mouse delta `(dx, dy)`, camera/aiming, analog steering — bounded Gaussian or discretized two-hot bins)
- `SpatialPointer { height, width }` (cross-attending from `deter`/`stoch` over the encoder's `H×W` spatial token grid to click tiles, units, enemies, dialogue options, or UI elements)

### Phase 2 Gate
- Backward-compatible Atari (`ActionSpec::discrete(18)`).
- Passing unit/GPU gradient checks + synthetic benchmark tasks exercising simultaneous multi-binary + continuous aiming + spatial-pointer clicking in one unified Dreamer loop.

---

## Phase 3 — High-Resolution Spatial Vision & Live Pretrained Priors

**Goal:** Scale perception from `96×96` scratch CNNs to readable modern-game frames (`224×224`+):
1. **Spatial token backbone:** Patch stem / ConvNeXt / ViT producing an `H×W×C` token grid (e.g. `14×14` or `16×16`) with **attention pooling** into the RSSM posterior (eliminating flat `2048 -> 2304` MLPs that blow up parameter count with resolution).
2. **Pretrained vision priors adapted live:** Initialize the encoder from a general self-supervised vision/video backbone (building on `kindle/src/vision/levjepa.rs` or DINOv2/SigLIP weights) and keep it **live** with low encoder LR + spatial centered CDP + EMA target + temporal-delta VICReg so it reads 3D scenes, UI, and text immediately while adapting to game-specific visual cues.

### Phase 3 Gate
- Match or beat scratch CNN on Breakout/Qbert at equal budget AND demonstrate clear wins on a 3D / UI-rich benchmark where `96×96` scratch CNN fails (e.g. small-HUD / 3D corridor navigation).

---

## Phase 4 — Device-Resident Replay, Long-Horizon Memory & Human Warmstart

**Goal:** Stretch credit assignment from ~1 second (`T = 16`, `H = 15`) to minutes of tactical/strategic play while keeping sparse-reward exploration tractable:
1. **Device-resident replay (`NEON-PLAN.md` §5):** Remove the GPU→CPU→GPU compact byte round-trip and duplicate host RSSM state so `batch_length = 64+` runs cheaply on GPU.
2. **Longer-horizon memory:** Augment or replace the pure GRU recurrence with a longer-context sequence block (sliding-window causal attention / linear SSM / episodic latent memory over recent minutes) so the world model remembers quest goals, map topology, and turn-based state.
3. **Human demonstration replay seeding ("minimal assistance"):** Use `observe_recorded` (already in `agent.rs`) + a lightweight capture recorder to seed the replay buffer with 15–30 minutes of human gameplay and warm-start the world model + BC-regularized actor before handing off to autonomous live RL + latent disagreement curiosity.

---

## Phase 5 — Real-Time Single-Life Native Games (Progressive Targets)

Build on [vkquake_gpu.rs](file:///x/Code/kindle/kindle-gym/examples/vkquake_gpu.rs) and zero-copy Vulkan FD capture to run live single-instance (`num_envs = 1`) games with <20 ms acting latency and asynchronous/interleaved updates, scaling across three representative modern-game genres:
1. **3D real-time FPS (`vkQuake2`):** Multi-binary WASD/fire + continuous mouse look + 3D spatial vision + sparse progress/kill/health rewards.
2. **Spatial-pointer strategy / CRPG slice (tactical strategy / *Baldur's Gate 3* combat & navigation):** Spatial pointer `(x, y)` + hotkeys + high-res UI/text vision + long-horizon credit assignment + sparse combat/XP/quest rewards.
3. **Open-world 3D action RPG (*Cyberpunk 2077*):** Full stack — high-res live-adapted vision, simultaneous keyboard + continuous mouse, long-horizon memory, light human warmstart, sparse mission/combat rewards, and multi-hour continual plasticity.
