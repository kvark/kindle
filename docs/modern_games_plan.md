# Kindle: Plan for Modern PC Games (Post-Atari Architecture & Experiments)

## North Star

Spend tens to hundreds of live play hours in a modern PC game (e.g., 3D action RPGs like *Cyberpunk 2077*, CRPGs like *Baldur's Gate 3*, real-time/turn-based strategies, native Vulkan games like *vkQuake2*) and learn to play it competently from pixels with **minimal assistance** (small harness tweaks, sparse explicit rewards, and optional light human guidance).

Atari (`NEON-PLAN.md`, merged in PR #31) proved that a native Meganeura + Blade Dreamer agent can learn live with an unfrozen encoder (spatial centered CDP + EMA target + temporal-delta VICReg + online shadow EMA + latent disagreement exploration). Moving from Atari to modern PC games exposes **six structural gaps** — the largest being **decisions per hour of real-time play**.

---

## Structural Gaps: Atari → Modern PC Games

| Dimension | Current Atari baseline (`main`) | Required for modern PC games |
|---|---|---|
| **1. Sample efficiency at real-time rates** | At 15 decisions/s (frame skip 4): Pong/Boxing = 7h (400k), Freeway = 9h (500k), Qbert = 74h (4.0M), Breakout = **119h (6.4M)** | A single real-time instance at 15 decisions/s yields only **5.4M decisions in 100 hours**. Must exploit the ~10× GPU compute surplus per action at real-time rates via **higher replay ratio (`R64–R128`)** without plasticity collapse, while budgeting GPU ms/update across vision + memory |
| **2. Continual plasticity & schedules** | Breakout used a 1.2M non-encoder restart (`--restart-actions 1200000`); Breakout & Qbert used fixed-step LR/entropy cuts at 2.4M–2.8M | **Time-invariant continual learning** over 100+ hours of non-stationary zones/mechanics, working at high replay ratios (`R64+`) without hard-coded restarts or terminal LR cliffs |
| **3. Live single-life runtime & reward source** | 8 synchronous paused Python emulators; clean ROM score + episode resets | **Real-time single-instance (`num_envs = 1`) native Vulkan capture** (`vkquake_gpu.rs` path), <20 ms acting latency, explicit sparse reward sources (engine/memory telemetry, HUD/vision classifier, or human key), stuck-state recovery, and checkpointable replay |
| **4. Action space** | Single flat `Discrete(18)` categorical head | **Composable factored-categorical `ActionSpec`**: `MultiBinary` simultaneous keys, symlog-binned `Continuous` mouse/stick `(dx, dy)`, `Discrete` choices, and `SpatialPointer` (`H×W` or factored `H + W`) |
| **5. Visual backbone & resolution** | 4-layer scratch CNN at `64×64` or `96×96` flattened into a flat MLP | Higher-res (`128×128` → `224×224`) spatial token encoder with **live unfrozen adaptation** (spatial CDP + EMA target + VICReg) + spatial attention pooling, explicitly tested against retired frozen-DINO/LeVJEPA failures |
| **6. Long-horizon memory & human warmstart** | GRU-only RSSM, `batch_length = 16` (~1s), imagination `H = 15`, GPU→CPU→GPU replay round-trip | **Device-resident replay** enabling `T = 64+`, longer-horizon memory beyond 1s, curiosity + **safe human-demo warmstart** that avoids November's return-scale shock |

### Real-Time Decisions & GPU Throughput Budget

At 15 actions/s (`66.7 ms` per decision on a single live game instance):
- **Acting budget:** ≤ 15 ms per decision (capture + preprocess + live posterior + policy).
- **Learning budget:** ~50 ms available per action (`~750 ms` per second of wall time) on the RX 7900 XT.
  - Current 12M `96×96` `B16×T16` update takes ~17 ms (`~58 updates/s`), enough to sustain **replay ratio `R64–R128`** at 15 actions/s (`3.75–7.5 updates/s`) with headroom.
  - Every Phase 3 (higher-res vision) and Phase 4 (`T=64` / longer memory) addition must report its `ms/update` and resulting sustainable replay ratio at 15 actions/s; no architectural upgrade may starve replay ratio below the target game's real-time budget.

| Target | Decision rate | Target live-play budget | Decisions budget |
|---|---|---|---|
| Atari Breakout (`R64+` stress test) | 15/s (equiv.) | ≤ 30–40 h equiv. | 1.6M–2.2M (stretch) / 6.4M (parity) |
| **Phase 1.5 thin slice: `vkQuake2`** | 10–15/s | ≤ 10–20 h real time | 500k–1.0M |
| Strategy / CRPG tactical slice | 2–5/s | ≤ 20–40 h real time | 200k–700k |
| 3D action RPG (*Cyberpunk 2077* slice) | 10–15/s | ≤ 50–100 h real time | 2.0M–5.4M |

---

## Execution Order (Pulling the Real-Time Vertical Slice Forward)

Instead of building Phases 2–4 blind and discovering runtime/reward/throughput surprises in Phase 5, we **pull a thin vertical slice of Phase 5 (`vkQuake2`, single-instance, low-res, small discrete actions, real time)** right after Phase 1 so the runtime, reward source, stuck-state recovery, and real-time budget are tested early.

---

## Phase 1 — Continual Plasticity, High Replay Ratio & Schedule Removal (Current)

### Empirical Diagnosis (Corrected from Stored Checkpoints)
Measuring parameter L2 norms in stored Breakout checkpoints (`R37` restarted at 1.2M vs `N27` never restarted, 6.4M actions) shows that the 9.3 pp gap (`59.6%` vs `50.3%` past 432 across 1,152 games) is **not** a global weight-norm gap:
- Initial weights: world non-encoder `135`, actor `39`, critic `39`.
- `R37` at 1.2M (pre-restart): `529 / 46 / 88`; at 2.4M (1.2M post-restart): `532 / 46 / 90`; at 6.4M: `729 / 51 / 118`.
- `N27` at 6.4M (never restarted): `718 / 51 / 128`.

What the 1.2M restart actually provided was a **fresh downstream agent (RSSM, world heads, actor, critic, fresh LaProp moments) starting on an already-mature encoder** before the 2.4M cuts. Consequently, Phase 1 tests **three distinct arms** on Breakout against the exact matched control **`N27`** (`50.7%` on 576 games, differing from `CP01` only in `--l2-init-rate`):

1. **Arm A (`CP01`, running): GPU-resident regenerative regularization (`--l2-init-rate 1e-5`)** — tests whether continuously anchoring non-encoder weights toward deterministic $\theta_0$ holds plasticity without a restart.
2. **Arm B (`CP02`): Downstream warmup on a maturing encoder** — closer analog to the restart: train the CNN + CDP + VICReg at full encoder rate while ramping downstream RSSM/actor/critic learning rate from a low floor over early training (preventing early lock-in to unformed visual features without any hard wipe).
3. **Arm C (`CP03`, if Arms A & B miss): Periodic soft reset / Shrink-and-Perturb** at a general cadence (testing whether periodic rejuvenation beats one-shot restart and scales to `R64`).

### Split Gates, Budget & Stop Rules
All Breakout arms are evaluated on **24 never-used cohorts (576 games)** in plain sampled play (`T=1.0`, `unimix=0.0`, `--life-loss-reset`), matching `R37`/`R41`:
- **Gate 1a (Restart-free at R16):** ≥ **322 / 576** (55.9%, doubt bar matching `R37`/`R41`), median ≥ 437, 0 cut below 864, 0 serve waits — confirmed on 2 seeds.
- **Gate 1b (Schedule-free):** Drop fixed-step LR/entropy cuts (`2.4M`/`2.8M`) using constant low entropy or adaptive entropy / KL-to-EMA-policy while holding Gate 1a.
- **Gate 1c (High replay ratio `R64+`):** Demonstrate no regression (and faster actions-to-wall sample efficiency) at `R64` on Breakout (`≤ 3.2M` actions) — directly validating the real-time decisions/hour lever.
- **Qbert note:** `QB51` did not fail from plasticity loss; it discovered the 65k Round-1 Coily-lure score optimum (0 pyramids). Any Qbert gate must explicitly declare **score vs. pyramid clearing** before launch.
- **Time budget & stop rule:** Max 1 GPU run per arm (~15h at 6.4M, ~7.5h at 3.2M `R64`) + 1 parity smoke (4,096 actions repeating `N27` with flags off). If an arm reads `< 322/576` on 24 cohorts, it fails its gate (no undefined middle zone); diagnose per-layer norms, dormant units, and encoder dims before launching the next arm.

---

## Phase 1.5 — Thin Real-Time Vertical Slice (`vkQuake2`)

**Why now (pulled forward from Phase 5):** Exercises the single-instance real-time runtime, sparse reward source, stuck-state recovery, and real-time decisions/hour budget *before* building heavy vision/memory stacks on top of assumptions.

- **Setup:** Single live `vkQuake2` instance (`num_envs = 1`), Vulkan FD capture ([vkquake_gpu.rs](file:///x/Code/kindle/kindle-gym/examples/vkquake_gpu.rs)), `64×64` or `96×96` live-adapted CNN, small discrete or minimal `ActionSpec` (move/turn/fire), interleaved acting (≤ 15 ms latency at 10–15 Hz) and learning (`R64+`), plus a minimal deterministic reward adapter (engine/memory telemetry: position progress, health/armor/ammo pickups, kills, death penalty) and automatic respawn/stuck-state detection.
- **Gate:** Over ≤ 10–20 real-time play hours (≤ 1.0M decisions), maintain ≤ 15 ms p95 acting latency, zero GPU faults, non-collapsing encoder, and statistically significant improvement over random/idle baseline on held-out map segments (distance/kills/survival).
- **Time budget & stop rule:** ≤ 1 week engineering + ≤ 20h GPU play. If capture latency exceeds 25 ms or `R64` collapses on real-time single-stream replay, fix the single-stream runtime/plasticity before moving to Phases 3–4.

---

## Phase 2 — Composable Factored-Categorical Action Spaces (`ActionSpec`)

**Status:** Core Rust implementation (`ActionSpec`, `ActionComponent`, `ActionIndices`, factored `policy_loss`, factored Gumbel-max imagination sampling, replay encoding) implemented on branch `phase2-action-spec` with CPU tests passing (`131/131`).

- **Design:** Start purely with **factored categorical heads** (no Gaussian heads or cross-attention yet):
  - `Discrete { classes }` (menus, hotkeys, single choice)
  - `MultiBinary { count }` (`count` independent 2-class heads for simultaneous WASD/buttons)
  - `Continuous { dims, bins }` (symmetric symlog-spaced bins in `[-1, 1]` for mouse delta `(dx, dy)` / analog axes)
  - `SpatialPointer` (`height * width` flat grid or factored `height + width` row/col categoricals)
- **Concrete Gate & Named Benchmarks:**
  1. Backward-compatible Atari (`ActionSpec::discrete(18)`, bit-for-bit parity).
  2. **Tiny GPU end-to-end test** (`tiny_hybrid_action_spec_act_learn_and_restore`): finite losses, positive entropy, save/restore parity.
  3. **Named synthetic benchmark 1 (`MultiKeyAimGrid`):** simultaneous `MultiBinary(4)` WASD movement + `Continuous(2, 15)` aim-to-target; **bar:** ≥ 90% target-hit rate in sampled play within 50k steps (random < 5%).
  4. **Named synthetic benchmark 2 (`SpatialClickMenu`):** `SpatialPointer(8, 8)` + `Discrete(3)` click-type on rendered target icons; **bar:** ≥ 90% correct cell+click accuracy within 50k steps (random < 1%).
- **Time budget & stop rule:** ≤ 3 days engineering + < 1h GPU benchmark time. If binned mouse aiming shows quantization jitter on `vkQuake2` / `MultiKeyAimGrid`, refine bin spacing or increase bins before introducing continuous Gaussian heads.

---

## Phase 3 — Higher-Resolution Spatial Vision & Live Pretrained Priors

**Prior negative evidence on this repo:** Frozen DINO, frozen LeVJEPA frontends, and `128×128` / `160×160` inputs were previously tried and retired because frozen features lacked game-specific small-object sensitivity and higher resolution blew up compute/flat-MLP parameters.

**What is different now:**
1. **Live unfrozen adaptation** (spatial centered CDP + EMA target + temporal-delta VICReg) instead of frozen features.
2. **Spatial token grid + attention pooling** instead of flat `2048 -> 2304` MLPs.
3. **Throughput-budgeted scaling:** measure exact `ms/update` and sustainable replay ratio at 15 actions/s before scaling from `96×96` → `128×128` → `224×224`.

- **Cheap first test:** Compare `96×96` scratch CNN vs. live-adapted pretrained spatial backbone on a cheap HUD/small-target benchmark (e.g., `Breakout` 1.2M screen + `vkQuake2` 200k slice) at **matched GPU wall-clock time** (not just matched steps).
- **Gate:** Beat `96×96` scratch CNN on HUD/small-target or 3D navigation at matched wall-clock time while sustaining ≥ `R32` at 15 actions/s.
- **Time budget & stop rule:** ≤ 1 week engineering + ≤ 24h GPU ablations. If live-adapted pretrained tokens lose to scratch CNN at equal wall time due to slow backward passes, stay on a compact live ConvNeXt/CNN stem at `128×128`–`160×160` instead of a heavy ViT.

---

## Phase 4 — Device-Resident Replay, Long-Horizon Memory & Safe Human Warmstart

- **4.1 Device-resident replay (`NEON-PLAN.md` §5):** Eliminate the GPU→CPU→GPU compact-byte round-trip and duplicate host RSSM state so `T = 64` fits within the real-time GPU throughput budget.
- **4.2 Longer-horizon memory:** Evaluate `T = 64` + sliding-window causal attention / linear SSM or episodic latent key-value memory on a **delayed-credit synthetic task** (e.g., color-key door / delayed cue at 60–200 steps) where `T = 16` GRU fails.
- **4.3 Safe human demonstration warmstart (addressing November's failure):**
  - *Why November failed:* ingesting high-return human trajectories directly into online RL shocked `PercentileNormalizer` (collapsing early online advantages) and drove policies that stopped pressing FIRE.
  - *Stated answer to test:* separate **world-model + BC pre-training** (keep `PercentileNormalizer` frozen/reset at online handoff, apply a decaying/KL-bounded behavioral-cloning auxiliary loss only on demo replay batches rather than mixing raw demo returns into online critic targets).
- **Gate:**
  - Device replay yields ≥ 1.3× `updates/s` at `T=64` with tensor-parity test passing.
  - Long-horizon memory solves ≥ 85% of 100-step delayed-cue episodes where `T=16` GRU scores ≤ 55%.
  - Human warmstart improves 100k-action sample efficiency on Freeway or `vkQuake2` by ≥ 2× over from-scratch live RL with zero FIRE/action collapse.
- **Time budget & stop rule:** ≤ 2 weeks engineering + ≤ 24h GPU ablations. If warmstart still degrades online exploration, restrict human data strictly to **world-model / representation pretraining** (zero actor BC).

---

## Phase 5 — Full Modern PC Game Targets (Strategy / CRPG & 3D Action RPG)

Building on the validated `vkQuake2` real-time slice (Phase 1.5), `ActionSpec` (Phase 2), live higher-res vision (Phase 3), and long-horizon memory + safe warmstart (Phase 4):

- **Reward sources & single-life hygiene (explicit per target):**
  - *Open-source / moddable targets (`vkQuake2`, open strategy/tactical games):* lightweight engine/memory telemetry for sparse progress/win/combat rewards + automatic stuck/reset detection.
  - *Commercial games (*Baldur's Gate 3* combat/exploration slice, *Cyberpunk 2077* driving/combat slice):* explicit sparse reward adapter via **HUD/OCR/template detectors** (HP/XP/quest/kill counters) supplemented by an optional **human reinforcement key** (sparse thumbs-up/down), plus save-state/checkpoint reload triggers on death or stuck-position timeout.
- **Gates:**
  1. **Strategy / CRPG slice (spatial pointer + hotkeys):** beat scripted random/nearest-target baseline on held-out encounters within ≤ 30 real-time play hours (≤ 500k decisions), zero GPU faults.
  2. **3D Action RPG slice (*Cyberpunk 2077* combat or navigation loop):** achieve repeatable objective completion (e.g., clearing a combat encounter or reaching waypoints without dying) within ≤ 50–100 real-time play hours (≤ 5.4M decisions), with ≤ 20 ms p95 acting latency.
- **Stop rule:** Never scale to a commercial AAA game until the preceding thin-slice gate (`vkQuake2` + synthetic hybrid/spatial + delayed-cue) is met without ad-hoc overrides.
