# Kindle Live-Learning Training Plan (`NEON-PLAN.md`)

## 1. Objective & Diagnosis

Kindle's goal is **live, single-life learning while acting** using a DreamerV3-like world model and actor-critic on Meganeura + Blade, without hand-made visual priors, teacher guidance, or offline crutches.

Breakout currently meets the sampled-play gate (`E15`: 183/288 past 432, median 460.5; `E17`: 172/288, median 456.5), **but the current recipe is not true live learning**:
1. **Frozen transplanted encoder:** The CNN encoder is transplanted from an older run (`D60` at 3.6M) and frozen from update 1 (`atari_vector.py`), masking representation collapse in the CDP objective.
2. **Offline 7-checkpoint weight averaging:** A single live checkpoint (`E17` at 5.2M) passes the wall in only **51/144 (35.4%)** games in sampled play, whereas the offline arithmetic mean of checkpoints 4.0M–5.2M reaches **86/144 (59.7%)**.
3. **Hard-coded 2.4M step schedules and acting/imagination mismatch:** At update 150,000 (2.4M actions), learning rates drop 4×, actor entropy drops 100× (`3e-4 -> 3e-6`), and environment acting switches to `T = 0.1` while imagination stays at `T = 1.0`.
4. **Latent numerical and implementation bugs** in return normalization, continuation discounting, zero-unimix KL, freeze boundary handling, and GPU↔CPU replay round-trips.

### What Is Already Verified Sound
- Categorical straight-through RSSM (`world.rs`, `networks.rs`) and KL balancing (`dynamics=1.0`, `representation=0.1`, free nats).
- Symmetric outer-inward symexp `TwoHotBins` encoding/decoding (`distributions.rs`).
- Lambda-return alignment and episode/life-loss boundary masking (`distributions.rs`, `agent.rs`, `atari_vector.py`).
- Pre-update parameter consistency across posterior, imagination, world update, behavior update, and slow-critic EMA (`agent.rs`).
- Policy score-function and entropy signs (`behavior.rs`) and lossless compact-byte RGB replay (`preprocess.wgsl`, `replay_pack.wgsl`, `replay.rs`).

---

## 2. Phase 1 — Core Correctness & Numerical Hygiene

Fix concrete algorithmic/implementation bugs before running new representation or stability ablations. All items are unit-testable on CPU (plus short GPU smoke parity checks).

### 1.1 Bias-Corrected Return Normalization (`distributions.rs`)
- **Current issue:** `PercentileNormalizer` initializes `low = 0.0, high = 0.0` and updates `s <- (1 - r) * s + r * p` (`r = 0.01`) with **no EMA bias correction**. For the first ~200 updates, `high - low` underestimates the true 95th–5th percentile spread by up to 100×, inflating early advantages whenever returns exceed `minimum_scale = 1.0`.
- **Change:** Track update count `step` (persisted in checkpoint metadata with backward-compatible default) and divide `low`/`high` by `corr = 1.0 - (1.0 - rate)^step` (matching upstream DreamerV3 `Normalize`), or initialize `low`/`high` on the first batch.
- **Verification:** Unit tests verifying unbiased scale on step 1, smooth tracking under step changes, and checkpoint save/restore parity.

### 1.2 Binary Continuation Head + External Discount Bound (`world.rs`, `agent.rs`)
- **Current issue:** `world.continuation` is trained with BCE against soft target `(1 - is_terminal) * (1 - 1/H)` (= `0.997`), and imagination runs `lambda_returns(..., discount = 1.0)` using raw `sigmoid(logit)`. Predicted `gamma = sigmoid(logit)` is unbounded above `0.997`: a `+1.1` logit overshoot triples effective horizon from `333` to `~1,000`, while a `-1.2` undershoot shrinks it to `~100`.
- **Change:** Train `world.continuation` on exact binary `{0.0, 1.0}` (`1 - is_terminal`), and multiply by `config.continuation_discount()` (`1 - 1/H`) explicitly inside imagination `lambda_returns` and `continuation_weights`. This guarantees `gamma <= 1 - 1/H` regardless of logit calibration.
- **Verification:** Unit tests on terminal/alive boundaries and short Breakout smoke verifying stable imagined continuation calibration and return scales.

### 1.3 Safe `categorical_kl` When `unimix == 0.0` (`networks.rs`)
- **Current issue:** `DreamerConfig::check` permits `unimix == 0.0`, and `mixed_log_probabilities` uses `log_softmax` for that case, but `categorical_kl` still takes `log(softmax(logits))`, risking `0.0 * -inf = NaN` if logits saturate.
- **Change:** Use `mixed_log_probabilities` inside `categorical_kl` (and keep `posterior` from `mixed_probabilities` or `exp(log_probs)` with safe masking) so `unimix == 0.0` is numerically safe.
- **Verification:** Unit/GPU test with saturated logits (`±100.0`) and `unimix = 0.0` asserting finite KL and gradients.

### 1.4 Clean Encoder Freeze Semantics & Zero-Cost Frozen Forward (`runtime.rs`, `world.rs`)
- **Current issue:**
  1. `encoder_freeze_update = Some(1)` checks `learner_step >= update`, so update `0` is only frozen accidentally because `learning_rate_warmup = 1000` yields `lr = 0` on step 0. With `warmup = 0`, step 0 silently mutates a "frozen" encoder.
  2. Freezing via `lr_multiplier = 0.0` still differentiates through the full 4-layer 96×96 CNN, computes conv weight gradients, runs AGC, and updates LaProp moments on every step of a 10-hour run.
- **Change:** Allow `encoder_freeze_update = Some(0)` (or an explicit `freeze_encoder: bool`) and, when permanently frozen from step 0, apply `stop_gradient` right after `encoder.forward` in `world::build_training_graph` so autodiff omits the CNN backward pass and optimizer state entirely.
- **Verification:** Verify identical forward/world gradients and measurable wall-clock speedup on a frozen-encoder smoke.

### 1.5 Verify `BlockLinear` Fan-In Initialization (`runtime.rs`, `networks.rs`)
- **Current issue:** `d3_fan_in` computes `blocks * input_per_block` (`8 * in`) rather than `input_per_block` for `[blocks, in, out]` tensors. `dynhid0` is followed by `RmsNorm` (scale-invariant), but `dyngru` has no post-norm, shrinking initial GRU gate logits by `sqrt(8) = 2.83×`.
- **Change:** Cross-check against pinned upstream DreamerV3 `e3f02248`'s `BlockLinear` initializer. If upstream uses `in_per_block`, fix `d3_fan_in` for 3D block weights; otherwise document the exact upstream parity.

---

## 3. Phase 2 — True Live Representation Learning (Eliminate Frozen Transplanted Encoders)

### Root Cause of Collapse in Current CDP
In `world.rs` + `world/cdp.rs`:
- The target `e_t = Enc(x_t)` and batch mean `cdp_center` are detached (`stop_gradient`).
- Batch-mean centering prevents rank-0 constant collapse (`e_t = c`), **not rank-1/low-rank subspace collapse** (`e_t = c_t * u`). A slowly varying predictable direction `u` drives cosine distance toward `0`, creating a positive feedback loop through `FuturePredictor(deter_{t+1}) -> RssmCore -> Posterior -> Enc(x_t)` that concentrates variance into a few content-free dimensions by ~2.2M actions while `representation_kl` pushes the posterior to ignore `e_t`.
- `FuturePredictor::Cdp` (`world.rs:157`) is a flat `2048 -> 2304 -> 2304` MLP (**10.03M parameters** — almost half the model) computing a single global cosine distance over all `6×6×64 = 2,304` features, where a 2×4 Breakout ball is <3% of spatial cells.

### Two Clean Tracks to Evaluate (Pre-Declared Ablations, From Scratch, Unfrozen)

#### Track A — Clean DreamerV3 Pixel Reconstruction Baseline (96×96 / 64×64)
- Re-test the already-implemented `rgb::Decoder` (`reconstruction = 1.0, future_prediction = 0.0`) from scratch with **no freeze and no transplant**, using Phase 1 fixes, life-terminal training, byte replay, and clean DreamerV3 shared learning rate (`4e-5`).
- **Why first:** Provides an honest, non-collapsing, standard DreamerV3 live-learning reference under the current protocol (`sticky 0.25`, 18 actions, sampled play) and establishes how much of Breakout's difficulty was CDP-specific vs. actor/batch/entropy-specific.

#### Track B — Non-Collapsing Spatial Latent Prediction (Live JEPA-Dreamer)
Replace the flat 10M global-cosine CDP head with a principled non-collapsing spatial latent objective:
1. **Spatial per-location predictor:** Predict `6×6` spatial feature tokens (each 64-d) from `deter_t` using a lightweight spatial decoder/projection (e.g., `BlockLinear` / small conv trunk → `6×6×64`, ~1M params instead of 10M) and average the loss **per spatial location** so every cell — including the 1 cell containing the ball — carries equal weight regardless of background energy.
2. **Explicit anti-collapse regularization on `Enc(x_t)`:**
   - **Option B1 (EMA target encoder + SIGReg/VICReg):** Predict `EMA_Enc(x_t)` (slow Polyak copy of `Enc`, preventing rapid drift) AND apply a variance + covariance (or isotropic Gaussian / SIGReg) regularizer directly to live `Enc(x_t)` (non-detached!) so effective rank stays high across all channels without hurting small-object sensitivity.
   - **Option B2 (Spatial / Temporal InfoNCE):** Per-location contrastive loss against in-batch and cross-time negatives from the same `6×6` grid, which inherently prevents both mean and low-rank subspace collapse without tuning separate variance/covariance weights.
3. **Unified learning rate:** Target a single world learning rate (or modest encoder ratio) instead of the brittle `6e-6 / 4e-5 / 4e-4` (67×) three-way split.

### Phase 2 Gate
A single run **from random initialization, unfrozen for the full run, no donor transplant**, passing the Breakout sampled-play gate (≥161/288 past 432, median ≥437 on 12 never-used cohorts) without representation collapse past 5M actions.

---

## 4. Phase 3 — Online Policy Stability (No Offline Averaging or Hard-Coded Step Drops)

### 3.1 Replace Offline 7-Checkpoint Averaging with Online EMA Evaluation/Acting Weights
- **Problem:** Single checkpoints suffer ~25-point games-past-wall variance (`E17` 5.2M = 51/144 vs 7-checkpoint mean = 86/144) because `B=16, T=16` (256 frames/update, 4× smaller than DreamerV3's 1,024) + zero weight decay produces noisy late-training iterates.
- **Change:** Maintain an **online EMA (Polyak) copy** of actor (and optionally world) weights — updated on GPU via the existing `ema_matching` / `blend_parameters_from` path used by `behavior_slow` (`rate` ~ `1e-3` to `2e-4`, or warmup-scheduled).
- **Test:** Compare live EMA weights vs. raw training weights on Breakout sampled play at 4.0M and 5.2M; target closing the gap to offline checkpoint averaging in a single live checkpoint.

### 3.2 Eliminate Acting-vs-Imagination Policy Mismatch & Hard-Coded 2.4M Schedules
- **Problem:** Switching acting to `T = 0.1` at 2.4M while imagining at `T = 1.0` creates an off-policy gap, and hard-coded step schedules (`2.4M`) assume a fixed horizon rather than open-ended live learning.
- **Experiments:**
  1. **Match acting and imagination (`T = 1.0` throughout):** With lower base `actor_entropy` (or target-entropy / KL-to-EMA-policy regularization) so sampled play is sharp from the start without needing an acting temperature drop at 2.4M.
  2. **Batch size & sequence length (`B=16, T=64` or `B=32, T=16`):** Measure whether restoring DreamerV3's 1,024-transition effective batch reduces checkpoint variance enough to drop both the manual 2.4M LR cut and offline averaging.
  3. **Light decoupled weight decay (e.g. `1e-4` in LaProp/AdamW):** Check whether mild weight decay stabilizes long-horizon live runs without needing a manual LR step drop.

---

## 5. Phase 4 — Device-Resident Pipeline & Throughput

Only pursue after Phases 1–3 settle the algorithm, or opportunistically when touching replay/agent code:
1. **Enable `CategoricalGpu` by default** (or delete it if not worth the maintenance): currently gated behind `KINDLE_DEVICE_MEANS` (`agent.rs:494`), causing ~12.5 MB/update of raw 255-bin logit readback on every update.
2. **Eliminate GPU→CPU→GPU double replay round-trips and duplicate host RSSM state** (`replay.rs`, `replay_gpu.rs`, `agent.rs`):
   - `DeviceReplay` currently downloads sampled observations to CPU, unpacks bytes on CPU, and re-uploads them twice (`world_posterior`, `world_train`).
   - `update_context` allocates a second ~1 GiB copy of `(deter, stoch)` on the host while leaving the 1 GiB GPU state slots permanently stale.
   - Fix by either unpacking directly on GPU into `world_posterior`/`world_train` inputs (and writing refreshed context back to GPU), or storing compact uint8 observations in pinned host RAM until a true device-gather kernel is in place.

---

## 6. Execution & Verification Rules

- Follow `AGENTS.md` operational discipline:
  - Declare each GPU experiment in `docs/experiments/` before launch (bars, predictions, limits) and record results in `docs/results/`.
  - Run heavy CPU/build/test jobs as memory-capped `systemd-run --user` units; run GPU queues under `run_gpu_queue.py` with `MEGANEURA_DEVICE_ID=0x744c`, never concurrently with peer sessions.
  - Evaluate life-terminal agents with `--life-loss-reset` in standard sampled play (`T = 1.0`, `unimix = 0.0`) on never-used cohorts.
  - Keep changes small and independently verified: Phase 1 fixes land first with full unit/GPU parity tests before launching Phase 2/3 runs.
