# Kindle

**[Project status and live dashboard](https://github.com/kvark/kindle/pull/31)**

Kindle is an experimental Rust agent that learns while acting. It combines a
Dreamer recurrent world model and imagined actor/critic with learned RGB
(pixel reconstruction or centered/spatial CDP latent prediction) or frozen
causal LeVJEPA perception, using [Meganeura](https://github.com/kvark/meganeura)
and [Blade](https://github.com/kvark/blade) for native GPU computation. Python
supplies environment adapters, reference policies and analysis, not a second
learner.

See [docs/neon_plan.md](docs/neon_plan.md) for the live-learning training design,
[the five-game summary](docs/results/2026-12-26-neon-five-game-summary.md) for
current live-encoder Atari results, [the roadmap](docs/kindle_single_life_dreamer_plan.md)
for next phases, and [AGENTS.md](AGENTS.md) for working rules.

## Architecture

The retained live-learning path (`NEON-PLAN.md`) uses:

- **Jointly learned RGB CNN** (`32`/`48`/`64`/`96` px) with **centered or
  spatial per-location CDP** latent prediction against a slow EMA target encoder
  (`--cdp-target-ema-rate`) and temporal-delta VICReg regularization
  (`--cdp-vicreg-variance`, `--cdp-vicreg-covariance`) so the encoder stays
  live and non-collapsing without pixel reconstruction or encoder freezing.
- **Categorical RSSM & imagined actor/critic** with bias-corrected percentile
  return normalization, binary continuation prediction with external `1 - 1/H`
  discounting, and optional action-effects latent disagreement exploration
  (`--disagreement-scale`).
- **Online paired shadow EMA** (`--world-ema-rate`, `--policy-ema-rate`) for
  single-checkpoint sampled-play evaluation without offline weight averaging.
- **Compact byte GPU replay** (`--replay-compact`) and GPU-resident sampling /
  two-hot decoding.

The pixel-reconstruction RGB path (`reconstruction = 1.0, future_prediction = 0.0`)
and frozen causal LeVJEPA frontend remain available as comparison controls.

## Building

```sh
cargo test --workspace --all-targets
cd python
maturin develop --release --extras test,atari
```

On multi-adapter hosts, set `MEGANEURA_DEVICE_ID` and verify the active GPU.

## Running Atari (`python/examples/atari_vector.py`)

Example live-encoder training and sampled-play evaluation under the published
Atari protocol (`sticky_actions = 0.25`, 18 actions, repeat 4, max-pooled
native frames resized once on GPU):

```sh
python python/examples/atari_vector.py ALE/Freeway-v5 \
  --atari-protocol published --sticky-actions 0.25 --observation-size native \
  --num-envs 8 --seed 43003 --steps 500000 --model-size 12m --image-size 64 \
  --training-precision auto --batch-size 16 --batch-length 16 \
  --world-microbatch-size 16 --train-ratio 32 --replay-capacity 100000 \
  --replay-compact --actor-unimix 0 --actor-entropy 3e-4 \
  --behavior-learning-rate 8e-5 --replay-value-scale 1.0 --actor-critic-gradient \
  --cdp --cdp-centered --cdp-spatial --cdp-target-ema-rate 0.002 \
  --cdp-vicreg-variance 0.2 --cdp-vicreg-covariance 0.01 \
  --encoder-learning-rate 4e-5 --world-ema-rate 0.0005 --policy-ema-rate 0.0005 \
  --disagreement-scale 1.0 --checkpoint checkpoints/freeway \
  --output runs/freeway-train.jsonl

python python/examples/atari_vector.py ALE/Freeway-v5 \
  --atari-protocol published --sticky-actions 0.25 --observation-size native \
  --num-envs 8 --seed 4002101001 --steps 200000 --restore checkpoints/freeway \
  --evaluate --episodes-per-env 3 --action-temperature 1 --action-unimix 0 \
  --output runs/freeway-eval.jsonl
```

For multi-life games (Breakout, Qbert), pass `--life-loss-terminal` during
training and `--life-loss-reset` during frozen evaluation. For frozen LeVJEPA
controls, pass `--encoder-checkpoint PATH` (Tiny) or `--encoder levjepa` (Large).
