# 2026-12-26 — `NEON-PLAN` live-encoder Atari evaluation summary

All runs below train from random initialization with a **live unfrozen CNN
encoder** (no frozen donor transplant, no offline checkpoint averaging, no
teacher guidance, no action-override aid), evaluated from a single shadow-EMA
checkpoint in DreamerV3's standard sampled play (`T=1.0`, `unimix=0.0`,
`sticky_actions=0.25`, 18 actions).

Breakout and Freeway have two-seed evidence; Pong and Boxing have one-seed
evidence; Qbert passes on one of two seeds (`QB49` development-tuned schedule;
`QB51` fails its first-pyramid bar via the Round-1 Coily-lure exploit). Full
per-run experiment declarations, diagnostics, and October–December history are
preserved on `archive/phase2-full-history-20261228`.

## Summary results

| Game | Runs (Seeds) | Config & Budget | Sampled-play result (`T=1.0, unimix=0.0`) | Gate status |
|---|---|---|---|---|
| **Pong** | `pong02` (`19007`) | `12m/64x64/R32`, 400k (58m), spatial CDP + VICReg + policy EMA | **15.17 mean**, median 15, range 11–18, **24/24 (100%) wins** | Passes (1 seed; bar ≥ 15, ≥ 90% wins) |
| **Boxing** | `boxing03` (`19013`) | `12m/64x64/R32`, 400k (60m), spatial CDP + VICReg + policy EMA | **97.04 mean**, median 98, range 87–100, **24/24 (100%) wins** | Passes (1 seed; bar ≥ 90% wins) |
| **Breakout** | `R37` (`37003`) + `R41` (`41011`) | `12m/96x96/R16`, 6.4M (~15h each), `--life-loss-terminal`, centered CDP + EMA target (`0.002`) + temporal-delta VICReg (`0.2/0.01`) + shadow EMA (`2e-5`) + 1.2M internal agent restart (`--restart-actions 1200000`) | `R37`: Set A **182/288 (63.2%)**, med 462.5; both 335/576 (58.2%), enc dims 148→195.<br>`R41`: Set A **182/288 (63.2%)**, med 477.5; Set B **170/288 (59.0%)**, med 447.0; both **352/576 (61.1%)**, enc dims 178→167.<br>**Pooled: 687/1,152 (59.6%) > 432**, med **455.0** (bar 644), 0 cut, 0 serve waits | Passes numeric bar (2 seeds; uses 1.2M internal restart; level with frozen-donor 7-checkpoint mean `E17` 58.7%) |
| **Freeway** | `FW43` (`43003`) + `FW47` (`43019`) | `12m/64x64/R32`, 500k (~103m each), spatial centered CDP + EMA target (`0.002`) + VICReg (`0.2/0.01`) + shadow EMA (`5e-4`) + `--disagreement-scale 1.0`, zero action-override aid | `FW43`: **30.42 ± 0.09** (48/48 ≥ 25, range 29–31).<br>`FW47`: **31.15 ± 0.12** (48/48 ≥ 25, range 29–32).<br>**Combined: 30.78**, **96/96 (100%) ≥ 25**, 0 truncations | **Met unassisted** (2 seeds; bar ≥ 25, ≥ 90%; Always-UP = 21.67, 0/24) |
| **Qbert** | `QB49` (`49009`) + `QB51` (`51011`) | `12m/64x64/R16`, 4.0M (~5.8h each), `--life-loss-terminal`, spatial centered CDP + EMA target (`0.002`) + VICReg (`0.2/0.01`) + shadow EMA (`5e-5`), `--actor-entropy 3e-5` cut `0.1x` at 2.4M, LR cut `0.25x` at 2.8M, `T=1.0` throughout, zero restart | `QB49`: **21,137 mean** (med **21,700**), **47/48 (97.9%) ≥ 15k**, **47/48 genuine first pyramids** (**4.88** pyramids/game), 0 truncations.<br>`QB51`: **65,436 mean** (40/40 games 64.5k–66.1k, truncated at 25k cap), **0/24 first pyramids** (Atari Round-1 Coily-lure exploit, 116.4 lures/game) | **1 of 2 seeds** (`QB49` passes unaided bar on a development-tuned schedule; `QB51` fails its first-pyramid bar via the Round-1 Coily-lure exploit) |

## Key algorithmic ingredients (`NEON-PLAN.md`)

1. **Core correctness:** bias-corrected percentile return normalization, binary
   continuation head with external `1 - 1/H` discount bound, and numerically
   safe `categorical_kl` at `unimix = 0.0`.
2. **Non-collapsing live representation:** centered (and spatial per-location)
   CDP predicting a slow EMA target encoder (`--cdp-target-ema-rate 0.002`) with
   temporal-delta VICReg (`--cdp-vicreg-variance 0.2 --cdp-vicreg-covariance
   0.01`) on live encoder tokens.
3. **Single-checkpoint stability:** paired shadow `world_ema` + `policy_ema`
   maintained online while acting/training with fresh on-policy weights,
   replacing offline multi-checkpoint averaging.
4. **Domain-general control & exploration:** `--life-loss-terminal` /
   `--life-loss-reset` for multi-life games (Breakout, Qbert), action-effects
   latent disagreement (`--disagreement-scale 1.0`) for sparse-reward discovery
   (Freeway), and late entropy/LR sharpening for crisp standard sampled play
   (`T=1.0`, `unimix=0.0`).
