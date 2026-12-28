# Kindle: live-learning roadmap

Kindle learns while acting on native GPU computation ([Meganeura](https://github.com/kvark/meganeura)
+ [Blade](https://github.com/kvark/blade)). Detailed October–December
experiment ledgers and reports are preserved on
`archive/phase2-full-history-20261228` and `archive/phase2-before-cleanup-20261025`.

## Atari live-encoder results (`NEON-PLAN.md`, December 2026)

Retained live-encoder sampled-play results across five Atari games (`T=1.0`,
`unimix=0.0`, `sticky_actions=0.25`, 18 actions, single shadow-EMA checkpoint,
zero teacher guidance, zero encoder freeze, zero offline checkpoint averaging;
Breakout & Freeway 2-seed, Pong & Boxing 1-seed, Qbert 1 of 2 seeds). Full
tables and commands are in
[docs/results/2026-12-26-neon-five-game-summary.md](results/2026-12-26-neon-five-game-summary.md):

| Game | Live-encoder sampled-play result | Status |
|---|---|---|
| **Pong** | `pong02` (400k): **15.17**, 24/24 wins | Passes (1 seed) |
| **Boxing** | `boxing03` (400k): **97.04**, 24/24 wins | Passes (1 seed) |
| **Breakout** | `R37`+`R41` (6.4M, 1.2M internal restart): **687/1,152 (59.6%) > 432**, med **455.0** | Passes numeric bar (2 seeds; uses 1.2M restart — Phase 1 replaces it) |
| **Freeway** | `FW43`+`FW47` (500k, unassisted `--disagreement-scale 1.0`): **30.42 / 31.15** (pooled **30.78**), **96/96 ≥ 25** | **Met unassisted** (2 seeds) |
| **Qbert** | `QB49` (4.0M, unaided): **21,137** (med 21,700), 47/48 genuine first pyramids (4.88/game); `QB51`: **65,436** via Atari Round-1 Coily-lure exploit (0/24 pyramids) | **1 of 2 seeds** (`QB49` development-tuned passes; `QB51` fails first-pyramid bar) |

## After Atari

See [docs/modern_games_plan.md](modern_games_plan.md) for the full five-phase
post-Atari plan targeting modern PC games (3D action RPGs, CRPGs, strategies,
and native Vulkan games over long live play sessions). Immediate order:

1. **Phase 1 — Continual plasticity & zero fixed-step schedules:** replace
   `--restart-actions 1200000` and fixed-step LR/entropy drops with continuous
   GPU-resident regenerative regularization (`--l2-init-rate`) and decoupled
   weight decay (`--weight-decay`).
2. **Phase 2 — Composable hybrid & spatial action spaces (`ActionSpec`):**
   multi-binary keys, continuous mouse/stick axes, and spatial pointer `(x, y)`
   heads over the encoder token grid.
3. **Phase 3 — High-resolution spatial vision & live pretrained priors:**
   `224×224`+ token backbones with attention pooling, initialized from general
   vision priors and adapted live with spatial CDP + VICReg.
4. **Phase 4 — Device-resident replay, long-horizon memory & human warmstart:**
   remove the GPU→CPU→GPU replay round-trip, extend context past `T=16`, and
   seed replay with light human gameplay recordings.
5. **Phase 5 — Real-time single-life native games:** zero-stall Vulkan capture
   and interleaved learning, progressing from `vkQuake2` to spatial-pointer
   strategy/CRPG slices and open-world 3D action RPGs.
