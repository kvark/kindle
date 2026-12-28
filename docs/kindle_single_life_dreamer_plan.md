# Kindle: live-learning roadmap

Kindle learns while acting on native GPU computation ([Meganeura](https://github.com/kvark/meganeura)
+ [Blade](https://github.com/kvark/blade)). Detailed October–December
experiment ledgers and reports are preserved on
`archive/phase2-full-history-20261228` and `archive/phase2-before-cleanup-20261025`.

## Atari live-encoder results (`NEON-PLAN.md`, December 2026)

All five target Atari games now have passing live-encoder sampled-play runs
(`T=1.0`, `unimix=0.0`, `sticky_actions=0.25`, 18 actions, single shadow-EMA
checkpoint, zero teacher guidance, zero encoder freeze, zero offline checkpoint
averaging). Full tables and commands are in
[docs/results/2026-12-26-neon-five-game-summary.md](results/2026-12-26-neon-five-game-summary.md):

| Game | Live-encoder sampled-play result | Status |
|---|---|---|
| **Pong** | `pong02` (400k): **15.17**, 24/24 wins | Passes (1 seed) |
| **Boxing** | `boxing03` (400k): **97.04**, 24/24 wins | Passes (1 seed) |
| **Breakout** | `R37`+`R41` (6.4M, 1.2M internal restart): **687/1,152 (59.6%) > 432**, med **455.0** | **Reached** (2 seeds, user ruling) |
| **Freeway** | `FW43`+`FW47` (500k, unassisted `--disagreement-scale 1.0`): **30.42 / 31.15** (pooled **30.78**), **96/96 ≥ 25** | **Met unassisted** (2 seeds) |
| **Qbert** | `QB49` (4.0M, unaided): **21,137** (med 21,700), 47/48 genuine first pyramids (4.88/game); `QB51`: **65,436** via Atari Round-1 Coily-lure exploit (0/24 pyramids) | 1 seed passes unaided (+6.1k over 15k bar); 2nd seed hits known Round-1 Coily exploit |

## After Atari

- **Device-resident replay pipeline (`NEON-PLAN.md` §5):** remove the remaining
  GPU→CPU→GPU compact byte unpack round-trip in `replay.rs` and duplicate host
  RSSM state in `agent.rs` once algorithm tuning settles.
- **Video priors:** test whether video pretraining improves dynamics and
  sample efficiency at equal total experience/compute.
- **Persistent/native games:** move to native Vulkan games (vkQuake2, TMNF,
  and suitable GOG/Wine games) with sparse reward adapters and end-to-end
  latency reporting.
- **Transfer and retention:** train across related games and measure adaptation
  and forgetting.
- **Swarms:** only after strong single-actor native-game results and transfer.
