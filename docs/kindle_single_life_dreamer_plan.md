# Kindle: CDP learning roadmap

Kindle builds against upstream Meganeura main since November 10. The active goal since November 15 is to make Kindle learn Breakout well. The current state, the fixed recipe and the operating rules are in `AGENTS.md`; the run-by-run record from November 10 to December 11 is the [Breakout ledger](#breakout-ledger-november-10-to-december-11) below. The fork-era survival learner ended with the host's previous boot on December 1.

Run roots under `/x/Temp` dated October 27 to November 12 that this
roadmap and the older reports name were deleted on November 20 and 22
with the user's approval, except the roots current instructions still
use (list in `AGENTS.md`'s runtime section and in
`/x/Temp/kindle-breakout-collapse-20261120/cleanup-20261122/kept-roots.txt`).
The reports are the record of those runs.

## Breakout gate since November 18

The user replaced the Breakout gate on November 18. "Learned well" is
measured against a planner that reads the emulator's exact state under the
same sticky-action protocol: a held-out median near its 437 with most games
past the first wall (432). That planner reaches 864 in 0 of 20 games, so
the original 864 / 90% gate is retired; mentions of it below are history.
On December 5 the user added that with any doubt the gate counts as not
met. As of December 11 the fixed recipe's averaged agents pass the first
wall in 62% to 65% of own-play games on three seeds (8017, held-out 5011
and never-used 9029; medians 461.5 to 483.5) and in 54% to 56% on seed
13007 (medians 435 and 445), where the planner passes it in 27 of 40
games with a median of 504; at temperature one they pass it in 39% to
50%. Which play the gate asks for is the user's call, and the gate is
recorded as not met. The state is in `AGENTS.md`.

## Breakout from December 12

[`U13`](results/2026-12-12-breakout-standardized-recipe-cut-run.md)
(acting root; the recipe from nothing on seed 13007 in one run with
the standardized latent objective, `--cdp-scale-floor 0.001`, no
freeze and no transplant; the assistant's design): the host guard cut
training at 5,002,216 of 5.2M actions on a disk-saturated probe
timeout (no device fault; the assistant's file survey beside another
session's download contributed), so it was read as
[amended](experiments/2026-12-12-breakout-standardized-recipe-cut-run.md)
on the mean of six checkpoints from 4.0M to 5.0M, on a new boot after
a boot smoke that reproduced by content. Own play passes the first
wall in **137 of 288 games (median 431)**, greedy play in 133, **not
separated** from `H13` against either anchor (156 with seven
checkpoints, 130 with the same six). It trains about 20 per game under
`H13` from 2.4M (448.8 against 468.7, standard error 6.9) and plays
like seed 13007's frozen agents (wide .975, narrow .930, 29.4 actions
per point over 410 to 432). The live encoder never collapsed and kept
improving its single-frame ball readout (9.9 px at 1.2M, 7.6 at 5.0M)
with 700 or more effective dimensions (frozen encoders 215 and 311);
play did not follow. The recipe keeps the freeze, and `U13` is the
reference for a live encoder's objective.
[The checkpoint-count control](results/2026-12-12-breakout-mean-checkpoint-count-control.md)
(48 cells, evaluation only) found no general cost of dropping the 5.2M
checkpoint from the mean (+31, +8 and −1 games on `Q13`, `Q90` and
`T80`) and readings of near-identical means that move by up to 31
games (`Q13` 162 and 193; `H13` 130, 156 and 168): the declared excess
test fell just short (chi-square 7.62, bar 7.81), the five readings
together put a difference's extra spread at about 17 games beside the
12 from the counts. Single-mean differences under about 30 games are
not read as effects; seed 13007's 6-point shortfall is not firm. The
gate stays not met. On December 12 the user asked for a cleanup of
`/x/Temp`: 117 GiB of step checkpoints, initial weights and partial
files deleted (each run's last checkpoint and every recipe mean's
sources kept), 72 GiB of guard journal copies and logs packed into 6.4
GiB, and 23 GiB of verified frozen duplicates removed; 250,164 MiB
free (record in `/x/Temp/kindle-cleanup-20261212/`).

**User, December 12: the gate counts DreamerV3's standard sampled play**
(actions sampled from the actor at temperature one without a uniform
mix; upstream main's discrete policy is a plain categorical). Own play
and greedy play no longer count. The averaged agents pass the first
wall there in 39% to 50% of games, the closest (`N90`) in 145 of 288
with a median of 434; the gate is not met.
[`E15`](experiments/2026-12-12-breakout-entropy-cut-sampled-gate.md)
(declared 20:47 UTC) cuts the actor's entropy coefficient to a
hundredth from 2.4M on never-used seed 15013 and is read in sampled
play on twelve never-used cohorts.

**`E15` read (December 13): the first gate-level reading in sampled
play, on one seed.** Its mean passed the wall in 183 of 288 sampled
games on twelve never-used cohorts (median 460.5; halves 87 and 96; no
cut game; no serve wait); own play 176 and greedy play 178 read with it.
The actor's entropy fell to 0.37 nats. Every declared test passed
(training 516.8 over 4.4M to 5.2M)
([report](results/2026-12-13-breakout-entropy-cut-sampled-gate.md)).
As declared, the gate waits for a second never-used seed:
[`E17`](experiments/2026-12-13-breakout-entropy-cut-second-seed.md),
seed 17011, launched 08:19 UTC December 13.

**`E17` read (December 13): the second seed passes; the Breakout gate
is met.** `E15`'s command on never-used seed 17011: its mean passed the
wall in 172 of 288 sampled games on twelve never-used cohorts (median
456.5; halves 86 and 86; no cut game; longest serve wait 36 actions);
own play 172, greedy 168; training 521.0 over 4.4M to 5.2M. Pooled over
the two seeds, 355 of 576 sampled games pass the wall (61.6%, median
459). By the two declarations the gate is recorded as met: the
planner's level in DreamerV3's standard sampled play on two never-used
seeds. Limits: two seeds of one command; `E17` is 11 games over the
count bar; the 5.2M checkpoint alone is not at the level (51 and 66 of
144), so the checkpoint average is part of the agent
([report](results/2026-12-13-breakout-entropy-cut-second-seed.md)).

**Code cleanup (December 15, at the user's request).** Commits
`ddcc5d13` and `af45dbec` removed about 67,000 lines of code that only
retired experiments used (the standalone world-model learners, teacher
guidance and expert imitation, actor and target variants, open-loop
and prior supervision, two-frame, crop and 128/160 inputs, BF16, the
video encoder, JAX-parity references and closed diagnostics); the
reports above name some of those tools, which stay in Git at
`f8716112`. With the pruned build, `E15`'s 32,768-action smoke repeats
in every learner report, transition and checkpoint tensor, and `E17`'s
sampled cell on cohort 4000039143 repeats game for game.

**The live-encoder runs (December 16 to 20, a Gemini session under
`NEON-PLAN.md`).** The user asked for the level without a transplanted
or frozen encoder and without offline averaging. Pong and Boxing pass
with 24 of 24 wins each (sampled means 15.17 and 97.04 at 400,000
actions). Breakout does not: `N21` to `N27` pass the wall in 81, 86,
114, 145, 123, 108 and 135 of 288 sampled games on fresh cohorts, and
the three runs of the best configuration are one level at 46.6%. The
gap to `E15`/`E17` is survival late in the first wall, not pace
([report](results/2026-12-22-neon-live-encoder-runs.md)). On December 22
the user handed the work to Claude; two arms from `N27`'s last
checkpoint test the late step size and the encoder's drift
([declaration](experiments/2026-12-22-neon-late-phase-arms.md)).
Read the same day: neither reaches its bar. Smaller steps do nothing
(1.980 lives lost per 1,000 actions late in the first wall against
`N27`'s 1.943; 129 games past it against 135), and the frozen own
encoder is undecided (1.817; 142 games)
([report](results/2026-12-22-neon-late-phase-arms.md)). `K27` follows:
`E17`'s command with `N27`'s encoder as the frozen donor
([declaration](experiments/2026-12-22-neon-encoder-as-donor.md)). Read
December 23, undecided: loss rate 1.793 between the bars 1.77 and 1.86,
with 169 of 288 games past the wall against `E17`'s 172 on the same
cohorts ([report](results/2026-12-23-neon-encoder-as-donor.md)). On
twelve never-used cohorts `E17` reads 166 of 288, `K27` 160, `N27` 157 and
`N24` 143; pooled over 24 cohorts 58.7%, 57.1%, 50.7% and 50.0%. The gap
is real, smaller than first read, and lies mostly between `K27` and `N27`,
which share an encoder
([report](results/2026-12-23-neon-fresh-cohort-comparison.md)). `R35`
restarts world, actor and critic on `N27`'s own 1.2M encoder and keeps it
live. It passes the wall in 328 of 576 games, 56.9%, over its bar of 322 and
level with the frozen agents, though the twelve new cohorts alone read 156 of
288 ([report](results/2026-12-23-neon-restart-on-live-encoder.md)). `R37` puts
the restart into one command from random initialization and is read at the gate
([declaration](experiments/2026-12-23-neon-single-command-restart.md)). Read
December 24, it meets the gate's numbers from a single checkpoint: 182 of 288 on
the declared cohorts, median 462.5, and 335 of 576 with a second set that alone
reads 153 ([report](results/2026-12-24-neon-single-command-restart.md)). Whether
one restart fits the goal is the user's to say. `R41` repeats the command on a
second seed
([declaration](experiments/2026-12-24-neon-single-command-restart-second-seed.md)).
Read December 24, it passes every declared test: 182 of 288 on set A (median
477.5, halves 88 and 94, no cut game, no serve wait, effective encoder
dimensions 178 to 167), 170 of 288 on set B (median 447.0), and 352 of 576
across both (61.1%, median 460.5; doubt bar 322). Pooled over both seeds,
`R37 + R41` pass the first wall in 687 of 1,152 sampled games (59.6%, median
455.0; bar 644), level with `E17` and +9.3 points (4.5 SE) over the live runs
without a restart ([report](results/2026-12-24-neon-single-command-restart-second-seed.md)).
No third seed follows; the user accepted the 1.2M internal restart as meeting
`NEON-PLAN.md`'s live-encoder goal on Breakout and directed continuing
`NEON-PLAN` on the remaining Atari games (Freeway and Qbert). On December 26,
unassisted `NEON-PLAN` Freeway (`12m/64x64/R32`, 500k actions, spatial centered
CDP + EMA target + temporal-delta VICReg + shadow EMA + `--disagreement-scale
1.0`, zero action-override aid) passed on two never-used seeds: `FW43` **30.42**
and `FW47` **31.15** (pooled **30.78**, **96/96 = 100%** ≥ 25 crossings, 0
truncations; [FW43](results/2026-12-26-neon-freeway.md),
[FW47](results/2026-12-26-neon-freeway-second-seed.md)). On Qbert
(`12m/64x64/R16`, `--life-loss-terminal`, spatial centered CDP + EMA target +
VICReg, zero teacher, zero restart), `QB45` (2.0M) cleared 48/48 first pyramids
at 9,131 ([report](results/2026-12-26-neon-qbert-QB45.md)); after lowering base
actor entropy to `3e-5` and deferring the LR cut to 2.8M over 4.0M actions,
`QB49` passed the 15k sampled-play gate at **21,137 mean** (median 21,700,
**47/48 = 97.9%** genuine first-pyramid clears averaging **4.88** pyramids/game,
0 truncations; [report](results/2026-12-26-neon-qbert-QB49.md)), while the
second seed `QB51` scored **65,436** by discovering the known Atari 2600 Qbert
Round-1 Coily-lure infinite-point exploit (0/24 first pyramids, 24/24 truncated
at 25,000 actions; [report](results/2026-12-26-neon-qbert-second-seed.md)). PR31
CI also turned green across Linux, macOS, and Python bindings.


## Breakout ledger, November 10 to December 11

Archived in Git at commit `7afbc3d9` (and the retired experiment reports/declarations
from October–December under `docs/experiments/` and `docs/results/`). Only reports
linked from `AGENTS.md`, `README.md`, `docs/handover.md`, and the active roadmap above
are kept on this branch.

## Goal and architecture

Learn to play games through experience, initially with sparse explicit rewards
and human guidance, eventually transferring skills between games. First make one
actor learn reliably. Video priors, native games, transfer and swarms follow.

The main path is Dreamer with **centered CDP**: a jointly learned small RGB CNN,
categorical recurrent state-space model, latent prediction instead of a pixel
reconstruction decoder, and imagined actor/critic learning. The action-effects
exploration ensemble currently has coefficient1. Native Rust/Meganeura/Blade
perform learning and inference; Python adapts games and analyzes results.
Frozen Large/Tiny JEPA and DINO are not the active frontend. Learned RGB with
reconstruction remains the control. CDP's five-game advantage over matched RGB
has not been established. The fixed Qbert RGB comparison favors one retained
CDP recipe under strong expert supervision. The completed matched Breakout RGB
control also scores lower in both modes for23.63% more training time;both
miss the two-wall gate. These and the earlier Seaquest comparison are narrower
evidence,not five-game superiority.

Use eight environments with batched inference and one shared learner, independent
stream histories, native max-pooled frames and one GPU resize (64 for the
reference;32/48 for declared game-specific tests). The historical
Atari reference was12M/B8/T16/H15/BF16/replay-ratio32. Current AMD recipes use
Auto and the per-game configurations below; BF16 is unavailable on this host.
Full18-action space, sticky actions.25 and action repeat4 remain the retained
protocol.500k actions are roughly2M emulator frames;
budgets count aggregate actions across streams, not per-stream actions.

## Verified position

| Game | Latest useful frozen result | What remains |
| --- | --- | --- |
| Boxing | AMD1M/RGB32/R32/500k seeds2017/4013 score76.83/79.17;24/24 wins each in28m22s/28m13s | Reference99.61; broad reliability remains open |
| Pong | AMD12M48/B16/R16/500k: retained1009/4013 greedy15.208/15.208 and24/24 wins each; sampled15.625/14.833. Training41m28s/41m31s; four-arm greedy service adds3m33s, no training | Reference20.45; both greedy point estimates pass narrowly, sampled one of two; broad reliability open |
| Freeway | AMD1M/RGB32/R32/aided500k seeds1009/4013:31.04/32.00,24/24 successes each in28m17s/28m50s; historical aided cohort32.10,72/72 | Reference33.40; broad seed reliability remains open |
| Breakout | Retain 12M64/Auto/B16/T16/H15/R16, encoder4e-5/behavior8e-5/dynamics4e-4, expert100, critic1/1: 200k scores70.750 sampled/143.667 greedy in21m27.910s. Fresh400k scores92.792/173.708 in43m36.578s, with lower gain/min. [Budget comparison](results/2026-11-03-cdp-breakout-budget400k.md). Current-critic B8/T32 scores94.583/116.667 in23m06.548s: greedy gain/min falls24.84%, while the sampled rise has an interval spanning zero. Retain B16/T16. [Sequence comparison](results/2026-11-03-cdp-breakout-value1-context32.md#full-200k-comparison). Increasing episode guidance20%→50% scores34.417/50.583 in21m37.887s; retain20%. [Guidance result](results/2026-11-03-cdp-breakout-guidance50.md). Intermittent50%32-action blocks also regress to41.250/74.875 in21m11.408s; retain20% episode guidance. [Block comparison](results/2026-11-04-cdp-breakout-block32.md#full200k-comparison). All final modes remain0/24 two-wall; earlier negative comparisons remain linked in the diagnosis. | Original mean864/90%-two-wall gate remains unfinished. Reference381.81 is a published long-run aspiration, not a matched-budget control; reliability remains open. |
| Qbert | Retain AMD 12M64/Auto/B16/T16/H5/R20, dynamics 1e-4, base/encoder/behavior 4e-5, replay-value 1, expert 100 and greedy collection/evaluation. Fixed 240k learners 16001/18013 score 15,279.167/15,931.250 greedy with 24/24 first pyramids each, in 25m57.740s/26m23.114s. Both own initial controls clear none; all frozen arms have zero updates/truncations and 357 invariant tensors. [Development result](results/2026-11-02-cdp-qbert-r20-240k.md), [fresh confirmation](results/2026-11-02-cdp-qbert-r20-seed18013.md). | Original 15k/90% gate passes on the development learner and one fresh confirmation. Sampled 12,972.917/14,976.042 both miss 15k. Broad reliability and reference 193,220.77 remain open; earlier failed recipes remain in the linked reports. |

These references are published long-run Dreamer scores, not equal-budget
controls. Five-game supremacy is **not achieved**. Report matched-frame and
wall-clock learning alongside any comparison to these endpoints.

Freeway's aid is5% persistent-uniform16-action blocks, disabled in evaluation.
Keep its cohort separate from unassisted31.83/30.58/0 (mean20.81,48/72 successes).
Do not hide seed3019's failed unassisted run or the intervention's selection on it.

Breakout warm-starting from2M to4M-total and8M-total yields80.17 and85.17,
below the98.21 source control. No unchanged extension follows. Greedy action
selection has inconsistent effects; current Breakout declarations use greedy
as primary and retain sampled secondary evaluations. Reward forecasts improve;
trained state contains ball information, but longer
warm-start training does not improve15-step ball-x prediction. This supports a
temporal-learning experiment, not an immediate encoder rewrite.

Evidence and videos:

- [Pong](results/2026-10-21-cdp-pong-budget.md)
- [Freeway replication](results/2026-10-23-cdp-freeway-replication.md)
- [Breakout budget](results/2026-10-22-cdp-breakout-budget.md),
  [warm start](results/2026-10-23-cdp-breakout-warmstart.md),
  [forecasts](results/2026-10-22-cdp-breakout-forecasts.md),
  [state diagnosis](results/2026-10-23-cdp-breakout-state.md)
- [Qbert](results/2026-10-11-cdp-qbert-budget.md)
- [Boxing](results/2026-10-09-cdp-boxing-capacity.md)

## Current execution order — strategy reset

1. **Transfer the actual runtime and unfinished checkpoint.** Follow the handover;
   do not rebuild the older PR source and assume it matches recent training.
   Backend optimization and upstream porting are parked. Native/JAX parity is
   not a prerequisite for learning.
2. **Qualify initialization and frozen restore on the target machine.** Original
   host PMU faults block GPU work there. A new machine needs its own bounded
   check, not the old host's boot/device pins. Preserve the867-update smoke
   checkpoint; compare all346 tensors before/after frozen evaluation.
3. **Completed: the declared Breakout context experiment.** B2/T64 versus retained
   B8/T16 keeps128 sampled positions/update and ratio32; it changes temporal
   gradient length and independent-sequence count together. One fresh seed1009,
   2M actions, fixed500k/final/actual-initial evaluations of24 natural rounds.
   No checkpoint selection or automatic extension. See the
   [exact declaration](experiments/2026-10-23-cdp-breakout-context64.md).
4. **Completed: matched Auto learning comparison.** Frozen15.67 versus14.71
   under F16 is a small development-seed difference with zero task successes;
   both remain weak and take similar wall time. Early update differences do
   not establish the cause of the T64 regression. Use protected Auto precision
   for subsequent cheap trials; do not extend this context experiment.
5. **Find cheaper recipes for the remaining gaps.** Use T16 as the development
   starting point, eight independent lanes and batched GPU inference. Try lower
   replay ratios and smaller capacity in bounded development runs; changing
   several settings together is allowed when seeking a working cheap recipe.
   Use the game-specific capacity evidence below instead of shrinking every
   game blindly. Confirm promising configurations across seeds before claiming
   reliability. Keep useful gains separate from published endpoints.

The original B2/T64 smoke completed4096 actions/867 updates in45.245s with finite
346 tensors and exact initial tensors. Normal restores faulted before run_start;
one traced restore passed. AMD restore now passes with all346 tensors unchanged
under the explicitly adapted precision. The fresh2M life and fixed evaluations
are complete. Hardware, precision and execution-path differences remain
comparison limitations.

[Incident and diagnostic boundaries](results/2026-10-23-cdp-context64-gpu-fault.md).

## Compute-constrained development

The historical500k-action capacity cohort supports specializing by game:

| Game | Size1M frozen mean | Size12M frozen mean | Cost-conscious direction |
| --- | ---: | ---: | --- |
| Boxing |77.69 |85.26 | Prefer1M initially; both sizes won72/72 selected matches |
| Freeway |30.26 |27.54 | Prefer1M initially; preserve separate reporting for action aids |
| Pong |4.54 |12.40 | Test intermediate capacity rather than assuming1M is sufficient |
| Breakout |5.14 |38.21 | Small capacity was weak; test an intermediate preset before a long run |
| Qbert |993.75 |2657.99 | Small capacity was weak; prioritize learning per GPU-hour |

[Archived capacity data](https://github.com/kvark/kindle/blob/archive/phase2-before-cleanup-20261025/docs/results/2026-10-09-cdp-five-game-capacity.json),
blob`b600def5ce8bb55894eacf64e8a0b1c043251ad3`. These are historical development
cohorts, with some runtime differences; the roughly3.56x aggregate wall-cost
ratio is not an AMD speed prediction. They are not the later qualified-backend
results in the main status table. An intermediate native4M preset is now
implemented: deterministic1024, hidden128,32 stochastic variables with8 classes,
8 blocks, units128 and vision depth8. It is a Kindle development preset, not an
upstream benchmark size. Actual parameter count depends on image geometry;
RGB48 centered CDP/action-effects1 has3,578,225 trainable parameters.

The first cheap development configuration should use existing controls: centered
CDP, Auto precision, N8/B8/T16/H15, microbatch8, native frames/one GPU64 resize,
and replay ratio16 as a candidate instead of32. Choose capacity by the game;
1M is a justified starting point for Boxing/Freeway. Halving the ratio halves
scheduled replay-position work per action, not necessarily end-to-end time or
the experience needed to learn. Target100–200k actions and a30-minute training
cap for the first learning screen, with fixed frozen/actual-initial evaluation;
record a wall-cap cutoff explicitly. A short weak result does not prove that
the configuration cannot learn. No broad queue or automatic extension follows.
The firstR16 screens complete quickly but fail their gates. Fresh Boxing500k/R32
then passes within28m22s, with five times as many updates; the experience budget,
ratio and seed change together. Preserve enough learning work to test a recipe:
lower replay ratios are candidates, not a requirement for cheap training.

Native preprocessing, replay shapes and CNN geometry now support32/48/64, with
`--image-size` selecting fresh learned RGB/CDP geometry and restore retaining
checkpoint geometry. The default remains64. Do not simulate lower resolution
with CPU downscale/upscale.48x48 has56.25%
of the pixels and32x32 has25%, but RSSM and imagined actor/critic work do not
shrink proportionally. Check small-object visibility and actual learning before
using lower resolution, especially in ball games. Initial CPU visibility frames
support testing Boxing at32 and Pong at48; Breakout's tiny ball loses contrast
at32, so retain64 initially. Bounded native training/frozen smokes pass for
Boxing1M/RGB32 and Pong4M/RGB48, at578.11 and349.37 aggregate actions/s. They
verify execution and exact frozen tensors, not learning. The existing64x64
checkpoint restores unchanged; see the cheap-runtime result report.

## Runtime and performance

Retained NVIDIA Freeway B8 runs take about38 minutes per500k actions; Breakout2M
takes about2.5 hours. The AMD B2/T64 F16 run takes11h40m at47.59 actions/s, with
97.7% of wall time in learning; sampled device-wide busy is typically93–94%.
The failed B32 Freeway control ran faster (28m14s) but learned
worse. Batch size changes optimizer cadence at fixed replay ratio; synthetic
throughput alone is not the objective. AMD busy samples do not establish kernel
efficiency; the historical learning runs lack corresponding utilization data.
Do not recycle old65% utilization or0.51× realtime as current measurements.

The qualified c8aeba28 stack includes reduced-precision kernels, resident targets,
GPU sampling and convolution reuse. Its last retained RGB synthetic comparison
was1.525× JAX cost, with scope in the performance reports. No further kernel
sweeps or upstream porting are scheduled. Preserve the source; rebuild and check
on the new machine. Identical source does not guarantee identical binary bytes,
GPU behavior or speed across devices and drivers.

Long-term pipeline: GPU game → GPU capture → preprocessing → model → action,
with only actions read by CPU. Atari emulation currently remains on CPU. Playing
and updating can run faster than real time; no real-time throttle is required.
“Online learning” describes the coupled acting/training workflow sufficiently.

## After Atari

- **Video priors:** test whether video pretraining improves dynamics and learning
  at equal total experience/compute. Record data provenance and same-game exposure;
  video-pretraining support is not established by the Atari results.
- **Persistent/native games:** use `/x/Code/mind-games`, beginning with vkQuake2
  or TMNF, then suitable GOG/Wine games. Add sparse reward adapters and report
  end-to-end latency, reliable capture and real gameplay.
- **Transfer and retention:** train across related games, then measure adaptation
  to an unseen game, forgetting and dependence on per-game reward engineering.
- **Swarms:** only after strong single-actor native-game results and transfer.
  Experience sharing/concurrent learners are not prerequisites for this phase.

## Evidence and process

Develop cheaply, confirm promising changes across seeds. Keep actual-initial
controls, frozen evaluations with zero updates, full action accounting and
rollout videos. Disclose aids, truncations, selected seeds, warm starts and new
hardware. Checkpoint restore does not preserve replay/RNG/games/live belief.
Keep compact results in Git, large artifacts on shared storage, and only useful
checkpoint milestones. Do not build another status ledger into AGENTS.md.

[Strategy rationale](strategy_reset_plan.md), [historical reports](experiments/README.md)
and [performance history](backend_training_performance_plan.md) remain available.
Historical “next” paragraphs describe past states and do not authorize queues.
The previous full roadmap is preserved in Git at8d464e0.
