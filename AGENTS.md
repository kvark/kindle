# Kindle working direction

Kindle learns while acting. Games are the first testbed; sparse explicit rewards
and human guidance are allowed. Favor minimalism, expressiveness, safety and
speed. Keep learning/inference native on Meganeura + Blade. Python is for game
adapters, reference controls and analysis. Follow `/mnt/data/GUIDELINES.md` when
available. Only the user merges PRs; commits and pushes are allowed.

## Start here

- [Handover](docs/handover.md): **start with its December 24 section** (current
  state, the open user ruling, what exists only on this machine); then source
  branches, build instructions and the older package.
- [Roadmap](docs/kindle_single_life_dreamer_plan.md): results, priorities and gates.
- [PR31](https://github.com/kvark/kindle/pull/31): live status dashboard. Update its
  description when status changes; do not create a separate STATUS.md.
- [Learning diagnosis](docs/results/2026-10-29-cdp-learning-diagnosis.md):
  representation, forecasting, actor/critic and training-coverage evidence.
- [GPU incident](docs/results/2026-10-23-cdp-context64-gpu-fault.md):
  initialization failures on the original machine and their limits.

## Current work — December 24

This section is the state, the rules and the pointers. The ledger it
replaces (every run, test and reading from November 10 to December 11,
1,700 lines) is in the roadmap at `7afbc3d9` and in this file's history
at `217e7e58`. Put new results in
`docs/results`, the roadmap and PR31; keep this section short.

### Build

Kindle builds against upstream Meganeura main, pinned at `e3215fa2`
since November 15
([switch report](docs/results/2026-11-10-meganeura-main-switch.md)); the
fork's `MEGANEURA_COMMAND_CACHE`/`IMAGE_VIEWS`/`CONVOLUTION_*`/`COPY_COMPOSITION`
flags are inert. **December 15 cleanup (user: remove the retired
code):** commits `ddcc5d13` and `af45dbec` removed about 67,000 lines
of retired experiments (standalone world models, teacher guidance and
expert imitation, the actor and target variants, open-loop and prior
supervision, two-frame, crop and 128/160 inputs, BF16, the video
encoder, JAX-parity references, closed diagnostics); the tree keeps
the recipe's path and the options the other games used, and the
removed code stays in Git at `f8716112`. **The installed extension
is the build of `8132c691`** (sha256 prefix `65052a66`, copy in
`native-backup-8132c691/` under `/x/Temp/kindle-neon-20261216`), which
carries the `NEON-PLAN` training changes (subsequent Rust source changes are
only the four Rust 1.101 Clippy lint cleanups and a lavapipe F32 test tolerance
update for PR31 CI, semantically identical): it repeats `E17`'s stored
evaluation, not `E15`/`E17`'s training. To reproduce that, rebuild `af45dbec` (`689ccccf`, no copy
kept); with the pinned driver `atari_vector_d.py` in the acting root
that build repeats `E15`'s
32,768-action smoke in every learner report, transition and tensor and
`E17`'s cell on cohort 4000039143 game for game (`queue-87`/`queue-88`,
`scratch-scripts/bootcheck88.py`, `analysis/bootcheck88.txt`). The
older drivers (`atari_vector_c.py` and the queues before December 15)
need the previous build of `1ceaa242` (`e58d51c6`), kept in
`native-backup-1ceaa242/` under the acting root. **Run every heavy job, CPU
analysis included, as a memory-capped `systemd-run --user` unit**; a
bare `cargo test` peaked at 17.6 GB and the OOM killer took the session
down. Do not run `maturin develop` while a GPU queue runs. Units have
no cargo on their path (pass `-E PATH=…` with `~/.cargo/bin` and the
venv); `/usr/bin/python3` has no NumPy, so emulator, NumPy and `kindle`
work runs on `python/.venv/bin/python`.

### Goal and gate

The user's goal since November 15 is **make Kindle learn Breakout
well**, with no hand-made relevance priors (November 14: no motion
weighting, hand action features, context frames or teacher guidance).
**Gate (user, November 18):** a held-out median near the
perfect-knowledge planner's 437 with most games past the first wall
(432), under the retained protocol (sticky .25, 18 actions); the
864 / 90% gate is retired. **User, December 5: with any doubt, the gate
counts as not met.** **User, December 12: the gate counts
DreamerV3's standard sampled play**: actions sampled from the actor at
temperature one, without a uniform mix (upstream's discrete policy is
a plain categorical; its 1% mix applies only to the world model's
latents; checked against upstream main, December 12). Own play,
greedy play and the 1% mix are not the gate's play. A gate-level
reading is then: in sampled play on twelve never-used cohorts, a
median of 437 or more, 161 or more of 288 games past 432, each half 73
of 144, no game cut below 864 and no serve wait. **It is recorded as
met on December 13** by two declared readings: `E15` (seed 15013) and
`E17` (seed 17011), the recipe with the actor's entropy coefficient
cut to a hundredth from 2.4M, each pass in sampled play on twelve
never-used cohorts (183 and 172 of 288, medians 460.5 and 456.5;
pooled 355 of 576, median 459). Limits: two seeds of one command;
`E17` is 11 games over the count bar. Do not ask for a ruling on a
borderline result; report "not met" and keep working.

### Where Breakout stands

**The recipe (fixed; since December 13 with the entropy cut, below):**
clean centered CDP, 12m, 96x96, train ratio 16,
B16/T16, life-terminal training; `D60`'s 3.6M encoder transplanted and
frozen from the first update; byte replay of 100,000 frames; learning
rates cut to a quarter from update 150,000 (2.4M actions); from the
same update the agent acts at temperature .1 without the 1% uniform
mix ("own play"); 5.2M actions with a checkpoint every 200,000; **the
agent is the plain mean of the float tensors of every checkpoint kept
from 4.0M through 5.2M.** Since December 13 the actor's entropy
coefficient is cut to a hundredth from the same update
(`--actor-entropy-drop-update 150000 --actor-entropy-drop-factor
0.01`); the reference command is the training job of `queue-84.json`
in root `/x/Temp/kindle-breakout-acting-20261207`, run since December
15 through `atari_vector_d.py` (`E17`; 10.0 hours
at 144.5 actions per second, 7.0 GiB; before the cut `queue-66.json`,
`Q90`), the mean is
`scratch-scripts/average_checkpoints.py OUT 5200000 … 4000000`, and a
reading is `make_newseed_cells67.py`-style cells of 24 games with
`--life-loss-reset`. From nothing, the encoder is first grown by the
plain recipe to 1.2M (`queue-73.json`: `G13`, 157 minutes, then `H13`).
The donor encoder lives in
`/x/Temp/kindle-breakout-lrdrop-20261122/D60-…-s6007/final/3600000`;
**do not delete that root.**

Averaged agents in own play, games past 432 of 288 and median, each
first read on twelve cohorts never used before (`Q13` on `H13`'s; bars
of the pre-declared gate-level
reading: 161 and 437; pooled with greedy 312 of 576 and 437; each half
of the cohorts 73 of 144; no game cut below 864):

| Run | Seed | Encoder | Own play | Pooled with greedy | Own play on `H13`'s cohorts | Report |
|---|---|---|---|---|---|---|
| `T80` | 8017 | `D60` | 186 (64.6%), 477.5 | 364, 475 | 186, 460 | [fresh cohorts](docs/results/2026-12-08-breakout-averaged-recipe-fresh-cohorts.md) |
| `T50` | 5011, held-out | `D60` | 179 (62.2%), 461.5 | 355, 457 | 171, 451.5 | same |
| `Q90` | 9029, never used | `D60` | 187 (64.9%), 483.5 | 363, 471.5 | 172, 467.5 | [new seed](docs/results/2026-12-08-breakout-averaged-recipe-new-seed.md) |
| `Q13` | 13007 | `D60` | 162 (56.2%), 445 | 316, 440.5 | same set | [donor encoder](docs/results/2026-12-11-breakout-recipe-donor-encoder-seed13007.md) |
| `H13` | 13007 | own, from nothing | 156 (54.2%), 435 | 325, 443 | same set | [from nothing](docs/results/2026-12-10-breakout-recipe-own-encoder-new-seed.md) |

- Three seeds read at the gate's level in own play and in greedy play;
  seed 13007 sits at the bars with either encoder, 6.0 points of games
  under the three on the same cohorts
  ([cohort control](docs/results/2026-12-11-breakout-cohort-control.md)).
  A 288-game count over twelve cohorts has a standard error of 9.2
  games.
- The planner the gate was set from passes the wall in 27 of 40 games
  with a median of 504 and returns .985 of wide-paddle and .938 of
  narrow-paddle balls; the averaged agents on `D60`'s encoder return
  .981 to .983 and .938 to .943 in own play (`H13` .978 and .929).
- **In sampled play, the gate's play since December 12, the recipe's
  agents are not at the level:** they pass the wall in 39% to 50%
  of games (medians 428 to 432.5; `Q90`'s mean 131 of 288 on its own
  cohorts, the means of `T80`, `T50` and `Q90` 62 to 72 of 144, `Q13`
  62, `H13` 56, `U13` 41). The closest is `N90`, the recipe with the
  actor's entropy coefficient cut to a tenth from 2.4M: 145 of 288,
  median 434 (bars 161 and 437), while its own play fell from 187 to
  150 ([entropy cut](docs/results/2026-12-10-breakout-recipe-entropy-cut.md)).
  The table above is own play, kept as the record of the recipe's
  learner. With the 1% mix the agents have 22% to 37% and the gate's
  own planner 19 of 40, median 426
  ([planner note](docs/results/2026-12-08-breakout-planner-uniform-mix.md)).
- Where games are lost: the narrow paddle's fastest balls (.89 to .91
  returned), decided by the action two actions before contact, and the
  last 50 points of the first wall, where only .25 to .41 of returns
  score and the pace differs between runs (27 to 36 actions per point
  over 410 to 432).
- **`U13`, the live encoder (read December 12):** the recipe from
  nothing on seed 13007 in one run with the standardized objective
  (`--cdp-scale-floor 0.001`), no freeze, no transplant; cut by the
  host guard at 5,002,216 of 5.2M actions (a disk-saturated probe
  timeout, not a device fault), read as amended on the mean of six
  checkpoints 4.0M to 5.0M. Own play 137 of 288 (median 431), greedy
  133, pooled 270 of 576; **not separated** from `H13` (156 with seven
  checkpoints, 130 with the same six). It trains about 20 per game
  under `H13` from 2.4M (448.8 against 468.7, standard error 6.9) and
  plays like seed 13007's frozen agents (balls returned, timing,
  endgame). Its encoder never collapsed and kept improving its
  single-frame ball readout (7.6 px at 5.0M; `D60` 8.0 at 1.2M) with
  700 or more effective dimensions; that did not show in play. The
  recipe keeps the freeze; `U13` is the reference for a live
  encoder's objective
  ([report](docs/results/2026-12-12-breakout-standardized-recipe-cut-run.md)).
  The live encoder with an information-preserving term or a
  per-location loss, named to the user on December 11, needs code and
  its own declaration; the user has not chosen among the levers.
- **`E15`, the entropy cut to a hundredth (read December 13): the first
  gate-level reading in sampled play.** The recipe on never-used seed
  15013 with the actor's entropy coefficient cut to a hundredth from
  update 150,000 (`--actor-entropy-drop-update 150000
  --actor-entropy-drop-factor 0.01`). Its mean of seven checkpoints,
  sampled at temperature one without a mix on twelve never-used
  cohorts, passes the wall in 183 of 288 games (median 460.5; halves 87
  and 96; no cut game; no serve wait); own play 176, greedy 178. Every
  declared test passed (training 516.8 over 4.4M to 5.2M). The actor's
  entropy fell to 0.37 nats (`N90` about 1.1, `Q90` 2.3); balls
  returned in sampled play .978 and .938, pace 28.5 actions per point
  over 410 to 432
  ([report](docs/results/2026-12-13-breakout-entropy-cut-sampled-gate.md)).
- **`E17`, the second seed (read December 13): passes; the gate is
  met.** `E15`'s command on never-used seed 17011: sampled play 172 of
  288 past 432 (median 456.5; halves 86 and 86; no cut game; longest
  serve wait 36 actions), own play 172, greedy 168; training 521.0
  over 4.4M to 5.2M. The 5.2M checkpoint alone reads 51 of 144 against
  the mean's 86 on the same cohorts: the checkpoint average carries
  much of the level in sampled play
  ([report](docs/results/2026-12-13-breakout-entropy-cut-second-seed.md)).
  **The Breakout agent is now this recipe** (`queue-84.json`'s command
  and the seven-checkpoint mean).
- **A single mean's 288-game count spreads more than its game count**
  ([control](docs/results/2026-12-12-breakout-mean-checkpoint-count-control.md)):
  means sharing five or six checkpoints read 162 and 193 (`Q13`) and
  130, 156 and 168 (`H13`) on the same cohorts. Dropping the 5.2M
  checkpoint costs nothing in general (+12.7, standard error 6.7, over
  three runs); the declared excess test fell just short (chi-square
  7.62, bar 7.81). The extra spread of a difference is about 17 games
  beside the 12 from the counts, so seed 13007's 6-point shortfall
  above is not firm.

### The live-encoder track (`NEON-PLAN.md`)

A second goal beside the met gate, set by the user on December 16 for a
Gemini session and handed to Claude on December 22: the gate from one run
from random initialization, the encoder never frozen or transplanted, read
from a single checkpoint in sampled play. **All five Atari games now have
passing live-encoder sampled-play runs under `NEON-PLAN.md`** (Breakout
reached on 2 seeds `R37`+`R41` per user ruling; Freeway met unassisted on 2
seeds `FW43`+`FW47`; Qbert passed unaided on 1 seed `QB49` at 21,137 / 4.88
pyramids while seed 2 `QB51` scored 65,436 via the Round-1 Coily-lure exploit;
Pong and Boxing passed 24/24 wins at 400k actions; PR31 CI green across Linux,
macOS, and Python bindings) ([first
runs](docs/results/2026-12-22-neon-live-encoder-runs.md); root
`/x/Temp/kindle-neon-20261216`):

- Pong 24/24 wins (mean 15.17) and Boxing 24/24 (97.04) at 400,000
  actions, one learner each.
- Breakout: `N21` to `N27` pass the wall in 81, 86, 114, 145, 123, 108 and
  135 of 288 games. `N24`, `N25` and `N27` share one configuration (EMA
  target encoder .002, VICReg .2/.01, shadow EMA of world and policy):
  46.6%, one level. The encoder no longer collapses, and the shadow EMA
  does the work of the seven-checkpoint mean.
- **The gap, pooled over 24 cohorts (576 games):** `E17` passes the wall in
  58.7%, `K27` in 57.1%, `N27` in 50.7%, `N24` in 50.0%
  ([report](docs/results/2026-12-23-neon-fresh-cohort-comparison.md)).
  Cohorts add no spread of their own; one 288-game reading moves by up to 22
  games. The late-wall loss rate (lives lost per 1,000 actions, 300 to 431
  points) is no sharper than the count, against what was first written.
- Closed: longer runs (`N25`), sharper play (temperature .1) and own-play
  data collection (`N27`).
- The late phase is closed (`queue-29`, December 22): continuing `N27` for
  1.3M actions with a further learning-rate cut (`L`) reads 1.980 and 129
  games, no effect; with its own encoder frozen (`F`) 1.817 and 142,
  undecided and under half of the gap
  ([report](docs/results/2026-12-22-neon-late-phase-arms.md)).
- The training code of December 16 to 19 is an unlikely cause: `E17`'s
  stored cell repeats game for game on the current build, and `E15`'s smoke
  differs at the first update only in where the discount is applied
  (`queue-30a`).
- `K27`, `E17`'s command with `N27`'s encoder as the frozen donor (read
  December 23): **undecided by its bars.** Loss rate 1.793 (1.77 clears the
  encoder, 1.86 blames it), 169 of 288 games against `E17`'s 172 on the same
  cohorts ([report](docs/results/2026-12-23-neon-encoder-as-donor.md)). A
  diagnosis: a frozen donor counts for no gate here.
- On twelve never-used cohorts (`queue-32`) `E17` reads 166 of 288, `K27` 160
  (one under the bar: does not hold the level), `N27` 157, `N24` 143.
- **`R35`, a fresh world, actor and critic on `N27`'s own 1.2M encoder, never
  frozen (read December 23): works by its bar.** 328 of 576 games (bar 322;
  56.9%), 172 on `queue-32`'s cohorts and 156 on twelve new ones (under the
  gate's 161). A live encoder does not by itself cost the level
  ([report](docs/results/2026-12-23-neon-restart-on-live-encoder.md)).
- **`R37`, the restart inside one command from random initialization
  (`--restart-actions 1200000`, seed 37003; read December 24): the gate's
  numbers are met.** 182 of 288 on the declared cohorts (median 462.5), 335 of
  576 with the second set, which alone reads 153. Single checkpoint, no freeze,
  no donor, encoder not collapsed
  ([report](docs/results/2026-12-24-neon-single-command-restart.md)). **Not
  recorded as the goal reached:** whether a run that replaces its agent once
  fits `NEON-PLAN.md`'s gate is an open question to the user.
- **`R41`, the second seed of the same command (seed 41011; read December 24):
  passes every declared test; Breakout live-encoder goal reached.** Set A 182 of
  288 (median 477.5, halves 88 and 94, 0 cut, 0 of 1,933 serve waits); Set B 170
  of 288 (median 447.0, halves 85 and 85, 0 cut, 0 of 1,948 serve waits); both
  352 of 576 (61.1%, median 460.5; doubt bar 322); effective encoder dimensions
  178 to 167 (1.2M to 6.4M). **Pooled `R37 + R41`: 687 of 1,152 (59.6%, median
  455.0; bar 644)** — level with `E17` (+1.0 points, SE 2.5) and +9.3 points
  (4.5 SE) over `N27`+`N24`
  ([report](docs/results/2026-12-24-neon-single-command-restart-second-seed.md)).
  User accepted the 1.2M internal restart for Breakout and directed continuing
  `NEON-PLAN` on Freeway and Qbert.
- **Freeway (`FW43` seed 43003, `FW47` seed 43019; read December 26): unassisted
  two-seed pass, 96/96 sampled games ≥ 25.** `12m/64x64/R32`, 500k actions
  (~103m each), spatial centered CDP + EMA target (`0.002`) + temporal-delta
  VICReg (`0.2/0.01`) + shadow world/policy EMA (`0.0005`) + domain-general
  `--disagreement-scale 1.0`, **zero action-override aid, zero teacher, zero
  freeze**: `FW43` **30.42 ± 0.09** (48/48 ≥ 25, range 29–31;
  [report](docs/results/2026-12-26-neon-freeway.md)), `FW47` **31.15 ± 0.12**
  (48/48 ≥ 25, range 29–32;
  [report](docs/results/2026-12-26-neon-freeway-second-seed.md)); pooled
  **30.78**, 96/96 (100%) ≥ 25, 0 truncations, 0 GPU faults.
- **Qbert (`QB45`, `QB49`, `QB51`; read December 26): unaided sampled pass on
  `QB49` (21,137, 4.88 pyramids/game); second seed `QB51` exploits Round-1 Coily
  loop (65,436, 0/24 pyramids).** `12m/64x64/R16`, `--life-loss-terminal`,
  spatial centered CDP + EMA target (`0.002`) + VICReg (`0.2/0.01`), `T=1.0`
  acting throughout, **zero teacher, zero freeze, zero restart**:
  - `QB45` (seed 45007, 2.0M, `--actor-entropy 3e-4` cut at 1.2M): **9,131 ± 44**
    (48/48 genuine first pyramids, 2.00 pyramids/game, 0 truncations;
    [report](docs/results/2026-12-26-neon-qbert-QB45.md)) — diagnosed high early
    entropy (`2.68` nats) and premature 1.2M LR cut.
  - `QB49` (seed 49009, 4.0M, `--actor-entropy 3e-5` cut at 2.4M, LR cut at
    2.8M): **21,136.98** mean (median 21,700; Cohort 1 20,604 [23/24], Cohort 2
    21,670 [24/24]), **47/48 (97.9%)** genuine first-pyramid clears (**4.88**
    pyramids/game) and **47/48 ≥ 15,000**, 0 truncations
    ([report](docs/results/2026-12-26-neon-qbert-QB49.md)).
  - `QB51` (seed 51011, 4.0M, identical command): **65,436.46** mean on Cohort 1
    (range 64,525–66,050; 40/40 games truncated at 25,000 actions), **0/24
    first-pyramid clears** — independently discovered the known Atari 2600 Qbert
    Round-1 Coily-lure infinite-score exploit (116.4 Coily lures/game), failing
    the first-pyramid and no-truncation bars
    ([report](docs/results/2026-12-26-neon-qbert-second-seed.md)). No third seed
    launched automatically per declaration.
- `--encoder-transplant` fills only the raw encoder. With a live encoder the
  EMA target and shadow copies start random, which their warm-up removes
  within 100 updates, so no code change is needed.

### What each lever did

Closed unless a new declaration reopens it; details in the ledger and
the linked reports under `docs/results` (dates November 15 to
December 11).

- **Kept:** ending the training episode on a lost life, with
  `--life-loss-reset` in evaluation and probes; the encoder freeze (an
  unfrozen encoder's variance concentrates in a few content-free
  dimensions and play collapses after 2.2M); the learning-rate cut
  (the step size held the learner at its level); checkpoint averaging
  after the cut (2 to 22 points of games over the 5.2M parent on five
  runs); a mature encoder from the first update (learns sooner; the
  encoder sets the level, `D60`'s is the best and no way to a better
  one is known); 5.2M actions (longer is flat); the acting schedule
  (the 1% mix was the wide paddle's whole gap to greedy play); the
  byte replay (frees 8.6 GiB, level unchanged); since December 13, the
  actor's entropy coefficient cut to a hundredth from 2.4M (sampled
  play rises to own play's level; `E15`, `E17`).
- **Not retained:** two-frame input; prior-continuation supervision;
  eight-step open-loop supervision (imagination calibrated, play
  worse; its encoders are not better donors); the minimal action set
  and the non-sticky or Atari-100k protocols; pixel auxiliaries
  (squared error, and cross-entropy on a 1:1 160x160 input); 128x128;
  model size 25m; completed real returns as critic targets; the
  playfield crop; a 300,000-frame replay; the actor-entropy cut to a
  tenth, alone and in the recipe (`N90`); tempered evaluation of a sampled-play agent; the
  standardized latent objective without the freeze (no collapse, seeds
  alike, below the best plain encoder); train ratio 64, a later freeze
  and encoder averaging as ways to a better encoder; more budget
  without the freeze.

### Reading rules

- A life-terminal agent must be evaluated and probed with
  `--life-loss-reset`.
- Declare each experiment in `docs/experiments` before launch (tests
  with bars, predictions, limits), launch its queue by hand, and do
  not override a declared reading post hoc. No automatic successors,
  unchanged long extensions or broad seed campaigns.
- Compare training runs on the return per training game over a late
  window (4.4M to 5.2M for the recipe; 2.8M to 3.6M for 3.6M runs).
  The path does not repeat between runs of one configuration: one
  checkpoint's games past the wall, one dump's policy readings or one
  probe of an unfrozen run are not evidence of an effect.
- Read own play (or sampled play) and greedy play separately and check
  `truncated_episodes` in every cell: greedy play can stall at the
  serve; a game cut at 864 is not a failure ("cut below 864").
- Under the acting schedule a restored checkpoint's default play is
  own play; `--action-temperature T --action-unimix U` draws it another
  way. Every sampled row from before December 7 carried the 1% mix.
- The state's linear position readouts and an encoder's single-frame
  readout do not rank agents across ways of training.
- A difference under about 30 games of 288 between two single averaged
  agents is not read as an effect without a repeat: means that share
  most checkpoints differ by up to 31 games on the same cohorts.
- Runs with the same command up to a change are exact twins to that
  point; a restored agent is not a twin of a fresh one.
- Seeds used: 22003, 1009 and 6007 (development), 5011 (held-out, used
  in development), 8017, 9029, 13007, 15013, 17011, 19001 to 19019, 21011,
  23003, 25013, 27007, 29009, 31013, 33017, 33018, 35027, 37003, 41011, 43001,
  43003, 43019, 45001, 45007, 49009, 51011. Take never-used cohorts for a
  gate reading (the queue files list the ones used).

### GPU and host

- Set `MEGANEURA_DEVICE_ID=0x744c` in every GPU job. Queues run under
  the host guard as `systemd-run --user` units with `MemoryMax`; a
  queue's `host` block pins the boot id and the amdgpu srcversion.
- **This boot** (id `18e65cf3-…`, kernel 7.0.0-48, amdgpu srcversion
  `2D617CF7524C5869599930A`, Mesa 26.2.4, up since 05:54 UTC December
  14) has no GPU fault record. **A fault record on it stops GPU work
  until the user reviews it:** save the evidence under the run root, no
  reset, no further GPU job. The boots of December 12 to 14 (Mesa
  26.0.8) and December 2 to 12 (kernel 7.0.0-44) ended without one. Seven faults on the boot before it (ring timeout,
  mode-1 reset, VRAM lost; six in frozen-inference jobs) were each
  reviewed by the user except the last (05:06 UTC December 1, evidence
  in `gpu-fault-20261201-0506/` under the transplant root); those
  reviews ended with that boot. After a review,
  `run_gpu_queue_reviewed.py` accepts only the fault records listed in
  the review file, for that boot.
- **Launch queues with the plain `run_gpu_queue.py QUEUE GUARDS_DIR`.**
  Its baseline read stops at 50,001 kernel records; a boot that
  outlives that needs `run_gpu_queue_longboot.py` (commit `466bc282`,
  the assistant's decision, not reviewed by the user), which stores a
  61 MB journal copy per job. After a reboot: rebuild queue host
  blocks and run a boot smoke first (`queue-80-boot-smoke.json` in the
  acting root is the pattern).
- Not device faults: a guard "kernel: probe timed out" stop, a "kernel
  journal limit reached" refusal, a "job time budget exceeded" stop and
  a runner "memory budget headroom" exit. Check the kernel log with a
  dated `--since` filter, move the cut job's partial files aside and
  relaunch the remaining jobs under a new queue file and guard
  directory. **While a trainer or cells run, do not read the whole
  kernel journal, grep the training log, walk or `du` the run roots,
  or run disk-heavy analysis** (the disk is slow when nearly full: a
  guard probe timed out and cut `U13` during a file survey beside
  another session's download); freeze cleanup units for the duration.
- The guard's job limit is wall-clock time and runs through a cgroup
  freeze; the trainer ends cleanly on that stop and writes its last
  weights. To hold a queue for another project, `kill -STOP` the queue
  runner between jobs and `-CONT` later. A frozen unit stays an OOM
  target. One GPU job of ours at a time. The card suspends when idle
  (about 26 MiB shown as used, `gpu_busy_percent` unreadable) and
  resumes several times within a cell, 27 kernel lines each; neither
  is a fault.
- **Other projects share the card and the disk.** The trainer and each
  cell of the byte-replay recipe hold 7.0 GiB and need 2,048 MiB of
  headroom (9.5 GiB free); a float-replay checkpoint's cell holds 15.8
  GiB. Before a launch check the card's users and tell the peer
  sessions (the Meganeura and mind-games sessions book the card over
  SendMessage and the `gpu-7900xt` ntfy topic) and run nothing beside
  their benchmarks. **User, December 11: Kindle is not working on
  performance, so accommodate their smaller requests by pausing the
  training:** freeze the queue's unit (`systemctl --user freeze UNIT`),
  confirm to the peer, and `thaw` after its release and a dated
  kernel-log check. The frozen trainer keeps its VRAM, the job's time
  limit keeps counting, and the pause is disclosed in the report.
- **Boot smoke of December 14** (`queue-86-boot-smoke.json`,
  `scratch-scripts/bootcheck86.py`, `analysis/bootcheck86.txt`):
  `E15`'s 32,768-action smoke of December 12 repeats under Mesa 26.2.4
  in every reported number and every tensor (141.4 against 145.6
  actions per second, the same 4,511 MiB peak), and `E17`'s stored
  sampled cell on cohort 4000039143 repeats game for game. The
  December 12 smoke (`queue-80-boot-smoke.json`, `bootcheck80b.py`)
  did the same on kernel 7.0.0-48. Checkpoint files of twin
  runs differ byte for byte while their tensors are equal, so compare
  tensors, not file hashes (`bootcheck80.py` did the latter and also
  stopped at timing fields).
- Pace on the previous boot: about 142 actions per second for the recipe
  (5.2M actions in 10.2 hours); a cell takes about two minutes on the
  card. Frozen evaluation also runs on llvmpipe (`VK_DRIVER_FILES` set
  to its ICD, no device id; 60 to 100 minutes and 10 GB per cell).
- **Check `df -B1M /` before a queue** (250,164 MiB free on December
  12 after the cleanup the user asked for; record and plans in
  `/x/Temp/kindle-cleanup-20261212/`). A 5.2M run writes about 7 GB; 36 cells write 8 GiB of frozen
  exports that duplicate kept weights and 2 GiB of guard journal
  copies. Remove the duplicates after each reading with the
  `plan_frozen.py` / `delete_frozen.py` pair (latest copy in
  `cleanup-20261212b/` under the acting root), which deletes a frozen
  export only when its tensors equal a kept file. The December 12
  cleanup kept each finished run's last checkpoint and the sources of
  every recipe mean, deleted other step checkpoints, initial weights
  and partial files (117 GiB), packed guard journal copies into one
  archive per guard directory and compressed logs over 1 MiB (72 GiB
  into 6.4 GiB). Roots from before November 15 and array dumps are not
  thinned; `/tmp` is a RAM disk that a reboot clears.
- Nothing is chained; queues are launched by hand, each after its own
  pre-launch checks (boot identity, kernel faults, card users, memory,
  disk, pinned sources), never in the same command as a check.
- Readers and replays for the recipe's runs are in the acting root's
  `scratch-scripts/` (`episodes75.py`, `train_returns75.py`,
  `cells76.py`, `cells77.py`, `report74.py`, `replay76.sh`,
  `average_checkpoints.py`); a script named in a declaration or a
  `sources-*.sha256` is immutable, so changes go under a new name.
- `gh` is authenticated on this host (since December 9). `gh pr edit`
  fails on a deprecated GraphQL field; update PR31 with
  `gh api -X PATCH repos/kvark/kindle/pulls/31 -F body=@FILE`. The
  description is limited to 65,536 characters, so keep its status
  section current in place (last text sent:
  `/x/Temp/kindle-breakout-budget-20261116/scratchpad-backup-20261116/pr31-body-20261226b.md`).

### World-model track and parked work

The isolated Breakout world model's best learner is the 4M
context-frame model with a 32-step rollout
([65k point](docs/results/2026-11-12-breakout-world-context-h32-65k.md):
held-out tracking 110/90/72/51/37 of about 115 at one to thirty-two
steps, 70% to 81% of the
[sticky-action oracle](docs/results/2026-11-14-breakout-sticky-oracle.md));
root `/x/Temp/kindle-world-scale-20261110`, driver
`python/examples/breakout_world_scale.py` (removed from the tree on
December 15, at `f8716112`). Its latent-overshooting
variant was OOM-killed before its first evaluation and has not been
rerun. The guided pixel-objective and CDP agents of November 10 to 12
(200k and 400k actions, greedy 44 to 223) are superseded by the clean
recipe. The cumulative-survival learner
(`kindle-world-survival-loss-learning-20261110.service`) ended with the
previous boot (its code is only at `f8716112` now); **do not restart
it without the user, and keep its two run roots** and the four kept `kindle-world-*-20261109` roots. CDP on
the other games and the five-game campaign stay parked.

### Open, for the user

Whether the long-boot guard
wrapper should have been a stop instead; Breakout's four needed actions
as the default; demonstrations outside the return normalizer; a rerun
of the latent-overshooting world run or of `L60` to 6.8M; restarting
the survival learner; thinning roots from before November 15; deleting
remote branches; the CPU power preference.

## Direction and retained results

Training is the priority. Backend optimization,upstream porting and JAX parity
are parked. The retained agent uses **centered CDP** with a jointly learned CNN,
categorical RSSM and imagined actor/critic. The isolated-world track
uses explicit pixel supervision; the denoiser still fails physics gates, with
bounded reward support retained as a development improvement. No pretrained DINO or Tiny
JEPA encoder is required. Explicitly select the intended objective; learned RGB
remains the CLI default.

The priority is compute-constrained success on this game set. Game-specific
model sizes,resolutions and learning settings are allowed; one universal recipe
is not required. Prefer useful frozen learning per GPU-hour. Start fromT16;
T64 is an experiment,not the default. Native32/48/64 geometry is supported.
Size1M works well for Boxing/Freeway but was much weaker for Breakout/Qbert.
Changing several settings to find a cheap useful recipe is allowed; disclose
them without claiming isolated causes or broad reliability.

Work on `phase2-levjepa-evaluation` and PR31. The branch includes the qualified
c8aeba28 implementation with portable dependencies. Do not switch to a separate
takeover branch or modify neighboring worktrees. Keep `runs/`,large data and
archived experiment ledgers out of Git.

The **five-game goal is unfinished**:

| Game | Retained evidence | Remaining limitation |
|---|---|---|
| [Boxing](docs/results/2026-10-25-cdp-cheap-boxing.md) |1M32:76.833/79.167,two learners with24/24 wins,in28m22s/28m13s; [live 12M64/R32](docs/results/2026-12-22-neon-live-encoder-runs.md), 400k actions: sampled 97.04, 24/24 wins, one learner, 60m|Both pass; broad reliability open|
| [Freeway](docs/results/2026-10-25-cdp-cheap-freeway.md) |Aided1M32:31.042/32.000,two learners with24/24 successes,in28m17s/28m50s; [live 12M64/R32 unassisted](docs/results/2026-12-26-neon-freeway-second-seed.md), 500k actions (`FW43`/`FW47`): sampled 30.42/31.15, 96/96 ≥ 25, in 103m each|Unassisted two-seed live pass; broad reliability open|
| [Pong](docs/results/2026-10-25-cdp-cheap-pong.md) |12M48/B16/R16:greedy15.208 on both learners,24/24 wins,in41m28s/41m31s; [live 12M64/R32](docs/results/2026-12-22-neon-live-encoder-runs.md), 400k actions: sampled 15.17, 24/24 wins, one learner, 58m|Greedy passes narrowly; sampled passes one of two, and the live learner by .17|
| [Breakout](docs/results/2026-11-02-cdp-breakout-replay-value1.md) | Guided CDP at 200k: sampled 70.750 / greedy 143.667 in 21m28s; [400k](docs/results/2026-11-03-cdp-breakout-budget400k.md): 92.792 / 173.708 in 43m37s. Clean fixed recipe (current work, above), 5.2M actions in 10.2 hours: averaged agents pass the first wall in 62% to 65% of 288 own-play games on seeds 8017, 5011 and 9029 (medians 461.5 to 483.5) and in 54% to 56% on seed 13007 (medians 435 and 445); with the entropy cut, 59.7% and 63.5% of 288 sampled games on seeds 17011 and 15013 (medians 456.5 and 460.5); [live 12M96/R16](docs/results/2026-12-24-neon-single-command-restart-second-seed.md), 6.4M with 1.2M internal restart (`R37`/`R41`): sampled 687/1,152 (59.6%), median 455.0 | Gate since November 18 (user): the perfect-knowledge planner's level under sticky actions, a held-out median near 437 with most games past 432 (the planner: 27 of 40, median 504). Met on December 13 (`E15`/`E17`) and live-encoder goal reached on December 24 (`R37`/`R41`, user ruling); two seeds of one command, broad reliability open |
| [Qbert](docs/results/2026-11-02-cdp-qbert-r20-seed18013.md) |Fixed240k/R20 (guided): greedy 15,279/15,931 on 16001/18013, 24/24 first pyramids each, in 26m; [live 12M64/R16 unaided](docs/results/2026-12-26-neon-qbert-QB49.md), 4.0M actions (`QB49`): sampled **21,137**, 47/48 genuine first pyramids (4.88 pyramids/game), 0 truncations, in 351m; second seed [`QB51`](docs/results/2026-12-26-neon-qbert-second-seed.md): sampled **65,436** via Round-1 Coily-lure exploit (0/24 pyramids, 24/24 truncated)|`QB49` passes unaided sampled gate by +6,137; second seed `QB51` converges to the known Atari Round-1 Coily-lure optimum; broad reliability open|

Published long-run scores are aspirations,not matched-budget comparisons.
Finite losses,short runs and backend speed do not establish mastery or CDP
superiority. Guided online returns and replay imitation losses are not frozen
competence. Keep detailed results in the roadmap and linked reports,not a
growing history in this file.

Useful Breakout diagnostic references:
- [Value consistency](docs/results/2026-11-02-cdp-breakout-value-consistency.md):
  sampled one-step RMSE.732/.941 versus complete-return6.682/6.691. Short targets
  use the same critic's bootstrap; terminal slices are outcome-conditioned.
  All32 diagnostic/73 source/912 active pins pass;6.366s CPU-only,original Qbert
  identity preserved. Import failure/repair retained; no new loss orlearner.
- [Encoder4e-5](docs/results/2026-11-01-cdp-breakout-encoder4e5.md):
  sampled/greedy56.292/104.667 versus25.292/42.625 at2e-5;21m28s versus22m27s.
  All227 pins,recovery,initial/frozen tensors,replays,guards and original
  services pass. Retain4e-5; earlier4M/expert10 rate failure remains relevant.
- [Representation and own-policy replay](docs/results/2026-11-01-cdp-encoder4e5-representation.md):
  ball/motion readouts improve but remain less precise than pixel diagnostics.
  All replacement action readouts trail the learned actor. Own episodes last
  25.36% longer and earn95.88% more reward/action; state distributions differ.
- [Teacher takeovers](docs/results/2026-11-01-cdp-breakout-recoverability.md):
  earlier control avoids108/120 recorded losses versus26/120 at the last
  near-descending state. This supports earlier-control investigation,not exact
  causal error attribution or optimal irrecoverability. CPU-only,293 pins pass.
- [Delayed-takeover states](docs/results/2026-11-01-cdp-breakout-takeover-states.md):
  onlytwo of21 earlier-only rescues project contact withinfive actions at delay16;
  14 already match the teacher command. Timing estimates/imperfect teacher do not
  isolate the cause. All480 joins/478 saved-branch recounts,nine inputs and524
  active Qbert pins pass;CPU-only2.766s,complete15:23:52 UTC November1. Do not rerun.

Completed negative results and protocol failures remain retained. Do not restart
completed learners,old queues,failed assessments or collectors; no unchanged
long extensions,broad seed campaigns or automatic successors. Consult the linked
protocol before a separately justified new experiment. Preserve original failures
when a separate CPU-only repair completes missing evidence; never relabel a
protocol-failed comparison as passed. Single-actor learning precedes swarms or
concurrent learners.

## Runtime and precision

Use **Auto** on the current AMD RX7900XT/RADV. BF16 and
`KINDLE_DEVICE_TARGETS` remain unavailable. Three paired early updates leave the
first reward projection unchanged underF16 while Auto changes it; derivatives
and mechanism remain unmeasured. Completed F16/Auto B2/T64 lives do not justify
extensions. [Precision evidence](docs/results/2026-10-25-cdp-amd-precision.md).

Current retained learning uses native447fe50/SHA256 prefix35ad0db and the exact
matching runner. Breakout retains `/x/Temp/kindle-breakout-corrective-20261028/runtime`;
current Qbert uses `/x/Temp/kindle-qbert-color-masks-20261101/runtime` with the
qualified faster,decision-equivalent teacher.
Each declaration pins exact native,runner,teacher and source bytes. Optional
posterior,temperature,centroid,open-loop and imitation-decay runtimes have
separate receipts; do not mix overlays. Preserve source-specific validation
failures and limits. No rebuild is needed for an exposed learning-rate change.

## Experiment practice

- Treat every declaration-pinned script as immutable, including CPU analysis.
  Write changes under a new filename and declare them separately.
- Use small development runs and meaningful checks; avoid turning preparation
  into another backend qualification project. Automate monitoring and audits.
- Keep batched inference with eight independent Atari environments. Report
  aggregate actions and emulator frames separately,plus wall-clock time.
- Retain config,seeds,source/native identity,curves and frozen natural-episode
  evaluations against actual-initial controls. Record aids,budgets,cutoffs and
  failures. Confirm promising changes across seeds before reliability claims;
  selected/reused development seeds are not held-out tests.
- Checkpoints omit replay,live belief,games and RNG. A restored extension is a
  warm start,not uninterrupted learning or an independent seed. Restore preserves
  architecture/geometry and rejects fresh-training overrides.
- Preserve native max-pooled frames and one GPU resize; verify small-object
  visibility. Do not reintroduce CPU downscale followed by upscale.
- Put compact results in docs/results and update PR31. Logs,weights,videos,
  build caches and profiling dumps belong outside Git. Keep useful checkpoint
  milestones; release disposable build caches after packaging.

## GPU operation

GPU work is authorized unless the device is genuinely faulted. Set
`MEGANEURA_DEVICE_ID=0x744c` (RX 7900 XT) for every GPU job: on November 14
Blade's default adapter switched to the integrated GPU without a kernel message. Known allocation
warnings alone are not an approval gate. Use the existing host guard and stop on
real faults or numerical failures. No automatic driver reset/reload/reboot.
Separate NVML polling is unnecessary for the current experiment. Check live
process/service identity before work; an observer timeout is not a stopped job.

The current AMD host is separate from the original NVIDIA PMU incident. Older
595/615 drivers repeatedly halted during first-world initialization,before
checkpoint loading. An ASLR-disabled debugger success was not a fix; localization
does not establish a buffer,firmware or hardware cause. On that host,use the
prepared pre-submission capture after recovery,not another blind restore. The
ABI-specific GDB collector applies only to its original binary. On a new healthy
GPU,qualify bounded initialization/restore and record device/driver identity
without inheriting old boot assertions.

## Historical material

On this host, the original checkpoints remain in the verified local extraction
`/x/Temp/kindle-amd-20261025/handover`. The historical shared-transfer pathname
below is absent at the November10 cleanup check; see the cleanup report.

The shared transfer `/mnt/data/kindle-handover-20261025` contains the4096-action
context smoke and2M Breakout originals,matching all346 tensors. Other historical
game weights were not transferred. New AMD checkpoints remain locally retained.
Original archives moved to `/x/Artifacts/shared-drive-cleanup-20261025` on the
original machine; exact counters and paths are in the handover.

Old incident/optimization ledgers and detailed data remain on
`archive/phase2-before-cleanup-20261025`; current reports stay here.
Earlier expanded instructions remain in Git at34b1e74; the earlier experiment
ledger is preserved at52c2174 (and earlier113ecde/8b1ba49) and in the roadmap/reports; the Breakout ledger of
November 10 to December 11 is in the roadmap and in this file at 217e7e58. Historical “next”
paragraphs are not active instructions. Preserve user-authored TASK.md and
docs/cdp-claude-feedback.md as context; subsequent CDP decisions and measured
results supersede their older architecture/performance assumptions. Do not
merge this or upstream PRs on the user's behalf.
