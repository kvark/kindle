# CDP machine handover

Read [AGENTS.md](../AGENTS.md) for working constraints, the
[roadmap](kindle_single_life_dreamer_plan.md) for retained results and gates,
and [PR31](https://github.com/kvark/kindle/pull/31) for the live dashboard.
The five-game goal remains unfinished. Detailed experiment history belongs in
those reports; historical “next” paragraphs do not authorize restarting jobs.

The [latest old-run/worktree cleanup](results/2026-11-10-storage-cleanup.md)
increases available space39.41 GB to316.20 GB(294.48 GiB) at completion.
Remove Meganeura's6.93 GB Cargo cache,three obsolete source worktrees,two stale
registrations,the unused plotting environment and393 empty old output directories.
All dirty/untracked worktree source has verified archives and tested recovery;
commits/branches remain reachable. Retain the patched Naga dependency.

The2,478 older logs now live in the verified4.48 GB archive at
`/x/Artifacts/kindle-log-archive-20261110`;restore before checking an old original
pathname. Models,shared checkpoints,current runtimes/data and280 protected input
hashes remain intact. The learner and both monitors stay frozen. Cleanup and
recovery receipts: `/x/Artifacts/kindle-storage-cleanup-20261110`.
Earlier137 GB and671 MB cleanup passes remain recorded in their linked reports.
Retained artifacts can share hardlinks/sparse blocks;keep their bytes immutable.

## Current work — November 10

Kindle now builds against **upstream Meganeura main** (`a0eff600`, Blade
`d9112e26`) instead of the October handover fork; see the
[switch report](results/2026-11-10-meganeura-main-switch.md). The fork's
`MEGANEURA_COMMAND_CACHE`/`IMAGE_VIEWS`/`CONVOLUTION_*`/`COPY_COMPOSITION` flags
are inert. Since November 15 the pin is main `e3215fa2`, which adds
`Session::slot_buffer`; the retained-off actor-dynamics/expected-value
parameter snapshots are same-queue device copies again.
Run every heavy job as a memory-capped `systemd-run --user` unit; a bare
`cargo test` peaked at 17.6 GB and the OOM killer took the session down.

The goal **prove the world model training on Breakout** is active and has
its first learner that beats the previous best at every horizon. Three
feedback-side screens ([16x more play](results/2026-11-10-breakout-world-scale.md),
[96x96 frames](results/2026-11-10-breakout-world-rgb96.md),
[palette-committed feedback](results/2026-11-10-breakout-world-palette-feedback.md))
left eight-step development ball tracking at 38/107, 36/112 and 23/112 against
the 64x64 control's 53/107, and a [linear state probe](results/2026-11-10-breakout-world-state-probe.md)
showed why: the spatial-history recipes never encode the ball in the recurrent
state, only in fed-back frames that fade. [Removing the image history](results/2026-11-10-breakout-world-state-only.md)
makes the state learn the ball (prior-state readout 14/7 native pixels at one
step, 20/11 at sixteen, baselines 40/28); the 1M state-only recipe at 96x96
for 65,536 updates (74 minutes of native calls, 68 ms per update) reaches
observed 113/113, one-step 109/112, four-step 93/112, eight-step 70/112,
sixteen-step 46/115 and thirty-two-step 15/102 on the shared development
origins, against the control's 101/66/53/25/11, and predicts near-term brick
hits where the spatial recipes never did. Its bricks blur (balanced error
.32); a [fixed observed context frame](results/2026-11-10-breakout-world-context-frame.md)
(`rgb_context_lag` 8) keeps the scene sharp with the ball still in the state
(1M, 16,384 updates: four-step 72/112, eight-step 32/112, brick error .011;
4M at 16,384: four-step 74/112, eight-step 30/112, brick error .010, its 65k
continuation stopped at that point and reproducible from `queue-96-context-4m.json`).
Whole agents can now train this objective: `world_pixel_loss` and
`world_prediction_length` (plain learned-RGB worlds, full BPTT) with runner
flags `--world-pixel-loss`/`--world-prediction-length`. The first
[Breakout agent with the state-only 96x96 world objective](results/2026-11-10-breakout-agent-world96.md)
(seed 1009, 200k actions, 4M/96/B8/T32/R16, motion cross-entropy, 16-step
rollout, retained guidance, no CDP and no exploration bonus; 12,469 updates
in 31 minutes) is a negative result: frozen sampled 4.760 / greedy 4.785 on
cohort 4000022003 (initial 1.250 / 2.167) against retained CDP 1009's 94.625
greedy / 70.500 sampled and fresh CDP 22003's 75.250 / 44.708, with guided
online returns averaging 34.5 that the frozen policy does not carry. That
run was not matched: it also changed model size, resolution, batch geometry,
guidance labels, actor unimix, the dynamics rate and the replay-value scale
and dropped the action-effects bonus (protocol correction recorded). The
[matched follow-up](results/2026-11-10-breakout-agent-world96-matched.md)
keeps the retained 12M/B16/T16 recipe (bonus, corrective labels, unimix,
rates) and swaps only the world objective (motion cross-entropy, 8-step prior
image rollout; runner now allows the bonus with a pixel world). Frozen on
cohort 4000022003: **64x64 greedy 151.080 / sampled 40.286** (12,477 updates
in 33 minutes, 143 ms per update, VRAM 9.5 GiB) and 96x96 greedy 114.625 /
sampled 38.231 (54 minutes, 17.6 GiB), against the retained CDP learner's
94.625 / 70.500 on the same cohort and initial controls near 2. The pixel
objective wins greedy by a wide margin and loses sampled; one seed, no
held-out qualification, 0 two-wall episodes. Root
`/x/Temp/kindle-breakout-world96-matched-20261110` (unit finished).
[Retained CDP plus the pixel objective as an auxiliary](results/2026-11-10-breakout-agent-cdp-pixel-aux.md)
(`world_pixel_scale`, `--world-pixel-scale`) scores greedy 104.036 / sampled
61.692 at scale 1 (the most balanced learner; CDP loss still falls to .056)
and 68.292 / 47.667 at scale .1 (the objectives interfere); root
`/x/Temp/kindle-breakout-cdp-pixel-aux-20261110` (unit finished). The
[second seed](results/2026-11-10-breakout-agent-pixel-seed22003.md)
(22003, root `/x/Temp/kindle-breakout-pixel-seed22003-20261110`, unit
finished) holds the pattern against fresh CDP 22003's 75.250 / 44.708: pixel
world 99.259 / 28.375, CDP plus pixel at scale 1 **101.040 / 68.280**.
Two-seed means on that cohort, greedy / sampled: CDP 84.9 / 57.6, pixel
world 125.2 / 34.3, CDP plus pixel 102.5 / 65.0. On the retained learner's
own [original cohort 4000001009](results/2026-11-10-breakout-agent-cdp-pixel-budget400k.md)
the picture differs: retained CDP 143.667 / 70.750, CDP plus pixel 103.040 /
66.538, pixel world 156.840 / 37.680. Consistent across all three
seed/cohort pairs: the pixel world wins greedy and loses sampled, and both
pixel-world learners vary far less between cohorts than CDP. At **400k** the
retained CDP learner leads the CDP-plus-pixel learner on both cohorts and
both modes (92.792 / 173.708 and 120.625 / 150.750 against 85.583 / 135.593
and 102.840 / 134.519, greedy second) in two-thirds of the time (43.6 against
65.5 minutes; root `/x/Temp/kindle-breakout-cdp-pixel-400k-20261110`, unit
finished), so the auxiliary does not improve the retained recipe at a fixed
budget. The pure pixel world's 400k life (root
`/x/Temp/kindle-breakout-pixel64-400k-20261110`, unit finished, 65 minutes)
scores **185.160 greedy / 83.615 sampled** on cohort 1009 and **158.625 /
100.917** on cohort 22003 against CDP's 173.708 / 92.792 and 150.750 /
120.625: across all five seed/cohort/budget pairs tried, the pixel objective
wins greedy and loses sampled, at 1.5 times the training time. An
[action-temperature diagnostic](results/2026-11-10-breakout-action-temperature.md)
on the 400k checkpoints (cohort 1009) shows the sampled deficit is
distribution sharpness, not ranking: at temperature .5 / .25 the pixel world
scores 162.5 / 198.8 against CDP's 106.4 / 113.9 (temperature 1: 83.6 against
92.8). Still development seeds on reused cohorts; 0 two-wall episodes
anywhere (best single episode 404). [Lowering the actor entropy scale](results/2026-11-10-breakout-agent-pixel-entropy.md)
(1e-4, 3e-5) or removing the 1% actor unimix does not sharpen the
pixel-world actor: policy entropy stays at .80 to .89 nats, sampled scores
stay at 29 to 38 and greedy scores drop to 87 to 129 (all one seed), so
neither explicit policy knob is the lever; return normalization and the
imitation term remain untested. Porting the [context-frame decoder to the
agent](results/2026-11-11-breakout-agent-context-frame.md) (`--world-context-lag`,
runner and native support committed) is also negative at 64x64/12M: sampled
27 / 35, greedy 77 / 73, pixel losses unchanged, 20% slower. The [fresh-seed
screen](results/2026-11-11-breakout-agent-pixel-seeds.md) settles the
variance question against the pixel recipe's favour: seeds 3005 and 4007
score greedy 108.5 / 160.9 and 50.5 / 43.7 on the two cohorts (sampled 46 /
35 and 23 / 23), so the recipe's greedy score spans 44 to 161 across four
seeds while its world losses do not move. **The claim that the pixel
objective beats CDP in greedy play on every pair is withdrawn**; what holds is
a higher greedy ceiling (four runs above 150 against CDP's best 150.8 at
400k), a four-seed greedy mean above CDP's two-seed mean on the new cohort
(113.7 against 84.9), a worse sampled mode on every seed, and a less
predictable learner. The [4M context-frame world at 65,536 updates](results/2026-11-10-breakout-world-context-frame.md)
(`train-96-context-4m-65k-v4`, 349 ms per update, 6h31m, run without the
host guard after a 14G OOM and a guard probe timeout killed two attempts) is
the **best Breakout world model so far at every horizon with sharp bricks**:
observed 113/113, one-step 111/112, four-step 97/112, eight-step 72/112,
sixteen-step 53/115, thirty-two-step 22/102, brick balanced error .007 /
.022 / .053 at 8 / 16 / 32, against the control's 101/66/53/25/11 and the
state-only world's 109/93/70/46/15 with .32 brick error. On a [fresh
held-out corpus](results/2026-11-11-breakout-world-heldout.md) (seed
777001, 16 episodes) it scores 112/115, 93/117, 72/113, 41/111, 19/116 with
brick error .009, against the state-only world's 109, 87, 65, 38, 19 and
.223: the development screens hold at one to eight steps and were optimistic
at sixteen and thirty-two, the fitting corpus is not memorized, and the
ordering of the two worlds holds. Training the same world with a [32-step
rollout in a 48-step window](results/2026-11-11-breakout-world-context-h32.md)
(32,768 updates, 870 ms each, 8 hours) raises thirty-two-step tracking to
31/102 on the development origins and 28/116 held-out (from 22 and 19) with
sharp bricks, at a cost of 3 to 9 counts at one to eight steps held-out and
2.5 times the time per update; the long-horizon limit was partly an
objective-horizon limit, and 24% to 30% at thirty-two steps is the new
standing number. The [1M model with the same 32-step rollout for 65,536
updates](results/2026-11-11-breakout-world-context-1m-h32.md) (682 ms per
update, 12.4 hours) reaches 24/102 development and 18/116 held-out at
thirty-two steps with the best held-out sixteen-step count (45/111): capacity
limits the long horizon under the longer objective, so the 4M model with the
32-step rollout is the better use of compute. Its [65k budget
point](results/2026-11-12-breakout-world-context-h32-65k.md) (sixteen hours,
867 ms per update) is the **best Breakout world on record at every horizon**:
development 112/99/75/61/32 at one to thirty-two steps, held-out
110/90/72/51/37 with brick error .007 / .045, against the 16-step world's
held-out 112/93/72/41/19; thirty-two-step tracking is 32% held-out, and the
curve was still rising. The [12M model under the same objective](results/2026-11-12-breakout-world-context-12m-h32.md)
(32,768 updates, 1,241 ms each, 11.4 hours) gains 3 to 4 held-out counts at
eight to thirty-two steps over the 4M model at equal updates and trails its
65k point by 5 to 6: budget buys more than capacity in this range. Its [131k budget
point](results/2026-11-13-breakout-world-context-h32-131k.md) (33 hours,
894 ms per update) scores held-out 110/91/71/56/38 with sharper bricks (.006 /
.040), within checkpoint noise of the 65k point: a post hoc held-out probe of
every checkpoint shows neighbouring points 18 counts apart at thirty-two
steps, and past 65k updates the gain goes mostly to the fitting corpus
(thirty-two-step window means 34 to 45 against held-out 32 to 36), so more
updates no longer pay. A [sticky-action oracle](results/2026-11-14-breakout-sticky-oracle.md)
(CPU emulator replays of the recorded actions with fresh sticky draws) caps
one-draw tracking of the recorded continuation at 90% / 70% / 41% at eight /
sixteen / thirty-two steps (best point forecast 94% / 77% / 50%); the best
world reaches 70% / 72% / 81% of that, and its misses sit in ball contacts:
brick bounces, which are deterministic, are tracked 50% to 71% at four to
sixteen steps, paddle bounces 13% to 25% against a 41% to 68% ceiling. The
world is a near-deterministic hedger: its four prior draws agree (any of four
75 against 71 to 74 single at eight steps; oracle .955 against .903) and most
paddle-bounce forecasts show a smeared ball, because the image suffix scores
decoded prior samples against one recorded outcome. A [32-step latent-overshooting
variant](experiments/2026-11-14-breakout-world-context-latent-h32.md)
(priors matched to detached posteriors by KL, no prior decoding, 392 ms per
update) was killed by the kernel OOM killer at update 7,680, before its
first evaluation, while frozen to lend the GPU to a smoke (host RAM ran out;
frozen units remain OOM targets); it has not been rerun. The user then
redirected the work to [Breakout agents without hand-made relevance
priors](experiments/2026-11-15-breakout-clean-representation.md): no motion
weighting, hand action features, context frames or teacher guidance;
scripted-teacher demonstrations only as an initial phase; value gradients
into the representation tested. [Its five arms](results/2026-11-15-breakout-clean-representation.md)
(12M, 64x64, train ratio 16, 400k actions, seed 1009; root
`/x/Temp/kindle-breakout-clean-20261115`) leave the ball out of the model
state in every arm (linear probe 19.5 to 24.8 source pixels against 27.3
untrained; paddle 2.4 to 7.7 px). Clean D3 plays 4.3 / 4.0 sampled /
greedy on cohort 4000777001; `--actor-critic-gradient` is the one lever
that moved play (7.2 / 7.4, sharpest paddle); demonstrations sharpen the
paddle but shock the return scale (1 to 48) and leave greedy policies
that never press FIRE; removing the replay-value gradient changes
nothing. The clean arms replay each action 16 times against DreamerV3's
32 (Atari) and 256 (Atari100k). [Arm B at train ratio
64](results/2026-11-15-breakout-clean-ratio64.md) (99,907 updates, 165
minutes) plays 9.8 to 11.1 frozen with no FIRE stalls and moves the ball
probe only to 19.3 / 16.1 px (within 8 px .081), still improving at the
end; its 100k checkpoint, with B's update count, plays worse than B. The
[96x96 run at the same ratio](results/2026-11-15-breakout-clean-ratio64-96.md)
(293 minutes, 16.3 GiB) is the best clean pixel-objective learner: frozen
20.3 to 25.3 in all four cells, vertical ball probe error 11.1 px (R² .74)
against 16.1 at 64x64, horizontal still 18.3; 96x96 is the clean default.
A [second seed](results/2026-11-15-breakout-clean-ratio64-96-seed22003.md)
(22003) repeats it: frozen 19.1 to 22.1, ball 18.6 / 13.9 px; two-seed
mean about 21 on both cohorts in 4.9 hours. The same probe reads the
retained guided CDP learner's ball at 8.4 / 8.8 px (within 8 px .39), so
guidance or the latent objective holds the horizontal position no clean
pixel learner holds. The [clean centered-CDP arm](results/2026-11-15-breakout-clean-cdp-96.md)
(same recipe, world objective swapped to centered CDP with encoder rate
4e-5; 187 minutes, 15.4 GiB) separates them and is the **best clean
Breakout learner**: the latent objective learns the ball without labels
(probe 7.4 / 7.7 px at 100k, 6.0 / 6.3 at 300k, within 8 px .53 to .67,
better than the guided learner at every kept checkpoint) and frozen play
at 400k is 71.1 to 91.4 (medians 28 to 38, best 410) against the pixel
recipe's 21 and the guided learner's 91 to 192. Online returns peak at
124 near 200k actions, then fall as the return scale jumps (20 to 93) and
policy entropy rises (.5 to 1.3 nats). The [second
seed](results/2026-11-15-breakout-clean-cdp-96-seed22003.md) (22003)
does not repeat the ball result: its probe stays at 14 / 19 to 22 px
(within 8 px .08 to .12) at every checkpoint, online returns sit at 19 to
23 through 250k actions, and frozen play is 34.4 to 58.8 (medians 21.5 to
33). Two-seed frozen means are 53 to 75 against the pixel recipe's 20 to
22; whether the latent objective picks up the ball depends on the seed.
The user's goal since November 15 is **make Kindle learn Breakout well**.
Published agents that play Breakout well at 100k actions (IRIS 84,
DIAMOND 133, BBF 371, EfficientZero 414 against DreamerV3's 31) all end
the training episode on a lost life; the clean recipe did not. The
[life-loss terminal experiment](experiments/2026-11-15-breakout-life-loss-terminal.md)
(`--life-loss-terminal`, training only, whole-game evaluation) runs the
clean CDP recipe with that boundary on both seeds, then a ratio-16 pair:
root `/x/Temp/kindle-breakout-life-20261115`, unit
`kindle-breakout-life-20261115`, about 8.7 hours from 22:09 UTC November
15. On a
[fresh agent cohort](results/2026-11-12-breakout-agent-heldout.md)
(4000777001) the seed-1009 pixel-world agent beats the retained CDP agent in
greedy play at both budgets (177.8 / 163.2 at 200k, 223.0 / 192.0 at 400k),
loses sampled at 200k (48.0 / 75.2) and ties it at 400k (89.8 / 90.6). The
[paired CDP seed screen](results/2026-11-12-breakout-agent-cdp-seeds.md)
(CDP on seeds 3005 and 4007: greedy 93.0 / 112.0 and 82.3 / 100.4, sampled
39.4 / 41.1 and 49.6 / 43.7) settles the variance question: with four seeds
each, greedy means are close (CDP 95.6 against pixel 113.7 on cohort 22003)
but the pixel recipe's range is two to three times wider (44 to 161 against
75 to 112), and CDP's sampled mode is about 18 points higher on average while
also varying widely (39 to 71). 0 two-wall episodes in 70 evaluations, best
single episode 414.
First-run root
`/x/Temp/kindle-breakout-world96-agent-20261110` (unit finished). World-model root `/x/Temp/kindle-world-scale-20261110`; driver
`python/examples/breakout_world_scale.py` (`probe` mode runs the state readout
on any checkpoint; removed from the tree on December 15 with the other
retired experiments, kept in Git at `f8716112`). These are development screens on reused seed 41001 and
reused origins, not held-out qualification. CDP and the five-game campaign
stay parked.

The previous [cumulative-survival learner](results/2026-11-10-breakout-world-survival-loss-learning.md)
remains frozen by systemd at the user's request at update 9,964/16,384
(`kindle-world-survival-loss-learning-20261110.service`, PID 2287733); it holds
about 1 GB of host memory and 0.5 GB of VRAM. Do not thaw, restart or stop it
without the user. Its fixed protocol, qualification and the closed RGB-event
reviews stay as recorded in their reports; its runtime is the fork's.

## Preserved source and fresh-machine setup

The working branch is **`phase2-levjepa-evaluation`**, continuing PR31.
It now contains the qualified c8aeba28 library implementation directly, with
portable Git dependencies. There is no separate takeover branch to switch to.
The previous356-commit work history and detailed experiment corpus are retained
on [archive/phase2-before-cleanup-20261025](https://github.com/kvark/kindle/tree/archive/phase2-before-cleanup-20261025).
The working branch keeps current results, source and tests; no `runs/` tree,
raw experiment data or checkpoint history is committed.

| Dependency | Revision |
| --- | --- |
| [Meganeura](https://github.com/kvark/meganeura) | `e3215fa2393427db29282a2326b3a61c1cedeba1` (main) |
| [Blade](https://github.com/kvark/blade) | `d9112e26ab1244d9e206e7d27387295a28cb3fa3` (main) |
| Naga (wgpu trunk, dev-dependency) | `9964733300924e724b6d41ef268e7c2933f3dcdb` |

Since November 10 the source builds against upstream Meganeura main instead of
the preserved `handover/cdp-qualified-20261025` fork (`423d3736`/Blade `bbbc93b7`).
The fork's command cache, image views, convolution reuse, pooled tapes and
diagnostic-group APIs are gone; its `MEGANEURA_COMMAND_CACHE`,
`MEGANEURA_IMAGE_VIEWS`, `MEGANEURA_CONVOLUTION_WORDS`, `MEGANEURA_COPY_COMPOSITION`
and `MEGANEURA_CONVOLUTION_REUSE` flags are inert. The optional
actor-dynamics/expected-value parameter snapshots crossed the host from
November 10 until the November 15 repin on `e3215fa2`, whose
`Session::slot_buffer` accessor restores the same-queue device copy.
Retained runtimes under
`/x/Temp/*/runtime` keep their own fork binaries; the checkpoints they wrote
still load, but new learners are not byte-comparable to the fork's qualifiers.
Only the user merges PRs. Cargo fetches the dependency revisions without sibling
checkouts or old absolute paths. The prior handover verified329 library source files
against the measured implementation and passed CPU workspace/Python compilation.
`tools/handover/verify_sources.py` and its manifest (removed from the tree on
December 16, kept in Git at `7afbc3d9`) preserve the source receipt
and eight explicit cleanup differences: Rust formatting, actual dependency
revision reporting, and two stale CPU test repairs. Learning operations and
checkpoint architecture validation are unchanged. A separate Meganeura
portability repair records GPU commands directly on Metal/GLES, whose Blade
backends do not expose Vulkan secondary encoders; the Vulkan path is unchanged. The full CPU Rust suite passes
(127 tests;78 GPU tests ignored), as does formatting.
No GPU qualification or speed claim follows from CPU checks. Rebuilt binary
bytes can differ with paths, compiler and dependency metadata. On a new machine, rebuild instead of importing the original Linux/CPython3.14
binary. The current AMD machine already has qualified CPython3.13 packages; use
the matching retained runtime above and do not repeat its completed qualification.

Example setup (Python3.11+; original environment was3.14.4, Rust1.98.0):

```sh
git clone --branch phase2-levjepa-evaluation https://github.com/kvark/kindle.git
cd kindle
python3 -m venv python/.venv
. python/.venv/bin/activate
git show 7afbc3d9:tools/handover/requirements.txt > /tmp/kindle-requirements.txt
python -m pip install -r /tmp/kindle-requirements.txt
cd python
maturin develop --release --locked
cd ..
```

The requirements record the source machine's versions, rather than silently
upgrading the environment. Install the target's Vulkan driver and obtain Atari
ROMs separately; ROMs and the Python virtual environment are not in the transfer.
A release build is not a successful GPU initialization check.

The original NVIDIA runtime enabled the flags below. This is historical
configuration, not a command for the current AMD machine: in particular,
`KINDLE_DEVICE_TARGETS=1` is unavailable here. Use each active declaration's exact
environment instead of copying this block.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MEGANEURA_COMMAND_CACHE=1 KINDLE_DEVICE_MEANS=1
export MEGANEURA_IMAGE_VIEWS=1 MEGANEURA_CONVOLUTION_WORDS=1
export MEGANEURA_COPY_COMPOSITION=1 KINDLE_DEVICE_TARGETS=1
export MEGANEURA_CONVOLUTION_REUSE=1
```

Select the target GPU/ICD using that machine's actual configuration. Do not copy
`MEGANEURA_DEVICE_ID=0x2c02`,5080 name assertions, old driver versions or boot IDs
onto another GPU. Declare actual device/driver expectations for the host guard.
These flags retain the qualified implementation; capability fallbacks and
performance on other GPUs still need checking.

## Transfer package

Historical shared destination: **`/mnt/data/kindle-handover-20261025`**.
That pathname is absent at the November10 cleanup check. The retained local
extraction is `/x/Temp/kindle-amd-20261025/handover`; all eight files of its
two original checkpoint sets still match the October25 availability receipt.
This cleanup does not modify `/mnt/data`. The archive/bundle details below
describe the original transfer package, rather than a new verification that
the historical shared directory is present.

`manifest.json` identifies every included artifact by original path, size and
SHA256. `archive-review.json` records independent verification of all304 members.
The artifact archive is392,172,204 bytes (about374MiB); it contains no build caches.
`README.md` there lists package contents and source revisions. Source Git bundles
provide an additional fallback to the pushed branches.

Extract into a new local directory, after checking the archive SHA256 against
the manifest. Never extract over an existing run. The archive includes:

- `context64/frozen-checkpoint`: recovered867-update B2/T64 weights, and the
  successful frozen-restore review. See the recovery note below.
- `breakout-b8/2m-frozen`: recovered source-control export from the warm-start
  evaluation, learner counter499939 and environment counter2027152. All346
  tensors are finite. It is a frozen derivative of the2M control; the complete
  original training logs and initial/500k checkpoints are not included.
- `diagnostics`: retained PMU captures and prepared pre-submission collector.
- `original-runtime`: original native package, build receipt and example helpers.
  Historical scripts contain absolute paths and host pins: treat as evidence,
  not ready-to-run controllers on another machine.

**Originals located:** the shared-drive cleanup moved the runs to
`/x/Artifacts/shared-drive-cleanup-20261025` on the original machine; they were
not lost. Verified original checkpoints are:

- `kindle-cdp-breakout-context64-20261023.5OA15Iew/smoke/checkpoints/4096`:
  learner867, environment4096.
- `kindle-cdp-breakout-budget-20261021.wqYChxy8/checkpoints/2000000`:
  learner499939, environment2000000.

Both originals match all346 tensors in their corresponding shared-package
frozen exports exactly. The exports have advanced environment counters5120 and
2027152; preserve their metadata rather than relabeling them as original saves.
The shared package remains usable without transferring the whole local archive.
Use the saved originals when their original counters or full run evidence are
needed. Neither version preserves replay, games, RNG or live belief.

For historical artifact paths, look under the relocated run directory above.
The package is deliberately not a copy of every profiling dump or checkpoint.

## Original arrival procedure — completed on this AMD machine

The following describes the October25 transfer protocol. Its initialization,
restore and fresh context experiments are complete. Do not execute this list
again on the current machine or treat its BF16 recipe as current AMD settings.
Use the active work above and Auto precision. A genuinely new machine needs
its own bounded host qualification, not a repetition of completed learning.

1. Build the preserved runtime and record source, compiler, Python, GPU and driver
   identity. Check available memory/disk. No backend port or optimization first.
2. Run a bounded initialization/frozen restore under `gpu_host_guard.py` or
   `run_gpu_queue.py`, using the recovered867-update checkpoint and an output
   directory created for this check. Use eight environments, native observation
   size, the published Atari protocol and sticky actions.25. Frozen evaluation
   must produce zero updates and preserve all346 tensors. A1024-action check
   suffices for this startup boundary; it is not a learning evaluation.
3. If initialization succeeds, finish the smoke review and run the declared
   fresh Breakout1009 B2/T64 life, with500k and2M checkpoints and the actual
   initial control. Eight streams;128 replay positions/update;ratio32;12M/BF16;
   centered CDP and action-effects coefficient1; no Freeway action aid. Expect
   first update at action632,124843 updates at500k,499843 at2M. Full life is
   fresh, not a continuation from the smoke or prior warm-start8M model.
4. Evaluate fixed milestones with24 natural sampled episodes each (three per
   stream), zero updates and full replay/videos. Compare to retained B8/T16
   scores58.83/98.21/1.42. Disclose different hardware/build, and the coupled
   sequence-length/independent-batch change. Review before any extension or seed
   replication. Stronger Qbert learning follows useful Breakout evidence.

See the existing runner's `--help` and the archived declarations for the complete
protocol. Do not launch the old absolute-path `run.py train` unchanged. Retain
ordinary guard checks, accounting and actual-initial/frozen comparisons; do not
turn relocation into another weeks-long qualification matrix.

## GPU fault scope

On the original host, ordinary restore repeatedly produced Xid62/PMU halt on
615.71.09 and595.91.07. One traced restore succeeded; an ASLR-preserving trace
later failed while waiting for the first world's device-local buffer fills,
before checkpoint loading/model execution. IOMMU errors followed30s later.
This localizes the wait, not the root cause. Neither hardware, driver/firmware
nor invalid runtime arguments are conclusively excluded.

No blind retries on a faulted device, and no automatic reset/reload/reboot.
The prepared collector records fill handles/capacities/offsets/sizes/values and
stops before Blade submit. Six CPU cases passed; native capture remains unrun.
Its ABI and symbols apply only to the original binary. On another healthy GPU,
start with the bounded restore above; do not inherit a historical machine-wide
stop or presume the failure reproduces there. Stop and collect evidence if it
actually faults. No training was launched during this handover.

## What not to redo

Do not restart Pong2M, the rejected B32 Freeway recipe, unchanged Breakout
warm-start extensions, the45-run old matrix, kernel geometry sweeps or JAX parity.
No concurrent/swarm learner project. Current five-game scores and limitations
are in the roadmap. User-authored `TASK.md` and `docs/cdp-claude-feedback.md`
are now tracked unchanged as historical intent/review, not current measurements.
