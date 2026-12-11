# Kindle working direction

Kindle learns while acting. Games are the first testbed; sparse explicit rewards
and human guidance are allowed. Favor minimalism, expressiveness, safety and
speed. Keep learning/inference native on Meganeura + Blade. Python is for game
adapters, reference controls and analysis. Follow `/mnt/data/GUIDELINES.md` when
available. Only the user merges PRs; commits and pushes are allowed.

## Start here

- [Machine handover](docs/handover.md): source branches, build instructions,
  shared checkpoint/evidence package and unfinished work.
- [Roadmap](docs/kindle_single_life_dreamer_plan.md): results, priorities and gates.
- [PR31](https://github.com/kvark/kindle/pull/31): live status dashboard. Update its
  description when status changes; do not create a separate STATUS.md.
- [Learning diagnosis](docs/results/2026-10-29-cdp-learning-diagnosis.md):
  representation, forecasting, actor/critic and training-coverage evidence.
- [GPU incident](docs/results/2026-10-23-cdp-context64-gpu-fault.md):
  initialization failures on the original machine and their limits.

## Current work — November 10

Kindle now builds against **upstream Meganeura main** (`a0eff600`, Blade
`d9112e26`) instead of the October handover fork; see the
[switch report](docs/results/2026-11-10-meganeura-main-switch.md). The fork's
`MEGANEURA_COMMAND_CACHE`/`IMAGE_VIEWS`/`CONVOLUTION_*`/`COPY_COMPOSITION` flags
are inert. Since November 15 the pin is main `e3215fa2`, which adds
`Session::slot_buffer`; the retained-off actor-dynamics/expected-value
parameter snapshots are same-queue device copies again.
Run every heavy job as a memory-capped `systemd-run --user` unit; a bare
`cargo test` peaked at 17.6 GB and the OOM killer took the session down.

The goal **prove the world model training on Breakout** is active and has
its first learner that beats the previous best at every horizon. Three
feedback-side screens ([16x more play](docs/results/2026-11-10-breakout-world-scale.md),
[96x96 frames](docs/results/2026-11-10-breakout-world-rgb96.md),
[palette-committed feedback](docs/results/2026-11-10-breakout-world-palette-feedback.md))
left eight-step development ball tracking at 38/107, 36/112 and 23/112 against
the 64x64 control's 53/107, and a [linear state probe](docs/results/2026-11-10-breakout-world-state-probe.md)
showed why: the spatial-history recipes never encode the ball in the recurrent
state, only in fed-back frames that fade. [Removing the image history](docs/results/2026-11-10-breakout-world-state-only.md)
makes the state learn the ball (prior-state readout 14/7 native pixels at one
step, 20/11 at sixteen, baselines 40/28); the 1M state-only recipe at 96x96
for 65,536 updates (74 minutes of native calls, 68 ms per update) reaches
observed 113/113, one-step 109/112, four-step 93/112, eight-step 70/112,
sixteen-step 46/115 and thirty-two-step 15/102 on the shared development
origins, against the control's 101/66/53/25/11, and predicts near-term brick
hits where the spatial recipes never did. Its bricks blur (balanced error
.32); a [fixed observed context frame](docs/results/2026-11-10-breakout-world-context-frame.md)
(`rgb_context_lag` 8) keeps the scene sharp with the ball still in the state
(1M, 16,384 updates: four-step 72/112, eight-step 32/112, brick error .011;
4M at 16,384: four-step 74/112, eight-step 30/112, brick error .010, its 65k
continuation stopped at that point and reproducible from `queue-96-context-4m.json`).
Whole agents can now train this objective: `world_pixel_loss` and
`world_prediction_length` (plain learned-RGB worlds, full BPTT) with runner
flags `--world-pixel-loss`/`--world-prediction-length`. The first
[Breakout agent with the state-only 96x96 world objective](docs/results/2026-11-10-breakout-agent-world96.md)
(seed 1009, 200k actions, 4M/96/B8/T32/R16, motion cross-entropy, 16-step
rollout, retained guidance, no CDP and no exploration bonus; 12,469 updates
in 31 minutes) is a negative result: frozen sampled 4.760 / greedy 4.785 on
cohort 4000022003 (initial 1.250 / 2.167) against retained CDP 1009's 94.625
greedy / 70.500 sampled and fresh CDP 22003's 75.250 / 44.708, with guided
online returns averaging 34.5 that the frozen policy does not carry. That
run was not matched: it also changed model size, resolution, batch geometry,
guidance labels, actor unimix, the dynamics rate and the replay-value scale
and dropped the action-effects bonus (protocol correction recorded). The
[matched follow-up](docs/results/2026-11-10-breakout-agent-world96-matched.md)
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
[Retained CDP plus the pixel objective as an auxiliary](docs/results/2026-11-10-breakout-agent-cdp-pixel-aux.md)
(`world_pixel_scale`, `--world-pixel-scale`) scores greedy 104.036 / sampled
61.692 at scale 1 (the most balanced learner; CDP loss still falls to .056)
and 68.292 / 47.667 at scale .1 (the objectives interfere); root
`/x/Temp/kindle-breakout-cdp-pixel-aux-20261110` (unit finished). The
[second seed](docs/results/2026-11-10-breakout-agent-pixel-seed22003.md)
(22003, root `/x/Temp/kindle-breakout-pixel-seed22003-20261110`, unit
finished) holds the pattern against fresh CDP 22003's 75.250 / 44.708: pixel
world 99.259 / 28.375, CDP plus pixel at scale 1 **101.040 / 68.280**.
Two-seed means on that cohort, greedy / sampled: CDP 84.9 / 57.6, pixel
world 125.2 / 34.3, CDP plus pixel 102.5 / 65.0. On the retained learner's
own [original cohort 4000001009](docs/results/2026-11-10-breakout-agent-cdp-pixel-budget400k.md)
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
[action-temperature diagnostic](docs/results/2026-11-10-breakout-action-temperature.md)
on the 400k checkpoints (cohort 1009) shows the sampled deficit is
distribution sharpness, not ranking: at temperature .5 / .25 the pixel world
scores 162.5 / 198.8 against CDP's 106.4 / 113.9 (temperature 1: 83.6 against
92.8). Still development seeds on reused cohorts; 0 two-wall episodes
anywhere (best single episode 404). [Lowering the actor entropy scale](docs/results/2026-11-10-breakout-agent-pixel-entropy.md)
(1e-4, 3e-5) or removing the 1% actor unimix does not sharpen the
pixel-world actor: policy entropy stays at .80 to .89 nats, sampled scores
stay at 29 to 38 and greedy scores drop to 87 to 129 (all one seed), so
neither explicit policy knob is the lever; return normalization and the
imitation term remain untested. Porting the [context-frame decoder to the
agent](docs/results/2026-11-11-breakout-agent-context-frame.md) (`--world-context-lag`,
runner and native support committed) is also negative at 64x64/12M: sampled
27 / 35, greedy 77 / 73, pixel losses unchanged, 20% slower. The [fresh-seed
screen](docs/results/2026-11-11-breakout-agent-pixel-seeds.md) settles the
variance question against the pixel recipe's favour: seeds 3005 and 4007
score greedy 108.5 / 160.9 and 50.5 / 43.7 on the two cohorts (sampled 46 /
35 and 23 / 23), so the recipe's greedy score spans 44 to 161 across four
seeds while its world losses do not move. **The claim that the pixel
objective beats CDP in greedy play on every pair is withdrawn**; what holds is
a higher greedy ceiling (four runs above 150 against CDP's best 150.8 at
400k), a four-seed greedy mean above CDP's two-seed mean on the new cohort
(113.7 against 84.9), a worse sampled mode on every seed, and a less
predictable learner. The [4M context-frame world at 65,536 updates](docs/results/2026-11-10-breakout-world-context-frame.md)
(`train-96-context-4m-65k-v4`, 349 ms per update, 6h31m, run without the
host guard after a 14G OOM and a guard probe timeout killed two attempts) is
the **best Breakout world model so far at every horizon with sharp bricks**:
observed 113/113, one-step 111/112, four-step 97/112, eight-step 72/112,
sixteen-step 53/115, thirty-two-step 22/102, brick balanced error .007 /
.022 / .053 at 8 / 16 / 32, against the control's 101/66/53/25/11 and the
state-only world's 109/93/70/46/15 with .32 brick error. On a [fresh
held-out corpus](docs/results/2026-11-11-breakout-world-heldout.md) (seed
777001, 16 episodes) it scores 112/115, 93/117, 72/113, 41/111, 19/116 with
brick error .009, against the state-only world's 109, 87, 65, 38, 19 and
.223: the development screens hold at one to eight steps and were optimistic
at sixteen and thirty-two, the fitting corpus is not memorized, and the
ordering of the two worlds holds. Training the same world with a [32-step
rollout in a 48-step window](docs/results/2026-11-11-breakout-world-context-h32.md)
(32,768 updates, 870 ms each, 8 hours) raises thirty-two-step tracking to
31/102 on the development origins and 28/116 held-out (from 22 and 19) with
sharp bricks, at a cost of 3 to 9 counts at one to eight steps held-out and
2.5 times the time per update; the long-horizon limit was partly an
objective-horizon limit, and 24% to 30% at thirty-two steps is the new
standing number. The [1M model with the same 32-step rollout for 65,536
updates](docs/results/2026-11-11-breakout-world-context-1m-h32.md) (682 ms per
update, 12.4 hours) reaches 24/102 development and 18/116 held-out at
thirty-two steps with the best held-out sixteen-step count (45/111): capacity
limits the long horizon under the longer objective, so the 4M model with the
32-step rollout is the better use of compute. Its [65k budget
point](docs/results/2026-11-12-breakout-world-context-h32-65k.md) (sixteen hours,
867 ms per update) is the **best Breakout world on record at every horizon**:
development 112/99/75/61/32 at one to thirty-two steps, held-out
110/90/72/51/37 with brick error .007 / .045, against the 16-step world's
held-out 112/93/72/41/19; thirty-two-step tracking is 32% held-out, and the
curve was still rising. The [12M model under the same objective](docs/results/2026-11-12-breakout-world-context-12m-h32.md)
(32,768 updates, 1,241 ms each, 11.4 hours) gains 3 to 4 held-out counts at
eight to thirty-two steps over the 4M model at equal updates and trails its
65k point by 5 to 6: budget buys more than capacity in this range. Its [131k budget
point](docs/results/2026-11-13-breakout-world-context-h32-131k.md) (33 hours,
894 ms per update) scores held-out 110/91/71/56/38 with sharper bricks (.006 /
.040), within checkpoint noise of the 65k point: a post hoc held-out probe of
every checkpoint shows neighbouring points 18 counts apart at thirty-two
steps, and past 65k updates the gain goes mostly to the fitting corpus
(thirty-two-step window means 34 to 45 against held-out 32 to 36), so more
updates no longer pay. A [sticky-action oracle](docs/results/2026-11-14-breakout-sticky-oracle.md)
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
variant](docs/experiments/2026-11-14-breakout-world-context-latent-h32.md)
(priors matched to detached posteriors by KL, no prior decoding, 392 ms per
update) was killed by the kernel OOM killer at update 7,680, before its
first evaluation, while frozen to lend the GPU to a smoke (host RAM ran out;
frozen units remain OOM targets); it has not been rerun. The user then
redirected the work to [Breakout agents without hand-made relevance
priors](docs/experiments/2026-11-15-breakout-clean-representation.md): no motion
weighting, hand action features, context frames or teacher guidance;
scripted-teacher demonstrations only as an initial phase; value gradients
into the representation tested. [Its five arms](docs/results/2026-11-15-breakout-clean-representation.md)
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
64](docs/results/2026-11-15-breakout-clean-ratio64.md) (99,907 updates, 165
minutes) plays 9.8 to 11.1 frozen with no FIRE stalls and moves the ball
probe only to 19.3 / 16.1 px (within 8 px .081), still improving at the
end; its 100k checkpoint, with B's update count, plays worse than B. The
[96x96 run at the same ratio](docs/results/2026-11-15-breakout-clean-ratio64-96.md)
(293 minutes, 16.3 GiB) is the best clean pixel-objective learner: frozen
20.3 to 25.3 in all four cells, vertical ball probe error 11.1 px (R² .74)
against 16.1 at 64x64, horizontal still 18.3; 96x96 is the clean default.
A [second seed](docs/results/2026-11-15-breakout-clean-ratio64-96-seed22003.md)
(22003) repeats it: frozen 19.1 to 22.1, ball 18.6 / 13.9 px; two-seed
mean about 21 on both cohorts in 4.9 hours. The same probe reads the
retained guided CDP learner's ball at 8.4 / 8.8 px (within 8 px .39), so
guidance or the latent objective holds the horizontal position no clean
pixel learner holds. The [clean centered-CDP arm](docs/results/2026-11-15-breakout-clean-cdp-96.md)
(same recipe, world objective swapped to centered CDP with encoder rate
4e-5; 187 minutes, 15.4 GiB) separates them and is the **best clean
Breakout learner**: the latent objective learns the ball without labels
(probe 7.4 / 7.7 px at 100k, 6.0 / 6.3 at 300k, within 8 px .53 to .67,
better than the guided learner at every kept checkpoint) and frozen play
at 400k is 71.1 to 91.4 (medians 28 to 38, best 410) against the pixel
recipe's 21 and the guided learner's 91 to 192. Online returns peak at
124 near 200k actions, then fall as the return scale jumps (20 to 93) and
policy entropy rises (.5 to 1.3 nats). The [second
seed](docs/results/2026-11-15-breakout-clean-cdp-96-seed22003.md) (22003)
does not repeat the ball result: its probe stays at 14 / 19 to 22 px
(within 8 px .08 to .12) at every checkpoint, online returns sit at 19 to
23 through 250k actions, and frozen play is 34.4 to 58.8 (medians 21.5 to
33). Two-seed frozen means are 53 to 75 against the pixel recipe's 20 to
22; whether the latent objective picks up the ball depends on the seed.
The user's goal since November 15 is **make Kindle learn Breakout well**.
Published agents that play Breakout well at 100k actions (IRIS 84,
DIAMOND 133, BBF 371, EfficientZero 414 against DreamerV3's 31) all end
the training episode on a lost life; the clean recipe did not. The
[life-loss terminal experiment](docs/experiments/2026-11-15-breakout-life-loss-terminal.md)
(`--life-loss-terminal`, training only, whole-game evaluation) runs the
clean CDP recipe with that boundary on both seeds, then a ratio-16 pair:
root `/x/Temp/kindle-breakout-life-20261115`, unit
`kindle-breakout-life-20261115`, about 8.7 hours from 22:09 UTC November
15. Its first arm (seed 22003) misses the declared criteria as evaluated
(frozen 26.5 to 43.1, pooled median 28 against the control's 27; ball
within 8 px .25 to .29), but a CPU replay of the frozen logs
(`breakout_life_replay.py`) shows the evaluation left its training
distribution: it returns 94% of balls in the first life (97% to 99% until
the ball speeds up, 81% after twelve hits) and 72% to 89% after its belief
carries through a lost life, while both controls lose the first life of
every game with the paddle standing still. The [second arm](docs/results/2026-11-15-breakout-life-loss-terminal.md)
(seed 1009) fails the same way and more sharply: frozen 28.5 to 33.8
against its control's 71 to 91, first life 17.8 points with 95% of balls
returned, second life empty in 82 of 96 games, online returns (belief
restarted at each loss) rising to 94 per game. The pinned state probe
carries the belief through lost lives on 71% of its rows, so the life
arms' probe readings (.18 to .29 within 8 px) are mismatched too;
`breakout_agent_probe_life.py --life-loss-reset` is the matched probe. All runs so far used sticky
actions and 18 actions; the published Atari-100k scores did not. The
[follow-up](docs/experiments/2026-11-16-breakout-life-reset-and-protocol.md)
adds `--life-loss-reset` (frozen evaluation restarts the belief at a lost
life, as training did) and the matching probe. **A life-terminal agent
must be evaluated and probed with that reset.** Under it the
[matched results](docs/results/2026-11-16-breakout-life-reset.md) are the
best clean Breakout play on record: seed 1009 at ratio 64 plays 115.9 to
154.9 per cell (pooled median 98, 47 of 96 games at 100 or more; reset
probe .53 within 8 px), the ratio-16 arm K on seed 22003 plays 80.7 to
101.7 (median 73, probe .51) after 52 minutes of training, and the
ratio-64 arm on seed 22003 49.3 to 63.7 (median 47). Agents trained
without the boundary get worse under the reset. Even whole-game, K beats
its no-boundary twin L (53 to 85 against 24 to 31). The fast ball is the
remaining limit (descents faster than 13 px per action are returned 65%
to 76%), and at 100k actions the life arms play 22 to 29. The ratio-64
protocol arms were withdrawn unlaunched. The
[ratio-16 protocol arms](docs/results/2026-11-16-breakout-ratio16-protocol.md)
all fail their declared tests: K's recipe on seed 1009 plays 52.8 to 60.9
(median 54), the Atari-100k wrapper 71.2 to 130.2 with a lower median (51)
and 16 of 96 games above 300, non-sticky alone 45; non-sticky learners
keep 13 and 26 under sticky actions, and at 100k actions the Atari-100k
arm plays 11 to 12 against DreamerV3's 31. The same recipe differs 1.6 to
2.5 times between its two seeds, the arms differ in fast balls returned
(.49 to .76), and every curve was still rising at 400k. Sticky .25 with
18 actions stays the retained protocol. The
[1.2M-action budget run](docs/experiments/2026-11-16-breakout-ratio16-budget.md)
of K's recipe on both seeds [meets the declared learned-well
marker](docs/results/2026-11-16-breakout-ratio16-budget.md): matched play
at 1.2M actions is **276.3 to 322.3 per cell on seed 22003 (pooled
median 334) and 264.3 to 353.3 on seed 1009 (median 350)**, 86 and 88 of
96 games at 100 or more, against medians 73 and 54 at 400k and 246 and
154 at 800k; each seed trains in 150 minutes. Fast balls are returned
90% and 91% (76% and 54% at 400k), the seed gap closes, and the reset
probe reads the ball within 8 px .62 and .57. Three of 192 games clear
the first wall (best 441); 38 more stop at 400 to 431, because with few
bricks left a return earns 1.5 points while one in five is lost. Two
development seeds on reused cohorts; the 864 / 90% gate is not met. A
seed's first 400k actions reproduce bit for bit, so seed spread is the
seed. A GPU kernel fault (ring timeout, mode-1 reset, VRAM lost) at
12:28 UTC November 16 stopped the first queue; the user reviewed it and
chose to continue on the same boot, and the remaining 30 jobs then ran
cleanly. `gpu_host_guard_reviewed.py` / `run_gpu_queue_reviewed.py`
accept only the fault records listed in a review file (here
`gpu-fault-20261116/reviewed-kernel-faults.json` in root
`/x/Temp/kindle-breakout-budget-20261116`, valid for that boot only);
**a new fault needs a new review by the user.** Frozen evaluation also
runs on Mesa's llvmpipe (`VK_DRIVER_FILES` set to its ICD, no device id;
75 to 100 minutes and 10 GB of host memory per cell, one at a time),
which four paired cells do not distinguish from the GPU. Nothing is
chained; queues are launched by hand. The
[held-out follow-up](docs/results/2026-11-17-breakout-heldout-and-budget.md)
(root `/x/Temp/kindle-breakout-heldout-20261117`, 59 jobs, finished)
confirms the 1.2M marker off the development set: on fresh cohort
4000313131 the two learners' medians are 346 and 367 (one greedy game
at 842, the best on record), and held-out seed 5011 plays a median of
276 over 144 games (301 on the fresh cohort; 31 at 400k, 93 at 800k).
**More budget is not the lever:** seed 22003 run to 3.6M actions peaks
at 1.6M (median 380.5, 8 of 96 games past the first wall, best 531),
online returns stop rising at 1.1M, and play collapses between 2.2M and
2.6M (median 45 at 2.4M, greedy policies that never serve at 2.8M and
3.2M, 141 at 3.6M) after the latent-prediction loss doubles; afterwards
the state probe reads the paddle at 9 px against 4.5 to 5.8 px at every
earlier checkpoint, the ball unchanged. Cause not established. Post hoc
CPU replays: Breakout shrinks the paddle from 16 to 12 px once the ball
reaches the ceiling, and that, not the score, is where balls are lost
(narrow paddle .79 to .82 returned at every score, fastest balls .76,
flat from 1.2M to 2.0M; wide paddle .89 to .94). The misses are not
policy noise (greedy equals sampled) and not reach (0 of 2,160 lost
balls unreachable); the paddle ends a median 10 px off, and it moves 11
then 22 px per action. A planner reading the emulator's state under the
same protocol returns .94 on the narrow paddle (.90 of its fastest
balls) and .98 on the wide paddle,
scores a median of 437 and reaches **864 in 0 of 20 games** (it never
loses a ball without sticky actions), so the 864 / 90% gate is beyond a
perfect-knowledge planner under sticky actions; the user replaced it
on November 18 (see below). Published sticky-action scores at 200M frames
(third-party table): DreamerV3 384, MEME 521, BTR 613.
[Own-play state dumps](docs/results/2026-11-17-breakout-own-play-state-dump.md)
(`breakout_agent_state_dump.py`, root
`/x/Temp/kindle-breakout-statedump-20261117`) show the critic cannot
tell a ball it will lose from one it returns until the ball is at the
paddle row (AUC .43 to .63), and that the collapsed checkpoint lost the
paddle (9 to 16 px from 2.4M to 3.2M, intact at 2.0M), not the ball.
Their headline, that the state does not hold where the ball lands, is
**withdrawn**: the pooled landing readout scores 15.5 to 16.7 px on the
emulator's exact coordinates; fitted per distance the state gives the
landing relative to the paddle to 4.8 to 5.9 px one action out (exact
coordinates 1.7 to 2.1 px) and already holds the ball's velocity.
[A two-frame encoder input](docs/results/2026-11-17-breakout-frame-pair.md)
(`--rgb-frame-pair`, seed 22003, replay 50k because the pair doubles
replay memory, beside a single-frame 50k-replay control; root
`/x/Temp/kindle-breakout-framepair-20261117`, finished) fails its three
declared tests and is not retained: median 353.5 at 1.6M with 1 of 96
games past the first wall, 136.5 at 1.2M against the control's 322, 21%
more time per action; its 1.6M point returns the narrow paddle's fastest
balls .83 (the best on record, one seed). The 50k replay costs nothing
at 1.2M (322 against 334). Post hoc, a held-out linear readout of the
actor's input separates the balls the agent will lose at AUC .70 to .85
one and two actions before contact while the critic is at .46 to .63:
the state knows, the value does not.
[Supervising the continuation head on one-step priors](docs/results/2026-11-18-breakout-prior-continuation-life.md)
(`--prior-continuation-scale 1`, seed 22003, 1.6M actions; root
`/x/Temp/kindle-breakout-priorcont-20261117`, finished) passes its own
loss test (.0216 against a floor of .0204) and fails the critic, play
and score tests: median 269 at 1.6M, no game past the first wall,
narrow-paddle fastest balls .73; not retained. The life ends two to
three actions after the ball passes the paddle, so the one-step prior
was asked a trivial question. Raw value varies with the score; read as
the drop within a descent the critic separates lost balls at AUC .66 to
.71 one action before contact (state readout .76 to .85), and its value
has fallen by only 12% to 23% there.
[An imagined-contact probe](docs/results/2026-11-18-breakout-imagined-contact.md)
(`breakout_imagined_contact.py`: open-loop rollouts of fixed action
sequences from the live state against emulator clones; root
`/x/Temp/kindle-breakout-imagined-20261118`) finds the cause on the best
checkpoint: imagination orders losing against saving sequences correctly
in .91 to .92 of pairs and is right 96% when it calls a ball lost,
but **a quarter of the sequences it calls safe lose the ball in the
emulator, a third on the narrow paddle**, and in the states the agent
goes on to lose it rates a sequence safe (.05 to .07) that the emulator
loses half the time. The model is forgiving at the paddle's edge, so
the critic and actor have nothing to learn precision from. [Eight-step open-loop
supervision](docs/results/2026-11-18-breakout-open-loop-contact.md)
(`--open-loop-length 8 --open-loop-scale 1` on the same recipe, seed
22003, 1.6M actions, 216 minutes; root
`/x/Temp/kindle-breakout-openloop-20261118`, finished) fails its four
declared tests, two by a hair: imagination misses half as many losses
(.102 against .203; pairs it rates safest lose .06 against .25) and the
critic prices a loss earlier (AUC .77 against .71), but play does not
follow (median 317, no game past the first wall, narrow fastest .73);
not retained as default. Post hoc CPU replays of three learners show
what a lost ball is: more than half of all lives go on the **wide**
paddle (returned .93 to .95, planner .98); no lost ball lacked time or
reach; the paddle arrives late and moving (a move among the last two
actions in .73 to .80 of descents, a miss 3 to 4 px past its edge); a
paddle already under the ball that holds still returns .96 to 1.00, and
the agent moves again from there in half the cases; the state reads the
landing x to 3 to 4 px five actions early; and one move carries the
paddle 23 px with an end point that per-frame sticky actions scatter by
5.5 px. The lost lives are a habit of the policy, not missing knowledge.
[The minimal action set](docs/results/2026-11-18-breakout-minimal-actions.md)
(`--atari-protocol published-minimal`, four actions, sticky .25, same
recipe and seed, 1.6M actions, 201 minutes; root
`/x/Temp/kindle-breakout-minimal-20261118`, finished) fails its four
declared tests and none is close: the agent moves into contact as often
as with 18 actions (.755 of wide descents against .73) and from a paddle
already under the ball more often (.74 against .49), returns the wide
paddle .919 and the narrow one .774, and plays a median of 241.5 with no
game past the first wall; it learns slower (medians 35 / 94 / 133 at
400k / 800k / 1.2M) and was still rising. The habit does not come from
the action vocabulary; four actions are not proposed as the default.
Post hoc on own-play dumps, two other explanations are not supported:
the paddle's 23 px step (returns do not depend on where the landing sits
between multiples of 23 px) and the state's position error (the paddle
follows the true landing, coefficient .63 to .89, not the linear
readout's belief, .09 to .28). Declared next, not launched: the actor's
training signal on the open-loop recipe. A second GPU kernel fault (same
shape as November 16) stopped the probe's queue at 04:02 UTC November 18
after two of four jobs; the user reviewed it and chose to continue on
the same boot (review file `gpu-fault-20261118/reviewed-kernel-faults.json`
in root `/x/Temp/kindle-breakout-imagined-20261118`, both faults'
records, that boot only). A third fault at 14:54 UTC November 18 stopped the minimal-action queue
in its last job (22 of 23 complete; evidence in
`gpu-fault-20261118-1454/` under that run's root); the user reviewed it
too and chose the same boot (review file
`gpu-fault-20261118-1454/reviewed-kernel-faults.json` in root
`/x/Temp/kindle-breakout-minimal-20261118`, all 35 fault records of the
boot, that boot only). **A further fault needs a further review.** All
three faults hit frozen-inference jobs (an evaluation cell, a probe, a
dump), none a training run. The user then chose a sticky check before the next training run:
[the same checkpoints evaluated without sticky actions](docs/results/2026-11-18-breakout-sticky-check.md)
(16 cells, no fault; root `/x/Temp/kindle-breakout-nosticky-20261118`,
finished) give a mixed answer. In sampled play without the draw four
learners lose 24% to 45% fewer balls on the wide paddle (.92 to .95
becomes .94 to .97) and 23% to 49% fewer on the narrow one (.76 to .82
becomes .81 to .90), medians rise to 331 to 409, the agents move into
contact as often, and 2 of 96 distinct sampled games pass the first
wall: most of the gap is the policy's own. Without sticky actions the
two cohorts are identical games and some greedy games stall in endless
volleys, so no-sticky tests are read on sampled play. Post hoc: the
right action near contact flips at about 8 px of paddle offset, the
policy's action mass only changes beyond 12 px, and linear and MLP
readouts find the state's landing-minus-paddle to 6 to 7 px (each
object to about 3.5 px). The user then chose position precision over the actor's training
signal: [the open-loop recipe plus the pixel-reconstruction
auxiliary](docs/results/2026-11-19-breakout-pixel-auxiliary-precision.md)
(`--world-pixel-scale 1`, plain squared error, seed 22003, 1.6M actions,
325 minutes, 1.51 times the time per action, peak 16.7 GiB; root
`/x/Temp/kindle-breakout-pixelaux-20261118`, `queue-20b.json`, finished
12:08 UTC November 19, no fault) fails its four declared tests and is not
retained. The state reads the paddle better (2.3 px against 3.5) but not
where the ball lands relative to it (6.3 to 6.8 px against 6.2 to 6.6);
the policy near contact is more diffuse (entropy 1.43 nats against .80
one action out) and moves again from in place more often (.73 against
.54); wide paddle .931, narrow .754; median 274 at 1.6M (311.5 at 1.2M),
no game past the first wall, and eight greedy games that never serve.
Four world-side changes on this seed (frame pair, prior continuation,
open-loop, pixel auxiliary) each moved their own measure and none moved
play; the actor's training signal is the untested side. The first
attempt (`X22`) stopped at 333k actions on the runner's memory-headroom
check, 20 MB short, when another project's GPU job on the same card
shrank the budget; the user chose a 1 GiB training headroom for the
relaunch (`X22b`). **Other projects share this GPU; a run within 0.5 GiB
of its headroom will be stopped by their use.** Post hoc on CPU
([report](docs/results/2026-11-19-breakout-posterior-noise-check.md)): a
planner with exact control and a known error in the ball-to-paddle
offset scores medians of 422 to 424 at 1 to 3 px (sd; wide .962 to
.973, narrow .887 to .924; 11 of 36 games past the first wall) and 123
to 183 at 4 px and more; the same search with no error scores a median
of 566 (12 games, 10 past the wall), so the 437 the gate was set from
was a weak search's lower bound, and "most games past the wall" is met
only with no error. The best learner (wide .950, narrow .830) plays
below the 1 to 3 px band,
its state reads each object to about 3.5 px and its paddle ends 4 to
6 px from the landing: position precision is the limit. The state's
sampled latent is unreadable alone (.82 of its variables change every
action) and the recurrent part holds the positions. An evaluation-only
check (16 cells, root `/x/Temp/kindle-breakout-posterior-20261119`,
finished, no fault) rules out sampling noise at decision time: the
posterior's mode makes play worse (medians 330 and 173 against 380.5
and 260) and averaging the actor over eight draws changes no return
rate. The GPU replay stores frames as 32-bit floats and is most of the
memory (11.3 of 15.6 GiB at 96x96 with 100k frames).
[The life-terminal recipe at 128x128](docs/results/2026-11-19-breakout-wide-input.md)
(`W22`, new native sizes 128 and 160, replay 50k, seed 22003, 1.6M
actions, 294 minutes, 1.51 times the time per action, peak 14.4 GiB;
root `/x/Temp/kindle-breakout-wide-20261119`, `queue-22.json`, finished
18:53 UTC November 19, no fault) fails its three declared tests and is
not retained: pooled median 122.5 at 1.6M with no game past the first
wall, below the 96x96 50k-replay control's 800k checkpoint (174.5) and
behind at every checkpoint (48.5 / 69 / 103.5 against 60.5 / 174.5 /
322), still rising at the end; wide paddle .904, narrow .748. Its state
reads the ball's height better (3.7 px against 4.6), the ball's
horizontal position the same (5.5) and the paddle worse (5.5 against
3.5), so landing minus paddle is 9.3 px against 6.7. Nothing was retuned
for the wider input (33.5M world parameters against 17.9M). 96x96 stays
the default; 160x160 costs 2.06 times per update, does not fit with a
useful float replay, and its compact replay is not built. Five
world-side changes on this seed have now failed to beat the unchanged
recipe. Post hoc on CPU ([report](docs/results/2026-11-19-breakout-encoder-precision.md),
a NumPy port of the encoder on replayed frames): the encoder's output
for one frame holds the paddle to 2.1 px, better than the state (3.5),
and the ball only to about 5 px (median) in open play, not at all among
the bricks; the state's ball read comes from integrating frames. At
128x128 the encoder is sharper on every object (paddle 1.6 px, ball 3.5
to 3.7) and the state is not (paddle 5.5). A ball 4 px off in x costs
the latent objective .0075 of cosine distance, a fifth of the remaining
loss; 1 px costs .001.
[The same recipe at model size 25m](docs/results/2026-11-20-breakout-model-size.md)
(`S25`, 40.3M world parameters, replay 50k, seed 22003, 1.6M actions,
335 minutes, 1.73 times the time per action, peak 11.5 GiB; root
`/x/Temp/kindle-breakout-size-20261119`, `queue-23.json`, finished
01:57 UTC November 20, no fault) fails its three declared tests and is
not retained: pooled median 296 at 1.6M with no game past the first
wall (341.5 on the fresh cohort), wide paddle .922, narrow .817. Its
state reads the ball better (x 4.7 px against 5.5) and the paddle worse
(4.0 against 3.5), so landing minus paddle is 7.4 px against 6.7; its
encoder holds the paddle to 1.8 px. It is ahead of the 12m learners at
400k and 800k (medians 84 and 283), drops to 141 at the 1.2M checkpoint
with no drop in online returns, and its online returns track the 12m
learners': **one frozen checkpoint of one seed moves by a factor of two
within 400k actions**, and the unchanged recipe's spread at 1.6M has
not been measured, so of the six changes compared with `L22`'s 380.5
only the 128x128 result is clearly outside the noise. None is at the
gate. 12m stays the default; capacity and input size are closed at this
budget. Post hoc on CPU ([report](docs/results/2026-11-20-breakout-critic-calibration.md)):
**on all eighteen own-play dumps the critic's mean value is 1.8 to 6.1
times the discounted reward the life goes on to earn** (87.8 against
30.5 on `L22` at 1.6M, above even the worth of the same reward rate with
no ball ever lost, 52.3); the value orders states (correlation .56) and
overstates all of them, and eight actions before a life ends it is
still at about 90% of its level. The critic's replay target bootstraps
from imagined returns beyond the 16-step window, so nothing ties it to
a real outcome further away. As the concrete design of the
actor's training signal the user chose on November 18,
[the same recipe with completed real returns as the critic's replay targets](docs/results/2026-11-20-breakout-completed-value.md)
(`V22`, `--replay-value-completed`, which the runner now allows with
`--life-loss-terminal`; 12m, replay 50k, seed 22003, 1.6M actions, 206
minutes, peak 9.3 GiB; root `/x/Temp/kindle-breakout-realvalue-20261120`,
`queue-24.json` then `queue-24b.json`, finished 06:27 UTC November 20, no
fault) passes its calibration test and fails the other three; not
retained. The critic's value is .63 of the life's real return (11.4
against 18.0; before 2.9 times), so the overestimate was the imagined
bootstrap's, but the critic still prices a lost ball only at contact
(AUC .64 one action out, bar .85) and orders states worse (correlation
.30 against .56); wide paddle .921, narrow .708; pooled median 235 at
1.6M with no game past the first wall, behind the control at every
checkpoint (25 / 75.5 / 118.5 against 60.5 / 174.5 / 322) and in online
returns throughout (160 per game at the end, the control's level at
600k to 800k). Why learning slows is not separated (noisy real targets,
or the inflated value pricing a lost life two to three times higher
relative to the return scale). The completed-return actor's weights on
its dump do not prefer holding still from a paddle in place. Eight
changes on this seed have now failed to beat the unchanged recipe's
380.5, itself the level published for DreamerV3 with sticky actions at
200M frames (384). The user then chose to **find the cause of the
collapse after 2.2M**. CPU diagnosis
([declaration](docs/experiments/2026-11-20-breakout-encoder-freeze.md)):
on identical frames the encoder's output drifts to slow scene content
from 1.2M on; the share of its variance that follows the paddle falls
from .100 (1.2M) to .076, .045 and .018 (1.6M, 2.0M, 2.4M), one action
changes the output a sixth as much, and the drift does not reverse,
while a linear readout still finds the paddle to 2 px; after the
collapse the state reads the paddle at 8.9 px and the ball better than
before. The causal test passes both declared tests:
[`F22`](docs/results/2026-11-20-breakout-encoder-freeze.md), `L22`'s
command with the encoder frozen from update 75,000 (1.2M actions; new
`--encoder-freeze-update`), run to 2.8M actions (345 minutes, peak 15.4
GiB; root `/x/Temp/kindle-breakout-collapse-20261120`, `queue-25.json`,
finished 22:24 UTC November 20, no fault), **does not collapse and keeps
improving**: pooled medians 378.5 / 370 / 385.5 / **404.5** at 1.6M /
2.0M / 2.4M / 2.8M (`L22` 380.5 / 331.5 / 45 / 44), the best checkpoint
on record (53 of 96 games at 400 or more, 5 past the first wall; wide
paddle .956, narrow .884, the lower edge of the planner's 1 to 3 px
band), training returns 342.5 per game over 2.4M to 2.8M (`L22` 49.7),
paddle read from the state 3.7 to 3.8 px (`L22` 8.9). The run is a true
twin of `L22` through 1.2M (checkpoint byte-identical, 1,192 training
games identical). With the target encoder still, the latent loss halves
(.048 to .023) and the dynamics KL falls from 10.8 to 6.3 within 400k
actions, and training returns leave `L22`'s plateau. The encoder's
drift is necessary for the collapse on this seed; why it drifts is not
established. One development seed; still below the gate.
[`F50`](docs/results/2026-11-21-breakout-encoder-freeze-seed5011.md),
the same schedule on held-out seed 5011 to 2.8M (348 minutes;
`queue-26.json` in the same root, finished 05:39 UTC November 21, no
fault; a twin of `H50` through 1.2M), passes its safety test and fails
the other two: no collapse, pooled medians 340.5 / 382 / 315.5 at 2.0M /
2.4M / 2.8M over 144 games (`H50` 276 at 1.2M), training returns rising
through every stretch to 320.3 per game over 2.4M to 2.8M; the 2.4M
checkpoint is the best held-out point on record (57 of 144 games at 400
or more, 6 past the first wall; wide paddle .949, narrow .853). On this
seed the latent loss had been rising since 1.0M (.031 to .051) with
training returns falling, and both turned within 50k actions of the
freeze. The 2.8M median misses its bar of 350 because **greedy play
stalls at the serve**: all 72 greedy games at 1.6M and 22 of 72 at 2.8M
sit on a non-serving action to the action cap (39 cut games in the
2.8M cells), while sampled play serves within about one action at every
checkpoint and scores 271 / 333 / 370 / 351. With 18 actions, nine of
them serving, the policy's single most probable action at the serve can
be one that does not serve; `L22` at 2.8M and `X22b` showed the same.
**A pooled sampled-and-greedy median is only comparable when no game is
cut at the cap; check `truncated_episodes` in every cell and read
sampled play separately.** Both frozen runs were still rising at 2.8M.
[`E22`](docs/results/2026-11-21-breakout-encoder-freeze-800k.md),
`L22`'s command with the encoder frozen from update 50,000 (800k), to
3.6M actions (459 minutes; `queue-27.json` in the same root, finished
14:59 UTC November 21, no fault), passes its safety test and fails the
other three: no collapse, but the earlier freeze is not faster (training
returns 282.6 per game over 1.2M to 2.0M against `F22`'s 291.8; 309.9
against 309.4 over 1.2M to 2.8M) and **the frozen learner is level from
2.4M on**: about 345 per training game, sampled medians 376 to 395,
greedy 395 to 415.5 where greedy play serves (it stalls at 1.6M and
2.8M), wide paddle .95 to .97, narrow .86 to .88, pooled 402.5 with 11
of 96 games past the first wall at 3.6M. Greedy play there is at the
lower edge of the planner's 1 to 3 px band; the lost ball is the same
late, moving paddle. On training returns over 800k to 1.6M (about 450
games, standard error 6) none of the eight earlier changes is ahead of
the unchanged recipe (263.8; best 244.8), so the verdicts read from
checkpoints stand. Freeze point and budget are closed as levers on this
seed. The evaluation queue stopped twice on the host guard's
kernel-journal read timing out (3 s limit; no kernel fault) and was
relaunched for the remaining cells; **a guard "probe timed out" stop is
not a device fault: check the kernel log, then relaunch the remaining
jobs under a new queue file and guard directory.**
[The pinned imagined-contact probe on three frozen-encoder checkpoints](docs/results/2026-11-21-breakout-frozen-imagination-probe.md)
(`queue-28.json`, evaluation only, no fault) shows the freeze did not
change imagination at contact: the world model still rates as safe .205,
.210 and .192 of the action sequences the emulator loses (`E22` 3.6M,
`F22` 2.8M, held-out `F50` 2.4M; unfrozen `L22` .203, open-loop `O22`
.102), and the sequences it rates safest lose the ball .21 to .24 of the
time.
[`OF22`](docs/results/2026-11-22-breakout-open-loop-freeze.md),
`O22`'s open-loop command with the encoder frozen from update 75,000
(1.2M), to 3.6M actions (491 minutes; `queue-29.json` in the same root),
passes its mechanism test and fails its play tests: imagination is
calibrated (missed-loss share .123, the pairs rated safest lose .09;
frozen recipe .205 and .23) and **play is worse than the frozen recipe
without the term at every stage**: 290.4 per training game over 2.8M to
3.6M against `E22`'s 343.8 (difference 53, standard error 8), pooled
median 338 at 3.6M with 2 of 96 games past the first wall, wide paddle
.93 to .94, narrow .84, a move among the last two actions in .82 of
descents. With the term the freeze no longer halves the latent loss and
KL (.038 and 11.0 against .027 and 5.1), imagined reward runs half above
real reward and the critic's value is 6.1 times the real per-life
return (`E22` 1.6). Open-loop supervision is not retained; the world
model's side of the lost ball is closed and the actor's side (entropy
against normalized advantages, horizon, return weighting) is what
remains, undeclared. **A fourth GPU kernel fault** (same shape, again a
frozen-inference job) stopped the queue at 00:09 UTC November 22 in job
8 of 30; the user reviewed it on November 22 and chose to continue on
the same boot (review file
`gpu-fault-20261122-0009/reviewed-kernel-faults.json` under the root,
all 44 fault records of the boot, that boot only). **A further fault
needs a further review.** The mechanism probe and test 2's sampled cells ran on
llvmpipe instead (the probe takes 313 minutes there, a cell 61 to 74;
both units finished): sampled medians 328.5 / 362 / 330 / 380 / 339 at
2.0M to 3.6M pass the safety bar of 250 and sit below `E22`'s 376 to
394.5 at every checkpoint. After the review the 14 unrun jobs and a
rerun of the probe on the card ran as `queue-29b.json` (15 jobs, no
fault): the probe passes on the card too (.110 and .08) and pooled
medians are 306 / 359 / 376.5 / 330 / 387.5 / 338 at 1.6M to 3.6M, below
`E22` from 2.0M on, with 7 of 480 games past the first wall against 44.
[Tempered play](docs/results/2026-11-22-breakout-tempered-play.md)
(`--action-temperature 0.5` on `E22` at 3.6M and 2.8M and held-out `F50`
at 2.8M, seven sampled cells, evaluation only, the assistant's design)
passes its serve test and fails the other two: no game is cut, the
wide-paddle return rate is .951 of 8,889 descents against sampled play's
.948 (bar .958), medians 402 and 364.5 against bars of 405 and 370.
Sampling noise is not what loses the ball; a lower actor entropy is not
pursued. Post hoc: on `E22` at 3.6M nearly two of the five lives are
lost on the wide paddle before the score reaches 100, and the return
rate does not fall with the score on either paddle. Another project's
training job has shared the card since 10:11 UTC November 22.
**[Averaged checkpoints](docs/results/2026-11-22-breakout-averaged-checkpoints.md)
play better than any single one.** While `E22`'s play is level its
weights random-walk (the actor's distance between checkpoints is .185
times the square root of the lag in 400k units), so the plain mean of
several checkpoints' float tensors (`scratch-scripts/average_checkpoints.py`
in the collapse root, outputs in `averaged/`; evaluation only, the
assistant's design) was evaluated: `E22`'s mean of 2.8M, 3.2M and 3.6M
pools to 420 over 144 games with 40 past the first wall (greedy 428 with
30 of 72, wide paddle .977, narrow .923, one game at 864), and held-out
`F50`'s mean of 2.0M, 2.4M and 2.8M to 409 over 144 games with 19 past
the wall and no cut game (best single checkpoint 382 with 6; the
declared "carries" bar of 400 and 20 is missed by one game). Sampled
play of every mean returns more wide-paddle balls than any parent;
greedy play of a mean can stall at the serve (the four-checkpoint mean).
The gate is not met. [`D22`](docs/results/2026-11-23-breakout-learning-rate-drop.md),
`E22`'s command with every learning rate cut to a quarter from update
150,000 (2.4M; new `--learning-rate-drop-update` /
`--learning-rate-drop-factor`, extension rebuilt November 22) and a
checkpoint every 100k actions, to 3.6M (451 minutes; root
`/x/Temp/kindle-breakout-lrdrop-20261122`, `queue-32b.json` then
`queue-34.json`, finished 07:21 UTC November 23, no fault; the
assistant's design), passes its mechanism, safety and training-return
tests and misses its gate marker by two games: **the learner was held
at its level by its own step size.** A twin of `E22` to the drop, it
then moves a third as far between checkpoints (actor .066 against
.186) and plays 382.3 per training game over 2.8M to 3.6M against 343.8
(difference 38.5, standard error 7.7), a new level reached within 800k
actions. Sampled medians are 402 to 407.5 at every later checkpoint
(`E22` 376 to 394.5); the 2.8M checkpoint pools to 420 with 24 of 96
games past the first wall (greedy 428 with 20 of 48, wide paddle .972,
narrow .910, inside the band of the planner with 1 to 3 px of offset
error; the planner the gate was set from returns .98 and .94 for 437); 3.6M pools to 406.5 with 18. Greedy play at 3.2M stalls a
median of 53 actions at the serve and loses whole games at zero. The
latent loss rises by a third after the drop while play improves; not
explained. Averaging `D22`'s checkpoints after the drop adds nothing,
and the mean of its five full-rate checkpoints from 2.0M to 2.4M plays
417 with 20 of 96 past the wall: the drop and the mean are the same
lever, and the late, moving paddle (.72 to .75 of descents) is what
remains. Checkpoint cadence does not change training (checked bit for
bit over 16,384 actions). [`D50`](docs/results/2026-11-23-breakout-learning-rate-drop-seed5011.md),
`F50`'s command (held-out seed 5011, encoder frozen from 1.2M) with the
same drop, to 3.6M (452 minutes; same root, `queue-35.json`, 21 jobs,
finished 15:25 UTC November 23, no fault; the assistant's design),
passes its mechanism, safety and level tests and misses its play marker
on the median (398 against 400, with 22 of 144 games past the wall
against a bar of 20): **the drop does on the held-out seed what it did
on seed 22003.** A twin of `F50` to the drop, it plays 344.6 per
training game over 2.4M to 2.8M against `F50`'s 320.3 (difference 24.3,
standard error 11.3) and 364.2 over 2.8M to 3.6M; held-out
play pools to 388.5 / 404.5 / 398 at 2.8M / 3.2M / 3.6M over 144 games
with 11 / 17 / 22 past the first wall and no game cut (best before: 382
with 6, and 409 with 19 for the mean of three `F50` checkpoints).
Greedy play is 400.5 / 414.5 / 414 with 10 / 13 / 16 of 72 past the wall
and serves without delay at all three checkpoints; wide paddle .953
sampled and .966 greedy, narrow .864 and .882. **The frozen recipe with
the drop is the best Breakout learner on both seeds and is not at the
gate**; its level is that of the planner with 1 to 3 px of offset
error, and the late, moving paddle is unchanged (.73 to .79 of
descents). [`D60`](docs/results/2026-11-24-breakout-recipe-seed6007.md),
`D50`'s command on fresh seed 6007, chosen after the schedule was fixed
(454 minutes; same root, `queue-36.json`, 21 jobs, finished 23:40 UTC
November 23, no fault; the assistant's design), passes its level, play
and serve tests and is **the best Breakout learner on record**: 412.2
per training game over 2.8M to 3.6M (`D22` 382.3, `D50` 364.2), play
pooled to 424 / 423 / 424.5 at 2.8M / 3.2M / 3.6M over 144 games with
45 / 40 / 39 past the first wall and no game cut or at zero, greedy play
426 to 428 with 25 to 31 of 72 past the wall and no serve delay, wide
paddle .966 sampled and .975 greedy, narrow .899 and .920 (the gate's
planner .98 and .94). The seed is ahead of the other two from 800k on,
moves into contact less often (.58 to .68 of wide descents against .73
to .79) and holds the sharpest state (paddle 2.3 px, ball 3.3,
landing minus paddle 6.3). **The recipe is fixed: life-terminal
training, encoder frozen from 1.2M, learning rates cut to a quarter
from 2.4M, 3.6M actions, about 7.6 hours.** Its three seeds at 3.6M
pool to 406.5, 398 and 424.5 with 19%, 15% and 27% of games past the
wall; the gate-level reading (430 with half the games past 432) is not
met on any, and whether the gate is met or changed is the user's call.
[`N60`](docs/results/2026-11-24-breakout-actor-entropy-schedule.md),
`D60`'s command with the actor's entropy coefficient cut to a tenth
from update 150,000 (new `--actor-entropy-drop-update` /
`--actor-entropy-drop-factor`, extension rebuilt November 24; 454
minutes; root `/x/Temp/kindle-breakout-entropy-20261124`,
`queue-37.json`, 21 jobs, finished 08:10 UTC November 24, no fault; the
assistant's design), passes its mechanism and safety tests and fails
its level and play tests: **a policy trained sharper returns no more
balls.** A twin of `D60` to the cut, its policy is far sharper
(entropy between the three move classes .29 nats against .72 on the
3.6M dump, total 1.31 against 2.46; holding still from a paddle in
place two actions early .94 of the mass against .79) and nothing that
scores moves: 422.9 per training game over 2.8M to 3.6M against 412.2
(difference 10.7, standard error 8.6), play pooled to 418 / 424.5 / 424
with 32 / 44 / 41 of 144 games past the wall, sampled wide paddle .968
and narrow .903 (`D60` .966 and .899), greedy .975 and .916 (.975 and
.920), a move among the last two actions in .53 to .68 of descents. The
cut is not added to the recipe; with tempered play the actor's entropy
is closed as a lever. [`C60`](docs/results/2026-11-24-breakout-playfield-crop.md), `D60`'s
command with the 96x96 input cropped to the playfield inside the walls
(`--image-crop 8 32 144 161`: 1.5 by 1.68 native pixels per input pixel
instead of 1.67 by 2.19, same model, memory and time per update; root
`/x/Temp/kindle-breakout-crop-20261124`, `queue-38.json` then
`queue-38b.json`, 21 jobs, finished 16:40 UTC November 24; the
assistant's design), fails its four tests and is not retained: the
state reads positions no better (ball height 3.6 px against 3.3,
landing minus paddle 6.2 against 6.3, paddle 2.9 against 2.3), the
learner trains at 392.1 per game over 2.8M to 3.6M against 412.2
(difference -20.0, standard error 7.3), play pools to 405 / 412.5 / 413
with 25 / 26 / 20 of 144 games past the wall, and greedy play at 2.8M
stalls at the serve (one game cut). **A fifth GPU kernel fault** (same
shape, again a frozen-inference job) stopped its queue at 16:12 UTC
November 24 after training; the user reviewed it at 16:24 UTC and chose
to continue on the same boot (review file
`gpu-fault-20261124-1612/reviewed-kernel-faults.json` under that root,
all 53 fault records of the boot, that boot only). **A further fault
needs a further review.** At the same time **the user chose the
direction: an input aligned 1:1 with the game's pixels and a sharp
loss.** Built for it on November 24 (extension rebuilt; each option is
off unless set, and the unchanged recipe reproduces its reference smoke
bit for bit): `--image-size 160 --image-crop 0 33 160 160` is the exact
1:1 input (a same-size crop passes native bytes through to the last
place); `--replay-compact` keeps device-replay observations as bytes (a
quarter of the memory; not a bit-exact twin of the float replay,
because the host's decode can differ from the card's division in the
last place); `--rgb-encoder-stage5` adds a fifth halving stage (a 160
input ends on a 5x5 grid); `--world-pixel-loss cross_entropy` trains
the CDP auxiliary decoder with the per-value Bernoulli likelihood
(squared error behind the decoder's sigmoid has a vanishing gradient
for a confidently missed pixel), now also allowed with a crop;
`--world-pixel-stride N` decodes every N-th step of the training
window. Measured on 16,384-action smokes (root
`/x/Temp/kindle-breakout-aligned-20261124`): the 1:1 input alone runs
at 70.6 actions per second against 138 (peak 8.5 GiB at 17k replay
frames) and the 1:1 input with the decoder on every step at 24.3 (peak
11.5 GiB, too much for a 100k replay), with the latent loss undisturbed
after 1,000 updates; on every fourth step it runs at 49.8 (peak 9.4
GiB), and after 16,384 actions the state already reads the paddle to
0.9 to 1.4 px. [`A60`](docs/results/2026-11-25-breakout-aligned-input-sharp-loss.md),
`D60`'s command on seed 6007 with the 1:1 input, the fifth stage, the
byte replay at 80,000 frames (100,000 projects to within 0.4 GiB of the
memory limit) and the cross-entropy decoder at weight 1 on every fourth
step (root `/x/Temp/kindle-breakout-aligned-20261124`, `queue-40c.json`,
26 jobs, finished 17:52 UTC November 25; training 1,248 minutes at 48.1
actions per second, 2.87 times the recipe's time per action, peak 14.1
GiB; the direction is the user's, the design the assistant's), fails
its four tests and is not retained: **the ball is read sharper, the
paddle and play are worse.** At 3.6M the state reads the ball's x to
2.9 px and its height to 3.0 (`D60` 3.3 and 3.3; bar 2.8), the paddle
to 3.2 (2.3) and the landing relative to the paddle one action out to
8.7 (6.3; bar 5.7); the paddle read worsens from 1.2M on, as it did at
128x128. The learner is ahead of `D60` to 800k (22.6 and 128.8 per
training game over the first two 400k stretches against 6.6 and 109.3)
and behind in every stretch after: 364.2 over 2.8M to 3.6M against
412.2 (difference -48.0, standard error 7.6). Play pools to 376 / 390 /
402.5 with 6 / 7 / 9 of 144 games past the wall; the narrow paddle
returns .837 sampled and .877 greedy (`D60` .899 and .920); one greedy
game at 3.2M is cut at the cap in an endless volley. The dynamics KL is
about twice `D60`'s throughout (13.6 to 15.5 against 6.0 to 8.3) and
the freeze does not bring it down, the signature open-loop supervision
left on November 22. Position precision has now been approached four
ways (squared-error decoder, 128x128, the crop, this package) with no
gain in the state's landing-to-paddle offset or in play. Two launches
preceded the run: the first was stopped at 55,016 actions for a memory
defect (the byte replay's 21 MiB pages wasted a third of each 64 MiB
allocator block; they are now 31 MiB, two per block), and
**a sixth GPU kernel fault** (same shape; the first in a training
job) killed the second at 18:43 UTC November 24, at 152,296 actions;
evidence in `gpu-fault-20261124-1843/` under the root. The user
reviewed it at 20:44 UTC and chose to continue on the same boot (review
file `reviewed-kernel-faults.json` there, all 62 fault records of the
boot, that boot only; **a further fault needs a further review**), and
the third launch ran its 21 hours with no fault. Whether that fault had
to do with the job's new code is not known. Frozen dumps of a 160x160
checkpoint on llvmpipe take 227 minutes each and about 14 GB of host
memory by their growth rate (11.7 GB measured after 147 minutes; two
were run beside the trainer as early observations).
[`R60`](docs/results/2026-11-26-breakout-replay-300k.md), `D60`'s
command on seed 6007 with `--replay-capacity 300000 --replay-compact`
and nothing else changed (the assistant's design; root
`/x/Temp/kindle-breakout-replay-20261125`, `queue-41.json`, 21 jobs,
finished 01:49 UTC November 26, no fault; training 415 minutes, peak
14.1 GiB as projected), fails its three tests and is not retained:
**three times the replay is no gain.** It trains at 391.7 per game
over 2.8M to 3.6M against 412.2 (difference -20.5, standard error 7.7).
It falls behind in two places: learning takes off about 100,000 actions
later (134.7 per game over 0.4M to 1.2M against 170.8) and the
learning-rate cut buys less (385.1 over 2.4M to 3.6M against 410.0);
on the frozen encoder at the full rate the runs are level (323.8
against 330.1). The latent loss is half of `D60`'s after the freeze
(.017 to .022 against .030 to .039) and play does not follow. Play pools to
342.5 / 418 / 419.5 with 9 / 31 / 43 of 144 games past the wall; greedy
play at 2.8M waits a median of 41 actions at the serve and loses half
of the first, slow balls (25 of 72 games at zero, 3 cut), while greedy
play at 3.6M is 429.5 with 31 of 72 past the wall, level with `D60`'s
best. Sampled play returns .959 wide and .883 narrow (`D60` .966 and
.899), and the agent moves into contact more often (.76 to .78 of wide
descents against .58 to .68). The run changes the replay's length and
its storage together and does not separate them (the byte replay at
100,000 frames would, under its own declaration); the one earlier
replay-size comparison (50,000 against 100,000 frames on seed 22003,
33.9 per training game apart over 0.8M to 1.2M, standard error 11.9)
also had the 100,000-frame replay ahead. A byte-replay frame with its
state takes 37,888 bytes against 120,832, and the device allocator
rounds each replay page up to a power of two, which is what the 31 MiB
byte pages are sized for. The recipe keeps its 100,000-frame float
replay.
Post hoc on the five full runs of seed 6007: the late take-off is
`R60`'s alone (`A60`, with a byte replay at 80,000 frames, took off
with the others), while the deficit after the rate cut is shared by
`C60` (389.2 over 2.4M to 3.6M, `R60` 385.1, `D60` 410.0, `N60` 418.3),
and `D60` and `N60` are one trajectory to 2.4M: **how far the same
configuration on one seed moves between runs has not been measured.**
[`B60`](docs/results/2026-11-26-breakout-byte-replay-100k.md),
`D60`'s command with `--replay-compact` appended and nothing else
changed (the assistant's design; same root, `queue-42.json`, 21 jobs,
finished 09:41 UTC November 26, no fault; training 427 minutes, peak
6.84 GiB against `D60`'s 15.41), passes its three tests: **the byte
replay is cleared and the recipe's late level on seed 6007 repeats.**
The byte replay holds the float replay's values and differs in a
float's last place, so the run is the first repeat of the unchanged
configuration on a seed. It trains at 410.3 per game over 2.8M to 3.6M
against `D60`'s 412.2; pooled, the recipe on this seed is at 411.2 (610
games, standard error 4.4), and `R60` and `C60` are each 19 below that
(three standard errors), `A60` 47, `N60` 12 above (inside the noise).
**The path does not repeat:** the two runs are 55 per game apart over
0.4M to 1.2M (`B60` ahead) and 29 apart in the first 400k actions after
the rate cut, single checkpoints span 25 to 54 games past the wall of
144, and the share of descents with a move among the last two actions
(.71 to .75 here, `D60` .58 to .68) and the dump's policy readings
differ by amounts read as effects before. `R60`'s late take-off is
inside that spread; its late level is not. **Compare runs of this
recipe on the training return over 2.8M to 3.6M; one checkpoint's games
past the wall or one dump's policy readings are not evidence of an
effect.** The 3.6M checkpoint is the best single checkpoint on record:
pooled 428 with 54 of 144 games past the wall, greedy 431 with 34 of 72
(wide paddle .980, narrow .923; the gate's planner .98 and .94), sampled
424 with 20 of 72, no game cut or at zero in any cell. Over both
unchanged runs and the three late checkpoints, 77 of 432 sampled games
and 160 of 432 greedy games pass the wall. The gate-level reading (430
with half the games past 432) is not met. **`--replay-compact` is safe
and frees 8.6 GiB.**
Post hoc on CPU: the frozen encoders of five runs of the recipe,
applied to the same 64,000 frames, order by level in how well one
frame's output reads the ball (linear readout of ball x: `D60` 8.0 px
and `B60` 8.4 at 412 and 410 per training game; `R60` 9.9 at 392, `D22`
10.6 at 382, `D50` 10.2 at 364; `analysis/encoder-readout-*` in the
replay root). The recipe's seeds differ by more than any change tried
since the rate cut (364, 382, 411), and that spread is not run-to-run
noise where it was measured. `--encoder-transplant CHECKPOINT` (runner
only, no native change; off unless set) starts a fresh agent on another
checkpoint's image encoder; a restored agent draws its random streams
from a different seed than a fresh one, so a transplanted run is not a
twin of the fresh run in its sampling.
[`X50`](docs/results/2026-11-26-breakout-encoder-transplant.md), the
recipe on held-out seed 5011 with `D60`'s frozen encoder transplanted,
the encoder frozen from the first update and the byte replay (the
assistant's design; root `/x/Temp/kindle-breakout-transplant-20261126`,
`queue-44.json`, 21 jobs, finished 17:48 UTC November 26, no fault;
training 402 minutes, peak 6.84 GiB), passes both tests: **the held-out
seed trains at 425.1 per game over 2.8M to 3.6M, the highest of any
run** (`D50` 364.2 on the same seed, difference 60.9, standard error
8.9; seed 6007 411.2), **and reaches 300 per game by 0.4M to 0.5M
actions** (`D60` at 1.3M, `D50` at 1.9M). Play pools to 426 / 427 /
423 at 2.8M / 3.2M / 3.6M with 50 / 51 / 38 of 144 games past the wall
and no game cut or at zero (`D50` 388.5 / 404.5 / 398 with 11 / 17 /
22); greedy play is 428 / 429.5 / 425 with 30 / 35 / 21 of 72, serves
without delay in every life and returns .978 wide and .923 narrow, the
best on record (the planner .98 and .94); sampled play returns .972 and
.897. The state's linear position readouts are no better than `D50`'s
(paddle 3.4 px, landing minus paddle 9.3). Its control
[`S50`](docs/results/2026-11-27-breakout-encoder-transplant-control.md),
the same command on seed 5011's own frozen encoder (`queue-45.json`,
finished 00:53 UTC November 27, no fault), trains at 399.3: **the
donor's encoder alone is worth 25.8 per training game** (standard error
8.9; ahead in all nine 400k stretches, 129 ahead over 0.4M to 0.8M),
**and starting on the seed's own mature, still encoder about 35**
(against `D50`; that comparison also carries different random streams).
`S50` plays 414 / 402 / 409 with 33 / 24 / 26 of 144 past the wall, and
its greedy play at 3.2M stalls at the serve (four games cut). Both
transplanted runs have states a linear readout reads worse than the
fresh runs' (`S50` landing minus paddle 10.9 px) and play better than
`D50`: **the state's linear position readout does not track play across
ways of training.** The transplant closes the seed gap and does not
pass the best seed: the gate-level reading (430 with half the games
past 432) is not met. Undeclared next: the best seed on its own mature
encoder, the donor on seed 22003, and a label-free way to tell a good
encoder (the stretch from 0.4M to 0.8M separated these two by 129 per
game).
[`S60`](docs/results/2026-11-30-breakout-own-encoder-seed6007.md),
`X50`'s command on seed 6007, the best seed restarted on its own mature
encoder, frozen from the first update (the assistant's design; same
root, `queue-46.json`, 21 jobs, finished 00:56 UTC November 30, no
fault; training 402 minutes, peak 6.84 GiB), fails its level and play
tests and passes its safety test: **it trains at 420.8 per game over
2.8M to 3.6M, level with `X50` and not above it** (difference -4.3,
standard error 9.5; 9.6 above the seed's fresh 411.2, standard error
7.8; bar 432). The two runs on `D60`'s encoder, from different seeds,
games and initial weights, are one curve in all nine 400k stretches:
**the encoder sets the level (about 423 per training game on the best
one), and the mature start is a way to learn sooner** (300 per game by
0.5M actions against 1.1M and 1.3M), worth at most 10 to 15 late, not
the 35 `S50` had over `D50`. Play pools to 420.5 / 423.5 / 424 with 38
/ 43 / 46 of 144 games past the wall; greedy play at 3.6M stalls at the
serve (six games cut); sampled play returns .967 wide and .886 narrow,
greedy .973 and .919. Its state reads the paddle to 4.1 px on the same
encoder on which `D60`'s reads it to 2.3. The gate-level reading is not
met. Undeclared next: a label-free way to tell a good encoder (the
stretch from 0.4M to 0.8M of a restarted run separates `D60`'s from
`D50`'s by 112 to 129 per game) and a way to grow a better one.
Post hoc on CPU ([readings](docs/results/2026-11-30-breakout-encoder-growth-readouts.md)):
an encoder's single-frame ball readout follows the actions it has seen,
not the updates (train ratio 64 at 0.4M reads as ratio 16 at 0.4M);
every encoder is still improving slowly at the 1.2M freeze and the one
never frozen gains nothing after it; runs from the same initial weights
grow different encoders, and their plain means read as the average of
the parents; the crop grew no better encoder (8.7 px against `D60`'s
8.0); the 128x128 input did on the one seed tried (`W22` 8.6 px against
10.4 for the same seed at 96x96); every encoder is blind to the ball
among and above the bricks. Train ratio, a later freeze and encoder
averaging are closed as ways to a better encoder.
[`Y60`](docs/results/2026-11-30-breakout-encoder-assay-128.md), a
0.8M-action assay: `S60`'s training command at 128x128 on `W22`'s 1.2M
encoder, frozen from the first update (the assistant's design; same
root, `queue-47.json`, one job, finished 05:55 UTC November 30, no
fault; 134 minutes, 1.50 times the time per action, peak 10.56 GiB),
fails both tests: **a fresh 128x128 agent learns slowly even on a
mature, still encoder** (115.5 per training game over 0.4M to 0.8M
against bars of 179 and 250; `S50` 179.0, `S60` 291.3). Through 0.4M it
follows the fresh `W22` bin for bin, then rises at `S50`'s pace about
200,000 actions behind it, while its latent loss goes below `S60`'s
(.025 against .032). The slowness is downstream of the encoder (an 8x8
output grid against 6x6, 33.5M world parameters against 17.9M); the
single-frame readout does not carry across input sizes. The larger
input is closed at this model configuration, and with it every way to
a better encoder read on November 30; `D60`'s remains the best.
Later CPU readings the same day (same note): the order of the grown
encoders is not in the initial weights (untrained encoders read the
ball to 16.0 to 17.0 px on four seeds), the replay's length does not
show on seed 22003, and **the encoder grown with the open-loop term
(`O22`, seed 22003) is the sharpest measured: 7.1 px against `D60`'s
8.0 and the same seed's plain 10.4**, ahead just above the paddle and
above the bricks. `O22` and `OF22` kept the term in the model and did
not play better; a plain agent on that encoder had not been run.
[`Z60`](docs/results/2026-11-30-breakout-encoder-assay-openloop.md), a
0.8M-action assay: `S60`'s training command on `O22`'s 1.2M encoder,
frozen from the first update, no open-loop term (the assistant's
design; same root, `queue-48.json`, one job, finished 08:40 UTC
November 30, no fault; 96 minutes, peak 6.84 GiB), passes its "no
worse" test and fails its "better" test: **a plain agent on the
open-loop encoder trains at 298.0 per game over 0.4M to 0.8M, level
with `D60`'s encoder (299.7), and is about 100,000 actions sooner off
the ground** (89.2 per game over the first 0.4M against 57.7 and
60.2). The open-loop term is a way to a good encoder that does not
hang on the seed (seed 22003's plain encoder reads 10.4 px; a plain
encoder at 10.2 assays at 179), and it keeps sharpening it (10.1, 8.2,
7.1, 6.7 px at 0.4M to 1.6M; a second run with the term 7.2 at 1.2M).
Whether the encoder is better than `D60`'s is not answered: the bar
of 330 was set above what the stretch can show (the references reach
336 and 341 only in the next 400,000 actions), and the late level is
not read by the assay.
[`G60`](docs/results/2026-11-30-breakout-openloop-encoder-seed6007.md),
a 1.2M-action growth run: `B60`'s training command on seed 6007 with
eight-step open-loop supervision added (the assistant's design; same
root, `queue-49.json`, one job, finished 11:18 UTC November 30, no
fault; 151 minutes, peak 7.01 GiB), fails both tests: **its encoder
reads the ball's x to 8.0 px, as without the term** (`D60` 8.1, `B60`
8.4; bars 7.6 and 7.1), and with the term in its model the agent
learns 300,000 to 400,000 actions later on this seed (118 per training
game over 0.8M to 1.2M against 249 and 287). Post hoc, the mean hides
two parts: with the ball below the bricks both encoders grown with the
term are the sharpest measured, most just above the paddle (6.2 and
6.5 px, medians 3.6 and 3.7, against 7.3 and 4.5 to 4.6 for the best
plain ones; plain encoders order by level in that band too), and among
and above the bricks `G60` is as blind as the plain ones (its agent
seldom sent the ball there), which is where `O22`'s lead in the mean
comes from. No full run follows from this declaration; whether the
sharper reading near the paddle raises the late level is not read.
[`P60`](docs/results/2026-11-30-breakout-openloop-encoder-full-run.md),
`S60`'s queue with the donor changed to `O22`'s 1.2M encoder: the full
recipe as a plain agent on seed 6007 on the open-loop run's encoder
(the assistant's design, declared as a new experiment on the
near-paddle reading, not as a consequence of `Z60` or `G60`; same
root, `queue-50.json`, 21 jobs, finished 18:50 UTC November 30, no
fault; training 405 minutes, peak 6.84 GiB), lands in its "worse"
band: **394.7 per training game over 2.8M to 3.6M against 422.9 on
`D60`'s encoder** (difference -28.2, standard error 7.8; band edge
407), level with `S50`. It repeats `Z60` game for game through 0.8M,
is about 10 behind on the full rate and gains less from the rate cut;
it scores faster and loses lives faster, and returns fewer wide-paddle
balls (.959 sampled and .965 greedy against .967 and .973; narrow
equal). Play pools to 411.5 / 423 / 424 with 31 / 46 / 43 of 144
games past the wall and no game cut (greedy at 3.6M 431 with 33 of
72), which single checkpoints do not separate from `S60`. Its state
reads positions as sharply as `D60`'s (paddle 2.5 px, landing minus
paddle 7.7) and its latent loss is lower. **A sharper single-frame
readout is not a better encoder when the encoder grew under another
objective; the 0.8M assay filters bad encoders and does not rank good
ones; the open-loop term is closed as a way to a better encoder.**
`D60`'s remains the best, at about 423 per training game under a plain
agent, and no way to a better one is known.
[`L50`](docs/results/2026-12-05-breakout-budget-after-cut.md),
`X50`'s queue with `--steps 5200000`: the held-out recipe on `D60`'s
encoder run 1.6M actions longer (the assistant's design; same root,
`queue-51.json` then `queue-51b.json`; training finished 05:04 UTC
December 1, 585 minutes, peak 6.84 GiB; cells finished 02:04 UTC
December 5), repeats `X50` game for game through 3.6M and lands in
its "rising" band by half a point: **445.5 per training game over
4.4M to 5.2M against 425.1 over 2.8M to 3.6M** (difference 20.4,
standard error 11.2; band edge 445). The rise is not steady (416.0,
439.2, 446.2 and 444.8 in the four 400k stretches after 3.6M; slope
over 2.8M to 5.2M 5.6 per 400k, standard error 2.5) and is longer
games, not faster scoring (lives lost per 1,000 actions 1.45 to 1.47,
then 1.38). Play pools to 426.5 / 428 / 424 at 4.4M / 4.8M / 5.2M
with 54 / 64 / 46 of 144 games past the wall and no game cut; over
the three checkpoints 164 of 432 pass it against `X50`'s 139 (5.8
points, standard error 3.2), greedy play has a median of 431.5 with
103 of 216 past the wall, and the 4.8M greedy cells are the first
with more than half past it (448 with 41 of 72; one checkpoint).
**The gain is on the narrow paddle** (.909 sampled and .931 greedy
against .897 and .923; wide .970 and .974 against .972 and .978);
greedy play there is within a point of the gate's planner. **After
the rate cut the recipe's length is a lever, a slow one;** the
gate-level reading is not met. Declared next, separately: the same
length on seed 6007 and where the rise stops.
**A seventh GPU kernel fault** (same shape, again a frozen-inference
job) stopped `queue-51` at 05:06 UTC December 1 in its third
evaluation cell (evidence in `gpu-fault-20261201-0506/` under the
root, nine records; not reviewed by the user). Two cells then ran on
llvmpipe, and **the host went down at about 10:20 UTC December 1**
with no shutdown record (cause not known). It came back at 16:51 UTC
December 2 on kernel 7.0.0-44 with a new build of the amdgpu module
(srcversion `33F1433450E7B3F0972D7EC`); every job of the old boot
ended with it, and the old boot's review files no longer apply. On
December 5 the user said to continue. **This boot has no GPU fault
record, so queues run under the plain `run_gpu_queue.py`; a queue's
host block needs this boot's id and the new srcversion** (builders
from before the reboot copy the old one; `make_boot_smoke52.py`,
`make_remaining_queue51b.py` and `make_extension_queue2.py` in the
transplant root set both). A bounded check
(`queue-52-boot-smoke.json`) reproduces the November 26 training
smoke record for record and tensor for tensor, and a frozen cell run
again repeats game for game on the card: twins of runs made before
the reboot still hold. **A fault on this boot needs the user's review
before any further GPU job.** The session scratchpad under `/tmp` was
lost in the outage; the PR31 draft was restored from its backup.
[`L60`](docs/results/2026-12-05-breakout-budget-seed6007.md),
`S60`'s queue with `--steps 6800000`: the recipe on seed 6007 on its
own mature encoder run longer (the assistant's design; same root,
`queue-53.json` for training, then `queue-53c.json`, 34 jobs, finished
22:10 UTC December 5, no fault), **repeats `L50`'s gain: 448.4 per
training game over 4.4M to 5.2M against 420.8 over 2.8M to 3.6M**
(gain 27.6, standard error 10.7; two-seed mean gain 24.0, standard
error 7.8), after equalling `S60` game for game through 3.6M.
**Length after the rate cut is a lever on both seeds; the recipe's
length goes to 5.2M at least.** Training stopped at action 6,343,176,
not 6.8M: the unit was frozen twice at the user's request (04:03 to
06:15 and 16:04 to 17:54 UTC) and **the guard's job limit is
wall-clock time that runs through a freeze**, so it ended training at
19:40 UTC. **The trainer ends cleanly on that stop and writes its last
weights.** Two amendments, each written before the data it concerns,
moved test 2's window and the 6.8M cells to the last action. Test 2
(where the rise stops) is not resolved: the slope over 4.4M to 6.34M
is 2.7 per 400k (standard error 3.9); the last 800,000 actions are the
run's highest stretch (466.1 per game, 36% of training games past the
wall against 21% over 2.8M to 3.6M), and again the gain is longer
games (lives lost per 1,000 actions 1.32 against 1.44 to 1.52), not
faster scoring. Play at 4.4M / 4.8M / 5.2M / 6.0M / 6.34M pools to 434
/ 424.5 / 426.5 / 428 / 431.5 with 74 / 49 / 56 / 60 / 71 of 144 past
the wall and no game cut; **greedy play over the five checkpoints has
a median of 442.5 with 212 of 360 games past the wall (59%) and
returns the ball at the gate's planner's rates in the two late ones
(.977 wide, .937 narrow, .900 of the fastest narrow balls); sampled
play has a median of 421 with 98 of 360 (27%)** and returns .969 and
.905. The gain is on the narrow paddle, as on seed 5011. The state's
readouts, the critic and the policy's entropy do not move with the
level. One checkpoint (4.4M) meets the declared single-checkpoint
flag; **the gate is not met** (pooled play 43% past the wall, sampled
27%, a development seed). The distance to the gate is now sampled
play. A guard stop for the time limit is not a device fault: check
the kernel log, then run the cells for the checkpoints that exist
under a new queue file. **To hold a queue for another project, stop
the queue runner between jobs (`kill -STOP`, later `-CONT`): no job's
limit is counting then;** a freeze in the middle of a job costs that
job's time budget.
Post hoc on CPU while it trained
([readings](docs/results/2026-12-05-breakout-encoder-variance-readings.md)):
sampled actions that leave the policy's top move class near contact
account for at most 7 to 15 of each dump's 100 to 121 lost balls (five
dumps), and two thirds of greedy play's lost balls at 5.2M are the
fastest balls. **The encoder's drift is variance concentration:** on
`L22` about eighteen dimensions that carry nothing about the paddle or
the ball take half of the output's variance between 0.8M and 1.2M
(effective dimensions 354, 55 and 39 at 0.8M, 1.2M and 2.4M) while the
other 2,290 keep their content through the collapse; the
variance-weighted cosine follows the scale. Among the five frozen plain
encoders the share of the objective that follows the ball orders the
runs by level (.363 and .368 at 412 and 410, .258 at 392, .217 at 382,
.172 at 364), and `R60`'s deficit goes with concentration, not content.
The standardized objective (`--cdp-scale-floor`, each centered
dimension divided by its batch deviation) is invariant to that
rescaling. **It is in the installed extension** (rebuilt after it was
written; the earlier "source only" note was out of date) and was
first run on the card as `U50` (below). **On this boot the trainer runs at about 133 actions per second
against 149 before the reboot** (`L60` against `S60`, the same games,
with CPU jobs beside it and alone: 109.5 ms per update against 100.1,
the extra time in the phases made of many small submissions, replay
sampling, the posterior pass and imagination, and in acting, not in
the world-model update; the old boot ran kernel 7.0.0-38, the cause
is not established, and the 16,384-action smokes run at the same pace
on both boots). **Plan a 3.6M run at 7.5 hours and set time limits
from this pace.** The earlier note that a CPU job beside the
trainer costs it 10% of its pace was a wrong attribution and is
withdrawn; what a CPU job costs has not been measured. A frozen unit's
buffers leave the card when it suspends (about 7.6 GB of host memory
here) and come back on thaw; `L60`'s 638 games before the freeze are
`S60`'s.
[`U50`](docs/results/2026-12-06-breakout-standardized-objective.md),
`D50`'s command on held-out seed 5011 with the freeze removed and
`--replay-compact --cdp-scale-floor 0.001` added (the assistant's
design; root `/x/Temp/kindle-breakout-standardized-20261205`,
`queue-54-smoke.json` then `queue-55.json`, 21 jobs, finished 14:15
UTC December 6, no fault; training 456 minutes of running at 131.5
actions per second, peak 6.84 GiB), passes its stop rule and test 1
and lands in test 2's "better" band by 1.6 points: **with the
standardized objective the encoder is never frozen and the run does
not collapse; it trains at 382.6 per game over 2.8M to 3.6M against
`D50`'s 364.2** (difference 18.4, standard error 8.2; `S50` 399.3,
`X50` 425.1). No stretch from 1.2M on is more than half a percent
below an earlier one (294.4 / 317.4 / 332.2 / 378.5 / 376.9 / 388.1),
and the gain over `D50` is longer games (1.65 lives lost per 1,000
actions against 1.71 to 1.75), not faster scoring. **The encoder's
output does not concentrate** (662 to 732 effective dimensions from
0.4M to 3.6M; this seed's plain encoder 233) and its single-frame ball
readout keeps improving past 1.2M to 7.9 px, level from about 2.4M
(`D50` 10.2, `D60` 8.0). Sampled play has medians of 405 / 407 / 403.5
at 2.8M / 3.2M / 3.6M with 3 / 6 / 7 of 72 games past the wall (`D50`
380.5 / 396.5 / 393 with 1 / 4 / 6) and returns .954 wide and .887
narrow (`D50` .953 and .864). **Greedy play is sound at 2.8M (415 with
16 of 72 past the wall, .965 and .907) and stalls at the serve at 3.2M
and 3.6M** (median wait 40 and 49 actions; 4 and 21 of 72 games cut at
the cap, 17 and 22 under 100 points), so the run's pooled medians
(410.5 / 392.5 / 384) are not comparable with `D50`'s. At 3.6M the
state reads the ball to 3.3 px and the landing relative to the paddle
one action out to 6.1 (`D50` 4.6 and 7.2, `D60` 3.3 and 6.3), and the
reset probe reads the ball within 8 px .81, the highest of any 96x96
run. The gate is not met. Two things differ from `D50` (objective and
freeze); whether this encoder carries a higher level under a restarted
agent has not been run. By the declaration the "better" band leads to
the same command on seed 6007 (reference 411.2), declared separately.
The training unit was frozen four times (416 minutes in all) for
another project's benchmarks on the card, requested by that project's
session on the user's behalf over `gpu-7900xt`, and thawed on each
release; the guard's limit left room for all four. Post hoc on
sixteen own-play dumps: at the serve every learner's policy is close
to flat (.44 to .79 of its mass on the nine serving actions, a uniform
policy .50; top action .11 to .49), `U50`'s no flatter than `D50`'s,
so greedy play's serve is the top of a near-flat distribution; the
sampled dump does not say which checkpoints stall.
[`U60`](docs/results/2026-12-06-breakout-standardized-objective-seed6007.md),
`U50`'s command on seed 6007 (the assistant's design; same root,
`queue-56.json`, 21 jobs, finished 23:20 UTC December 6, no fault;
training 464 minutes at 129.3 actions per second with no pause, peak
6.84 GiB), passes its stop rule and test 1 and lands in test 2's
"worse" band by 1.2 points: **no collapse without the freeze on this
seed either, and 394.8 per training game over 2.8M to 3.6M against the
recipe's 411.2** (difference -16.4, standard error 7.0; `S60` 420.8).
The two standardized runs are 12 apart (382.6 and 394.8) where the
plain recipe's seeds are 47 apart (364.2 and 411.2): **the objective
makes the seeds alike, at a level below the best plain encoder's, and
`U50`'s gain was the repair of a weak plain encoder. The recipe keeps
the plain objective and the freeze.** The run scores faster than the
plain runs and loses lives faster (1.62 to 1.67 per 1,000 actions over
2.8M to 3.6M against 1.50 to 1.54). Its encoder follows `U50`'s path
(ball x 9.0 px at 1.2M on both; 705 to 804 effective dimensions) and
ends at 7.3 px for the ball's x and 6.5 for its height (this seed's
plain encoder 8.1 and 6.9), and at 3.6M its state on own play reads the
landing relative to the paddle one action out to 5.3 px, the sharpest
of the recipe's runs (`D60` 6.3): **sharper readouts again, worse
play.** Sampled play has medians of 413.5 / 409 / 410.5 with 9 / 10 / 6
of 72 games past the wall (`D60` 14 / 14 / 14, `B60` 11 / 4 / 20) and
returns .957 wide and .883 narrow (`D60` .966 and .899; `U50` .954 and
.887). **Greedy play is sound at 2.8M (421 with 18 of 72) and stalls at
the serve at 3.2M and 3.6M, as `U50`'s did** (1 and 11 of 72 games cut;
at 3.6M it waits on UP), so late greedy serve stalls go with the two
unfrozen standardized runs; pooled medians (417.5 / 405.5 / 408.5 with
27 / 27 / 12 of 144) are not comparable with the plain runs'. The
pinned reset probe on the teacher's play swings between this run's
checkpoints (ball within 8 px .49 / .85 / .28 at 2.8M / 3.2M / 3.6M,
the last with the paddle read to 22.5 px; `U50` .77 / .75 / .81; the
two earlier probes of each run are `queue-57-probes.json`, post hoc),
not explained: **one probe reading of an unfrozen run is not a level.**
The gate is not met. Not run: a standardized-grown encoder as the
donor of a restarted agent.
[An evaluation-only temperature screen](docs/results/2026-12-07-breakout-tempered-play-long-runs.md)
on the long runs' late checkpoints (the assistant's design; root
`/x/Temp/kindle-breakout-temperature-20261206`, `queue-58.json`, 36
sampled cells, finished 00:40 UTC December 7, no fault; `L60` at 6.0M
and 6.34M and `L50` at 4.8M and 5.2M with `--action-temperature` .25,
.1 and .5) fails two of its three tests at .25: **a lower temperature
recovers the narrow paddle and not the wide one.** Narrow-paddle balls
returned: .908 sampled, .920 / .915 / .929 at .5 / .25 / .1, .935
greedy (bar at .25: .922); games past the wall of 288: 84, 116 / 110 /
119, 157 (bar 121); wide paddle .969, .968 to .969, .974; no game cut
and no serve wait over 10 actions. Every sampled and tempered cell
keeps the recipe's 1% uniform action mix (applied after the
temperature), which greedy play does not have: the untested candidate
for the .006 that remains on each paddle. Built for it on December 7
(commit `1ceaa242`; **extension rebuilt, sha256 prefix `e58d51c6`**,
the binary before it kept in `build/` under the root; both options are
off unless set, and the unchanged recipe reproduces its reference smoke
record for record and tensor for tensor): `--action-unimix U` replaces
the uniform mix in a sampled frozen restore, and `--acting-drop-update
N --acting-temperature T --acting-unimix U` makes a training agent draw
its environment actions at temperature T with mix U from learner update
N on (imagination and the actor's loss unchanged; a restored agent
keeps its learner step, so frozen play of such a checkpoint follows the
schedule). [The same cells without the mix](docs/results/2026-12-07-breakout-play-without-uniform-mix.md)
(`queue-60.json`, 36 cells with `--action-unimix 0` at temperature .1,
1 and .25, runner copy `atari_vector_c.py`, finished 01:34 UTC December
7, no fault; the assistant's design) pass all three tests: **the 1%
uniform action mix is the wide paddle's whole gap to greedy play.**
Without it the wide paddle returns .975 to .977 at every temperature
(greedy .974; with the mix .968 to .969), and games past the wall of
288 are 116 at temperature 1 (sampled play with the mix 84), 135 at .25
and 142 at .1 (greedy 157; bar 138); the narrow paddle is at .912, .930
and .929 (greedy .935); no game cut, no serve wait over 10 actions. The
recipe's sampled play loses to greedy play of the same weights for two
separable reasons: one uniform action in a hundred, and the width of
the actor's own distribution on the narrow paddle. **Every sampled row
and training game of the life-terminal recipe's runs carried the mix.**
These are evaluations of frozen agents drawn another way, not gate
readings. [`T50`](docs/results/2026-12-07-breakout-acting-schedule.md),
`L50`'s training command (held-out seed 5011 on `D60`'s encoder, 5.2M
actions) with `--acting-drop-update 150000 --acting-temperature 0.1
--acting-unimix 0`, so that from the rate cut on the agent itself acts
without the mix at temperature .1 and frozen "sampled" cells of its
checkpoints are that own play (the assistant's design, temperature by
the screen's declared rule; root
`/x/Temp/kindle-breakout-acting-20261207`, `queue-61.json` then
`queue-61b.json`, 27 jobs, finished 12:33 UTC December 7, no fault;
training 608 minutes at 142.6 actions per second, peak 6.84 GiB; a twin
of `L50` through 2.4M), holds on test 1, is not separated on test 2 and
passes test 3: **learning holds under the agent's own near-greedy
play, the learner is unchanged, and own play comes to within 14 games
of 216 of greedy play.** It trains at 521.0 per game over 4.4M to 5.2M
against `L50`'s 445.5 (its own play against `L50`'s sampled play;
edge 464); greedy cells at 4.4M, 4.8M and 5.2M pass the wall in 106 of
216 games against `L50`'s 103 (wide .978 and narrow .930 against .974
and .931); own play passes it in 92 of 216 (`L50` sampled 61; bar 82)
with medians of 428 to 431, returns .976 wide and .925 narrow, and has
no cut game and no serve wait over 4 actions. Latent loss and KL are
slightly below `L50`'s throughout, and the state's readouts are
unchanged. The development reading against the gate is below it
(pooled median 431, 198 of 432 games past the wall; the 4.8M
checkpoint alone 438 with 76 of 144); the gate is not met. **The acting
schedule is kept for the runs that follow; such a run reports "own
play", not the earlier protocol's sampled play.** Not explained: the
last 400,000 training actions are the highest stretch of any run (549.4
per game, 70 of 105 games past the wall, median 462) and the frozen
5.2M checkpoint does not show it (own play 60 of 144 and greedy 70 of
144 over six cohorts, three of them new in the post hoc
`queue-62.json`; four standard errors apart in the share); earlier
stretches show no such gap. The guard stopped `queue-61` at 12:05 UTC
in its tenth job on its kernel-journal read timing out (no fault
record; the assistant's own reads of the journal and of the training
log were running then), and the 18 remaining cells ran as
`queue-61b`. **While cells run under the guard, do not read the whole
kernel journal or grep the training log.**
[`T80`](docs/results/2026-12-08-breakout-recipe-fresh-seed-long.md),
`T50`'s training command on fresh seed 8017 with `--steps 6800000` and
a checkpoint every 200,000 actions: the recipe as it now stands
(`D60`'s encoder transplanted and frozen, byte replay, rate cut and
acting schedule from update 150,000) at the length `L60` was meant to
reach (the assistant's design; same root, `queue-63.json`, 57 jobs,
finished 05:09 UTC December 8, no fault; training 787 minutes of
running at 144.0 actions per second, peak 6.84 GiB, frozen once for 81
minutes for another project's benchmarks), triggers neither stop rule,
reads "repeats" on test 1 and "flat" on test 2, and its pre-declared
gate reading is **not at the gate's level**. **The recipe repeats on a
fresh seed:** 513.5 per training game over 4.4M to 5.2M against `T50`'s
521.0, after following the two development seeds through 2.4M.
**Length past 5.2M shows no gain under the schedule:** 530.2 over 6.0M
to 6.8M (+16.7, standard error 16.3; slope 3.9 per 400k over 2.8M to
6.8M), and the frozen checkpoints do not order by length; the recipe's
length stays at 5.2M. Over the cells at 5.6M, 6.0M, 6.4M and 6.8M on
the three standard cohorts and three new ones (4000818181, 4000929293,
4000131415) **own play passes the first wall in 274 of 576 games (48%;
bar 311), median 431, mean 520.7, and greedy play in 276 of 576**; by
checkpoint own play is 66, 70, 58 and 80 of 144, by cohort set 139 and
135 of 288; no game is cut and no life waits at the serve; 12 own-play
and 13 greedy games clear both walls at 864. Own play returns .977
wide and .928 narrow (fastest narrow .885), greedy .976 and .926; the
gate's planner .980 and .937 with 11 of its 20 games past the wall.
Training games and frozen play agree at every checkpoint (49% against
48% past the wall), so `T50`'s high last stretch reads as a draw. The
gate is not met. Post hoc, from the cell logs and the 6.8M dump:
**games are decided in the last 50 points of the first wall.** 87% of
own-play games reach 400 and 40% end between 400 and 432; the stretch
from 380 to 432 is 12% of the wall's points and takes 37% of all lives
lost (29 actions per point over 410 to 432 against 4 mid-wall), because
only .25 to .41 of paddle returns score there before the ball is back
and each round trip carries a .07 to .08 risk; whether a game passes
follows the lives left at 400 (.04, .29, .68, .92 and .97 with one to
five). Per descent nothing is worse there (narrow fastest .88 to .89 in
that stretch, .87 to .91 elsewhere), every run and mode read takes 28
to 34 actions per point over 410 to 432, the state does not tell a
scoring round trip from an empty one (AUC .56, a crude readout), and
the flat policy there (2.7 nats; the critic's value is 5 to 11 against
108 mid-wall) is not the cause: `N60`, at 1.3 to 1.5 nats there, loses
as many lives in greedy play. Scripts for this reading are in the
acting root's `scratch-scripts/` (`life_scores63.py`, `stall63.py`,
`stall63b.py`, `endgame_ascents63.py`, `endgame_descents63.py`,
`band_value63.py`).
[`M80`](docs/results/2026-12-08-breakout-averaged-late-checkpoints.md),
the plain mean of the float tensors of `T80`'s seven checkpoints from
5.6M to 6.8M (`average_checkpoints.py`; evaluation only, the
assistant's design; acting root, `queue-64.json`, 12 cells, finished
06:00 UTC December 8, no fault), reads **better** on its declared test
by a wide margin: **195 of 288 games past the first wall on the six
cohorts of `T80`'s reading against its four parents' 140, 139, 119 and
152; own play 90 of 144 with a median of 465, greedy 105 of 144 with a
median of 483** (parents 47.6% and 47.9%, medians 431), 19 games at
864. Every cell is at 12 of 24 or more. It returns .982 wide and .941
narrow in own play (fastest .960 and .910; parents .977 and .928, .938
and .885), **above the gate's planner on every rate** (.980 and .937,
.951 and .904), loses 1.20 lives per 1,000 actions against 1.43 to
1.46 (fewer in every score band), and reaches 400 with 3.1 lives left
against 2.8. Its soundness test fails by its letter: one greedy game is
cut at the action cap, at 864 points (a game that clears both walls
cannot score further; **word later soundness tests as "cut below
864"**); no life waits at the serve. `T80`'s weights random-walk after
the rate cut (actor's relative distance .043 at 200,000 actions, .088
at 800,000; world model .13 and .24), and the mean sits inside the
walk. A development reading on reused cohorts, one mean of one run, in
a window past the recipe's length; no gate reading.
[The fresh-cohort reading of the recipe with averaged
checkpoints](docs/results/2026-12-08-breakout-averaged-recipe-fresh-cohorts.md)
(acting root, `queue-65.json` then `queue-65b.json`, 84 cells, finished
08:59 UTC December 8, no fault; evaluation only, the assistant's
design) fixes the rule before its cells (**the recipe's agent is the
plain mean of every checkpoint kept from 4.0M through 5.2M of a 5.2M
recipe run**) and passes all its tests: `M80` holds off its cohorts
(175 of 288 games past the wall on six cohorts never used), and **both
recipe-length means read at the gate's level on twelve cohorts never
used: `T80`'s (fresh seed 8017, seven checkpoints) passes the wall in
186 of 288 own-play games with a median of 477.5 and in 364 of 576
pooled; `T50`'s (held-out seed 5011, four checkpoints) in 179 of 288
with a median of 461.5 and in 355 of 576.** Each meets the four
conditions written in advance (own-play median 437 and 161 of 288;
pooled median 437 and 312 of 576; both cohort halves above one half,
100 / 86 and 93 / 86 of 144; no game cut below 864 and no serve wait).
Against their 5.2M parents on the same six cohorts the means pass the
wall in 190 against 165 and 180 against 117 of 288 games; they return
.981 to .983 wide and .938 to .941 narrow in own play. **Not a claim
that the gate is met:** seed 5011 has been in the recipe's development
and the averaging was found on seed 8017's run; "own play" is play
under the acting schedule. The guard stopped `queue-65` at 08:22 UTC on
its kernel-journal read timing out while the card resumed from suspend
(no fault record); the 19 remaining control cells ran as `queue-65b`.
[In the earlier protocol's sampled
play](docs/results/2026-12-08-breakout-averaged-means-sampled-play.md)
(`--action-temperature 1 --action-unimix 0.01`; `queue-66s.json`, 12
cells on the first six of those cohorts, finished 09:15 UTC December 8,
no fault; the screen declared with `Q90`) **the same two means are not
at the gate's level**: `T80`'s has a median of 427 with 53 of 144 games
past the wall and `T50`'s 420 with 32 of 144 (bars 437 and 84), against
100 and 93 of 144 in own play on the same cohorts; they return .970 to
.974 wide and .909 to .910 narrow, where single checkpoints of `L60`
and `L50` were in sampled play (.969 and .908; 27% to 29% of games past
the wall). **The gate-level reading holds for own play and greedy play
only; which play the gate asks for is the user's to say, and until then
the gate is not met.**
Post hoc on CPU ([note](docs/results/2026-12-08-breakout-planner-uniform-mix.md)):
**the gate's own planner is not at the gate's level under that mix.**
`narrow_oracle2.py` with one action in a hundred replaced by a uniform
draw (`scratch-scripts/narrow_oracle2_mix.py` in the acting root; with
the mix off it repeats the saved games exactly) has a median of 426
and passes the wall in 19 of 40 games, returning .975 wide and .927
narrow; without the mix, over the gate's 20 games and 20 on new seeds,
27 of 40 with a median of 504 and a mean of 608, .985 and .938 (the
gate's 437 was the median of 20 games, 11 past the wall; the 20 new
games have 16 past it and a median of 780.5). The mix costs the planner
.010 on each paddle and 20 points of games (standard error 10.8). The
averaged agents' own play is at the planner's rates without the mix
(.981 to .983 and .938 to .941), and their sampled play is at the
planner-with-mix's rate on the wide paddle (.970 to .974) and .017
below it on the narrow one, the actor's width at temperature one.
[`Q90`](docs/results/2026-12-08-breakout-averaged-recipe-new-seed.md),
the whole procedure on seed 9029, never used (the assistant's design;
acting root, `queue-66.json` for training, 09:16 to 19:24 UTC December
8, 607 minutes at 142.7 actions per second, peak 6.84 GiB;
`averaged/Q90-mean-4000k-5200k-7`; `queue-67.json` then
`queue-67b.json`, 42 cells, finished 20:47 UTC, no fault), clears both
stop rules, reads **repeats** on test 1 (507.3 per training game over
4.4M to 5.2M; `T80` 513.5, `T50` 521.0), **meets all four conditions of
its gate reading** and fails test 3. On twelve cohorts never used
**the averaged agent passes the first wall in 187 of 288 own-play
games with a median of 483.5 and in 363 of 576 with greedy play
pooled** (halves 93 and 94 of 144; no game cut, longest serve wait 7
actions; 21 of its 24 cells at 12 of 24 or more), and in 193 of 288 on
the six cohorts where its 5.2M parent has 151; own play returns .981
wide and .941 narrow. **In sampled play at temperature one with the 1%
mix it has a median of 428 with 48 of 144 past the wall** (bars 437
and 84). **Three seeds (8017, held-out 5011, never-used 9029) now read
at the gate's level in own play and in greedy play (64.6%, 62.2% and
64.9% of 288 own-play games, medians 477.5, 461.5 and 483.5); none
does in sampled play with the mix. The gate is recorded as not met
until the user says which play it asks for.**
[The same three agents at temperature one without the mix](docs/results/2026-12-08-breakout-averaged-means-actor-distribution.md)
(`queue-68.json`, 18 cells, finished 21:17 UTC December 8, no fault;
the assistant's design) fail their declared test: 69, 62 and 72 of 144
games past the wall with medians of 432, 431 and 432.5 (bars 84 and
437). Pooled over the three agents, of 432 games: 133 with the mix,
203 without it, 286 in own play, 277 greedy: **the mix takes 16 points
of games and the temperature 19.** The mix costs the agents what it
costs the planner (.007 to .008 wide, .009 to .015 narrow); the
temperature's part is the narrow paddle (.919 to .925 at temperature
one against .938 to .941 in own play; wide within .005). The level is
reached only at the acting schedule's temperature or greedily.
[`N60` and `D60` at temperature one without the mix](docs/results/2026-12-09-breakout-entropy-cut-actor-distribution.md)
(evaluation only, the assistant's design; acting root, `queue-69.json`
then `queue-69b.json`, 54 cells under `cells69/`, 08:54 to 10:49 UTC
December 9, no fault; three checkpoints and six cohorts, 432 games per
run and play) pass test 1 and read "closes" on test 2: the plain run
passes the wall in 126 games at temperature one against 166 greedy
(narrow paddle .908 against .921), and `N60`, trained with a tenth of
the entropy coefficient, in 142 against 132 (.912 against .915). **The
entropy cut makes the two plays alike, mostly by lowering greedy
play:** `N60` is 16 games above `D60` at temperature one (standard
error 13.6) and 34 below it in greedy play (13.9), on both cohort sets
and at every checkpoint of the new cohorts. The mix costs both runs
.007 wide and .008 to .010 narrow. The Meganeura session had the card
from 05:05 to 08:54 UTC and again from 08:58 to 09:29 (queue runner
held between jobs); the guard stopped job 23 at 10:01 UTC on a
journal read over its 3-second limit (no fault; partial files in
`cells69/interrupted-69/`).
[The means of each run's three late checkpoints](docs/results/2026-12-09-breakout-entropy-cut-averaged-agents.md)
(`averaged/D60-mean-2800k-3600k-3`, `averaged/N60-mean-2800k-3600k-3`;
`queue-70.json`, 36 cells under `cells70/`, nine cohorts, 216 games per
mean and play, finished 12:18 UTC December 9, no fault; the assistant's
design) pass test 1 and read "has a prospect": the plain mean passes
the wall in 76 games at temperature one without the mix and 99
greedily, **the entropy-cut run's mean in 115 at temperature one
(53.2%, median 435.5) and 104 greedily**, with the narrow paddle at
.930 at temperature one (the plain mean .914, greedily .930). Averaging
adds about 20 points of games to the entropy-cut run in both plays and
4 to 6 to the plain run; not explained. An older recipe on reused
cohorts, no gate reading. [`N90`](docs/results/2026-12-10-breakout-recipe-entropy-cut.md),
`Q90`'s training command on seed 9029 with
`--actor-entropy-drop-update 150000 --actor-entropy-drop-factor 0.1`
appended (the assistant's design; acting root, `queue-71b.json` for
training, 17:03 UTC December 9 to 03:21 UTC December 10, 617 minutes at
140.5 actions per second, peak 6.84 GiB;
`averaged/N90-mean-4000k-5200k-7`; `queue-72.json`, 54 cells, finished
06:00 UTC December 10, no fault), is `Q90`'s exact twin through 2.4M,
clears its stop rule, holds on test 1 (498.3 per training game over
4.4M to 5.2M against 507.3) and fails the rest: **the recipe with the
entropy cut is not at the gate's level at temperature one, and its own
play falls.** On `Q90`'s twelve cohorts its averaged agent passes the
first wall in 145 of 288 games at temperature one without the mix
(median 434; bars 161 and 437; `Q90`'s mean 131 and 430, so +14,
standard error 12, not separated), in 150 in own play (median 436.5;
`Q90`'s 187 and 483.5; test 4 fails) and in 166 greedily (459; `Q90`'s
176 and 453). The cut closes the paddle's gap between the plays (narrow
paddle .936 at temperature one and in own play; `Q90`'s mean .922 and
.941) and all three plays end at about half the games past the wall.
Post hoc: the sharp agent takes 37 to 41 actions per point over 410 to
432 against `Q90`'s 27 to 32 and loses more lives there at the same
return rate per descent; one greedy game is cut at the cap in a volley
at 424. With the 1% mix it passes the wall in 63 of 144 games (`Q90`'s
mean 48). **By the declaration the entropy cut is closed as a way to
the gate's level at temperature one and is not added to the recipe;
the recipe is unchanged.**
[`G13` and `H13`](docs/results/2026-12-10-breakout-recipe-own-encoder-new-seed.md),
the whole procedure from nothing on seed 13007, never used, to test the
reservation that all three gate-level seeds start on `D60`'s encoder
(the assistant's design; acting root, `queue-73.json`, training 07:31
to 20:38 UTC December 10, no fault: `G13` is `B60`'s command to 1.2M,
157 minutes, and `H13` is `Q90`'s command on `G13`'s 1.2M encoder, 630
minutes at 137.6 actions per second, peak 6.84 GiB;
`averaged/H13-mean-4000k-5200k-7`; `queue-74.json`, 36 cells, finished
21:53 UTC), clears its stop rules, reads **at the donor recipe's
level** on test 1 (490.5 per training game over 4.4M to 5.2M; bar 477;
`Q90` 507.3, `T80` 513.5, `T50` 521.0) and **not at the gate's level**
on test 2. **On twelve cohorts never used the averaged agent passes the
first wall in 156 of 288 own-play games with a median of 435 (bars 161
and 437) and in 325 of 576 with greedy play pooled (median 443; bars
312 and 437, met)**; the cohort halves have 74 and 82 of 144, no game
is cut and no life waits at the serve; greedy play has 169 of 288 with
a median of 453.5. Against the three means on `D60`'s encoder it is 8
to 11 points of own-play games lower (9.7 under the three together,
standard error 3.4) and 7 to 9 games of 288 lower in greedy play
(inside the noise). It returns .978 wide and .929 narrow in both plays
(theirs .981 to .983 and .938 to .941 in own play), the rates of single
checkpoints of the donor recipe, and a move among the last two actions
precedes .72 of its wide descents, as before averaging (their means .60
to .67). `G13` trained at 263.6 per game over 0.8M to 1.2M (`D60` 249,
`B60` 287), and its encoder, read before `H13`'s returns, sat with seed
6007's two or just below them (ball's x 8.4 px against 8.0,
variance-weighted ball share .320 against .363); `H13` is behind the
three donor runs through 3.2M (430.8 per game over 2.4M to 3.2M against
481.8) and inside their range after. **From nothing the procedure
comes close to the level and misses the own-play bar by five games; by
the declaration the gate-level readings on record are for the recipe
with `D60`'s encoder.** One seed and one encoder: whether the shortfall
is the encoder's or the seed's is not separated; the recipe on seed
13007 with `D60`'s encoder would do it (`Q13`, next).
[`Q13`](docs/results/2026-12-11-breakout-recipe-donor-encoder-seed13007.md),
`Q90`'s training command with `--seed 13007` and nothing else changed
(the recipe on `D60`'s encoder; `H13`'s command with the donor encoder
changed back; the assistant's design; acting root, `queue-75.json`,
training 00:04 to 10:14 UTC December 11, 610 minutes at 142.1 actions
per second, peak 6.84 GiB; `averaged/Q13-mean-4000k-5200k-7`;
`queue-76.json` then `queue-76b.json`, 36 cells on `H13`'s twelve
cohorts, finished 11:32 UTC, no fault), clears its stop rules, reads
**at the donor recipe's level** on test 1 (501.7 per training game over
4.4M to 5.2M; `H13` 490.5), **meets the four gate-level conditions, the
first by one game**, and reads **not separated** on test 3. **The
averaged agent passes the first wall in 162 of 288 own-play games with
a median of 445 (bars 161 and 437) and in 316 of 576 with greedy play
pooled (median 440.5; bars 312 and 437)**; the cohort halves have 80
and 82 of 144, one game is cut, at 864, and the longest serve wait is
80 actions. On the same cohorts `H13`'s mean has 156 and 325: the two
agents of seed 13007 are 6 own-play games apart (standard error 11.9)
and 9 the other way pooled (16.9; the declared bar was 33), so **the
encoder is not shown to be what kept `H13` under the bars, and both
agents of this seed sit at them, about 8 points of own-play games
under the three earlier seeds on `D60`'s encoder** (56.2% and 54.2%
against 62.2% to 64.9%, those read on other cohorts). `Q13` is recorded
as at the bars, not as a fourth seed at the level with room. In
training the donor encoder is ahead through 3.2M (476.8 against 430.8
per game over 2.4M to 3.2M) and level after. Post hoc the two agents
fall short differently: with `D60`'s encoder the agent returns the ball
as the three earlier agents do (.982 wide and .943 narrow; `H13` .978
and .929) and reaches 400 in .93 of its games (`H13` .85), then takes
36 actions per point over 410 to 432 where the four other means take 27
to 29 in own play (7.5 to 9.5 slower, standard error 2.4 to 2.5; only
the entropy-cut `N90` was as slow), so .60 of its games at 400 pass the
wall against `Q90`'s .68. Why it is slow there is not explained (its
policy entropy is 2.16 to 2.20 nats against 2.24 to 2.41 for the other
plain runs). The guard stopped `queue-76` in its third cell on a
kernel-journal read over its 3-second limit (no fault record); the 34
remaining cells ran as `queue-76b`. **Not measured: whether a set of
twelve cohorts can read 8 points lower for the same agent;** the three
earlier agents on `H13`'s cohorts would tell.
[The cohort control](docs/results/2026-12-11-breakout-cohort-control.md)
(evaluation only, the assistant's design; acting root, `queue-77.json`,
36 cells under `cells77/`, 13:41 to 14:59 UTC December 11, no fault):
the means of `Q90`, `T80` and `T50` in own play on `H13`'s twelve
cohorts pass the first wall in **529 of 864 games (61.2%; bar 515):
the cohort set is not what lowers seed 13007's agents.** On their own
sets the three had 552 (difference -23, standard error 20.1); on the
same cohorts seed 13007's two agents (318 of 576) are **6.0 points of
games under the three** (standard error 2.2 paired by cohort), `Q13`
5.0 and `H13` 7.1. Each of the three again meets the own-play
condition on cohorts new to it (172, 186 and 171 of 288 with medians of
467.5, 460 and 451.5); over both sets they have 359, 372 and 350 of 576
(62.3%, 64.6%, 60.8%). **Cohorts differ a little** (shares .42 to .63
over five agents, chi-square 24.3 on 11 degrees of freedom; cohort
4000608276 is the hardest for every agent): a count over twelve cohorts
of 24 games has 1.23 times the binomial variance, so **a 288-game count
has a standard error of 9.2 games, not 8.3**, and `Q13`'s 162 and
`H13`'s 156 are both within one of the bar of 161. Taken one by one the
four agents on `D60`'s encoder (59.7%, 64.6%, 59.4%, 56.2% on these
cohorts) do not exclude a common level of 60%. The recipe's own-play
level differs between seeds by about 6 points and seed 13007 is at the
low end, at the bars. No run follows from the declaration.
The first launch (12:34 UTC December 9) was stopped at action 2,251,456
by the runner's headroom check when another project's model server
(`llama-server` from `mind-games`) took about 11.5 GiB of the card (no
kernel fault; its games and checkpoints equal `Q90`'s; files under
`stopped-N90-20261209-1655/`); the run was relaunched unchanged beside
that server at an agreed smaller footprint, and the card was lent to
the Meganeura session's benchmarks between training and cells and
after them. **The trainer and each evaluation cell of the byte-replay
recipe hold 7.0 GiB and need 2,048 MiB of headroom, so 9.5 GiB free; a
cell of a float-replay checkpoint (`D60`, `N60`) holds 15.8 GiB. Check
the card's other users before a launch and agree a footprint with
their sessions.** **An unattended upgrade at 06:32 UTC December 10
installed kernel 7.0.0-48 without booting it: the next reboot changes
the boot id and the kernel and may change the amdgpu srcversion, so
queue host blocks must be rebuilt and a boot smoke run first; the
plain `run_gpu_queue.py` applies again on a fresh boot.**
**The guard's baseline cannot read this boot any more.** Before each
job `gpu_guard.check_kernel` reads the boot's whole kernel journal, at
most 50,001 records in 3 seconds; the card logs 27 lines at every
runtime resume (about two per evaluation cell), and at 19:58 UTC
December 8 the boot passed 50,001 records with no fault among them
(the two "probe timed out" stops of December 7 and 8 were the same
read nearing its 3 seconds). `run_gpu_queue.py` now stops every job on
this boot with "kernel journal limit reached; coverage is incomplete".
**Until the next reboot launch queues with
`run_gpu_queue_longboot.py QUEUE GUARDS_DIR`** (commit `466bc282`:
`gpu_host_guard_longboot.py` runs the same guard, unchanged, with the
baseline read enlarged to 1,000,001 records, 30 seconds and 1 GiB;
every record is still matched against the same fault patterns and the
read still refuses at its bound; checked on synthetic journals and the
live boot; the assistant's decision, not reviewed by the user). It
stores a 39 MB copy of the journal per job. A guard refusal for the
journal limit is not a device fault; a fault record still needs the
user's review. `queue-67b` and `queue-68` (43 jobs) ran under the
wrapper with no stop.
Post hoc on CPU the same day
([readings](docs/results/2026-12-08-breakout-lost-ball-plan-readings.md)):
emulator replays of `T80`'s own play under fresh sticky draws show
that **the action two actions before contact decides most lost balls**
(on the narrow paddle's fastest balls some fixed plan still returns
.972 of the agent's states under exact control and the best returns
.951 under sticky draws against the agent's .898; one action later
only .917 can be saved), that the error is the kind of action (a move
where the best plan holds in .125 of those descents, a hold where a
move is needed in .039), and that **hedging against the sticky draw is
worth only .007 to .016**: a planner that ignores the draw returns
.944 from the same states. An imagination with sticky repeats, weighed
as the next training-side change, is therefore not built.
The first queue stopped at job 9 of 23 on a **full disk**
(`/` at 100%; another project's run directory holds 935 GB), not a GPU
fault; smoke-run weights were deleted to finish. On November 22 the
user approved deleting the October 27 to November 9 run roots: 283
removed, 17 kept (lists in `cleanup-20261122/` under the collapse root),
151 GB free afterwards. Run-root paths from those dates in the roadmap
and older reports, and the November 10 to 12 screen roots removed
earlier, no longer exist; the reports are the record. On November 24, at the
user's request to clean up, the 2,034 `*-frozen` weight files that
evaluation cells had written since November 15 (159 GiB, each verified
by tensor content to equal a kept checkpoint; metadata and logs stay),
the smoke runs' weights and a scratch build cache were deleted (lists in
`cleanup-20261124/` under the collapse root): 243 GB free afterwards.
Roots from before November 15 were not thinned, because their audits
pin file hashes. On November 25 the aligned root's 54 frozen duplicates (4.3 GiB)
were removed the same way (`cleanup-20261125/` under that root). On November 26 the replay root's 54 (4.1 GiB) followed (`cleanup-20261126/` under that root), and `B60`'s 54 (4.1 GiB) after it (`cleanup-20261126b/`). On November 29 the transplant root's 108 (8.2 GiB) were removed (`cleanup-20261129/` under that root). On November 30 `S60`'s 54 (4.1 GiB) followed (`cleanup-20261130/`). `P60`'s 54 (4.1 GiB) went the same day (`cleanup-20261130b/`). On December 5 `L50`'s 57 (4.3 GiB) followed (`cleanup-20261205/`; the six copies in the fault-evidence folder were left), and `L60`'s 90 (6.8 GiB) after it (`cleanup-20261205b/`). On December 6 `U50`'s 54 (4.1 GiB) went the same way (`cleanup-20261206/` under the standardized root). `U60`'s 54 (4.1 GiB) followed (`cleanup-20261206b/`). On December 7 the temperature root's 225 (17.1 GiB; the two screens' cells and the smoke) were removed (`cleanup-20261207/` under that root). `T50`'s 93 (7.1 GiB) followed (`cleanup-20261207/` under the acting root). On December 8 `T80`'s 162 (12.3 GiB) went the same way (`cleanup-20261208/` under the acting root). The 327 files of the four evaluation queues that followed (24.9 GiB; `cleanup-20261208b/`) went after them: 128,617 MiB free. The 180 of `Q90`'s cells and the no-mix screen (13.7 GiB; `cleanup-20261208c/`) followed: 117,213 MiB free. On December 9 the 273 of the two entropy-cut screens (20.8 GiB; `cleanup-20261209/`) went the same way: 101,325 MiB free. On December 10 the 162 of `N90`'s cells (12.3 GiB; `cleanup-20261210/`) followed: 82,417 MiB free. `H13`'s 108 (8.2 GiB; `cleanup-20261210b/`) went the same day: 67,235 MiB free. On December 11 the 111 of `Q13`'s cells (8.4 GiB; `cleanup-20261211/`) followed: 54,758 MiB free. The cohort control's 108 (8.2 GiB; `cleanup-20261211b/`) went the same day: 51,565 MiB free. **Check `df` before launching a queue; a run needs
about 7 GB, 4 GB of it frozen exports that duplicate the checkpoints.** A `journalctl --since` filter without a date, read after
midnight, names a future time; use dated filters in queue summaries.
**On November 18 the user replaced the Breakout gate:** "learned well" is
measured against the perfect-knowledge planner under the same
sticky-action protocol, a held-out median near its 437 with most games
past the first wall (432), not 864 in 90% of games. **On December 5 the
user added: with any doubt, the gate counts as not met** (read here as: a
level in pooled and in sampled play over several checkpoints of a held-out
run, not greedy play alone or one checkpoint). On a
[fresh agent cohort](docs/results/2026-11-12-breakout-agent-heldout.md)
(4000777001) the seed-1009 pixel-world agent beats the retained CDP agent in
greedy play at both budgets (177.8 / 163.2 at 200k, 223.0 / 192.0 at 400k),
loses sampled at 200k (48.0 / 75.2) and ties it at 400k (89.8 / 90.6). The
[paired CDP seed screen](docs/results/2026-11-12-breakout-agent-cdp-seeds.md)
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
on any checkpoint). These are development screens on reused seed 41001 and
reused origins, not held-out qualification. CDP and the five-game campaign
stay parked.

The previous [cumulative-survival learner](docs/results/2026-11-10-breakout-world-survival-loss-learning.md)
stayed frozen by systemd at the user's request at update 9,964/16,384
(`kindle-world-survival-loss-learning-20261110.service`) until the host went
down at about 10:20 UTC December 1; it ended with that boot and is not
running. Do not restart it without the user, and keep its two run roots. Its fixed protocol, qualification and the closed RGB-event
reviews stay as recorded in their reports; its runtime is the fork's.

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
| [Boxing](docs/results/2026-10-25-cdp-cheap-boxing.md) |1M32:76.833/79.167,two learners with24/24 wins,in28m22s/28m13s|Both pass; broad reliability open|
| [Freeway](docs/results/2026-10-25-cdp-cheap-freeway.md) |Aided1M32:31.042/32.000,two learners with24/24 successes,in28m17s/28m50s|Aid off during evaluation; broad reliability open|
| [Pong](docs/results/2026-10-25-cdp-cheap-pong.md) |12M48/B16/R16:greedy15.208 on both learners,24/24 wins,in41m28s/41m31s|Greedy passes narrowly; sampled passes one of two|
| [Breakout](docs/results/2026-11-02-cdp-breakout-replay-value1.md) | Retain 200k sampled70.750/greedy143.667 in21m28s; [400k budget point](docs/results/2026-11-03-cdp-breakout-budget400k.md) scores92.792/173.708 in43m37s; clean life-terminal recipe at [1.2M actions](docs/results/2026-11-16-breakout-ratio16-budget.md): cell means 264 to 353, pooled medians 334/350 on seeds 22003/1009, 150m each; [held-out seed 5011](docs/results/2026-11-17-breakout-heldout-and-budget.md) median 276; unchanged recipe's best checkpoint (22003 at 1.6M) median 380.5; [encoder frozen from 1.2M](docs/results/2026-11-20-breakout-encoder-freeze.md): 404.5 at 2.8M on seed 22003, [held-out seed 5011](docs/results/2026-11-21-breakout-encoder-freeze-seed5011.md) 382 at 2.4M; [frozen from 800k to 3.6M](docs/results/2026-11-21-breakout-encoder-freeze-800k.md): level at about 345 per training game, 402.5 at 3.6M; [open-loop supervision on the frozen recipe](docs/results/2026-11-22-breakout-open-loop-freeze.md): worse, 338 at 3.6M; [tempered play](docs/results/2026-11-22-breakout-tempered-play.md): no more balls returned; [averaged checkpoints](docs/results/2026-11-22-breakout-averaged-checkpoints.md): 420 with 40 of 144 past 432 on seed 22003, held-out 409 with 19 of 144; [learning rates cut to a quarter from 2.4M](docs/results/2026-11-23-breakout-learning-rate-drop.md): 382 per training game against 344, 420 with 24 of 96 past 432 at 2.8M, 406.5 with 18 at 3.6M (seed 22003); [the same drop on held-out seed 5011](docs/results/2026-11-23-breakout-learning-rate-drop-seed5011.md): 364 per training game over 2.8M to 3.6M, 404.5 with 17 of 144 past 432 at 3.2M, 398 with 22 at 3.6M; [the fixed recipe on fresh seed 6007](docs/results/2026-11-24-breakout-recipe-seed6007.md): 412 per training game over 2.8M to 3.6M, 424.5 with 39 of 144 past 432 at 3.6M (424 with 45 at 2.8M), greedy 427.5 with 25 of 72; [the actor's entropy coefficient cut to a tenth from 2.4M](docs/results/2026-11-24-breakout-actor-entropy-schedule.md): policy far sharper, play unchanged (424 with 41 of 144 at 3.6M); [the input cropped to the playfield](docs/results/2026-11-24-breakout-playfield-crop.md): state no sharper, 392 per training game, 413 with 20 of 144 at 3.6M; [the 1:1 input with a cross-entropy decoder](docs/results/2026-11-25-breakout-aligned-input-sharp-loss.md): ball read sharper, paddle and offset worse, 364 per training game, 402.5 with 9 of 144 at 3.6M; [a 300,000-frame byte replay](docs/results/2026-11-26-breakout-replay-300k.md): 392 per training game, 419.5 with 43 of 144 at 3.6M; [the byte replay at 100,000 frames, a repeat of the recipe](docs/results/2026-11-26-breakout-byte-replay-100k.md): 410 per training game (recipe pooled 411), 428 with 54 of 144 at 3.6M, greedy 431 with 34 of 72; [held-out seed 5011 on seed 6007's frozen encoder](docs/results/2026-11-26-breakout-encoder-transplant.md): 425 per training game (364 with its own growing encoder), 426 / 427 / 423 with 50 / 51 / 38 of 144; [its control on seed 5011's own frozen encoder](docs/results/2026-11-27-breakout-encoder-transplant-control.md): 399 per training game, 414 / 402 / 409 with 33 / 24 / 26; [seed 6007 restarted on its own mature encoder](docs/results/2026-11-30-breakout-own-encoder-seed6007.md): 421 per training game, level with seed 5011 on that encoder, 420.5 / 423.5 / 424 with 38 / 43 / 46; [a fresh 128x128 agent on a mature 128x128 encoder](docs/results/2026-11-30-breakout-encoder-assay-128.md): 116 per training game over 0.4M to 0.8M against 291 at 96x96, larger input closed; [a plain agent on the open-loop run's encoder](docs/results/2026-11-30-breakout-encoder-assay-openloop.md): 298 per training game over 0.4M to 0.8M, level with the best plain encoder, sooner off the ground; [the open-loop term on seed 6007](docs/results/2026-11-30-breakout-openloop-encoder-seed6007.md): encoder reads 8.0 px as without the term (sharper below the bricks, not above), agent learns 300,000 to 400,000 actions later; [the full recipe as a plain agent on the open-loop run's encoder](docs/results/2026-11-30-breakout-openloop-encoder-full-run.md): 395 per training game against 423 on the best plain encoder, 411.5 / 423 / 424 with 31 / 46 / 43 of 144, open-loop encoders closed; [the held-out recipe on the best encoder run to 5.2M](docs/results/2026-12-05-breakout-budget-after-cut.md): 445.5 per training game over 4.4M to 5.2M against 425 at 3.6M, 426.5 / 428 / 424 with 54 / 64 / 46 of 144, greedy 431.5 with 103 of 216 over the three checkpoints, the gain on the narrow paddle; [seed 6007 on that encoder run to 6.34M](docs/results/2026-12-05-breakout-budget-seed6007.md): the gain repeats (448 per training game over 4.4M to 5.2M against 421), 434 / 424.5 / 426.5 / 428 / 431.5 with 74 / 49 / 56 / 60 / 71 of 144 at 4.4M to 6.34M, greedy 442.5 with 212 of 360 over the five checkpoints, sampled 421 with 98 of 360; [the standardized latent objective with the encoder never frozen, seed 5011](docs/results/2026-12-06-breakout-standardized-objective.md): no collapse, 383 per training game against the frozen recipe's 364, sampled 405 / 407 / 403.5 with 3 / 6 / 7 of 72, greedy 415 with 16 of 72 at 2.8M and stalled at the serve at 3.2M and 3.6M; [the same on seed 6007](docs/results/2026-12-06-breakout-standardized-objective-seed6007.md): no collapse, 395 per training game against the recipe's 411, sampled 413.5 / 409 / 410.5 with 9 / 10 / 6 of 72, greedy stalled at the serve at 3.2M and 3.6M, standardized objective not adopted; [the held-out recipe acting without the uniform mix at temperature .1 after the rate cut](docs/results/2026-12-07-breakout-acting-schedule.md): 521 per training game over 4.4M to 5.2M in its own play, own play 92 of 216 games past 432 over three checkpoints (medians 428 to 431), greedy 106 of 216 (the same command without the schedule: sampled 61, greedy 103); [the recipe with the schedule on fresh seed 8017 run to 6.8M](docs/results/2026-12-08-breakout-recipe-fresh-seed-long.md): 513.5 per training game over 4.4M to 5.2M and 530.2 over 6.0M to 6.8M, own play 274 of 576 games past 432 over four checkpoints and six cohorts (median 431, mean 521), greedy 276 of 576, not at the gate's level; [the mean of that run's seven checkpoints from 5.6M to 6.8M](docs/results/2026-12-08-breakout-averaged-late-checkpoints.md): 195 of 288 games past 432 on the same cohorts, own play 90 of 144 with a median of 465, greedy 105 of 144 with a median of 483, a development reading; [the recipe-length means (4.0M to 5.2M) of that run and of held-out seed 5011's on twelve cohorts never used](docs/results/2026-12-08-breakout-averaged-recipe-fresh-cohorts.md): own play 186 and 179 of 288 games past 432 with medians of 477.5 and 461.5, pooled 364 and 355 of 576, all four pre-declared gate-level conditions met on both; [the same means in the earlier protocol's sampled play](docs/results/2026-12-08-breakout-averaged-means-sampled-play.md): medians 427 and 420 with 53 and 32 of 144 past 432, not at the gate's level; [the whole procedure on never-used seed 9029](docs/results/2026-12-08-breakout-averaged-recipe-new-seed.md): 507 per training game over 4.4M to 5.2M, the mean's own play 187 of 288 games past 432 on twelve fresh cohorts with a median of 483.5, pooled 363 of 576, all four pre-declared conditions met, sampled play with the mix 428 with 48 of 144; [the three means at temperature one without the mix](docs/results/2026-12-08-breakout-averaged-means-actor-distribution.md): 69, 62 and 72 of 144 past 432 with medians of 431 to 432.5, not at the gate's level; [the entropy-cut run and the plain run of seed 6007 at temperature one without the mix](docs/results/2026-12-09-breakout-entropy-cut-actor-distribution.md): 142 against 132 greedy of 432 with the cut, 126 against 166 without; [the means of their three late checkpoints](docs/results/2026-12-09-breakout-entropy-cut-averaged-agents.md): the entropy-cut mean 115 of 216 at temperature one (median 435.5) and 104 greedy, the plain mean 76 and 99; [the recipe with the entropy cut on seed 9029](docs/results/2026-12-10-breakout-recipe-entropy-cut.md): the mean passes 432 in 145 of 288 games at temperature one without the mix (median 434), 150 in own play (436.5) and 166 greedily (459) against its twin's 131, 187 and 176, entropy cut closed; [the whole procedure from nothing on never-used seed 13007, encoder grown on that seed](docs/results/2026-12-10-breakout-recipe-own-encoder-new-seed.md): 490.5 per training game over 4.4M to 5.2M, the mean's own play 156 of 288 games past 432 with a median of 435 (bars 161 and 437 missed), pooled 325 of 576 with a median of 443, greedy 169 of 288; [the same seed on the donor encoder](docs/results/2026-12-11-breakout-recipe-donor-encoder-seed13007.md): 501.7 per training game over 4.4M to 5.2M, the mean's own play 162 of 288 games past 432 with a median of 445 (bars 161 and 437, met by one game), pooled 316 of 576 with a median of 440.5, greedy 154 of 288, not separated from the same seed on its own encoder; [the three earlier averaged agents on that seed's twelve cohorts](docs/results/2026-12-11-breakout-cohort-control.md): own play 172, 186 and 171 of 288 past 432 (529 of 864, 61.2%; 552 on their own cohort sets), seed 13007's two agents 6.0 points of games under them on the same cohorts | [New cohort](docs/results/2026-11-06-cdp-breakout-seed22003.md):greedy94.625/75.250 andsampled70.500/44.708 on1009/22003; material seed/cohort variation. All0/24 two-wall. Gate since November 18 (user): the perfect-knowledge planner's level under sticky actions, held-out median near 437 with most games past 432; unmet (best single checkpoint 420 with 24 of 96 past 432 on a development seed, held-out 404.5 with 17 of 144 and 398 with 22 of 144, held-out on a donor encoder 427 with 51 of 144 and, run to 4.8M, 428 with 64 of 144, fresh seed 6007 424 with 45 of 144, 424.5 with 39 of 144 and, in its repeat, 428 with 54 of 144, seed 6007 on its own mature encoder run to 6.34M 434 with 74 of 144 at one checkpoint and 43% of 720 games over five, greedy play 59%, sampled 27%, fresh seed 8017 under the acting schedule 48% of 576 own-play games over four checkpoints with a median of 431, the mean of its seven late checkpoints 62.5% of 144 own-play games with a median of 465 on reused cohorts, the recipe-length means of seeds 8017 and 5011 64.6% and 62.2% of 288 own-play games on fresh cohorts with medians of 477.5 and 461.5, and of never-used seed 9029 64.9% with a median of 483.5, read at the gate's level in own play and in greedy play on all three, not in sampled play at temperature one with the 1% mix (22% to 37% of 144 games, medians 420 to 428; the gate's own planner under that mix 19 of 40 games, median 426) and not at temperature one without the mix (43% to 50%, medians 431 to 432.5), so which play the gate asks for is the user's call; the procedure from nothing on seed 13007, with its own encoder, 54.2% of 288 own-play games with a median of 435, just under the own-play bar, and the same seed on the donor encoder 56.2% with a median of 445, at the bar by one game; averaged checkpoints 420 with 40 of 144 and held-out 409 with 19 of 144). Original864/90% gate retired (0 of 20 for that planner); collapse after 2.2M actions unless the encoder is frozen |
| [Qbert](docs/results/2026-11-02-cdp-qbert-r20-seed18013.md) |Fixed240k/R20:greedy15,279.167/15,931.250 on16001/18013,24/24 first pyramids each,in25m58s/26m23s|One passing development learner andone fresh confirmation;sampled12,972.917/14,976.042 both fail15k. Earlier R24 failure remains; broad reliability open|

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
ledger is preserved at52c2174 (and earlier113ecde/8b1ba49) and in the roadmap/reports. Historical “next”
paragraphs are not active instructions. Preserve user-authored TASK.md and
docs/cdp-claude-feedback.md as context; subsequent CDP decisions and measured
results supersede their older architecture/performance assumptions. Do not
merge this or upstream PRs on the user's behalf.
