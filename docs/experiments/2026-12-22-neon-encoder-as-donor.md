# 2026-12-22 — `K27`: is the live run's encoder the gap?

## Why
Live-encoder agents (`N24`, `N27`) lose 1.94 to 1.95 lives per 1,000 actions
between 300 and 431 points in sampled play; `E15`/`E17`, on `D60`'s frozen
encoder, 1.64 and 1.67. Settling late does not close it
([arms](../results/2026-12-22-neon-late-phase-arms.md)). Three causes remain:
the training code changed on December 16 to 19, what the live objective
teaches the encoder, or learning world and actor while the encoder moves.

**The code is mostly cleared by a smoke** (`queue-30a`, December 22;
`compare30.py`, `curves30.py`). `E17`'s stored sampled cell repeats game for
game on the current build. `E15`'s 32,768-action smoke starts identically; at
the first update only the continuation target (1 for .997, with the discount
now applied outside the head) and a constant .3% in the behavior-loss weight
differ. The return normalizer's bias correction is under 1% after 500 updates.
The paths then separate, and the new one's KL, entropy and reward lie at or
near the range of four other runs of the old build over the same actions. A
10-hour run for the code alone is therefore replaced by one that tests the
encoder too.

## Run (`queue-30-K27.json`, root `/x/Temp/kindle-neon-20261216`)
`E17`'s training command, seed 17011, 5.2M actions, on the current build
(`65052a66`, driver `atari_vector_neon6.py`), with **one argument changed**:
the transplanted, frozen encoder is `N27`'s from its 6.4M checkpoint (raw
weights) in place of `D60`'s. World, actor and critic start fresh. The agent
is the mean of the seven checkpoints from 4.0M to 5.2M, read in sampled play
(temperature one, no mix, `--life-loss-reset`) on `E17`'s twelve cohorts.
About 10 hours, then 13 minutes of cells in a second queue.

After launch the initial checkpoint's encoder is compared with `N27`'s
tensor by tensor; a mismatch stops the run.

## Tests
Reference `E17` on the same cohorts: 1.67 ± .06, 172 of 288 past 432.

1. **`N27`'s encoder carries the level** if the late-wall loss rate is **1.77
   or less** and at least 142 games pass the wall (30 under `E17`, the spread
   of single means). Then code and encoder content are both cleared, and the
   cost lies in learning on a moving encoder. The next lever restarts world
   and actor on the run's own live encoder within one run.
2. **The encoder (or, less likely, the code) is the gap** at **1.86 or more**.
   The next lever changes what the encoder is taught.
3. Between, or a low rate with fewer games: undecided.

Secondary, not deciding: the raw agent's late-wall loss rate in training over
4.4M to 5.2M, directly comparable with the six `D60` runs (1.76 to 2.00) and
`H13` (2.12).

## Predictions
Carries the level 45%, does not 35%, undecided 20%.

## Limits
One seed and cohorts already used. The donor and the freeze rule this agent
out for `NEON-PLAN.md`'s gate whatever it reads: it is a diagnosis. `N27`'s
encoder had 6.4M actions of training and `D60`'s 1.2M.
