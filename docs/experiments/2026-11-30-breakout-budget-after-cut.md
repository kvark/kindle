# The held-out recipe run to 5.2M actions: is the level still rising at 3.6M?

Declared 19:19 UTC November 30, before launch. The assistant's design;
the user was not asked. The gate, the play mode it reads and the
direction after the failed precision route remain the user's.

## Why

Every way to a better encoder tried on November 30 is closed
([`P60`](../results/2026-11-30-breakout-openloop-encoder-full-run.md)),
and the gate is not met. One property of the fixed recipe has not been
measured since the rate cut and the mature start were added: whether
3.6M actions is where it stops.

- Budget was closed on the recipe before the cut: `E22`, at the full
  rate, was level from 2.4M to 3.6M. After the cut the learner moves a
  third as far per action, so the same learning takes longer.
- **The evidence that it is still rising is weak, and mixed.** The
  slope of the training return over 2.8M to 3.6M is +16.7 and +14.3
  per 400,000 actions for the two plain agents on `D60`'s encoder
  (`S60`, `X50`; together +15.6, standard error 8.1), and their last
  400,000 actions are their best (436.4 and 429.2). Over all ten full
  runs with the cut the slope is +3.2 (standard error 3.2; six up,
  four down; `analysis/late-slope.txt` in the root).
- The states that decide whether a game passes the first wall (few
  bricks left, narrow paddle, fast ball) are met only late in good
  games, so they are the part of the game the learner has seen least.

The run costs about ten hours. It either adds a lever (the recipe's
length) or closes budget for the fixed recipe as it was closed without
the cut. `AGENTS.md` rules out unchanged long extensions; this is a
fresh run under its own declaration with a test set in advance, not a
continuation started because a run happened to end.

## Run

`L50`: [`X50`](../results/2026-11-26-breakout-encoder-transplant.md)'s
queue (held-out seed 5011 as a fresh plain agent on `D60`'s frozen
encoder, byte replay, rate cut from update 150,000) with `--steps
5200000` instead of 3,600,000 and nothing else changed, and its twenty
cells moved to the last three checkpoints: matched evaluation on three
cohorts at 4.4M, 4.8M and 5.2M, own-play dump and reset probe at 5.2M.
Root `/x/Temp/kindle-breakout-transplant-20261126` (the pinned runner;
`make_extension_queue.py`, `queue-51.json`, guards `guards-51`, unit
`kindle-breakout-budget5011-20261130`, run directory
`L50-cdp-life-ratio16-96-encoderD60-freeze1-lrdrop150k-5200k-s5011`).
The review file is the one of 20:44 UTC November 24 (same boot, no
fault since). About 9.7 hours of training at 148 actions per second
and 20 minutes of cells.

A transplanted run repeats from its command (`P60` equals `Z60` game
for game through 0.8M), so the run should be `X50` again through 3.6M
and everything after is new.

## Checks

All 21 jobs complete; the kernel log; the header (transplant of 12
tensors, byte replay, freeze from update 1); the encoder equals the
donor's in every checkpoint read; no training game cut;
`truncated_episodes` in every cell. **Twin check:** the training games
through 3.6M equal `X50`'s in step, return and length. If they do not,
the first 3.6M is read as a second sample of `X50` and the test below
uses this run's own 2.8M to 3.6M stretch as the reference.

## Test

Return per training game over 4.4M to 5.2M against `X50`'s 425.1 over
2.8M to 3.6M (292 games, standard error 6.9; the difference of two
such stretches has a standard error near 9.8).

| Band | Return per game, 4.4M to 5.2M | Reading |
|---|---|---|
| Rising | 445 or more (two standard errors above) | The recipe's length is a lever. Next, declared separately: where it stops, and the same length on seed 6007. |
| Suggestive | 435 to 445 | Not shown. The four new 400k stretches are reported; no further run from this declaration. |
| Level | 405 to 435 | 3.6M is where the fixed recipe stops, on this encoder too. Budget is closed. |
| Falling | below 405 | The learner declines late; 3.6M stays and later checkpoints are worse. |

Observations, not tests: the four 400k stretches after 3.6M and the
slope over them; play pooled over 144 games at 4.4M, 4.8M and 5.2M
against `X50`'s 426 / 427 / 423 with 50 / 51 / 38 past 432, sampled
and greedy separately (greedy 428 / 429.5 / 425 with 30 / 35 / 21 of
72); return rates on the wide and narrow paddle (`X50` .972 and .897
sampled, .978 and .923 greedy); serve stalls; latent loss, KL and
policy entropy after 3.6M. **Gate-level reading, flagged for the user
if it occurs:** a checkpoint whose 144 games pool to a median of 430
or more with 72 or more past 432. One checkpoint of three meeting it
is not evidence of a level
([`B60`](../results/2026-11-26-breakout-byte-replay-100k.md): single
checkpoints span 25 to 54 of 144).

## Predictions

Rising: two in ten. Suggestive or better: four in ten. Falling: one in
ten.

## Limits

- One run on one seed; its reference stretch is the same run's earlier
  self, so a slow drift of the games met (not of the learner) would
  read as a change of level.
- The reason for the run leans on two runs chosen after seeing their
  slopes; the ten-run slope does not differ from zero.
- A held-out seed on a development seed's encoder; the cohorts are the
  three used throughout.

## Amendment, 05:10 UTC December 1: evaluation on llvmpipe

Training finished at 05:04 UTC December 1 (5.2M actions, no fault). A
**seventh GPU kernel fault** (ring timeout, mode-1 reset, VRAM lost;
again a frozen-inference job) stopped the queue at 05:06 UTC in its
third evaluation cell, with 3 of 21 jobs complete (training and the
two cells of cohort 313131 at 5.2M). Evidence is in
`gpu-fault-20261201-0506/` under the run root; the nine new fault
records are not covered by the review of November 24, so **no GPU job
runs until the user reviews them.**

The declared test reads the training log and is not affected. The 16
unrun cells, then the dump and the probe at 5.2M, run on Mesa's
llvmpipe instead (`make_llvmpipe_cells51.py` writes
`run_llvmpipe_cells51.sh`; the queue's commands with only the output
paths moved under the run's `llvmpipe/` directory and the Vulkan
driver changed; one job at a time in a memory-capped unit, about an
hour per cell), in the order 5.2M, 4.8M, 4.4M, dump, probe. Four
paired cells did not distinguish llvmpipe from the card on November
16. If the user's review allows the card first, the unit is stopped
and the jobs it has not finished run there under a new queue file.
The stopped cell's partial output is kept in the fault folder and is
not read.

## Amendment, 01:45 UTC December 5: a new boot, the rest on the card

The llvmpipe unit finished two cells (cohort 777001 at 5.2M, sampled
and greedy, 104 and 150 minutes) and was in its third when **the host
went down at about 10:20 UTC December 1** with no shutdown record in
the journal (cause not known; no kernel GPU record after 05:07 UTC).
It came back at 16:51 UTC December 2 on kernel 7.0.0-44 (before:
7.0.0-38), which carries a new build of the amdgpu module (srcversion
`33F1433450E7B3F0972D7EC`, before `9BDBC866F55BF296F1B7FA2`); Mesa
(26.0.8), the extension and the runner are unchanged. The frozen
survival learner and every other job ended with the old boot.

The seventh fault's records were not reviewed by the user; they belong
to the boot that ended. On December 5 the user's instruction was to
continue. This boot's kernel journal holds no GPU fault record, so GPU
jobs run under the plain host guard (`run_gpu_queue.py`, no review
file); any fault record on this boot stops them and goes to the user.

Order, each step launched by hand:

1. `queue-52-boot-smoke.json` (`make_boot_smoke52.py`): the
   16,384-action training smoke `smoke-d60` of November 26 into a new
   directory, and `L50`'s first cell (5.2M, cohort 313131, sampled)
   into `boot-check/`. Passing: the smoke's training log equals
   `smoke-d60`'s in every reported number and its final tensors are
   identical. The repeated cell is an observation (whether a frozen
   cell repeats game for game on the card is not known); it is not
   pooled with anything.
2. `queue-51b.json`: the 16 jobs of `queue-51` not yet done (14 cells,
   the dump, the probe), unchanged but for the host block. The two
   llvmpipe cells stand for their cohort at 5.2M; the third, partial
   llvmpipe output is moved aside and not read.

If the smoke does not reproduce, step 2 still runs (frozen play does
not need a twin) and the difference is reported; training runs that
lean on twins of earlier runs would then need their references rerun.
