# Does the longer run's gain repeat on seed 6007, and where does the rise stop? The recipe on its own mature encoder run to 6.8M actions

Declared 02:26 UTC December 5, before launch. The assistant's design;
the user was not asked (their instruction on December 5 was to
continue).

## Why

[`L50`](../results/2026-12-05-breakout-budget-after-cut.md), the
held-out recipe on `D60`'s encoder run from 3.6M to 5.2M actions,
landed in its "rising" band by half a point: 445.5 per training game
over 4.4M to 5.2M against 425.1 over 2.8M to 3.6M (difference 20.4,
standard error 11.2), with the frozen cells pointing the same way (164
of 432 games past the wall against 139) and the gain on the narrow
paddle. Its declaration named what follows, to be declared separately:
the same length on seed 6007, and where the rise stops. One result at
1.8 standard errors, run because two curves looked like rising, needs
its repeat before the recipe's length is changed; and if the gain is
real, how far it goes is what decides whether length can reach the
gate.

## Run

`L60`: [`S60`](../results/2026-11-30-breakout-own-encoder-seed6007.md)'s
queue (`queue-46.json`: the fixed recipe as a fresh plain agent on
seed 6007 on `D60`'s frozen encoder, byte replay, learning rates cut to
a quarter from update 150,000) with `--steps 6800000` and nothing else
changed. `S60`'s twenty cells are placed twice: at 4.4M, 4.8M and 5.2M
(where `L50` was read, with the dump and the probe at 5.2M) and at
6.0M, 6.4M and 6.8M (dump and probe at 6.8M). Root
`/x/Temp/kindle-breakout-transplant-20261126`,
`make_extension_queue2.py L60 queue-46.json S60-… 6800000 queue-53.json`
(41 jobs; the builder asserts that the only difference from `S60`'s
training command is the step count and that each cell differs from
`S60`'s only in the run name and checkpoint number), guards
`guards-53`, the plain host guard (this boot has no fault record).
About 12.8 hours of training at 148 actions per second, then about 40
minutes of cells; peak memory 6.84 GiB as before.

## Checks

- **Twin:** the training games through 3.6M equal `S60`'s (1,823
  games) in step, return and length. The boot of December 2 reproduced
  an earlier smoke bit for bit, so this is expected. If it fails, the
  first 3.6M is a second sample of `S60` and test 1 uses this run's own
  2.8M to 3.6M stretch as the reference.
- The header records the transplant (12 tensors), the byte replay, the
  freeze from update 1 and seed 6007; the encoder equals `D60`'s in the
  checkpoints checked.
- No training game cut; `truncated_episodes` read in every one of the
  36 cells (`S60`'s greedy play at 3.6M stalled at the serve, six games
  cut), and sampled play read separately.
- 41 of 41 jobs; no kernel fault record on this boot. A fault stops
  the queue and goes to the user.

## Test 1: does the gain repeat?

Return per training game over 4.4M to 5.2M against the same run's
2.8M to 3.6M, which is `S60`'s 420.8 (297 games, standard error 6.5)
if the twin check holds. The difference of two such stretches has a
standard error near 11; the mean of this gain and `L50`'s 20.4 has
one near 7.8.

| Band | Return per game, 4.4M to 5.2M | Reading |
|---|---|---|
| Repeats | 432 or more (gain 11 or more; two-seed mean gain 16 or more, two standard errors) | Length after the rate cut is a lever on both seeds. The recipe's length is raised to 5.2M at least, and test 2 says whether further. |
| Not settled | 421 to 432 | A gain on this seed too small to tell from none. The two-seed mean (10 to 16) is reported; the recipe's length is not changed on this evidence. |
| Does not repeat | below 421 | No gain on this seed. `L50`'s was noise or the seed's; 3.6M stays, and budget is closed. |

## Test 2: where does the rise stop?

Read on this run alone, whatever test 1 says: the slope of the
training return on the action count over 4.4M to 6.8M, per 400,000
actions (six stretches; `L50`'s slope over six stretches had a standard
error of 2.5).

| Band | Slope per 400k, 4.4M to 6.8M | Reading |
|---|---|---|
| Still rising | 5 or more | The learner improves past 5.2M at `L50`'s rate. A longer run is declared separately, with its length set from where 6.0M to 6.8M stands against the gate. |
| Unclear | 2.5 to 5 | Reported; no longer run from this declaration. |
| Level | -2.5 to 2.5 | The rise ends by about 5.2M; the recipe's useful length is what test 1 gave. |
| Falling | below -2.5 | Later checkpoints are worse; the length stays at or below 5.2M. |

Reported beside it: the level over 6.0M to 6.8M against the run's own
4.4M to 5.2M, and the eight 400k stretches after 3.6M.

## Observations, not tests

- Play at the six checkpoints, 144 games each, sampled and greedy
  separately; the three checkpoints of each group pooled (432 games)
  against `S60`'s 127 past 432 (29.4%; sampled 41 of 216, greedy 86 of
  216) and `L50`'s 164 (38.0%; sampled 61, greedy 103).
- Balls returned on the narrow and wide paddle against `S60`'s .886
  and .967 sampled, .919 and .973 greedy; `L50`'s gain was on the
  narrow paddle (.909 and .931 against `X50`'s .897 and .923).
- Lives lost per 1,000 actions and points per action by stretch;
  serve delays; latent loss, KL and policy entropy.
- **Gate-level reading, flagged for the user if it occurs:** a
  checkpoint whose 144 games pool to a median of 430 or more with 72
  or more past 432, or a group of three checkpoints with half of its
  432 games past 432. Greedy play alone at that level is reported as
  such; which mode the gate reads is the user's call. One checkpoint
  of six meeting it is not evidence of a level.

## Predictions

Test 1: repeats five in ten, does not repeat two in ten. Test 2: still
rising three in ten, level four in ten, falling one in ten. A
gate-level group of three checkpoints: one in ten.

## Limits

- Seed 6007 is the encoder's own seed and a development seed; the
  held-out evidence stays `L50`'s.
- The reference stretch is the same run's earlier self, as in `L50`.
- Test 1's bands lean on `L50`, which was followed up because it
  passed: the two-seed mean is biased upward by that selection, which
  is why the band is stated on this seed's own gain.
- One run; two tests read on overlapping games (4.4M to 5.2M is in
  both).

## Amendment, 17:56 UTC December 5: the run will be cut short of 6.8M

Written while training is still running, at about action 5.5M. What
had been read by then: the training log through action 5,490,600
(test 1's window is complete: 448.4 per game over 4.4M to 5.2M; the
stretch from 5.2M to 5.49M stands at 427.5), and the twin check (all
1,823 games through 3.6M equal `S60`'s). Nothing after 5.49M and no
cell had been read.

**What happened.** The user asked for the card twice, and the unit was
frozen from 04:03:50 to 06:15:49 UTC and from 16:04:44 to 17:54:32 UTC
(4 hours 2 minutes in all). The host guard's limit for the training
job is 62,000 seconds of wall-clock time from its start, which a
freeze does not stop, so the guard will end training at 19:40:32 UTC.
The trainer also runs at 131 to 135 actions per second on this boot,
not the 148 this declaration assumed. At that pace training reaches
about action 6.34M: the checkpoints at 6.4M and 6.8M will not be
written, and the queue will stop on the failed training job with no
cell run. A stop by the time limit is not a device fault; the kernel
log is checked before anything else runs.

**What is read instead.**

- **Test 1** is unchanged; its window is complete.
- **Test 2** is read on the slope of the training return over 4.4M to
  the last action trained (about 6.34M, a window of 1.94M instead of
  2.4M), per 400,000 actions, with the same four bands. Its standard
  error will be near 3.4 instead of 2.5, wider than a band, so the
  band is reported with the standard error beside it and a slope
  within one standard error of a band edge is called unresolved
  between the two bands.
- Beside it: the level over the last 800,000 actions trained (about
  5.54M to 6.34M, none of it read yet) against the run's own 4.4M to
  5.2M, and the 400k stretches after 3.6M (the last one partial).
- **Cells:** the eighteen cells at 4.4M, 4.8M and 5.2M with the dump
  and probe at 5.2M, as declared, and the six cells at 6.0M. The cells
  at 6.4M and 6.8M do not exist. The dump and probe declared for 6.8M
  are taken at 6.0M, the last checkpoint written. The late group is
  one checkpoint of three, so only the single-checkpoint flag can
  apply to it, and one checkpoint is not evidence of a level.
- They run as `queue-53b.json` (`make_remaining_queue53b.py`: the 26
  jobs of `queue-53.json` for those four checkpoints, unchanged, and
  the 6.8M dump and probe jobs with the checkpoint number changed to
  6000000; 28 jobs, guards `guards-53b`), launched by hand after
  training has ended and the kernel log has been checked.

No rerun to 6.8M is declared here. A rerun would repeat this run
exactly through the action where it was stopped and take about 14
hours.

## Second amendment, 19:42 UTC December 5: a last checkpoint exists

Written after training ended and before any cell was launched. Read
since the first amendment: the last action and the last three lines of
the training log (a loss report, the checkpoint record and the end
record); no training return after 5.49M and no cell.

The guard stopped training at 19:40:32 UTC for its time limit ("job
time budget exceeded"; the kernel log has no fault record). The
trainer ended cleanly on that signal and **wrote a final checkpoint at
action 6,343,176**, which the first amendment did not expect: the
6.4M and 6.8M checkpoints do not exist, but the last weights do.

What changes against the first amendment:

- The six cells declared for 6.8M are run at 6,343,176 (the checkpoint
  number changed, nothing else), beside the six at 6.0M. The late
  group is then two checkpoints, 288 games, not the declared three;
  the three-checkpoint flag cannot apply to it.
- The dump and probe declared for the final checkpoint are taken at
  6,343,176, not at 6.0M: the first amendment chose 6.0M only because
  it was expected to be the last checkpoint written.
- Test 2's window ends at action 6,343,176.
- They run as `queue-53c.json` (`make_remaining_queue53c.py`: the 26
  jobs of `queue-53.json` for 6.0M, 5.2M, 4.8M and 4.4M, unchanged,
  and the eight jobs for 6.8M with the checkpoint number changed to
  6343176; 34 jobs, guards `guards-53c`). `make_remaining_queue53b.py`
  was never run.
