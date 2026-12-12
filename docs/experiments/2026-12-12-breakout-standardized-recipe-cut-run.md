# `U13` was cut at 5.0M of 5.2M actions: how its declared readings are read on the run that exists

Declared 05:07 UTC December 12, before any cell of `U13` and before
the boot smoke. The assistant's design; the user was not asked. It
amends the
[declaration of December 11](2026-12-11-breakout-standardized-recipe-seed13007.md);
that text is not changed.

## What happened

- The host guard stopped `U13`'s training at 03:14:08 UTC December 12
  with "kernel: probe timed out": its kernel-journal probe ran 6.8
  seconds (03:14:01 to 03:14:08). The trainer ended cleanly at action
  5,002,216 of 5,200,000 (96.2%; 197,784 actions short) and wrote its
  weights there.
- It is not a device fault: the kernel log of that boot holds no GPU
  fault record from 00:28 UTC to its end at 04:53 UTC.
- The cause is not established. The disk was saturated when the probe
  ran: another session was downloading a large model file to it,
  and between 03:06 and 03:14 the assistant ran a read-only survey of
  `/x/Temp` for a cleanup the user had asked for (a `du` over 330 GiB
  of run roots, a walk of 43,860 files and file-status checks, at idle
  priority). The rule against disk-heavy work beside a trainer was read
  as not covering a metadata survey; that reading was the assistant's
  and is the likely contributor on its side. Measured afterwards, this
  disk (96% full) moved about 70 MiB per second in all under a
  download and a hashing job together.
- The eight pauses for the Meganeura session's runs (1,135 seconds in
  all) are in `AGENTS.md` and go into the report.
- The host was rebooted at 04:54 UTC onto kernel 7.0.0-48 (amdgpu
  srcversion `2D617CF7524C5869599930A`, boot id `7eea696d-…`). The
  cells run on the new boot under the plain host guard, after a boot
  smoke.

## What exists and what does not

Checkpoints every 200,000 actions through 5,000,000 and one at
5,002,216. There is no 5.2M checkpoint, so the seven-checkpoint mean
and the 5.2M parent of the declaration cannot be made, and the window
of test 2 ends at 5.0M. **No declared test can be read as declared.**
What follows are readings of a run cut at 96%, labelled as such in the
report; none is reported as the declared test.

No rerun and no restored extension is launched. A restored run starts
with an empty replay and is a warm start, not the missing 200,000
actions.

## Already read before this amendment

The training returns through the cut, by 400,000-action stretch from
the start: 11.5, 134.5, 274.6, 285.8, 354.0, 355.2, then under the
schedule from 2.4M: 446.1, 437.6, 441.2, 450.9, 443.4, 451.8, and 495.0
over the 65 games of 4.8M to 5.0M. Neither stop rule triggered.

- **Test 1** on the stretches that exist: no complete stretch from
  1.2M on is more than 15% below the highest earlier one, and 4.4M to
  5.0M is at 465.8 (bar 400). It would fail only if the missing
  stretch fell below 384 as a whole. Recorded as passing on the cut
  run.
- **Test 2** over 4.4M to 5.0M: 465.8 per training game (standard
  error 9.9, 201 games) against `H13`'s 489.8 over the same actions
  (standard error 11.9; the declared window gives `H13` 490.5). That
  is not better, and it sits 5.8 above the edge of the worse band (460
  or less), six tenths of its standard error. Recorded as **not
  better; not determined between not separated and worse**. Over 2.4M
  to 5.0M `U13` has 448.8 against `H13`'s 468.7, a difference of 19.9
  with a standard error of 6.9.

These were seen before this text was written and are not pre-declared.

## Test 3 on the cut run, the reading that decides

The agent is the plain mean of the six checkpoints from 4.0M through
5.0M (`averaged/U13-mean-4000k-5000k-6`, sources in the order 5.0M to
4.0M). The checkpoint at 5,002,216 is not used: it is 2,216 actions
after 5.0M. Its 288 own-play games on `H13`'s twelve cohorts are
counted as declared.

**Control of the substitution:** `H13`'s own six-checkpoint mean over
the same steps (`averaged/H13-mean-4000k-5000k-6`) in own play on the
same twelve cohorts. `H13`'s seven-checkpoint mean has 156 of 288
there.

The band is assigned twice, with the declared width of 24 games (two
standard errors of the difference of two such counts):

| Anchor | Better | Not separated | Worse |
|---|---|---|---|
| The declared 156 (`H13`, seven checkpoints) | 180 or more | 133 to 179 | 132 or fewer |
| `H13`'s six-checkpoint count `N` on these cohorts | `N` + 24 or more | between | `N` − 24 or fewer |

- Both anchors give the same band: that band is the cut run's
  reading, with the declared meaning of the band.
- They differ: the reading is **not determined by the cut run**.

A rerun to 5.2M (11 hours) is considered only in the second case, and
then as its own declaration.

Reported with it and not tests, as declared with the substitutions:
the pooled count with greedy play on the twelve cohorts, each half of
the cohorts, games cut below 864 and the longest serve wait in every
cell, the mean against the 5.0M checkpoint in own play on the first
six cohorts, the mean at temperature one without the mix on them, and
`H13`'s six-checkpoint count beside its seven-checkpoint count (how
much the missing checkpoint moves a frozen-encoder agent).

## Run

1. `queue-80-boot-smoke.json` (`make_boot_smoke80.py`, guards
   `guards-80-boot-smoke`), after the pattern of December 5:
   yesterday's smoke of this experiment (`queue-78-smoke.json`, 32,768
   actions) into a new directory, and `H13`'s seven-checkpoint mean in
   own play on cohort 538516 into `boot-check-1212/`. Passing: the
   smoke's training log equals yesterday's in every reported number
   and its final tensors are identical, with a memory peak under 8
   GiB. The repeated cell is an observation. If the smoke does not
   reproduce, the cells still run (frozen play needs no twin) and the
   difference is reported.
2. `queue-80.json` (`make_cut_cells80.py`, guards `guards-80`): 48
   cells of 24 games with `--life-loss-reset`. Per cohort, in this
   order: `U13`'s mean in own play, `H13`'s six-checkpoint mean in own
   play, `U13`'s mean in greedy play (36 cells); then `U13`'s mean at
   temperature one without the mix and `U13` at 5.0M in own play on
   the first six cohorts (12 cells). About 110 minutes.

Both queues run under the plain `run_gpu_queue.py`. No disk-heavy work
of the assistant's runs beside them; the cleanup unit is frozen for
their duration. Readers: `scratch-scripts/bootcheck80.py` and
`report80.py` (`report74.py` with the six-checkpoint mean, the 5.0M
parent, the control and the two-anchor band), `episodes78.py` and
`train_returns78.py`; pinned with the builders, the queue files and
the two means in `sources-80.sha256`.

## Predictions

The smoke reproduces: eight in ten. `H13`'s six-checkpoint count is
within 12 games of 156: seven in ten. The two anchors agree: eight in
ten. The band where they agree: better one in ten, not separated five
in ten, worse four in ten.

## Limits

- Every limit of the declaration holds. In addition the agent is a
  mean of six checkpoints that ends 200,000 actions early; the control
  measures what that costs a frozen-encoder run, not a live one.
- Test 2 was seen before this amendment, and the amendment was written
  knowing the training returns through 5.0M.
- The cells run on another kernel and driver build than every earlier
  reading; the boot smoke and one repeated cell are the only checks of
  that.
- No claim about the gate follows from this reading in any band.
