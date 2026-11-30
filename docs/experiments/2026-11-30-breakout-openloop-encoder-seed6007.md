# Growing an encoder with the open-loop term on seed 6007: does the term sharpen the best seed's encoder too?

Declared 08:45 UTC November 30, before launch. The assistant's design;
the user was not asked. The gate, the play mode it reads and the
direction after the failed precision route remain the user's.

## Why

On seed 22003 eight-step open-loop supervision grows an encoder that
reads the ball's x from one frame to 7.1 px at 1.2M where the plain
recipe's reads 10.4, in two runs
([readings](../results/2026-11-30-breakout-encoder-growth-readouts.md)),
and a plain agent on that encoder learns as on `D60`'s, the best plain
one (8.0 px), and sooner off the ground
([`Z60`](../results/2026-11-30-breakout-encoder-assay-openloop.md)).
The term costs play while it stays in the model
([`O22`](../results/2026-11-18-breakout-open-loop-contact.md),
[`OF22`](../results/2026-11-22-breakout-open-loop-freeze.md)); the
transplant keeps the encoder and drops the term.

Seed 22003 is the seed whose plain encoder is among the weakest. What
the term does to the encoder of the seed that grows the best plain one
is not known: it may add the same 3 px, or seed 6007 may already have
what the term gives. If it adds, the two phases on one seed (grow with
the term, restart plain on the frozen encoder) are a recipe whose
encoder is sharper than any tried, and the late level on it is the
next reading.

## Run

`G60`: [`B60`](../results/2026-11-26-breakout-byte-replay-100k.md)'s
training command (the fixed recipe on seed 6007 with the byte replay)
with `--open-loop-length 8 --open-loop-scale 1` added and `--steps
1200000`; nothing else changed. The recipe's freeze (update 75,000) and
rate cut (150,000) fall at or after the end, so the encoder grows for
the whole run, as `O22`'s did to 1.2M. Checkpoints at 0.4M, 0.8M and
1.2M. One job, no evaluation cells. Root
`/x/Temp/kindle-breakout-transplant-20261126` (the pinned runner of
`sources-46.sha256`; `make_openloop_growth_queue.py`, `queue-49.json`,
guards `guards-49`, unit `kindle-breakout-openloop6007-20261130`, run
directory `G60-cdp-life-ratio16-96-openloop8-bytereplay100k-1200k-s6007`).
The review file is the one of 20:44 UTC November 24 (same boot, no
fault since). About 2.7 hours at `O22`'s 124 actions per second.

The open-loop term with the byte replay is an untried pair, so a
16,384-action smoke of the same command runs first
(`queue-49-smoke.json`, guards `guards-49-smoke`); the run is launched
only if the smoke completes with finite losses.

## Checks

The job completes; the kernel log; the header records the open-loop
term (horizon 8, scale 1) and the byte replay; no training game cut.

## Tests

The reading is the label-based CPU readout of the readings note (the
encoder on the shared 64,000 frames, ball x from one frame, mean
absolute error). It is a diagnostic that decides the next run; nothing
of it enters training.

1. **Sharper than without the term:** the 1.2M encoder reads 7.6 px or
   better. The same configuration without the term read 8.1 (`D60`)
   and 8.4 (`B60`); 7.6 is 0.5 px beyond the better one, more than the
   0.3 px the two differ by.
2. **As on seed 22003:** it reads 7.1 px or better (`O22`'s).

Observations: the readouts at 0.4M and 0.8M (`D60` 10.9 and 8.9, `O22`
10.1 and 8.2) and by ball height; the training return against `D60`
and `B60`; latent loss and KL; actions per second and peak memory.

## Readings

- **Test 1 passes:** the term sharpens the best seed's encoder too.
  Next, declared separately: the full recipe as a plain agent (`S60`'s
  command, 3.6M actions, evaluation cells) on `G60`'s 1.2M encoder,
  read on the late level against the 423 per game of `D60`'s encoder
  and on play.
- **Test 1 fails:** on this seed the term adds nothing a readout sees.
  Its use is then as a remedy for a weak seed's encoder; no full run
  follows from this declaration.

## Predictions

Test 1: six in ten. Test 2: four in ten.

## Limits

- One growth run; two plain runs of this configuration read 0.3 px
  apart.
- The readout is label-based and linear, on frames of seed 22003's
  play; it ordered plain encoders by level and has not been shown to
  order encoders grown under different objectives beyond `Z60`'s
  "no worse".
- Whether a sharper readout raises the late level is the following
  experiment's question, not this one's.
