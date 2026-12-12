# The best seed restarted on its own mature encoder: does two-stage training raise the recipe's ceiling?

Declared 17:52 UTC November 29, before launch. The assistant's design;
the user was not asked. The gate, the play mode it reads and the
direction after the failed precision route remain the user's.

## Why

[The encoder transplant](../results/2026-11-26-breakout-encoder-transplant.md)
and [its control](../results/2026-11-27-breakout-encoder-transplant-control.md)
split seed 5011's gain in two. Its own frozen encoder, mature and still
from the first update, took it from 364.2 to 399.3 per training game
over 2.8M to 3.6M (`S50`; a comparison that also carries different
random streams), and seed 6007's encoder took it from there to 425.1
(`X50`). That closed the seed gap and stopped at the best seed's level:
seed 6007's fresh runs are at 411.2 (two runs, 610 games, standard
error 4.4), and play was level with theirs.

One arm of that square is missing: seed 6007 itself on that encoder
from the first update. If the mature start is worth on the best seed
what it was worth on seed 5011, the run trains near 445 and would be
the first above 430. If the level on this encoder is 425 whatever the
rest of the agent starts from, the encoder is what sets it and a better
encoder is the only way up.

## Run

`S60`: `X50`'s command with the seed changed to 6007 and nothing else:
`D60`'s 3.6M checkpoint as the donor (seed 6007's own encoder as frozen
at 1.2M), `--encoder-freeze-update 1`, `--replay-compact`. Equivalently
it is `D60`'s command with the transplant, the freeze from the first
update and the byte replay. Then the same 20 evaluation, dump and probe
jobs: 21 jobs. Root `/x/Temp/kindle-breakout-transplant-20261126` (same
pinned runner and scripts, `sources-46.sha256`),
`make_transplant_queue2.py` (the builder with the seed as a parameter),
`queue-46.json`, guards `guards-46`, unit
`kindle-breakout-transplant6007-20261129`, run directory
`S60-cdp-life-ratio16-96-encoderD60-freeze1-lrdrop150k-3600k-s6007`.
The review file is the one of 20:44 UTC November 24 (same boot, no
fault since). About 7 hours of training.

## Checks

21 of 21 jobs; the kernel log; the header records the transplant; the
encoder's tensors equal `D60`'s in every checkpoint and the other
initial tensors equal `D60`'s initial ones; no training game cut.

## Tests

1. **Level:** the training return per game over 2.8M to 3.6M is 432 or
   more (seed 6007 fresh 411.2; `X50` 425.1).
2. **Safety:** that return is 400 or more and no training game is cut.
3. **Play:** pooled play at 3.6M has a median of 430 or more over 144
   games with 55 or more past 432, no game cut (`B60` 428 with 54,
   `X50` 423 with 38).

The gate-level reading is as before (a pooled median of 430 or more
with 72 or more of 144 games past 432 at any checkpoint, no game cut).

Observations as for `X50`: the return by stretch against `D60`, `B60`
and `X50`; the take-off (`X50` passed 300 per game in the bin from
0.4M); latent loss and KL; play by checkpoint and mode; return rates;
serve delay; the 3.6M dump.

## Readings

- **Test 1 passes:** the mature start lifts the best seed too. The
  recipe becomes two-stage on every seed (grow an encoder for 1.2M
  actions, restart on it), and the question of a second restart (the
  restarted run's recurrent model as well) opens.
- **The return is 418 to 432:** at `X50`'s level. On this encoder the
  recipe ends near 425 from either seed's other weights; the encoder
  sets the level, the mature start is what brings a seed up to it
  sooner, and the way further up is a better encoder.
- **The return is below 418** (inside the noise of the fresh 411.2):
  no gain from the mature start on this seed; `S50`'s 35 over `D50` was
  seed 5011's or the random streams'. Two-stage training is then a way
  to learn in a third of the actions, not to a higher level.
- **Test 2 fails:** restarting on the seed's own encoder harms it; not
  expected, and it would be read against `S50`'s serve stall.

## Predictions

Test 1: one in three. Test 2: nine in ten. Test 3: one in five. The
gate-level reading: one in twenty.

## Limits

- One run. It differs from `D60` and `B60` in the mature encoder from
  the first update and in its random streams (a transplanted run
  restores a checkpoint, which reseeds them).
- 432 is two and a half standard errors above the fresh level for a run
  of about 300 games; 418 to 432 is the band where `X50` sits and one
  run cannot split it finely.
- The same three cohorts as every run since November 17; 24 games per
  cell.
