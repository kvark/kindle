# The full recipe as a plain agent on the open-loop run's encoder: does an encoder that reads the ball sharper near the paddle raise the late level?

Declared 11:49 UTC November 30, before launch. The assistant's design;
the user was not asked. The gate, the play mode it reads and the
direction after the failed precision route remain the user's.

## Why, and what this run is not

Two declarations of today said no full run follows from them:
[`Z60`](../results/2026-11-30-breakout-encoder-assay-openloop.md) (its
"better" test failed) and
[`G60`](../results/2026-11-30-breakout-openloop-encoder-seed6007.md)
(both tests failed). This run is not a consequence of either. It is a
new experiment with its own reason, stated here so the reader can
judge it:

- **`Z60`'s "better" test could not have passed.** Its bar of 330 per
  game over 0.4M to 0.8M was above what that stretch shows for any
  good encoder (the runs on `D60`'s encoder reach 336 and 341 only in
  the next 400,000 actions). The assay answered "no worse" and left
  "better" unread; the rule that closed the route rested on a test set
  wrongly.
- **Since then a second seed shows where the open-loop term sharpens
  an encoder.** With the ball below the bricks, both encoders grown
  with the term read its x better than every plain encoder, most just
  above the paddle, where the ball is lost: 6.5 px for `O22`'s and 6.2
  for `G60`'s against 7.3 for the two best plain ones (`D60`, `B60`).
  Among five plain encoders that band separates the levels: 7.3 px
  at 410 to 412 per training game, 8.7 to 9.7 at 364 to 392.
- **The late level is the measure that matters and no run reads it on
  such an encoder.** Two plain agents on `D60`'s encoder train at
  420.8 and 425.1 per game over 2.8M to 3.6M, one curve from different
  seeds: the encoder sets the level. If the near-paddle reading is
  what sets it, 0.8 px there is worth about 10 per game by the plain
  encoders' slope (1.4 px for 20).

The expected effect is about the size of one run's noise, so one run
can show a large effect or the absence of one, and can leave a small
one open. The bands below say in advance which is which.

## Run

`P60`: [`S60`](../results/2026-11-30-breakout-own-encoder-seed6007.md)'s
queue (the fixed recipe as a fresh plain agent on seed 6007 with a
transplanted encoder frozen from the first update and the byte replay,
3.6M actions; then its twenty cells: matched evaluation on three
cohorts at 2.8M, 3.2M and 3.6M, own-play dump and reset probe at 3.6M)
with one change: the donor is `O22`'s 1.2M checkpoint
(`/x/Temp/kindle-breakout-openloop-20261118/O22-cdp-life-ratio16-96-openloop8-1600k-s22003/final/1200000`)
instead of `D60`'s 3.6M. The training command is `Z60`'s with `--steps
3600000`. No open-loop term in the agent. Root
`/x/Temp/kindle-breakout-transplant-20261126` (the pinned runner and
`make_transplant_queue2.py` of `sources-46.sha256`, unchanged;
`queue-50.json`, guards `guards-50`, unit
`kindle-breakout-openloopfull-20261130`, run directory
`P60-cdp-life-ratio16-96-encoderO22-freeze1-lrdrop150k-3600k-s6007`).
The review file is the one of 20:44 UTC November 24 (same boot, no
fault since). About 6.7 hours of training and 3 hours of cells.

`O22`'s 1.2M encoder is used, not its 1.6M one or `G60`'s: it is the
one `Z60` assayed, the 1.6M one reads the same near the paddle (6.3
px), and `G60`'s is blind above the bricks and has not been assayed.

## Checks

All 21 jobs complete; the kernel log; the header records the
transplant (12 tensors), the byte replay and the freeze from update 1;
the encoder equals the donor's in every checkpoint; no training game
cut; `truncated_episodes` in every evaluation cell.

## Test

Return per training game over 2.8M to 3.6M against the pooled 422.9 of
`S60` and `X50` (589 games, standard error 4.7). A run of about 295
games has a standard error near 6.7, so the difference has one of 8.2.

| Band | Return per game | Reading |
|---|---|---|
| Better | 439 or more (two standard errors above) | The encoder raises the level. Next, declared separately: the same donor on held-out seed 5011 (`X50`'s twin), and the two-phase recipe on a seed of its own. |
| Suggestive | 431 to 439 (one to two above) | Not shown. One repeat on seed 5011 may be declared; the pair would be read pooled. |
| Level | 407 to 431 | The sharper near-paddle reading does not raise the level by an amount one run sees. The open-loop encoder stays what `Z60` showed: a seed-independent way to `D60`'s level. No further run on it. |
| Worse | below 407 (two below) | The encoder costs level; the single-frame readout misleads for encoders grown under another objective. Closed. |

Observations, not tests: the level over 2.4M to 3.6M (reference 419.2,
standard error 3.6); the nine 400k stretches against `S60` and `X50`;
whether the run repeats `Z60` through 0.8M (the same command but for
`--steps`); play pooled over 144 games per checkpoint and the games
past 432 (`S60` 38 / 43 / 46, `X50` 50 / 51 / 38); return rates on the
wide and narrow paddle, sampled and greedy (`S60` .967 and .886, .973
and .919; `X50` .972 and .897, .978 and .923); serve stalls in greedy
play; the state's readouts on the 3.6M dump; latent loss and KL.
Single checkpoints' games past the wall and one dump's policy readings
are not evidence of an effect
([`B60`](../results/2026-11-26-breakout-byte-replay-100k.md)).

## Predictions

Better: two in ten. Suggestive or better: four in ten. Worse: one in
ten.

## Limits

- One run; the bands are set from two reference runs whose own
  difference is 4.3.
- The donor differs from `D60`'s encoder in seed and in the objective
  it grew under, not only in the near-paddle reading; a higher level
  would not show which property carries it.
- The reason for the run is a post hoc reading (the by-height table of
  the `G60` report), on labels and frames of seed 22003's play.
- Development seeds throughout; a result here says nothing yet about
  held-out play.
