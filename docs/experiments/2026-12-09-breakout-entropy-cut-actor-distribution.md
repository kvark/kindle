# Does a policy trained with a tenth of the entropy coefficient play at temperature one as it plays greedily? `N60` and `D60` without the uniform mix

Declared 05:08 UTC December 9, before any of its cells. Evaluation
only; the assistant's design, the user was not asked. To be launched by
hand after the Meganeura session, which holds the card until about
12:00 UTC December 9, has released it.

## Why

The recipe's three averaged agents read at the gate's level in own
play (temperature .1, no uniform mix) and in greedy play, and
[not when sampled at temperature one](../results/2026-12-08-breakout-averaged-means-actor-distribution.md),
even without the mix: 62 to 72 of 144 games past the first wall with
medians of 431 to 432.5. The temperature's part of that is the narrow
paddle (.919 to .925 returned against .938 to .941 in own play): the
width of the actor's own distribution.

One run was trained to a narrower distribution.
[`N60`](../results/2026-11-24-breakout-actor-entropy-schedule.md) is
`D60`'s command with the actor's entropy coefficient cut to a tenth
from update 150,000; its policy is far sharper (entropy between the
three move classes .29 nats against .72) and its sampled play returned
no more balls than `D60`'s (.968 wide and .903 narrow against .966 and
.899), so the entropy coefficient was closed as a lever. Every sampled
cell of that reading carried the 1% uniform mix, which was not known
then to cost about .007 on the wide paddle and .004 to .015 on the
narrow one. With that cost added back, `N60`'s sampled rates come to
its greedy rates (.975 wide; .907 to .918 narrow against .916), while
`D60`'s stay short of its own on the narrow paddle (.903 to .914
against .920). The old data are therefore compatible with a sharper
policy whose own distribution, without the mix, plays as its greedy
play does. That has not been measured, and the difference between the
two runs in those numbers (.008) is about one standard error.

If it holds, the temperature's part of the gap belongs to the entropy
the actor is trained to keep, and the recipe with the entropy cut
could bring play at temperature one without the mix to the level of
its greedy play. That run is not declared here.

## Cells

54 cells, 24 games each, `--life-loss-reset`, on the checkpoints of
`D60` and `N60` (seed 6007, twins through 2.4M) at 2.8M, 3.2M and
3.6M:

- 36 cells sampled from the actor with `--action-temperature 1
  --action-unimix 0`, on six cohorts: the three of the runs' own cells
  (4000313131, 4000777001, 4000022003) and 4000818181, 4000929293 and
  4000131415;
- 18 greedy cells on the three additional cohorts (the runs' own greedy
  cells of November cover the first three).

That gives 432 games per run and play. Root
`/x/Temp/kindle-breakout-acting-20261207`,
`make_entropy_nomix_queue69.py` (templates: the runs' own cells; the
builder asserts that only the runner copy, the output paths, the cohort
seed and the two sampling options differ), `queue-69.json`, guards
`guards-69`, `run_gpu_queue_longboot.py`, runner copy
`atari_vector_c.py`, outputs under `cells69/`. About two hours.
Return rates from CPU replays of the cells.

## Test 1: is there a gap to close on the plain run?

`D60`, 432 games per play. The gap exists if play at temperature one
without the mix passes the first wall in at least 14 fewer games than
greedy play, or returns at least .006 fewer of the narrow paddle's
balls. (The difference of two such counts has a standard error of
about 13 games.) If neither holds the screen does not answer its
question and nothing follows from it.

## Test 2: does the sharper policy close it?

`N60`, the same quantities: Z games past 432 at temperature one without
the mix, G in greedy play, and the narrow paddle's return rate in each.

| Reading | Condition |
|---|---|
| Closes | Z is at least G − 13, and the narrow paddle at temperature one is within .005 of greedy play |
| Does not close | Z is at most G − 27, or the narrow paddle is .012 or more below greedy play |
| Not separated | otherwise |

"Closes" with test 1 passed: the recipe with the entropy cut, read at
temperature one without the mix, becomes the next training run, under
its own declaration. "Does not close" or "not separated": no run
follows from this screen, and the reservation on the temperature
stays as it is. In every case which play the gate asks for stays the
user's to say.

## Observations, not tests

- The two runs' gaps side by side, by checkpoint and by cohort set (the
  runs' own three, the additional three), with the wide paddle, the
  fastest balls, medians, cut games and serve waits.
- The mix's part on the runs' own cohorts: their November sampled cells
  with the mix (47 of 216 games past the wall for `N60`, 42 for `D60`)
  against the new cells without it.
- Whether `N60`'s greedy play is itself short of `D60`'s (70 against 82
  of 216 in November, with one weak checkpoint).

## Predictions

Test 1, the gap exists: eight in ten. Test 2: closes four in ten, not
separated three in ten, does not close three in ten.

## Limits

- Single checkpoints of one seed, from the recipe before the donor
  encoder, the acting schedule and the averaging. A "closes" does not
  show that an averaged agent of the present recipe would play at the
  gate's level at temperature one; only the run would.
- Half of the greedy games are the runs' own cells from November, made
  on the earlier boot with the runner as it was before
  `--action-unimix`; frozen cells have repeated game for game across
  that reboot where checked.
- The two runs are one trajectory to 2.4M and differ in one training
  option after it; one run each.
- Evaluation only, on cohorts used before with other agents.
