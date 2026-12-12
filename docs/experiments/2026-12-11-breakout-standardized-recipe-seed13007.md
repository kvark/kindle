# Does an encoder that keeps learning hold the recipe's level from nothing? `U13`: the standardized objective without the freeze under the full recipe on seed 13007

Declared 16:12 UTC December 11, before launch. The assistant's design;
the user was not asked. On December 11 the user asked what harder
levers exist in the architecture; the assistant named an encoder that
can keep learning as the first, and this run is its precursor: it needs
no new code.

## Why

The encoder sets the level a run reaches, and the recipe's one
structural compromise is the freeze: without it the plain latent
objective lets the encoder's variance pile into a few content-free
dimensions and play collapses after 2.2M actions, so the recipe stops
the encoder at 1.2M, or takes a finished one from development seed
6007's run `D60`. No way to a better encoder than that donor is known.

The standardized objective (`--cdp-scale-floor`: every centered
prediction and target dimension divided by its batch deviation) closed
that route to collapse in two runs without the freeze:
[`U50`](../results/2026-12-06-breakout-standardized-objective.md)
trained at 382.6 per game over 2.8M to 3.6M against the frozen plain
recipe's 364.2 on seed 5011, and
[`U60`](../results/2026-12-06-breakout-standardized-objective-seed6007.md)
at 394.8 against 411.2 on seed 6007. It was not retained, because the
donor encoder gave more (425.1 on seed 5011). Both runs ended at 3.6M
and are from before the acting schedule (December 7), the 5.2M budget
and the averaged agent (December 8): the live encoder has not been read
under the recipe as it now stands, where from 2.4M on the agent plays
near its best and the encoder would train on that play.

Seed 13007 has the frozen comparisons on one set of cohorts:
[`H13`](../results/2026-12-10-breakout-recipe-own-encoder-new-seed.md)
from nothing (1.2M actions to grow the encoder, then 5.2M on it frozen)
and [`Q13`](../results/2026-12-11-breakout-recipe-donor-encoder-seed13007.md)
on the donor encoder, both at the gate-level bars, and the three other
averaged agents read on the same cohorts in the
[cohort control](../results/2026-12-11-breakout-cohort-control.md).

The question: from nothing, in one run and with no freeze, does the
standardized objective under the full recipe reach the level of seed
13007's frozen agents, pass it, or fall short? Whatever the answer, the
run is the reference that a change to the objective of a live encoder
would be read against.

## Run

`U13`: `Q90`'s training command (the recipe's reference, `queue-66.json`)
with `--seed 13007`, without `--encoder-freeze-update 1` and
`--encoder-transplant`, and with `--cdp-scale-floor 0.001`. The builder
asserts that this equals `U50`'s command token for token once the seed,
the length, the checkpoint cadence and the paths are mapped and the
three acting-schedule options are appended. One run of 5.2M actions
from nothing with a checkpoint every 200,000; learning rates cut to a
quarter and the acting schedule (temperature .1, no uniform mix) from
update 150,000 (2.4M actions). Root
`/x/Temp/kindle-breakout-acting-20261207`,
`make_standardized_recipe_queue78.py`, `queue-78.json` (one job), guards
`guards-78`, the long-boot guard wrapper. About 11 hours at `U50`'s and
`U60`'s pace (131.5 and 129.3 actions per second), 6.84 GiB.

Before it, `queue-78-smoke.json` (guards `guards-78-smoke`): the same
command cut to 32,768 actions with the learning-rate cut and the acting
schedule moved to update 1,000 (16,000 actions), so that the
combination runs through both changes on the card first. It must end at
its budget with finite losses and a memory peak under 8 GiB. If it
fails, the run is not launched and the failure is reported.

The agent is the recipe's: the plain mean of the float tensors of the
seven checkpoints from 4.0M through 5.2M
(`scratch-scripts/average_checkpoints.py`). Here the encoder's tensors
differ between the checkpoints and are averaged with the rest.

The reading is `H13`'s, on `H13`'s twelve cohorts
(`make_standardized_cells79.py`, `queue-79.json`, built after training;
`make_scratch_cells74.py` with the run changed): 36 cells of 24 games
with `--life-loss-reset`, the mean in own play and in greedy play on
all twelve, the mean at temperature one without the mix and the 5.2M
checkpoint in own play on the first six. Readers:
`scratch-scripts/episodes78.py`, `train_returns78.py` and `report74.py`.

## Stop rules

Read from the stored training games with the light tail reader.

1. The return per training game over 0.8M to 1.2M is below 100 (`U50`
   205.8, `U60` 253.9): the queue is stopped and the run is reported as
   not learning.
2. A complete 400,000-action stretch from 2.8M on is below 300 (`U50`
   and `U60` 376.9 to 402.0 there without the acting schedule; `H13`
   439.9 or more): the queue is stopped and the run is reported as
   collapsed or stalled under the acting schedule.

## Test 1: does the live encoder stay usable under the recipe?

Pass: from 1.2M on no complete 400,000-action stretch's return per
training game is more than 15% below the highest earlier stretch, and
the return over 4.4M to 5.2M is 400 or more. Fail otherwise.

## Test 2: the level in training

Return per training game over 4.4M to 5.2M against `H13`'s 490.5
(standard error 10.2; `Q13` 501.7, standard error 11.3; the difference
of two such runs has a standard error of 15.2).

| Band | Return per game, 4.4M to 5.2M |
|---|---|
| Better | 521 or more |
| Not separated | above 460 and below 521 |
| Worse | 460 or less |

Marks beside it: `Q90` 507.3, `T80` 513.5, `T50` 521.0.

## Test 3: play, the reading that decides

Games past 432 of the mean's 288 own-play games on `H13`'s cohorts,
against `H13`'s 156 (the difference of two such counts has a standard
error of 12.0).

| Band | Own play, games past 432 of 288 | Reading |
|---|---|---|
| Better | 180 or more | From nothing and without a freeze, the live encoder lifts seed 13007 over its frozen agents, to where the three other seeds read on these cohorts (171, 172 and 186). Declared next, separately: a gate-level reading on cohorts never used, and the same command on a second seed. |
| Not separated | 133 to 179 | The live encoder holds the frozen recipe's level in 5.2M actions where `H13` took 6.4M. The recipe is not changed; `U13` is the reference for objective changes on a live encoder. |
| Worse | 132 or fewer | Under the recipe the live encoder costs level. The recipe keeps the freeze, and a live encoder needs something more than standardization before other changes are read on it. |

Marks: `Q13` 162; the gate-level bars 161 and a median of 437. **This
is not a gate reading:** the cohorts have been read for five agents
(nothing was chosen on them), and the seed has been used twice.

Reported with it and not tests: the pooled count with greedy play
(`H13` 325 of 576, `Q13` 316; a difference of 34 is two standard
errors), each half of the cohorts, the games cut below 864 and the
longest serve wait in every cell (`U50`'s greedy play stalled at the
serve late in its run), the mean against the 5.2M checkpoint on the
first six cohorts (`H13` 74 against 71 of 144, `Q13` 80 against 66) and
the mean at temperature one without the mix on them (`H13` 56, `Q13`
62).

## Observations, not tests

- Whether averaging helps when the encoder moves: the mean against its
  5.2M parent, as above, and how far the encoder's tensors move between
  4.0M and 5.2M beside the other tensors.
- Balls returned by paddle width and speed, the pace over 410 to 432
  points and the policy entropy over the window of the mean, beside
  `H13`'s and `Q13`'s.
- The latent loss, the dynamics KL and the return scale by stretch; the
  latent loss is on a different scale from the plain objective's.
- The pace and the memory peak.

## Predictions

Smoke fails: one in twenty. A stop rule triggers: one in ten. Test 1
passes: seven in ten. Test 2: better two in ten, not separated five in
ten, worse three in ten. Test 3: better two in ten, not separated five
in ten, worse three in ten. The mean passes more games than its parent
on the first six cohorts: six in ten.

## Limits

- One run on one seed. A count of 288 games on these cohorts has a
  standard error of 9.2 games, and the path does not repeat between
  runs of one configuration: one run's band is not a property of the
  configuration.
- Three things differ from `H13` at once: the objective, the freeze,
  and one run of 5.2M actions in place of 1.2M and then 5.2M. A
  difference does not say which did it.
- Not a twin of any run. Its first 2.4M actions are `U50`'s command on
  another seed.
- The floor of .001 is `U50`'s and is not tuned.
- The standardized objective removes only the rescaling route to
  collapse. A result in the lower bands does not close a live encoder
  with a further term (decorrelation, a per-location loss, a slow
  target); those need new code and their own declarations.
- No claim about the gate follows from this reading in any band.
