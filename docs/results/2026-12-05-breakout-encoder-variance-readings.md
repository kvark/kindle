# CPU readings, December 5: sampling off the policy's top choice does not lose the ball, and the encoder's drift is its variance piling into a few slow dimensions

Post hoc, CPU only, on saved dumps, evaluation logs and feature files,
while [`L60`](../experiments/2026-12-05-breakout-budget-seed6007.md)
trains. Nothing here was declared beforehand and nothing was run on the
card. Scripts in `scratch-scripts/` of
`/x/Temp/kindle-breakout-transplant-20261126` (`sampled_vs_argmax.py`,
`encoder_variance_spectrum.py`, `encoder_spectrum_path.sh`), outputs in
its `analysis/` (`sampled-vs-argmax.txt`, `encoder-variance-spectrum.txt`,
`encoder-variance-spectrum-path.txt`).

## 1. Sampled play: leaving the policy's top move class is not what loses balls

Sampled play returns fewer balls than greedy play on every run (`L50`,
three checkpoints: narrow paddle .909 against .931, wide .970 against
.974). On five own-play dumps (sampled play, logits stored) each action
was classed as still, left or right and compared with the class holding
the most policy mass.

| Dump | Actions off the top class | Descents, lost | Off the top class in the last action: share of descents, lost when off / on | In the last three: share, lost off / on | An action whose class had under .2 of the mass in the last three: share, lost / otherwise |
|---|---:|---|---|---|---|
| `L50` 5.2M | .363 | 1,834, .055 | .28, .033 / .063 | .35, .062 / .050 | .12, .109 / .047 |
| `X50` 3.6M | .325 | 1,874, .065 | .28, .037 / .075 | .37, .074 / .059 | .10, .124 / .058 |
| `S60` 3.6M | .322 | 1,903, .054 | .24, .026 / .062 | .34, .057 / .052 | .11, .109 / .047 |
| `D60` 3.6M | .363 | 1,879, .057 | .26, .041 / .063 | .35, .064 / .053 | .10, .125 / .049 |
| `N60` 3.6M (entropy cut) | .104 | 1,886, .054 | .06, .018 / .056 | .12, .064 / .052 | .05, .124 / .050 |

- A third of sampled actions leave the top class, and a descent whose
  last action does so is lost less often than one whose last action
  does not (a third to two thirds as often): near contact the policy is
  spread where the choice no longer matters.
- Only clearly unlikely actions go with more losses (.11 to .13 against
  .05 to .06), and they occur in a tenth of descents (a twentieth on
  `N60`). Taken as causal, which is the upper bound, they account for 7
  to 15 of each dump's 100 to 121 lost balls.
- `N60`, trained with a tenth of the entropy bonus, leaves the top class
  under a third as often and loses the same share of balls (.054
  against `D60`'s .057).

This agrees with [tempered play](2026-11-22-breakout-tempered-play.md)
and [`N60`](2026-11-24-breakout-actor-entropy-schedule.md): the gap
between sampled and greedy play is not sampling noise near contact.

Where greedy play still loses, on `L50` at 5.2M (three cohorts, 7,334
descents, 360 lost): **two thirds of the lost balls are the fastest
balls** (13 px per action or more: 2,556 descents, 237 lost; wide
paddle .918 returned, narrow .903). Slower balls are returned .97 to
.99 on the wide paddle and .94 to .99 on the narrow one. Lost balls
miss by a median of 10 px (wide) and 8 px (narrow), and on the narrow
paddle the paddle crossed under the landing in the last three actions
in .45 of them. The gate's planner returns .90 of the narrow paddle's
fastest balls.

## 2. The encoder's drift is variance concentration, and the content survives it

The [collapse diagnosis](../experiments/2026-11-20-breakout-encoder-freeze.md)
found that an unfrozen encoder's output drifts to slow scene content
after 1.2M while a linear readout still finds the paddle. The centered
cosine objective weighs a dimension by its variance, so the question
here is where the variance goes. For each encoder: the output on the
same 64,000 frames as the November readings (2,304 dimensions); the
effective number of dimensions, (sum of variances)² over the sum of
squared variances; and the share of variance that lies between cells of
the paddle's x (16 cells), between cells of the ball's position (256
cells, rows with a ball), and in the one-step change (one minus the
lag-one correlation). Each share is given twice: weighted by variance,
which is what the plain objective sees, and as a plain mean over
dimensions, which is what a per-dimension standardized objective would
see.

`L22` (seed 22003, never frozen; play collapses between 2.0M and 2.4M):

| Checkpoint | Effective dimensions | Variance in the top 1% of dimensions | Dimensions holding half the variance: count, their paddle / ball / change | Variance-weighted paddle / ball / change | Equal-weight paddle / ball / change |
|---|---:|---:|---|---|---|
| 0.8M | 354 | .19 | 164, .091 / .187 / .048 | .099 / .215 / .065 | .118 / .273 / .112 |
| 1.2M | 55 | .63 | 18, .008 / .035 / .005 | .095 / .195 / .063 | .109 / .270 / .113 |
| 2.0M | 72 | .50 | 23, .012 / .060 / .003 | .043 / .118 / .025 | .108 / .248 / .095 |
| 2.4M | 39 | .73 | 14, .011 / .035 / .003 | .016 / .061 / .011 | .102 / .216 / .088 |
| 2.8M | 47 | .63 | 18, .016 / .069 / .003 | .019 / .078 / .008 | .097 / .252 / .086 |
| 3.6M | 43 | .65 | 17, .008 / .036 / .003 | .014 / .059 / .010 | .102 / .251 / .085 |

- Between 0.8M and 1.2M about eighteen dimensions take half of the
  output's variance. They carry almost nothing about the paddle or the
  ball and barely change from one action to the next.
- **The other 2,290 dimensions keep their content through the collapse**
  (equal-weight shares .10 to .12 / .22 to .27 / .09 to .11 at every
  checkpoint). The objective stops seeing them: its paddle share falls
  from .10 to .014, its ball share from .22 to .06, its one-step-change
  share from .065 to .010.
- So the drift does not rewrite the encoder. It rescales it, and the
  variance-weighted objective follows the scale.

The frozen encoders of the recipe's runs, with the level each run
reached (return per training game over 2.8M to 3.6M):

| Encoder | Effective dimensions | Variance in the top 1% | Variance-weighted paddle / ball / change | Equal-weight paddle / ball / change | Level |
|---|---:|---:|---|---|---:|
| `D60` (seed 6007) | 323 | .19 | .186 / .363 / .125 | .124 / .305 / .144 | 412.2 |
| `B60` (seed 6007, repeat) | 148 | .33 | .156 / .368 / .116 | .130 / .313 / .137 | 410.3 |
| `R60` (seed 6007, 300,000-frame replay) | 61 | .58 | .126 / .258 / .084 | .137 / .309 / .141 | 391.7 |
| `D22` (seed 22003, frozen at 0.8M) | 354 | .19 | .103 / .217 / .066 | .119 / .273 / .113 | 382.3 |
| `D50` (seed 5011) | 233 | .25 | .172 / .172 / .090 | .127 / .259 / .119 | 364.2 |

- **The share of the objective that follows the ball orders the five
  runs by level** (.363 and .368 at 412 and 410, .258 at 392, .217 at
  382, .172 at 364). Five runs, one reading, found after the fact.
- `R60` is the same seed as `D60` and `B60` and its dimensions hold the
  same content (equal-weight shares .137 / .309 / .141), but by its
  freeze nineteen dimensions with nothing in them (.005 / .022 / .004)
  held half of its variance. Its level is 19 below theirs, the
  difference the [`B60` report](2026-11-26-breakout-byte-replay-100k.md)
  found to be outside run-to-run noise.
- The best encoder concentrates as it grows too (`D60`: 648 effective
  dimensions at 0.4M, 458 at 0.8M, 311 at 1.2M; untrained 568). The
  runs differ in how far it has gone by the freeze and in whether the
  dimensions that grow carry the ball.
- The open-loop run's encoder (`O22`, 1.2M) has the highest shares of
  all (variance-weighted .357 / .555 / .220, equal-weight .131 / .375 /
  .184) and a plain agent on it trained at 395
  ([`P60`](2026-11-30-breakout-openloop-encoder-full-run.md)): the
  ordering holds among encoders grown under the plain objective, not
  across objectives.

## What follows

A per-dimension standardized objective is invariant to the rescaling
that the drift consists of, and sees every encoder above at its
equal-weight shares. The option exists (`--cdp-scale-floor`, written on
November 20) and has never been run; it is in the installed extension,
which was rebuilt after it was written (the note that it is "source
only" was out of date). Whether an encoder grown under it is better,
and whether it makes the freeze unnecessary, is a new experiment and is
declared separately.

## Limits

- All post hoc. The ordering of levels by ball share is five runs and
  was looked for after the levels were known.
- Shares are fits of one-hot cells on 64,000 frames from one learner's
  evaluation games (`L22` at 1.6M), the same frames for every encoder;
  they measure association, not what the model uses.
- The equal-weight mean leaves out dimensions under a thousandth of the
  median variance (0 to 24 of 2,304).
- The dumps in section 1 are sampled play of single checkpoints; the
  "upper bound" there is a difference of loss rates, not an
  intervention.
