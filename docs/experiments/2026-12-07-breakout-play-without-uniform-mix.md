# Is the 1% uniform action mix what separates tempered play from greedy play? An evaluation-only screen without the mix

Declared 00:53 UTC December 7, before launch. The assistant's design;
the user was not asked. Evaluation only: no training, no checkpoint is
changed.

## Why

[The temperature screen](../results/2026-12-07-breakout-tempered-play-long-runs.md)
on the long runs' late checkpoints left two gaps to greedy play. On
the narrow paddle a lower temperature recovers most of it (.908
sampled, .929 at .1, .935 greedy). On the wide paddle no temperature
recovers anything (.968 to .969 at every temperature, .974 greedy), and
at .1 the games past the first wall are 119 of 288 against greedy
play's 157. Every sampled and tempered cell draws one action in a
hundred uniformly from the 18 actions (`--actor-unimix .01`, the
training recipe's exploration mix, applied after the temperature);
greedy play does not. Twelve of the 18 actions move the paddle in
another way than the intended kind, so about 2% of descents carry an
unintended move among the last three actions. The mix is an inference
so far; nothing has measured it.

The extension rebuilt on December 7 has `--action-unimix U` for a
sampled frozen restore (commit `1ceaa242`; smoke in the temperature
screen's report). With the agent's own value it repeats a stored cell
record for record.

The question: does sampled play without the uniform mix return the
wide-paddle balls greedy play returns, and at which temperature does it
reach greedy play's games past the wall?

## Run

Root `/x/Temp/kindle-breakout-temperature-20261206`,
`make_nomix_queue.py`, `queue-60.json`: 36 sampled cells on the same
four checkpoints (`L60` at 6.0M and 6,343,176, `L50` at 4.8M and 5.2M)
and three cohorts (4000313131, 4000777001, 4000022003), 24 games per
cell, with `--action-unimix 0` and, in this order, `--action-temperature
0.1`, no temperature option (the actor's own distribution), and
`--action-temperature 0.25`. Runner copy `atari_vector_c.py`, outputs
in `cells/` with tags `u0t010`, `u0t100` and `u0t025`, guards
`guards-60`, the plain host guard. About 45 minutes on the card.

References, all on the same checkpoints and cohorts: the sampled and
greedy cells of the two runs, and the temperature screen's cells at .25
and .1 with the mix.

## Tests

1. **The mix on the wide paddle.** The wide-paddle return rate pooled
   over the three settings (about 44,000 descents, standard error
   .001) is .971 or more, midway between the tempered cells' .968 and
   greedy play's .974.
2. **Games at .1.** Without the mix at temperature .1, at least 138 of
   288 games pass the first wall (midway between 119 with the mix and
   greedy play's 157).
3. **Serve.** No game of the 36 cells is cut at the action cap, and at
   each setting and checkpoint at most 1% of lives wait more than 100
   actions at the serve.

| Outcome | Reading |
|---|---|
| 1 and 2 pass | The uniform mix is what tempered play lacked. Declared next, separately: a training run on the held-out seed in which the agent, from the rate cut on, draws its environment actions without the mix at a lowered temperature (`--acting-drop-update 150000`), a twin of `L50` through 2.4M. Its temperature is the highest of 1, .25 and .1 whose cells here pass the wall in 138 games or more and pass test 3. |
| 1 passes, 2 fails | The mix costs wide-paddle balls, and removing it does not bring sampled play to greedy play's games. No training run follows from this declaration. |
| 1 fails | The mix is not what separates tempered from greedy play on the wide paddle; the attribution is withdrawn. |
| 3 fails at a setting | That setting is not used for training. |

Observations: the narrow-paddle and fastest-ball rates at each
setting, games past the wall and medians by run and checkpoint, and
what dropping the mix alone does at temperature 1 (against sampled
play's 84 games, .969 wide and .908 narrow).

**These cells are not gate readings.** The option changes how a frozen
agent's actions are drawn at evaluation; the gate is read on an agent's
own play.

## Predictions

Test 1 passes: eight in ten. Test 2 passes: six in ten. Test 3 passes:
nine in ten. At temperature 1 without the mix: 95 to 110 games past the
wall and a narrow-paddle rate of .912 to .918. At .25 without the mix:
120 to 140 games.

## Limits

- Evaluation only, on four checkpoints of two runs that share one
  encoder; both seeds' checkpoints are in development use.
- The references share cohort seeds with these cells and differ in
  their action draws.
- What a frozen agent does without the mix does not say what an agent
  trained without it would learn: its replay would hold fewer
  off-policy actions.
- The bars are midpoints between two measured levels; a pass says the
  setting is nearer greedy play than tempered play with the mix, not
  that it equals greedy play.
