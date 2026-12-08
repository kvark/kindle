# What a lost ball is, two actions out: emulator replays of `T80`'s own play under fresh sticky draws

Post hoc readings on CPU, December 8; no declaration, no test. They
were made to decide whether to build an imagination that repeats
actions the way the emulator's sticky draw does. Root
`/x/Temp/kindle-breakout-acting-20261207`:
`scratch-scripts/plan_risk63.py`, `plan_risk63b.py` and their readers,
outputs `analysis/plan-risk-T80-6800000*` and
`analysis/plan-riskb-T80-6800000*`; also `last_actions63.py` and
`lost_where63.py` on the replayed descents of
[`T80`](2026-12-08-breakout-recipe-fresh-seed-long.md)'s cells.

## Method

The six own-play cells of `T80` at 6.8M (144 games) are replayed in the
emulator. For each of the 720 lost descents and a random 15% of the
returned ones (2,235; weighted back in every share below), the emulator
state K agent actions before the ball's last row above the paddle is
cloned, and from it the ball is played out under fresh sticky draws
(probability .25 per frame) with

- **own**: the agent's recorded actions from there (16 draws),
- **own exact**: the same actions with no sticky draw,
- **best**: of the November planner's 57 fixed plans (wait up to three
  actions, move one to seven actions one way, then hold), the one that
  returned the ball most often in 8 draws, scored again on 24 fresh
  draws,
- **first exact**: the shortest plan that returns the ball with no
  sticky draw, played under 8 sticky draws; this is what a planner that
  does not hedge would choose.

K = 1 leaves two decisions before contact, K = 0 one.

## Readings

| Descents (real return rate) | K | Own | Own exact | Best | First exact | Some plan returns, exact |
|---|---:|---:|---:|---:|---:|---:|
| all (.954) | 1 | .948 | .964 | .973 | .965 | .991 |
| | 0 | .954 | .959 | .961 | .961 | .968 |
| wide, slower (.987) | 1 | .979 | .990 | .988 | .980 | .999 |
| wide, fastest (.930) | 1 | .938 | .961 | .972 | .971 | .997 |
| narrow, slower (.966) | 1 | .949 | .975 | .970 | .956 | .997 |
| narrow, fastest (.894) | 1 | .898 | .909 | .951 | .944 | .972 |
| | 0 | .897 | .903 | .909 | .907 | .917 |

- **Two actions out the ball can still be returned.** On the narrow
  paddle's fastest balls some fixed plan returns it under exact control
  from .972 of the agent's states, and the best one returns .951 under
  sticky draws, against the agent's own .898. One action later only
  .917 of the states can still be saved by any plan: **the action taken
  two actions before contact decides most lost balls.**
- **Hedging against the sticky draw is a small part.** A planner that
  ignores the draw and takes the shortest plan that works under exact
  control returns .944 from the same states; choosing among plans by
  their sticky outcomes adds .007 (.016 one action earlier). The
  agent's own actions fail under exact control about as often as under
  sticky draws (.909 against .898).
- **The agent's error is the kind of its action, not its timing under
  noise.** On the narrow paddle's fastest balls its action two actions
  out is of the same kind (hold, left, right) as the best plan's first
  action in .836 of descents, and there its own actions return .961
  against the plan's .972. In the other .164 they return .575 against
  .844: it moves where the best plan holds in .125 of descents (.71
  and .65 returned against .95 and .81) and holds where a move is
  needed in .039 (.37 and .04 against .76 and .53).
- Of the 720 lost balls, read two actions out: 269 were bad luck (the
  agent's own actions return three quarters or more of redraws), 334 a
  choice (its own under three quarters, the best plan above), 117 a
  position (no plan reaches three quarters).
- Across all descents of the four late checkpoints the fastest balls
  (13 px per action and more) take 1,988 of 2,880 lost balls on 34% of
  the descents (wide .939, narrow .887). A descent that ends on two
  still actions returns .993 wide and .970 narrow; one that starts a
  move at the last action .972 and .917; a reversal .901 and .743.

## Consequence

An imagination with sticky repeats would teach the actor to hedge. From
the agent's own states hedging is worth .007 to .016 of the fastest
narrow-paddle balls and less elsewhere; the larger part, .046, is
judging whether a move two actions out returns the ball at all. The
option is not built.

## Limits

- Open-loop replays: the recorded actions answered one realized draw,
  and replaying them under other draws, or under none, understates what
  the agent would do closed-loop. The plans are open-loop too, and the
  57 are a small family, so "best" is a lower bound on what can be
  done.
- The emulator's last executed action at a snapshot is taken to be the
  agent's previous action.
- One checkpoint, own play, six cohorts; the planner comparison uses
  exact emulator state, which the agent does not have.
