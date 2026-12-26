# The cohort set is not what lowers seed 13007: the three earlier averaged agents hold their level on `H13`'s twelve cohorts

Result of [the declaration](../experiments/2026-12-11-breakout-cohort-control.md).
Root `/x/Temp/kindle-breakout-acting-20261207`: `queue-77.json`, 36
cells under `cells77/`, 13:41 to 14:59 UTC December 11 under the
long-boot guard wrapper, no kernel fault; readings in
`analysis/cells77.txt` and `analysis/cohort-stats77.txt`. Evaluation
only. The assistant's design; the user was not asked.

**Result.** On the twelve cohorts of `H13`'s and `Q13`'s readings the
averaged agents of `Q90`, `T80` and `T50` pass the first wall in **529
of 864 own-play games (61.2%)**, at or above the declared bar of 515:
**the cohort set is not what lowers seed 13007's agents.** On their own
cohort sets the three had 552 (difference -23, standard error 20.1); on
these cohorts seed 13007's two agents have 318 of 576 (55.2%), **6.0
points of games under the three** (standard error 2.2 paired by cohort,
2.7 binomial; the three are ahead in 8 of the 12 cohorts). Of the 8.7
points read across cohort sets, 2.7 went with the cohorts and 6.0
remain. Each of the three agents again meets the own-play condition of
the gate-level reading on cohorts it had never been run on. The gate
stays recorded as not met.

## Declared test

| Test | Bar | Reading | Verdict |
|---|---|---|---|
| Games past 432, the three agents together, 864 own-play games | 515 or more | 529 (61.2%); 552 on their own sets, 477 at seed 13007's share | the cohort set is not what lowers seed 13007's agents |

Predictions: 515 or more, three in four (held); each agent within 20
games of its earlier count, six in ten (held: -15, 0 and -8).

## Play

Own play, 24 games per cell, `--life-loss-reset`, twelve cohorts
(4000538516 to 4000854400). The last two rows are the readings of
[`Q13`](2026-12-11-breakout-recipe-donor-encoder-seed13007.md) and
[`H13`](2026-12-10-breakout-recipe-own-encoder-new-seed.md) on the same
cohorts.

| Averaged agent | Past 432 of 288 | Median | Mean | At 864 | Cut | Lowest | Lives lost per 1,000 actions | Halves of the cohorts | On its own cohort set | Both sets, of 576 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Q90`, seed 9029 | 172 (59.7%) | 467.5 | 574.6 | 18 | 1, at 864 | 157 | 1.21 | 82 and 90 | 187 | 359 (62.3%) |
| `T80`, seed 8017 | 186 (64.6%) | 460 | 581.7 | 16 | 0 | 299 | 1.22 | 90 and 96 | 186 | 372 (64.6%) |
| `T50`, seed 5011 | 171 (59.4%) | 451.5 | 555.2 | 10 | 0 | 123 | 1.30 | 74 and 97 | 179 | 350 (60.8%) |
| `Q13`, seed 13007, `D60`'s encoder | 162 (56.2%) | 445 | 561.9 | 19 | 1, at 864 | 263 | 1.20 | 80 and 82 | | |
| `H13`, seed 13007, own encoder | 156 (54.2%) | 435 | 536.8 | 18 | 0 | 252 | 1.38 | 74 and 82 | | |

Games past 432 of 24 by cohort:

| Cohort | `Q90` | `T80` | `T50` | The three, of 72 | `Q13` | `H13` | The two, of 48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4000538516 | 16 | 13 | 16 | 45 | 12 | 11 | 23 |
| 4000556776 | 14 | 19 | 15 | 48 | 16 | 12 | 28 |
| 4000608276 | 11 | 14 | 6 | 31 | 7 | 12 | 19 |
| 4000640312 | 13 | 20 | 12 | 45 | 18 | 12 | 30 |
| 4000655743 | 15 | 14 | 12 | 41 | 16 | 14 | 30 |
| 4000685565 | 13 | 10 | 13 | 36 | 11 | 13 | 24 |
| 4000728010 | 18 | 17 | 15 | 50 | 11 | 15 | 26 |
| 4000768114 | 15 | 16 | 16 | 47 | 16 | 8 | 24 |
| 4000781024 | 11 | 17 | 18 | 46 | 16 | 14 | 30 |
| 4000818535 | 15 | 16 | 14 | 45 | 15 | 16 | 31 |
| 4000842614 | 13 | 16 | 17 | 46 | 13 | 14 | 27 |
| 4000854400 | 18 | 14 | 17 | 49 | 11 | 15 | 26 |

## Observations

- **The three earlier agents hold their level on a second cohort
  set.** Each has a median of 437 or more and 161 or more of 288 games
  past the wall here (467.5 and 172, 460 and 186, 451.5 and 171), with
  73 or more in each half of the cohorts; none had been run on these
  cohorts. Over both sets they pass the wall in 359, 372 and 350 of 576
  own-play games (62.3%, 64.6% and 60.8%; 1,081 of 1,728 together,
  62.6%). No game is cut below 864.
- **Seed 13007 is the lowest of the four seeds, by about 6 points.**
  Against the three together on the same cohorts `Q13` is 5.0 points
  of games lower (paired standard error 3.3) and `H13` 7.1 (3.2). The
  four agents on `D60`'s encoder have 59.7%, 64.6%, 59.4% and 56.2%
  here; taken one by one they do not exclude a common level of 60%
  (chi-square 4.3 on 3 degrees of freedom; with `H13`, 7.4 on 4).
- **Cohorts differ, a little.** The cohorts' shares over the five
  agents run from .42 to .63 where equal cohorts would give a
  chi-square of 11 and these give 24.3 (19.8 over the three; 19.7 is
  the 95% point); cohort 4000608276 is the hardest for both groups (31
  of 72 and 19 of 48), and the cohorts' counts of the three agents and
  of seed 13007's two correlate at .51. The implied correlation
  between games of a cohort is .010: a count over twelve cohorts of 24
  games has 1.23 times the binomial variance (a standard error of 9.2
  games of 288 where the binomial gives 8.3), and 1.5 times with 48
  games per cohort if greedy play shares the cohort's part, which
  these cells do not measure.
- With that inflation a single reading's distance from the bar of 161
  is worth less than it looked: `Q13`'s 162 and `H13`'s 156 are both
  within one standard error of it, and the three earlier agents' counts
  on either set (171 to 187) are one to three standard errors above
  it.
- Over all own-play games of the four agents on `D60`'s encoder on
  cohorts new to them when run, 1,243 of 2,016 pass the wall (61.7%).

## Reading

By the declaration the cohort set does not explain the gap: on the same
games' seeds the three earlier agents stay above seed 13007's two, by
6.0 points of games where 8.7 were read across sets. The recipe's
own-play level differs between seeds by about that much, and seed
13007, with either encoder, is at the low end, at the bars of the
gate-level reading rather than above them.

What the cells add beyond the test: the gate-level own-play reading of
the three earlier agents does not depend on the cohorts they were first
read on, and counts on twelve cohorts carry about a tenth more
standard error than the binomial figure quoted with them so far.

The gate stays recorded as **not met**; which play it asks for is still
the user's to say.

## Limits

- Own play only; greedy play and play at temperature one were not run
  on this set for the three agents.
- One further set of twelve cohorts. The cohorts' differences are
  estimated from twelve cohorts and five agents, two of them of one
  seed.
- The cohorts were new to the three agents and had been used twice for
  seed 13007's agents.
- The comparison of three seeds against one is of four seeds; it does
  not say how often a seed like 13007 occurs.

## Disclosures

- The queue was launched after the card had been lent to another
  project's session (13:05 to 13:41 UTC); the whole boot's kernel
  journal was read before launch (no fault record in 83,572) and the
  queue's window after it (none).
- The 108 frozen duplicates the cells wrote (8.2 GiB) were deleted
  after each was verified against the stored mean it was restored from
  (`cleanup-20261211b/` under the root): 51,565 MiB free. The guard
  directory's copies of the kernel journal (2.3 GiB) were left.
