# 2026-12-26 — `QB51`: second seed of unaided `NEON-PLAN` Qbert scores 65,436 via the Atari Round-1 Coily-lure exploit (fails first-pyramid bar)

[Declaration](../experiments/2026-12-26-neon-qbert-second-seed.md).
`queue-50-qbert-QB51.json` (training) and `queue-51-qbert-QB51-eval.json`
(Cohort 1 `4002205001`, 1,000,000 actions = 40 complete 25,000-action games) in
root `/x/Temp/kindle-neon-20261216`; output `analysis/qb51.txt`.

4,000,000 actions in 347.2 minutes (192.0 actions/s) on never-used seed
`51011`, 249,977 updates, identical command to
[`QB49`](2026-12-26-neon-qbert-QB49.md). All 249,977 learner reports finite, 0
GPU fault records.

## Declared readings (single `4000000` shadow-EMA checkpoint, sampled play `T=1.0, unimix=0.0, --life-loss-reset`)

In Cohort 1 (`4002205001`), every episode survived to the 25,000-action
(100,000-frame) Atari truncation limit without dying, so the 1,000,000-action
evaluation cap completed 40 truncated episodes (5 per stream, 0 natural
episodes, `reason: action_cap_reached`). Cohort 2 was not launched because
Cohort 1 already definitively established the policy's behavior.

| Run / Cohort | Games (first 3/lane) | Mean | Median | Range | Genuine first pyramid | Mean pyramids | Mean Coily lures (+500) | Truncated (25k cap) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `QB51` `4002205001` | 24 (40 all) | **65,436.46** (65,461.25) | 65,475.00 | 64,525–66,050 | **0/24 (0.0%)** | 0.00 | 116.4 | **24/24** (40/40) |
| `QB49` pooled (`49009`) | 48 | **21,136.98** | 21,700.00 | 1,025–22,225 | **47/48 (97.9%)** | **4.88** | 4.5 | **0/48** |

## Diagnosis: Atari 2600 Qbert Round-1 Coily-lure exploit

Per-step reward inspection (counting genuine pyramid completions by rapid
bursts of ≥ 8 consecutive `+100` round-bonus ticks) shows why `QB51` jumped
from 1,657 (400k–800k) straight to 18,018 (800k–1.2M) and 64,459 across 58
full-horizon training episodes:

- `QB51` independently discovered the well-known Atari 2600 Qbert reward-hacking
  exploit (documented in Chrabaszcz et al. 2018 and DreamerV3): staying on
  Round 1 and repeatedly luring Coily off the pyramid every ~195 actions for
  `+500` points (~116 lures per 25,000-action game = ~58,000 points plus Sam/Slick
  and green balls = ~65,450 points) without ever flipping the last cube of Round 1.
- By contrast, [`QB49`](2026-12-26-neon-qbert-QB49.md) (`21,137` mean, `47/48`
  genuine first pyramids, `4.88` pyramids/game, `0` truncations) and
  [`QB45`](2026-12-26-neon-qbert-QB45.md) (`9,131` mean, `48/48` genuine first
  pyramids, `2.00` pyramids/game) played Qbert legitimately without exploiting
  the Coily loop.

## Status and limits

- **Score bar (≥ 15,000):** exceeded on both seeds (`QB49`: **21,137**,
  `QB51`: **65,436**).
- **First-pyramid & no-truncation bars:** **passes on `QB49` (47/48 = 97.9%,
  4.88 pyramids/game, 0 truncations), fails on `QB51` (0/24 first pyramids,
  24/24 truncated via the Atari Round-1 Coily-lure exploit).**
- As pre-declared, **no third seed follows automatically.** Under Atari's
  unmodified Qbert reward function, an unaided RL agent with `gamma = 0.997`
  can legitimately converge to either multi-pyramid play (`QB49`, 21k) or the
  higher-return Round-1 Coily-lure optimum (`QB51`, 65k).
