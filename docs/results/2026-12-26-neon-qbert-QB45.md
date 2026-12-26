# 2026-12-26 — `QB45`: unaided `NEON-PLAN` Qbert clears 48/48 first pyramids at 9,131 sampled mean (below 15k gate)

[Declaration](../experiments/2026-12-26-neon-qbert.md).
`queue-43-qbert-smoke.json` (smoke), `queue-44-qbert-QB45.json` (training), and
`queue-45-qbert-QB45-eval.json` (48 sampled games across two fresh cohorts) in
root `/x/Temp/kindle-neon-20261216`; reader `scratch-scripts/read_game.py`,
output `analysis/qb45.txt`.

2,000,000 actions in 177.5 minutes (187.8 actions/s) on never-used seed
`45007`, 124,977 updates (`12m/64x64/R16`), `--life-loss-terminal`, live
unfrozen spatial CDP encoder (`--cdp-target-ema-rate 0.002`, temporal-delta
VICReg `0.2 / 0.01`), paired shadow EMA (`0.0001`), `--actor-entropy 3e-4` cut
to `3e-6` and LR cut `0.25x` at update `75,000` (1.2M actions), `T=1.0` acting
throughout. **Zero teacher guidance, zero action overrides, zero encoder
freeze, zero offline averaging.** All 124,977 learner reports finite, 0
truncations, 0 GPU fault records.

## Declared readings (single `2000000` shadow-EMA checkpoint, sampled play `T=1.0, unimix=0.0, --life-loss-reset`)

| Cohort | Games | Mean | Median | Range | First pyramid (≥ 1,525) | ≥ 15,000 | Truncations |
|---|---:|---:|---:|---|---:|---:|---:|
| `4002201001` | 24 | **9,115.62** | 9,300.00 | 8,150–9,425 | **24/24 (100%)** | 0/24 | 0 |
| `4002202001` | 24 | **9,145.83** | 9,300.00 | 8,300–9,450 | **24/24 (100%)** | 0/24 | 0 |
| **Pooled** | **48** | **9,130.73 ± 44.18** | **9,300.00** | **8,150–9,450** | **48/48 (100%)** | **0/48** | **0** |

Gate verdict: **first-pyramid bar passes (48/48 = 100%)**, **15,000 mean gate
not met** (9,131 vs. 15,000).

## Training curve and diagnosis

| Window | Episodes | Mean | Median | Max |
|---|---:|---:|---:|---:|
| 0k–200k | 418 | 444.20 | 550.00 | 1,350 |
| 200k–400k | 246 | 2,063.92 | 1,275.00 | 5,075 |
| 400k–600k | 231 | 4,550.11 | 4,700.00 | 5,350 |
| 600k–800k | 212 | 4,747.64 | 4,800.00 | 5,650 |
| 800k–1,000k | 191 | 4,828.93 | 4,875.00 | 5,750 |
| 1,000k–1,200k | 175 | 5,156.14 | 5,350.00 | 5,875 |
| 1,200k–1,400k | 147 | 5,921.43 | 5,425.00 | 8,825 |
| 1,400k–1,600k | 135 | 8,205.74 | 8,800.00 | 8,950 |
| 1,600k–1,800k | 133 | 8,502.26 | 8,800.00 | 10,750 |
| 1,800k–2,000k | 112 | 8,987.28 | 9,100.00 | 10,800 |

Diagnostic inspection of the training and evaluation logs shows two clear
bottlenecks, not representation collapse (`raw_kl` stayed 1.65–4.54, `cdp` loss
0.017–0.041):

1. **Base actor entropy `3e-4` was too high for Qbert's 18-action space:** from
   200k to 1.2M actions policy entropy sat at `2.40–2.68` nats (out of
   `ln(18) = 2.89`), pinning online returns flat around 4,550–5,156 for 700k
   actions. The instant entropy dropped at 1.2M, policy entropy fell to `1.42`
   nats and returns jumped +3,831 points to 8,987 (max 10,800).
2. **Premature 4× LR cut at 1.2M starved Level 2 learning:** `QB45` reliably
   clears all four rounds of Level 1 (~8,550 pts) and flips ~10–15 cubes of
   Level 2 Round 1 (~9,300 pts), then spends 400–1,087 steps safely hopping
   around already-flipped cubes before losing its remaining lives. Because it
   only reached Level 2 *after* the 4× LR cut at 1.2M, it had too little
   full-LR experience in Level 2/3 before the 2.0M budget ended.

## Next
[`QB49`](../experiments/2026-12-26-neon-qbert-QB49.md): lower base actor
entropy (`3e-5` from step 0, dropping `0.1x` to `3e-6` at 2.4M), keep full
learning rate through 2.8M (dropping `0.25x` at 2.8M), and train for 4.0M
actions (`~5.9` hours) on never-used seed `49009`.
