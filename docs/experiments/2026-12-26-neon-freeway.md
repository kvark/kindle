# 2026-12-26 — `FW43`: `NEON-PLAN` live-encoder Freeway (unassisted)

## Why
Breakout's `NEON-PLAN.md` live-encoder goal is reached (`R37`+`R41`), and Pong
(`pong02`: 15.17, 24/24) and Boxing (`boxing03`: 97.04, 24/24) already pass
their gates in sampled play at 400k actions. The user directed continuing
`NEON-PLAN` on the remaining Atari games (Freeway and Qbert).

Earlier retained Freeway results (October 25, 1M/RGB32/R32, 500k) reached
31.04/32.00 (24/24) only with a 5% persistent-uniform 16-action training aid,
while an unassisted 3-seed cohort passed on 2/3 seeds (31.83, 30.58, 0.00).
Here we test the `NEON-PLAN` live-encoder recipe (`12m`, `64x64`, spatial
centered CDP, EMA target encoder, temporal-delta VICReg, paired shadow
world+policy EMA) with Kindle's domain-general intrinsic curiosity
(`--disagreement-scale 1.0`) and **zero action-override aid, zero teacher,
zero encoder freeze, zero offline averaging**.

## Smoke (`queue-40-freeway-smoke.json`, root `/x/Temp/kindle-neon-20261216`)
4,096-action smoke + 1-episode-per-env restore check verifying graph
compilation, VRAM headroom, finite losses, throughput, and shadow-EMA restore
with `--disagreement-scale 1.0` + `--cdp-spatial` + `--cdp-target-ema-rate
0.002` + `--world-ema-rate 0.0005 --policy-ema-rate 0.0005`.

## Run (`queue-41-freeway-FW43.json`, root `/x/Temp/kindle-neon-20261216`)
- Environment: `ALE/Freeway-v5`, `--atari-protocol published`,
  `--sticky-actions 0.25`, 18 actions, `--observation-size native`,
  `--num-envs 8`.
- Driver: `/x/Temp/kindle-neon-20261216/atari_vector_neon7.py` (sha256
  `a09ecb2e...`, identical to `python/examples/atari_vector.py`), native build
  `65052a66` (source `8132c691`).
- Seed: never-used seed `43003`.
- Budget: `500,000` actions, `--train-ratio 32` (~62,500 updates), `12m`,
  `64x64`, `B16/T16`, `--replay-compact`, `--replay-capacity 100000`, Auto
  precision.
- Live encoder & shadow EMA: `--cdp --cdp-centered --cdp-spatial
  --cdp-target-ema-rate 0.002 --cdp-vicreg-variance 0.2
  --cdp-vicreg-covariance 0.01 --encoder-learning-rate 4e-5
  --world-ema-rate 0.0005 --policy-ema-rate 0.0005`.
- Behavior & exploration: `--behavior-learning-rate 8e-5 --replay-value-scale
  1.0 --actor-critic-gradient --actor-unimix 0 --actor-entropy 3e-4
  --disagreement-scale 1.0`. No action-override aid, no teacher, no restart.
- Checkpoints every `250,000` actions (`final/250000`, `final/500000`).

## Reading (`queue-42-freeway-FW43-eval.json`)
Fixed final checkpoint `final/500000` (shadow EMA, single checkpoint, no
checkpoint selection) evaluated in DreamerV3's standard sampled play
(`--action-temperature 1 --action-unimix 0`), unaided, zero updates, on two
never-used 24-episode cohorts (`4002101001` and `4002102001`, 48 games total;
`--episodes-per-env 3` × 8 lanes each):

1. **Freeway gate:** mean score ≥ **25.0** crossings on each cohort and pooled,
   at least **90%** of episodes reaching 25 crossings (≥ 22/24 per cohort,
   ≥ 44/48 pooled), **0** truncated episodes.
2. **Numerical & host hygiene:** all learner reports finite, **0** GPU fault
   records, encoder not collapsed.
3. **Second seed:** if `FW43` passes cleanly, confirm on a second never-used
   seed (`43019`, separate declaration) to verify unassisted reliability. If
   `FW43` fails to discover crossings unassisted (mean < 25), diagnose from the
   training curve before choosing the next intervention.

## Predictions
- Unassisted `FW43` passes the ≥25 / ≥90% Freeway gate: 75% (disagreement
  curiosity + non-collapsing 64×64 live encoder should reliably discover
  crossings early and exceed 29–32 crossings by 500k).
- Wall time: ~70–95 minutes on RX 7900 XT.

## Limits
Single seed first; confirmation on a second seed is needed before claiming
unassisted Freeway reliability (historically 1/3 unassisted 1M/RGB32 seeds
stalled at 0).
