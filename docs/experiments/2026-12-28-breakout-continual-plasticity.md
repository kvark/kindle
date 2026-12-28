# 2026-12-28 — Phase 1: Breakout continual plasticity (`CP01`–`CP03`)

## Objective

Replace the hard-coded `--restart-actions 1200000` hack used by `R37`/`R41` on
Breakout with a principled, time-invariant mechanism that also scales to higher
replay ratios (`R64+`) required by real-time play (15 decisions/s).

## Matched Control & Empirical Diagnosis

- **Exact matched control: `N27`** (`/x/Temp/kindle-neon-20261216/`, never
  restarted). `CP01`'s command differs from `N27` in **one flag**
  (`--l2-init-rate 0.00001`). `N27` reads **135/288** on Set A and **50.7%**
  across 576 games (`50.3%` pooled across 1,152 games without restart), vs.
  `R37`+`R41`'s **687/1,152 (59.6%)** with the 1.2M restart.
- **Stored weight-norm measurement (`R37` vs `N27`, optimizer state excluded):**
  - Initial: world non-encoder `135`, actor `39`, critic `39`.
  - `R37` at 1.2M (pre-restart): `529 / 46 / 88`; at 2.4M (1.2M post-restart):
    `532 / 46 / 90`; at 6.4M: `729 / 51 / 118`.
  - `N27` at 6.4M (never restarted): `718 / 51 / 128`.
- **Consequence:** Global L2 weight norms at 6.4M are nearly identical between
  restarted (`R37`) and non-restarted (`N27`). The 1.2M restart worked by giving
  a **fresh downstream agent (RSSM, world heads, actor, critic, fresh LaProp
  moments) starting on an already-mature encoder** before the 2.4M cuts — NOT by
  finishing at smaller global norms.
- Therefore, Phase 1 tests **two distinct hypotheses** in order:
  1. **`CP01` (Arm A — L2-Init regenerative regularization, running):** holds
     non-encoder weights continuously much closer to $\theta_0$ (`--l2-init-rate
     1e-5`, half-life ~69k updates) with zero discontinuity.
  2. **`CP02` (Arm B — Downstream warmup on a maturing encoder):** closer analog
     to the restart — trains the CNN + CDP + VICReg at full rate while ramping
     downstream RSSM/behavior learning rate up over the early encoder-formation
     window so downstream heads do not lock onto unformed visual features.
  3. **`CP03` (Arm C — Periodic soft reset / Shrink-and-Perturb, if needed)** and
     **Gate 1b (schedule-free)** / **Gate 1c (`R64+` high replay ratio)**.

## Experiment Design & Evaluation Protocol

1. **Pre-launch smoke (`CP00-smoke`, completed Dec 28):**
   - `4,096` actions / `233` updates with `--l2-init-rate 1e-5`: finite losses,
     **147.24 actions/s**, **4,285 MiB VRAM**, 0 GPU faults.
2. **Build-parity control (`CP00-parity`, 4,096 actions, after `CP01` finishes):**
   - Repeat `N27` for 4,096 actions with `--l2-init-rate` **off** on the `CP01`
     binary (`4ce46cb7…`) and verify tensor-for-tensor parity against stored
     `N27`, isolating any `CP01` delta strictly to `--l2-init-rate`.
3. **Arm A (`CP01`, seed `51003`, 6.4M actions, running):**
   - Exact `N27` command + `--l2-init-rate 0.00001` (zero `--restart-actions`).
   - Unit: `kindle-cp01-breakout-20261228.service`, root
     `/x/Temp/kindle-plasticity-20261228/CP01-l2init1e5-6400k-s51003`.
4. **Evaluation bar (24 never-used cohorts = 576 games, matching `R37`/`R41`):**
   - Single shadow-EMA checkpoint at 6.4M (`final/6400000`), plain categorical
     sampled play (`--action-temperature 1 --action-unimix 0`, `--life-loss-reset`),
     Set A (12 cohorts, 288 games) + Set B (12 cohorts, 288 games) = **576 games**.
   - **Pass bar (Gate 1a):** $\ge \mathbf{322 / 576}$ (55.9%, doubt bar matching
     `R37`/`R41`, significantly above `N27`'s 50.7%), median $\ge 437$, 0 games
     cut below 864, 0 serve waits, encoder effective dims $\ge 140$.
   - **Fail / stop rule (no undefined gap):** $< 322 / 576$ counts as **not
     met** for Gate 1a. Measure per-layer weight norms, dormant units, and
     encoder dims on `CP01`'s saved checkpoints before proceeding to Arm B (`CP02`,
     downstream warmup on a maturing encoder).
   - If `CP01` meets Gate 1a ($\ge 322 / 576$), run held-out confirmation seed
     before claiming Gate 1a met, then proceed to Gate 1b (schedule-free) and
     Gate 1c (`R64+` real-time replay ratio).
   - Any GPU kernel fault stops the queue immediately for user review.
