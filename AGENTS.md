# Kindle working direction

Kindle learns while acting. Games are the first testbed; sparse explicit rewards
and human guidance are allowed. Favor minimalism, expressiveness, safety and
speed. Keep learning/inference native on Meganeura + Blade. Python is for game
adapters, reference controls and analysis. Follow `/mnt/data/GUIDELINES.md` when
available. Only the user merges PRs; commits and pushes are allowed.

## Start here

- [Modern games plan](docs/modern_games_plan.md): five-phase post-Atari
  architecture and experiment plan (continual plasticity, hybrid/spatial
  actions, high-res live vision, long-horizon memory, real-time native games).
- [NEON-PLAN.md](docs/neon_plan.md): Atari live-learning architecture and training plan.
- [Atari evaluation summary](docs/results/2026-12-26-neon-five-game-summary.md):
  retained live-encoder sampled-play results across Pong, Boxing, Breakout,
  Freeway and Qbert.
- [Roadmap](docs/kindle_single_life_dreamer_plan.md): priorities and next steps
  after Atari.
- [PR31](https://github.com/kvark/kindle/pull/31): live status dashboard. Update
  its description when status changes; do not create a separate `STATUS.md`.
- Detailed October–December experiment logs, `docs/handover.md`, and the
  December 13 frozen-donor recipe (`E15`/`E17`) are preserved on
  `archive/phase2-full-history-20261228` (and older history on
  `archive/phase2-before-cleanup-20261025`).

## Experiment and evaluation discipline

- **With any doubt, a gate counts as not met.**
- Declare each experiment before launch (bars, predictions, limits), launch
  queues by hand, and do not override a declared reading post hoc. Distinguish
  development/tuned runs from held-out confirmation seeds.
- Evaluate in DreamerV3's plain categorical sampled play
  (`--action-temperature 1 --action-unimix 0`), zero updates, on never-used
  cohorts under the published Atari protocol (`sticky_actions=0.25`, 18 actions).
- Life-terminal agents (`--life-loss-terminal`) must be evaluated with
  `--life-loss-reset`.

## Build, test and GPU discipline

- Dependencies: upstream [Meganeura](https://github.com/kvark/meganeura)
  (`e3215fa2`) and [Blade](https://github.com/kvark/blade) (`d9112e26`).
- Run heavy builds, test suites, and CPU analysis inside a memory-capped
  `systemd-run --user -p MemoryMax=12G` unit (passing `PATH` with `~/.cargo/bin`
  and `python/.venv/bin`). Do not run `maturin develop` while a GPU queue runs.
- Use `python/.venv/bin/python` for NumPy, ALE and `kindle` scripts.
- Run GPU jobs one at a time under `python/examples/run_gpu_queue.py` with
  `MEGANEURA_DEVICE_ID=0x744c` and Auto precision (`--training-precision auto`).
  Never reset/reload the GPU driver automatically on a kernel fault; stop and
  report evidence to the user.
- **GPU sharing:** other local projects share the RX 7900 XT and disk. Check
  host health (boot ID, dated kernel journal faults, VRAM idle, disk free) and
  active GPU users before launching. Accommodate peer requests by pausing our
  queue (`systemctl --user freeze UNIT`), and thaw only after release and a
  dated kernel-log check. Avoid disk-heavy scans or reading full logs while a
  GPU job is running.
- **Retained run roots:** never delete retained training/evaluation/donor roots
  under `/x/Temp/kindle-*` (including `/x/Temp/kindle-neon-20261216` and the
  `/x/Temp/kindle-breakout-*` donor/result roots) or `/mnt/data`.
- Update PR31 with `gh api -X PATCH repos/kvark/kindle/pulls/31 -F body=@FILE`
  (`gh pr edit` fails on a deprecated GraphQL field). Keep `runs/`, weights,
  logs and videos outside Git.
- Never merge PRs on the user's behalf.
