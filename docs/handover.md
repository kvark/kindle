# CDP machine handover

Read [AGENTS.md](../AGENTS.md) for working constraints, the
[roadmap](kindle_single_life_dreamer_plan.md) for retained results and gates,
and [PR31](https://github.com/kvark/kindle/pull/31) for the live dashboard.
The five-game goal remains unfinished. Detailed experiment history belongs in
those reports; historical “next” paragraphs do not authorize restarting jobs.

## Handover — December 26

[AGENTS.md](../AGENTS.md) ("Current work") holds the state, the reading rules
and the host rules; this section is what the next owner needs first. The
November 10 to 15 text it replaces is in Git at `27285479`.

### State

- **Breakout:** November 18 gate met on December 13 (`E15`+`E17`), and the
  `NEON-PLAN.md` live-encoder goal is **reached** (`R37`+`R41`, pooled 687 of
  1,152 = 59.6%, median 455.0; user ruling accepting the 1.2M internal restart).
- **Pong & Boxing (`NEON-PLAN`):** both pass at 400k actions in sampled play
  (`pong02` 15.17, 24/24 wins; `boxing03` 97.04, 24/24 wins; 1 seed each).
- **Freeway (`NEON-PLAN`, December 26):** **met unassisted on two never-used
  seeds** (`FW43` seed `43003`: **30.42 ± 0.09**, 48/48 ≥ 25; `FW47` seed
  `43019`: **31.15 ± 0.12**, 48/48 ≥ 25; combined **30.78**, **96/96 = 100%**
  ≥ 25, 0 truncations, zero action-override aid, zero teacher;
  [FW43](results/2026-12-26-neon-freeway.md),
  [FW47](results/2026-12-26-neon-freeway-second-seed.md)).
- **Qbert (`NEON-PLAN`, December 26):** **unaided sampled pass on `QB49`**
  (seed `49009`, 4.0M: **21,136.98** mean, median 21,700, **47/48 = 97.9%**
  genuine first-pyramid clears at **4.88 pyramids/game**, **47/48 ≥ 15k**, 0
  truncations; [report](results/2026-12-26-neon-qbert-QB49.md)), surpassing the
  prior teacher-guided recipe completely unaided. Second seed **`QB51`** (seed
  `51011`, 4.0M) independently discovered the known Atari 2600 Qbert Round-1
  Coily-lure infinite-point exploit (**65,436.46** mean across 24 games, 40/40
  games truncated at 25,000 actions, **0/24** first pyramids, 116.4 Coily
  lures/game; [report](results/2026-12-26-neon-qbert-second-seed.md)).
- **PR #31 CI:** **all three jobs green** (`Linux (lavapipe)`, `macOS (Metal)`,
  `Python bindings`) after fixing four Rust 1.101 Clippy lints and relaxing the
  lavapipe 4-layer CNN F32-vs-F64 forward tolerance in `networks/rgb/tests.rs`.
- **GPU idle:** no Kindle job is running; 0 GPU faults on this boot across all
  Breakout, Freeway, and Qbert runs.

### Completed December 24–26

- `R41` (Breakout 6.4M live-encoder second seed): 352/576 (61.1%), pooled with
  `R37` 687/1,152 (59.6%), goal reached ([report](results/2026-12-24-neon-single-command-restart-second-seed.md)).
- `FW43` & `FW47` (unassisted Freeway 500k, two seeds): 30.42 and 31.15,
  96/96 ≥ 25 ([FW43](results/2026-12-26-neon-freeway.md),
  [FW47](results/2026-12-26-neon-freeway-second-seed.md)).
- `QB45` (unaided Qbert 2.0M): 9,131, 48/48 first pyramids ([report](results/2026-12-26-neon-qbert-QB45.md)).
- `QB49` & `QB51` (unaided Qbert 4.0M, two seeds): `QB49` 21,137 (47/48
  genuine first pyramids, 4.88 pyramids/game), `QB51` 65,436 (0/24 first
  pyramids via Round-1 Coily-lure exploit) ([QB49](results/2026-12-26-neon-qbert-QB49.md),
  [QB51](results/2026-12-26-neon-qbert-second-seed.md)). No next GPU queue is
  queued or declared.

### What exists only on this machine

Git has the code, declarations and reports. These are not in Git and have no
other known copy; take them along on a move, and do not delete the roots:

| What | Where |
|---|---|
| `R41`, `R37`, `R35`, `N27`, `FW43`, `FW47`, `QB45`, `QB49`, `QB51` checkpoints | `/x/Temp/kindle-neon-20261216/{R41,R37,R35,N27,FW43,FW47,QB45,QB49,QB51}-*/final/` |
| Queues, drivers, readers, readings | same root: `queue-*.json`, `atari_vector_neon*.py`, `scratch-scripts/`, `analysis/` |
| The installed native build `65052a66` (source `8132c691`) | same root: `native-backup-8132c691/` |
| `E15` and `E17`, the December 13 agents | `/x/Temp/kindle-breakout-acting-20261207/averaged/E1{5,7}-mean-4000k-5200k-7` |
| `D60`, their donor encoder | `/x/Temp/kindle-breakout-lrdrop-20261122/D60-*/final/3600000` |

### Loose ends

- **PR31's CI is green** across `Linux (lavapipe)`, `macOS (Metal)`, and
  `Python bindings` after fixing four Rust 1.101 Clippy lints
  (`kindle/src/dreamer/replay.rs:402`, `replay.rs:670`,
  `networks/rgb/tests.rs:194`, `kindle-gym/examples/grid_world.rs:728`) and
  relaxing the lavapipe 4-layer CNN F32-vs-F64 forward tolerance in
  `networks/rgb/tests.rs:388`. The installed native build `65052a66` remains
  the semantically identical `8132c691` build (`native-backup-8132c691/`).
- **Gemini's idle `agy` session** wrote `N21` to `N27`; its quota returns
  about December 27. Only one owner should launch jobs.
- The user's other open points are listed in `AGENTS.md`, "Open, for the user".

## Storage cleanup — November 10

The [latest old-run/worktree cleanup](results/2026-11-10-storage-cleanup.md)
increases available space39.41 GB to316.20 GB(294.48 GiB) at completion.
Remove Meganeura's6.93 GB Cargo cache,three obsolete source worktrees,two stale
registrations,the unused plotting environment and393 empty old output directories.
All dirty/untracked worktree source has verified archives and tested recovery;
commits/branches remain reachable. Retain the patched Naga dependency.

The2,478 older logs now live in the verified4.48 GB archive at
`/x/Artifacts/kindle-log-archive-20261110`;restore before checking an old original
pathname. Models,shared checkpoints,current runtimes/data and280 protected input
hashes remain intact. Cleanup and recovery receipts: `/x/Artifacts/kindle-storage-cleanup-20261110`.
Earlier137 GB and671 MB cleanup passes remain recorded in their linked reports.
Retained artifacts can share hardlinks/sparse blocks;keep their bytes immutable.

## Preserved source and fresh-machine setup

The working branch is **`phase2-levjepa-evaluation`**, continuing PR31.
It now contains the qualified c8aeba28 library implementation directly, with
portable Git dependencies. There is no separate takeover branch to switch to.
The previous356-commit work history and detailed experiment corpus are retained
on [archive/phase2-before-cleanup-20261025](https://github.com/kvark/kindle/tree/archive/phase2-before-cleanup-20261025).
The working branch keeps current results, source and tests; no `runs/` tree,
raw experiment data or checkpoint history is committed.

| Dependency | Revision |
| --- | --- |
| [Meganeura](https://github.com/kvark/meganeura) | `e3215fa2393427db29282a2326b3a61c1cedeba1` (main) |
| [Blade](https://github.com/kvark/blade) | `d9112e26ab1244d9e206e7d27387295a28cb3fa3` (main) |
| Naga (wgpu trunk, dev-dependency) | `9964733300924e724b6d41ef268e7c2933f3dcdb` |

Since November 10 the source builds against upstream Meganeura main instead of
the preserved `handover/cdp-qualified-20261025` fork (`423d3736`/Blade `bbbc93b7`).
The fork's command cache, image views, convolution reuse, pooled tapes and
diagnostic-group APIs are gone; its `MEGANEURA_COMMAND_CACHE`,
`MEGANEURA_IMAGE_VIEWS`, `MEGANEURA_CONVOLUTION_WORDS`, `MEGANEURA_COPY_COMPOSITION`
and `MEGANEURA_CONVOLUTION_REUSE` flags are inert. The optional
actor-dynamics/expected-value parameter snapshots crossed the host from
November 10 until the November 15 repin on `e3215fa2`, whose
`Session::slot_buffer` accessor restores the same-queue device copy.
Retained runtimes under
`/x/Temp/*/runtime` keep their own fork binaries; the checkpoints they wrote
still load, but new learners are not byte-comparable to the fork's qualifiers.
Only the user merges PRs. Cargo fetches the dependency revisions without sibling
checkouts or old absolute paths. The prior handover verified329 library source files
against the measured implementation and passed CPU workspace/Python compilation.
`tools/handover/verify_sources.py` and its manifest (removed from the tree on
December 16, kept in Git at `7afbc3d9`) preserve the source receipt
and eight explicit cleanup differences: Rust formatting, actual dependency
revision reporting, and two stale CPU test repairs. Learning operations and
checkpoint architecture validation are unchanged. A separate Meganeura
portability repair records GPU commands directly on Metal/GLES, whose Blade
backends do not expose Vulkan secondary encoders; the Vulkan path is unchanged. The full CPU Rust suite passes
(127 tests;78 GPU tests ignored), as does formatting.
No GPU qualification or speed claim follows from CPU checks. Rebuilt binary
bytes can differ with paths, compiler and dependency metadata. On a new machine, rebuild instead of importing the original Linux/CPython3.14
binary. The current AMD machine already has qualified CPython3.13 packages; use
the installed build above and do not repeat its completed qualification.

Example setup (Python3.11+; original environment was3.14.4, Rust1.98.0):

```sh
git clone --branch phase2-levjepa-evaluation https://github.com/kvark/kindle.git
cd kindle
python3 -m venv python/.venv
. python/.venv/bin/activate
git show 7afbc3d9:tools/handover/requirements.txt > /tmp/kindle-requirements.txt
python -m pip install -r /tmp/kindle-requirements.txt
cd python
maturin develop --release --locked
cd ..
```

The requirements record the source machine's versions, rather than silently
upgrading the environment. Install the target's Vulkan driver and obtain Atari
ROMs separately; ROMs and the Python virtual environment are not in the transfer.
A release build is not a successful GPU initialization check.

The original NVIDIA runtime enabled the flags below. This is historical
configuration, not a command for the current AMD machine: in particular,
`KINDLE_DEVICE_TARGETS=1` is unavailable here. Use each active declaration's exact
environment instead of copying this block.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MEGANEURA_COMMAND_CACHE=1 KINDLE_DEVICE_MEANS=1
export MEGANEURA_IMAGE_VIEWS=1 MEGANEURA_CONVOLUTION_WORDS=1
export MEGANEURA_COPY_COMPOSITION=1 KINDLE_DEVICE_TARGETS=1
export MEGANEURA_CONVOLUTION_REUSE=1
```

Select the target GPU/ICD using that machine's actual configuration. Do not copy
`MEGANEURA_DEVICE_ID=0x2c02`,5080 name assertions, old driver versions or boot IDs
onto another GPU. Declare actual device/driver expectations for the host guard.
These flags retain the qualified implementation; capability fallbacks and
performance on other GPUs still need checking.

## Transfer package

Historical shared destination: **`/mnt/data/kindle-handover-20261025`**.
That pathname is absent at the November10 cleanup check. The retained local
extraction is `/x/Temp/kindle-amd-20261025/handover`; all eight files of its
two original checkpoint sets still match the October25 availability receipt.
This cleanup does not modify `/mnt/data`. The archive/bundle details below
describe the original transfer package, rather than a new verification that
the historical shared directory is present.

`manifest.json` identifies every included artifact by original path, size and
SHA256. `archive-review.json` records independent verification of all304 members.
The artifact archive is392,172,204 bytes (about374MiB); it contains no build caches.
`README.md` there lists package contents and source revisions. Source Git bundles
provide an additional fallback to the pushed branches.

Extract into a new local directory, after checking the archive SHA256 against
the manifest. Never extract over an existing run. The archive includes:

- `context64/frozen-checkpoint`: recovered867-update B2/T64 weights, and the
  successful frozen-restore review. See the recovery note below.
- `breakout-b8/2m-frozen`: recovered source-control export from the warm-start
  evaluation, learner counter499939 and environment counter2027152. All346
  tensors are finite. It is a frozen derivative of the2M control; the complete
  original training logs and initial/500k checkpoints are not included.
- `diagnostics`: retained PMU captures and prepared pre-submission collector.
- `original-runtime`: original native package, build receipt and example helpers.
  Historical scripts contain absolute paths and host pins: treat as evidence,
  not ready-to-run controllers on another machine.

**Originals located:** the shared-drive cleanup moved the runs to
`/x/Artifacts/shared-drive-cleanup-20261025` on the original machine; they were
not lost. Verified original checkpoints are:

- `kindle-cdp-breakout-context64-20261023.5OA15Iew/smoke/checkpoints/4096`:
  learner867, environment4096.
- `kindle-cdp-breakout-budget-20261021.wqYChxy8/checkpoints/2000000`:
  learner499939, environment2000000.

Both originals match all346 tensors in their corresponding shared-package
frozen exports exactly. The exports have advanced environment counters5120 and
2027152; preserve their metadata rather than relabeling them as original saves.
The shared package remains usable without transferring the whole local archive.
Use the saved originals when their original counters or full run evidence are
needed. Neither version preserves replay, games, RNG or live belief.

For historical artifact paths, look under the relocated run directory above.
The package is deliberately not a copy of every profiling dump or checkpoint.

## Original arrival procedure — completed on this AMD machine

The following describes the October25 transfer protocol. Its initialization,
restore and fresh context experiments are complete. Do not execute this list
again on the current machine or treat its BF16 recipe as current AMD settings.
Use the active work above and Auto precision. A genuinely new machine needs
its own bounded host qualification, not a repetition of completed learning.

1. Build the preserved runtime and record source, compiler, Python, GPU and driver
   identity. Check available memory/disk. No backend port or optimization first.
2. Run a bounded initialization/frozen restore under `gpu_host_guard.py` or
   `run_gpu_queue.py`, using the recovered867-update checkpoint and an output
   directory created for this check. Use eight environments, native observation
   size, the published Atari protocol and sticky actions.25. Frozen evaluation
   must produce zero updates and preserve all346 tensors. A1024-action check
   suffices for this startup boundary; it is not a learning evaluation.
3. If initialization succeeds, finish the smoke review and run the declared
   fresh Breakout1009 B2/T64 life, with500k and2M checkpoints and the actual
   initial control. Eight streams;128 replay positions/update;ratio32;12M/BF16;
   centered CDP and action-effects coefficient1; no Freeway action aid. Expect
   first update at action632,124843 updates at500k,499843 at2M. Full life is
   fresh, not a continuation from the smoke or prior warm-start8M model.
4. Evaluate fixed milestones with24 natural sampled episodes each (three per
   stream), zero updates and full replay/videos. Compare to retained B8/T16
   scores58.83/98.21/1.42. Disclose different hardware/build, and the coupled
   sequence-length/independent-batch change. Review before any extension or seed
   replication. Stronger Qbert learning follows useful Breakout evidence.

See the existing runner's `--help` and the archived declarations for the complete
protocol. Do not launch the old absolute-path `run.py train` unchanged. Retain
ordinary guard checks, accounting and actual-initial/frozen comparisons; do not
turn relocation into another weeks-long qualification matrix.

## GPU fault scope

On the original host, ordinary restore repeatedly produced Xid62/PMU halt on
615.71.09 and595.91.07. One traced restore succeeded; an ASLR-preserving trace
later failed while waiting for the first world's device-local buffer fills,
before checkpoint loading/model execution. IOMMU errors followed30s later.
This localizes the wait, not the root cause. Neither hardware, driver/firmware
nor invalid runtime arguments are conclusively excluded.

No blind retries on a faulted device, and no automatic reset/reload/reboot.
The prepared collector records fill handles/capacities/offsets/sizes/values and
stops before Blade submit. Six CPU cases passed; native capture remains unrun.
Its ABI and symbols apply only to the original binary. On another healthy GPU,
start with the bounded restore above; do not inherit a historical machine-wide
stop or presume the failure reproduces there. Stop and collect evidence if it
actually faults. No training was launched during this handover.

## What not to redo

Do not restart Pong2M, the rejected B32 Freeway recipe, unchanged Breakout
warm-start extensions, the45-run old matrix, kernel geometry sweeps or JAX parity.
No concurrent/swarm learner project. Current five-game scores and limitations
are in the roadmap. User-authored `TASK.md` and `docs/cdp-claude-feedback.md`
are now tracked unchanged as historical intent/review, not current measurements.
