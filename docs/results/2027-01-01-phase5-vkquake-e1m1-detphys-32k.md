# Phase 5 — Deterministic-Physics `vkQuake` E1M1 Live Learning (`32k` Decisions, Full Stack)

Date: 2027-01-01
Branch: `phase5-vkquake-competence` (stacked on `phase4-warmstart-pointer-memory`)
Host: RX 7900 XT (RADV NAVI31), boot `18e65cf3-679d-4673-9650-170b6eac9484`, `0` GPU faults.
Retained run roots under `/x/Temp/kindle-phase2-20261229/`:
- `guards-phase5-detphys-smoke/` (`queue-28`: 256-step deterministic-physics verification)
- `guards-phase5-detphys-32k/` (`queue-29`: `random-8k`, `live-32k`, `eval-8k`)

## Root Cause Found & Fixed in `vkquake_gpu.rs`

Inspecting `frames.jsonl` from the earlier `cleanaxes-live-12k` run revealed a simulation-stepping bug in `vkquake_gpu.rs`'s generated `autoexec.cfg`:
- `host_maxfps 0` triggers `vkQuake`'s `Max_Fps_f` (`host.c`) to enable wall-clock renderer/server isolation (`host_netinterval = 1/72s`), which activates whenever `host_maxfps <= 0 || host_maxfps > 72`.
- Under `host_netinterval > 0`, fast acting frames (`~1 ms`) skipped `Host_ServerFrame` completely (leaving `pos`/`yaw` frozen on 75% of decisions), while `~200 ms` `learn_scheduled` pauses caused single-step `~72°` yaw jumps and limited a 256-step episode to ~1.1s of actual in-game movement.
- **Fix (`kindle-gym/examples/vkquake_gpu.rs`):** Set `host_maxfps 72` (`host_netinterval = 0`) and added `--sim-fps` (`host_framerate = 1 / sim_fps`), plus per-episode `min_health` combat tracking. Every rendered frame now runs exactly one deterministic `host_framerate` server physics tick regardless of learner update duration.

## Experiment Declaration & Results (`queue-29`)

Protocol: Native Vulkan FD capture (`--sim-fps 30 --action-repeat 2` = exact `15 Hz` decisions, `66.7 ms` game time/step), `Size12M` live-RGB CDP (`500×`), `128×128 + SpatialTokenProjector(32) + EpisodicMemory(32)` (GPU `4×4×3` summaries), mutually-exclusive hybrid FPS `ActionSpec` (`Discrete(3) × 3 + MultiBinary(1)`), sparse `+1.0` novel `96×96` cell + `+5.0` kill reward, `is_terminal` on death, `episode_steps = 512` (`34.1s` in-game/ep), `stuck_steps = 128`, `replay_capacity = 65,536`, `train_ratio = 64`, `disagreement_scale = 0.1`, `lr = 1e-4`, `warmup = 200`, zero demos, pure RL.

| Arm | Decisions / Updates | Wall Time | Mean Cells/Ep (Peak) | Mean Max Dist (Peak) | Total Rew / 8k | Unique Cells | Combat Eps (`min_hp < 100`) / Kills / Deaths | Smooth Steps / `dyaw > 30°` | Act `p50 / p95` | Update `p50` / Sust. TR @ 15 Hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `random-8k` (16 eps) | 8,192 / 0 | 229.2s | `17.62` (`30`) | `600.1` (`1040.7`) | `266` | `39` | `0/16` / `0` / `0` | `99.8%` / `0` | `1.60 / 1.64 ms` | — |
| **`live-32k`** (64 eps) | **32,768 / 8,109** | **2317.8s** | **`31.23`** (`Q1 22.44 → Q4 35.50`, peak **`44`**) | **`970.4`** (`Q1 767.1 → Q3 1047.3`, peak **`1224.6`**) | **`489`** (`1,955` total) | **`52`** | **`28/64 (44%)` / `4` / `1`** | **`99.0%` / `0`** (`max 27.0°`) | **`1.53 / 1.59 ms`** | **`210.7 ms` / `81.0`** |
| **`eval-8k` (resumed, frozen, 16 eps)** | **8,192 / 0** | **229.2s** | **`34.50` (`+95.8%` vs random, peak `39`)** | **`1044.3` (`1.74×` random, peak `1046.0`)** | **`536` (`2.02×` random)** | **`42`** | **`6/16 (38%)` / `0` / `0`** | **`97.9%` / `0`** | **`1.61 / 1.64 ms`** | **— (frozen)** |

### Quartile Learning Progression (`live-32k`)

| Quartile | Episodes | Mean Cells/Ep | Mean Max Dist | Kills | Combat Eps |
| --- | --- | --- | --- | --- | --- |
| Q1 (0–8k) | 16 | `22.44` | `767.1` | `0` | `2` |
| Q2 (8k–16k) | 16 | `32.44` | `1026.1` | `2` | `8` |
| Q3 (16k–24k) | 16 | `34.56` | `1047.3` | `1` | `11` |
| Q4 (24k–32k) | 16 | `35.50` | `1041.0` | `1` | `7` |

### Declared Bars Verdict
1. **Deterministic physics (`> 95%` smooth steps, zero wall-clock teleports):** **MET** (`97.9%–99.8%` smooth movement; across `32,577` non-reset `live-32k` steps, `dyaw` `p50 = 13.5°`, `max = 27.0°`, **`0` steps `> 30°`**).
2. **Real-time & hardware hygiene (`p95 <= 15 ms`, `TR >= 64`, `0` readbacks/faults):** **MET** (`p95 = 1.59–1.64 ms`, `sustainable_tr_15hz = 81.0`, `0` readbacks, `host_guard_passed = true` on all 3 arms, `0` GPU faults, `1.7 GB` peak RSS).
3. **Held-out competence gain (`eval-8k` vs `random-8k`, bars `>= +35%` cells, `>= 1.5×` dist, `max_dist >= 500`):** **MET** — frozen checkpoint restore achieved **`+95.8%` cells/ep (`34.50` vs `17.62`)**, **`1.74×` mean max dist (`1044.3` vs `600.1`, all 4 eval quartiles `1043–1045`)**, **`2.02×` total reward (`536` vs `266`)**, shifted Forward/Back key ratio from `1.0×` to **`16.5×` (`79.2% W / 4.8% S`)**, engaged enemies on `38%` of held-out episodes (`44%` live + `4` live E1M1 kills), and pushed down to `X = -176, Z = -224` into the lower bridge/slime hall (`52` unique cells).
