"""CPU-only vector accounting with descriptive episode counts, not game wins."""

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import struct

from ._exploration import EXPLORATION_PROTOCOL, PersistentExploration
from ._qbert_guidance import GUIDANCE_KINDS, QbertGuidance
from ._breakout_guidance import GUIDANCE_KINDS as BREAKOUT_GUIDANCE_KINDS, BreakoutGuidance


VECTOR_PROTOCOL = "kindle-vector-v2"
EPISODE_EVALUATION_PROTOCOL = "kindle-vector-v5"
EPISODE_EVALUATION_PROTOCOLS = ("kindle-vector-v4", EPISODE_EVALUATION_PROTOCOL)


def episode_summary(episodes):
    for episode in episodes:
        if type(episode["episode_return"]) not in (int, float):
            raise ValueError("episode return must be a finite scalar")
        require_numbers(episode["episode_return"])
        if (type(episode["terminated"]) is not bool or type(episode["truncated"]) is not bool
                or not (episode["terminated"] or episode["truncated"])):
            raise ValueError("invalid completed episode boundary")
    mean = sum(episode["episode_return"] for episode in episodes) / len(episodes) if episodes else None
    if mean is not None:
        require_numbers(mean)
    return dict(completed_episodes=len(episodes),
                natural_episodes=sum(ep["terminated"] and not ep["truncated"] for ep in episodes),
                truncated_episodes=sum(ep["truncated"] for ep in episodes),
                positive_return_natural_episodes=sum(ep["terminated"] and not ep["truncated"] and ep["episode_return"] > 0 for ep in episodes),
                mean_completed_return=mean)


def require_numbers(value):
    if isinstance(value, dict):
        for child in value.values():
            require_numbers(child)
    elif isinstance(value, list):
        for child in value:
            require_numbers(child)
    elif type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("learner report contains a non-finite or non-numeric value")


def audit_terminal_replay(config, report):
    fraction = config.get("terminal_replay_fraction")
    sampling = report.get("replay_sampling")
    if fraction is None:
        if sampling is not None:
            raise ValueError("undeclared terminal replay report")
        return
    require_numbers(fraction)
    if not 0 <= fraction <= 1 or config.get("video_encoder") is not None:
        raise ValueError("invalid terminal replay configuration")
    fields = {"fresh_sequences", "uniform_sequences", "terminal_sequences",
              "eligible_terminal_sequences", "terminal_rows"}
    if (not isinstance(sampling, dict) or set(sampling) != fields
            or any(type(n) is not int or n < 0 for n in sampling.values())):
        raise ValueError("invalid terminal replay report")
    batch, length = config["batch_size"], config["batch_length"]
    selected = sampling["terminal_sequences"]
    if sampling["fresh_sequences"] + sampling["uniform_sequences"] + selected != batch:
        raise ValueError("terminal replay route counts differ from batch size")
    if selected and (fraction == 0 or sampling["eligible_terminal_sequences"] == 0):
        raise ValueError("terminal replay selected an unavailable route")
    if not selected <= sampling["terminal_rows"] <= batch * length:
        raise ValueError("terminal replay row count is inconsistent")
    if fraction == 1 and sampling["eligible_terminal_sequences"] and sampling["uniform_sequences"]:
        raise ValueError("terminal-only replay used the uniform route")
    gamma = struct.unpack("f", struct.pack("f", 1 - 1 / config["horizon"]))[0]
    expected = gamma * (1 - sampling["terminal_rows"] / (batch * length))
    target = report["world"]["replay_continuation_target_mean"]
    require_numbers(target)
    if abs(target - expected) > 5e-5:
        raise ValueError("terminal replay rows differ from continuation targets")


def audit(path):
    def check(condition, message):
        if not condition:
            raise ValueError(message)

    def f32(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    with Path(path).open() as source:
        header = json.loads(next(source))
        check(header["event"] == "run_start" and header["protocol"] in (
            "kindle-vector-v1", VECTOR_PROTOCOL, EXPLORATION_PROTOCOL, *EPISODE_EVALUATION_PROTOCOLS), "unknown vector protocol")
        count, config = header["num_envs"], header["config"]
        check(config.get("observation_kind", "features") in ("features", "rgb32", "rgb48", "rgb64", "rgb96", "rgb128", "rgb160"),
              "unknown observation geometry")
        check(type(count) is int and count > 0, "invalid stream count")
        check(type(header["steps"]) is int and header["steps"] > 0 and header["steps"] % count == 0, "invalid action budget")
        check(len(header["environment_seeds"]) == count and len(set(header["environment_seeds"])) == count, "environment seed identifiers must be distinct")
        if "observation_size" in header:
            check(header["observation_size"] in ("native", "64"), "unknown observation size")
            shape = header.get("observation_shape")
            check(isinstance(shape, list) and len(shape) == 3
                  and all(type(n) is int and n > 0 for n in shape) and shape[2] == 3,
                  "invalid RGB observation shape")
            check(header["observation_size"] != "64" or shape == [64, 64, 3],
                  "RGB64 observation shape differs")
            check(type(header.get("sticky_actions")) in (int, float)
                  and header["sticky_actions"] in (0.0, 0.25), "invalid sticky action probability")
        check(header["mode"] in ("train", "evaluate_sample", "evaluate_greedy"), "unknown action mode")
        if "training_action_mode" in header:
            check(header["training_action_mode"] in ("sample", "greedy"), "unknown training action mode")
            check(header["mode"] == "train" and header.get("restored_checkpoint") is None,
                  "training action mode requires fresh training")
        if "action_temperature" in header:
            temperature = header["action_temperature"]
            check(type(temperature) in (int, float) and math.isfinite(temperature)
                  and 2**-126 <= temperature <= float.fromhex('0x1.fffffep+127'),
                  "invalid action temperature")
            check(header["mode"] == "evaluate_sample" and header.get("restored_checkpoint") is not None,
                  "action temperature requires sampled frozen restore")
        if "action_unimix" in header:
            unimix = header["action_unimix"]
            check(type(unimix) in (int, float) and 0 <= unimix < 1, "invalid action unimix")
            check(header["mode"] == "evaluate_sample" and header.get("restored_checkpoint") is not None,
                  "action unimix requires sampled frozen restore")
        posterior_mode = header.get("posterior_mode", "sample")
        check(posterior_mode in ("sample", "greedy"), "unknown posterior mode")
        if "actor_posterior_samples" in header:
            samples = header["actor_posterior_samples"]
            check(type(samples) is int and 2 <= samples <= 16, "invalid actor posterior sample count")
            check(header["mode"] != "train" and header.get("restored_checkpoint") is not None,
                  "actor posterior averaging requires frozen restore")
            check(posterior_mode == "sample" and "action_temperature" not in header and "action_unimix" not in header,
                  "actor posterior averaging requires sampled live posteriors and no action temperature")
        if posterior_mode == "greedy":
            check(header["mode"] != "train" and header.get("restored_checkpoint") is not None,
                  "greedy posterior requires frozen restore")
        behavior_probe = header.get("behavior_probe")
        if behavior_probe is not None:
            check(behavior_probe == "live-posterior-v1" and header["mode"] != "train",
                  "behavior probe requires declared frozen evaluation")
        episode_target = None
        if header["protocol"] in EPISODE_EVALUATION_PROTOCOLS:
            episode_target = header["evaluation_episodes_per_stream"]
            check(type(episode_target) is int and episode_target > 0, "invalid episode budget")
            check(header["mode"] != "train" and header.get("restored_checkpoint") is not None,
                  "episode budget requires frozen restore")
        else:
            check("evaluation_episodes_per_stream" not in header, "undeclared episode budget")
        for field in ("batch_size", "batch_length", "replay_context", "replay_capacity", "action_count"):
            check(type(config[field]) is int and config[field] > 0, f"invalid {field}")
        require_numbers(config["train_ratio"])
        check(config["train_ratio"] >= 0, "invalid train ratio")
        replay_actor_scale = config.get("replay_actor_scale")
        actor_dynamics_scale = config.get("actor_dynamics_scale")
        actor_expected_value = config.get("actor_expected_value", False)
        check(type(actor_expected_value) is bool, "invalid expected-value actor mode")
        check(not actor_expected_value or (
            not config.get("actor_residual", False) and actor_dynamics_scale is None
            and replay_actor_scale is None and not config.get("actor_critic_gradient", False)),
            "expected-value actor combines incompatible objectives")
        if actor_dynamics_scale is not None:
            require_numbers(actor_dynamics_scale)
            check(actor_dynamics_scale > 0, "invalid actor dynamics scale")
        lower_bound = config.get("replay_actor_observed_lower_bound", False)
        check(type(lower_bound) is bool, "invalid observed lower-bound mode")
        disagreement = config.get("disagreement_bonus", False) and config.get("intrinsic_reward_scale", 0) > 0
        completed_values = config.get("replay_value_completed", False)
        check(type(completed_values) is bool, "invalid completed replay-value option")
        check(not completed_values or (not disagreement
              and not config.get("replay_actor_auxiliary_boundaries", False)
              and config.get("loss_scales", {}).get("replay_value", 0) > 0),
              "completed replay values require observed game returns and positive replay-value scale")
        check(not lower_bound or (replay_actor_scale is not None and disagreement),
              "observed lower-bound mode requires actor learning and active disagreement")
        if replay_actor_scale is not None:
            require_numbers(replay_actor_scale)
            check(replay_actor_scale > 0 and (not disagreement or lower_bound),
                "completed-return actor requires positive scale and observed rewards or explicit lower-bound mode")
        auxiliary_boundaries = config.get("replay_actor_auxiliary_boundaries", False)
        check(type(auxiliary_boundaries) is bool, "invalid auxiliary actor boundaries")
        check(not auxiliary_boundaries or (lower_bound and config.get("extrinsic_reward_scale", 1) >= 0
                                          and config.get("intrinsic_reward_scale", 0) >= 0),
              "auxiliary actor boundaries require lower-bound mode and nonnegative reward scales")
        life_boundaries = header.get("actor_return_boundary_kind")
        if life_boundaries is not None:
            check(life_boundaries == "breakout-raw-frame-life-loss-v1" and auxiliary_boundaries
                  and header["mode"] == "train" and header["environment"] == "ALE/Breakout-v5"
                  and header.get("restored_checkpoint") is None, "invalid life-boundary protocol")
            expected_hash = hashlib.sha256(Path(__file__).with_name("_return_boundaries.py").read_bytes()).hexdigest()
            check(header.get("actor_return_boundary_sha256") == expected_hash,
                  "life-boundary implementation differs")
        else:
            check("actor_return_boundary_sha256" not in header, "undeclared life-boundary source")
            check(not auxiliary_boundaries or header["mode"] != "train", "undeclared life boundaries")
        life_terminals = header.get("life_loss_terminal_kind")
        check(life_terminals is None or (life_terminals == "raw-frame-life-loss-episode-end-v1"
              and life_boundaries is None and header["mode"] == "train"
              and header.get("restored_checkpoint") is None)
              or (life_terminals == "raw-frame-life-loss-belief-reset-v1" and life_boundaries is None
                  and header["mode"] != "train" and header.get("restored_checkpoint") is not None),
              "invalid life-terminal protocol")
        open_loop = config.get("open_loop_supervision")
        if open_loop is not None:
            check(isinstance(open_loop, dict) and set(open_loop) == {"horizon", "scale"},
                  "invalid open-loop config")
            check(type(open_loop["horizon"]) is int
                  and 2 <= open_loop["horizon"] < min(config["batch_length"], config.get("world_backprop_length", 0)),
                  "invalid open-loop horizon")
            require_numbers(open_loop["scale"])
            check(open_loop["scale"] > 0 and config.get("observation_kind") in ("rgb32", "rgb48", "rgb64", "rgb96", "rgb128", "rgb160")
                  and config.get("loss_scales", {}).get("future_prediction", 0) > 0,
                  "open-loop supervision requires positive scale and CDP")
        centroid = config.get("color_centroid_supervision")
        if centroid is not None:
            check(isinstance(centroid, dict) and set(centroid) == {
                "scale", "channel", "background_scale", "region"}, "invalid centroid config")
            require_numbers(centroid)
            check(type(centroid["channel"]) is int and 0 <= centroid["channel"] < 3
                  and centroid["scale"] > 0 and centroid["background_scale"] > 0,
                  "invalid centroid channel/scales")
            geometry = config.get("observation_kind")
            check(geometry in ("rgb32", "rgb48", "rgb64", "rgb96", "rgb128", "rgb160"), "centroid requires RGB")
            region = centroid["region"]
            check(isinstance(region, list) and len(region) == 4
                  and all(0 <= value <= 1 for value in region), "invalid centroid region")
            x0, y0, x1, y1 = region
            side = int(geometry[3:])
            check(x0 < x1 and y0 < y1
                  and all(any(low <= (i+.5)/side < high for i in range(side))
                          for low, high in ((x0, x1), (y0, y1))), "empty centroid region")
        exploration = None
        guidance = False
        if header["protocol"] == EXPLORATION_PROTOCOL:
            check(header["mode"] == "train", "frozen evaluation cannot contain exploration overrides")
            breakout_guidance = header["exploration"].get("kind") in BREAKOUT_GUIDANCE_KINDS
            guidance = breakout_guidance or header["exploration"].get("kind") in GUIDANCE_KINDS
            minimal = False
            if guidance:
                game = "ALE/Breakout-v5" if breakout_guidance else "ALE/Qbert-v5"
                minimal = breakout_guidance and header["atari_protocol"] == "published-minimal"
                check(header["environment"] == game and (minimal or header["atari_protocol"] == "published")
                      and header["full_action_space"] is (not minimal) and header["observation_size"] == "native"
                      and header["observation_shape"] == [210, 160, 3]
                      and header["noop_max"] == 0 and header["action_repeat"] == 4,
                      "unsupported pixel guidance game or preprocessing")
            cls = (BreakoutGuidance if breakout_guidance else QbertGuidance) if guidance else PersistentExploration
            exploration = cls(header["exploration"], count, config["action_count"],
                              **(dict(action_meanings=header["action_meanings"])
                                 if guidance and minimal else {}))
            check(exploration.config["seed"] == config["seed"] == header["seed"], "exploration seed differs")
            from . import _exploration, _qbert_guidance, _breakout_guidance
            module = (_breakout_guidance if breakout_guidance else _qbert_guidance) if guidance else _exploration
            expected_hash = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            check(header["exploration_sha256"] == expected_hash, "exploration implementation differs")
            if guidance:
                from . import _pixel_guidance
                schedule_hash = hashlib.sha256(Path(_pixel_guidance.__file__).read_bytes()).hexdigest()
                check(header.get("guidance_schedule_sha256") == schedule_hash, "guidance schedule implementation differs")
        else:
            check(not {"exploration", "exploration_sha256"}.intersection(header), "undeclared exploration protocol")
        expert = config.get("expert_imitation")
        if expert is not None:
            check(isinstance(expert, dict)
                  and {"scale", "action_weights"} <= set(expert) <= {"scale", "action_weights", "world_gradient", "decay"},
                  "invalid expert imitation config")
            check(type(expert.get("world_gradient", False)) is bool, "invalid expert world gradient flag")
            require_numbers(expert["scale"])
            require_numbers(expert["action_weights"])
            check(expert["scale"] > 0 and isinstance(expert["action_weights"], list)
                  and len(expert["action_weights"]) == config["action_count"]
                  and all(weight >= 0 for weight in expert["action_weights"])
                  and any(weight > 0 for weight in expert["action_weights"]), "invalid expert imitation weights")
            check(header["mode"] != "train" or guidance, "expert imitation requires trusted guidance")
            decay = expert.get("decay")
            if decay is not None:
                check(isinstance(decay, dict)
                      and {"start_update", "end_update"} <= set(decay) <= {"start_update", "end_update", "actor_only"},
                      "invalid expert imitation decay")
                check(type(decay.get("actor_only", False)) is bool
                      and (not decay.get("actor_only", False) or expert.get("world_gradient", False)),
                      "invalid actor-only expert imitation decay")
                check(all(type(decay[key]) is int and 0 <= decay[key] < 2**64 for key in ("start_update", "end_update"))
                      and decay["start_update"] < decay["end_update"], "invalid expert imitation decay interval")
        expert_training = expert is not None and header["mode"] == "train"
        corrective = guidance and exploration.corrective_labels
        check(not corrective or expert_training, "corrective guidance requires expert imitation")
        training = header["mode"] == "train" and config["train_ratio"] > 0
        required = config["replay_context"] + config["batch_length"]
        samples = config["batch_size"] * config["batch_length"]
        video = config.get("video_encoder")
        check(video in (None, "frozen", "joint"), "unknown video encoder mode")
        if video:
            check(config["batch_length"] == 16 and config["replay_context"] == 1,
                  "causal video replay requires T16/context1")
        credit_per_action = f32(f32(config["train_ratio"]) / samples)
        replay = deque(range(count))
        replay_lengths = [1] * count
        # Reconstruct retained frame phases, independently of native slot/start
        # bookkeeping. A phase-15 arrival needs all 16 frames and its context.
        phases = [deque([0]) for _ in range(count)] if video else None
        next_phase = [1] * count
        actions = updates = 0
        credit = 0.0
        started = False
        pending_updates = 0
        pending_episodes = set()
        pending_resets = set()
        episode_lengths = [0] * count
        episode_returns = [0.0] * count
        total_rewards = [0.0] * count
        episode_counts = [0] * count
        natural_episode_counts = [0] * count
        natural_budget = header["protocol"] == EPISODE_EVALUATION_PROTOCOL
        budget_counts = natural_episode_counts if natural_budget else episode_counts
        last_frames = [0] * count
        last_flags = None
        final = None
        completed = []
        pending_life = []

        def push(stream, *, reset=False):
            if len(replay) == config["replay_capacity"]:
                oldest = replay.popleft()
                replay_lengths[oldest] -= 1
                if phases is not None:
                    phases[oldest].popleft()
            replay.append(stream)
            replay_lengths[stream] += 1
            if phases is not None:
                phase = 0 if reset else next_phase[stream]
                phases[stream].append(phase)
                next_phase[stream] = (phase + 1) % 16

        def settled():
            check(not pending_updates and not pending_episodes and not pending_resets, "incomplete vector round")

        for line in source:
            event = json.loads(line)
            check(final is None, "events after run_end")
            kind = event["event"]
            if pending_life and kind != "learner":
                # The stored episode restarts on the same frame after that tick's updates.
                for stream in pending_life:
                    push(stream, reset=True)
                pending_life.clear()
            if kind == "transition":
                settled()
                check(episode_target is None or min(budget_counts) < episode_target,
                      "actions after episode budget was reached")
                actions += count
                check(event["run_step"] == actions and event["vector_tick"] == actions // count, "vector/action counter mismatch")
                for field in ("actions", "rewards", "stored_rewards", "terminated", "truncated", "executed_action_frames"):
                    check(len(event[field]) == count, f"wrong {field} batch length")
                for field in ("actor_return_boundaries", "actor_return_losses", "actor_return_gains"):
                    if life_boundaries:
                        check(isinstance(event.get(field), list) and len(event[field]) == count,
                              f"wrong {field} batch length")
                    else:
                        check(field not in event, "undeclared actor-return boundaries")
                if life_boundaries:
                    check(all(type(value) is bool for value in event["actor_return_boundaries"]),
                          "invalid actor-return boundary flag")
                    check(all(type(value) is int and value >= 0 for field in ("actor_return_losses", "actor_return_gains")
                              for value in event[field]), "invalid life-change count")
                    check(event["actor_return_boundaries"] == [value > 0 for value in event["actor_return_losses"]],
                          "actor-return boundaries differ from life losses")
                if life_terminals:
                    flags = event.get("life_terminals")
                    check(isinstance(flags, list) and len(flags) == count and all(type(value) is bool for value in flags),
                          "invalid life-terminal flags")
                    check(not any(life and (terminal or truncated) for life, terminal, truncated
                                  in zip(flags, event["terminated"], event["truncated"])),
                          "life terminal on a game boundary")
                else:
                    check("life_terminals" not in event, "undeclared life terminals")
                for field in ("behavior_values", "behavior_intrinsic"):
                    if behavior_probe:
                        check(isinstance(event.get(field), list) and len(event[field]) == count,
                              f"wrong {field} batch length")
                        require_numbers(event[field])
                    else:
                        check(field not in event, "undeclared behavior probe")
                if behavior_probe:
                    check(all(value >= 0 for value in event["behavior_intrinsic"]), "negative exploration bonus")
                if exploration:
                    overrides = event["action_overrides"]
                    check(isinstance(overrides, list) and len(overrides) == count, "wrong action override batch")
                    check(all(action is None or type(action) is int for action in overrides), "invalid action override type")
                    if guidance:
                        exploration.verify_actions(overrides)
                        hashes = event["guidance_frame_sha256"]
                        check(isinstance(hashes, list) and len(hashes) == count, "wrong guidance frame hash batch")
                        for action, digest in zip(overrides, hashes):
                            check(digest is None if action is None and not corrective else isinstance(digest, str) and len(digest) == 64
                                  and all(c in "0123456789abcdef" for c in digest), "invalid guidance frame hash")
                    else:
                        check(overrides == exploration.actions(), "exploration action history differs")
                else:
                    check("action_overrides" not in event, "undeclared action overrides")
                if not guidance:
                    check("guidance_frame_sha256" not in event, "undeclared guidance frame hashes")
                if corrective:
                    labels = event.get("expert_labels")
                    check(isinstance(labels, list) and len(labels) == count
                          and all(type(label) is int and label in exploration._valid_actions for label in labels),
                          "invalid corrective expert labels")
                    check(all(action is None or action == label for action, label in zip(overrides, labels)),
                          "guided override differs from expert label")
                else:
                    check("expert_labels" not in event, "undeclared corrective expert labels")
                if expert_training:
                    mask = event.get("expert_action_mask")
                    check(isinstance(mask, list) and len(mask) == count
                          and all(type(value) is bool for value in mask), "invalid expert action mask")
                    check(mask == [action is not None for action in (labels if corrective else overrides)],
                          "expert action mask differs from guidance")
                else:
                    check("expert_action_mask" not in event, "undeclared expert action mask")
                for stream in range(count):
                    action = event["actions"][stream]
                    check(type(action) is int and 0 <= action < config["action_count"], "invalid executed action")
                    if exploration and overrides[stream] is not None:
                        check(action == overrides[stream], "executed action ignores exploration override")
                    reward = event["rewards"][stream]
                    require_numbers(reward)
                    require_numbers(event["stored_rewards"][stream])
                    check(len(event["stored_rewards"][stream]) == 2, "stored reward must separate extrinsic and intrinsic")
                    check(event["stored_rewards"][stream][0] == reward, "stored extrinsic reward differs")
                    if auxiliary_boundaries:
                        check(all(value >= 0 for value in event["stored_rewards"][stream]),
                              "auxiliary actor boundaries require nonnegative observed rewards")
                    terminal, truncated = event["terminated"][stream], event["truncated"][stream]
                    check(type(terminal) is bool and type(truncated) is bool, "invalid boundary flags")
                    frames = event["executed_action_frames"][stream]
                    check(1 <= frames - last_frames[stream] <= header["action_repeat"], "invalid actual frame increment")
                    last_frames[stream] = frames
                    episode_lengths[stream] += 1
                    episode_returns[stream] += reward
                    total_rewards[stream] += reward
                    push(stream)
                    if life_terminals and event["life_terminals"][stream]:
                        pending_life.append(stream)
                    if started:
                        credit = f32(credit + credit_per_action)
                    if terminal or truncated:
                        pending_episodes.add(stream)
                        pending_resets.add(stream)
                last_flags = event["terminated"], event["truncated"]
                ready = sum(max(0, length - required + 1) for length in replay_lengths) >= samples
                if phases is not None:
                    ready = sum(phase == 15 and index >= required - 1
                                for history in phases for index, phase in enumerate(history)) >= config["batch_size"]
                if training and ready:
                    if not started:
                        started, credit = True, 1.0
                    pending_updates = int(credit)
            elif kind == "learner":
                check(event["run_step"] == actions and pending_updates > 0, "unexpected learner update")
                report = event["report"]
                require_numbers(report)
                audit_terminal_replay(config, report)
                dynamics_loss = report.get("behavior", {}).get("dynamics_actor_loss")
                expected_value_loss = report.get("behavior", {}).get("expected_value_actor_loss")
                check((expected_value_loss is not None) == actor_expected_value,
                      "expected-value actor loss differs from configuration")
                if expected_value_loss is not None:
                    require_numbers(expected_value_loss)
                    snapshot = report.get("timing", {}).get("expected_value_snapshot_seconds")
                    require_numbers(snapshot)
                    check(snapshot >= 0, "invalid expected-value snapshot time")
                check((dynamics_loss is not None) == (actor_dynamics_scale is not None),
                      "actor dynamics report/config mismatch")
                if dynamics_loss is not None:
                    check(type(dynamics_loss) in (int, float), "invalid actor dynamics loss")
                completed_rows = report.get("behavior", {}).get("completed_value_rows")
                check((completed_rows is not None) == completed_values,
                      "completed replay-value report/config mismatch")
                if completed_rows is not None:
                    check(type(completed_rows) is int
                          and 0 <= completed_rows <= config["batch_size"] * (config["batch_length"] - 1),
                          "invalid completed replay-value row count")
                replay_actor = report.get("behavior", {}).get("replay_actor")
                check((replay_actor is not None) == (replay_actor_scale is not None),
                      "completed-return actor report/config mismatch")
                if replay_actor is not None:
                    check(isinstance(replay_actor, dict) and set(replay_actor) == {
                        "loss", "completed_rows", "positive_rows", "weight_sum"},
                        "invalid completed-return actor report")
                    available = config["batch_size"] * (config["batch_length"] - 1)
                    check(type(replay_actor["completed_rows"]) is int
                          and type(replay_actor["positive_rows"]) is int
                          and 0 <= replay_actor["positive_rows"] <= replay_actor["completed_rows"] <= available
                          and 0 <= replay_actor["weight_sum"] <= replay_actor["positive_rows"] + 1e-5
                          and replay_actor["loss"] >= 0,
                          "invalid completed-return actor counts/weights/loss")
                    check(replay_actor["positive_rows"] != 0 or (
                        replay_actor["weight_sum"] == 0 and replay_actor["loss"] == 0),
                        "empty completed-return actor target has nonzero loss/weight")
                if expert is not None and expert.get("decay") is not None:
                    decay = expert["decay"]
                    update = header["starting_learner_step"] + updates + 1
                    factor = (1.0 if update <= decay["start_update"] else
                              0.0 if update >= decay["end_update"] else
                              float(decay["end_update"] - update) / float(decay["end_update"] - decay["start_update"]))
                    expected = f32(f32(expert["scale"]) * f32(factor))
                    applied = report.get("behavior", {}).get("expert_imitation", {}).get("scale")
                    check(type(applied) in (int, float) and f32(applied) == expected,
                          "expert imitation scale/counter mismatch")
                    if decay.get("actor_only", False):
                        world_scale = report.get("world", {}).get("expert_imitation_scale")
                        check(type(world_scale) in (int, float) and f32(world_scale) == f32(expert["scale"]),
                              "world expert imitation scale mismatch during actor-only decay")
                position = report.get("world", {}).get("color_centroid_supervision")
                check((position is not None) == (centroid is not None), "centroid report/config mismatch")
                if position is not None:
                    check(isinstance(position, dict) and set(position) == {"loss", "valid_fraction"},
                          "invalid centroid report")
                    check(position["loss"] >= 0 and 0 <= position["valid_fraction"] <= 1,
                          "invalid centroid loss/support")
                    check(position["valid_fraction"] > 0 or position["loss"] == 0,
                          "absent centroid rows have nonzero loss")
                rollout = report.get("world", {}).get("open_loop_supervision")
                check((rollout is not None) == (open_loop is not None), "open-loop report/config mismatch")
                if rollout is not None:
                    check(isinstance(rollout, dict) and set(rollout) == {
                        "total_loss", "prediction_loss", "reward_loss", "continuation_loss", "valid_fraction"},
                        "invalid open-loop report")
                    check(0 <= rollout["valid_fraction"] <= 1, "invalid open-loop valid fraction")
                    expected = open_loop["scale"] * sum(rollout[name + "_loss"] * config["loss_scales"][component]
                        for name, component in (("prediction", "future_prediction"), ("reward", "reward"), ("continuation", "continuation")))
                    check(math.isclose(rollout["total_loss"], expected, rel_tol=2e-5, abs_tol=2e-4),
                          "open-loop loss reduction differs")
                updates += 1
                check(report["learner_step"] == header["starting_learner_step"] + updates, "learner counter mismatch")
                check(report["replay_len"] == len(replay), "learner replay length mismatch")
                pending_updates -= 1
                credit = f32(credit - 1.0)
            elif kind == "episode":
                stream = event["stream"]
                check(not pending_updates and stream in pending_episodes, "unexpected episode")
                check(event["run_step"] == actions and event["stream_step"] == actions // count, "episode action counter mismatch")
                check(event["episode"] == episode_counts[stream], "episode index mismatch")
                check(event["episode_length"] == episode_lengths[stream], "episode length mismatch")
                check(event["episode_return"] == episode_returns[stream], "episode reward mismatch")
                check((event["terminated"], event["truncated"]) == (last_flags[0][stream], last_flags[1][stream]), "episode flags mismatch")
                pending_episodes.remove(stream)
                episode_counts[stream] += 1
                natural_episode_counts[stream] += event["terminated"] and not event["truncated"]
                episode_lengths[stream] = 0
                episode_returns[stream] = 0.0
                completed.append(event)
            elif kind == "reset":
                check(not pending_updates and not pending_episodes, "reset before final observation was accounted")
                ids = event["streams"]
                check(event["run_step"] == actions and len(ids) == len(set(ids)) and set(ids) == pending_resets, "wrong stream reset")
                for stream in ids:
                    push(stream, reset=True)
                if exploration:
                    exploration.reset(ids)
                pending_resets.clear()
            elif kind in ("progress", "run_end"):
                settled()
                check(event["run_step"] == actions and event["vector_ticks"] == actions // count, "progress action counter mismatch")
                check(event["environment_step"] == header["starting_environment_step"] + actions, "global action counter mismatch")
                check(event["learner_step"] == header["starting_learner_step"] + updates, "progress learner counter mismatch")
                check(event["replay_len"] == len(replay), "progress replay length mismatch")
                check(event["training_debt"] == credit, "lost or invented training credit")
                for field, expected in (("executed_action_frames", last_frames), ("total_rewards", total_rewards), ("episode_counts", episode_counts), ("partial_returns", episode_returns), ("partial_lengths", episode_lengths)):
                    check(event[field] == expected, f"{field} ledger mismatch")
                if natural_budget:
                    check(event["natural_episode_counts"] == natural_episode_counts,
                          "natural episode ledger mismatch")
                require_numbers(event["stage_seconds"])
                if exploration:
                    check(event["overridden_actions"] == exploration.overridden_actions
                          and all(type(value) is int for value in event["overridden_actions"]), "exploration action counts differ")
                else:
                    check("overridden_actions" not in event, "undeclared exploration counts")
                if guidance:
                    check(event["guidance_episodes"] == exploration.episode_counts, "guidance episode counts differ")
                    check(all(type(n) is int for values in event["guidance_episodes"].values() for n in values),
                          "invalid guidance episode count type")
                else:
                    check("guidance_episodes" not in event, "undeclared guidance episode counts")
                check(event["elapsed_seconds"] > 0 and math.isfinite(event["elapsed_seconds"]), "invalid clock")
                elapsed = event["elapsed_seconds"]
                check(event["actions_per_second"] == actions / elapsed, "invalid action throughput")
                check(event["aggregate_simulated_wall_ratio"] == sum(last_frames) / 60 / elapsed, "invalid aggregate game clock")
                check(event["per_stream_simulated_wall_ratio"] == [frames / 60 / elapsed for frames in last_frames], "invalid per-stream game clocks")
                if kind == "run_end":
                    final = event
                    if episode_target is not None:
                        expected_reason = ("episode_budget_complete" if min(budget_counts) >= episode_target
                                           else "action_cap_reached")
                        check(final["reason"] in (expected_reason, "interrupted"), "wrong episode-budget stop reason")
                        check(actions <= header["steps"] and (final["reason"] != "action_cap_reached"
                                                             or actions == header["steps"]), "incomplete action cap")
                    else:
                        check(final["reason"] in ("budget_complete", "interrupted"), "unknown stop reason")
                        check(actions <= header["steps"] and (final["reason"] != "budget_complete" or actions == header["steps"]), "incomplete declared budget")
                    check(final["learner_updates"] == updates, "final counts mismatch")
            elif kind == "checkpoint":
                settled()
                check(episode_target is None or header.get("frozen_checkpoint_export") is True,
                      "undeclared episode-budget checkpoint export")
                check(event["run_step"] == actions and event["learner_step"] == header["starting_learner_step"] + updates, "checkpoint counters mismatch")
            else:
                raise ValueError(f"unknown event {kind}")
        check(final is not None, "missing run_end")
        scores = episode_summary(completed)
        if header["protocol"] == "kindle-vector-v1":
            expected = dict(completed_games=scores["completed_episodes"],
                            natural_wins=scores["positive_return_natural_episodes"],
                            mean_completed_return=scores["mean_completed_return"])
            forbidden = set(scores) - {"mean_completed_return"}
        else:
            expected = scores
            forbidden = {"completed_games", "natural_wins"}
        check(not forbidden.intersection(final), "mixed vector episode-summary versions")
        for field, value in expected.items():
            check(field in final, f"missing final score field: {field}")
            if value is not None:
                require_numbers(final[field])
            check(final[field] == value and (field == "mean_completed_return" or type(final[field]) is int), "final score mismatch")
        exploration_result = (dict(exploration=exploration.config,
            exploration_sha256=header["exploration_sha256"],
            overridden_actions=exploration.overridden_actions, exploration_ledger_verified=not guidance,
            **(dict(guidance_episodes=exploration.episode_counts, exploration_schedule_verified=True,
                    exploration_pixel_actions_verified=False) if guidance else {}))
            if exploration else {})
        evaluation_result = (dict(evaluation_episodes_per_stream=episode_target,
            **(dict(evaluation_episode_kind="natural") if natural_budget else {}),
            episode_budget_complete=final["reason"] == "episode_budget_complete",
            action_cap_reached=actions == header["steps"]) if episode_target is not None else {})
        return dict(path=str(path), protocol=header["protocol"], actions=actions, updates=updates, num_envs=count,
                    **scores,
                    budget_complete=final["reason"] in ("budget_complete", "episode_budget_complete"), accounting_valid=True,
                    **exploration_result, **evaluation_result)


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        print(json.dumps(audit(path)))
