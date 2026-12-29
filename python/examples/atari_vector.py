"""Independent Atari streams, one native batched Dreamer learner.

--steps counts aggregate executed actions, not vector ticks or per-env actions.
CPU environment stepping is synchronous; GPU inference is batched. Terminal
observations are consumed before individually resetting completed environments.
Learned RGB is the 2D default; --encoder-checkpoint selects frozen causal JEPA.
"""

import argparse
import gc
import inspect
import json
import math
import os
import signal
import struct
import sys
import time
from pathlib import Path

import ale_py
import gymnasium as gym

import kindle
import atari
from kindle._vector_audit import EPISODE_EVALUATION_PROTOCOL, VECTOR_PROTOCOL, episode_summary, require_numbers
import kindle._exploration as exploration_module
from kindle._life_loss import LifeLossMonitor
from kindle._exploration import EXPLORATION_KIND, EXPLORATION_PROTOCOL, PersistentExploration
from atari import (
    ATARI_ACTION_REPEAT, ATARI_PROTOCOLS, DreamerAtariPreprocessing,
    checkpoint_identity, sha256_file,
)

# A lost life ends the stored training episode; the next one begins on the same frame.
LIFE_TERMINAL_KIND = "raw-frame-life-loss-episode-end-v1"
# Frozen evaluation with the same boundary: the belief restarts at a lost life, whole games are scored.
LIFE_RESET_KIND = "raw-frame-life-loss-belief-reset-v1"


# A fresh agent whose image encoder is another checkpoint's, copied before the first update.
ENCODER_TRANSPLANT_KIND = "fresh-agent-encoder-tensors-from-checkpoint-v1"
ENCODER_TENSOR_PREFIX = "world.representation.encoder."


def transplant_encoder(work, donor):
    """Replace the image encoder's tensors in the fresh checkpoint `work` with the donor checkpoint's.

    The optimizer moments of the fresh agent (all zero) are kept; the donor's are not copied."""
    import hashlib
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file
    world = work / "world.safetensors"
    with safe_open(str(world), "np") as own, safe_open(str(Path(donor) / "world.safetensors"), "np") as other:
        metadata = own.metadata()
        tensors = {name: own.get_tensor(name) for name in own.keys()}
        names = sorted(name for name in tensors if name.startswith(ENCODER_TENSOR_PREFIX))
        if not names or names != sorted(name for name in other.keys() if name.startswith(ENCODER_TENSOR_PREFIX)):
            raise ValueError("encoder transplant: the two checkpoints' encoder tensors differ in name")
        changed = 0
        for name in names:
            value = other.get_tensor(name)
            if value.shape != tensors[name].shape or value.dtype != tensors[name].dtype:
                raise ValueError(f"encoder transplant: {name} differs in shape or type")
            changed += int(not np.array_equal(value, tensors[name]))
            tensors[name] = value
    save_file(tensors, str(world), metadata=metadata)
    meta = json.loads((work / "metadata.json").read_text())
    if meta["learner_step"] != 0 or meta["environment_step"] != 0:
        raise ValueError("encoder transplant requires a fresh agent")
    meta["tensor_sha256"]["world"] = hashlib.sha256(world.read_bytes()).hexdigest()
    (work / "metadata.json").write_text(json.dumps(meta, indent=2))
    return dict(kind=ENCODER_TRANSPLANT_KIND, donor=checkpoint_identity(donor), tensors=len(names),
                tensors_changed=changed, values=int(sum(tensors[name].size for name in names)))


def fresh_agent_on_encoder(config, donor, streams):
    """A fresh learned-RGB agent whose image encoder is the donor checkpoint's."""
    import shutil, tempfile
    agent = kindle.VectorAgent.learned_rgb(streams, config)
    work = Path(tempfile.mkdtemp(prefix="encoder-transplant-", dir=os.environ.get("TMPDIR")))
    fresh_config = agent.config
    agent.save_checkpoint(str(work))
    del agent
    gc.collect()
    record = transplant_encoder(work, donor)
    agent = kindle.VectorAgent.restore_rgb(str(work), streams)
    shutil.rmtree(work)
    if agent.config != fresh_config or agent.learner_step != 0 or agent.environment_step != 0:
        raise ValueError("encoder transplant changed the agent's configuration")
    return agent, record


def require_gpu_budget(snapshot, minimum_bytes):
    if (not isinstance(snapshot, dict) or set(snapshot) != {"usage_bytes", "budget_bytes"}
            or any(type(value) is not int or value < 0 for value in snapshot.values())):
        raise ValueError("invalid native GPU memory budget")
    if snapshot["budget_bytes"] == 0:
        raise ValueError("native GPU memory budget is unsupported")
    if snapshot["budget_bytes"] - snapshot["usage_bytes"] < minimum_bytes:
        raise ValueError("native GPU memory budget headroom below declared minimum")


def positive_f32(value):
    try:
        value, = struct.unpack("=f", struct.pack("=f", value))
    except OverflowError:
        return False
    return math.isfinite(value) and value > 0


def require_gpu_device(snapshot, expected):
    if snapshot.get("device_name") != expected or snapshot.get("is_software_emulated") is not False:
        raise ValueError(f"expected native device {expected}, got {snapshot}")


def rgb_preprocessing(config):
    side = config['observation_kind'][3:]
    description = f"single GPU Pillow-equivalent antialiased bilinear resize to {side}x{side}, per-axis RGB8 rounding; CHW /255-0.5"
    if config.get('replay_compact_rgb', False):
        description += '; replay keeps observations as bytes'
    return description


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", help="opt into frozen causal JEPA features; omitted: jointly learned RGB")
    parser.add_argument("--encoder", choices=("levjepa", "levjepa-tiny"),
                        help="fresh default: levjepa-tiny; restore default: recorded checkpoint kind")
    parser.add_argument("--actor-critic-gradient", action="store_true",
                        help="train posterior representations from initial imagined actor/value losses (upstream ac_grads)")
    parser.add_argument("--cdp", action="store_true",
                        help="learned CNN with cosine feature prediction instead of RGB reconstruction; CDP split learning rates")
    parser.add_argument("--image-size", type=int, choices=(32, 48, 64, 96),
                        help="learned RGB/CDP GPU resize side; fresh default64, restore uses checkpoint geometry")
    parser.add_argument("--replay-compact", action="store_true",
                        help="fresh learned RGB: keep device-replay observations as one byte per value (lossless; a quarter of the replay memory)")
    parser.add_argument("--cdp-scale", type=float,
                        help="fresh CDP: cosine prediction loss scale; omitted: 500")
    parser.add_argument("--cdp-centered", action="store_true",
                        help="CDP ablation: center cosine predictions/targets over the full replay batch")
    parser.add_argument("--cdp-spatial", action="store_true",
                        help="CDP: predict per-location spatial CNN tokens (~9x fewer params) with per-location cosine loss")
    parser.add_argument("--cdp-vicreg-variance", type=float, default=0.0,
                        help="CDP: VICReg variance hinge scale on live CNN tokens to prevent channel collapse")
    parser.add_argument("--cdp-vicreg-covariance", type=float, default=0.0,
                        help="CDP: VICReg off-diagonal covariance scale on live CNN tokens to prevent rank collapse")
    parser.add_argument("--cdp-target-ema-rate", type=float,
                        help="CDP: optional JEPA/BYOL EMA target encoder rate in (0, 0.5) for non-jittering targets")
    parser.add_argument("--policy-ema-rate", type=float,
                        help="fresh training: online EMA rate in (0, 0.5) for live acting/evaluation actor weights")
    parser.add_argument("--world-ema-rate", type=float,
                        help="fresh training: online EMA rate in (0, 0.5) for live acting/evaluation world weights")
    parser.add_argument("--l2-init-rate", type=float,
                        help="fresh training: per-update L2-Init regenerative blend rate in (0, 0.5) toward initial weights on non-encoder world and behavior params")
    parser.add_argument("--weight-decay", type=float,
                        help="fresh training: decoupled LaProp weight decay (>= 0)")
    parser.add_argument("--downstream-warmup-updates", type=int,
                        help="fresh training: updates over which non-encoder world/behavior LR ramps from --downstream-warmup-floor to 1.0")
    parser.add_argument("--downstream-warmup-floor", type=float,
                        help="fresh training: initial downstream LR multiplier in (0, 1] during --downstream-warmup-updates (default 0.1)")
    parser.add_argument("--disagreement-scale", type=float, default=0.0,
                        help="CDP exploration: current latent disagreement in imagined and replay returns; zero disables the ensemble")
    parser.add_argument("--replay-capacity", type=int, default=100000)
    parser.add_argument("environment", nargs="?", default="ALE/Pong-v5")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atari-protocol", choices=ATARI_PROTOCOLS, default="published")
    parser.add_argument("--observation-size", choices=("native", "64"),
                        help="fresh default: native max-pooled RGB; restore requires an explicit choice")
    parser.add_argument("--sticky-actions", type=float, choices=(0.0, 0.25), default=0.0,
                        help="ALE action repeat probability; declare .25 separately for robustness evaluation")
    parser.add_argument("--model-size", default="12m")
    parser.add_argument("--training-precision", choices=("auto", "f32", "f16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batch-length", type=int, default=64)
    parser.add_argument("--replay-context", type=int,
                        help="fresh training: one cached state plus forward-only prefix frames; default1")
    parser.add_argument("--world-microbatch-size", type=int)
    parser.add_argument("--imagination-length", type=int,
                        help="fresh imagined rollout steps; omitted: native default, restore keeps checkpoint length")
    parser.add_argument("--discount-horizon", type=int,
                        help="fresh training: return discount is 1-1/horizon; distinct from imagination length")
    parser.add_argument("--train-ratio", type=float, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.00004,
                        help="fresh base rate; CDP encoder/dynamics rates scale proportionally from default4e-5")
    parser.add_argument("--behavior-learning-rate", type=float,
                        help="fresh actor/critic rate; omitted: native default follows the base rate")
    parser.add_argument("--replay-value-scale", type=float,
                        help="fresh training only: real-replay value loss scale; omitted: native default")
    parser.add_argument("--continuation-scale", type=float,
                        help="fresh training only: world continuation loss scale; omitted: native default")
    parser.add_argument("--reward-scale", type=float,
                        help="fresh training only: world reward prediction loss scale; omitted: native default")
    parser.add_argument("--representation-scale", type=float,
                        help="fresh training only: posterior representation KL loss scale; omitted: native default")
    parser.add_argument("--dynamics-scale", type=float,
                        help="fresh training only: prior dynamics KL loss scale; omitted: native default")
    parser.add_argument("--life-loss-terminal", action="store_true",
                        help="training only: store a lost life as a terminal and begin a new stored episode "
                             "from the same frame; the emulator, logged episodes and evaluations keep whole games")
    parser.add_argument("--life-loss-reset", action="store_true",
                        help="frozen evaluation only: restart the agent's belief from the same frame at a lost life, "
                             "as life-loss-terminal training does; logged episodes keep whole games")
    parser.add_argument("--return-lambda", type=float,
                        help="fresh training only: imagined and replay return trace mixture in [0,1]; omitted: native default")
    parser.add_argument("--encoder-learning-rate", type=float,
                        help="fresh CDP encoder rate; omitted: 6e-6 scaled with the base rate")
    parser.add_argument("--learning-rate-drop-update", type=int,
                        help="fresh CDP: learner update from which every learning rate is multiplied by --learning-rate-drop-factor")
    parser.add_argument("--learning-rate-drop-factor", type=float,
                        help="fresh CDP: factor in (0, 1) applied from --learning-rate-drop-update")
    parser.add_argument("--restart-actions", type=int,
                        help="fresh CDP only: at this many actions save a checkpoint and continue the same games with a "
                             "fresh agent (empty replay, step 0) on that checkpoint's image encoder")
    parser.add_argument("--actor-entropy-drop-update", type=int,
                        help="fresh CDP: learner update from which the actor entropy scale is multiplied by --actor-entropy-drop-factor")
    parser.add_argument("--actor-entropy-drop-factor", type=float,
                        help="fresh CDP: factor in [0, 1) applied from --actor-entropy-drop-update")
    parser.add_argument("--acting-drop-update", type=int,
                        help="fresh CDP: learner update from which environment actions are drawn at --acting-temperature "
                             "with --acting-unimix; imagination keeps --actor-unimix; frozen play of the checkpoints follows")
    parser.add_argument("--acting-temperature", type=float,
                        help="fresh CDP: action softmax temperature in (0, 1] from --acting-drop-update")
    parser.add_argument("--acting-unimix", type=float,
                        help="fresh CDP: uniform mix in [0, 1) of the acting distribution from --acting-drop-update")
    parser.add_argument("--dynamics-learning-rate", type=float,
                        help="fresh CDP dynamics/posterior/prediction/exploration rate; omitted: 4e-4 scaled with the base rate")
    parser.add_argument("--latent-unimix", type=float,
                        help="fresh training only: categorical posterior/prior uniform mixing; omitted: native default")
    parser.add_argument("--actor-entropy", type=float,
                        help="fresh training only: actor entropy regularizer scale; omitted: native default 3e-4")
    parser.add_argument("--actor-unimix", type=float, default=0.0,
                        help="native policy uniform mixture in [0,1); fresh default0, restore keeps checkpoint policy")
    parser.add_argument("--learning-starts", type=int, default=0,
                        help="training only: act this many actions before the first update; no training debt accrues, "
                             "so a restored learner can refill its replay, which checkpoints omit")
    parser.add_argument("--report-every", type=int, default=1000)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--initial-checkpoint", type=Path,
                        help="fresh training only: save the actual zero-experience weights for frozen controls")
    parser.add_argument("--checkpoint-every", type=int, default=20000)
    parser.add_argument("--checkpoint-history", action="store_true",
                        help="preserve each save in CHECKPOINT/<run-actions> instead of replacing the last save")
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--action-temperature", type=float,
                        help="sampled frozen restore only: positive native action softmax temperature")
    parser.add_argument("--action-unimix", type=float,
                        help="sampled frozen restore only: uniform mix in [0, 1) of the acting distribution in place of the agent's own")
    parser.add_argument("--episodes-per-env", type=int,
                        help="frozen restore only: stop after this many natural episodes per stream; timeouts do not count, steps is a hard cap")
    parser.add_argument("--min-gpu-budget-headroom-mib", type=int,
                        help="check native budget after each GPU stage; write OUTPUT.gpu-memory.jsonl")
    parser.add_argument("--exploration-probability", type=float, default=0.0)
    parser.add_argument("--exploration-hold", type=int, default=16)
    parser.add_argument("--no-replay-value-gradient", action="store_true",
                        help="keep D3's replay-value critic loss out of the world representation")
    args = parser.parse_args()
    if args.num_envs <= 0 or args.steps <= 0 or args.steps % args.num_envs:
        parser.error("steps must be a positive multiple of num-envs")
    if args.report_every <= 0 or args.checkpoint_every <= 0:
        parser.error("report/checkpoint intervals must be positive")
    if args.checkpoint_history and args.checkpoint is None:
        parser.error("checkpoint-history requires --checkpoint")
    if args.initial_checkpoint and (args.restore or args.evaluate):
        parser.error("initial-checkpoint requires fresh training")
    if args.world_microbatch_size is not None and args.world_microbatch_size <= 0:
        parser.error("world-microbatch-size must be positive")
    if args.replay_context is not None:
        if not 0 < args.replay_context < args.replay_capacity:
            parser.error("replay-context must be positive and smaller than replay-capacity")
    if args.cdp_scale is not None:
        if not positive_f32(args.cdp_scale):
            parser.error("cdp-scale must be finite and positive in F32")
        if args.evaluate or args.encoder_checkpoint or (not args.cdp and not args.restore):
            parser.error("cdp-scale requires fresh CDP with the learned CNN")
    if not positive_f32(args.learning_rate):
        parser.error("learning-rate must be finite and positive in F32")
    if args.discount_horizon is not None:
        if not 1 < args.discount_horizon < 2**25 - 1:
            parser.error("discount-horizon must be between 2 and 33554430 for a nondegenerate F32 discount")
        if args.evaluate:
            parser.error("discount-horizon requires fresh training")
    if args.replay_value_scale is not None:
        if not positive_f32(args.replay_value_scale):
            parser.error("replay-value-scale must be finite and positive in F32")
        if args.evaluate:
            parser.error("replay-value-scale requires fresh training")
    if args.continuation_scale is not None:
        if not positive_f32(args.continuation_scale):
            parser.error("continuation-scale must be finite and positive in F32")
        if args.evaluate:
            parser.error("continuation-scale requires fresh training")
    if args.reward_scale is not None:
        if not positive_f32(args.reward_scale):
            parser.error("reward-scale must be finite and positive in F32")
        if args.evaluate:
            parser.error("reward-scale requires fresh training")
    if args.representation_scale is not None:
        if not positive_f32(args.representation_scale):
            parser.error("representation-scale must be finite and positive in F32")
        if args.evaluate:
            parser.error("representation-scale requires fresh training")
    if args.dynamics_scale is not None:
        if not positive_f32(args.dynamics_scale):
            parser.error("dynamics-scale must be finite and positive in F32")
        if args.evaluate:
            parser.error("dynamics-scale requires fresh training")
    if args.life_loss_terminal and args.evaluate:
        parser.error("life-loss-terminal requires training")
    if args.learning_starts < 0:
        parser.error("learning-starts must be non-negative")
    if args.learning_starts and args.evaluate:
        parser.error("learning-starts requires training")
    if args.life_loss_reset and not (args.restore and args.evaluate):
        parser.error("life-loss-reset requires frozen restore")
    life_boundary = args.life_loss_terminal or args.life_loss_reset
    if args.behavior_learning_rate is not None:
        if not positive_f32(args.behavior_learning_rate):
            parser.error("behavior-learning-rate must be finite and positive in F32")
        if not positive_f32(args.behavior_learning_rate / args.learning_rate):
            parser.error("behavior-learning-rate ratio must be finite and positive in F32")
    if args.encoder_learning_rate is not None:
        if not positive_f32(args.encoder_learning_rate):
            parser.error("encoder-learning-rate must be finite and positive in F32")
        if not positive_f32(args.encoder_learning_rate / args.learning_rate):
            parser.error("encoder-learning-rate ratio must be finite and positive in F32")
    if args.dynamics_learning_rate is not None:
        if not positive_f32(args.dynamics_learning_rate):
            parser.error("dynamics-learning-rate must be finite and positive in F32")
        if not positive_f32(args.dynamics_learning_rate / args.learning_rate):
            parser.error("dynamics-learning-rate ratio must be finite and positive in F32")
    if args.return_lambda is not None:
        if not math.isfinite(args.return_lambda) or not 0 <= args.return_lambda <= 1:
            parser.error("return-lambda must be finite and in [0, 1]")
        if args.evaluate:
            parser.error("return-lambda requires fresh training")
    if args.imagination_length is not None and args.imagination_length <= 0:
        parser.error("imagination-length must be positive")
    if args.min_gpu_budget_headroom_mib is not None and args.min_gpu_budget_headroom_mib <= 0:
        parser.error("GPU budget headroom must be positive")
    if args.greedy and not args.evaluate:
        parser.error("greedy actions are only supported for frozen evaluation")
    if args.action_temperature is not None:
        if not math.isfinite(args.action_temperature) or not 2**-126 <= args.action_temperature <= float.fromhex('0x1.fffffep+127'):
            parser.error("action temperature must be a positive normal finite F32 value")
        if not args.evaluate or not args.restore or args.greedy:
            parser.error("action temperature requires sampled frozen restore")
    if args.action_unimix is not None:
        if not 0 <= args.action_unimix < 1:
            parser.error("action unimix must be in [0, 1)")
        if not args.evaluate or not args.restore or args.greedy:
            parser.error("action unimix requires sampled frozen restore")
    if args.episodes_per_env is not None:
        if args.episodes_per_env <= 0:
            parser.error("episodes-per-env must be positive")
        if not args.evaluate or not args.restore:
            parser.error("episodes-per-env requires frozen restore")
    if not math.isfinite(args.exploration_probability) or not 0 <= args.exploration_probability <= 1:
        parser.error("exploration probability must be in [0, 1]")
    if args.exploration_hold <= 0:
        parser.error("exploration hold must be positive")
    if args.latent_unimix is not None:
        if (not math.isfinite(args.latent_unimix) or not 0 <= args.latent_unimix < 1
                or (args.latent_unimix > 0 and not positive_f32(args.latent_unimix))
                or struct.unpack("=f", struct.pack("=f", args.latent_unimix))[0] >= 1):
            parser.error("latent-unimix must be representable in F32 and in [0, 1)")
        if args.evaluate:
            parser.error("latent-unimix requires fresh training")
    if args.actor_entropy is not None:
        if not math.isfinite(args.actor_entropy) or args.actor_entropy < 0:
            parser.error("actor-entropy must be finite and non-negative")
        if args.restore or args.evaluate:
            parser.error("actor-entropy requires fresh training")
    if not math.isfinite(args.actor_unimix) or not 0 <= args.actor_unimix < 1:
        parser.error("actor-unimix must be finite and in [0, 1)")
    if args.evaluate and args.exploration_probability:
        parser.error("frozen evaluation must not use exploration overrides")
    training_options = {
        "--model-size", "--batch-size", "--batch-length", "--world-microbatch-size", "--train-ratio",
        "--learning-rate", "--exploration-probability", "--exploration-hold", "--actor-critic-gradient",
        "--replay-capacity", "--no-replay-value-gradient", "--image-size",
        "--actor-unimix", "--actor-entropy", "--latent-unimix", "--imagination-length", "--replay-context",
        "--behavior-learning-rate", "--replay-value-scale", "--continuation-scale", "--reward-scale",
        "--representation-scale", "--dynamics-scale", "--discount-horizon", "--return-lambda",
        "--encoder-learning-rate", "--learning-rate-drop-update",
        "--learning-rate-drop-factor", "--actor-entropy-drop-update", "--actor-entropy-drop-factor",
        "--acting-drop-update", "--acting-temperature", "--acting-unimix", "--dynamics-learning-rate",
        "--cdp", "--cdp-centered", "--cdp-spatial", "--cdp-vicreg-variance", "--cdp-vicreg-covariance",
        "--cdp-target-ema-rate", "--cdp-scale", "--disagreement-scale", "--policy-ema-rate", "--world-ema-rate",
        "--l2-init-rate", "--weight-decay", "--downstream-warmup-updates", "--downstream-warmup-floor", "--training-precision",
        "--replay-compact",
    }
    if args.restore and any(arg.split("=", 1)[0] in training_options for arg in sys.argv[1:]):
        parser.error("training overrides require a fresh run; restore uses checkpoint config")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must fit an unsigned 32-bit integer")
    if args.output.exists() or (args.checkpoint and args.checkpoint.exists()):
        parser.error("output and checkpoint must be fresh paths")
    if args.initial_checkpoint and (args.initial_checkpoint.exists() or args.initial_checkpoint == args.checkpoint):
        parser.error("initial-checkpoint must be a separate fresh path")
    memory_path = args.output.with_suffix(".gpu-memory.jsonl")
    if args.min_gpu_budget_headroom_mib is not None and memory_path.exists():
        parser.error("GPU memory output must be a fresh path")
    if args.exploration_probability and "action_overrides" not in inspect.signature(kindle.VectorAgent.act).parameters:
        parser.error("persistent exploration requires native vector action overrides")
    if args.restore and args.encoder:
        metadata = json.loads((args.restore / "metadata.json").read_text())
        if (metadata.get("perception") or {}).get("kind") != args.encoder:
            parser.error("encoder selection differs from restored checkpoint")
    if args.restore and args.observation_size is None:
        parser.error("restore requires --observation-size; checkpoints do not record Atari preprocessing")
    args.observation_size = args.observation_size or "native"
    learned_rgb = args.encoder_checkpoint is None
    if args.image_size is not None and not learned_rgb:
        parser.error("image-size requires the learned RGB/CNN frontend")
    if args.replay_compact and (args.restore or not learned_rgb):
        parser.error("replay-compact requires fresh training with the learned CNN")
    if args.cdp and not learned_rgb:
        parser.error("CDP requires the learned CNN")
    if args.encoder_learning_rate is not None and not args.cdp:
        parser.error("encoder-learning-rate requires fresh CDP")
    if args.dynamics_learning_rate is not None and not args.cdp:
        parser.error("dynamics-learning-rate requires fresh CDP")
    if args.restart_actions is not None:
        if (not args.cdp or not args.checkpoint_history or not 0 < args.restart_actions < args.steps
                or args.restart_actions % args.num_envs):
            parser.error("restart-actions requires fresh CDP, --checkpoint-history and a whole tick inside the budget")
    if (args.learning_rate_drop_update is None) != (args.learning_rate_drop_factor is None):
        parser.error("learning-rate-drop-update and learning-rate-drop-factor are set together")
    if args.learning_rate_drop_update is not None:
        if not args.cdp or args.learning_rate_drop_update < 1 or not 0 < args.learning_rate_drop_factor < 1:
            parser.error("the learning-rate drop requires fresh CDP, a positive update and a factor in (0, 1)")
    if (args.actor_entropy_drop_update is None) != (args.actor_entropy_drop_factor is None):
        parser.error("actor-entropy-drop-update and actor-entropy-drop-factor are set together")
    if args.actor_entropy_drop_update is not None:
        if not args.cdp or args.actor_entropy_drop_update < 1 or not 0 <= args.actor_entropy_drop_factor < 1:
            parser.error("the actor entropy drop requires fresh CDP, a positive update and a factor in [0, 1)")
    acting_drop = (args.acting_drop_update, args.acting_temperature, args.acting_unimix)
    if any(value is not None for value in acting_drop):
        if any(value is None for value in acting_drop):
            parser.error("acting-drop-update, acting-temperature and acting-unimix are set together")
        if (not args.cdp or args.acting_drop_update < 1 or not 0 < args.acting_temperature <= 1
                or not 0 <= args.acting_unimix < 1 or args.greedy):
            parser.error("the acting drop requires fresh sampled CDP training, a positive update, "
                         "a temperature in (0, 1] and a unimix in [0, 1)")
    if args.cdp:
        rate_scale = args.learning_rate / 4e-5
        cdp_rates = dict(encoder_learning_rate=6e-6 * rate_scale,
                         dynamics_learning_rate=4e-4 * rate_scale)
        if args.encoder_learning_rate is not None:
            cdp_rates["encoder_learning_rate"] = args.encoder_learning_rate
        if args.dynamics_learning_rate is not None:
            cdp_rates["dynamics_learning_rate"] = args.dynamics_learning_rate
        if not all(positive_f32(rate) for rate in cdp_rates.values()):
            parser.error("CDP learning rates must be finite and positive in F32")
        if args.learning_rate_drop_update is not None:
            cdp_rates["learning_rate_drop_update"] = args.learning_rate_drop_update
            cdp_rates["learning_rate_drop_factor"] = args.learning_rate_drop_factor
        if args.actor_entropy_drop_update is not None:
            cdp_rates["actor_entropy_drop_update"] = args.actor_entropy_drop_update
            cdp_rates["actor_entropy_drop_factor"] = args.actor_entropy_drop_factor
        if args.acting_drop_update is not None:
            cdp_rates["acting_drop_update"] = args.acting_drop_update
            cdp_rates["acting_temperature"] = args.acting_temperature
            cdp_rates["acting_unimix"] = args.acting_unimix
    if args.cdp_centered and (not args.cdp or args.world_microbatch_size not in (None, args.batch_size)):
        parser.error("centered CDP requires --cdp and full-batch world training")
    if args.cdp_spatial and not args.cdp:
        parser.error("cdp-spatial requires --cdp")
    for flag, val in (("--cdp-vicreg-variance", args.cdp_vicreg_variance),
                      ("--cdp-vicreg-covariance", args.cdp_vicreg_covariance)):
        if not math.isfinite(val) or val < 0:
            parser.error(f"{flag} must be finite and non-negative")
    if (args.cdp_vicreg_variance > 0 or args.cdp_vicreg_covariance > 0) and (
            not args.cdp or args.world_microbatch_size not in (None, args.batch_size)):
        parser.error("CDP VICReg regularization requires --cdp and full-batch world training")
    if args.cdp_target_ema_rate is not None:
        if not math.isfinite(args.cdp_target_ema_rate) or not 0 < args.cdp_target_ema_rate < 0.5:
            parser.error("cdp-target-ema-rate must be finite and in (0, 0.5)")
        if not args.cdp or args.evaluate:
            parser.error("cdp-target-ema-rate requires fresh CDP training")
    if args.policy_ema_rate is not None:
        if not math.isfinite(args.policy_ema_rate) or not 0 < args.policy_ema_rate < 0.5:
            parser.error("policy-ema-rate must be finite and in (0, 0.5)")
        if args.evaluate:
            parser.error("policy-ema-rate requires fresh training")
    if args.world_ema_rate is not None:
        if not math.isfinite(args.world_ema_rate) or not 0 < args.world_ema_rate < 0.5:
            parser.error("world-ema-rate must be finite and in (0, 0.5)")
        if args.evaluate:
            parser.error("world-ema-rate requires fresh training")
    if args.l2_init_rate is not None:
        if not math.isfinite(args.l2_init_rate) or not 0 < args.l2_init_rate < 0.5:
            parser.error("l2-init-rate must be finite and in (0, 0.5)")
        if args.evaluate:
            parser.error("l2-init-rate requires fresh training")
    if args.weight_decay is not None:
        if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
            parser.error("weight-decay must be finite and non-negative")
        if args.evaluate:
            parser.error("weight-decay requires fresh training")
    if args.downstream_warmup_updates is not None:
        if args.downstream_warmup_updates <= 0:
            parser.error("downstream-warmup-updates must be positive")
        if args.evaluate:
            parser.error("downstream-warmup-updates requires fresh training")
    if args.downstream_warmup_floor is not None:
        if not math.isfinite(args.downstream_warmup_floor) or not 0 < args.downstream_warmup_floor <= 1:
            parser.error("downstream-warmup-floor must be finite and in (0, 1]")
        if args.downstream_warmup_updates is None:
            parser.error("downstream-warmup-floor requires --downstream-warmup-updates")
    if not math.isfinite(args.disagreement_scale) or args.disagreement_scale < 0:
        parser.error("disagreement-scale must be finite and non-negative")
    if args.disagreement_scale and not args.cdp:
        parser.error("disagreement requires fresh CDP")
    if args.replay_capacity <= 0:
        parser.error("replay-capacity must be positive")
    if learned_rgb and (args.encoder is not None or args.observation_size != "native"):
        parser.error("learned RGB consumes native frames for one GPU resize; frozen --encoder requires --encoder-checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    protocol = ATARI_PROTOCOLS[args.atari_protocol]
    gym.register_envs(ale_py)
    environments = []
    life_monitors = []
    output = args.output.open("x")
    memory_output = None

    def emit(event):
        event["unix_time"] = time.time()
        print(json.dumps(event, separators=(",", ":"), allow_nan=False), file=output, flush=True)

    try:
        if args.min_gpu_budget_headroom_mib is not None:
            memory_output = memory_path.open("x")

        def check_memory(stage, run_step):
            if memory_output is None:
                return
            before = time.perf_counter()
            snapshot = agent.gpu_memory_budget
            elapsed = time.perf_counter() - before
            record = dict(stage=stage, run_step=run_step, learner_step=agent.learner_step,
                          pid=os.getpid(), unix_time=time.time(), query_seconds=elapsed,
                          minimum_headroom_bytes=args.min_gpu_budget_headroom_mib * 1024**2,
                          memory=snapshot)
            if stage == "constructed":
                record.update(protocol="kindle-native-memory-budget-v1", device=agent.gpu_device)
            print(json.dumps(record, separators=(",", ":"), allow_nan=False),
                  file=memory_output, flush=True)
            require_gpu_budget(snapshot, record["minimum_headroom_bytes"])

        env_seeds = [(args.seed + stream * 1_000_003) % 2**32 for stream in range(args.num_envs)]
        initial = []
        for seed in env_seeds:
            env = gym.make(
                args.environment, frameskip=1, repeat_action_probability=args.sticky_actions,
                full_action_space=protocol.full_action_space,
            )
            if life_boundary:
                env = LifeLossMonitor(env)
                life_monitors.append(env)
            env = DreamerAtariPreprocessing(env, noop_max=protocol.noop_max, max_episode_frames=protocol.max_episode_frames,
                screen_size=None if args.observation_size == "native" else 64)
            environments.append(env)
            initial.append(env.reset(seed=seed)[0])
            if life_monitors:
                life_monitors[-1].take_losses()
        actions = int(environments[0].action_space.n)
        config = kindle.default_config(actions, args.model_size)
        config.update(seed=args.seed, batch_size=args.batch_size, batch_length=args.batch_length,
                      training_precision=args.training_precision, replay_capacity=args.replay_capacity,
                      actor_critic_gradient=args.actor_critic_gradient, actor_unimix=args.actor_unimix,
                      world_backprop_length=args.batch_length,
                      world_microbatch_size=(args.batch_size if args.world_microbatch_size is None else args.world_microbatch_size),
                      train_ratio=args.train_ratio, learning_rate=args.learning_rate,
                      disagreement_bonus=args.disagreement_scale > 0,
                      intrinsic_reward_scale=args.disagreement_scale,
                      learning_rate_warmup=1000, agc=0.3)
        if args.latent_unimix is not None:
            config["unimix"] = args.latent_unimix
        if args.imagination_length is not None:
            config["imagination_length"] = args.imagination_length
        if args.discount_horizon is not None:
            config["horizon"] = args.discount_horizon
        if args.replay_context is not None:
            config["replay_context"] = args.replay_context
        if args.behavior_learning_rate is not None:
            config["behavior_learning_rate"] = args.behavior_learning_rate
        if args.replay_value_scale is not None:
            config["loss_scales"]["replay_value"] = args.replay_value_scale
        if args.no_replay_value_gradient:
            config["replay_value_gradient"] = False
        if args.continuation_scale is not None:
            config["loss_scales"]["continuation"] = args.continuation_scale
        if args.reward_scale is not None:
            config["loss_scales"]["reward"] = args.reward_scale
        if args.representation_scale is not None:
            config["loss_scales"]["representation"] = args.representation_scale
        if args.dynamics_scale is not None:
            config["loss_scales"]["dynamics"] = args.dynamics_scale
        if args.actor_entropy is not None:
            config["actor_entropy"] = args.actor_entropy
        if args.return_lambda is not None:
            config["lambda"] = args.return_lambda
        if args.policy_ema_rate is not None:
            config["policy_ema_rate"] = args.policy_ema_rate
        if args.world_ema_rate is not None:
            config["world_ema_rate"] = args.world_ema_rate
        if args.l2_init_rate is not None:
            config["l2_init_rate"] = args.l2_init_rate
        if args.weight_decay is not None:
            config["weight_decay"] = args.weight_decay
        if args.downstream_warmup_updates is not None:
            config["downstream_warmup_updates"] = args.downstream_warmup_updates
        if args.downstream_warmup_floor is not None:
            config["downstream_warmup_floor"] = args.downstream_warmup_floor
        if learned_rgb:
            config["observation_kind"] = f"rgb{args.image_size or 64}"
            if args.replay_compact:
                config["replay_compact_rgb"] = True
            config["loss_scales"].update(reconstruction=1.0, future_prediction=0.0)
            if args.cdp:
                config["loss_scales"].update(reconstruction=0.0, future_prediction=args.cdp_scale if args.cdp_scale is not None else 500.0)
                config.update(**cdp_rates, cdp_centered=args.cdp_centered, cdp_spatial=args.cdp_spatial,
                              cdp_vicreg_variance_scale=args.cdp_vicreg_variance,
                              cdp_vicreg_covariance_scale=args.cdp_vicreg_covariance)
                if args.cdp_target_ema_rate is not None:
                    config["cdp_target_ema_rate"] = args.cdp_target_ema_rate
        else:
            config["loss_scales"].update(reconstruction=0.0, future_prediction=0.25)
        exploration = (PersistentExploration(dict(kind=EXPLORATION_KIND,
            probability=args.exploration_probability, hold_actions=args.exploration_hold,
            seed=args.seed), args.num_envs, actions) if args.exploration_probability else None)
        construction = time.perf_counter()
        restored = checkpoint_identity(args.restore) if args.restore else None
        if learned_rgb:
            agent = (kindle.VectorAgent.restore_rgb(str(args.restore), args.num_envs) if args.restore
                     else kindle.VectorAgent.learned_rgb(args.num_envs, config))
        else:
            agent = (kindle.VectorAgent.restore(str(args.restore), args.encoder_checkpoint, args.num_envs)
                     if args.restore else kindle.VectorAgent(args.encoder_checkpoint, args.num_envs, config,
                         **(dict(encoder=args.encoder) if args.encoder else {})))
        if expected := os.environ.get("KINDLE_EXPECT_DEVICE_NAME"):
            require_gpu_device(agent.gpu_device, expected)
        if agent.config["action_count"] != actions:
            raise ValueError("checkpoint action vocabulary differs from environment")
        construction = time.perf_counter() - construction
        check_memory("constructed", 0)
        ids = list(range(args.num_envs))
        starting_actions, starting_updates = agent.environment_step, agent.learner_step
        if args.action_temperature is not None:
            agent.set_action_temperature_for_evaluation(args.action_temperature)
        if args.action_unimix is not None:
            agent.set_action_unimix_for_evaluation(args.action_unimix)
        started = time.perf_counter()
        agent.begin_episodes(ids, initial)
        check_memory("initialized", 0)
        initial_checkpoint = None
        if args.initial_checkpoint:
            agent.save_checkpoint(str(args.initial_checkpoint))
            initial_checkpoint = checkpoint_identity(args.initial_checkpoint)
        exploration_header = (dict(exploration=exploration.config,
            exploration_sha256=sha256_file(exploration_module.__file__)) if exploration else {})
        vector_protocol = (EPISODE_EVALUATION_PROTOCOL if args.episodes_per_env else
                           EXPLORATION_PROTOCOL if exploration else VECTOR_PROTOCOL)
        emit(dict(event="run_start", protocol=vector_protocol, environment=args.environment,
                  **(dict(initial_checkpoint=initial_checkpoint) if initial_checkpoint else {}),
                  num_envs=args.num_envs, steps=args.steps, seed=args.seed, environment_seeds=env_seeds,
                  **(dict(checkpoint_history=True) if args.checkpoint_history else {}),
                  **(dict(learning_starts=args.learning_starts) if args.learning_starts else {}),
                  **(dict(restart_actions=args.restart_actions) if args.restart_actions else {}),
                  **(dict(evaluation_episodes_per_stream=args.episodes_per_env) if args.episodes_per_env else {}),
                  **(dict(frozen_checkpoint_export=True) if args.evaluate and args.checkpoint else {}),
                  policy_seed_rule="config.seed + stream (wrapping u64)",
                  atari_protocol=args.atari_protocol, action_repeat=ATARI_ACTION_REPEAT,
                  noop_max=protocol.noop_max, max_episode_frames=protocol.max_episode_frames,
                  full_action_space=protocol.full_action_space, sticky_actions=args.sticky_actions,
                  observation_size=args.observation_size, observation_shape=list(initial[0].shape),
                  **(dict(learned_rgb_preprocessing=rgb_preprocessing(agent.config)) if learned_rgb else {}),
                  action_meanings=list(environments[0].action_meanings), ale_py_version=ale_py.__version__,
                  mode=("evaluate_greedy" if args.greedy else "evaluate_sample") if args.evaluate else "train",
                  **(dict(action_temperature=args.action_temperature) if args.action_temperature is not None else {}),
                  **(dict(action_unimix=args.action_unimix) if args.action_unimix is not None else {}),
                  **(dict(life_loss_terminal_kind=LIFE_TERMINAL_KIND if args.life_loss_terminal else LIFE_RESET_KIND)
                     if life_boundary else {}),
                  config=agent.config, model_provenance=agent.provenance, gpu_device=agent.gpu_device,
                  cpu_worker_threads=agent.cpu_worker_threads,
                  trainable_parameter_counts=agent.trainable_parameter_counts,
                  restored_checkpoint=restored, starting_environment_step=starting_actions,
                  starting_learner_step=starting_updates, agent_construction_seconds=construction,
                  native_extension_sha256=sha256_file(kindle._native.__file__),
                  runner_sha256=sha256_file(__file__), wrapper_sha256=sha256_file(atari.__file__),
                  **exploration_header))
        stop = False

        def request_stop(_signum, _frame):
            nonlocal stop
            stop = True

        previous_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        episode_returns = [0.0] * args.num_envs
        episode_lengths = [0] * args.num_envs
        episode_counts = [0] * args.num_envs
        natural_episode_counts = [0] * args.num_envs
        total_rewards = [0.0] * args.num_envs
        completed = []
        timing = dict(act=0.0, environment=0.0, observe=0.0, learn=0.0, reset=0.0, checkpoint=0.0)
        last_report = last_checkpoint = 0
        run_actions = 0

        def save():
            before = time.perf_counter()
            checkpoint = args.checkpoint
            if args.checkpoint_history:
                checkpoint = checkpoint / str(run_actions)
                checkpoint.mkdir(parents=True)
            agent.save_checkpoint(str(checkpoint))
            check_memory("checkpoint", run_actions)
            emit(dict(event="checkpoint", run_step=run_actions, learner_step=agent.learner_step,
                      identity=checkpoint_identity(checkpoint)))
            timing["checkpoint"] += time.perf_counter() - before

        def progress(event):
            elapsed = time.perf_counter() - started
            frames = [env.executed_action_frames for env in environments]
            exploration_counts = (dict(overridden_actions=exploration.overridden_actions)
                                  if exploration else {})
            return dict(event=event, run_step=run_actions, vector_ticks=run_actions // args.num_envs,
                        environment_step=agent.environment_step, learner_step=agent.learner_step,
                        elapsed_seconds=elapsed, actions_per_second=run_actions / elapsed,
                        executed_action_frames=frames,
                        reset_noop_frames=[env.reset_noop_frames for env in environments],
                        emulator_resets=[env.emulator_resets for env in environments],
                        aggregate_simulated_wall_ratio=sum(frames) / 60 / elapsed,
                        per_stream_simulated_wall_ratio=[n / 60 / elapsed for n in frames],
                        total_rewards=total_rewards, episode_counts=episode_counts,
                        **(dict(natural_episode_counts=natural_episode_counts) if args.episodes_per_env else {}),
                        partial_returns=episode_returns, partial_lengths=episode_lengths,
                        replay_len=agent.replay_len, training_debt=agent.training_debt,
                        stage_seconds=timing, **exploration_counts)

        try:
            for tick in range(1, args.steps // args.num_envs + 1):
                if stop:
                    break
                before = time.perf_counter()
                overrides = exploration.actions() if exploration else None
                selected = (agent.act(greedy=args.greedy, action_overrides=overrides)
                            if exploration else agent.act(greedy=args.greedy))
                if overrides is not None and any(forced is not None and selected[stream] != forced
                                                for stream, forced in enumerate(overrides)):
                    raise ValueError("native action override was not honored")
                timing["act"] += time.perf_counter() - before
                check_memory("act", run_actions)
                before = time.perf_counter()
                results = [env.step(action) for env, action in zip(environments, selected)]
                timing["environment"] += time.perf_counter() - before
                frames, rewards, terminated, truncated, _ = map(list, zip(*results))
                before = time.perf_counter()
                boundary_fields = {}
                life_resets = []
                if life_boundary:
                    # Agent-side episode boundary: the stored stream ends at the lost life and
                    # restarts from the same frame; rewards and the emulator's game are unchanged.
                    lost = [monitor.take_losses() > 0 for monitor in life_monitors]
                    life_resets = [stream for stream in ids
                                   if lost[stream] and not (terminated[stream] or truncated[stream])]
                    boundary_fields = dict(life_terminals=[stream in life_resets for stream in ids])
                    stored_rewards = agent.observe(ids, frames, rewards,
                        [bool(terminated[stream]) or stream in life_resets for stream in ids], truncated)
                else:
                    stored_rewards = agent.observe(ids, frames, rewards, terminated, truncated)
                timing["observe"] += time.perf_counter() - before
                check_memory("observe", run_actions + args.num_envs)
                run_actions += args.num_envs
                emit(dict(event="transition", vector_tick=tick, run_step=run_actions,
                          actions=selected, rewards=rewards, stored_rewards=stored_rewards,
                          terminated=terminated, truncated=truncated,
                          executed_action_frames=[env.executed_action_frames for env in environments],
                          **boundary_fields,
                          **(dict(action_overrides=overrides) if exploration else {})))
                before = time.perf_counter()
                reports = ([] if args.evaluate or run_actions < args.learning_starts
                           else agent.learn_scheduled())
                timing["learn"] += time.perf_counter() - before
                check_memory("learn", run_actions)
                for report in reports:
                    require_numbers(report)
                    emit(dict(event="learner", run_step=run_actions, report=report))
                resets = []
                for stream in ids:
                    episode_returns[stream] += float(rewards[stream])
                    total_rewards[stream] += float(rewards[stream])
                    episode_lengths[stream] += 1
                    if terminated[stream] or truncated[stream]:
                        result = dict(event="episode", stream=stream, run_step=run_actions,
                                      stream_step=tick, episode=episode_counts[stream],
                                      episode_return=episode_returns[stream], episode_length=episode_lengths[stream],
                                      elapsed_seconds=time.perf_counter() - started,
                                      terminated=bool(terminated[stream]), truncated=bool(truncated[stream]))
                        emit(result)
                        completed.append(result)
                        episode_counts[stream] += 1
                        natural_episode_counts[stream] += bool(terminated[stream] and not truncated[stream])
                        episode_returns[stream] = 0.0
                        episode_lengths[stream] = 0
                        resets.append(stream)
                before = time.perf_counter()
                if life_resets:
                    agent.begin_episodes(life_resets, [frames[stream] for stream in life_resets])
                if resets:
                    reset_frames = [environments[stream].reset()[0] for stream in resets]
                    agent.begin_episodes(resets, reset_frames)
                    for stream, frame in zip(resets, reset_frames):
                        frames[stream] = frame
                        if life_monitors:
                            life_monitors[stream].take_losses()
                    check_memory("reset", run_actions)
                    if exploration:
                        exploration.reset(resets)
                    emit(dict(event="reset", run_step=run_actions, streams=resets))
                timing["reset"] += time.perf_counter() - before
                restart = run_actions == args.restart_actions
                if args.checkpoint and (restart or run_actions - last_checkpoint >= args.checkpoint_every):
                    save()
                    last_checkpoint = run_actions
                if restart:
                    starting_updates -= agent.learner_step
                    del agent
                    gc.collect()
                    agent, encoder_transplant = fresh_agent_on_encoder(
                        config, args.checkpoint / str(run_actions), args.num_envs)
                    agent.begin_episodes(ids, frames)
                    check_memory("restarted", run_actions)
                    emit(dict(event="restart", run_step=run_actions, encoder_transplant=encoder_transplant))
                if run_actions - last_report >= args.report_every:
                    event = progress("progress")
                    emit(event)
                    print(f"{run_actions}/{args.steps} actions; {event['actions_per_second']:.2f} actions/s; "
                          f"{agent.learner_step - starting_updates} updates; debt={agent.training_debt:.3f}", flush=True)
                    last_report = run_actions
                if args.episodes_per_env and min(natural_episode_counts) >= args.episodes_per_env:
                    break
            if args.checkpoint and run_actions != last_checkpoint:
                save()
            event = progress("run_end")
            check_memory("finished", run_actions)
            reason = "budget_complete"
            if args.episodes_per_env:
                reason = "episode_budget_complete" if min(natural_episode_counts) >= args.episodes_per_env else "action_cap_reached"
            event.update(reason="interrupted" if stop else reason,
                         **episode_summary(completed),
                         learner_updates=agent.learner_step - starting_updates)
            emit(event)
            print(json.dumps(event, indent=2), flush=True)
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    finally:
        output.close()
        if memory_output is not None:
            memory_output.close()
        for env in environments:
            env.close()


if __name__ == "__main__":
    main()
