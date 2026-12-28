"""Life-loss terminals (training) and belief resets (frozen evaluation) keep whole games in the emulator and the log; no GPU."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import gymnasium as gym
import kindle
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'examples'))
import atari_vector
from atari import DreamerAtariPreprocessing
from kindle._life_loss import LifeLossMonitor
from kindle._vector_audit import audit


def command(tmp_path, extra):
    return ['atari_vector.py', 'ALE/Breakout-v5', '--output', str(tmp_path/'run.jsonl'), *extra]


class RawEnvironment(gym.Env):
    action_space = gym.spaces.Discrete(18)
    observation_space = gym.spaces.Box(0, 255, (210, 160, 3), dtype=np.uint8)

    def __init__(self):
        self.ale = SimpleNamespace(lives=lambda: self.life_count)
        self.closed = False

    def get_action_meanings(self):
        return ['NOOP', 'FIRE'] + [str(i) for i in range(2, 18)]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.frame = 0
        self.life_count = 3
        return np.zeros((210, 160, 3), dtype=np.uint8), {'reset': True}

    def step(self, action):
        self.frame += 1
        if self.frame in (1, 6): self.life_count -= 1
        if self.frame == 2: self.life_count += 1
        return np.full((210, 160, 3), self.frame, dtype=np.uint8), 1., self.frame == 8, False, {'action': action}

    def close(self):
        self.closed = True


def test_raw_monitor_preserves_pooling_rewards_flags_and_counts_losses():
    monitored = LifeLossMonitor(RawEnvironment())
    wrapped = DreamerAtariPreprocessing(monitored, noop_max=0, screen_size=None)
    control = DreamerAtariPreprocessing(RawEnvironment(), noop_max=0, screen_size=None)
    np.testing.assert_array_equal(wrapped.reset(seed=7)[0], control.reset(seed=7)[0])
    for expected in (1, 1):  # The first action's loss is not hidden by the gain that follows it.
        actual, reference = wrapped.step(3), control.step(3)
        np.testing.assert_array_equal(actual[0], reference[0])
        assert actual[1:] == reference[1:]
        assert monitored.take_losses() == expected
        assert monitored.take_losses() == 0
    assert wrapped.executed_action_frames == control.executed_action_frames == 8
    wrapped.reset()
    assert monitored.take_losses() == 0
    monitored.env.life_count = 2
    monitored.env.frame = 1
    monitored.step(0)  # A gain alone is not a loss.
    assert monitored.take_losses() == 0
    monitored.env.frame = 0
    monitored.step(0)
    monitored.reset()
    assert monitored.take_losses() == 0


@pytest.mark.parametrize('extra,message', [
    (['--life-loss-terminal', '--evaluate'], 'life-loss-terminal requires training'),
    (['--life-loss-terminal', '--evaluate', '--restore', 'unused'], 'life-loss-terminal requires training'),
    (['--learning-starts', '8', '--evaluate'], 'learning-starts requires training'),
    (['--learning-starts', '-1'], 'learning-starts must be non-negative')])
def test_invalid_training_boundary_options_fail_before_environment(monkeypatch, tmp_path, capsys, extra, message):
    monkeypatch.setattr(atari_vector.gym, 'make', lambda *a, **kw: pytest.fail('environment constructed'))
    monkeypatch.setattr(sys, 'argv', command(tmp_path, extra))
    with pytest.raises(SystemExit): atari_vector.main()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize('extra', [[], ['--evaluate'], ['--restore', 'unused']])
def test_life_reset_is_frozen_evaluation_only(monkeypatch, tmp_path, capsys, extra):
    monkeypatch.setattr(atari_vector.gym, 'make', lambda *a, **kw: pytest.fail('environment constructed'))
    monkeypatch.setattr(sys, 'argv', command(tmp_path, ['--life-loss-reset', *extra]))
    with pytest.raises(SystemExit): atari_vector.main()
    assert 'life-loss-reset requires frozen restore' in capsys.readouterr().err


@pytest.mark.parametrize('enabled,restored', [(False, False), (True, False), (True, True)])
def test_life_terminals_reach_only_the_stored_stream(monkeypatch, tmp_path, enabled, restored):
    environments, observed, begun, learned = [], [], [], []

    class Agent:
        environment_step = learner_step = replay_len = training_debt = 0
        provenance = gpu_device = trainable_parameter_counts = {}
        cpu_worker_threads = 1

        @classmethod
        def learned_rgb(cls, streams, config):
            instance = cls()
            instance.config = config
            return instance

        @classmethod
        def restore_rgb(cls, path, streams):
            return cls.learned_rgb(streams, dict(kindle.default_config(18), observation_kind='rgb64'))

        def begin_episodes(self, streams, frames):
            begun.append((list(streams), [int(frame.max()) for frame in frames]))
            self.replay_len += len(streams)

        def act(self, *, greedy): return [0, 0]

        def observe(self, streams, frames, rewards, terminated, truncated):
            observed.append((list(terminated), list(truncated), [int(frame.max()) for frame in frames]))
            self.environment_step += len(streams)
            self.replay_len += len(streams)
            return [[reward, 0.] for reward in rewards]

        def learn_scheduled(self):
            learned.append(self.environment_step)
            return []

    def make(*args, **kwargs):
        environments.append(RawEnvironment())
        return environments[-1]

    kindle.default_config  # load the native module first; its lazy import would undo the patch
    monkeypatch.setitem(kindle.__dict__, 'VectorAgent', Agent)
    monkeypatch.setattr(atari_vector.gym, 'make', make)
    monkeypatch.setattr(atari_vector, 'checkpoint_identity', lambda path: dict(path=str(path)))
    options = ['--num-envs', '2', '--steps', '6', *(
        ['--restore', 'unused', '--observation-size', 'native', '--learning-starts', '4'] if restored else
        ['--train-ratio', '0', '--cdp'])]
    monkeypatch.setattr(sys, 'argv', command(tmp_path, options + (['--life-loss-terminal'] if enabled else [])))
    atari_vector.main()
    rows = [json.loads(line) for line in (tmp_path/'run.jsonl').read_text().splitlines()]
    transitions = [row for row in rows if row['event'] == 'transition']
    # Updates wait for learning-starts, counted in this run's actions.
    assert learned == ([4, 6] if restored else [2, 4, 6]) and rows[0].get('learning_starts') == (4 if restored else None)
    # The fixture loses a life in the first action of each game and ends on the second.
    assert [row['terminated'] for row in transitions] == [[False] * 2, [True] * 2, [False] * 2]
    assert rows[-1]['episode_counts'] == [1, 1] and rows[-1]['total_rewards'] == [12., 12.]
    assert [row['streams'] for row in rows if row['event'] == 'reset'] == [[0, 1]]
    assert (rows[0].get('life_loss_terminal_kind') == atari_vector.LIFE_TERMINAL_KIND) == enabled
    if enabled:
        assert [stored[0] for stored in observed] == [[True] * 2] * 3
        assert [row['life_terminals'] for row in transitions] == [[True] * 2, [False] * 2, [True] * 2]
        # Stored episodes restart on the frame that showed the loss; the game is reset only when it ends.
        assert [streams for streams, _ in begun] == [[0, 1]] * 4
        assert begun[1][1] == observed[0][2] and begun[3][1] == observed[2][2]
        assert begun[2][1] != observed[1][2]
    else:
        assert [stored[0] for stored in observed] == [[False] * 2, [True] * 2, [False] * 2]
        assert all('life_terminals' not in row for row in transitions)
        assert [streams for streams, _ in begun] == [[0, 1]] * 2
    assert all(not any(stored[1]) for stored in observed)
    assert audit(tmp_path/'run.jsonl')['updates'] == 0
    if enabled:
        for mutation in ('undeclared', 'flag', 'boundary', 'evaluation-kind'):
            changed = json.loads(json.dumps(rows))
            target = next(row for row in changed if row['event'] == 'transition')
            if mutation == 'undeclared': del changed[0]['life_loss_terminal_kind']
            elif mutation == 'flag': target['life_terminals'] = [1, 1]
            elif mutation == 'evaluation-kind': changed[0]['life_loss_terminal_kind'] = atari_vector.LIFE_RESET_KIND
            else: target['life_terminals'], target['terminated'] = [True, True], [True, True]
            (tmp_path/'changed.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in changed))
            with pytest.raises(ValueError): audit(tmp_path/'changed.jsonl')
