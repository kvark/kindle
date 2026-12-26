"""The in-run restart continues the same games with a fresh agent on the run's own encoder; no GPU."""
import json
from pathlib import Path
import sys

import kindle
import pytest

from test_life_loss_terminal import RawEnvironment, atari_vector, audit, command


@pytest.mark.parametrize('extra', [
    ['--restart-actions', '4'],
    ['--cdp', '--restart-actions', '4', '--checkpoint', 'unused'],
    ['--cdp', '--restart-actions', '3', '--checkpoint', 'unused', '--checkpoint-history'],
    ['--cdp', '--restart-actions', '8', '--checkpoint', 'unused', '--checkpoint-history']])
def test_invalid_restarts_fail_before_environment(monkeypatch, tmp_path, capsys, extra):
    monkeypatch.setattr(atari_vector.gym, 'make', lambda *a, **kw: pytest.fail('environment constructed'))
    monkeypatch.setattr(sys, 'argv', command(tmp_path, ['--num-envs', '2', '--steps', '8', *extra]))
    with pytest.raises(SystemExit): atari_vector.main()
    assert 'restart-actions requires' in capsys.readouterr().err


@pytest.mark.parametrize('restart_actions', [4, 6])
def test_restart_keeps_the_games_and_replaces_the_agent(monkeypatch, tmp_path, restart_actions):
    agents, donors = [], []

    class Agent:
        environment_step = learner_step = replay_len = training_debt = 0
        provenance = gpu_device = trainable_parameter_counts = {}
        cpu_worker_threads = 1

        def __init__(self, config):
            self.config, self.begun = config, []
            agents.append(self)

        @classmethod
        def learned_rgb(cls, streams, config): return cls(config)

        def begin_episodes(self, streams, frames):
            self.begun.append((list(streams), [int(frame.max()) for frame in frames]))
            self.replay_len += len(streams)

        def act(self, *, greedy): return [0, 0]

        def observe(self, streams, frames, rewards, terminated, truncated):
            self.environment_step += len(streams)
            self.replay_len += len(streams)
            return [[reward, 0.] for reward in rewards]

        def learn_scheduled(self): return []

        def save_checkpoint(self, path): (Path(path)/'saved').write_text(str(self.environment_step))

    def on_encoder(config, donor, streams):
        donors.append((donor, (donor/'saved').read_text()))
        return Agent(config), dict(donor=str(donor))

    kindle.default_config  # load the native module first; its lazy import would undo the patch
    monkeypatch.setitem(kindle.__dict__, 'VectorAgent', Agent)
    monkeypatch.setattr(atari_vector.gym, 'make', lambda *args, **kwargs: RawEnvironment())
    monkeypatch.setattr(atari_vector, 'checkpoint_identity', lambda path: dict(path=str(path)))
    monkeypatch.setattr(atari_vector, 'fresh_agent_on_encoder', on_encoder)
    monkeypatch.setattr(sys, 'argv', command(tmp_path, [
        '--num-envs', '2', '--steps', '8', '--train-ratio', '0', '--cdp', '--life-loss-terminal',
        '--checkpoint', str(tmp_path/'final'), '--checkpoint-history', '--checkpoint-every', '1000',
        '--restart-actions', str(restart_actions)]))
    atari_vector.main()
    rows = [json.loads(line) for line in (tmp_path/'run.jsonl').read_text().splitlines()]
    assert len(agents) == 2 and donors == [(tmp_path/'final'/str(restart_actions), str(restart_actions))]
    assert [row['run_step'] for row in rows if row['event'] == 'restart'] == [restart_actions]
    assert sorted(path.name for path in (tmp_path/'final').iterdir()) == [str(restart_actions), '8']
    # The game ends on the second tick: a restart there sees the new game's first frame, one tick later its last frame.
    assert agents[1].begun[0] == ([0, 1], [0, 0] if restart_actions == 4 else [4, 4])
    assert agents[1].environment_step == 8 - restart_actions
    assert rows[-1]['episode_counts'] == [2, 2] and rows[-1]['total_rewards'] == [16., 16.]
    assert audit(tmp_path/'run.jsonl')['actions'] == 8
    for mutation in ('undeclared', 'missing', 'moved'):
        changed = json.loads(json.dumps(rows))
        if mutation == 'undeclared': del changed[0]['restart_actions']
        elif mutation == 'missing': changed = [row for row in changed if row['event'] != 'restart']
        else: changed[0]['restart_actions'] = 2
        (tmp_path/'changed.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in changed))
        with pytest.raises(ValueError): audit(tmp_path/'changed.jsonl')
