import copy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import atari_vector
import kindle

INVALID_CASES = [
    *[(["--discount-horizon", v], "between 2 and 33554430")
      for v in ("0", "1", "-1", "33554431", "33554432", "18446744073709551616")],
    *[(["--discount-horizon", v], "invalid int value") for v in ("1.5", "nan")],
    *[(["--dynamics-scale", v], "finite and positive in F32")
      for v in ("0", "-1", "nan", "inf", "1e300", "1e-300")],
    *[(["--representation-scale", v], "finite and positive in F32")
      for v in ("0", "-1", "nan", "inf", "1e300", "1e-300")],
    *[(["--latent-unimix=" + v], "representable in F32")
      for v in ("-0.1", "1", "2", "nan", "inf", "-inf", "1e-50", "0.99999999")],
    *[([*base, flag, val], msg)
      for flag, val in (("--discount-horizon", "100"), ("--dynamics-scale", "3"),
                        ("--representation-scale", ".01"), ("--latent-unimix", ".001"))
      for base, msg in ((["--restore", "unused"], "training overrides"),
                        (["--evaluate"], "requires fresh training"),
                        (["--evaluate", "--greedy"], "requires fresh training"))],
    *[([ "--restore", "unused", f"{flag}={val}"], "training overrides")
      for flag, val in (("--discount-horizon", "100"), ("--dynamics-scale", "3"),
                        ("--representation-scale", ".01"), ("--latent-unimix", ".001"))],
]


@pytest.mark.parametrize("args,message", INVALID_CASES)
def test_vector_override_rejects_invalid_runs(monkeypatch, tmp_path, capsys, args, message):
    output = tmp_path / "never.jsonl"
    monkeypatch.setattr(sys, "argv", ["atari_vector.py", "--output", str(output), *args])
    with pytest.raises(SystemExit) as error:
        atari_vector.main()
    assert error.value.code == 2 and not output.exists()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("flag,path,default_val,values", [
    ("--discount-horizon", ("horizon",), 333, (100, 2, 33554430)),
    ("--dynamics-scale", ("loss_scales", "dynamics"), 1.0, (3.0,)),
    ("--representation-scale", ("loss_scales", "representation"), 0.1, (0.01,)),
    ("--latent-unimix", ("unimix",), 0.01, (0.001, 0, 0.999)),
])
@pytest.mark.parametrize("cdp", [False, True])
def test_vector_override_changes_only_requested_field(monkeypatch, tmp_path, cdp, flag, path, default_val, values):
    env = SimpleNamespace(action_space=SimpleNamespace(n=18), reset=lambda **_: (None, {}), close=lambda: None)
    monkeypatch.setattr(atari_vector.gym, "make", lambda *_, **__: env)
    monkeypatch.setattr(atari_vector, "DreamerAtariPreprocessing", lambda e, **_: e)
    configs = []

    def construct(_streams, config):
        configs.append(copy.deepcopy(config))
        raise RuntimeError("config checked before GPU")

    monkeypatch.setattr(kindle, "VectorAgent", SimpleNamespace(learned_rgb=construct))
    for i, value in enumerate((None, default_val, *values)):
        monkeypatch.setattr(sys, "argv", [
            "atari_vector.py", "--output", str(tmp_path / f"override-{i}.jsonl"),
            *(["--cdp", "--cdp-centered"] if cdp else []),
            *([flag, str(value)] if value is not None else []),
        ])
        with pytest.raises(RuntimeError, match="config checked before GPU"):
            atari_vector.main()

    def get(cfg):
        for key in path:
            cfg = cfg[key]
        return cfg

    def set_val(cfg, val):
        for key in path[:-1]:
            cfg = cfg[key]
        cfg[path[-1]] = val

    default, explicit_default, *modified = configs
    assert get(default) == get(kindle.default_config(18)) == default_val
    assert explicit_default == default
    for config, value in zip(modified, values):
        assert get(config) == value
        if flag == "--discount-horizon":
            gamma = np.float32(1) - np.float32(1) / np.float32(value)
            assert 0 < gamma < 1
        set_val(config, default_val)
        assert config == default
