"""PyTorch policy files read without PyTorch, and ONNX policies that keep (or lose) their memory.

The fixtures in tests/data/torch were written by real PyTorch (make_fixtures.py) in the shapes
legged_gym, unitree_rl_gym, Isaac Lab and rsl_rl export, with the actions PyTorch computed for four
observations; the numpy reader must give the same actions.
"""

from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from creature_lab.robots import torchfile
from creature_lab.robots.policies import TorchPolicy, load_policy, memory_warning

DATA = Path(__file__).parent / "data" / "torch"
EXPECTED = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))
OBSERVATIONS = np.array(EXPECTED["observations"], dtype=np.float32)


def _actions(policy) -> np.ndarray:
    policy.reset()
    return np.array([policy.act(step) for step in OBSERVATIONS])


@pytest.mark.parametrize(
    "name",
    ["mlp_jit.pt", "mlp_relu_jit.pt", "lstm_jit.pt", "isaaclab_gru_jit.pt", "rsl_rl_model_1500.pt"],
)
def test_pytorch_files_give_pytorchs_actions(name: str) -> None:
    policy = load_policy(DATA / name)
    assert isinstance(policy, TorchPolicy)
    assert (policy.obs_len, policy.action_len) == (5, 3)
    np.testing.assert_allclose(_actions(policy), np.array(EXPECTED[name]), atol=1e-5)


def test_memory_starts_again_at_reset() -> None:
    policy = load_policy(DATA / "lstm_jit.pt")
    first = _actions(policy)
    np.testing.assert_allclose(_actions(policy), first)  # _actions resets first
    assert policy.recurrent


def test_what_each_file_is_and_what_was_assumed() -> None:
    jit = torchfile.policy_layers(DATA / "isaaclab_gru_jit.pt")
    assert jit.source == "TorchScript export"
    assert jit.memory == "gru" and jit.norm_mean is not None and jit.norm_eps == pytest.approx(0.01)
    assert [kind for _, _, kind in jit.linear] == ["Tanh", None]
    assert jit.assumed == []
    checkpoint = torchfile.policy_layers(DATA / "rsl_rl_model_1500.pt")
    assert checkpoint.source == "rsl_rl checkpoint (iteration 1500)"
    assert checkpoint.memory == "lstm" and len(checkpoint.memory_layers) == 2
    assert any("ELU" in line for line in checkpoint.assumed)  # not saved in a checkpoint


def test_a_stateful_onnx_export_carries_its_memory() -> None:
    pytest.importorskip("onnxruntime")
    policy = load_policy(DATA / "lstm_stateful.onnx")
    assert policy.recurrent
    np.testing.assert_allclose(
        _actions(policy), np.array(EXPECTED["lstm_stateful.onnx"]), atol=1e-5
    )
    assert memory_warning(DATA / "lstm_stateful.onnx") is None


def test_a_frozen_onnx_export_is_named() -> None:
    warning = memory_warning(DATA / "lstm_frozen.onnx")
    assert warning is not None and "LSTM" in warning and "restarts at zero" in warning
    assert memory_warning(DATA / "mlp_jit.pt") is None


def test_the_pickle_never_calls_what_it_names(tmp_path: Path) -> None:
    """A .pt whose pickle asks to run a function gets an inert record instead."""

    class Boom:
        def __reduce__(self):
            return (print, ("this must not run",))

    archive = tmp_path / "evil.pt"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("evil/data.pkl", pickle.dumps({"model_state_dict": Boom()}, protocol=2))
    found = torchfile.read(archive)
    record = found.obj["model_state_dict"]
    assert isinstance(record, torchfile.Record) and record.name.endswith(".print")
    with pytest.raises(torchfile.TorchFileError):
        torchfile.policy_layers(archive)


def test_not_a_pytorch_file(tmp_path: Path) -> None:
    junk = tmp_path / "policy.pt"
    junk.write_bytes(b"not a zip")
    with pytest.raises(torchfile.TorchFileError, match="not a PyTorch zip archive"):
        torchfile.read(junk)
    with pytest.raises(ValueError, match=r"\.onnx, \.pt"):
        load_policy(tmp_path / "policy.h5")
