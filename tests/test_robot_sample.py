"""The sample test: the whole workflow on a robot that ships in the package."""

from __future__ import annotations

from importlib import resources

import pytest
from typer.testing import CliRunner

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots.cli import robots_app  # noqa: E402
from creature_lab.robots.recipe import read_test  # noqa: E402
from creature_lab.robots.sample import (  # noqa: E402
    _FILES,
    KEY,
    LEANING_BIAS,
    SHOVE_N,
    run_sample,
)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    return tmp_path


def test_the_sample_robot_and_both_checkpoints_ship_in_the_package():
    folder = resources.files("creature_lab.robots").joinpath("data", "sample", KEY)
    assert all(folder.joinpath(name).is_file() for name in _FILES)


def test_the_leaning_checkpoint_is_its_recipe_and_stands_until_the_shove(cache):
    """The sample's story must be what the replay shows: the leaning checkpoint stands on its own,
    the shove knocks it over, and the stand-still policy takes the same shove."""
    import numpy as np
    from pack_helpers import make_policy_module

    from creature_lab.robots.analysis import analyze
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.sample import prepare_sample
    from creature_lab.robots.types import Scenario

    folder = resources.files("creature_lab.robots").joinpath("data", "sample", KEY)
    recipe = make_policy_module().policy_bytes(np.zeros((27, 6)), np.array(LEANING_BIAS))
    assert folder.joinpath("leaning.onnx").read_bytes() == recipe

    prepare_sample()

    def ending(policy: str, push_n: float) -> tuple[str, float | None]:
        scenario = Scenario(
            robot=KEY, policy=policy, seconds=6.0, push_n=push_n, push_at_s=2.0, title="t"
        )
        result = analyze(run_scenario(scenario))
        return result.outcome, result.fall_time_s

    assert ending("leaning", 0.0) == ("walked", None)
    outcome, fell_at = ending("leaning", SHOVE_N)
    assert outcome == "fell" and fell_at > 2.0  # after the shove, not before it
    assert ending("stand", SHOVE_N) == ("walked", None)


def test_the_sample_saves_a_test_and_the_second_checkpoint_regresses(cache):
    steps: list[str] = []

    result = run_sample(cache / "out", progress=steps.append)

    assert result.status == "regression" and result.seconds < 60
    assert len(steps) == 4 and "saving that as a regression test" in steps
    test = read_test(result.test_file)
    assert test.rule.kind == "stays_up" and test.reference.policy == "stand"
    assert test.reference.passed and test.case["push_n"] == SHOVE_N
    assert (cache / "out" / "rerun" / "result.json").is_file()
    assert (result.reference_run / "robot_run.json").is_file()
    again = run_sample(cache / "out2")  # idempotent: the robot and checkpoint are already there
    assert again.status == "regression"


def test_the_sample_command_tells_the_story(cache):
    result = CliRunner().invoke(robots_app, ["sample", "--out", str(cache / "out")])

    out = " ".join(result.stdout.split())
    assert result.exit_code == 0, result.stdout
    assert "Regression" in out and "leaning: It fell" in out and "stand (rerun)" in out
    assert "not walking and not hardware" in out
