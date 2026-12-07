"""The sample test: the whole workflow on a robot that ships in the package."""

from __future__ import annotations

from importlib import resources

import pytest
from typer.testing import CliRunner

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots.cli import robots_app  # noqa: E402
from creature_lab.robots.recipe import read_test  # noqa: E402
from creature_lab.robots.sample import _FILES, KEY, run_sample  # noqa: E402


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    return tmp_path


def test_the_sample_robot_and_both_checkpoints_ship_in_the_package():
    folder = resources.files("creature_lab.robots").joinpath("data", "sample", KEY)
    assert all(folder.joinpath(name).is_file() for name in _FILES)


def test_the_sample_saves_a_test_and_the_second_checkpoint_regresses(cache):
    steps: list[str] = []

    result = run_sample(cache / "out", progress=steps.append)

    assert result.status == "regression" and result.seconds < 60
    assert len(steps) == 4 and "saving that as a regression test" in steps
    test = read_test(result.test_file)
    assert test.rule.kind == "stays_up" and test.reference.policy == "stand"
    assert test.reference.passed and test.case["push_n"] == 5.0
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
