"""Real sensors and motors, the app's push-map search and the scoreboard page."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from pack_helpers import copy_example, edit

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots.api import make_robot, run_scenario  # noqa: E402
from creature_lab.robots.checkup import has_motor_speeds, run_checkup  # noqa: E402
from creature_lab.robots.pack import register_pack  # noqa: E402
from creature_lab.robots.rollout import SENSOR_NOISE  # noqa: E402
from creature_lab.robots.types import Scenario  # noqa: E402


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _pack(tmp_path: Path, *, speeds: bool = False) -> None:
    folder = copy_example(tmp_path / "pack")
    edit(folder, "robot.toml", "walks = false", "walks = true")
    if speeds:
        text = (folder / "robot.toml").read_text(encoding="utf-8")
        text = text.replace("kd = ", "velocity_limit = 20.0, kd = ")
        (folder / "robot.toml").write_text(text, encoding="utf-8")
    with (folder / "robot.toml").open("a", encoding="utf-8") as handle:
        handle.write("\n[levels]\nshoves_n = [5]\ngrips = [0.4]\npayloads_kg = [1]\n")
    register_pack(folder)


def _scenario(**changes) -> Scenario:
    return Scenario(robot="stick_biped", policy="stand", seconds=1.0, **changes).with_case_seed()


def test_sensor_noise_changes_what_the_policy_is_told_and_repeats_exactly(cache, tmp_path):
    _pack(tmp_path)
    robot = make_robot(_scenario(sensor_noise=1.0))
    noise = robot.noise("joint_vel", 1000)
    assert np.abs(noise).max() <= SENSOR_NOISE["joint_vel"] and np.std(noise) > 0.5
    assert not make_robot(_scenario()).noise("joint_vel", 5).any()
    assert not robot.noise("command", 3).any()  # the controller knows its own command

    first = run_scenario(_scenario(sensor_noise=1.0))
    again = run_scenario(_scenario(sensor_noise=1.0))
    np.testing.assert_array_equal(first.qpos, again.qpos)
    assert _scenario().digest() != _scenario(sensor_noise=1.0).digest()


def test_a_motor_curve_needs_speeds_and_limits_torque_with_speed(cache, tmp_path):
    _pack(tmp_path)
    assert not has_motor_speeds("stick_biped")
    with pytest.raises(ValueError, match="top speeds are not known"):
        make_robot(_scenario(motor_curve=True))


def test_the_curve_takes_torque_away_as_a_joint_speeds_up(cache, tmp_path):
    _pack(tmp_path, speeds=True)
    assert has_motor_speeds("stick_biped")
    robot = make_robot(_scenario(motor_curve=True))
    joint = int(robot._curve_joint[0])
    dof = int(robot._curve_dof[0])
    limit = float(robot._curve_limit[0])
    robot.limit_motors()
    assert robot.model.jnt_actfrcrange[joint][1] == pytest.approx(limit)
    robot.data.qvel[dof] = 10.0  # half the top speed
    robot.limit_motors()
    low, high = robot.model.jnt_actfrcrange[joint]
    assert high == pytest.approx(limit / 2) and low == pytest.approx(-limit)
    robot.data.qvel[dof] = 30.0  # beyond it: no torque left in that direction
    robot.limit_motors()
    low, high = robot.model.jnt_actfrcrange[joint]
    assert high < 0 and low <= high


def test_the_check_up_tries_real_sensors_and_motors(cache, tmp_path):
    _pack(tmp_path, speeds=True)
    result = run_checkup("stick_biped", "stand", tmp_path / "out", phases=1)
    keys = {c.key for c in result.conditions}
    assert {"sensors_1", "sensors_2", "motors_curve"} <= keys
    run = run_scenario(_scenario())
    assert run.target.shape == (50, 6) and run.feet.shape[0] == 50
    assert run.provenance["feet"] and "shin" in run.provenance["feet"][0]


def test_the_app_searches_for_the_weakest_point_in_the_background(cache, tmp_path):
    from creature_lab.robots.weakest import Cell, PushMap
    from creature_lab.web.pushmaps import PushMaps

    _pack(tmp_path)

    def search(robot, policy, progress):
        progress("shoves from behind")
        return PushMap(robot, policy, 80.0, [Cell(0, 4.0, 10.0, 10.5)])

    maps = PushMaps(tmp_path / "weakest", search=search)
    assert maps.status("stick_biped", "stand") == {"state": "none"}
    assert maps.start("stick_biped", "stand")["state"] == "running"
    for _ in range(200):
        status = maps.status("stick_biped", "stand")
        if status["state"] != "running":
            break
        time.sleep(0.05)
    assert status["state"] == "done", status
    assert "Weakest point" in status["summary"] and "<svg" in status["svg"]
    assert status["tests"] == 2
    # ... and both are among the app's saved tests, to watch and rerun.
    from creature_lab.web.regression import tests_dir

    names = sorted(p.name for p in tests_dir().glob("*.test.json"))
    assert len(names) == 2 and "just-under" in names[1] and "just-over" in names[0], names


def test_a_failed_search_says_why(tmp_path):
    from creature_lab.web.pushmaps import PushMaps

    def search(robot, policy, progress):
        raise RuntimeError("no such robot")

    maps = PushMaps(tmp_path / "weakest", search=search)
    maps.start("x", "y")
    for _ in range(200):
        status = maps.status("x", "y")
        if status["state"] != "running":
            break
        time.sleep(0.05)
    assert status == {"state": "failed", "message": "no such robot"}


def test_the_scoreboard_lists_each_checked_policy(cache, tmp_path):
    from creature_lab.robots.scoreboard import write_scoreboard

    _pack(tmp_path)
    run_checkup("stick_biped", "stand", tmp_path / "results" / "a" / "stand", phases=1)
    page = tmp_path / "site" / "scoreboard.html"
    assert write_scoreboard([tmp_path / "results"], page) == 1
    text = page.read_text(encoding="utf-8")
    assert "Stick biped" in text and "Commands followed" in text
    assert "does not certify" in text
    with pytest.raises(FileNotFoundError):
        write_scoreboard([tmp_path / "empty"], page)
