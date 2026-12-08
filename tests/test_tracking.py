"""Command tracking: the command a maneuver gives over time, and how a run is scored against it."""

from __future__ import annotations

import numpy as np
import pytest
from robot_helpers import synthetic_run

from creature_lab.robots.tracking import (
    SIDESTEP_SHARE,
    START_S,
    STOP_S,
    TURN_RAD_S,
    command_at,
    measure_tracking,
)
from creature_lab.robots.types import Scenario


def _scenario(maneuver: str | None, command: float = 0.5) -> Scenario:
    return Scenario(robot="microduck", policy="velstand", command=command, maneuver=maneuver)


def test_a_maneuver_changes_the_command_two_seconds_in():
    assert command_at(_scenario(None), 5.0) == (0.5, 0.0, 0.0)
    assert command_at(_scenario("turn_left"), START_S - 0.1) == (0.5, 0.0, 0.0)
    assert command_at(_scenario("turn_left"), START_S) == (0.5, 0.0, TURN_RAD_S)
    assert command_at(_scenario("turn_right"), 5.0)[2] == -TURN_RAD_S
    assert command_at(_scenario("sidestep_left"), 5.0) == (0.0, SIDESTEP_SHARE * 0.5, 0.0)
    assert command_at(_scenario("stop_and_go"), STOP_S[0] + 0.1) == (0.0, 0.0, 0.0)
    assert command_at(_scenario("stop_and_go"), STOP_S[1] + 0.1) == (0.5, 0.0, 0.0)
    assert command_at(_scenario("speed_up"), 5.0)[0] > 0.5


def test_maneuvers_are_new_tests_and_old_scenarios_hash_as_before():
    assert (
        _scenario(None).digest()
        == Scenario(robot="microduck", policy="velstand", command=0.5).digest()
    )
    assert _scenario("turn_left").digest() != _scenario(None).digest()


def _with_motion(maneuver: str, yaw_rate: float = 0.0, left: float = 0.0, still: bool = False):
    """A synthetic run of ``maneuver`` whose trunk turns at ``yaw_rate`` and drifts ``left``."""
    run = synthetic_run(qpos_width=9)
    run.scenario = _scenario(maneuver)
    t = run.time
    yaw = np.where(t >= START_S, (t - START_S) * yaw_rate, 0.0)
    run.qpos[:, 3] = np.cos(yaw / 2)  # w
    run.qpos[:, 6] = np.sin(yaw / 2)  # z
    speed = np.full(len(t), 0.5)
    if still:
        speed[(t >= STOP_S[0]) & (t < STOP_S[1])] = 0.0
    heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    side = np.stack([-np.sin(yaw), np.cos(yaw)], axis=1)
    velocity = heading * speed[:, None] + side * left
    run.trunk_pos[:, :2] = np.cumsum(velocity * 0.02, axis=0)
    return run


def test_a_turn_is_scored_on_its_turn_rate():
    good = measure_tracking(_with_motion("turn_left", yaw_rate=0.45), None)
    poor = measure_tracking(_with_motion("turn_left", yaw_rate=0.1), None)
    wrong = measure_tracking(_with_motion("turn_right", yaw_rate=0.4), None)
    assert good.passed and good.achieved == pytest.approx(0.45, abs=0.02)
    assert not poor.passed and "turned at 0.10 rad/s (20%)" in poor.text
    assert not wrong.passed  # turned left when told to turn right


def test_a_sidestep_and_a_fall():
    side = measure_tracking(_with_motion("sidestep_left", left=0.25), None)
    assert side.passed and "the right way" in side.text
    fell = measure_tracking(_with_motion("sidestep_left", left=0.25), fell_at_s=4.0)
    assert not fell.passed and "fell at 4.0 s" in fell.text


def test_stop_and_go_needs_a_standstill_and_a_restart():
    stood = measure_tracking(_with_motion("stop_and_go", still=True), None)
    marched = measure_tracking(_with_motion("stop_and_go", still=False), None)
    assert stood.passed and stood.still_mps == pytest.approx(0.0, abs=0.01)
    assert not marched.passed and "kept moving" in marched.text


def test_no_maneuver_no_tracking():
    assert measure_tracking(synthetic_run(), None) is None
