"""Gait quality from recorded feet, and a real robot's log beside the simulation."""

from __future__ import annotations

import numpy as np
import pytest
from robot_helpers import synthetic_run

from creature_lab.robots.gait import foot_name, measure_gait
from creature_lab.robots.reallog import (
    Log,
    LogError,
    compare_logs,
    read_log,
    write_csv,
)


def _walking_run(offsets, clearance, duty=0.6, hz=1.5, names=None):
    """A run whose feet step at ``hz``, foot i landing ``offsets[i]`` of a stride later."""
    run = synthetic_run(seconds=10.0)
    t = run.time
    feet = np.zeros((len(t), len(offsets), 5))
    for i, offset in enumerate(offsets):
        phase = (t * hz - offset) % 1.0
        down = phase < duty
        feet[:, i, 0] = np.where(down, 50.0, 0.0)
        swing = np.clip((phase - duty) / (1 - duty), 0, 1)
        feet[:, i, 4] = np.where(down, 0.0, clearance[i] * np.sin(np.pi * swing))
    run.feet = feet
    run.provenance.update(
        {"feet": names or ["left_ankle_link", "right_ankle_link"], "mass_kg": 10, "height_m": 1.0}
    )
    return run


def test_alternating_steps_are_measured():
    gait = measure_gait(_walking_run([0.0, 0.5], [0.06, 0.06]))
    assert gait.pattern == "alternating steps" and gait.notes == []
    left = gait.feet[0]
    assert left.name == "left foot"
    assert left.duty == pytest.approx(0.6, abs=0.03)
    assert left.steps_per_s == pytest.approx(1.5, abs=0.2)
    assert left.clearance_cm == pytest.approx(6.0, abs=0.5)
    assert "Nothing stands out" in gait.summary


def test_shuffling_and_a_limp_are_said():
    gait = measure_gait(_walking_run([0.0, 0.5], [0.012, 0.05]))
    text = " ".join(gait.notes)
    assert "shuffles" in text and "Lopsided" in text
    assert gait.faults == ["shuffles", "lopsided"]


def test_a_trot_is_named():
    names = ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]
    gait = measure_gait(_walking_run([0.0, 0.5, 0.5, 0.0], [0.05] * 4, names=names))
    assert gait.pattern.startswith("a trot")
    assert [f.name for f in gait.feet][0] == foot_name("FL_calf") == "front left foot"


def test_an_old_run_has_no_gait():
    assert "No feet were recorded" in measure_gait(synthetic_run()).summary


def _log(delay_s=0.0, amplitude=0.3, offset=0.0, hz=1.5, with_target=True):
    t = np.arange(0.0, 8.0, 0.02)
    target = np.stack([amplitude * np.sin(2 * np.pi * hz * t)] * 2, axis=1)
    pos = np.stack([offset + amplitude * np.sin(2 * np.pi * hz * (t - delay_s - 0.02))] * 2, axis=1)
    command = np.tile([0.5, 0.0, 0.0], (len(t), 1))
    return Log(
        t, ["left_knee", "right_knee"], pos, target=target if with_target else None, command=command
    )


def test_extra_motor_lag_is_found():
    gap = compare_logs(_log(delay_s=0.04), _log())
    assert gap.joints[0].real_lag_ms - gap.joints[0].sim_lag_ms == pytest.approx(40, abs=8)
    assert "further behind their targets" in gap.summary and "--delay 40" in gap.summary


def test_the_same_motion_has_no_findings():
    gap = compare_logs(_log(), _log())
    assert gap.findings == [] and "moves like the log" in gap.summary


def test_sparse_missing_reading_preserves_joint_offset():
    real, sim = _log(amplitude=0.0, offset=0.2), _log(amplitude=0.0)
    real.pos[100, 0] = np.nan
    gap = compare_logs(real, sim)
    assert gap.joints[0].offset == pytest.approx(0.2)
    assert gap.real_step_hz is None
    assert "encoder offset" in gap.summary


def test_all_missing_joint_readings_are_rejected():
    real, sim = _log(), _log()
    real.pos[:] = np.nan
    with pytest.raises(LogError, match="enough paired angle readings"):
        compare_logs(real, sim)


def test_less_motion_an_offset_and_a_slower_step_are_said():
    gap = compare_logs(_log(amplitude=0.18, offset=0.12, hz=1.0), _log())
    text = gap.summary
    assert "less on the real robot" in text and "from where it does" in text
    assert "slower" in text


def test_a_log_with_nothing_in_common_is_refused():
    other = _log()
    other.joints = ["a", "b"]
    with pytest.raises(LogError, match="no joint of the log"):
        compare_logs(other, _log())


def test_csv_and_npz_round_trip(tmp_path):
    log = _log(delay_s=0.02)
    path = write_csv(log, tmp_path / "log.csv")
    back = read_log(path)
    assert back.joints == log.joints
    np.testing.assert_allclose(back.pos, log.pos[: len(back.pos)], atol=1e-4)
    assert back.target is not None and back.command is not None and back.vel is None
    np.savez(tmp_path / "log.npz", time=log.time, joint_names=log.joints, pos=log.pos)
    assert read_log(tmp_path / "log.npz").target is None
    with pytest.raises(LogError, match="csv, .npz or .mcap"):
        (tmp_path / "x.txt").write_text("a")
        read_log(tmp_path / "x.txt")


def test_a_ros2_bag_in_mcap_form_is_read(tmp_path):
    pytest.importorskip("mcap_ros2")
    from mcap_ros2.writer import Writer

    joint_state = (
        "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\n"
        "float64[] effort\n" + "=" * 80 + "\nMSG: std_msgs/Header\n"
        "builtin_interfaces/Time stamp\nstring frame_id\n" + "=" * 80 + "\n"
        "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
    )
    path = tmp_path / "bag.mcap"
    with path.open("wb") as handle:
        writer = Writer(handle)
        schema = writer.register_msgdef("sensor_msgs/msg/JointState", joint_state)
        for step in range(100):
            at = int(step * 0.02 * 1e9)
            message = {
                "header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""},
                "name": ["left_knee", "right_knee"],
                "position": [0.01 * step, -0.01 * step],
                "velocity": [0.5, -0.5],
                "effort": [1.0, 2.0],
            }
            writer.write_message("/joint_states", schema, message, log_time=at, publish_time=at)
        writer.finish()
    log = read_log(path)
    assert log.joints == ["left_knee", "right_knee"]
    assert log.pos[50, 0] == pytest.approx(0.5, abs=1e-3)
    assert log.effort is not None and log.vel is not None and log.target is None
