"""Live play: a robot simulated as you watch, pushed, posed, loaded and re-grounded."""

from __future__ import annotations

import time
import tomllib

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from import_helpers import arm_urdf, quadruped_urdf  # noqa: E402

from creature_lab.robots.importer import import_robot  # noqa: E402
from creature_lab.web import live as live_module  # noqa: E402
from creature_lab.web.live import LiveError, LiveRunner  # noqa: E402
from creature_lab.web.server import create_app  # noqa: E402

HEADERS = {"X-Creature-Lab": "1"}


@pytest.fixture
def robots(tmp_path, monkeypatch):
    """The in-code quadruped and arm, imported into a cache of their own."""
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    from creature_lab.web.scene import load_scene

    load_scene.cache_clear()
    dog = import_robot(quadruped_urdf(tmp_path / "src"))
    arm = import_robot(arm_urdf(tmp_path / "ws" / "src"))
    yield dog, arm
    load_scene.cache_clear()


def _wait(seconds: float) -> None:
    time.sleep(seconds)


def test_a_live_robot_runs_in_real_time_and_streams_the_replays_frame(robots):
    dog, _ = robots
    runner = LiveRunner()
    session = runner.start(dog.key)
    try:
        info = session.describe()
        assert info["base"] == "free" and info["policy"] == "hold" and not info["walks"]
        assert len(info["joints"]) == 8 and info["canSavePose"]
        assert info["maxPushN"] == pytest.approx(3 * dog.mass_kg * 9.81, rel=0.01)
        _wait(0.6)
        frame = session.frame()
        assert 0.3 < frame["t"] < 2.0  # about real time
        assert len(frame["poses"]) % 7 == 0 and len(frame["loads"]) == 8
        assert not frame["fallen"] and frame["manual"] and frame["running"]
    finally:
        runner.stop()


def test_pushing_posing_and_the_world_change_the_live_robot(robots):
    dog, _ = robots
    runner = LiveRunner()
    session = runner.start(dog.key)
    try:
        session.set_targets({"fl_knee": -9.0})  # past its range: clamped to -2.5
        assert session.targets()["fl_knee"] == pytest.approx(-2.5)
        _wait(0.2)
        moved = session._targets[session._body.joint_names.index("fl_knee")]
        assert -2.5 < moved < 0  # it follows the slider at a servo's speed, not in one jump
        session.push([0.0, 1e9, 0.0])  # far past the strongest push: scaled down to it
        assert session._push is not None
        assert abs(session._push.force[1]) == pytest.approx(3 * dog.mass_kg * 9.81, rel=1e-6)
        session.set_world(load_kg=2.0, gravity=0.165, grip=0.5)
        model = session._body.model
        assert model.opt.gravity[2] == pytest.approx(-9.81 * 0.165, rel=1e-3)
        _wait(0.3)
        session.reset()
        assert session.frame()["t"] < 0.2
        assert session.targets()["fl_knee"] == pytest.approx(0.0)
        with pytest.raises(LiveError, match="no driven joint"):
            session.set_targets({"tail": 1.0})
        with pytest.raises(LiveError, match="three numbers"):
            session.push([1.0, 2.0])
        with pytest.raises(LiveError, match="gravity"):
            session.set_world(gravity=9.0)
    finally:
        runner.stop()


def test_only_one_robot_is_live_and_an_unwatched_one_stops(robots, monkeypatch):
    dog, arm = robots
    runner = LiveRunner()
    first = runner.start(dog.key)
    second = runner.start(arm.key)
    try:
        assert not first._running and second._running
        with pytest.raises(KeyError):
            runner.get(first.id)
        assert second.describe()["base"] == "fixed"
        monkeypatch.setattr(live_module, "IDLE_S", 0.05)
        second._last_seen = time.monotonic() - 1.0
        _wait(0.3)
        assert not second._running
    finally:
        runner.stop()


def test_saving_a_pose_writes_the_defaults_of_an_imported_robot(robots):
    dog, _ = robots
    path = live_module.save_pose(dog.key, {"fl_hip": 0.25, "fl_knee": -0.5})
    pack = tomllib.loads(path.read_text(encoding="utf-8"))
    assert pack["joints"]["fl_hip"]["default"] == 0.25
    assert pack["joints"]["fl_knee"]["default"] == -0.5
    assert pack["joints"]["fl_hip"]["torque_limit"] == 12  # the rest of the line is kept
    with pytest.raises(LiveError, match="no line for joint"):
        live_module.save_pose(dog.key, {"nope": 1.0})


def test_the_app_plays_a_robot_live(robots, tmp_path):
    dog, arm = robots
    client = TestClient(
        create_app(tmp_path / "checkups", static_dir=tmp_path / "no-ui"),
        base_url="http://localhost:8080",
        headers=HEADERS,
    )
    started = client.post("/api/live/start", json={"robot": dog.key})
    assert started.status_code == 200, started.text
    sid = started.json()["id"]
    try:
        assert client.get(f"/api/live/{sid}/frame").json()["running"]
        command = {"targets": {"fl_hip": 0.3}, "push": [0, 20, 0], "loadKg": 1.0, "paused": True}
        assert client.post(f"/api/live/{sid}/command", json=command).status_code == 200
        assert client.get(f"/api/live/{sid}/frame").json()["paused"]
        bad = client.post(f"/api/live/{sid}/command", json={"gravity": 50})
        assert bad.status_code == 422 and "gravity" in bad.json()["detail"]
        saved = client.post(f"/api/live/{sid}/save-pose")
        assert saved.status_code == 200 and saved.json()["saved"] == "robot.toml"
        unguarded = TestClient(client.app, base_url="http://localhost:8080")
        assert unguarded.post(f"/api/live/{sid}/command", json={"reset": True}).status_code == 403
    finally:
        client.post(f"/api/live/{sid}/stop")
    assert client.get(f"/api/live/{sid}/frame").status_code == 404
    unknown = client.post("/api/live/start", json={"robot": dog.key, "policy": "dance"})
    assert unknown.status_code == 422

    sizing = client.get(f"/api/robots/{arm.key}/torques", params={"load_kg": 1.0}).json()
    assert sizing["base"] == "fixed" and sizing["max_load_kg"] == pytest.approx(1.5, rel=1e-3)
    assert client.get(f"/api/robots/{arm.key}/torques", params={"load_kg": -1}).status_code == 422
