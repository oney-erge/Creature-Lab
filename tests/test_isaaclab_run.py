"""Reading an Isaac Lab training run: its settings, its policy, and the joint order it trained in.

The env.yaml here is written for the test in the form Isaac Lab dumps it (python tags, patterns
per joint, actuator groups); the example biped stands in for the robot.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("yaml")
pytest.importorskip("mujoco")

import mujoco  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from creature_lab.robots.isaaclab import (  # noqa: E402
    breadth_first_joints,
    read_run,
    value_for,
)
from creature_lab.robots.pack import PackError  # noqa: E402
from creature_lab.robots.packinit import draft_pack  # noqa: E402

EXAMPLE = Path(__file__).parents[1] / "examples" / "robot-pack"
TORCH = Path(__file__).parent / "data" / "torch"

ENV_YAML = """viewer:
  eye: !!python/tuple
  - 7.5
  - 7.5
  - 7.5
sim:
  dt: 0.005
  gravity: !!python/tuple
  - 0.0
  - 0.0
  - -9.81
decimation: 4
scene:
  robot:
    init_state:
      pos: !!python/tuple
      - 0.0
      - 0.0
      - 0.6
      joint_pos:
        .*_hip_roll: 0.0
        .*_hip_pitch: -0.2
        .*_knee: 0.4
      joint_vel:
        .*: 0.0
    actuators:
      legs:
        class_type: omni.isaac.lab.actuators.actuator_pd:DCMotor
        joint_names_expr:
        - .*_hip_.*
        - .*_knee
        effort_limit: 18.0
        stiffness:
          .*_hip_.*: 30.0
          .*_knee: 40.0
        damping: 1.0
observations:
  policy:
    concatenate_terms: true
    enable_corruption: true
    base_lin_vel:
      func: omni.isaac.lab.envs.mdp.observations:base_lin_vel
      noise:
        func: omni.isaac.lab.utils.noise.noise_model:uniform_noise
        n_min: -0.1
        n_max: 0.1
      clip: null
      scale: null
    base_ang_vel:
      func: omni.isaac.lab.envs.mdp.observations:base_ang_vel
      clip: null
      scale: 0.25
    projected_gravity:
      func: omni.isaac.lab.envs.mdp.observations:projected_gravity
      scale: null
    velocity_commands:
      func: omni.isaac.lab.envs.mdp.observations:generated_commands
      params:
        command_name: base_velocity
      scale: null
    joint_pos:
      func: omni.isaac.lab.envs.mdp.observations:joint_pos_rel
      scale: null
    joint_vel:
      func: omni.isaac.lab.envs.mdp.observations:joint_vel_rel
      scale: 0.05
    actions:
      func: omni.isaac.lab.envs.mdp.observations:last_action
      scale: null
    height_scan: null
actions:
  joint_pos:
    class_type: omni.isaac.lab.envs.mdp.actions.joint_actions:JointPositionAction
    joint_names:
    - .*
    scale: 0.5
    use_default_offset: true
commands:
  base_velocity:
    ranges:
      lin_vel_x: !!python/tuple
      - -1.0
      - 1.0
      heading: !!python/object/apply:builtins.slice
      - 0
      - 1
      - null
"""


def _run(tmp_path: Path, env: str = ENV_YAML, agent: str = "policy:\n  activation: elu\n") -> Path:
    run = tmp_path / "logs" / "rsl_rl" / "biped" / "2026-12-07_10-00-00"
    (run / "params").mkdir(parents=True)
    (run / "params" / "env.yaml").write_text(env, encoding="utf-8")
    (run / "params" / "agent.yaml").write_text(agent, encoding="utf-8")
    (run / "exported").mkdir()
    shutil.copy(EXAMPLE / "policy.onnx", run / "exported" / "policy.onnx")
    shutil.copy(TORCH / "mlp_jit.pt", run / "model_300.pt")
    return run


def test_a_run_is_read_as_a_pack_needs_it(tmp_path):
    run = read_run(_run(tmp_path) / "params")  # any folder of the run will do

    assert run.policy.name == "policy.onnx"  # the export wins over a checkpoint
    assert run.physics_dt == 0.005 and run.control_dt == pytest.approx(0.02)
    assert run.observation == [
        ("base_lin_vel", None, {}),
        ("base_ang_vel", 0.25, {}),
        ("projected_gravity", None, {}),
        ("command", None, {}),
        ("joint_pos", None, {}),
        ("joint_vel", 0.05, {}),
        ("last_action", None, {}),
    ]
    assert run.unsupported == []
    assert value_for("left_knee", run.default_pos) == 0.4
    assert value_for("left_knee", run.stiffness) == 40.0
    assert value_for("right_hip_roll", run.stiffness) == 30.0
    assert value_for("right_hip_roll", run.effort_limit) == 18.0
    assert run.action_scale == 0.5 and run.command == 0.5 and run.activation == "elu"
    assert any("DCMotor" in note for note in run.notes)


def test_what_a_pack_cannot_run_is_named(tmp_path):
    env = ENV_YAML.replace(
        "    actions:\n      func: omni.isaac.lab.envs.mdp.observations:last_action",
        "    base_rpy:\n      func: my_lab.mdp.observations:base_rpy\n"
        "    actions:\n      func: omni.isaac.lab.envs.mdp.observations:last_action",
    )
    run = read_run(_run(tmp_path, env, "policy:\n  history_length: 9\n"))
    assert any("base_rpy" in line for line in run.unsupported)
    assert any("9 past observations" in line for line in run.unsupported)


def test_isaac_lab_orders_joints_breadth_first():
    model = mujoco.MjModel.from_xml_path(str(EXAMPLE / "stick_biped.xml"))
    assert breadth_first_joints(model) == [
        "left_hip_roll",
        "left_hip_pitch",
        "right_hip_roll",
        "right_hip_pitch",
        "left_knee",
        "right_knee",
    ]


def test_the_draft_carries_the_run(tmp_path):
    run = read_run(_run(tmp_path))
    text = draft_pack(EXAMPLE / "stick_biped.xml", [], key="biped", title="Biped", isaaclab=run)

    assert 'actuator = "pd"' in text and "physics_dt = 0.005" in text
    assert "action_scale = 0.5" in text and "spawn_height_m = " in text
    assert "left_knee = { default = 0.4, kp = 40, kd = 1, torque_limit = 18 }" in text
    joints = [line.split(" = ")[0] for line in text.splitlines() if "{ default" in line]
    assert joints[:3] == ["left_hip_roll", "left_hip_pitch", "right_hip_roll"]
    assert 'term = "command"' in text and "scale = 0.05" in text


def test_a_run_a_pack_cannot_run_stops_the_draft(tmp_path):
    env = ENV_YAML.replace(
        "lab.envs.mdp.observations:joint_vel_rel", "my_lab.mdp:joint_vel_filtered"
    )
    with pytest.raises(PackError, match="joint_vel"):
        draft_pack(EXAMPLE / "stick_biped.xml", [], isaaclab=read_run(_run(tmp_path, env)))


def test_init_isaaclab_writes_a_pack_that_validates(tmp_path, monkeypatch):
    from creature_lab.cli import app

    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    folder = tmp_path / "biped"
    folder.mkdir()
    shutil.copy(EXAMPLE / "stick_biped.xml", folder / "stick_biped.xml")
    run = _run(tmp_path)

    result = CliRunner().invoke(app, ["robots", "init", str(folder), "--isaaclab", str(run)])

    assert result.exit_code == 0, result.stdout
    assert (folder / f"{run.name}.onnx").is_file()
    toml = (folder / "robot.toml").read_text(encoding="utf-8")
    assert 'file = "2026-12-07_10-00-00.onnx"' in toml
    assert "Trained with Isaac Lab" in toml


def test_a_checkpoint_in_a_run_takes_its_activation_from_agent_yaml(tmp_path):
    from creature_lab.robots.policies import load_policy

    run = _run(tmp_path, agent="policy:\n  activation: elu\n")
    policy = load_policy(run / "model_300.pt")
    assert "params/agent.yaml" not in policy.source  # a TorchScript export says its own
    checkpoint = run / "model_1500.pt"
    shutil.copy(TORCH / "rsl_rl_model_1500.pt", checkpoint)
    read = load_policy(checkpoint)
    assert read.source.endswith("elu from params/agent.yaml") and read.assumed == []


def test_a_height_scan_and_a_history_are_read(tmp_path):
    env = ENV_YAML.replace(
        "    height_scan: null\n",
        """    height_map:
      func: omni.isaac.lab.envs.mdp.observations:height_scan
      params:
        sensor_cfg:
          name: height_scanner
      clip: !!python/tuple
      - -1.0
      - 1.0
      scale: null
    history_length: 3
""",
    ).replace(
        "scene:\n",
        """scene:
  height_scanner:
    prim_path: /World/envs/env_.*/Robot/trunk
    pattern_cfg:
      func: omni.isaac.lab.sensors.ray_caster.patterns.patterns:grid_pattern
      resolution: 0.1
      size:
      - 1.6
      - 1.0
      ordering: xy
""",
    )
    run = read_run(_run(tmp_path, env))
    assert run.unsupported == []
    term, scale, extra = run.observation[-1]
    assert term == "height_scan" and extra["offset"] == 0.5 and extra["clip"] == [-1.0, 1.0]
    assert extra["grid_m"] == [1.6, 1.0] and extra["history"] == 3 and extra["body"] == "trunk"
    assert all(item[2].get("history") == 3 for item in run.observation)
    text = draft_pack(EXAMPLE / "stick_biped.xml", [], isaaclab=run)
    assert 'term = "height_scan"' in text and "offset = 0.5" in text and "history = 3" in text
    assert 'body = "trunk"' in text and "clip = [-1, 1]" in text


def test_the_app_adds_a_robot_from_its_model_and_its_training_run(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("onnxruntime")
    from fastapi.testclient import TestClient

    from creature_lab.web.server import create_app

    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    app = create_app(tmp_path / "checkups", static_dir=tmp_path / "no-ui")
    client = TestClient(app, base_url="http://localhost:8080", headers={"X-Creature-Lab": "1"})
    # The example's policy reads 27 numbers: no trunk velocity.
    env = ENV_YAML.replace(
        """    base_lin_vel:
      func: omni.isaac.lab.envs.mdp.observations:base_lin_vel
      noise:
        func: omni.isaac.lab.utils.noise.noise_model:uniform_noise
        n_min: -0.1
        n_max: 0.1
      clip: null
      scale: null
""",
        "",
    )
    run = _run(tmp_path, env)
    body = {"path": str(EXAMPLE / "stick_biped.xml"), "run": str(run)}

    checked = client.post("/api/robots/validate", json=body).json()
    assert checked["ok"], checked
    assert {"name": "trained with", "value": "Isaac Lab"} in checked["facts"]

    added = client.post("/api/robots/add", json=body).json()
    assert added["added"] and added["key"]
    keys = [robot["key"] for robot in client.get("/api/robots").json()["robots"]]
    assert added["key"] in keys

    nothing = client.post("/api/robots/validate", json={"path": "", "run": str(run)}).json()
    assert not nothing["ok"] and "URDF or MuJoCo model" in nothing["errors"][0]
