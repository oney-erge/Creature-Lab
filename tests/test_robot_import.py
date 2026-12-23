"""Importing a robot from its URDF or MuJoCo model, with no trained policy: it holds its pose."""

from __future__ import annotations

import math
import tomllib

import pytest

pytest.importorskip("mujoco")

from import_helpers import (  # noqa: E402
    LINK1_KG,
    LINK1_M,
    LINK2_KG,
    LINK2_M,
    SHOULDER_LIMIT,
    G,
    arm_urdf,
    biped_mjcf,
    quadruped_urdf,
)
from typer.testing import CliRunner  # noqa: E402

from creature_lab.robots.importer import (  # noqa: E402
    ImportFailed,
    import_robot,
    planned_key,
)
from creature_lab.robots.pack import PackError, parse_pack  # noqa: E402
from creature_lab.robots.packcheck import validate_pack  # noqa: E402


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))


def _pack(folder) -> dict:
    return tomllib.loads((folder / "robot.toml").read_text(encoding="utf-8"))


# ---- a robot on legs, from a URDF -----------------------------------------------------------


def test_a_urdf_quadruped_stands_on_its_feet_with_the_files_limits(tmp_path):
    result = import_robot(quadruped_urdf(tmp_path / "src"), tmp_path / "dog")
    assert result.base == "free" and "4 limbs" in result.base_reason
    assert result.key == "test_dog" and result.trunk == "base" and result.tip is None
    limits = {joint.name: joint.torque_limit for joint in result.joints}
    assert limits["fl_hip"] == 12 and limits["rr_knee"] == 20
    assert all(joint.limit_source == "the model" for joint in result.joints)
    assert any("default pose" in line for line in result.assumed)  # no keyframe in a URDF
    pack = _pack(result.folder)
    assert pack["base"] == "free" and pack["policies"][0]["builtin"] == "hold"
    assert pack["imported"]["source"] == "dog.urdf" and len(pack["imported"]["source_sha256"]) == 64
    assert math.isclose(pack["mass_kg"], 6.0, rel_tol=1e-3)

    report = validate_pack(result.folder)
    assert report.ok, report.errors
    assert report.warnings == []
    assert "stayed up" in report.facts["trial stand (hold)"]


def test_a_robot_that_only_holds_still_is_shoved_weakened_and_loaded(tmp_path):
    from creature_lab.robots.checkup import planned_steps, run_checkup
    from creature_lab.robots.pack import register_pack

    result = import_robot(quadruped_urdf(tmp_path / "src"), tmp_path / "dog", register=False)
    register_pack(result.folder)
    checkup = run_checkup(result.key, "hold", tmp_path / "checkup")
    assert checkup.baseline.verdict == "Stood still on its feet."
    assert checkup.shoves and checkup.never_falls_up_to_n is not None
    keys = {item.key for item in checkup.conditions}
    assert any(k.startswith("damage_weak") for k in keys)
    assert any(k.startswith("payload") for k in keys)
    # Terrain, late commands and slippery floors need a walk to mean anything.
    assert not any(k.startswith(("terrain", "damage_delay", "grip")) for k in keys)
    assert all(item.passed for item in checkup.conditions if item.key.startswith("payload"))
    rows = [*checkup.shoves, *checkup.direction_shoves, *checkup.conditions]
    assert planned_steps(result.key) == 1 + len(rows)

    # In the app: no "walk faster" for a robot that does not walk, and "Stayed up" is the story.
    pytest.importorskip("fastapi")
    from creature_lab.web.library import _outcome_text
    from creature_lab.web.whatif import options

    scenario = {
        "push_n": 50.0,
        "push_side": "left",
        "grip": 1.0,
        "command": 0.5,
        "payload_kg": 0.0,
        "battery_v": 7.4,
        "policy": "hold",
    }
    keys = {option.key for option in options(scenario, result.key)}
    assert "slower" not in keys and "faster" not in keys and "harder" in keys
    assert _outcome_text(checkup.baseline, walks=False) == "Stayed up"


# ---- an arm, from a URDF in a ROS package ---------------------------------------------------


def test_a_urdf_arm_bolted_to_world_is_fixed_and_says_what_it_assumed(tmp_path):
    result = import_robot(arm_urdf(tmp_path / "ws" / "src"), tmp_path / "arm")
    assert result.base == "fixed" and "bolts it to the world" in result.base_reason
    assert result.trunk == "base_link" and result.tip == "fore"
    limits = {joint.name: joint for joint in result.joints}
    assert limits["shoulder"].torque_limit == SHOULDER_LIMIT
    elbow = limits["elbow"]
    gravity = G * LINK2_KG * LINK2_M / 2
    assert elbow.limit_source.startswith("assumed")
    assert math.isclose(elbow.torque_limit, 2.5 * gravity, rel_tol=1e-3)
    assert any(line.startswith("torque limit of elbow") for line in result.assumed)
    assert (result.folder / "assets" / "hand.stl").is_file()  # found through package://
    pack = _pack(result.folder)
    assert pack["base"] == "fixed" and pack["tip"] == "fore" and "spawn_height_m" not in pack
    report = validate_pack(result.folder)
    assert report.ok, report.errors
    assert "holding its pose" in report.facts["trial hold (hold)"]


def test_motor_sizing_of_an_arm_matches_the_statics_worked_out_by_hand(tmp_path):
    from creature_lab.robots.pack import register_pack
    from creature_lab.robots.torques import motor_sizing

    result = import_robot(arm_urdf(tmp_path / "ws" / "src"), tmp_path / "arm", register=False)
    register_pack(result.folder)
    report = motor_sizing(result.key, load_kg=1.0, samples=50)
    rows = {row.joint: row for row in report.rows}
    shoulder = G * (LINK1_KG * LINK1_M / 2 + LINK2_KG * (LINK1_M + LINK2_M / 2))
    elbow = G * LINK2_KG * LINK2_M / 2
    assert math.isclose(rows["shoulder"].holding, shoulder, rel_tol=1e-3)
    assert math.isclose(rows["elbow"].holding, elbow, rel_tol=1e-3)
    # A kilogram at the forearm's centre of mass: lever 0.7 m about the shoulder, 0.2 m the elbow.
    assert math.isclose(rows["shoulder"].loaded, shoulder + G * 0.7, rel_tol=1e-3)
    per_kg = G * (LINK1_M + LINK2_M / 2)
    assert math.isclose(
        rows["shoulder"].max_load_kg, (SHOULDER_LIMIT - shoulder) / per_kg, rel_tol=1e-3
    )
    # The elbow's assumed limit (2.5x its holding torque) leaves room for 1.5 kg: it runs out first.
    assert math.isclose(report.max_load_kg, 1.5, rel_tol=1e-3)
    assert report.bottleneck.joint == "elbow"
    assert all(row.worst >= row.holding - 1e-9 for row in report.rows)
    assert "holds up to 1.5 kg at its fore" in report.summary()


def test_the_holding_check_finds_the_load_an_arm_can_hold(tmp_path):
    from creature_lab.robots.holdcheck import read_holdcheck, run_holdcheck
    from creature_lab.robots.pack import register_pack

    result = import_robot(arm_urdf(tmp_path / "ws" / "src"), tmp_path / "arm", register=False)
    register_pack(result.folder)
    check = run_holdcheck(result.key, tmp_path / "hold")
    assert check.baseline.held and check.baseline.sag_cm == 0
    loads = [row.load_kg for row in check.loads]
    assert loads == sorted(loads) and loads[-1] == pytest.approx(8.0, rel=0.05)  # its own mass
    # Loads of 0.8, 2, 4 and 8 kg: the elbow runs out at 1.5 kg, so 0.8 kg holds and 2 kg does not.
    assert check.holds_up_to_kg == pytest.approx(0.8, rel=0.05)
    assert not check.loads[1].held and check.loads[1].load_kg == pytest.approx(2.0, rel=0.05)
    failed = next(row for row in check.loads if not row.held)
    assert failed.hardest_joint == "elbow" and failed.at_limit_s > 0
    assert "runs out of torque" in check.summary()
    assert len(check.weak_motor) == 2 and check.sizing["robot"] == result.key
    assert read_holdcheck(tmp_path / "hold").holds_up_to_kg == check.holds_up_to_kg
    with pytest.raises(ValueError, match="holding check"):
        from creature_lab.robots.checkup import run_checkup

        run_checkup(result.key, "hold", tmp_path / "no")


# ---- a MuJoCo model with its own motors -----------------------------------------------------


def test_a_mujoco_model_keeps_its_limits_and_keyframe_and_loses_its_floor(tmp_path):
    result = import_robot(biped_mjcf(tmp_path / "src"), tmp_path / "biped")
    assert result.key == "mini_biped" and result.title == "Mini biped"
    assert result.base == "free" and result.trunk == "torso"
    joints = {joint.name: joint for joint in result.joints}
    assert joints["left_hip"].torque_limit == 15 and joints["left_ankle"].torque_limit == 10
    assert joints["left_hip"].default == pytest.approx(0.1)
    assert not result.assumed[1:]  # only the servo gains are assumed
    assert any("floor" in note for note in result.notes)
    assert any("became position servos" in note for note in result.notes)
    report = validate_pack(result.folder)
    assert report.ok, report.errors  # no ground plane left, no loose motors


# ---- mistakes, said plainly -----------------------------------------------------------------


def test_mistakes_are_said_plainly(tmp_path):
    with pytest.raises(ImportFailed, match="no file or folder"):
        import_robot(tmp_path / "nothing.urdf", tmp_path / "out")
    text = tmp_path / "notes.txt"
    text.write_text("hello", encoding="utf-8")
    with pytest.raises(ImportFailed, match="URDF"):
        import_robot(text, tmp_path / "out")
    both = tmp_path / "two"
    quadruped_urdf(both)
    arm = arm_urdf(tmp_path / "pkg")
    (both / "arm.urdf").write_bytes(arm.read_bytes())
    with pytest.raises(ImportFailed, match="several models"):
        import_robot(both, tmp_path / "out")
    xacro = tmp_path / "robot.urdf.xacro"
    xacro.write_text('<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="x"/>', "utf-8")
    try:
        import xacro as _  # noqa: F401
    except ImportError:
        with pytest.raises(ImportFailed, match="xacro"):
            import_robot(xacro, tmp_path / "out")


def test_an_import_does_not_write_over_other_files_unless_it_is_an_earlier_import(tmp_path):
    source = quadruped_urdf(tmp_path / "src")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "mine.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ImportFailed, match="already holds files"):
        import_robot(source, busy, replace=True)
    assert (busy / "mine.txt").read_text(encoding="utf-8") == "keep me"
    first = import_robot(source, tmp_path / "dog", register=False)
    with pytest.raises(ImportFailed, match="--replace"):
        import_robot(source, tmp_path / "dog", register=False)
    again = import_robot(source, tmp_path / "dog", register=False, replace=True)
    assert again.folder == first.folder and planned_key(source) == first.key


def test_a_pack_policy_is_a_file_or_built_in_and_a_fixed_robot_names_its_tip():
    base = """schema_id = "creature-lab.robot-pack/1"
key = "x_robot"
title = "X"
maker = "M"
summary = "S"
height_cm = 50
mass_kg = 5.0
model = "model.xml"
trunk = "base"
physics_dt = 0.005
actuator = "position"
action_scale = 0.25
gait_period_s = 1.0
{extra}
[license]
notice = "n"
credit = "c"

[joints]
j = {{ default = 0.0, torque_limit = 1.0 }}

[[policies]]
key = "pp"
title = "P"
{policy}
"""
    assert parse_pack(base.format(extra="", policy='builtin = "hold"')).policies[0].builtin
    with pytest.raises(PackError, match="file, or builtin"):
        parse_pack(base.format(extra="", policy='builtin = "hold"\nfile = "p.onnx"'))
    with pytest.raises(PackError, match="observation"):
        parse_pack(base.format(extra="", policy='file = "p.onnx"'))
    with pytest.raises(PackError, match="tip"):
        parse_pack(base.format(extra='base = "fixed"', policy='builtin = "hold"'))
    fixed = parse_pack(base.format(extra='base = "fixed"\ntip = "hand"', policy='builtin = "hold"'))
    assert fixed.base == "fixed" and fixed.tip == "hand"


# ---- the command line, the assistant and the app --------------------------------------------


def test_the_import_command_says_what_it_did_and_adds_the_robot(tmp_path):
    from creature_lab.robots.catalog import all_robots
    from creature_lab.robots.cli import robots_app

    runner = CliRunner()
    source = arm_urdf(tmp_path / "ws" / "src")
    result = runner.invoke(robots_app, ["import", str(source), "--out", str(tmp_path / "arm")])
    assert result.exit_code == 0, result.stdout
    out = " ".join(result.stdout.split())
    assert "Imported Test arm" in out and "bolted down" in out
    assert "Assumed: torque limit of elbow" in out and "robots torques test-arm" in out
    assert "test_arm" in all_robots()
    sizing = runner.invoke(robots_app, ["torques", "test-arm", "--load", "1", "--samples", "20"])
    assert sizing.exit_code == 0, sizing.stdout
    assert "elbow runs out of torque first" in " ".join(sizing.stdout.split())


def test_the_assistant_imports_a_robot_and_sizes_its_motors(tmp_path):
    from creature_lab.mcp_server import TOOL_NAMES, Tools

    assert {"import_robot", "robot_torques"} <= set(TOOL_NAMES)
    tools = Tools(runs_dir=tmp_path / "runs")
    answer = tools.import_robot(str(arm_urdf(tmp_path / "ws" / "src")))
    assert answer["imported"] and answer["added"] and answer["base"] == "fixed"
    assert any(line.startswith("torque limit of elbow") for line in answer["assumed"])
    listed = {r["key"]: r for r in tools.list_robots()["robots"]}
    assert listed["test_arm"]["base"] == "bolted down (an arm)"
    sizing = tools.robot_torques("test_arm", load_kg=1.0)
    assert sizing["max_load_kg"] == pytest.approx(1.5, rel=1e-3)
    assert tools.import_robot(str(tmp_path / "missing.urdf"))["imported"] is False


def test_the_app_imports_a_model_file_and_lists_an_arm_as_bolted_down(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from creature_lab.web.server import create_app

    client = TestClient(
        create_app(tmp_path / "checkups", static_dir=tmp_path / "no-ui"),
        base_url="http://localhost:8080",
        headers={"X-Creature-Lab": "1"},
    )
    dog = quadruped_urdf(tmp_path / "src")
    checked = client.post("/api/robots/validate", json={"path": str(dog)}).json()
    assert checked["ok"] and checked["key"] == "test_dog"
    facts = {fact["name"]: fact["value"] for fact in checked["facts"]}
    assert facts["imported from"] == "dog.urdf" and facts["stands"].startswith("on the floor")
    added = client.post("/api/robots/add", json={"path": str(dog)}).json()
    assert added["added"], added
    keys = [r["key"] for r in client.get("/api/robots").json()["robots"]]
    assert "test_dog" in keys
    again = client.post("/api/robots/add", json={"path": str(dog)}).json()
    assert again["added"]  # adding the same file again replaces the earlier import

    arm = client.post("/api/robots/add", json={"path": str(arm_urdf(tmp_path / "ws"))}).json()
    assert arm["added"] and "This is an arm" in arm["warnings"][0]
    listed = {r["key"]: r for r in client.get("/api/robots").json()["robots"]}
    assert listed["test_arm"]["base"] == "fixed" and listed["test_dog"]["base"] == "free"


def test_a_model_named_like_a_robot_already_added_gets_a_free_key(tmp_path):
    from pathlib import Path

    from creature_lab.robots.pack import register_pack

    example = Path(__file__).resolve().parent.parent / "examples" / "robot-pack"
    register_pack(example)  # stick_biped is now in the list
    model = tmp_path / "walker.xml"
    model.write_text((example / "stick_biped.xml").read_text(encoding="utf-8"), encoding="utf-8")

    assert planned_key(model) != "stick_biped"


_INERTIA = '<inertia ixx="0.001" iyy="0.001" izz="0.0001" ixy="0" ixz="0" iyz="0"/>'
_LEG = '<geometry><cylinder radius="0.02" length="0.2"/></geometry>'
_LEGS = f"""<?xml version="1.0"?>
<robot name="two_legs">
  <link name="base">
    <inertial><mass value="3"/>{_INERTIA}</inertial>
    <collision><geometry><box size="0.3 0.2 0.06"/></geometry></collision>
  </link>
  <joint name="left" type="revolute"><parent link="base"/><child link="left_leg"/>
    <origin xyz="0 0.08 -0.03"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="9" velocity="8"/>
  </joint>
  <link name="left_leg">
    <inertial><origin xyz="0 0 -0.1"/><mass value="0.3"/>{_INERTIA}</inertial>
    <collision><origin xyz="0 0 -0.1"/>{_LEG}</collision>
  </link>
  <joint name="right" type="revolute"><parent link="base"/><child link="right_leg"/>
    <origin xyz="0 -0.08 -0.03"/><axis xyz="0 1 0"/>
  </joint>
  <link name="right_leg"><collision><origin xyz="0 0 -0.1"/>{_LEG}</collision></link>
</robot>
"""


def test_a_joint_without_a_limit_and_a_link_without_mass_are_said_not_fatal(tmp_path):
    """Two slips common in exported URDFs: a joint with no <limit> and a link with no
    <inertial>. The first is assumed like the other joints; the second is named."""
    source = tmp_path / "two_legs.urdf"
    source.write_text(_LEGS, encoding="utf-8")

    result = import_robot(source, tmp_path / "out", register=False)

    right = next(j for j in result.joints if j.name == "right")
    assert right.torque_limit == 9 and "like its other joints" in right.limit_source
    assert any("no <inertial>" in note and "right_leg" in note for note in result.notes)


def test_in_a_gear_pair_the_joint_with_the_motor_is_driven_and_the_follower_is_left():
    mujoco = pytest.importorskip("mujoco")
    from creature_lab.robots.importer import _driven_joints

    model = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody><body name="base">
             <joint name="drive" type="hinge" axis="0 0 1"/>
             <geom type="box" size=".05 .05 .05" mass="1"/>
             <body name="link" pos=".2 0 0"><joint name="driven" type="hinge" axis="0 0 1"/>
               <geom type="box" size=".05 .05 .05" mass="1"/></body>
           </body></worldbody>
           <equality><joint joint1="driven" joint2="drive" polycoef="0 -1 0 0 0"/></equality>
           <actuator><motor name="drive" joint="drive"/></actuator></mujoco>"""
    )
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in _driven_joints(model)]
    assert names == ["drive"]
