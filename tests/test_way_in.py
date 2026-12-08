"""Bringing a policy trained elsewhere: checkpoints on the built-in G1, unitree_rl_gym deploy
configs, the robot file a scene includes, and rsl_rl checkpoints in a run folder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from creature_lab.robots.catalog import robot_info  # noqa: E402
from creature_lab.robots.checkpoints import CheckpointError, add_checkpoint  # noqa: E402
from creature_lab.robots.pack import register_pack  # noqa: E402
from creature_lab.robots.packinit import (  # noqa: E402
    _flat_yaml,
    draft_pack,
    read_deploy_config,
    robot_model,
)
from creature_lab.robots.watch import find_checkpoints  # noqa: E402

TORCH = Path(__file__).parent / "data" / "torch"
EXAMPLE = Path(__file__).parents[1] / "examples" / "robot-pack"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _g1_sized_npz(path: Path) -> Path:
    """An LSTM policy with the G1's 47 inputs and 12 outputs (random weights)."""
    rng = np.random.default_rng(0)
    hidden = 4
    np.savez(
        path,
        lstm_weight_ih_l0=rng.normal(size=(4 * hidden, 47)),
        lstm_weight_hh_l0=rng.normal(size=(4 * hidden, hidden)),
        lstm_bias_ih_l0=np.zeros(4 * hidden),
        lstm_bias_hh_l0=np.zeros(4 * hidden),
        fc1_weight=rng.normal(size=(6, hidden)),
        fc1_bias=np.zeros(6),
        fc2_weight=rng.normal(size=(12, 6)),
        fc2_bias=np.zeros(12),
    )
    return path


def test_the_builtin_g1_takes_a_checkpoint_of_its_own_shape(cache, tmp_path):
    """unitree_rl_gym's G1 is built in: a policy trained for it goes straight in."""
    entry = add_checkpoint("unitree_g1", _g1_sized_npz(tmp_path / "mine.npz"), key="mine")

    assert entry["key"] == "mine"
    assert [p.key for p in robot_info("unitree_g1").policies] == ["motion", "mine"]


def test_a_checkpoint_of_another_shape_is_refused_with_the_sizes(cache):
    with pytest.raises(CheckpointError, match="reads 5 numbers and outputs 3.*47 and outputs 12"):
        add_checkpoint("unitree_g1", TORCH / "mlp_jit.pt")


def test_a_pytorch_checkpoint_says_what_it_is_and_an_onnx_without_memory_is_flagged(
    cache, tmp_path
):
    pack = tmp_path / "pack"
    shutil.copytree(EXAMPLE, pack)
    register_pack(pack)

    added = add_checkpoint("stick_biped", TORCH / "rsl_rl_model_1500.pt", key="trained")
    frozen = add_checkpoint("stick_biped", TORCH / "lstm_frozen.onnx", key="frozen")

    assert added["source"] == "rsl_rl checkpoint (iteration 1500)"
    assert any("ELU" in note for note in added["notes"])
    assert any("restarts at zero" in note for note in frozen["notes"])


def test_a_policy_file_of_no_kind_is_refused(cache, tmp_path):
    other = tmp_path / "policy.h5"
    other.write_bytes(b"x")
    with pytest.raises(CheckpointError, match=r"\.onnx, \.pt"):
        add_checkpoint("unitree_g1", other)


def test_the_flat_yaml_of_a_deploy_config():
    text = """
# Total simulation time
policy_path: "{LEGGED_GYM_ROOT_DIR}/deploy/pre_train/g1/motion.pt"
simulation_dt: 0.002  # seconds
kps: [100, 100,
      150]
cmd_init: [0.5, 0, 0]
name: walker
"""
    data = _flat_yaml(text)
    assert data["kps"] == [100, 100, 150]
    assert data["simulation_dt"] == 0.002
    assert data["policy_path"].startswith("{LEGGED_GYM_ROOT_DIR}")
    assert data["name"] == "walker"


def _unitree_layout(tmp_path: Path) -> Path:
    """A unitree_rl_gym-shaped folder around the sample biped: its model under resources, a
    scene that includes it, its policy under deploy/pre_train, and a deploy config."""
    root = tmp_path / "unitree_rl_gym"
    robot = root / "resources" / "robots" / "biped"
    robot.mkdir(parents=True)
    shutil.copy(EXAMPLE / "stick_biped.xml", robot / "biped.xml")
    (robot / "scene.xml").write_text(
        '<mujoco model="scene"><include file="biped.xml"/></mujoco>', encoding="utf-8"
    )
    (root / "deploy" / "pre_train" / "biped").mkdir(parents=True)
    shutil.copy(EXAMPLE / "policy.onnx", root / "deploy" / "pre_train" / "biped" / "motion.onnx")
    configs = root / "deploy" / "deploy_mujoco" / "configs"
    configs.mkdir(parents=True)
    (configs / "biped.yaml").write_text(
        """policy_path: "{LEGGED_GYM_ROOT_DIR}/deploy/pre_train/biped/motion.onnx"
xml_path: "{LEGGED_GYM_ROOT_DIR}/resources/robots/biped/scene.xml"
simulation_dt: 0.002
control_decimation: 10
kps: [40, 40, 60, 40, 40, 60]
kds: [1, 1, 2, 1, 1, 2]
default_angles: [0.0, -0.2, 0.4,
                 0.0, -0.2, 0.4]
ang_vel_scale: 0.25
dof_pos_scale: 1.0
dof_vel_scale: 0.05
action_scale: 0.25
cmd_scale: [2.0, 2.0, 0.25]
num_actions: 6
num_obs: 29
cmd_init: [0.4, 0, 0]
""",
        encoding="utf-8",
    )
    return configs / "biped.yaml"


def test_a_deploy_config_drafts_the_whole_pack(tmp_path):
    config = read_deploy_config(_unitree_layout(tmp_path))
    assert config.model.name == "scene.xml" and config.policy.name == "motion.onnx"
    assert config.control_dt == pytest.approx(0.02)

    model = robot_model([config.model, *config.model.parent.glob("*.xml")])
    assert model is not None and model.name == "biped.xml"  # not the scene, which has a floor

    text = draft_pack(model, [], key="biped_rl_gym", title="Biped", deploy=config)
    assert 'actuator = "pd"' in text and "walk_command = 0.4" in text
    assert "left_knee = { default = 0.4, kp = 60, kd = 2 }" in text
    assert 'term = "gait_phase"' in text and "scale = [2, 2, 0.25]" in text
    assert "kp and kd are not in the policy" not in text


def test_rsl_rl_checkpoints_are_followed_in_iteration_order(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    for step in (1500, 50, 300):
        (run / f"model_{step}.pt").write_bytes(b"x")
    assert [p.name for p in find_checkpoints(run)] == [
        "model_50.pt",
        "model_300.pt",
        "model_1500.pt",
    ]
    (run / "exported.onnx").write_bytes(b"x")  # an export wins: it is what the run says to use
    assert [p.name for p in find_checkpoints(run)] == ["exported.onnx"]


def _registered_example(tmp_path: Path) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(EXAMPLE, pack)
    with (pack / "robot.toml").open("a", encoding="utf-8") as handle:
        handle.write("\n[levels]\nshoves_n = [10]\npayloads_kg = [2]\n")
    register_pack(pack)
    return pack


def test_a_check_up_with_repeats_counts_every_condition(cache, tmp_path):
    pytest.importorskip("onnxruntime")  # the example pack's policy is an ONNX file
    from creature_lab.robots.checkup import run_checkup

    _registered_example(tmp_path)
    result = run_checkup("stick_biped", "stand", tmp_path / "out", phases=2, repeats=2)

    assert result.shoves[0].total == 2
    assert result.conditions and all(
        c.runs == 2 and c.passes is not None for c in result.conditions
    )
    assert result.inputs.repeats == 2 and result.inputs.shove_phases == 2
    assert result.mass_kg and result.mass_kg > 0


def test_version_and_a_run_as_json(cache, tmp_path):
    pytest.importorskip("onnxruntime")  # the example pack's policy is an ONNX file
    from typer.testing import CliRunner

    from creature_lab import VERSION
    from creature_lab.cli import app

    runner = CliRunner()
    assert runner.invoke(app, ["--version"]).stdout.strip() == f"creature-lab {VERSION}"

    _registered_example(tmp_path)
    result = runner.invoke(app, ["robots", "try", "stick_biped", "--seconds", "2", "--json", "-"])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["schema_id"] == "creature-lab.try/1" and payload["robot"] == "stick_biped"
    assert {"outcome", "verdict", "evidence", "scenario"} <= set(payload)


def test_other_physics_is_its_own_test_and_the_nominal_hash_holds(cache, tmp_path):
    pytest.importorskip("onnxruntime")  # the example pack's policy is an ONNX file
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.types import Scenario

    _registered_example(tmp_path)
    nominal = Scenario(robot="stick_biped", policy="stand", seconds=1.0)
    halved = nominal.model_copy(update={"physics": "half_step"})
    assert nominal.digest() == Scenario(robot="stick_biped", policy="stand", seconds=1.0).digest()
    assert halved.digest() != nominal.digest()

    plain, fine = run_scenario(nominal), run_scenario(halved)
    assert fine.provenance["physics_dt_s"] == pytest.approx(plain.provenance["physics_dt_s"] / 2)
    assert len(fine.time) == len(plain.time)  # the policy still acts every 20 ms


def test_the_physics_check_reruns_every_saved_run(cache, tmp_path):
    pytest.importorskip("onnxruntime")
    from creature_lab.robots.checkup import run_checkup
    from creature_lab.robots.physics import VARIANTS, physics_check

    _registered_example(tmp_path)
    run_checkup("stick_biped", "stand", tmp_path / "out", phases=1)
    check = physics_check(tmp_path / "out")

    saved = list((tmp_path / "out" / "runs").glob("*/robot_run.json"))
    assert len(check.cases) == len(saved) > 0
    assert all(set(case.others) == set(VARIANTS) for case in check.cases)
    assert check.to_dict()["schema_id"] == "creature-lab.physics-check/1"
    assert "verdicts hold" in check.summary() or "All" in check.summary()


def test_the_weakest_point_is_found_and_kept_as_two_tests(cache, tmp_path):
    pytest.importorskip("onnxruntime")
    from creature_lab.robots.recipe import parse_test
    from creature_lab.robots.weakest import push_map, push_map_svg, save_weakest_tests

    _registered_example(tmp_path)
    found = push_map("stick_biped", "stand", max_n=80.0, directions=(0, 90), phases=1)

    assert len(found.cells) == 3  # one from behind, two from the side
    weakest = found.weakest
    assert weakest is not None and 0 < weakest.stood_n < weakest.fell_n <= 80.0
    assert weakest.fell_n - weakest.stood_n <= 0.05 * weakest.fell_n  # halved down to ~4%
    assert "Weakest point" in found.summary()
    assert "<svg" in push_map_svg(found) and "the smallest shove that topples it" in push_map_svg(
        found
    )
    tests = save_weakest_tests(found, tmp_path / "weakest")
    names = sorted(path.name for path in tests)
    assert names == ["weakest_falls.test.json", "weakest_holds.test.json"]
    holds = parse_test((tmp_path / "weakest" / "weakest_holds.test.json").read_text("utf-8"))
    assert holds.reference is not None and holds.reference.measured.outcome != "fell"
    falls = parse_test((tmp_path / "weakest" / "weakest_falls.test.json").read_text("utf-8"))
    # Named apart, and the shove that should stand is still under the limit after rounding.
    assert "Just under" in holds.name and "it falls" in falls.name
    assert holds.case["push_n"] < weakest.fell_n < falls.case["push_n"]


def test_a_push_map_reads_right_for_a_small_robot():
    from creature_lab.robots.weakest import _newtons, _nice_scale

    # A 25 cm robot's map is drawn to its own scale, not to 50 N.
    assert [_nice_scale(x) for x in (18.4, 9.2, 280.6, 400.0)] == [20, 10, 300, 400]
    # Never "6 N (it stood 6 N there)".
    assert _newtons(6.2, 5.96) == ("6.2 N", "6.0 N")
    assert _newtons(91.2, 88.6) == ("91 N", "89 N")


def test_ready_for_hardware_judges_normal_walking(cache, tmp_path):
    pytest.importorskip("onnxruntime")
    from creature_lab.robots.checkup import run_checkup
    from creature_lab.robots.hardware import hardware_check

    _registered_example(tmp_path)
    run_checkup("stick_biped", "stand", tmp_path / "out", phases=1)
    check = hardware_check(tmp_path / "out")

    keys = {item.key for item in check.items}
    assert {"end_stops", "saturation", "heat", "chatter", "speed"} <= keys
    assert all(item.status in ("ok", "check", "risk", "info") for item in check.items)
    assert check.to_dict()["schema_id"] == "creature-lab.hardware-check/1"
    assert check.verdict


def test_tensorboard_events_round_trip(tmp_path):
    from creature_lab.robots.tensorboard import EventWriter, iteration, read_scalars

    writer = EventWriter(tmp_path / "tb")
    writer.scalars(1500, {"creature_lab/pass_rate": 0.75, "creature_lab/case/shove": 1.0})
    writer.scalars(1600, {"creature_lab/pass_rate": 0.5})
    found = read_scalars(writer.path)
    assert [step for step, _ in found] == [1500, 1600]
    assert found[0][1]["creature_lab/pass_rate"] == pytest.approx(0.75)
    assert found[0][1]["creature_lab/case/shove"] == pytest.approx(1.0)
    assert iteration("model_1500", 3) == 1500 and iteration("step_01400", 3) == 1400
    assert iteration("export", 3) == 3
