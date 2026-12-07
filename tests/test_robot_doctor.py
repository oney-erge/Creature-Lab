"""The policy doctor: a policy that does not walk, and the one setting that is wrong."""

from __future__ import annotations

import pytest
from pack_helpers import copy_example
from typer.testing import CliRunner

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots.cli import robots_app  # noqa: E402
from creature_lab.robots.doctor import (  # noqa: E402
    Trial,
    TrialRun,
    diagnose,
    hypotheses,
    joint_orders,
)
from creature_lab.robots.fetch import is_installed  # noqa: E402
from creature_lab.robots.pack import Pack, load_pack, pack_for, register_pack  # noqa: E402

runner = CliRunner()

FELL = TrialRun(fell=True, stalled=False, distance_m=0.1, walks=False)
WALKS = TrialRun(fell=False, stalled=False, distance_m=2.1, walks=True)


@pytest.fixture
def pack(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    folder = copy_example(tmp_path / "pack")
    # The doctor checks walking policies: the example's stand-still one is declared a walker here.
    toml = folder / "robot.toml"
    toml.write_text(
        toml.read_text(encoding="utf-8").replace("walks = false", "walks = true"), encoding="utf-8"
    )
    register_pack(folder)
    return load_pack(folder)


def _changed(trial: Trial, pack: Pack) -> set[str]:
    """Which top-level parts of the spec this trial changes."""
    before, after = pack.spec.model_dump(), trial.spec.model_dump()
    return {key for key in before if before[key] != after[key]}


def test_each_suspected_mistake_changes_exactly_one_thing(pack):
    trials = {t.key: t for t in hypotheses(pack)}

    assert {"gravity_sign", "action_scale_0.5", "action_scale_2", "action_scale_0.25"} <= set(
        trials
    )
    assert _changed(trials["gravity_sign"], pack) == {"observation"}
    assert _changed(trials["action_scale_0.5"], pack) <= {"joints", "action_scale"}
    assert any(key.startswith("joint_vel_scale") for key in trials)
    flipped = next(
        t for t in trials["gravity_sign"].spec.observation if t.term == "projected_gravity"
    )
    original = next(t for t in pack.spec.observation if t.term == "projected_gravity")
    assert flipped.scale == -original.scale
    # Every trial is the pack's own spec but for that one change: same robot, same policies.
    for trial in trials.values():
        assert trial.spec.key == pack.spec.key and trial.spec.policies == pack.spec.policies
        assert trial.words and trial.hint


def test_the_joint_orders_it_tries_are_the_models_and_differ_from_the_packs(pack):
    orders = joint_orders(pack)

    names = list(pack.spec.joints)
    assert all(sorted(order) == sorted(names) for order in orders.values())
    assert all(order != names for order in orders.values())
    for words, order in orders.items():  # the trial for it keeps every joint's own numbers
        trial = next(t for t in hypotheses(pack) if t.key == "joint_order" and words in t.words)
        assert list(trial.spec.joints) == order
        assert trial.spec.joints == {n: pack.spec.joints[n] for n in order}


def test_a_policy_that_walks_has_nothing_to_fix_and_costs_one_walk(pack):
    calls = []

    def fake(pack_, policy, spec, seconds):
        calls.append(spec)
        return WALKS

    result = diagnose(pack, "stand", runner=fake)

    assert result.status == "walks" and result.attempts == [] and len(calls) == 1
    assert "Nothing to fix" in result.summary()


def test_the_one_change_that_makes_it_walk_is_named_with_the_line_to_change(pack):
    def fake(pack_, policy, spec, seconds):
        gravity = next(t for t in spec.observation if t.term == "projected_gravity")
        original = next(t for t in pack.spec.observation if t.term == "projected_gravity")
        return WALKS if gravity.scale == -original.scale else FELL

    result = diagnose(pack, "stand", runner=fake)

    assert result.status == "fix_found"
    assert [a.trial.key for a in result.fixes] == ["gravity_sign"]
    text = result.summary()
    assert "gravity is read pointing the other way" in text and "flip the sign of `scale`" in text
    data = result.to_dict()
    assert data["status"] == "fix_found" and data["fixes"][0]["key"] == "gravity_sign"
    assert len(data["attempts"]) == len(hypotheses(pack))


def test_when_no_single_change_helps_it_says_what_each_attempt_did(pack):
    result = diagnose(pack, "stand", runner=lambda *a, **k: FELL)

    assert result.status == "no_single_fix" and not result.fixes
    text = result.summary()
    assert "No single change makes it walk" in text and "may need two changes" in text
    assert text.count("fell") > len(hypotheses(pack))  # the nominal and every attempt


def test_the_doctor_runs_the_real_example_and_finds_a_stand_still_robot_does_not_walk(pack):
    result = diagnose(pack, "stand", seconds=2.0)  # the stick biped stands: it never walks

    assert result.status == "no_single_fix" and not result.nominal.walks
    assert len(result.attempts) == len(hypotheses(pack))


def test_the_doctor_command_reports_and_sets_its_exit_code(pack, tmp_path):
    out = tmp_path / "doctor.json"

    result = runner.invoke(
        robots_app, ["doctor", "stick-biped", "--seconds", "2", "--json", str(out)]
    )

    text = " ".join(result.stdout.split())
    assert result.exit_code == 1 and "No single change makes it walk" in text
    assert out.is_file()
    nope = runner.invoke(robots_app, ["doctor", "stick-biped", "--policy", "nope"])
    assert nope.exit_code == 2 and "choose from" in " ".join(nope.stdout.split())


# ---- the real G1: one mistake injected at a time ------------------------------------------------

G1 = "unitree_g1_29dof"
needs_g1 = pytest.mark.skipif(not is_installed(G1), reason="the G1 is not downloaded")


def _scaled(value, factor):
    return [v * factor for v in value] if isinstance(value, list) else value * factor


def _broken(pack: Pack, **changes) -> Pack:
    return Pack(pack.spec.model_copy(update=changes), pack.folder)


@needs_g1
def test_the_correct_g1_pack_walks_and_each_injected_mistake_is_named():
    good = pack_for(G1)
    spec = good.spec
    names = list(spec.joints)

    def mirror(name):
        return (
            name.replace("left", "right", 1) if "left" in name else name.replace("right", "left", 1)
        )

    swapped = list(names)
    for index, name in enumerate(names):
        if ("left" in name or "right" in name) and mirror(name) in names:
            swapped[index] = mirror(name)
    cases = {
        "gravity_sign": {
            "observation": [
                t.model_copy(update={"scale": _scaled(t.scale, -1.0)})
                if t.term == "projected_gravity"
                else t
                for t in spec.observation
            ]
        },
        "joint_order": {"joints": {n: spec.joints[n] for n in swapped}},
        "joint_vel_scale_0.05": {
            "observation": [
                t.model_copy(update={"scale": _scaled(t.scale, 20.0)})
                if t.term == "joint_vel"
                else t
                for t in spec.observation
            ]
        },
        "action_scale_0.25": {
            "joints": {
                n: j.model_copy(update={"action_scale": j.action_scale * 6.0})
                for n, j in spec.joints.items()
            }
        },
    }

    assert diagnose(good, "standard").status == "walks"
    for expected, changes in cases.items():
        result = diagnose(_broken(good, **changes), "standard")
        assert result.status == "fix_found", (expected, result.summary())
        assert expected in {a.trial.key for a in result.fixes}, (expected, result.summary())


def test_the_assistant_can_ask_why_a_policy_does_not_walk(pack, tmp_path):
    import json

    from creature_lab.mcp_server import READ_ONLY, TOOL_NAMES, Tools

    assert "diagnose_policy" in TOOL_NAMES and "diagnose_policy" not in READ_ONLY
    tools = Tools(runs_dir=tmp_path / "runs")

    answer = tools.diagnose_policy("stick-biped", seconds=2.0)

    json.dumps(answer)  # an MCP answer must be plain JSON
    assert answer["ran"] and answer["status"] == "no_single_fix"
    assert "No single change makes it walk" in answer["summary"] and answer["attempts"]


def test_several_values_of_one_setting_that_walk_say_the_best_is_not_certain(pack):
    def fake(pack_, policy, spec, seconds):
        names = [a for a in (spec.action_scale,) if a]
        scale = spec.joints[next(iter(spec.joints))].action_scale or spec.action_scale
        original = (
            pack.spec.joints[next(iter(pack.spec.joints))].action_scale or pack.spec.action_scale
        )
        return WALKS if scale != original and scale < original and names is not None else FELL

    result = diagnose(pack, "stand", runner=fake)

    keys = {a.trial.key for a in result.fixes}
    assert {"action_scale_0.5", "action_scale_0.25"} <= keys
    assert "Several values of the same setting walk" in result.summary()


def test_the_policys_own_record_of_its_training_names_the_exact_mistake(tmp_path, monkeypatch):
    """mjlab writes the joint order, action scales and default pose into the ONNX file: a pack
    that differs is told exactly where, before any guessing."""
    import numpy as np
    from pack_helpers import make_policy_module

    from creature_lab.robots.doctor import recorded_differences
    from creature_lab.robots.packcheck import validate_pack

    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    folder = copy_example(tmp_path / "pack")
    names = list(load_pack(folder).spec.joints)
    scale = load_pack(folder).spec.action_scale
    record = {
        "joint_names": ",".join(names),
        "action_scale": ",".join(str(scale) for _ in names),
        "default_joint_pos": ",".join("0" for _ in names),
    }
    policy = make_policy_module().policy_bytes(np.zeros((27, 6)), np.zeros(6), record)
    (folder / "policy.onnx").write_bytes(policy)

    assert recorded_differences(load_pack(folder), "stand") == []  # it agrees

    toml = folder / "robot.toml"
    text = toml.read_text(encoding="utf-8")
    toml.write_text(
        text.replace(f"action_scale = {scale}", f"action_scale = {scale * 4}", 1),
        encoding="utf-8",
    )
    found = recorded_differences(load_pack(folder), "stand")

    assert len(found) == 1 and "every one is 4 times the policy's" in found[0]
    assert any("4 times the policy's" in w for w in validate_pack(folder, simulate=False).warnings)
