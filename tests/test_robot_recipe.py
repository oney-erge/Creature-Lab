"""Regression tests saved from a run: save one, rerun it on a checkpoint, say what happened."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pack_helpers import copy_example, make_policy_module
from robot_helpers import synthetic_run
from typer.testing import CliRunner

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots.analysis import analyze  # noqa: E402
from creature_lab.robots.api import run_scenario  # noqa: E402
from creature_lab.robots.checkpoints import (  # noqa: E402
    CheckpointError,
    add_checkpoint,
    checkpoints,
    key_from_name,
    remove_checkpoint,
)
from creature_lab.robots.cli import robots_app  # noqa: E402
from creature_lab.robots.pack import register_pack  # noqa: E402
from creature_lab.robots.recipe import (  # noqa: E402
    RecipeError,
    Rule,
    badge_svg,
    judge,
    parse_test,
    read_test,
    run_test,
    save_test,
)
from creature_lab.robots.types import CONTROL_HZ, Scenario  # noqa: E402

runner = CliRunner()


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """The example robot, registered, with a policy that stands and a checkpoint that falls."""
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    register_pack(copy_example(tmp_path / "pack"))
    module = make_policy_module()
    leaning = np.array([3.0, 0.0, 0.0, 3.0, 0.0, 0.0])  # tips it over by itself
    (tmp_path / "lean.onnx").write_bytes(module.policy_bytes(np.zeros((27, 6)), leaning))
    add_checkpoint("stick_biped", tmp_path / "lean.onnx", key="lean", title="Leaning")
    return tmp_path


def _run(tmp_path, policy="stand", **fields):
    scenario = Scenario(
        robot="stick_biped", policy=policy, seconds=5.0, push_at_s=2.0, title="5 N shove", **fields
    )
    folder = tmp_path / f"run_{policy}"
    run_scenario(scenario, save_to=folder)
    return folder


def test_a_run_becomes_a_test_that_keeps_the_case_and_not_the_policy(lab):
    test, path = save_test(_run(lab, push_n=5.0), lab / "t.test.json")

    assert read_test(path) == test
    assert test.case == {"push_n": 5.0, "seconds": 5.0, "push_at_s": 2.0}  # only what differs
    assert test.rule.kind == "stays_up" and test.reference.policy == "stand"
    assert test.reference.passed and test.robot_sha256 and len(test.reference.policy_sha256) == 64
    assert "Stick biped: 5 N shove" in test.name
    # The test names no policy, technique or seed: those are what is being tested.
    assert not {"policy", "techniques", "seed", "title"} & set(json.loads(path.read_text())["case"])


def test_a_test_records_its_timing_start_and_rules_and_a_rerun_from_another_pose_is_inconclusive(
    lab,
):
    from creature_lab.robots.checkup import RULE_VERSION
    from creature_lab.robots.pack import load_pack

    test, _ = save_test(_run(lab, push_n=5.0))
    assert test.control_hz == CONTROL_HZ and test.physics_dt_s == 0.005
    assert len(test.initial_state_sha256) == 64 and test.rule_version == RULE_VERSION
    assert run_test(test, "lean").status == "regression"  # the same robot, another policy

    # The pack's default pose changes: the model file is the same, the start is not.
    toml = lab / "pack" / "robot.toml"
    text = toml.read_text(encoding="utf-8")
    toml.write_text(
        text.replace("left_knee       = { default = 0.0", "left_knee       = { default = 0.2"),
        encoding="utf-8",
    )
    assert load_pack(lab / "pack").spec.joints["left_knee"].default == 0.2
    moved = run_test(test, "stand")
    assert moved.status == "inconclusive"
    assert any("starts from another pose" in reason for reason in moved.reasons)

    later = test.model_copy(update={"rule_version": RULE_VERSION + 1})
    assert any("version" in r for r in run_test(later, "stand").reasons)


@pytest.mark.parametrize(("requested", "applied"), [(0, 0), (5, 0), (20, 20), (35, 40), (40, 40)])
def test_case_conditions_and_actual_delay(lab, requested, applied):
    test, _ = save_test(_run(lab, push_n=5, delay_ms=requested), name="balance")
    result = run_test(test, "stand")
    data = result.to_dict()
    assert data["case"].get("delay_ms", 0) == requested
    assert data["applied_delay_ms"] == applied
    assert data["physics_results"] == {}
    for text in (result.summary(), result.to_markdown()):
        assert "5 N left at 2 s for 0.2 s" in text
        assert ("ms requested" in text) == (requested != applied)
        if requested:
            assert f"{applied} ms command delay" in text


def test_physics_check_retains_original_rule_and_verdict(lab):
    from creature_lab.robots.physics import VARIANTS

    test, _ = save_test(_run(lab, push_n=5), rule="walks")
    usual = run_test(test, "stand")
    checked = run_test(test, "stand", check_physics=True)
    assert checked.status == usual.status
    assert set(checked.to_dict()["physics_results"]) == set(VARIANTS)
    assert "Candidate verdict" in checked.to_markdown()
    checked.physics_results["half_step"] = not checked.candidate.passed
    assert "physics step halved" in checked.summary()
    changed = test.model_copy(update={"rule_version": 999})
    assert not run_test(changed, "stand", check_physics=True).physics_results


def test_a_view_link_travels_with_the_test_into_every_result(lab):
    test, _ = save_test(
        _run(lab, push_n=5.0), view="https://example.org/demo/#/robots/stick_biped/case/stand/5"
    )

    result = run_test(test, "lean")

    assert result.to_dict()["view"] == test.view
    assert "[Watch the case](https://example.org/demo/" in result.to_markdown()
    assert "Watch the case: https://example.org" in result.summary()
    with pytest.raises(ValueError):
        save_test(_run(lab, push_n=5.0), view="javascript:alert(1)")


def test_a_checkpoint_that_falls_where_the_reference_stands_is_a_regression(lab):
    test, _ = save_test(_run(lab, push_n=5.0))

    worse = run_test(test, "lean")
    same = run_test(test, "stand")
    versus = run_test(test, "lean", against="stand", out_dir=lab / "out")

    assert (worse.status, worse.exit_code) == ("regression", 1)
    assert "It fell" in worse.candidate.why and worse.reference.why
    assert (same.status, same.exit_code) == ("pass", 0)
    assert versus.status == "regression" and versus.reference_rerun
    assert (lab / "out" / "lean" / "robot_run.json").is_file()  # the run is kept to replay


def test_a_failure_becomes_a_test_that_a_fix_can_pass(lab):
    failing = _run(lab, policy="lean", push_n=0.0)
    test, _ = save_test(failing)

    assert not test.reference.passed
    assert run_test(test, "stand").status == "fixed" and run_test(test, "stand").exit_code == 0
    still = run_test(test, "lean")
    assert (still.status, still.exit_code) == ("still_failing", 1)


def test_a_different_robot_model_makes_the_result_inconclusive_not_a_pass(lab):
    test, _ = save_test(_run(lab, push_n=5.0))
    other = test.model_copy(update={"robot_sha256": "f" * 64})

    result = run_test(other, "stand")

    assert (result.status, result.exit_code) == ("inconclusive", 3)
    assert "not the one this test was made with" in result.reasons[0]


def test_rerunning_the_reference_checks_that_it_still_does_the_same(lab):
    test, _ = save_test(_run(lab, push_n=5.0))
    claimed = test.reference.model_copy(update={"passed": False})

    fine = run_test(test, "stand", rerun_reference=True)
    odd = run_test(test.model_copy(update={"reference": claimed}), "stand", rerun_reference=True)

    assert fine.status == "pass" and fine.reference_rerun
    assert odd.status == "inconclusive" and "did not do what it did" in odd.reasons[0]


def test_a_speed_rule_needs_a_walk_to_resume(lab):
    folder = _run(lab, push_n=5.0)  # the stick biped stands: it never walks

    with pytest.raises(RecipeError, match="no speed to recover"):
        save_test(folder, rule="recovers_speed")
    with pytest.raises(RecipeError, match="unknown rule"):
        save_test(folder, rule="bounces")
    with pytest.raises(RecipeError, match="no robot_run.json"):
        save_test(lab / "nowhere")


def _walk(dip_s):
    run = synthetic_run(push_n=100.0, push_at=4.0, seconds=10.0)
    speed = np.full(len(run.time), 1.0)
    speed[(run.time >= 4.0) & (run.time < 4.2 + dip_s)] = 0.0
    run.trunk_pos[:, 0] = np.cumsum(speed) / CONTROL_HZ
    return run


def test_the_three_rules_judge_a_run(lab):
    quick, slow = _walk(0.3), _walk(2.5)

    passes, measured, why = judge(Rule(kind="recovers_speed", within_s=2.0), quick, analyze(quick))
    fails, late, late_why = judge(Rule(kind="recovers_speed", within_s=2.0), slow, analyze(slow))
    lenient, _, _ = judge(Rule(kind="recovers_speed", within_s=5.0), slow, analyze(slow))

    assert passes and measured.recovery_s < 2.0 and "back after" in why
    assert not fails and late.recovery_s > 2.0 and "later than 2 s" in late_why
    assert lenient  # the rule's window is part of the test
    assert judge(Rule(kind="stays_up"), quick, analyze(quick))[0]
    # A walk that covers little of what the command asks for does not pass "keeps walking".
    short = _walk(0.3)
    short.trunk_pos[:, 0] *= 0.05
    assert not judge(Rule(kind="walks"), short, analyze(short))[0]


def test_a_file_that_is_not_a_test_says_why_in_a_sentence(tmp_path, lab):
    with pytest.raises(RecipeError, match="not a Creature Lab regression test") as other:
        parse_test('{"name": "x"}')
    with pytest.raises(RecipeError, match="not a regression test: it is not JSON"):
        parse_test("[1, 2")
    assert "pydantic" not in str(other.value) and "validation error" not in str(other.value)
    # A test from a newer version: its unknown fields are named, with the fix.
    test, _ = save_test(_run(lab, push_n=5.0))
    newer = json.loads(test.to_json()) | {"wind_mps": 3}
    with pytest.raises(RecipeError, match="newer version") as later:
        parse_test(json.dumps(newer))
    assert "wind_mps" in str(later.value)
    with pytest.raises(RecipeError, match="no test file"):
        read_test(tmp_path / "missing.json")


def test_checkpoints_are_named_listed_and_never_replace_the_robots_own(lab):
    file = lab / "lean.onnx"

    with pytest.raises(CheckpointError, match="already has a policy named stand"):
        add_checkpoint("stick_biped", file, key="stand")
    with pytest.raises(CheckpointError, match="already added"):
        add_checkpoint("stick_biped", file, key="lean")
    with pytest.raises(CheckpointError, match=r"\.onnx, \.pt"):
        add_checkpoint("stick_biped", lab / "pack" / "robot.toml")
    assert set(checkpoints("stick_biped")) == {"lean"}
    assert add_checkpoint("stick_biped", file, key="lean", replace=True)["key"] == "lean"
    # Named after its file, a checkpoint that shares the robot's own policy's name is numbered.
    copy = lab / "stand.onnx"
    copy.write_bytes(file.read_bytes())
    assert add_checkpoint("stick_biped", copy)["key"] == "stand_2"
    assert key_from_name("Motion from rl_gym!") == "motion_from_rl_gym"
    assert key_from_name("2nd try") == "checkpoint_2nd_try"
    remove_checkpoint("stick_biped", "stand_2")

    remove_checkpoint("stick_biped", "lean")
    assert checkpoints("stick_biped") == {}
    with pytest.raises(CheckpointError, match="no added checkpoint"):
        remove_checkpoint("stick_biped", "lean")


def test_the_commands_save_a_test_and_rerun_it_for_ci(lab):
    folder = _run(lab, push_n=5.0)
    path = lab / "case.test.json"
    saved = runner.invoke(robots_app, ["save-test", str(folder), "--out", str(path)])
    assert saved.exit_code == 0, saved.stdout
    assert "stays on its feet" in " ".join(saved.stdout.split())

    out = lab / "ci"
    args = [
        "test",
        str(path),
        "--policy",
        "lean",
        "--out",
        str(out),
        "--markdown",
        str(lab / "m.md"),
    ]
    args += ["--badge", str(lab / "b.svg"), "--json", str(lab / "r.json")]
    failed = runner.invoke(robots_app, args)
    passed = runner.invoke(robots_app, ["test", str(path), "--policy", "stand"])

    assert failed.exit_code == 1 and "Regression" in failed.stdout
    assert passed.exit_code == 0 and "Passed" in passed.stdout
    result = json.loads((lab / "r.json").read_text(encoding="utf-8"))
    assert result["status"] == "regression" and result["exit_code"] == 1
    assert (out / "result.json").is_file() and (out / "summary.md").is_file()
    assert "Regression" in (lab / "m.md").read_text(encoding="utf-8")
    badge = (lab / "b.svg").read_text(encoding="utf-8")
    assert "regression" in badge and badge.startswith("<svg")

    unknown = runner.invoke(robots_app, ["test", str(path), "--policy", "nope"])
    assert unknown.exit_code == 2 and "choose one of" in " ".join(unknown.stdout.split())
    assert runner.invoke(robots_app, ["test", str(lab / "none.json")]).exit_code == 2


def test_the_checkpoint_commands(lab):
    listed = runner.invoke(robots_app, ["checkpoint", "list"])
    assert listed.exit_code == 0 and "lean" in listed.stdout
    again = runner.invoke(robots_app, ["checkpoint", "add", "stick-biped", str(lab / "lean.onnx")])
    assert again.exit_code == 2 and "already added" in " ".join(again.stdout.split())
    removed = runner.invoke(robots_app, ["checkpoint", "remove", "stick-biped", "lean"])
    assert removed.exit_code == 0 and "untouched" in removed.stdout


def test_a_badge_says_the_status(lab):
    test, _ = save_test(_run(lab, push_n=5.0))

    assert "pass" in badge_svg(run_test(test, "stand"))
    assert "inconclusive" in badge_svg(
        run_test(test.model_copy(update={"robot_sha256": "e" * 64}), "stand")
    )


def test_the_assistant_saves_a_test_reruns_it_and_adds_a_checkpoint(lab):
    from creature_lab.mcp_server import READ_ONLY, TOOL_NAMES, Tools

    assert {"save_regression_test", "run_regression_test", "add_checkpoint"} <= set(TOOL_NAMES)
    assert not {"save_regression_test", "run_regression_test", "add_checkpoint"} & set(READ_ONLY)
    tools = Tools(runs_dir=lab / "runs")
    saved = tools.save_regression_test(str(_run(lab, push_n=5.0)))

    answer = tools.run_regression_test(saved["saved"], policy="lean")
    json.dumps(answer)  # an MCP answer must be plain JSON
    assert answer["ran"] and answer["status"] == "regression" and answer["exit_code"] == 1
    assert (lab / "runs").exists() and answer["result_folder"]
    assert (
        tools.add_checkpoint("stick-biped", str(lab / "lean.onnx"), key="lean2")["key"] == "lean2"
    )


# ---- pre-release polish ----------------------------------------------------------------------


def test_the_robot_fingerprint_follows_the_model_not_the_packs_settings(lab):
    from creature_lab.robots.checkup import robot_fingerprint

    before = robot_fingerprint("stick_biped")
    pack = lab / "pack"
    toml = pack / "robot.toml"
    toml.write_text(toml.read_text(encoding="utf-8") + "\n# a tidied comment\n", encoding="utf-8")
    assert robot_fingerprint("stick_biped") == before  # a settings file edit is not a new robot

    xml = pack / "stick_biped.xml"
    text = xml.read_bytes().replace(b"\r\n", b"\n")
    xml.write_bytes(text.replace(b"\n", b"\r\n"))
    assert robot_fingerprint("stick_biped") == before  # a Windows checkout is the same robot

    xml.write_text(xml.read_text(encoding="utf-8") + "\n<!-- another model -->\n", encoding="utf-8")
    assert robot_fingerprint("stick_biped") != before


def test_a_checkpoint_whose_file_moved_or_was_overwritten_says_so_with_the_fix(lab):
    test, _ = save_test(_run(lab, push_n=5.0))
    (lab / "lean.onnx").rename(lab / "elsewhere.onnx")

    with pytest.raises(RecipeError, match="no longer at") as moved:
        run_test(test, "lean")
    assert "checkpoint add stick_biped FILE --key lean --replace" in str(moved.value)
    listed = runner.invoke(robots_app, ["checkpoint", "list"])
    assert "no longer at" in " ".join(listed.stdout.split())

    (lab / "elsewhere.onnx").rename(lab / "lean.onnx")
    newer = np.array([2.0, 0.0, 0.0, 2.0, 0.0, 0.0])  # a later export, over the same file name
    (lab / "lean.onnx").write_bytes(make_policy_module().policy_bytes(np.zeros((27, 6)), newer))
    with pytest.raises(RecipeError, match="has changed since it was added"):
        run_test(test, "lean")
    add_checkpoint("stick_biped", lab / "lean.onnx", key="lean", replace=True)  # the fix works
    assert run_test(test, "lean").status in ("regression", "pass", "fail", "inconclusive")


def test_forgetting_the_sample_removes_only_the_samples_own_robot(tmp_path, monkeypatch):
    from creature_lab.robots.catalog import all_robots
    from creature_lab.robots.sample import KEY, forget_sample, run_sample

    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    run_sample(tmp_path / "out")
    assert KEY in all_robots() and "leaning" in checkpoints(KEY)
    # The README's example pack is another robot, not the sample: both can be in the list.
    register_pack(copy_example(tmp_path / "mine"))
    assert "stick_biped" in all_robots() and "leaning" not in checkpoints("stick_biped")

    gone = forget_sample()

    assert KEY not in all_robots() and checkpoints(KEY) == {}
    assert any("robot list" in line for line in gone)
    assert forget_sample() == []  # nothing left, and no error
    assert "stick_biped" in all_robots()  # your own robot stays


def test_a_sample_added_by_0_8_under_the_old_name_moves_to_its_own(tmp_path, monkeypatch):
    import shutil

    from creature_lab.robots.catalog import all_robots
    from creature_lab.robots.pack import _read_registry, _write_registry
    from creature_lab.robots.sample import KEY, prepare_sample

    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    old = tmp_path / "cache" / "sample" / "stick_biped"
    shutil.copytree(copy_example(tmp_path / "x"), old)
    _write_registry({**_read_registry(), "stick_biped": str(old)})

    prepare_sample()

    assert "stick_biped" not in _read_registry() and not old.exists()
    assert KEY in all_robots()


def test_the_ci_examples_use_the_action_at_this_version():
    # The action installs the version of the tag it is used at, so a stale tag here would hand
    # readers an old Creature Lab.
    import re
    from pathlib import Path

    from creature_lab import VERSION

    root = Path(__file__).resolve().parents[1]
    for name in ("docs/REGRESSION_TESTS.md", "examples/ci/robot-regression-action.yml"):
        text = (root / name).read_text(encoding="utf-8")
        assert re.findall(r"actions/robot-test@v(\S+)", text) == [VERSION], name
