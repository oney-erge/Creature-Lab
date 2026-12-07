"""Following a training run: test each exported checkpoint, say which to keep."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from pack_helpers import copy_example, make_policy_module
from typer.testing import CliRunner

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from creature_lab.robots.cli import robots_app  # noqa: E402
from creature_lab.robots.pack import register_pack  # noqa: E402
from creature_lab.robots.recipe import RecipeError, save_test  # noqa: E402
from creature_lab.robots.watch import (  # noqa: E402
    analyse,
    build_suite,
    find_checkpoints,
    history_svg,
    read_history,
    recommendation_text,
    watch,
)

runner = CliRunner()


def _policy(path, bias, stamp):
    weights = np.zeros((27, 6))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_policy_module().policy_bytes(weights, np.array(bias, dtype=float)))
    os.utime(path, (stamp, stamp))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """The example robot, and a training run that has exported three checkpoints over time: one
    that stands like the baseline, a slightly different one, and one that leans over."""
    monkeypatch.setenv("CREATURE_LAB_ROBOTS_DIR", str(tmp_path / "cache"))
    register_pack(copy_example(tmp_path / "pack"))
    run = tmp_path / "logs" / "run-1"
    _policy(run / "exported" / "step_100.onnx", [0, 0, 0, 0, 0, 0], 1_000_000)
    _policy(run / "exported" / "step_200.onnx", [0.2, 0, 0, 0.2, 0, 0], 2_000_000)
    _policy(run / "exported" / "step_300.onnx", [3, 0, 0, 3, 0, 0], 3_000_000)
    return tmp_path, run


def test_the_checkpoints_of_a_run_are_found_oldest_first(lab):
    _, run = lab

    assert [p.stem for p in find_checkpoints(run)] == ["step_100", "step_200", "step_300"]
    assert find_checkpoints(run / "nowhere") == []


def test_the_fixed_suite_has_shoves_across_the_stride_a_weak_motor_and_a_slippery_floor(lab):
    suite = build_suite("stick_biped", weak_joint="left_knee", walks=False)
    names = [c.name for c in suite]

    assert sum("shove" in n for n in names) == 3 and "a motor at 30%" in names
    assert any(n.startswith("floor grip") for n in names) and "nominal walk" not in names
    assert "nominal walk" in [
        c.name for c in build_suite("stick_biped", weak_joint=None, walks=True)
    ]
    # Every case is a plain regression test: the same data a saved test is.
    assert all(c.test.rule.kind == "stays_up" for c in suite)
    shove = next(c for c in suite if "shove" in c.name)
    assert shove.test.case["push_n"] > 0 and shove.test.robot == "stick_biped"


def test_every_checkpoint_gets_a_row_and_the_one_that_leans_is_not_recommended(lab):
    tmp, run = lab
    steps: list[str] = []

    history = watch(
        run, "stick_biped", tmp / "out", against="stand", once=True, progress=steps.append
    )

    labels = [row["label"] for row in history["checkpoints"]]
    assert labels == ["step_100", "step_200", "step_300"]
    assert all(set(row["results"]) == set(history["cases"]) for row in history["checkpoints"])
    info = analyse(history)
    assert info["recommended"] in ("step_100", "step_200") and info["recommended"] != "step_300"
    lean = history["checkpoints"][2]["results"]
    assert not lean["a motor at 30%"]["passed"]  # it falls over by itself, motor or no motor
    assert (
        analyse(history)["counts"][history["checkpoints"][2]["key"]]
        < analyse(history)["counts"][history["checkpoints"][0]["key"]]
    )
    # The weak-motor case passed before and fails first at the leaning checkpoint.
    assert info["first_worse"]["a motor at 30%"] == "step_300"
    assert (tmp / "out" / "report.md").is_file() and (tmp / "out" / "history.svg").is_file()
    text = (tmp / "out" / "report.md").read_text(encoding="utf-8")
    assert "step_300" in text and "Simulation, not hardware" in text
    assert recommendation_text(history).startswith(("Keep step_", "No checkpoint"))
    assert any("adding it" in s for s in steps)


def test_a_checkpoint_already_tested_is_not_run_again_and_a_new_one_is_picked_up(lab):
    tmp, run = lab
    watch(run, "stick_biped", tmp / "out", against="stand", once=True)
    before = read_history(tmp / "out")["checkpoints"]

    again = watch(run, "stick_biped", tmp / "out", against="stand", once=True)
    assert again["checkpoints"] == before  # same rows, same timings: nothing was rerun

    _policy(run / "exported" / "step_400.onnx", [0.1, 0, 0, 0.1, 0, 0], 4_000_000)
    grown = watch(run, "stick_biped", tmp / "out", against="stand", once=True)
    assert [r["label"] for r in grown["checkpoints"]][-1] == "step_400"
    assert len(grown["checkpoints"]) == 4
    assert (
        analyse(grown)["recommended"] == "step_400"
    )  # the latest that passes what the baseline does


def test_saved_regression_tests_join_the_suite(lab):
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.types import Scenario

    tmp, run = lab
    folder = tmp / "saved"
    run_scenario(
        Scenario(
            robot="stick_biped",
            policy="stand",
            seconds=5.0,
            push_n=5.0,
            push_at_s=2.0,
            title="5 N shove",
        ),
        save_to=tmp / "r",
    )
    save_test(tmp / "r", folder / "five.test.json")

    history = watch(run, "stick_biped", tmp / "out", against="stand", tests=folder, once=True)

    assert any(case.startswith("saved: ") for case in history["cases"])


def test_a_baseline_that_is_not_a_policy_of_the_robot_says_the_choices(lab):
    tmp, run = lab

    with pytest.raises(RecipeError, match="choose one of"):
        watch(run, "stick_biped", tmp / "out", against="nope", once=True)


def test_the_chart_labels_every_square_in_words_not_only_colour(lab):
    tmp, run = lab
    history = watch(run, "stick_biped", tmp / "out", against="stand", once=True)

    svg = history_svg(history)

    assert svg.startswith("<svg") and 'role="img"' in svg and "<title>step_300</title>" in svg
    assert ">ok<" in svg or ">x<" in svg
    # Many checkpoints stay readable: the step number alone, slanted, the baseline first, and the
    # checkpoint to keep named in words.
    assert "</title>300</text>" in svg and 'transform="rotate(-55' in svg
    assert "<title>stand</title>" in svg and "First column: stand, the policy to match." in svg
    assert "Keep step_" in svg or "closest: step_" in svg


def test_the_command_tests_the_run_and_writes_the_report(lab):
    tmp, run = lab

    result = runner.invoke(
        robots_app,
        [
            "watch",
            str(run),
            "--robot",
            "stick-biped",
            "--against",
            "stand",
            "--once",
            "--out",
            str(tmp / "out"),
        ],
    )

    text = " ".join(result.stdout.split())
    assert result.exit_code == 0, result.stdout
    assert "which checkpoint to keep" in text and "Keep step_" in text
    history = json.loads((tmp / "out" / "history.json").read_text(encoding="utf-8"))
    assert len(history["checkpoints"]) == 3
    assert (
        runner.invoke(
            robots_app,
            ["watch", str(tmp / "no"), "--robot", "stick-biped", "--against", "stand", "--once"],
        ).exit_code
        == 2
    )


def test_a_run_that_exports_over_one_file_gets_a_column_per_save(lab):
    """mjlab's velocity runner rewrites <run>/<run>.onnx at every save: each version is new content
    at the same path, named after the newest checkpoint beside it."""
    tmp, _ = lab
    run = tmp / "logs" / "mjlab" / "2026-12-06_chart"
    run.mkdir(parents=True)
    onnx = run / "2026-12-06_chart.onnx"
    for iteration, bias in ((50, [0.0] * 6), (100, [0.2, 0, 0, 0.2, 0, 0])):
        (run / f"model_{iteration}.pt").write_bytes(b"checkpoint")
        _policy(onnx, bias, 1_000_000 + iteration)
        history = watch(run, "stick_biped", tmp / "out", against="stand", once=True)

    assert [row["label"] for row in history["checkpoints"]] == ["2026-12-06_chart", "step_00100"]


def test_a_case_that_got_worse_is_saved_as_a_test_that_reruns(lab):
    from creature_lab.robots.recipe import read_test, run_test

    tmp, run = lab
    history = watch(run, "stick_biped", tmp / "out", against="stand", once=True)

    saved = sorted((tmp / "out" / "regressions").glob("*.test.json"))
    assert [p.name for p in saved] == ["a-motor-at-30.test.json"]
    test = read_test(saved[0])
    assert "first worse at step_300" in test.name and test.reference.policy == "stand"
    lean = history["checkpoints"][2]["key"]
    assert run_test(test, lean).status == "regression"
    assert "regressions/a-motor-at-30.test.json" in (tmp / "out" / "report.md").read_text("utf-8")
