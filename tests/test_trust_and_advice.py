"""Telling a real change from chance (repeats, more shoves, p-values, --alpha), and what a
check-up's failures suggest changing in training."""

from __future__ import annotations

import json

import pytest
from robot_helpers import saved_checkup
from typer.testing import CliRunner

from creature_lab.robots.advice import FRAMEWORKS, mass_from_runs, train_next
from creature_lab.robots.cli import robots_app
from creature_lab.robots.compare import compare_checkups
from creature_lab.robots.types import Scenario

runner = CliRunner()


@pytest.fixture
def good(tmp_path):
    return saved_checkup(tmp_path / "good", "velstand", stays_down=False)


@pytest.fixture
def bad(tmp_path):
    return saved_checkup(tmp_path / "bad", "alpha_walking", stays_down=True)


def _grip(checkup, *, passed: bool, passes: int | None = None, runs: int = 1):
    condition = checkup.conditions[0]
    analysis = condition.analysis.model_copy(
        update={"outcome": "walked" if passed else "fell_and_stayed_down"}
    )
    changed = condition.model_copy(
        update={"passed": passed, "analysis": analysis, "passes": passes, "runs": runs}
    )
    return checkup.model_copy(update={"conditions": [changed]})


def test_a_shove_row_carries_its_p_value_and_says_when_it_is_within_noise(good, bad):
    comparison = compare_checkups(good, bad)
    row = next(c for c in comparison.changes if c.label == "3 N shove")
    assert row.p_value is not None and row.p_value >= 0.05
    assert "within noise" in row.note
    assert "Beyond chance (p < 0.05)" in comparison.summary()


def test_a_single_run_change_says_so_and_alpha_calls_it_inconclusive(good):
    before, after = _grip(good, passed=True), _grip(good, passed=False)

    plain = compare_checkups(before, after)
    grip = next(c for c in plain.changes if c.kind == "condition")
    assert grip.verdict == "worse" and "one run each" in grip.note

    strict = compare_checkups(before, after, alpha=0.05)
    grip = next(c for c in strict.changes if c.kind == "condition")
    assert grip.verdict == "inconclusive" and "--repeats" in grip.note
    assert "rest on one run each" in strict.summary()


def test_repeated_tests_are_judged_on_their_counts(good):
    clear = compare_checkups(
        _grip(good, passed=True, passes=5, runs=5), _grip(good, passed=False, passes=0, runs=5)
    )
    change = next(c for c in clear.changes if c.kind == "condition")
    assert change.verdict == "worse" and change.p_value < 0.05
    assert change.before.endswith("5/5 passed") and change.after.endswith("0/5 passed")

    noise = compare_checkups(
        _grip(good, passed=True, passes=5, runs=5),
        _grip(good, passed=True, passes=4, runs=5),
        alpha=0.05,
    )
    change = next(c for c in noise.changes if c.kind == "condition")
    assert change.verdict == "same" and "within noise" in change.note


def test_a_repeat_starts_elsewhere_but_the_nominal_run_hashes_as_before():
    nominal = Scenario(robot="g1", policy="p")
    again = nominal.model_copy(update={"start_noise_rad": 0.05, "repeat": 1})
    assert nominal.digest() == Scenario(robot="g1", policy="p").digest()
    assert again.digest() != nominal.digest()
    assert again.case_seed() != nominal.case_seed()


def test_train_next_turns_failures_into_training_changes(bad):
    checkup = bad.model_copy(update={"mass_kg": 0.8})
    advice = {item.key: item for item in train_next(checkup)}

    assert {"shoves", "grip"} <= set(advice)
    shoves = advice["shoves"]
    assert "3 N" in shoves.evidence and "0.8 kg" in shoves.evidence and "m/s" in shoves.evidence
    assert "held 0.1 to 0.3 s" in shoves.change  # a held push, as the check-up's shove is
    assert set(shoves.settings) == set(FRAMEWORKS)
    assert "apply_body_impulse" in shoves.settings["mjlab"]
    assert "max_push_vel_xy" in shoves.settings["legged_gym"]
    grip = advice["grip"]
    assert "0.15×" in grip.evidence and "friction_range" in grip.settings["legged_gym"]


def test_train_next_starts_with_the_plain_walk_when_that_fails(bad):
    baseline = bad.baseline.model_copy(update={"outcome": "fell_and_stayed_down"})
    advice = train_next(bad.model_copy(update={"baseline": baseline}))
    assert [item.key for item in advice] == ["baseline"]


def test_the_mass_of_an_older_check_up_comes_from_its_baseline_run(tmp_path, bad):
    folder = tmp_path / "bad"
    meta = folder / "runs" / "baseline" / "robot_run.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    data.setdefault("provenance", {})["mass_kg"] = 0.81
    meta.write_text(json.dumps(data), encoding="utf-8")
    assert mass_from_runs(folder) == pytest.approx(0.81)


def test_the_train_next_command_prints_one_framework(tmp_path, bad):
    result = runner.invoke(
        robots_app, ["train-next", str(tmp_path / "bad"), "--framework", "mjlab"]
    )
    assert result.exit_code == 0, result.output
    assert "Held pushes in training" in result.output
    assert "mjlab:" in result.output and "legged_gym:" not in result.output
