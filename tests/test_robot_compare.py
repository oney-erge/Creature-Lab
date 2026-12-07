"""Comparing check-ups and drawing the robustness card: saved results only, no simulator."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest
from robot_helpers import saved_checkup
from typer.testing import CliRunner

from creature_lab.robots.card import card_svg, claim, markdown, write_card
from creature_lab.robots.cli import robots_app
from creature_lab.robots.compare import (
    CompareError,
    compare_checkups,
    compare_folders,
    find_checkup,
    fisher_exact,
    write_json,
)
from creature_lab.robots.types import Scenario

runner = CliRunner()


@pytest.fixture
def good(tmp_path):
    """A policy that falls at 3 N but always gets back up."""
    folder = tmp_path / "good"
    return saved_checkup(folder, "velstand", stays_down=False), folder


@pytest.fixture
def bad(tmp_path):
    """The same robot with a policy that stays on the floor after most 3 N shoves."""
    folder = tmp_path / "bad"
    return saved_checkup(folder, "alpha_walking", stays_down=True), folder


def test_identical_results_do_not_regress(good):
    checkup, _ = good

    comparison = compare_checkups(checkup, checkup)

    assert not comparison.regressed and not comparison.improvements
    assert comparison.summary().startswith("No change")
    assert comparison.skipped == []


def test_a_policy_that_stays_down_more_often_regressed(good, bad):
    comparison = compare_checkups(good[0], bad[0])

    assert comparison.regressed
    worse = {change.label for change in comparison.regressions}
    assert "3 N shove" in worse
    assert "1 N shove" not in worse  # 1 N: 7 up + 1 got up before, 8 up after, so better
    assert comparison.summary().startswith(("Regressed", "Mixed"))


def test_the_other_direction_is_mixed_because_getting_up_costs_something_at_1_n(good, bad):
    """The policy that gets up falls once at 1 N (cost 1) where the other never falls (cost 0)."""
    comparison = compare_checkups(bad[0], good[0])

    assert [c.label for c in comparison.improvements] == ["3 N shove"]
    assert [c.label for c in comparison.regressions] == ["1 N shove"]
    assert comparison.summary().startswith("Mixed")


def test_a_clear_improvement_reads_as_one(good):
    checkup, _ = good
    worse_row = checkup.shoves[1].model_copy(update={"stayed_up": 3, "got_up": 4, "stayed_down": 1})
    worse = checkup.model_copy(update={"shoves": [checkup.shoves[0], worse_row]})

    comparison = compare_checkups(worse, checkup)

    assert not comparison.regressed
    assert comparison.summary().startswith("Improved")


def test_a_shove_that_leaves_the_robot_down_costs_more_than_one_it_recovers_from(good):
    checkup, _ = good
    worse_row = checkup.shoves[1].model_copy(update={"stayed_up": 3, "got_up": 4, "stayed_down": 1})
    variant = checkup.model_copy(update={"shoves": [checkup.shoves[0], worse_row]})

    strict = compare_checkups(checkup, variant)
    lenient = compare_checkups(checkup, variant, tolerance=2)

    assert [c.label for c in strict.regressions] == ["3 N shove"]  # cost 5 -> 6
    assert not lenient.regressed  # within the tolerance


def test_a_test_that_passed_and_now_falls_is_a_regression(good):
    checkup, _ = good
    passed = checkup.conditions[0].model_copy(update={"passed": True})
    before = checkup.model_copy(update={"conditions": [passed]})
    after = checkup

    comparison = compare_checkups(before, after)

    assert [c.label for c in comparison.regressions] == ["Floor grip at 0.15× normal"]
    assert compare_checkups(after, before).improvements[0].kind == "condition"


def test_strengths_only_one_side_ran_are_listed_not_compared(good):
    checkup, _ = good
    shorter = checkup.model_copy(update={"shoves": checkup.shoves[:1]})

    comparison = compare_checkups(checkup, shorter)

    assert comparison.skipped == ["3 N shove"]
    assert not comparison.regressed


def test_different_robots_cannot_be_compared(tmp_path, good):
    other = saved_checkup(tmp_path / "g1", "motion", stays_down=True, robot="unitree_g1")
    with pytest.raises(CompareError, match="different robots"):
        compare_checkups(good[0], other)


def test_finding_a_checkup_folder(tmp_path, good, bad):
    _, good_folder = good
    root = tmp_path / "root"
    saved_checkup(root / "velstand", "velstand", stays_down=False)
    saved_checkup(root / "alpha_walking", "alpha_walking", stays_down=True)

    assert find_checkup(good_folder) == good_folder  # the folder itself
    assert find_checkup(root, "alpha_walking") == root / "alpha_walking"
    with pytest.raises(CompareError, match="several policies"):
        find_checkup(root)
    with pytest.raises(CompareError, match="no policy 'nope'"):
        find_checkup(root, "nope")
    with pytest.raises(CompareError, match="no check-up results"):
        find_checkup(tmp_path / "empty")


def test_comparing_folders_writes_json_and_markdown(good, bad, tmp_path):
    comparison = compare_folders(good[1], bad[1])

    path = write_json(comparison, tmp_path / "out" / "compare.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["regressed"] is True and payload["summary"].startswith(("Regressed", "Mixed"))
    assert payload["schema_id"] == "creature-lab.robot-compare/2"
    assert payload["status"] == "regression"

    table = comparison.to_markdown()
    assert "| 3 N shove |" in table and "**worse**" in table
    assert "microduck" in table.splitlines()[0]


def test_the_compare_command_can_fail_a_build(good, bad, tmp_path):
    out = tmp_path / "report"
    args = ["compare", str(good[1]), str(bad[1]), "--json", str(out / "c.json")]
    args += ["--markdown", str(out / "c.md")]

    plain = runner.invoke(robots_app, args)
    strict = runner.invoke(robots_app, [*args, "--fail-on-regression"])
    clean = runner.invoke(
        robots_app, ["compare", str(good[1]), str(good[1]), "--fail-on-regression"]
    )

    assert plain.exit_code == 0, plain.stdout
    assert strict.exit_code == 1  # worse, and asked to fail
    assert clean.exit_code == 0 and "No change" in clean.stdout
    # A Windows pipe's encoding (Rich swaps its own box lines there, not the words).
    title = next(line for line in plain.stdout.splitlines() if "->" in line)
    title.strip().encode("cp1252")
    assert (out / "c.json").is_file() and "worse" in (out / "c.md").read_text(encoding="utf-8")


def test_the_compare_command_explains_a_missing_folder(tmp_path, good):
    result = runner.invoke(robots_app, ["compare", str(tmp_path / "nope"), str(good[1])])
    assert result.exit_code == 2 and "no check-up results" in result.stdout


# ---- a comparison that can be trusted (Phase 8.1) --------------------------------------------


def test_a_different_commanded_speed_is_inconclusive_not_no_change(good):
    """Saved results at 0.6 and 1.2 m/s used to read "No change": the speed was never compared."""
    checkup, _ = good
    faster = checkup.model_copy(update={"command": 1.2})

    comparison = compare_checkups(checkup.model_copy(update={"command": 0.6}), faster)

    assert comparison.status == "inconclusive" and not comparison.regressed
    assert "commanded speed differs (0.6 and 1.2 m/s)" in comparison.summary()
    assert "No change" not in comparison.summary()


def test_a_check_up_from_before_the_inputs_were_recorded_says_to_rerun_it(good):
    checkup, _ = good
    old = checkup.model_copy(update={"inputs": None})

    blocked = compare_checkups(old, checkup)
    allowed = compare_checkups(old, checkup, allow_legacy=True)

    assert blocked.status == "inconclusive" and "rerun it with this version" in blocked.summary()
    assert allowed.status == "pass" and allowed.notes


def test_a_changed_model_or_simulator(good):
    checkup, _ = good
    other = checkup.inputs.model_copy(update={"robot_sha256": "1" * 64})
    newer = checkup.inputs.model_copy(update={"mujoco": "4.2.0"})

    model = compare_checkups(checkup, checkup.model_copy(update={"inputs": other}))
    simulator = compare_checkups(checkup, checkup.model_copy(update={"inputs": newer}))

    assert model.status == "inconclusive" and "model file differs" in model.blockers[0]
    assert simulator.status == "pass" and "Simulator versions differ" in simulator.notes[0]


def test_another_timing_start_or_rule_version_is_not_the_same_test(good):
    checkup, _ = good
    base = checkup.inputs.model_copy(
        update={
            "control_hz": 50.0,
            "physics_dt_s": 0.005,
            "initial_state_sha256": "a" * 64,
            "rule_version": 1,
        }
    )
    before = checkup.model_copy(update={"inputs": base})

    def after(**change):
        return checkup.model_copy(update={"inputs": base.model_copy(update=change)})

    timing = compare_checkups(before, after(physics_dt_s=0.002))
    start = compare_checkups(before, after(initial_state_sha256="b" * 64))
    rules = compare_checkups(before, after(rule_version=2))
    unrecorded = compare_checkups(before, after(control_hz=None, initial_state_sha256=None))

    assert timing.status == "inconclusive"
    assert "50 Hz control, 5 ms physics steps" in timing.blockers[0]
    assert start.status == "inconclusive" and "starts from a different pose" in start.blockers[0]
    assert rules.status == "inconclusive" and "version 1 and 2" in rules.blockers[0]
    assert unrecorded.status == "pass"  # nothing is said about what one side did not record


def test_a_stall_is_neither_a_walk_nor_a_fall(good):
    checkup, _ = good
    stalled_baseline = checkup.baseline.model_copy(update={"stalled": True, "distance_m": 0.4})
    stalled = checkup.model_copy(update={"baseline": stalled_baseline})

    comparison = compare_checkups(checkup, stalled)

    change = comparison.changes[0]
    assert change.before.startswith("walked") and change.after == "stalled at 0.4 m"
    assert change.verdict == "worse" and comparison.status == "regression"


def _condition(checkup, outcome, distance):
    """The grip test of ``checkup`` ending as ``outcome`` after ``distance`` metres."""
    analysis = checkup.conditions[0].analysis.model_copy(
        update={
            "outcome": "walked" if outcome != "fell" else "fell_and_stayed_down",
            "stalled": outcome == "stalled",
        }
    )
    condition = checkup.conditions[0].model_copy(
        update={"passed": outcome == "walked", "distance_m": distance, "analysis": analysis}
    )
    return checkup.model_copy(update={"conditions": [condition]})


def test_ending_worse_but_going_farther_is_inconclusive_with_both_measurements(good):
    """The 30% ankle: one policy crawled 0.96 m and passed, the other went 2.45 m and stopped."""
    checkup, _ = good
    crawled = _condition(checkup, "walked", 0.96)
    stopped = _condition(checkup, "stalled", 2.45)

    forward = compare_checkups(crawled, stopped)
    backward = compare_checkups(stopped, crawled)
    plain = compare_checkups(crawled, _condition(checkup, "fell", 0.5))

    change = forward.changes[-1]
    assert (change.before, change.after) == ("walked 1.0 m", "stalled at 2.5 m")
    assert change.verdict == "inconclusive" and "2.5 m against 1.0 m" in change.note
    assert forward.status == "inconclusive" and not forward.regressed
    assert backward.changes[-1].verdict == "inconclusive"
    assert plain.changes[-1].verdict == "worse"  # falling is never excused


def test_weakening_a_different_motor_is_not_the_same_test(good):
    checkup, _ = good
    weak = checkup.conditions[0].model_copy(update={"key": "damage_weak_30"})
    left = checkup.model_copy(
        update={
            "conditions": [weak],
            "inputs": checkup.inputs.model_copy(update={"weak_joint": "left_knee"}),
        }
    )
    right = left.model_copy(
        update={
            "conditions": [weak.model_copy(update={"passed": True})],
            "inputs": checkup.inputs.model_copy(update={"weak_joint": "right_ankle"}),
        }
    )

    comparison = compare_checkups(left, right)

    assert comparison.changes[-1].verdict == "inconclusive"
    assert "left_knee and right_ankle" in comparison.changes[-1].note
    assert not comparison.regressed and not comparison.improvements


def test_cases_only_one_side_ran_make_the_comparison_inconclusive(good):
    checkup, _ = good
    shorter = checkup.model_copy(update={"shoves": checkup.shoves[:1]})

    assert compare_checkups(checkup, shorter).status == "inconclusive"
    # A regression is still a regression when some cases were missing.
    worse = shorter.model_copy(
        update={"baseline": checkup.baseline.model_copy(update={"outcome": "fell_and_stayed_down"})}
    )
    assert compare_checkups(checkup, worse).status == "regression"


def test_exact_test_on_the_g1_shove_counts():
    """7 of 8 against 3 of 8 can be chance; 12 of 24 against 3 of 24 is not."""
    assert fisher_exact(3, 8, 7, 8) == pytest.approx(0.119, abs=0.001)
    assert fisher_exact(3, 24, 12, 24) == pytest.approx(0.0114, abs=0.0005)
    assert fisher_exact(5, 8, 5, 8) == 1.0


def test_the_note_on_a_shove_row_carries_the_exact_test(good, bad):
    comparison = compare_checkups(good[0], bad[0])

    shove = next(c for c in comparison.changes if c.label == "3 N shove")
    assert "3/8 up before, 1/8 after; p = " in shove.note
    assert "p = " in comparison.to_markdown()


def test_the_compare_command_has_distinct_exit_codes_for_ci(good, bad, tmp_path):
    same = ["compare", str(good[1]), str(good[1]), "--fail-on-regression"]
    other = tmp_path / "faster"
    other.mkdir()
    faster = good[0].model_copy(update={"command": 1.2})
    (other / "checkup.json").write_text(faster.model_dump_json(indent=2), encoding="utf-8")

    assert runner.invoke(robots_app, same).exit_code == 0
    assert (
        runner.invoke(
            robots_app, ["compare", str(good[1]), str(bad[1]), "--fail-on-regression"]
        ).exit_code
        == 1
    )
    unfair = runner.invoke(
        robots_app, ["compare", str(good[1]), str(other), "--fail-on-regression"]
    )
    assert unfair.exit_code == 3 and "commanded speed differs" in " ".join(unfair.stdout.split())
    assert runner.invoke(robots_app, ["compare", str(tmp_path / "x"), str(good[1])]).exit_code == 2


def test_every_policy_meets_the_same_random_shoves():
    """The seed comes from the case: not the policy, the techniques or the title."""
    kwargs = {"robot": "unitree_g1", "push_n": 300.0}
    a = Scenario(policy="standard", **kwargs).with_case_seed()
    b = Scenario(policy="shoved", title="other", **kwargs).with_case_seed()
    stronger = Scenario(policy="standard", robot="unitree_g1", push_n=400.0).with_case_seed()

    assert a.seed == b.seed != stronger.seed
    assert a.digest() != b.digest()  # the runs themselves are still told apart
    # A scenario with no seed hashes exactly as it did before the field existed.
    assert (
        Scenario(policy="standard", **kwargs).digest()
        == a.model_copy(update={"seed": None}).digest()
    )


def test_a_saved_check_up_from_schema_1_still_reads(good):
    checkup, folder = good
    data = json.loads((folder / "checkup.json").read_text(encoding="utf-8"))
    data.pop("inputs")
    data["schema_id"] = "creature-lab.robot-checkup/1"
    (folder / "checkup.json").write_text(json.dumps(data), encoding="utf-8")

    from creature_lab.robots.checkup import read_checkup

    assert read_checkup(folder).inputs is None


def test_front_and_back_shoves_are_compared_by_direction_and_leave_the_ladder_alone(good):
    checkup, _ = good
    from creature_lab.robots.checkup import ShoveRow

    def along(direction, up, down):
        return ShoveRow(
            force_n=3,
            total=4,
            stayed_up=up,
            got_up=4 - up - down,
            stayed_down=down,
            direction=direction,
        )

    before = checkup.model_copy(update={"direction_shoves": [along("forward", 4, 0)]})
    after = checkup.model_copy(update={"direction_shoves": [along("forward", 1, 3)]})

    comparison = compare_checkups(before, after)

    assert [c.label for c in comparison.regressions] == ["3 N forward shove"]
    # The ladder's headline number does not move with them.
    assert before.never_falls_up_to_n == checkup.never_falls_up_to_n
    # A direction only one side tested is listed, not compared.
    assert compare_checkups(checkup, before).skipped == ["3 N forward shove"]


# ---- the robustness card ------------------------------------------------------------------------


def test_the_card_is_valid_svg_that_says_what_it_measured(good):
    checkup, _ = good

    svg = card_svg(checkup)

    root = ET.fromstring(svg)  # well-formed
    text = " ".join(root.itertext())
    assert root.tag.endswith("svg")
    assert "Microduck" in text and "Walk + get-up policy" in text
    assert "simulation" in text.lower() and "Pollen Robotics" in text  # credit and honesty
    assert "1 N" in text and "3 N" in text
    assert svg.count("<rect") > 16  # a coloured cell per simulated shove


def test_the_claim_names_the_limits_and_the_counts(good, bad):
    standing = claim(good[0])
    floor = claim(bad[0])

    assert "Microduck" in standing and "Walk + get-up policy" in standing
    assert "fell even at 1 N" in standing
    assert "never stayed on the floor in any test" in standing  # it always gets back up
    assert "10 of 16 simulated shoves ended standing and 0 left it on the floor" in standing
    assert "never fell up to 1 N; never stayed on the floor up to 1 N" in floor
    assert "9 of 16 simulated shoves ended standing and 7 left it on the floor" in floor


def test_markdown_embeds_the_picture_only_when_asked(good):
    checkup, _ = good
    assert "![" not in markdown(checkup)
    assert "![Robustness card for microduck / velstand](card.svg)" in markdown(checkup, "card.svg")


def test_the_card_command_writes_the_svg_and_prints_the_claim(good, tmp_path):
    target = tmp_path / "cards" / "duck.svg"

    result = runner.invoke(robots_app, ["card", str(good[1]), "--out", str(target)])

    assert result.exit_code == 0, result.stdout
    assert target.is_file() and ET.parse(target).getroot().tag.endswith("svg")
    assert "Paste this into your README" in result.stdout
    assert "![Robustness card for microduck / velstand](duck.svg)" in result.stdout
    assert write_card(good[0], tmp_path / "again.svg").is_file()


def test_the_card_command_explains_a_missing_folder(tmp_path):
    result = runner.invoke(robots_app, ["card", str(tmp_path / "nope")])
    assert result.exit_code == 2 and "no check-up results" in result.stdout


def test_an_old_check_up_message_names_the_way_out(good):
    checkup, _ = good

    comparison = compare_checkups(checkup.model_copy(update={"inputs": None}), checkup)

    assert "--allow-legacy" in comparison.summary()


def test_a_random_disturbance_draws_the_same_numbers_under_every_policy_and_technique():
    """Plan 8.1's acceptance: a random disturbance generates the same scheduled inputs across
    checkpoints. The plug-ins' random numbers come from _seed(scenario, ...)."""
    from creature_lab.robots.plugins import _seed
    from creature_lab.robots.types import PluginUse

    case = {"robot": "unitree_g1", "push_n": 300.0, "disturbances": [PluginUse(name="gust")]}
    one = Scenario(policy="standard", **case).with_case_seed()
    other = Scenario(
        policy="shoved", techniques=[PluginUse(name="smooth_actions")], title="x", **case
    ).with_case_seed()

    assert (_seed(one, 1000).random(16) == _seed(other, 1000).random(16)).all()
    # Before the case seed, the numbers followed the policy too (kept for old saved scenarios).
    legacy = [s.model_copy(update={"seed": None}) for s in (one, other)]
    assert not (_seed(legacy[0], 1000).random(16) == _seed(legacy[1], 1000).random(16)).all()
