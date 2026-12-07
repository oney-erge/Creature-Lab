"""The release smoke's comparison: do three systems give the same answer?"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "compare_verdicts.py"
spec = importlib.util.spec_from_file_location("compare_verdicts", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _verdict(system, *, sample="regression", g1="fixed", walked=4.2, fell=4.6, fall_time=4.56):
    return {
        "os": system,
        "sample_status": sample,
        "g1_status": g1,
        "g1": {
            "candidate": {"outcome": "walked", "distance_m": walked, "fall_time_s": None},
            "reference": {"outcome": "fell", "distance_m": fell, "fall_time_s": fall_time},
        },
    }


def _write(folder, *verdicts):
    for verdict in verdicts:
        sub = folder / f"verdict-{verdict['os']}"
        sub.mkdir(parents=True)
        (sub / "verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
    return folder


def test_three_systems_that_agree_within_a_physics_wobble_pass(tmp_path):
    _write(
        tmp_path,
        _verdict("Linux"),
        _verdict("macOS", walked=4.3, fall_time=4.62),
        _verdict("Windows", walked=4.1, fall_time=4.5),
    )

    verdicts = module.load(tmp_path)

    assert module.disagreements(verdicts, 0.5, 0.3) == []
    assert "| Linux | ? s | regression | fixed |" in module.table(verdicts)


def test_a_flipped_status_or_outcome_or_a_big_move_is_named_with_both_systems(tmp_path):
    _write(
        tmp_path,
        _verdict("Linux"),
        _verdict("macOS", g1="regression"),  # the decision flipped
        _verdict("Windows", walked=5.4, fall_time=5.2),  # too far, a fall too late
    )

    problems = module.disagreements(module.load(tmp_path), 0.5, 0.3)

    text = "\n".join(problems)
    assert "g1_status: Linux says 'fixed', macOS says 'regression'" in text
    assert "g1 candidate distance: Linux 4.2 m, Windows 5.4 m" in text
    assert "g1 reference fall time" in text


def test_a_fall_is_compared_by_its_time_not_where_the_body_slid(tmp_path):
    # 0.7.0's release smoke: the same fall at 4.56 s ended 2.659, 2.874 and 3.264 m along.
    _write(
        tmp_path,
        _verdict("Linux", fell=2.874),
        _verdict("macOS", fell=3.264),
        _verdict("Windows", fell=2.659),
    )

    assert module.disagreements(module.load(tmp_path), 0.5, 0.3) == []


def test_every_pair_of_systems_is_compared_not_each_with_the_first(tmp_path):
    _write(
        tmp_path,
        _verdict("Linux", walked=4.2),
        _verdict("macOS", walked=4.6),  # 0.4 m from Linux
        _verdict("Windows", walked=3.9),  # 0.3 m from Linux, 0.7 m from macOS
    )

    problems = module.disagreements(module.load(tmp_path), 0.5, 0.3)

    assert problems == ["g1 candidate distance: Windows 3.9 m, macOS 4.6 m"]


def test_the_command_exits_0_1_or_2(tmp_path, capsys):
    ok = _write(tmp_path / "ok", _verdict("Linux"), _verdict("Windows"))
    bad = _write(tmp_path / "bad", _verdict("Linux"), _verdict("Windows", sample="pass"))

    import sys

    def run(folder):
        old = sys.argv
        sys.argv = ["compare_verdicts", str(folder)]
        try:
            return module.main()
        finally:
            sys.argv = old

    assert run(ok) == 0
    assert run(bad) == 1
    assert run(tmp_path / "missing") == 2
