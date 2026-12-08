"""Compare two check-ups of the same robot: did a change make it more or less robust?

This reads saved ``checkup.json`` files only (no simulator), so it runs anywhere, including a CI
job that has just trained a new policy and wants to know whether it regressed.
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Literal

from creature_lab.robots.checkup import Checkup, ShoveRow, read_checkup
from creature_lab.schema.base import StrictModel

#: ``inconclusive``: the two results cannot be told apart fairly (different inputs, or one run
#: lost ground while going farther), so no one should act on it automatically.
Verdict = Literal["better", "worse", "same", "inconclusive"]
Status = Literal["pass", "regression", "inconclusive"]

#: How much farther a run must go than the other one to outweigh the worse ending it had.
_FARTHER = 1.25


def _tests(count: int) -> str:
    return f"{count} test" if count == 1 else f"{count} tests"


class CompareError(ValueError):
    """The folders cannot be compared (missing results, different robots)."""


class Change(StrictModel):
    """One test, before and after."""

    kind: Literal["baseline", "shove", "condition"]
    label: str
    before: str
    after: str
    verdict: Verdict
    #: Why the verdict is what it is, when the two columns do not say it alone.
    note: str = ""
    #: Fisher's exact test on the two counts (stayed up, or passed, out of the runs): the chance
    #: of a difference this large if nothing had changed. None for a test run once on each side.
    p_value: float | None = None


class Comparison(StrictModel):
    schema_id: str = "creature-lab.robot-compare/2"
    robot: str
    before_policy: str
    after_policy: str
    changes: list[Change]
    #: Strengths (or conditions) only one side tested; they are not compared.
    skipped: list[str]
    #: Why the two check-ups cannot be compared at all (a different speed or model, or a file
    #: from before the inputs were recorded). Nothing is concluded while there is one.
    blockers: list[str] = []
    #: Differences that do not stop the comparison but are worth knowing.
    notes: list[str] = []

    @property
    def inconclusive(self) -> list[Change]:
        return [c for c in self.changes if c.verdict == "inconclusive"]

    @property
    def status(self) -> Status:
        """``regression`` only when the comparison is fair and something got worse; ``pass`` only
        when it is fair, complete, and nothing got worse."""
        if self.blockers:
            return "inconclusive"
        if self.regressions:
            return "regression"
        if self.skipped or self.inconclusive:
            return "inconclusive"
        return "pass"

    @property
    def regressions(self) -> list[Change]:
        return [c for c in self.changes if c.verdict == "worse"]

    @property
    def improvements(self) -> list[Change]:
        return [c for c in self.changes if c.verdict == "better"]

    @property
    def regressed(self) -> bool:
        return bool(self.regressions)

    def summary(self) -> str:
        worse, better = len(self.regressions), len(self.improvements)
        unsure = len(self.inconclusive)
        same = len(self.changes) - worse - better - unsure
        if self.blockers:
            return "Inconclusive: " + "; ".join(self.blockers) + "."
        if worse and better:
            head = f"Mixed: {_tests(worse)} got worse, {better} got better"
        elif worse:
            head = f"Regressed: {_tests(worse)} got worse"
        elif better:
            head = f"Improved: {_tests(better)} got better, none got worse"
        else:
            head = "No change"
        extra = f", {unsure} inconclusive" if unsure else ""
        text = f"{head} ({same} unchanged{extra} of {len(self.changes)} compared)."
        moved = [c for c in self.changes if c.verdict in ("worse", "better")]
        if moved:
            firm = [c for c in moved if c.p_value is not None and c.p_value < ALPHA]
            single = [c for c in moved if c.p_value is None]
            text += (
                f" Beyond chance (p < {ALPHA:g}): {len(firm)} of the {len(moved)} changes"
                if len(moved) > 1
                else f" Beyond chance (p < {ALPHA:g}): {'yes' if firm else 'no'}"
            )
            if single:
                text += (
                    f"; {len(single)} rest on one run each (a check-up with --repeats 5 can "
                    "judge them)"
                )
            text += "."
        if self.status == "inconclusive":
            thin = [c for c in self.inconclusive if "in one run each" in c.note]
            unfair = len(self.skipped) + len(self.inconclusive) - len(thin)
            parts = []
            if unfair:
                parts.append(f"{unfair} case(s) could not be compared fairly")
            if thin:
                parts.append(f"{len(thin)} rest on one run each (check up both with --repeats 5)")
            text += " Inconclusive: " + "; ".join(parts) + "."
        return text

    def to_markdown(self) -> str:
        """A short table for a pull-request comment or a model card."""
        lines = [
            f"**{self.robot.replace('_', ' ')}: `{self.before_policy}` → `{self.after_policy}`**",
            "",
            f"**{self.status.capitalize()}.** {self.summary()}",
            "",
        ]
        if self.blockers:
            lines += [f"- {reason}" for reason in self.blockers] + [""]
        lines += ["| Test | Before | After | |", "| --- | --- | --- | --- |"]
        mark = {
            "better": "better",
            "worse": "**worse**",
            "same": "",
            "inconclusive": "_inconclusive_",
        }
        shown = False
        for change in self.changes:
            if change.verdict == "same":
                continue
            shown = True
            note = f" {change.note}" if change.note else ""
            lines.append(
                f"| {change.label} | {change.before} | {change.after} | "
                f"{mark[change.verdict]}{note} |"
            )
        if not shown:
            lines.append("| _nothing differs_ | | | |")
        if self.skipped:
            lines += ["", "Not compared (only one side ran them): " + ", ".join(self.skipped)]
        if self.notes:
            lines += ["", *[f"_{note}_" for note in self.notes]]
        return "\n".join(lines) + "\n"


def find_checkup(path: Path, policy: str | None = None) -> Path:
    """The folder holding ``checkup.json``: ``path`` itself, or one policy folder under it."""
    path = Path(path)
    if (path / "checkup.json").is_file():
        return path
    found = {read_checkup(f.parent).policy: f.parent for f in path.glob("*/checkup.json")}
    if not found:
        raise CompareError(f"no check-up results in {path} (expected checkup.json)")
    if policy is not None:
        if policy not in found:
            raise CompareError(f"{path} has no policy {policy!r} (found: {', '.join(found)})")
        return found[policy]
    if len(found) > 1:
        raise CompareError(
            f"{path} holds several policies ({', '.join(found)}); pick one with --policy"
        )
    return next(iter(found.values()))


def _row_cost(row: ShoveRow) -> int:
    """Staying down counts double a fall that gets back up; staying up costs nothing."""
    return row.stayed_down * 2 + row.got_up


def _row_text(row: ShoveRow) -> str:
    return f"{row.stayed_up} up, {row.got_up} got up, {row.stayed_down} stayed down"


#: The p-value below which a change is called beyond chance.
ALPHA = 0.05


def _chance(p: float) -> str:
    return f"p = {p:.2f}" + (", within noise" if p >= ALPHA else "")


def fisher_exact(up_a: int, n_a: int, up_b: int, n_b: int) -> float:
    """Two-sided exact p-value that ``up_a`` of ``n_a`` and ``up_b`` of ``n_b`` came from one rate.

    A shove row is a handful of runs; a difference of three runs in eight can be chance.
    """
    total, ups = n_a + n_b, up_a + up_b

    def probability(x: int) -> float:
        return comb(n_a, x) * comb(n_b, ups - x) / comb(total, ups)

    seen = probability(up_a)
    low, high = max(0, ups - n_b), min(ups, n_a)
    tied = seen * 1.000001  # the same probability reached by a different split
    return min(1.0, sum(p for x in range(low, high + 1) if (p := probability(x)) <= tied))


_RANK = {"walked": 0, "stalled": 1, "fell": 2}


def _outcome_text(outcome: str, distance_m: float) -> str:
    if outcome == "walked":
        if distance_m < 0.25:  # a stand-still policy, or a robot that hardly moved
            return "stayed on its feet"
        return f"walked {distance_m:.1f} m"
    if outcome == "stalled":
        return f"stalled at {distance_m:.1f} m"
    return "fell"


def _ranked(
    kind: Literal["baseline", "condition"],
    label: str,
    before: tuple[str, float],
    after: tuple[str, float],
) -> Change:
    """Walking on, stalling and falling are three different endings, in that order of badness.

    An ending that is worse but went farther than the other run's is not a regression a machine
    should call: a stalled robot that went 2.5 m and one that crawled 1 m are both hurt. Both
    measurements are shown and the verdict is ``inconclusive``.
    """
    (old, old_m), (new, new_m) = before, after
    verdict: Verdict = "same"
    note = ""
    if _RANK[new] > _RANK[old]:
        verdict = "worse"
        if new != "fell" and new_m > old_m * _FARTHER:
            verdict = "inconclusive"
            note = f"(ended worse but went farther: {new_m:.1f} m against {old_m:.1f} m)"
    elif _RANK[new] < _RANK[old]:
        verdict = "better"
        if old != "fell" and old_m > new_m * _FARTHER:
            verdict = "inconclusive"
            note = f"(ended better but went shorter: {new_m:.1f} m against {old_m:.1f} m)"
    return Change(
        kind=kind,
        label=label,
        before=_outcome_text(old, old_m),
        after=_outcome_text(new, new_m),
        verdict=verdict,
        note=note,
    )


def _baseline_outcome(checkup: Checkup) -> tuple[str, float]:
    result = checkup.baseline
    outcome = "fell" if result.fell else ("stalled" if result.stalled else "walked")
    return outcome, result.distance_m


def _blockers_and_notes(
    before: Checkup, after: Checkup, allow_legacy: bool
) -> tuple[list[str], list[str]]:
    blockers: list[str] = []
    notes: list[str] = []
    if before.inputs is None or after.inputs is None:
        if allow_legacy:
            notes.append("A check-up from before the inputs were recorded was compared as it is.")
        else:
            blockers.append(
                "a check-up from before the inputs were recorded cannot be compared fairly: "
                "rerun it with this version, or compare it as it is with --allow-legacy"
            )
    if abs(before.command - after.command) > 1e-9:
        blockers.append(
            f"the commanded speed differs ({before.command:g} and {after.command:g} m/s)"
        )
    a, b = before.inputs, after.inputs
    if a is not None and b is not None:
        if a.robot_sha256 and b.robot_sha256 and a.robot_sha256 != b.robot_sha256:
            blockers.append(
                "the robot's model file differs between the two check-ups "
                f"({a.robot_sha256[:12]} and {b.robot_sha256[:12]})"
            )
        if (
            a.control_hz
            and b.control_hz
            and (a.control_hz, a.physics_dt_s)
            != (
                b.control_hz,
                b.physics_dt_s,
            )
        ):
            blockers.append(f"the control timing differs ({_timing(a)} and {_timing(b)})")
        start_a, start_b = a.initial_state_sha256, b.initial_state_sha256
        if start_a and start_b and start_a != start_b:
            blockers.append(
                f"the robot starts from a different pose ({start_a[:12]} and {start_b[:12]})"
            )
        if a.rule_version and b.rule_version and a.rule_version != b.rule_version:
            blockers.append(
                f"the rules that judge a run differ (version {a.rule_version} and "
                f"{b.rule_version}): rerun the older check-up with this version"
            )
        if a.mujoco != b.mujoco:
            notes.append(f"Simulator versions differ ({a.mujoco} and {b.mujoco}).")
        if a.seed_scheme != b.seed_scheme:
            notes.append("Random disturbances were seeded differently.")
    if before.creature_lab != after.creature_lab:
        notes.append(f"Made with Creature Lab {before.creature_lab} and {after.creature_lab}.")
    return blockers, notes


def compare_checkups(
    before: Checkup,
    after: Checkup,
    *,
    tolerance: int = 0,
    allow_legacy: bool = False,
    alpha: float | None = None,
) -> Comparison:
    """Compare two check-ups of one robot.

    Checks first that the comparison is fair (same commanded speed, same model, inputs recorded);
    when it is not, ``blockers`` says why and ``status`` is ``inconclusive``. A shove strength
    gets worse when its cost rises by more than ``tolerance`` (a shove that leaves the robot on
    the floor costs 2, one it recovers from costs 1). A grip, battery, payload or terrain test
    has one of three endings (walked, stalled, fell) and gets worse when the ending does; run
    several times (``--repeats``), it gets worse when fewer runs pass. With ``alpha``, only a
    change beyond chance (Fisher's exact test, p below ``alpha``) is called better or worse.
    """
    if before.robot != after.robot:
        raise CompareError(f"different robots: {before.robot} and {after.robot}")
    changes: list[Change] = []
    skipped: list[str] = []
    blockers, notes = _blockers_and_notes(before, after, allow_legacy)

    changes.append(
        _ranked("baseline", "Baseline walk", _baseline_outcome(before), _baseline_outcome(after))
    )

    before_rows = {
        (row.direction, row.force_n): row for row in [*before.shoves, *before.direction_shoves]
    }
    after_rows = {
        (row.direction, row.force_n): row for row in [*after.shoves, *after.direction_shoves]
    }
    for row_key in sorted(
        before_rows.keys() | after_rows.keys(), key=lambda k: (k[0] != "side", k)
    ):
        direction, force = row_key
        name = f"{force:g} N shove" if direction == "side" else f"{force:g} N {direction} shove"
        old, new = before_rows.get(row_key), after_rows.get(row_key)
        if old is None or new is None:
            skipped.append(name)
            continue
        if old.total != new.total:
            skipped.append(f"{name} (different shove counts)")
            continue
        delta = _row_cost(new) - _row_cost(old)
        verdict: Verdict = "worse" if delta > tolerance else "better" if delta < 0 else "same"
        note = ""
        p_value = None
        if old.stayed_up != new.stayed_up:
            p_value = fisher_exact(old.stayed_up, old.total, new.stayed_up, new.total)
            note = (
                f"({old.stayed_up}/{old.total} up before, {new.stayed_up}/{new.total} after; "
                f"{_chance(p_value)})"
            )
        if old.median_recovery_s is not None and new.median_recovery_s is not None:
            if abs(new.median_recovery_s - old.median_recovery_s) >= 0.5:
                pace = (
                    f"(median speed back after {old.median_recovery_s:.1f} s, "
                    f"then {new.median_recovery_s:.1f} s)"
                )
                note = f"{note} {pace}".strip()
        changes.append(
            Change(
                kind="shove",
                label=name,
                before=_row_text(old),
                after=_row_text(new),
                verdict=verdict,
                note=note,
                p_value=p_value,
            )
        )

    before_conditions = {c.key: c for c in before.conditions}
    after_conditions = {c.key: c for c in after.conditions}
    weak_differs = (
        before.inputs is not None
        and after.inputs is not None
        and before.inputs.weak_joint != after.inputs.weak_joint
    )
    # In the check-up's own order (a set would shuffle the rows from run to run).
    for key in dict.fromkeys([*before_conditions, *after_conditions]):
        old_c, new_c = before_conditions.get(key), after_conditions.get(key)
        if old_c is None or new_c is None:
            skipped.append((old_c or new_c).label)  # type: ignore[union-attr]
            continue
        change = _ranked(
            "condition",
            new_c.label,
            (old_c.outcome, old_c.distance_m),
            (new_c.outcome, new_c.distance_m),
        )
        if old_c.tracking is not None or new_c.tracking is not None:
            change = _tracked(new_c.label, old_c, new_c)
        counted = old_c.passes is not None and new_c.passes is not None
        if counted and old_c.runs == new_c.runs:
            change = _counted(change, old_c, new_c)
        elif change.verdict in ("worse", "better"):
            change = change.model_copy(update={"note": f"{change.note} (one run each)".strip()})
        if key.startswith("damage_weak") and weak_differs:
            # Each policy weakened its own hardest-working motor: not the same test.
            assert before.inputs is not None and after.inputs is not None
            change = change.model_copy(
                update={
                    "verdict": "inconclusive",
                    "note": f"(weakened {before.inputs.weak_joint} and {after.inputs.weak_joint}: "
                    "not the same motor)",
                }
            )
        changes.append(change)

    if alpha is not None:
        changes = [_judged(change, alpha) for change in changes]
    return Comparison(
        robot=before.robot,
        before_policy=before.policy,
        after_policy=after.policy,
        changes=changes,
        skipped=sorted(skipped),
        blockers=blockers,
        notes=notes,
    )


def _tracking_text(condition) -> str:
    tracking = condition.tracking
    if condition.analysis.fell:
        return "fell"
    if tracking is None:
        return "not measured"
    if tracking.maneuver == "stop_and_go" and tracking.still_mps is not None:
        stood = "stood" if tracking.passed or tracking.share >= 0.5 else "did not stand"
        return f"{stood}, walked on at {tracking.share:.0%}"
    return f"did {tracking.share:.0%} of it"


def _tracked(label: str, old, new) -> Change:
    """A change of command (turn, sidestep, stop and go, speed up): judged on whether it did at
    least half of what it was asked, with the shares shown."""
    before, after = _tracking_text(old), _tracking_text(new)
    verdict: Verdict = "same"
    if old.passed and not new.passed:
        verdict = "worse"
    elif new.passed and not old.passed:
        verdict = "better"
    return Change(kind="condition", label=label, before=before, after=after, verdict=verdict)


def _counted(change: Change, old, new) -> Change:
    """A test run several times on each side (``checkup --repeats``) is judged on how many runs
    passed, with Fisher's exact test, rather than on the one nominal run."""
    n = old.runs
    before = f"{change.before}; {old.passes}/{n} passed"
    after = f"{change.after}; {new.passes}/{n} passed"
    if old.passes == new.passes:
        return change.model_copy(
            update={"before": before, "after": after, "verdict": "same", "note": ""}
        )
    p = fisher_exact(old.passes, n, new.passes, n)
    return change.model_copy(
        update={
            "before": before,
            "after": after,
            "verdict": "worse" if new.passes < old.passes else "better",
            "note": f"({_chance(p)})",
            "p_value": p,
        }
    )


def _judged(change: Change, alpha: float) -> Change:
    """With ``--alpha``: a change is only called when it is beyond chance. One within the noise
    counts as the same; one that rests on a single run each is inconclusive."""
    if change.verdict not in ("worse", "better"):
        return change
    if change.p_value is None:
        if change.kind == "baseline":
            return change
        return change.model_copy(
            update={
                "verdict": "inconclusive",
                "note": f"{change.verdict}, but in one run each: check up with --repeats 5 to "
                "judge it",
            }
        )
    if change.p_value >= alpha:
        return change.model_copy(
            update={"verdict": "same", "note": f"{change.verdict} {change.note}".strip()}
        )
    return change


def compare_folders(
    before: Path,
    after: Path,
    *,
    policy: str | None = None,
    before_policy: str | None = None,
    after_policy: str | None = None,
    tolerance: int = 0,
    allow_legacy: bool = False,
    alpha: float | None = None,
) -> Comparison:
    """Read two result folders and compare them (see ``find_checkup`` for the folder rules)."""
    left = read_checkup(find_checkup(before, before_policy or policy))
    right = read_checkup(find_checkup(after, after_policy or policy))
    return compare_checkups(
        left, right, tolerance=tolerance, allow_legacy=allow_legacy, alpha=alpha
    )


def write_json(comparison: Comparison, destination: Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(comparison.model_dump_json())
    payload["regressed"] = comparison.regressed
    payload["status"] = comparison.status
    payload["summary"] = comparison.summary()
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination


def _timing(inputs) -> str:
    step = f", {inputs.physics_dt_s * 1000:g} ms physics steps" if inputs.physics_dt_s else ""
    return f"{inputs.control_hz:g} Hz control{step}"
