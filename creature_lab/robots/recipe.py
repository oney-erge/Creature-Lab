"""A regression test: one case a robot was run through, and the rule that says it passed.

A failure someone found in a replay becomes a file (``save_test``): the exact disturbance, a
rule such as "stays on its feet" or "gets its speed back within 2 seconds", the robot it was made
for, and what the policy it came from did. Anyone can rerun it on another policy or checkpoint
(``run_test``) on a CPU, locally or in CI, and the answer is one of: pass, regression (the
reference passed and this one does not), or inconclusive (the robot or the inputs differ).

A recipe is data. It names plug-in disturbances the person already trusts; it never carries code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from creature_lab import VERSION
from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.analysis import RunAnalysis, analyze, speed_recovery
from creature_lab.robots.types import RobotRun, Scenario
from creature_lab.schema.base import StrictModel

SCHEMA_ID = "creature-lab.regression-test/1"
RESULT_SCHEMA_ID = "creature-lab.test-result/1"

#: Scenario fields that say what a test is (a policy and its techniques are what is tested).
_CASE_LEFT_OUT = {"robot", "policy", "techniques", "title", "seed"}

#: A walk "goes on" when it covers this share of what the command asks for in the time given.
WALKS_SHARE = 0.5


class RecipeError(ValueError):
    """The recipe or the way it was asked to run cannot work; the message says what to change."""


class Rule(StrictModel):
    """What counts as passing."""

    kind: Literal["stays_up", "walks", "recovers_speed"]
    #: ``recovers_speed``: the forward speed is back to ``share`` of its pre-shove pace for a
    #: second within ``within_s`` seconds after the shove ends.
    within_s: float = Field(default=2.0, gt=0.0, le=30.0)
    share: float = Field(default=0.8, gt=0.0, le=1.0)
    #: ``walks``: covers at least this share of the distance the command asks for, and does not
    #: stall.
    walks_share: float = Field(default=WALKS_SHARE, gt=0.0, le=1.0)

    def short(self) -> str:
        return {
            "stays_up": "stays up",
            "walks": "keeps walking",
            "recovers_speed": "recovers its speed",
        }[self.kind]

    def text(self) -> str:
        if self.kind == "stays_up":
            return "stays on its feet"
        if self.kind == "walks":
            share = 100 * self.walks_share
            return f"keeps walking (at least {share:.0f}% of the commanded distance)"
        return (
            f"is back to {100 * self.share:.0f}% of its pre-shove speed within "
            f"{self.within_s:g} s of the shove ending"
        )


class Measured(StrictModel):
    """What a run did, in numbers, whatever the rule."""

    outcome: Literal["walked", "stalled", "fell"]
    distance_m: float
    #: Seconds from the shove's end until the speed was back; None if it never was (or no shove).
    recovery_s: float | None = None
    pre_push_mps: float | None = None
    fall_time_s: float | None = None


class Reference(StrictModel):
    """The policy the test was made from, and how it did."""

    policy: str
    policy_sha256: str | None = None
    passed: bool
    measured: Measured
    creature_lab: str = VERSION
    mujoco: str | None = None


class RegressionTest(StrictModel):
    schema_id: Literal["creature-lab.regression-test/1"] = SCHEMA_ID
    name: str = Field(min_length=1, max_length=120)
    robot: str
    #: Hash of the robot's model file and pack file when the test was saved.
    robot_sha256: str | None = None
    #: The case: a scenario without its policy, techniques, title and seed.
    case: dict
    rule: Rule
    reference: Reference | None = None
    created: str = ""
    note: str = ""
    #: The control rate, physics step and starting state the case ran with (``None``: saved
    #: before they were recorded). A rerun with other ones is not the same test.
    control_hz: float | None = None
    physics_dt_s: float | None = None
    initial_state_sha256: str | None = None
    #: The version of the rules that judge a run (``checkup.RULE_VERSION``).
    rule_version: int | None = None
    #: Where anyone can watch the case: a link into a public demo (optional).
    view: str | None = Field(default=None, max_length=500, pattern=r"^https://")

    @model_validator(mode="after")
    def _case_is_a_scenario(self) -> RegressionTest:
        try:
            self.scenario("policy")
        except ValueError as error:
            raise ValueError(f"the case is not a valid scenario: {error}") from error
        return self

    def scenario(self, policy: str) -> Scenario:
        """The case under ``policy``; its random disturbances are seeded from the case alone."""
        return Scenario(robot=self.robot, policy=policy, **self.case).with_case_seed()

    def conditions(self) -> str:
        """Describe inputs separately from observed outcomes, even for a custom test name."""
        case = self.scenario("candidate")
        parts = []
        if case.push_n:
            direction = (
                case.push_side
                if case.push_angle_deg is None
                else f"{case.push_angle_deg:g} degrees"
            )
            parts.append(
                f"{case.push_n:g} N {direction} at {case.push_at_s:g} s for {case.push_for_s:g} s"
            )
        if case.terrain and case.terrain.kind == "ramp":
            parts.append(f"{case.terrain.level:g} degree ramp")
        if case.delay_ms:
            delay = f"{case.applied_delay_ms:g} ms command delay"
            if case.delay_ms != case.applied_delay_ms:
                delay += f" ({case.delay_ms:g} ms requested)"
            parts.append(delay)
        return ", ".join(parts)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2) + "\n"


# ---- judging a run ------------------------------------------------------------------------------


def measure(run: RobotRun, analysis: RunAnalysis, share: float = 0.8) -> Measured:
    outcome = "fell" if analysis.fell else ("stalled" if analysis.stalled else "walked")
    pace = speed_recovery(run, share=share)
    if analysis.fell and pace is not None:  # a robot on the floor has not got its speed back
        pace = type(pace)(pace.pre_push_mps, None)
    return Measured(
        outcome=outcome,
        distance_m=round(analysis.distance_m, 3),
        recovery_s=None if pace is None or pace.recovery_s is None else round(pace.recovery_s, 3),
        pre_push_mps=None if pace is None else round(pace.pre_push_mps, 3),
        fall_time_s=None if analysis.fall_time_s is None else round(analysis.fall_time_s, 3),
    )


def judge(rule: Rule, run: RobotRun, analysis: RunAnalysis) -> tuple[bool, Measured, str]:
    """Whether the run passes ``rule``, what it measured, and a sentence saying why."""
    measured = measure(run, analysis, rule.share)
    scenario = run.scenario
    if analysis.fell:
        when = f" {measured.fall_time_s:.1f} s into the run" if measured.fall_time_s else ""
        return False, measured, f"It fell{when}."
    if rule.kind == "stays_up":
        return True, measured, "It stayed on its feet."
    if rule.kind == "walks":
        asked = scenario.command * scenario.seconds
        needed = rule.walks_share * asked
        if analysis.stalled:
            return False, measured, f"It stalled after {measured.distance_m:.1f} m."
        if measured.distance_m < needed:
            return (
                False,
                measured,
                f"It covered {measured.distance_m:.1f} m of the {needed:.1f} m the rule needs.",
            )
        return True, measured, f"It walked {measured.distance_m:.1f} m."
    # recovers_speed
    if measured.pre_push_mps is None:
        return False, measured, "It was not walking before the shove: no speed to regain."
    if measured.recovery_s is None:
        return False, measured, "Its speed never came back."
    if measured.recovery_s > rule.within_s:
        return (
            False,
            measured,
            f"Its speed came back after {measured.recovery_s:.1f} s, later than "
            f"{rule.within_s:g} s.",
        )
    return True, measured, f"Its speed was back after {measured.recovery_s:.1f} s."


# ---- saving a test from a run -------------------------------------------------------------------


def save_test(
    run_folder: Path,
    out: Path | None = None,
    *,
    rule: str | Rule | None = None,
    name: str | None = None,
    note: str = "",
    within_s: float = 2.0,
    view: str | None = None,
) -> tuple[RegressionTest, Path | None]:
    """Make a test from a saved run (a folder with ``robot_run.json``) and write it to ``out``.

    The rule defaults to ``stays_up`` (a failure becomes "this must not fall"). The run's own
    policy becomes the reference: what it did under the case, so a rerun can say whether it is
    the same.
    """
    from creature_lab.robots.checkup import RULE_VERSION, simulator_version, timing_and_start

    folder = Path(run_folder)
    if not (folder / "robot_run.json").is_file():
        raise RecipeError(f"no robot_run.json in {folder}: give a run folder saved by a check-up")
    run = RobotRun.read(folder)
    scenario = run.scenario
    if isinstance(rule, Rule):
        chosen = rule
    else:
        kind = rule or "stays_up"
        if kind not in ("stays_up", "walks", "recovers_speed"):
            raise RecipeError(f"unknown rule {kind!r}: use stays_up, walks or recovers_speed")
        chosen = Rule(kind=kind, within_s=within_s)  # type: ignore[arg-type]
    if chosen.kind == "recovers_speed" and speed_recovery(run) is None:
        raise RecipeError(
            "this run has no shove, or the robot was not walking before it: there is no "
            "speed to recover. Pick stays_up or walks"
        )
    analysis = analyze(run)
    passed, measured, _ = judge(chosen, run, analysis)
    case = scenario.model_dump(mode="json", exclude=_CASE_LEFT_OUT, exclude_defaults=True)
    label = scenario.title or "case"
    test = RegressionTest(
        name=name or f"{_robot_title(scenario.robot)}: {label}, robot {chosen.short()}",
        robot=scenario.robot,
        robot_sha256=_fingerprint(scenario.robot),
        case=case,
        rule=chosen,
        reference=Reference(
            policy=scenario.policy,
            policy_sha256=run.provenance.get("policy_sha256"),
            passed=passed,
            measured=measured,
            mujoco=simulator_version(),
        ),
        created=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        note=note,
        **timing_and_start(run),
        rule_version=RULE_VERSION,
        view=view or None,
    )
    path = None
    if out is not None:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, test.to_json())
    return test, path


def _robot_title(robot: str) -> str:
    from creature_lab.robots.catalog import robot_info

    try:
        return robot_info(robot).title
    except KeyError:
        return robot.replace("_", " ")


def _fingerprint(robot: str) -> str | None:
    from creature_lab.robots.checkup import robot_fingerprint

    try:
        return robot_fingerprint(robot)
    except KeyError:
        return None


def read_test(path: Path) -> RegressionTest:
    path = Path(path)
    try:
        return RegressionTest.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RecipeError(f"no test file at {path}") from error
    except ValueError as error:
        raise RecipeError(f"{path.name} is not a regression test: {error}") from error


def parse_test(text: str | bytes) -> RegressionTest:
    """A test from JSON text (the app sends one); a bad file raises ``RecipeError`` with words."""
    try:
        return RegressionTest.model_validate_json(text)
    except ValueError as error:
        raise RecipeError(_not_a_test(text, error)) from error


def _not_a_test(text: str, error: ValueError) -> str:
    """Why a file is not a regression test, in a sentence (not the validator's dump)."""
    import json

    try:
        data = json.loads(text)
    except ValueError:
        return "That file is not a regression test: it is not JSON."
    if not isinstance(data, dict) or not str(data.get("schema_id", "")).startswith(
        "creature-lab.regression-test/"
    ):
        return (
            "That file is not a Creature Lab regression test. Save one from a replay with Save as "
            "regression test, or with creature-lab robots save-test."
        )
    problems = getattr(error, "errors", lambda: [])()
    fields = sorted({str(p["loc"][0]) for p in problems if p.get("loc")})
    unknown = sorted({str(p["loc"][0]) for p in problems if p.get("type") == "extra_forbidden"})
    if unknown:
        return (
            f"This test has fields this Creature Lab does not know ({', '.join(unknown)}): it was "
            "probably saved by a newer version. Upgrade Creature Lab to run it."
        )
    return f"This regression test is damaged: check {', '.join(fields) or 'its contents'}."


# ---- running a test -----------------------------------------------------------------------------


@dataclass
class Attempt:
    """One policy under the test."""

    policy: str
    passed: bool
    measured: Measured
    why: str
    run_folder: Path | None = None
    analysis: RunAnalysis | None = field(default=None, repr=False)
    #: The run's control timing and starting state (``checkup.timing_and_start``).
    setup: dict = field(default_factory=dict, repr=False)


Status = Literal["pass", "fail", "regression", "fixed", "still_failing", "inconclusive"]


@dataclass
class CaseResult:
    test: RegressionTest
    candidate: Attempt | None
    #: The policy the candidate is compared with: rerun, or the test's recorded reference.
    reference: Attempt | None
    reference_rerun: bool
    status: Status
    reasons: list[str]
    physics_results: dict[str, bool] = field(default_factory=dict)

    def details(self) -> list[str]:
        lines = []
        if conditions := self.test.conditions():
            lines.append(f"Conditions: {conditions}.")
        if self.physics_results and self.candidate:
            from creature_lab.robots.physics import VARIANTS

            changed = [
                VARIANTS[k] for k, ok in self.physics_results.items() if ok != self.candidate.passed
            ]
            lines.append(
                "Candidate verdict changed with " + ", ".join(changed) + "."
                if changed
                else "Candidate verdict held under all tested physics settings."
            )
        return lines

    @property
    def exit_code(self) -> int:
        """For CI: 0 pass or fixed, 1 fail, regression or still failing, 3 inconclusive."""
        if self.status == "inconclusive":
            return 3
        return 1 if self.status in ("fail", "regression", "still_failing") else 0

    def summary(self) -> str:
        t = self.test
        head = {
            "pass": "Passed",
            "fail": "Failed",
            "regression": "Regression",
            "fixed": "Fixed",
            "still_failing": "Still failing",
            "inconclusive": "Inconclusive",
        }[self.status]
        lines = [f"{head}: {t.name}", *self.details()]
        if self.candidate is not None:
            lines.append(f"  {self.candidate.policy}: {self.candidate.why}")
        if self.reference is not None:
            how = "rerun" if self.reference_rerun else "recorded"
            lines.append(f"  {self.reference.policy} ({how}): {self.reference.why}")
        lines += [f"  {reason}" for reason in self.reasons]
        if t.view:
            lines.append(f"  Watch the case: {t.view}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        def attempt(item: Attempt | None) -> dict | None:
            if item is None:
                return None
            return {
                "policy": item.policy,
                "passed": item.passed,
                "why": item.why,
                "measured": item.measured.model_dump(mode="json"),
                "run": None if item.run_folder is None else str(item.run_folder),
            }

        return {
            "schema_id": RESULT_SCHEMA_ID,
            "creature_lab": VERSION,
            "status": self.status,
            "exit_code": self.exit_code,
            "test": self.test.name,
            "case": self.test.case,
            "applied_delay_ms": self.test.scenario("candidate").applied_delay_ms,
            "physics_results": self.physics_results,
            "robot": self.test.robot,
            "rule": self.test.rule.text(),
            "candidate": attempt(self.candidate),
            "reference": attempt(self.reference),
            "reference_rerun": self.reference_rerun,
            "reasons": self.reasons,
            "view": self.test.view,
        }

    def to_markdown(self) -> str:
        """A short block for a pull-request comment or a CI job summary."""
        icon = {
            "pass": "✅",
            "fixed": "✅",
            "fail": "❌",
            "regression": "❌",
            "still_failing": "⚠️",
            "inconclusive": "❔",
        }[self.status]
        lines = [
            f"### {icon} {self.status.replace('_', ' ').capitalize()}: {self.test.name}",
            "",
            f"Rule: the robot {self.test.rule.text()}.",
            *self.details(),
            "",
            "| Policy | Result | What happened |",
            "| --- | --- | --- |",
        ]
        for item, label in ((self.candidate, ""), (self.reference, " (reference)")):
            if item is not None:
                mark = "pass" if item.passed else "**fail**"
                lines.append(f"| `{item.policy}`{label} | {mark} | {item.why} |")
        lines += ["", *[f"- {reason}" for reason in self.reasons]]
        if self.test.view:
            lines += ["", f"[Watch the case]({self.test.view})"]
        lines.append("\n_Simulation, not hardware._")
        return "\n".join(lines) + "\n"


def _attempt(
    test: RegressionTest, policy: str, out_dir: Path | None, *, rerun: bool = True
) -> Attempt:
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.fetch import is_installed

    info = robot_info(test.robot)
    if policy not in {p.key for p in info.policies}:
        raise RecipeError(
            f"{info.title} has no policy {policy!r}: choose one of "
            f"{', '.join(p.key for p in info.policies)}, or add your file with "
            f"`creature-lab robots checkpoint add {test.robot} FILE`"
        )
    if not is_installed(test.robot):
        raise RecipeError(
            f"{info.title} is not downloaded: run `creature-lab robots fetch {test.robot}`"
        )
    from creature_lab.robots.checkpoints import checkpoints as added
    from creature_lab.robots.checkpoints import health

    entry = added(test.robot).get(policy)
    if entry is not None:
        state, words = health(entry)
        if state != "ok":
            raise RecipeError(
                f"checkpoint {policy}: {words}. Add it again: "
                f"creature-lab robots checkpoint add {test.robot} FILE --key {policy} --replace"
            )
    folder = None if out_dir is None else Path(out_dir) / policy
    scenario = test.scenario(policy)
    try:
        run = run_scenario(scenario, save_to=folder)
    except KeyError as error:  # an unknown plug-in
        raise RecipeError(f"the test needs something that is not loaded: {error}") from error
    analysis = analyze(run)
    passed, measured, why = judge(test.rule, run, analysis)
    from creature_lab.robots.checkup import timing_and_start

    return Attempt(policy, passed, measured, why, folder, analysis, timing_and_start(run))


def _recorded(test: RegressionTest) -> Attempt | None:
    ref = test.reference
    if ref is None:
        return None
    return Attempt(ref.policy, ref.passed, ref.measured, _what_it_did(ref.measured))


def _what_it_did(measured: Measured) -> str:
    """A saved result in a sentence, as a rerun would say it."""
    if measured.outcome == "fell":
        when = f" {measured.fall_time_s:.1f} s into the run" if measured.fall_time_s else ""
        return f"It fell{when}."
    if measured.outcome == "stalled":
        return f"It stayed up but stopped moving at {measured.distance_m:.1f} m."
    if abs(measured.distance_m) < 0.25:  # a stand-still policy, or one that hardly moved
        return "It stayed on its feet."
    return f"It stayed on its feet and went {measured.distance_m:.1f} m."


def run_test(
    test: RegressionTest,
    policy: str,
    *,
    against: str | None = None,
    rerun_reference: bool = False,
    check_physics: bool = False,
    out_dir: Path | None = None,
) -> CaseResult:
    """Run ``test`` on ``policy``.

    With ``against`` (another policy of the robot) both run, and a regression is the reference
    passing where ``policy`` does not. Without it the test's recorded reference is the comparison
    (``rerun_reference`` runs the reference policy again to check it still does the same). The
    result is ``inconclusive``, with the reasons, when the robot's model differs from the one the
    test was made with, or a rerun reference no longer does what it did.
    """
    from creature_lab.robots.checkup import robot_fingerprint

    reasons: list[str] = []
    try:
        installed = robot_fingerprint(test.robot)
    except KeyError as error:
        raise RecipeError(f"no robot {test.robot!r}: add it, or fetch it") from error
    unsure = False
    if test.robot_sha256 and installed and test.robot_sha256 != installed:
        unsure = True
        reasons.append(
            "The robot's model file is not the one this test was made with (the test's "
            f"{test.robot_sha256[:12]}, here {installed[:12]}), so a result here says nothing "
            "about the original failure."
        )
    candidate = _attempt(test, policy, out_dir)
    for words in _setup_differences(test, candidate.setup):
        unsure = True
        reasons.append(words)

    reference: Attempt | None = None
    rerun = False
    if against is not None:
        reference = _attempt(test, against, out_dir)
        rerun = True
    elif test.reference is not None:
        if rerun_reference:
            reference = _attempt(test, test.reference.policy, out_dir)
            rerun = True
            was = test.reference
            same = reference.passed == was.passed
            if not same or reference.measured.outcome != was.measured.outcome:
                unsure = True
                reasons.append(
                    f"{was.policy} did not do what it did when the test was saved "
                    f"({was.measured.outcome}, now {reference.measured.outcome}): the "
                    "simulator or the setup differs."
                )
        else:
            reference = _recorded(test)

    if unsure:
        status: Status = "inconclusive"
    elif reference is None:  # no policy to compare with: the rule alone decides
        status = "pass" if candidate.passed else "fail"
    elif candidate.passed:
        status = "pass" if reference.passed else "fixed"
    elif reference.passed:
        status = "regression"
    else:
        status = "still_failing"
    result = CaseResult(test, candidate, reference, rerun, status, reasons)
    if check_physics and not unsure:
        from creature_lab.robots.api import run_scenario
        from creature_lab.robots.physics import VARIANTS

        # Keep the original seed and rule. These extra runs never replace the CI verdict.
        scenario = test.scenario(policy)
        for name in VARIANTS:
            if name != scenario.physics:
                run = run_scenario(scenario.model_copy(update={"physics": name}))
                result.physics_results[name] = judge(test.rule, run, analyze(run))[0]
    return result


def _setup_differences(test: RegressionTest, setup: dict) -> list[str]:
    """Why a rerun is not the saved case: another control timing, starting state or rule set.
    Nothing is said about what the test did not record."""
    from creature_lab.robots.checkup import RULE_VERSION

    found = []
    if (
        test.control_hz
        and setup.get("control_hz")
        and (
            (test.control_hz, test.physics_dt_s) != (setup["control_hz"], setup.get("physics_dt_s"))
        )
    ):
        found.append(
            f"The control timing differs from the saved case ({test.control_hz:g} Hz with "
            f"{(test.physics_dt_s or 0) * 1000:g} ms steps, here {setup['control_hz']:g} Hz with "
            f"{(setup.get('physics_dt_s') or 0) * 1000:g} ms)."
        )
    start = setup.get("initial_state_sha256")
    if test.initial_state_sha256 and start and test.initial_state_sha256 != start:
        found.append(
            "The robot starts from another pose than in the saved case (the test's "
            f"{test.initial_state_sha256[:12]}, here {start[:12]}): check the pack's default "
            "joint angles."
        )
    if test.rule_version and test.rule_version != RULE_VERSION:
        found.append(
            f"The test was judged by version {test.rule_version} of the rules, this Creature Lab "
            f"uses version {RULE_VERSION}: save it again from a new run."
        )
    return found


def write_result(result: CaseResult, out_dir: Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "result.json", json.dumps(result.to_dict(), indent=2) + "\n")
    atomic_write_text(out / "summary.md", result.to_markdown())
    return out / "result.json"


def badge_svg(result: CaseResult) -> str:
    """A small README badge: 'creature lab | pass' (green), 'regression' (red), 'inconclusive'."""
    word = {
        "pass": ("pass", "#2e7d32"),
        "fixed": ("fixed", "#2e7d32"),
        "fail": ("fail", "#c62828"),
        "regression": ("regression", "#c62828"),
        "still_failing": ("still failing", "#ef6c00"),
        "inconclusive": ("inconclusive", "#757575"),
    }[result.status]
    label, value = "crash test", word[0]
    left, right = 8 * len(label) + 14, 8 * len(value) + 14
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + right}" height="20" '
        f'role="img" aria-label="{label}: {value}">'
        f'<rect width="{left}" height="20" fill="#555"/>'
        f'<rect x="{left}" width="{right}" height="20" fill="{word[1]}"/>'
        '<g fill="#fff" font-family="Verdana,DejaVu Sans,sans-serif" font-size="11" '
        'text-anchor="middle">'
        f'<text x="{left / 2}" y="14">{label}</text>'
        f'<text x="{left + right / 2}" y="14">{value}</text></g></svg>\n'
    )
