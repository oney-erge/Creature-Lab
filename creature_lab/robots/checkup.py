"""The robot check-up: a fixed set of tests that shows where a policy breaks, and why."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from creature_lab import VERSION
from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.analysis import RunAnalysis, analyze, joint_text, speed_recovery
from creature_lab.robots.catalog import CheckupLevels, RobotInfo, robot_info
from creature_lab.robots.terrain import course
from creature_lab.robots.terrain import key as terrain_key
from creature_lab.robots.terrain import label as terrain_label
from creature_lab.robots.tracking import LABELS as MANEUVERS
from creature_lab.robots.tracking import Tracking, measure_tracking
from creature_lab.robots.types import PluginUse, RobotRun, Scenario
from creature_lab.schema.base import StrictModel

#: Shoves per strength, spread evenly across one stride (alternating sides).
SHOVE_PHASES = 8
#: Shoves per strength from the front and from behind, across one stride, at two of the strengths.
DIRECTION_PHASES = 4
#: How far a repeat's start is moved (``--repeats``): every joint up to this many radians.
START_NOISE_RAD = 0.05
#: The directions besides the side: where the force points, in degrees (0 is the way it walks).
DIRECTIONS = {"forward": 0.0, "backward": 180.0}
#: Shares of its torque the weakened motor keeps, and the command delays tried (ms).
WEAK_STRENGTHS = (0.6, 0.3)
DELAYS_MS = (20.0, 40.0, 60.0)


def weak_joint(baseline: RobotRun) -> str | None:
    """The joint the damage test weakens: the one that works hardest in the baseline walk (the
    highest 95th-percentile share of its torque limit), where a failing motor matters most."""
    if not baseline.joint_names or baseline.load.size == 0:
        return None
    effort = np.percentile(np.abs(baseline.load), 95, axis=0)
    return baseline.joint_names[int(np.argmax(effort))]


def tested_levels(robot: str) -> CheckupLevels:
    """The shove strengths, floors, batteries and loads the check-up tries on ``robot``."""
    return robot_info(robot).levels


class ShoveRow(StrictModel):
    """Results of every shove at one strength."""

    force_n: float
    total: int
    stayed_up: int
    got_up: int
    stayed_down: int
    #: ``side`` (alternating left and right), or the way a walking robot is pushed.
    direction: Literal["side", "forward", "backward"] = "side"
    #: Seconds until the speed came back to 80% of the pre-shove pace, for each shove that left
    #: the robot on its feet and walking; the median here, and how many never got it back.
    median_recovery_s: float | None = None
    never_regained: int = 0
    #: The failing run saved for filming, if any shove at this strength made it fall.
    example_fall_run: str | None = None
    example_ok_run: str | None = None

    @property
    def survival(self) -> float:
        return self.stayed_up / self.total


class ConditionResult(StrictModel):
    key: str
    label: str
    passed: bool
    distance_m: float
    #: Distance walked relative to the baseline run.
    relative_distance: float
    analysis: RunAnalysis
    run: str
    #: How many times the test ran (``checkup --repeats``): the nominal run, then repeats from
    #: slightly different starts. ``passed``, ``distance_m`` and ``analysis`` are the nominal
    #: run's; ``passes`` counts the runs that passed.
    runs: int = 1
    passes: int | None = None
    #: For a change of command (turn, sidestep, stop and go, speed up): what was asked and done.
    tracking: Tracking | None = None

    @property
    def outcome(self) -> Literal["walked", "stalled", "fell"]:
        """What the run did, in three words: a stall is not a fall and not a walk."""
        if self.passed:  # not fell, and not stalled where the baseline kept going
            return "walked"
        return "fell" if self.analysis.fell else "stalled"


#: ``checkup.json`` before schema 2 recorded none of what makes two check-ups comparable.
SCHEMA_ID = "creature-lab.robot-checkup/2"


class CheckupInputs(StrictModel):
    """What a check-up ran with besides the policy: two check-ups compare only if these agree.

    The policy and the techniques are what is being tested, so they are not here.
    """

    #: Hash of the robot's model file (and its ``robot.toml``), so a changed model is noticed.
    robot_sha256: str | None = None
    #: The simulator the runs were made with. Another version can move a borderline result.
    mujoco: str | None = None
    #: The motor the weak-motor tests weakened (the same one for every policy compared).
    weak_joint: str | None = None
    #: Shoves per strength, and the strengths: a different ladder is a different test.
    shove_phases: int = SHOVE_PHASES
    seed_scheme: str = "case/1"
    #: The control rate and the physics step: the same policy at another timing is another test.
    control_hz: float | None = None
    physics_dt_s: float | None = None
    #: A hash of the robot's starting pose and speeds (``rollout.initial_state_hash``).
    initial_state_sha256: str | None = None
    #: The version of the rules that judge a run (a fall, a stall, a pass). None: saved before
    #: it was recorded.
    rule_version: int | None = None
    #: Runs per grip, terrain, motor and load test (``--repeats``), and how far each repeat's
    #: start was moved.
    repeats: int = 1
    start_noise_rad: float = 0.0


def robot_fingerprint(robot: str) -> str | None:
    """A hash of the robot's model file, or None when it is not on disk.

    The model only, not the pack's ``robot.toml``: a release that tidies a bundled pack's file
    must not make every saved test inconclusive. (A real change of what a policy is told shows up
    as a different result, and ``robots validate --trace`` finds it.)

    Line endings do not count: the same model checked out on Windows (CRLF) and installed from
    the package (LF) is the same robot, and a test saved on one must hold on the other."""
    from creature_lab.robots.fetch import robot_dir

    path = robot_dir(robot) / robot_info(robot).staging.model_file
    if not path.is_file():
        return None
    data = path.read_bytes()
    if path.suffix.lower() in _TEXT_MODELS:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


#: Model files that are text, whose line endings depend on how they were checked out.
_TEXT_MODELS = {".xml", ".mjcf", ".urdf", ".xacro", ".sdf"}


#: The rules that judge a run: what counts as a fall, a stall and a pass. Raise it when they change,
#: so a comparison or a saved test across the change says it is not like for like.
RULE_VERSION = 1


def timing_and_start(run) -> dict:
    """The control rate, physics step and starting-state hash a run recorded (None when it was
    made before they were recorded)."""
    meta = getattr(run, "provenance", None) or {}
    return {
        "control_hz": meta.get("control_hz"),
        "physics_dt_s": meta.get("physics_dt_s"),
        "initial_state_sha256": meta.get("initial_state_sha256"),
    }


def simulator_version() -> str | None:
    try:
        import mujoco
    except ImportError:  # reading saved results needs no simulator
        return None
    return str(mujoco.__version__)


class Checkup(StrictModel):
    """Everything a report or video needs about one robot + policy."""

    schema_id: str = SCHEMA_ID
    creature_lab: str = VERSION
    robot: str
    policy: str
    command: float
    #: None in a check-up saved before schema 2: it cannot be compared with confidence.
    inputs: CheckupInputs | None = None
    baseline: RunAnalysis
    baseline_run: str
    #: The ladder of side shoves (alternating left and right) at every strength.
    shoves: list[ShoveRow]
    #: Shoves along the robot's line of travel, forward and backward, at some strengths.
    direction_shoves: list[ShoveRow] = Field(default_factory=list)
    conditions: list[ConditionResult] = Field(default_factory=list)
    #: Sandbox plug-ins every test in this check-up ran with (none for a plain check-up).
    disturbances: list[PluginUse] = Field(default_factory=list)
    techniques: list[PluginUse] = Field(default_factory=list)
    #: The robot's total mass in the baseline run (kg): turns a shove into a change of speed.
    mass_kg: float | None = None

    @property
    def never_falls_up_to_n(self) -> float | None:
        """Strongest shove (all tested strengths up to it) that never makes the robot fall."""
        best = None
        for row in self.shoves:
            if row.stayed_up != row.total:
                break
            best = row.force_n
        return best

    @property
    def never_stays_down_up_to_n(self) -> float | None:
        """Strongest shove (and all weaker ones) it always ends up standing after."""
        best = None
        for row in self.shoves:
            if row.stayed_down:
                break
            best = row.force_n
        return best


def _save(run: RobotRun, folder: Path, name: str) -> str:
    run.save(folder / "runs" / name)
    return name


def run_checkup(
    robot: str,
    policy: str,
    out_dir: Path,
    *,
    progress: Callable[[str], None] | None = None,
    command: float | None = None,
    disturbances: Sequence[PluginUse] = (),
    techniques: Sequence[PluginUse] = (),
    weak_joint_name: str | None = None,
    phases: int = SHOVE_PHASES,
    repeats: int = 1,
) -> Checkup:
    """Run the full check-up and save its featured runs plus ``checkup.json`` under ``out_dir``.

    ``phases`` is how many side shoves each strength gets (spread across the stride; front and
    back get half as many, at least four). ``repeats`` runs every grip, terrain, motor and load
    test that many times, each repeat from a slightly different start (``start_noise_rad``), so a
    change between two check-ups can be told from chance; the nominal run comes first and is the
    one shown.

    ``disturbances`` and ``techniques`` (sandbox plug-ins) apply to every test, so the result
    compares with a plain check-up of the same policy (``robots compare``).

    The weak-motor tests weaken ``weak_joint_name``, or by default the joint this policy's own
    walk works hardest. To compare policies, give every one the same joint (the first policy's).
    Random disturbances are seeded from the case, so every policy meets the same ones.
    """
    # Here, not at import: reading a saved check-up (the report, the app's listings) must not
    # need the simulator, which pulls in MuJoCo.
    from creature_lab.robots.api import run_scenario

    info: RobotInfo = robot_info(robot)
    if info.base == "fixed":
        raise ValueError(
            f"{info.title} is bolted down (an arm), so it is not shoved over: run its holding "
            f"check instead (creature-lab robots checkup {robot} runs it)"
        )
    # A policy that only holds the robot still (the built-in "hold") is shoved, weakened and
    # loaded; terrain, late commands and slippery floors need a walk to mean anything.
    walks = info.policy(policy).walks
    levels = info.levels
    out_dir = Path(out_dir)
    speed = info.walk_command if command is None else command
    say = progress or (lambda message: None)

    sandbox = {"disturbances": list(disturbances), "techniques": list(techniques)}

    def base(**changes) -> Scenario:
        case = Scenario(robot=robot, policy=policy, command=speed, **sandbox, **changes)
        return case.with_case_seed()

    say("baseline walk" if walks else "standing still")
    baseline_run = run_scenario(base(title="Baseline walk" if walks else "Standing still"))
    baseline = analyze(baseline_run)
    baseline_name = _save(baseline_run, out_dir, "baseline")

    def shove_row(force: float, direction: str, phases: int) -> ShoveRow:
        say(f"shoves at {force:g} N" + ("" if direction == "side" else f" ({direction})"))
        outcomes = {"stayed_up": 0, "got_up": 0, "stayed_down": 0}
        example_fall = example_ok = None
        regained: list[float] = []
        never = 0
        tag = "" if direction == "side" else f"_{direction}"
        for phase in range(phases):
            if direction == "side":
                aim = {"push_side": "left" if phase % 2 == 0 else "right"}
            else:
                aim = {"push_angle_deg": DIRECTIONS[direction]}
            scenario = base(
                push_n=force,
                push_at_s=4.0 + phase * info.gait_period_s / phases,
                title=f"{force:g} N shove" + ("" if direction == "side" else f" ({direction})"),
                **aim,
            )
            run = run_scenario(scenario)
            result = analyze(run)
            if not result.fell:
                outcomes["stayed_up"] += 1
                if example_ok is None:
                    example_ok = _save(run, out_dir, f"shove_{force:g}N{tag}_ok")
                pace = speed_recovery(run) if walks else None
                if pace is not None:
                    if pace.recovery_s is None:
                        never += 1
                    else:
                        regained.append(pace.recovery_s)
            else:
                outcomes["got_up" if result.outcome == "fell_and_got_up" else "stayed_down"] += 1
                if example_fall is None:
                    example_fall = _save(run, out_dir, f"shove_{force:g}N{tag}_fall")
        return ShoveRow(
            force_n=force,
            total=phases,
            direction=direction,  # type: ignore[arg-type]
            example_fall_run=example_fall,
            example_ok_run=example_ok,
            median_recovery_s=float(np.median(regained)) if regained else None,
            never_regained=never,
            **outcomes,
        )

    if not 1 <= phases <= 64 or not 1 <= repeats <= 50:
        raise ValueError("phases is 1 to 64 and repeats 1 to 50")
    shoves = [shove_row(force, "side", phases) for force in levels.shoves_n]
    # From the front and from behind at two strengths: a robot that takes a side shove is not
    # always steady when pushed along its own line of travel. Kept apart from ``shoves`` (the
    # side ladder that the card, the report and "never falls up to" are about).
    along = [
        shove_row(force, direction, max(DIRECTION_PHASES, phases // 2))
        for direction in DIRECTIONS
        for force in levels.shoves_n[1::2]
    ]

    conditions = []

    def passes(result: RunAnalysis) -> bool:
        # Staying up is not enough: a robot stuck at the foot of a ramp did not pass it.
        # Unless going nowhere is what its own walk does (a stand-still policy).
        return not result.fell and not (result.stalled and not baseline.stalled)

    def judged(run: RobotRun) -> tuple[RunAnalysis, Tracking | None, bool]:
        result = analyze(run)
        tracking = measure_tracking(run, result.fall_time_s if result.fell else None)
        return result, tracking, tracking.passed if tracking is not None else passes(result)

    def condition(key: str, label: str, **changes) -> None:
        say(label)
        run = run_scenario(base(title=label, **changes))
        result, tracking, passed = judged(run)
        reference = baseline.distance_m or 1.0
        count = int(passed)
        for repeat in range(1, repeats):
            again = run_scenario(
                base(title=label, start_noise_rad=START_NOISE_RAD, repeat=repeat, **changes)
            )
            count += int(judged(again)[2])
        conditions.append(
            ConditionResult(
                key=key,
                label=label,
                passed=passed,
                distance_m=result.distance_m,
                relative_distance=result.distance_m / reference,
                analysis=result,
                run=_save(run, out_dir, key),
                runs=repeats,
                passes=count if repeats > 1 else None,
                tracking=tracking,
            )
        )

    for terrain in course(info.height_cm) if walks else ():
        condition(terrain_key(terrain), terrain_label(terrain), terrain=terrain)
    hardest = weak_joint_name or weak_joint(baseline_run)
    if hardest is not None:
        words = joint_text(hardest)
        for strength in WEAK_STRENGTHS:
            percent = round(100 * strength)
            condition(
                f"damage_weak_{percent}",
                f"{words[0].upper()}{words[1:]} motor at {percent}% strength",
                weak_joint=hardest,
                weak_strength=strength,
            )
    for delay in DELAYS_MS if walks else ():
        condition(
            f"damage_delay_{delay:g}ms",
            f"Commands arrive {delay:g} ms late",
            delay_ms=delay,
        )
    for grip in levels.grips if walks else ():
        condition(f"grip_{grip:g}", f"Floor grip at {grip:g}× normal", grip=grip)
    for volts in levels.batteries_v:
        condition(f"battery_{volts:g}V", f"{volts:g} V battery (7.4 V is full)", battery_v=volts)
    for kilos in levels.payloads_kg:
        condition(f"payload_{kilos:g}kg", f"Carrying {kilos:g} kg", payload_kg=kilos)
    # Real sensors are noisy and real motors give less torque the faster they turn.
    if walks and info.base == "free":
        condition("sensors_1", "Sensor noise as in training", sensor_noise=1.0)
        condition("sensors_2", "Twice the training sensor noise", sensor_noise=2.0)
        if has_motor_speeds(robot):
            force = levels.shoves_n[len(levels.shoves_n) // 2]
            condition(
                "motors_curve",
                f"Real motor limits, with a {force:g} N shove",
                motor_curve=True,
                push_n=force,
            )
    # Does it do what it is told: turn, step sideways, stop and walk on, speed up.
    for maneuver, label in MANEUVERS.items() if walks and info.base == "free" else ():
        condition(f"command_{maneuver}", label, maneuver=maneuver)

    result = Checkup(
        robot=robot,
        policy=policy,
        command=speed,
        baseline=baseline,
        baseline_run=baseline_name,
        shoves=shoves,
        direction_shoves=along,
        conditions=conditions,
        inputs=CheckupInputs(
            robot_sha256=robot_fingerprint(robot),
            mujoco=simulator_version(),
            weak_joint=hardest,
            **timing_and_start(baseline_run),
            rule_version=RULE_VERSION,
            shove_phases=phases,
            repeats=repeats,
            start_noise_rad=START_NOISE_RAD if repeats > 1 else 0.0,
        ),
        mass_kg=baseline_run.provenance.get("mass_kg"),
        **sandbox,
    )
    atomic_write_text(out_dir / "checkup.json", result.model_dump_json(indent=2) + "\n")
    return result


#: What makes two saved runs "the same test" (the app pairs runs on the same fields).
TWIN_FIELDS = (
    "sensor_noise",
    "motor_curve",
    "maneuver",
    "physics",
    "start_noise_rad",
    "repeat",
    "push_n",
    "push_side",
    "push_angle_deg",
    "push_at_s",
    "push_for_s",
    "grip",
    "battery_v",
    "payload_kg",
    "terrain",
    "weak_joint",
    "weak_strength",
    "delay_ms",
    "disturbances",
    "techniques",
)


#: What a field means when a run was saved before the field existed.
_SAVED_BEFORE = {
    "disturbances": [],
    "techniques": [],
    "start_noise_rad": 0.0,
    "repeat": 0,
    "physics": None,
    "maneuver": None,
    "sensor_noise": 0.0,
    "motor_curve": False,
}


def twin_key(scenario: dict) -> tuple[str, ...]:
    """What makes two saved runs the same test, as hashable text.

    Terrain is a dict and plug-ins are lists, so each field is compared as JSON; a run saved
    before a field existed reads as that field's "not used" value.
    """
    return tuple(
        json.dumps(scenario.get(field, _SAVED_BEFORE.get(field)), sort_keys=True)
        for field in TWIN_FIELDS
    )


def _shoves(folder: Path) -> dict[tuple, dict]:
    """The saved shove runs of one policy's results, keyed by what makes them the same test."""
    found = {}
    for meta_file in sorted((Path(folder) / "runs").glob("shove*/robot_run.json")):
        scenario = json.loads(meta_file.read_text(encoding="utf-8"))["scenario"]
        found[twin_key(scenario)] = scenario
    return found


def add_twins(folders: dict[str, Path], progress: Callable[[str], None] | None = None) -> int:
    """Run each saved shove under every other policy too, so any shove can be shown side by side.

    A check-up saves one example fall and one example of staying up per shove strength, at
    whichever moment of the stride came first, so two policies rarely share a saved shove. The
    twin is the same shove (strength, side, moment) under the other policy, saved beside its own
    runs. Returns how many runs were added.
    """
    from creature_lab.robots.api import run_scenario

    saved = {policy: _shoves(folder) for policy, folder in folders.items()}
    wanted: list[tuple[str, dict]] = []
    for policy, shoves in saved.items():
        for other, other_shoves in saved.items():
            if other == policy:
                continue
            for key, scenario in other_shoves.items():
                if key not in shoves:
                    wanted.append((policy, {**scenario, "policy": policy}))
    added = 0
    seen: set[tuple] = set()
    for policy, scenario in wanted:
        key = (policy, *twin_key(scenario))
        if key in seen:
            continue
        seen.add(key)
        if progress and added == 0:
            progress("the same shoves for every policy")
        aim = scenario.get("push_angle_deg")
        side = scenario["push_side"] if aim is None else f"{aim:g}deg"
        name = f"shove_{scenario['push_n']:g}N_{side}_{scenario['push_at_s']:.2f}s"
        _save(run_scenario(Scenario.model_validate(scenario)), Path(folders[policy]), name)
        added += 1
    return added


def has_motor_speeds(robot: str) -> bool:
    """Are the motors' top speeds known (for the torque-speed curve)?"""
    from creature_lab.robots.catalog import robot_info

    info = robot_info(robot)
    if info.key == "unitree_g1":
        return True
    if not info.pack:
        return False
    from creature_lab.robots.pack import bundled_keys, bundled_pack, load_pack

    pack = bundled_pack(info.key) if info.key in bundled_keys() else load_pack(info.folder)
    return all(joint.velocity_limit is not None for joint in pack.spec.joints.values())


def read_checkup(out_dir: Path) -> Checkup:
    return Checkup.model_validate(json.loads((Path(out_dir) / "checkup.json").read_text("utf-8")))


def planned_steps(robot: str) -> int:
    """How many progress lines a full check-up of ``robot`` prints (every policy, every test)."""
    info = robot_info(robot)
    levels = info.levels
    if info.base == "fixed":  # the holding check: holding, each load, two weak motors, sizing
        return 1 + len(levels.payloads_kg) + 2 + 1
    total = 0
    for policy in info.policies:
        shoves = len(levels.shoves_n) + len(DIRECTIONS) * len(levels.shoves_n[1::2])
        per_policy = 1 + shoves + len(levels.batteries_v) + len(levels.payloads_kg)
        realism = 2 + int(has_motor_speeds(robot))
        total += per_policy + (len(levels.grips) + len(MANEUVERS) + realism if policy.walks else 0)
    return total
