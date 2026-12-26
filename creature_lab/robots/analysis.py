"""Explain a robot run: did it fall, when, and what the recorded evidence says about why."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field

from creature_lab.robots.catalog import robot_info
from creature_lab.robots.terrain import Terrain, layout, length_text, obstacle, phrase
from creature_lab.robots.types import CONTROL_HZ, RobotRun
from creature_lab.schema.base import StrictModel

#: Trunk tilt past 60 degrees (``upright`` below 0.5) counts as a fall.
FALL_UPRIGHT = 0.5
#: Upright above this for half a second counts as back on its feet.
RECOVERED_UPRIGHT = 0.9
_RECOVERED_HOLD_S = 0.5
#: Look-back window before a fall used for the cause evidence.
_LOOKBACK_S = 0.8
#: Median contact-point slide (m/s) in the look-back window above which feet were slipping.
SLIP_MEDIAN_MPS = 0.05
#: A servo at this fraction of its torque limit is saturated.
SATURATED_LOAD = 0.95
_GRAVITY = 9.81
#: On terrain, how far before the robot starts to tip a caught foot or a missed stone still
#: counts as the start of the fall.
_TERRAIN_LOOKBACK_S = 1.0
#: A push on the side or edge of a step this large (a fraction of body weight) is a caught foot.
EDGE_WEIGHT_FRACTION = 0.25
#: A foot this far down into the pit (a fraction of its depth) went into a gap between stones.
_GAP_DEPTH_FRACTION = 0.15

Cause = Literal[
    "slipped",
    "pushed",
    "servos_saturated",
    "tripped",
    "missed_footing",
    "slope",
    "weak_motor",
    "delay",
    "unclear",
    # Explained by a sandbox fall rule (``plugins.apply_fall_rules``) when the built-in rules
    # could not; the rule's own sentence is the cause text.
    "custom",
]

#: Each cause in a few plain words, for a label beside a run; the cause text explains it.
CAUSE_WORDS: dict[str, str] = {
    "slipped": "Foot slid",
    "pushed": "Pushed over",
    "servos_saturated": "Motors at their limit",
    "tripped": "Tripped",
    "missed_footing": "Missed its footing",
    "slope": "Slope too steep",
    "weak_motor": "Weak motor gave way",
    "delay": "Commands came late",
}


def cause_words(cause: str | None) -> str | None:
    """The cause as a short label ("Foot slid"); None when the robot did not fall, the signals
    name no one cause, or a sandbox fall rule explained it (its own sentence says it better)."""
    return CAUSE_WORDS.get(cause) if cause else None


class Evidence(StrictModel):
    label: str
    value: str
    detail: str


class RunAnalysis(StrictModel):
    """The plain-language verdict for one run, with the numbers behind it."""

    outcome: Literal["walked", "fell_and_got_up", "fell"]
    verdict: str
    fall_time_s: float | None = None
    tilt_start_s: float | None = None
    recovered_time_s: float | None = None
    distance_m: float
    peak_tilt_deg: float
    cause: Cause | None = None
    cause_text: str | None = None
    #: Smallest gap (cm) between the extrapolated balance point and the feet; negative = outside.
    min_balance_margin_cm: float | None = None
    min_balance_margin_s: float | None = None
    slide_median_mps: float | None = None
    saturated_fraction: float | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    #: Stayed on its feet but stopped making headway (see ``stopped_making_headway``).
    stalled: bool = False

    @property
    def fell(self) -> bool:
        return self.outcome != "walked"


def _signed_distance_to_hull(point: np.ndarray, hull: np.ndarray) -> float:
    """Metres from ``point`` to a convex outline: positive inside, negative outside."""
    count = len(hull)
    if count == 0:
        return math.nan
    if count == 1:
        return -float(np.hypot(*(point - hull[0])))
    closest = math.inf
    for index in range(count):
        a, b = hull[index], hull[(index + 1) % count]
        edge = b - a
        length2 = float(edge @ edge)
        t = 0.0 if length2 == 0 else float(np.clip(((point - a) @ edge) / length2, 0.0, 1.0))
        closest = min(closest, float(np.hypot(*(point - (a + t * edge)))))
    if count == 2:
        return -closest
    inside = all(
        (hull[(i + 1) % count][0] - hull[i][0]) * (point[1] - hull[i][1])
        - (hull[(i + 1) % count][1] - hull[i][1]) * (point[0] - hull[i][0])
        >= 0
        for i in range(count)
    )
    return closest if inside else -closest


def extrapolated_com(run: RobotRun) -> np.ndarray:
    """Per frame: (x, y) of the extrapolated centre of mass, ``x + v / sqrt(g / h)`` (Hof 2005)."""
    height = np.maximum(run.com[:, 2], 0.05)
    omega = np.sqrt(_GRAVITY / height)
    return run.com[:, :2] + run.com_vel[:, :2] / omega[:, None]


def balance_margin_cm(run: RobotRun) -> np.ndarray:
    """Per frame: gap (cm) between the extrapolated centre of mass and the feet.

    The extrapolated centre of mass (Hof 2005) is where the body is heading if it keeps
    moving as it is: ``x + v / sqrt(g / h)``. While it stays over the feet the robot can
    keep standing; once it passes the edge, the next step has to catch it. NaN while no foot
    touches the floor.
    """
    margin = np.full(len(run), np.nan)
    heading = extrapolated_com(run)
    for frame in range(len(run)):
        outline = run.support[frame]
        outline = outline[~np.isnan(outline[:, 0])]
        if len(outline) == 0:
            continue
        margin[frame] = 100.0 * _signed_distance_to_hull(heading[frame], outline)
    return margin


#: A run that stays up has stopped making headway when its last two seconds cover less than this
#: share of its best two seconds. Walking runs keep most of their pace to the end (in the G1 and
#: Microduck check-ups, at least 45%, even carrying 10 kg or on ice); a robot pressing against the
#: foot of a ramp, or stepping in place on late commands, keeps under a quarter of it.
STALL_SHARE = 0.25
_STALL_WINDOW_S = 2.0


def stopped_making_headway(run: RobotRun) -> bool:
    """It hardly moved at all, or its last two seconds of walking went nowhere."""
    x = run.trunk_pos[:, 0] - run.trunk_pos[0, 0]
    if x[-1] < 0.25:
        return True
    step = float(run.time[1] - run.time[0]) if len(run.time) > 1 else 0.0
    window = int(round(_STALL_WINDOW_S / step)) if step > 0 else 0
    if window <= 0 or len(x) <= 2 * window:
        return False
    best = float(np.max(x[window:] - x[:-window]))
    last = float(x[-1] - x[-1 - window])
    return best > 0 and last < STALL_SHARE * best


@dataclass(frozen=True)
class SpeedRecovery:
    """How a walk took a shove: the pace before it, and when the pace came back."""

    pre_push_mps: float
    #: Seconds from the end of the shove until the forward speed was back to ``share`` of its
    #: pre-shove value and stayed there, or None if it never was.
    recovery_s: float | None


#: A walk has its speed back when it holds this share of the pre-shove pace for a second.
RECOVERY_SHARE = 0.8
_RECOVERY_HOLD_S = 1.0
_RECOVERY_LEAD_S = 1.5
_RECOVERY_SMOOTH_S = 0.5
#: Below this pace the robot was not walking, and "back to speed" means nothing.
_MIN_PACE_MPS = 0.1


def speed_recovery(run: RobotRun, *, share: float = RECOVERY_SHARE) -> SpeedRecovery | None:
    """When the forward speed came back after the shove, or None if the run had no walk to resume.

    The pre-shove pace is the mean forward speed over the 1.5 s before the shove. The speed is
    smoothed over half a second (a stride bobs the trunk), and it is "back" once it holds
    ``share`` of that pace for a second. A run that fell has not recovered; the caller decides
    what that means.
    """
    scenario = run.scenario
    if scenario.push_n <= 0 or scenario.push_at_s >= scenario.seconds or len(run.time) < 4:
        return None
    step = float(run.time[1] - run.time[0])
    window = max(1, int(round(_RECOVERY_SMOOTH_S / step)))
    x = run.trunk_pos[:, 0]
    # Forward speed over each window, assigned to the window's end.
    speed = np.full(len(x), np.nan)
    speed[window:] = (x[window:] - x[:-window]) / (window * step)
    before = (run.time >= scenario.push_at_s - _RECOVERY_LEAD_S) & (run.time < scenario.push_at_s)
    pace = np.nanmean(speed[before]) if np.any(~np.isnan(speed[before])) else float("nan")
    if not np.isfinite(pace) or pace < _MIN_PACE_MPS:
        return None
    after = float(scenario.push_at_s + scenario.push_for_s)
    hold = max(1, int(round(_RECOVERY_HOLD_S / step)))
    fast = (speed >= share * pace) & (run.time >= after)
    for index in np.flatnonzero(fast):
        if index + hold <= len(fast) and fast[index : index + hold].all():
            return SpeedRecovery(float(pace), float(run.time[index] - after))
    return SpeedRecovery(float(pace), None)


def _where_it_stopped(terrain: Terrain, distance: float, height_m: float) -> str:
    """Where on a course a robot stopped, inside a sentence: "at the foot of the 24° ramp"."""
    at_start = distance < terrain.start_m + 0.3 * height_m
    level = length_text(terrain.level)
    places = {
        "stairs": (f"at the first {level} step", f"partway over the stairs with {level} steps"),
        "ramp": (
            f"at the foot of the {terrain.level:g}° ramp",
            f"partway up the {terrain.level:g}° ramp",
        ),
        "rough": ("at the edge of the rough ground", "partway over the rough ground"),
        "stones": ("at the edge of the stepping stones", "partway across the stepping stones"),
    }
    first, partway = places[terrain.kind]
    return first if at_start else partway


def analyze(run: RobotRun) -> RunAnalysis:
    """The verdict for a run: the built-in rules, then any sandbox plug-ins and fall rules."""
    result = _analyze_builtin(run)
    scenario = run.scenario
    if scenario.disturbances or scenario.techniques:
        used = [*scenario.disturbances, *scenario.techniques]
        result.evidence.append(
            Evidence(
                label="Sandbox plug-ins",
                value=f"{len(used)} in use",
                detail=", ".join(item.text() for item in used),
            )
        )
    from creature_lab.robots.plugins import apply_fall_rules

    result = apply_fall_rules(run, result)
    if result.fell and result.cause == "unclear" and scenario.disturbances:
        names = ", ".join(item.name for item in scenario.disturbances)
        plural = "s" if len(scenario.disturbances) > 1 else ""
        result = result.model_copy(
            update={
                "cause": "custom",
                "cause_text": (
                    "The built-in rules see no shove, slip or overloaded motor, so look at the "
                    f"sandbox disturbance{plural} acting on it: {names}."
                ),
            }
        )
    return result


def _analyze_builtin(run: RobotRun) -> RunAnalysis:
    scenario = run.scenario
    info = robot_info(scenario.robot)
    policy = info.policy(scenario.policy)
    time = run.time
    upright = run.upright
    tilt_deg = np.degrees(np.arccos(np.clip(upright, -1.0, 1.0)))
    distance = float(run.trunk_pos[-1, 0] - run.trunk_pos[0, 0])
    fallen = np.flatnonzero(upright < FALL_UPRIGHT)
    # A shove timed after the run ended never happened.
    pushed = scenario.push_n > 0 and scenario.push_at_s < scenario.seconds
    shove = f"{scenario.push_n:g} N {scenario.push_word} shove"
    push_window = (scenario.push_at_s, scenario.push_at_s + scenario.push_for_s)

    if len(fallen) == 0:
        margin = balance_margin_cm(run)
        evidence = []
        # A shove's story is whether it stayed up; everything else is also whether it got anywhere.
        stalled = not pushed and stopped_making_headway(run)
        verdict = (
            f"Walked {distance:.1f} m without falling."
            if distance >= 0.25
            else "Stayed on its feet without making headway."
        )
        if not policy.walks:  # it only holds its pose: standing still is the job
            stalled = False
            verdict = "Stood still on its feet." if distance < 0.25 else verdict
        if scenario.maneuver is not None:
            # Told to turn, step sideways or stop: headway is not the job (tracking.py judges it).
            stalled = False
            verdict = "Stayed on its feet through the change of command."
        if scenario.terrain is not None and distance >= 0.25:
            verdict = f"Walked {distance:.1f} m {phrase(scenario.terrain)} without falling."
        if stalled and distance >= 0.25:
            # It "walked 0.7 m up a ramp" it never reached: say where it stopped instead.
            verdict = (
                f"Stopped {_where_it_stopped(scenario.terrain, distance, info.height_cm / 100.0)} "
                f"after {distance:.1f} m and made no more headway, still on its feet."
                if scenario.terrain is not None
                else f"Stopped making headway after {distance:.1f} m, still on its feet."
            )
        if scenario.weak_joint is not None:
            verdict = verdict.rstrip(".") + (
                f", with the {joint_text(scenario.weak_joint)} motor at "
                f"{100 * scenario.weak_strength:.0f}% strength."
            )
        if scenario.applied_delay_ms > 0:
            verdict = verdict.rstrip(".") + f", with a {scenario.applied_delay_ms:g} ms delay."
        if pushed:
            peak = float(tilt_deg[time >= push_window[0]].max())
            went_on = f"kept walking ({distance:.1f} m)" if policy.walks else "stayed on its feet"
            verdict = (
                f"Took a {shove} at {scenario.push_at_s:.1f} s, leaned {peak:.0f}° and {went_on}."
            )
            evidence.append(
                Evidence(
                    label="Peak lean after the shove",
                    value=f"{peak:.0f}°",
                    detail="Fall counts as past 60°.",
                )
            )
        return RunAnalysis(
            outcome="walked",
            verdict=verdict,
            stalled=stalled,
            distance_m=distance,
            peak_tilt_deg=float(tilt_deg.max()),
            min_balance_margin_cm=_nanmin(margin),
            min_balance_margin_s=_argnanmin_time(margin, time),
            evidence=evidence,
        )

    fall_index = int(fallen[0])
    fall_time = float(time[fall_index])
    upright_before = np.flatnonzero(upright[:fall_index] >= 0.95)
    tilt_start = float(time[upright_before[-1]]) if len(upright_before) else 0.0
    recovered_time = _recovered_time(run, fall_index)

    window = (time >= fall_time - _LOOKBACK_S) & (time <= fall_time)
    margin = balance_margin_cm(run)
    if pushed:
        # The shove's own effect: worst gap between the end of the shove and 0.3 s later.
        reach = np.flatnonzero((time >= push_window[0]) & (time <= push_window[1] + 0.3))
    else:
        reach = np.flatnonzero(window)
    min_margin = _nanmin(margin[reach])
    min_margin_time = _argnanmin_time(margin[reach], time[reach])
    slide = run.slide_speed[window]
    slide_median = float(np.median(slide)) if len(slide) else 0.0
    saturated = float(np.mean(np.abs(run.load[window]).max(axis=1) >= SATURATED_LOAD))
    weak_saturated = None
    if scenario.weak_joint is not None and scenario.weak_joint in run.joint_names:
        column = run.joint_names.index(scenario.weak_joint)
        weak_saturated = float(np.mean(np.abs(run.load[window, column]) >= SATURATED_LOAD))
    push_near = pushed and (fall_time - 1.5) <= push_window[1] and fall_time >= push_window[0]
    # On a floor with its normal grip, feet sliding while a shove carries the balance point outside
    # them are part of being shoved over, not the cause: the shove is blamed. On a slippery floor,
    # or with the balance point still over the feet, sliding stays the cause.
    shoved_over = push_near and scenario.grip >= 1.0 and min_margin is not None and min_margin < 0

    evidence = [
        Evidence(
            label="Tilt passed 60°",
            value=f"{fall_time:.2f} s",
            detail=f"The trunk was last upright at {tilt_start:.2f} s.",
        ),
        Evidence(
            label="Feet slide on the floor",
            value=f"{slide_median:.2f} m/s",
            detail=f"Median speed of the touching points in the 0.8 s before the fall; "
            f"planted feet read under {SLIP_MEDIAN_MPS:.2f}.",
        ),
        Evidence(
            label="Motors at their torque limit",
            value=f"{100 * saturated:.0f}% of the time",
            detail="Share of the same 0.8 s with any motor at 95% or more of its limit.",
        ),
    ]
    if min_margin is not None:
        where = "outside" if min_margin < 0 else "inside"
        evidence.insert(
            1,
            Evidence(
                label="Balance point vs feet",
                value=f"{abs(min_margin):.1f} cm {where}",
                detail=(
                    f"Worst gap {'just after the shove' if pushed else 'before the fall'}, at "
                    f"{min_margin_time:.2f} s: where the body is heading if nothing changes, "
                    "measured against the outline of the feet."
                ),
            ),
        )

    terrain_cause = (
        _terrain_cause(run, scenario.terrain, tilt_start, fall_time)
        if scenario.terrain is not None
        else None
    )
    if weak_saturated is not None:
        evidence.insert(
            1,
            Evidence(
                label="Weak motor at its limit",
                value=f"{100 * weak_saturated:.0f}% of the time",
                detail=f"The {joint_text(scenario.weak_joint or '')} motor, at "
                f"{100 * scenario.weak_strength:.0f}% of its strength, in the 0.8 s before the "
                "fall.",
            ),
        )
    if terrain_cause is not None:
        cause: Cause = terrain_cause[0]
        cause_text = terrain_cause[1]
        evidence.insert(1, terrain_cause[2])
    elif scenario.terrain is not None and scenario.terrain.kind == "ramp" and not push_near:
        cause = "slope"
        slid = (
            f"the feet slid (median {slide_median:.2f} m/s while falling) and "
            if slide_median > SLIP_MEDIAN_MPS
            else ""
        )
        cause_text = (
            f"On the {scenario.terrain.level:g}° slope {slid}its steps did not keep its weight "
            "over its feet; nothing caught a foot and nothing pushed it."
        )
    elif weak_saturated is not None and weak_saturated >= 0.3 and not push_near:
        cause = "weak_motor"
        cause_text = (
            f"The {joint_text(scenario.weak_joint or '')} motor, down to "
            f"{100 * scenario.weak_strength:.0f}% of its strength, was at its limit for "
            f"{100 * weak_saturated:.0f}% of the last 0.8 s, so the leg could not hold the body "
            "where the policy wanted it."
        )
    elif scenario.applied_delay_ms > 0 and scenario.grip >= 1.0 and not push_near:
        cause = "delay"
        slid = (
            f" Its feet slid (median {slide_median:.2f} m/s) as its balance went."
            if slide_median > SLIP_MEDIAN_MPS
            else ""
        )
        cause_text = (
            f"Commands arrived {scenario.applied_delay_ms:g} ms late, so each correction "
            "landed after the moment it was meant for. Nothing pushed it and the floor had its "
            f"normal grip.{slid}"
        )
    elif slide_median > SLIP_MEDIAN_MPS and not shoved_over:
        cause = "slipped"
        cause_text = (
            f"The feet slid on the floor (median {slide_median:.2f} m/s while falling) at "
            f"{scenario.grip:g}× normal grip, so they could not push the body back under itself."
        )
    elif push_near:
        cause = "pushed"
        if min_margin is None:
            effect = "was followed by a fall without a measurable support area"
        elif min_margin < 0:
            effect = f"moved the balance point {abs(min_margin):.1f} cm outside the feet"
        else:
            effect = "was followed by a fall despite the balance point staying over the feet"
        slid = (
            f" Its feet slid (median {slide_median:.2f} m/s) as it went."
            if slide_median > SLIP_MEDIAN_MPS
            else ""
        )
        cause_text = (
            f"A {shove} at {scenario.push_at_s:.1f} s {effect}, "
            f"and no step caught it in time.{slid}"
        )
    elif saturated >= 0.3:
        cause = "servos_saturated"
        cause_text = (
            f"The motors sat at their torque limit for {100 * saturated:.0f}% of the last "
            f"0.8 s ({scenario.battery_v:g} V battery), so they could not hold the pose."
        )
    else:
        cause = "unclear"
        # Say what was ruled out, and only that: a shove long before the fall still happened, and
        # with motors that lose torque at speed, headroom against the stall torque proves little.
        motors = (
            "its motors lose torque as they speed up in this run"
            if getattr(scenario, "motor_curve", False)
            else "the motors had headroom"
        )
        shoved = (
            f"the {shove} at {scenario.push_at_s:.1f} s came "
            f"{fall_time - scenario.push_at_s:.1f} s before the fall"
            if pushed and fall_time > scenario.push_at_s
            else "nothing pushed the robot"
        )
        cause_text = (
            f"The recorded signals do not point to one cause: the feet were planted, {motors} "
            f"and {shoved}."
        )

    if recovered_time is not None:
        outcome: Literal["walked", "fell_and_got_up", "fell"] = "fell_and_got_up"
        verdict = f"Fell at {fall_time:.1f} s and was back on its feet at {recovered_time:.1f} s."
    else:
        outcome = "fell"
        if not policy.gets_up:
            # Not the title in a sentence: "Holds its pose" and a run's file name read badly.
            stay = (
                " A robot that only holds its pose cannot get back up."
                if getattr(policy, "builtin", None) == "hold"
                else " This policy has no get-up behaviour in our tests."
            )
        elif cause == "slipped":
            stay = " This policy can get up on a normal floor, but the feet had no grip."
        else:
            stay = ""
        verdict = f"Fell at {fall_time:.1f} s and stayed down.{stay}"
    return RunAnalysis(
        outcome=outcome,
        verdict=verdict,
        fall_time_s=fall_time,
        tilt_start_s=tilt_start,
        recovered_time_s=recovered_time,
        distance_m=distance,
        peak_tilt_deg=float(tilt_deg.max()),
        cause=cause,
        cause_text=cause_text,
        min_balance_margin_cm=min_margin,
        min_balance_margin_s=min_margin_time,
        slide_median_mps=slide_median,
        saturated_fraction=saturated,
        evidence=evidence,
    )


def joint_text(name: str) -> str:
    """A joint's name as words: "left_knee_joint" -> "left knee"."""
    words = name.removesuffix("_joint").replace("_", " ").strip()
    return words or name


def _terrain_cause(
    run: RobotRun, terrain: Terrain, tilt_start: float, fall_time: float
) -> tuple[Cause, str, Evidence] | None:
    """A foot that went into a gap or caught an edge just before the robot started to tip."""
    time = run.time
    window = (time >= tilt_start - _TERRAIN_LOOKBACK_S) & (time <= fall_time)
    lay = layout(terrain)
    if lay.floor_z < 0:
        deep = np.flatnonzero(window & (run.lowest_contact_z < _GAP_DEPTH_FRACTION * lay.floor_z))
        if len(deep):
            at = float(time[deep[0]])
            down = -float(np.nanmin(run.lowest_contact_z[window])) * 100
            return (
                "missed_footing",
                f"A foot missed the stones and went down into a gap at {at:.2f} s, and the robot "
                "could not get its weight back over the stones.",
                Evidence(
                    label="Foot below the stones",
                    value=f"{down:.0f} cm down",
                    detail=f"Lowest point touching anything, from {at:.2f} s: the tops of the "
                    "stones are at 0 cm.",
                ),
            )
    mass = float(run.provenance.get("mass_kg") or 0.0)
    threshold = EDGE_WEIGHT_FRACTION * mass * _GRAVITY if mass else 1.0
    early = window & (time <= tilt_start + 0.1)
    hits = np.flatnonzero(early & (run.edge_force >= threshold))
    if len(hits) == 0:
        return None
    strongest = hits[int(np.argmax(run.edge_force[hits]))]
    at = float(time[strongest])
    force = float(run.edge_force[strongest])
    thing = obstacle(terrain)
    return (
        "tripped",
        f"A foot caught the edge of {thing} at {at:.2f} s and the next steps could not get the "
        f"body back over the feet; it was past 60° at {fall_time:.2f} s.",
        Evidence(
            label=f"Foot against the side of {thing}",
            value=f"{force:.0f} N at {at:.2f} s",
            detail="Strongest push on the side or edge of the ground in the second before it "
            "started to tip, where a foot should only press down on a top.",
        ),
    )


def _recovered_time(run: RobotRun, fall_index: int) -> float | None:
    hold = int(_RECOVERED_HOLD_S * CONTROL_HZ)
    good = run.upright >= RECOVERED_UPRIGHT
    for index in range(fall_index, len(run) - hold + 1):
        if good[index : index + hold].all():
            return float(run.time[index])
    return None


def _nanmin(values: np.ndarray) -> float | None:
    if not np.isfinite(values).any():
        return None
    return float(np.nanmin(values))


def _argnanmin_time(values: np.ndarray, time: np.ndarray) -> float | None:
    if not np.isfinite(values).any():
        return None
    return float(time[int(np.nanargmin(values))])
