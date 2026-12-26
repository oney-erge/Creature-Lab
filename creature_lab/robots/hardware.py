"""Ready for hardware? What a check-up's runs would ask of the real motors, joints and feet.

A policy that stays up in simulation can still be one you would not put on a robot: it may drive a
joint into its end stop, hold a motor at its torque limit, spin a joint faster than its motor
can, land hard, chatter the motors, or load a motor so steadily that it would overheat.
``hardware_check`` reads every run a check-up saved that did not fall (a fall's numbers are the
fall's) and reports the worst of each, where it happened, and a plain status:

- ``ok``, ``check`` (worth a look before hardware) or ``risk`` (fix or explain it first), by rules
  of thumb stated with each item;
- ``info`` for what has no threshold here: the cost of transport (lower is better), and a joint's
  peak speed when the motor's top speed is not known.

Numpy only: it reads saved runs (runs saved by an older version lack what it needs, and say so).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from creature_lab.robots.analysis import joint_text
from creature_lab.robots.types import RobotRun

#: Within this share of a joint's range of its end stop counts as at the stop.
END_STOP_SHARE = 0.02
#: Rules of thumb, as (check, risk).
LIMIT_TIME = (0.01, 0.10)  # share of the run a joint sits at an end stop
SATURATED_TIME = (0.05, 0.20)  # share of the run a motor is at 95% of its torque or more
HEAT_RMS = (0.45, 0.65)  # root-mean-square torque as a share of the limit
NEAR_TOP_SPEED = 0.9  # of the motor's top speed
SPEED_TIME = (0.01, 0.05)  # share of the run a joint turns faster than that
IMPACT_WEIGHTS = (2.5, 4.0)  # ground force of the hardest landings, in body weights
#: The hardest landings are the top 1% of a run's samples: a single 20 ms sample can spike when
#: the simulator resolves a foot's contact, so one sample alone is not judged.
HARD_LANDING_QUANTILE = 99
CHATTER = (0.12, 0.25)  # root-mean-square change of torque share from one 20 ms step to the next
GRAVITY = 9.81


@dataclass
class Item:
    key: str
    title: str
    status: str  # ok, check, risk, info
    value: str
    where: str
    rule: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HardwareCheck:
    robot: str
    policy: str
    runs: int
    items: list[Item] = field(default_factory=list)
    missing: str = ""

    @property
    def verdict(self) -> str:
        statuses = {item.status for item in self.items}
        if self.missing:
            return "Not enough recorded: " + self.missing
        if "risk" in statuses:
            return "A risk is flagged: look at it before hardware."
        if "check" in statuses:
            return "Worth a look before hardware."
        return "Nothing here stands out."

    def to_dict(self) -> dict:
        return {
            "schema_id": "creature-lab.hardware-check/1",
            "robot": self.robot,
            "policy": self.policy,
            "runs": self.runs,
            "verdict": self.verdict,
            "missing": self.missing,
            "items": [item.to_dict() for item in self.items],
        }


def _status(value: float, rule: tuple[float, float]) -> str:
    return "risk" if value >= rule[1] else "check" if value >= rule[0] else "ok"


def _upright_frames(run: RobotRun) -> np.ndarray:
    """Frames before the trunk tipped past 60° (all of them for a run that stayed up)."""
    tipped = np.nonzero(run.upright < 0.5)[0]
    keep = np.ones(len(run.time), dtype=bool)
    if len(tipped):
        keep[tipped[0] :] = False
    return keep


def hardware_check(folder: Path) -> HardwareCheck:
    """Judge a check-up folder's saved runs (one policy's) against the hardware."""
    folder = Path(folder)
    runs = [RobotRun.read(p.parent) for p in sorted((folder / "runs").glob("*/robot_run.json"))]
    if not runs:
        raise FileNotFoundError(f"no saved runs in {folder / 'runs'}: is it a check-up folder?")
    first = runs[0]
    result = HardwareCheck(first.scenario.robot, first.scenario.policy, len(runs))
    # A deliberately weakened motor is not how the robot will run, and its load is counted
    # against the weakened limit: those runs are left out.
    runs = [run for run in runs if run.scenario.weak_joint is None]
    standing = [run for run in runs if run.upright.min() >= 0.5 and _normal(run)]
    stressed = [run for run in runs if run.upright.min() >= 0.5 and not _normal(run)]
    if not standing:
        result.missing = "no run of normal walking stayed up"
        return result
    facts = standing[0].provenance
    if "joint_qpos_index" not in facts:
        result.missing = "these runs were saved by an older version; check up again to judge them"
        return result
    names = standing[0].joint_names
    qpos_index = np.array(facts["joint_qpos_index"])
    dof_index = np.array(facts["joint_dof_index"])
    ranges = facts.get("joint_ranges") or [None] * len(names)
    limits = np.array(facts.get("torque_limits") or [np.nan] * len(names), dtype=float)
    speeds = facts.get("velocity_limits")
    mass = float(facts.get("mass_kg") or np.nan)

    def worst(values: list[tuple[float, str, str]]) -> tuple[float, str, str]:
        return max(values, key=lambda item: item[0])

    end_stop, saturated, heat, chatter, top_speed, impact = [], [], [], [], [], []
    impact_peaks: list[float] = []
    peaks: list[float] = []
    for run in standing:
        keep = _upright_frames(run)
        title = run.scenario.title or "a run"
        q = run.qpos[keep][:, qpos_index]
        dq = run.qvel[keep][:, dof_index]
        load = np.abs(run.load[keep])
        for j, name in enumerate(names):
            if ranges[j] is not None:
                low, high = ranges[j]
                margin = END_STOP_SHARE * (high - low)
                at_stop = float(np.mean((q[:, j] <= low + margin) | (q[:, j] >= high - margin)))
                end_stop.append((at_stop, title, name))
            saturated.append((float(np.mean(load[:, j] >= 0.95)), title, name))
            heat.append((float(np.sqrt(np.mean(load[:, j] ** 2))), title, name))
            steps = np.diff(run.load[keep][:, j])
            chatter.append((float(np.sqrt(np.mean(steps**2))) if len(steps) else 0.0, title, name))
            peak = float(np.max(np.abs(dq[:, j]))) if len(dq) else 0.0
            if speeds:
                # A foot strike can spin a joint faster than its motor drives it for an instant,
                # so what counts is how long it stays near the motor's top speed.
                fast = np.abs(dq[:, j]) >= NEAR_TOP_SPEED * speeds[j]
                top_speed.append((float(np.mean(fast)), title, name))
                peaks.append(peak / speeds[j])
            else:
                top_speed.append((peak, title, name))
        forces = run.ground_force[keep] if run.ground_force is not None else np.array([])
        if len(forces) and np.isfinite(forces).any() and np.isfinite(mass):
            # The first half second is the robot settling onto the floor, not a landing.
            settled = run.time[keep] >= 0.5
            if settled.any():
                weight = mass * GRAVITY
                hard = float(np.nanpercentile(forces[settled], HARD_LANDING_QUANTILE)) / weight
                impact.append((hard, title, "the feet"))
                impact_peaks.append(float(np.nanmax(forces[settled])) / weight)

    items = result.items
    if end_stop:
        value, where, joint = worst(end_stop)
        items.append(
            Item(
                "end_stops",
                "Joints at their end stops",
                _status(value, LIMIT_TIME),
                f"{value:.0%} of the time",
                f"{joint_text(joint)}, {where}",
                "a joint within 2% of its range of an end stop for over 1% of the run is worth a "
                "look; over 10% wears or breaks a joint",
            )
        )
    value, where, joint = worst(saturated)
    items.append(
        Item(
            "saturation",
            "Motors at their torque limit",
            _status(value, SATURATED_TIME),
            f"{value:.0%} of the time at 95% or more",
            f"{joint_text(joint)}, {where}",
            "a motor at its limit over 5% of the run has no torque left to catch a slip; over "
            "20% the policy relies on it",
        )
    )
    value, where, joint = worst(heat)
    items.append(
        Item(
            "heat",
            "Motor heat (estimate)",
            _status(value, HEAT_RMS),
            f"average {value:.0%} of the torque limit (root mean square)",
            f"{joint_text(joint)}, {where}",
            "most motors can hold about half their peak torque continuously; above that they "
            "heat up over minutes",
        )
    )
    value, where, joint = worst(chatter)
    items.append(
        Item(
            "chatter",
            "Motor chatter",
            _status(value, CHATTER),
            f"torque changes by {value:.0%} of the limit per 20 ms step (root mean square)",
            f"{joint_text(joint)}, {where}",
            "fast back-and-forth torque wears gearboxes and shows up as vibration; a smoothing "
            "technique or an action-rate penalty in training helps",
        )
    )
    value, where, joint = worst(top_speed)
    if speeds:
        items.append(
            Item(
                "speed",
                "Joint speed against the motor's top speed",
                _status(value, SPEED_TIME),
                f"near the top speed {value:.1%} of the time (peak {max(peaks):.0%})",
                f"{joint_text(joint)}, {where}",
                "a joint above 90% of its motor's top speed over 1% of the run has no headroom; "
                "over 5% the policy asks more speed than the motor has (a short peak at a foot "
                "strike is normal)",
            )
        )
    else:
        items.append(
            Item(
                "speed",
                "Peak joint speed",
                "info",
                f"{value:.1f} rad/s",
                f"{joint_text(joint)}, {where}",
                "compare with the motor's datasheet (add velocity_limit to the joints in "
                "robot.toml to have it checked)",
            )
        )
    if impact:
        value, where, _ = worst(impact)
        items.append(
            Item(
                "impact",
                "Landing force",
                _status(value, IMPACT_WEIGHTS),
                f"{value:.1f} times its weight at its hardest landings (peak "
                f"{max(impact_peaks):.1f})",
                where,
                "walking lands at about 1.5 times body weight; hardest landings over 2.5 are hard, "
                "over 4 strain legs and feet (judged on the top 1% of the run, since one 20 ms "
                "sample can spike as a foot meets the floor)",
            )
        )
    stress_impact = _landing(stressed, mass)
    if stress_impact is not None:
        value, peak, where = stress_impact
        items.append(
            Item(
                "impact_under_stress",
                "Landing force when shoved or on rough ground",
                "info",
                f"{value:.1f} times its weight at its hardest landings (peak {peak:.1f})",
                where,
                "catching a shove or a step takes hard landings; compare policies on it rather "
                "than judging one",
            )
        )
    cost = _cost_of_transport(runs, qpos_index, dof_index, limits, mass)
    if cost is not None:
        items.append(
            Item(
                "cost_of_transport",
                "Cost of transport",
                "info",
                f"{cost:.2f}",
                "the baseline walk",
                "mechanical power over weight times speed; lower walks more efficiently (legged "
                "robots are often between 0.2 and 2)",
            )
        )
    return result


def _normal(run: RobotRun) -> bool:
    """A run of normal operation: walking, following commands, carrying a load on a normal floor,
    with sensors as noisy as in training. Shoves, rough ground, late commands, slippery floors and
    a weakened motor are stress (a weak motor at its limit is that test, not a hardware risk)."""
    scenario = run.scenario
    return (
        scenario.push_n == 0
        and scenario.weak_joint is None
        and scenario.terrain is None
        and scenario.applied_delay_ms == 0
        and scenario.grip >= 0.5
        and scenario.sensor_noise <= 1.0
        and not scenario.disturbances
    )


def _landing(runs: list[RobotRun], mass: float) -> tuple[float, float, str] | None:
    """The hardest landings (top 1%) of the worst run, its single peak, and the run's title."""
    found = []
    for run in runs:
        keep = _upright_frames(run)
        forces = run.ground_force[keep] if run.ground_force is not None else np.array([])
        settled = run.time[keep] >= 0.5
        if len(forces) and settled.any() and np.isfinite(forces[settled]).any():
            hard = float(np.nanpercentile(forces[settled], HARD_LANDING_QUANTILE))
            found.append((hard, float(np.nanmax(forces[settled])), run.scenario.title or "a run"))
    if not found or not np.isfinite(mass):
        return None
    hard, peak, where = max(found)
    weight = mass * GRAVITY
    return hard / weight, peak / weight, where


def _cost_of_transport(runs, qpos_index, dof_index, limits, mass) -> float | None:
    baseline = next(
        (run for run in runs if (run.scenario.title or "").startswith("Baseline")), None
    )
    if baseline is None or not np.isfinite(mass) or not np.isfinite(limits).all():
        return None
    keep = _upright_frames(baseline)
    torque = baseline.load[keep] * limits
    speed = baseline.qvel[keep][:, dof_index]
    power = float(np.mean(np.sum(np.abs(torque * speed), axis=1)))
    distance = float(baseline.trunk_pos[keep][-1, 0] - baseline.trunk_pos[keep][0, 0])
    duration = float(baseline.time[keep][-1] - baseline.time[keep][0])
    velocity = distance / duration if duration > 0 else 0.0
    if velocity < 0.05:
        return None
    return power / (mass * GRAVITY * velocity)
