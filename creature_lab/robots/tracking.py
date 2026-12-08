"""Command tracking: does the policy do what it is told? Turn, sidestep, stop and go, speed up.

A check-up's other tests walk straight ahead at one command. A maneuver changes the command partway
through a run (``Scenario.maneuver``): the robot walks ahead for two seconds, then is asked to
turn, step sideways, stop and start again, or speed up. ``command_at`` gives the command
``(forward m/s, left m/s, turn rad/s)`` at any moment, the same for every policy, and
``measure_tracking`` compares what the trunk did with what was asked.

The pass rule is plain: the robot stays up and does at least half of what it was asked, the right
way round (for a stop, it slows to a near standstill and then gets back to half its pace). Numpy
only: it reads a recorded run.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np

from creature_lab.schema.base import StrictModel

if TYPE_CHECKING:  # pragma: no cover
    from creature_lab.robots.types import RobotRun, Scenario

Maneuver = Literal[
    "turn_left", "turn_right", "sidestep_left", "sidestep_right", "stop_and_go", "speed_up"
]
#: When the maneuver starts, and how long the robot gets to settle into it before it is measured.
START_S = 2.0
SETTLE_S = 1.0
#: The turn rate asked for, in rad/s (mjlab's and Isaac Lab's G1 recipes train up to 0.5 to 1).
TURN_RAD_S = 0.5
#: A sidestep at this share of the walking speed; a speed-up to this multiple of it.
SIDESTEP_SHARE = 0.6
SPEED_UP = 1.6
#: A stop between these times; "still" is under this share of the walking speed.
STOP_S = (3.0, 6.0)
STILL_SHARE = 0.25
#: Doing at least this share of what was asked passes.
ENOUGH = 0.5

LABELS: dict[str, str] = {
    "turn_left": "Turn left while walking",
    "turn_right": "Turn right while walking",
    "sidestep_left": "Step sideways to the left",
    "sidestep_right": "Step sideways to the right",
    "stop_and_go": "Stop, stand, and walk on",
    "speed_up": "Speed up",
}


def command_at(scenario: Scenario, time_s: float) -> tuple[float, float, float]:
    """The command at ``time_s``: forward and left speed in m/s, turn rate in rad/s."""
    walk = scenario.command
    maneuver = scenario.maneuver
    if maneuver is None or time_s < START_S:
        return walk, 0.0, 0.0
    if maneuver == "turn_left":
        return walk, 0.0, TURN_RAD_S
    if maneuver == "turn_right":
        return walk, 0.0, -TURN_RAD_S
    if maneuver == "sidestep_left":
        return 0.0, SIDESTEP_SHARE * walk, 0.0
    if maneuver == "sidestep_right":
        return 0.0, -SIDESTEP_SHARE * walk, 0.0
    if maneuver == "stop_and_go":
        return (0.0, 0.0, 0.0) if STOP_S[0] <= time_s < STOP_S[1] else (walk, 0.0, 0.0)
    if maneuver == "speed_up":
        return SPEED_UP * walk, 0.0, 0.0
    raise ValueError(f"no maneuver {maneuver!r}")


class Tracking(StrictModel):
    """How well a run followed its maneuver's command."""

    maneuver: str
    #: What was asked and what was done, in the maneuver's own unit (m/s or rad/s).
    asked: float
    achieved: float
    unit: str
    #: For a stop: the speed while it was told to stand, and the pace it got back to after.
    still_mps: float | None = None
    passed: bool
    text: str

    @property
    def share(self) -> float:
        return self.achieved / self.asked if self.asked else 0.0


def _yaw(qpos: np.ndarray) -> np.ndarray:
    """The trunk's heading from the free joint's quaternion (w, x, y, z) in ``qpos[3:7]``."""
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _heading_velocity(run: RobotRun) -> tuple[np.ndarray, np.ndarray]:
    """Forward and leftward trunk speed in the robot's own heading, per frame."""
    pos = run.trunk_pos[:, :2]
    dt = np.diff(run.time, prepend=0.0)
    dt[0] = dt[1] if len(dt) > 1 else 0.02
    velocity = np.gradient(pos, axis=0) / dt[:, None]
    yaw = _yaw(run.qpos)
    forward = velocity[:, 0] * np.cos(yaw) + velocity[:, 1] * np.sin(yaw)
    left = -velocity[:, 0] * np.sin(yaw) + velocity[:, 1] * np.cos(yaw)
    return forward, left


def measure_tracking(run: RobotRun, fell_at_s: float | None) -> Tracking | None:
    """Compare what the trunk did with the maneuver's command (None for a run without one)."""
    scenario = run.scenario
    maneuver = scenario.maneuver
    if maneuver is None or len(run.time) < 10:
        return None
    end = fell_at_s if fell_at_s is not None else float(run.time[-1])
    walk = scenario.command
    forward, left = _heading_velocity(run)
    yaw = np.unwrap(_yaw(run.qpos))

    def window(start: float, stop: float) -> np.ndarray:
        return (run.time >= start) & (run.time < min(stop, end))

    measured = window(START_S + SETTLE_S, float(run.time[-1]) + 1)
    if not measured.any():
        return Tracking(
            maneuver=maneuver,
            asked=1.0,
            achieved=0.0,
            unit="",
            passed=False,
            text=f"It fell at {end:.1f} s, before the maneuver could be measured.",
        )
    fell = fell_at_s is not None
    if maneuver in ("turn_left", "turn_right"):
        asked = command_at(scenario, START_S)[2]
        times = run.time[measured]
        rate = float((yaw[measured][-1] - yaw[measured][0]) / max(times[-1] - times[0], 1e-6))
        ok = not fell and rate * math.copysign(1, asked) >= ENOUGH * abs(asked)
        side = "left" if asked > 0 else "right"
        return Tracking(
            maneuver=maneuver,
            asked=abs(asked),
            achieved=round(rate * math.copysign(1, asked), 3),
            unit="rad/s",
            passed=ok,
            text=f"Asked to turn {side} at {abs(asked):.2f} rad/s, it turned at "
            f"{rate * math.copysign(1, asked):.2f} rad/s ({rate / asked:.0%})"
            + (f", then fell at {end:.1f} s." if fell else "."),
        )
    if maneuver in ("sidestep_left", "sidestep_right"):
        asked = command_at(scenario, START_S)[1]
        speed = float(np.mean(left[measured]))
        ok = not fell and speed * math.copysign(1, asked) >= ENOUGH * abs(asked)
        side = "left" if asked > 0 else "right"
        return Tracking(
            maneuver=maneuver,
            asked=abs(asked),
            achieved=round(speed * math.copysign(1, asked), 3),
            unit="m/s",
            passed=ok,
            text=f"Asked to step {side} at {abs(asked):.2f} m/s, it went {abs(speed):.2f} m/s "
            f"{'the right way' if speed * asked > 0 else 'the wrong way'} ({speed / asked:.0%})"
            + (f", then fell at {end:.1f} s." if fell else "."),
        )
    if maneuver == "speed_up":
        asked = command_at(scenario, START_S)[0]
        speed = float(np.mean(forward[measured]))
        ok = not fell and speed >= ENOUGH * asked
        return Tracking(
            maneuver=maneuver,
            asked=asked,
            achieved=round(speed, 3),
            unit="m/s",
            passed=ok,
            text=f"Asked to speed up to {asked:.2f} m/s, it went {speed:.2f} m/s "
            f"({speed / asked:.0%})" + (f", then fell at {end:.1f} s." if fell else "."),
        )
    # Stop and go: nearly still in the last second and a half of the stop, then back on its way.
    still = window(STOP_S[1] - 1.5, STOP_S[1])
    after = window(STOP_S[1] + SETTLE_S, float(run.time[-1]) + 1)
    still_speed = float(np.mean(np.hypot(forward[still], left[still]))) if still.any() else math.nan
    pace = float(np.mean(forward[after])) if after.any() else 0.0
    stood = still.any() and still_speed <= STILL_SHARE * walk
    ok = not fell and stood and pace >= ENOUGH * walk
    return Tracking(
        maneuver=maneuver,
        asked=walk,
        achieved=round(pace, 3),
        unit="m/s",
        still_mps=None if math.isnan(still_speed) else round(still_speed, 3),
        passed=ok,
        text=(
            f"Asked to stand from {STOP_S[0]:g} to {STOP_S[1]:g} s, it "
            + (
                f"kept moving at {still_speed:.2f} m/s"
                if not stood and not math.isnan(still_speed)
                else "stood"
                if stood
                else "did not get there"
            )
            + (
                f"; asked to walk on at {walk:.2f} m/s, it went {pace:.2f} m/s ({pace / walk:.0%})"
                if after.any()
                else ""
            )
            + (f"; it fell at {end:.1f} s." if fell else ".")
        ),
    )
