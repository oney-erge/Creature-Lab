"""Find the weakest point: the smallest shove that topples a policy, in every direction and at
every moment of the stride, and the motor whose weakness it can least afford.

A check-up's shoves are a ladder: a handful of strengths, sideways, at eight moments. ``push_map``
searches instead. For each direction (eight, every 45°) and each moment of the stride (four), it
halves the gap between a shove the robot stands and one that topples it until they are within a
few percent: that is the policy's limit there. The smallest limit is its weakest point. The table
of limits is a push-recovery map (``push_map_svg`` draws it), and the weakest case is saved twice
as regression tests: a little under the limit (it stands: a later checkpoint that falls has
regressed) and a little over (it falls: a later checkpoint that stands got stronger).

``motor_margins`` does the same for each motor: the least share of its torque that still lets the
robot walk ten seconds. The motor with the highest share is the one to oversize, or to protect.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from creature_lab.robots.types import Scenario

#: Directions searched, in degrees: 0 pushes the robot the way it walks, 90 to its left.
DIRECTIONS = tuple(range(0, 360, 45))
#: Moments of the stride searched for each direction; the sideways ones get twice as many, so
#: the search covers every moment the check-up's side shoves use.
PHASES = 4
#: Stop halving when the gap is under this share of the limit.
RESOLUTION = 0.04
#: Where the shove lands, seconds into the run (the check-up's own).
PUSH_AT_S = 4.0


@dataclass
class Cell:
    """One direction and moment: the strongest shove it stood and the weakest that toppled it."""

    angle_deg: int
    push_at_s: float
    stood_n: float
    fell_n: float | None  # None: it stood the strongest shove tried

    @property
    def limit_n(self) -> float:
        return self.fell_n if self.fell_n is not None else math.inf


@dataclass
class PushMap:
    robot: str
    policy: str
    max_n: float
    cells: list[Cell] = field(default_factory=list)

    @property
    def weakest(self) -> Cell | None:
        toppled = [cell for cell in self.cells if cell.fell_n is not None]
        return min(toppled, key=lambda cell: cell.fell_n or 0.0) if toppled else None

    def by_direction(self) -> dict[int, float]:
        """The smallest shove that topples it from each direction (inf: none tried did)."""
        out: dict[int, float] = {}
        for cell in self.cells:
            out[cell.angle_deg] = min(out.get(cell.angle_deg, math.inf), cell.limit_n)
        return out

    def summary(self) -> str:
        weakest = self.weakest
        if weakest is None:
            return f"No shove up to {self.max_n:g} N toppled it, from any direction."
        strongest = max(self.by_direction().items(), key=lambda item: item[1])
        strong = (
            f"none up to {self.max_n:g} N toppled it"
            if math.isinf(strongest[1])
            else f"it took {strongest[1]:.0f} N"
        )
        return (
            f"Weakest point: {_newtons(weakest.fell_n, weakest.stood_n)[0]} "
            f"{direction_words(weakest.angle_deg)} at {weakest.push_at_s:.2f} s (it stood "
            f"{_newtons(weakest.fell_n, weakest.stood_n)[1]} there). Strongest direction: "
            f"{direction_words(strongest[0])}, where {strong}."
        )

    def to_dict(self) -> dict:
        return {
            "schema_id": "creature-lab.push-map/1",
            "robot": self.robot,
            "policy": self.policy,
            "max_n": self.max_n,
            "summary": self.summary(),
            "cells": [asdict(cell) for cell in self.cells],
        }


def direction_words(angle: float) -> str:
    """0 -> "from behind" (pushing it forward), 90 -> "from its right" (pushing it left)..."""
    names = {
        0: "from behind",
        45: "from behind and to its right",
        90: "from its right",
        135: "from the front and to its right",
        180: "from the front",
        225: "from the front and to its left",
        270: "from its left",
        315: "from behind and to its left",
    }
    return names.get(int(angle) % 360, f"at {angle:g}°")


def push_map(
    robot: str,
    policy: str,
    *,
    max_n: float | None = None,
    directions: tuple[int, ...] = DIRECTIONS,
    phases: int = PHASES,
    progress: Callable[[str], None] | None = None,
    workers: int | None = 1,
) -> PushMap:
    """Search every direction and moment for the smallest shove that topples ``policy``, with
    ``workers`` searches at a time (``batch.Simulations``)."""
    from creature_lab.robots.batch import Simulations
    from creature_lab.robots.catalog import robot_info

    info = robot_info(robot)
    top = max_n or 2.0 * max(info.levels.shoves_n)
    say = progress or (lambda message: None)
    result = PushMap(robot=robot, policy=policy, max_n=top)

    with Simulations(workers) as sims:
        searches = {}
        for angle in directions:
            moments = 2 * phases if angle in (90, 270) else phases
            searches[angle] = [
                sims.submit(
                    _smallest_shove,
                    robot,
                    policy,
                    top,
                    angle,
                    round(PUSH_AT_S + phase * info.gait_period_s / moments, 3),
                )
                for phase in range(moments)
            ]
        for angle, cells in searches.items():
            say(f"shoves {direction_words(angle)}")
            result.cells.extend(cell.result() for cell in cells)
    return result


def _smallest_shove(robot: str, policy: str, top: float, angle: int, at: float) -> Cell:
    """One cell of the map: halve the range until the shove that topples it is known to within
    ``RESOLUTION``."""
    from creature_lab.robots.analysis import analyze
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.types import Scenario

    command = robot_info(robot).walk_command

    def falls(force: float) -> bool:
        scenario = Scenario(
            robot=robot,
            policy=policy,
            command=command,
            push_n=force,
            push_angle_deg=float(angle),
            push_at_s=at,
            title=f"{force:.0f} N shove {direction_words(angle)}",
        ).with_case_seed()
        return analyze(run_scenario(scenario)).fell

    if not falls(top):
        return Cell(angle, at, top, None)
    low, high = 0.0, top
    while high - low > RESOLUTION * high:
        middle = (low + high) / 2
        if falls(middle):
            high = middle
        else:
            low = middle
    return Cell(angle, at, round(low, 1), round(high, 1))


def save_weakest_tests(found: PushMap, folder: Path) -> list[Path]:
    """The weakest case as two regression tests: 10% under its limit (it stands; a checkpoint
    that falls there regressed) and 10% over (it falls; a checkpoint that stands got stronger)."""
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.recipe import save_test
    from creature_lab.robots.types import Scenario

    weakest = found.weakest
    if weakest is None:
        return []
    info = robot_info(found.robot)
    folder = Path(folder)
    written = []
    for name, factor, words in (
        ("weakest_holds", 0.9, "Just under its weakest point"),
        ("weakest_falls", 1.1, "Just over its weakest point (it falls)"),
    ):
        # Whole newtons for a humanoid; a tenth for a small robot, where rounding 5.6 N to 6 N
        # would put the shove that should stand at its limit.
        force = weakest.fell_n * factor
        force = float(round(force)) if force >= 20 else round(force, 1)
        scenario = Scenario(
            robot=found.robot,
            policy=found.policy,
            command=info.walk_command,
            push_n=force,
            push_angle_deg=float(weakest.angle_deg),
            push_at_s=weakest.push_at_s,
            title=f"{words}: {force:g} N {direction_words(weakest.angle_deg)}",
        ).with_case_seed()
        run_folder = folder / "runs" / name
        run_scenario(scenario).save(run_folder)
        target = folder / f"{name}.test.json"
        save_test(run_folder, target, rule="stays_up")
        written.append(target)
    return written


def _newtons(fell: float, stood: float) -> tuple[str, str]:
    """The toppling and the standing shove in words, with a decimal when whole newtons would make
    them read the same ("6 N, it stood 6 N" for a small robot)."""
    if f"{fell:.0f}" != f"{stood:.0f}":
        return f"{fell:.0f} N", f"{stood:.0f} N"
    return f"{fell:.1f} N", f"{stood:.1f} N"


def _nice_scale(value: float) -> float:
    """The first round number (1, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten) at or above
    ``value``."""
    power = 10 ** math.floor(math.log10(value))
    steps = (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
    return next(step * power for step in steps if step * power >= value - 1e-9)


def push_map_svg(found: PushMap, size: int = 460) -> str:
    """A polar chart, the robot walking up the page: one wedge per direction, on the side the shove
    comes from, as long as the smallest shove that topples it from there. The weakest direction is
    red; a green wedge is one where nothing up to the strongest shove tried toppled it."""
    limits = found.by_direction()
    finite = [limit for limit in limits.values() if not math.isinf(limit)]
    scale = (
        found.max_n
        if not finite or len(finite) < len(limits)
        else _nice_scale(max(finite) * 1.15)  # a 25 cm robot's map is not drawn to 50 N
    )
    weakest = min(finite) if finite else None
    centre, radius = size / 2, size / 2 - 58
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="{size}" height="{size}" font-family="system-ui, sans-serif" font-size="11">',
        f'<rect width="{size}" height="{size}" fill="#0f172a"/>',
    ]
    for share in (0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<circle cx="{centre}" cy="{centre}" r="{radius * share:.1f}" fill="none" '
            'stroke="#334155" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{centre + 3}" y="{centre - radius * share - 2:.1f}" fill="#94a3b8">'
            f"{scale * share:.{0 if scale >= 20 else 1}f} N</text>"
        )
    for angle, limit in limits.items():
        reach = 1.0 if math.isinf(limit) else min(limit / scale, 1.0)
        # A push at ``angle`` (0: the way it walks) comes from the opposite side.
        source = math.radians(angle)
        half = math.radians(20)
        points = [(centre, centre)]
        for a in (source - half, source, source + half):
            points.append(
                (centre + radius * reach * math.sin(a), centre + radius * reach * math.cos(a))
            )
        colour = "#22c55e" if math.isinf(limit) else "#ef4444" if limit == weakest else "#f59e0b"
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polygon points="{path}" fill="{colour}" fill-opacity="0.8">')
        words = "nothing tried toppled it" if math.isinf(limit) else f"topples at {limit:.0f} N"
        parts.append(f"<title>Shoved {direction_words(angle)}: {words}</title></polygon>")
        label_r = radius + 18
        lx = centre + label_r * math.sin(source)
        ly = centre + label_r * math.cos(source) + 4
        digits = 0 if scale > 20 else 1  # "6.2 N" on a small robot's map, as in its summary
        text = "none" if math.isinf(limit) else f"{limit:.{digits}f} N"
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#e2e8f0" text-anchor="middle">{text}</text>'
        )
    parts.append(
        f'<text x="{centre}" y="{centre - radius - 34}" fill="#e2e8f0" text-anchor="middle" '
        'font-size="12">walking this way</text>'
    )
    parts.append(
        f'<text x="{centre}" y="{size - 22}" fill="#94a3b8" text-anchor="middle">'
        f"{found.robot.replace('_', ' ')} · {found.policy}: "
        "the smallest shove that topples it,</text>"
    )
    parts.append(
        f'<text x="{centre}" y="{size - 8}" fill="#94a3b8" text-anchor="middle">'
        "drawn on the side it comes from (simulation)</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


@dataclass
class MotorMargin:
    joint: str
    #: The least share of its torque with which it still walked ten seconds (1.0: it needs all).
    needs: float


def motor_margins(
    robot: str,
    policy: str,
    *,
    progress: Callable[[str], None] | None = None,
    workers: int | None = 1,
) -> list[MotorMargin]:
    """For each motor, the least share of its torque the policy can walk with, most needed first."""
    from creature_lab.robots.analysis import joint_text
    from creature_lab.robots.api import run_scenario
    from creature_lab.robots.batch import Simulations
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.types import Scenario

    info = robot_info(robot)
    say = progress or (lambda message: None)
    base = Scenario(robot=robot, policy=policy, command=info.walk_command)
    joints = run_scenario(base.model_copy(update={"seconds": 0.1})).joint_names

    margins = []
    with Simulations(workers) as sims:
        searches = [sims.submit(_least_strength, base, joint) for joint in joints]
        for joint, search in zip(joints, searches, strict=True):
            say(f"the {joint_text(joint)} motor")
            margins.append(MotorMargin(joint, search.result()))
    return sorted(margins, key=lambda margin: -margin.needs)


def _least_strength(base: Scenario, joint: str) -> float:
    """The least share of its torque this joint's motor needs for the policy to walk."""
    from creature_lab.robots.analysis import analyze
    from creature_lab.robots.api import run_scenario

    def walks(strength: float) -> bool:
        scenario = base.model_copy(update={"weak_joint": joint, "weak_strength": strength})
        result = analyze(run_scenario(scenario.with_case_seed()))
        return not result.fell and not result.stalled

    low, high = 0.05, 1.0  # high: walks; low: assumed not to
    if not walks(high):
        return high
    if walks(low):
        return low
    while high - low > 0.04:
        middle = (low + high) / 2
        if walks(middle):
            high = middle
        else:
            low = middle
    return round(high, 2)
