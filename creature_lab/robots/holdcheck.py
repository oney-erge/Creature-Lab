"""The holding check: a fixed robot (an arm) holding its pose with loads at its tip.

Where the check-up shoves a robot on legs, an arm is asked to hold: its default pose with nothing,
then with heavier and heavier loads at its tip, then with its hardest-working motor weakened. Each
hold is simulated for a few seconds with the same servos the robot was imported with. A hold
counts when the tip stays within a centimetre (or 2% of the reach) of where it holds with no load
and no motor sits at its limit. Motor sizing (``torques.py``) comes with it: the statics behind
the same question, over many poses.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
from pydantic import Field

from creature_lab import VERSION
from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.catalog import robot_info
from creature_lab.robots.types import RobotRun, Scenario
from creature_lab.schema.base import StrictModel

#: Shares of its torque the weakened motor keeps.
WEAK_STRENGTHS = (0.6, 0.3)
HOLD_S = 4.0
#: The last stretch of a hold, averaged for where the tip settled and what the motors push.
_SETTLED_S = 1.0
#: A hold sags if the tip moves more than this (metres), or this share of the reach.
_SAG_M = 0.01
_SAG_SHARE = 0.02
#: A motor counts as at its limit above this share of its torque.
_AT_LIMIT = 0.98


class HoldRow(StrictModel):
    """One hold: what was on the tip, whether it held, and what it cost the motors."""

    label: str
    load_kg: float
    held: bool
    #: How far the tip sank (or moved) from where it holds with no load, in centimetres.
    sag_cm: float
    #: The motor that worked hardest in the settled stretch, and its share of its torque.
    hardest_joint: str
    hardest_share: float
    #: Seconds that motor spent at its limit in the settled stretch.
    at_limit_s: float
    weak_joint: str | None = None
    weak_strength: float = 1.0
    run: str


class HoldCheck(StrictModel):
    schema_id: str = "creature-lab.robot-holdcheck/1"
    creature_lab: str = VERSION
    robot: str
    policy: str
    tip: str
    reach_m: float
    baseline: HoldRow
    loads: list[HoldRow]
    weak_motor: list[HoldRow] = Field(default_factory=list)
    #: ``torques.motor_sizing`` for the same robot, as a dict.
    sizing: dict = Field(default_factory=dict)

    @property
    def holds_up_to_kg(self) -> float | None:
        """The heaviest load it holds, with every lighter one held too (None: not even the
        lightest)."""
        best = None
        for row in self.loads:
            if not row.held:
                break
            best = row.load_kg
        return best

    def summary(self) -> str:
        tip = self.tip.replace("_", " ")
        best = self.holds_up_to_kg
        first_fail = next((row for row in self.loads if not row.held), None)
        if best is None and first_fail is not None:
            text = f"It cannot hold even {first_fail.load_kg:g} kg at its {tip}."
        elif best is None:
            text = "It was not tested with a load."
        else:
            text = f"It holds {best:g} kg at its {tip}."
        if first_fail is not None:
            joint, share = first_fail.hardest_joint, 100 * first_fail.hardest_share
            if first_fail.at_limit_s > 0:
                text += (
                    f" At {first_fail.load_kg:g} kg, {joint} runs out of torque and the {tip} "
                    f"sinks {first_fail.sag_cm:.1f} cm."
                )
            else:  # sagged with torque to spare: the servos give, the motors are strong enough
                text += (
                    f" At {first_fail.load_kg:g} kg the {tip} sinks {first_fail.sag_cm:.1f} cm "
                    f"with {joint} at only {share:.0f}% of its torque: its servos are too soft, "
                    "not too weak."
                )
        return text


def _tip_positions(robot, run: RobotRun) -> np.ndarray:
    """Where the tip was at every recorded step (the run stores joint angles, not bodies)."""
    model, data = robot.model, robot.data
    positions = np.zeros((len(run.qpos), 3))
    for index, qpos in enumerate(run.qpos):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        positions[index] = data.xpos[robot.loaded]
    return positions


def _hold(
    robot_key: str, policy: str, out_dir: Path, name: str, label: str, reference, **changes
) -> tuple[HoldRow, np.ndarray]:
    from creature_lab.robots.api import make_robot
    from creature_lab.robots.rollout import run_robot

    scenario = Scenario(robot=robot_key, policy=policy, seconds=HOLD_S, title=label, **changes)
    robot = make_robot(scenario)
    run = run_robot(robot)
    run.save(out_dir / "runs" / name)
    settled = int(round(_SETTLED_S * 50))
    tip = _tip_positions(robot, run)[-settled:].mean(axis=0)
    load = np.abs(run.load[-settled:])
    hardest = int(np.argmax(load.mean(axis=0)))
    share = float(load[:, hardest].mean())
    at_limit = float((load[:, hardest] >= _AT_LIMIT).sum()) / 50.0
    sag = 0.0 if reference is None else float(np.linalg.norm(tip - reference))
    row = HoldRow(
        label=label,
        load_kg=float(changes.get("payload_kg", 0.0)),
        held=True,  # decided by the caller, which knows the reach
        sag_cm=round(100 * sag, 2),
        hardest_joint=run.joint_names[hardest],
        hardest_share=round(share, 3),
        at_limit_s=round(at_limit, 2),
        weak_joint=changes.get("weak_joint"),
        weak_strength=float(changes.get("weak_strength", 1.0)),
        run=name,
    )
    return row, tip


def run_holdcheck(
    robot: str,
    out_dir: Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> HoldCheck:
    """Run the holding check of a fixed robot and save ``holdcheck.json`` and its runs."""
    from creature_lab.robots.api import make_robot
    from creature_lab.robots.torques import motor_sizing

    info = robot_info(robot)
    if info.base != "fixed":
        raise ValueError(f"{info.title} stands on the floor; its check is `robots checkup`")
    say = progress or (lambda message: None)
    out_dir = Path(out_dir)
    policy = next((p.key for p in info.policies if not p.walks), info.default_policy)

    probe = make_robot(Scenario(robot=robot, policy=policy, seconds=HOLD_S))
    mujoco.mj_forward(probe.model, probe.data)
    reach = float(np.linalg.norm(probe.data.xpos[probe.loaded] - probe.data.xpos[probe.trunk]))
    tip_name = info.tip or "tip"
    tolerance = max(_SAG_M, _SAG_SHARE * reach)

    def judged(row: HoldRow) -> HoldRow:
        held = row.sag_cm / 100 <= tolerance and row.at_limit_s < 0.2
        return row.model_copy(update={"held": held})

    say("holding its pose")
    baseline, reference = _hold(robot, policy, out_dir, "baseline", "Holding its pose", None)
    loads_kg = info.levels.payloads_kg  # an arm's default: 10% to 100% of its own mass
    loads = []
    for kilos in loads_kg:
        say(f"holding {kilos:g} kg")
        row, _ = _hold(
            robot,
            policy,
            out_dir,
            f"load_{kilos:g}kg",
            f"Holding {kilos:g} kg at its {tip_name.replace('_', ' ')}",
            reference,
            payload_kg=kilos,
        )
        loads.append(judged(row))

    weak = []
    held = [row for row in loads if row.held]
    test = held[-1] if held else (loads[0] if loads else baseline)
    for strength in WEAK_STRENGTHS:
        percent = round(100 * strength)
        say(f"{test.hardest_joint} motor at {percent}%")
        row, _ = _hold(
            robot,
            policy,
            out_dir,
            f"weak_{percent}",
            f"{test.hardest_joint} motor at {percent}% strength, holding {test.load_kg:g} kg",
            reference,
            payload_kg=test.load_kg,
            weak_joint=test.hardest_joint,
            weak_strength=strength,
        )
        weak.append(judged(row))

    say("motor sizing")
    sizing = motor_sizing(robot, load_kg=test.load_kg).to_dict()
    result = HoldCheck(
        robot=robot,
        policy=policy,
        tip=tip_name,
        reach_m=round(reach, 3),
        baseline=judged(baseline),
        loads=loads,
        weak_motor=weak,
        sizing=sizing,
    )
    atomic_write_text(
        out_dir / "holdcheck.json", result.model_dump_json(indent=2) + "\n", durable=False
    )
    return result


def read_holdcheck(out_dir: Path) -> HoldCheck:
    text = (Path(out_dir) / "holdcheck.json").read_text(encoding="utf-8")
    return HoldCheck.model_validate(json.loads(text))
