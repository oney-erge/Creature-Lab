"""Motor sizing: the torque each joint needs to hold the robot up, as a share of its limit.

For a fixed robot (an arm) this is statics, exact and instant: the torque gravity puts on each
joint in the default pose and in the worst of many poses within the joints' ranges, with and
without a load at the tip. The torque grows in step with the load, so the heaviest load each
joint can hold follows directly. For a free robot (on legs) it is what each motor pushes while the
robot stands still for a few seconds, with and without a load on its trunk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from creature_lab.robots.types import Scenario

#: Random poses tried for the worst case of a fixed robot.
SAMPLES = 500
#: A free robot stands this long; the last second is averaged.
_STAND_S = 3.0


@dataclass
class JointTorque:
    joint: str
    #: The motor's torque limit, N·m (N for a sliding joint).
    limit: float
    #: Needed to hold the default pose with no load.
    holding: float
    #: Needed with the load (None when no load was asked for).
    loaded: float | None = None
    #: The most needed in any sampled pose, with the load if one was asked for (fixed robots).
    worst: float | None = None
    #: The heaviest load at the tip this joint can hold in the default pose (fixed robots).
    max_load_kg: float | None = None

    def share(self, value: float | None) -> float | None:
        return None if value is None else value / self.limit


@dataclass
class TorqueReport:
    robot: str
    base: str
    load_kg: float
    #: Where the load goes: the tip body (fixed) or the trunk (free).
    load_body: str
    rows: list[JointTorque]
    samples: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def max_load_kg(self) -> float | None:
        """The heaviest load at the tip the whole arm holds in its default pose."""
        loads = [row.max_load_kg for row in self.rows if row.max_load_kg is not None]
        return min(loads) if loads else None

    @property
    def bottleneck(self) -> JointTorque | None:
        """The joint that runs out first: the smallest load it can hold, else the highest share."""
        with_load = [row for row in self.rows if row.max_load_kg is not None]
        if with_load:
            return min(with_load, key=lambda row: row.max_load_kg)
        if not self.rows:
            return None
        return max(self.rows, key=lambda row: (row.loaded or row.holding) / row.limit)

    def summary(self) -> str:
        """One sentence: what holds, what runs out first."""
        worst = self.bottleneck
        if worst is None:
            return "No driven joints."
        if self.base == "fixed":
            most = self.max_load_kg
            text = (
                f"In its default pose it holds up to {most:.3g} kg at its {self.load_body}; "
                f"{worst.joint} runs out of torque first."
                if most is not None and math.isfinite(most)
                else "Gravity puts no load on its joints in this pose."
            )
            if worst.worst is not None:
                hardest = max(self.rows, key=lambda row: row.worst / row.limit)
                share = hardest.worst / hardest.limit
                load = f" with {self.load_kg:g} kg" if self.load_kg else ""
                text += (
                    f" Across {self.samples} poses{load}, {hardest.joint} needs up to "
                    f"{100 * share:.0f}% of its torque"
                    + (" (more than it has)." if share > 1 else ".")
                )
            return text
        value = worst.loaded if worst.loaded is not None else worst.holding
        load = f" carrying {self.load_kg:g} kg" if self.load_kg else ""
        return (
            f"Standing still{load}, {worst.joint} works hardest, at "
            f"{100 * value / worst.limit:.0f}% of its torque."
        )

    def to_dict(self) -> dict:
        return {
            "robot": self.robot,
            "base": self.base,
            "load_kg": self.load_kg,
            "load_body": self.load_body,
            "samples": self.samples,
            "summary": self.summary(),
            "max_load_kg": self.max_load_kg,
            "joints": [
                {
                    "joint": row.joint,
                    "limit": round(row.limit, 4),
                    "holding": round(row.holding, 4),
                    "loaded": None if row.loaded is None else round(row.loaded, 4),
                    "worst": None if row.worst is None else round(row.worst, 4),
                    "max_load_kg": None
                    if row.max_load_kg is None or not math.isfinite(row.max_load_kg)
                    else round(row.max_load_kg, 3),
                }
                for row in self.rows
            ],
            "notes": self.notes,
        }


def motor_sizing(
    robot: str, load_kg: float = 0.0, *, samples: int = SAMPLES, seed: int = 0
) -> TorqueReport:
    """Size the motors of ``robot`` (one whose pack has the built-in ``hold`` policy, or any
    pack robot): the torque each joint needs, as above."""
    from creature_lab.robots.api import make_robot
    from creature_lab.robots.catalog import robot_info

    info = robot_info(robot)
    policy = next((p.key for p in info.policies if not p.walks), info.default_policy)
    built = make_robot(Scenario(robot=robot, policy=policy, seconds=_STAND_S))
    model = built.model
    limits = np.asarray(built.torque_limits(), dtype=float)
    names = list(built.joint_names)
    load_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, built.loaded) or "trunk"
    if info.base == "fixed":
        return _static(robot, built, names, limits, load_body, load_kg, samples, seed)
    return _standing(robot, policy, names, limits, load_body, load_kg)


def _gravity(model: mujoco.MjModel, data: mujoco.MjData, dofs: np.ndarray) -> np.ndarray:
    """The torque each joint needs to hold the current pose still: gravity, nothing moving."""
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return data.qfrc_bias[dofs].copy()


def _static(robot, built, names, limits, load_body, load_kg, samples, seed) -> TorqueReport:
    model, data = built.model, built.data
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    dofs = model.jnt_dofadr[joints]
    qadr = model.jnt_qposadr[joints]
    pose = data.qpos.copy()
    tip = built.loaded
    base_mass = float(model.body_mass[tip])

    def with_load(kilos: float) -> None:
        model.body_mass[tip] = base_mass + kilos
        mujoco.mj_setConst(model, data)

    with_load(0.0)
    data.qpos[:] = pose
    unloaded = _gravity(model, data, dofs)
    with_load(1.0)
    data.qpos[:] = pose
    per_kg = _gravity(model, data, dofs) - unloaded
    with_load(load_kg)
    data.qpos[:] = pose
    loaded = _gravity(model, data, dofs) if load_kg else None

    worst = None
    if samples:
        rng = np.random.default_rng(seed)
        low = np.where(model.jnt_limited[joints], model.jnt_range[joints, 0], -math.pi)
        high = np.where(model.jnt_limited[joints], model.jnt_range[joints, 1], math.pi)
        worst = np.zeros(len(names))
        for _ in range(samples):
            data.qpos[:] = pose
            data.qpos[qadr] = rng.uniform(low, high)
            worst = np.maximum(worst, np.abs(_gravity(model, data, dofs)))
    with_load(0.0)
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)

    rows = []
    for index, name in enumerate(names):
        gravity, slope, limit = float(unloaded[index]), float(per_kg[index]), float(limits[index])
        hold = abs(gravity)
        if hold > limit:
            most = 0.0
        elif abs(slope) < 1e-6 * limit:  # a load at the tip barely turns this joint
            most = math.inf
        else:
            # It holds while |gravity + load x slope| <= limit; a load that eases gravity's pull
            # on this joint gets the whole range from -limit to +limit to use.
            most = (limit - math.copysign(1.0, slope) * gravity) / abs(slope)
        rows.append(
            JointTorque(
                joint=name,
                limit=float(limits[index]),
                holding=hold,
                loaded=None if loaded is None else abs(float(loaded[index])),
                worst=None if worst is None else float(worst[index]),
                max_load_kg=most,
            )
        )
    notes = [
        f"Statics: gravity on the arm in its default pose and in {samples} random poses within "
        f"the joints' ranges; a load sits at the centre of mass of its {load_body}."
    ]
    return TorqueReport(robot, "fixed", load_kg, load_body, rows, samples, notes)


def _standing(robot, policy, names, limits, load_body, load_kg) -> TorqueReport:
    from creature_lab.robots.api import run_scenario

    def steady(kilos: float) -> np.ndarray | None:
        run = run_scenario(Scenario(robot=robot, policy=policy, seconds=_STAND_S, payload_kg=kilos))
        if float(run.upright.min()) < 0.5:
            return None
        last = run.load[-50:]  # the last second at 50 Hz
        return np.mean(np.abs(last), axis=0) * limits

    holding = steady(0.0)
    notes = [f"Standing still for {_STAND_S:g} s; the last second is averaged."]
    if holding is None:
        notes.append("It fell over while standing still, so these numbers are not a stance.")
        holding = np.zeros(len(names))
    loaded = steady(load_kg) if load_kg else None
    if load_kg and loaded is None:
        notes.append(f"It fell over carrying {load_kg:g} kg.")
    rows = [
        JointTorque(
            joint=name,
            limit=float(limits[i]),
            holding=float(holding[i]),
            loaded=None if loaded is None else float(loaded[i]),
        )
        for i, name in enumerate(names)
    ]
    return TorqueReport(robot, "free", load_kg, load_body, rows, 0, notes)
