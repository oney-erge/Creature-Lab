"""What a robot check-up runs (``Scenario``) and what it records (``RobotRun``)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from creature_lab.hashing import spec_hash
from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.catalog import CONTROL_HZ
from creature_lab.robots.terrain import Terrain
from creature_lab.robots.tracking import Maneuver
from creature_lab.schema.base import StrictModel

#: Most contact points kept per frame for the support outline.
SUPPORT_VERTICES = 8

#: A plug-in's settings: names to plain values, so a scenario stays JSON and hashable.
PluginValue = bool | int | float | str


class PluginUse(StrictModel):
    """One sandbox plug-in in a scenario: its name and the settings it runs with."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    params: dict[str, PluginValue] = Field(default_factory=dict, max_length=16)

    def text(self) -> str:
        """``gust`` or ``gust(force_n=80)``: how the plug-in reads in a list or a title."""
        if not self.params:
            return self.name
        settings = ", ".join(
            f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}"
            for key, value in sorted(self.params.items())
        )
        return f"{self.name}({settings})"


class Scenario(StrictModel):
    """One 10-second walk with an optional shove and optional bad conditions."""

    robot: str
    policy: str
    #: Forward walking command handed to the policy.
    command: float = Field(default=0.5, ge=0.0, le=1.0)
    seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    #: Sideways force on the trunk, in newtons, held for ``push_for_s``.
    push_n: float = Field(default=0.0, ge=0.0, le=2000.0)
    push_side: Literal["left", "right"] = "left"
    #: Direction of the force in degrees, 0 pushing the robot the way it walks, 90 to its left, 180
    #: backwards, 270 to its right. Unset, ``push_side`` decides (left is 90, right is 270).
    push_angle_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    push_at_s: float = Field(default=4.0, ge=0.0)
    push_for_s: float = Field(default=0.2, gt=0.0, le=2.0)
    #: Multiplier on every contact friction coefficient (1 = the model's own).
    grip: float = Field(default=1.0, gt=0.0, le=2.0)
    #: Battery voltage (Microduck only; the G1 model has no battery).
    battery_v: float = Field(default=7.4, ge=5.0, le=9.0)
    #: Extra mass added to the trunk (an arm's tip), in kilograms.
    payload_kg: float = Field(default=0.0, ge=0.0, le=2000.0)
    #: Stairs, a ramp, rough ground or stepping stones ahead of the robot; None is a flat floor.
    terrain: Terrain | None = None
    #: A joint whose motor is failing (its MuJoCo name), and the share of its torque it still has.
    weak_joint: str | None = None
    weak_strength: float = Field(default=1.0, gt=0.0, le=1.0)
    #: Milliseconds between the policy deciding and the motors getting the command, in whole
    #: 20 ms control steps (0, 20, 40, ...).
    delay_ms: float = Field(default=0.0, ge=0.0, le=200.0)
    #: Sandbox plug-ins that act on the world every control step (forces, gravity, friction...).
    disturbances: list[PluginUse] = Field(default_factory=list, max_length=8)
    #: Sandbox plug-ins wrapped around the policy, outermost last (filters, noise, reflexes...).
    techniques: list[PluginUse] = Field(default_factory=list, max_length=8)
    #: Seeds the random plug-ins. A check-up sets it from the case itself (``case_seed``), so every
    #: policy meets the same random disturbances; unset, the seed follows the whole scenario, as
    #: it did before this field existed.
    seed: int | None = Field(default=None, ge=0, le=2**53)
    #: A repeat of the same test from a slightly different start: every actuated joint starts up
    #: to this many radians off its default (seeded from the case and ``repeat``), so the robot
    #: meets the step, the ice or the weak motor at another moment of its stride. 0 is the nominal
    #: run. ``checkup --repeats`` uses it to turn a single run into a count.
    start_noise_rad: float = Field(default=0.0, ge=0.0, le=0.3)
    repeat: int = Field(default=0, ge=0, le=999)
    #: Another reasonable way to simulate the same test (``physics.py``): the physics step
    #: halved, softer or stiffer contacts, or elliptic friction cones. None is the robot's own.
    physics: Literal["half_step", "soft_contacts", "stiff_contacts", "elliptic_friction"] | None = (
        None
    )
    #: A change of command partway through (``tracking.py``): turn, step sideways, stop and go,
    #: or speed up, from two seconds in. None walks straight ahead at ``command`` throughout.
    maneuver: Maneuver | None = None
    #: Noise on what the policy is told, as a multiple of the noise Isaac Lab's and legged_gym's
    #: walking recipes train with (1 is "as in training"; 0 is perfect sensors).
    sensor_noise: float = Field(default=0.0, ge=0.0, le=10.0)
    #: Real motors give less torque the faster they turn (a DC motor's torque-speed line, to zero
    #: at the motor's top speed). Needs the joints' top speeds.
    motor_curve: bool = False
    title: str = ""

    def case_seed(self) -> int:
        """A seed from what is being tested (the robot, the command and every disturbance), not
        from the policy, the techniques wrapped around it or the title."""
        left_out = {"policy", "techniques", "title", "seed"}
        digest = spec_hash(self, exclude=left_out | self._unused()).rpartition(":")[2]
        return int(digest[:13], 16)

    def with_case_seed(self) -> Scenario:
        return self.model_copy(update={"seed": self.case_seed()})

    def _unused(self) -> set[str]:
        return {name for name, default in _ADDED.items() if getattr(self, name) == default}

    def digest(self) -> str:
        # Fields added after the first release are left out while unused, so a scenario that does
        # not use them hashes as it always did.
        return spec_hash(self, exclude=self._unused() or None)

    @property
    def delay_steps(self) -> int:
        return round(self.delay_ms * CONTROL_HZ / 1000.0)

    @property
    def applied_delay_ms(self) -> float:
        """Latency of the command queue, after rounding to whole control steps."""
        return self.delay_steps * 1000.0 / CONTROL_HZ

    @property
    def push_sign(self) -> float:
        return 1.0 if self.push_side == "left" else -1.0

    @property
    def push_direction(self) -> tuple[float, float]:
        """The shove's direction as a unit vector (x forward, y left) in the world frame."""
        if self.push_angle_deg is None:
            return 0.0, self.push_sign
        angle = math.radians(self.push_angle_deg)
        return round(math.cos(angle), 12), round(math.sin(angle), 12)

    @property
    def push_word(self) -> str:
        """The shove in a word: forward, backward, side, or the angle for anything between."""
        if self.push_angle_deg is None or self.push_angle_deg in (90.0, 270.0):
            return "side"
        return {0.0: "forward", 180.0: "backward"}.get(
            self.push_angle_deg, f"{self.push_angle_deg:g}°"
        )


#: Scenario fields added after the first release, with the value that means "not used".
_ADDED = {
    "terrain": None,
    "weak_joint": None,
    "weak_strength": 1.0,
    "delay_ms": 0.0,
    "disturbances": [],
    "techniques": [],
    "seed": None,
    "push_angle_deg": None,
    "start_noise_rad": 0.0,
    "repeat": 0,
    "physics": None,
    "maneuver": None,
    "sensor_noise": 0.0,
    "motor_curve": False,
}


@dataclass
class RobotRun:
    """Everything recorded at 50 Hz during one rollout (arrays have one row per frame)."""

    scenario: Scenario
    joint_names: list[str]
    time: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    #: Servo/motor torque as a fraction of its limit (signed).
    load: np.ndarray
    #: Trunk z-axis dotted with world up: 1 upright, 0 on its side, -1 upside down.
    upright: np.ndarray
    trunk_pos: np.ndarray
    com: np.ndarray
    com_vel: np.ndarray
    #: Ground-contact outline (x, y) per frame, NaN-padded to ``SUPPORT_VERTICES`` rows.
    support: np.ndarray
    #: Fastest sliding speed of any loaded ground-contact point, in m/s (0 = planted).
    slide_speed: np.ndarray
    #: Sideways push force applied each frame, in newtons (signed).
    push_force: np.ndarray
    #: Height of the lowest point touching the ground each frame, in metres (NaN when nothing
    #: touches). A foot that drops into a gap between stepping stones shows up here.
    lowest_contact_z: np.ndarray | None = None
    #: Force pressing on the side or edge of a step, stone or tile each frame, in newtons: a toe
    #: catching a step shows up here. Always 0 on a flat floor.
    edge_force: np.ndarray | None = None
    #: Forward push force each frame, in newtons (the sideways one is ``push_force``).
    push_force_x: np.ndarray | None = None
    #: The command each frame: forward and left speed (m/s), turn rate (rad/s).
    command: np.ndarray | None = None
    #: Total vertical force of the ground on the robot each frame, in newtons (its weight when
    #: standing; a hard landing shows up as a peak).
    ground_force: np.ndarray | None = None
    #: The joint angles the controller asked for each frame (before any command delay).
    target: np.ndarray | None = None
    #: Per foot and frame: ground force (N), slip speed (m/s), x, y and lowest height (m). The
    #: feet are named in ``provenance["feet"]``.
    feet: np.ndarray | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Runs saved before these were recorded read as "flat floor, nothing caught, no forward
        # push".
        if self.lowest_contact_z is None:
            self.lowest_contact_z = np.zeros(len(self.time))
        if self.edge_force is None:
            self.edge_force = np.zeros(len(self.time))
        if self.push_force_x is None:
            self.push_force_x = np.zeros(len(self.time))
        if self.command is None:
            self.command = np.tile([self.scenario.command, 0.0, 0.0], (len(self.time), 1))
        if self.ground_force is None:
            self.ground_force = np.full(len(self.time), np.nan)
        if self.target is None:
            self.target = np.zeros((len(self.time), 0))
        if self.feet is None:
            self.feet = np.zeros((len(self.time), 0, 5))

    ARRAYS = (
        "time",
        "qpos",
        "qvel",
        "load",
        "upright",
        "trunk_pos",
        "com",
        "com_vel",
        "support",
        "slide_speed",
        "push_force",
        "lowest_contact_z",
        "edge_force",
        "push_force_x",
        "command",
        "ground_force",
        "target",
        "feet",
    )
    #: Arrays a run saved by an earlier version may not have (``__post_init__`` fills them).
    OPTIONAL = (
        "lowest_contact_z",
        "edge_force",
        "push_force_x",
        "command",
        "ground_force",
        "target",
        "feet",
    )

    def __len__(self) -> int:
        return len(self.time)

    def save(self, folder: Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "states.npz", **{name: getattr(self, name) for name in self.ARRAYS}
        )
        meta = {
            "schema": "creature-lab.robot-run/1",
            "scenario": self.scenario.model_dump(mode="json"),
            "scenario_hash": self.scenario.digest(),
            "joint_names": self.joint_names,
            "provenance": self.provenance,
        }
        atomic_write_text(folder / "robot_run.json", json.dumps(meta, indent=2) + "\n")
        return folder

    @classmethod
    def read(cls, folder: Path) -> RobotRun:
        folder = Path(folder)
        meta = json.loads((folder / "robot_run.json").read_text(encoding="utf-8"))
        with np.load(folder / "states.npz") as arrays:
            data = {
                name: arrays[name]
                for name in cls.ARRAYS
                if name in arrays.files or name not in cls.OPTIONAL
            }
        return cls(
            scenario=Scenario.model_validate(meta["scenario"]),
            joint_names=meta["joint_names"],
            provenance=meta.get("provenance", {}),
            **data,
        )
