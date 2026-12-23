"""Robot packs: bring your own MuJoCo robot and trained policy to the check-up.

A pack is a folder with a ``robot.toml``, a MuJoCo model (MJCF) and one or more trained
policies. The file says how the policy talks to the robot: which joints it drives, how an
observation is put together, how an action becomes a target pose, and the gains that turn a target
into torque. Creature Lab then runs the same shoves, floors and loads on it as on the built-in
robots and explains every fall.

This module is the schema, the registry of added packs and the conversion to a ``RobotInfo``. It
needs no simulator; ``packbot.py`` runs a pack and ``packcheck.py`` validates one.
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from functools import cache, lru_cache
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, ValidationError, ValidationInfo, field_validator, model_validator

from creature_lab.io_utils import atomic_write_text
from creature_lab.robots.catalog import (
    CONTROL_HZ,
    ROBOTS,
    CheckupLevels,
    PolicyInfo,
    RobotInfo,
    Staging,
)
from creature_lab.robots.fetch import cache_root
from creature_lab.schema.base import StrictModel

if TYPE_CHECKING:
    import numpy as np

PACK_FILE = "robot.toml"
SCHEMA_ID = "creature-lab.robot-pack/1"
_KEY = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_STANDARD_GRAVITY = 9.81

#: Observation pieces a policy can be built from, with how many numbers each one adds.
TERMS = (
    "base_lin_vel",  # trunk velocity in the trunk's own frame (3)
    "base_ang_vel",  # trunk angular velocity in the trunk's own frame (3)
    "projected_gravity",  # where "down" is in the trunk's frame (3)
    "command",  # the walking command: forward speed, then zeros (``size``)
    "joint_pos",  # joint angles minus the default pose (one per joint)
    "joint_vel",  # joint velocities (one per joint)
    "last_action",  # the policy's previous output (one per joint)
    "gait_phase",  # sin and cos of the stride clock (2)
    "sensor",  # a named MuJoCo sensor (its own width)
    "height_scan",  # height of a body above the ground on a grid around it (one per point)
)

#: Fractions of body weight tried as shoves, and of body mass tried as a carried load, when the
#: pack does not list its own. For a 35 kg humanoid this gives about 50-310 N and 3.5-10 kg.
_SHOVE_FRACTIONS = (0.15, 0.3, 0.45, 0.6, 0.9)
_LOAD_FRACTIONS = (0.1, 0.2, 0.3)
#: An arm (a fixed robot) is asked to hold loads at its tip up to its own mass.
_TIP_LOAD_FRACTIONS = (0.1, 0.25, 0.5, 1.0)


def _bundled_root() -> Traversable:
    return resources.files("creature_lab.robots").joinpath("data", "packs")


@lru_cache(maxsize=1)
def bundled_keys() -> tuple[str, ...]:
    """Keys of the robots whose ``robot.toml`` ships inside the package."""
    root = _bundled_root()
    if not root.is_dir():
        return ()
    return tuple(
        sorted(e.name for e in root.iterdir() if e.is_dir() and e.joinpath(PACK_FILE).is_file())
    )


class PackError(ValueError):
    """A pack that cannot be used; ``problems`` lists everything wrong, one line each."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems

    def __reduce__(self):  # so that it comes back whole from a worker process
        return type(self), (self.problems,)


class PackLicense(StrictModel):
    notice: str = Field(min_length=1, description="Shown before use and on every report.")
    credit: str = Field(min_length=1, description="One line printed on videos and reports.")
    non_commercial: bool = False


class JointSpec(StrictModel):
    #: Default pose in radians (or metres for a slide joint): the target when the action is 0.
    default: float = 0.0
    #: Stiffness and damping of the PD controller (``actuator = "pd"`` only).
    kp: float | None = Field(default=None, gt=0)
    kd: float | None = Field(default=None, ge=0)
    #: Torque at which the motor is "at its limit"; read from the model when left out.
    torque_limit: float | None = Field(default=None, gt=0)
    #: The motor's top speed in rad/s, when known (the hardware check compares against it).
    velocity_limit: float | None = Field(default=None, gt=0)
    #: This joint's own action scale, when it differs from the pack's ``action_scale``.
    action_scale: float | None = Field(default=None, gt=0)


class ObservationTerm(StrictModel):
    term: Literal[
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "command",
        "joint_pos",
        "joint_vel",
        "last_action",
        "gait_phase",
        "sensor",
        "height_scan",
    ]
    #: One number for every entry, or one per entry.
    scale: float | list[float] = 1.0
    #: ``command`` only: how many numbers the policy expects (forward speed first, then zeros).
    size: int | None = Field(default=None, ge=1, le=64)
    #: ``gait_phase`` only: seconds per stride.
    period_s: float | None = Field(default=None, gt=0)
    #: ``sensor`` only: the MuJoCo sensor to read.
    sensor: str | None = None
    #: ``height_scan`` only: the grid's length along the robot's heading and its width, in metres.
    grid_m: tuple[float, float] | None = None
    #: ``height_scan`` only: metres between neighbouring points of the grid.
    spacing_m: float | None = Field(default=None, gt=0)
    #: ``height_scan`` only: the largest height reported (what a ray that finds no ground reads).
    max_distance_m: float | None = Field(default=None, gt=0)
    #: ``height_scan`` only: the body the grid is centred on and turns with (default: the trunk).
    body: str | None = None
    #: Subtracted from the term's values before clipping and scaling (Isaac Lab's height scan
    #: subtracts 0.5 m).
    offset: float = 0.0
    #: Clip the values to this range (after the offset, before the scale), as the policy was
    #: trained.
    clip: tuple[float, float] | None = None
    #: How many control steps of this term the policy reads, oldest first (1: only the latest).
    history: int = Field(default=1, ge=1, le=64)

    @property
    def scan_points(self) -> np.ndarray:
        """(n, 2) grid offsets of a ``height_scan``: x varies fastest, then y (mjlab's order)."""
        # numpy comes with the robot extras; `creature-lab --help` imports this module without them.
        import numpy as np

        length, width = self.grid_m or (0.0, 0.0)
        step = self.spacing_m or 1.0
        xs = np.arange(-length / 2, length / 2 + step * 0.5, step)
        ys = np.arange(-width / 2, width / 2 + step * 0.5, step)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

    @model_validator(mode="after")
    def _term_fields(self) -> ObservationTerm:
        scan = self.term == "height_scan"
        if scan and (self.grid_m is None or self.spacing_m is None or self.max_distance_m is None):
            raise ValueError("height_scan needs grid_m, spacing_m and max_distance_m")
        if scan and min(self.grid_m or (0.0,)) < 0:
            raise ValueError("height_scan: grid_m must not be negative")
        scan_fields = (self.grid_m, self.spacing_m, self.max_distance_m, self.body)
        if not scan and any(value is not None for value in scan_fields):
            raise ValueError("grid_m, spacing_m, max_distance_m and body are only for height_scan")
        if self.term == "gait_phase" and self.period_s is None:
            raise ValueError("gait_phase needs period_s (seconds per stride)")
        if self.term == "sensor" and not self.sensor:
            raise ValueError("sensor needs the sensor's name")
        if self.term != "gait_phase" and self.period_s is not None:
            raise ValueError("period_s is only for gait_phase")
        if self.term != "sensor" and self.sensor is not None:
            raise ValueError("sensor is only for term = 'sensor'")
        if self.term != "command" and self.size is not None:
            raise ValueError("size is only for command")
        if self.term == "gait_phase" and not isinstance(self.scale, float | int):
            raise ValueError("gait_phase takes a single scale")
        return self


#: Controllers built into Creature Lab, for a robot that has no trained policy yet. ``hold`` keeps
#: every joint at its default angle (the pose the robot was imported in).
BUILTIN_POLICIES = ("hold",)


class PolicySpec(StrictModel):
    key: str
    title: str = Field(min_length=1)
    summary: str = ""
    #: ``.onnx`` (one input, one output) or ``.npz`` (LSTM + MLP head, see docs/ROBOT_PACKS.md).
    file: str | None = Field(default=None, min_length=1)
    #: A controller built into Creature Lab instead of a file: ``hold`` (see BUILTIN_POLICIES).
    builtin: Literal["hold"] | None = None
    #: True if, in simulation, this policy stands back up after falling.
    gets_up: bool = False
    #: False for a trained policy that only stands or balances: its check-up is then a standing
    #: check (shoves and loads while it stands), not walks over stairs, ramps and floors.
    walks: bool = True
    #: True when the title starts with a name ("Unitree ...") that keeps its capital.
    starts_with_name: bool = False
    #: This policy's own observation list, when it reads something the pack's list does not (a
    #: policy trained on rough ground that also reads a ``height_scan``, say).
    observation: list[ObservationTerm] | None = Field(default=None, min_length=1)

    @field_validator("key")
    @classmethod
    def _key_shape(cls, value: str) -> str:
        if not _KEY.match(value):
            raise ValueError(
                "use lowercase letters, digits and underscores, starting with a letter"
            )
        return value

    @model_validator(mode="after")
    def _file_or_builtin(self) -> PolicySpec:
        if (self.file is None) == (self.builtin is None):
            raise ValueError("give the policy a file, or builtin = 'hold', not both")
        return self


class ImportRecord(StrictModel):
    """Where an imported robot came from, and every value the import had to assume."""

    #: The URDF or MuJoCo file it was imported from (its name), and that file's SHA-256.
    source: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    #: Values the source did not give, each with what was used instead.
    assumed: list[str] = Field(default_factory=list)
    #: What the import changed or left out (meshes converted, a ground plane removed...).
    notes: list[str] = Field(default_factory=list)


class LevelsSpec(StrictModel):
    #: Shove strengths in newtons; default: fractions of body weight.
    shoves_n: list[float] | None = None
    #: Floor grip multipliers; 1 is the model's own.
    grips: list[float] = [0.5, 0.3, 0.15]
    #: Extra trunk mass in kilograms; default: fractions of the robot's mass.
    payloads_kg: list[float] | None = None

    @field_validator("shoves_n", "payloads_kg", "grips")
    @classmethod
    def _positive(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and any(v <= 0 for v in value):
            raise ValueError("every level must be above zero")
        return value


class ViewSpec(StrictModel):
    #: Film camera distance in metres; default from the height.
    camera_distance_m: float | None = Field(default=None, gt=0)
    #: Side of one floor square in metres; default from the height.
    floor_tile_m: float | None = Field(default=None, gt=0)


class PackSpec(StrictModel):
    """The contents of ``robot.toml``."""

    schema_id: Literal["creature-lab.robot-pack/1"] = SCHEMA_ID
    key: str
    title: str = Field(min_length=1)
    maker: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    height_cm: int = Field(gt=0, le=500)
    mass_kg: float = Field(gt=0, le=2000)
    license: PackLicense
    #: The MuJoCo model, relative to the pack folder. It must not contain a ground plane.
    model: str = Field(min_length=1)
    #: Name of the trunk body. On a free robot it carries the free joint and is the part that
    #: counts as "upright"; on a fixed one (an arm) it is the base bolted to the world.
    trunk: str = Field(min_length=1)
    #: ``free``: the robot stands on the floor and can fall over (a legged or wheeled robot).
    #: ``fixed``: its base is bolted down (an arm); loads and pushes go to its ``tip``.
    base: Literal["free", "fixed"] = "free"
    #: A fixed robot's tip (its hand or tool flange): the body a load hangs from.
    tip: str | None = Field(default=None, min_length=1)
    #: Physics step in seconds. Control runs at 50 Hz, so this must divide 0.02.
    physics_dt: float = Field(gt=0, le=0.02)
    #: ``pd``: Creature Lab computes torque from the gains below (the model's actuators are
    #: plain motors). ``position``: the model's actuators are position servos that hold their own
    #: gains; the target is sent as the control.
    actuator: Literal["pd", "position"] = "pd"
    #: Target pose = default pose + action x action_scale. A joint can set its own; this is the
    #: one for every joint that does not (and may be left out when every joint sets one).
    action_scale: float | None = Field(default=None, gt=0)
    #: Optional clip applied to the policy output before scaling.
    action_clip: float | None = Field(default=None, gt=0)
    #: Every actuated joint, in the order the policy outputs its actions.
    joints: dict[str, JointSpec]
    #: What the trained policies read; may be left out when every policy is built in.
    observation: list[ObservationTerm] = Field(default_factory=list)
    policies: list[PolicySpec] = Field(min_length=1)
    #: Forward-speed command that gives a clear walk (0..1; what the policy was trained on).
    walk_command: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Seconds per stride; shoves are spread across one stride.
    gait_period_s: float = Field(gt=0, le=10)
    #: Rough seconds from nothing on disk to a first check-up, for a pack bundled with Creature
    #: Lab (the app opens on the quickest robot). A user's pack leaves it at 0.
    first_run_s: int = Field(default=0, ge=0, le=3600)
    #: Trunk height at the start, if the model's own default is not right.
    spawn_height_m: float | None = Field(default=None, gt=0)
    levels: LevelsSpec = LevelsSpec()
    view: ViewSpec = ViewSpec()
    #: Set by ``robots import``: the source file and what it had to assume.
    imported: ImportRecord | None = None

    @field_validator("key")
    @classmethod
    def _key_shape(cls, value: str, info: ValidationInfo) -> str:
        if not _KEY.match(value):
            raise ValueError(
                "use 2-40 lowercase letters, digits and underscores, starting with a letter"
            )
        own = bool(info.context and info.context.get("bundled"))  # a bundled pack is its own key
        if value in ROBOTS or (value in bundled_keys() and not own):
            raise ValueError(f"{value!r} is a built-in robot; pick another key")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> PackSpec:
        steps = round(1.0 / CONTROL_HZ / self.physics_dt)
        if steps < 1 or abs(steps * self.physics_dt - 1.0 / CONTROL_HZ) > 1e-9:
            raise ValueError(
                f"physics_dt = {self.physics_dt:g} does not divide the {CONTROL_HZ} Hz control "
                "step (0.02 s); use 0.02 / n, for example 0.005, 0.004 or 0.002"
            )
        if not self.joints:
            raise ValueError("joints: list at least one joint")
        if self.actuator == "pd":
            lacking = [
                name for name, joint in self.joints.items() if joint.kp is None or joint.kd is None
            ]
            if lacking:
                raise ValueError(
                    f"joints without kp and kd: {', '.join(lacking)} (actuator = 'pd' needs both; "
                    "use actuator = 'position' if the model's servos hold their own gains)"
                )
        unscaled = [name for name, joint in self.joints.items() if joint.action_scale is None]
        if self.action_scale is None and unscaled:
            raise ValueError(
                f"action_scale: set it once for the pack, or on every joint (missing on: "
                f"{', '.join(unscaled)})"
            )
        keys = [policy.key for policy in self.policies]
        if len(set(keys)) != len(keys):
            raise ValueError("policies: every key must be different")
        unread = [
            p.key for p in self.policies if p.file and not (p.observation or self.observation)
        ]
        if unread:
            raise ValueError(
                "observation: list what the trained policies read "
                f"(missing for: {', '.join(unread)})"
            )
        if self.base == "fixed" and self.tip is None:
            raise ValueError(
                "tip: name the body a fixed robot holds loads with (its hand or flange)"
            )
        if self.base == "free" and self.tip is not None:
            raise ValueError("tip is only for a fixed robot (base = 'fixed')")
        joints = len(self.joints)
        lists = [("observation", self.observation)] + [
            (f"policies.{p.key}.observation", p.observation) for p in self.policies if p.observation
        ]
        for where, terms in lists:
            for index, term in enumerate(terms):
                width = _term_width(term, joints)
                if isinstance(term.scale, list) and width is not None and len(term.scale) != width:
                    raise ValueError(
                        f"{where}[{index}] ({term.term}): scale has {len(term.scale)} numbers "
                        f"but the term has {width}"
                    )
        return self

    def observation_for(self, policy: str | None = None) -> list[ObservationTerm]:
        """The observation list ``policy`` reads: its own, else the pack's."""
        for entry in self.policies:
            if entry.key == policy and entry.observation:
                return entry.observation
        return self.observation

    @property
    def substeps(self) -> int:
        return round(1.0 / CONTROL_HZ / self.physics_dt)

    def observation_length(
        self, sensor_widths: dict[str, int] | None = None, policy: str | None = None
    ) -> int | None:
        """How many numbers ``policy``'s observation holds; None while a sensor's width is
        unknown."""
        total = 0
        for term in self.observation_for(policy):
            width = _term_width(term, len(self.joints), sensor_widths)
            if width is None:
                return None
            total += width
        return total


def _term_width(
    term: ObservationTerm, joints: int, sensor_widths: dict[str, int] | None = None
) -> int | None:
    fixed = {
        "base_lin_vel": 3,
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "gait_phase": 2,
        "joint_pos": joints,
        "joint_vel": joints,
        "last_action": joints,
    }
    if term.term in fixed:
        width = fixed[term.term]
    elif term.term == "command":
        width = term.size or 3
    elif term.term == "height_scan":
        width = len(term.scan_points)
    else:
        width = (sensor_widths or {}).get(term.sensor or "")
    return None if width is None else width * term.history


@dataclass(frozen=True)
class Pack:
    """A parsed ``robot.toml`` and the folder it was read from."""

    spec: PackSpec
    folder: Path

    @property
    def model_path(self) -> Path:
        return self.folder / self.spec.model

    def policy_path(self, key: str) -> Path | None:
        """The policy's file, or None for a built-in controller."""
        for policy in self.spec.policies:
            if policy.key == key:
                return None if policy.file is None else self.folder / policy.file
        raise KeyError(key)

    def builtin(self, key: str) -> str | None:
        """The built-in controller a policy is (``hold``), or None for a trained file."""
        for policy in self.spec.policies:
            if policy.key == key:
                return policy.builtin
        raise KeyError(key)


def _describe(error: ValidationError) -> list[str]:
    lines = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "robot.toml"
        message = item["msg"].removeprefix("Value error, ")
        lines.append(f"{where}: {message}")
    return lines


def pack_file(path: Path) -> Path:
    """``robot.toml`` for a pack folder, or the file itself when given one."""
    path = Path(path).expanduser()
    return path if path.is_file() else path / PACK_FILE


def parse_pack(text: str, *, bundled: bool = False) -> PackSpec:
    """Parse the text of a ``robot.toml``; raises ``PackError`` listing every problem."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise PackError([f"robot.toml is not valid TOML: {error}"]) from error
    try:
        return PackSpec.model_validate(data, context={"bundled": bundled})
    except ValidationError as error:
        raise PackError(_describe(error)) from error


def load_pack(path: Path) -> Pack:
    """Read a pack from its folder (or its ``robot.toml``)."""
    file = pack_file(path)
    if not file.is_file():
        raise PackError([f"no {PACK_FILE} in {Path(path).expanduser()}"])
    from creature_lab.robots.checkpoints import with_checkpoints

    spec = parse_pack(file.read_text(encoding="utf-8"))
    folder = file.parent.resolve()
    # Checkpoints a person added belong to the robot in the list: a folder being checked or
    # imported that happens to share its key does not get them.
    listed = _read_registry().get(spec.key)
    if listed is not None and Path(listed).resolve() == folder:
        spec = with_checkpoints(spec)
    return Pack(spec, folder)


def missing_files(pack: Pack) -> list[str]:
    """The model and policy files the pack names that are not on disk."""
    wanted = [("model", pack.spec.model)] + [
        (f"policy {policy.key}", policy.file) for policy in pack.spec.policies if policy.file
    ]
    return [
        f"{label}: {name} not found" for label, name in wanted if not (pack.folder / name).is_file()
    ]


def _round_2(value: float) -> float:
    """Two significant figures: 51.45 -> 51, 308.7 -> 310, 3.4 -> 3.4."""
    return float(f"{value:.2g}")


def default_levels(
    mass_kg: float, base: str = "free"
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(shoves in newtons, carried loads in kilograms) scaled to the robot's mass; an arm's loads
    are held at its tip."""
    weight_n = mass_kg * _STANDARD_GRAVITY
    shoves = tuple(_round_2(weight_n * f) for f in _SHOVE_FRACTIONS)
    fractions = _TIP_LOAD_FRACTIONS if base == "fixed" else _LOAD_FRACTIONS
    loads = tuple(_round_2(mass_kg * f) for f in fractions)
    return shoves, loads


def pack_info(pack: Pack, *, bundled: bool = False) -> RobotInfo:
    """The catalog entry for a pack, so the check-up and the app treat it like any robot.

    A bundled pack's model and meshes are downloaded into the cache (``<key>.json`` lists them),
    where its ``robot.toml`` and policies are copied; a user's pack lives in its own folder.
    """
    spec = pack.spec
    shoves, loads = default_levels(spec.mass_kg, spec.base)
    levels = CheckupLevels(
        shoves_n=tuple(spec.levels.shoves_n or shoves),
        grips=tuple(spec.levels.grips),
        payloads_kg=tuple(spec.levels.payloads_kg or loads),
    )
    height_m = spec.height_cm / 100.0
    distance = spec.view.camera_distance_m or max(0.5, 1.9 * height_m)
    staging = Staging(
        model_file=spec.model,
        scene_name=spec.title,
        tile_m=spec.view.floor_tile_m or min(0.6, max(0.1, 0.4 * height_m)),
        camera_distance=distance,
        look_height=round(0.45 * height_m / distance, 3),
        unit=spec.height_cm / 25.0,
        shove_reference_n=levels.shoves_n[len(levels.shoves_n) // 2],
        editor_view=(round(0.95 * distance, 2), round(0.45 * height_m / (0.95 * distance), 3)),
    )
    policies = tuple(
        PolicyInfo(
            p.key,
            p.title,
            p.summary,
            p.file,
            gets_up=p.gets_up,
            starts_with_name=p.starts_with_name,
            builtin=p.builtin,
            trained_to_walk=p.walks,
        )
        for p in spec.policies
    )
    return RobotInfo(
        key=spec.key,
        title=spec.title,
        maker=spec.maker,
        summary=spec.summary,
        height_cm=spec.height_cm,
        license_notice=spec.license.notice,
        credit=spec.license.credit,
        non_commercial=spec.license.non_commercial,
        policies=policies,
        default_policy=policies[0].key,
        walk_command=spec.walk_command,
        gait_period_s=spec.gait_period_s,
        levels=levels,
        staging=staging,
        folder=None if bundled else pack.folder,
        pack=True,
        manifest=f"{spec.key}.json" if bundled else None,
        first_run_s=spec.first_run_s,
        base=spec.base,
        tip=spec.tip,
    )


@cache
def _bundled_spec(key: str) -> PackSpec:
    text = _bundled_root().joinpath(key, PACK_FILE).read_text(encoding="utf-8")
    return parse_pack(text, bundled=True)


def bundled_pack(key: str) -> Pack:
    """A bundled pack, read from the package and located in the download cache."""
    from creature_lab.robots.checkpoints import with_checkpoints

    return Pack(with_checkpoints(_bundled_spec(key)), cache_root() / key)


def pack_for(key: str) -> Pack:
    """The pack that runs ``key``: a bundled one from the package, else the user's folder.

    A bundled robot must be downloaded (its model and meshes); asking checks that, and copies its
    pack files into place, so a run never uses a stale policy file from an older version.
    """
    from creature_lab.robots.batch import once

    return once(("pack", key), lambda: _read_pack_for(key))


def _read_pack_for(key: str) -> Pack:
    from creature_lab.robots.fetch import is_installed, robot_dir

    if key in bundled_keys():
        if not is_installed(key):  # also copies the bundled files beside the download
            raise FileNotFoundError(
                f"{key} is not downloaded yet; run: creature-lab robots fetch {key}"
            )
        return bundled_pack(key)
    return load_pack(robot_dir(key))


def bundled_infos() -> dict[str, RobotInfo]:
    return {key: pack_info(bundled_pack(key), bundled=True) for key in bundled_keys()}


def _copy_tree(source: Traversable, target: Path) -> None:
    for entry in source.iterdir():
        destination = target / entry.name
        if entry.is_dir():
            _copy_tree(entry, destination)
            continue
        data = entry.read_bytes()
        if not destination.is_file() or destination.read_bytes() != data:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)


def sync_bundled(key: str) -> Path:
    """Copy a bundled pack's ``robot.toml`` and policies beside its downloaded model.

    Cheap and safe to repeat: only files that are missing or differ are written, so a newer
    Creature Lab's policies replace an older copy.
    """
    folder = cache_root() / key
    _copy_tree(_bundled_root().joinpath(key), folder)
    return folder


# ---- the registry of added packs ------------------------------------------------------------


def registry_path() -> Path:
    """The list of added packs lives beside the download cache (and moves with its override)."""
    return cache_root() / "packs.json"


def name_taken(key: str, folder: Path) -> str | None:
    """What to say when ``key`` is already in the list from another folder (None when it is free,
    or it is this folder)."""
    owner = _read_registry().get(key)
    if not owner or Path(owner).resolve() == Path(folder).resolve():
        return None
    if not (Path(owner) / PACK_FILE).is_file():
        return None  # the listed folder is gone: adding this one replaces it
    return (
        f"A robot called {key!r} is already in the list, from {owner}. Remove that one first "
        f"(Remove on its card, or creature-lab robots remove {key}), or give this pack another "
        "key in its robot.toml."
    )


def _read_registry() -> dict[str, str]:
    try:
        data = json.loads(registry_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    packs = data.get("packs") if isinstance(data, dict) else None
    return {str(k): str(v) for k, v in packs.items()} if isinstance(packs, dict) else {}


def _write_registry(packs: dict[str, str]) -> None:
    atomic_write_text(registry_path(), json.dumps({"packs": packs}, indent=2) + "\n")


def register_pack(path: Path) -> RobotInfo:
    """Remember a pack folder so every command and the app list it. Does not copy anything."""
    pack = load_pack(path)
    problems = missing_files(pack)
    if problems:
        raise PackError(problems)
    clash = name_taken(pack.spec.key, pack.folder)
    if clash:
        raise PackError([clash])
    packs = _read_registry()
    packs[pack.spec.key] = str(pack.folder)
    _write_registry(packs)
    return pack_info(pack)


def unregister_pack(key: str) -> Path:
    """Forget a pack (its files are left alone) and return the folder it pointed at."""
    packs = _read_registry()
    if key not in packs:
        raise KeyError(key)
    folder = Path(packs.pop(key))
    _write_registry(packs)
    return folder


_cache: dict[Path, tuple[tuple[float, float], RobotInfo]] = {}


def registry_status() -> dict[str, tuple[Path, RobotInfo | None, str]]:
    """Every added pack: its folder, its catalog entry, and what is wrong with it (or "")."""
    status: dict[str, tuple[Path, RobotInfo | None, str]] = {}
    for key, folder in _read_registry().items():
        file = pack_file(Path(folder))
        try:
            from creature_lab.robots.checkpoints import stamp as checkpoints_stamp

            stamp = (file.stat().st_mtime, checkpoints_stamp())  # the pack, and checkpoints added
            cached = _cache.get(file)
            if cached and cached[0] == stamp:
                info = cached[1]
            else:
                info = pack_info(load_pack(file))
                _cache[file] = (stamp, info)
            if info.key != key:
                raise PackError([f"robot.toml now says key {info.key!r}, not {key!r}"])
            status[key] = (Path(folder), info, "")
        except (OSError, PackError) as error:
            reason = error.problems[0] if isinstance(error, PackError) else str(error)
            status[key] = (Path(folder), None, reason)
    return status


def registered_infos() -> dict[str, RobotInfo]:
    """Catalog entries of the added packs that can still be read."""
    return {key: info for key, (_, info, _) in registry_status().items() if info is not None}


def sensor_widths(model: Any) -> dict[str, int]:
    """Sensor name -> width, for a compiled MuJoCo model."""
    import mujoco

    widths = {}
    for index in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, index)
        if name:
            widths[name] = int(model.sensor_dim[index])
    return widths
