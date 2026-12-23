"""The robots Creature Lab can check up, with their sources, licenses, and policies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

#: Every robot is controlled at 50 Hz. Kept here, with no numpy, because the plain install's
#: `creature-lab --help` reaches it through robots/pack.py.
CONTROL_HZ = 50


@dataclass(frozen=True)
class CheckupLevels:
    """The shove strengths, floors, batteries and loads a check-up tries on one robot."""

    shoves_n: tuple[float, ...]
    grips: tuple[float, ...] = (0.5, 0.3, 0.15)
    batteries_v: tuple[float, ...] = ()
    payloads_kg: tuple[float, ...] = ()


@dataclass(frozen=True)
class Staging:
    """Where a robot's model lives and how it is filmed and framed."""

    #: The robot's MuJoCo file, relative to the robot folder.
    model_file: str
    #: Name shown in the studio scene written next to the model.
    scene_name: str
    #: Side of one floor square in metres.
    tile_m: float
    #: Film camera distance in metres, and the height it looks at as a fraction of that distance.
    camera_distance: float
    look_height: float
    #: Height relative to Microduck (25 cm): sizes the shove arrow and the support outline.
    unit: float
    #: A shove of this many newtons draws a mid-length arrow.
    shove_reference_n: float
    #: Camera distance and look-at fraction in the classic editor's 3D view.
    editor_view: tuple[float, float]


@dataclass(frozen=True)
class PolicyInfo:
    key: str
    title: str
    summary: str
    #: Path inside the downloaded robot folder, or None for a policy bundled in the package.
    file: str | None = None
    #: True if, in our simulation, the policy stands back up after falling.
    gets_up: bool = False
    #: True when the title starts with a name ("Unitree ...") that keeps its capital mid-sentence.
    starts_with_name: bool = False
    #: A controller built into Creature Lab (``hold``) instead of a trained policy.
    builtin: str | None = None
    #: False for a trained policy that only stands or balances (``walks = false`` in a pack).
    trained_to_walk: bool = True

    @property
    def walks(self) -> bool:
        """False for a controller that only holds the robot still (the built-in ``hold``), or a
        policy its pack says only stands."""
        return self.builtin is None and self.trained_to_walk

    @property
    def in_sentence(self) -> str:
        """The title as it reads mid-sentence: "walk-only policy", "Unitree walking policy"."""
        return self.title if self.starts_with_name else self.title[0].lower() + self.title[1:]


@dataclass(frozen=True)
class RobotInfo:
    key: str
    title: str
    maker: str
    summary: str
    height_cm: int
    #: Name of the JSON manifest in ``creature_lab/robots/data``; None if nothing is downloaded.
    manifest: str | None
    #: Shown before the first download and printed on every report and video.
    license_notice: str
    #: Short credit line for videos and reports.
    credit: str
    #: True when the downloaded files may only be used non-commercially.
    non_commercial: bool
    policies: tuple[PolicyInfo, ...]
    default_policy: str
    #: Forward-speed command that gives a clear walking gait for this policy set.
    walk_command: float
    #: Seconds per stride, measured from the baseline run; shoves are spread across one stride.
    gait_period_s: float
    levels: CheckupLevels
    staging: Staging
    #: The folder that holds a user-added robot's files (a robot pack). None for the built-in
    #: robots, which live in the download cache.
    folder: Path | None = None
    #: True when the robot is run from a ``robot.toml`` (a user's pack or one bundled with
    #: Creature Lab) rather than by one of the hand-written adapters.
    pack: bool = False
    #: Extra credit lines for the end card of the film.
    film_credits: tuple[str, ...] = ()
    #: Rough seconds from nothing on disk to a finished first check-up on a laptop (download plus
    #: the fifty-odd runs), measured on a clean start. The app shows it and opens on the quickest.
    first_run_s: int = 0
    #: ``free`` (stands on the floor and can fall) or ``fixed`` (bolted down, like an arm).
    base: str = "free"
    #: A fixed robot's tip body, where a load hangs.
    tip: str | None = None
    #: True for a hand-written adapter that can run a policy file of yours in place of its own
    #: (same inputs and outputs): the Unitree G1, whose policy comes from unitree_rl_gym.
    takes_checkpoints: bool = False

    @property
    def accepts_checkpoints(self) -> bool:
        """Can a checkpoint (a policy file of yours) be added to this robot?"""
        return self.pack or self.takes_checkpoints

    def policy(self, key: str) -> PolicyInfo:
        for policy in self.policies:
            if policy.key == key:
                return policy
        known = ", ".join(p.key for p in self.policies)
        raise KeyError(f"{self.key} has no policy {key!r} (choose from: {known})")


ROBOTS: dict[str, RobotInfo] = {
    "microduck": RobotInfo(
        key="microduck",
        title="Microduck",
        maker="Pollen Robotics and Hugging Face",
        summary="A 25 cm, 800 g two-legged desk robot with 14 servos. Shown by NVIDIA at GTC "
        "Berlin in October 2026.",
        height_cm=25,
        manifest="microduck.json",
        license_notice=(
            "Microduck's model and policies are published by Pollen Robotics at "
            "github.com/pollen-robotics/microduck_rl and huggingface.co/pollen-robotics/"
            "microduck-policies. The code, model XML and policies are Apache-2.0, but the 3D mesh "
            "files (*.stl) are licensed CC BY-NC-SA 4.0: non-commercial, share-alike, credit "
            "Pollen Robotics. Creature Lab downloads them to your machine and never bundles them. "
            "Pictures and videos that show them must carry the credit line and stay "
            "non-commercial."
        ),
        credit="Microduck model by Pollen Robotics, CC BY-NC-SA 4.0",
        non_commercial=True,
        policies=(
            PolicyInfo(
                "velstand",
                "Walk + get-up policy",
                "Pollen's current default: walks, stands still at zero command, and gets up "
                "after a fall.",
                "policies/velstand.onnx",
                gets_up=True,
            ),
            PolicyInfo(
                "alpha_walking",
                "Walk-only policy",
                "An earlier walking policy. In our tests it does not get up after a fall.",
                "policies/alpha_walking.onnx",
            ),
        ),
        default_policy="velstand",
        walk_command=0.5,
        gait_period_s=0.4,
        levels=CheckupLevels((1, 2, 3, 4, 6, 8), (0.5, 0.3, 0.15), (6.5, 6.0), ()),
        staging=Staging(
            model_file="robot_groundcontact.xml",
            scene_name="Microduck",
            tile_m=0.12,
            camera_distance=0.62,
            look_height=0.12,
            unit=1.0,
            shove_reference_n=4.0,
            editor_view=(0.5, 0.2),
        ),
        film_credits=(
            "Policies: Pollen Robotics (Apache-2.0) · Servo model: Rhoban BAM (Apache-2.0) · "
            "Physics: MuJoCo",
        ),
        first_run_s=120,
    ),
    "unitree_g1": RobotInfo(
        key="unitree_g1",
        title="Unitree G1",
        maker="Unitree Robotics",
        summary="A 1.3 m humanoid. Creature Lab runs its 12 leg joints with Unitree's own "
        "pretrained walking policy; the arms are held still.",
        height_cm=130,
        manifest="unitree_g1.json",
        license_notice=(
            "The G1 model and walking policy come from github.com/unitreerobotics/"
            "unitree_rl_gym (BSD 3-Clause, Copyright Unitree Robotics). Creature Lab downloads "
            "the model on first use; the policy weights are bundled in converted form with the "
            "license text beside them."
        ),
        credit="Unitree G1 model and policy: Unitree Robotics, BSD 3-Clause",
        non_commercial=False,
        policies=(
            PolicyInfo(
                "motion",
                "Unitree walking policy",
                "Unitree's pretrained forward-walking policy. It has no fall recovery.",
                starts_with_name=True,
            ),
        ),
        default_policy="motion",
        walk_command=0.5,
        gait_period_s=0.8,
        levels=CheckupLevels((50, 100, 150, 200, 300), (0.5, 0.3, 0.15), (), (3, 6, 10)),
        staging=Staging(
            model_file="g1_12dof.xml",
            scene_name="Unitree G1",
            tile_m=0.5,
            camera_distance=2.5,
            look_height=0.34,
            unit=5.2,
            shove_reference_n=150.0,
            editor_view=(2.4, 0.32),
        ),
        film_credits=("Physics: MuJoCo",),
        first_run_s=45,
        takes_checkpoints=True,
    ),
}


def builtin_robots() -> dict[str, RobotInfo]:
    """The robots that ship with Creature Lab: the hand-written adapters, then bundled packs."""
    from creature_lab.robots.checkpoints import info_with_checkpoints
    from creature_lab.robots.pack import bundled_infos

    adapters = {
        key: info_with_checkpoints(info) if info.takes_checkpoints else info
        for key, info in ROBOTS.items()
    }
    return {**adapters, **bundled_infos()}


def all_robots() -> dict[str, RobotInfo]:
    """The built-in robots, then any robot packs the user has added (``robots add``)."""
    from creature_lab.robots.batch import once
    from creature_lab.robots.pack import registered_infos

    return once("robots", lambda: {**builtin_robots(), **registered_infos()})


def robot_info(key: str) -> RobotInfo:
    known = all_robots()
    try:
        return known[key]
    except KeyError:
        raise KeyError(f"unknown robot {key!r} (choose from: {', '.join(known)})") from None


def load_manifest(info: RobotInfo) -> dict:
    """The pinned download list: url, sha256 and size for every file."""
    if info.manifest is None:
        return {"files": []}
    text = resources.files("creature_lab.robots").joinpath("data", info.manifest).read_text("utf-8")
    return json.loads(text)
