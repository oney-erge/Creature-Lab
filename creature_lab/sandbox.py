"""The Creature Lab sandbox: write a disturbance, a technique or a fall rule, try it on a robot.

    from creature_lab.sandbox import disturbance, run_test

    @disturbance(label="A sideways breeze", params={"force_n": 20.0})
    def breeze(world, t, force_n):
        world.push((0.0, force_n, 0.0))

    run, why = run_test("unitree_g1_29dof", disturbances=["breeze"], push_n=300)
    print(why.verdict, why.cause_text)

Plug-ins can be named as ``"moon"``, ``"gust:weight_fraction=0.3"``, ``("gust", {...})`` or
``{"name": "gust", "params": {...}}``. Runs need the ``robots`` extra; downloading a robot needs
its license accepted (``download_robot(..., accept_license=True)``). See docs/SANDBOX.md.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from creature_lab.robots.plugins import (
    Finding,
    Kind,
    Plugin,
    PluginError,
    TechniqueContext,
    World,
    add_folder,
    disturbance,
    fall_rule,
    load_plugins,
    parse_spec,
    plugin_folders,
    plugins,
    problems,
    remove_folder,
    resolve,
    technique,
    template,
)
from creature_lab.robots.types import PluginUse, Scenario

if TYPE_CHECKING:
    from creature_lab.robots.analysis import RunAnalysis
    from creature_lab.robots.checkup import Checkup
    from creature_lab.robots.compare import Comparison
    from creature_lab.robots.types import RobotRun

__all__ = [
    "Finding",
    "Plugin",
    "PluginError",
    "LicenseNotAccepted",
    "TechniqueContext",
    "World",
    "add_folder",
    "compare",
    "disturbance",
    "download_robot",
    "fall_rule",
    "load_plugins",
    "plugin_folders",
    "plugins",
    "problems",
    "remove_folder",
    "robot_key",
    "run_checkup",
    "run_test",
    "scenario",
    "technique",
    "template",
]

PluginSpec = str | tuple[str, dict] | dict | PluginUse


class LicenseNotAccepted(PermissionError):
    """The robot is not downloaded and its license has not been accepted; ``notice`` says what
    a person agrees to."""

    def __init__(self, robot: str, notice: str) -> None:
        super().__init__(
            f"{robot} is not downloaded yet. Read its license notice, and if you agree, download "
            f"it with accept_license=True.\n\n{notice}"
        )
        self.robot = robot
        self.notice = notice


def robot_key(robot: str) -> str:
    """``unitree-g1`` or ``unitree_g1`` -> ``unitree_g1`` (fails with the valid choices)."""
    from creature_lab.robots.catalog import all_robots

    key = robot.strip().replace("-", "_")
    known = all_robots()
    if key not in known:
        raise KeyError(f"no robot {robot!r}; choose one of: {', '.join(known)}")
    return key


def uses(kind: Kind, items: Iterable[PluginSpec] | None) -> list[PluginUse]:
    """Plug-ins named any of the accepted ways, with every setting filled in."""
    found = []
    for item in items or ():
        if isinstance(item, PluginUse):
            found.append(resolve(kind, item.name, item.params))
        elif isinstance(item, str):
            found.append(parse_spec(kind, item))
        elif isinstance(item, tuple) and len(item) == 2:
            found.append(resolve(kind, str(item[0]), dict(item[1])))
        elif isinstance(item, dict) and "name" in item:
            found.append(resolve(kind, str(item["name"]), item.get("params") or {}))
        else:
            raise PluginError(f"cannot read the {kind} {item!r}")
    return found


def scenario(
    robot: str,
    policy: str | None = None,
    *,
    disturbances: Iterable[PluginSpec] = (),
    techniques: Iterable[PluginSpec] = (),
    terrain: Any = None,
    **fields: Any,
) -> Scenario:
    """A validated scenario. ``terrain`` may be a course key such as ``terrain_stairs_4cm``."""
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.terrain import course
    from creature_lab.robots.terrain import key as terrain_key

    load_plugins()
    key = robot_key(robot)
    info = robot_info(key)
    if isinstance(terrain, str):
        options = {terrain_key(t): t for t in course(info.height_cm)}
        if terrain not in options:
            raise KeyError(f"no terrain {terrain!r} for {key}; choose one of: {', '.join(options)}")
        terrain = options[terrain]
    fields.setdefault("command", info.walk_command)
    return Scenario(
        robot=key,
        policy=policy or info.default_policy,
        terrain=terrain,
        disturbances=uses("disturbance", disturbances),
        techniques=uses("technique", techniques),
        **fields,
    )


def _require_installed(key: str) -> None:
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.fetch import is_installed

    if not is_installed(key):
        raise LicenseNotAccepted(key, robot_info(key).license_notice)


def download_robot(
    robot: str, *, accept_license: bool = False, progress: Callable[[str], None] | None = None
) -> Path:
    """Download a robot's files after its license is accepted; returns its folder.

    Without ``accept_license=True`` this only raises ``LicenseNotAccepted`` with the notice:
    accepting is the person's decision, so show them the notice first.
    """
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.fetch import ensure_robot, is_installed, robot_dir

    key = robot_key(robot)
    if is_installed(key):
        info = robot_info(key)
        return info.folder if info.folder is not None else robot_dir(key)
    if not accept_license:
        raise LicenseNotAccepted(key, robot_info(key).license_notice)
    return ensure_robot(key, progress=progress)


def run_test(
    robot: str,
    policy: str | None = None,
    *,
    disturbances: Iterable[PluginSpec] = (),
    techniques: Iterable[PluginSpec] = (),
    save_to: Path | None = None,
    **fields: Any,
) -> tuple[RobotRun, RunAnalysis]:
    """Run one test (about a second for most robots) and explain it."""
    from creature_lab.robots.analysis import analyze
    from creature_lab.robots.api import run_scenario

    chosen = scenario(robot, policy, disturbances=disturbances, techniques=techniques, **fields)
    _require_installed(chosen.robot)
    run = run_scenario(chosen, save_to=save_to)
    return run, analyze(run)


def run_checkup(
    robot: str,
    policy: str | None = None,
    out_dir: Path | None = None,
    *,
    disturbances: Iterable[PluginSpec] = (),
    techniques: Iterable[PluginSpec] = (),
    progress: Callable[[str], None] | None = None,
    weak_joint: str | None = None,
    workers: int | None = 1,
) -> Checkup:
    """The full check-up (every shove, terrain and damage test) with the plug-ins on every test.

    Give the same ``weak_joint`` to every check-up you mean to compare. ``workers=8`` runs eight
    tests at a time, in processes started fresh: a script that asks for it needs the usual
    ``if __name__ == "__main__":`` guard, and plug-ins declared in the script itself run one test
    at a time all the same."""
    from creature_lab.robots.catalog import robot_info
    from creature_lab.robots.checkup import run_checkup as full_checkup

    load_plugins()
    key = robot_key(robot)
    _require_installed(key)
    chosen = policy or robot_info(key).default_policy
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = Path("outputs") / "checkup" / f"{key}-{chosen}-{stamp}"
    return full_checkup(
        key,
        chosen,
        Path(out_dir),
        progress=progress,
        disturbances=uses("disturbance", disturbances),
        techniques=uses("technique", techniques),
        weak_joint_name=weak_joint,
        workers=workers,
    )


def compare(
    before: Checkup | Path | str, after: Checkup | Path | str, *, allow_legacy: bool = False
) -> Comparison:
    """What got better or worse between two check-ups of one robot (saved folders or results).

    ``status`` says whether the comparison is a pass, a regression or inconclusive."""
    from creature_lab.robots.checkup import Checkup, read_checkup
    from creature_lab.robots.compare import compare_checkups, find_checkup

    def read(item: Checkup | Path | str) -> Checkup:
        if isinstance(item, Checkup):
            return item
        return read_checkup(find_checkup(Path(item)))

    return compare_checkups(read(before), read(after), allow_legacy=allow_legacy)
