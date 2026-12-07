"""Check a robot for what does not add up, and draw it: the companions to a drafted robot.

``check_robot`` looks at a robot (imported or drafted) the way a careful colleague would before
trusting a simulation of it: parts that overlap at rest, motors that cannot hold even the
default pose, a total mass that differs from what its documents state, and whether it stands
(or, for an arm, holds) by itself. ``picture`` draws it in its default pose, to compare with the
drawings it came from.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from creature_lab.robots.catalog import robot_info
from creature_lab.robots.types import Scenario

#: Parts closer than this at rest (metres of overlap) are reported.
_OVERLAP_M = 0.002
#: A total mass this far (as a share) from the documents' figure is a problem.
_MASS_SHARE = 0.1
#: A motor past this share of its torque just holding still is worth a note.
_BUSY = 0.8


def _built(robot: str):
    from creature_lab.robots.api import make_robot

    info = robot_info(robot)
    policy = next((p.key for p in info.policies if not p.walks), info.default_policy)
    built = make_robot(Scenario(robot=robot, policy=policy, seconds=1.0))
    mujoco.mj_forward(built.model, built.data)
    return built


def _name(model, kind, index: int) -> str:
    return mujoco.mj_id2name(model, kind, index) or f"#{index}"


def check_robot(robot: str, total_mass_kg: float | None = None) -> dict:
    """What does not add up about ``robot``: ``problems`` to fix, ``notes`` worth knowing."""
    from creature_lab.robots.pack import pack_for
    from creature_lab.robots.packcheck import validate_pack
    from creature_lab.robots.torques import motor_sizing

    info = robot_info(robot)
    problems: list[str] = []
    notes: list[str] = []
    facts: dict[str, str] = {}

    if info.pack:
        report = validate_pack(pack_for(robot).folder)
        problems += report.errors
        notes += report.warnings
        facts.update({k: v for k, v in report.facts.items() if k.startswith("trial")})

    built = _built(robot)
    model, data = built.model, built.data
    mass = float(sum(model.body_mass))
    facts["mass"] = f"{mass:.3g} kg"
    if total_mass_kg is not None and abs(mass - total_mass_kg) > _MASS_SHARE * total_mass_kg:
        problems.append(
            f"The parts weigh {mass:.3g} kg together, but the documents say {total_mass_kg:g} kg: "
            "a part's mass is missing or wrong"
        )

    ground = getattr(built, "_ground", set())
    touching = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        if contact.geom1 in ground or contact.geom2 in ground or contact.dist > -_OVERLAP_M:
            continue
        a = _name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[contact.geom1]))
        b = _name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[contact.geom2]))
        if a == b:
            continue
        pair = tuple(sorted((a, b)))
        if pair not in touching:
            touching.add(pair)
            problems.append(
                f"{pair[0]} and {pair[1]} overlap by {-1000 * contact.dist:.0f} mm in the default "
                "pose: a size, a joint position or the default pose is off"
            )

    sizing = motor_sizing(robot, samples=0)  # the default pose is the question here
    for row in sizing.rows:
        share = row.holding / row.limit if row.limit else float("inf")
        if share > 1.0:
            problems.append(
                f"{row.joint} needs {row.holding:.3g} to hold the default pose but its motor gives "
                f"{row.limit:.3g}: the torque, a part's mass or the pose is off"
            )
        elif share > _BUSY:
            notes.append(
                f"{row.joint} works at {100 * share:.0f}% of its torque just holding still"
            )
    facts["motor sizing"] = sizing.summary()
    return {
        "robot": robot,
        "ok": not problems,
        "problems": problems,
        "notes": notes,
        "facts": facts,
    }


def can_draw() -> bool:
    """False on Linux with no display and no headless GL chosen: MuJoCo's default (a GLFW window)
    cannot start there, so do not try."""
    import os
    import sys

    if not sys.platform.startswith("linux"):
        return True
    chosen = os.environ.get("MUJOCO_GL", "").lower()
    if chosen in ("egl", "osmesa"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def picture(robot: str, path: Path, width: int = 720, height: int = 540) -> Path:
    """Draw ``robot`` in its default pose, three-quarters on, into a PNG at ``path``."""
    from PIL import Image

    built = _built(robot)
    model, data = built.model, built.data
    # Framed on everything it reaches, not its height: an arm can reach far more than it stands.
    ground = getattr(built, "_ground", set())
    parts = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) > 0 and g not in ground]
    radius = model.geom_rbound[parts][:, None]
    low = (data.geom_xpos[parts] - radius).min(axis=0)
    high = (data.geom_xpos[parts] + radius).max(axis=0)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (low + high) / 2
    camera.distance = max(0.3, 1.6 * float(np.max(high - low)))
    camera.azimuth, camera.elevation = 135.0, -18.0
    if not can_draw():
        raise RuntimeError(
            "this computer has no display to draw on; on a server, set MUJOCO_GL=egl (or osmesa)"
        )
    try:
        renderer = mujoco.Renderer(model, height, width)
    except Exception as error:  # no OpenGL here (a headless server without MUJOCO_GL)
        raise RuntimeError(
            f"this computer cannot draw the robot ({error}); on a server, set MUJOCO_GL=egl"
        ) from error
    try:
        renderer.update_scene(data, camera)
        pixels = renderer.render()
    finally:
        renderer.close()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(pixels)).save(path)
    return path
