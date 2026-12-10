"""Import a robot from a URDF or MuJoCo model (MJCF) as a robot pack that needs no trained policy.

``import_robot`` reads the file with MuJoCo's own parser and writes a pack folder: a MuJoCo model
with a position servo on every joint, its meshes beside it, and a ``robot.toml`` whose built-in
``hold`` policy keeps the robot in its default pose. A free robot (one that stands on its feet)
then gets the check-up; a fixed one (an arm) gets the holding check and motor sizing.

What the file does not say is assumed, and every assumption is recorded in the pack and printed:
a torque limit the model does not give, the gains of the servos, which way the robot is based.
The file is data: it is parsed, never run, and the import downloads nothing.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from creature_lab.robots.catalog import ROBOTS
from creature_lab.robots.fetch import cache_root
from creature_lab.robots.pack import (
    PACK_FILE,
    Pack,
    PackError,
    bundled_keys,
    load_pack,
    register_pack,
)

Base = Literal["auto", "free", "fixed"]

#: Mesh files MuJoCo reads itself, and ones converted with trimesh (the ``import`` extra).
_NATIVE_MESHES = {".stl", ".obj", ".msh"}
_CONVERTED_MESHES = {".dae", ".ply", ".glb", ".gltf"}
#: Keyframe names taken as the robot's default pose, in this order; else the first keyframe.
_POSE_KEYS = ("home", "stand", "standing", "default", "init", "initial", "ready")
#: A position servo reaches its full torque at this many radians (or metres) from its target. Firm,
#: so that holding a pose can keep a tall robot standing: still, a humanoid's ankles must be stiffer
#: than its weight times the height of its centre of mass, or it tips like an inverted pendulum.
_FULL_TORQUE_AT = 0.1
#: An assumed torque limit is this many times what the joint needs to hold the default pose...
_ASSUMED_MARGIN = 2.5
#: ...and never below this share of the hardest-working joint's.
_ASSUMED_FLOOR = 0.2
#: Physics steps that divide the 50 Hz control step, largest first.
_STEPS = (0.005, 0.004, 0.002, 0.001)
#: Feet count as touching the floor within this distance of the lowest point (or 3% of height).
_FOOT_TOLERANCE_M = 0.02
#: A servo's stiffness is simulated stably while kp·dt² stays below this share of the joint's
#: inertia; a lighter joint gets a little rotor inertia (armature) added, as real geared motors
#: have.
_STABILITY = 0.25


class ImportFailed(ValueError):
    """The file could not be imported; the message says why and what to do."""


@dataclass
class JointFacts:
    name: str
    kind: str  # hinge or slide
    range: tuple[float, float] | None
    default: float
    torque_limit: float
    limit_source: str  # "the model", or how it was assumed
    kp: float
    kv: float
    #: The motor's top speed (rad/s or m/s) when the file gives it (a URDF's <limit velocity>).
    velocity_limit: float | None = None


@dataclass
class ImportResult:
    folder: Path
    key: str
    title: str
    base: str
    base_reason: str
    trunk: str
    tip: str | None
    mass_kg: float
    height_cm: int
    joints: list[JointFacts]
    assumed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    registered: bool = False

    @property
    def pack(self) -> Pack:
        return load_pack(self.folder)


# ---- reading the file -------------------------------------------------------------------------


def find_model(path: Path) -> tuple[Path, Literal["urdf", "mjcf", "xacro"]]:
    """The model file to import: ``path`` itself, or the one robot file in a folder."""
    path = Path(path).expanduser()
    if path.is_file():
        return path, _kind(path)
    if not path.is_dir():
        raise ImportFailed(f"There is no file or folder at {path}.")
    urdfs = sorted(path.rglob("*.urdf"))
    if len(urdfs) == 1:
        return urdfs[0], "urdf"
    xmls = [p for p in sorted(path.glob("*.xml")) if _is_mjcf(p)]
    robots = [p for p in xmls if not p.stem.lower().startswith("scene")]
    candidates = robots or xmls
    if len(candidates) == 1:
        return candidates[0], "mjcf"
    found = [p.name for p in urdfs + xmls]
    if not found:
        raise ImportFailed(f"{path} holds no URDF (.urdf) or MuJoCo model (.xml).")
    raise ImportFailed(
        f"{path} holds several models ({', '.join(found[:6])}); name the one to import."
    )


def _kind(path: Path) -> Literal["urdf", "mjcf", "xacro"]:
    suffix = path.suffix.lower()
    if suffix == ".xacro" or path.name.lower().endswith(".urdf.xacro"):
        return "xacro"
    if suffix == ".urdf":
        return "urdf"
    if suffix in (".xml", ".mjcf"):
        root = _xml_root(path)
        if root.tag == "robot":
            return "urdf"
        if root.tag == "mujoco":
            return "mjcf"
        raise ImportFailed(
            f"{path.name} is XML but neither a URDF (<robot>) nor MuJoCo (<mujoco>)."
        )
    raise ImportFailed(
        f"{path.name}: import a URDF (.urdf), a xacro file or a MuJoCo model (.xml). For CAD, "
        "export a URDF first (Onshape and SolidWorks have URDF exporters)."
    )


def _is_mjcf(path: Path) -> bool:
    try:
        return _xml_root(path).tag == "mujoco"
    except ImportFailed:
        return False


def _xml_root(path: Path) -> ET.Element:
    try:
        return ET.parse(path).getroot()
    except (ET.ParseError, OSError) as error:
        raise ImportFailed(f"{path.name} is not readable XML: {error}") from error


def _xacro_to_urdf(path: Path) -> str:
    try:
        import xacro  # type: ignore[import-not-found]
    except ImportError as error:
        raise ImportFailed(
            f"{path.name} is a xacro file. Turn it into a URDF first "
            f"(ROS: xacro {path.name} > robot.urdf), or pip install xacro and import it again."
        ) from error
    try:
        return xacro.process_file(str(path)).toprettyxml(indent="  ")
    except Exception as error:  # xacro raises many kinds of errors
        raise ImportFailed(f"xacro could not expand {path.name}: {error}") from error


# ---- URDF -------------------------------------------------------------------------------------


def _resolve_mesh(filename: str, urdf_dir: Path) -> Path | None:
    """A mesh named in a URDF, found on disk: ``package://``, ``file://`` or relative."""
    name = filename.strip()
    if name.startswith("file://"):
        name = name[len("file://") :]
    folders = [urdf_dir, *list(urdf_dir.parents)[:5]]
    if name.startswith("package://"):
        package, _, relative = name[len("package://") :].partition("/")
        for folder in folders:  # the package is the URDF's folder, an ancestor, or beside one
            if folder.name == package and (folder / relative).is_file():
                return folder / relative
            if (folder / package / relative).is_file():
                return folder / package / relative
        for folder in folders:  # a URDF copied out of its package, with its meshes beside it
            if (folder / relative).is_file():
                return folder / relative
        return None
    path = Path(name)
    if not path.is_absolute():
        path = urdf_dir / path
    return path if path.is_file() else None


def _copy_mesh(source: Path, target: Path) -> None:
    """Copy a mesh; an ASCII STL (common in ROS packages) is written as binary, the only STL
    MuJoCo reads."""
    if source.suffix.lower() == ".stl" and not _binary_stl(source):
        _write_binary_stl(source, target)
    else:
        shutil.copyfile(source, target)


def _binary_stl(path: Path) -> bool:
    """True for a binary STL: its size matches its own triangle count. (A binary file may start
    with "solid" too, so the header alone does not tell.)"""
    size = path.stat().st_size
    if size < 84:
        return False
    with path.open("rb") as handle:
        handle.seek(80)
        count = int.from_bytes(handle.read(4), "little")
    return size == 84 + 50 * count


def _write_binary_stl(source: Path, target: Path) -> None:
    text = source.read_text(encoding="utf-8", errors="replace")
    numbers = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    try:
        vertices = np.array(numbers, dtype=np.float32).reshape(-1, 3, 3)
    except ValueError as error:
        raise ImportFailed(f"{source.name} is not a readable STL file.") from error
    if not len(vertices):
        raise ImportFailed(f"{source.name} is an STL file with no triangles.")
    records = np.zeros(
        len(vertices), dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]
    )
    records["v"] = vertices
    with target.open("wb") as handle:
        handle.write(b"converted from ASCII by creature-lab".ljust(80, b" "))
        handle.write(len(records).to_bytes(4, "little"))
        handle.write(records.tobytes())


def _convert_mesh(source: Path, target: Path) -> bool:
    """Write ``source`` (Collada, PLY, glTF) as an OBJ at ``target``; False without trimesh."""
    try:
        import trimesh
    except ImportError:
        return False
    try:
        loaded = trimesh.load(str(source), force="mesh")
        if loaded.is_empty:
            return False
        loaded.export(str(target))
    except Exception:
        return False
    return True


def _urdf_speeds(text: str | None) -> dict[str, float]:
    """Each joint's top speed from a URDF's ``<limit velocity>`` (MuJoCo's parser drops it)."""
    if not text:
        return {}
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return {}
    speeds = {}
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        name = joint.get("name")
        try:
            speed = float(limit.get("velocity", "0")) if limit is not None else 0.0
        except ValueError:
            speed = 0.0
        if name and speed > 0:
            speeds[name] = speed
    return speeds


def _urdf_spec(
    text: str, urdf_dir: Path, assets: Path, notes: list[str]
) -> tuple[mujoco.MjSpec, bool]:
    """Parse a URDF with its meshes copied into ``assets``; True if it bolts itself to "world"."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        raise ImportFailed(f"The URDF is not valid XML: {error}") from error
    if root.tag != "robot":
        raise ImportFailed("The URDF's top element is not <robot>.")

    # A ROS arm is often bolted to a link called "world"; MuJoCo has its own world.
    bolted = False
    world = [link for link in root.findall("link") if link.get("name") == "world"]
    if world:
        for joint in root.findall("joint"):
            parent = joint.find("parent")
            if parent is not None and parent.get("link") == "world":
                root.remove(joint)
        for link in world:
            root.remove(link)
        bolted = True

    _tidy_materials(root)
    # A link with parts but no <inertial> has no mass in the simulation: say so (a CAD export
    # that dropped it changes how the robot falls, without a word otherwise).
    massless = [
        link.get("name", "?")
        for link in root.findall("link")
        if link.find("inertial") is None
        and (link.find("visual") is not None or link.find("collision") is not None)
    ]
    if massless:
        notes.append(
            f"{len(massless)} link(s) have no <inertial> and so no mass here: "
            f"{', '.join(massless[:6])}{' ...' if len(massless) > 6 else ''}. Add their mass and "
            "inertia to the URDF if they are real parts."
        )
    used: dict[str, Path] = {}
    missing, unconverted = [], []
    for element_name in ("visual", "collision"):
        for link in root.findall("link"):
            for element in list(link.findall(element_name)):
                mesh = element.find("geometry/mesh")
                if mesh is None or not mesh.get("filename"):
                    continue
                source = _resolve_mesh(mesh.get("filename", ""), urdf_dir)
                if source is None:
                    missing.append(mesh.get("filename", ""))
                    link.remove(element)
                    continue
                suffix = source.suffix.lower()
                if suffix in _CONVERTED_MESHES:
                    target_name = _unique(f"{source.stem}.obj", source, used)
                    if not (assets / target_name).is_file() and not _convert_mesh(
                        source, assets / target_name
                    ):
                        unconverted.append(source.name)
                        link.remove(element)
                        continue
                elif suffix in _NATIVE_MESHES:
                    target_name = _unique(source.name, source, used)
                    if not (assets / target_name).is_file():
                        _copy_mesh(source, assets / target_name)
                else:
                    unconverted.append(source.name)
                    link.remove(element)
                    continue
                mesh.set("filename", target_name)
    if missing:
        notes.append(
            f"{len(missing)} mesh file(s) were not found and are left out: "
            f"{', '.join(sorted(set(missing))[:4])}"
        )
    if unconverted:
        notes.append(
            f"{len(set(unconverted))} mesh file(s) could not be read "
            f"({', '.join(sorted(set(unconverted))[:4])}); "
            "the collision shapes stand in for them. Install the import extra (trimesh and "
            "pycollada) to keep them: pip install 'creature-lab[import]'"
        )

    compiler = ET.Element(
        "compiler",
        {
            "meshdir": str(assets),
            "fusestatic": "false",
            "discardvisual": "false",
            "strippath": "false",
            "balanceinertia": "true",
            "inertiafromgeom": "auto",
        },
    )
    extension = ET.Element("mujoco")
    extension.append(compiler)
    for old in root.findall("mujoco"):
        root.remove(old)
    root.insert(0, extension)
    try:
        spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    except Exception as error:
        raise ImportFailed(f"MuJoCo could not read the URDF: {error}") from error
    return spec, bolted


def _tidy_materials(root: ET.Element) -> None:
    """One material per visual, its colour written in place under a name of its own.

    ROS tools accept a visual with several materials and a name defined twice; MuJoCo stops at
    both. A material that only names one defined elsewhere gets that one's colour.
    """
    defined: dict[str, ET.Element] = {}
    for material in root.findall("material"):
        color = material.find("color")
        if color is not None:
            defined.setdefault(material.get("name", ""), color)
        root.remove(material)
    count = 0
    for visual in root.iter("visual"):
        materials = visual.findall("material")
        for extra in materials[1:]:
            visual.remove(extra)
        if not materials:
            continue
        material = materials[0]
        color = material.find("color")
        if color is None and material.get("name", "") in defined:
            color = ET.SubElement(material, "color", dict(defined[material.get("name", "")].attrib))
        if color is None:
            visual.remove(material)
            continue
        for child in list(material):
            if child is not color:
                material.remove(child)
        count += 1
        material.set("name", f"material_{count}")


def _unique(name: str, source: Path, used: dict[str, Path]) -> str:
    """A file name for ``source`` in the assets folder that no other mesh has taken."""
    stem, suffix = Path(name).stem, Path(name).suffix
    candidate, number = name, 1
    while candidate in used and used[candidate] != source:
        number += 1
        candidate = f"{stem}_{number}{suffix}"
    used[candidate] = source
    return candidate


# ---- MJCF -------------------------------------------------------------------------------------


def _mjcf_spec(path: Path) -> mujoco.MjSpec:
    try:
        return mujoco.MjSpec.from_file(str(path))
    except Exception as error:
        raise ImportFailed(f"MuJoCo could not read {path.name}: {error}") from error


def _copy_assets(spec: mujoco.MjSpec, model_dir: Path, assets: Path) -> None:
    """Copy every mesh, texture and height field the model reads into ``assets``."""
    used: dict[str, Path] = {}
    meshdir = Path(spec.compiler.meshdir or "")
    texturedir = Path(spec.compiler.texturedir or "")
    for items, folder in (
        (spec.meshes, meshdir),
        (spec.textures, texturedir),
        (spec.hfields, meshdir),
    ):
        for item in items:
            if not item.file:
                continue
            source = Path(item.file)
            if not source.is_absolute():
                base = folder if folder.is_absolute() else model_dir / folder
                source = base / item.file
            if not source.is_file():
                raise ImportFailed(f"The model reads {item.file}, which is not on disk.")
            name = _unique(source.name, source, used)
            if not (assets / name).is_file():
                _copy_mesh(source, assets / name)
            item.file = name
    # Absolute while building here; written as "assets" beside the new model.xml.
    spec.compiler.meshdir = str(assets)
    spec.compiler.texturedir = str(assets)


# ---- shaping the robot ------------------------------------------------------------------------


def _robot_body(spec: mujoco.MjSpec, notes: list[str]) -> mujoco.MjsBody:
    """The robot's root body; anything else at the top level (props, a table) is removed."""
    tops = list(spec.worldbody.bodies)
    if not tops:
        raise ImportFailed("The model has no bodies.")
    robot = max(tops, key=lambda body: len(body.find_all(mujoco.mjtObj.mjOBJ_JOINT)))
    others = [body.name or "(unnamed)" for body in tops if body is not robot]
    for body in tops:
        if body is not robot:
            spec.delete(body)
    if others:
        notes.append(f"Removed what is not the robot: {', '.join(others[:4])}")
    grounds = list(spec.worldbody.geoms)
    for geom in grounds:
        spec.delete(geom)
    if grounds:
        notes.append("Removed the model's own floor (Creature Lab adds its floor).")
    return robot


def _free_joint(body: mujoco.MjsBody) -> mujoco.MjsJoint | None:
    for joint in body.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            return joint
    return None


def _driven_joints(model: mujoco.MjModel) -> list[int]:
    """Hinge and slide joints the hold controller drives: all but those the model already moves
    another way (a tendon actuator, as on a gripper, or an equality that ties one joint to
    another)."""
    # Plain ints: "numpy value in (enum, enum)" asks the enum to compare, and MuJoCo's enums do
    # not take a numpy int32 on Linux or macOS (it silently found no joints there).
    kinds = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    coupled = _coupled_joints(model)
    return [j for j in range(model.njnt) if int(model.jnt_type[j]) in kinds and j not in coupled]


def _coupled_joints(model: mujoco.MjModel) -> set[int]:
    coupled: set[int] = set()
    tendons = {
        int(model.actuator_trnid[a, 0])
        for a in range(model.nu)
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON
    }
    for tendon in tendons:
        start, count = int(model.tendon_adr[tendon]), int(model.tendon_num[tendon])
        for wrap in range(start, start + count):
            if model.wrap_type[wrap] == mujoco.mjtWrap.mjWRAP_JOINT:
                coupled.add(int(model.wrap_objid[wrap]))
    # A joint with a motor of its own is driven by it even when an equality ties another joint to
    # it, as in a gear pair (ToddlerBot's hip yaw: a motor on the drive joint, the driven joint
    # follows). Only the joints that follow are the model's.
    motored = {
        int(model.actuator_trnid[a, 0])
        for a in range(model.nu)
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
    }
    for eq in range(model.neq):
        if model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT:
            tied = {int(model.eq_obj1id[eq])}
            if model.eq_obj2id[eq] >= 0:
                tied.add(int(model.eq_obj2id[eq]))
            coupled.update(joint for joint in tied if joint not in motored)
    return coupled


def _name(model: mujoco.MjModel, kind: mujoco.mjtObj, index: int) -> str:
    return mujoco.mj_id2name(model, kind, index) or ""


def _default_pose(
    model: mujoco.MjModel, joints: list[int], notes: list[str], assumed: list[str]
) -> dict[str, float]:
    """A keyframe's pose if the model has one; else zero, moved into each joint's range."""
    pose: dict[str, float] = {}
    moved: list[str] = []
    key = None
    if model.nkey:
        names = [_name(model, mujoco.mjtObj.mjOBJ_KEY, k).lower() for k in range(model.nkey)]
        key = next((names.index(n) for n in _POSE_KEYS if n in names), 0)
        notes.append(f"Default pose from the model's keyframe {names[key] or '0'!r}.")
    for joint in joints:
        name = _name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        address = int(model.jnt_qposadr[joint])
        value = float(model.key_qpos[key, address]) if key is not None else 0.0
        if model.jnt_limited[joint]:
            low, high = (float(v) for v in model.jnt_range[joint])
            if not low <= value <= high:
                value = 0.5 * (low + high) if not low <= 0.0 <= high else min(max(value, low), high)
                moved.append(name)
        pose[name] = value
    if key is None:
        shifted = f"; {len(moved)} joint(s) moved to the middle of their range" if moved else ""
        assumed.append(
            "default pose: every joint at zero (the file has no keyframe)" + shifted + ". Set "
            "each joint's default in robot.toml to the robot's real standing or home pose"
        )
    return pose


def _set_pose(model: mujoco.MjModel, data: mujoco.MjData, pose: dict[str, float]) -> None:
    data.qpos[:] = model.qpos0
    for name, value in pose.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)


def _geom_points(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> np.ndarray:
    """World points that bound one geom: a mesh's vertices, else its bounding box's corners."""
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        local = model.mesh_vert[start : start + count]
    elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE:
        radius = float(model.geom_size[geom, 0])
        centre = data.geom_xpos[geom]
        return np.array([centre - [0, 0, radius], centre + [0, 0, radius]])
    else:
        centre, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        local = centre + signs * half
    rotation = data.geom_xmat[geom].reshape(3, 3)
    return data.geom_xpos[geom] + local @ rotation.T


def _collides(model: mujoco.MjModel, geom: int) -> bool:
    return bool(model.geom_contype[geom] or model.geom_conaffinity[geom])


def _extent(model: mujoco.MjModel, data: mujoco.MjData, geoms: list[int]) -> tuple[float, float]:
    """Lowest and highest world z over ``geoms`` (0, 0 when there are none)."""
    if not geoms:
        return 0.0, 0.0
    zs = np.concatenate([_geom_points(model, data, g)[:, 2] for g in geoms])
    return float(zs.min()), float(zs.max())


def _subtree(model: mujoco.MjModel, body: int) -> list[int]:
    return [b for b in range(model.nbody) if _is_under(model, b, body)]


def _is_under(model: mujoco.MjModel, body: int, ancestor: int) -> bool:
    while body > 0:
        if body == ancestor:
            return True
        body = int(model.body_parentid[body])
    return ancestor == 0


def _guess_base(model: mujoco.MjModel, data: mujoco.MjData, root: int) -> tuple[str, str]:
    """``free`` if the robot stands on several feet, ``fixed`` if it stands on its base."""
    collision = [g for g in range(model.ngeom) if _collides(model, g)]
    if not collision:
        return "fixed", "it has no collision shapes to stand on"
    lowest, highest = _extent(model, data, collision)
    tolerance = max(_FOOT_TOLERANCE_M, 0.03 * (highest - lowest))
    own = [g for g in collision if int(model.geom_bodyid[g]) == root]
    if own and _extent(model, data, own)[0] <= lowest + tolerance:
        return "fixed", "its base is its lowest part, so it stands on it (an arm)"
    children = [b for b in range(model.nbody) if int(model.body_parentid[b]) == root]
    feet = 0
    for child in children:
        under = set(_subtree(model, child))
        geoms = [g for g in collision if int(model.geom_bodyid[g]) in under]
        if geoms and _extent(model, data, geoms)[0] <= lowest + tolerance:
            feet += 1
    if feet >= 2:
        return "free", f"{feet} limbs reach the floor, so it stands on them"
    return "fixed", "fewer than two limbs reach the floor"


def _tip(model: mujoco.MjModel, root: int) -> int:
    """A fixed robot's hand: follow the branch with the most joints until it splits evenly
    (two gripper fingers) or ends."""
    driven = set(_driven_joints(model))

    def dofs(body: int) -> int:
        under = set(_subtree(model, body))
        return sum(1 for j in driven if int(model.jnt_bodyid[j]) in under)

    body = root
    while True:
        children = [b for b in range(model.nbody) if int(model.body_parentid[b]) == body]
        if not children:
            return body
        counts = sorted(((dofs(c), c) for c in children), reverse=True)
        best, child = counts[0]
        if len(counts) > 1 and counts[1][0] == best and best > 0 and body != root:
            return body  # two fingers that move alike: this is the hand
        if best == 0:
            # Only rigid parts below: one part with mass is the hand or tool on the last link.
            parts = [c for c in children if float(model.body_subtreemass[c]) > 0]
            return parts[0] if len(parts) == 1 and body != root else body
        body = child


def _mass_matrix(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """The joint-space inertia matrix (MuJoCo 4 changed ``mj_fullM``'s arguments)."""
    full = np.zeros((model.nv, model.nv))
    try:
        mujoco.mj_fullM(model, data, full)
    except TypeError:  # MuJoCo 3: (model, dst, qM)
        mujoco.mj_fullM(model, full, data.qM)
    return full


def _is_position_servo(model: mujoco.MjModel, actuator: int) -> bool:
    gain, bias = model.actuator_gainprm[actuator], model.actuator_biasprm[actuator]
    return (
        model.actuator_gaintype[actuator] == mujoco.mjtGain.mjGAIN_FIXED
        and model.actuator_biastype[actuator] == mujoco.mjtBias.mjBIAS_AFFINE
        and gain[0] > 0
        and math.isclose(bias[1], -gain[0], rel_tol=1e-6)
    )


def _joint_actuators(model: mujoco.MjModel) -> dict[int, int]:
    """Driven joint -> the actuator that drives it directly."""
    found: dict[int, int] = {}
    for actuator in range(model.nu):
        if model.actuator_trntype[actuator] == mujoco.mjtTrn.mjTRN_JOINT:
            found.setdefault(int(model.actuator_trnid[actuator, 0]), actuator)
    return found


def _known_limit(model: mujoco.MjModel, joint: int, actuator: int | None) -> float | None:
    """The joint's torque limit if the model gives one: on the joint, or its actuator's. A limit
    of zero (a URDF joint with no ``<limit effort>``) is no limit given: it is assumed."""
    found = _given_limit(model, joint, actuator)
    return found if found is not None and found > 0 else None


def _given_limit(model: mujoco.MjModel, joint: int, actuator: int | None) -> float | None:
    if model.jnt_actfrclimited[joint] and float(abs(model.jnt_actfrcrange[joint]).max()) > 0:
        return float(abs(model.jnt_actfrcrange[joint]).max())
    if actuator is None:
        return None
    gear = abs(float(model.actuator_gear[actuator, 0])) or 1.0
    if model.actuator_forcelimited[actuator]:
        return float(abs(model.actuator_forcerange[actuator]).max())
    plain_motor = (
        model.actuator_gaintype[actuator] == mujoco.mjtGain.mjGAIN_FIXED
        and model.actuator_biastype[actuator] == mujoco.mjtBias.mjBIAS_NONE
    )
    if plain_motor and model.actuator_ctrllimited[actuator]:
        return float(abs(model.actuator_ctrlrange[actuator]).max() * gear)
    return None


def _holding_torques(
    spec: mujoco.MjSpec, pose: dict[str, float], base: str, joints: list[str]
) -> np.ndarray:
    """Torque each joint needs to hold the default pose: gravity alone for a fixed robot; for a
    free one, what stiff servos with no torque limit push while it stands on a floor for a
    second."""
    if base == "fixed":
        model = spec.compile()
        data = mujoco.MjData(model)
        _set_pose(model, data, pose)
        dofs = [int(model.jnt_dofadr[model.joint(name).id]) for name in joints]
        return np.abs(data.qfrc_bias[dofs])
    standing = spec.copy()
    standing.option.timestep = 0.002
    standing.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for actuator in list(standing.actuators):
        standing.delete(actuator)
    model = standing.compile()
    mass = float(sum(model.body_mass))
    standing.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 1])
    for name in joints:
        servo = standing.add_actuator(name=f"_hold_{name}", target=name)
        servo.trntype = mujoco.mjtTrn.mjTRN_JOINT
        servo.set_to_position(kp=max(mass * 9.81 / 0.05, 10.0), dampratio=1.0)
    model = standing.compile()
    data = mujoco.MjData(model)
    _set_pose(model, data, pose)
    _lift_onto_floor(model, data)
    steps = int(round(1.0 / model.opt.timestep))
    torques = []
    for step in range(steps):
        mujoco.mj_step(model, data)
        if step >= int(0.6 * steps):
            torques.append(np.abs(data.actuator_force[: len(joints)]))
    if not np.all(np.isfinite(data.qpos)) or not torques:
        return np.zeros(len(joints))
    return np.mean(torques, axis=0)


def _lift_onto_floor(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Raise a free robot so its lowest collision point rests on z = 0; returns the root height."""
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if not free:
        return 0.0
    address = int(model.jnt_qposadr[free[0]])
    collision = [
        g for g in range(model.ngeom) if _collides(model, g) and int(model.geom_bodyid[g]) > 0
    ]
    lowest, _ = _extent(model, data, collision)
    data.qpos[address + 2] -= lowest - 0.001
    mujoco.mj_forward(model, data)
    return float(data.qpos[address + 2])


# ---- writing the pack -------------------------------------------------------------------------


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if not slug or not slug[0].isalpha():
        slug = f"robot_{slug}".strip("_")
    return slug[:40]


def _free_key(wanted: str) -> str:
    key = _slug(wanted)
    if len(key) < 2:
        key = f"{key}_robot"
    from creature_lab.robots.pack import _read_registry

    # Robots someone added count too: a model called "stick_biped" must not become another
    # robot already in the list (and inherit its checkpoints). An earlier import of the same
    # robot, in its own folder, is that robot: importing it again replaces it.
    added = {
        name
        for name, folder in _read_registry().items()
        if Path(folder).resolve() != default_folder(name).resolve()
    }
    taken = set(ROBOTS) | set(bundled_keys()) | added
    if key in taken:
        key = f"my_{key}"[:40]
    return key


def _title(name: str) -> str:
    words = re.sub(r"[_\-]+", " ", name).strip()
    words = re.sub(r"\s+(scene|robot|description)$", "", words, flags=re.IGNORECASE) or words
    return (words[:1].upper() + words[1:]) if words else "Imported robot"


def _toml(value: object) -> str:
    import json

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else "0.0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    raise TypeError(type(value))


def _float(value: float) -> str:
    text = f"{value:.6g}"
    return text if any(c in text for c in ".en") else f"{text}.0"


def _pack_text(
    *,
    key: str,
    title: str,
    maker: str,
    source: Path,
    sha: str,
    mass: float,
    height_cm: int,
    base: str,
    trunk: str,
    tip: str | None,
    dt: float,
    spawn: float | None,
    joints: list[JointFacts],
    assumed: list[str],
    notes: list[str],
) -> str:
    summary = f"Imported from {source.name}. No trained policy yet: it holds its pose."
    notice = (
        f"Imported from {source.name}. Check the license of these files before sharing results."
    )
    lines = [
        f"# Imported from {source.name} by `creature-lab robots import`. Edit freely: the import",
        "# wrote what the file said and assumed the rest (listed under [imported]).",
        'schema_id = "creature-lab.robot-pack/1"',
        f"key = {_toml(key)}",
        f"title = {_toml(title)}",
        f"maker = {_toml(maker)}",
        f"summary = {_toml(summary)}",
        f"height_cm = {height_cm}",
        f"mass_kg = {_float(round(mass, 3))}",
        'model = "model.xml"',
        f"trunk = {_toml(trunk)}",
        f"base = {_toml(base)}",
    ]
    if tip is not None:
        lines.append(f"tip = {_toml(tip)}")
    lines += [
        f"physics_dt = {_float(dt)}",
        'actuator = "position"',
        "action_scale = 0.25",
        "gait_period_s = 1.0",
    ]
    if spawn is not None:
        lines.append(f"spawn_height_m = {_float(round(spawn, 4))}")
    lines += [
        "",
        "[license]",
        f"notice = {_toml(notice)}",
        f"credit = {_toml(f'{title} model: from {source.name}')}",
        "",
        "# Every driven joint: its default angle, and its torque limit (N·m, or N for a slide).",
        "[joints]",
    ]
    for joint in joints:
        lines.append(
            f"{_toml(joint.name)} = {{ default = {_float(round(joint.default, 6))}, "
            f"torque_limit = {_float(round(joint.torque_limit, 4))}"
            + (
                ""
                if joint.velocity_limit is None
                else f", velocity_limit = {_float(round(joint.velocity_limit, 4))}"
            )
            + " }"
        )
    lines += [
        "",
        "[[policies]]",
        'key = "hold"',
        'title = "Holds its pose"',
        'summary = "No trained policy: a servo holds every joint at its default angle."',
        'builtin = "hold"',
        "",
        "[imported]",
        f"source = {_toml(source.name)}",
        f"source_sha256 = {_toml(sha)}",
        f"assumed = {_toml(assumed)}",
        f"notes = {_toml(notes)}",
        "",
    ]
    return "\n".join(lines)


def _read(source: Path) -> tuple[Path, str, bytes, str | None, str]:
    """The model file, its kind, its bytes, its URDF text (expanded from xacro) and its name."""
    path, kind = find_model(source)
    raw = path.read_bytes()
    if kind == "mjcf":
        return path, kind, raw, None, _xml_root(path).get("model") or path.stem
    text = raw.decode("utf-8", "replace") if kind == "urdf" else _xacro_to_urdf(path)
    try:
        name = ET.fromstring(text).get("name") or path.stem
    except ET.ParseError as error:
        raise ImportFailed(f"{path.name} is not valid XML: {error}") from error
    return path, kind, raw, text, name


def planned_key(source: Path, key: str | None = None) -> str:
    """The key an import of ``source`` gets (and so its default folder)."""
    return _free_key(key or _title(_read(Path(source))[4]))


def default_folder(key: str) -> Path:
    """Where an import is written when no folder is given: beside the robot downloads."""
    return cache_root() / "imported" / key


def import_robot(
    source: Path,
    out: Path | None = None,
    *,
    key: str | None = None,
    title: str | None = None,
    maker: str | None = None,
    base: Base = "auto",
    register: bool = True,
    replace: bool = False,
    notes: list[str] | None = None,
) -> ImportResult:
    """Import a URDF, xacro or MuJoCo model (or a folder holding one) as a robot pack.

    ``notes`` are kept with the robot (a draft's sources, say), in ``robot.toml``'s
    ``[imported]`` table."""
    path, kind, raw, urdf_text, name = _read(Path(source))
    sha = hashlib.sha256(raw).hexdigest()
    notes = list(notes or [])
    assumed: list[str] = []
    key = _free_key(key or _title(name))
    title = title or _title(name)
    folder = Path(out).expanduser() if out is not None else default_folder(key)
    _prepare_folder(folder, replace)
    assets = folder / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    try:
        return _import(
            path,
            kind,
            urdf_text,
            sha,
            folder,
            assets,
            key,
            title,
            maker,
            base,
            register,
            notes,
            assumed,
        )
    except Exception:
        if out is None:  # our own folder: leave nothing half-written behind
            shutil.rmtree(folder, ignore_errors=True)
        raise


def _prepare_folder(folder: Path, replace: bool) -> None:
    if not folder.exists():
        folder.mkdir(parents=True)
        return
    if not any(folder.iterdir()):
        return
    pack = folder / PACK_FILE
    imported = pack.is_file() and "[imported]" in pack.read_text(encoding="utf-8")
    if not (replace and imported):
        raise ImportFailed(
            f"{folder} already holds files. Pick an empty folder, or pass --replace to import "
            "over an earlier import there."
        )
    shutil.rmtree(folder)
    folder.mkdir(parents=True)


def _import(
    path, kind, urdf_text, sha, folder, assets, key, title, maker, base, register, notes, assumed
) -> ImportResult:
    bolted = False
    if kind == "mjcf":
        spec = _mjcf_spec(path)
        _copy_assets(spec, path.parent, assets)
    else:
        spec, bolted = _urdf_spec(urdf_text, path.parent, assets, notes)
    speeds = _urdf_speeds(urdf_text)
    robot = _robot_body(spec, notes)
    free_joint = _free_joint(robot)
    for number, joint in enumerate(spec.joints):
        if not joint.name and joint.type != mujoco.mjtJoint.mjJNT_FREE:
            joint.name = f"joint_{number}"
    for number, actuator in enumerate(spec.actuators):
        if not actuator.name:
            actuator.name = f"actuator_{number}"
    try:
        model = spec.compile()
    except Exception as error:
        raise ImportFailed(f"MuJoCo could not build the robot: {error}") from error
    joints = _driven_joints(model)
    if not joints:
        raise ImportFailed("The robot has no hinge or sliding joints to drive.")
    coupled = sorted(_coupled_joints(model))
    if coupled:
        names = ", ".join(_name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in coupled[:4])
        notes.append(
            f"Left {len(coupled)} joint(s) to the model's own tendon or coupling (a gripper, "
            f"usually): {names}"
        )
    pose = _default_pose(model, joints, notes, assumed)
    for frame in list(spec.keys):
        spec.delete(frame)

    # Which way it is based: what the file says, else a guess from how it stands.
    if base == "auto":
        if kind == "mjcf" or free_joint is not None:
            base_kind = "free" if free_joint is not None else "fixed"
            reason = "the model " + ("has a free joint" if free_joint else "bolts it to the world")
        elif bolted:
            base_kind, reason = "fixed", "the URDF bolts it to the world"
        else:
            fixed_model = spec.compile()
            data = mujoco.MjData(fixed_model)
            _set_pose(fixed_model, data, pose)
            root_id = mujoco.mj_name2id(fixed_model, mujoco.mjtObj.mjOBJ_BODY, robot.name)
            base_kind, reason = _guess_base(fixed_model, data, root_id)
    else:
        base_kind, reason = base, "chosen with --base"
    if base_kind == "free" and free_joint is None:
        free_joint = robot.add_freejoint()
    if base_kind == "fixed" and free_joint is not None:
        spec.delete(free_joint)
        free_joint = None
    if free_joint is not None and not free_joint.name:
        free_joint.name = "root"
    if not robot.name:
        robot.name = "base"

    # Physics: a step that divides 50 Hz control, and an integrator that keeps stiff servos stable.
    dt = float(spec.option.timestep)
    if not any(math.isclose(dt, step) for step in _STEPS):
        old = dt
        dt = 0.002
        notes.append(f"Physics step {old:g} s changed to {dt:g} s (it must divide 0.02 s).")
    spec.option.timestep = dt
    if spec.option.integrator in (mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtIntegrator.mjINT_RK4):
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        notes.append("Integrator set to implicitfast, which keeps stiff joint servos stable.")

    model = spec.compile()
    joints = _driven_joints(model)
    acts = _joint_actuators(model)
    data = mujoco.MjData(model)
    _set_pose(model, data, pose)
    inertia = np.diag(_mass_matrix(model, data)).copy()

    known = {j: _known_limit(model, j, acts.get(j)) for j in joints}
    unknown = [j for j, limit in known.items() if limit is None]
    names = [_name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
    holding = _holding_torques(spec, pose, base_kind, names) if unknown else None
    if holding is not None:
        # A stand that blew up (a joint with no range, say) measures nothing, not NaN.
        holding = np.nan_to_num(np.asarray(holding, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    hardest = float(np.max(holding)) if holding is not None and len(holding) else 0.0
    mass = float(sum(model.body_mass))
    # A pose that needs almost no torque to hold (legs straight) says nothing about the motors:
    # then a joint the file gives no limit is assumed like its other joints, and in any case
    # never smaller than a robot-sized torque (it must not round to nothing).
    says_nothing = hardest < 0.01 * mass * 9.81
    hardest = max(hardest, 0.01 * mass * 9.81)
    given = [value for value in known.values() if value]

    facts: list[JointFacts] = []
    kept, replaced, added, armatures = [], [], [], []
    originals = list(spec.actuators)  # in the compiled model's order, before any is deleted
    stiffness_at = _FULL_TORQUE_AT
    for index, joint in enumerate(joints):
        name = _name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        actuator = acts.get(joint)
        limit = known[joint]
        source_text = "the model"
        if limit is None and given and says_nothing:
            # The file gives its other joints a limit (a URDF joint missing its <limit effort>):
            # this one is assumed to be like them.
            limit = max(given)
            source_text = f"assumed: like its other joints (the largest given, {limit:g})"
        elif limit is None:
            needed = float(holding[index]) if holding is not None else 0.0
            limit = max(_ASSUMED_MARGIN * needed, _ASSUMED_FLOOR * hardest)
            source_text = (
                f"assumed: {_ASSUMED_MARGIN:g}x the {needed:.3g} it needs to hold the pose"
                if needed > _ASSUMED_FLOOR * hardest / _ASSUMED_MARGIN
                else f"assumed: {_ASSUMED_FLOOR:g}x the hardest joint's"
            )
        dof = int(model.jnt_dofadr[joint])
        armature = float(model.dof_armature[dof])
        if actuator is not None and _is_position_servo(model, actuator):
            kp = float(model.actuator_gainprm[actuator, 0])
            kv = float(-model.actuator_biasprm[actuator, 2])
            kept.append(name)
        else:
            kp = limit / stiffness_at
            light = kp * dt * dt / _STABILITY
            if inertia[dof] < light:  # too light for this stiffness at this step
                extra = light - inertia[dof]
                spec.joint(name).armature = armature + extra
                armature += extra
                inertia[dof] += extra
                armatures.append(name)
            kv = 2.0 * math.sqrt(kp * max(inertia[dof], 1e-9))
            if actuator is not None:
                spec.delete(originals[actuator])
                replaced.append(name)
            else:
                added.append(name)
            servo = spec.add_actuator(name=f"servo_{name}", target=name)
            servo.trntype = mujoco.mjtTrn.mjTRN_JOINT
            servo.set_to_position(kp=kp, kv=kv)
            servo.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            servo.forcerange = [-limit, limit]
            if model.jnt_limited[joint]:
                servo.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
                servo.ctrlrange = list(model.jnt_range[joint])
        joint_range = (
            (float(model.jnt_range[joint, 0]), float(model.jnt_range[joint, 1]))
            if model.jnt_limited[joint]
            else None
        )
        kind_name = "slide" if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE else "hinge"
        facts.append(
            JointFacts(
                name,
                kind_name,
                joint_range,
                pose[name],
                limit,
                source_text,
                kp,
                kv,
                speeds.get(name),
            )
        )
        if source_text != "the model":
            assumed.append(f"torque limit of {name}: {limit:.3g} ({source_text})")
    if added or replaced:
        what = len(added) + len(replaced)
        assumed.append(
            f"servo gains of {what} joint(s): full torque {stiffness_at:g} rad from the target, "
            "critically damped"
        )
    if replaced:
        notes.append(
            f"The model's own motors on {len(replaced)} joint(s) became position servos, so the "
            "robot can hold a pose without a trained policy."
        )
    if kept:
        notes.append(f"Kept the model's own position servos on {len(kept)} joint(s).")
    if armatures:
        notes.append(
            f"Added a little rotor inertia (armature) to {len(armatures)} very light joint(s) "
            f"so their servos simulate stably: {', '.join(armatures[:4])}"
        )

    model = spec.compile()
    data = mujoco.MjData(model)
    _set_pose(model, data, pose)
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot.name)
    spawn = None
    if base_kind == "free":
        spawn = _lift_onto_floor(model, data)
    visible = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) > 0]
    low, high = _extent(model, data, visible)
    height_cm = max(1, min(500, round((high - min(low, 0.0)) * 100)))
    tip = None
    if base_kind == "fixed":
        tip_id = _tip(model, root_id)
        tip = _name(model, mujoco.mjtObj.mjOBJ_BODY, tip_id)
        if not tip:
            raise ImportFailed("The robot's tip (its hand or flange) has no name to refer to.")
        if tip_id == root_id:
            notes.append("It has no arm to carry a load at its tip; loads go on its base.")

    spec.modelfiledir = str(folder)  # "assets" now means the copies beside model.xml
    spec.compiler.meshdir = "assets"
    spec.compiler.texturedir = "assets"
    model_xml = spec.to_xml()
    (folder / "model.xml").write_text(model_xml, encoding="utf-8")
    try:
        mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    except Exception as error:
        raise ImportFailed(f"The written model does not load again: {error}") from error
    if not any(assets.iterdir()):
        assets.rmdir()

    maker_text = maker or f"Imported from {path.name}"
    text = _pack_text(
        key=key,
        title=title,
        maker=maker_text,
        source=path,
        sha=sha,
        mass=mass,
        height_cm=height_cm,
        base=base_kind,
        trunk=robot.name,
        tip=tip,
        dt=dt,
        spawn=spawn,
        joints=facts,
        assumed=assumed,
        notes=notes,
    )
    (folder / PACK_FILE).write_text(text, encoding="utf-8")
    try:
        load_pack(folder)
    except PackError as error:
        problems = "; ".join(error.problems)
        raise ImportFailed(f"The written robot.toml is not valid: {problems}") from error
    registered = False
    if register:
        register_pack(folder)
        registered = True
    return ImportResult(
        folder=folder,
        key=key,
        title=title,
        base=base_kind,
        base_reason=reason,
        trunk=robot.name,
        tip=tip,
        mass_kg=mass,
        height_cm=height_cm,
        joints=facts,
        assumed=assumed,
        notes=notes,
        registered=registered,
    )


__all__ = [
    "planned_key",
    "ImportFailed",
    "ImportResult",
    "JointFacts",
    "default_folder",
    "find_model",
    "import_robot",
]
