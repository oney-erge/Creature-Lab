"""Draft a robot from what its documents say: a plain description becomes a URDF, then a robot.

An assistant reads a person's datasheets, drawings and notes and fills a ``RobotDraft``: each part
as a simple shape with a mass, each joint with its axis, range, torque and speed, and for every
number where it came from ("datasheet p. 4", "drawing A-102", or "assumed: ..."). ``draft_robot``
writes the URDF and imports it (``importer.py``), so the robot stands or holds in the app at
once. ``check_robot`` then says, in plain words, what does not add up: parts that collide at
rest, a motor that cannot hold the robot up, masses that do not sum to the stated total, a
default pose outside a joint's range. ``picture`` renders it, to compare with the drawings.

Creature Lab ships no language model: this is the spec and the checks a model works against.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from creature_lab.schema.base import StrictModel

#: A link extends from its joint along one of its own axes.
Along = Literal["x", "-x", "y", "-y", "z", "-z"]


class LinkDraft(StrictModel):
    """One rigid part, and the joint that attaches it to its parent (none for the base)."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
    #: The part's shape, for its look, its collisions and (with its mass) its inertia.
    shape: Literal["box", "cylinder", "sphere", "capsule"]
    #: box: [x, y, z] sides; cylinder and capsule: [radius, length]; sphere: [radius]. Metres.
    size: list[float] = Field(min_length=1, max_length=3)
    #: Which way the part extends from its joint ("-z" hangs down); the shape is centred halfway.
    along: Along = "z"
    mass_kg: float = Field(gt=0, le=10000)
    #: Centre of mass in the part's frame, if the documents give it (else the shape's centre).
    com: list[float] | None = Field(default=None, min_length=3, max_length=3)
    #: The parent part; None for the base.
    parent: str | None = None
    #: The joint to the parent: where it sits in the parent's frame, and how it moves.
    joint: str | None = None
    joint_type: Literal["hinge", "slide", "fixed"] = "hinge"
    origin: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    rpy: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    axis: list[float] = Field(default=[0.0, 0.0, 1.0], min_length=3, max_length=3)
    #: Range in degrees (hinge) or metres (slide); None for a joint that turns freely.
    range: list[float] | None = Field(default=None, min_length=2, max_length=2)
    #: The motor's continuous torque (N·m), or force (N) for a slide.
    torque: float | None = Field(default=None, gt=0)
    #: Top speed in degrees per second (or metres per second for a slide).
    speed: float | None = Field(default=None, gt=0)
    #: RGBA, 0..1.
    color: list[float] | None = Field(default=None, min_length=4, max_length=4)
    #: Where each number came from, by field name: {"mass_kg": "datasheet p. 3", ...}.
    sources: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> LinkDraft:
        wanted = {"box": 3, "cylinder": 2, "capsule": 2, "sphere": 1}[self.shape]
        if len(self.size) != wanted:
            raise ValueError(f"{self.name}: a {self.shape} takes {wanted} size number(s)")
        if any(value <= 0 for value in self.size):
            raise ValueError(f"{self.name}: sizes are above zero")
        if self.parent is None and self.joint is not None:
            raise ValueError(f"{self.name}: the base has no joint")
        if self.parent is not None and self.joint is None:
            raise ValueError(f"{self.name}: name the joint that attaches it to {self.parent}")
        if self.range is not None and self.range[0] >= self.range[1]:
            raise ValueError(f"{self.name}: a range goes from low to high")
        if self.joint_type == "slide" and self.range is None:
            raise ValueError(f"{self.name}: a sliding joint needs its travel (range, in metres)")
        if math.hypot(*self.axis) < 1e-9:
            raise ValueError(f"{self.name}: the joint's axis cannot be zero")
        return self

    @property
    def length(self) -> float:
        """How far the part extends from its joint."""
        axis = "xyz".index(self.along[-1])
        if self.shape == "box":
            return self.size[axis]
        if self.shape == "sphere":
            return 2 * self.size[0]
        extra = 2 * self.size[0] if self.shape == "capsule" else 0.0
        return self.size[1] + extra


class RobotDraft(StrictModel):
    """A robot as its documents describe it."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_ \-]{0,63}$")
    maker: str | None = None
    #: "free" (it stands on the floor), "fixed" (bolted down, like an arm) or "auto".
    base: Literal["auto", "free", "fixed"] = "auto"
    #: The total mass the documents state, to check the parts against.
    total_mass_kg: float | None = Field(default=None, gt=0)
    links: list[LinkDraft] = Field(min_length=1, max_length=200)
    #: What the documents were (titles, pages), shown with the robot.
    documents: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _tree(self) -> RobotDraft:
        names = [link.name for link in self.links]
        if len(set(names)) != len(names):
            raise ValueError("every part needs a name of its own")
        joints = [link.joint for link in self.links if link.joint]
        if len(set(joints)) != len(joints):
            raise ValueError("every joint needs a name of its own")
        roots = [link.name for link in self.links if link.parent is None]
        if len(roots) != 1:
            raise ValueError(f"one part is the base (no parent); found {len(roots)}")
        for link in self.links:
            if link.parent is not None and link.parent not in names:
                raise ValueError(f"{link.name}: its parent {link.parent!r} is not a part")
        # Every part must reach the base: no loops.
        parent = {link.name: link.parent for link in self.links}
        for name in names:
            seen = set()
            while name is not None:
                if name in seen:
                    raise ValueError(f"the parts loop back on themselves at {name!r}")
                seen.add(name)
                name = parent[name]
        return self

    def unsourced(self) -> list[str]:
        """Numbers given without a source: the assistant should ask about these."""
        fields = {
            "mass_kg": "mass",
            "size": "size",
            "origin": "joint position",
            "range": "range",
            "torque": "motor torque",
            "speed": "motor speed",
        }
        missing = []
        for link in self.links:
            for field, words in fields.items():
                if field in ("range", "torque", "speed", "origin") and link.parent is None:
                    continue
                value = getattr(link, field)
                if value is None or (field == "origin" and value == [0.0, 0.0, 0.0]):
                    continue
                if field not in link.sources:
                    missing.append(f"{link.name}: {words}")
        return missing

    def sourced(self) -> list[str]:
        return [
            f"{link.name} {field}: {source}"
            for link in self.links
            for field, source in link.sources.items()
        ]


# ---- the URDF ---------------------------------------------------------------------------------


def _inertia(link: LinkDraft) -> tuple[float, float, float]:
    """Diagonal inertia of a uniform shape about its centre, in the shape's own frame (its long
    axis along z for a cylinder or capsule)."""
    m = link.mass_kg
    if link.shape == "box":
        x, y, z = link.size
        return m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12
    if link.shape == "sphere":
        value = 0.4 * m * link.size[0] ** 2
        return value, value, value
    radius, length = link.size
    if link.shape == "capsule":
        length += 2 * radius * 2 / 3  # the caps, roughly
    side = m * (3 * radius * radius + length * length) / 12
    return side, side, 0.5 * m * radius * radius


#: Turns a shape whose long axis is z so that it points along each direction.
_TURN = {
    "x": "0 1.5707963 0",
    "-x": "0 -1.5707963 0",
    "y": "-1.5707963 0 0",
    "-y": "1.5707963 0 0",
    "z": "0 0 0",
    "-z": "3.1415927 0 0",
}


def _shape_pose(link: LinkDraft) -> tuple[list[float], str]:
    """Where the shape's centre sits in the part's frame, and how it is turned."""
    axis = "xyz".index(link.along[-1])
    sign = -1.0 if link.along.startswith("-") else 1.0
    centre = [0.0, 0.0, 0.0]
    if link.parent is not None:  # a part hangs off its joint; the base is centred on its origin
        centre[axis] = sign * link.length / 2
    turn = "0 0 0" if link.shape in ("box", "sphere") else _TURN[link.along]
    return centre, turn


def _geometry(link: LinkDraft) -> ET.Element:
    geometry = ET.Element("geometry")
    if link.shape == "box":
        ET.SubElement(geometry, "box", size=_nums(link.size))
    elif link.shape == "sphere":
        ET.SubElement(geometry, "sphere", radius=_num(link.size[0]))
    else:  # URDF has no capsule: a cylinder stands in (MuJoCo collides it the same way)
        ET.SubElement(geometry, "cylinder", radius=_num(link.size[0]), length=_num(link.size[1]))
    return geometry


def _num(value: float) -> str:
    return f"{value:.6g}"


def _nums(values: list[float]) -> str:
    return " ".join(_num(v) for v in values)


def to_urdf(draft: RobotDraft) -> str:
    """The robot as a URDF: inertia from each shape and mass, limits from the motors."""
    robot = ET.Element("robot", name=draft.name.replace(" ", "_"))
    for link in draft.links:
        element = ET.SubElement(robot, "link", name=link.name)
        centre, turn = _shape_pose(link)
        com = link.com or centre
        inertial = ET.SubElement(element, "inertial")
        ET.SubElement(inertial, "origin", xyz=_nums(com), rpy=turn if link.com is None else "0 0 0")
        ET.SubElement(inertial, "mass", value=_num(link.mass_kg))
        ixx, iyy, izz = _inertia(link)
        if link.com is not None and link.shape in ("cylinder", "capsule") and link.along[-1] != "z":
            # Given a centre of mass, the inertia stays in the part's frame: turn the long axis.
            axis = "xyz".index(link.along[-1])
            values = [ixx, ixx, ixx]
            values[axis] = izz
            ixx, iyy, izz = values
        ET.SubElement(
            inertial,
            "inertia",
            ixx=_num(ixx),
            iyy=_num(iyy),
            izz=_num(izz),
            ixy="0",
            ixz="0",
            iyz="0",
        )
        for kind in ("visual", "collision"):
            part = ET.SubElement(element, kind)
            ET.SubElement(part, "origin", xyz=_nums(centre), rpy=turn)
            part.append(_geometry(link))
            if kind == "visual" and link.color is not None:
                material = ET.SubElement(part, "material", name=f"{link.name}_colour")
                ET.SubElement(material, "color", rgba=_nums(link.color))
    for link in draft.links:
        if link.parent is None:
            continue
        kind = {"hinge": "revolute", "slide": "prismatic", "fixed": "fixed"}[link.joint_type]
        if kind == "revolute" and link.range is None:
            kind = "continuous"
        joint = ET.SubElement(robot, "joint", name=link.joint or "", type=kind)
        ET.SubElement(joint, "parent", link=link.parent)
        ET.SubElement(joint, "child", link=link.name)
        ET.SubElement(joint, "origin", xyz=_nums(link.origin), rpy=_nums(link.rpy))
        if kind != "fixed":
            norm = math.hypot(*link.axis)
            ET.SubElement(joint, "axis", xyz=_nums([v / norm for v in link.axis]))
            limit: dict[str, str] = {}
            if link.range is not None:
                scale = math.pi / 180 if link.joint_type == "hinge" else 1.0
                limit["lower"] = _num(link.range[0] * scale)
                limit["upper"] = _num(link.range[1] * scale)
            if link.torque is not None:
                limit["effort"] = _num(link.torque)
            if link.speed is not None:
                scale = math.pi / 180 if link.joint_type == "hinge" else 1.0
                limit["velocity"] = _num(link.speed * scale)
            if limit:  # no torque given: the import assumes one and says so
                limit.setdefault("velocity", "10")
                ET.SubElement(joint, "limit", **limit)
    ET.indent(robot)
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n"


def write_draft(draft: RobotDraft, folder: Path) -> Path:
    """Write the draft's URDF (and the draft itself, as JSON, beside it) into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = draft.name.replace(" ", "_").lower()
    (folder / f"{stem}.draft.json").write_text(draft.model_dump_json(indent=2), encoding="utf-8")
    path = folder / f"{stem}.urdf"
    path.write_text(to_urdf(draft), encoding="utf-8")
    return path


def draft_robot(draft: RobotDraft, *, register: bool = True) -> dict:
    """Write the draft's URDF, import it, check it and say what is unsourced: everything an
    assistant needs to show the person and ask about next. Drafting the same robot again
    replaces the earlier draft."""
    from creature_lab.robots.fetch import cache_root
    from creature_lab.robots.importer import import_robot
    from creature_lab.robots.pack import register_pack
    from creature_lab.robots.packcheck import validate_pack
    from creature_lab.robots.robotcheck import check_robot

    stem = draft.name.replace(" ", "_").lower()
    urdf = write_draft(draft, cache_root() / "drafts" / stem)
    notes = []
    if draft.documents:
        notes.append("Drafted from: " + "; ".join(draft.documents))
    if draft.sourced():
        notes.append("Sources: " + "; ".join(draft.sourced()))
    unsourced = draft.unsourced()
    if unsourced:
        notes.append("Stated without a source: " + "; ".join(unsourced))
    result = import_robot(
        urdf,
        title=draft.name,
        maker=draft.maker,
        base=draft.base,
        register=False,
        replace=True,
        notes=notes,
    )
    report = validate_pack(result.folder)
    if register and report.ok:
        register_pack(result.folder)
    check = check_robot(result.key, draft.total_mass_kg) if report.ok else None
    return {
        "robot": result.key,
        "title": result.title,
        "added": register and report.ok,
        "base": result.base,
        "why_that_base": result.base_reason,
        "tip": result.tip,
        "mass_kg": round(result.mass_kg, 3),
        "height_cm": result.height_cm,
        "joints": [
            {
                "joint": joint.name,
                "range": joint.range,
                "torque_limit": round(joint.torque_limit, 4),
                "torque_limit_from": joint.limit_source,
            }
            for joint in result.joints
        ],
        "sourced": draft.sourced(),
        "unsourced": unsourced,
        "assumed": result.assumed,
        "errors": report.errors,
        "problems": check["problems"] if check else [],
        "notes": (check["notes"] if check else []) + report.warnings,
        "facts": check["facts"] if check else report.facts,
        "urdf": str(urdf),
        "pack_folder": str(result.folder),
    }
